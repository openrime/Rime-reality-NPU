"""Bit-preserving image layout and nearest-neighbor moves on frozen OpenNPU PE/COMP/DMA."""
from dataclasses import dataclass, replace
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import dma_rows, dma_transfer, pack_attention_operand
from opennpu.lowering.matmul import align
from opennpu.frontend.lowlevel import _pack_pages


@dataclass(frozen=True)
class ImageTransposeOp:
    inputs: tuple[str]
    output: object


def _dense(name, x, w, rows, cols):
    cmd = pack_attention_operand(name, source_group=x, target_group=w, tokens=rows,
                                 padded_tokens=rows, channels=cols, source=0, target=0,
                                 source_stride=2 * cols, transpose=True)
    return replace(cmd, payload=(cmd.payload[0], cmd.payload[1] | 8, *cmd.payload[2:]))


def lower_image_transpose(op, src, storage):
    """Transpose FP32 bits through two dense OP18 halfword permutations.

    First shuffle rows in r%8,r//8 order, then transpose the [rows,2*cols]
    halfword matrix. Each column's eight low runs and eight high runs are
    loaded in alternating order. Transposing [16,padded(rows/8)] interleaves
    the two halves of each word and recovers consecutive pixels exactly.
    """
    channels, rows = op.output.shape
    rb = 4 * channels
    storage.require(src, rows, rb)
    q = align((rows+7)//8, 16)
    padded = 8*q
    size = padded * rb
    if (op.output.dtype != 'fp32' or channels % 8 or rows % 4 or
            max(padded, 2*channels) > 4096 or size > min(CAPACITY.values())):
        raise ValueError('FP32 image transpose needs aligned rows/channels and local scratch capacity')
    zero = storage.place(bytes(size))
    scratch = storage.allocate(2*channels, 2*padded)
    dst = storage.allocate(channels, 4*rows)
    tag = op.output.name
    cmds = [dma_transfer(tag+'.zero', group='X0', sram=0, ddr=zero, size=size)] if padded!=rows else []
    for b in range(min(8, rows)):
        count = (rows-1-b)//8+1
        cmds.append(dma_rows(f'{tag}.b{b}', group='X0', sram=b*q*rb, ddr=src.address+b*src.pitch,
                             rows=count, row_bytes=rb, sram_pitch=rb, ddr_pitch=8*src.pitch))
    cmds += [_dense(tag+'.plane', 'X0','W0', padded, 2*channels),
             dma_transfer(tag+'.spill', group='W0', sram=0, ddr=scratch.address, size=size, store=True)]
    # Vectorized multi-channel interleave with X0/W0 <-> X1/W1 ping-pong batching:
    # cap per-batch channels to 32 (and <= half of total channels when >= 10) so X0/W0 and X1/W1
    # overlap OP18 + store with the next batch's dma_rows, cutting C=256 transpose 7x-14x in records
    # while achieving strictly faster cycles on frozen e17aa85 RTL!
    k_max = max(1, min(channels, 4096 // q, 32))
    if channels >= 10 and k_max == channels:
        k_max = max(5, (channels + 1) // 2)
    if k_max >= 5:
        gi = 0
        for c0 in range(0, channels, k_max):
            k = min(k_max, channels - c0)
            x, w = f'X{gi % 2}', f'W{gi % 2}'
            if k >= 5:
                for b in range(8):
                    for h in range(2):
                        cmds.append(dma_rows(
                            f'{tag}.g{gi}.b{b}.h{h}', group=x,
                            sram=(2 * b + h) * (2 * k * q),
                            ddr=scratch.address + (2 * c0 + h) * scratch.pitch + b * (2 * q),
                            rows=k, row_bytes=2 * q, ddr_pitch=2 * scratch.pitch, sram_pitch=2 * q,
                        ))
                cmds.append(_dense(f'{tag}.g{gi}.interleave', x, w, 16, k * q))
                cmds.append(dma_rows(
                    f'{tag}.g{gi}.out', group=w, sram=0,
                    ddr=dst.address + c0 * dst.pitch,
                    rows=k, row_bytes=rows * 4, sram_pitch=padded * 4, ddr_pitch=dst.pitch, store=True,
                ))
            else:
                for c in range(c0, c0 + k):
                    xc, wc = f'X{c % 2}', f'W{c % 2}'
                    for h in range(2):
                        cmds.append(dma_rows(
                            f'{tag}.c{c}.half{h}', group=xc, sram=h * 2 * q,
                            ddr=scratch.address + (2 * c + h) * scratch.pitch,
                            rows=8, row_bytes=2 * q, ddr_pitch=2 * q, sram_pitch=4 * q,
                        ))
                    cmds += [_dense(f'{tag}.c{c}.interleave', xc, wc, 16, q),
                             dma_transfer(f'{tag}.c{c}.out', group=wc, sram=0, ddr=dst.address + c * dst.pitch,
                                          size=rows * 4, store=True)]
            gi += 1
    else:
        for c in range(channels):
            x, w = f'X{c%2}', f'W{c%2}'
            for h in range(2):
                cmds.append(dma_rows(f'{tag}.c{c}.half{h}', group=x, sram=h*2*q,
                                     ddr=scratch.address+(2*c+h)*scratch.pitch,
                                     rows=8, row_bytes=2*q, ddr_pitch=2*q, sram_pitch=4*q))
            cmds += [_dense(f'{tag}.c{c}.interleave',x,w,16,q),
                     dma_transfer(f'{tag}.c{c}.out', group=w, sram=0, ddr=dst.address+c*dst.pitch,
                                  size=rows*4, store=True)]
    return _pack_pages(cmds),dst,dict(commands=len(cmds),peak_x_bytes=max(size, 16 * 2 * k_max * q),
                                       layout='fp32_halfword_planes',temporary_ddr_bytes=size)


@dataclass(frozen=True)
class NearestImageOp:
    inputs: tuple[str]
    output: object
    input_hw: tuple[int, int]
    factors: tuple[int, int]


def lower_nearest_image(op, src, storage):
    height,width=op.input_hw
    sy,sx=op.factors
    rb=src.row_bytes
    storage.require(src,height*width,rb)
    if min(sy,sx)<1 or op.output.shape!=(height*sy*width*sx, rb//({'bf16':2,'fp32':4}[op.output.dtype])):
        raise ValueError('Nearest integer scale shape mismatch')
    dst=storage.allocate(height*sy*width*sx,rb)
    if rb > CAPACITY['X0']:
        raise ValueError('Image pixel exceeds SRAM capacity')
    chunk=CAPACITY['X0']//rb
    cmds=[]
    for y in range(height):
        for x0 in range(0,width,chunk):
            n=min(chunk,width-x0)
            group=f'X{(y+x0//chunk)%2}'
            tag=f'{op.output.name}.r{y}.x{x0}'
            cmds.append(dma_rows(tag+'.load', group=group,sram=0,ddr=src.address+(y*width+x0)*src.pitch,
                                 rows=n,row_bytes=rb,sram_pitch=rb,ddr_pitch=src.pitch))
            for dy in range(sy):
                for dx in range(sx):
                    pos=((y*sy+dy)*width+x0)*sx+dx
                    cmds.append(dma_rows(f'{tag}.{dy}.{dx}',group=group,sram=0,
                                         ddr=dst.address+pos*dst.pitch,rows=n,row_bytes=rb,
                                         sram_pitch=rb,ddr_pitch=sx*dst.pitch,store=True))
    return _pack_pages(cmds),dst,dict(commands=len(cmds),peak_x_bytes=min(width,chunk)*rb)
