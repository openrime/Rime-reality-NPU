"""Gather BF16 NHWC convolution windows on the device and issue ordinary PE."""

from dataclasses import replace

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer, paired_projection
from opennpu.lowering.matmul import align
from opennpu.ir.storage import DDRValue

CONV_PROFILE = 'opennpu.conv2d.nhwc.bf16-fp32.kstripe8.v1'


def geometry(input_hw, kernel, stride, dilation, padding):
    shapes = (input_hw,kernel,stride,dilation)
    if any(len(x)!=2 or any(type(v) is not int or v<1 for v in x) for x in shapes):
        raise ValueError('Convolution needs positive two-dimensional geometry')
    if len(padding)!=4 or any(type(v) is not int or v<0 for v in padding):
        raise ValueError('Expected nonnegative top, left, bottom, right padding')
    out = tuple((size+padding[i]+padding[i+2]-1-(kernel[i]-1)*dilation[i])//stride[i]+1
                for i,size in enumerate(input_hw))
    if min(out)<1:
        raise ValueError('Convolution has no output pixels')
    return out


def _runs(rows):
    start = 0
    while start<len(rows):
        end=start+1
        step=rows[end][1]-rows[start][1] if end<len(rows) and rows[end][0]==rows[start][0]+1 else 0
        if step>0:
            while end<len(rows) and rows[end][0]==rows[end-1][0]+1 and rows[end][1]==rows[end-1][1]+step:
                end+=1
        yield rows[start][0],rows[start][1],end-start,step
        start=end


def lower_conv(op, x, *, storage, destination, target, overlap, page_limit, pack_weight, bias=None, share_weight_panels=False, addend=None):
    ih,iw=op.input_hw
    kh,kw=op.kernel
    oh,ow=geometry(op.input_hw,op.kernel,op.stride,op.dilation,op.padding)
    ci,co=x.row_bytes//2,op.output.shape[1]
    k=align(ci*kh*kw,32)
    count=oh*ow
    physical_co=align(co,16)
    panel_limit=min(physical_co,CAPACITY['W0']//(32*k)*16)
    scratch_per_column = 32 + (36 if bias is not None else 0) + (64 if addend is not None else 0)
    panel_limit = min(panel_limit, max(0, CAPACITY['X0'] - 16*k) // (16*scratch_per_column) * 16)
    accum_size = 32*panel_limit
    scratch = 16*k + scratch_per_column*panel_limit
    if (op.profile!=CONV_PROFILE or ci%8 or k>target.max_k or not panel_limit
            or scratch>CAPACITY['X0']):
        raise ValueError('Convolution does not fit the grouped PE geometry')
    storage.require(x,ih*iw,2*ci)
    row_bytes=align(4*co,16)
    y = storage.allocate(count,row_bytes) if destination is None else storage.require(destination,count,row_bytes)
    if x.address<y.address+(count-1)*y.pitch+y.row_bytes and y.address<x.address+(x.rows-1)*x.pitch+x.row_bytes:
        raise ValueError('Convolution output aliases input')
    if addend is not None:
        storage.require(addend, count, row_bytes)
        if co % 16 or addend.overlaps(y):
            raise ValueError('Fused convolution add requires aligned disjoint FP32 rows')
    # Fully overwritten windows carry no padding or stale operands.
    needs_fill = (not addend or count % 8 or k != ci*kh*kw or any(op.padding))
    zero = storage.place(bytes(16*k)) if needs_fill else None
    panels=[]
    for column in range(0,physical_co,panel_limit):
        width=min(panel_limit,physical_co-column)
        useful=min(width,co-column)
        wire=pack_weight(column,width,k)
        coeff=storage.place(bytes(bias[4*column:4*(column+useful)]).ljust(4*width,b'\0')) if bias is not None else None
        panels.append((column,width,useful,storage.place(wire),len(wire),coeff))
    def gather(band):
        cmds=[]
        sites=[]
        for g,begin in enumerate((band,band+8)):
            if begin>=count:
                continue
            group=f'X{g}'
            live=min(8,count-begin)
            sites.append((group,begin,live))
            if zero is not None:
                cmds.append(dma_transfer(group+'.pad',group=group,sram=0,ddr=zero,size=16*k))
            for h in range(kh):
                for w in range(kw):
                    pixels=[]
                    for j in range(live):
                        oy,ox=divmod(begin+j,ow)
                        iy=oy*op.stride[0]+h*op.dilation[0]-op.padding[0]
                        ix=ox*op.stride[1]+w*op.dilation[1]-op.padding[1]
                        if 0<=iy<ih and 0<=ix<iw:
                            pixels.append((j,iy*iw+ix))
                    for idx,(row,pixel,number,step) in enumerate(_runs(pixels)):
                        cmds.append(dma_rows(f'{group}.win.{h}.{w}.{idx}',group=group,
                            sram=2*(row*k+(h*kw+w)*ci),ddr=x.address+pixel*x.pitch,rows=number,
                            row_bytes=2*ci,sram_pitch=2*k,ddr_pitch=(step or 1)*x.pitch))
        return cmds, sites

    bands = [gather(start) for start in range(0, count, 16)]

    def panel_commands(cmds, sites, selected, load_weights):
        for j in selected:
            column,width,useful,ddr,used,coeff = panels[j]
            wgroup=f'W{j%2}'
            if load_weights:
                cmds.append(dma_transfer(f'{j}.weights',group=wgroup,sram=0,ddr=ddr,size=used))
            for group,begin,live in sites:
                tag=f'{j}.{group}'
                cmds.append(paired_projection(tag+'.pe',m=8,n=width,k=k,a_group=group,b_group=wgroup,
                             c_group=group,a=0,b=0,c=16*k,c_stride=width*4,max_k=target.max_k))
                result=16*k
                if coeff is not None:
                    bias_at=result+accum_size
                    adjusted=bias_at+4*panel_limit
                    cmds.append(dma_transfer(tag+'.bias.load',group=group,sram=bias_at,ddr=coeff,size=4*width))
                    cmds.append(broadcast_bias(tag+'.bias',group=group,rows=live,columns=width,
                                 a=result,bias=bias_at,c=adjusted,a_stride=4*width,c_stride=4*width,bf16=False))
                    result=adjusted
                if addend is not None:
                    addend_at = 16*k + accum_size
                    if coeff is not None:
                        addend_at += 4*panel_limit + accum_size
                    output_at = addend_at + accum_size
                    cmds.append(dma_rows(tag+'.addend',group=group,sram=addend_at,
                                         ddr=addend.address+begin*addend.pitch+4*column,
                                         rows=live,row_bytes=4*width,sram_pitch=4*width,
                                         ddr_pitch=addend.pitch))
                    cmds.append(broadcast_bias(tag+'.add',group=group,rows=live,columns=width,
                                               a=result,bias=addend_at,c=output_at,
                                               a_stride=4*width,b_stride=4*width,
                                               c_stride=4*width,bf16=False))
                    result=output_at
                cmds.append(dma_rows(tag+'.out',group=group,sram=result,
                             ddr=y.address+begin*y.pitch+4*column,rows=live,row_bytes=align(4*useful,16),
                             sram_pitch=4*width,ddr_pitch=y.pitch,store=True))

    pages = []

    def append_pages(cmds):
        for start in range(0,len(cmds),page_limit):
            page=cmds[start:start+page_limit]
            if not overlap:
                page=[replace(c,after=(page[i-1].name,)) if i else c for i,c in enumerate(page)]
            pages.append(tuple(page))

    # Holding two panels across all row bands reloads their activation
    # windows once per panel pair. Use it only when saved DDR beats cover
    # the extra window transactions and at least 2% of the PE cycle bound.
    panel_batches = (len(panels) + 1) // 2
    gather_service = sum(
        (command.payload[4] // 16 + 9) * (command.payload[5] if len(command.payload) == 8 else 1) + 16
        for commands, _ in bands for command in commands
    )
    saved_weights = (len(bands) - 1) * sum(panel[4] // 16 for panel in panels)
    extra_gather = (panel_batches - 1) * gather_service
    peak_pe = ((count + 7) // 8) * (physical_co // 16) * (k // 2)
    resident_batches = (share_weight_panels and len(panels) > 2
                        and 50 * (saved_weights - extra_gather) >= peak_pe)
    if resident_batches:
        for start in range(0, len(panels), 2):
            selected = range(start, min(start + 2, len(panels)))
            for band, (commands, sites) in enumerate(bands):
                cmds = list(commands)
                panel_commands(cmds, sites, selected, load_weights=band == 0)
                append_pages(cmds)
    else:
        for band, (cmds, sites) in enumerate(bands):
            panel_commands(cmds, sites, range(len(panels)), load_weights=band == 0 or len(panels) > 2)
            append_pages(cmds)
    return y,tuple(pages)
