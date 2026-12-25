"""Physical operands for the grouped page ABI.

The same validated operands produce both the instruction payload and the
physical footprints used to generate SRAM leases and dependency credits.
"""

from opennpu.lowering.adjacent_rope import CAPABILITY as ADJACENT_ROPE_CAPABILITY
from opennpu.lowering.argmax_program import ArgmaxProgram
from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand

DDR_LIMIT = 0x80000000
GROUPS = ('W0', 'W1', 'X0', 'X1')


def _range(space, address, size, alignment=16):
    if address % alignment or size <= 0:
        raise ValueError(f'Unaligned or empty {space} extent')
    if space == 'DDR' and address + size > DDR_LIMIT:
        raise ValueError('DDR extent exceeds the grouped DMA aperture')
    return Span(space, address, address + size)


def dma_transfer(name, *, group, sram, ddr, size, store=False, hp0=False):
    if group not in GROUPS or size % 16 or (hp0 and store):
        raise ValueError('Expected one physical bank group and full AXI beats')
    local, external = _range(group, sram, size), _range('DDR', ddr, size)
    payload = (5 if store else 4, GROUPS.index(group) | (int(hp0) << 3), ddr, sram, size)
    reads, writes = ((local,), (external,)) if store else ((external,), (local,))
    return TileCommand(name, Engine.DMA, payload, reads, writes)


def dma_rows(name, *, group, sram, ddr, rows, row_bytes, sram_pitch, ddr_pitch, store=False):
    """Transfer a rectangular byte view with independently pitched endpoints."""
    if rows == 1 or (row_bytes == sram_pitch == ddr_pitch and rows > 0):
        if row_bytes % 16:
            raise ValueError('Expected full AXI beats per row')
        return dma_transfer(name, group=group, sram=sram, ddr=ddr, size=rows*row_bytes, store=store)
    if (group not in GROUPS or not 1 < rows <= 65535 or row_bytes <= 0 or
            not row_bytes <= min(sram_pitch, ddr_pitch) <= max(sram_pitch, ddr_pitch) < 1 << 20 or
            (row_bytes | sram_pitch | ddr_pitch) % 16):
        raise ValueError('Invalid DMA row geometry')
    # The enclosing span deliberately serializes aliases even across unused gaps.
    # The mover itself transfers only the valid bytes of each row.
    local = _range(group, sram, (rows-1)*sram_pitch + row_bytes)
    external = _range('DDR', ddr, (rows-1)*ddr_pitch + row_bytes)
    payload = (5 if store else 4, GROUPS.index(group), ddr, sram, row_bytes, rows, ddr_pitch, sram_pitch)
    reads, writes = ((local,), (external,)) if store else ((external,), (local,))
    return TileCommand(name, Engine.DMA, payload, reads, writes)


def dma_indexed_row(name, *, index_group, index, group, sram, table, rows, row_stride, row_bytes):
    """Read the low u32 of an SRAM word and load the selected DDR table row."""
    if (index_group not in GROUPS[2:] or group not in GROUPS[2:]
            or not 1 <= rows <= 65535 or not 0 < row_bytes <= row_stride < 1<<20
            or (row_stride | row_bytes) % 16):
        raise ValueError('Invalid indexed DMA geometry')
    index_word = _range(index_group,index,16)
    target = _range(group,sram,row_bytes)
    table_span = _range('DDR',table,(rows-1)*row_stride+row_bytes)
    if group == index_group and target.start < index_word.end and index_word.start < target.end:
        raise ValueError('Indexed DMA output aliases the index word')
    flags = GROUPS.index(group) | (int(index_group == 'X1') << 2)
    return TileCommand(name,Engine.DMA,(17,flags,table,sram,row_bytes,rows,row_stride,index),
                       (index_word,table_span),(target,))


def grouped_top1(name, *, group, count, input_base, output_base, dtype='fp32'):
    """Reserve a 16-byte result word; only token and FP32 score are written."""
    if group not in GROUPS[2:]:
        raise ValueError('Top1 requires one X group')
    ArgmaxProgram(count,input_base,output_base,dtype).validate(CAPACITY[group])
    size = ((count*(4 if dtype=='fp32' else 2)+15)//16)*16
    flags = int(group=='X1') | (int(dtype=='fp32')<<1)
    return TileCommand(name,Engine.COMP,(12,flags,count,input_base,output_base),
                       (_range(group,input_base,size),),(_range(group,output_base,16),))


def dma_paired_weight(name, *, group, sram, ddr, expanded_bytes, wire_bytes, left_bytes, left_packets):
    """Load two contiguous BPF1 streams into one paired-weight group."""
    packets, remainder = divmod(expanded_bytes, 256)
    right_packets = packets-left_packets
    right_bytes = wire_bytes-left_bytes
    if (group not in GROUPS[:2] or remainder or sram % 64 or wire_bytes >= expanded_bytes
            or not 1 <= left_packets <= 4096 or not 1 <= right_packets <= 4096
            or (left_bytes | right_bytes) % 16
            or not 208*left_packets <= left_bytes <= 272*left_packets
            or not 208*right_packets <= right_bytes <= 272*right_packets):
        raise ValueError('Invalid grouped DPB1 weight geometry')
    local = _range(group, sram, expanded_bytes, alignment=64)
    external = _range('DDR', ddr, wire_bytes)
    payload = (4, 4 | GROUPS.index(group), ddr, sram, expanded_bytes, wire_bytes, left_bytes, left_packets)
    return TileCommand(name, Engine.DMA, payload, (external,), (local,))


def paired_projection(name, *, m, n, k, a_group, b_group, c_group, a, b, c, c_stride,
                      bf16=False, max_k=4096):
    width = (2 if bf16 else 4)*n
    if not (0 < m <= 65535 and m % 8 == 0 and 0 < n <= 65535 and n % 16 == 0 and
            max_k in (4096, 4608, 12288) and 0 < k <= max_k and k % 32 == 0
            and width <= c_stride < 1 << 20 and c_stride % 16 == 0):
        raise ValueError('Invalid full-row paired BF16 projection geometry')
    if a_group not in GROUPS[2:] or b_group not in GROUPS[:2] or c_group not in GROUPS[2:]:
        raise ValueError('Paired PE expects A/C in X groups and B in a W group')
    operand_a = _range(a_group, a, m * 2*k, 64)
    operand_b = _range(b_group, b, n * 2*k, 64)
    output = _range(c_group, c, (m-1) * c_stride + width)
    if a_group == c_group and max(operand_a.start, output.start) < min(operand_a.end, output.end):
        raise ValueError('Paired PE output aliases its activation input')
    flags = int(a_group == 'X1') | (int(b_group == 'W1') << 1) | (int(c_group == 'X1') << 2) | (int(bf16) << 3)
    return TileCommand(name, Engine.PE, (2, flags, m | (n << 16), k, a, b, c, c_stride),
                       (operand_a, operand_b), (output,))


def broadcast_bias(name, *, group, rows, columns, a, bias, c, a_stride, c_stride, bf16,
                   b_stride=0, multiply=False, a_bf16=False, b_bf16=False, row_scalar=False):
    if group not in GROUPS[2:] or not (0 < rows <= 65535 and 0 < columns <= 65535):
        raise ValueError('Invalid COMP group or shape')
    a_physical = ((2 if a_bf16 else 4) * columns+15) & ~15
    b_physical = ((2 if b_bf16 else 4) * columns+15) & ~15
    if row_scalar:
        if b_bf16:
            raise ValueError('Row scalar requires FP32')
        b_physical = 16
    c_physical = ((2 if bf16 else 4) * columns+15) & ~15
    if not (a_physical <= a_stride < 1 << 20 and c_physical <= c_stride < 1 << 20) or (a_stride | c_stride) % 16:
        raise ValueError('COMP row stride does not cover a physical row')
    operand_a = _range(group, a, (rows-1)*a_stride + a_physical)
    if b_stride and not (b_physical <= b_stride < 1 << 20 and b_stride % 16 == 0):
        raise ValueError('COMP B stride does not cover a physical row')
    operand_b = _range(group, bias, (rows-1)*b_stride + b_physical)
    output = _range(group, c, (rows-1)*c_stride + c_physical)
    if any(max(span.start, output.start) < min(span.end, output.end) for span in (operand_a, operand_b)):
        raise ValueError('COMP output aliases a read operand')
    flags = (int(group == 'X1') | (int(bf16) << 1) | (int(multiply) << 2) |
             (int(a_bf16) << 3) | (int(b_bf16) << 4) | (int(row_scalar) << 5))
    return TileCommand(name, Engine.COMP, (13, flags, rows, columns, a, bias, c, a_stride, c_stride, b_stride),
                       (operand_a, operand_b), (output,))


def swiglu_rows(name, *, group, rows, columns, gate, up, output, gate_stride, up_stride,
                output_stride, input_bf16):
    """Use COMP's paired readers and multiplier with an exact BF16 SiLU."""
    binary = broadcast_bias(name,group=group,rows=rows,columns=columns,a=gate,bias=up,c=output,
                            a_stride=gate_stride,b_stride=up_stride,c_stride=output_stride,
                            bf16=True,multiply=True,a_bf16=input_bf16,b_bf16=input_bf16)
    if up_stride == 0:
        raise ValueError('SwiGLU up input requires a physical row stride')
    return TileCommand(name, Engine.COMP, (6,*binary.payload[1:]), binary.reads, binary.writes)


def rmsnorm_rows(name, *, group, rows, length, x, gamma, y, x_stride, y_stride,
                 epsilon_bits, post_gamma=False, max_length=1024, exact_newton=False):
    """BF16 RMSNorm with FP32 reduction and the existing gamma placement profiles."""
    if (group not in GROUPS[2:] or max_length not in (1024,4096)
            or not (1 <= rows <= 65535 and 1 <= length <= max_length)
            or (exact_newton and (post_gamma or length % 8))):
        raise ValueError('Invalid grouped RMSNorm geometry')
    if not 0 < epsilon_bits < 0x7f800000:
        raise ValueError('Expected finite positive RMSNorm epsilon')
    width = (2*length+15) & ~15
    if not (width <= x_stride < 1 << 20 and width <= y_stride < 1 << 20) or (x_stride | y_stride) % 16:
        raise ValueError('RMSNorm stride does not cover a physical row')
    inputs = (_range(group,x,(rows-1)*x_stride+width), _range(group,gamma,width))
    output = _range(group,y,(rows-1)*y_stride+width)
    if any(max(span.start,output.start)<min(span.end,output.end) for span in inputs):
        raise ValueError('RMSNorm output aliases an input')
    flags = int(group=='X1') | (int(post_gamma)<<1) | (int(exact_newton)<<2)
    payload = (3,flags,rows,length,x,gamma,y,x_stride,y_stride,epsilon_bits)
    return TileCommand(name,Engine.COMP,payload,inputs,(output,))


def adjacent_rope(name, *, group, operation):
    """Use the shared COMP rotation on disjoint adjacent-pair BF16 views."""
    if group not in GROUPS[2:]:
        raise ValueError('RoPE expects an X group')
    capacity = CAPACITY[group]
    _, _, _, _, x, y, cosine, sine, rows, pairs, prefix, xs, ys, cs, ss, _ = operation.lower(
        capacity=capacity,target=ADJACENT_ROPE_CAPABILITY)
    if rows>65535 or pairs>512 or cs!=ss or max(xs,ys,cs)>=1<<20:
        raise ValueError('Grouped RoPE needs matching table strides and representable geometry')
    row_bytes = (4*pairs+15)&~15
    inputs = [_range(group,x,(rows-1)*xs+row_bytes)]
    if rows>prefix:
        inputs.extend(_range(group,base,(rows-prefix-1)*cs+row_bytes) for base in (cosine,sine))
    output = _range(group,y,(rows-1)*ys+row_bytes)
    flags = int(group=='X1')
    payload = (11,flags,rows,pairs,x,y,cosine,sine,prefix,xs,ys,cs,ss)
    return TileCommand(name,Engine.COMP,payload,tuple(inputs),(output,))


def softmax_rows(name, *, group, rows, length, scores, prob, score_stride, prob_stride,
                 mask=None, mask_stride=0, bf16=True, shift=0, ordered_sum=False, max_keys=1024):
    """OP15 applies an optional byte mask and power-of-two scale before normalization."""
    if (group not in GROUPS[2:] or max_keys not in (1024, 1152)
            or not (1 <= rows <= 65535 and 1 <= length <= max_keys and 0 <= shift <= 7)):
        raise ValueError('Invalid grouped Softmax geometry or scale')
    def tensor(address, stride, width):
        physical = (width + 15) & ~15
        if not (physical <= stride < 1 << 20 and stride % 16 == 0):
            raise ValueError('Softmax stride does not cover a physical row')
        return _range(group, address, (rows-1)*stride + physical)
    source = tensor(scores, score_stride, 4*length)
    output = tensor(prob, prob_stride, (2 if bf16 else 4)*length)
    operands = [source]
    if mask is not None:
        operands.append(tensor(mask, mask_stride, length))
    elif mask_stride:
        raise ValueError('Unmasked Softmax has no mask stride')
    spans = [*operands, output]
    for i, left in enumerate(spans):
        for right in spans[i+1:]:
            if max(left.start, right.start) < min(left.end, right.end):
                raise ValueError('Grouped Softmax tensor extents overlap')
    flags = int(group == 'X1') | (int(bf16) << 1) | (int(mask is not None) << 2) | (shift << 3) | (int(ordered_sum) << 6)
    payload = (15, flags, rows, length, scores, mask or 0, prob, score_stride, mask_stride, prob_stride)
    return TileCommand(name, Engine.COMP, payload, tuple(operands), (output,))


def pack_attention_operand(name, *, source_group, target_group, tokens, padded_tokens,
                           channels, source, target, source_stride, transpose=False):
    """Lower a resident token-major BF16 tensor into paired PE B layout."""
    if source_group not in GROUPS[2:] or target_group not in GROUPS[:2]:
        raise ValueError('Attention packing expects X input and W output')
    if not (1 <= tokens <= padded_tokens <= 4096 and padded_tokens % 16 == 0 and
            16 <= channels <= 4096 and channels % 16 == 0):
        raise ValueError('Invalid Attention packing geometry')
    if not (2*channels <= source_stride < 1 << 20 and source_stride % 32 == 0):
        raise ValueError('Attention packing source stride does not cover the input')
    operand = _range(source_group, source, (tokens-1)*source_stride+2*channels, 32)
    output = _range(target_group, target, 2*padded_tokens*channels, 64)
    flags = int(source_group == 'X1') | (int(target_group == 'W1') << 1) | (int(transpose) << 2)
    payload = (18, flags, tokens, channels | (padded_tokens << 16), source, 0, target, source_stride)
    return TileCommand(name, Engine.COMP, payload, (operand,), (output,))


def layernorm_rows(name, *, group, rows, length, x, gamma, beta, y, x_stride, y_stride,
                   epsilon_bits, bf16=True, max_length=1024):
    """Keep the FP32 LayerNorm profile and optionally round its output to BF16."""
    if (group not in GROUPS[2:] or max_length not in (1024, 1152)
            or not (1 <= rows <= 65535 and 1 <= length <= max_length)
            or (bf16 and length % 8)):
        raise ValueError('Invalid grouped LayerNorm geometry')
    if not (0 < epsilon_bits < 0x7f800000):
        raise ValueError('Expected finite positive LayerNorm epsilon')
    x_width = (4*length+15) & ~15
    y_width = ((2 if bf16 else 4)*length+15) & ~15
    if not (x_width <= x_stride < 1 << 20 and y_width <= y_stride < 1 << 20) or (x_stride | y_stride) % 16:
        raise ValueError('LayerNorm stride does not cover the physical row')
    inputs = (_range(group, x, (rows-1)*x_stride+x_width), _range(group, gamma, x_width),
              _range(group, beta, x_width))
    output = _range(group, y, (rows-1)*y_stride+y_width)
    if any(max(span.start, output.start) < min(span.end, output.end) for span in inputs):
        raise ValueError('LayerNorm output aliases its inputs')
    flags = int(group == 'X1') | (int(bf16) << 1)
    payload = (16, flags, rows, length, x, gamma, y, x_stride, y_stride, beta, epsilon_bits)
    return TileCommand(name, Engine.COMP, payload, inputs, (output,))


def activation_rows(name, *, group, rows, length, x, y, x_stride, y_stride, mode, bf16=True):
    """Apply activation to FP32 rows, or mode 3 to compact BF16 rows.

    Mode 4 fuses erf GELU with a mandatory BF16 output cast.
    """
    if (group not in GROUPS[2:] or min(rows, length) < 1 or rows*length > 12288
            or not 0 <= mode <= 4 or (mode in (3, 4) and not bf16)):
        raise ValueError('Invalid grouped activation geometry or mode')
    x_width = ((2 if mode == 3 else 4)*length+15) & ~15
    y_width = ((2 if bf16 else 4)*length+15) & ~15
    if not (x_width <= x_stride < 1 << 20 and y_width <= y_stride < 1 << 20) or (x_stride | y_stride) % 16:
        raise ValueError('Activation stride does not cover the physical row')
    source = _range(group, x, (rows-1)*x_stride+x_width)
    output = _range(group, y, (rows-1)*y_stride+y_width)
    if max(source.start, output.start) < min(source.end, output.end):
        raise ValueError('Activation output aliases its input')
    flags = int(group == 'X1') | (int(bf16) << 1) | (mode << 2)
    return TileCommand(name, Engine.COMP, (14, flags, rows, length, x, 0, y, x_stride, y_stride),
                       (source,), (output,))
