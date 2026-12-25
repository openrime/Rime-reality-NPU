"""Opt-in op2 descriptors for the paired BF16 matrix provider.

Words 0 through 13 use the ordinary BF16 op2 format. Word 14 equals 1
for B[K/2][N/16][2][16] and word 15 is zero. A is contiguous row-major
BF16. C is row-major FP32 with an explicit stride. Addresses and strides
in the descriptor are byte quantities. The provider divides A and B
bases by 64 and C base and stride by 16.
"""

import struct

from opennpu.lowering.vision_qkv_resident import PairedBMatmul

CAPABILITY = 'opennpu.op2.bf16-paired-b.v1'
LONG_K_CAPABILITY = 'opennpu.op2.bf16-paired-b.k3072.v1'
ROW_TAIL_CAPABILITY = 'opennpu.op2.bf16-paired-b.k3072-row-tail.v1'
BASE_CAPABILITY = 'opennpu.op2.bf16-paired-b.k3072-row-tail-sram2m.v1'
BASE_LONG_K_CAPABILITY = 'opennpu.op2.bf16-paired-b.k12288-row-tail-sram2m.experimental'
BASE_K8_CAPABILITY = 'opennpu.op2.bf16-paired-b.k12288-align8-sram2m.experimental'
BASE_K16_FLOOR_CAPABILITY = 'opennpu.op2.bf16-paired-b.k16to12288-align8-sram2m.experimental'
BASE_EXACT_K_CAPABILITY = 'opennpu.op2.bf16-paired-b.k16to12288-exact-a-pitch-sram2m.experimental'
HEADER = (0x4E315331, 1, 2)
MATRIX_PROFILE = 2
PAIRED_B_LAYOUT = 1
SRAM_BYTES = 1 << 20
DESCRIPTOR = struct.Struct('<16I')


def _words(source):
    words = tuple(source)
    if len(words) != 16 or any(type(v) is not int or not 0 <= v < 1 << 32 for v in words):
        raise ValueError('Expected sixteen unsigned 32-bit descriptor words')
    return words


def _validate_paired(words, capacity, target):
    base_targets = (BASE_CAPABILITY, BASE_LONG_K_CAPABILITY, BASE_K8_CAPABILITY, BASE_K16_FLOOR_CAPABILITY,
                  BASE_EXACT_K_CAPABILITY)
    if target not in (CAPABILITY, LONG_K_CAPABILITY, ROW_TAIL_CAPABILITY, *base_targets):
        raise ValueError('Paired BF16 matrix descriptor requires the paired provider capability')
    c1 = target in base_targets
    max_k = 1024 if target == CAPABILITY else 12288 if target in base_targets[1:] else 3072
    exact_k = target == BASE_EXACT_K_CAPABILITY
    min_k = 16 if exact_k or target == BASE_K16_FLOOR_CAPABILITY else 32
    k_alignment = 1 if exact_k else 8 if target in (BASE_K8_CAPABILITY, BASE_K16_FLOOR_CAPABILITY) else 32
    max_sram = 2 * SRAM_BYTES if c1 else SRAM_BYTES
    if type(capacity) is not int or capacity % 64 or not 64 <= capacity <= max_sram:
        raise ValueError(f'SRAM capacity must contain whole bank rows and fit within {max_sram >> 20} MiB')
    if words[:3] != HEADER or words[3] > 0xffff or words[13:] != (MATRIX_PROFILE, PAIRED_B_LAYOUT, 0):
        raise ValueError('Invalid paired BF16 descriptor header, tag, profile, or reserved word')

    m, n, k, a, b, c, a_stride, b_width, c_stride = words[4:13]
    valid_m = 1 <= m <= 0xffff and (c1 or target == ROW_TAIL_CAPABILITY or m % 8 == 0)
    if not (valid_m and 16 <= n <= 0xffff and n % 16 == 0 and
            min_k <= k <= max_k and k % k_alignment == 0):
        raise ValueError(f'Invalid paired BF16 shape or target, K must be a multiple of {k_alignment} from {min_k} to {max_k}')
    if a % 64 or b % 64 or c % 16 or c_stride % 16:
        raise ValueError('Paired BF16 requires aligned A/B bank rows and C words')
    legal_a_pitch = (2*k <= a_stride <= 24576 and a_stride%16 == 0) if exact_k else a_stride == 2*k
    if not legal_a_pitch or b_width != 2*n or c_stride < 4*n or (c1 and c_stride >= capacity):
        raise ValueError('Invalid contiguous A stride, logical B width, or C stride')

    a_end = a + (m-1)*a_stride + 2*((k + 31) & ~31)
    b_end = b + ((k+1)//2)*(n//16)*64
    c_end = c + (m-1)*c_stride + 4*n
    if max(a_end, b_end, c_end) > capacity:
        raise ValueError('Paired BF16 matrix span exceeds SRAM capacity')
    if (c < a_end and a < c_end) or (c < b_end and b < c_end):
        raise ValueError('Paired BF16 output overlaps an input span')
    return words


def encode_paired_b(node, *, target, capacity=SRAM_BYTES):
    """Lower one typed matrix node to sixteen executable descriptor words."""
    if not isinstance(node, PairedBMatmul):
        raise TypeError('Expected a PairedBMatmul node with paired B storage')
    words = _words(node.words)
    if words[13:] != (MATRIX_PROFILE, 0, 0):
        raise ValueError('Expected canonical BF16 matrix IR words with zero reserved fields')
    return _validate_paired(words[:14] + (PAIRED_B_LAYOUT, 0), capacity, target)


def decode_paired_b(words, *, capacity=SRAM_BYTES, target=CAPABILITY):
    """Validate executable words and recover the typed matrix node."""
    encoded = _validate_paired(_words(words), capacity, target)
    return PairedBMatmul(encoded[:14] + (0, 0))


def lower_static_b_panel(load, consumers, payload, *, target, capacity=SRAM_BYTES):
    """Pack an immutable compact B matrix in place and lower all its GEMMs.

    The caller owns the DDR payload and supplies the complete set of consumers
    of this SRAM value. The raw LOAD retains its address, footprint and opcode.
    """
    load = _words(load)
    nodes = tuple(_words(words) for words in consumers)
    # The raw DMA reads whole 16-byte AXI beats. Only the SRAM destination
    # is consumed as a 64-byte paired bank row.
    if (load[:3] != (0x4e314431, 1, 4) or load[3] > 0xffff or any(load[7:]) or not nodes or
            load[4] % 16 or load[5] % 64 or load[4]+load[6] > 1 << 32):
        raise ValueError('Expected a private aligned raw static weight LOAD')
    n, k = nodes[0][5:7]
    row_bytes = 2*n
    if load[6] != k*row_bytes or len(payload) != load[6]:
        raise ValueError('Static B payload does not match compact matrix extent')
    if any(words[5:7] != (n, k) or words[8] != load[5] for words in nodes):
        raise ValueError('All consumers must use the same static B panel')
    commands = tuple(encode_paired_b(PairedBMatmul(words), target=target, capacity=capacity)
                     for words in nodes)
    weight_start, weight_end = load[5], load[5]+load[6]
    for words in commands:
        a_start, a_end = words[7], words[7]+words[4]*2*k
        if a_start < weight_end and weight_start < a_end:
            raise ValueError('Static B panel aliases an A operand')
    return pack_compact_b_panel(payload,k,n), commands


def pack_compact_b_panel(payload, k, n):
    """Pack compact K-major BF16 words into the two-K reader format."""
    if k <= 0 or k % 2 or n <= 0 or n % 16 or len(payload) != 2*k*n:
        raise ValueError('Expected compact BF16 weights with complete two-K by sixteen-N tiles')
    row_bytes = 2*n
    packed = bytearray(len(payload))
    src = memoryview(payload)
    dst = memoryview(packed)
    tile_bytes = 32
    for kk in range(0, k, 2):
        lo = kk*row_bytes
        hi = lo+row_bytes
        for offset in range(0, row_bytes, tile_bytes):
            start = lo+2*offset
            dst[start:start+tile_bytes] = src[lo+offset:lo+offset+tile_bytes]
            dst[start+tile_bytes:start+2*tile_bytes] = src[hi+offset:hi+offset+tile_bytes]
    return packed


def join_packed_b_columns(panels, k):
    """Concatenate adjacent static B column panels without reordering K."""
    if type(k) is not int or k < 2 or k % 2:
        raise ValueError('Joined paired B panels require an even K')
    inputs = tuple(memoryview(panel) for panel in panels)
    if len(inputs) < 2:
        raise ValueError('Join at least two packed B panels')
    pairs = k//2
    widths = tuple(len(panel)//pairs for panel in inputs)
    if any(width == 0 or width % 64 or width*pairs != len(panel)
           for panel, width in zip(inputs, widths, strict=True)):
        raise ValueError('Expected complete N16 words for each K pair')
    stride = sum(widths)
    result = bytearray(stride*pairs)
    for index in range(pairs):
        dest = index*stride
        for panel, width in zip(inputs, widths, strict=True):
            start = index*width
            result[dest:dest+width] = panel[start:start+width]
            dest += width
    return result


def split_packed_b_columns(panel, k, widths):
    """Split paired B along whole 16-column tiles, keeping every K pair in order."""
    widths = tuple(widths)
    if (k < 2 or k % 2 or not widths or any(n <= 0 or n % 16 for n in widths)
            or len(panel) != 2*k*sum(widths)):
        raise ValueError('Splits must cover the packed panel in whole N16 tiles')
    source = memoryview(panel)
    stride = 4*sum(widths)
    output = []
    offset = 0
    for n in widths:
        width = 4*n
        result = bytearray(2*k*n)
        for pair in range(k//2):
            start = pair*stride + offset
            result[pair*width:(pair+1)*width] = source[start:start+width]
        output.append(result)
        offset += width
    return output


def plan_from_records(records):
    """Read the ordinary and paired records emitted in HEAD-0-IR.json."""
    plan = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Expected an object for each plan record')
        if record.keys() == {'ordinary_descriptor'}:
            plan.append(_words(record['ordinary_descriptor']))
        elif record.keys() == {'matrix_paired_B', 'bank_row', 'pair_stride', 'pairs'}:
            node = PairedBMatmul(_words(record['matrix_paired_B']))
            checked = (node.first_bank_row, node.pair_stride_rows, node.pairs)
            fields = tuple(record[key] for key in ('bank_row', 'pair_stride', 'pairs'))
            if any(type(value) is not int for value in fields) or checked != fields:
                raise ValueError('Recorded paired B geometry differs from the matrix descriptor')
            plan.append(node)
        else:
            raise ValueError('Unknown plan record')
    return tuple(plan)


def export_plan(plan, *, target, capacity=SRAM_BYTES):
    """Return executable words for a typed plan in original descriptor order."""
    program = []
    for node in plan:
        if isinstance(node, PairedBMatmul):
            program.append(encode_paired_b(node, target=target, capacity=capacity))
            continue
        words = _words(node)
        if words[2] == HEADER[2] and any(words[14:]):
            raise ValueError('Ordinary op2 must use zero reserved words')
        program.append(words)
    return tuple(program)


def export_program(plan, *, target, capacity=SRAM_BYTES):
    """Serialize the executable descriptor stream as little-endian bytes."""
    return b''.join(DESCRIPTOR.pack(*words) for words in export_plan(plan, target=target, capacity=capacity))
