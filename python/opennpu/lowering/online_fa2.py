"""Bit oracle for one online Attention row, independent of Graph IR and RTL.

Each consecutive 128-key tile updates (m, l, O) in FP32. With the new maximum
m', alpha=exp(m-m') and e_j=exp(s_j-m'). Masked keys contribute +0. Reduce e
in eight-key adjacent trees, accumulated into six contexts (beat modulo six),
then one padded balanced tree. Tile-local PV uses BF16-RNE(e_j), finite BF16
V and the OpenNPU eight-stripe dot. l'=add(mul(alpha,l), sum(e)); O' likewise
combines alpha*O and the tile-local FP32 PV. All FP32 operations are RNE,
non-FMA, using the OpenNPU Q24 exp. Only the final O*RNE(1/l) narrows to BF16.
This is a new profile, distinct from rounding globally normalized P to BF16.

Entirely masked tiles or active scores exclusively -inf do not update state.
An entirely masked row returns +0. Active NaN/+inf, or an active row whose
scores are all -inf, returns canonical qNaN. Finite V is an input contract;
padding and inactive keys never introduce NaN via zero times infinity.
"""
from dataclasses import dataclass
from operator import index

from opennpu.ir.bf16_striped import striped_dot
from opennpu.lowering.exp import exp_fp32
from opennpu.isa.numeric import (FP32_QNAN, _round_binary32, fp32_add_bits as add,
                      fp32_bits_to_float, fp32_mul_bits as mul, fp32_to_bf16_bits)
from opennpu.lowering.rmsnorm import tree_sum_fp32


PROFILE = 'opennpu.fa2.bc128.expq24-tree8context6.bf16e-kstripe8.fp32state.rne.v1'
TILE_KEYS = 128
MAX_KEYS = 65535  # oracle domain, not a hardware capability
NEG_INF, POS_INF = 0xff800000, 0x7f800000


@dataclass(frozen=True)
class Row:
    context: tuple[int, ...]   # BF16 output bits
    maximum: int              # FP32 bits, -inf if empty or poisoned
    denominator: int          # FP32 bits, zero if empty or poisoned
    numerator: tuple[int, ...]  # FP32 O, zero if empty or poisoned


def _bits(value, width):
    value = index(value)
    if not 0 <= value < 1 << width:
        raise ValueError(f'Expected an unsigned {width}-bit encoding')
    return value


def _inverse(total):
    # Exact rational division followed by one rounding, including powers of two.
    significand = (1 << 23) | (total & 0x7fffff)
    q, r = divmod(1 << 47, significand)
    q += 2*r > significand or (2*r == significand and q & 1)
    return _round_binary32(q, 103 - ((total >> 23) & 255))


def _sum_tile(weights):
    partial = [0]*6
    for start in range(0, len(weights), 8):
        lanes = weights[start:start+8]
        i = start//8 % 6
        partial[i] = add(partial[i], tree_sum_fp32(lanes + [0]*(8-len(lanes))))
    return tree_sum_fp32(partial)


def online_fa2_row(scores, values, mask=None):
    """Consume scaled FP32 score bits, BF16 V[key][channel], and a byte mask."""
    n = len(scores)
    if not 1 <= n <= MAX_KEYS or len(values) != n or (mask is not None and len(mask) != n):
        raise ValueError('Expected 1..65535 keys and matching score, V and mask lengths')
    width = len(values[0])
    if not width or any(len(v) != width for v in values):
        raise ValueError('Expected rectangular, nonempty V')
    m, total, numerator = NEG_INF, 0, [0]*width
    active = poisoned = False
    for start in range(0, n, TILE_KEYS):
        span = range(start, min(start+TILE_KEYS, n))
        tile = [_bits(scores[i], 32) for i in span]
        keep = [mask is None or bool(_bits(mask[i], 8)) for i in span]
        v = [[_bits(x, 16) for x in values[i]] for i in span]
        if any((x & 0x7f80) == 0x7f80 for row in v for x in row):
            raise ValueError('The online FA2 profile requires finite BF16 V')
        selected = [s for s, k in zip(tile, keep) if k]
        active |= bool(selected)
        poisoned |= any(s != NEG_INF and (s & 0x7fffffff) >= POS_INF for s in selected)
        if poisoned or not selected or all(s == NEG_INF for s in selected):
            continue
        new_m = max([m, *selected], key=lambda s: (fp32_bits_to_float(s), s == 0))
        alpha = 0 if m == NEG_INF else exp_fp32(add(m, new_m ^ 0x80000000))
        e = [exp_fp32(add(s, new_m ^ 0x80000000)) if k else 0 for s, k in zip(tile, keep)]
        total = add(mul(alpha, total), _sum_tile(e))
        bf16_e = [fp32_to_bf16_bits(x) for x in e]
        numerator = [add(mul(alpha, old), striped_dot(bf16_e, col))
                     for old, col in zip(numerator, zip(*v))]
        m = new_m
    if poisoned or m == NEG_INF:
        result = fp32_to_bf16_bits(FP32_QNAN) if active else 0
        return Row((result,)*width, NEG_INF, 0, (0,)*width)
    inv = _inverse(total)
    return Row(tuple(fp32_to_bf16_bits(mul(y, inv)) for y in numerator),
               m, total, tuple(numerator))


def online_attention_row(query, keys, values, scale_bits, mask=None):
    """Compute striped BF16 QK, multiply by positive finite FP32 scale, then FA2."""
    scale_bits = _bits(scale_bits, 32)
    if not 0 < scale_bits < POS_INF or not len(query) or not 1 <= len(keys) <= MAX_KEYS:
        raise ValueError('Expected nonempty Q/K and a positive finite FP32 scale')
    q = [_bits(x, 16) for x in query]
    scores = [mul(striped_dot(q, [_bits(x, 16) for x in key]), scale_bits) for key in keys]
    return online_fa2_row(scores, values, mask)
