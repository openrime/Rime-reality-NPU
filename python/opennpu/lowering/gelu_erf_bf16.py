"""Fused erf GELU and BF16 rounding using monotone FP32 input thresholds."""

from bisect import bisect_right
from functools import lru_cache
import math
import struct

from opennpu.isa.numeric import fp32_to_bf16_bits


PROFILE = 'opennpu.activation.gelu-erf.fp32.v1'
HALF_CUTOFF = 0x32000000  # 2**-27
POSITIVE_IDENTITY = 0x41000000  # 8
NEGATIVE_ZERO = 0x41800000  # magnitude 16
TURN = 0x3f407569  # nearest FP32 magnitude to the sole stationary point


def fp32(value):
    return struct.unpack('<f', struct.pack('<I', value))[0]


def bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def gelu_reference(word):
    """FP64 erfc evaluation rounded to FP32, then the explicit BF16 cast."""
    x = fp32(word)
    return fp32_to_bf16_bits(bits(0.5 * x * math.erfc(-x/math.sqrt(2.0))))


@lru_cache(maxsize=None)
def magnitude_result(word, negative):
    return gelu_reference(word | (int(negative) << 31)) & 0x7fff


def first_at_least(left, right, predicate):
    while left < right:
        midpoint = (left + right) // 2
        if predicate(midpoint):
            right = midpoint
        else:
            left = midpoint + 1
    return left


def thresholds():
    """Return branch metadata and ascending ROM keys for an upper-bound search."""
    branches = []
    words = []
    for start, stop, negative, descending in (
        (HALF_CUTOFF, POSITIVE_IDENTITY, False, False),
        (HALF_CUTOFF, TURN, True, False),
        (TURN, NEGATIVE_ZERO, True, True),
    ):
        sign = -1 if descending else 1
        initial = magnitude_result(start, negative)
        end = magnitude_result(stop, negative)
        addr = len(words)
        for offset in range(1, sign * (end - initial) + 1):
            target = initial + sign * offset
            key = first_at_least(start, stop, lambda x: sign * magnitude_result(x, negative) >= sign * target)
            if magnitude_result(key, negative) != target or magnitude_result(key-1, negative) != target-sign:
                raise ValueError(f'An unexpected transition skips BF16 code {target:04x}')
            words.append(key)
        branches.append(dict(start=start, stop=stop, negative=negative, descending=descending,
                             initial=initial, address=addr, count=len(words)-addr))
    magnitude_result.cache_clear()
    return branches, words


def table_lookup(word, branches, keys):
    magnitude = word & 0x7fffffff
    negative = bool(word >> 31)
    if magnitude <= HALF_CUTOFF:
        return fp32_to_bf16_bits(bits(fp32(word)*0.5))
    if magnitude >= 0x7f800000:
        return 0x7fc0 if negative or magnitude > 0x7f800000 else 0x7f80
    if not negative and magnitude >= POSITIVE_IDENTITY:
        return fp32_to_bf16_bits(word)
    if negative and magnitude >= NEGATIVE_ZERO:
        return 0x8000
    branch = branches[0 if not negative else 1 if magnitude < TURN else 2]
    start = branch['address']
    step = bisect_right(keys,magnitude,lo=start,hi=start+branch['count'])-start
    result = branch['initial'] + (-step if branch['descending'] else step)
    return (word >> 16 & 0x8000) | result


def search_levels(branches, keys):
    """Lay out independent per-depth ROM banks addressed by a binary decision path."""
    levels = [[] for _ in range(14)]
    for branch in branches:
        first = branch['address']
        count = branch['count']
        depth = count.bit_length()
        bounds = [(0,count)]
        for level in range(depth):
            children = []
            for lo,hi in bounds:
                mid = (lo+hi)//2
                levels[level].append(keys[first+mid] if lo < hi else 0xffffffff)
                children.extend(((lo,mid),(min(mid+1,hi),hi)))
            bounds = children
    return levels
