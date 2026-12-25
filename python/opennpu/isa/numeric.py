"""Executable OpenNPU P1 numeric contracts, independent of tensor libraries and RTL.

Bit arguments/results are unsigned IEEE encodings. Arithmetic canonicalizes NaN,
preserves gradual underflow, and uses round to nearest, ties to even (RNE).
"""

import struct

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
FP32_QNAN = 0x7FC00000


def round_shift_rne(value: int, shift: int) -> int:
    """Round signed integer / 2**shift; negative shift means exact left shift."""
    if shift <= 0:
        return value << -shift
    magnitude = abs(value)
    quotient, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    quotient += remainder > halfway or (remainder == halfway and quotient & 1)
    return -quotient if value < 0 else quotient


def saturate(value: int, bits: int, signed: bool = True) -> int:
    if bits < 1:
        raise ValueError("bits must be positive")
    low = -(1 << (bits - 1)) if signed else 0
    high = (1 << (bits - int(signed))) - 1
    return min(high, max(low, value))


def int8_accumulator_bounds(k: int, initial: int = 0) -> tuple[int, int]:
    """Independent signed INT8 operands; bounds apply before any requantization."""
    if k < 0:
        raise ValueError("negative reduction length")
    return initial - 16256 * k, initial + 16384 * k


def int8_dot_int32(a, b, initial: int = 0) -> int:
    """Increasing k, exact INT8 products; reject any overflowing INT32 partial sum."""
    if not INT32_MIN <= initial <= INT32_MAX:
        raise OverflowError("initial accumulator is outside INT32")
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("reduction lengths differ")
    acc = initial
    for x, y in zip(a, b):
        if not isinstance(x, int) or not isinstance(y, int) or not (-128 <= x <= 127 and -128 <= y <= 127):
            raise ValueError("operands must be signed INT8 integers")
        acc += x * y
        if not INT32_MIN <= acc <= INT32_MAX:
            raise OverflowError("INT32 partial sum overflow; use wider accumulation or split reduction")
    return acc


def requantize_int32(value: int, multiplier: int, shift: int, zero_point: int = 0,
                     output_bits: int = 8, signed: bool = True) -> int:
    """Exact wide product, RNE shift, add output zero point, then saturate once.

    Multiplier/shift represent an offline-selected scale; no float approximation
    is hidden in this routine. The wide product is not an INT32 multiply.
    """
    if not INT32_MIN <= value <= INT32_MAX:
        raise OverflowError("input accumulator is outside INT32")
    if multiplier < 0:
        raise ValueError("scale multiplier must be nonnegative")
    return saturate(round_shift_rne(value * multiplier, shift) + zero_point,
                    output_bits, signed)


def float_to_fp32_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def fp32_bits_to_float(bits: int) -> float:
    _check_bits(bits, 32)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _check_bits(bits: int, width: int):
    if not isinstance(bits, int) or not 0 <= bits < 1 << width:
        raise ValueError(f"expected unsigned {width}-bit encoding")


def fp32_to_bf16_bits(bits: int) -> int:
    """FP32 -> BF16 RNE, canonical +quiet NaN, signed Inf/zero, no FTZ."""
    _check_bits(bits, 32)
    if (bits & 0x7F800000) == 0x7F800000 and bits & 0x007FFFFF:
        return 0x7FC0
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def bf16_to_fp32_bits(bits: int) -> int:
    """Exact expansion of all BF16 encodings, including NaN payloads."""
    _check_bits(bits, 16)
    return bits << 16


def _is_nan(bits):
    return bits & 0x7FFFFFFF > 0x7F800000


def _finite_parts(bits):
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    return (-1 if bits >> 31 else 1), (mantissa | (1 << 23) if exponent else mantissa), (exponent - 150 if exponent else -149)


def _round_binary32(integer: int, exponent: int, zero_sign: int = 0) -> int:
    """Round exact integer * 2**exponent to binary32 using integer arithmetic."""
    if integer == 0:
        return zero_sign << 31
    sign = int(integer < 0)
    magnitude = abs(integer)
    top_exponent = magnitude.bit_length() - 1 + exponent
    if top_exponent < -126:
        rounded = round_shift_rne(magnitude, -149 - exponent)
        return (sign << 31) | rounded  # rounding may produce minimum normal
    rounded = round_shift_rne(magnitude, magnitude.bit_length() - 24)
    if rounded == 1 << 24:
        rounded >>= 1
        top_exponent += 1
    if top_exponent > 127:
        return (sign << 31) | 0x7F800000
    return (sign << 31) | ((top_exponent + 127) << 23) | (rounded & 0x7FFFFF)


def fp32_add_bits(a: int, b: int) -> int:
    """Correctly rounded non-fused binary32 addition, independent of host FPU."""
    _check_bits(a, 32)
    _check_bits(b, 32)
    if _is_nan(a) or _is_nan(b):
        return FP32_QNAN
    if (a & 0x7FFFFFFF) == 0x7F800000:
        return FP32_QNAN if (a ^ b) == 0x80000000 else a
    if (b & 0x7FFFFFFF) == 0x7F800000:
        return b
    sa, ma, ea = _finite_parts(a)
    sb, mb, eb = _finite_parts(b)
    exponent = min(ea, eb)
    exact = sa * (ma << (ea - exponent)) + sb * (mb << (eb - exponent))
    return _round_binary32(exact, exponent, (a & b) >> 31)


def fp32_mul_bits(a: int, b: int) -> int:
    """Correctly rounded binary32 multiply, no FTZ, canonical invalid NaN."""
    _check_bits(a, 32)
    _check_bits(b, 32)
    sign = (a ^ b) >> 31
    aa, bb = a & 0x7FFFFFFF, b & 0x7FFFFFFF
    if _is_nan(a) or _is_nan(b):
        return FP32_QNAN
    if aa == 0x7F800000 or bb == 0x7F800000:
        return FP32_QNAN if aa == 0 or bb == 0 else (sign << 31) | 0x7F800000
    sa, ma, ea = _finite_parts(a)
    sb, mb, eb = _finite_parts(b)
    return _round_binary32(sa * sb * ma * mb, ea + eb, sign)


def bf16_dot_fp32_bits(a, b, initial: int = 0) -> int:
    """Increasing k: FP32-RNE(product), then FP32-RNE(add); no FMA/tree.

    Inputs are BF16 encodings; initial/result are FP32 encodings. Tile boundaries
    retain the same FP32 accumulator and do not change this order.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("reduction lengths differ")
    _check_bits(initial, 32)
    acc = initial
    for x, y in zip(a, b):
        product = fp32_mul_bits(bf16_to_fp32_bits(x), bf16_to_fp32_bits(y))
        acc = fp32_add_bits(acc, product)
    return acc
