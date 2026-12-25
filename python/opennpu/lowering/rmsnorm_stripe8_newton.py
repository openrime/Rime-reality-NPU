"""Exact numeric profile of composed FP32-Newton BF16 RMSNorm."""

from opennpu.lowering.groupnorm import reciprocal_rne
from opennpu.isa.numeric import bf16_to_fp32_bits, fp32_add_bits, fp32_mul_bits, fp32_to_bf16_bits


PROFILE = 'opennpu.rmsnorm.bf16-stripe8.fp32-newton24.pre-gamma.v1'
ITERATIONS = 24
ONE = 0x3f800000
NEGATIVE_HALF = 0xbf000000
THREE_HALVES = 0x3fc00000


def inverse_sequence(argument):
    """FP32 states of the archived recurrence, starting from positive one."""
    factor = fp32_mul_bits(argument, NEGATIVE_HALF)
    inverse = ONE
    sequence = []
    for _ in range(ITERATIONS):
        correction = fp32_add_bits(fp32_mul_bits(fp32_mul_bits(factor, inverse), inverse), THREE_HALVES)
        inverse = fp32_mul_bits(inverse, correction)
        sequence.append(inverse)
    return tuple(sequence)


def reference(values, gamma, *, epsilon_bits):
    """Return BF16 output and the FP32 scalar sequence in execution order."""
    width = len(values)
    if not 8 <= width <= 4096 or width % 8 or len(gamma) != width:
        raise ValueError('Expected matching BF16 rows with a width divisible by eight')
    if type(epsilon_bits) is not int or not 0 < epsilon_bits < 0x7f800000:
        raise ValueError('Expected positive finite FP32 epsilon')

    samples = tuple(bf16_to_fp32_bits(int(word)) for word in values)
    stripes = [0] * 8
    for index, value in enumerate(samples):
        lane = index % len(stripes)
        stripes[lane] = fp32_add_bits(fp32_mul_bits(value, value), stripes[lane])
    squares = stripes.copy()
    while len(stripes) > 1:
        stripes = [fp32_add_bits(a, b) for a, b in zip(stripes[::2], stripes[1::2], strict=True)]
    mean = fp32_mul_bits(stripes[0], reciprocal_rne(width))
    argument = fp32_add_bits(mean, epsilon_bits)
    sequence = inverse_sequence(argument)
    inverse = sequence[-1]
    normalized = (fp32_to_bf16_bits(fp32_mul_bits(value, inverse)) for value in samples)
    output = tuple(fp32_to_bf16_bits(fp32_mul_bits(bf16_to_fp32_bits(x), bf16_to_fp32_bits(int(g))))
                   for x, g in zip(normalized, gamma, strict=True))
    return output, dict(stripes=squares, square_sum=stripes[0], mean=mean, argument=argument,
                        inverse_iterations=sequence)
