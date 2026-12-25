"""Independent integer RMSNorm/rsqrt candidates; no tensor/RTL dependency.

BF16/FP32 values are IEEE bit encodings. Offline seed construction may use
Decimal sqrt; evaluated rsqrt uses only fixed-width-friendly integer products.
"""
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from functools import lru_cache

from opennpu.isa.numeric import (FP32_QNAN, _round_binary32, bf16_to_fp32_bits,
    fp32_add_bits, fp32_mul_bits, fp32_to_bf16_bits, float_to_fp32_bits,
    round_shift_rne)

EPSILON_SMOLLM2_FP32 = float_to_fp32_bits(1e-5)


@lru_cache(maxsize=4)
def rsqrt_seeds(address_bits=7):
    """2^(bits-1) midpoint bins in each exponent-parity domain [1,2),[2,4)."""
    if address_bits not in (6, 7, 8):
        raise ValueError('seed table address bits must be6/7/8')
    bins=1 << (address_bits-1)
    result=[]
    with localcontext() as context:
        context.prec=90
        for parity in (0,1):
            for index in range(bins):
                midpoint=(Decimal(1)+(Decimal(index)+Decimal('0.5'))/bins)*(1 << parity)
                result.append(int(((1/midpoint.sqrt())*(1 << 30)).to_integral_value(rounding=ROUND_HALF_EVEN)))
    return tuple(result)


def rsqrt_fixed_fp32(bits, address_bits=7, iterations=2):
    """Normalize→Q30 seed→Newton→RNE FP32; special cases explicit.

    Newton: y' = y*(3-z*y*y)/2; round each Q30 intermediate to nearest-even.
    Products fit signed64: z<2^32, y<=2^30, 3-z*y*y≈2 in Q30.
    """
    if not 0 <= bits < (1 << 32) or iterations not in (1,2):
        raise ValueError('invalid rsqrt candidate input')
    magnitude=bits & 0x7fffffff
    if magnitude > 0x7f800000 or (bits >> 31 and magnitude):return FP32_QNAN
    if magnitude == 0:return 0xff800000 if bits >> 31 else 0x7f800000
    if magnitude == 0x7f800000:return 0
    exponent=(bits >> 23) & 255
    fraction=bits & 0x7fffff
    if exponent:
        mantissa=(1 << 23)|fraction
        power=exponent-127
    else:
        leading=fraction.bit_length()-1
        mantissa=fraction << (23-leading)
        power=leading-149
    parity=power & 1
    index=(parity << (address_bits-1)) | ((mantissa & 0x7fffff) >> (24-address_bits))
    z=mantissa << (7+parity)
    y=rsqrt_seeds(address_bits)[index]
    for _ in range(iterations):
        square=round_shift_rne(y*y,30)
        scaled_square=round_shift_rne(z*square,30)
        correction=3*(1 << 30)-scaled_square
        y=round_shift_rne(y*correction,31)
    return _round_binary32(y,-30-((power-parity)//2))


def tree_sum_fp32(values):
    """Balanced adjacent pair tree, right pad to a power of two with +0."""
    values=list(values)
    if not values:return 0
    values += [0]*((1 << (len(values)-1).bit_length())-len(values))
    while len(values)>1:
        values=[fp32_add_bits(values[index],values[index+1]) for index in range(0,len(values),2)]
    return values[0]


def rmsnorm_wide_length(length):
    """Runtime row lengths accepted by the 4096-element, eight-lane RTL."""
    return 1 <= length <= 1024 or (1024 < length <= 4096 and length % 128 == 0)


def sumsq_bf16(values,lanes=8,contexts=6,*,allow_wide=False):
    """Beat balanced tree then round-robin partial sums, final context tree.

    This order is part of the numeric-profile identity, not PyTorch's unspecified
    parallel reduction order. Lane counts are separate fully specified profiles.
    """
    length = len(values)
    supported = 1 <= length <= 1024 or (allow_wide and lanes == 8 and rmsnorm_wide_length(length))
    if lanes not in (8,16,32) or contexts != 6 or not supported:
        raise ValueError('RMSNorm length, lanes or contexts outside the selected numeric profile')
    partial=[0]*contexts
    for beat,start in enumerate(range(0,len(values),lanes)):
        squares=[fp32_mul_bits(bf16_to_fp32_bits(x),bf16_to_fp32_bits(x)) for x in values[start:start+lanes]]
        squares += [0]*(lanes-len(squares))
        partial[beat % contexts]=fp32_add_bits(partial[beat % contexts],tree_sum_fp32(squares))
    return tree_sum_fp32(partial)


def rmsnorm_bf16(values,gamma,lanes=8,inverse_mode='fp32',seed_bits=7,iterations=2,
                 epsilon_bits=EPSILON_SMOLLM2_FP32,*,allow_wide=False):
    """BF16 input/gamma/output; FP32 square/tree/mean/epsilon/inverse.

    fp32 inverse candidate: FP32-RNE(x*inverse)→BF16-RNE, then existing
    BF16×BF16→FP32 gamma multiply→BF16-RNE, matching BF16 Llama RMSNorm's
    explicit cast-before-gamma order. Cheap candidate rounds inverse to BF16.
    """
    if len(values)!=len(gamma) or inverse_mode not in ('fp32','bf16'):
        raise ValueError('invalid RMSNorm shape/mode')
    if not 0 < epsilon_bits < 0x7f800000:
        raise ValueError('epsilon must be positive finite FP32')
    if any(not isinstance(x,int) or not 0 <= x <= 65535 for x in (*values,*gamma)):
        raise ValueError('input andgamma must be BF16 encodings')
    if len(values) > 1024 and (inverse_mode, seed_bits, iterations) != ('fp32', 7, 2):
        raise ValueError('Wide RMSNorm uses the FP32 inverse and Q30 NR2 profile')
    square_sum=sumsq_bf16(values,lanes,allow_wide=allow_wide)
    reciprocal_length=float_to_fp32_bits(1/len(values))
    variance=fp32_mul_bits(square_sum,reciprocal_length)
    argument=fp32_add_bits(variance,epsilon_bits)
    inverse=rsqrt_fixed_fp32(argument,seed_bits,iterations)
    if inverse_mode=='bf16':inverse=bf16_to_fp32_bits(fp32_to_bf16_bits(inverse))
    output=[]
    for x,g in zip(values,gamma):
        normalized=fp32_to_bf16_bits(fp32_mul_bits(bf16_to_fp32_bits(x),inverse))
        output.append(fp32_to_bf16_bits(fp32_mul_bits(bf16_to_fp32_bits(normalized),bf16_to_fp32_bits(g))))
    return tuple(output),dict(sum_squares=square_sum,reciprocal_length=reciprocal_length,mean_square=variance,
                              rsqrt_argument=argument,inverse=inverse)
