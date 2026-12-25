"""Math-only shared nonpositive exp candidate; integer range reduction.

This is a separate proposedSFU profile, not used by the acceptedSiLU code map.
"""
from decimal import Decimal,ROUND_HALF_EVEN,localcontext
from functools import lru_cache

from opennpu.isa.numeric import _round_binary32,round_shift_rne

LOG2E_Q30=1549082005
LN2_Q30=744261118
HALF_LN2_SQUARED_Q30=257941248
SIXTH_LN2_CUBED_Q30=59597083


@lru_cache(maxsize=1)
def exp2_seeds():
    with localcontext() as context:
        context.prec=80;two=Decimal(2)
        return tuple(int((two**(-Decimal(i)/64)*(1<<30)).to_integral_value(rounding=ROUND_HALF_EVEN)) for i in range(65))


def exp_negative_bf16(bits,mode='linear'):
    """BF16 input x<=0, FP32 output; candidate mode64binlinear/cubic."""
    if mode not in ('linear','cubic'):raise ValueError('unknownexp candidate')
    mag=bits&32767
    if mag>0x7f80:return 0x7fc00000
    if mag==0:return 0x3f800000
    if not bits>>15:raise ValueError('nonpositive input required')
    if mag==0x7f80 or mag>=0x42d0:return 0
    exponent=(mag>>7)-127;mantissa=128+(mag&127)
    a=round_shift_rne(mantissa,7-exponent-24)
    reduced=round_shift_rne(a*LOG2E_Q30,30) # a*log2e inQ24
    power=reduced>>24;fraction=(reduced&((1<<24)-1))<<6 # Q30
    index=fraction>>24;remainder=fraction&((1<<24)-1)
    table=exp2_seeds();base=table[index]
    if mode=='linear':
        mantissa_out=base+round_shift_rne((table[index+1]-base)*remainder,24)
    else:
        square=round_shift_rne(remainder*remainder,30)
        cube=round_shift_rne(square*remainder,30)
        polynomial=(1<<30)-round_shift_rne(LN2_Q30*remainder,30)+round_shift_rne(HALF_LN2_SQUARED_Q30*square,30)-round_shift_rne(SIXTH_LN2_CUBED_Q30*cube,30)
        mantissa_out=round_shift_rne(base*polynomial,30)
    return _round_binary32(mantissa_out,-30-power)


def exp_fp32(bits):
    """FullsignedFP32 math candidate using same64bin cubic andQ24reduce.

    This is an explicitly approximate exp, not a correctlyrounded libm claim.
    Preserve gradualunderflow in outputpacking; +Inf→Inf,-Inf→0,NaN→qNaN.
    """
    sign=bits>>31;mag=bits&0x7fffffff
    if mag>0x7f800000:return 0x7fc00000
    if mag==0:return 0x3f800000
    if mag==0x7f800000:return 0 if sign else 0x7f800000
    if sign and mag>=0x42d00000:return 0 # exp(-104) roundszero
    if not sign and mag>=0x42b20000:return 0x7f800000 # exp(89) overflows
    exponent=(mag>>23)-127;mantissa=(mag&0x7fffff)|(1<<23)
    if mag>>23==0:
        exponent=-126;mantissa=mag&0x7fffff
    a=round_shift_rne(mantissa,-exponent-1) # Q24=mantissa*2^(exponent-23+24)
    magnitude_reduced=round_shift_rne(a*LOG2E_Q30,30)
    reduced=magnitude_reduced if sign else -magnitude_reduced
    power=reduced>>24;fraction=(reduced&((1<<24)-1))<<6
    index=fraction>>24;remainder=fraction&((1<<24)-1)
    cube=round_shift_rne(SIXTH_LN2_CUBED_Q30*remainder,30)
    square=round_shift_rne((HALF_LN2_SQUARED_Q30-cube)*remainder,30)
    linear=round_shift_rne((LN2_Q30-square)*remainder,30)
    polynomial=(1<<30)-linear
    normalized=round_shift_rne(exp2_seeds()[index]*polynomial,30)
    return _round_binary32(normalized,-30-power)
