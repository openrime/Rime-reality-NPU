"""BF16 SiLU candidates, independent integer interpolation and gating.

Compact positive-magnitude function f(a)=a/(1+exp(a)); SiLU(a)=a-f(a),
SiLU(-a)=-f(a). Runtime is integer interpolation/packing, no hostexp.
"""
from decimal import Decimal,ROUND_HALF_EVEN,localcontext
from functools import lru_cache
import math

from opennpu.isa.numeric import (_round_binary32,bf16_to_fp32_bits,fp32_bits_to_float,
    fp32_mul_bits,fp32_to_bf16_bits,round_shift_rne)

LOW=0x3b80  # 2^-8
HIGH=0x4100 # 8; positive SiLU rounds to x beyond here
TAIL_END=0x42c4 # 98; outputs already underflow to zero beyond here


def value(bits):return fp32_bits_to_float(bf16_to_fp32_bits(bits))


def silu_bf16_oracle(bits):
    """StableFP64 real-function oracle with analytic tiny/subnormal rounding.

    +Inf->+Inf, -Inf/NaN->canonicalNaN, signedzero preserved. Tiny BF16
    subnormal halfway cases round realSiLU toward +Inf due positive x² term;
    this intentionally differs from kernels rounding sigmoid toFP32 exactly.5.
    """
    sign=bits>>15;mag=bits&32767
    if mag>0x7f80 or bits==0xff80:return 0x7fc0
    if mag==0x7f80 or mag==0:return bits
    if mag<LOW:
        if mag<0x100:
            magnitude=(mag//2) if sign else ((mag+1)//2)
            return (sign<<15)|magnitude
        return (sign<<15)|(mag-0x80)
    x=value(bits)
    if x>=8:return bits
    if x<=-98:return 0x8000
    result=x/(1+math.exp(-x)) if x>=0 else x*math.exp(x)/(1+math.exp(x))
    # binary64 evaluation cannot recover subnormal halfway perturbations; those
    # have been handled analytically above before normal stable calculation.
    import struct
    fp32=struct.unpack('<I',struct.pack('<f',result))[0]
    return fp32_to_bf16_bits(fp32)


@lru_cache(maxsize=4)
def central_table(step_bits=2):
    if step_bits not in (0,1,2,3):raise ValueError('stepbits0..3')
    result=[]
    with localcontext() as context:
        context.prec=80
        for bits in range(LOW,HIGH+1,1<<step_bits):
            x=Decimal.from_float(value(bits));negative_magnitude=x/(1+x.exp())
            result.append(int((negative_magnitude*(1<<30)).to_integral_value(rounding=ROUND_HALF_EVEN)))
    return tuple(result)


@lru_cache(maxsize=1)
def negative_tail_table():
    return tuple(silu_bf16_oracle(0x8000|bits) for bits in range(HIGH,TAIL_END+1))


def silu_bf16_pwl(bits,step_bits=2):
    if type(bits) is not int or not 0<=bits<=65535:raise ValueError('BF16 encoding required')
    sign=bits>>15;mag=bits&32767
    if mag>0x7f80 or bits==0xff80:return 0x7fc0
    if mag==0x7f80 or mag==0:return bits
    if mag<LOW:return silu_bf16_oracle(bits)
    if mag>=HIGH:
        if not sign:return bits
        return negative_tail_table()[mag-HIGH] if mag<=TAIL_END else 0x8000
    index=(mag-LOW)>>step_bits;fraction=(mag-LOW)&((1<<step_bits)-1)
    table=central_table(step_bits);base=table[index];delta=table[index+1]-base
    f=base+round_shift_rne(delta*fraction,step_bits)
    if sign:fixed=-f
    else:
        exponent=(mag>>7)-127;mantissa=128+(mag&127)
        x=mantissa << (exponent+23) # Q30: mantissa*2^(exponent-7+30)
        fixed=x-f
    return fp32_to_bf16_bits(_round_binary32(fixed,-30,sign))


def swiglu_bf16(gate,up,step_bits=2):
    """Selectedprofile: approximateSiLU BF16 round, then BF16multiply andRNE."""
    activated=silu_bf16_pwl(gate,step_bits)
    return fp32_to_bf16_bits(fp32_mul_bits(bf16_to_fp32_bits(activated),bf16_to_fp32_bits(up)))


@lru_cache(maxsize=1)
def exact_corrections():
    """Full-domain static function corrections, never model/input fitting."""
    return {bits:silu_bf16_oracle(bits) for sign in (0,1) for magnitude in range(LOW,HIGH)
            if silu_bf16_pwl(bits:=magnitude|(sign<<15),2)!=silu_bf16_oracle(bits)}


def silu_bf16_compact(bits):
    return exact_corrections().get(bits,silu_bf16_pwl(bits,2))


def swiglu_bf16_compact(gate,up):
    return fp32_to_bf16_bits(fp32_mul_bits(bf16_to_fp32_bits(silu_bf16_compact(gate)),bf16_to_fp32_bits(up)))
