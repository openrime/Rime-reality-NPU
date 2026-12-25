"""Explicit scalar FP32 row-softmax profile; independent arithmetic reference."""
from opennpu.lowering.exp import exp_fp32
from opennpu.isa.numeric import fp32_add_bits,fp32_mul_bits,fp32_bits_to_float


def reciprocal_sum_fp32(bits):
    """Correct RNE reciprocal for the normal softmax-sum range [1,1024]."""
    if not 0x3f800000<=bits<=0x44800000:return 0x7fc00000
    mantissa=(1<<23)|(bits&0x7fffff)
    quotient,remainder=divmod(1<<47,mantissa)
    quotient+=2*remainder>mantissa or (2*remainder==mantissa and quotient&1)
    exponent=(bits>>23)-127
    if quotient==(1<<24):return (127-exponent)<<23
    return ((126-exponent)<<23)|(quotient&0x7fffff)


def softmax_row_fp32(scores,active=None):
    scores=list(scores);active=[True]*len(scores) if active is None else list(active)
    if not 1<=len(scores)<=1024 or len(active)!=len(scores):raise ValueError('invalid row shape')
    selected=[b for b,a in zip(scores,active) if a]
    if not selected:return [0]*len(scores)
    poison=any(b&0x7fffffff>0x7f800000 or b==0x7f800000 for b in selected)
    if poison or all(b==0xff800000 for b in selected):return [0x7fc00000 if a else 0 for a in active]
    maximum=max(selected,key=fp32_bits_to_float)
    values=[exp_fp32(fp32_add_bits(b,maximum^0x80000000)) if a else 0 for b,a in zip(scores,active)]
    total=0
    for value in values:total=fp32_add_bits(total,value)
    reciprocal=reciprocal_sum_fp32(total)
    return [fp32_mul_bits(value,reciprocal) if a else 0 for value,a in zip(values,active)]
