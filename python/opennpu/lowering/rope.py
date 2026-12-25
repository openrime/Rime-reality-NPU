"""Half-split RoPE element pairs with separate FP32 multiplies and adds."""
from opennpu.isa.numeric import fp32_mul_bits, fp32_add_bits

PROFILE = 'opennpu.fp32.rope-half-pair-nonfma-rne-bf16cast.v1'


def rope_pair_fp32(first,second,cosine,sine,keep=3):
    """Half-layout (j,j+32), separate RNE multiplies then RNE adds, output mask."""
    y0=fp32_add_bits(fp32_mul_bits(first,cosine),fp32_mul_bits(second^0x80000000,sine))
    y1=fp32_add_bits(fp32_mul_bits(second,cosine),fp32_mul_bits(first,sine))
    return (y0 if keep&1 else 0,y1 if keep&2 else 0)
