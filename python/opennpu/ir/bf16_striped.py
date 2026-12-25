"""Eight K-stripe BF16/FP32 non-FMA reduction profile, independent integer IEEE reference."""
from opennpu.isa.numeric import fp32_mul_bits,fp32_add_bits,bf16_to_fp32_bits
PROFILE='opennpu.bf16-fp32.kstripe8-balanced.nonfma.rne.v1'

def striped_dot(a,b):
    a=list(a);b=list(b)
    if len(a)!=len(b):raise ValueError('K mismatch')
    partial=[0]*8
    for k,(x,y) in enumerate(zip(a,b)):
        if not 0<=int(x)<65536 or not 0<=int(y)<65536:raise ValueError('BF16 bit encoding required')
        product=fp32_mul_bits(bf16_to_fp32_bits(int(x)),bf16_to_fp32_bits(int(y)))
        partial[k%8]=fp32_add_bits(product,partial[k%8])
    while len(partial)>1:
        partial=[fp32_add_bits(partial[i],partial[i+1]) for i in range(0,len(partial),2)]
    return partial[0]
