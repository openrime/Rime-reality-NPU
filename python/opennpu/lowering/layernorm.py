"""Explicit FP32 two-pass LayerNorm profile independent of Torch and RTL."""
from opennpu.isa.numeric import fp32_add_bits,fp32_mul_bits,float_to_fp32_bits
from opennpu.lowering.rmsnorm import rsqrt_fixed_fp32,tree_sum_fp32
PROFILE='opennpu.layernorm.fp32-centered-tree8-context6-nr2-affine.v1'
def reduce_fp32(values):
 values=list(values)
 if not 1<=len(values)<=1024:raise ValueError('LayerNorm length1..1024 required')
 partial=[0]*6
 for beat,start in enumerate(range(0,len(values),8)):
  chunk=values[start:start+8]+[0]*max(0,8-len(values[start:start+8]))
  partial[beat%6]=fp32_add_bits(partial[beat%6],tree_sum_fp32(chunk))
 return tree_sum_fp32(partial)
def layernorm_fp32(values,gamma,beta,*,epsilon_bits=0x358637bd):
 values,gamma,beta=[list(map(int,a)) for a in (values,gamma,beta)]
 if not 1<=len(values)<=1024 or len(gamma)!=len(values) or len(beta)!=len(values):raise ValueError('MatchingFP32vectors length1..1024 required')
 if any(not 0<=v<1<<32 for a in (values,gamma,beta) for v in a):raise ValueError('Unsigned32 FP32encodings required')
 if epsilon_bits>>31 or not 0<epsilon_bits<0x7f800000:raise ValueError('PositivefiniteFP32epsilon required')
 recip=float_to_fp32_bits(1/len(values));total=reduce_fp32(values);mean=fp32_mul_bits(total,recip)
 centered=[fp32_add_bits(x,mean^0x80000000) for x in values]
 squares=[fp32_mul_bits(x,x) for x in centered];square_sum=reduce_fp32(squares)
 variance=fp32_mul_bits(square_sum,recip);argument=fp32_add_bits(variance,epsilon_bits);inverse=rsqrt_fixed_fp32(argument,7,2)
 output=[fp32_add_bits(fp32_mul_bits(fp32_mul_bits(x,inverse),g),b) for x,g,b in zip(centered,gamma,beta)]
 return tuple(output),{'sum':total,'mean':mean,'centered_sumsq':square_sum,'variance':variance,'epsilon_argument':argument,'inverse':inverse,'reciprocal_length':recip}
