"""New FP32 max/exp/tree8-context6/exact reciprocal Softmax contract."""
from opennpu.isa.numeric import fp32_add_bits as add, fp32_mul_bits as mul, fp32_bits_to_float
from opennpu.lowering.exp import exp_fp32
from opennpu.lowering.softmax import reciprocal_sum_fp32
from opennpu.lowering.layernorm import reduce_fp32
PROFILE='opennpu.softmax.fp32-max-expq24-tree8context6-reciprne.nonfma.v1'
def long_softmax_fp32(values,active=None):
 values=list(map(int,values));active=[True]*len(values)if active is None else list(map(bool,active))
 if not 1<=len(values)<=1024 or len(active)!=len(values)or any(not 0<=v<1<<32 for v in values):raise ValueError('FP32 length1..1024 and matched masks required')
 selected=[v for v,a in zip(values,active)if a]
 poison=any((v&0x7fffffff)>0x7f800000 or v==0x7f800000 for v in selected)
 maximum=max(selected,key=lambda v:(fp32_bits_to_float(v),v==0))if selected and not poison else 0xff800000
 bypass=not selected or poison or maximum==0xff800000
 if bypass:return tuple(0x7fc00000 if a and selected else 0 for a in active),{'maximum':maximum,'sum':0,'inverse':0,'poison':bool(selected),'active_count':len(selected)}
 exps=[exp_fp32(add(v,maximum^0x80000000))if a else 0 for v,a in zip(values,active)]
 assert all(0<=e<=0x3f800000 for e in exps)
 total=reduce_fp32(exps);assert 0x3f800000<=total<=0x44800000
 inv=reciprocal_sum_fp32(total)
 return tuple(mul(e,inv)if a else 0 for e,a in zip(exps,active)),{'maximum':maximum,'sum':total,'inverse':inv,'poison':False,'active_count':len(selected)}
