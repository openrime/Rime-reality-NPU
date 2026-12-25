"""Independent Tree8 six-context OP19 oracle used only for expected host outputs."""
import numpy as np
from opennpu.lowering.groupnorm import reciprocal_rne
from opennpu.isa.numeric import fp32_add_bits as add, fp32_mul_bits as mul
from opennpu.lowering.rmsnorm import tree_sum_fp32, rsqrt_fixed_fp32


def groupnorm_reference(words, gamma, beta, groups, epsilon):
    channels, spatial = words.shape
    per_group = channels // groups
    shape = (channels, spatial)
    result = np.empty(shape, dtype='<u4')
    gamma, beta = gamma.reshape(-1).tolist(), beta.reshape(-1).tolist()

    def reduce_words(values):
        partial = [0] * 6
        for beat, start in enumerate(range(0, len(values), 8)):
            lanes = values[start:start+8]
            chunk = tree_sum_fp32(lanes + [0] * (8-len(lanes)))
            partial[beat % 6] = add(partial[beat % 6], chunk)
        return tree_sum_fp32(partial)

    for channel in range(0, channels, per_group):
        vals = words[channel:channel+per_group].ravel().tolist()
        reciprocal = reciprocal_rne(len(vals))
        mean = mul(reduce_words(vals), reciprocal)
        centered = [add(x, mean ^ 0x80000000) for x in vals]
        variance = mul(reduce_words([mul(x,x) for x in centered]),reciprocal)
        inv = rsqrt_fixed_fp32(add(variance, epsilon), 7, 2)
        out = [add(mul(mul(x, inv), gamma[channel+i//spatial]), beta[channel+i//spatial])
               for i,x in enumerate(centered)]
        result[channel:channel+per_group] = np.array(out, dtype='<u4').reshape(per_group,spatial)
    return result
