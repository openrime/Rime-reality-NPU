"""New explicit FP32 stable activation profiles, separate from frozen BF16 SiLU."""
from opennpu.isa.numeric import fp32_add_bits as add, fp32_mul_bits as mul
from opennpu.lowering.exp import exp_fp32
from opennpu.lowering.softmax import reciprocal_sum_fp32

PROFILE = 'opennpu.activation.fp32-stable-logistic-expq24-reciprne.nonfma.v1'
MODES = ('silu', 'quickgelu', 'gelu_tanh')


def stable_activation_fp32(x, mode):
    if not isinstance(x, int) or not 0 <= x < 1 << 32 or mode not in range(3):
        raise ValueError('unsigned FP32 bits and activation mode0..2 required')
    if mode == 0:
        t = x
    elif mode == 1:
        t = mul(x, 0x3fd9db23)
    else:
        t = mul(add(x, mul(mul(mul(x, x), x), 0x3d372713)), 0x3fcc422a)
    u = exp_fp32((t & 0x7fffffff) | 0x80000000)
    d = add(0x3f800000, u)
    r = reciprocal_sum_fp32(d)
    gate = mul(u, r) if t >> 31 else r
    y = mul(x, gate)
    return y, {'t': t, 'u': u, 'd': d, 'r': r, 'gate': gate}
