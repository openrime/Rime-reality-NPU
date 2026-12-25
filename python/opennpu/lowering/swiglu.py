"""Public SRAM SiLU/SwiGLU descriptor and independent numerical contract."""
from opennpu.isa.numeric import fp32_to_bf16_bits, fp32_mul_bits, bf16_to_fp32_bits
from opennpu.lowering.silu import silu_bf16_oracle

PROFILE = 'opennpu.silu-bf16-realround.mul-bf16.rne.v1'


def swiglu_descriptor(*, count, gate, up, output, input_fp32=True, gated=True,
                       tag=1, capacity=131072):
    values = (count, gate, up, output, tag)
    if any(type(v) is not int or v < 0 or v >= 1 << 32 for v in values) or tag > 65535:
        raise ValueError('Unsigned physical fields and 16bit tag required')
    if type(input_fp32) is not bool or type(gated) is not bool:
        raise ValueError('Explicit input conversion and gating mode required')
    if count:
        read_bytes = (count * (4 if input_fp32 else 2) + 15) // 16 * 16
        out_bytes = (count * 2 + 15) // 16 * 16
        reads = [(gate, gate + read_bytes)] + ([(up, up + read_bytes)] if gated else [])
        if output % 16 or any(a % 16 for a, _ in reads):
            raise ValueError('Aligned contiguous SRAM views required')
        if output + out_bytes > capacity or any(b > capacity for _, b in reads):
            raise ValueError('SRAM view exceeds physical capacity')
        if any(output < b and a < output + out_bytes for a, b in reads):
            raise ValueError('Output overlaps an input; no inplace profile')
    return [0x4e315331, 1, 6, tag, count, gate, up, output,
            int(input_fp32) | int(gated) << 1, 1] + [0] * 6


def swiglu_reference(gate, up, *, input_fp32=True):
    if len(gate) != len(up):
        raise ValueError('Elementwise gate/up length mismatch')
    result = []
    for g, u in zip(gate, up):
        g, u = int(g), int(u)
        if input_fp32:
            g, u = fp32_to_bf16_bits(g), fp32_to_bf16_bits(u)
        activated = silu_bf16_oracle(g)
        result.append(fp32_to_bf16_bits(fp32_mul_bits(
            bf16_to_fp32_bits(activated), bf16_to_fp32_bits(u))))
    return result
