"""FP32 RMSNorm mode of the grouped COMP row engine."""

from opennpu.scheduler.engine_graph import Engine, Span, TileCommand
from opennpu.lowering.matmul import align


PROFILE = 'opennpu.rmsnorm.fp32-tree8-context6-q30nr2.post-gamma.v1'


def fp32_rmsnorm_rows(name, *, group, rows, length, x, gamma, y, x_stride, y_stride,
                       epsilon_bits, bf16=False):
    if (group not in ('X0', 'X1') or not 1 <= rows <= 65535 or not 1 <= length <= 4096
            or not 0 < epsilon_bits < 0x7f800000 or (bf16 and length % 8)):
        raise ValueError('Invalid FP32 RMSNorm geometry or epsilon')
    in_width = align(4*length, 16)
    out_width = align((2 if bf16 else 4)*length, 16)
    if (x_stride % 16 or y_stride % 16 or not in_width <= x_stride < 1<<20
            or not out_width <= y_stride < 1<<20 or (x | gamma | y) % 16):
        raise ValueError('FP32 RMSNorm requires aligned physical row spans')
    reads = (Span(group,x,x+(rows-1)*x_stride+in_width), Span(group,gamma,gamma+in_width))
    result = Span(group,y,y+(rows-1)*y_stride+out_width)
    if any(v.start < result.end and result.start < v.end for v in reads):
        raise ValueError('FP32 RMSNorm output aliases an input')
    flags = 4 | int(group == 'X1') | (int(bf16) << 1)
    return TileCommand(name,Engine.COMP,
                       (16,flags,rows,length,x,gamma,y,x_stride,y_stride,0,epsilon_bits),
                       reads,(result,))
