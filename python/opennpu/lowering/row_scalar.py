"""Use one FP32 metadata word per row as an operand of grouped COMP."""

from dataclasses import replace

from opennpu.scheduler.engine_graph import Span
from opennpu.isa.commands import broadcast_bias


def multiply_row_scalar(name, *, group, rows, width, source, scalar, lane,
                        output, scalar_stride, bf16=False):
    if not (1 <= width <= 512 and width % 8 == 0 and 0 <= lane < 4
            and 16 <= scalar_stride < 1<<20 and scalar_stride % 16 == 0):
        raise ValueError('Invalid grouped row scalar geometry')
    # Validate the ordinary arithmetic geometry without treating the scalar
    # as a full vector, then substitute its physical 128-bit read lease.
    cmd = broadcast_bias(name,group=group,rows=rows,columns=width,a=source,bias=source,c=output,
                         a_stride=4*width,c_stride=(2 if bf16 else 4)*width,
                         bf16=bf16,multiply=True)
    span = Span(group,scalar,scalar+(rows-1)*scalar_stride+16)
    out, = cmd.writes
    if scalar % 16 or span.start < out.end and out.start < span.end:
        raise ValueError('Grouped scalar is unaligned or aliases its result')
    op,flags,m,n,a,_,c,astride,cstride,_ = cmd.payload
    return replace(cmd,payload=(op,flags|32|(lane<<6),m,n,a,scalar,c,astride,cstride,scalar_stride),
                   reads=(cmd.reads[0],span))
