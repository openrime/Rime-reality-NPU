"""Bitwise BF16 matrix transpose through the grouped pack and DMA engines."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import dma_rows, pack_attention_operand

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class MatrixTransposeOp:
    """Transpose two beat-aligned BF16 matrix axes."""

    inputs: tuple[str]
    output: 'Tensor'


def lower_transpose(op, source, output, *, overlap, dense=False):
    rows, columns = source.rows, source.row_bytes // 2
    # A single N16 tile writes 32 consecutive bytes per K column. The
    # packed-B order then equals the raw transpose for this source strip.
    stripe = 16
    max_columns = min(4096, min(CAPACITY.values()) // (2 * stripe))
    destinations = output, source
    if (rows % stripe or columns % 16 or output.rows != columns
            or output.row_bytes != 2 * rows or destinations[0].overlaps(destinations[1])):
        raise ValueError('Transpose needs separate BF16 matrices aligned to 16 elements on each axis')
    if (dense and rows <= 4096 and columns <= 4096
            and 2 * rows * columns <= min(CAPACITY.values())):
        tag = op.output.name
        yield dma_rows(tag+'.load', group='X0', sram=0, rows=rows, ddr=source.address,
                       row_bytes=2*columns, sram_pitch=2*columns, ddr_pitch=source.pitch)
        command = pack_attention_operand(tag+'.transpose', source_group='X0', target_group='W0',
                                         tokens=rows, padded_tokens=rows, channels=columns,
                                         source=0, target=0, source_stride=2*columns, transpose=True)
        yield replace(command, payload=(command.payload[0], command.payload[1] | 8, *command.payload[2:]))
        yield dma_rows(tag+'.store', group='W0', sram=0, rows=columns, ddr=output.address,
                       row_bytes=2*rows, sram_pitch=2*rows, ddr_pitch=output.pitch, store=True)
        return
    for block, start in enumerate(range(0, rows, stripe)):
        x = f'X{block % 2 if overlap else 0}'
        w = f'W{block % 2 if overlap else 0}'
        for column in range(0, columns, max_columns):
            width = min(max_columns, columns - column)
            tag = f'{op.output.name}.{start}.{column}'
            yield dma_rows(tag+'.load', group=x, sram=0, rows=stripe,
                           ddr=source.address + start * source.pitch + 2 * column,
                           row_bytes=2*width, sram_pitch=2*width, ddr_pitch=source.pitch)
            yield pack_attention_operand(tag+'.transpose', source_group=x, target_group=w,
                                         tokens=stripe, padded_tokens=stripe, channels=width,
                                         source=0, target=0, source_stride=2*width, transpose=True)
            yield dma_rows(tag+'.store', group=w, sram=0, rows=width,
                           ddr=output.address + column * output.pitch + 2 * start,
                           row_bytes=2*stripe, sram_pitch=2*stripe, ddr_pitch=output.pitch,
                           store=True)
