"""Aligned column concatenation of live DDR rows using grouped DMA."""

from dataclasses import dataclass, replace

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import dma_rows


@dataclass(frozen=True)
class ColumnConcatOp:
    """Concatenate two or more row-aligned tensors along their column axis."""

    inputs: tuple[str, ...]
    output: object


def lower_column_concat(op, operands, output, *, max_tile_rows, overlap):
    row_bytes = output.row_bytes
    if (len(operands) < 2 or any(v.rows != output.rows or v.row_bytes % 16 for v in operands)
            or sum(v.row_bytes for v in operands) != row_bytes or
            row_bytes > CAPACITY['X0'] or any(output.overlaps(v) for v in operands)):
        raise ValueError('Column concat requires disjoint aligned live rows that fit SRAM')
    height = min(max_tile_rows, CAPACITY['X0'] // row_bytes)
    ordinal = 0
    previous = None
    for first in range(0, output.rows, height):
        group = f'X{ordinal % 2 if overlap else 0}'
        count = min(height, output.rows - first)
        tag = f'{op.output.name}.{first}'
        offset = 0
        commands = []
        for i, ref in enumerate(operands):
            commands.append(dma_rows(f'{tag}.input{i}', group=group, sram=offset,
                            ddr=ref.address+first*ref.pitch, rows=count, row_bytes=ref.row_bytes,
                            sram_pitch=row_bytes, ddr_pitch=ref.pitch))
            offset += ref.row_bytes
        commands.append(dma_rows(f'{tag}.output', group=group, sram=0,
                        ddr=output.address+first*output.pitch, rows=count, row_bytes=row_bytes,
                        sram_pitch=row_bytes, ddr_pitch=output.pitch, store=True))
        for command in commands:
            if previous is not None and not overlap:
                command = replace(command, after=(previous,))
            yield command
            previous = command.name
        ordinal += 1
