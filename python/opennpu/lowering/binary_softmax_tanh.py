"""The exact BF16 terminal transform derived from two-column FP32 Softmax."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import activation_rows, dma_rows

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class BinarySoftmaxTanhOp:
    """BF16_RNE(2 * Softmax_FP32([0, FP32(2 * x)])[1] - 1)."""

    inputs: tuple[str]
    output: 'Tensor'


def lower_binary_softmax_tanh(op, source, output, *, overlap):
    row_bytes = source.row_bytes
    columns = row_bytes // 2
    height = min(12288 // columns, CAPACITY['X0'] // (2 * row_bytes))
    if not height or source.overlaps(output):
        raise ValueError('Binary Softmax tanh requires disjoint rows that fit grouped COMP')
    previous = None
    pending_store = None
    for tile, first in enumerate(range(0, source.rows, height)):
        rows = min(height, source.rows - first)
        group = f'X{tile % 2 if overlap else 0}'
        local_output = rows * row_bytes
        tag = f'{op.output.name}.{first}'
        commands = (
            dma_rows(tag+'.load',group=group,sram=0,ddr=source.address+first*source.pitch,
                     rows=rows,row_bytes=row_bytes,sram_pitch=row_bytes,ddr_pitch=source.pitch),
            activation_rows(tag+'.tanh',group=group,rows=rows,length=columns,x=0,y=local_output,
                            x_stride=row_bytes,y_stride=row_bytes,mode=3,bf16=True),
            dma_rows(tag+'.store',group=group,sram=local_output,ddr=output.address+first*output.pitch,
                     rows=rows,row_bytes=row_bytes,sram_pitch=row_bytes,ddr_pitch=output.pitch,store=True),
        )
        if overlap:
            load, transform, store = commands
            yield load
            yield transform
            # The next input uses the other group. Let DMA fetch it before
            # waiting for the previous transform to produce its output.
            if pending_store is not None:
                yield pending_store
            pending_store = store
        else:
            for command in commands:
                if previous is not None:
                    command = replace(command, after=(previous,))
                yield command
                previous = command.name
    if pending_store is not None:
        yield pending_store
