"""Standalone FP32 row Softmax on the grouped COMP engine."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import dma_rows, dma_transfer, softmax_rows
from opennpu.lowering.long_softmax import PROFILE as TREE_SOFTMAX
from opennpu.lowering.softmax_program import PROFILE as ORDERED_SOFTMAX

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class RowSoftmaxOp:
    """Normalize a prefix of each FP32 row and zero the remaining columns."""

    inputs: tuple[str]
    output: 'Tensor'
    length: int
    profile: str = TREE_SOFTMAX


def lower_row_softmax(op, source, output, *, storage, target, overlap):
    if (type(op.length) is not int or not 1 <= op.length <= min(target.max_attention_keys,
                                                               source.row_bytes // 4)
            or op.profile not in (TREE_SOFTMAX, ORDERED_SOFTMAX)
            or (op.profile == ORDERED_SOFTMAX and not target.ordered_softmax)
            or source.overlaps(output)):
        raise ValueError('Softmax requires disjoint rows and a supported reduction profile and length')
    row_bytes = source.row_bytes
    height = min(65535, CAPACITY['X0'] // (2 * row_bytes))
    if not height:
        raise ValueError('Softmax row exceeds grouped SRAM')
    # OP15 only writes active lanes. Initialize any physical tail before
    # storing full rows for later consumers.
    zeroes = storage.place(bytes(min(height,source.rows)*row_bytes)) if op.length*4 < row_bytes else None
    previous = None
    for tile, first in enumerate(range(0,source.rows,height)):
        rows = min(height,source.rows-first)
        group = f'X{tile % 2 if overlap else 0}'
        base = rows*row_bytes
        tag = f'{op.output.name}.{first}'
        commands = [dma_rows(tag+'.load',group=group,sram=0,ddr=source.address+first*source.pitch,
                             rows=rows,row_bytes=row_bytes,sram_pitch=row_bytes,ddr_pitch=source.pitch)]
        if zeroes is not None:
            commands.append(dma_transfer(tag+'.zero_tail',group=group,sram=base,ddr=zeroes,size=rows*row_bytes))
        commands.extend((
            softmax_rows(tag+'.softmax',group=group,rows=rows,length=op.length,scores=0,prob=base,
                         score_stride=row_bytes,prob_stride=row_bytes,bf16=False,
                         ordered_sum=op.profile==ORDERED_SOFTMAX,max_keys=target.max_attention_keys),
            dma_rows(tag+'.store',group=group,sram=base,ddr=output.address+first*output.pitch,rows=rows,
                     row_bytes=row_bytes,sram_pitch=row_bytes,ddr_pitch=output.pitch,store=True),
        ))
        for command in commands:
            if previous is not None and not overlap:
                command = replace(command,after=(previous,))
            yield command
            previous = command.name
