"""Keep a single-use FP32 row Softmax and its BF16 cast in X until OP18."""

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.row_softmax import ORDERED_SOFTMAX, TREE_SOFTMAX, RowSoftmaxOp
from opennpu.lowering.transpose import MatrixTransposeOp
from opennpu.isa.commands import (
    broadcast_bias, dma_rows, dma_transfer, pack_attention_operand, softmax_rows,
)

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class SoftmaxTranspose:
    cast: str
    output: 'Tensor'
    tile_rows: int


def plan_softmax_transposes(graph, target):
    """Find adjacent, untapped Softmax/cast/transpose regions before cast lowering."""
    from opennpu.ir.graph_ir import CAST_PROFILE, Op

    users = Counter(name for op in graph.ops for name in op.inputs)
    users.update((graph.output, *graph.exports))
    tensors = {t.name: t for t in (*graph.inputs, *graph.weights, *(op.output for op in graph.ops))}
    weights = {t.name for t in graph.weights}
    plans, decisions = {}, {}
    for prob, cast, transpose in zip(graph.ops, graph.ops[1:], graph.ops[2:]):
        if (not isinstance(prob, RowSoftmaxOp) or not isinstance(cast, Op) or cast.kind != 'cast'
                or cast.inputs != (prob.output.name,) or not isinstance(transpose, MatrixTransposeOp)
                or transpose.inputs != (cast.output.name,)):
            continue
        name = prob.output.name
        score = tensors.get(prob.inputs[0]) if len(prob.inputs) == 1 and prob.inputs[0] not in weights else None
        if not target.dense_transpose:
            decisions[name] = 'target_lacks_dense_transpose'
            continue
        if users[name] != 1 or users[cast.output.name] != 1:
            decisions[name] = 'intermediate_has_other_users'
            continue
        if (cast.profile != CAST_PROFILE or cast.epsilon_bits is not None or cast.groups is not None
                or prob.profile not in (TREE_SOFTMAX, ORDERED_SOFTMAX)
                or (prob.profile == ORDERED_SOFTMAX and not target.ordered_softmax)):
            decisions[name] = 'unsupported_numeric_profile'
            continue
        shape = prob.output.shape
        if (score is None or len(shape) != 2 or score.shape != shape
                or score.dtype != 'fp32' or prob.output.dtype != 'fp32'
                or cast.output.shape != shape or cast.output.dtype != 'bf16'
                or transpose.output.shape != shape[::-1] or transpose.output.dtype != 'bf16'
                or any(type(n) is not int or n < 16 or n % 16 for n in shape)):
            decisions[name] = 'unaligned_or_incompatible_layout'
            continue
        rows, columns = shape
        if (rows > 4096 or columns > 4096 or type(prob.length) is not int
                or not 1 <= prob.length <= min(columns, target.max_attention_keys)):
            decisions[name] = 'unsupported_softmax_or_transpose_extent'
            continue
        # One X group holds the scores, FP32 probabilities, narrowed output,
        # and a row of FP32 ones. W holds the dense transposed tile.
        stride = 4 * columns
        tile = min(rows, (CAPACITY['X0'] - stride) // (10 * columns),
                   CAPACITY['W0'] // (2 * columns)) // 16 * 16
        if not tile:
            decisions[name] = 'no_aligned_tile_fits'
            continue
        plans[name] = SoftmaxTranspose(cast.output.name, transpose.output, tile)
        decisions[name] = f'fused_tile_rows={tile}'
    return plans, decisions


def lower_softmax_transpose(op, plan, source, output, *, storage, target, overlap):
    """Use the existing FP32 reduction and multiply-by-one BF16 conversion."""
    columns = source.row_bytes // 4
    stride = source.row_bytes
    narrow_stride = 2 * columns
    ones = storage.place(b'\x00\x00\x80\x3f' * columns)
    zeroes = storage.place(bytes(plan.tile_rows * stride)) if op.length < columns else None
    previous = None
    for tile, first in enumerate(range(0, source.rows, plan.tile_rows)):
        rows = min(plan.tile_rows, source.rows - first)
        slot = tile % 2 if overlap else 0
        x, w = f'X{slot}', f'W{slot}'
        probability, narrowed, multiplier = rows * stride, 2 * rows * stride, 10 * rows * columns
        tag = f'{op.output.name}.resident_transpose.{first}'
        commands = [
            dma_rows(tag + '.scores', group=x, sram=0, ddr=source.address + first * source.pitch,
                     rows=rows, row_bytes=stride, sram_pitch=stride, ddr_pitch=source.pitch),
            dma_transfer(tag + '.ones', group=x, sram=multiplier, ddr=ones, size=stride),
        ]
        if zeroes is not None:
            commands.append(dma_transfer(tag + '.zero_tail', group=x, sram=probability,
                                         ddr=zeroes, size=rows * stride))
        commands.extend((
            softmax_rows(tag + '.softmax', group=x, rows=rows, length=op.length, scores=0,
                         prob=probability, score_stride=stride, prob_stride=stride, bf16=False,
                         ordered_sum=op.profile == ORDERED_SOFTMAX, max_keys=target.max_attention_keys),
            broadcast_bias(tag + '.cast', group=x, rows=rows, columns=columns, a=probability,
                           bias=multiplier, c=narrowed, a_stride=stride, c_stride=narrow_stride,
                           bf16=True, multiply=True),
        ))
        pack = pack_attention_operand(tag + '.transpose', source_group=x, target_group=w,
                                      tokens=rows, padded_tokens=rows, channels=columns, source=narrowed,
                                      target=0, source_stride=narrow_stride, transpose=True)
        commands.append(replace(pack, payload=(pack.payload[0], pack.payload[1] | 8, *pack.payload[2:])))
        commands.append(dma_rows(tag + '.store', group=w, sram=0, ddr=output.address + 2 * first,
                                 rows=columns, row_bytes=2 * rows, sram_pitch=2 * rows,
                                 ddr_pitch=output.pitch, store=True))
        for command in commands:
            if previous is not None and not overlap:
                command = replace(command, after=(previous,))
            yield command
            previous = command.name
