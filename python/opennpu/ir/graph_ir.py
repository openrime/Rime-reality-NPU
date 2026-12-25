"""Typed graph to wire format v2 for row-independent BF16 projection subgraphs.

Lower aligned projections, normalization and elementwise operations.
Unsupported graph operations or physical capabilities fail before emission.
"""

from collections import Counter
from dataclasses import dataclass, replace
from math import prod

from opennpu.ir.bf16_striped import PROFILE as MATMUL_PROFILE
from opennpu.scheduler.bank_placement import fit_phase, phase_delta, phase_preferences
from opennpu.lowering.adjacent_rope_graph import (AdjacentRoPEOp, PROFILE as ADJACENT_ROPE_PROFILE,
                                    lower_adjacent_rope, lower_resident_rms_rope)
from opennpu.lowering.half_split_rope import HalfSplitRoPEOp, PROFILE as HALF_SPLIT_ROPE_PROFILE, lower_half_split_rope
from opennpu.lowering.concat import ColumnConcatOp, lower_column_concat
from opennpu.ir.views import ConcatView
from opennpu.lowering.attention import Attention, ORDERED_SOFTMAX, TREE_SOFTMAX, compile_grouped_heads
from opennpu.lowering.conv import CONV_PROFILE, geometry as conv_geometry, lower_conv
from opennpu.lowering.groupnorm_graph import StreamGroupNormOp, geometry as stream_groupnorm_geometry, lower_stream_groupnorm
from opennpu.lowering.kv import KVDecodeOp, KVState, lower_kv_decode
from opennpu.lowering.transpose import MatrixTransposeOp, lower_transpose
from opennpu.lowering.token import (TokenEmbeddingOp, TokenTop1Op, embedding_rmsnorm_bands,
                             lower_embedding_gather, lower_embedding_rmsnorm,
                             lower_token_embedding, lower_token_top1)
from opennpu.scheduler.geometry_order import choose_mixed_row_order
from opennpu.lowering.row_softmax import RowSoftmaxOp, lower_row_softmax
from opennpu.lowering.softmax_transpose import lower_softmax_transpose, plan_softmax_transposes
from opennpu.lowering.binary_softmax_tanh import BinarySoftmaxTanhOp, lower_binary_softmax_tanh
from opennpu.lowering.mask import AttentionVisibility, lower_visibility
from opennpu.lowering.online_attention import PROFILE as ONLINE_ATTENTION_PROFILE, lower_online
from opennpu.scheduler.engine_graph import CAPACITY, Engine
from opennpu.isa.commands import (
    activation_rows, broadcast_bias, dma_rows, dma_transfer, layernorm_rows,
    paired_projection, rmsnorm_rows, swiglu_rows,
)
from opennpu.lowering.norm import PROFILE as FP32_RMSNORM_PROFILE, fp32_rmsnorm_rows
from opennpu.lowering.matmul import align
from opennpu.ir.storage import DDRValue, GraphStorage, IndexedRows, ScatteredRows
from opennpu.scheduler.weight_route import choose_weight_route
from opennpu.scheduler.tile_order import screen_tile_order
from opennpu.lowering.groupnorm import PROFILE as GROUPNORM_PROFILE
from opennpu.lowering.gelu_erf_bf16 import PROFILE as GELU_ERF_PROFILE
from opennpu.lowering.layernorm import PROFILE as LAYERNORM_PROFILE
from opennpu.lowering.rmsnorm_program import PROFILE as RMSNORM_PROFILE
from opennpu.lowering.rmsnorm_stripe8_newton import PROFILE as RMSNORM_NEWTON24_PROFILE
from opennpu.lowering.activation import PROFILE as ACTIVATION_PROFILE
from opennpu.lowering.activation import MODES as ACTIVATION_MODES
from opennpu.lowering.swiglu import PROFILE as SWIGLU_PROFILE


CAST_PROFILE = 'bf16.rne'
ADD_PROFILE = 'fp32.add.rne'
MUL_PROFILE = 'fp32.mul.rne'
VIEW_PROFILE = 'contiguous.view'
RMSNORM_POST_GAMMA_PROFILE = 'opennpu.rmsnorm.bf16-tree8-context6-q30nr2.post-gamma.v1'
ELEMENT_BYTES = {'bf16': 2, 'fp32': 4, 'u32': 4}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def row_bytes(self):
        return prod(self.shape[1:]) * ELEMENT_BYTES[self.dtype]

    @property
    def storage_row_bytes(self):
        return align(self.row_bytes, 16)


@dataclass(frozen=True)
class Op:
    kind: str
    inputs: tuple[str, ...]
    output: Tensor
    profile: str
    epsilon_bits: int | None = None
    groups: int | None = None


@dataclass(frozen=True)
class AttentionOp:
    """Q, K, V are token-major BF16 tensors with concatenated heads."""

    inputs: tuple[str, str, str]
    output: Tensor
    head: Attention
    mask: bytes | None = None
    masks: tuple[bytes, ...] | None = None
    observe: bool = False
    visibility: AttentionVisibility | None = None
    score_biases: tuple[bytes, ...] | None = None
    window_visibility: tuple[AttentionVisibility, ...] = ()


@dataclass(frozen=True)
class Conv2DOp:
    """NHWC spatial tensors flattened across H/W, weights [CO, KH*KW*CI]."""

    inputs: tuple[str, ...]  # activation, immutable filters, optional FP32 bias
    output: Tensor
    input_hw: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    profile: str = CONV_PROFILE


@dataclass(frozen=True)
class ColumnSliceOp:
    """Aligned contiguous columns in each logical row."""

    inputs: tuple[str]
    output: Tensor
    start: int


@dataclass(frozen=True)
class Graph:
    inputs: tuple[Tensor, ...]
    weights: tuple[Tensor, ...]  # logical [N, K]; physical B layout is chosen below
    ops: tuple[Op | AttentionOp | Conv2DOp | ColumnSliceOp | ColumnConcatOp | AdjacentRoPEOp
               | HalfSplitRoPEOp | StreamGroupNormOp | MatrixTransposeOp | RowSoftmaxOp
               | BinarySoftmaxTanhOp | TokenEmbeddingOp | TokenTop1Op | KVDecodeOp, ...]
    output: str
    exports: tuple[str, ...] = ()  # other values escaping a row region


@dataclass(frozen=True)
class GroupedTarget:
    """Limits of the selected grouped RTL configuration, never inferred from shape."""

    max_k: int = 4096
    max_norm_width: int = 1024
    ordered_softmax: bool = False
    hp0: bool = False
    max_attention_keys: int = 1024
    max_rmsnorm_width: int = 1024
    fp32_rmsnorm: bool = False
    exact_newton_rmsnorm: bool = False
    max_online_attention_keys: int = 0
    online_attention_batch_rows: bool = False
    streaming_groupnorm: bool = False
    binary_softmax_tanh: bool = False
    gelu_erf_bf16: bool = False
    dense_transpose: bool = False
    long_k_a_reuse: bool = False
    indexed_embedding: bool = False
    exact_softmax_scale: bool = False

    def __post_init__(self):
        if (self.max_k not in (4096, 4608, 12288) or self.max_norm_width not in (1024, 1152)
                or self.max_attention_keys not in (1024, 1152)
                or self.max_rmsnorm_width not in (1024, 4096)
                or self.max_online_attention_keys not in (0, 2048)
                or (self.online_attention_batch_rows and not self.max_online_attention_keys)
                or (self.long_k_a_reuse and self.max_k != 12288)):
            raise ValueError('Unknown grouped hardware limits')


S1_TARGET = GroupedTarget()
S2_EXTENDED_TARGET = GroupedTarget(max_k=4608, max_norm_width=1152)
S2_ORDERED_TARGET = replace(S2_EXTENDED_TARGET, ordered_softmax=True)


@dataclass(frozen=True)
class Program:
    image: bytearray
    pages: tuple
    output_address: int
    output_bytes: int  # total physical bytes across live token rows, including AXI padding
    tile_rows: int
    peak_x_bytes: int
    modeled_compute_page_cycles: int
    weight_load_bytes: int
    weight_policy: str
    weight_routes: dict[str, int]
    padded_rows: int
    output_value: DDRValue | ScatteredRows
    attention_observations: tuple = ()
    region_outputs: tuple[tuple[str, DDRValue | ScatteredRows], ...] = ()
    mixed_row_order: dict[str, int] | None = None
    kv_states: tuple[tuple[str, KVState], ...] = ()
    concat_views: tuple[ConcatView, ...] = ()
    input_values: tuple[tuple[str, DDRValue], ...] = ()


class UnsupportedGraph(ValueError):
    """No lowering is available for the node or hardware capability."""


def _can_fold_cast(producer, source_users):
    return (isinstance(producer, Op) and source_users == 1 and
            (producer.kind in (*ACTIVATION_MODES, 'gelu_erf', 'layernorm', 'groupnorm',
                               'add', 'mul', 'matmul') or
             (producer.kind == 'rmsnorm' and producer.profile == FP32_RMSNORM_PROFILE
              and producer.output.shape[-1] % 8 == 0)))


def _materialize_cast_inputs(graph, bindings, *, resident_casts=()):
    """Use the existing FP32 multiply-and-narrow COMP path for an unfused cast.

    Multiplication by positive binary32 one preserves all finite FP32 words,
    signed zero and infinities. Both the FP32 arithmetic and BF16 RNE profiles
    canonicalize NaNs. Retain the original wide tensor for its other users.
    """
    users = Counter(arg for op in graph.ops for arg in op.inputs)
    users.update((graph.output, *graph.exports))
    producers = {op.output.name: op for op in graph.ops}
    tensors = {t.name: t for t in (*graph.inputs, *graph.weights,
                                  *(op.output for op in graph.ops))}
    used_names = set(tensors) | set(bindings)
    inputs, nodes, constants = list(graph.inputs), [], {}
    new_bindings = dict(bindings)

    def unique(stem):
        name = stem
        index = 0
        while name in used_names:
            index += 1
            name = f'{stem}_{index}'
        used_names.add(name)
        return name

    for op in graph.ops:
        if (isinstance(op, Op) and op.kind == 'cast' and op.profile == CAST_PROFILE
                and len(op.inputs) == 1 and op.output.name not in resident_casts):
            source, = op.inputs
            operand = tensors.get(source)
            if (operand is not None and op.output.dtype == 'bf16' and operand.dtype == 'fp32'
                    and operand.shape == op.output.shape and len(operand.shape) == 2
                    and all(type(n) is int and n > 0 for n in operand.shape)
                    and not _can_fold_cast(producers.get(source), users[source])):
                columns = operand.shape[1]
                if columns not in constants:
                    name = unique(f'__cast_one_{columns}')
                    constants[columns] = name
                    inputs.append(Tensor(name, (1, columns), 'fp32'))
                    new_bindings[name] = b'\x00\x00\x80\x3f' * columns
                product = Tensor(unique(f'{op.output.name}__cast_fp32'), operand.shape, 'fp32')
                nodes.append(Op('mul', (source, constants[columns]), product, MUL_PROFILE))
                op = replace(op, inputs=(product.name,))
        nodes.append(op)
    if not constants:
        return graph, bindings
    return replace(graph, inputs=tuple(inputs), ops=tuple(nodes)), new_bindings


def legalize(graph, *, target=S1_TARGET):
    values = {}
    weights = {w.name for w in graph.weights}
    users = Counter(arg for op in graph.ops for arg in op.inputs)
    outputs = (graph.output, *graph.exports)
    users.update(outputs)
    cast_inputs = {op.inputs[0] for op in graph.ops
                   if op.kind == 'cast' and op.profile == CAST_PROFILE and len(op.inputs) == 1}

    def define(tensor, ranks=(2, 3)):
        if (not tensor.name or tensor.name in values or tensor.dtype not in ('bf16', 'fp32')
                or len(tensor.shape) not in ranks
                or any(type(n) is not int or n < 1 for n in tensor.shape)):
            raise UnsupportedGraph(f'{tensor.name!r}: invalid or duplicate tensor')
        values[tensor.name] = tensor

    for tensor in (*graph.inputs, *graph.weights):
        define(tensor, (2,))
    if (not graph.inputs or not graph.ops or
            weights & {arg for op in graph.ops if op.kind != 'matmul' for arg in op.inputs}):
        raise UnsupportedGraph('Expected a projection subgraph with row inputs and immutable weights')
    if any(not users[t.name] for t in (*graph.inputs, *graph.weights)):
        raise UnsupportedGraph('Remove unused external inputs before physical lowering')
    rows = graph.ops[0].output.shape[0] if graph.ops[0].output.shape else 0
    if type(rows) is not int or rows < 1 or any(t.shape[0] not in (1, rows) for t in graph.inputs):
        raise UnsupportedGraph('Row tiling requires positive M and a shared token extent')
    for op in graph.ops:
        out = op.output
        define(out)
        if out.shape[0] != rows or any(name not in values or name == out.name for name in op.inputs):
            raise UnsupportedGraph(f'{out.name}: invalid row extent or forward SSA reference')
        args = tuple(values[name] for name in op.inputs)
        if op.kind not in ('layernorm', 'rmsnorm', 'groupnorm') and op.epsilon_bits is not None:
            raise UnsupportedGraph(f'{out.name}: epsilon is only defined for normalization')
        if op.kind != 'groupnorm' and op.groups is not None:
            raise UnsupportedGraph(f'{out.name}: groups are only defined for GroupNorm')
        if op.kind not in ('view', 'reshape', 'rmsnorm', 'groupnorm') and any(
                len(t.shape) != 2 or t.row_bytes % 16 for t in (*args, out)):
            raise UnsupportedGraph(f'{out.name}: {op.kind} requires AXI-aligned two-dimensional rows')
        if op.kind in ('view', 'reshape') and len(args) == 1:
            src, = args
            # Each head becomes a physical RMSNorm row. A view cannot insert
            # padding between adjacent heads or move values across token rows.
            legal = (op.profile == VIEW_PROFILE and src.shape[0] == rows
                     and src.row_bytes == out.row_bytes and src.dtype == out.dtype
                     and all(t.shape[-1]*ELEMENT_BYTES[t.dtype] % 16 == 0 for t in (src, out)))
        elif op.kind == 'matmul' and len(args) == 2:
            a, w = args
            n, k = w.shape
            legal = (op.profile == MATMUL_PROFILE and a.name not in weights and w.name in weights
                     and a.dtype == w.dtype == 'bf16' and out.dtype == 'fp32'
                     and a.shape == (rows, k) and out.shape == (rows, n)
                     and k % 32 == 0 and k <= target.max_k and n % 16 == 0 and n <= 65535)
        elif op.kind in (*ACTIVATION_MODES, 'cast') and len(args) == 1:
            src, = args
            legal = (src.shape == out.shape and src.dtype == 'fp32' and
                     (op.profile, out.dtype) == ((ACTIVATION_PROFILE, 'fp32')
                      if op.kind in ACTIVATION_MODES else (CAST_PROFILE, 'bf16')))
        elif op.kind == 'gelu_erf' and len(args) == 1:
            src, = args
            legal = (target.gelu_erf_bf16 and op.profile == GELU_ERF_PROFILE
                     and src.dtype == out.dtype == 'fp32' and src.shape == out.shape
                     and users[out.name] == 1 and out.name in cast_inputs)
        elif op.kind == 'swiglu' and len(args) == 2:
            gate, up = args
            legal = (op.profile == SWIGLU_PROFILE and gate.shape == up.shape == out.shape
                     and gate.dtype == up.dtype and out.dtype == 'bf16')
        elif op.kind in ('add', 'mul') and len(args) == 2:
            a, b = args
            # OP13 widens each BF16 operand to FP32 before evaluating the
            # expression. The result dtype determines the final write format.
            legal = (op.profile == (ADD_PROFILE if op.kind == 'add' else MUL_PROFILE)
                     and a.shape == out.shape
                     and b.shape in (out.shape, (1, out.shape[1])))
        elif op.kind == 'layernorm' and len(args) == 3:
            src, gamma, beta = args
            legal = (op.profile == LAYERNORM_PROFILE and src.shape == out.shape
                     and src.dtype == out.dtype == gamma.dtype == beta.dtype == 'fp32'
                     and gamma.shape == beta.shape == (1, out.shape[1])
                     and out.shape[1] <= target.max_norm_width and type(op.epsilon_bits) is int
                     and 0 < op.epsilon_bits < 0x7f800000)
        elif op.kind == 'groupnorm' and len(args) == 3:
            src, gamma, beta = args
            # Rows are samples in channel-major order; each group spans
            # consecutive channels and all their spatial positions.
            legal = (op.profile == GROUPNORM_PROFILE and src.shape == out.shape
                     and src.dtype == out.dtype == gamma.dtype == beta.dtype == 'fp32'
                     and all(len(t.shape) == 2 for t in (*args, out))
                     and gamma.shape == beta.shape and gamma.shape[0] == 1
                     and type(op.groups) is int and 0 < op.groups <= gamma.shape[1]
                     and gamma.shape[1] % op.groups == 0 and out.shape[1] % gamma.shape[1] == 0
                     and out.shape[1]//op.groups <= target.max_norm_width
                     and out.shape[1]//op.groups % 4 == 0 and type(op.epsilon_bits) is int
                     and 0 < op.epsilon_bits < 0x7f800000)
        elif op.kind == 'rmsnorm' and len(args) == 2:
            src, gamma = args
            fp32 = op.profile == FP32_RMSNORM_PROFILE
            exact_newton = op.profile == RMSNORM_NEWTON24_PROFILE
            if fp32 and not target.fp32_rmsnorm:
                raise UnsupportedGraph(f'{out.name}: target does not support FP32 RMSNorm')
            if exact_newton and (not target.exact_newton_rmsnorm or out.shape[-1] % 8):
                raise UnsupportedGraph(f'{out.name}: exact Newton24 RMSNorm requires target support and whole BF16 beats')
            if out.shape[-1] > target.max_rmsnorm_width:
                raise UnsupportedGraph(f'{out.name}: grouped RMSNorm width exceeds the '
                                       f'{target.max_rmsnorm_width}-element RTL limit')
            dtype = 'fp32' if fp32 else 'bf16'
            legal = ((fp32 or exact_newton or op.profile in (RMSNORM_PROFILE, RMSNORM_POST_GAMMA_PROFILE))
                     and src.shape == out.shape and src.dtype == out.dtype == gamma.dtype == dtype
                     and gamma.shape == (1, out.shape[-1])
                     and (len(out.shape) == 2 or out.shape[-1]*ELEMENT_BYTES[dtype] % 16 == 0)
                     and type(op.epsilon_bits) is int and 0 < op.epsilon_bits < 0x7f800000)
        else:
            legal = False
        if not legal:
            raise UnsupportedGraph(f'{out.name}: unsupported {op.kind} shape or numeric profile')
    if len(set(outputs)) != len(outputs) or not set(outputs) <= {op.output.name for op in graph.ops}:
        raise UnsupportedGraph('Outputs must be distinct produced SSA values')
    producers = {op.output.name: op for op in graph.ops}
    folded = {}
    for op in graph.ops:
        if op.kind == 'cast':
            source, = op.inputs
            producer = producers.get(source)
            if not _can_fold_cast(producer, users[source]):
                raise UnsupportedGraph(f'{op.output.name}: standalone Cast is not yet mapped')
            if producer.kind == 'groupnorm' and (producer.output.shape[1]//producer.groups) % 8:
                raise UnsupportedGraph(f'{op.output.name}: fused GroupNorm Cast needs eight BF16 lanes per beat')
            folded[source] = op.output
    return (values, tuple(replace(op, output=folded.get(op.output.name, op.output))
                          for op in graph.ops if op.kind != 'cast'))


def _panel_epilogues(ops, values):
    """Find consecutive projections and column-wise consumers with the same N."""
    windows = {}
    i = 0
    while i < len(ops):
        if ops[i].kind != 'matmul':
            i += 1
            continue
        first = ops[i]
        end = i + 1
        if end < len(ops):
            second = ops[end]
            if (second.kind == 'matmul' and second.inputs[0] == first.inputs[0]
                    and second.output.shape == first.output.shape):
                end += 1
        projection_end = end
        local = {op.output.name for op in ops[i:end]}
        while end < len(ops):
            op = ops[end]
            if (op.kind not in (*ACTIVATION_MODES, 'add', 'mul', 'swiglu')
                    or op.output.shape != first.output.shape
                    or op.inputs[0] not in local):
                break
            # A column bias or scale is already live in X. Slice it at the
            # current N offset and broadcast it while the PE panel is resident.
            if not all(
                    (name in local and values[name].shape == first.output.shape)
                    or (index == 1 and op.kind in ('add', 'mul')
                        and values[name].shape == (1, first.output.shape[1]))
                    for index, name in enumerate(op.inputs)):
                break
            local.add(op.output.name)
            end += 1
        if end > projection_end:
            windows[i] = (projection_end, end)
            i = end
        else:
            i += 1
    return windows


def _layout(inputs, ops, outputs, tile_rows, rows, panel_epilogues=None, scratch_columns=None,
            comp_bank_placement=False):
    # Values cannot alias the result of their last consumer: the descriptor
    # may read later rows after it has already written the beginning.
    roots, last = {}, {}
    for i, op in enumerate(ops):
        for name in op.inputs:
            last[roots.get(name, name)] = i
        if op.kind in ('view', 'reshape'):
            source, = op.inputs
            roots[op.output.name] = roots.get(source, source)
    # Keep the producer operands available to a fused bias/activation
    # launch. Otherwise the narrower activation can partially overwrite
    # the FP32 accumulator, forcing a separate read and store.
    for i, (op, act) in enumerate(zip(ops, ops[1:])):
        if (op.kind in ('add', 'mul') and act.kind in (*ACTIVATION_MODES, 'gelu_erf')
                and act.inputs == (op.output.name,) and op.output.dtype == 'fp32'
                and act.output.dtype == 'bf16'):
            for name in op.inputs:
                root = roots.get(name, name)
                last[root] = max(last[root], i + 1)
    for output in outputs:
        last[roots.get(output, output)] = len(ops)
    births = [(-1, t) for t in inputs]
    first_stage = {}
    for start, (_, end, _) in (panel_epilogues or {}).items():
        for i in range(start, end):
            op = ops[i]
            first_stage[op.output.name] = start
            for name in (*op.inputs, op.output.name):
                root = roots.get(name, name)
                last[root] = max(last.get(root, -1), end-1)
    births.extend((first_stage.get(op.output.name, i), op.output) for i, op in enumerate(ops))
    hard_aligned = {roots.get(op.inputs[0], op.inputs[0]) for op in ops if op.kind == 'matmul'}
    tensors = {tensor.name: tensor for _, tensor in births}
    partners = {}
    if comp_bank_placement:
        for op in ops:
            if op.kind not in ('add', 'mul', 'swiglu') or len(op.inputs) != 2:
                continue
            first, second = (tensors[name] for name in op.inputs)
            names = tuple(roots.get(t.name, t.name) for t in (first, second))
            if names[0] == names[1] or len(first.shape) != 2 or len(second.shape) != 2:
                continue
            broadcast = second.shape[0] == 1 and first.shape[0] != 1
            columns = (scratch_columns or {}).get(op.output.name, op.output.shape[-1])
            delta = phase_delta(ELEMENT_BYTES[first.dtype], ELEMENT_BYTES[second.dtype],
                                columns, broadcast=broadcast)
            first_pitch = (scratch_columns or {}).get(first.name, first.shape[-1]) * ELEMENT_BYTES[first.dtype]
            second_pitch = (scratch_columns or {}).get(second.name, second.shape[-1]) * ELEMENT_BYTES[second.dtype]
            if delta is not None and (first_pitch - (0 if broadcast else second_pitch)) % 64 == 0:
                partners.setdefault(names[0], []).append((names[1], delta))
                partners.setdefault(names[1], []).append((names[0], delta))
    live, offsets = {}, {}
    peak = 0
    for birth, tensor in births:
        if tensor.name in roots:
            offsets[tensor.name] = offsets[roots[tensor.name]]
            continue
        live = {name: span for name, span in live.items() if last.get(name, -1) >= birth}
        physical_rows = tile_rows if tensor.shape[0] == rows else 1
        columns = (scratch_columns or {}).get(tensor.name)
        pitch = tensor.storage_row_bytes if columns is None else columns*ELEMENT_BYTES[tensor.dtype]
        size, cursor = physical_rows * pitch, 0
        intervals = sorted(live.values())
        for lo, hi in intervals:
            if cursor + size <= lo:
                break
            cursor = align(hi, 64)
        preferences = [phase_preferences(offsets[name], delta)
                       for name, delta in partners.get(tensor.name, ()) if name in live]
        if preferences and tensor.name not in hard_aligned:
            free_start = cursor
            free_limit = min((lo for lo, _ in intervals if lo >= free_start), default=CAPACITY['X0'])
            colored = fit_phase(free_start, size, free_limit, 16, preferences)
            if colored is not None:
                cursor = colored
        end = cursor + size
        if end > CAPACITY['X0']:
            return None
        live[tensor.name] = cursor, end
        offsets[tensor.name] = cursor
        peak = max(peak, end)
    return offsets, peak


def _balanced_panels(width, limit):
    if width % 32 == 0 and limit >= 32:
        tiles = width // 32
        lim_t = limit // 32
        count = (tiles + lim_t - 1) // lim_t
        quotient, remainder = divmod(tiles, count)
        return tuple(32 * (quotient + (i < remainder)) for i in range(count))
    tiles = width//16
    count = (tiles+limit//16-1)//(limit//16)
    quotient, remainder = divmod(tiles, count)
    return tuple(16*(quotient+(i < remainder)) for i in range(count))


def _plan_panel_epilogues(ops, values, windows, outputs, tile_rows, compact):
    weight_users = Counter(op.inputs[1] for op in ops if op.kind == 'matmul')
    uses = Counter(name for op in ops for name in op.inputs)
    uses.update(outputs)
    planned, weight_panels, scratch = {}, {}, {}
    for start, (projection_end, end) in windows.items():
        keys = tuple(op.inputs[1] for op in ops[start:projection_end])
        if any(weight_users[key] != 1 for key in keys):
            continue
        width = ops[start].output.shape[1]
        depth = max(values[key].shape[1] for key in keys)
        limit = min(CAPACITY['W0']//(32*depth), 12288//(16*tile_rows))*16
        sizes = _balanced_panels(width, limit)
        if len(sizes) < 2:
            continue
        for key in keys:
            weight_panels[key] = sizes
        planned[start] = projection_end, end, sizes
        if compact:
            inside = Counter(name for op in ops[start:end] for name in op.inputs)
            for op in ops[start:end]:
                output = op.output.name
                if uses[output] == inside[output]:
                    scratch[output] = max(sizes)
    return planned, weight_panels, scratch


def _packed_weight(tensor, raw, first=0, width=None):
    n, k = tensor.shape
    if len(raw) != n * k * 2:
        raise ValueError(f'{tensor.name}: wrong BF16 weight payload size')
    width = n if width is None else width
    return b''.join(raw[2*(column*k+j):2*(column*k+j)+2]
                    for pair in range(0, k, 2) for panel in range(first, first+width, 16)
                    for j in (pair, pair+1) for column in range(panel, panel+16))


def _serial_commands(commands):
    """Wait for each previous command when overlap is disabled."""
    return tuple(replace(command, after=(commands[i-1].name,)) if i else command
                 for i, command in enumerate(commands))


def _pages(commands, cap):
    """A page boundary drains all queues; remove only already-drained after edges."""
    seen, complete, page = set(), set(), []
    for cmd in commands:
        if cmd.name in seen or not set(cmd.after) <= seen:
            raise ValueError(f'{cmd.name}: non-topological command stream')
        page.append(replace(cmd, after=tuple(n for n in cmd.after if n not in complete)))
        seen.add(cmd.name)
        if len(page) == cap:
            yield tuple(page)
            page, complete = [], set(seen)
    if page:
        yield tuple(page)


def _groupnorm_affine(inputs, ops, values, bindings):
    """Turn constant channel affine parameters into aligned per-group views."""
    lowered, tensors, data = [], list(inputs), dict(bindings)
    ready = set(values)
    expanded = {}
    inputs_by_name = {t.name: t for t in inputs}
    for op in ops:
        if op.kind != 'groupnorm':
            lowered.append(op)
            continue
        src, *affine = op.inputs
        mapped = []
        for name in affine:
            source = inputs_by_name.get(name)
            if source is None:
                raise UnsupportedGraph(f'{op.output.name}: GroupNorm affine must be a graph input')
            channels = source.shape[1]
            spatial = op.output.shape[1]//channels
            if spatial == 1:
                mapped.append(name)
                continue
            raw = data[name]
            if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) != channels*4:
                raise UnsupportedGraph(f'{op.output.name}: GroupNorm spatial affine requires constant FP32 bytes')
            key = (name, spatial)
            if key not in expanded:
                alias = f'{name}.groupnorm_affine.{spatial}'
                while alias in ready:
                    alias += '_'
                ready.add(alias)
                tensor = Tensor(alias, (1, channels*spatial), 'fp32')
                expanded[key] = alias
                tensors.append(tensor)
                values[alias] = tensor
                data[alias] = b''.join(bytes(raw[i:i+4])*spatial for i in range(0, len(raw), 4))
            mapped.append(expanded[key])
        lowered.append(replace(op, inputs=(src, *mapped)))
    live = {arg for op in lowered for arg in op.inputs}
    return tuple(t for t in tensors if t.name in live), tuple(lowered), data


def _wide_projection(op, weights, target):
    """Find a small-M projection that needs panel-local output scratch."""
    if (not isinstance(op, Op) or op.kind != 'matmul' or op.profile != MATMUL_PROFILE
            or len(op.inputs) != 2 or len(op.output.shape) != 2):
        return False
    weight = weights.get(op.inputs[1])
    if weight is None or len(weight.shape) != 2 or weight.dtype != 'bf16':
        return False
    rows, columns = op.output.shape
    n, k = weight.shape
    return (all(type(d) is int for d in (rows, columns, n, k)) and 0 < rows <= 8
            and 0 < n == columns <= 65535 and n % 16 == 0 and 0 < k <= target.max_k and k % 32 == 0
            and op.output.dtype == 'fp32' and 8*(4*n+2*k) > CAPACITY['X0'])


def compile_graph(graph, bindings, *, table=0x5fc0, payload_base=0x40000,
                  page_limit=256, overlap=True, read_beats_per_cycle=1,
                  dpb1_enabled=False, target=S1_TARGET, storage=None, destination=None,
                  resident_weight_group=None, retain_online_kv=True, fuse_row_exports=False,
                  joint_attention_heads=False, share_weight_panels=False, max_tile_rows=32,
                  panel_epilogues=False, compact_panel_intermediates=False, dense_projection_bands=False,
                  gated_projection_bands=False, wide_bf16_projection_bands=False,
                  comp_bank_placement=False, resident_rms_rope=False, normalized_projection_fanout=False,
                  normalized_projection_prefetch=False, fuse_softmax_transpose=True,
                  embedding_split_groups=True, mixed_row_issue_order=False):
    """Generate address/layout/credit decisions from graph and tensor bytes.

    Keep a row stripe on chip through its final consumer. If the full weight
    set cannot be placed in both W groups, tile N and reuse the groups with
    leases derived from the true load/use order. K is never split here.
    DPB1 is opt-in per target/service capability. Neither route changes the
    expanded SRAM span. `share_weight_panels` keeps a streamed panel live
    across both X banks in one wave. Bound each X stripe with `max_tile_rows`.
    The live tensor layout can reduce it further to fit the physical bank.
    `panel_epilogues` issues compatible pointwise operations as N panels finish.
    `compact_panel_intermediates` uses one panel of scratch for values that
    have no consumer outside the panel, leaving the full-width result live.
    `dense_projection_bands` considers a wider row band for large projections
    when holding its weights avoids substantial DDR traffic.
    `gated_projection_bands` considers wider tiles for immutable SwiGLU projection pairs.
    `wide_bf16_projection_bands` considers wider tiles for standalone BF16 projections.
    `normalized_projection_fanout` retains one BF16 LayerNorm band across its projections.
    `normalized_projection_prefetch` lets the first projection start while the other group normalizes.
    `fuse_softmax_transpose` keeps eligible single-use FP32 Softmax and BF16 cast results in X until dense OP18.
    `embedding_split_groups` lets one SRAM group normalize while DMA gathers into the other.
    `mixed_row_issue_order` uses the bank service model to order mixed row pages.
    With shared storage, live DDR values can enter from
    prior subgraphs, and the caller emits all drained pages as one program.
    """
    if type(max_tile_rows) is not int or not 8 <= max_tile_rows <= 64 or max_tile_rows % 8:
        raise ValueError('Maximum row tile must be a multiple of eight from 8 to 64')
    if read_beats_per_cycle not in (1, 2, 3, 4):
        raise ValueError('Invalid DDR return service')
    softmax_transposes = {}
    if fuse_softmax_transpose and destination is None:
        softmax_transposes, _ = plan_softmax_transposes(graph, target)
    graph, bindings = _materialize_cast_inputs(
        graph, bindings, resident_casts={plan.cast for plan in softmax_transposes.values()})
    weights = {weight.name: weight for weight in graph.weights}
    mixed = any(isinstance(op, (AttentionOp, Conv2DOp, ColumnSliceOp, ColumnConcatOp, AdjacentRoPEOp, HalfSplitRoPEOp,
                                StreamGroupNormOp, MatrixTransposeOp, RowSoftmaxOp, BinarySoftmaxTanhOp,
                                TokenEmbeddingOp, TokenTop1Op, KVDecodeOp)) or _wide_projection(op, weights, target)
                for op in graph.ops)
    band_search = ((dense_projection_bands or gated_projection_bands or wide_bf16_projection_bands
                    or normalized_projection_fanout) and overlap
                   and resident_weight_group is None and not graph.exports)
    if mixed or band_search:
        if resident_weight_group is not None:
            raise UnsupportedGraph('Mixed graphs manage their own group leases')
        program = _compile_mixed_graph(graph, bindings, table=table, payload_base=payload_base,
                                    page_limit=page_limit, overlap=overlap,
                                    read_beats_per_cycle=read_beats_per_cycle,
                                    dpb1_enabled=dpb1_enabled, target=target,
                                    storage=storage, destination=destination, retain_online_kv=retain_online_kv,
                                    fuse_row_exports=fuse_row_exports, joint_attention_heads=joint_attention_heads,
                                    share_weight_panels=share_weight_panels, max_tile_rows=max_tile_rows,
                                    panel_epilogues=panel_epilogues,
                                    compact_panel_intermediates=compact_panel_intermediates,
                                    dense_projection_bands=dense_projection_bands,
                                    gated_projection_bands=gated_projection_bands,
                                    wide_bf16_projection_bands=wide_bf16_projection_bands,
                                    comp_bank_placement=comp_bank_placement,
                                    resident_rms_rope=resident_rms_rope,
                                    normalized_projection_fanout=normalized_projection_fanout,
                                    normalized_projection_prefetch=normalized_projection_prefetch,
                                    embedding_split_groups=embedding_split_groups,
                                    softmax_transposes=softmax_transposes)
        if mixed_row_issue_order and overlap:
            pages, order = choose_mixed_row_order(program.pages)
            if order['changed_pages'] and storage is None:
                output = program.output_value
                arena = output.source.arena if isinstance(output, ScatteredRows) else output.arena
                arena.encode(pages)
            program = replace(program, pages=pages, mixed_row_order=order)
        return program
    values, ops = legalize(graph, target=target)
    if (not 1 <= page_limit <= 256
            or table % 64 or not 0 <= table < payload_base <= 0x80000000):
        raise ValueError('Invalid page limit or DDR service')
    sources = {t.name for t in (*graph.inputs, *graph.weights)}
    if set(bindings) != sources:
        raise ValueError('Provide exactly the graph external tensor bindings')
    inputs = graph.inputs
    if any(op.kind == 'groupnorm' for op in ops):
        inputs, ops, bindings = _groupnorm_affine(inputs, ops, values, bindings)
        graph = replace(graph, inputs=inputs)
    rows = graph.ops[0].output.shape[0]
    outputs = (graph.output, *graph.exports)
    # A separately resident weight region has no panel overwrite to pipeline.
    windows = (_panel_epilogues(ops, values)
               if panel_epilogues and overlap and share_weight_panels and not resident_weight_group else {})
    capacity = CAPACITY['W0']
    if resident_weight_group is not None and (
            resident_weight_group not in ('W0', 'W1') or len(graph.weights) != 1
            or graph.weights[0].shape[0]*graph.weights[0].row_bytes > capacity):
        raise ValueError('Explicit lease requires exactly one resident weight')
    w_next, resident = [0, 0], {}
    for weight in sorted(graph.weights, key=lambda t: -t.shape[0]*t.row_bytes):
        size = weight.shape[0]*weight.row_bytes
        slot = (min(range(2), key=w_next.__getitem__) if resident_weight_group is None
                else int(resident_weight_group[-1]))
        if w_next[slot]+size > capacity:
            resident.clear()
            break
        resident[weight.name] = f'W{slot}', w_next[slot]
        w_next[slot] += size

    window_panels, weight_panels, panel_scratch = {}, {}, {}
    for tile_rows in range(min(align(rows, 8), max_tile_rows), 0, -8):
        if any(tile_rows*op.output.shape[1] > 65535
               for op in ops if op.kind == 'rmsnorm' and len(op.output.shape) == 3):
            continue
        layout = _layout(graph.inputs, ops, outputs, tile_rows, rows,
                         comp_bank_placement=comp_bank_placement)
        if (layout is not None or compact_panel_intermediates) and windows and not resident and rows > tile_rows:
            plans, panels, scratch = _plan_panel_epilogues(
                ops, values, windows, outputs, tile_rows, compact_panel_intermediates)
            if plans:
                interleaved = _layout(graph.inputs, ops, outputs, tile_rows, rows, plans, scratch,
                                      comp_bank_placement=comp_bank_placement)
                if interleaved is not None:
                    layout = interleaved
                    window_panels, weight_panels, panel_scratch = plans, panels, scratch
        if layout is not None:
            break
    else:
        raise UnsupportedGraph('No eight-row spatial tile fits X group and COMP limits')
    x_offsets, peak = layout
    standalone = storage is None
    storage = GraphStorage(table=table, payload_base=payload_base) if standalone else storage
    image, place = storage.image, storage.place
    ddr = {}
    for inp in graph.inputs:
        raw = bindings[inp.name]
        pitch = inp.storage_row_bytes
        if isinstance(raw, IndexedRows):
            storage.require(raw.source, raw.source.rows, pitch)
            if len(raw.indices) != inp.shape[0] or inp.shape[0] != rows:
                raise UnsupportedGraph(f'{inp.name}: indexed view must match graph row extent')
            ddr[inp.name] = raw
            continue
        if isinstance(raw, DDRValue):
            ddr[inp.name] = storage.require(raw, inp.shape[0], pitch)
            continue
        if len(raw) != inp.shape[0] * inp.row_bytes:
            raise ValueError(f'{inp.name}: wrong activation payload size')
        if pitch != inp.row_bytes:
            raw = b''.join(raw[off:off+inp.row_bytes] + bytes(pitch-inp.row_bytes)
                           for off in range(0, len(raw), inp.row_bytes))
        if inp.shape[0] == rows:
            raw += bytes((align(rows, 8)-rows)*pitch)
        ddr[inp.name] = DDRValue(storage, place(raw), inp.shape[0], pitch, pitch)
    if isinstance(destination, ScatteredRows):
        for value in ddr.values():
            source_view = value.source if isinstance(value, IndexedRows) else value
            if source_view.overlaps(destination.source):
                raise UnsupportedGraph('Static output view overlaps a live graph input')
    epilogue_panels = {j:sizes for _, (projection_end, end, sizes) in window_panels.items()
                       for j in range(projection_end, end)}
    projection_bank = {j:j-start for start, (projection_end, _, _) in window_panels.items()
                       if projection_end-start == 2 for j in range(start, projection_end)}
    weights, preloads = {}, []
    weight_load_bytes = 0
    weight_routes = Counter()
    estimates = {}

    def load_weight(name, group, offset, size, data, route):
        nonlocal weight_load_bytes
        wire_bytes = len(route.payload)
        weight_load_bytes += wire_bytes
        weight_routes[route.mode] += 1
        estimates[name] = route.estimated_cycles
        return route.command(name,group=group,sram=offset,ddr=data,expanded_bytes=size)

    for weight in graph.weights:
        n, k = weight.shape
        step = n if resident else (capacity // (32*k)) * 16
        if not resident and n % 32 == 0 and step >= 32 and step % 32 == 16:
            step -= 16
        # Short projections alternate panels of up to eight 64-column
        # tiles, amortizing DMA startup while leaving the opposite bank free.
        if overlap and not resident and rows <= 16 and n % 64 == 0 and step >= 64:
            step = min(512, step // 64 * 64)
        weights[weight.name] = []
        sizes = weight_panels.get(weight.name)
        width_plan = sizes or tuple(min(step, n-col) for col in range(0, n, step))

        def routes_for(widths):
            column = 0
            for width in widths:
                raw = _packed_weight(weight, bindings[weight.name], column, width)
                route = choose_weight_route(raw, read_beats_per_cycle=read_beats_per_cycle,
                                            dpb1_enabled=dpb1_enabled, hp0_enabled=target.hp0)
                yield column, width, route
                column += width

        routes = routes_for(width_plan)
        if (sizes is None and not resident and overlap and share_weight_panels and dpb1_enabled
                and read_beats_per_cycle == 1 and rows == 2*tile_rows
                and len(ops) == 1 and ops[0].kind == 'matmul'):
            from opennpu.lowering.streamed_panels import paired_panel_widths
            proposed = paired_panel_widths(n, k, step, tile_rows)
            if proposed != width_plan:
                control = tuple(routes)
                candidate = tuple(routes_for(proposed))
                # Regrouping BF16 packets can change compression on other weights.
                common_dpb1 = all(r.mode == 'dpb1' for _, _, r in (*control, *candidate))
                same_bytes = (sum(len(r.payload) for _, _, r in candidate)
                              == sum(len(r.payload) for _, _, r in control))
                routes = candidate if common_dpb1 and same_bytes else control
        for first_col, width, route in routes:
            size = 2*k*width
            data = place(route.payload)
            weights[weight.name].append((first_col, width, size, data, route))
            if resident:
                group, offset = resident[weight.name]
                preloads.append(load_weight(f'weight.{len(preloads)}', group, offset, size, data, route))
    output_values = {}
    for name in outputs:
        pitch = values[name].storage_row_bytes
        output_values[name] = (storage.require_output(destination, rows, pitch)
                               if name == graph.output and destination is not None
                               else storage.allocate(rows, pitch, physical_rows=align(rows, 8)))
    output_value = output_values[graph.output]
    output_size = rows * output_value.row_bytes
    output_address = output_value.address
    tail_inputs = {t.name for t in graph.inputs if isinstance(bindings[t.name], (DDRValue, IndexedRows))
                   and t.shape[0] == rows and rows % 8}
    tail_size = max((7*t.storage_row_bytes for t in graph.inputs if t.name in tail_inputs), default=0)
    if any(values[name].row_bytes != values[name].storage_row_bytes for name in outputs):
        tail_size = max(tail_size, 16*tile_rows)
    tail_zero = place(bytes(tail_size)) if tail_size else None
    waves, pending = [], []
    modeled = 0
    next_w = 0
    share = share_weight_panels and overlap and not resident and bool(graph.weights)

    def merge_tiles(tiles):
        paired = len(tiles) == 2
        if not share or (not paired and not panel_scratch):
            return [cmd for tile in tiles for stage in tile for cmd in stage]
        first = tiles[0]
        second = tiles[1] if paired else None
        merged = [cmd for tile in tiles for cmd in tile[0]]

        def panel_use(index, panel):
            load, use0 = first[index+1][2*panel:2*panel+2]
            return load, use0, second[index+1][panel] if paired else None

        index = 0
        while index < len(ops):
            if index in window_panels:
                projection_end, end, sizes = window_panels[index]
                for panel in range(len(sizes)):
                    for projection in range(index, projection_end-1):
                        load, use0, use1 = panel_use(projection, panel)
                        merged.extend((load, use0))
                        if paired:
                            merged.append(use1)
                    load, use0, use1 = panel_use(projection_end-1, panel)
                    merged.extend((load, use0))
                    merged.extend(first[j+1][panel] for j in range(projection_end, end))
                    if paired:
                        merged.append(use1)
                        merged.extend(second[j+1][panel] for j in range(projection_end, end))
                index = end
                continue
            left = first[index+1]
            if not paired:
                merged.extend(left)
            elif ops[index].kind == 'matmul':
                # Only X0 emits the weight loads. Each W lease survives both
                # consumers; the physical hazard pass tracks both readers.
                panels = tuple(zip(left[::2], left[1::2], second[index+1], strict=True))
                if target.long_k_a_reuse and len(ops) == 1 and tile_rows == 16:
                    # Keep consecutive panels on the same X group while W0 and W1
                    # hold the two panel weights. The RTL retains one eight-row
                    # A slab across the consecutive full sixteen-row commands.
                    paired_commands = []
                    for p in range(0, len(panels)-1, 2):
                        load0, first0, second0 = panels[p]
                        load1, first1, second1 = panels[p+1]
                        consumers = (first0, first1, second0, second1)
                        if (all(cmd.payload[2] & 0xffff == 16 and cmd.payload[3] > 4608
                                for cmd in consumers)
                                and load0.writes[0].space != load1.writes[0].space):
                            paired_commands.extend((load0, first0, load1, first1, second0, second1))
                        else:
                            paired_commands.extend((*panels[p], *panels[p+1]))
                    if len(panels) % 2:
                        paired_commands.extend(panels[-1])
                    # The issue-order optimizer must keep same-group consumers adjacent
                    # on PE. Reads of disjoint W panels do not imply this cache lifetime.
                    prior = None
                    for command in paired_commands:
                        if command.engine == Engine.PE:
                            if prior is not None:
                                command = replace(command, after=(*command.after, prior))
                            prior = command.name
                        merged.append(command)
                else:
                    for panel in panels:
                        merged.extend(panel)
            else:
                merged.extend((*left, *second[index+1]))
            index += 1
        merged.extend(cmd for tile in tiles for cmd in tile[-1])
        return merged

    def panel_address(tensor, column):
        offset = 0 if tensor.name in panel_scratch else ELEMENT_BYTES[tensor.dtype]*column
        return x_offsets[tensor.name]+offset

    def panel_pitch(tensor, width):
        return width*ELEMENT_BYTES[tensor.dtype] if tensor.name in panel_scratch else tensor.row_bytes

    def wave(commands):
        if not overlap:
            commands = _serial_commands(commands)
        for page in _pages(commands, page_limit):
            for command in page:
                if command.name in estimates:
                    continue
                words = command.payload
                if command.engine == Engine.DMA:
                    estimates[command.name] = 32 + align(words[4]//16, read_beats_per_cycle)//read_beats_per_cycle
                elif command.engine == Engine.PE:
                    m, n = words[2] & 65535, words[2] >> 16
                    estimates[command.name] = 32 + m*n*words[3]//256
                else:
                    estimates[command.name] = 32 + words[2]*words[3]//8
            order, base, predicted = screen_tile_order(page, estimates, trials=12)
            waves.append(order if overlap else page)
            yield predicted if overlap else base

    for i, first in enumerate(range(0, rows, tile_rows)):
        current = []
        stage_ends = []
        if share:
            # Both X groups use the same alternating W sequence.
            next_w = 0
        live = min(tile_rows, rows-first)
        height = align(live, 8)
        group = f'X{i%2}'
        for j, inp in enumerate(graph.inputs):
            ref = ddr[inp.name]
            pitch = inp.storage_row_bytes
            row, count = (first, height) if inp.shape[0] == rows else (0, 1)
            if inp.name in tail_inputs and live < height:
                count = live
                current.append(dma_transfer(f'{i}.tail.{j}', group=group,
                               ddr=tail_zero, sram=x_offsets[inp.name]+live*pitch,
                               size=(height-live)*pitch))
            if isinstance(ref, IndexedRows):
                source = ref.source
                for dst, src, run in ref.runs(row, count):
                    current.append(dma_rows(f'{i}.input.{j}.{dst}', group=group,
                                   sram=x_offsets[inp.name]+dst*pitch,
                                   ddr=source.address+src*source.pitch, rows=run,
                                   row_bytes=pitch, sram_pitch=pitch, ddr_pitch=source.pitch))
            else:
                current.append(dma_rows(f'{i}.input.{j}', group=group, sram=x_offsets[inp.name],
                               ddr=ref.address+row*ref.pitch, rows=count, row_bytes=pitch,
                               sram_pitch=pitch, ddr_pitch=ref.pitch))
        for j, op in enumerate(ops):
            stage_ends.append(len(current))
            out = op.output
            args = tuple(values[name] for name in op.inputs)
            tag = f'{i}.op.{j}'
            if op.kind in ('view', 'reshape'):
                continue
            elif op.kind == 'matmul':
                key = args[1].name
                for panel, (column, width, size, data, route) in enumerate(weights[key]):
                    panel_tag = f'{tag}.{panel}'
                    if resident:
                        w_group, w = resident[key]
                    else:
                        w_group, w = f'W{projection_bank.get(j, next_w)}', 0
                        next_w ^= 1
                        if not share or i % 2 == 0:
                            current.append(load_weight(f'{panel_tag}.weight', w_group, w, size, data, route))
                    current.append(paired_projection(panel_tag, m=height, n=width, k=args[0].shape[1],
                                   a_group=group, b_group=w_group, c_group=group,
                                   a=x_offsets[args[0].name], b=w,
                                   c=panel_address(out,column), c_stride=panel_pitch(out,width),
                                   bf16=out.dtype == 'bf16', max_k=target.max_k))
                continue
            elif j in epilogue_panels:
                column = 0
                for panel, width in enumerate(epilogue_panels[j]):
                    def address(t):
                        return panel_address(t,column)

                    def pitch(t):
                        return panel_pitch(t,width)

                    name = f'{tag}.{panel}'
                    if op.kind in ACTIVATION_MODES:
                        command = activation_rows(name, group=group, rows=height, length=width,
                                    x=address(args[0]), y=address(out), x_stride=pitch(args[0]),
                                    y_stride=pitch(out), mode=ACTIVATION_MODES.index(op.kind),
                                    bf16=out.dtype == 'bf16')
                    elif op.kind == 'swiglu':
                        command = swiglu_rows(name, group=group, rows=height, columns=width,
                                    gate=address(args[0]), up=address(args[1]), output=address(out),
                                    gate_stride=pitch(args[0]), up_stride=pitch(args[1]),
                                    output_stride=pitch(out), input_bf16=args[0].dtype == 'bf16')
                    else:
                        command = broadcast_bias(name, group=group, rows=height, columns=width,
                                    a=address(args[0]), bias=address(args[1]), c=address(out),
                                    a_stride=pitch(args[0]),
                                    b_stride=0 if args[1].shape[0] == 1 else pitch(args[1]),
                                    c_stride=pitch(out), bf16=out.dtype == 'bf16',
                                    multiply=op.kind == 'mul', a_bf16=args[0].dtype == 'bf16',
                                    b_bf16=args[1].dtype == 'bf16')
                    current.append(command)
                    column += width
                continue
            elif op.kind in (*ACTIVATION_MODES, 'gelu_erf'):
                step = (12288 // height) // 8 * 8
                mode = 4 if op.kind == 'gelu_erf' else ACTIVATION_MODES.index(op.kind)
                for column in range(0, out.shape[1], step):
                    current.append(activation_rows(f'{tag}.{column}', group=group, rows=height,
                                    length=min(step, out.shape[1]-column),
                                    x=x_offsets[args[0].name]+4*column,
                                    y=x_offsets[out.name]+ELEMENT_BYTES[out.dtype]*column,
                                    x_stride=args[0].row_bytes, y_stride=out.row_bytes,
                                    mode=mode, bf16=out.dtype == 'bf16'))
                continue
            elif op.kind == 'swiglu':
                command = swiglu_rows(tag, group=group, rows=height, columns=out.shape[1],
                            gate=x_offsets[args[0].name], up=x_offsets[args[1].name],
                            output=x_offsets[out.name], gate_stride=args[0].row_bytes,
                            up_stride=args[1].row_bytes, output_stride=out.row_bytes,
                            input_bf16=args[0].dtype == 'bf16')
            elif op.kind == 'groupnorm':
                length = out.shape[1]//op.groups
                output_bytes = ELEMENT_BYTES[out.dtype]
                for g in range(op.groups):
                    offset = 4*g*length
                    current.append(layernorm_rows(f'{tag}.g{g}', group=group, rows=live, length=length,
                                   x=x_offsets[args[0].name]+offset, gamma=x_offsets[args[1].name]+offset,
                                   beta=x_offsets[args[2].name]+offset,
                                   y=x_offsets[out.name]+output_bytes*g*length,
                                   x_stride=args[0].row_bytes, y_stride=out.row_bytes,
                                   epsilon_bits=op.epsilon_bits, bf16=out.dtype == 'bf16',
                                   max_length=target.max_norm_width))
                continue
            elif op.kind == 'layernorm':
                command = layernorm_rows(tag, group=group, rows=height, length=out.shape[1],
                            x=x_offsets[args[0].name], gamma=x_offsets[args[1].name],
                            beta=x_offsets[args[2].name], y=x_offsets[out.name],
                            x_stride=args[0].row_bytes, y_stride=out.row_bytes,
                            epsilon_bits=op.epsilon_bits, bf16=out.dtype == 'bf16',
                            max_length=target.max_norm_width)
            elif op.kind == 'rmsnorm':
                if out.name in output_values and out.row_bytes != out.storage_row_bytes:
                    # OP3 masks unused lanes; clear these bytes before the
                    # output DMA transfers the full last beat of each row.
                    current.append(dma_rows(f'{tag}.pad', group=group, rows=live,
                                   ddr=tail_zero, sram=x_offsets[out.name]+out.storage_row_bytes-16,
                                   row_bytes=16, sram_pitch=out.storage_row_bytes, ddr_pitch=16))
                heads = out.shape[1] if len(out.shape) == 3 else 1
                norm_args = dict(group=group, length=out.shape[-1],
                            x=x_offsets[args[0].name], gamma=x_offsets[args[1].name],
                            y=x_offsets[out.name], x_stride=args[0].storage_row_bytes//heads,
                            y_stride=out.storage_row_bytes//heads,
                            epsilon_bits=op.epsilon_bits)
                if op.profile == FP32_RMSNORM_PROFILE:
                    command = fp32_rmsnorm_rows(tag, rows=live*heads, bf16=out.dtype == 'bf16', **norm_args)
                else:
                    command = rmsnorm_rows(tag, rows=height*heads, **norm_args,
                            post_gamma=op.profile == RMSNORM_POST_GAMMA_PROFILE,
                            max_length=target.max_rmsnorm_width,
                            exact_newton=op.profile == RMSNORM_NEWTON24_PROFILE)
            else:
                command = broadcast_bias(tag, group=group, rows=height, columns=out.shape[1],
                            a=x_offsets[args[0].name], bias=x_offsets[args[1].name], c=x_offsets[out.name],
                            a_stride=args[0].row_bytes,
                            b_stride=0 if args[1].shape[0] == 1 else args[1].row_bytes,
                            c_stride=out.row_bytes, bf16=out.dtype == 'bf16',
                            multiply=op.kind == 'mul', a_bf16=args[0].dtype == 'bf16',
                            b_bf16=args[1].dtype == 'bf16')
            current.append(command)
        stage_ends.append(len(current))
        for index, (name, value) in enumerate(output_values.items()):
            tag = f'{i}.output' if index == 0 else f'{i}.export.{index}'
            if isinstance(value, ScatteredRows):
                for local, physical, count in value.runs(first, live):
                    current.append(dma_rows(f'{tag}.{local}', group=group,
                                   sram=x_offsets[name]+local*value.row_bytes,
                                   ddr=value.source.address+physical*value.source.pitch, rows=count,
                                   row_bytes=value.row_bytes, sram_pitch=value.row_bytes,
                                   ddr_pitch=value.source.pitch, store=True))
            else:
                current.append(dma_rows(tag, group=group, sram=x_offsets[name],
                               ddr=value.address+first*value.pitch, rows=live, row_bytes=value.row_bytes,
                               sram_pitch=value.row_bytes, ddr_pitch=value.pitch, store=True))
        stage_ends.append(len(current))
        pending.append([current[start:end] for start,end in
                        zip((0,*stage_ends[:-1]), stage_ends, strict=True)])
        if i % 2 or first+live == rows:
            commands = merge_tiles(pending)
            if i < 2:
                commands = preloads + commands
            modeled += sum(wave(commands))
            pending.clear()
    pages = tuple(waves)
    order = None
    if mixed_row_issue_order and overlap:
        pages, order = choose_mixed_row_order(pages)
    if standalone:
        storage.encode(pages)
    return Program(image, pages, output_address, output_size, tile_rows, peak, modeled,
                   weight_load_bytes, 'resident' if resident or not graph.weights else 'streamed', dict(weight_routes),
                   align(rows, 8)-rows, output_value,
                   region_outputs=tuple(output_values.items()) if graph.exports else (),
                   mixed_row_order=order,
                   input_values=tuple((inp.name, ddr[inp.name]) for inp in graph.inputs
                                      if isinstance(ddr.get(inp.name), DDRValue)))


def _has_normalized_projection_fanout(graph, rows):
    """Find a local BF16 normalization result shared by weight projections."""
    producers = {op.output.name: op for op in graph.ops}
    exported = {graph.output, *graph.exports}
    weights = {tensor.name for tensor in graph.weights}
    for cast in graph.ops:
        if (cast.kind != 'cast' or cast.profile != CAST_PROFILE or len(cast.inputs) != 1
                or cast.output.dtype != 'bf16' or cast.output.shape[0] != rows
                or cast.output.name in exported):
            continue
        norm = producers.get(cast.inputs[0])
        if (norm is None or norm.kind != 'layernorm' or norm.profile != LAYERNORM_PROFILE
                or norm.output.dtype != 'fp32' or norm.output.shape != cast.output.shape):
            continue
        consumers = [op for op in graph.ops if cast.output.name in op.inputs]
        if len(consumers) >= 2 and all(
                op.kind == 'matmul' and op.profile == MATMUL_PROFILE and len(op.inputs) == 2
                and op.inputs[0] == cast.output.name and op.inputs[1] in weights for op in consumers):
            return True
    return False


def _can_fuse_row_exports(graph, rows, target):
    """Only try when branch fusion avoids a load and retains all weights."""
    # The spill policy and the cut policy must agree: reloading a matrix
    # per row stripe can cost much more than the shared activation read.
    used = Counter(name for op in graph.ops for name in set(op.inputs))
    if (not any(t.shape[0] == rows and used[t.name] > 1 for t in graph.inputs)
            and not _has_normalized_projection_fanout(graph, rows)):
        return False
    banks = [0, 0]
    for weight in sorted(graph.weights, key=lambda t: -t.shape[0]*t.row_bytes):
        slot = min(range(2), key=banks.__getitem__)
        banks[slot] += weight.shape[0]*weight.row_bytes
        if banks[slot] > CAPACITY['W0']:
            return False
    try:
        _, ops = legalize(graph, target=target)
        if any(op.kind == 'groupnorm' for op in ops):
            # Affine expansion changes the actual input leases.
            return False
        return _layout(graph.inputs, ops, (graph.output, *graph.exports), 8, rows) is not None
    except UnsupportedGraph:
        return False


def _compile_mixed_graph(graph, bindings, *, storage, destination, softmax_transposes, **options):
    """Partition a topological SSA graph at dependency and row-extent boundaries.

    A page retires before the next region replaces SRAM leases. DDR values
    carry the exact producer address and pitch between regions; no host reads
    or copies are needed. A row region retains its normal on-chip fusion.
    """
    standalone = storage is None
    if standalone:
        storage = GraphStorage(table=options['table'], payload_base=options['payload_base'])
    weights = {t.name: t for t in graph.weights}
    weight_names = set(weights)
    supplied = {t.name: t for t in (*graph.inputs, *graph.weights)}
    if (len(supplied) != len(graph.inputs)+len(graph.weights) or set(bindings) != set(supplied)
            or not 1 <= options['page_limit'] <= 256):
        raise UnsupportedGraph('Invalid mixed graph inputs or page limit')
    tensor = dict(supplied)
    uses = Counter((arg for op in graph.ops for arg in op.inputs))
    outputs = (graph.output, *graph.exports)
    uses.update(outputs)
    last_use = {name: index for index, op in enumerate(graph.ops) for name in op.inputs}
    last_use.update(dict.fromkeys(graph.exports, len(graph.ops)))
    for op in graph.ops:
        if (op.output.name in tensor or len(op.output.shape) not in (2, 3)
                or any(type(d) is not int or d < 1 for d in op.output.shape)
                or op.output.dtype not in ELEMENT_BYTES or not op.output.name
                or any(arg not in tensor for arg in op.inputs)):
            raise UnsupportedGraph(f'{op.output.name}: invalid SSA definition or forward reference')
        tensor[op.output.name] = op.output
    if (len(set(outputs)) != len(outputs) or not set(outputs) <= tensor.keys()-supplied.keys()
            or any(not uses[name] for name in tensor)):
        raise UnsupportedGraph('Expected distinct produced outputs and no dead definitions')
    if isinstance(destination, ScatteredRows):
        producer = next(op for op in graph.ops if op.output.name == graph.output)
        if isinstance(producer, (AttentionOp, Conv2DOp, ColumnSliceOp, ColumnConcatOp, AdjacentRoPEOp, HalfSplitRoPEOp,
                                 StreamGroupNormOp, MatrixTransposeOp, RowSoftmaxOp, BinarySoftmaxTanhOp,
                                 TokenTop1Op, KVDecodeOp)) or _wide_projection(producer, weights, options['target']):
            raise UnsupportedGraph('Static output stores require a row-region result')
        for value in bindings.values():
            source = value.source if isinstance(value, IndexedRows) else value
            if isinstance(source, DDRValue) and source.overlaps(destination.source):
                raise UnsupportedGraph('Static output view overlaps a live graph input')
    live = dict(bindings)
    pages, row_regions, observations, region_outputs = [], [], [], []
    concat_views = []
    kv_states = []
    placed_inputs: list[tuple[str, DDRValue]] = []
    input_names = {inp.name for inp in graph.inputs}
    streamed_weights = 0

    def bind_rows(layout):
        value = live[layout.name]
        pitch = layout.storage_row_bytes
        if isinstance(value, DDRValue):
            return storage.require(value, layout.shape[0], pitch)
        if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != layout.shape[0]*layout.row_bytes:
            raise UnsupportedGraph(f'{layout.name}: invalid row binding')
        data = value
        if pitch != layout.row_bytes:
            data = b''.join(bytes(value[pos:pos+layout.row_bytes]) + bytes(pitch-layout.row_bytes)
                            for pos in range(0, len(value), layout.row_bytes))
        live[layout.name] = DDRValue(storage, storage.place(data), layout.shape[0], pitch, pitch)
        return live[layout.name]

    def bind_destination(layout, index):
        view = storage.require(destination, layout.shape[0], layout.storage_row_bytes)
        for name, binding in live.items():
            if last_use.get(name, -1) < index:
                continue
            backing = binding.source if isinstance(binding, IndexedRows) else binding
            if isinstance(backing, DDRValue) and view.overlaps(backing):
                raise UnsupportedGraph(f'{layout.name}: destination overlaps active DDR binding {name}')
        return view

    def embedding_layout(op):
        if not options['target'].indexed_embedding or len(op.inputs) != 2 or any(n in weight_names for n in op.inputs):
            raise UnsupportedGraph('Target needs grouped OP17 indexed embedding and live inputs')
        ids, table = (tensor[name] for name in op.inputs)
        out = op.output
        if (ids.dtype != 'u32' or len(ids.shape) != 2 or ids.shape[1] != 1
                or table.dtype != 'bf16' or len(table.shape) != 2 or not 0 < table.shape[0] <= 65535
                or out.dtype != 'bf16' or out.shape != (ids.shape[0], table.shape[1])
                or out.row_bytes % 16 or out.name == graph.output and destination is not None):
            raise UnsupportedGraph('Expected U32 IDs and aligned BF16 embedding rows')
        return ids, table

    def resident_rope_match(index):
        if not options['resident_rms_rope'] or index + 3 >= len(graph.ops):
            return None
        split, norm, pack, rotate = graph.ops[index:index + 4]
        if (not isinstance(rotate, AdjacentRoPEOp) or rotate.profile != ADJACENT_ROPE_PROFILE
                or not all(isinstance(node, Op) for node in (split, norm, pack))
                or split.kind not in ('view', 'reshape') or pack.kind not in ('view', 'reshape')
                or norm.kind != 'rmsnorm' or len(split.inputs) != 1 or len(norm.inputs) != 2
                or norm.inputs[0] != split.output.name or pack.inputs != (norm.output.name,)
                or len(rotate.inputs) != 3 or rotate.inputs[0] != pack.output.name
                or any(uses[node.output.name] != 1 for node in (split, norm, pack))
                or any(name in weight_names for name in (split.inputs[0], norm.inputs[1], *rotate.inputs[1:]))
                or rotate.output.name == graph.output and destination is not None):
            return None
        src, gamma = tensor[split.inputs[0]], tensor[norm.inputs[1]]
        cosine, sine = (tensor[name] for name in rotate.inputs[1:])
        width, prefix = rotate.head_width, rotate.prefix_rows
        if (len(src.shape) != 2 or src.dtype != 'bf16'
                or type(width) is not int or not 8 <= width <= 1024 or width % 8
                or type(prefix) is not int or not 0 <= prefix < src.shape[0]
                or norm.profile not in (RMSNORM_PROFILE, RMSNORM_POST_GAMMA_PROFILE, RMSNORM_NEWTON24_PROFILE)
                or gamma.shape != (1, width) or split.output.shape != (src.shape[0], src.shape[1] // width, width)
                or src.shape[1] % width or pack.output.shape != src.shape
                or rotate.output.shape != src.shape or rotate.output.dtype != 'bf16'
                or cosine.shape != (src.shape[0] - prefix, width // 2) or sine.shape != cosine.shape
                or cosine.dtype != 'fp32' or sine.dtype != 'fp32'
                or 3 * src.row_bytes + 6 * width > CAPACITY['X0']):
            return None
        try:
            legalize(Graph((src, gamma), (), (split, norm, pack), pack.output.name),
                     target=options['target'])
        except UnsupportedGraph:
            return None
        return norm, rotate, (src, gamma, cosine, sine)

    read_beats_per_cycle = options['read_beats_per_cycle']
    i = 0
    while i < len(graph.ops):
        op = graph.ops[i]
        if _wide_projection(op, weights, options['target']):
            from opennpu.lowering.dense_band import lower_small_m_panel_stream

            a, w = (tensor[name] for name in op.inputs)
            out = op.output
            legalize(Graph((a,), (w,), (op,), out.name), target=options['target'])
            source = bind_rows(a)
            raw = live[w.name]
            if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) != 2*prod(w.shape):
                raise UnsupportedGraph('Wide projection requires packed immutable BF16 weights')
            dst = (bind_destination(out, i) if out.name == graph.output and destination is not None
                   else storage.allocate(out.shape[0], out.row_bytes))
            commands = lower_small_m_panel_stream(
                storage, options['target'], source, dst, k=w.shape[1], n=w.shape[0], weights=raw,
                dpb1=options['dpb1_enabled'], page_limit=options['page_limit'],
                read_beats_per_cycle=options['read_beats_per_cycle'])
            if not commands:
                raise UnsupportedGraph('Wide projection panel scratch exceeds target limits')
            if not options['overlap']:
                commands = tuple(_serial_commands(page) for page in commands)
            pages.extend(commands)
            streamed_weights += sum(s.end - s.start for page in commands for cmd in page
                                    if any(w.space in ('W0', 'W1') for w in cmd.writes)
                                    for s in cmd.reads if s.space == 'DDR')
            live[out.name] = dst
            region_outputs.append((out.name, dst))
            i += 1
            continue
        if isinstance(op, TokenTop1Op):
            out = op.output
            if len(op.inputs) != 2 or any(name in weight_names for name in op.inputs):
                raise UnsupportedGraph('Token Top1 requires live logits and a seed word')
            logits, seed = (tensor[name] for name in op.inputs)
            if (len(logits.shape) != 2 or logits.shape[0] != 1 or logits.dtype not in ('bf16', 'fp32')
                    or seed.shape != (1, 4) or seed.dtype != 'u32' or out.shape != (1, 1) or out.dtype != 'u32'):
                raise UnsupportedGraph('Expected one floating-point logit row and a U32 token with a 16-byte seed')
            refs = dict(logits=bind_rows(logits), seed=bind_rows(seed), count=logits.shape[1], dtype=logits.dtype)
            dst = (bind_destination(out, i) if out.name == graph.output and destination is not None
                   else storage.allocate(1, 16))
            nxt = graph.ops[i+1] if i+1 < len(graph.ops) else None
            try:
                fused = False
                if (options['overlap'] and options['page_limit'] >= 6 and isinstance(nxt, TokenEmbeddingOp)
                        and len(nxt.inputs) == 2 and nxt.inputs[0] == out.name
                        and nxt.inputs[1] in live):
                    _, table = embedding_layout(nxt)
                    if table.shape[0] == logits.shape[1]:
                        embedding = storage.allocate(1, nxt.output.row_bytes)
                        pages.append(lower_token_embedding(storage, **refs, token=dst,
                                                           table=bind_rows(table), embedding=embedding))
                        live[nxt.output.name] = embedding
                        region_outputs.append((nxt.output.name, embedding))
                        i += 1
                        fused = True
                if not fused:
                    pages.extend(_pages(lower_token_top1(storage, **refs, token=dst), options['page_limit']))
            except ValueError as exc:
                raise UnsupportedGraph(f'{out.name}: {exc}') from exc
            live[out.name] = dst
            region_outputs.append((out.name, dst))
            i += 1
            continue
        if isinstance(op, TokenEmbeddingOp):
            ids, table = embedding_layout(op)
            raw = op.output
            index_rows, table_rows = (bind_rows(layout) for layout in (ids, table))
            norm = graph.ops[i+1] if i+1 < len(graph.ops) else None
            if (options['overlap'] and isinstance(norm, Op) and norm.kind == 'rmsnorm'
                    and len(norm.inputs) == 2 and norm.inputs[0] == raw.name
                    and (norm.output.name != graph.output or destination is None)
                    and norm.profile == RMSNORM_PROFILE and norm.inputs[1] in live):
                coeff = tensor[norm.inputs[1]]
                try:
                    legalize(Graph((raw, coeff), (), (norm,), norm.output.name), target=options['target'])
                except UnsupportedGraph:
                    pass
                else:
                    export_raw = uses[raw.name] > 1
                    splits = (True, False) if options['embedding_split_groups'] else (False,)
                    for split in splits:
                        if embedding_rmsnorm_bands(raw.shape[0], raw.row_bytes, split_groups=split,
                                                   export_embedding=export_raw, page_limit=options['page_limit']):
                            gamma = bind_rows(coeff)
                            dst = storage.allocate(raw.shape[0], raw.row_bytes)
                            raw_dst = storage.allocate(raw.shape[0], raw.row_bytes) if export_raw else None
                            commands = lower_embedding_rmsnorm(
                                storage, ids=index_rows, table=table_rows, gamma=gamma, embedding=raw_dst,
                                normalized=dst, epsilon_bits=norm.epsilon_bits,
                                max_width=options['target'].max_rmsnorm_width,
                                split_groups=split, page_limit=options['page_limit'])
                            pages.append(commands)
                            live[norm.output.name] = dst
                            region_outputs.append((norm.output.name, dst))
                            if raw_dst is not None:
                                live[raw.name] = raw_dst
                                region_outputs.append((raw.name, raw_dst))
                            break
                    else:
                        commands = None
                    if commands is not None:
                        i += 2
                        continue
            dst = storage.allocate(raw.shape[0], raw.row_bytes)
            pages.extend(lower_embedding_gather(
                storage, ids=index_rows, table=table_rows, embedding=dst, page_limit=options['page_limit']))
            live[raw.name] = dst
            region_outputs.append((raw.name, dst))
            i += 1
            continue
        fused = resident_rope_match(i)
        if fused is not None and all(isinstance(live.get(layout.name), (DDRValue, bytes, bytearray, memoryview))
                                     for layout in fused[-1]):
            norm, rotate, layouts = fused
            operands = []
            for layout in layouts:
                value = live[layout.name]
                if not isinstance(value, DDRValue):
                    if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != layout.shape[0] * layout.row_bytes:
                        raise UnsupportedGraph('Resident RMSNorm and RoPE require packed or live DDR rows')
                    value = DDRValue(storage, storage.place(value), layout.shape[0], layout.row_bytes, layout.row_bytes)
                    live[layout.name] = value
                operands.append(storage.require(value, layout.shape[0], layout.row_bytes))
            output = storage.allocate(rotate.output.shape[0], rotate.output.row_bytes)
            commands = lower_resident_rms_rope(
                rotate, *operands, output, epsilon_bits=norm.epsilon_bits,
                post_gamma=norm.profile == RMSNORM_POST_GAMMA_PROFILE,
                exact_newton=norm.profile == RMSNORM_NEWTON24_PROFILE,
                max_length=options['target'].max_rmsnorm_width,
                max_tile_rows=options['max_tile_rows'], overlap=options['overlap'],
            )
            pages.extend(_pages(commands, options['page_limit']))
            live[rotate.output.name] = output
            region_outputs.append((rotate.output.name, output))
            i += 4
            continue
        if isinstance(op, (RowSoftmaxOp, BinarySoftmaxTanhOp)):
            is_tanh = isinstance(op, BinarySoftmaxTanhOp)
            dtype = 'bf16' if is_tanh else 'fp32'
            operation = 'Binary Softmax tanh' if is_tanh else 'Row Softmax'
            if is_tanh and not options['target'].binary_softmax_tanh:
                raise UnsupportedGraph('Target does not provide compact binary Softmax tanh OP14')
            if len(op.inputs) != 1 or op.inputs[0] in weight_names:
                raise UnsupportedGraph(f'{operation} needs one live {dtype} tensor')
            src = tensor[op.inputs[0]]
            out = op.output
            if (len(src.shape) != 2 or src.dtype != dtype or out.dtype != dtype
                    or src.shape != out.shape or src.row_bytes % 16):
                raise UnsupportedGraph(f'{operation} requires identical aligned {dtype} input and output shapes')
            value = live[src.name]
            if not isinstance(value, DDRValue):
                if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != src.shape[0]*src.row_bytes:
                    raise UnsupportedGraph(f'{operation} requires packed bytes or live DDR rows')
                value = DDRValue(storage, storage.place(value), src.shape[0], src.row_bytes, src.row_bytes)
                live[src.name] = value
            storage.require(value, src.shape[0], src.row_bytes)
            plan = softmax_transposes.get(out.name) if not is_tanh else None
            if plan is not None:
                output = storage.allocate(plan.output.shape[0], plan.output.row_bytes)
                commands = lower_softmax_transpose(op, plan, value, output, storage=storage,
                                                   target=options['target'], overlap=options['overlap'])
                pages.extend(_pages(commands, options['page_limit']))
                live[plan.output.name] = output
                region_outputs.append((plan.output.name, output))
                i += 3
                continue
            output = (storage.require(destination, out.shape[0], out.row_bytes)
                      if out.name == graph.output and destination is not None
                      else storage.allocate(out.shape[0], out.row_bytes))
            if is_tanh:
                commands = lower_binary_softmax_tanh(op, value, output, overlap=options['overlap'])
            else:
                commands = lower_row_softmax(op, value, output, storage=storage,
                                             target=options['target'], overlap=options['overlap'])
            pages.extend(_pages(commands, options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, MatrixTransposeOp):
            if len(op.inputs) != 1 or op.inputs[0] in weight_names:
                raise UnsupportedGraph('Transpose requires one live BF16 matrix')
            source_layout = tensor[op.inputs[0]]
            out = op.output
            if (len(source_layout.shape) != 2 or source_layout.dtype != 'bf16' or out.dtype != 'bf16'
                    or out.shape != source_layout.shape[::-1] or any(n % 16 for n in source_layout.shape)):
                raise UnsupportedGraph('Transpose requires BF16 axes divisible by 16')
            source = live[source_layout.name]
            if not isinstance(source, DDRValue):
                if (not isinstance(source, (bytes, bytearray, memoryview))
                        or len(source) != source_layout.shape[0]*source_layout.row_bytes):
                    raise UnsupportedGraph('Transpose requires packed bytes or a live matrix')
                source = DDRValue(storage, storage.place(source), source_layout.shape[0],
                                  source_layout.row_bytes, source_layout.row_bytes)
                live[source_layout.name] = source
            storage.require(source, source_layout.shape[0], source_layout.row_bytes)
            if out.name == graph.output and destination is not None:
                output = storage.require_output(destination, out.shape[0], out.row_bytes)
            else:
                output = storage.allocate(out.shape[0], out.row_bytes)
            if output.overlaps(source):
                raise UnsupportedGraph('Transpose output overlaps its live input')
            pages.extend(_pages(lower_transpose(op, source, output, overlap=options['overlap'],
                                                dense=options['target'].dense_transpose),
                                options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, StreamGroupNormOp):
            if not options['target'].streaming_groupnorm:
                raise UnsupportedGraph('Target does not provide streaming GroupNorm OP19')
            if len(op.inputs) != 3 or any(name in weight_names for name in op.inputs):
                raise UnsupportedGraph('Streaming GroupNorm requires a channel-first activation and affine values')
            source_layout, gamma, beta = (tensor[name] for name in op.inputs)
            try:
                geometry = stream_groupnorm_geometry(op, source_layout, gamma, beta)
            except ValueError as error:
                raise UnsupportedGraph(str(error)) from error
            rows = source_layout.shape[0]
            source = live[source_layout.name]
            if not isinstance(source, DDRValue):
                if (not isinstance(source, (bytes, bytearray, memoryview))
                        or len(source) != rows * source_layout.row_bytes):
                    raise UnsupportedGraph('Streaming GroupNorm requires packed bytes or a live channel view')
                source = DDRValue(storage, storage.place(source), rows, source_layout.row_bytes,
                                  source_layout.row_bytes)
                live[source_layout.name] = source
            storage.require(source, rows, source_layout.row_bytes)
            out = op.output
            if out.name == graph.output and destination is not None:
                output = storage.require_output(destination, rows, out.row_bytes)
                if output.overlaps(source):
                    raise UnsupportedGraph('Streaming GroupNorm output overlaps the live input')
            else:
                output = storage.allocate(rows, out.row_bytes)
            commands = lower_stream_groupnorm(op, geometry, source,
                (live[gamma.name], live[beta.name]), output, storage=storage, overlap=options['overlap'])
            pages.extend(_pages(commands, options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, HalfSplitRoPEOp):
            if (len(op.inputs) != 3 or any(name in weight_names for name in op.inputs)
                    or op.profile != HALF_SPLIT_ROPE_PROFILE or type(op.head_width) is not int
                    or not 8 <= op.head_width <= 1024 or op.head_width % 8):
                raise UnsupportedGraph('Half-split RoPE requires FP32 heads and FP32 coefficient tables')
            src, cos, sin = (tensor[name] for name in op.inputs)
            out = op.output
            rows = src.shape[0]
            table_shape = (rows, op.head_width // 2)
            if (len(src.shape) != 2 or src.shape[1] % op.head_width or src.shape != out.shape
                    or src.dtype != 'fp32' or out.dtype != 'bf16' or cos.shape != table_shape
                    or sin.shape != table_shape or cos.dtype != 'fp32' or sin.dtype != 'fp32'):
                raise UnsupportedGraph('Invalid half-split RoPE operand geometry')

            operands = []
            for layout in (src, cos, sin):
                value = live[layout.name]
                rows_in, pitch = layout.shape[0], layout.row_bytes
                if not isinstance(value, DDRValue):
                    if (not isinstance(value, (bytes, bytearray, memoryview))
                            or len(value) != rows_in * pitch):
                        raise UnsupportedGraph('Half-split RoPE operands must be packed bytes or live DDR rows')
                    value = DDRValue(storage, storage.place(value), rows_in, pitch, pitch)
                    live[layout.name] = value
                operands.append(storage.require(value, rows_in, pitch))
            if out.name == graph.output and destination is not None:
                output = storage.require_output(destination, rows, out.row_bytes)
                if any(output.overlaps(operand) for operand in operands):
                    raise UnsupportedGraph('Half-split RoPE output overlaps a live operand')
            else:
                output = storage.allocate(rows, out.row_bytes)
            commands = lower_half_split_rope(op, *operands, output,
                                             max_tile_rows=options['max_tile_rows'], overlap=options['overlap'])
            pages.extend(_pages(commands, options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, AdjacentRoPEOp):
            if (len(op.inputs) != 3 or any(name in weight_names for name in op.inputs)
                    or op.profile != ADJACENT_ROPE_PROFILE
                    or type(op.head_width) is not int or not 8 <= op.head_width <= 1024
                    or op.head_width % 8 or type(op.prefix_rows) is not int):
                raise UnsupportedGraph('Adjacent RoPE requires BF16 heads and FP32 coefficient tables')
            src, cos, sin = (tensor[name] for name in op.inputs)
            out = op.output
            rows = src.shape[0]
            table_shape = (rows - op.prefix_rows, op.head_width // 2)
            if (len(src.shape) != 2 or src.shape[1] % op.head_width or src.shape != out.shape
                    or src.dtype != out.dtype or src.dtype != 'bf16'
                    or not 0 <= op.prefix_rows < rows or cos.shape != table_shape
                    or sin.shape != table_shape or cos.dtype != 'fp32' or sin.dtype != 'fp32'):
                raise UnsupportedGraph('Adjacent RoPE geometry requires coefficients only for active rows')

            operands = []
            for layout in (src, cos, sin):
                value = live[layout.name]
                rows_in, pitch = layout.shape[0], layout.row_bytes
                if not isinstance(value, DDRValue):
                    if (not isinstance(value, (bytes, bytearray, memoryview))
                            or len(value) != rows_in * pitch):
                        raise UnsupportedGraph('Adjacent RoPE operands must be packed bytes or live DDR rows')
                    value = DDRValue(storage, storage.place(value), rows_in, pitch, pitch)
                    live[layout.name] = value
                operands.append(storage.require(value, rows_in, pitch))
            if out.name == graph.output and destination is not None:
                output = storage.require_output(destination, rows, out.row_bytes)
                if any(output.overlaps(operand) for operand in operands):
                    raise UnsupportedGraph('Adjacent RoPE output overlaps a live operand')
            else:
                output = storage.allocate(rows, out.row_bytes)
            commands = lower_adjacent_rope(op, *operands, output,
                                           max_tile_rows=options['max_tile_rows'], overlap=options['overlap'])
            pages.extend(_pages(commands, options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, ColumnConcatOp):
            out = op.output
            args = tuple(tensor[name] for name in op.inputs)
            if (len(args) < 2 or any(name in weight_names for name in op.inputs)
                    or len(out.shape) != 2 or any(len(t.shape) != 2 or t.dtype != out.dtype
                        or t.shape[0] != out.shape[0] or t.row_bytes % 16 for t in args)
                    or sum(t.shape[1] for t in args) != out.shape[1]):
                raise UnsupportedGraph('Column concat requires aligned tensors with matching rows and dtype')
            operands = []
            for arg in args:
                value = live[arg.name]
                if not isinstance(value, DDRValue):
                    if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != arg.shape[0]*arg.row_bytes:
                        raise UnsupportedGraph('Column concat requires packed bytes or live DDR rows')
                    value = DDRValue(storage, storage.place(value), arg.shape[0], arg.row_bytes, arg.row_bytes)
                    live[arg.name] = value
                operands.append(storage.require(value, arg.shape[0], arg.row_bytes))
            output = (storage.require(destination, out.shape[0], out.row_bytes)
                      if out.name == graph.output and destination is not None
                      else storage.allocate(out.shape[0], out.row_bytes))
            commands = tuple(lower_column_concat(op, operands, output, max_tile_rows=options['max_tile_rows'],
                                                 overlap=options['overlap']))
            consumers = [node for node in graph.ops if out.name in node.inputs]
            if (standalone and out.name not in outputs and consumers and
                    all(isinstance(node, Op) and node.kind == 'matmul' and node.profile == MATMUL_PROFILE
                        and node.inputs[0] == out.name for node in consumers)):
                concat_views.append(ConcatView(op, tuple(operands), output, commands))
            pages.extend(_pages(commands, options['page_limit']))
            live[out.name] = output
            region_outputs.append((out.name, output))
            i += 1
            continue
        if isinstance(op, ColumnSliceOp):
            if (len(op.inputs) != 1 or op.inputs[0] in weight_names or type(op.start) is not int
                    or op.start < 0 or (op.output.name == graph.output and destination is not None)):
                raise UnsupportedGraph('Column slice requires an aligned live activation')
            name, = op.inputs
            layout = tensor[name]
            out = op.output
            if (len(layout.shape) != 2 or len(out.shape) != 2 or layout.dtype != out.dtype
                    or layout.shape[0] != out.shape[0] or op.start+out.shape[1] > layout.shape[1]):
                raise UnsupportedGraph('Column slice does not match its source shape')
            value = live[name]
            if not isinstance(value, DDRValue):
                if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != layout.shape[0]*layout.row_bytes:
                    raise UnsupportedGraph('Column slice needs packed bytes or a live tensor')
                value = DDRValue(storage, storage.place(value), layout.shape[0], layout.row_bytes, layout.row_bytes)
                live[name] = value
            storage.require(value, layout.shape[0], layout.row_bytes)
            view = value.columns(op.start*ELEMENT_BYTES[out.dtype],out.row_bytes)
            live[out.name] = view
            region_outputs.append((out.name,view))
            i += 1
            continue
        if isinstance(op, Conv2DOp):
            if len(op.inputs) not in (2,3) or op.inputs[0] in weight_names or op.inputs[1] not in weight_names:
                raise UnsupportedGraph('Conv2D needs a live activation and immutable filters')
            signal,weights=(tensor[name] for name in op.inputs[:2])
            oh,ow=conv_geometry(op.input_hw,op.kernel,op.stride,op.dilation,op.padding)
            if (len(signal.shape)!=2 or len(weights.shape)!=2 or signal.dtype!='bf16' or weights.dtype!='bf16'
                    or signal.shape[0]!=prod(op.input_hw)
                    or weights.shape[1]!=signal.shape[1]*prod(op.kernel)
                    or op.output.dtype!='fp32' or op.output.shape!=(oh*ow,weights.shape[0])):
                raise UnsupportedGraph('Conv2D activation, filters and output shapes disagree')
            x=live[signal.name]
            if not isinstance(x,DDRValue):
                if not isinstance(x,(bytes,bytearray,memoryview)) or len(x)!=signal.shape[0]*signal.row_bytes:
                    raise UnsupportedGraph('Conv2D requires an aligned live DDR image')
                x=DDRValue(storage,storage.place(x),signal.shape[0],signal.row_bytes,signal.row_bytes)
                if signal.name in input_names:
                    placed_inputs.append((signal.name, x))
            raw=live[weights.name]
            if not isinstance(raw,(bytes,bytearray,memoryview)) or len(raw)!=weights.shape[0]*weights.row_bytes:
                raise UnsupportedGraph('Conv2D requires constant BF16 filter bytes')

            bias=None
            if len(op.inputs)==3:
                coeff=tensor[op.inputs[2]]
                bias=live[coeff.name]
                if (coeff.dtype!='fp32' or coeff.shape!=(1,weights.shape[0])
                        or not isinstance(bias,(bytes,bytearray,memoryview)) or len(bias)!=coeff.row_bytes):
                    raise UnsupportedGraph('Conv2D bias requires one constant FP32 row')

            def pack(column,width,padded):
                row=weights.row_bytes
                panel=b''.join(bytes(raw[j*row:j*row+row]).ljust(2*padded,b'\0')
                               for j in range(column,min(column+width,weights.shape[0])))
                panel=panel.ljust(2*width*padded,b'\0')
                return _packed_weight(Tensor('panel',(width,padded),'bf16'),panel)

            addend = None
            result = op.output
            if (options['panel_epilogues'] and uses[result.name] == 1 and result.shape[1] % 16 == 0
                    and i+1 < len(graph.ops)):
                consumer = graph.ops[i+1]
                if (isinstance(consumer, Op) and consumer.kind == 'add' and consumer.profile == ADD_PROFILE
                        and len(consumer.inputs) == 2 and consumer.inputs[0] == result.name
                        and consumer.inputs[1] in live and consumer.inputs[1] not in weight_names
                        and consumer.output.shape == result.shape and consumer.output.dtype == 'fp32'):
                    name = consumer.inputs[1]
                    operand = tensor[name]
                    value = live[name]
                    if operand.dtype == 'fp32' and operand.shape == result.shape:
                        extent = operand.shape[0]*operand.row_bytes
                        if isinstance(value, (bytes, bytearray, memoryview)) and len(value) == extent:
                            value = DDRValue(storage, storage.place(value), operand.shape[0],
                                             operand.row_bytes, operand.row_bytes)
                            live[name] = value
                        if isinstance(value, DDRValue) and not (
                                consumer.output.name == graph.output and isinstance(destination, DDRValue)
                                and value.overlaps(destination)):
                            addend = value
                            result = consumer.output
            out,groups=lower_conv(op,x,storage=storage,target=options['target'],pack_weight=pack,bias=bias,
                                 destination=destination if result.name==graph.output else None,
                                 overlap=options['overlap'],page_limit=options['page_limit'],
                                 share_weight_panels=options['share_weight_panels'],addend=addend)
            pages.extend(groups)
            live[result.name]=out
            region_outputs.append((result.name,out))
            i+=2 if addend is not None else 1
            continue
        if isinstance(op, KVDecodeOp):
            target = options['target']
            if (len(op.inputs) != 5 or any(name in weight_names for name in op.inputs)
                    or any(type(n) is not int or n < 1 for n in (op.kv_heads, op.head_width))
                    or op.head_width % 8
                    or any(type(flag) is not bool for flag in (op.copy_prefix, op.share_kv, op.overlap_value_install))):
                raise UnsupportedGraph('KV decode requires live Q, K, V and aligned cache head geometry')
            if (op.softmax_profile != TREE_SOFTMAX and
                    (op.softmax_profile != ORDERED_SOFTMAX or not target.ordered_softmax)):
                raise UnsupportedGraph('KV decode Softmax profile is not supported by the target')
            if type(op.scale_bits) is not int or not 0 < op.scale_bits < 0x7f800000:
                raise UnsupportedGraph('KV decode requires a finite positive FP32 scale')
            q, k, v, cache_k, cache_v = args = tuple(tensor[name] for name in op.inputs)
            cache_heads, width = op.kv_heads, op.head_width
            capacity = cache_k.shape[0] if cache_k.shape else 0
            if (type(capacity) is not int or type(op.valid) is not int
                    or not 0 <= op.valid < min(capacity, target.max_attention_keys)):
                raise UnsupportedGraph('Expected an in-range KV append on the selected target')
            if (any(t.dtype != 'bf16' or len(t.shape) not in (2, 3)
                    or any(type(dim) is not int or dim < 1 for dim in t.shape) for t in args)
                    or q.shape[0] != 1 or q.shape[-1] % width or op.output.shape != q.shape
                    or op.output.dtype != 'bf16' or (len(q.shape) == 3 and q.shape[-1] != width)
                    or q.row_bytes % (2*cache_heads*width)):
                raise UnsupportedGraph('KV decode requires one BF16 query token with integral GQA sharing')
            for t, rows in ((k, 1), (v, 1), (cache_k, capacity), (cache_v, capacity)):
                if t.shape not in ((rows, cache_heads*width), (rows, cache_heads, width)):
                    raise UnsupportedGraph('KV decode requires compact token-major BF16 cache rows')
            if not op.copy_prefix and any(uses[t.name] != 1 for t in (cache_k, cache_v)):
                raise UnsupportedGraph('In-place KV cache bindings require a single graph consumer')
            query, key, value, cached_key, cached_value = map(bind_rows, args)
            if not op.copy_prefix:
                dst = destination.source if isinstance(destination, ScatteredRows) else destination
                for name, cache in ((cache_k.name, cached_key), (cache_v.name, cached_value)):
                    for live_name, binding in live.items():
                        ref = binding.source if isinstance(binding, IndexedRows) else binding
                        if live_name != name and isinstance(ref, DDRValue) and cache.overlaps(ref):
                            raise UnsupportedGraph('In-place KV cache overlaps another live graph binding')
                    if isinstance(dst, DDRValue) and cache.overlaps(dst):
                        raise UnsupportedGraph('In-place KV cache overlaps the graph output destination')
            try:
                decoded = lower_kv_decode(
                    KVState(cached_key, cached_value, op.valid, cache_heads, width),
                    query=query, key=key, value=value, scale_bits=op.scale_bits,
                    softmax_profile=op.softmax_profile, ordered_sum_supported=target.ordered_softmax,
                    copy_prefix=op.copy_prefix, share_kv=op.share_kv, max_keys=target.max_attention_keys,
                    destination=destination if op.output.name == graph.output else None,
                    overlap=options['overlap'], page_limit=options['page_limit'],
                    overlap_value_install=op.overlap_value_install and op.share_kv and not op.copy_prefix)
            except ValueError as exc:
                raise UnsupportedGraph(f'{op.output.name}: {exc}') from exc
            pages.extend(decoded.pages)
            live[op.output.name] = decoded.context
            region_outputs.append((op.output.name, decoded.context))
            kv_states.append((op.output.name, decoded.state))
            i += 1
            continue
        if isinstance(op, AttentionOp):
            if len(op.inputs) != 3 or weight_names.intersection(op.inputs):
                raise UnsupportedGraph('Attention requires three activation inputs')
            q, k, v = (tensor[name] for name in op.inputs)
            m, n, d = op.head.queries, op.head.keys, op.head.width
            windows = op.window_visibility
            if windows and (op.visibility is not None or op.observe or
                            any(not isinstance(view, AttentionVisibility) for view in windows)):
                raise UnsupportedGraph('Windowed Attention requires local visibility and aggregate context output')
            count = len(windows) if windows else 1
            if (d < 1 or d % 8 or any(len(t.shape) != 2 or t.dtype != 'bf16' for t in (q,k,v))
                    or q.shape[0] != m*count or k.shape[0] != n*count or v.shape != k.shape
                    or q.shape[1] % d or k.shape[1] % d
                    or (q.shape[1]//d) % (k.shape[1]//d)
                    or op.output.shape != q.shape or op.output.dtype != 'bf16'):
                raise UnsupportedGraph('Attention head dimensions do not match Q/K/V and context')
            inputs = []
            for t in (q,k,v):
                value = live[t.name]
                if not isinstance(value, DDRValue):
                    if not isinstance(value, (bytes, bytearray, memoryview)) or len(value) != t.shape[0]*t.row_bytes:
                        raise UnsupportedGraph(f'{t.name}: expected exact BF16 bytes or a live DDR value')
                    value = DDRValue(storage,storage.place(value),t.shape[0],t.row_bytes,t.row_bytes)
                    live[t.name] = value
                storage.require(value,t.shape[0],t.row_bytes)
                inputs.append(value)
            output = destination if op.output.name==graph.output else None
            if windows:
                output = (storage.allocate(q.shape[0],q.row_bytes) if output is None
                          else storage.require(output,q.shape[0],q.row_bytes))
                if any(output.overlaps(value) for value in inputs):
                    raise UnsupportedGraph('Windowed Attention output overlaps an input')
            for index,visibility in enumerate(windows or (op.visibility,)):
                head_views = []
                for value, rows in zip(inputs,(m,n,n),strict=True):
                    part = value.row_slice(index*rows,rows)
                    head_views.append(tuple(part.columns(j,2*d) for j in range(0,value.row_bytes,2*d)))
                mask, masks = lower_visibility(visibility, m, n, op.mask, op.masks)
                head_args = dict(q=head_views[0],k=head_views[1],v=head_views[2],mask=mask,masks=masks,
                                 storage=storage,destination=output.row_slice(index*m,m) if windows else output,
                                 overlap=options['overlap'],page_limit=options['page_limit'])
                if op.head.softmax_profile == ONLINE_ATTENTION_PROFILE:
                    maximum = options['target'].max_online_attention_keys
                    if not maximum or n>maximum:
                        raise UnsupportedGraph(f'Online Attention requires {n} keys; selected target supports {maximum}')
                    if op.observe or op.head.rope is not None or op.head.score_bias is not None or op.score_biases is not None:
                        raise UnsupportedGraph('Online Attention requires projected Q/K and no score bias or observations')
                    lowered = lower_online(op.head,max_keys=maximum,
                                           batch_rows=options['target'].online_attention_batch_rows,
                                           retain_kv=options['retain_online_kv'],**head_args)
                else:
                    max_keys = options['target'].max_attention_keys
                    if n > max_keys:
                        raise UnsupportedGraph(f'Exact attention requires {n} keys; selected target supports {max_keys}')
                    lowered = compile_grouped_heads(op.head,observe=op.observe,
                               ordered_sum_supported=options['target'].ordered_softmax,max_keys=max_keys,
                               exact_softmax_scale=options['target'].exact_softmax_scale,
                               score_biases=op.score_biases,joint_heads=options['joint_attention_heads'],**head_args)
                pages.extend(lowered.pages)
                if op.observe:
                    observations.append((op.output.name, lowered.context, lowered.heads))
            result = output if windows else lowered.context
            live[op.output.name] = result
            region_outputs.append((op.output.name, result))
            i += 1
            continue

        # Find the largest same-row region. Vertices with different M (for
        # example Q versus KV in cross-attention) keep separate tile loops.
        rows = op.output.shape[0]
        j = i
        while j < len(graph.ops):
            candidate = graph.ops[j]
            if (isinstance(candidate, (AttentionOp, Conv2DOp, ColumnSliceOp, ColumnConcatOp, AdjacentRoPEOp, HalfSplitRoPEOp,
                                       StreamGroupNormOp, MatrixTransposeOp, RowSoftmaxOp,
                                       BinarySoftmaxTanhOp, TokenEmbeddingOp, TokenTop1Op, KVDecodeOp))
                    or _wide_projection(candidate, weights, options['target'])
                    or candidate.output.shape[0] != rows
                    or (j != i and resident_rope_match(j) is not None)):
                break
            j += 1
        if (options['normalized_projection_fanout'] and options['overlap']
                and options['page_limit']==256):
            from opennpu.lowering.normalized_fanout import lower as lower_fanout, match as match_fanout

            projected = None
            for start in range(i,j):
                plan = match_fanout(graph.ops,start,j,tensor,uses,weight_names,target=options['target'],
                                    max_tile_rows=options['max_tile_rows'])
                if plan is None or (destination is not None and any(
                        branch.output.name==graph.output for branch in plan.branches)):
                    continue
                if start > i:
                    j = start
                    break
                for _nm in (plan.source, plan.gamma, plan.beta):
                    if _nm in input_names and not isinstance(live.get(_nm), DDRValue):
                        bind_rows(tensor[_nm])
                projected = lower_fanout(storage,plan,live,target=options['target'],
                                         dpb1_enabled=options['dpb1_enabled'],
                                         prefetch=options['normalized_projection_prefetch'],
                                         read_beats_per_cycle=read_beats_per_cycle)
                if projected is not None:
                    row_regions.append(projected)
                    pages.extend(projected.pages)
                    live.update(projected.region_outputs)
                    region_outputs.extend(projected.region_outputs)
                    i = plan.end
                    break
            if projected is not None:
                continue
        if (options['gated_projection_bands'] and options['overlap']
                and options['page_limit'] == 256):
            from opennpu.lowering.gated_bands import lower as lower_gated, match as match_gated

            projected = None
            for start in range(i, j):
                band = match_gated(graph.ops, start, j, tensor, uses, weight_names,
                                   target=options['target'], tile_rows=options['max_tile_rows'],
                                   share_weight_panels=options['share_weight_panels'])
                if band is None:
                    continue
                join = graph.ops[band.end - 1]
                if destination is not None and join.output.name == graph.output:
                    continue
                if start > i:
                    j = start
                    break
                if band.source in input_names and not isinstance(live.get(band.source), DDRValue):
                    bind_rows(tensor[band.source])
                projected = lower_gated(storage, join, band, tensor, live,
                                        target=options['target'], dpb1_enabled=options['dpb1_enabled'],
                                        comp_bank_placement=options['comp_bank_placement'],
                                        read_beats_per_cycle=read_beats_per_cycle)
                if projected is not None:
                    row_regions.append(projected)
                    pages.extend(projected.pages)
                    live[join.output.name] = projected.output_value
                    region_outputs.append((join.output.name, projected.output_value))
                    i = band.end
                    break
            if projected is not None:
                continue
        if (options['wide_bf16_projection_bands'] and options['overlap']
                and options['page_limit']==256):
            from opennpu.lowering.wide_projection import lower as lower_wide, match as match_wide

            projected = None
            for start in range(i, j - 1):
                project, cast = graph.ops[start:start + 2]
                band = match_wide(project, cast, tensor, uses, weight_names,
                                  target=options['target'], tile_rows=options['max_tile_rows'],
                                  share_weight_panels=options['share_weight_panels'])
                if band is None or (destination is not None and cast.output.name == graph.output):
                    continue
                if start > i:
                    j = start
                    break
                projections = [(project, cast.output)]
                stop = start + 2
                while stop + 1 < j:
                    next_project, next_cast = graph.ops[stop:stop + 2]
                    next_band = match_wide(next_project, next_cast, tensor, uses, weight_names,
                                           target=options['target'], tile_rows=options['max_tile_rows'],
                                           share_weight_panels=options['share_weight_panels'])
                    if (next_band != band or next_project.inputs[0] != project.inputs[0]
                            or (destination is not None and next_cast.output.name == graph.output)):
                        break
                    projections.append((next_project, next_cast.output))
                    stop += 2
                _wide_src = projections[0][0].inputs[0]
                if _wide_src in input_names and not isinstance(live.get(_wide_src), DDRValue):
                    bind_rows(tensor[_wide_src])
                projected = lower_wide(storage, projections, band, live,
                                       target=options['target'], dpb1_enabled=options['dpb1_enabled'],
                                       read_beats_per_cycle=read_beats_per_cycle)
                if projected is not None:
                    row_regions.append(projected)
                    pages.extend(projected.pages)
                    live.update(projected.region_outputs)
                    region_outputs.extend(projected.region_outputs)
                    i = stop
                    break
            if projected is not None:
                continue
        if (options['dense_projection_bands'] and options['overlap']
                and options['page_limit']==256):
            from opennpu.lowering.projection_bands import lower as lower_band, match as match_band

            projected = None
            for start in range(i,j):
                proj = graph.ops[start]
                if proj.kind not in ('layernorm','matmul'):
                    continue
                band = match_band(graph.ops,start,j,tensor,uses,tile_rows=options['max_tile_rows'],
                                  share_weight_panels=options['share_weight_panels'],target=options['target'])
                if band is None:
                    continue
                project = graph.ops[band.projection]
                if project.inputs[1] not in weight_names:
                    continue
                band_ops = graph.ops[start:band.end]
                primary = band_ops[-1].output.name
                if destination is not None and primary == graph.output:
                    continue
                internal = {op.output.name for op in band_ops}
                external_names = dict.fromkeys(arg for op in band_ops for arg in op.inputs
                                               if arg not in internal)
                inputs = tuple(tensor[name] for name in external_names if name not in weight_names)
                band_graph = Graph(inputs, (tensor[project.inputs[1]],), band_ops, primary)
                try:
                    legalize(band_graph, target=options['target'])
                except UnsupportedGraph:
                    continue
                if start > i:
                    j = start
                    break
                for _nm in external_names:
                    if _nm in input_names and not isinstance(live.get(_nm), DDRValue):
                        bind_rows(tensor[_nm])
                projected = lower_band(storage,band_ops,band,tensor,live,
                                       target=options['target'],dpb1_enabled=options['dpb1_enabled'],
                                       read_beats_per_cycle=read_beats_per_cycle)
                if projected is not None:
                    row_regions.append(projected)
                    pages.extend(projected.pages)
                    live[primary] = projected.output_value
                    region_outputs.append((primary,projected.output_value))
                    i = band.end
                    break
            if projected is not None:
                continue
        while True:
            window = graph.ops[i:j]
            inner_uses = Counter(arg for node in window for arg in node.inputs)
            escaping = tuple(node.output.name for node in window
                             if uses[node.output.name] > inner_uses[node.output.name])
            if not escaping:
                raise UnsupportedGraph('Row region has no live output')
            internal = {node.output.name for node in window}
            external = dict.fromkeys(arg for node in window for arg in node.inputs if arg not in internal)
            primary = graph.output if graph.output in escaping else escaping[-1]
            subgraph = Graph(tuple(tensor[n] for n in external if n not in weight_names),
                             tuple(tensor[n] for n in external if n in weight_names),
                             tuple(window), primary, tuple(n for n in escaping if n != primary))
            if len(escaping) == 1:
                break
            # Keep the existing split when fusion would force weights to be
            # reloaded per row tile, or when a long-lived export cannot fit.
            if options['fuse_row_exports'] and _can_fuse_row_exports(subgraph, rows, options['target']):
                break
            j = i + next(k for k, node in enumerate(window) if node.output.name == escaping[0]) + 1
        row_options = dict(options, dense_projection_bands=False, gated_projection_bands=False,
                           wide_bf16_projection_bands=False, normalized_projection_fanout=False)
        compiled = compile_graph(subgraph, {n: live[n] for n in external}, storage=storage,
                                 destination=destination if primary == graph.output else None, **row_options)
        row_regions.append(compiled)
        pages.extend(compiled.pages)
        for iname, ival in compiled.input_values:
            if iname in input_names:
                placed_inputs.append((iname, ival))
        exports = dict(compiled.region_outputs) if subgraph.exports else {primary: compiled.output_value}
        for name in escaping:
            live[name] = exports[name]
            region_outputs.append((name, exports[name]))
        i = j
    output = live[graph.output]
    pages = tuple(pages)
    if standalone:
        storage.encode(pages)
    routes = {name: route for p in row_regions for name,route in p.weight_routes.items()}
    all_in_vals: list[tuple[str, DDRValue]] = []
    seen_in_keys: set[tuple[str, int]] = set()
    for inp in graph.inputs:
        val = live.get(inp.name)
        if isinstance(val, DDRValue) and (inp.name, val.address) not in seen_in_keys:
            seen_in_keys.add((inp.name, val.address))
            all_in_vals.append((inp.name, val))
    for iname, ival in placed_inputs:
        if iname in input_names and (iname, ival.address) not in seen_in_keys:
            seen_in_keys.add((iname, ival.address))
            all_in_vals.append((iname, ival))
    return Program(storage.image,pages,output.address,output.rows*output.row_bytes,
                   max((p.tile_rows for p in row_regions),default=0),
                   max((p.peak_x_bytes for p in row_regions),default=0),
                   sum(p.modeled_compute_page_cycles for p in row_regions),
                   streamed_weights+sum(p.weight_load_bytes for p in row_regions),
                   'streamed' if streamed_weights or any(p.weight_policy=='streamed' for p in row_regions) else 'resident',
                   routes,sum(p.padded_rows for p in row_regions),output,tuple(observations),tuple(region_outputs),
                   kv_states=tuple(kv_states), concat_views=tuple(concat_views),
                   input_values=tuple(all_in_vals))
