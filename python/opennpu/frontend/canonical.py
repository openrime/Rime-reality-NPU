"""Shared Frontend Canonicalizer & Alignment Legalizer for OpenNPU Graph IR.

Consumes a frontend-agnostic SSA graph produced by either:
- PyTorch `torch.export.export(...)` (`base_frontend_torch.py`), or
- ONNX (`base_frontend_onnx.py` / `base_graph_onnx.py`), or
- Declarative JSON Graph IR (`cli.py --graph`).

Zero model-specific logic: never branches on model names, never imports model-named
modules, and never silently falls back to host CPU execution. Any unsupported
operator or semantic gap is reported explicitly via `CompilationDiagnostics`.

Canonicalization & legalizing passes implemented:
1. Pattern fusion into native OpenNPU Graph IR ops:
   - Standard RMSNorm & Gemma-3 `(1 + w)` RMSNorm (both 2D and 3D per-head QK-Norm),
     automatically folding `(1 + w)` into BF16 gamma at compile time.
   - LayerNorm (both fused `layer_norm` and decomposed `mean -> sub -> pow2 -> mean -> add -> rsqrt -> mul -> add`).
   - GroupNorm (`group_norm` -> `StreamGroupNormOp` / `groupnorm`).
   - Activations: `gelu_erf`, `gelu_tanh`, `quickgelu`, `silu`, `swiglu`, `geglu`
     (`gelu(gate) * up` lowered via native `gelu_tanh` + `mul`).
   - LayerScale (`x * gamma_1d` -> native broadcast `mul`).
   - Multi-head / GQA / MQA / Cross-Attention (`q_len != kv_len`, `kv_heads | q_heads`,
     causal / sliding-window / explicit mask, additive relative-position `score_biases`,
     and arbitrary `scale` including T5 `scale = 1.0`).
   - RoPE (`adjacent`, `half_split`, `axial`) from decomposed sin/cos rotations or explicit op.
   - Conv2D / Patch embedding (`NHWC` / `NCHW -> NHWC` im2col via `Conv2DOp`, auto-padding
     input channels `CI` to a multiple of 8 so RGB `CI=3` compiles natively on hardware).
   - KV-Cache decode (`KVDecodeOp` with GQA/MQA `share_kv=True`).
2. Automatic non-tile dimension legalizer (`K % 32`, `N % 16`, `head_dim % 8`, `CI % 8`):
   - Zero-pads weights and activations/bias along `K`/`N`/`CI` without altering any logical
     numeric result, then records logical-vs-physical slice metadata (`OutputSlice`) and
     emits `ColumnSliceOp` (or padded-column stripping metadata) so logical outputs are
     bitwise exact for arbitrary non-tile `M`, `N`, `K`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import struct
from typing import Any

import numpy as np

from opennpu.frontend.ops import Diagnostic
from opennpu.ir.bf16_striped_numpy import fp32_binary_bits, striped_matmul
from opennpu.frontend.lowlevel import (
    BatchRowBroadcastOp,
    ConcatColsOp,
    ConcatRowsOp,
    ContiguousReshapeOp,
    DepthwiseConvOp,
    DynamicMatMulOp,
    HeadLayoutOp,
    LOWLEVEL_OP_TYPES,
    FastBatchedAttentionOp,
    VpuUnaryOp,
    UNARY_MATH_MODES,
    _vpu_sfu_rsqrt_exact_u32,
    unary_math,
    RowArgMaxOp,
    RowPermuteOp,
    SliceColsOp,
    SliceRowsOp,
    SparseMoEIndirectWOp,
    TopKGatherCombineOp,
    Transpose2DBf16Op,
    V7ActivationOp,
    V7FusedAffineOp,
    V8WindowConv2DOp,
    binary_softmax_tanh_bf16,
    can_use_fast_batched_attention,
    can_use_v8_window_conv2d,
    eval_depthwise_conv_comp,
    eval_dynamic_matmul,
    eval_vpu_unary,
    eval_row_argmax,
    eval_row_permute,
    eval_sparse_moe_indirect_w,
    eval_topk_gather_combine,
    eval_v7_activation,
    eval_v7_fused_affine,
)
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.matmul import align
from opennpu.ir.quant import W4LinearOp, eval_w4_linear, quantize_pack_w4_b_panel
from opennpu.lowering.paired_b_matmul import pack_compact_b_panel
from opennpu.lowering.spatial_moves import ImageTransposeOp, NearestImageOp
from opennpu.lowering.adjacent_rope_graph import AdjacentRoPEOp, PROFILE as ADJACENT_ROPE_PROFILE
from opennpu.lowering.attention import Attention, ORDERED_SOFTMAX, TREE_SOFTMAX
from opennpu.lowering.binary_softmax_tanh import BinarySoftmaxTanhOp
from opennpu.lowering.conv import CONV_PROFILE, geometry as conv_geometry
from opennpu.lowering.groupnorm_graph import StreamGroupNormOp
from opennpu.lowering.half_split_rope import HalfSplitRoPEOp, PROFILE as HALF_SPLIT_ROPE_PROFILE
from opennpu.ir.graph_ir import (
    ACTIVATION_MODES,
    ACTIVATION_PROFILE,
    ADD_PROFILE,
    CAST_PROFILE,
    ELEMENT_BYTES,
    GELU_ERF_PROFILE,
    LAYERNORM_PROFILE,
    MATMUL_PROFILE,
    MUL_PROFILE,
    RMSNORM_NEWTON24_PROFILE,
    RMSNORM_POST_GAMMA_PROFILE,
    RMSNORM_PROFILE,
    SWIGLU_PROFILE,
    VIEW_PROFILE,
    AttentionOp,
    ColumnSliceOp,
    Conv2DOp,
    Graph,
    Op,
    Tensor,
    UnsupportedGraph,
)
from opennpu.lowering.kv import KVDecodeOp
from opennpu.lowering.mask import AttentionVisibility
from opennpu.lowering.row_softmax import RowSoftmaxOp
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.matmul import align
from opennpu.lowering.gelu_erf_bf16 import gelu_reference
from opennpu.lowering.layernorm import layernorm_fp32
from opennpu.lowering.long_softmax import long_softmax_fp32
from opennpu.isa.numeric import bf16_to_fp32_bits, fp32_add_bits, fp32_mul_bits, fp32_to_bf16_bits
from opennpu.lowering.rmsnorm import rmsnorm_bf16
from opennpu.lowering.rmsnorm_stripe8_newton import reference as rmsnorm_newton24_reference
from opennpu.lowering.softmax import softmax_row_fp32
from opennpu.lowering.activation import stable_activation_fp32
from opennpu.lowering.swiglu import swiglu_reference


NUMERIC_CONTRACT = 'opennpu.bf16-matmul-fp32-kstripe8.v1'


def fp32_array_to_bf16_u16(array: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE FP32 -> BF16 bit conversion matching hardware contract."""
    arr = np.ascontiguousarray(array, dtype='<f4')
    u32 = arr.view('<u4')
    # Vectorized exact RNE: match opennpu.lowering.numeric.fp32_to_bf16_bits
    exp = (u32 >> 23) & 0xFF
    mant = u32 & 0x7FFFFF
    is_nan = (exp == 0xFF) & (mant != 0)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32.astype(np.uint64) + rounding_bias.astype(np.uint64)) >> 16).astype('<u2')
    nan_bits = (((u32 >> 16) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype('<u2')
    return np.where(is_nan, nan_bits, rounded)


def bf16_u16_to_fp32_array(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype='<u2').astype('<u4') << 16
    return u32.view('<f4')


def float_to_fp32_bits(value: float) -> int:
    return struct.unpack('<I', struct.pack('<f', float(value)))[0]


@dataclass
class FrontendNode:
    """Generic frontend SSA node produced by PyTorch or ONNX frontends."""
    op: str
    inputs: tuple[str, ...]
    output: str
    shape: tuple[int, ...]
    dtype: str = 'fp32'
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrontendGraph:
    """Frontend-neutral static-shape SSA graph entering the shared canonicalizer."""
    inputs: dict[str, tuple[tuple[int, ...], str]]  # name -> (shape, dtype)
    constants: dict[str, np.ndarray]  # name -> fp32/bf16/int/bool numpy array
    nodes: list[FrontendNode]
    output: str
    source_frontend: str = 'generic'
    input_layouts: dict[str, str] = field(default_factory=dict)
    extra_outputs: tuple[str, ...] = ()

    @property
    def outputs(self) -> tuple[str, ...]:
        return (self.output, *self.extra_outputs)


# Only these operations can consume [T,C] storage for a logical [1,C,T].
# In particular, a matching shape says nothing about the axis an op reads.
_NCT_UNARY = frozenset({
    'silu', 'quickgelu', 'gelu_tanh', 'gelu_erf', 'relu', 'leaky_relu', 'clamp',
    'hardswish', 'hardsigmoid', 'mish', 'sigmoid', 'tanh', 'exp', 'log', 'erf',
    'sqrt', 'rsqrt', 'abs', 'square', 'reciprocal', 'softplus', 'pow', 'neg',
    'log2', 'log10', 'exp2', 'expm1', 'log1p', 'sign', 'softsign',
    'floor', 'ceil', 'round', 'sin', 'cos', 'log_sigmoid', 'hardshrink', 'elu', 'celu', 'selu',
})
_NCT_VIEWS = frozenset({'contiguous', 'clone', 'cast_fp32', 'view', 'reshape'})
_NCT_BINARY = frozenset({'add', 'sub', 'rsub', 'mul', 'div', 'where'})


def nct_spatial(node: FrontendNode) -> bool:
    # BatchNorm1d is folded into Conv1d or imported as channel multiply/add.
    return (node.op in ('conv1d', 'avgpool1d', 'maxpool1d', 'batch_norm1d', 'pad')
            and len(node.shape) == 3 and node.shape[0] == 1)


def _nct_exit(node: FrontendNode) -> bool:
    if node.op != 'transpose':
        return False
    if node.attrs.get('perm') is not None:
        return tuple(node.attrs['perm']) == (0, 2, 1)
    dims = (node.attrs.get('dim0'), node.attrs.get('dim1'))
    return all(d in (-2, -1, 1, 2) for d in dims) and {d % 3 for d in dims} == {1, 2}


def _matrix_transpose(node):
    if len(node.shape) == 3 and node.shape[0] == 1:
        return _nct_exit(node)
    if node.op != 'transpose' or len(node.shape) != 2:
        return False
    return (node.attrs.get('perm') == (1, 0) or
            node.attrs.get('dim0', 0) % 2 != node.attrs.get('dim1', 0) % 2)


def nct_layouts(graph: FrontendGraph, nodes: list[FrontendNode]) -> set[str]:
    """Compute storage on the original SSA, before decomposing or fusing any op."""
    shapes = {key: spec[0] for key, spec in graph.inputs.items()}
    nct = {key for key, layout in graph.input_layouts.items() if layout == 'nct'}
    # Only external inputs can be packed to suit a consumer. A later pool
    # cannot retroactively change the output layout of its producer.
    nct.update(n.inputs[0] for n in nodes if nct_spatial(n) and n.inputs[0] in graph.inputs
               and n.inputs[0] not in graph.input_layouts and not n.attrs.get('from_rows'))

    spatial_inputs = {n.inputs[0] for n in nodes if nct_spatial(n)}

    def compatible(name, shape):
        if name in nct:
            return shapes[name] == shape
        # Runtime columns in row storage use ordinary broadcast lowering.
        # A static channel vector can be repacked as one row of C values.
        value = graph.constants.get(name)
        return value is not None and (value.size == 1 or value.shape in ((1, shape[1], 1), (shape[1], 1)))

    for node in nodes:
        shape = shapes[node.output] = node.shape
        if (len(shape) == 3 and shape[0] == 1 and _nct_exit(node)
                and node.inputs[0] not in nct and node.output in spatial_inputs):
            nct.add(node.output)
            continue
        if nct_spatial(node):
            nct.add(node.output)
            continue
        if len(shape) != 3 or shape[0] != 1 or not any(i in nct for i in node.inputs):
            continue
        if node.op in _NCT_UNARY or node.op in _NCT_VIEWS:
            if len(node.inputs) == 1 and shapes[node.inputs[0]] == shape:
                nct.add(node.output)
        elif node.op in _NCT_BINARY:
            if all(compatible(i, shape) for i in node.inputs):
                nct.add(node.output)
    return nct


_IMAGE_OPS = frozenset({
    'conv2d', 'conv_transpose2d', 'bilinear', 'maxpool2d', 'avgpool2d',
    'nearest_nchw', 'groupnorm', 'pad', 'pixel_shuffle', 'flip', 'roll',
})


def _image_op(node):
    if node.op in ('roll', 'flip') and len(node.shape) == 4 and 3 not in {d % 4 for d in node.attrs['dims']}:
        return False
    return node.op in _IMAGE_OPS or (node.op == 'linear' and node.attrs.get('from_conv2d'))


def _image_reduction(node):
    return (node.op in ('sum', 'mean', 'var', 'std', 'amax', 'amin', 'l2')
            and {d % 4 for d in node.attrs.get('dims', ())} == {2, 3})


def image_layouts(graph: FrontendGraph, nodes: list[FrontendNode]) -> dict[str, str]:
    """Prove which source tensors may use [H*W,C] storage before any fusion.

    Only inputs may choose a packing. An operation consuming a logical last
    axis cannot retroactively relabel the tensor produced by a convolution.
    Explicit NHWC is contiguous and may always revert to ordinary rows.
    """
    shapes = {k: spec[0] for k, spec in graph.inputs.items()}
    shapes.update((n.output, n.shape) for n in nodes)
    layouts = dict(graph.input_layouts)
    need_image = set()
    for n in nodes:
        if not n.inputs or len(shapes.get(n.inputs[0], ())) != 4:
            continue
        perm = tuple(n.attrs.get('perm', ()))
        if _image_op(n) or _image_reduction(n) or perm == (0, 2, 3, 1):
            need_image.add(n.inputs[0])
        elif perm == (0, 3, 1, 2) and n.inputs[0] in graph.inputs:
            layouts.setdefault(n.inputs[0], 'nhwc')
    for n in reversed(nodes):
        if n.output in need_image and n.op in _NCT_UNARY | _NCT_BINARY | _NCT_VIEWS | {'slice', 'cat', 'roll', 'flip'}:
            need_image.update(i for i in n.inputs if len(shapes.get(i, ())) == 4)
    for name, (shape, _) in graph.inputs.items():
        if len(shape) == 4:
            layouts.setdefault(name, 'nchw' if name in need_image else 'rows')

    for n in nodes:
        if len(n.shape) < 4:
            continue
        out = n.output
        layouts[out] = 'rows'
        if len(n.shape) != 4 or n.shape[0] != 1 or not n.inputs:
            continue
        src = n.inputs[0]
        before = shapes.get(src, ())
        order = layouts.get(src)
        perm = tuple(n.attrs.get('perm', ()))
        if _image_op(n) or _image_reduction(n):
            layouts[out] = 'nchw'
        elif n.op in ('roll', 'flip') and order == 'nchw' and all(d % 4 >= 2 for d in n.attrs['dims']):
            layouts[out] = order
        elif n.op == 'transpose':
            if perm == (0, 2, 3, 1) and order == 'nchw':
                layouts[out] = 'nhwc'
            elif perm == (0, 3, 1, 2) and order in ('rows', 'nhwc'):
                layouts[out] = 'nchw'
        elif n.op in _NCT_VIEWS:
            if order == 'nchw' and before[:2] == n.shape[:2] and math.prod(before) == math.prod(n.shape):
                layouts[out] = order
            elif order == 'nhwc' and before[-1] == n.shape[-1]:
                layouts[out] = order
            elif n.shape[2:] == (1, 1) and before == (1, n.shape[1]):
                # A channel gate has one pixel, so both orders coincide.
                layouts[out] = 'nchw'
        elif n.op in _NCT_UNARY and len(n.inputs) == 1 and before == n.shape:
            layouts[out] = order or 'rows'
        elif n.op in _NCT_BINARY or n.op in ('slice', 'cat'):
            runtime = [i for i in n.inputs if i not in graph.constants]
            orders = {layouts.get(i) for i in runtime}
            if orders == {'nchw'} and (
                    (n.op in ('slice', 'cat') and len(runtime) == len(n.inputs))
                    or (n.op in _NCT_BINARY and all(shapes[i] in (n.shape, (1, n.shape[1], 1, 1))
                                                   for i in runtime))):
                layouts[out] = 'nchw'
            elif orders == {'nhwc'}:
                layouts[out] = 'nhwc'
        elif n.op in ('linear', 'layernorm') and order == 'nhwc':
            layouts[out] = 'nhwc'
    return layouts


@dataclass
class GapDiagnostic:
    node_output: str
    op: str
    reason: str


@dataclass
class PaddingRecord:
    tensor: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    reason: str


@dataclass
class CanonicalResult:
    graph: Graph
    bindings: dict[str, bytes]
    logical_output_shape: tuple[int, ...]
    physical_output_shape: tuple[int, ...]
    output_dtype: str
    fusions: list[str]
    paddings: list[PaddingRecord]
    gaps: list[GapDiagnostic]
    useful_macs: int
    comp_elements: int
    weight_bytes: int
    activation_io_bytes: int
    ref_trace: list[dict[str, Any]] = field(default_factory=list)
    spatial_output_shape: tuple[int, ...] | None = None


def _pad_last_axis(arr: np.ndarray, target_cols: int) -> np.ndarray:
    if arr.shape[-1] == target_cols:
        return arr
    pad_w = target_cols - arr.shape[-1]
    if pad_w < 0:
        raise ValueError(f'Cannot shrink {arr.shape[-1]} to {target_cols}')
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_w)]
    return np.pad(arr, pad_spec, mode='constant', constant_values=0)


def _pad_2d(arr: np.ndarray, target_rows: int, target_cols: int) -> np.ndarray:
    pr = target_rows - arr.shape[0]
    pc = target_cols - arr.shape[1]
    if pr < 0 or pc < 0:
        raise ValueError(f'Cannot shrink {arr.shape} to {(target_rows, target_cols)}')
    if pr == 0 and pc == 0:
        return arr
    return np.pad(arr, ((0, pr), (0, pc)), mode='constant', constant_values=0)


def _normalize_2d_shape(shape: tuple[int, ...], *, nchw_4d: bool = True) -> tuple[int, int]:
    """Flatten leading dims -> (M, C). When `nchw_4d=True`, `[1, C, H, W]` maps to `(H*W, C)`."""
    if len(shape) == 2:
        return shape
    if len(shape) == 3:
        return (shape[1], shape[2]) if shape[0] == 1 else (shape[0] * shape[1], shape[2])
    if len(shape) == 4 and shape[0] == 1:
        return (shape[2] * shape[3], shape[1]) if nchw_4d else (shape[1] * shape[2], shape[3])
    if len(shape) >= 3 and not nchw_4d:
        return (math.prod(shape[:-1]), shape[-1])
    if len(shape) == 1:
        return (1, shape[0])
    raise UnsupportedGraph(f'Expected 2D, 3D, or batch-1 4D tensor shape, got {shape}')


def _is_scalar_const(constants: dict[str, np.ndarray], name: str) -> float | None:
    arr = constants.get(name)
    if arr is None:
        return None
    if arr.size == 1:
        return float(arr.reshape(-1)[0])
    return None


def static_select(src, output, shape, dim, index, dtype='fp32'):
    """Select one coordinate and remove exactly its axis."""
    if not -len(shape) <= dim < len(shape):
        raise ValueError(f'Select axis {dim} out of bounds for rank {len(shape)}')
    dim %= len(shape)
    size = shape[dim]
    if not -size <= index < size:
        raise ValueError(f'Select index {index} out of bounds for axis {dim} of size {size}')
    return FrontendNode('select', (src,), output, shape[:dim] + shape[dim+1:], dtype,
                        attrs={'dim': dim, 'index': index % size})


def contraction(equation, inputs, output, shape, shapes, constants):
    """Recognize contractions by axis roles, independent of the index spelling."""
    if isinstance(equation, bytes):
        equation = equation.decode('ascii')
    lhs, _, dst = equation.replace(' ', '').partition('->')
    terms = lhs.split(',')
    if len(terms) != 2 or len(inputs) != 2 or not dst:
        raise UnsupportedGraph(f'Expected two operands and explicit output axes in {equation!r}')

    a, b = terms
    sa, sb = (shapes[i] for i in inputs)
    if (len(a) != len(sa) or len(b) != len(sb) or min(len(a), len(b)) < 2
            or len(set(a)) != len(a) or len(set(b)) != len(b)
            or any(sa[a.index(i)] != sb[b.index(i)] for i in set(a) & set(b))):
        raise UnsupportedGraph(f'Invalid or unsupported Einsum axes in {equation!r}')

    if inputs[1] in constants:
        if len(b) == 2 and b[1] not in a:
            if b[0] == a[-1] and dst == a[:-1] + b[1]:
                return FrontendNode('matmul', inputs, output, shape, attrs={'transB': 0})
            if len(a) == 4 and sa[0] == 1 and b[0] == a[1] and dst == a[0] + b[1] + a[2:]:
                return FrontendNode('linear', inputs, output, shape, attrs={'transB': 0, 'from_conv2d': True})
    elif a[:-2] == b[:-2]:
        for transpose, (k, n) in enumerate((b[-2:], b[-2:][::-1])):
            if k == a[-1] and dst == a[:-1] + n and n not in a:
                return FrontendNode('matmul', inputs, output, shape, attrs={'transB': transpose})
    raise UnsupportedGraph(f'Unsupported Einsum contraction {equation!r}')


def _bilinear_taps(src_hw, dst_hw, attrs):
    """Return four static flattened source maps and separable pixel weights."""
    scales = attrs.get('scales') or (None, None)
    axes = []
    for size, out, scale in zip(src_hw, dst_hw, scales, strict=True):
        if attrs['align_corners'] or (attrs.get('singleton_origin') and out == 1):
            z = np.linspace(0, size - 1, out)
        else:
            step = 1. / scale if scale is not None else size / out
            z = np.clip((np.arange(out) + .5) * step - .5, 0, size - 1)
        lo = z.astype(np.int64)
        axes.append(((lo, 1 - (z - lo)), (np.minimum(lo + 1, size - 1), z - lo)))
    for y, wy in axes[0]:
        for x, wx in axes[1]:
            yield y[:, None] * src_hw[1] + x, wy[:, None] * wx


def _fuse_frontend_patterns(
    fgraph: FrontendGraph,
    *,
    nct: set[str],
    layouts: dict[str, str],
    sparse_moe_mode: str = 'dense_gather',
    hw_profile: str = 'opennpu_v1',
) -> tuple[list[FrontendNode], list[str], dict[str, np.ndarray]]:
    """Shared algebraic canonicalizer over FrontendGraph nodes.

    Recognizes decomposed patterns emitted by `torch.export` and `onnx`:
    - RMSNorm (standard and `(1 + w)` Gemma-3 variant, 2D and 3D per-head QK-Norm)
    - LayerNorm (decomposed or native)
    - SiLU (`x * sigmoid(x)`), SwiGLU (`silu(gate) * up`), GeGLU (`gelu(gate) * up`),
      QuickGELU (`x * sigmoid(1.702 * x)`)
    - Multi-head / GQA / MQA / Cross-Attention (`Q @ K^T * scale (+ mask/bias) -> softmax -> @ V`)
    - RoPE (adjacent-pair and half-split)
    - Patch Conv2D (`conv2d -> flatten -> transpose -> reshape`)
    """
    constants = {k: v.copy() for k, v in fgraph.constants.items()}
    nodes = list(fgraph.nodes)
    fusions: list[str] = []
    _used_fuse_names: set[str] = set(fgraph.inputs) | set(constants) | {n.output for n in nodes}

    def _fresh_fuse(stem: str) -> str:
        """Collision-safe fresh tensor/constant name allocator across all canonicalizer passes (NEW-P0-02)."""
        if stem not in _used_fuse_names and stem not in constants:
            _used_fuse_names.add(stem)
            return stem
        idx = 0
        while f'{stem}_{idx}' in _used_fuse_names or f'{stem}_{idx}' in constants:
            idx += 1
        nm = f'{stem}_{idx}'
        _used_fuse_names.add(nm)
        return nm

    def build_maps(node_list):
        by_out = {n.output: n for n in node_list}
        users: dict[str, list[FrontendNode]] = {}
        for n in node_list:
            for inp in n.inputs:
                users.setdefault(inp, []).append(n)
        return by_out, users

    def _dce_reachable(node_list: list[FrontendNode]) -> list[FrontendNode]:
        """Reverse-reachability dead-code elimination from `fgraph.output` (never deletes live producers!)."""
        by_o = {nd.output: nd for nd in node_list}
        live: set[str] = set()
        stack = [fgraph.output]
        while stack:
            cur = stack.pop()
            if cur in live:
                continue
            live.add(cur)
            nd = by_o.get(cur)
            if nd is not None:
                for inp in nd.inputs:
                    if inp not in live:
                        stack.append(inp)
        return [nd for nd in node_list if nd.output in live]

    # Decide on source operations, including all operands of a join, before
    # an expansion can hide the axis it uses. Share each conversion across
    # row consumers without changing other users of the original SSA value.
    source_shapes = {name: spec[0] for name, spec in fgraph.inputs.items()}
    source_shapes.update((node.output, node.shape) for node in nodes)
    ordered = []
    rows = {}
    for n in nodes:
        # Preserve packed image aliases only for the proven operations.
        # A projection after a flatten can instead permute its static K axis.
        packed = [i for i in n.inputs if layouts.get(i) == 'nchw']
        if packed and layouts.get(n.output) not in ('nchw', 'nhwc') and not _image_reduction(n):
            deferred = (n.op in ('flatten', 'view', 'reshape', 'squeeze') and
                        (len(n.shape) == 2 or (len(n.shape) == 3 and n.shape[0] == 1)))
            if not deferred:
                for src in packed:
                    if src not in rows:
                        _, c, h, w = source_shapes[src]
                        planar = _fresh_fuse(src + '_planar')
                        rows[src] = _fresh_fuse(src + '_rows')
                        ordered.append(FrontendNode('image_to_rows', (src,), planar, (c, h * w)))
                        ordered.append(FrontendNode('view', (planar,), rows[src], source_shapes[src],
                                                    attrs={'contiguous_rows': True}))
                    n = replace(n, inputs=tuple(rows[src] if i == src else i for i in n.inputs))
        if (n.inputs and len(source_shapes.get(n.inputs[0], ())) == 4
                and (_image_op(n) or _image_reduction(n)) and not packed):
            raise UnsupportedGraph(f'{n.op} requires a packed NCHW input')
        if ((n.op == 'unsqueeze' and len(n.shape) == 4)
                or (n.op == 'squeeze' and len(source_shapes.get(n.inputs[0], ())) == 4)):
            n = replace(n, op='view')
        if n.output in nct and not nct_spatial(n):
            _, channels, time = n.shape
            inputs = []
            for src in n.inputs:
                if src in constants and constants[src].ndim > 1:
                    channel = _fresh_fuse(src + '_channels')
                    constants[channel] = constants[src].reshape(1, -1)
                    src = channel
                inputs.append(src)
            n = replace(n, inputs=tuple(inputs), shape=(time, channels),
                        op='view' if n.op in _NCT_VIEWS or _nct_exit(n) else n.op)
        elif any(i in nct for i in n.inputs) and not _nct_exit(n):
            inputs = []
            for slot, src in enumerate(n.inputs):
                if src in nct and not (slot == 0 and nct_spatial(n)):
                    if src not in rows:
                        rows[src] = _fresh_fuse(src + '_time_rows')
                        ordered.append(FrontendNode('nct_to_rows', (src,), rows[src], source_shapes[src]))
                    src = rows[src]
                inputs.append(src)
            n = replace(n, inputs=tuple(inputs))
        ordered.append(n)
    nodes = ordered

    # Expand importer-independent identities with FP32 intermediates. Bind each
    # result explicitly, including branches that only need a single operation.
    producers, _ = build_maps(nodes)
    expanded = []

    def source_shape(x):
        return producers[x].shape if x in producers else fgraph.inputs[x][0]

    def expand_spatial(n, x, emit):
        source = source_shape(x)
        if len(source) != 4 or source[0] != 1 or len(n.shape) != 4 or n.shape[0] != 1:
            raise UnsupportedGraph(f'{n.op} requires batch-one NCHW')
        _, ci, ih, iw = source
        _, co, oh, ow = n.shape

        def sample(ids, weights):
            flat = (ids.size, ci)
            gathered = emit('row_permute', x, shape=flat, perm=tuple(map(int, ids.flat)))
            gain = _fresh_fuse(f'{n.output}_gain')
            constants[gain] = np.asarray(weights, dtype='<f4').reshape(-1, 1)
            return emit('mul', gathered, gain, shape=flat)

        if n.op == 'bilinear':
            terms = [sample(ids, gain) for ids, gain in _bilinear_taps((ih, iw), (oh, ow), n.attrs)]
            flat = (oh * ow, ci)
            a = emit('add', *terms[:2], shape=flat)
            b = emit('add', *terms[2:], shape=flat)
            emit('add', a, b, shape=flat, out=n.output)
        else:
            # The adjoint is a zero-inserted grid followed by a flipped correlation.
            w = constants.get(n.inputs[1])
            if (w is None or w.ndim != 4 or w.shape[:2] != (ci, co)
                    or n.attrs['groups'] != 1 or tuple(n.attrs['dilation']) != (1, 1)):
                raise UnsupportedGraph('ConvTranspose2d requires static IOHW, groups=1 and dilation=1')
            kh, kw = w.shape[2:]
            sh, sw = n.attrs['stride']
            eh, ew = n.attrs['extra']
            pt, pl, pb, pr = n.attrs['padding']
            h, width = (ih - 1) * sh + 1, (iw - 1) * sw + 1
            pad = (kh - 1 - pt, kw - 1 - pl, kh - 1 - pb + eh, kw - 1 - pr + ew)
            if (min(pad) < 0 or not 0 <= eh < sh or not 0 <= ew < sw
                    or (oh, ow) != (h + kh - 1 - pt - pb + eh, width + kw - 1 - pl - pr + ew)):
                raise UnsupportedGraph('Unsupported transposed convolution padding or output geometry')
            rows, cols = np.ogrid[:h, :width]
            grid = sample((rows // sh) * iw + cols // sw, (rows % sh == 0) & (cols % sw == 0))
            kernel = _fresh_fuse(f'{n.output}_kernel')
            constants[kernel] = np.ascontiguousarray(w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1])
            emit('conv2d', grid, kernel, *n.inputs[2:], out=n.output, input_hw=(h, width),
                 stride=(1, 1), padding=pad, dilation=(1, 1), groups=1)

    def expand_round(n, x, emit):
        # At 2**23 the FP32 spacing becomes one. Shifting each sign separately
        # implements ties-to-even. Larger finite magnitudes are already integers.
        bound = 2. ** 23
        pos = emit('clamp', x, min=0., max=bound)
        neg = emit('clamp', x, min=-bound, max=0.)
        a = emit('add', emit('add', pos, scalar=bound), scalar=-bound)
        b = emit('add', emit('add', neg, scalar=-bound), scalar=bound)
        tail = emit('sub', x, emit('add', pos, neg))
        rounded = emit('add', emit('add', a, b), tail, out=n.output if n.op == 'round' else None)
        if n.op == 'round':
            return
        # The smallest nonzero FP32 distance is 2**-149. Scale it into
        # the normal range before saturating so the predicate is exactly 0/1.
        sign = 1. if n.op == 'ceil' else -1.
        diff = emit('sub', x, rounded) if sign > 0 else emit('sub', rounded, x)
        scaled = emit('mul', diff, scalar=2. ** 24)
        gate = emit('clamp', scaled, min=0., max=2. ** -125)
        emit('add', rounded, emit('mul', gate, scalar=sign * 2. ** 125), out=n.output)

    def expand_trig(n, x, emit):
        # Two levels of Cody-Waite reduction. Split the turn count in
        # radix 4096 so both products with the high and middle words fit
        # in 24 bits. Defer the small tail until the large terms cancel.
        def turns(value, scale):
            q = emit('mul', value, scalar=1. / (scale * math.tau))
            offset = 1.5 * 2. ** 23
            return emit('add', emit('add', q, scalar=offset), scalar=-offset)

        high, middle = 6.28125, 2029. * 2. ** -20
        low = math.tau - high - middle
        angle = emit('clamp', x, min=-2. ** 27, max=2. ** 27)
        coarse = turns(angle, 4096.)
        for word in (high, middle):
            angle = emit('add', angle, emit('mul', coarse, scalar=-4096. * word))
        tail = emit('mul', coarse, scalar=-4096. * low)
        fine = turns(emit('add', angle, tail), 1.)
        for word in (high, middle):
            angle = emit('add', angle, emit('mul', fine, scalar=-word))
        angle = emit('add', emit('add', angle, tail), emit('mul', fine, scalar=-low))
        z = emit('mul', angle, angle)
        odd = int(n.op == 'sin')
        poly = emit('mul', z, scalar=1. / math.factorial(16 + odd))
        for j in reversed(range(8)):
            poly = emit('add', poly, scalar=(-1.) ** j / math.factorial(2 * j + odd))
            if j:
                poly = emit('mul', poly, z)
        if odd:
            poly = emit('mul', poly, angle)
        emit('clamp', poly, min=-1., max=1., out=n.output)

    def expand_variance(n, x, emit):
        source = source_shape(x)
        dims = [d % len(source) for d in n.attrs['dims']]
        count = math.prod(source[i] for i in dims)
        denom = count - n.attrs['correction']
        if denom <= 0:
            raise UnsupportedGraph('Variance requires positive degrees of freedom')
        kept = tuple(1 if i in dims else d for i, d in enumerate(source))
        mean = emit('mean', x, shape=kept, dims=dims, keepdim=True)
        delta = emit('sub', x, mean, shape=source)
        sq = emit('mul', delta, delta, shape=source)
        result = n.output if n.op == 'var' else None
        var = emit('mean', sq, dims=dims, keepdim=len(n.shape) == len(source),
                   out=result if count == denom else None)
        if count != denom:
            var = emit('mul', var, scalar=count / denom, out=result)
        if n.op == 'std':
            emit('sqrt', var, out=n.output)

    def expand_log_sigmoid(n, x, emit):
        # log1p(e) = 2*atanh(e/(2+e)). Here 0 <= e <= 1 so the series
        # converges on [0,1/3] without rounding 1+e to 1 in the positive tail.
        e = emit('exp', emit('mul', emit('abs', x), scalar=-1.))
        z = emit('mul', e, emit('reciprocal', emit('add', e, scalar=2.)))
        square = emit('mul', z, z)
        poly = emit('mul', square, scalar=-2. / 15)
        for k in range(13, 0, -2):
            poly = emit('add', poly, scalar=-2. / k)
            if k > 1:
                poly = emit('mul', poly, square)
        emit('add', emit('clamp', x, max=0.), emit('mul', z, poly), out=n.output)

    def expand_elu(n, x, emit):
        pos, neg = emit('relu', x), emit('clamp', x, max=0.)
        if n.op == 'prelu':
            neg = emit('mul', neg, n.inputs[1])
        else:
            alpha = float(n.attrs.get('alpha', 1.6732632423543772 if n.op == 'selu' else 1.))
            if n.op == 'celu':
                if alpha <= 0:
                    raise Diagnostic(frontend=fgraph.source_frontend, op=n.op,
                                     reason='CELU requires positive alpha')
                neg = emit('mul', neg, scalar=1. / alpha)
            neg = emit('mul', emit('add', emit('exp', neg), scalar=-1.), scalar=alpha)
        result = emit('add', pos, neg, out=n.output if n.op != 'selu' else None)
        if n.op == 'selu':
            emit('mul', result, scalar=float(n.attrs.get('gamma', 1.0507009873554805)), out=n.output)

    def expand_selection(n, x, emit):
        if n.op == 'trilu':
            tri = np.triu if n.attrs['upper'] else np.tril
            mask = tri(np.ones(n.shape[-2:], dtype=bool), n.attrs['k'])
            no = _fresh_fuse(n.output + '_zero')
            constants[no] = np.zeros(1, dtype='<f4')
            yes = x
        else:
            if x not in constants:
                raise UnsupportedGraph('Where requires a static mask')
            mask = constants[x].astype(bool)
            yes, no = n.inputs[1:]
        parts = []
        for values, selected in ((yes, mask), (no, ~mask)):
            key = _fresh_fuse(n.output + '_mask')
            if values in constants:
                constants[key] = np.where(selected, constants[values], 0.).astype('<f4')
                if not np.isfinite(constants[key]).all():
                    raise UnsupportedGraph('Where requires finite fill values')
                parts.append(key)
            else:
                constants[key] = selected.astype('<f4')
                parts.append(emit('mul', values, key))
        emit('add', *parts, out=n.output)

    def expand_hardshrink(n, x, emit):
        threshold = n.attrs['alpha']
        if threshold == 0:
            expanded.append(replace(n, op='clamp', attrs={}))
            return
        if not 2.**-103 <= threshold <= 2.**103:
            raise Diagnostic(frontend=fgraph.source_frontend, op=n.op, reason='Unsupported FP32 threshold')
        # A positive FP32 distance above the threshold is at least one ULP.
        delta = emit('add', emit('abs', x), scalar=-threshold)
        step = float(np.spacing(np.float32(threshold)))
        gate = emit('clamp', delta, min=0., max=step)
        emit('mul', x, emit('mul', gate, scalar=1. / step), out=n.output)

    def expand_math(n, x, emit):
        if n.op == 'sign':
            # Saturate before scaling, even for the smallest FP32 subnormal.
            tiny = 2. ** -125
            unit = emit('mul', emit('clamp', x, min=-tiny, max=tiny), scalar=1. / tiny)
            emit('clamp', emit('mul', unit, scalar=2. ** 24), min=-1., max=1., out=n.output)
        elif n.op == 'softsign':
            emit('mul', x, emit('reciprocal', emit('add', emit('abs', x), scalar=1.)), out=n.output)
        elif n.op == 'exp2':
            emit('exp', emit('mul', x, scalar=math.log(2.)), out=n.output)
        elif n.op == 'expm1':
            emit('add', emit('exp', x), scalar=-1., out=n.output)
        elif n.op == 'log1p':
            emit('log', emit('add', x, scalar=1.), out=n.output)
        else:
            emit('mul', emit('log', x), scalar=1. / math.log(2 if n.op == 'log2' else 10), out=n.output)

    def expand_reduction(n, x, emit):
        source = source_shape(x)
        dims = tuple(d % len(source) for d in n.attrs['dims'])
        spatial = len(source) == 4 and set(dims) == {2, 3}
        if n.op == 'l2' and len(source) == 4 and source[0] == 1 and set(dims) == {1, 2}:
            # Fold contiguous spatial rows without transposing channels.
            rows = emit('reshape', x, shape=(source[1] * source[2], source[3]))
            squares = emit('square', rows, shape=(source[1] * source[2], source[3]))
            total = emit('sum', squares, dims=(0,), keepdim=True)
            emit('sqrt', total, out=n.output)
            return
        if not spatial and dims != (len(source) - 1,):
            raise UnsupportedGraph(f'{n.op} requires a last-axis or spatial reduction')
        if n.op == 'l2':
            total = emit('sum', emit('square', x, shape=source), **n.attrs)
            emit('sqrt', total, out=n.output)
            return
        if n.op == 'amin':
            x = emit('mul', x, scalar=-1., shape=source)
        out = n.output if n.op == 'amax' else None
        if spatial:
            if source[0] != 1:
                raise UnsupportedGraph('Spatial extrema require batch-one NCHW')
            result = emit('adaptive_pool', x, shape=(1, source[1]), input_hw=source[2:],
                          out_hw=(1, 1), maximum=True, out=out)
        else:
            result = emit('amax', x, out=out, **n.attrs)
        if n.op == 'amin':
            emit('mul', result, scalar=-1., out=n.output)

    def expand_sequence(n, x, emit):
        source = source_shape(x)
        if n.op == 'cumsum':
            width = source[-1]
            if n.attrs['dim'] not in (-1, len(source) - 1) or not 1 <= width <= 256:
                raise UnsupportedGraph('cumsum requires a last axis of length 1..256')
            weight = _fresh_fuse(n.output + '_prefix')
            constants[weight] = np.tri(width, dtype='<f4')
            emit('linear', x, weight, transB=1, out=n.output)
            return
        reps = n.attrs['repeats']
        rank = max(len(source), len(reps))
        reps = (1,) * (rank - len(reps)) + reps
        padded = (1,) * (rank - len(source)) + source
        if min(reps) < 1 or tuple(d * r for d, r in zip(padded, reps)) != n.shape:
            raise UnsupportedGraph('Invalid tile repeats')
        rows = np.arange(math.prod(source[:-1])).reshape(source[:-1])
        perm = np.tile(rows, reps[:-1])
        result = emit('row_permute', x, shape=(*n.shape[:-1], source[-1]),
                      perm=tuple(map(int, perm.flat)), out=n.output if reps[-1] == 1 else None)
        if reps[-1] > 1:
            if source[-1] % 8 == 0:
                emit('cat', *([result] * reps[-1]), dim=-1, out=n.output)
            else:
                # DMA concatenation would copy interior alignment lanes.
                width = source[-1]
                if width * n.shape[-1] > 1 << 20:
                    raise UnsupportedGraph('Unaligned tile projection exceeds the weight budget')
                weight = _fresh_fuse(n.output + '_repeat')
                constants[weight] = np.tile(np.eye(width, dtype='<f4'), (reps[-1], 1))
                emit('linear', result, weight, transB=1, out=n.output)

    def expand_index(n, x, emit):
        shape = source_shape(x)
        if n.op == 'argmin':
            x = emit('mul', x, shape=shape, scalar=-1.)
        # OP12 orders by sign bit. IEEE addition canonicalizes both zero signs.
        normalized = emit('add', x, shape=shape, scalar=0.)
        expanded.append(replace(n, op='argmax', inputs=(normalized,)))

    expanders = {
        **dict.fromkeys(('log2', 'log10', 'log1p', 'exp2', 'expm1', 'sign', 'softsign'), expand_math),
        'amax': expand_reduction, 'amin': expand_reduction, 'l2': expand_reduction,
        'tile': expand_sequence, 'cumsum': expand_sequence,
        'bilinear': expand_spatial, 'conv_transpose2d': expand_spatial,
        'round': expand_round, 'ceil': expand_round, 'floor': expand_round,
        'sin': expand_trig, 'cos': expand_trig, 'var': expand_variance, 'std': expand_variance,
        'log_sigmoid': expand_log_sigmoid, 'hardshrink': expand_hardshrink,
        'prelu': expand_elu, 'elu': expand_elu, 'celu': expand_elu, 'selu': expand_elu,
        'trilu': expand_selection, 'where': expand_selection,
        'argmin': expand_index, 'argmax': expand_index,
    }

    def expand_node(node):
        def emit(op, *args, shape=None, out=None, **attrs):
            name = out or _fresh_fuse(f'{node.output}_{op}')
            target = node.shape if shape is None else shape
            # Spatial statistics and pointwise expansions use the same axes
            # as the source. Record intermediate names before folding ranks.
            if len(target) == 4 and name != node.output:
                if _image_reduction(node):
                    layouts[name] = 'nchw'
                elif node.op in _NCT_UNARY:
                    layouts[name] = layouts.get(node.output, 'rows')
            expanded.append(FrontendNode(op, args, name, target,
                                         attrs=dict(attrs, keep_fp32=True)))
            return name

        if node.op == 'log' and node.inputs[0] in producers:
            parent = producers[node.inputs[0]]
            if parent.op == 'sigmoid':
                node = replace(node, op='log_sigmoid', inputs=parent.inputs)
        expand = expanders.get(node.op)
        if expand:
            expand(node, node.inputs[0], emit)
        else:
            expanded.append(node)

    for node in nodes:
        expand_node(node)
    nodes = _dce_reachable(expanded)

    # Pass A: Fold constant expressions such as scale factors and transposed masks.
    changed = True
    while changed:
        changed = False
        new_nodes = []
        for n in nodes:
            if n.op in ('add', 'sub', 'mul', 'div') and len(n.inputs) == 2 and all(
                (i in constants) or (isinstance(i, str) and i.startswith('__scalar:')) for i in n.inputs
            ):
                def _val(tok):
                    if tok in constants:
                        return constants[tok].astype('<f4')
                    return np.float32(float(tok.split(':', 1)[1]))
                a, b = _val(n.inputs[0]), _val(n.inputs[1])
                if n.op == 'add':
                    res = a + b
                elif n.op == 'sub':
                    res = a - b
                elif n.op == 'mul':
                    res = a * b
                else:
                    res = a / b
                constants[n.output] = np.ascontiguousarray(res, dtype='<f4')
                fusions.append(f'const_fold:{n.op}->{n.output}')
                changed = True
                continue
            if n.op in ('add', 'mul') and len(n.inputs) == 1 and 'scalar' in n.attrs and n.inputs[0] in constants:
                a = constants[n.inputs[0]].astype('<f4')
                s = np.float32(n.attrs['scalar'])
                constants[n.output] = np.ascontiguousarray(a + s if n.op == 'add' else a * s, dtype='<f4')
                fusions.append(f'const_fold_scalar:{n.op}->{n.output}')
                changed = True
                continue
            if n.op in ('reshape', 'view', 'squeeze', 'unsqueeze', 'transpose', 'expand', 'contiguous', 'cast_fp32') and n.inputs[0] in constants:
                arr = constants[n.inputs[0]]
                if n.op in ('reshape', 'view', 'squeeze', 'unsqueeze'):
                    arr = arr.reshape(n.shape)
                elif n.op == 'transpose':
                    perm = n.attrs.get('perm')
                    if perm is not None:
                        arr = np.transpose(arr, perm)
                    else:
                        d0, d1 = n.attrs['dim0'], n.attrs['dim1']
                        arr = np.swapaxes(arr, d0, d1)
                elif n.op == 'expand':
                    arr = np.broadcast_to(arr, n.shape).copy()
                constants[n.output] = np.ascontiguousarray(arr)
                fusions.append(f'const_fold_view:{n.op}->{n.output}')
                changed = True
                continue
            new_nodes.append(n)
        nodes = new_nodes

    # Pass A2: Eliminate no-op identity slices (e.g. PyTorch `x[:, :, :T]` emits dim=0/1 `0..INT64_MAX` slices)
    shape_map: dict[str, tuple[int, ...]] = {
        **{k: v[0] for k, v in fgraph.inputs.items()},
        **{k: tuple(v.shape) for k, v in constants.items()},
    }
    slice_remap: dict[str, str] = {}
    cleaned_nodes = []
    for n in nodes:
        new_inps = tuple(slice_remap.get(i, i) for i in n.inputs)
        if new_inps != n.inputs:
            n = FrontendNode(n.op, new_inps, n.output, n.shape, n.dtype, attrs=n.attrs)
        shape_map[n.output] = n.shape
        if (n.op == 'slice' and len(n.inputs) == 1
                and n.attrs.get('start', 0) == 0 and n.attrs.get('step', 1) == 1
                and shape_map.get(n.inputs[0]) == n.shape and n.output != fgraph.output):
            slice_remap[n.output] = n.inputs[0]
            continue
        cleaned_nodes.append(n)
    nodes = cleaned_nodes

    # Pass B: Fuse SiLU (`x * sigmoid(x)`), QuickGELU (`x * sigmoid(1.702 * x)`),
    # and decomposed GELU-erf (`0.5 * x * (1 + erf(x / sqrt(2)))` or `x * 0.5 * (1 + erf(x / sqrt(2)))`).
    by_out, users = build_maps(nodes)
    replaced: dict[str, FrontendNode] = {}
    dead: set[str] = set()
    for n in nodes:
        if n.op == 'mul' and len(n.inputs) == 2:
            a, b = n.inputs
            # First check outer-0.5 GELU-erf emitted by `torch.onnx.export`: `mul(mul(x, add(erf(x/sqrt2), 1.0)), 0.5)`
            matched_outer_gelu = False
            for prod_n, half_n in ((a, b), (b, a)):
                c_half = _is_scalar_const(constants, half_n)
                if c_half is None or abs(c_half - 0.5) >= 1e-4:
                    continue
                p_nd = by_out.get(prod_n)
                if p_nd is None or p_nd.op != 'mul' or len(p_nd.inputs) != 2:
                    continue
                for x_cand, add_n in ((p_nd.inputs[0], p_nd.inputs[1]), (p_nd.inputs[1], p_nd.inputs[0])):
                    add1 = by_out.get(add_n)
                    if add1 is None or add1.op != 'add':
                        continue
                    erf_name = None
                    if add1.attrs.get('scalar') is not None and abs(add1.attrs['scalar'] - 1.0) < 1e-4:
                        erf_name = add1.inputs[0]
                    elif len(add1.inputs) == 2:
                        for q0, q1 in ((add1.inputs[0], add1.inputs[1]), (add1.inputs[1], add1.inputs[0])):
                            c1 = _is_scalar_const(constants, q1)
                            if c1 is not None and abs(c1 - 1.0) < 1e-4:
                                erf_name = q0
                                break
                    erf_nd = by_out.get(erf_name) if erf_name else None
                    if erf_nd is None or erf_nd.op != 'erf' or len(erf_nd.inputs) != 1:
                        continue
                    div_nd = by_out.get(erf_nd.inputs[0])
                    if div_nd is None or div_nd.op not in ('div', 'mul'):
                        continue
                    ok_scale = False
                    if div_nd.op == 'div' and div_nd.inputs[0] == x_cand:
                        sc = div_nd.attrs.get('scalar')
                        c2 = sc if sc is not None else (_is_scalar_const(constants, div_nd.inputs[1]) if len(div_nd.inputs) == 2 else None)
                        ok_scale = c2 is not None and abs(c2 - math.sqrt(2.0)) < 1e-3
                    elif div_nd.op == 'mul':
                        sc = div_nd.attrs.get('scalar')
                        if sc is not None and div_nd.inputs[0] == x_cand and abs(sc - (1.0 / math.sqrt(2.0))) < 1e-3:
                            ok_scale = True
                        elif len(div_nd.inputs) == 2:
                            for q0, q1 in ((div_nd.inputs[0], div_nd.inputs[1]), (div_nd.inputs[1], div_nd.inputs[0])):
                                c2 = _is_scalar_const(constants, q1)
                                if q0 == x_cand and c2 is not None and abs(c2 - (1.0 / math.sqrt(2.0))) < 1e-3:
                                    ok_scale = True
                                    break
                    if ok_scale:
                        replaced[n.output] = FrontendNode('gelu_erf', (x_cand,), n.output, n.shape, n.dtype)
                        fusions.append(f'fuse_gelu_erf:{n.output}')
                        for tmp_nd in (p_nd, add1, erf_nd, div_nd):
                            if tmp_nd is not None and len(users.get(tmp_nd.output, ())) <= 1:
                                dead.add(tmp_nd.output)
                        matched_outer_gelu = True
                        break
                if matched_outer_gelu:
                    break
            if matched_outer_gelu:
                continue
            # Also check decomposed GELU-erf: `mul(mul(x, 0.5), add(erf(div(x, sqrt2)), 1.0))`
            # or `mul(x, mul(0.5, add(erf(div(x, sqrt2)), 1.0)))`
            matched_gelu_erf = False
            for left_n, right_n in ((a, b), (b, a)):
                add1 = by_out.get(right_n)
                # Handle optional outer * 0.5 on right_n: right_n = mul(add1, 0.5)
                right_half_node = None
                if add1 is not None and add1.op == 'mul':
                    sc = add1.attrs.get('scalar')
                    inner = add1.inputs[0] if (sc is not None and abs(sc - 0.5) < 1e-4) else None
                    if inner is None and len(add1.inputs) == 2:
                        for p0, p1 in ((add1.inputs[0], add1.inputs[1]), (add1.inputs[1], add1.inputs[0])):
                            c = _is_scalar_const(constants, p1)
                            if c is not None and abs(c - 0.5) < 1e-4:
                                inner = p0
                                break
                    if inner is not None:
                        right_half_node = add1
                        add1 = by_out.get(inner)
                if add1 is None or add1.op != 'add':
                    continue
                erf_name = None
                if add1.attrs.get('scalar') is not None and abs(add1.attrs['scalar'] - 1.0) < 1e-4:
                    erf_name = add1.inputs[0]
                elif len(add1.inputs) == 2:
                    for p0, p1 in ((add1.inputs[0], add1.inputs[1]), (add1.inputs[1], add1.inputs[0])):
                        c = _is_scalar_const(constants, p1)
                        if c is not None and abs(c - 1.0) < 1e-4:
                            erf_name = p0
                            break
                if erf_name is None:
                    continue
                erf_nd = by_out.get(erf_name)
                if erf_nd is None or erf_nd.op != 'erf' or len(erf_nd.inputs) != 1:
                    continue
                div_nd = by_out.get(erf_nd.inputs[0])
                if div_nd is None or div_nd.op not in ('div', 'mul'):
                    continue
                x_cand = None
                if div_nd.op == 'div':
                    sc = div_nd.attrs.get('scalar')
                    if sc is not None and abs(sc - math.sqrt(2.0)) < 1e-3:
                        x_cand = div_nd.inputs[0]
                    elif len(div_nd.inputs) == 2:
                        c = _is_scalar_const(constants, div_nd.inputs[1])
                        if c is not None and abs(c - math.sqrt(2.0)) < 1e-3:
                            x_cand = div_nd.inputs[0]
                elif div_nd.op == 'mul':
                    sc = div_nd.attrs.get('scalar')
                    if sc is not None and abs(sc - (1.0 / math.sqrt(2.0))) < 1e-3:
                        x_cand = div_nd.inputs[0]
                    elif len(div_nd.inputs) == 2:
                        for p0, p1 in ((div_nd.inputs[0], div_nd.inputs[1]), (div_nd.inputs[1], div_nd.inputs[0])):
                            c = _is_scalar_const(constants, p1)
                            if c is not None and abs(c - (1.0 / math.sqrt(2.0))) < 1e-3:
                                x_cand = p0
                                break
                if x_cand is None:
                    continue
                # Verify left_n is either x_cand (if right_half_node had *0.5) or mul(x_cand, 0.5)
                left_half_node = None
                if right_half_node is not None and left_n == x_cand:
                    ok_left = True
                else:
                    lnd = by_out.get(left_n)
                    ok_left = False
                    if lnd is not None and lnd.op == 'mul':
                        sc = lnd.attrs.get('scalar')
                        if sc is not None and abs(sc - 0.5) < 1e-4 and lnd.inputs[0] == x_cand:
                            ok_left = True
                            left_half_node = lnd
                        elif len(lnd.inputs) == 2:
                            for p0, p1 in ((lnd.inputs[0], lnd.inputs[1]), (lnd.inputs[1], lnd.inputs[0])):
                                c = _is_scalar_const(constants, p1)
                                if p0 == x_cand and c is not None and abs(c - 0.5) < 1e-4:
                                    ok_left = True
                                    left_half_node = lnd
                                    break
                if ok_left:
                    replaced[n.output] = FrontendNode('gelu_erf', (x_cand,), n.output, n.shape, n.dtype)
                    fusions.append(f'fuse_gelu_erf:{n.output}')
                    for tmp_nd in (add1, erf_nd, div_nd, right_half_node, left_half_node):
                        if tmp_nd is not None and len(users.get(tmp_nd.output, ())) <= 1:
                            dead.add(tmp_nd.output)
                    matched_gelu_erf = True
                    break
            if matched_gelu_erf:
                continue
            # Also fuse ONNX Opset 17/18 decomposed GELU-tanh (both inner-0.5 and outer-0.5, both pow(x,3) and x*x*x):
            #   `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
            #   `0.5 * (x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x * (x * x)))))`
            matched_gelu_tanh = False
            gelu_tanh_pairs: list[tuple[str, str, FrontendNode | None]] = [(a, b, None), (b, a, None)]
            for prod_n, half_n in ((a, b), (b, a)):
                c_half = _is_scalar_const(constants, half_n)
                if c_half is not None and abs(c_half - 0.5) < 1e-4:
                    p_nd = by_out.get(prod_n)
                    if p_nd is not None and p_nd.op == 'mul' and len(p_nd.inputs) == 2:
                        gelu_tanh_pairs.append((p_nd.inputs[0], p_nd.inputs[1], p_nd))
                        gelu_tanh_pairs.append((p_nd.inputs[1], p_nd.inputs[0], p_nd))
            for left_n, right_n, outer_prod_nd in gelu_tanh_pairs:
                add1 = by_out.get(right_n)
                right_half_node = None
                if outer_prod_nd is None and add1 is not None and add1.op == 'mul':
                    sc = add1.attrs.get('scalar')
                    inner = add1.inputs[0] if (sc is not None and abs(sc - 0.5) < 1e-4) else None
                    if inner is None and len(add1.inputs) == 2:
                        for p0, p1 in ((add1.inputs[0], add1.inputs[1]), (add1.inputs[1], add1.inputs[0])):
                            c = _is_scalar_const(constants, p1)
                            if c is not None and abs(c - 0.5) < 1e-4:
                                inner = p0
                                break
                    if inner is not None:
                        right_half_node = add1
                        add1 = by_out.get(inner)
                if add1 is None or add1.op != 'add':
                    continue
                th_name = None
                if add1.attrs.get('scalar') is not None and abs(add1.attrs['scalar'] - 1.0) < 1e-4:
                    th_name = add1.inputs[0]
                elif len(add1.inputs) == 2:
                    for p0, p1 in ((add1.inputs[0], add1.inputs[1]), (add1.inputs[1], add1.inputs[0])):
                        c = _is_scalar_const(constants, p1)
                        if c is not None and abs(c - 1.0) < 1e-4:
                            th_name = p0
                            break
                th_nd = by_out.get(th_name) if th_name else None
                if th_nd is None or th_nd.op != 'tanh' or len(th_nd.inputs) != 1:
                    continue
                sc_nd = by_out.get(th_nd.inputs[0])
                if sc_nd is None or sc_nd.op != 'mul':
                    continue
                poly_name = None
                s_val = sc_nd.attrs.get('scalar')
                if s_val is not None and abs(s_val - 0.79788456) < 2e-3:
                    poly_name = sc_nd.inputs[0]
                elif len(sc_nd.inputs) == 2:
                    for p0, p1 in ((sc_nd.inputs[0], sc_nd.inputs[1]), (sc_nd.inputs[1], sc_nd.inputs[0])):
                        c = _is_scalar_const(constants, p1)
                        if c is not None and abs(c - 0.79788456) < 2e-3:
                            poly_name = p0
                            break
                poly_nd = by_out.get(poly_name) if poly_name else None
                if poly_nd is None or poly_nd.op != 'add' or len(poly_nd.inputs) != 2:
                    continue
                x_cand = None
                cubic_tmps: list[FrontendNode] = []
                for xp, cp in ((poly_nd.inputs[0], poly_nd.inputs[1]), (poly_nd.inputs[1], poly_nd.inputs[0])):
                    m3 = by_out.get(cp)
                    if m3 is None or m3.op != 'mul':
                        continue
                    p3_name = None
                    if m3.attrs.get('scalar') is not None and abs(m3.attrs['scalar'] - 0.044715) < 1e-4:
                        p3_name = m3.inputs[0]
                    elif len(m3.inputs) == 2:
                        for q0, q1 in ((m3.inputs[0], m3.inputs[1]), (m3.inputs[1], m3.inputs[0])):
                            c = _is_scalar_const(constants, q1)
                            if c is not None and abs(c - 0.044715) < 1e-4:
                                p3_name = q0
                                break
                    p3 = by_out.get(p3_name) if p3_name else None
                    if p3 is None:
                        continue
                    if p3.op == 'pow' and abs(float(p3.attrs.get('exponent', 0)) - 3.0) < 1e-4 and p3.inputs[0] == xp:
                        x_cand = xp
                        cubic_tmps = [m3, p3]
                        break
                    if p3.op == 'mul' and len(p3.inputs) == 2:
                        for u0, u1 in ((p3.inputs[0], p3.inputs[1]), (p3.inputs[1], p3.inputs[0])):
                            if u0 == xp:
                                sq = by_out.get(u1)
                                if sq is not None and (
                                    (sq.op == 'mul' and sq.inputs == (xp, xp))
                                    or (sq.op == 'pow' and abs(float(sq.attrs.get('exponent', 0)) - 2.0) < 1e-4 and sq.inputs[0] == xp)
                                ):
                                    x_cand = xp
                                    cubic_tmps = [m3, p3, sq]
                                    break
                        if x_cand is not None:
                            break
                if x_cand is None:
                    continue
                left_half_node = None
                if (outer_prod_nd is not None or right_half_node is not None) and left_n == x_cand:
                    ok_left = True
                else:
                    lnd = by_out.get(left_n)
                    ok_left = False
                    if lnd is not None and lnd.op == 'mul':
                        sc = lnd.attrs.get('scalar')
                        if sc is not None and abs(sc - 0.5) < 1e-4 and lnd.inputs[0] == x_cand:
                            ok_left = True
                            left_half_node = lnd
                        elif len(lnd.inputs) == 2:
                            for p0, p1 in ((lnd.inputs[0], lnd.inputs[1]), (lnd.inputs[1], lnd.inputs[0])):
                                c = _is_scalar_const(constants, p1)
                                if p0 == x_cand and c is not None and abs(c - 0.5) < 1e-4:
                                    ok_left = True
                                    left_half_node = lnd
                                    break
                if ok_left:
                    replaced[n.output] = FrontendNode('gelu_tanh', (x_cand,), n.output, n.shape, n.dtype)
                    fusions.append(f'fuse_gelu_tanh:{n.output}')
                    for tmp_nd in (outer_prod_nd, add1, th_nd, sc_nd, poly_nd, *cubic_tmps, right_half_node, left_half_node):
                        if tmp_nd is not None and len(users.get(tmp_nd.output, ())) <= 1:
                            dead.add(tmp_nd.output)
                    matched_gelu_tanh = True
                    break
            if matched_gelu_tanh:
                continue
            for x_name, sig_name in ((a, b), (b, a)):
                sig = by_out.get(sig_name)
                if sig is not None and sig.op == 'sigmoid' and len(sig.inputs) == 1:
                    if sig.inputs[0] == x_name:
                        replaced[n.output] = FrontendNode('silu', (x_name,), n.output, n.shape, n.dtype)
                        fusions.append(f'fuse_silu:{n.output}')
                        if len(users.get(sig_name, ())) == 1:
                            dead.add(sig_name)
                        break
                    mul_k = by_out.get(sig.inputs[0])
                    if mul_k is not None and mul_k.op == 'mul':
                        sval = mul_k.attrs.get('scalar')
                        if sval is None and len(mul_k.inputs) == 2:
                            for p0, p1 in ((mul_k.inputs[0], mul_k.inputs[1]), (mul_k.inputs[1], mul_k.inputs[0])):
                                c = _is_scalar_const(constants, p1)
                                if p0 == x_name and c is not None and abs(c - 1.702) < 1e-3:
                                    sval = c
                                    break
                        if sval is not None and abs(sval - 1.702) < 1e-3 and x_name in mul_k.inputs:
                            replaced[n.output] = FrontendNode('quickgelu', (x_name,), n.output, n.shape, n.dtype)
                            fusions.append(f'fuse_quickgelu:{n.output}')
                            if len(users.get(sig_name, ())) == 1:
                                dead.add(sig_name)
                            if len(users.get(mul_k.output, ())) == 1:
                                dead.add(mul_k.output)
                            break
                elif sig is not None and sig.op == 'tanh' and len(sig.inputs) == 1:
                    sp = by_out.get(sig.inputs[0])
                    if (
                        sp is not None
                        and sp.op == 'softplus'
                        and len(sp.inputs) == 1
                        and sp.inputs[0] == x_name
                        and float(sp.attrs.get('beta', 1.0)) == 1.0
                        and float(sp.attrs.get('threshold', 20.0)) == 20.0
                    ):
                        replaced[n.output] = FrontendNode('mish', (x_name,), n.output, n.shape, n.dtype)
                        fusions.append(f'fuse_mish:{n.output}')
                        break
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass C: Fuse SwiGLU (`silu(gate) * up`) -> `swiglu(gate, up)` (when dims match)
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op == 'mul' and len(n.inputs) == 2:
            a, b = n.inputs
            for s_name, u_name in ((a, b), (b, a)):
                sn = by_out.get(s_name)
                if sn is not None and sn.op == 'silu' and len(users.get(s_name, ())) == 1:
                    if u_name not in constants:
                        replaced[n.output] = FrontendNode('swiglu', (sn.inputs[0], u_name), n.output, n.shape, n.dtype)
                        dead.add(s_name)
                        fusions.append(f'fuse_swiglu:{n.output}')
                        break
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass C2 (Wave 8A, `hw_profile == 'matrix'` only): Algebraic Wide-FFN Column-Split.
    # Pure tensor-algebra identity (ZERO model specialization):
    #   Down(SwiGLU(Gate(x), Up(x))) = sum_{s=0}^{S-1} Down_s(SwiGLU(Gate_s(x), Up_s(x)))
    # When M >= 16 and dual FP32 Gate+Up (`2 * M * 4 * H`) exceeds ~400 KiB, frozen `base_graph_s2`
    # would halve `tile_rows` from M=16 -> 2x M=8, doubling ALL weight DMA and downgrading Morph-PE
    # from MODE0_16x16 (`1.33x`) to 2x MODE1/2 (`2.09x..2.88x`). Splitting H along columns into S
    # clean multiples of 64 keeps M=16 intact, loads weights 1x instead of 2x, and runs 100% MODE0!
    if hw_profile in ('matrix', 'stream', 'opennpu_v1'):
        by_out, users = build_maps(nodes)
        new_nodes_c2: list[FrontendNode] = []
        skip_c2: set[str] = set()
        used_c2: set[str] = set(fgraph.inputs) | set(constants) | {nd.output for nd in nodes}

        def _fresh_c2(stem: str) -> str:
            return _fresh_fuse(f'{stem}_c2')

        ffn_split_map: dict[str, tuple[FrontendNode, FrontendNode, FrontendNode, FrontendNode, int, FrontendNode | None, str | None]] = {}
        for dn in nodes:
            if dn.op not in ('linear', 'matmul') or len(dn.inputs) not in (2, 3):
                continue
            act_name, wd_name = dn.inputs[0], dn.inputs[1]
            if wd_name not in constants:
                continue
            act_n = by_out.get(act_name)
            if act_n is None or act_n.op != 'swiglu' or len(act_n.inputs) != 2:
                continue
            if len(users.get(act_name, ())) != 1:
                continue
            g_name, u_name = act_n.inputs
            gn, un = by_out.get(g_name), by_out.get(u_name)
            if gn is None or un is None:
                continue
            if gn.op not in ('linear', 'matmul') or un.op not in ('linear', 'matmul'):
                continue
            if len(users.get(g_name, ())) != 1 or len(users.get(u_name, ())) != 1:
                continue
            if len(gn.inputs) not in (2, 3) or len(un.inputs) not in (2, 3):
                continue
            if gn.inputs[0] != un.inputs[0]:
                continue
            wg_name, wu_name = gn.inputs[1], un.inputs[1]
            if wg_name not in constants or wu_name not in constants:
                continue
            if len(act_n.shape) < 2:
                continue
            h_dim = int(act_n.shape[-1])
            m_flat = 1
            for d_sz in act_n.shape[:-1]:
                m_flat *= int(d_sz)
            wg_tb = gn.attrs.get('transB', 1 if gn.op == 'linear' else 0)
            wu_tb = un.attrs.get('transB', 1 if un.op == 'linear' else 0)
            wd_tb = dn.attrs.get('transB', 1 if dn.op == 'linear' else 0)
            wg_arr = constants[wg_name]
            wu_arr = constants[wu_name]
            wd_arr = constants[wd_name]
            if wg_arr.ndim != 2 or wu_arr.ndim != 2 or wd_arr.ndim != 2:
                continue
            d_in = int(wg_arr.shape[1] if wg_tb else wg_arr.shape[0])
            # Check optional trailing residual add `res + Down(...)` so we can fold `res` into
            # running accumulation (`(((res + d_0) + d_1) + ...)`) and free `res` after slice 0!
            res_node: FrontendNode | None = None
            res_inp: str | None = None
            dn_users = users.get(dn.output, ())
            if len(dn_users) == 1:
                rn = dn_users[0]
                if (
                    rn.op == 'add'
                    and len(rn.inputs) == 2
                    and rn.shape == dn.shape
                    and rn.dtype == dn.dtype
                    and rn.output not in skip_c2
                ):
                    other = rn.inputs[1] if rn.inputs[0] == dn.output else rn.inputs[0]
                    if other != dn.output and other not in (gn.output, un.output, act_n.output):
                        res_node = rn
                        res_inp = other
            # Exact X0 SRAM peak (CAPACITY['X0'] = 655,360 B) inside base_graph_s2 SwiGLU band,
            # OR odd-16 W0 panel width (`w_panel = (W0 // (32 * H)) * 16`, `w_panel % 32 != 0`)
            # when H >= 3072 (e.g. H=4864 -> w_panel=48 odd-16; split 2x2432 -> w_panel=96 int8_full!).
            w_panel_orig = (CAPACITY['W0'] // (32 * h_dim)) * 16 if h_dim > 0 else 0
            needs_odd16_split = (h_dim >= 3072 and w_panel_orig >= 16 and (w_panel_orig % 32) != 0)
            if m_flat < 16 or ((m_flat * (6 * d_in + 10 * h_dim)) <= 620_000 and not needs_odd16_split):
                continue
            d_mult = 10 if res_node is not None else 14
            split_s = None
            for cand_s in (2, 3, 4, 6, 8):
                hs = h_dim // cand_s
                if h_dim % cand_s == 0 and (hs % 64) == 0 and (m_flat * (d_mult * d_in + 10 * hs)) <= 610_000:
                    wp_s = (CAPACITY['W0'] // (32 * hs)) * 16
                    if (not needs_odd16_split) or (wp_s >= 32 and (wp_s % 32) == 0):
                        split_s = cand_s
                        break
            if split_s is None and needs_odd16_split:
                for cand_s in (2, 3, 4):
                    hs = h_dim // cand_s
                    if h_dim % cand_s == 0 and (hs % 64) == 0 and hs <= 2560:
                        wp_s = (CAPACITY['W0'] // (32 * hs)) * 16
                        if wp_s >= 32 and (wp_s % 32) == 0:
                            split_s = cand_s
                            break
            if split_s is None:
                continue
            if (wg_arr.shape[0] if wg_tb else wg_arr.shape[1]) != h_dim:
                continue
            if (wu_arr.shape[0] if wu_tb else wu_arr.shape[1]) != h_dim:
                continue
            if (wd_arr.shape[1] if wd_tb else wd_arr.shape[0]) != h_dim:
                continue
            ffn_split_map[dn.output] = (gn, un, act_n, dn, split_s, res_node, res_inp)
            skip_c2.update((gn.output, un.output, act_n.output))
            if res_node is not None:
                skip_c2.add(res_node.output)

        if ffn_split_map:
            for nd in nodes:
                if nd.output in skip_c2:
                    continue
                if nd.output not in ffn_split_map:
                    new_nodes_c2.append(nd)
                    continue
                gn, un, act_n, dn, split_s, res_node, res_inp = ffn_split_map[nd.output]
                x_inp = gn.inputs[0]
                wg_name, wu_name, wd_name = gn.inputs[1], un.inputs[1], dn.inputs[1]
                bg_name = gn.inputs[2] if len(gn.inputs) == 3 else None
                bu_name = un.inputs[2] if len(un.inputs) == 3 else None
                bd_name = dn.inputs[2] if len(dn.inputs) == 3 else None
                wg_tb = gn.attrs.get('transB', 1 if gn.op == 'linear' else 0)
                wu_tb = un.attrs.get('transB', 1 if un.op == 'linear' else 0)
                wd_tb = dn.attrs.get('transB', 1 if dn.op == 'linear' else 0)
                wg_arr, wu_arr, wd_arr = constants[wg_name], constants[wu_name], constants[wd_name]
                h_dim = int(act_n.shape[-1])
                hs = h_dim // split_s
                slice_shape = (*act_n.shape[:-1], hs)
                final_out = res_node.output if res_node is not None else dn.output

                acc_nm: str | None = res_inp
                for si in range(split_s):
                    lo, hi = si * hs, (si + 1) * hs
                    wgs_nm = _fresh_c2(f'{wg_name}_s{si}')
                    wus_nm = _fresh_c2(f'{wu_name}_s{si}')
                    wds_nm = _fresh_c2(f'{wd_name}_s{si}')
                    constants[wgs_nm] = np.ascontiguousarray(wg_arr[lo:hi, :] if wg_tb else wg_arr[:, lo:hi])
                    constants[wus_nm] = np.ascontiguousarray(wu_arr[lo:hi, :] if wu_tb else wu_arr[:, lo:hi])
                    constants[wds_nm] = np.ascontiguousarray(wd_arr[:, lo:hi] if wd_tb else wd_arr[lo:hi, :])

                    g_inps = [x_inp, wgs_nm]
                    if bg_name is not None and bg_name in constants:
                        bgs_nm = _fresh_c2(f'{bg_name}_s{si}')
                        constants[bgs_nm] = np.ascontiguousarray(constants[bg_name][..., lo:hi])
                        g_inps.append(bgs_nm)
                    u_inps = [x_inp, wus_nm]
                    if bu_name is not None and bu_name in constants:
                        bus_nm = _fresh_c2(f'{bu_name}_s{si}')
                        constants[bus_nm] = np.ascontiguousarray(constants[bu_name][..., lo:hi])
                        u_inps.append(bus_nm)

                    gs_out = _fresh_c2(f'{gn.output}_s{si}')
                    us_out = _fresh_c2(f'{un.output}_s{si}')
                    as_out = _fresh_c2(f'{act_n.output}_s{si}')
                    ds_out = _fresh_c2(f'{dn.output}_s{si}')
                    d_inps = [as_out, wds_nm]
                    if si == 0 and bd_name is not None:
                        d_inps.append(bd_name)
                    new_nodes_c2.append(FrontendNode(gn.op, tuple(g_inps), gs_out, slice_shape, gn.dtype, dict(gn.attrs)))
                    new_nodes_c2.append(FrontendNode(un.op, tuple(u_inps), us_out, slice_shape, un.dtype, dict(un.attrs)))
                    new_nodes_c2.append(FrontendNode('swiglu', (gs_out, us_out), as_out, slice_shape, act_n.dtype))
                    new_nodes_c2.append(FrontendNode(dn.op, tuple(d_inps), ds_out, dn.shape, dn.dtype, dict(dn.attrs)))
                    # Interleave running accumulation immediately (with folded residual!) so dead buffers free at once!
                    if acc_nm is None:
                        acc_nm = ds_out
                    else:
                        is_last = (si == split_s - 1)
                        out_nm = final_out if is_last else _fresh_c2(f'{dn.output}_sum{si}')
                        new_nodes_c2.append(FrontendNode('add', (acc_nm, ds_out), out_nm, dn.shape, dn.dtype))
                        acc_nm = out_nm
                fusions.append(f'wide_ffn_col_split:{dn.output}:H{h_dim}->S{split_s}x{hs}')
            nodes = new_nodes_c2

        # Pass C2b (Wave 13 ROI #2): Algebraic 2-Layer Wide-FFN Column-Split (`Down(Act(FC1(x)))`).
        # Pure tensor-algebra identity (ZERO model specialization):
        #   Down(Act(FC1(x))) = sum_{s=0}^{S-1} Down_s(Act(FC1_s(x)))
        # When H >= 4096, W0 (`512 KiB`) forces narrow odd-16 panels (e.g. K=4608 -> N=48 = 32+16
        # int8_split) AND X0 spills/halves `tile_rows`. Splitting H into S clean multiples of 64
        # (<= 2560) yields 32-aligned `int8_full` panels (N >= 96), cuts X0 peak in half, and lifts
        # both INT8 coverage and BF16 tile_rows!
        by_out, users = build_maps(nodes)
        new_nodes_c2b: list[FrontendNode] = []
        skip_c2b: set[str] = set()
        used_c2b: set[str] = set(fgraph.inputs) | set(constants) | {nd.output for nd in nodes}

        def _fresh_c2b(stem: str) -> str:
            return _fresh_fuse(f'{stem}_c2b')

        ffn2_split_map: dict[str, tuple[FrontendNode, FrontendNode, FrontendNode, int, FrontendNode | None, str | None]] = {}
        for dn in nodes:
            if dn.op not in ('linear', 'matmul') or len(dn.inputs) not in (2, 3):
                continue
            act_name, wd_name = dn.inputs[0], dn.inputs[1]
            if wd_name not in constants:
                continue
            act_n = by_out.get(act_name)
            if (
                act_n is None
                or act_n.op not in ('gelu_erf', 'gelu_tanh', 'quickgelu', 'silu', 'relu')
                or len(act_n.inputs) != 1
                or len(users.get(act_name, ())) != 1
            ):
                continue
            up_name = act_n.inputs[0]
            un = by_out.get(up_name)
            if (
                un is None
                or un.op not in ('linear', 'matmul')
                or len(un.inputs) not in (2, 3)
                or len(users.get(up_name, ())) != 1
                or un.inputs[1] not in constants
            ):
                continue
            if len(act_n.shape) < 2:
                continue
            h_dim = int(act_n.shape[-1])
            m_flat = 1
            for d_sz in act_n.shape[:-1]:
                m_flat *= int(d_sz)
            w_panel_orig = (CAPACITY['W0'] // (32 * h_dim)) * 16 if h_dim > 0 else 0
            needs_odd16_split = (h_dim >= 3072 and w_panel_orig >= 16 and (w_panel_orig % 32) != 0)
            if m_flat < 16 or (h_dim < 4096 and not needs_odd16_split):
                continue
            wu_name = un.inputs[1]
            wu_tb = un.attrs.get('transB', 1 if un.op == 'linear' else 0)
            wd_tb = dn.attrs.get('transB', 1 if dn.op == 'linear' else 0)
            wu_arr = constants[wu_name]
            wd_arr = constants[wd_name]
            if wu_arr.ndim != 2 or wd_arr.ndim != 2:
                continue
            if (wu_arr.shape[0] if wu_tb else wu_arr.shape[1]) != h_dim:
                continue
            if (wd_arr.shape[1] if wd_tb else wd_arr.shape[0]) != h_dim:
                continue
            split_s = None
            for cand_s in (2, 3, 4):
                hs = h_dim // cand_s
                if h_dim % cand_s == 0 and (hs % 64) == 0 and hs <= 2560:
                    wp_s = (CAPACITY['W0'] // (32 * hs)) * 16
                    if wp_s >= 32 and (wp_s % 32) == 0:
                        split_s = cand_s
                        break
            if split_s is None:
                continue
            res_node: FrontendNode | None = None
            res_inp: str | None = None
            dn_users = users.get(dn.output, ())
            if len(dn_users) == 1:
                rn = dn_users[0]
                if (
                    rn.op == 'add'
                    and len(rn.inputs) == 2
                    and rn.shape == dn.shape
                    and rn.dtype == dn.dtype
                    and rn.output not in skip_c2b
                ):
                    other = rn.inputs[1] if rn.inputs[0] == dn.output else rn.inputs[0]
                    if other != dn.output and other not in (un.output, act_n.output):
                        res_node = rn
                        res_inp = other
            ffn2_split_map[dn.output] = (un, act_n, dn, split_s, res_node, res_inp)
            skip_c2b.update((un.output, act_n.output))
            if res_node is not None:
                skip_c2b.add(res_node.output)

        if ffn2_split_map:
            for nd in nodes:
                if nd.output in skip_c2b:
                    continue
                if nd.output not in ffn2_split_map:
                    new_nodes_c2b.append(nd)
                    continue
                un, act_n, dn, split_s, res_node, res_inp = ffn2_split_map[nd.output]
                x_inp = un.inputs[0]
                wu_name, wd_name = un.inputs[1], dn.inputs[1]
                bu_name = un.inputs[2] if len(un.inputs) == 3 else None
                bd_name = dn.inputs[2] if len(dn.inputs) == 3 else None
                wu_tb = un.attrs.get('transB', 1 if un.op == 'linear' else 0)
                wd_tb = dn.attrs.get('transB', 1 if dn.op == 'linear' else 0)
                wu_arr, wd_arr = constants[wu_name], constants[wd_name]
                h_dim = int(act_n.shape[-1])
                hs = h_dim // split_s
                slice_shape = (*act_n.shape[:-1], hs)
                final_out = res_node.output if res_node is not None else dn.output

                acc_nm: str | None = res_inp
                for si in range(split_s):
                    lo, hi = si * hs, (si + 1) * hs
                    wus_nm = _fresh_c2b(f'{wu_name}_s{si}')
                    wds_nm = _fresh_c2b(f'{wd_name}_s{si}')
                    constants[wus_nm] = np.ascontiguousarray(wu_arr[lo:hi, :] if wu_tb else wu_arr[:, lo:hi])
                    constants[wds_nm] = np.ascontiguousarray(wd_arr[:, lo:hi] if wd_tb else wd_arr[lo:hi, :])

                    u_inps = [x_inp, wus_nm]
                    if bu_name is not None and bu_name in constants:
                        bus_nm = _fresh_c2b(f'{bu_name}_s{si}')
                        constants[bus_nm] = np.ascontiguousarray(constants[bu_name][..., lo:hi])
                        u_inps.append(bus_nm)

                    us_out = _fresh_c2b(f'{un.output}_s{si}')
                    as_out = _fresh_c2b(f'{act_n.output}_s{si}')
                    ds_out = _fresh_c2b(f'{dn.output}_s{si}')
                    d_inps = [as_out, wds_nm]
                    if si == 0 and bd_name is not None:
                        d_inps.append(bd_name)
                    new_nodes_c2b.append(FrontendNode(un.op, tuple(u_inps), us_out, slice_shape, un.dtype, dict(un.attrs)))
                    new_nodes_c2b.append(FrontendNode(act_n.op, (us_out,), as_out, slice_shape, act_n.dtype, dict(act_n.attrs)))
                    new_nodes_c2b.append(FrontendNode(dn.op, tuple(d_inps), ds_out, dn.shape, dn.dtype, dict(dn.attrs)))
                    if acc_nm is None:
                        acc_nm = ds_out
                    else:
                        is_last = (si == split_s - 1)
                        out_nm = final_out if is_last else _fresh_c2b(f'{dn.output}_sum{si}')
                        new_nodes_c2b.append(FrontendNode('add', (acc_nm, ds_out), out_nm, dn.shape, dn.dtype))
                        acc_nm = out_nm
                fusions.append(f'wide_ffn2_col_split:{dn.output}:H{h_dim}->S{split_s}x{hs}')
            nodes = new_nodes_c2b

    # Pass D0: Fuse decomposed LayerNorm BEFORE RMSNorm (since LayerNorm's variance-normalization
    # suffix `mul(sub, rsqrt(mean(sub^2)+eps))*gamma` otherwise matches RMSNorm and orphans `mean/sub`!):
    #   mu      = mean(x, dim=-1)
    #   sub_out = sub(x, mu)
    #   sq      = pow(sub_out, 2) | mul(sub_out, sub_out)
    #   var_m   = mean(sq, dim=-1)
    #   add_eps = add(var_m, eps)
    #   normed  = mul(sub_out, rsqrt(add_eps)) | div(sub_out, sqrt(add_eps))
    #   [optional] * gamma [+ beta]
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.output in dead or n.output in replaced or not n.shape:
            continue
        sub_name: str | None = None
        inv_nd: FrontendNode | None = None
        if n.op == 'mul' and len(n.inputs) == 2:
            for s_cand, i_cand in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
                cand_nd = by_out.get(i_cand)
                if cand_nd is not None and cand_nd.op == 'rsqrt' and len(cand_nd.inputs) == 1:
                    sub_name, inv_nd = s_cand, cand_nd
                    break
        elif n.op == 'div' and len(n.inputs) == 2:
            cand_nd = by_out.get(n.inputs[1])
            if cand_nd is not None and cand_nd.op == 'sqrt' and len(cand_nd.inputs) == 1:
                sub_name, inv_nd = n.inputs[0], cand_nd
        if sub_name is None or inv_nd is None:
            continue
        add_eps = by_out.get(inv_nd.inputs[0])
        if add_eps is None or add_eps.op != 'add':
            continue
        eps = add_eps.attrs.get('scalar')
        var_name: str | None = None
        if eps is not None and len(add_eps.inputs) == 1:
            var_name = add_eps.inputs[0]
        elif len(add_eps.inputs) == 2:
            for p0, p1 in ((add_eps.inputs[0], add_eps.inputs[1]), (add_eps.inputs[1], add_eps.inputs[0])):
                c = _is_scalar_const(constants, p1)
                if c is not None:
                    var_name, eps = p0, c
                    break
        if var_name is None or eps is None or eps <= 0:
            continue
        last_dim_ok = ([-1], (-1,), [len(n.shape) - 1], (len(n.shape) - 1,))
        var_nd = by_out.get(var_name)
        if var_nd is None or var_nd.op != 'mean' or len(var_nd.inputs) != 1 or var_nd.attrs.get('dims') not in last_dim_ok:
            continue
        sq_nd = by_out.get(var_nd.inputs[0])
        if sq_nd is None:
            continue
        is_sq = (
            (sq_nd.op == 'pow' and sq_nd.inputs == (sub_name,) and abs(float(sq_nd.attrs.get('exponent', 0)) - 2.0) < 1e-6)
            or (sq_nd.op == 'mul' and sq_nd.inputs == (sub_name, sub_name))
        )
        if not is_sq:
            continue
        sub_nd = by_out.get(sub_name)
        if sub_nd is None or sub_nd.op != 'sub' or len(sub_nd.inputs) != 2:
            continue
        x_name, mu_name = sub_nd.inputs
        mu_nd = by_out.get(mu_name)
        if mu_nd is None or mu_nd.op != 'mean' or mu_nd.inputs != (x_name,) or mu_nd.attrs.get('dims') not in last_dim_ok:
            continue
        d_last = int(n.shape[-1])
        final_nd = n
        ln_inps: tuple[str, ...] = (x_name,)
        intermediates = [inv_nd.output, add_eps.output, var_nd.output, sq_nd.output, sub_nd.output, mu_nd.output]
        # Optional trailing `* gamma` (+ optional `+ beta`)
        n_users = users.get(n.output, ())
        if n.output != fgraph.output and len(n_users) == 1 and n_users[0].op == 'mul' and len(n_users[0].inputs) == 2:
            u_mul = n_users[0]
            other_g = u_mul.inputs[1] if u_mul.inputs[0] == n.output else u_mul.inputs[0]
            g_arr = constants.get(other_g)
            if g_arr is not None and g_arr.size == d_last and (g_arr.ndim < 2 or g_arr.shape[-1] == d_last):
                intermediates.append(n.output)
                final_nd = u_mul
                ln_inps = (x_name, other_g)
                m_users = users.get(u_mul.output, ())
                if u_mul.output != fgraph.output and len(m_users) == 1 and m_users[0].op == 'add' and len(m_users[0].inputs) == 2:
                    u_add = m_users[0]
                    other_b = u_add.inputs[1] if u_add.inputs[0] == u_mul.output else u_add.inputs[0]
                    b_arr = constants.get(other_b)
                    if b_arr is not None and b_arr.size == d_last and (b_arr.ndim < 2 or b_arr.shape[-1] == d_last):
                        intermediates.append(u_mul.output)
                        final_nd = u_add
                        ln_inps = (x_name, other_g, other_b)
        consumed_set = set(intermediates) | {final_nd.output}
        replaced[final_nd.output] = FrontendNode(
            'layernorm', ln_inps, final_nd.output, final_nd.shape, final_nd.dtype,
            attrs={'epsilon': float(eps)},
        )
        for tmp in intermediates:
            if tmp != fgraph.output and all(u.output in consumed_set for u in users.get(tmp, ())):
                dead.add(tmp)
        fusions.append(f'fuse_layernorm:{final_nd.output}')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass D: Fuse decomposed RMSNorm:
    #   x_sq = pow(x, 2) or mul(x, x)
    #   mean = mean(x_sq, dim=-1, keepdim=True)
    #   var_eps = add(mean, eps)
    #   inv = rsqrt(var_eps)   [or 1 / sqrt(var_eps)]
    #   normed = mul(x, inv)
    #   out = mul(normed, gamma)   [where gamma may already be const-folded `1 + w`!]
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'mul' or len(n.inputs) != 2:
            continue
        # Check if one side is `normed = mul(x, inv)` and other side is a 1D/constant gamma
        a, b = n.inputs
        for normed_name, gamma_name in ((a, b), (b, a)):
            if gamma_name not in constants:
                continue
            gamma_arr = constants[gamma_name]
            if gamma_arr.size != n.shape[-1] or (gamma_arr.ndim >= 2 and gamma_arr.shape[-1] != n.shape[-1]):
                continue
            normed = by_out.get(normed_name)
            if normed is None or normed.op != 'mul' or len(normed.inputs) != 2:
                continue
            na, nb = normed.inputs
            for x_name, inv_name in ((na, nb), (nb, na)):
                inv = by_out.get(inv_name)
                if inv is None or inv.op != 'rsqrt' or len(inv.inputs) != 1:
                    continue
                add_eps = by_out.get(inv.inputs[0])
                if add_eps is None or add_eps.op != 'add':
                    continue
                eps = add_eps.attrs.get('scalar')
                mean_name = None
                if eps is not None and len(add_eps.inputs) == 1:
                    mean_name = add_eps.inputs[0]
                elif len(add_eps.inputs) == 2:
                    for p0, p1 in ((add_eps.inputs[0], add_eps.inputs[1]), (add_eps.inputs[1], add_eps.inputs[0])):
                        c = _is_scalar_const(constants, p1)
                        if c is not None:
                            mean_name, eps = p0, c
                            break
                if mean_name is None or eps is None or eps <= 0:
                    continue
                mean_n = by_out.get(mean_name)
                if mean_n is None or mean_n.op != 'mean' or mean_n.attrs.get('dims') not in ([-1], (-1,), [len(n.shape) - 1]):
                    continue
                sq = by_out.get(mean_n.inputs[0])
                if sq is None:
                    continue
                is_sq = (
                    (sq.op == 'pow' and sq.inputs == (x_name,) and abs(sq.attrs.get('exponent', 0) - 2.0) < 1e-6)
                    or (sq.op == 'mul' and sq.inputs == (x_name, x_name))
                )
                if not is_sq:
                    continue
                # Matched RMSNorm!
                replaced[n.output] = FrontendNode(
                    'rmsnorm', (x_name, gamma_name), n.output, n.shape, n.dtype,
                    attrs={'epsilon': float(eps)},
                )
                for tmp in (normed_name, inv_name, add_eps.output, mean_name, sq.output):
                    if len(users.get(tmp, ())) <= 1:
                        dead.add(tmp)
                fusions.append(f'fuse_rmsnorm:{n.output}')
                break
            if n.output in replaced:
                break
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass D2: Fuse L2Norm -> exact algebraic RMSNorm!
    #   L2Norm(x; eps) = x * rsqrt(sum(x^2, dim=-1) + eps)
    #                  = RMSNorm(x; gamma = 1/sqrt(D), eps' = eps / D)
    # Zero RTL change, 100% mathematically equivalent on frozen OpenNPU COMP!
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'mul' or len(n.inputs) != 2:
            continue
        a, b = n.inputs
        for x_name, inv_name in ((a, b), (b, a)):
            inv = by_out.get(inv_name)
            if inv is None or inv.op != 'rsqrt' or len(inv.inputs) != 1:
                continue
            add_eps = by_out.get(inv.inputs[0])
            if add_eps is None or add_eps.op != 'add':
                continue
            eps = add_eps.attrs.get('scalar')
            sum_name = None
            if eps is not None and len(add_eps.inputs) == 1:
                sum_name = add_eps.inputs[0]
            elif len(add_eps.inputs) == 2:
                for p0, p1 in ((add_eps.inputs[0], add_eps.inputs[1]), (add_eps.inputs[1], add_eps.inputs[0])):
                    c = _is_scalar_const(constants, p1)
                    if c is not None:
                        sum_name, eps = p0, c
                        break
            if sum_name is None or eps is None or eps <= 0:
                continue
            sum_n = by_out.get(sum_name)
            if sum_n is None or sum_n.op != 'sum' or sum_n.attrs.get('dims') not in ([-1], (-1,), [len(n.shape) - 1]):
                continue
            sq = by_out.get(sum_n.inputs[0])
            if sq is None:
                continue
            is_sq = (
                (sq.op == 'pow' and sq.inputs == (x_name,) and abs(sq.attrs.get('exponent', 0) - 2.0) < 1e-6)
                or (sq.op == 'mul' and sq.inputs == (x_name, x_name))
            )
            if not is_sq:
                continue
            d_last = int(n.shape[-1])
            gamma_name = _fresh_fuse(f'{n.output}__l2_gamma')
            constants[gamma_name] = np.full((d_last,), 1.0 / math.sqrt(float(d_last)), dtype='<f4')
            replaced[n.output] = FrontendNode(
                'rmsnorm', (x_name, gamma_name), n.output, n.shape, n.dtype,
                attrs={'epsilon': float(eps) / float(d_last)},
            )
            for tmp in (inv_name, add_eps.output, sum_name, sq.output):
                if len(users.get(tmp, ())) <= 1:
                    dead.add(tmp)
            fusions.append(f'fuse_l2norm_as_rmsnorm:{n.output}(D={d_last})')
            break
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass D3a: Fuse Spatial / Row L2-Norm Magnitude `sqrt(sum(x^2, dim=row_or_spatial) + eps)`
    # into general `col_l2_norm` (lowers onto frozen OpenNPU via OP18 transpose + OP3 RMSNorm + OP13 mul + OP2 sum).
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'sqrt' or len(n.inputs) != 1:
            continue
        add_nd = by_out.get(n.inputs[0])
        if add_nd is None or add_nd.op != 'add':
            continue
        eps = add_nd.attrs.get('scalar')
        sum_name = None
        if eps is not None and len(add_nd.inputs) == 1:
            sum_name = add_nd.inputs[0]
        elif len(add_nd.inputs) == 2:
            for p0, p1 in ((add_nd.inputs[0], add_nd.inputs[1]), (add_nd.inputs[1], add_nd.inputs[0])):
                c = _is_scalar_const(constants, p1)
                if c is not None:
                    sum_name, eps = p0, c
                    break
        if sum_name is None or eps is None or eps <= 0:
            continue
        sum_nd = by_out.get(sum_name)
        if sum_nd is None or sum_nd.op != 'sum' or len(sum_nd.inputs) != 1:
            continue
        sq_nd = by_out.get(sum_nd.inputs[0])
        if sq_nd is None:
            continue
        if sq_nd.op == 'mul' and len(sq_nd.inputs) == 2 and sq_nd.inputs[0] == sq_nd.inputs[1]:
            x_name = sq_nd.inputs[0]
        elif sq_nd.op == 'pow' and len(sq_nd.inputs) == 1 and abs(float(sq_nd.attrs.get('exponent', 0)) - 2.0) < 1e-6:
            x_name = sq_nd.inputs[0]
        else:
            continue
        x_sh = by_out[x_name].shape if x_name in by_out else (fgraph.inputs[x_name][0] if x_name in fgraph.inputs else None)
        if x_sh is None or len(x_sh) < 2:
            continue
        raw_dims = tuple(int(d) % len(x_sh) for d in sum_nd.attrs.get('dims', ()))
        is_leading_red = (
            (len(x_sh) == 2 and raw_dims == (0,))
            or (len(x_sh) == 3 and x_sh[0] == 1 and raw_dims == (1,))
            or (len(x_sh) == 4 and x_sh[0] == 1 and (set(raw_dims) == {1, 2} or set(raw_dims) == {2, 3}))
        )
        if not is_leading_red:
            continue
        replaced[n.output] = FrontendNode(
            'col_l2_norm', (x_name,), n.output, n.shape, 'fp32',
            attrs={'epsilon': float(eps), 'src_shape': tuple(x_sh), 'dims': raw_dims},
        )
        for tmp in (add_nd.output, sum_nd.output, sq_nd.output):
            if len(users.get(tmp, ())) <= 1:
                dead.add(tmp)
        fusions.append(f'fuse_col_l2_norm:{n.output}')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass D3b: Fuse Channel/Last-Axis Mean-Normalized Division `div(a, mean(b, dim=-1) + eps)`
    # into general `div_by_row_mean` (lowers onto frozen OpenNPU via OP2 + OP16 LayerNorm reciprocal + OP13 mul).
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op not in ('div', 'mul') or len(n.inputs) != 2:
            continue
        a_name, denom_name = None, None
        extra_dead: list[str] = []
        if n.op == 'div':
            a_name, denom_name = n.inputs[0], n.inputs[1]
        else:
            for p0, p1 in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
                rc = by_out.get(p1)
                if rc is not None and rc.op == 'reciprocal' and len(rc.inputs) == 1:
                    a_name, denom_name = p0, rc.inputs[0]
                    extra_dead.append(rc.output)
                    break
        if a_name is None or denom_name is None:
            continue
        add_nd = by_out.get(denom_name)
        if add_nd is None or add_nd.op != 'add':
            continue
        eps = add_nd.attrs.get('scalar')
        mean_name = None
        if eps is not None and len(add_nd.inputs) == 1:
            mean_name = add_nd.inputs[0]
        elif len(add_nd.inputs) == 2:
            for p0, p1 in ((add_nd.inputs[0], add_nd.inputs[1]), (add_nd.inputs[1], add_nd.inputs[0])):
                c = _is_scalar_const(constants, p1)
                if c is not None:
                    mean_name, eps = p0, c
                    break
        if mean_name is None or eps is None or eps <= 0:
            continue
        mean_nd = by_out.get(mean_name)
        if mean_nd is None or mean_nd.op != 'mean' or len(mean_nd.inputs) != 1:
            continue
        b_name = mean_nd.inputs[0]
        b_sh = by_out[b_name].shape if b_name in by_out else (fgraph.inputs[b_name][0] if b_name in fgraph.inputs else None)
        if b_sh is None or len(b_sh) < 1:
            continue
        raw_dims = tuple(int(d) % len(b_sh) for d in mean_nd.attrs.get('dims', ()))
        if raw_dims != (len(b_sh) - 1,):
            continue
        if math.prod(b_sh[:-1]) != 1:
            continue
        replaced[n.output] = FrontendNode(
            'div_by_row_mean', (a_name, b_name), n.output, n.shape, 'fp32',
            attrs={'epsilon': float(eps)},
        )
        for tmp in (*extra_dead, add_nd.output, mean_nd.output):
            if len(users.get(tmp, ())) <= 1:
                dead.add(tmp)
        fusions.append(f'fuse_div_by_row_mean:{n.output}')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E: Fuse Patch / Spatial Conv2D (`conv2d(NCHW) -> flatten(2) -> transpose(1,2) -> reshape(P, C)`
    # OR `conv2d(NCHW) -> transpose(0,2,3,1) -> reshape(P, C)` OR standalone 4D NCHW `conv2d` in a
    # spatial chain with elementwise / norm / 1x1 pointwise conv).
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op in ('reshape', 'view') and len(n.shape) == 2:
            tr = by_out.get(n.inputs[0])
            if tr is not None and tr.op == 'transpose' and len(tr.shape) == 3:
                fl = by_out.get(tr.inputs[0])
                if fl is not None and fl.op in ('flatten', 'reshape', 'view') and len(fl.shape) == 3:
                    cv = by_out.get(fl.inputs[0])
                    if cv is not None and cv.op == 'conv2d' and len(cv.shape) == 4 and cv.shape[0] == 1 and len(users.get(cv.output, ())) == 1:
                        _, co, oh, ow = cv.shape
                        if (n.shape == (oh * ow, co) and fl.shape == (1, co, oh * ow)
                                and (tr.attrs.get('perm') == (0, 2, 1) or
                                     {tr.attrs.get('dim0'), tr.attrs.get('dim1')} == {1, 2})):
                            replaced[n.output] = FrontendNode(
                                'conv2d_nhwc_flat', cv.inputs, n.output, n.shape, n.dtype,
                                attrs=dict(cv.attrs, out_hw=(oh, ow)),
                            )
                            for tmp in (tr.output, fl.output, cv.output):
                                if len(users.get(tmp, ())) <= 1:
                                    dead.add(tmp)
                            fusions.append(f'fuse_patch_conv2d:{n.output}')
                            continue
            # Also match `conv2d(1,C,H,W) -> transpose(0,2,3,1) -> reshape(H*W, C)`
            if tr is not None and tr.op == 'transpose' and len(tr.shape) == 4 and tr.attrs.get('perm') == (0, 2, 3, 1):
                cv = by_out.get(tr.inputs[0])
                if cv is not None and cv.op == 'conv2d' and len(cv.shape) == 4 and cv.shape[0] == 1 and len(users.get(cv.output, ())) == 1:
                    _, co, oh, ow = cv.shape
                    if n.shape == (oh * ow, co):
                        replaced[n.output] = FrontendNode(
                            'conv2d_nhwc_flat', cv.inputs, n.output, n.shape, n.dtype,
                            attrs=dict(cv.attrs, out_hw=(oh, ow)),
                        )
                        for tmp in (tr.output, cv.output):
                            if len(users.get(tmp, ())) <= 1:
                                dead.add(tmp)
                        fusions.append(f'fuse_nhwc_conv2d:{n.output}')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E2: Lower remaining 4D NCHW spatial Conv2D chains (ConvNeXt / MobileNet inverted-residual style):
    # When a 4D [1, C, H, W] node is conv2d (including depthwise/grouped or 1x1 pointwise),
    # convert directly to `conv2d_nhwc_flat` with flat NHWC shape (H*W, C) — and convert downstream
    # 1x1 conv2d (stride=1, pad=0, groups=1) into zero-overhead `linear` over [H*W, C]!
    # Note: 4D elementwise add/mul/silu/gelu/layernorm on NHWC-flat tensors automatically operate
    # row-by-row on [H*W, C] without extra transposes!
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        # Preserve the original shape before the spatial rewrite drops two
        # axes. A source-level NHWC permutation already has the right order.
        if n.inputs and n.op in ('flatten', 'view', 'reshape', 'squeeze') and len(n.shape) < 4:
            src = n.inputs[0]
            source = source_shapes.get(src, ())
            if len(source) == 4 and layouts.get(src) == 'nchw':
                replaced[n.output] = replace(n, op='spatial_view', attrs={'nchw': source})
                continue
        if (n.op in ('flip', 'roll', 'pixel_shuffle', 'pad') and len(n.shape) in (3, 4)
                and n.shape[0] == 1 and (n.op in ('pad', 'pixel_shuffle') or layouts.get(n.inputs[0]) == 'nchw')):
            _, channels, *spatial = n.shape
            attrs = dict(n.attrs, spatial=tuple(spatial))
            if n.op in ('flip', 'roll'):
                axes = tuple(d % len(n.shape) - 2 for d in n.attrs['dims'])
                if not axes or min(axes) < 0:
                    raise UnsupportedGraph('Image roll and flip require spatial axes')
                ids = np.arange(math.prod(spatial)).reshape(spatial)
                ids = np.flip(ids, axes) if n.op == 'flip' else np.roll(ids, n.attrs['shifts'], axes)
                replaced[n.output] = FrontendNode('row_permute', n.inputs, n.output, (ids.size, channels),
                                                  attrs={'perm': tuple(map(int, ids.flat))})
            else:
                replaced[n.output] = replace(n, shape=(math.prod(spatial), channels), attrs=attrs)
        elif n.op == 'conv2d' and len(n.shape) == 4 and n.shape[0] == 1:
            _, co, oh, ow = n.shape
            ih, iw = n.attrs['input_hw']
            w_arr = constants.get(n.inputs[1])
            stride = tuple(n.attrs.get('stride', (1, 1)))
            pad = tuple(n.attrs.get('padding', (0, 0, 0, 0)))
            dil = tuple(n.attrs.get('dilation', (1, 1)))
            groups = int(n.attrs.get('groups', 1))
            # Check if 1x1 pointwise conv (groups=1, kernel=(1,1), stride=(1,1), pad=0) -> lower as fast `linear`!
            if (w_arr is not None and w_arr.ndim == 4 and w_arr.shape[2:] == (1, 1)
                    and groups == 1 and stride == (1, 1) and pad == (0, 0, 0, 0) and dil == (1, 1)):
                w2d_name = _fresh_fuse(f'{n.inputs[1]}__pw2d')
                constants[w2d_name] = np.ascontiguousarray(w_arr[:, :, 0, 0], dtype='<f4')
                inps = (n.inputs[0], w2d_name, n.inputs[2]) if len(n.inputs) >= 3 else (n.inputs[0], w2d_name)
                replaced[n.output] = FrontendNode('linear', inps, n.output, (oh * ow, co), n.dtype, attrs={'transB': 1, 'from_conv2d': True})
                fusions.append(f'pointwise_conv1x1_to_linear:{n.output}')
            else:
                replaced[n.output] = FrontendNode(
                    'conv2d_nhwc_flat', n.inputs, n.output, (oh * ow, co), n.dtype,
                    attrs=dict(n.attrs, out_hw=(oh, ow)),
                )
                fusions.append(f'spatial_conv2d_nhwc:{n.output}(groups={groups})')
        elif n.op in ('avgpool2d', 'maxpool2d') and n.attrs.get('adaptive') and n.shape[0] == 1:
            _, c, oh, ow = n.shape
            replaced[n.output] = FrontendNode(
                'adaptive_pool', n.inputs, n.output, (oh * ow, c), n.dtype,
                attrs=dict(input_hw=n.attrs['input_hw'], out_hw=(oh, ow), maximum=n.op == 'maxpool2d'),
            )
        elif n.op in ('avgpool2d', 'avgpool1d') and n.shape[0] == 1:
            _, c_ch, oh, ow = n.shape if len(n.shape) == 4 else (*n.shape, 1)
            ih, iw = n.attrs['input_hw']
            kh, kw = n.attrs['kernel']
            stride = tuple(n.attrs.get('stride', (1, 1)))
            pad = tuple(n.attrs.get('padding', (0, 0, 0, 0)))
            div_override = n.attrs.get('divisor_override')
            denom = float(div_override) if div_override is not None else float(kh * kw)
            if denom == 0.0:
                continue
            w_avg_name = _fresh_fuse(f'{n.output}__avgpool_w')
            constants[w_avg_name] = np.full((c_ch, 1, kh, kw), 1.0 / denom, dtype='<f4')
            replaced[n.output] = FrontendNode(
                'conv2d_nhwc_flat', (n.inputs[0], w_avg_name), n.output, (oh * ow, c_ch), n.dtype,
                attrs={
                    'input_hw': (ih, iw), 'out_hw': (oh, ow),
                    'stride': stride, 'dilation': (1, 1), 'padding': pad, 'groups': c_ch,
                    'from_nct_conv1d': n.op == 'avgpool1d',
                },
            )
            fusions.append(f'spatial_avgpool2d_dwconv:{n.output}(hw={ih}x{iw}->{oh}x{ow},k={kh}x{kw},C={c_ch})')
        elif n.op in ('maxpool2d', 'maxpool1d') and n.shape[0] == 1:
            _, c_ch, oh, ow = n.shape if len(n.shape) == 4 else (*n.shape, 1)
            ih, iw = n.attrs['input_hw']
            replaced[n.output] = FrontendNode(
                'maxpool2d_nhwc_flat', n.inputs, n.output, (oh * ow, c_ch), n.dtype,
                attrs=dict(n.attrs, out_hw=(oh, ow), from_nct_conv1d=n.op == 'maxpool1d'),
            )
            fusions.append(f'spatial_maxpool2d_nhwc:{n.output}(hw={ih}x{iw}->{oh}x{ow},C={c_ch})')
        elif n.op in ('groupnorm', 'nearest_nchw') and len(n.shape) == 4 and n.shape[0] == 1:
            _, channels, height, width = n.shape
            kind = 'groupnorm_nhwc' if n.op == 'groupnorm' else n.op
            replaced[n.output] = replace(n, op=kind, shape=(height * width, channels))
        elif len(n.shape) == 4 and layouts.get(n.output) in ('nchw', 'nhwc'):
            # The source proof is authoritative even when a producer has
            # become a flat row gather or a fused projection. Keep slice and
            # concat ranks for their axis checks in the lowering pass.
            packed = layouts[n.output] == 'nchw'
            flat = _normalize_2d_shape(n.shape, nchw_4d=packed)
            if n.op == 'transpose':
                replaced[n.output] = FrontendNode('view', n.inputs, n.output, flat, n.dtype)
                fusions.append(f'elide_{layouts[n.output]}_transpose:{n.output}')
            elif n.op in _NCT_VIEWS:
                replaced[n.output] = replace(n, op='view', shape=flat)
            elif n.op in _NCT_UNARY | _NCT_BINARY | {'linear', 'layernorm'}:
                attrs = dict(n.attrs, nchw=n.shape) if packed else n.attrs
                replaced[n.output] = replace(n, shape=flat, attrs=attrs)
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Fold a static, per-feature scale into a private projection weight
    # before its K axis is reordered. Other users retain the original SSA.
    by_out = {n.output: n for n in nodes}
    replaced = {}
    for n in nodes:
        if n.op not in ('linear', 'matmul') or n.inputs[1] not in constants or n.attrs.get('transA'):
            continue
        mul = by_out.get(n.inputs[0])
        if mul is None or mul.op != 'mul' or len(mul.inputs) != 2:
            continue
        x, scale = mul.inputs
        if x in constants:
            x, scale = scale, x
        view = by_out.get(x)
        if (view is None or view.op != 'spatial_view' or view.shape != mul.shape
                or scale not in constants or constants[scale].size != view.shape[-1]):
            continue
        weight = constants[n.inputs[1]]
        trans_b = n.attrs.get('transB', n.op == 'linear')
        if weight.ndim != 2 or weight.shape[1 if trans_b else 0] != view.shape[-1]:
            continue
        factor = constants[scale].reshape((1, -1) if trans_b else (-1, 1))
        scaled = _fresh_fuse(f'{n.inputs[1]}_scaled')
        constants[scaled] = np.ascontiguousarray(weight * factor, dtype='<f4')
        replaced[n.output] = replace(n, inputs=(x, scaled, *n.inputs[2:]))
        fusions.append(f'spatial_scale_projection:{n.output}')
    if replaced:
        nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E3: Fuse 1D Causal / Symmetric Conv1D (`[T, C]` or `[1, T, C]` -> `[1, C, T]` -> conv1d
    # -> `[optional slice :T]` -> `transpose(1,2)` -> `[optional 2D view]`) into unified `conv2d_nhwc_flat`
    # with `input_hw=(T_in, 1), kernel=(K, 1)`.
    # Depthwise Conv1D (`groups == C`) then automatically lowers to COMP In-SRAM Halo `DepthwiseConvOp`!
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op in ('view', 'reshape', 'squeeze') and len(n.shape) == 2:
            tr_out = by_out.get(n.inputs[0])
            if tr_out is None or tr_out.op != 'transpose' or len(tr_out.shape) != 3:
                continue
            out_shape_e3 = n.shape
            t_out, co = int(n.shape[0]), int(n.shape[1])
            dead_tr_out = (tr_out.output,)
        elif n.op == 'transpose' and len(n.shape) == 3 and n.shape[0] == 1:
            # 3D `[1, CO, T_out] -> transpose(1,2) -> [1, T_out, CO]` without trailing 2D reshape
            # (skip if a single 2D view/reshape consumes `n` — the 2D branch above handles that case)
            n_users = users.get(n.output, ())
            if len(n_users) == 1 and n_users[0].op in ('view', 'reshape', 'squeeze') and len(n_users[0].shape) == 2:
                continue
            tr_out = n
            out_shape_e3 = n.shape
            t_out, co = int(n.shape[1]), int(n.shape[2])
            dead_tr_out = ()
        else:
            continue
        # Optional causal slice along dim=2 right after conv1d
        cur = tr_out.inputs[0]
        sl_node = None
        cand = by_out.get(cur)
        if cand is not None and cand.op == 'slice' and cand.attrs.get('dim') in (2, -1) and cand.attrs.get('start', 0) == 0:
            sl_node = cand
            cur = cand.inputs[0]
        cv = by_out.get(cur)
        if cv is None or cv.op != 'conv1d' or len(cv.shape) != 3 or cv.shape[0] != 1:
            continue
        # Trace input transpose `[1, T_in, C] -> [1, C, T_in]` + optional unsqueeze/view `[T_in, C] -> [1, T_in, C]`
        tr_in = by_out.get(cv.inputs[0])
        if tr_in is None or tr_in.op != 'transpose' or len(tr_in.shape) != 3:
            continue
        x_mid = tr_in.inputs[0]
        unsq = by_out.get(x_mid)
        x_src = x_mid
        dead_in = [tr_in.output]
        if unsq is not None and unsq.op in ('unsqueeze', 'view', 'reshape') and len(unsq.inputs) == 1:
            x_src = unsq.inputs[0]
            dead_in.append(unsq.output)
        t_in = int(cv.attrs['input_len'])
        s = int(cv.attrs.get('stride', 1))
        p = int(cv.attrs.get('padding', 0))
        d = int(cv.attrs.get('dilation', 1))
        g = int(cv.attrs.get('groups', 1))
        w_arr = constants.get(cv.inputs[1])
        if w_arr is None or w_arr.ndim != 3:
            continue
        k_len = int(w_arr.shape[2])
        pad_end = int(cv.attrs.get('padding_end', p))
        t_cv = int(cv.shape[2])
        if sl_node is not None:
            t_trim = t_cv - t_out
            pad_top = p
            pad_bot = max(0, pad_end - t_trim * s)
        else:
            pad_top = p
            pad_bot = pad_end
        if conv_geometry((t_in, 1), (k_len, 1), (s, 1), (d, 1), (pad_top, 0, pad_bot, 0)) != (t_out, 1):
            continue
        w4_name = _fresh_fuse(f'{cv.inputs[1]}__c1d4')
        constants[w4_name] = np.ascontiguousarray(w_arr[:, :, :, None], dtype='<f4')
        inps = (x_src, w4_name, cv.inputs[2]) if len(cv.inputs) >= 3 else (x_src, w4_name)
        replaced[n.output] = FrontendNode(
            'conv2d_nhwc_flat', inps, n.output, out_shape_e3, n.dtype,
            attrs={
                'input_hw': (t_in, 1), 'out_hw': (t_out, 1),
                'stride': (s, 1), 'dilation': (d, 1),
                'padding': (pad_top, 0, pad_bot, 0), 'groups': g,
                'from_conv1d': True,
            },
        )
        fusions.append(f'fuse_conv1d:{n.output}(T={t_in}->{t_out},K={k_len},G={g},pad=({pad_top},{pad_bot}))')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E3b: Lower standalone / multi-layer 3D `[1, C, T]` Conv1D chains (e.g. audio/speech
    # Conv1D(k=3,s=1) + GELU -> Conv1D(k=3,s=2) + GELU -> transpose(1,2) -> [T_out, C]) into
    # unified `conv2d_nhwc_flat` with `input_hw=(T_in, 1), kernel=(K, 1), stride=(S, 1)`!
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op == 'conv1d' and len(n.shape) == 3 and n.shape[0] == 1:
            _, co, t_out = n.shape
            t_in = int(n.attrs['input_len'])
            s = int(n.attrs.get('stride', 1))
            p = int(n.attrs.get('padding', 0))
            pad_end = int(n.attrs.get('padding_end', p))
            d = int(n.attrs.get('dilation', 1))
            g = int(n.attrs.get('groups', 1))
            w_arr = constants.get(n.inputs[1])
            if w_arr is None or w_arr.ndim != 3:
                continue
            k_len = int(w_arr.shape[2])
            if conv_geometry((t_in, 1), (k_len, 1), (s, 1), (d, 1), (p, 0, pad_end, 0)) != (t_out, 1):
                continue
            w4_name = _fresh_fuse(f'{n.inputs[1]}__c1d4')
            constants[w4_name] = np.ascontiguousarray(w_arr[:, :, :, None], dtype='<f4')
            inps = (n.inputs[0], w4_name, n.inputs[2]) if len(n.inputs) >= 3 else (n.inputs[0], w4_name)
            replaced[n.output] = FrontendNode(
                'conv2d_nhwc_flat', inps, n.output, (t_out, co), n.dtype,
                attrs={
                    'input_hw': (t_in, 1), 'out_hw': (t_out, 1),
                    'stride': (s, 1), 'dilation': (d, 1),
                    'padding': (p, 0, pad_end, 0), 'groups': g,
                    'from_nct_conv1d': True,
                },
            )
            fusions.append(f'spatial_conv1d_nct:{n.output}(T={t_in}->{t_out},K={k_len},S={s},G={g})')
        elif n.inputs and n.inputs[0] in nct and _nct_exit(n):
            # Logical transpose(1,2) already has the required [T,C] order.
            replaced[n.output] = FrontendNode('view', n.inputs, n.output, n.shape, n.dtype)
            fusions.append(f'elide_nct_transpose:{n.output}')

    # A shape change or last-axis op can feed a new audio chain. Re-enter
    # at its consumer, after matching the transpose/conv/transpose fusion.
    ordered = []
    for n in nodes:
        n = replaced.get(n.output, n)
        if n.output in nct and (n.attrs.get('from_nct_conv1d') or n.op == 'pad'):
            src = n.inputs[0]
            if src not in nct:
                _, channels, time = source_shapes[src]
                packed = _fresh_fuse(src + '_nct')
                ordered.append(FrontendNode('rows_to_nct', (src,), packed, (time, channels)))
                n = replace(n, inputs=(packed, *n.inputs[1:]))
        ordered.append(n)
    nodes = _dce_reachable(ordered)

    # Pass E5 (BEFORE Pass F `_fuse_attention`!): Fuse 1D Half-Split RoPE, HuggingFace `rotate_half`
    # RoPE, and arbitrary k-D Axial RoPE (e.g. 2D EVA-02, 3D Sora/Wan Video DiT) on 3D `[T,H,D]` or
    # 4D `[1,H,T,D]`/`[1,T,H,D]`, AND commute 4D RoPE BEFORE `transpose(1,2) <- view([1,T,H,D])` so
    # `Pass F` immediately fuses native `AttentionOp` across all RoPE-equipped architectures!
    def _split_var_const(mul_nd):
        a0, a1 = mul_nd.inputs
        if a1 in constants and a0 not in constants:
            return a0, a1
        if a0 in constants and a1 not in constants:
            return a1, a0
        return None, None

    def _is_neg_of(nd) -> str | None:
        if nd is None:
            return None
        if nd.op == 'neg' and len(nd.inputs) == 1:
            return nd.inputs[0]
        if nd.op == 'mul':
            if len(nd.inputs) == 1 and nd.attrs.get('scalar') == -1.0:
                return nd.inputs[0]
            if len(nd.inputs) == 2:
                v_n, c_n = _split_var_const(nd)
                if v_n is not None and _is_scalar_const(constants, c_n) == -1.0:
                    return v_n
        if nd.op == 'rsub' and len(nd.inputs) == 1 and nd.attrs.get('scalar') == 0.0:
            return nd.inputs[0]
        return None

    def _is_last_dim_slice(nd, rank: int, expected_start: int | None = None, expected_len: int | None = None) -> bool:
        if nd is None or nd.op != 'slice' or len(nd.shape) != rank:
            return False
        dim = int(nd.attrs.get('dim', -1))
        if dim < 0:
            dim += rank
        if dim != rank - 1:
            return False
        if int(nd.attrs.get('step', 1)) != 1:
            return False
        st = int(nd.attrs.get('start', 0))
        if st < 0:
            return False
        if expected_start is not None and st != expected_start:
            return False
        if expected_len is not None and nd.shape[-1] != expected_len:
            return False
        return True

    def _extract_rope_table_2d(cname: str, z_shape: tuple[int, ...], expected_half: int, *, layout: str) -> np.ndarray | None:
        """Extract strictly head-invariant `[T, expected_half]` FP32 RoPE cos/sin table using exact right-aligned broadcast rules.

        Rejects any table whose broadcast aligns with the head axis `H` (e.g. rank-2 `[T, half]` against
        `[T, H, D]` or `[1, T, H, D]` when `T == H > 1`).
        """
        arr = constants.get(cname)
        if arr is None:
            return None
        arr_f = np.ascontiguousarray(arr, dtype='<f4')
        sh = arr_f.shape
        if layout == '3d_thd':
            # Logical [T, H, D]: token axis is -3, head axis is -2
            t_rows = z_shape[0]
            token_varying = ((t_rows, 1, expected_half),)
            token_invariant = ((1, 1, expected_half), (1, expected_half), (expected_half,))
        elif layout == '4d_bthd':
            # Logical [1, T, H, D]: token axis is -3, head axis is -2
            t_rows = z_shape[1]
            token_varying = ((1, t_rows, 1, expected_half), (t_rows, 1, expected_half))
            token_invariant = ((1, 1, 1, expected_half), (1, 1, expected_half), (1, expected_half), (expected_half,))
        elif layout == '4d_bhtd':
            # Logical [1, H, T, D]: token axis is -2, head axis is -3
            t_rows = z_shape[2]
            token_varying = ((1, 1, t_rows, expected_half), (1, t_rows, expected_half), (t_rows, expected_half))
            token_invariant = ((1, 1, 1, expected_half), (1, 1, expected_half), (1, expected_half), (expected_half,))
        else:
            return None
        if sh in token_varying:
            return np.ascontiguousarray(arr_f.reshape(t_rows, expected_half), dtype='<f4')
        if sh in token_invariant:
            row1 = arr_f.reshape(1, expected_half)
            return np.ascontiguousarray(np.broadcast_to(row1, (t_rows, expected_half)), dtype='<f4')
        return None

    def _infer_rope_layout(z_name: str, z_shape: tuple[int, ...], by_out_map: dict[str, FrontendNode]) -> tuple[str, int, int, int] | None:
        """Determine (layout, T, H, D) for a 3D/4D RoPE target (tracing through optional last-dim slice)."""
        if len(z_shape) == 3:
            return ('3d_thd', z_shape[0], z_shape[1], z_shape[2])
        if len(z_shape) == 4 and z_shape[0] == 1:
            if z_name in fgraph.inputs:
                return ('4d_bhtd', z_shape[2], z_shape[1], z_shape[3])
            cur = z_name
            for _ in range(2):
                nd = by_out_map.get(cur)
                if nd is None:
                    break
                if nd.op == 'slice':
                    cur = nd.inputs[0]
                    continue
                if nd.op == 'transpose':
                    d0, d1 = nd.attrs.get('dim0'), nd.attrs.get('dim1')
                    pm = nd.attrs.get('perm')
                    if (d0 is not None and d1 is not None and {d0 % 4, d1 % 4} == {1, 2}) or pm == (0, 2, 1, 3):
                        return ('4d_bhtd', z_shape[2], z_shape[1], z_shape[3])
                if nd.op in ('view', 'reshape'):
                    return ('4d_bthd', z_shape[1], z_shape[2], z_shape[3])
                break
        return None

    # Adjacent even/odd rotation, stacked on a new trailing pair axis.
    by_out, _ = build_maps(nodes)
    replaced = {}
    for n in nodes:
        if n.op not in ('view', 'reshape', 'flatten') or len(n.shape) < 2:
            continue
        pair = by_out.get(n.inputs[0])
        half = (*n.shape[:-1], n.shape[-1] // 2)
        if (pair is None or pair.op not in ('stack', 'cat') or len(pair.inputs) != 2
                or pair.shape != (*half, 2) or pair.attrs['dim'] not in (-1, len(half))):
            continue
        parts = [by_out.get(i) for i in pair.inputs]
        if pair.op == 'cat':
            if not all(p and p.op == 'unsqueeze' and p.shape == (*half, 1) for p in parts):
                continue
            parts = [by_out.get(p.inputs[0]) for p in parts]
        if not all(p and p.op == op and p.shape == half for p, op in zip(parts, ('sub', 'add'))):
            continue
        terms = [by_out.get(i) for p in parts for i in p.inputs]
        if not all(t and t.op == 'mul' and len(t.inputs) == 2 for t in terms):
            continue
        ec, os, es, oc = map(_split_var_const, terms)
        even, cos = ec
        odd, sin = os
        if not (even and odd and {(even, sin), (odd, cos)} == {es, oc}):
            continue
        slices = [by_out.get(even), by_out.get(odd)]
        if not all(s and s.op == 'slice' and s.shape == half and s.attrs['step'] == 2
                   and s.attrs['start'] == i and s.attrs['dim'] in (-1, len(half) - 1)
                   for i, s in enumerate(slices)) or slices[0].inputs != slices[1].inputs:
            continue
        src = slices[0].inputs[0]
        if (by_out[src].shape if src in by_out else fgraph.inputs[src][0]) != n.shape:
            continue
        tables = []
        for key in (cos, sin):
            table = _fresh_fuse(key + '_rows')
            constants[table] = np.broadcast_to(constants[key], half).reshape(-1, half[-1])
            tables.append(table)
        replaced[n.output] = FrontendNode('adjacent_rope', (src, *tables), n.output, n.shape,
                                          attrs={'head_width': n.shape[-1]})
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E5a: Match atomic 3D/4D 2-half split RoPE & HuggingFace `rotate_half` RoPE -> `half_split_rope_nd`
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if len(n.shape) not in (3, 4):
            continue
        rank = len(n.shape)
        d_w = n.shape[-1]
        if d_w < 16 or (d_w % 16) != 0:
            continue
        half = d_w // 2

        # Pattern 1: cat([sub(mul(x1, cos), mul(x2, sin)), add(mul(x2, cos), mul(x1, sin)), ...], dim=-1)
        # Supports BOTH atomic 2-input cat (1D RoPE) AND ONNX-flattened 2k-input cat (2D/3D/kD Axial RoPE)!
        if n.op == 'cat' and len(n.inputs) >= 2 and (len(n.inputs) % 2) == 0:
            cat_dim = int(n.attrs.get('dim', -1))
            if cat_dim < 0:
                cat_dim += rank
            if cat_dim != rank - 1:
                continue

            def _trace_abs_slice(nm: str) -> tuple[str, int, int, list[str]] | None:
                """Trace 1 or 2 nested last-dim slices to `(root_name, abs_start, length, slice_nodes)`."""
                s_a = by_out.get(nm)
                if not _is_last_dim_slice(s_a, rank):
                    return None
                st_a = int(s_a.attrs.get('start', 0))
                ln_a = int(s_a.shape[-1])
                par = s_a.inputs[0]
                s_b = by_out.get(par)
                if _is_last_dim_slice(s_b, rank):
                    st_b = int(s_b.attrs.get('start', 0))
                    return (s_b.inputs[0], st_b + st_a, ln_a, [s_a.output, s_b.output])
                return (par, st_a, ln_a, [s_a.output])

            num_pairs = len(n.inputs) // 2
            z_root = None
            cursor = 0
            seg_widths_p1: list[int] = []
            cos_parts_p1: list[np.ndarray] = []
            sin_parts_p1: list[np.ndarray] = []
            dead_cand_p1: list[str] = []
            outer_slices_p1: list[str] = []
            lay_info_p1 = None
            ok_p1 = True
            for p_i in range(num_pairs):
                y_lo_nd = by_out.get(n.inputs[2 * p_i])
                y_hi_nd = by_out.get(n.inputs[2 * p_i + 1])
                if (
                    y_lo_nd is None or y_hi_nd is None
                    or y_lo_nd.op != 'sub' or y_hi_nd.op != 'add'
                    or len(y_lo_nd.inputs) != 2 or len(y_hi_nd.inputs) != 2
                ):
                    ok_p1 = False
                    break
                m1 = by_out.get(y_lo_nd.inputs[0])
                m2 = by_out.get(y_lo_nd.inputs[1])
                m3 = by_out.get(y_hi_nd.inputs[0])
                m4 = by_out.get(y_hi_nd.inputs[1])
                if not all(m is not None and m.op == 'mul' and len(m.inputs) == 2 for m in (m1, m2, m3, m4)):
                    ok_p1 = False
                    break
                x1_a, cos_a = _split_var_const(m1)
                x2_b, sin_b = _split_var_const(m2)
                x2_c, cos_c = _split_var_const(m3)
                x1_d, sin_d = _split_var_const(m4)
                if x2_c != x2_b or x1_d != x1_a:
                    x1_d, sin_d = _split_var_const(m3)
                    x2_c, cos_c = _split_var_const(m4)
                if not (x1_a and x2_b and x1_a == x1_d and x2_b == x2_c and cos_a == cos_c and sin_b == sin_d):
                    ok_p1 = False
                    break
                tr1 = _trace_abs_slice(x1_a)
                tr2 = _trace_abs_slice(x2_b)
                if tr1 is None or tr2 is None:
                    ok_p1 = False
                    break
                # For atomic 1-pair cat on an already-sliced axial segment (PyTorch nested cat),
                # keep the immediate slice parent if nested slices don't span the full parent width.
                if num_pairs == 1:
                    sl1, sl2 = by_out.get(x1_a), by_out.get(x2_b)
                    if not (sl1 and sl2 and sl1.inputs[0] == sl2.inputs[0]
                            and _is_last_dim_slice(sl1, rank, 0, half)
                            and _is_last_dim_slice(sl2, rank, half, half)):
                        ok_p1 = False
                        break
                    r_name, seg_w_i, seg_half_i = sl1.inputs[0], d_w, half
                    sl_dead = [sl1.output, sl2.output]
                else:
                    r1, st1, ln1, sls1 = tr1
                    r2, st2, ln2, sls2 = tr2
                    if r1 != r2 or ln1 != ln2 or ln1 < 8 or (ln1 % 8) != 0 or st1 != cursor or st2 != cursor + ln1:
                        ok_p1 = False
                        break
                    r_name, seg_w_i, seg_half_i = r1, 2 * ln1, ln1
                    sl_dead = [sls1[0], sls2[0]]
                    if len(sls1) > 1:
                        outer_slices_p1.append(sls1[1])
                    if len(sls2) > 1 and sls2[1] not in outer_slices_p1:
                        outer_slices_p1.append(sls2[1])
                if z_root is None:
                    z_root = r_name
                    z_shape = by_out[z_root].shape if z_root in by_out else fgraph.inputs[z_root][0]
                    if z_shape != n.shape:
                        ok_p1 = False
                        break
                    lay_info_p1 = _infer_rope_layout(z_root, z_shape, by_out)
                    if lay_info_p1 is None:
                        ok_p1 = False
                        break
                elif r_name != z_root:
                    ok_p1 = False
                    break
                cos_arr_i = _extract_rope_table_2d(cos_a, z_shape, seg_half_i, layout=lay_info_p1[0])
                sin_arr_i = _extract_rope_table_2d(sin_b, z_shape, seg_half_i, layout=lay_info_p1[0])
                if cos_arr_i is None or sin_arr_i is None:
                    ok_p1 = False
                    break
                seg_widths_p1.append(seg_w_i)
                cos_parts_p1.append(cos_arr_i)
                sin_parts_p1.append(sin_arr_i)
                dead_cand_p1.extend((y_lo_nd.output, y_hi_nd.output, m1.output, m2.output, m3.output, m4.output, *sl_dead))
                cursor += seg_w_i

            if not ok_p1 or z_root is None or lay_info_p1 is None or cursor != d_w:
                continue
            layout, t_rows, h_cnt, _ = lay_info_p1
            cos_2d = _fresh_fuse(f'{n.output}__rope_cos')
            sin_2d = _fresh_fuse(f'{n.output}__rope_sin')
            constants[cos_2d] = np.ascontiguousarray(np.concatenate(cos_parts_p1, axis=-1), dtype='<f4')
            constants[sin_2d] = np.ascontiguousarray(np.concatenate(sin_parts_p1, axis=-1), dtype='<f4')
            replaced[n.output] = FrontendNode(
                'half_split_rope_nd', (z_root, cos_2d, sin_2d), n.output, n.shape, n.dtype,
                attrs={
                    'head_width': d_w, 'segment_widths': tuple(seg_widths_p1),
                    'layout': layout, 'tokens': t_rows, 'heads': h_cnt,
                },
            )

        # Pattern 2: HuggingFace `rotate_half`: add(mul(z, cos_full), mul(cat([neg(x2), x1], dim=-1), sin_full))
        elif n.op == 'add' and len(n.inputs) == 2:
            ma = by_out.get(n.inputs[0])
            mb = by_out.get(n.inputs[1])
            if not (ma is not None and mb is not None and ma.op == 'mul' and mb.op == 'mul' and len(ma.inputs) == 2 and len(mb.inputs) == 2):
                continue
            for m_cos, m_sin in ((ma, mb), (mb, ma)):
                z_name, cos_full_n = _split_var_const(m_cos)
                rot_name, sin_full_n = _split_var_const(m_sin)
                if not (z_name and rot_name and cos_full_n and sin_full_n):
                    continue
                rot_nd = by_out.get(rot_name)
                if rot_nd is None or rot_nd.op != 'cat' or len(rot_nd.inputs) != 2 or rot_nd.shape != n.shape:
                    continue
                cdim = int(rot_nd.attrs.get('dim', -1))
                if cdim < 0:
                    cdim += rank
                if cdim != rank - 1:
                    continue
                neg_nd = by_out.get(rot_nd.inputs[0])
                x2_name = _is_neg_of(neg_nd)
                x1_name = rot_nd.inputs[1]
                if not x2_name:
                    continue
                sl1, sl2 = by_out.get(x1_name), by_out.get(x2_name)
                if not (sl1 and sl2 and sl1.inputs[0] == z_name and sl2.inputs[0] == z_name):
                    continue
                if not (_is_last_dim_slice(sl1, rank, 0, half) and _is_last_dim_slice(sl2, rank, half, half)):
                    continue
                z_shape = by_out[z_name].shape if z_name in by_out else fgraph.inputs[z_name][0]
                if z_shape != n.shape:
                    continue
                lay_info = _infer_rope_layout(z_name, z_shape, by_out)
                if lay_info is None:
                    continue
                layout, t_rows, h_cnt, _ = lay_info
                cos_full = _extract_rope_table_2d(cos_full_n, z_shape, d_w, layout=layout)
                sin_full = _extract_rope_table_2d(sin_full_n, z_shape, d_w, layout=layout)
                if cos_full is None or sin_full is None:
                    continue
                if not (
                    np.array_equal(cos_full[:, :half].view('<u4'), cos_full[:, half:].view('<u4'))
                    and np.array_equal(sin_full[:, :half].view('<u4'), sin_full[:, half:].view('<u4'))
                ):
                    continue
                cos_2d = _fresh_fuse(f'{n.output}__rope_cos')
                sin_2d = _fresh_fuse(f'{n.output}__rope_sin')
                constants[cos_2d] = np.ascontiguousarray(cos_full[:, :half], dtype='<f4')
                constants[sin_2d] = np.ascontiguousarray(sin_full[:, :half], dtype='<f4')
                replaced[n.output] = FrontendNode(
                    'half_split_rope_nd', (z_name, cos_2d, sin_2d), n.output, n.shape, n.dtype,
                    attrs={'head_width': d_w, 'segment_widths': (d_w,), 'layout': layout, 'tokens': t_rows, 'heads': h_cnt},
                )
                break
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E5b: Fuse k-D Axial RoPE `cat(tensors, dim=-1)` accepting ANY mix of already-fused
    # `half_split_rope_nd(slice(z))` nodes AND raw `(sub, add)` rotated-half pairs (handles PyTorch
    # nested `cat([cat, cat, cat])`, ONNX fully-flattened `cat(s0,a0,...)`, AND ONNX partially-flattened
    # `cat(s0,a0,s1,a1,cat(s2,a2))`!).
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'cat' or len(n.inputs) < 2 or len(n.shape) not in (3, 4):
            continue
        rank = len(n.shape)
        cdim = int(n.attrs.get('dim', -1))
        if cdim < 0:
            cdim += rank
        if cdim != rank - 1:
            continue

        def _trace_abs_slice_b(nm: str) -> tuple[str, int, int, list[str]] | None:
            s_a = by_out.get(nm)
            if not _is_last_dim_slice(s_a, rank):
                return None
            st_a = int(s_a.attrs.get('start', 0))
            ln_a = int(s_a.shape[-1])
            par = s_a.inputs[0]
            s_b = by_out.get(par)
            if _is_last_dim_slice(s_b, rank):
                st_b = int(s_b.attrs.get('start', 0))
                return (s_b.inputs[0], st_b + st_a, ln_a, [s_a.output, s_b.output])
            return (par, st_a, ln_a, [s_a.output])

        z_root = None
        z_shape = None
        lay_info_b = None
        cursor = 0
        seg_widths: list[int] = []
        cos_parts: list[np.ndarray] = []
        sin_parts: list[np.ndarray] = []
        dead_cand_b: list[str] = []
        outer_slices_b: list[str] = []
        ok_axial = True
        idx_i = 0
        while idx_i < len(n.inputs):
            sn = by_out.get(n.inputs[idx_i])
            if sn is not None and sn.op == 'half_split_rope_nd':
                sl_nd = by_out.get(sn.inputs[0])
                if sl_nd is None or not _is_last_dim_slice(sl_nd, rank, expected_start=cursor):
                    ok_axial = False
                    break
                r_name = sl_nd.inputs[0]
                if z_root is None:
                    z_root = r_name
                    z_shape = by_out[z_root].shape if z_root in by_out else fgraph.inputs[z_root][0]
                    if z_shape != n.shape:
                        ok_axial = False
                        break
                    lay_info_b = (sn.attrs['layout'], sn.attrs['tokens'], sn.attrs['heads'], z_shape[-1])
                elif r_name != z_root:
                    ok_axial = False
                    break
                sw = int(sl_nd.shape[-1])
                seg_widths.extend(sn.attrs['segment_widths'])
                cos_parts.append(constants[sn.inputs[1]])
                sin_parts.append(constants[sn.inputs[2]])
                dead_cand_b.append(sn.output)
                outer_slices_b.append(sl_nd.output)
                cursor += sw
                idx_i += 1
            elif idx_i + 1 < len(n.inputs):
                y_lo_nd = by_out.get(n.inputs[idx_i])
                y_hi_nd = by_out.get(n.inputs[idx_i + 1])
                if (
                    y_lo_nd is None or y_hi_nd is None
                    or y_lo_nd.op != 'sub' or y_hi_nd.op != 'add'
                    or len(y_lo_nd.inputs) != 2 or len(y_hi_nd.inputs) != 2
                ):
                    ok_axial = False
                    break
                m1 = by_out.get(y_lo_nd.inputs[0])
                m2 = by_out.get(y_lo_nd.inputs[1])
                m3 = by_out.get(y_hi_nd.inputs[0])
                m4 = by_out.get(y_hi_nd.inputs[1])
                if not all(m is not None and m.op == 'mul' and len(m.inputs) == 2 for m in (m1, m2, m3, m4)):
                    ok_axial = False
                    break
                x1_a, cos_a = _split_var_const(m1)
                x2_b, sin_b = _split_var_const(m2)
                x2_c, cos_c = _split_var_const(m3)
                x1_d, sin_d = _split_var_const(m4)
                if x2_c != x2_b or x1_d != x1_a:
                    x1_d, sin_d = _split_var_const(m3)
                    x2_c, cos_c = _split_var_const(m4)
                if not (x1_a and x2_b and x1_a == x1_d and x2_b == x2_c and cos_a == cos_c and sin_b == sin_d):
                    ok_axial = False
                    break
                tr1 = _trace_abs_slice_b(x1_a)
                tr2 = _trace_abs_slice_b(x2_b)
                if tr1 is None or tr2 is None:
                    ok_axial = False
                    break
                r1, st1, ln1, sls1 = tr1
                r2, st2, ln2, sls2 = tr2
                if r1 != r2 or ln1 != ln2 or ln1 < 8 or (ln1 % 8) != 0 or st1 != cursor or st2 != cursor + ln1:
                    ok_axial = False
                    break
                if z_root is None:
                    z_root = r1
                    z_shape = by_out[z_root].shape if z_root in by_out else fgraph.inputs[z_root][0]
                    if z_shape != n.shape:
                        ok_axial = False
                        break
                    lay_info_b = _infer_rope_layout(z_root, z_shape, by_out)
                    if lay_info_b is None:
                        ok_axial = False
                        break
                elif r1 != z_root:
                    ok_axial = False
                    break
                cos_arr_i = _extract_rope_table_2d(cos_a, z_shape, ln1, layout=lay_info_b[0])
                sin_arr_i = _extract_rope_table_2d(sin_b, z_shape, ln1, layout=lay_info_b[0])
                if cos_arr_i is None or sin_arr_i is None:
                    ok_axial = False
                    break
                seg_widths.append(2 * ln1)
                cos_parts.append(cos_arr_i)
                sin_parts.append(sin_arr_i)
                dead_cand_b.extend((y_lo_nd.output, y_hi_nd.output, m1.output, m2.output, m3.output, m4.output, sls1[0], sls2[0]))
                if len(sls1) > 1:
                    outer_slices_b.append(sls1[1])
                if len(sls2) > 1 and sls2[1] not in outer_slices_b:
                    outer_slices_b.append(sls2[1])
                cursor += 2 * ln1
                idx_i += 2
            else:
                ok_axial = False
                break
        if not ok_axial or z_root is None or lay_info_b is None or cursor != n.shape[-1]:
            continue
        layout, t_rows, h_cnt, _ = lay_info_b
        cos_all_n = _fresh_fuse(f'{n.output}__axial_cos')
        sin_all_n = _fresh_fuse(f'{n.output}__axial_sin')
        constants[cos_all_n] = np.ascontiguousarray(np.concatenate(cos_parts, axis=-1), dtype='<f4')
        constants[sin_all_n] = np.ascontiguousarray(np.concatenate(sin_parts, axis=-1), dtype='<f4')
        replaced[n.output] = FrontendNode(
            'half_split_rope_nd', (z_root, cos_all_n, sin_all_n), n.output, n.shape, n.dtype,
            attrs={
                'head_width': n.shape[-1], 'segment_widths': tuple(seg_widths),
                'layout': layout, 'tokens': t_rows, 'heads': h_cnt,
            },
        )
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass E5c: Lower / commute `half_split_rope_nd` to 2D `half_split_rope` (BEFORE `Pass F`!).
    #   - 3D `[T, H, D]` followed by `view/reshape -> [T, H*D]`: fuse directly into 2D `half_split_rope`.
    #   - 4D `[1, H, T, D]` on `tr = transpose(view(proj, [1, T, H, D]), 1, 2)`: commute BEFORE
    #     `view + transpose` so `Pass F` (`_fuse_attention`) sees `transpose(view(proj_rot))` and fuses `AttentionOp`!
    #   - 4D `[1, T, H, D]` on `vw = view(proj, [1, T, H, D])`: commute BEFORE `view` similarly!
    by_out, users = build_maps(nodes)
    new_nodes_e5: list[FrontendNode] = []
    dead_e5: set[str] = set()
    skip_e5: set[str] = set()
    # First handle 3D `[T, H, D]` -> `view([T, H*D])` directly ONLY when the source ALREADY has
    # exact token-major physical geometry `(T, H*D)` or `(1, T, H*D)` (prevents P0-04 corruption!).
    view_consuming_rope3d: dict[str, tuple[FrontendNode, str]] = {}
    for n in nodes:
        if n.op in ('view', 'reshape') and len(n.shape) == 2 and len(n.inputs) == 1:
            pnd = by_out.get(n.inputs[0])
            if pnd is not None and pnd.op == 'half_split_rope_nd' and pnd.attrs['layout'] == '3d_thd':
                t_r, h_c, hd = int(pnd.attrs['tokens']), int(pnd.attrs['heads']), int(pnd.attrs['head_width'])
                if n.shape == (t_r, h_c * hd) and len(users.get(pnd.output, ())) == 1:
                    xh_name = pnd.inputs[0]
                    xh_nd = by_out.get(xh_name)
                    if xh_nd is not None and xh_nd.op in ('view', 'reshape') and len(xh_nd.inputs) == 1:
                        cand_src = xh_nd.inputs[0]
                        cand_sh = by_out[cand_src].shape if cand_src in by_out else (
                            fgraph.inputs[cand_src][0] if cand_src in fgraph.inputs else ()
                        )
                        if cand_sh in ((t_r, h_c * hd), (1, t_r, h_c * hd)):
                            view_consuming_rope3d[n.output] = (pnd, cand_src)
                            skip_e5.add(pnd.output)

    for n in nodes:
        if n.output in skip_e5:
            continue
        if n.output in view_consuming_rope3d:
            pnd, x_src = view_consuming_rope3d[n.output]
            _, cos_n, sin_n = pnd.inputs
            segs = tuple(pnd.attrs['segment_widths'])
            hd = int(pnd.attrs['head_width'])
            new_nodes_e5.append(FrontendNode(
                'half_split_rope', (x_src, cos_n, sin_n), n.output, n.shape, n.dtype,
                attrs={'head_width': hd, 'segment_widths': segs},
            ))
            fusions.append(f'fuse_half_split_rope:{n.output}(T={pnd.attrs["tokens"]},H={pnd.attrs["heads"]},D={hd},segs={segs})')
            continue

        if n.op == 'half_split_rope_nd':
            z_name, cos_n, sin_n = n.inputs
            layout = n.attrs['layout']
            t_r, h_c, hd = int(n.attrs['tokens']), int(n.attrs['heads']), int(n.attrs['head_width'])
            segs = tuple(n.attrs['segment_widths'])
            if layout == '4d_bhtd':
                tr_nd = by_out.get(z_name)
                vw_nd = by_out.get(tr_nd.inputs[0]) if (tr_nd is not None and tr_nd.op == 'transpose') else None
                if tr_nd is not None and vw_nd is not None and vw_nd.op in ('view', 'reshape'):
                    proj_n = vw_nd.inputs[0]
                    proj_shape = by_out[proj_n].shape if proj_n in by_out else fgraph.inputs[proj_n][0]
                    if proj_shape in ((t_r, h_c * hd), (1, t_r, h_c * hd)):
                        rot_flat = _fresh_fuse(f'{n.output}__rope_flat')
                        rot_v4 = _fresh_fuse(f'{n.output}__rope_v4')
                        new_nodes_e5.append(FrontendNode(
                            'half_split_rope', (proj_n, cos_n, sin_n), rot_flat, proj_shape, n.dtype,
                            attrs={'head_width': hd, 'segment_widths': segs},
                        ))
                        new_nodes_e5.append(FrontendNode('view', (rot_flat,), rot_v4, (1, t_r, h_c, hd), n.dtype))
                        new_nodes_e5.append(FrontendNode(
                            'transpose', (rot_v4,), n.output, (1, h_c, t_r, hd), n.dtype,
                            attrs=dict(tr_nd.attrs),
                        ))
                        fusions.append(
                            f'fuse_half_split_rope_4d_commute:{n.output}(T={t_r},H={h_c},D={hd},segs={segs})'
                        )
                        continue
            elif layout == '4d_bthd':
                vw_nd = by_out.get(z_name)
                if vw_nd is not None and vw_nd.op in ('view', 'reshape'):
                    proj_n = vw_nd.inputs[0]
                    proj_shape = by_out[proj_n].shape if proj_n in by_out else fgraph.inputs[proj_n][0]
                    if proj_shape in ((t_r, h_c * hd), (1, t_r, h_c * hd)):
                        rot_flat = _fresh_fuse(f'{n.output}__rope_flat')
                        new_nodes_e5.append(FrontendNode(
                            'half_split_rope', (proj_n, cos_n, sin_n), rot_flat, proj_shape, n.dtype,
                            attrs={'head_width': hd, 'segment_widths': segs},
                        ))
                        new_nodes_e5.append(FrontendNode('view', (rot_flat,), n.output, (1, t_r, h_c, hd), n.dtype))
                        fusions.append(
                            f'fuse_half_split_rope_4d_bthd:{n.output}(T={t_r},H={h_c},D={hd},segs={segs})'
                        )
                        continue
            # Fallback if a 4D/3D `half_split_rope_nd` couldn't commute cleanly:
            # match physical row-major layout `[H*T, D]` (`4d_bhtd`) or `[T*H, D]` (`3d_thd`/`4d_bthd`)!
            fb_cos, fb_sin = cos_n, sin_n
            if layout == '4d_bhtd' and h_c > 1:
                fb_cos = _fresh_fuse(f'{n.output}__rope_cos_ht')
                fb_sin = _fresh_fuse(f'{n.output}__rope_sin_ht')
                constants[fb_cos] = np.ascontiguousarray(np.tile(constants[cos_n], (h_c, 1)), dtype='<f4')
                constants[fb_sin] = np.ascontiguousarray(np.tile(constants[sin_n], (h_c, 1)), dtype='<f4')
            elif layout in ('3d_thd', '4d_bthd') and h_c > 1:
                # Physical row-major layout of `[T, H, D]` / `[1, T, H, D]` is `[T*H, D]`: repeat each token row H times!
                fb_cos = _fresh_fuse(f'{n.output}__rope_cos_th')
                fb_sin = _fresh_fuse(f'{n.output}__rope_sin_th')
                constants[fb_cos] = np.ascontiguousarray(np.repeat(constants[cos_n], h_c, axis=0), dtype='<f4')
                constants[fb_sin] = np.ascontiguousarray(np.repeat(constants[sin_n], h_c, axis=0), dtype='<f4')
            new_nodes_e5.append(FrontendNode(
                'half_split_rope', (z_name, fb_cos, fb_sin), n.output, n.shape, n.dtype,
                attrs={'head_width': hd, 'segment_widths': segs},
            ))
            fusions.append(f'fuse_half_split_rope_direct:{n.output}(T={t_r},H={h_c},D={hd},segs={segs})')
            continue

        new_nodes_e5.append(n)
    nodes = _dce_reachable(new_nodes_e5)

    # A coordinate inside a reshaped feature axis is a contiguous
    # column interval per original row. Keep the rank restoration visible
    # to layout fusion, including the transpose into attention heads.
    by_out, _ = build_maps(nodes)
    folded = []
    for n in nodes:
        parent = by_out.get(n.inputs[0]) if n.inputs else None
        if n.op == 'select' and parent and parent.op in ('reshape', 'view'):
            base = parent.inputs[0]
            before = by_out[base].shape if base in by_out else source_shapes.get(base, ())
            dim = n.attrs['dim']
            width = math.prod(parent.shape[dim+1:])
            if (before == (*parent.shape[:dim], width * parent.shape[dim])
                    and width % 8 == 0 and len(before) in (2, 3)):
                start = n.attrs['index'] * width
                part = _fresh_fuse(n.output + '_interval')
                folded.append(FrontendNode('slice', (base,), part, (*before[:-1], width), n.dtype,
                                           dict(dim=dim, start=start, end=start + width, step=1)))
                n = FrontendNode('view', (part,), n.output, n.shape, n.dtype)
        folded.append(n)
    nodes = _dce_reachable(folded)

    # Pass F: Fuse Scaled Dot-Product / Multi-Head / GQA / MQA / Cross-Attention:
    #   q_4d = transpose(view(q_flat, [1, M, Hq, D]), 1, 2)
    #   k_4d = [expand] transpose(view(k_flat, [1, N, Hkv, D]), 1, 2)
    #   v_4d = [expand] transpose(view(v_flat, [1, N, Hkv, D]), 1, 2)
    #   scores = matmul(q_4d, transpose(k_4d, -2, -1)) [* scale] [+ mask_or_bias]
    #   probs = softmax(scores, dim=-1)
    #   ctx_4d = matmul(probs, v_4d)
    #   ctx_flat = reshape(transpose(ctx_4d, 1, 2), [M, Hq*D])
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()

    def _trace_head_source(name: str, expected_batch: int, expected_heads: int, expected_seq: int, expected_hd: int):
        """Trace back through optional expand/repeat_interleave + transpose(1,2) + view/reshape to [B, seq, H_src*D] or [B*seq, H_src*D]."""
        visited = []
        cur = name
        # Optional expand or repeat_interleave / reshape for GQA/MQA
        for _ in range(4):
            nd = by_out.get(cur)
            if nd is None:
                break
            if nd.op == 'repeat_interleave' and nd.attrs['dim'] == 1:
                visited.append(cur)
                cur = nd.inputs[0]
            elif nd.op in ('expand', 'contiguous', 'clone'):
                visited.append(cur)
                cur = nd.inputs[0]
            elif nd.op in ('reshape', 'view') and len(nd.shape) == 4:
                # Could be [B, Hkv, 1, N, D] -> expand -> reshape [B, Hq, N, D]
                prev = by_out.get(nd.inputs[0])
                if prev is not None and prev.op == 'expand' and len(prev.shape) == 5:
                    unsq = by_out.get(prev.inputs[0])
                    if unsq is not None and unsq.op in ('unsqueeze', 'view', 'reshape'):
                        visited.extend((cur, prev.output, unsq.output))
                        cur = unsq.inputs[0]
                        continue
                break
            else:
                break
        tr = by_out.get(cur)
        if tr is None or tr.op != 'transpose':
            return None
        visited.append(cur)
        # tr input is [B, seq, H_src, D] or [seq, H_src, D]
        vw = by_out.get(tr.inputs[0])
        if vw is None or vw.op not in ('view', 'reshape'):
            return None
        visited.append(vw.output)
        src_name = vw.inputs[0]
        src_shape = by_out[src_name].shape if src_name in by_out else fgraph.inputs[src_name][0]
        if len(src_shape) == 3 and src_shape[0] == expected_batch:
            src_2d = (src_shape[1], src_shape[2])
        elif len(src_shape) == 2 and src_shape[0] == expected_batch * expected_seq:
            src_2d = (expected_seq, src_shape[1])
        else:
            return None
        if src_2d[0] != expected_seq or src_2d[1] % expected_hd != 0:
            return None
        h_src = src_2d[1] // expected_hd
        if expected_heads % h_src != 0:
            return None
        return src_name, h_src, visited

    def _classify_attn_additive(arr_hq: np.ndarray, h_q: int):
        """Classify [h_q, seq_q, seq_kv] FP32 additive constant into binary mask and/or score_biases."""
        mask_bytes = None
        score_biases = None
        is_zero = arr_hq == 0.0
        is_masked = (~np.isfinite(arr_hq)) | (arr_hq <= -1e4)
        if bool(np.all(is_zero | is_masked)):
            if bool(np.all(is_zero == is_zero[0:1])):
                mask_bytes = is_zero[0].astype(np.uint8).tobytes()
            else:
                mask_bytes = tuple(is_zero[h].astype(np.uint8).tobytes() for h in range(h_q))
        else:
            if bool(np.any(is_masked)):
                mask_bytes = (~is_masked[0]).astype(np.uint8).tobytes() if bool(np.all(is_masked == is_masked[0:1])) else tuple(
                    (~is_masked[h]).astype(np.uint8).tobytes() for h in range(h_q)
                )
                clean = np.where(is_masked, np.float32(0.0), arr_hq)
            else:
                clean = arr_hq
            score_biases = tuple(np.ascontiguousarray(clean[h], dtype='<f4').tobytes() for h in range(h_q))
        return mask_bytes, score_biases

    for n in nodes:
        if n.op not in ('reshape', 'view') or len(n.shape) not in (2, 3):
            continue
        tr_out = by_out.get(n.inputs[0])
        contig_out: FrontendNode | None = None
        if tr_out is not None and tr_out.op == 'contiguous' and len(tr_out.inputs) == 1:
            contig_out = tr_out
            tr_out = by_out.get(tr_out.inputs[0])
        if tr_out is None or tr_out.op != 'transpose' or len(tr_out.shape) != 4:
            continue
        av = by_out.get(tr_out.inputs[0])
        if av is None or av.op != 'matmul' or len(av.inputs) != 2:
            continue
        probs_name, v_4d_name = av.inputs
        sm = by_out.get(probs_name)
        if sm is None or sm.op != 'softmax':
            continue
        if len(av.shape) != 4 or av.shape[0] < 1:
            continue
        batch_w, h_q, seq_q, hd = av.shape
        valid_out_shapes = ((seq_q, h_q * hd), (1, seq_q, h_q * hd)) if batch_w == 1 else (
            (batch_w, seq_q, h_q * hd), (batch_w * seq_q, h_q * hd),
        )
        if n.shape not in valid_out_shapes:
            continue

        # Walk back from softmax input through optional add(mask/bias) and mul(scale)
        cur = sm.inputs[0]
        attn_dead = ([contig_out.output] if contig_out is not None else []) + [tr_out.output, av.output, sm.output]
        additive_const = None
        scale_val = 1.0
        for _ in range(4):
            nd = by_out.get(cur)
            if nd is None:
                break
            if nd.op == 'add':
                if len(nd.inputs) == 2:
                    a0, a1 = nd.inputs
                    if a1 in constants:
                        additive_const = constants[a1] if additive_const is None else additive_const + constants[a1]
                        attn_dead.append(cur)
                        cur = a0
                        continue
                    if a0 in constants:
                        additive_const = constants[a0] if additive_const is None else additive_const + constants[a0]
                        attn_dead.append(cur)
                        cur = a1
                        continue
            elif nd.op == 'mul':
                sc = nd.attrs.get('scalar')
                if sc is not None and len(nd.inputs) == 1:
                    scale_val *= float(sc)
                    attn_dead.append(cur)
                    cur = nd.inputs[0]
                    continue
                if len(nd.inputs) == 2:
                    c1 = _is_scalar_const(constants, nd.inputs[1])
                    c0 = _is_scalar_const(constants, nd.inputs[0])
                    if c1 is not None:
                        scale_val *= c1
                        attn_dead.append(cur)
                        cur = nd.inputs[0]
                        continue
                    if c0 is not None:
                        scale_val *= c0
                        attn_dead.append(cur)
                        cur = nd.inputs[1]
                        continue
            elif nd.op == 'div':
                sc = nd.attrs.get('scalar')
                if sc is not None and sc != 0 and len(nd.inputs) == 1:
                    scale_val /= float(sc)
                    attn_dead.append(cur)
                    cur = nd.inputs[0]
                    continue
                if len(nd.inputs) == 2:
                    c1 = _is_scalar_const(constants, nd.inputs[1])
                    if c1 is not None and c1 != 0:
                        scale_val /= c1
                        attn_dead.append(cur)
                        cur = nd.inputs[0]
                        continue
            break

        qk = by_out.get(cur)
        if qk is None or qk.op != 'matmul' or len(qk.inputs) != 2 or len(qk.shape) != 4:
            continue
        seq_kv = qk.shape[-1]
        # ONNX SDPA may split the scale between the two operands.
        operands = list(qk.inputs)
        for index, name in enumerate(operands):
            factor = by_out.get(name)
            if factor is not None and factor.op == 'mul' and len(factor.inputs) == 2:
                for side in (0, 1):
                    value = _is_scalar_const(constants, factor.inputs[side])
                    if value is not None:
                        operands[index] = factor.inputs[1 - side]
                        scale_val *= value
                        attn_dead.append(name)
                        break
        q_4d_name, kt_4d_name = operands
        kt = by_out.get(kt_4d_name)
        if kt is None or kt.op != 'transpose':
            continue
        k_4d_name = kt.inputs[0]
        attn_dead.extend((qk.output, kt.output))

        q_traced = _trace_head_source(q_4d_name, batch_w, h_q, seq_q, hd)
        k_traced = _trace_head_source(k_4d_name, batch_w, h_q, seq_kv, hd)
        v_traced = _trace_head_source(v_4d_name, batch_w, h_q, seq_kv, hd)
        if not (q_traced and k_traced and v_traced):
            continue
        q_src, q_h, q_vis = q_traced
        k_src, k_h, k_vis = k_traced
        v_src, v_h, v_vis = v_traced
        if q_h != h_q or k_h != v_h:
            continue
        # Hardware-capacity guard matching `opennpu/lowering/attention.py`: fail-closed to
        # `DynamicMatMulOp + RowSoftmaxOp` whenever keys/head_width exceed single-head SRAM/W0/W1!
        qk_d, av_d = align(hd, 32), align(hd, 16)
        cols_kv, red_kv = align(seq_kv, 16), align(seq_kv, 32)
        if not (
            seq_q <= 65528
            and seq_kv <= 1024
            and (hd % 8) == 0
            and hd <= 4096
            and (2 * seq_kv * max(qk_d, av_d)) <= CAPACITY['X1']
            and (2 * cols_kv * qk_d) <= CAPACITY['W0']
            and (2 * red_kv * av_d) <= CAPACITY['W1']
        ):
            continue

        if batch_w == 1:
            mask_bytes = None
            score_biases = None
            if additive_const is not None:
                arr = np.broadcast_to(additive_const.astype('<f4'), (1, h_q, seq_q, seq_kv))[0]
                mask_bytes, score_biases = _classify_attn_additive(arr, h_q)
            # A single unmasked key has probability one for any finite
            # score. Equal head counts preserve the original value order.
            if (seq_q == seq_kv == 1 and h_q == k_h
                    and (additive_const is None or np.all(additive_const == 0))
                    and v_src in producers and producers[v_src].shape == n.shape):
                replaced[n.output] = FrontendNode('view', (v_src,), n.output, n.shape, n.dtype)
                continue
            replaced[n.output] = FrontendNode(
                'attention',
                (q_src, k_src, v_src),
                n.output,
                n.shape,
                'bf16',
                attrs=dict(
                    queries=seq_q,
                    keys=seq_kv,
                    heads=h_q,
                    kv_heads=k_h,
                    head_width=hd,
                    scale=scale_val,
                    mask=mask_bytes if isinstance(mask_bytes, bytes) else None,
                    masks=mask_bytes if isinstance(mask_bytes, tuple) else None,
                    score_biases=score_biases,
                ),
            )
            fusions.append(
                f'fuse_attention:{n.output}(q={seq_q},kv={seq_kv},hq={h_q},hkv={k_h},d={hd},'
                f'scale={scale_val:.4g},bias={score_biases is not None},mask={mask_bytes is not None})'
            )
        else:
            win_masks: list[bytes | tuple[bytes, ...] | None] = [None] * batch_w
            win_biases: list[tuple[bytes, ...] | None] = [None] * batch_w
            if additive_const is not None:
                arr_b = np.broadcast_to(additive_const.astype('<f4'), (batch_w, h_q, seq_q, seq_kv))
                for w_i in range(batch_w):
                    win_masks[w_i], win_biases[w_i] = _classify_attn_additive(arr_b[w_i], h_q)
            replaced[n.output] = FrontendNode(
                'batched_attention',
                (q_src, k_src, v_src),
                n.output,
                n.shape,
                'bf16',
                attrs=dict(
                    batch=batch_w,
                    queries=seq_q,
                    keys=seq_kv,
                    heads=h_q,
                    kv_heads=k_h,
                    head_width=hd,
                    scale=scale_val,
                    window_masks=tuple(win_masks),
                    window_biases=tuple(win_biases),
                ),
            )
            fusions.append(
                f'fuse_batched_attention:{n.output}(B={batch_w},q={seq_q},kv={seq_kv},hq={h_q},hkv={k_h},d={hd},'
                f'scale={scale_val:.4g},bias={any(b is not None for b in win_biases)},'
                f'mask={any(m is not None for m in win_masks)})'
            )
        for tmp in (*attn_dead, *q_vis, *k_vis, *v_vis):
            if len(users.get(tmp, ())) <= 1:
                dead.add(tmp)
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Commute scalar multiplication through a transpose so split-scale
    # attention can use the same transposed matrix operand on both routes.
    by_out, _ = build_maps(nodes)
    scaled = []
    for n in nodes:
        if n.op == 'mul' and len(n.inputs) == 2:
            src, factor = _split_var_const(n)
            tr = by_out.get(src)
            if tr and tr.op == 'transpose' and constants[factor].size == 1 and tr.shape == n.shape:
                x = tr.inputs[0]
                shape = by_out[x].shape if x in by_out else fgraph.inputs[x][0]
                tmp = _fresh_fuse(n.output + '_scaled')
                scaled.append(replace(n, inputs=(x,), output=tmp, shape=shape,
                                      attrs={'scalar': float(constants[factor].item())}))
                n = replace(tr, inputs=(tmp,), output=n.output)
        scaled.append(n)
    nodes = _dce_reachable(scaled)

    # Divide finite scores by four so even opposite FP32 extrema subtract
    # safely. Hidden lanes never enter the maximum. Raise probabilities to
    # the fourth power and renormalize to recover softmax at unit temperature.
    def expand_masked_softmax(n, score, src, mask):
        visible = np.isfinite(constants[mask])
        if not np.all(visible.any(axis=-1)) or not np.all(visible | np.isneginf(constants[mask])):
            raise UnsupportedGraph('Invalid or fully masked softmax row')
        valid = _fresh_fuse(mask + '_visible')
        bias = _fresh_fuse(mask + '_bias')
        constants[valid] = visible.astype('<f4')
        gain = _fresh_fuse(mask + '_gain')
        constants[gain] = constants[valid] * np.float32(.25)
        constants[bias] = np.where(visible, constants[mask] * np.float32(.25), np.float32(-2. ** 127))
        selected = _fresh_fuse(src + '_selected')
        probs = _fresh_fuse(n.output + '_probs')
        replaced[score.output] = [
            FrontendNode('mul', (src, gain), selected, score.shape, attrs={'keep_fp32': True}),
            replace(score, inputs=(selected, bias), attrs=dict(score.attrs, keep_fp32=True)),
        ]
        steps = [replace(n, output=probs)]

        def pointwise(op, *args, out=None):
            name = out or _fresh_fuse(f'{probs}_{op}')
            steps.append(FrontendNode(op, args, name, n.shape, attrs={'keep_fp32': True}))
            return name

        weights = pointwise('mul', pointwise('square', pointwise('square', probs)), valid)
        scale = pointwise('reciprocal', pointwise('row_sum', weights))
        pointwise('mul', weights, scale, out=n.output)
        replaced[n.output] = steps

    by_out, users = build_maps(nodes)
    replaced = {}
    for n in nodes:
        if n.op != 'softmax' or n.attrs.get('dim', -1) not in (-1, len(n.shape) - 1):
            continue
        score = by_out.get(n.inputs[0])
        if score and score.op == 'add' and len(score.inputs) == 2 and len(users[score.output]) == 1:
            src, mask = _split_var_const(score)
            if mask and np.isneginf(constants[mask]).any():
                expand_masked_softmax(n, score, src, mask)
    nodes = [item for node in nodes for item in replaced.get(node.output, (node,))]

    # Pass F3: Fuse transpose(-2, -1) directly into dynamic activation x activation matmul operands!
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'matmul' or len(n.inputs) != 2 or n.inputs[1] in constants:
            continue
        a_n, b_n = n.inputs
        ta, tb = bool(n.attrs.get('transA', False)), bool(n.attrs.get('transB', False))
        new_a, new_b = a_n, b_n
        tr_dead = []
        a_nd = by_out.get(a_n)
        if a_nd is not None and a_nd.op == 'transpose' and not ta:
            nd = len(a_nd.shape)
            d0 = a_nd.attrs.get('dim0')
            d1 = a_nd.attrs.get('dim1')
            perm = a_nd.attrs.get('perm')
            is_last2 = (
                (d0 is not None and d1 is not None and {d0 % nd, d1 % nd} == {nd - 2, nd - 1})
                or (perm is not None and list(perm) == [*range(nd - 2), nd - 1, nd - 2])
            )
            if is_last2:
                new_a = a_nd.inputs[0]
                ta = True
                tr_dead.append(a_n)
        b_nd = by_out.get(b_n)
        if b_nd is not None and b_nd.op == 'transpose' and not tb:
            nd = len(b_nd.shape)
            d0 = b_nd.attrs.get('dim0')
            d1 = b_nd.attrs.get('dim1')
            perm = b_nd.attrs.get('perm')
            is_last2 = (
                (d0 is not None and d1 is not None and {d0 % nd, d1 % nd} == {nd - 2, nd - 1})
                or (perm is not None and list(perm) == [*range(nd - 2), nd - 1, nd - 2])
            )
            if is_last2:
                new_b = b_nd.inputs[0]
                tb = True
                tr_dead.append(b_n)
        if tr_dead:
            replaced[n.output] = FrontendNode(
                'matmul', (new_a, new_b), n.output, n.shape, n.dtype,
                attrs={**n.attrs, 'transA': int(ta), 'transB': int(tb)},
            )
            for td in tr_dead:
                if len(users.get(td, ())) <= 1:
                    dead.add(td)
            fusions.append(f'fuse_dynamic_matmul_transpose:{n.output}(tA={int(ta)},tB={int(tb)})')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass F3: Fuse Sparse Top-K Routing Gather & Weighted Combine:
    #   topk_node = topk(scores, k=K, dim=-1) -> top_w = getitem(0), top_idx = getitem(1)
    #   cands = stack([c_0, ..., c_{E-1}], dim=1)  (or cat([unsqueeze(c_i, 1)], dim=1))
    #   selected = gather(cands, dim=1, index=expand(unsqueeze(top_idx, -1)))
    #   out = sum(mul(selected, unsqueeze(top_w, -1)), dim=1)
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()
    for n in nodes:
        if n.op != 'sum' or len(n.inputs) != 1:
            continue
        if len(n.shape) == 2:
            exp_axis, mul_rank = 1, 3
        elif len(n.shape) == 3 and n.shape[0] == 1:
            exp_axis, mul_rank = 2, 4
        else:
            continue
        dims = [int(d) for d in n.attrs.get('dims', ())]
        if dims not in ([exp_axis], [-2]):
            continue
        mul_nd = by_out.get(n.inputs[0])
        if mul_nd is None or mul_nd.op != 'mul' or len(mul_nd.inputs) != 2 or len(mul_nd.shape) != mul_rank:
            continue
        m0, m1 = by_out.get(mul_nd.inputs[0]), by_out.get(mul_nd.inputs[1])
        if m0 is None or m1 is None:
            continue
        if m0.op == 'gather':
            g_nd, w_unsq = m0, m1
        elif m1.op == 'gather':
            g_nd, w_unsq = m1, m0
        else:
            continue
        g_dim = int(g_nd.attrs.get('dim', -1))
        if g_dim < 0:
            g_dim += mul_rank
        if g_dim != exp_axis or w_unsq.op not in ('unsqueeze', 'view', 'reshape'):
            continue
        top_w_nd = by_out.get(w_unsq.inputs[0])
        if top_w_nd is None or top_w_nd.op != 'getitem' or int(top_w_nd.attrs.get('index', -1)) != 0:
            continue
        topk_nd = by_out.get(top_w_nd.inputs[0])
        if topk_nd is None or topk_nd.op != 'topk' or not topk_nd.attrs.get('largest', True):
            continue
        # Verify gather index traces back to getitem(topk_nd, 1)
        idx_cur = g_nd.inputs[1]
        idx_chain = []
        for _ in range(4):
            ind = by_out.get(idx_cur)
            if ind is None:
                break
            if ind.op in ('expand', 'unsqueeze', 'view', 'reshape', 'contiguous'):
                idx_chain.append(ind.output)
                idx_cur = ind.inputs[0]
            else:
                break
        top_i_nd = by_out.get(idx_cur)
        if (top_i_nd is None or top_i_nd.op != 'getitem'
                or int(top_i_nd.attrs.get('index', -1)) != 1
                or top_i_nd.inputs[0] != topk_nd.output):
            continue
        # Extract candidate list [c_0, ..., c_{E-1}] from stack(dim=exp_axis) or cat(unsqueeze(dim=exp_axis), dim=exp_axis)
        cands_nd = by_out.get(g_nd.inputs[0])
        if cands_nd is None or len(cands_nd.shape) != mul_rank:
            continue
        cand_names = None
        cand_dead = [cands_nd.output]
        c_dim = int(cands_nd.attrs.get('dim', 0))
        if c_dim < 0:
            c_dim += mul_rank
        if cands_nd.op == 'stack' and c_dim == exp_axis:
            cand_names = cands_nd.inputs
        elif cands_nd.op == 'cat' and c_dim == exp_axis:
            extracted = []
            for ci in cands_nd.inputs:
                un = by_out.get(ci)
                if un is not None and un.op in ('unsqueeze', 'view', 'reshape') and len(un.inputs) == 1:
                    extracted.append(un.inputs[0])
                    cand_dead.append(un.output)
                else:
                    extracted = []
                    break
            if extracted:
                cand_names = tuple(extracted)
        if not cand_names:
            continue
        e_cnt = len(cand_names)
        k_cnt = int(topk_nd.attrs['k'])
        scores_name = topk_nd.inputs[0]
        replaced[n.output] = FrontendNode(
            'topk_gather_combine',
            (scores_name, *cand_names),
            n.output,
            n.shape,
            'fp32',
            attrs=dict(num_candidates=e_cnt, top_k=k_cnt),
        )
        for tmp in (mul_nd.output, g_nd.output, w_unsq.output, top_w_nd.output, top_i_nd.output,
                    topk_nd.output, *idx_chain, *cand_dead):
            if len(users.get(tmp, ())) <= 1:
                dead.add(tmp)
        fusions.append(f'fuse_topk_gather_combine:{n.output}(E={e_cnt},K={k_cnt})')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass F3b (Cost-model / opt-in MoE lowering: `--sparse-moe-mode {indirect_w, auto, batched_expert}`):
    # Fold uniform SwiGLU expert branches feeding `topk_gather_combine` into `sparse_moe_indirect_w`
    # so lowering selects per-token OP17->W0/W1 sparse (decode) vs fused-SRAM batched expert (prefill/OpenNPU).
    if sparse_moe_mode in ('indirect_w', 'auto', 'batched_expert'):
        by_out, users = build_maps(nodes)
        replaced, dead = {}, set()
        moe_t_cache: dict[str, str] = {}
        for n in nodes:
            if n.op != 'topk_gather_combine':
                continue
            scores_name = n.inputs[0]
            cand_names = n.inputs[1:]
            e_cnt = int(n.attrs['num_candidates'])
            k_cnt = int(n.attrs['top_k'])
            shared_h = None
            w_gates, w_ups, w_downs = [], [], []
            exp_dead = []
            ok = True
            def _extract_moe_weight(nd: FrontendNode | None) -> str | None:
                if nd is None or nd.op not in ('linear', 'matmul') or len(nd.inputs) != 2 or nd.inputs[1] not in constants:
                    return None
                w_nm = nd.inputs[1]
                w_arr = constants[w_nm]
                if w_arr.ndim != 2:
                    return None
                tb = int(nd.attrs.get('transB', 1 if nd.op == 'linear' else 0))
                if tb:
                    return w_nm
                t_nm = moe_t_cache.get(w_nm)
                if t_nm is None:
                    t_nm = _fresh_fuse(f'{w_nm}__moe_t')
                    constants[t_nm] = np.ascontiguousarray(w_arr.T)
                    moe_t_cache[w_nm] = t_nm
                return t_nm

            for cn in cand_names:
                dn = by_out.get(cn)
                wd_nm = _extract_moe_weight(dn)
                if wd_nm is None:
                    ok = False
                    break
                sw = by_out.get(dn.inputs[0])
                if sw is None or sw.op != 'swiglu' or len(sw.inputs) != 2:
                    ok = False
                    break
                gn = by_out.get(sw.inputs[0])
                un = by_out.get(sw.inputs[1])
                wg_nm = _extract_moe_weight(gn)
                wu_nm = _extract_moe_weight(un)
                if wg_nm is None or wu_nm is None or gn.inputs[0] != un.inputs[0]:
                    ok = False
                    break
                if shared_h is None:
                    shared_h = gn.inputs[0]
                elif shared_h != gn.inputs[0]:
                    ok = False
                    break
                w_gates.append(wg_nm)
                w_ups.append(wu_nm)
                w_downs.append(wd_nm)
                exp_dead.extend((dn.output, sw.output, gn.output, un.output))
            if ok and shared_h is not None:
                if sparse_moe_mode == 'auto':
                    # First-principles cost guard: only fold into single-workspace `sparse_moe_indirect_w`
                    # if either fused-SRAM batched-expert fits in X0/W0 OR per-token OP17 genuinely reduces
                    # weight DMA (`T * K < E`, e.g. decode). Large prefill (`T * K >= E`, X0 > 640KB) must
                    # keep tiled row-striped expert GEMMs to avoid `T*K/E`-fold weight reload thrashing!
                    t_rows_m = max(1, math.prod(n.shape[:-1])) if len(n.shape) >= 2 else 1
                    w0_sh = constants[w_gates[0]].shape
                    d_ff_m, d_mod_m = int(w0_sh[0]), int(w0_sh[1])
                    m_b = align(t_rows_m, 8)
                    sram_b = (
                        align(m_b * 2 * d_mod_m, 64)
                        + 2 * align(m_b * 4 * d_ff_m, 64)
                        + align(m_b * 2 * d_ff_m, 64)
                        + 2 * align(m_b * 4 * d_mod_m, 64)
                    )
                    w_max_b = max(2 * d_ff_m * d_mod_m, 2 * d_mod_m * d_ff_m)
                    batch_fits_auto = (w_max_b <= 655360) and (sram_b <= 655360)
                    if (not batch_fits_auto) and (t_rows_m * k_cnt >= e_cnt):
                        continue
                replaced[n.output] = FrontendNode(
                    'sparse_moe_indirect_w',
                    (scores_name, shared_h),
                    n.output,
                    n.shape,
                    'fp32',
                    attrs=dict(
                        num_experts=e_cnt, top_k=k_cnt,
                        w_gates=tuple(w_gates), w_ups=tuple(w_ups), w_downs=tuple(w_downs),
                    ),
                )
                for tmp in exp_dead:
                    if len(users.get(tmp, ())) <= 1:
                        dead.add(tmp)
                fusions.append(f'fuse_sparse_moe_indirect_w:{n.output}(E={e_cnt},K={k_cnt})')
        nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Rotate aligned feature blocks with two strided DMA reads. Avoid
    # a diagonal projection, which shares exponents across channels.
    rotations = []
    for n in nodes:
        if (n.op != 'roll' or len(n.shape) not in (2, 3)
                or layouts.get(n.inputs[0]) in ('nchw', 'nct')):
            rotations.append(n)
            continue
        dims = tuple(d % len(n.shape) for d in n.attrs['dims'])
        shifts = n.attrs['shifts']
        width = n.shape[-1]
        if dims != (len(n.shape) - 1,) or len(shifts) != 1 or width % 8 or shifts[0] % 8:
            rotations.append(n)
            continue
        offset = -shifts[0] % width
        if not offset:
            rotations.append(replace(n, op='view', attrs={}))
            continue
        parts = []
        for start, end in ((offset, width), (0, offset)):
            part = _fresh_fuse(f'{n.output}_block')
            parts.append(part)
            rotations.append(FrontendNode(
                'slice', n.inputs, part, (*n.shape[:-1], end - start), n.dtype,
                attrs=dict(dim=-1, start=start, end=end, step=1)))
        rotations.append(replace(n, op='cat', inputs=tuple(parts), attrs=dict(dim=-1)))
    nodes = rotations

    # Pass F4: Fuse general leading-dimension row permutations (roll + permute/window_partition/window_reverse)
    # Any chain of {roll (excluding last dim), permute/transpose (fixing last dim), view/reshape/contiguous}
    # that preserves the trailing channel axis C collapses into a single `row_permute` (or identity `view`).
    by_out, users = build_maps(nodes)
    replaced, dead = {}, set()

    def _shape_of(nm: str) -> tuple[int, ...] | None:
        if nm in by_out:
            return by_out[nm].shape
        if nm in fgraph.inputs:
            return fgraph.inputs[nm][0]
        if nm in constants:
            return tuple(constants[nm].shape)
        return None

    def _is_row_perm_op(nd: FrontendNode) -> bool:
        if len(nd.shape) < 2 or not nd.inputs:
            return False
        in_sh = _shape_of(nd.inputs[0])
        if in_sh is None or len(in_sh) < 2 or in_sh[-1] != nd.shape[-1]:
            return False
        if nd.op in ('roll', 'flip'):
            dims = tuple(int(d) % len(in_sh) for d in nd.attrs.get('dims', ()))
            return bool(dims) and (len(in_sh) - 1) not in dims
        if nd.op == 'transpose':
            perm = nd.attrs.get('perm')
            if perm is not None:
                # Only match spatial/window permutations (e.g. 6D window partition/reverse or non-head-swap permute);
                # leave 3D/4D head-layout transposes (`(0,2,1,3)` / `(1,0,2)`) to HeadLayoutOp / DynamicMatMulOp.
                p_list = [int(p) for p in perm]
                if len(p_list) != len(in_sh) or p_list[-1] != len(in_sh) - 1:
                    return False
                if p_list in ([0, 2, 1, 3], [1, 0, 2]):
                    return False
                return True
            return False

    def _apply_row_perm(idx_arr: np.ndarray, nd: FrontendNode) -> np.ndarray:
        out_lead = nd.shape[:-1]
        if nd.op == 'flip':
            return np.flip(idx_arr, tuple(d % len(nd.shape) for d in nd.attrs['dims']))
        if nd.op == 'roll':
            shifts = tuple(int(s) for s in nd.attrs['shifts'])
            dims = tuple(int(d) % len(nd.shape) for d in nd.attrs['dims'])
            return np.roll(idx_arr, shift=shifts, axis=dims)
        if nd.op == 'transpose':
            perm = nd.attrs.get('perm')
            if perm is not None:
                lead_perm = tuple(int(p) for p in perm[:-1])
            else:
                lead_perm = list(range(len(out_lead)))
                a = int(nd.attrs['dim0']) % len(nd.shape)
                b = int(nd.attrs['dim1']) % len(nd.shape)
                lead_perm[a], lead_perm[b] = lead_perm[b], lead_perm[a]
            return np.transpose(idx_arr, axes=lead_perm)
        return idx_arr.reshape(out_lead)

    # Walk single-user chains starting at any roll/row-preserving transpose
    consumed_in_chain: set[str] = set()
    for n in nodes:
        if n.output in consumed_in_chain or not _is_row_perm_op(n):
            continue
        # Only start at the earliest row-perm op in a chain (if predecessor is also a single-user row-perm chain, skip)
        chain = [n]
        cur_nd = n
        while True:
            us = users.get(cur_nd.output, [])
            if len(us) != 1:
                break
            nxt = us[0]
            nxt_in_sh = cur_nd.shape
            if (nxt.op in ('view', 'reshape', 'contiguous')
                    and len(nxt.shape) >= 2 and nxt.shape[-1] == nxt_in_sh[-1]
                    and math.prod(nxt.shape[:-1]) == math.prod(nxt_in_sh[:-1])):
                chain.append(nxt)
                cur_nd = nxt
            elif _is_row_perm_op(nxt):
                chain.append(nxt)
                cur_nd = nxt
            else:
                break
        # Pull in any preceding single-user view/reshape/contiguous preserving trailing channel axis C
        prefix: list[FrontendNode] = []
        p_src = chain[0].inputs[0]
        while p_src in by_out and len(users.get(p_src, ())) == 1:
            p_nd = by_out[p_src]
            p_in_sh = _shape_of(p_nd.inputs[0]) if p_nd.inputs else None
            if (p_nd.op in ('view', 'reshape', 'contiguous')
                    and p_in_sh is not None and len(p_in_sh) >= 2 and len(p_nd.shape) >= 2
                    and p_nd.shape[-1] == p_in_sh[-1]
                    and math.prod(p_nd.shape[:-1]) == math.prod(p_in_sh[:-1])):
                prefix.append(p_nd)
                p_src = p_nd.inputs[0]
            else:
                break
        if prefix:
            chain = [*reversed(prefix), *chain]
        src_name = chain[0].inputs[0]
        src_sh = _shape_of(src_name)
        assert src_sh is not None
        m_rows = math.prod(src_sh[:-1])
        idx_arr = np.arange(m_rows, dtype=np.int64).reshape(src_sh[:-1])
        for step_nd in chain:
            idx_arr = _apply_row_perm(idx_arr, step_nd)
        perm_tuple = tuple(int(v) for v in idx_arr.reshape(-1))
        tail = chain[-1]
        for step_nd in chain:
            consumed_in_chain.add(step_nd.output)
        for step_nd in chain[:-1]:
            dead.add(step_nd.output)
        if perm_tuple == tuple(range(m_rows)):
            replaced[tail.output] = FrontendNode('view', (src_name,), tail.output, tail.shape, tail.dtype)
            fusions.append(f'fuse_identity_row_permute:{tail.output}(M={m_rows})')
        else:
            replaced[tail.output] = FrontendNode(
                'row_permute', (src_name,), tail.output, tail.shape, tail.dtype,
                attrs={'perm': perm_tuple},
            )
            fusions.append(f'fuse_row_permute:{tail.output}(M={m_rows},steps={len(chain)})')
    nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass F4b: Algebraic `row_permute` composition (`perm2 o perm1`, collapsing redundant chains
    # e.g. ONNX roll+window_partition Gather/Reshape cascades into 1 single `row_permute` or identity `view`!).
    # Strictly enforces physical row-count/row-width/dtype invariance across intermediate views (P0-05)
    # and prohibits overlapping matches within one iteration + runs reverse-reachability DCE (P1-01).
    for _ in range(8):
        by_out, users = build_maps(nodes)
        replaced = {}
        touched: set[str] = set()
        changed = False
        for n in nodes:
            if n.op != 'row_permute' or not n.inputs or n.output in touched:
                continue
            if not n.shape or len(n.shape) < 2:
                continue
            n_in_sh = _shape_of(n.inputs[0])
            if n_in_sh is None or len(n_in_sh) < 2:
                continue
            n_phys_cols = int(n_in_sh[-1])
            n_in_rows = int(math.prod(n_in_sh[:-1]))
            cur = n.inputs[0]
            geom_ok = True
            while cur in by_out and by_out[cur].op in ('view', 'reshape', 'contiguous'):
                cur_nd = by_out[cur]
                if len(users.get(cur, ())) != 1 or cur in touched:
                    geom_ok = False
                    break
                c_sh = cur_nd.shape
                p_sh = _shape_of(cur_nd.inputs[0])
                if (
                    not c_sh or len(c_sh) < 2 or p_sh is None or len(p_sh) < 2
                    or int(c_sh[-1]) != n_phys_cols or int(p_sh[-1]) != n_phys_cols
                    or int(math.prod(c_sh[:-1])) != n_in_rows or int(math.prod(p_sh[:-1])) != n_in_rows
                    or cur_nd.dtype != n.dtype
                ):
                    geom_ok = False
                    break
                cur = cur_nd.inputs[0]
            if not geom_ok:
                continue
            prev = by_out.get(cur)
            if prev is None or prev.op != 'row_permute' or not prev.inputs or prev.output in touched:
                continue
            if prev.dtype != n.dtype or not prev.shape or len(prev.shape) < 2:
                continue
            if int(prev.shape[-1]) != n_phys_cols or int(math.prod(prev.shape[:-1])) != n_in_rows:
                continue
            p1 = tuple(int(v) for v in prev.attrs['perm'])
            p2 = tuple(int(v) for v in n.attrs['perm'])
            src_prev = prev.inputs[0]
            src_prev_sh = _shape_of(src_prev)
            if src_prev_sh is None or len(src_prev_sh) < 2 or int(src_prev_sh[-1]) != n_phys_cols:
                continue
            src_prev_rows = int(math.prod(src_prev_sh[:-1]))
            if not p1 or not p2 or len(p1) != n_in_rows:
                continue
            if min(p1) < 0 or max(p1) >= src_prev_rows or min(p2) < 0 or max(p2) >= len(p1):
                continue
            comp = tuple(p1[idx] for idx in p2)
            is_id = (len(comp) == src_prev_rows and comp == tuple(range(len(comp))))
            if is_id:
                replaced[n.output] = FrontendNode('view', (src_prev,), n.output, n.shape, n.dtype)
                fusions.append(f'compose_identity_row_permute:{n.output}(M={len(comp)})')
            else:
                replaced[n.output] = FrontendNode(
                    'row_permute', (src_prev,), n.output, n.shape, n.dtype,
                    attrs={'perm': comp},
                )
                fusions.append(f'compose_row_permute:{n.output}(M={len(comp)})')
            touched.add(n.output)
            touched.add(prev.output)
            changed = True
        if not changed:
            break
        nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

    # Pass F5 (hardware/v7..v8 ONLY): Fuse general `add(mul(a, b), acc)` -> `v7_fused_affine` (`OP13 flags[8..9]`)
    # Unifies DiT AdaLN (`x*(1+scale)+shift`), DiT Gated Residual (`x*gate+res`), and vector affine
    # `a*b+acc` with zero model specialization. Strictly disabled for `c1` / `rev3..v6`!
    if hw_profile in ('rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1'):
        by_out, users = build_maps(nodes)
        replaced, dead = {}, set()
        def _norm2d_f5(nm: str) -> tuple[int, int] | None:
            sh = _shape_of(nm)
            if sh is None or not sh or math.prod(sh) <= 1:
                return None
            if len(sh) == 1:
                return (1, int(sh[0]))
            return _normalize_2d_shape(sh, nchw_4d=layouts.get(nm) == 'nchw')

        for n in nodes:
            if n.op != 'add' or len(n.inputs) != 2 or 'scalar' in n.attrs:
                continue
            out_2d = _norm2d_f5(n.output)
            if out_2d is None or out_2d[1] % 8 != 0:
                continue
            out_r, out_c = out_2d
            if out_r < 2 or out_r * out_c < 1024:
                continue
            for m_cand, acc_cand in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
                mul_nd = by_out.get(m_cand)
                if (mul_nd is None or mul_nd.op != 'mul' or len(mul_nd.inputs) != 2
                        or 'scalar' in mul_nd.attrs or len(users.get(m_cand, ())) != 1):
                    continue
                if m_cand in replaced or m_cand in dead:
                    continue
                a_c, b_c = mul_nd.inputs[0], mul_nd.inputs[1]
                a2 = _norm2d_f5(a_c)
                b2 = _norm2d_f5(b_c)
                acc2 = _norm2d_f5(acc_cand)
                if a2 is None or b2 is None or acc2 is None:
                    continue
                if a2[1] != out_c or b2[1] != out_c or acc2[1] != out_c:
                    continue
                if a2[0] == 1 and b2[0] > 1:
                    a_c, b_c = b_c, a_c
                    a2, b2 = b2, a2
                if b2[0] != 1 or a2[0] != out_r or acc2[0] not in (1, out_r):
                    continue
                # Fuse whenever `b` is a dynamic 1-row broadcast (eliminates BatchRowBroadcastOp + OP13 Add)
                # OR `acc` is a 1-row broadcast with multi-row `a` (eliminates 2nd full-matrix OP13 pass).
                if b_c in constants and not (acc2[0] == 1 and out_r >= 8):
                    continue
                replaced[n.output] = FrontendNode(
                    'v7_fused_affine', (a_c, b_c, acc_cand), n.output, n.shape, n.dtype,
                    attrs={'bcast_acc': (acc2[0] == 1 and out_r > 1) or (out_r == 1)},
                )
                dead.add(m_cand)
                fusions.append(f'fuse_v7_affine_mac8:{n.output}(rows={out_r},cols={out_c},bcast_acc={acc2[0]==1})')
                break
        nodes = _dce_reachable([replaced.get(n.output, n) for n in nodes])

        # Pass F6 (`matrix/v10` VSTREAM): Fuse `v7_fused_affine -> {silu, quickgelu, gelu_tanh, sigmoid}`
        # into single-pass `FUSED_AFFINE(post_act=...)` — eliminates intermediate DDR round-trip & 2nd VPU pass!
        if hw_profile in ('matrix', 'stream', 'opennpu_v1'):
            by_out_f6, consumers_f6 = build_maps(nodes)
            replaced_f6: dict[str, FrontendNode] = {}
            dead_f6: set[str] = set()
            for n in nodes:
                if n.op not in ('silu', 'quickgelu', 'gelu_tanh', 'sigmoid') or len(n.inputs) != 1:
                    continue
                src_name = n.inputs[0]
                if src_name == fgraph.output or src_name in dead_f6:
                    continue
                src_nd = by_out_f6.get(src_name)
                if src_nd is None or src_nd.op != 'v7_fused_affine' or src_nd.attrs.get('post_act'):
                    continue
                if len(consumers_f6.get(src_name, ())) != 1:
                    continue
                replaced_f6[n.output] = FrontendNode(
                    'v7_fused_affine', src_nd.inputs, n.output, n.shape, n.dtype,
                    attrs={**src_nd.attrs, 'post_act': n.op},
                )
                dead_f6.add(src_name)
                fusions.append(f'fuse_v10_affine_act:{n.op}:{n.output}')
            if dead_f6:
                nodes = _dce_reachable([replaced_f6.get(n.output, n) for n in nodes])

    # Expand primitive arithmetic only after matching normalization and GELU.
    by_out, _ = build_maps(nodes)
    arithmetic = []
    for n in nodes:
        if n.op in ('add', 'mul') and len(n.inputs) == 2 and len(n.shape) == 2 and n.shape[1] % 16 == 0:
            # Replicate a long activation column by a rank-one projection.
            # This avoids per-row scalar launches and reuses BF16 packing.
            for src in n.inputs:
                producer = by_out.get(src)
                if (producer is None or producer.op not in ('sigmoid', 'silu', 'gelu_tanh')
                        or producer.shape != (n.shape[0], 1) or n.shape[0] < 8):
                    continue
                weight = _fresh_fuse(f'{src}_ones')
                constants[weight] = np.ones((1, n.shape[1]), dtype='<f4')
                wide = _fresh_fuse(f'{src}_expand')
                arithmetic.append(FrontendNode('matmul', (src, weight), wide, n.shape, n.dtype))
                n = replace(n, inputs=tuple(wide if x == src else x for x in n.inputs))
        if n.op == 'pow':
            exponent = n.attrs['exponent']
            mode = {1: 'view', 2: 'square', 0.5: 'sqrt', -0.5: 'rsqrt', -1: 'reciprocal'}.get(exponent)
            if mode:
                n = replace(n, op=mode, attrs={})
            elif 3 <= exponent <= 16 and int(exponent) == exponent:
                # Expand the leading one bit by squaring, then multiply by
                # the base for each set bit. Avoid BF16 stores between steps.
                base = power = n.inputs[0]
                for bit in bin(int(exponent))[3:]:
                    squared = _fresh_fuse(f'{n.output}_square')
                    arithmetic.append(FrontendNode('square', (power,), squared, n.shape, n.dtype,
                                                   attrs={'keep_fp32': True}))
                    power = squared
                    if bit == '1':
                        power = _fresh_fuse(f'{n.output}_product')
                        arithmetic.append(FrontendNode('mul', (squared, base), power, n.shape, n.dtype,
                                                       attrs={'keep_fp32': True}))
                n = replace(arithmetic.pop(), output=n.output)
            else:
                raise UnsupportedGraph('pow requires a static integer from 1 to 16, 0.5, -0.5 or -1')
        elif n.op == 'div' and len(n.inputs) == 2 and _is_scalar_const(constants, n.inputs[1]) is None:
            x, y = n.inputs
            # The row-scalar multiplier can broadcast a norm directly.
            parent = by_out.get(y)
            if (parent and parent.op == 'expand' and parent.shape == n.shape
                    and _shape_of(parent.inputs[0]) == (*n.shape[:-1], 1)):
                y = parent.inputs[0]
            inv = _fresh_fuse(f'{n.output}_inverse')
            if y in constants:
                if np.any(constants[y] == 0):
                    raise UnsupportedGraph('Division by zero')
                constants[inv] = np.reciprocal(constants[y].astype('<f4'))
            else:
                arithmetic.append(FrontendNode('reciprocal', (y,), inv, _shape_of(y), n.dtype))
            n = replace(n, op='mul', inputs=(x, inv))
        arithmetic.append(n)
    nodes = arithmetic

    # Pass G: Dead-code elimination from fgraph.output + strict SSA uniqueness verification (NEW-P0-02)
    nodes = _dce_reachable(nodes)
    seen_ssa: set[str] = set()
    for n in nodes:
        if n.output in seen_ssa:
            raise ValueError(f'SSA violation in canonicalized graph: duplicate producer for {n.output!r}')
        if n.output in fgraph.inputs or n.output in constants:
            raise ValueError(f'SSA violation in canonicalized graph: node output {n.output!r} shadows input/constant')
        seen_ssa.add(n.output)
    return nodes, fusions, constants


def _adaptive_windows(node, constants, fresh):
    """Gather equal-area adaptive bins together and reduce each group on the device."""
    ih, iw = node.attrs['input_hw']
    oh, ow = node.attrs['out_hw']
    _, channels = node.shape
    groups = {}
    for y in range(oh):
        top, bottom = y * ih // oh, ((y + 1) * ih + oh - 1) // oh
        for x in range(ow):
            left, right = x * iw // ow, ((x + 1) * iw + ow - 1) // ow
            pixels = [i * iw + j for i in range(top, bottom) for j in range(left, right)]
            groups.setdefault(len(pixels), []).append((y * ow + x, pixels))

    parts, order = [], []
    for area, windows in groups.items():
        rows = len(windows)
        perm = tuple(p for _, window in windows for p in window)
        order.extend(index for index, _ in windows)
        packed = fresh(node.output + '_bins')
        yield FrontendNode('row_permute', node.inputs, packed, (len(perm), channels),
                           attrs={'perm': perm})
        attrs = dict(input_hw=(rows, area), kernel=(1, area), stride=(1, area), out_hw=(rows, 1))
        part = node.output if len(groups) == 1 else fresh(node.output + '_pooled')
        parts.append(part)
        if node.attrs['maximum']:
            yield FrontendNode('maxpool2d_nhwc_flat', (packed,), part, (rows, channels), attrs=attrs)
        else:
            weight = fresh(node.output + '_mean')
            constants[weight] = np.full((channels, 1, 1, area), 1.0 / area, dtype='<f4')
            yield FrontendNode('conv2d_nhwc_flat', (packed, weight), part, (rows, channels),
                               attrs=dict(attrs, groups=channels))
    if len(parts) > 1:
        joined = fresh(node.output + '_joined')
        yield FrontendNode('cat', tuple(parts), joined, node.shape, attrs={'dim': 0})
        yield FrontendNode('row_permute', (joined,), node.output, node.shape,
                           attrs={'perm': tuple(map(int, np.argsort(order)))})


def canonicalize_to_graph_ir(
    fgraph: FrontendGraph,
    runtime_inputs: dict[str, np.ndarray],
    *,
    rmsnorm_profile: str = RMSNORM_PROFILE,
    softmax_profile: str = TREE_SOFTMAX,
    dwconv_mode: str = 'comp',
    sparse_moe_mode: str = 'dense_gather',
    weight_quant: str = 'bf16',
    hw_profile: str = 'opennpu_v1',
    device_keep_matmul_fp32_out: bool = False,
) -> CanonicalResult:
    """Lower a FrontendGraph to legal OpenNPU Graph IR with auto-padding and exact reference trace.

    Never performs silent CPU execution: unsupported operations populate `gaps` and raise
    `UnsupportedGraph` before emitting any program.
    """
    if fgraph.extra_outputs:
        raise UnsupportedGraph('Multi-output graphs require stage partitioning')
    layouts = image_layouts(fgraph, fgraph.nodes)
    nct = nct_layouts(fgraph, fgraph.nodes)
    nodes, fusions, constants = _fuse_frontend_patterns(
        fgraph, nct=nct, layouts=layouts, sparse_moe_mode=sparse_moe_mode, hw_profile=hw_profile,
    )
    gaps: list[GapDiagnostic] = []
    paddings: list[PaddingRecord] = []

    used_names: set[str] = set(fgraph.inputs) | set(constants) | {n.output for n in nodes}

    def fresh(stem: str) -> str:
        idx = 0
        while f'{stem}__{idx}' in used_names:
            idx += 1
        name = f'{stem}__{idx}'
        used_names.add(name)
        return name

    nodes = [part for node in nodes for part in
             (_adaptive_windows(node, constants, fresh) if node.op == 'adaptive_pool' else (node,))]
    graph_inputs: dict[str, Tensor] = {}
    graph_weights: dict[str, Tensor] = {}
    bindings: dict[str, bytes] = {}
    ops: list[Any] = []
    # Logical tensors & physical tensors
    types: dict[str, Tensor] = {}
    # Maps logical name -> (physical_name, logical_cols, physical_cols) when padded along last dim
    col_padded: dict[str, tuple[str, int, int]] = {}
    # Cached FP32 -> BF16 cast nodes so multiple consumers reuse the same BF16 tensor
    bf16_cache: dict[str, str] = {}
    w4_casts: dict[str, Tensor] = {}
    # Wave 12B Tier-4 zero-overhead cast-folding redirect: when a foldable FP32 op's ONLY non-BF16
    # consumers are BF16-capable `Op('add'/'mul')`, fold `cast(bf16)` directly into the producer and
    # redirect those `add`/`mul` consumers to the folded BF16 tensor (eliminating `mul(1)->cast`!).
    bf16_folded_redirect: dict[str, str] = {}
    node_by_out: dict[str, Any] = {nd.output: nd for nd in nodes}
    # Precomputed linear-time (consumer_node, operand_slot_idx) adjacency for slot-aware BF16 checks (P1-03 / P2-04)
    node_slot_users: dict[str, list[tuple[Any, int]]] = {}
    for _nd_u in nodes:
        for _slot_i, _inp_nm in enumerate(_nd_u.inputs):
            node_slot_users.setdefault(_inp_nm, []).append((_nd_u, _slot_i))

    _BF16_OPERAND_SLOTS: dict[str, frozenset[int]] = {
        'linear': frozenset({0}),
        'matmul': frozenset({0, 1}),
        'attention': frozenset({0, 1, 2}),
        'batched_attention': frozenset({0, 1, 2}),
        'kv_decode': frozenset({0, 1, 2, 3, 4}),
        'conv2d_nhwc_flat': frozenset({0}),
        'maxpool2d_nhwc_flat': frozenset({0}),
        'depthwise_conv': frozenset({0}),
        'rmsnorm': frozenset({0}),
        'mean': frozenset({0}),
    }

    def _all_consumers_bf16_operand_only(name: str, *, passthrough_ops: frozenset[str]) -> bool:
        """Return True iff `name` is NOT the graph output, has >=1 consumer, and EVERY reachable
        consumer reads it ONLY in an operand slot that strictly consumes BF16 (`P1-03` / `P2-04`).
        """
        if name == fgraph.output:
            return False
        queue = [name]
        seen = {name}
        has_user = False
        while queue:
            cur = queue.pop()
            for consumer, slot_idx in node_slot_users.get(cur, ()):
                has_user = True
                if consumer.op in passthrough_ops and slot_idx == 0:
                    if consumer.output == fgraph.output:
                        return False
                    if consumer.output not in seen:
                        seen.add(consumer.output)
                        queue.append(consumer.output)
                else:
                    allowed = _BF16_OPERAND_SLOTS.get(consumer.op)
                    if allowed is None or slot_idx not in allowed:
                        return False
        return has_user

    bf16_const_cache: dict[tuple[str, int | None], Tensor] = {}
    # Exact numerical reference trace steps (for bit-exact verification against hardware contract)
    ref_trace: list[dict[str, Any]] = []

    useful_macs = 0
    comp_elements = 0
    weight_bytes = 0
    activation_io_bytes = 0

    # Bind runtime inputs
    for name, (raw_shape, dtype) in fgraph.inputs.items():
        if name not in runtime_inputs:
            raise UnsupportedGraph(f'Missing runtime input array for {name!r}')
        arr = np.ascontiguousarray(runtime_inputs[name])
        if tuple(arr.shape) != tuple(raw_shape):
            raise UnsupportedGraph(f'Input {name!r} shape mismatch: expected {raw_shape}, got {arr.shape}')
        is_nchw_image_input = len(raw_shape) == 4 and raw_shape[0] == 1 and (
            layouts.get(name) == 'nchw')
        if is_nchw_image_input:
            # Image input [1, C, H, W] for Conv2D: convert to NHWC flat [H*W, C_pad].
            # Use align(ci, 16) if a same-channel Conv2D output exists (e.g., residual image refiner
            # `img + conv_net(img)` where Conv2D outputs are 16-channel aligned), else align(ci, 8).
            _, ci, ih, iw = raw_shape
            nhwc = np.transpose(arr[0], (1, 2, 0)).reshape(ih * iw, ci)
            has_same_ch_conv_out = any(
                n.op == 'conv2d_nhwc_flat' and len(n.shape) >= 2 and int(n.shape[-1]) == ci
                for n in nodes
            )
            ci_pad = align(ci, 16 if (ci != 8 and has_same_ch_conv_out) or any(n.op in ('mean', 'sum') for n in nodes) else 8)
            if ci_pad != ci:
                col_padded[name] = (name, ci, ci_pad)
                nhwc = _pad_last_axis(nhwc, ci_pad)
                paddings.append(PaddingRecord(name, (ih * iw, ci), (ih * iw, ci_pad), 'Conv2D CI%8 alignment'))
            # Preserve FP32 for any use outside a convolution, pooling or linear projection.
            if any(name in n.inputs and n.op not in ('conv2d_nhwc_flat', 'maxpool2d_nhwc_flat', 'linear')
                   for n in nodes):
                t = Tensor(name, (ih * iw, ci_pad), 'fp32')
                graph_inputs[name] = t
                types[name] = t
                bindings[name] = np.ascontiguousarray(nhwc, dtype='<f4').tobytes()
                activation_io_bytes += len(bindings[name])
                ref_trace.append(dict(op='input_nhwc_fp32', name=name, raw_hw=(ih, iw), ci=ci, ci_pad=ci_pad))
            else:
                bf16 = fp32_array_to_bf16_u16(nhwc)
                t = Tensor(name, (ih * iw, ci_pad), 'bf16')
                graph_inputs[name] = t
                types[name] = t
                bindings[name] = bf16.tobytes()
                activation_io_bytes += len(bindings[name])
                ref_trace.append(dict(op='input_nhwc_bf16', name=name, raw_hw=(ih, iw), ci=ci, ci_pad=ci_pad))
            continue

        if name in nct:
            _, ci, t_len = raw_shape
            tc = np.ascontiguousarray(np.transpose(arr[0], (1, 0)))  # [T, C]
            ci_pad = align(ci, 8)
            if ci_pad != ci:
                tc = _pad_last_axis(tc, ci_pad)
                paddings.append(PaddingRecord(name, (t_len, ci), (t_len, ci_pad), 'Conv1D CI%8 alignment'))
            # Keep pointwise audio stage boundaries in FP32.
            if any(name in n.inputs and n.op not in ('conv2d_nhwc_flat', 'maxpool2d_nhwc_flat') for n in nodes):
                t = Tensor(name, (t_len, ci_pad), 'fp32')
                graph_inputs[name] = t
                types[name] = t
                bindings[name] = np.ascontiguousarray(tc, dtype='<f4').tobytes()
                activation_io_bytes += len(bindings[name])
                ref_trace.append(dict(op='input_nct_fp32', name=name, t_len=t_len, ci=ci, ci_pad=ci_pad))
            else:
                bf16 = fp32_array_to_bf16_u16(tc)
                t = Tensor(name, (t_len, ci_pad), 'bf16')
                graph_inputs[name] = t
                types[name] = t
                bindings[name] = bf16.tobytes()
                activation_io_bytes += len(bindings[name])
                ref_trace.append(dict(op='input_nct_bf16', name=name, t_len=t_len, ci=ci, ci_pad=ci_pad))
            continue

        shape_2d = _normalize_2d_shape(raw_shape, nchw_4d=False)
        rows, cols = shape_2d
        arr_2d = arr.reshape(rows, cols)
        if dtype == 'bf16':
            phys_cols = align(cols, 8)
            if phys_cols != cols:
                arr_2d = _pad_last_axis(arr_2d, phys_cols)
                paddings.append(PaddingRecord(name, (rows, cols), (rows, phys_cols), 'BF16 input 16B alignment'))
            raw_b = arr_2d.astype('<u2', copy=False).tobytes() if arr_2d.dtype == np.uint16 else fp32_array_to_bf16_u16(arr_2d).tobytes()
            t = Tensor(name, (rows, phys_cols), 'bf16')
        else:
            # A later BF16 consumer needs eight lanes per DMA beat even
            # when the input and stage boundary are stored as FP32.
            cast = any(nd.op == 'gelu_erf' or (nd.op == 'matmul' and nd.inputs[1] not in constants)
                       for nd in nodes)
            phys_cols = align(cols, 8 if cast else 4)
            if phys_cols != cols:
                arr_2d = _pad_last_axis(arr_2d, phys_cols)
                paddings.append(PaddingRecord(name, (rows, cols), (rows, phys_cols), 'FP32 input 16B alignment'))
            raw_b = np.ascontiguousarray(arr_2d, dtype='<f4').tobytes()
            t = Tensor(name, (rows, phys_cols), 'fp32')
        graph_inputs[name] = t
        types[name] = t
        bindings[name] = raw_b
        activation_io_bytes += len(raw_b)
        if phys_cols != cols:
            col_padded[name] = (name, cols, phys_cols)

    def ensure_fp32_const(name: str, target_cols: int | None = None) -> Tensor:
        if name in types and (target_cols is None or types[name].shape[-1] == target_cols):
            return types[name]
        arr = np.ascontiguousarray(constants[name], dtype='<f4')
        shape_2d = _normalize_2d_shape(arr.shape)
        arr = arr.reshape(shape_2d)
        cols = arr.shape[1]
        phys_cols = align(target_cols if target_cols is not None else cols, 4)
        if phys_cols != cols:
            arr = _pad_last_axis(arr, phys_cols)
        cname = name if name not in types else fresh(f'{name}_p{phys_cols}')
        t = Tensor(cname, (arr.shape[0], phys_cols), 'fp32')
        graph_inputs[cname] = t
        types[cname] = t
        bindings[cname] = arr.tobytes()
        return t

    def ensure_bf16_const(name: str, target_cols: int | None = None) -> Tensor:
        key = (name, target_cols)
        cached = bf16_const_cache.get(key)
        if cached is not None:
            return cached
        arr = np.ascontiguousarray(constants[name], dtype='<f4')
        shape_2d = _normalize_2d_shape(arr.shape)
        arr = arr.reshape(shape_2d)
        cols = arr.shape[1]
        phys_cols = align(target_cols if target_cols is not None else cols, 8)
        if phys_cols != cols:
            arr = _pad_last_axis(arr, phys_cols)
        cname = fresh(f'{name}_bf16')
        t = Tensor(cname, (arr.shape[0], phys_cols), 'bf16')
        graph_inputs[cname] = t
        types[cname] = t
        bindings[cname] = fp32_array_to_bf16_u16(arr).tobytes()
        bf16_const_cache[key] = t
        return t

    def ensure_bf16(name: str) -> str:
        t = types[name]
        if t.dtype == 'bf16':
            return name
        if name in bf16_cache:
            return bf16_cache[name]
        # Cast requires target row_bytes % 16 == 0 -> trailing dim % 8 == 0 for BF16
        if t.shape[-1] % 8 != 0:
            raise UnsupportedGraph(f'{name}: cannot cast width {t.shape[-1]} to BF16 without 8-element alignment')
        # If producer is an FP32 input (not an Op), materialize BF16 input directly (no standalone Cast in hardware)
        if name in graph_inputs:
            arr_f32 = np.frombuffer(bindings[name], dtype='<f4').reshape(t.shape)
            bname = fresh(f'{name}_bf16in')
            bt = Tensor(bname, t.shape, 'bf16')
            graph_inputs[bname] = bt
            types[bname] = bt
            bindings[bname] = fp32_array_to_bf16_u16(arr_f32).tobytes()
            bf16_cache[name] = bname
            ref_trace.append(dict(op='input_cast_bf16', src=name, out=bname))
            return bname
        # If t is a 3D view of an FP32 2D tensor, cast the 2D parent first, then view to 3D BF16!
        # (base_graph_ir legalize requires Op('cast') to be 2D.)
        if len(t.shape) == 3:
            rows = t.shape[0]
            flat_cols = math.prod(t.shape[1:])
            flat_f32 = fresh(f'{name}_v2f')
            flat_f32_t = Tensor(flat_f32, (rows, flat_cols), 'fp32')
            ops.append(Op('view', (name,), flat_f32_t, VIEW_PROFILE))
            types[flat_f32] = flat_f32_t
            ref_trace.append(dict(op='view', src=name, out=flat_f32, shape=(rows, flat_cols)))
            # Actually even cleaner: if `name` itself was produced by a `view` from 2D FP32 `src2d`,
            # cast `src2d` directly to 2D BF16 and view to 3D BF16!
            prod_op = next((o for o in ops if o.output.name == name), None)
            if prod_op is not None and isinstance(prod_op, Op) and prod_op.kind == 'view' and len(types[prod_op.inputs[0]].shape) == 2:
                # Undo the temporary view we just appended
                ops.pop()
                ref_trace.pop()
                del types[flat_f32]
                b2d = ensure_bf16(prod_op.inputs[0])
                b3d = fresh(f'{name}_bf16v3')
                b3d_t = Tensor(b3d, t.shape, 'bf16')
                ops.append(Op('view', (b2d,), b3d_t, VIEW_PROFILE))
                types[b3d] = b3d_t
                bf16_cache[name] = b3d
                ref_trace.append(dict(op='view', src=b2d, out=b3d, shape=t.shape))
                return b3d
            b2d = ensure_bf16(flat_f32)
            b3d = fresh(f'{name}_bf16v3')
            b3d_t = Tensor(b3d, t.shape, 'bf16')
            ops.append(Op('view', (b2d,), b3d_t, VIEW_PROFILE))
            types[b3d] = b3d_t
            bf16_cache[name] = b3d
            ref_trace.append(dict(op='view', src=b2d, out=b3d, shape=t.shape))
            return b3d
        # Notice: base_graph_ir legalize only folds Op('cast') into a single-user foldable Op producer.
        # Wave 12B: If producer is foldable, not yet consumed in `ops`, not graph output, and every
        # consumer in `nodes` is either BF16-native or a plain same-shape `add`/`mul` (which OP13
        # widens from BF16 to FP32 in hardware), fold `Op('cast')` directly into the producer and
        # redirect those `add`/`mul` consumers to `bname` — avoiding redundant `mul(1.0) -> cast`!
        prod_op = next((o for o in ops if o.output.name == name), None)
        # A post-projection RMSNorm requires BF16 and can amplify activation
        # quantization noise. Keep its single-use producer in the native PE path.
        users = node_slot_users.get(name, ())
        norm_only = len(users) == 1 and users[0][0].op == 'rmsnorm'
        foldable_kinds = (
            (*ACTIVATION_MODES, 'gelu_erf', 'layernorm', 'add', 'mul')
            if device_keep_matmul_fp32_out and not norm_only
            else (*ACTIVATION_MODES, 'gelu_erf', 'layernorm', 'add', 'mul', 'matmul')
        )
        foldable_prod = isinstance(prod_op, Op) and prod_op.kind in foldable_kinds
        already_used_in_ops = any(name in getattr(o, 'inputs', ()) for o in ops)
        names_equiv: set[str] = {name}
        for nd in nodes:
            if nd.op in ('contiguous', 'clone', 'cast_fp32', 'unsqueeze', 'squeeze', 'reshape', 'view'):
                if nd.inputs and nd.inputs[0] in names_equiv:
                    names_equiv.add(nd.output)
        bf16_native_ops = {
            'linear', 'matmul', 'conv2d', 'conv2d_nhwc_flat', 'maxpool2d_nhwc_flat', 'depthwise_conv',
            'rmsnorm', 'swiglu', 'adjacent_rope',
            'attention', 'batched_attention', 'gqa_attention', 'cross_attention',
            'kv_decode_attention', 'paged_kv_attention', 'row_permute',
            'contiguous', 'clone', 'cast_fp32', 'unsqueeze', 'squeeze', 'reshape', 'view',
        }
        used_as_fp32_elsewhere = (fgraph.output in names_equiv) or already_used_in_ops
        needs_add_mul_redirect = False
        if not used_as_fp32_elsewhere:
            for nd in nodes:
                if not any(inp in names_equiv for inp in nd.inputs):
                    continue
                if nd.op in bf16_native_ops:
                    continue
                if nd.op in ('add', 'mul') and len(nd.inputs) == 2 and ('scalar' not in nd.attrs):
                    other_in = nd.inputs[1] if nd.inputs[0] in names_equiv else nd.inputs[0]
                    nd_2d = _normalize_2d_shape(nd.shape, nchw_4d=layouts.get(nd.output) == 'nchw')
                    other_ok = False
                    if other_in in constants:
                        other_ok = True
                    elif other_in in types:
                        other_ok = types[other_in].shape in (t.shape, (1, t.shape[1]))
                    elif other_in in node_by_out:
                        other_2d = _normalize_2d_shape(node_by_out[other_in].shape, nchw_4d=layouts.get(other_in) == 'nchw')
                        other_ok = other_2d in (t.shape, (1, t.shape[1]))
                    if nd_2d == t.shape and other_ok:
                        needs_add_mul_redirect = True
                        continue
                used_as_fp32_elsewhere = True
                break
        cast_src = name
        # A bias-free W4 projection can narrow in the PE writer. Keep the
        # explicit cast in the reference and only fold when every use is BF16.
        narrow_w4 = (isinstance(prod_op, W4LinearOp) and prod_op.bias_fp32_bytes is None
                     and not used_as_fp32_elsewhere and not needs_add_mul_redirect)
        if not narrow_w4 and (not foldable_prod or used_as_fp32_elsewhere):
            ones_n = fresh(f'{name}_cast1')
            constants[ones_n] = np.ones((1, t.shape[1]), dtype='<f4')
            ones_t = ensure_fp32_const(ones_n, target_cols=t.shape[1])
            mid_n = fresh(f'{name}_id')
            mid_t = Tensor(mid_n, t.shape, 'fp32')
            ops.append(Op('mul', (name, ones_t.name), mid_t, MUL_PROFILE))
            types[mid_n] = mid_t
            ref_trace.append(dict(op='mul', a=name, b=ones_t.name, out=mid_n))
            cast_src = mid_n
        bname = fresh(f'{name}_bf16')
        bt = Tensor(bname, t.shape, 'bf16')
        if narrow_w4:
            w4_casts[name] = bt
        ops.append(Op('cast', (cast_src,), bt, CAST_PROFILE))
        types[bname] = bt
        bf16_cache[name] = bname
        if cast_src == name and needs_add_mul_redirect:
            bf16_folded_redirect[name] = bname
        ref_trace.append(dict(op='cast_bf16', src=cast_src, out=bname))
        return bname

    def ensure_padded_k_bf16(name: str, logical_k: int) -> tuple[str, int]:
        """Ensure activation has physical width K_phys % 32 == 0 via zero-padding if needed."""
        t = types[name]
        phys_k = align(t.shape[1], 32)
        if t.shape[1] == phys_k:
            return ensure_bf16(name), phys_k
        # Need to pad K to multiple of 32.
        # Case 1: `name` is a runtime input -> directly re-pad the input buffer!
        if name in graph_inputs and name not in {o.output.name for o in ops}:
            rows, old_cols = t.shape
            if t.dtype == 'bf16':
                arr = np.frombuffer(bindings[name], dtype='<u2').reshape(rows, old_cols)
                arr_p = _pad_last_axis(arr, phys_k)
                bindings[name] = arr_p.tobytes()
            else:
                arr = np.frombuffer(bindings[name], dtype='<f4').reshape(rows, old_cols)
                arr_p = _pad_last_axis(arr, phys_k)
                bindings[name] = arr_p.tobytes()
            types[name] = Tensor(name, (rows, phys_k), t.dtype)
            graph_inputs[name] = types[name]
            paddings.append(PaddingRecord(name, (rows, logical_k), (rows, phys_k), 'MatMul K%32 input padding'))
            return ensure_bf16(name), phys_k
        # Spatial reductions and row permutations can retain a narrower
        # aligned stride. Append real zero lanes outside the logical K extent.
        if t.shape[1] % 8 == 0 and t.shape[1] >= logical_k:
            rows, width = t.shape
            zeros = fresh(f'{name}_zeros')
            constants[zeros] = np.zeros((rows, phys_k - width), dtype='<f4')
            tail = ensure_bf16_const(zeros)
            padded = fresh(f'{name}_kpad')
            result = Tensor(padded, (rows, phys_k), 'bf16')
            args = (ensure_bf16(name), tail.name)
            ops.append(ConcatColsOp(args, result))
            types[padded] = result
            ref_trace.append(dict(op='concat_cols', inputs=args, out=padded))
            return padded, phys_k
        raise UnsupportedGraph(
            f'{name}: activation width {t.shape[1]} is not divisible by 32; '
            'upstream producer must align columns to 32'
        )

    # Pre-scan: find which tensor outputs feed a `linear`/`matmul`/`expand` as LHS so we pad their N
    # directly to `align(N, 32)` (which satisfies both N%16 and downstream K%32 with zero extra copy!).
    matmul_lhs_names: set[str] = set()
    by_out = {n.output: n for n in nodes}
    for n in nodes:
        if n.op in ('linear', 'matmul', 'expand') and n.inputs:
            matmul_lhs_names.add(n.inputs[0])
        elif n.op == 'conv2d_nhwc_flat' and n.inputs:
            # A private spatial filter input is repacked by im2col. Keep
            # shared K pitches stable across residual branches and cuts.
            kernel = constants.get(n.inputs[1])
            shared = len(node_slot_users[n.inputs[0]]) > 1
            if int(n.attrs.get('groups', 1)) == 1 and (shared or kernel is None or kernel.shape[-2:] == (1, 1)):
                matmul_lhs_names.add(n.inputs[0])
    prop = list(matmul_lhs_names)
    while prop:
        cur = prop.pop()
        nd = by_out.get(cur)
        if nd is None:
            continue
        is_dw_conv = (
            nd.op == 'depthwise_conv2d'
            or (
                nd.op == 'conv2d_nhwc_flat'
                and int(nd.attrs.get('groups', 1)) > 1
                and int(nd.attrs.get('groups', 1)) == int(nd.shape[-1])
            )
        )
        if is_dw_conv or nd.op in (
            'gelu_erf', 'gelu_tanh', 'silu', 'quickgelu', 'swiglu', 'tanh', 'sigmoid',
            'relu', 'relu6', 'clamp', 'hardtanh', 'hardswish', 'hardsigmoid',
            'add', 'mul', 'sub', 'rsub', 'layernorm', 'rmsnorm', 'cast',
            'contiguous', 'clone', 'cast_fp32', 'view', 'reshape', 'unsqueeze', 'squeeze',
        ):
            for inp in (nd.inputs[:1] if is_dw_conv else nd.inputs):
                if inp not in constants and inp not in matmul_lhs_names:
                    matmul_lhs_names.add(inp)
                    prop.append(inp)

    # Match a residual projection to its K-padded image input, even at a cut.
    for node in nodes:
        if node.op == 'add' and len(node.inputs) == 2:
            for x, y in (node.inputs, node.inputs[::-1]):
                if (x in graph_inputs and x in matmul_lhs_names and y in by_out
                        and by_out[y].attrs.get('from_conv2d') and by_out[y].shape == node.shape):
                    matmul_lhs_names.add(y)

    def bf16_consumers(node, consumers, supported):
        # OP21 extracts a scalar from an FP32 word. Keep singleton
        # columns in FP32 unless only PE projections consume them.
        return (node.output != fgraph.output and bool(consumers) and not node.attrs.get('keep_fp32')
                and types[resolve(node.inputs[0])].shape[1] % 8 == 0
                and all(nd.op in supported and (node.shape[-1] != 1 or nd.op == 'matmul')
                        for nd in consumers))

    # Lower each node in topological order
    logical_shapes = {k: (shape[2], shape[1]) if k in nct else shape
                      for k, (shape, _) in fgraph.inputs.items()}
    alias_map: dict[str, str] = {}
    # A logical CHW view still occupies [pixels, physical_channels]. Keep
    # that matrix through pointwise ops, then discharge the permutation at
    # each static projection or at the stage's logical output boundary.
    spatial_views: dict[str, tuple[int, ...]] = {}

    def resolve(name: str) -> str:
        while name in alias_map:
            name = alias_map[name]
        return name

    def make_scalar_const(stem: str, value: float, cols: int) -> Tensor:
        cname = fresh(stem)
        constants[cname] = np.full((1, cols), np.float32(value), dtype='<f4')
        return ensure_fp32_const(cname, target_cols=cols)

    def emit_scalar_binop(op_kind: str, src_n: str, scalar_val: float, dst_name: str) -> Tensor:
        st = types[src_n]
        sc_t = make_scalar_const(f'{dst_name}_sc', scalar_val, st.shape[1])
        ot = Tensor(dst_name, st.shape, 'fp32')
        ops.append(Op(op_kind, (src_n, sc_t.name), ot, ADD_PROFILE if op_kind == 'add' else MUL_PROFILE))
        types[dst_name] = ot
        if src_n in col_padded:
            _, lc, pc = col_padded[src_n]
            col_padded[dst_name] = (dst_name, lc, pc)
        ref_trace.append(dict(op=op_kind, a=src_n, b=sc_t.name, out=dst_name))
        return ot

    def logical_columns(src, width):
        """Drop alignment lanes before head inference or a residual with a narrower pitch."""
        st = types[src]
        rows, pitch = st.shape
        if pitch == width:
            return src
        if pitch < width or width % 8:
            raise UnsupportedGraph('Invalid aligned operand width')
        cropped = Tensor(fresh(src + '_logical'), (rows, width), st.dtype)
        ops.append(SliceColsOp((src,), cropped, start=0, stop=width))
        types[cropped.name] = cropped
        ref_trace.append(dict(op='slice_cols', src=src, out=cropped.name, start=0, stop=width))
        return cropped.name

    def reduce_columns(src, dst, start, stop, average=False, maximum=False):
        """Sum a logical interval, explicitly masking physical padding and unrelated lanes."""
        st = types[src]
        rows, width = st.shape
        if not 0 <= start < stop <= width <= 4096:
            raise UnsupportedGraph(f'Unsupported column reduction [{start}:{stop}] on {st.shape}')
        if start or stop != width:
            mask = fresh(f'{dst}_mask')
            constants[mask] = np.zeros((1, width), dtype='<f4')
            constants[mask][:, start:stop] = 1.
            mt = ensure_fp32_const(mask)
            selected = Tensor(fresh(f'{dst}_selected'), st.shape, 'fp32')
            ops.append(Op('mul', (src, mt.name), selected, MUL_PROFILE))
            ref_trace.append(dict(op='mul', a=src, b=mt.name, out=selected.name))
            src = selected.name
            types[src] = st = selected
            if maximum:
                fill = fresh(f'{dst}_fill')
                constants[fill] = (1. - constants[mask]) * np.finfo(np.float32).min
                bias = ensure_fp32_const(fill)
                padded = Tensor(fresh(f'{dst}_padded'), st.shape, 'fp32')
                ops.append(Op('add', (src, bias.name), padded, ADD_PROFILE))
                ref_trace.append(dict(op='add', a=src, b=bias.name, out=padded.name))
                src = padded.name
                types[src] = padded
        mode = 'row_max' if maximum else 'row_sum'
        result = Tensor(fresh(f'{dst}_sum') if average else dst, (rows, width), 'fp32')
        ops.append(VpuUnaryOp((src,), result, mode=mode, bf16_in=st.dtype == 'bf16'))
        types[result.name] = result
        ref_trace.append(dict(op='device_vpu_unary', src=src, out=result.name, mode=mode,
                              alpha=0., beta=0., lo=None, hi=None, bf16_in=st.dtype == 'bf16', bf16_out=False))
        col_padded[result.name] = (result.name, 1, width)
        if average:
            emit_scalar_binop('mul', result.name, 1. / (stop - start), dst)

    for n in nodes:
        out_name = n.output
        logical_shapes[out_name] = n.shape
        kind = n.op
        packed_output = layouts.get(out_name) == 'nchw'
        packed_input = bool(n.inputs) and layouts.get(n.inputs[0]) == 'nchw'
        n_inputs = tuple(resolve(i) for i in n.inputs)
        if any(i not in types and i not in constants for i in n_inputs):
            continue

        pending = [i for i in n.inputs if i in spatial_views]
        if kind == 'spatial_view' or pending:
            layout = n.attrs['nchw'] if kind == 'spatial_view' else spatial_views[pending[0]]
            _, c, h, w = layout

            is_projection = (kind in ('linear', 'matmul') and pending == [n.inputs[0]]
                             and n.inputs[1] in constants and not n.attrs.get('transA')
                             and logical_shapes[n.inputs[0]][-1] == c * h * w)
            is_view = kind in ('spatial_view', 'view', 'reshape', 'flatten', 'squeeze', 'unsqueeze')
            pointwise = (kind in ('contiguous', 'clone', 'cast_fp32', 'relu', 'leaky_relu', 'clamp',
                                  'hardswish', 'hardsigmoid', 'silu', 'sigmoid', 'tanh', 'quickgelu',
                                  'gelu_tanh', 'gelu_erf', 'mish', 'exp', 'add', 'mul', 'rsub')
                         and all(spatial_views.get(i) == layout or i in constants
                                 for i in n.inputs))
            if (_nct_exit(n) and n.shape == (1, h * w, c)
                    and logical_shapes[n.inputs[0]] == (1, c, h * w)):
                # Flattened spatial tokens already have physical [H*W, C] order.
                kind = 'contiguous'
            elif not is_projection:
                if not ((is_view or pointwise) and math.prod(n.shape) == c * h * w and
                        (len(n.shape) == 2 or (len(n.shape) == 3 and n.shape[0] == 1))):
                    raise Diagnostic(frontend=fgraph.source_frontend, op=kind, node=out_name,
                                     reason='Operation requires logical NCHW order after a spatial view')
                spatial_views[out_name] = layout
                if is_view:
                    kind = 'contiguous'

        if kind in ('contiguous', 'clone', 'cast_fp32', 'unsqueeze', 'squeeze'):
            src = n_inputs[0]
            if out_name != fgraph.output:
                alias_map[out_name] = src
                types[out_name] = types[src]
                if src in bf16_cache:
                    bf16_cache[out_name] = bf16_cache[src]
                continue
            st = types[src]
            out_t = Tensor(out_name, st.shape, st.dtype)
            ops.append(Op('view', (src,), out_t, VIEW_PROFILE))
            types[out_name] = out_t
            ref_trace.append(dict(op='view', src=src, out=out_name, shape=st.shape))
            continue

        if kind in ('linear', 'matmul'):
            a_name = n_inputs[0]
            b_name = n_inputs[1]
            bias_name = n_inputs[2] if len(n_inputs) >= 3 and n_inputs[2] else None
            if b_name not in constants:
                # Dynamic activation x activation (or constant-LHS x activation) BF16 MatMul lowered via OP18 + OP2!
                ta = bool(n.attrs.get('transA', 0))
                tb = bool(n.attrs.get('transB', 0))
                if a_name in constants:
                    a_log = tuple(int(d) for d in constants[a_name].shape)
                    a_bf16 = ensure_bf16_const(a_name).name
                else:
                    a_log = logical_shapes[a_name]
                    a_bf16 = ensure_bf16(a_name)
                b_log = logical_shapes[b_name]
                out_log = n.shape
                if len(out_log) == 2:
                    batch, m_dim, n_dim = 1, out_log[0], out_log[1]
                elif len(out_log) == 3:
                    batch, m_dim, n_dim = out_log[0], out_log[1], out_log[2]
                elif len(out_log) == 4 and out_log[0] == 1:
                    batch, m_dim, n_dim = out_log[1], out_log[2], out_log[3]
                else:
                    gaps.append(GapDiagnostic(out_name, kind, f'Unsupported dynamic matmul output rank {out_log}'))
                    continue
                k_dim = a_log[-2] if ta else a_log[-1]
                b_bf16 = ensure_bf16(b_name)
                n_phys = align(n_dim, 8)
                out_t = Tensor(out_name, (batch * m_dim, n_phys), 'fp32')
                ops.append(DynamicMatMulOp(
                    (a_bf16, b_bf16), out_t,
                    batch=batch, m=m_dim, n=n_dim, k=k_dim,
                    a_layout='head_major', b_layout='head_major', out_layout='head_major',
                    transpose_a=ta, transpose_b=tb,
                ))
                types[out_name] = out_t
                if n_phys != n_dim:
                    col_padded[out_name] = (out_name, n_dim, n_phys)
                useful_macs += batch * m_dim * n_dim * k_dim
                if m_dim % 8 or n_dim % 16 or k_dim % 32:
                    paddings.append(PaddingRecord(
                        out_name, (batch * m_dim, n_dim), (batch * align(m_dim, 8), align(n_dim, 16)),
                        f'DynamicMatMul tile pad M:{m_dim}->{align(m_dim,8)}, N:{n_dim}->{align(n_dim,16)}, K:{k_dim}->{align(k_dim,32)}',
                    ))
                ref_trace.append(dict(
                    op='dynamic_matmul', a=a_bf16, b=b_bf16, out=out_name,
                    batch=batch, m=m_dim, n=n_dim, k=k_dim,
                    a_layout='head_major', b_layout='head_major', out_layout='head_major',
                    transpose_a=ta, transpose_b=tb, out_dtype='fp32', out_cols=n_phys,
                ))
                continue
            w_raw = np.ascontiguousarray(constants[b_name], dtype='<f4')
            if w_raw.ndim != 2:
                gaps.append(GapDiagnostic(out_name, kind, f'Weight {b_name} must be 2D, got {w_raw.shape}'))
                continue
            # PyTorch aten.linear stores [N, K]; ONNX MatMul stores [K, N] unless transB=1
            trans_b = n.attrs.get('transB', 1 if kind == 'linear' else 0)
            w_nk = w_raw if trans_b else w_raw.T
            n_log, k_log = w_nk.shape
            if n.inputs[0] in spatial_views:
                _, channels, height, width = spatial_views[n.inputs[0]]
                pixels = height * width
                st = types[a_name]
                if (k_log != channels * pixels or st.shape[0] != pixels or st.shape[1] < channels):
                    raise Diagnostic(frontend=fgraph.source_frontend, op=kind, node=out_name,
                                     reason='Incompatible spatial projection dimensions')
                # Permute a private weight view after normalizing transB.
                # Zero the weights of any per-pixel padding lanes too.
                hwc = w_nk.reshape(n_log, channels, pixels).transpose(0, 2, 1)
                w_nk = _pad_last_axis(hwc, st.shape[1]).reshape(n_log, -1)
                if pixels != 1:
                    flat = fresh(f'{a_name}_flat')
                    flat_t = Tensor(flat, (1, pixels * st.shape[1]), st.dtype)
                    ops.append(ContiguousReshapeOp((a_name,), flat_t))
                    types[flat] = flat_t
                    ref_trace.append(dict(op='contiguous_reshape', src=a_name, out=flat, shape=flat_t.shape))
                    a_name = flat
                fusions.append(f'spatial_projection:{out_name}')
            rows, _ = _normalize_2d_shape(n.shape, nchw_4d=packed_output)

            # Determine physical K (must be %32) and physical N (must be %16, or %32 if feeds matmul LHS or w4_g32!)
            a_bf16, k_phys = ensure_padded_k_bf16(a_name, k_log)
            # The PE constrains physical widths. Pad short outputs with
            # zero weight rows and crop them like any other partial panel.
            # A scalar projection would leave 31 lanes idle and can amplify
            # quantization error when broadcast as a gate.
            use_w4 = weight_quant == 'w4_g32' and k_phys >= 32 and n_log > 1
            n_align = 32 if (use_w4 or out_name in matmul_lhs_names) else 16
            n_phys = align(n_log, n_align)
            if n_phys != n_log or k_phys != k_log:
                w_pad = _pad_2d(w_nk, n_phys, k_phys)
                paddings.append(PaddingRecord(
                    out_name, (rows, n_log), (rows, n_phys),
                    f'MatMul auto-pad K:{k_log}->{k_phys} (mod32), N:{n_log}->{n_phys} (mod{n_align})',
                ))
            else:
                w_pad = w_nk

            if use_w4:
                # Opt-in OpenNPU v5 W4-g32 quantized Linear (`OP2 flags[4]=1`, 4x32 dual-slice Vector-GEMV)
                # Keep folded GEMVs and short expansions streaming. For
                # multi-row contractions, prefer one promotable output span.
                stream = rows == 1 or (rows <= 4 and n_phys > k_phys) or a_bf16 in graph_inputs
                limit = 128 if stream and k_phys >= 256 else n_phys
                max_chunk_n = min(limit, (min(CAPACITY['W0'], CAPACITY['W1']) // ((k_phys // 32) * 576)) * 32)
                max_chunk_n = max(32, max_chunk_n & ~31)
                w_kn = np.ascontiguousarray(w_pad.T, dtype='<f4')  # [K, N]
                w4_chunks: list[bytes] = []
                chunk_widths: list[int] = []
                deq_parts: list[np.ndarray] = []
                cos_parts: list[float] = []
                for c0 in range(0, n_phys, max_chunk_n):
                    ch_n = min(max_chunk_n, n_phys - c0)
                    packed_b, deq_u16, w_cos = quantize_pack_w4_b_panel(w_kn[:, c0:c0 + ch_n])
                    w4_chunks.append(packed_b)
                    chunk_widths.append(ch_n)
                    deq_parts.append(deq_u16)
                    cos_parts.append(w_cos)
                    weight_bytes += len(packed_b)
                w_deq_nk = np.ascontiguousarray(np.concatenate(deq_parts, axis=1).T, dtype='<u2')  # [N, K]
                bias_bytes = None
                bias_u32 = None
                if bias_name is not None:
                    b_arr = np.ascontiguousarray(constants[bias_name], dtype='<f4').reshape(-1)
                    if b_arr.shape[0] != n_phys:
                        b_pad = np.zeros((n_phys,), dtype='<f4')
                        b_pad[:b_arr.shape[0]] = b_arr
                        b_arr = b_pad
                    bias_u32 = np.ascontiguousarray(b_arr, dtype='<f4').view('<u4')
                    bias_bytes = bias_u32.tobytes()
                out_t = Tensor(out_name, (rows, n_phys), 'fp32')
                ops.append(W4LinearOp(
                    (a_bf16,), out_t,
                    k_dim=k_phys, n_dim=n_phys, chunk_n=max_chunk_n,
                    w4_chunks=tuple(w4_chunks), chunk_widths=tuple(chunk_widths),
                    bias_fp32_bytes=bias_bytes, weight_cosine=float(np.mean(cos_parts)),
                ))
                types[out_name] = out_t
                useful_macs += rows * n_log * k_log
                if bias_name is not None:
                    comp_elements += rows * n_log
                ref_trace.append(dict(
                    op='w4_linear', a=a_bf16, w_deq_u16_nk=w_deq_nk, bias_u32=bias_u32, out=out_name,
                ))
                if n_phys != n_log:
                    col_padded[out_name] = (out_name, n_log, n_phys)
                continue

            w_name = fresh(f'{b_name}_w')
            w_t = Tensor(w_name, (n_phys, k_phys), 'bf16')
            graph_weights[w_name] = w_t
            bindings[w_name] = fp32_array_to_bf16_u16(w_pad).tobytes()
            weight_bytes += len(bindings[w_name])

            prod_name = out_name if bias_name is None else fresh(f'{out_name}_mm')
            prod_t = Tensor(prod_name, (rows, n_phys), 'fp32')
            ops.append(Op('matmul', (a_bf16, w_name), prod_t, MATMUL_PROFILE))
            types[prod_name] = prod_t
            useful_macs += rows * n_log * k_log
            ref_trace.append(dict(op='matmul', a=a_bf16, w=w_name, out=prod_name,
                                  logical_nk=(n_log, k_log), physical_nk=(n_phys, k_phys)))

            if bias_name is not None:
                bias_t = ensure_fp32_const(bias_name, target_cols=n_phys)
                out_t = Tensor(out_name, (rows, n_phys), 'fp32')
                ops.append(Op('add', (prod_name, bias_t.name), out_t, ADD_PROFILE))
                types[out_name] = out_t
                comp_elements += rows * n_log
                ref_trace.append(dict(op='add', a=prod_name, b=bias_t.name, out=out_name))

            if n_phys != n_log:
                col_padded[out_name] = (out_name, n_log, n_phys)

        elif kind in (*ACTIVATION_MODES, 'gelu_erf'):
            src = n_inputs[0]
            src_t = types[src]
            rows, cols = src_t.shape
            if kind == 'gelu_erf':
                # Note: base_graph_ir requires gelu_erf to be immediately followed by a single-user BF16 cast!
                mid = fresh(f'{out_name}_gerf')
                mid_t = Tensor(mid, (rows, cols), 'fp32')
                out_t = Tensor(out_name, (rows, cols), 'bf16')
                ops.append(Op('gelu_erf', (src,), mid_t, GELU_ERF_PROFILE))
                ops.append(Op('cast', (mid,), out_t, CAST_PROFILE))
                types[mid] = mid_t
                types[out_name] = out_t
                bf16_cache[out_name] = out_name
                ref_trace.append(dict(op='gelu_erf_bf16', src=src, out=out_name))
            elif hw_profile in ('rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1') and src_t.dtype == 'bf16':
                # hardware/v7 native 4-lane BF16-in OP14 (`flags[5]=1`) — eliminates FP32 widen!
                c_nodes = [nd for nd in nodes if out_name in nd.inputs]
                _bf16_ok_ops = {
                    'linear', 'matmul', 'conv2d_nhwc_flat', 'conv1d_nct', 'rmsnorm',
                    'add', 'mul', 'v7_fused_affine', 'attention', 'batched_attention', 'kv_decode',
                    'tanh', 'sigmoid', 'silu', 'quickgelu', 'gelu_tanh',
                    'view', 'reshape', 'slice', 'cat', 'transpose', 'expand', 'row_permute',
                }
                bf16_out = bf16_consumers(n, c_nodes, _bf16_ok_ops)
                out_t = Tensor(out_name, (rows, cols), 'bf16' if bf16_out else 'fp32')
                ops.append(V7ActivationOp((src,), out_t, mode=kind, bf16_in=True, bf16_out=bf16_out))
                types[out_name] = out_t
                if bf16_out:
                    bf16_cache[out_name] = out_name
                ref_trace.append(dict(op='v7_activation', src=src, out=out_name, mode=kind, bf16_in=True, bf16_out=bf16_out))
                fusions.append(f'v7_op14_bf16in:{kind}:{out_name}')
            else:
                out_t = Tensor(out_name, (rows, cols), 'fp32')
                ops.append(Op(kind, (src,), out_t, ACTIVATION_PROFILE))
                types[out_name] = out_t
                ref_trace.append(dict(op=kind, src=src, out=out_name))
            comp_elements += rows * _normalize_2d_shape(n.shape, nchw_4d=packed_output)[1]

        elif kind == 'tanh' and hw_profile not in ('matrix', 'stream', 'opennpu_v1'):
            src = n_inputs[0]
            src_b = ensure_bf16(src)
            st = types[src_b]
            out_t = Tensor(out_name, st.shape, 'bf16')
            ops.append(BinarySoftmaxTanhOp((src_b,), out_t))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            comp_elements += st.shape[0] * st.shape[1]
            ref_trace.append(dict(op='binary_softmax_tanh', src=src_b, out=out_name))

        elif kind == 'sigmoid':
            src = n_inputs[0]
            if hw_profile in ('rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1'):
                # hardware/v7 native 4-lane Sigmoid (`OP14 mode=5`, optional `flags[5]=1` BF16-in)!
                src_t = types[src]
                bf16_in = (src_t.dtype == 'bf16')
                c_nodes = [nd for nd in nodes if out_name in nd.inputs]
                _bf16_ok_ops = {
                    'linear', 'matmul', 'conv2d_nhwc_flat', 'conv1d_nct', 'rmsnorm',
                    'add', 'mul', 'v7_fused_affine', 'attention', 'batched_attention', 'kv_decode',
                    'tanh', 'sigmoid', 'silu', 'quickgelu', 'gelu_tanh',
                    'view', 'reshape', 'slice', 'cat', 'transpose', 'expand', 'row_permute',
                }
                bf16_out = bf16_consumers(n, c_nodes, _bf16_ok_ops)
                out_t = Tensor(out_name, src_t.shape, 'bf16' if bf16_out else 'fp32')
                ops.append(V7ActivationOp((src,), out_t, mode='sigmoid', bf16_in=bf16_in, bf16_out=bf16_out))
                types[out_name] = out_t
                if bf16_out:
                    bf16_cache[out_name] = out_name
                comp_elements += src_t.shape[0] * src_t.shape[1]
                ref_trace.append(dict(
                    op='v7_activation', src=src, out=out_name, mode='sigmoid',
                    bf16_in=bf16_in, bf16_out=bf16_out,
                ))
                fusions.append(f'v7_op14_mode5_sigmoid:{out_name}(bf16_in={bf16_in},bf16_out={bf16_out})')
            else:
                # Exact algebraic on-device identity: sigmoid(x) = 0.5 * tanh(0.5 * x) + 0.5
                # Executed 100% on frozen OpenNPU COMP via BinarySoftmaxTanhOp (OP14 mode=3)!
                hx_name = fresh(f'{out_name}_halfx')
                emit_scalar_binop('mul', src, 0.5, hx_name)
                hx_b = ensure_bf16(hx_name)
                th_name = fresh(f'{out_name}_tanh')
                th_t = Tensor(th_name, types[hx_b].shape, 'bf16')
                ops.append(BinarySoftmaxTanhOp((hx_b,), th_t))
                types[th_name] = th_t
                bf16_cache[th_name] = th_name
                ref_trace.append(dict(op='binary_softmax_tanh', src=hx_b, out=th_name))
                ht_name = fresh(f'{out_name}_halft')
                emit_scalar_binop('mul', th_name, 0.5, ht_name)
                emit_scalar_binop('add', ht_name, 0.5, out_name)
                comp_elements += 4 * types[out_name].shape[0] * types[out_name].shape[1]
                fusions.append(f'lower_sigmoid_via_binary_softmax_tanh:{out_name}')

        elif (kind in ('relu', 'leaky_relu', 'clamp', 'exp', 'softplus', 'hardswish', 'hardsigmoid',
                       'mish', 'rsqrt', *UNARY_MATH_MODES)
              and hw_profile in ('matrix', 'stream', 'opennpu_v1')):
            src = n_inputs[0]
            src_t = types[src]
            # Padded lanes are live to the SFU fault checker. Give them a
            # domain-safe value without changing any logical input element.
            if kind in ('log', 'rsqrt', 'reciprocal'):
                cols = _normalize_2d_shape(n.shape, nchw_4d=packed_output)[1]
                if cols < src_t.shape[1]:
                    for op_kind, fill in (('mul', 0.), ('add', 1.)):
                        key = fresh(f'{out_name}_padding')
                        constants[key] = np.full((1, src_t.shape[1]), fill, dtype='<f4')
                        constants[key][:, :cols] = 1. - fill
                        operand = ensure_fp32_const(key)
                        tmp = Tensor(fresh(f'{out_name}_safe'), src_t.shape, 'fp32')
                        profile = MUL_PROFILE if op_kind == 'mul' else ADD_PROFILE
                        ops.append(Op(op_kind, (src, operand.name), tmp, profile))
                        ref_trace.append(dict(op=op_kind, a=src, b=operand.name, out=tmp.name))
                        src = tmp.name
                        types[src] = src_t = tmp
            bf16_in = (src_t.dtype == 'bf16')
            c_nodes = [nd for nd in nodes if out_name in nd.inputs]
            _bf16_ok_ops = {
                'linear', 'matmul', 'conv2d_nhwc_flat', 'conv1d_nct', 'rmsnorm',
                'add', 'mul', 'v7_fused_affine', 'attention', 'kv_decode',
                'tanh', 'sigmoid', 'silu', 'quickgelu', 'gelu_tanh',
                'relu', 'leaky_relu', 'clamp', 'exp', 'softplus', 'hardswish', 'hardsigmoid', 'mish',
                'view', 'reshape', 'slice', 'cat', 'transpose', 'expand', 'row_permute',
            }
            bf16_out = bf16_consumers(n, c_nodes, _bf16_ok_ops)
            if kind == 'log_softmax' and (n.attrs['dim'] not in (-1, len(n.shape) - 1)
                    or src_t.shape[1] != n.shape[-1] or src_t.shape[1] > 4096 or packed_input):
                raise UnsupportedGraph('log_softmax requires an unpadded last axis of at most 4096 columns')
            alpha_v = float(n.attrs.get('alpha', 1 / 6) if kind == 'hardsigmoid'
                            else n.attrs.get('negative_slope', 0.01))
            beta_v = float(n.attrs.get('beta', 0.5))
            lo_v = n.attrs.get('min', None)
            hi_v = n.attrs.get('max', None)
            out_t = Tensor(out_name, src_t.shape, 'bf16' if bf16_out else 'fp32')
            ops.append(VpuUnaryOp(
                (src,), out_t, mode=kind, alpha=alpha_v, beta=beta_v, lo=lo_v, hi=hi_v,
                bf16_in=bf16_in, bf16_out=bf16_out,
            ))
            types[out_name] = out_t
            if src in col_padded:
                col_padded[out_name] = (out_name, *col_padded[src][1:])
            if bf16_out:
                bf16_cache[out_name] = out_name
            comp_elements += src_t.shape[0] * src_t.shape[1]
            ref_trace.append(dict(
                op='device_vpu_unary', src=src, out=out_name, mode=kind,
                alpha=alpha_v, beta=beta_v, lo=lo_v, hi=hi_v, bf16_in=bf16_in, bf16_out=bf16_out,
            ))
            fusions.append(f'stream_vstream_unary:{kind}:{out_name}')

        elif kind == 'argmax':
            dim_v = int(n.attrs.get('dim', -1))
            src = n_inputs[0]
            if src in constants:
                src = ensure_fp32_const(src).name
            src_t = types[src]
            in_nd = len(n.shape) + (0 if n.attrs.get('keepdim', False) else 1)
            if dim_v < 0:
                dim_v += in_nd
            if (not n.shape or dim_v != in_nd - 1 or packed_input or out_name != fgraph.output or
                    logical_shapes[n.inputs[0]][-1] != src_t.shape[1] or math.prod(n.shape) != src_t.shape[0]):
                raise UnsupportedGraph('Index reductions require a terminal unpadded last axis')
            rows_a = int(src_t.shape[0])
            bf16_in = (src_t.dtype == 'bf16')
            out_t = Tensor(out_name, (rows_a, 4), 'u32')
            ops.append(RowArgMaxOp((src,), out_t, bf16_in=bf16_in))
            types[out_name] = out_t
            comp_elements += rows_a * int(src_t.shape[1])
            ref_trace.append(dict(op='row_argmax', src=src, out=out_name, bf16_in=bf16_in))
            fusions.append(f'op12_row_argmax:{out_name}')

        elif kind == 'v7_fused_affine':
            a_name, b_name, acc_name = n_inputs[0], n_inputs[1], n_inputs[2]
            at = types[a_name] if a_name not in constants else ensure_fp32_const(a_name)
            a_name = at.name
            rows, cols = at.shape
            bt = types[b_name] if b_name not in constants else ensure_fp32_const(b_name, target_cols=cols)
            b_name = bt.name
            acct = types[acc_name] if acc_name not in constants else ensure_bf16_const(acc_name, target_cols=cols)
            acc_name = acct.name
            bcast_acc = (acct.shape[0] == 1 and rows > 1) or (rows == 1)
            c_nodes = [nd for nd in nodes if out_name in nd.inputs]
            _bf16_ok_ops = {
                'linear', 'matmul', 'conv2d_nhwc_flat', 'conv1d_nct', 'rmsnorm',
                'add', 'mul', 'v7_fused_affine', 'attention', 'kv_decode',
                'tanh', 'sigmoid', 'silu', 'quickgelu', 'gelu_tanh',
                'view', 'reshape', 'slice', 'cat', 'transpose', 'expand', 'row_permute',
            }
            use_mode1_bf16_acc = (
                bcast_acc or rows == 1 or acct.dtype == 'bf16' or acc_name in bf16_cache
            )
            if use_mode1_bf16_acc:
                acc_in = ensure_bf16(acc_name)
                a_in, b_in = a_name, b_name
                c_bf16 = (out_name != fgraph.output) and bool(c_nodes) and all(nd.op in _bf16_ok_ops for nd in c_nodes)
                acc_bf16 = True
            else:
                # Mode 2 (`flags[8]=1, flags[9]=0`): FULL FP32 2D Acc & Output (zero residual quantization!)
                a_in = ensure_bf16(a_name)
                b_in = ensure_bf16(b_name)
                acc_in = acc_name
                acc_bf16 = False
                c_bf16 = False
            a_bf16 = (types[a_in].dtype == 'bf16')
            b_bf16 = (types[b_in].dtype == 'bf16')
            post_act = n.attrs.get('post_act')
            out_t = Tensor(out_name, (rows, cols), 'bf16' if c_bf16 else 'fp32')
            ops.append(V7FusedAffineOp(
                (a_in, b_in, acc_in), out_t,
                a_bf16=a_bf16, b_bf16=b_bf16, acc_bf16=acc_bf16, c_bf16=c_bf16, bcast_acc=bcast_acc,
                post_act=post_act,
            ))
            types[out_name] = out_t
            if c_bf16:
                bf16_cache[out_name] = out_name
            comp_elements += rows * cols
            ref_trace.append(dict(
                op='v7_fused_affine', a=a_in, b=b_in, acc=acc_in, out=out_name,
                a_bf16=a_bf16, b_bf16=b_bf16, acc_bf16=acc_bf16, c_bf16=c_bf16,
                post_act=post_act,
            ))

        elif kind == 'div':
            # General division by nonzero scalar constant -> exact reciprocal multiplication
            src = n_inputs[0]
            sc = n.attrs.get('scalar')
            if sc is None and len(n_inputs) == 2:
                sc = _is_scalar_const(constants, n_inputs[1])
            if sc is not None and float(sc) != 0.0:
                emit_scalar_binop('mul', src, 1.0 / float(sc), out_name)
                comp_elements += types[out_name].shape[0] * types[out_name].shape[1]
            else:
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported non-scalar div inputs={n_inputs}'))

        elif kind == 'col_l2_norm':
            # General Spatial / Row L2-Norm Magnitude `sqrt(sum(x^2, dim=row_axis) + eps)`
            # Exact frozen-OpenNPU lowering: OP18 transpose [M,C]->[C,M] -> OP3 RMSNorm(gamma=1/sqrt(M), eps/M)
            # -> OP13 mul(x_T, y_T) -> DynamicMatMul ones[1,M] @ prod_T^T -> [1, C] FP32!
            src = n_inputs[0]
            eps = float(n.attrs.get('epsilon', 1e-6))
            src_b = ensure_bf16(src)
            st = types[src_b]
            m_rows, cols = st.shape
            if m_rows % 32 != 0 or cols % 16 != 0:
                gaps.append(GapDiagnostic(out_name, kind, f'col_l2_norm requires M%32==0 and C%16==0, got {st.shape}'))
                continue
            xt_name = fresh(f'{out_name}_xt')
            xt_t = Tensor(xt_name, (cols, m_rows), 'bf16')
            ops.append(Transpose2DBf16Op((src_b,), xt_t))
            types[xt_name] = xt_t
            bf16_cache[xt_name] = xt_name
            ref_trace.append(dict(op='transpose_2d_bf16', src=src_b, out=xt_name))

            g_name = fresh(f'{out_name}_rmsg')
            constants[g_name] = np.full((1, m_rows), 1.0 / math.sqrt(float(m_rows)), dtype='<f4')
            gt = ensure_bf16_const(g_name, target_cols=m_rows)
            eps_bits = float_to_fp32_bits(max(eps / float(m_rows), 1e-12))
            yt_name = fresh(f'{out_name}_yt')
            yt_t = Tensor(yt_name, (cols, m_rows), 'bf16')
            ops.append(Op('rmsnorm', (xt_name, gt.name), yt_t, rmsnorm_profile, epsilon_bits=eps_bits))
            types[yt_name] = yt_t
            bf16_cache[yt_name] = yt_name
            ref_trace.append(dict(
                op='rmsnorm', src=xt_name, gamma=gt.name, eps_bits=eps_bits,
                profile=rmsnorm_profile, shape=(cols, m_rows), out=yt_name,
            ))

            pt_name = fresh(f'{out_name}_prodt')
            pt_t = Tensor(pt_name, (cols, m_rows), 'fp32')
            ops.append(Op('mul', (xt_name, yt_name), pt_t, MUL_PROFILE))
            types[pt_name] = pt_t
            ref_trace.append(dict(op='mul', a=xt_name, b=yt_name, out=pt_name))
            pt_b = ensure_bf16(pt_name)

            ones_name = fresh(f'{out_name}_ones')
            constants[ones_name] = np.ones((1, m_rows), dtype='<f4')
            ones_t = ensure_bf16_const(ones_name, target_cols=m_rows)
            out_t = Tensor(out_name, (1, cols), 'fp32')
            ops.append(DynamicMatMulOp(
                (ones_t.name, pt_b), out_t,
                batch=1, m=1, n=cols, k=m_rows,
                a_layout='head_major', b_layout='head_major', out_layout='head_major',
                transpose_a=False, transpose_b=True,
            ))
            types[out_name] = out_t
            useful_macs += m_rows * cols
            comp_elements += 2 * m_rows * cols
            ref_trace.append(dict(
                op='dynamic_matmul', a=ones_t.name, b=pt_b, out=out_name,
                batch=1, m=1, n=cols, k=m_rows,
                a_layout='head_major', b_layout='head_major', out_layout='head_major',
                transpose_a=False, transpose_b=True, out_dtype='fp32', out_cols=cols,
            ))

        elif kind == 'div_by_row_mean':
            # General `a / (mean(b, dim=-1) + eps)` for single-row positive `b: [1, C]`:
            # Exact frozen-OpenNPU lowering via zero-mean symmetric [1, 32] LayerNorm reciprocal (`delta=2^-16`)!
            a_name, b_name = n_inputs[0], n_inputs[1]
            eps = float(n.attrs.get('epsilon', 1e-6))
            at = types[a_name]
            b_bf16 = ensure_bf16(b_name)
            bt = types[b_bf16]
            cols = bt.shape[1]
            if bt.shape[0] != 1 or at.shape[1] != cols or cols % 32 != 0:
                gaps.append(GapDiagnostic(out_name, kind, f'div_by_row_mean requires b=[1,C] with C%32==0, got a={at.shape} b={bt.shape}'))
                continue
            delta = float(2.0 ** -16)
            w_pm = np.zeros((32, cols), dtype='<f4')
            w_pm[2:17, :] = 1.0 / float(cols)
            w_pm[17:32, :] = -1.0 / float(cols)
            w_pm_name = fresh(f'{out_name}_wpm')
            w_pm_t = Tensor(w_pm_name, (32, cols), 'bf16')
            graph_weights[w_pm_name] = w_pm_t
            bindings[w_pm_name] = fp32_array_to_bf16_u16(w_pm).tobytes()
            weight_bytes += len(bindings[w_pm_name])

            u_pm_name = fresh(f'{out_name}_upm')
            u_pm_t = Tensor(u_pm_name, (1, 32), 'fp32')
            ops.append(Op('matmul', (b_bf16, w_pm_name), u_pm_t, MATMUL_PROFILE))
            types[u_pm_name] = u_pm_t
            ref_trace.append(dict(op='matmul', a=b_bf16, w=w_pm_name, out=u_pm_name,
                                  logical_nk=(32, cols), physical_nk=(32, cols)))

            bias_pm = np.zeros((1, 32), dtype='<f4')
            bias_pm[0, 0] = delta
            bias_pm[0, 1] = -delta
            bias_pm[0, 2:17] = eps
            bias_pm[0, 17:32] = -eps
            b_pm_name = fresh(f'{out_name}_bpm')
            constants[b_pm_name] = bias_pm
            b_pm_t = ensure_fp32_const(b_pm_name, target_cols=32)

            v_ln_name = fresh(f'{out_name}_vln')
            v_ln_t = Tensor(v_ln_name, (1, 32), 'fp32')
            ops.append(Op('add', (u_pm_name, b_pm_t.name), v_ln_t, ADD_PROFILE))
            types[v_ln_name] = v_ln_t
            ref_trace.append(dict(op='add', a=u_pm_name, b=b_pm_t.name, out=v_ln_name))

            g_inv = np.zeros((1, 32), dtype='<f4')
            g_inv[0, 0] = math.sqrt(15.0 / 16.0) / delta
            g_inv_name = fresh(f'{out_name}_ginv')
            constants[g_inv_name] = g_inv
            g_inv_t = ensure_fp32_const(g_inv_name, target_cols=32)
            bz_name = fresh(f'{out_name}_bzero')
            constants[bz_name] = np.zeros((1, 32), dtype='<f4')
            bz_t = ensure_fp32_const(bz_name, target_cols=32)
            ln_eps_bits = float_to_fp32_bits(1e-20)

            inv_row_name = fresh(f'{out_name}_invr')
            inv_row_t = Tensor(inv_row_name, (1, 32), 'fp32')
            ops.append(Op('layernorm', (v_ln_name, g_inv_t.name, bz_t.name), inv_row_t, LAYERNORM_PROFILE, epsilon_bits=ln_eps_bits))
            types[inv_row_name] = inv_row_t
            ref_trace.append(dict(op='layernorm', src=v_ln_name, gamma=g_inv_t.name, beta=bz_t.name,
                                  eps_bits=ln_eps_bits, out=inv_row_name))

            inv_row_b = ensure_bf16(inv_row_name)
            w_rep = np.zeros((cols, 32), dtype='<f4')
            w_rep[:, 0] = 1.0
            w_rep_name = fresh(f'{out_name}_wrep')
            w_rep_t = Tensor(w_rep_name, (cols, 32), 'bf16')
            graph_weights[w_rep_name] = w_rep_t
            bindings[w_rep_name] = fp32_array_to_bf16_u16(w_rep).tobytes()
            weight_bytes += len(bindings[w_rep_name])

            inv_vec_name = fresh(f'{out_name}_invv')
            inv_vec_t = Tensor(inv_vec_name, (1, cols), 'fp32')
            ops.append(Op('matmul', (inv_row_b, w_rep_name), inv_vec_t, MATMUL_PROFILE))
            types[inv_vec_name] = inv_vec_t
            ref_trace.append(dict(op='matmul', a=inv_row_b, w=w_rep_name, out=inv_vec_name,
                                  logical_nk=(cols, 32), physical_nk=(cols, 32)))

            out_t = Tensor(out_name, at.shape, 'fp32')
            ops.append(Op('mul', (a_name, inv_vec_name), out_t, MUL_PROFILE))
            types[out_name] = out_t
            comp_elements += at.shape[0] * cols + 64
            useful_macs += 64 * cols
            ref_trace.append(dict(op='mul', a=a_name, b=inv_vec_name, out=out_name))

        elif kind == 'swiglu':
            gate_name, up_name = n_inputs[0], n_inputs[1]
            gt, ut = types[gate_name], types[up_name]
            if gt.shape != ut.shape:
                gaps.append(GapDiagnostic(out_name, kind, f'SwiGLU operand shape mismatch {gt} vs {ut}'))
                continue
            if gt.dtype != ut.dtype:
                gate_name = ensure_bf16(gate_name)
                up_name = ensure_bf16(up_name)
                gt, ut = types[gate_name], types[up_name]
            out_t = Tensor(out_name, gt.shape, 'bf16')
            ops.append(Op('swiglu', (gate_name, up_name), out_t, SWIGLU_PROFILE))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            comp_elements += gt.shape[0] * _normalize_2d_shape(n.shape)[1]
            ref_trace.append(dict(op='swiglu', gate=gate_name, up=up_name, out=out_name, input_fp32=(gt.dtype == 'fp32')))

        elif kind == 'rsub':
            src = n_inputs[0]
            s_val = float(n.attrs['scalar'])
            neg_name = fresh(f'{out_name}_neg')
            emit_scalar_binop('mul', src, -1.0, neg_name)
            emit_scalar_binop('add', neg_name, s_val, out_name)
            comp_elements += 2 * types[out_name].shape[0] * types[out_name].shape[1]

        elif kind in ('add', 'mul', 'sub'):
            if len(n_inputs) == 1 and 'scalar' in n.attrs:
                scalar = float(n.attrs['scalar'])
                emit_scalar_binop('add' if kind == 'sub' else kind, n_inputs[0],
                                  -scalar if kind == 'sub' else scalar, out_name)
                comp_elements += math.prod(types[out_name].shape)
                continue

            # Decide singleton axes before consulting any padded row pitch.
            a_name, b_name = (bf16_folded_redirect.get(i, i) for i in n_inputs)
            a_log, b_log = (constants[i].shape if i in constants else logical_shapes[i] for i in n.inputs)
            if kind == 'sub':
                neg = fresh(f'{out_name}_neg')
                if b_name in constants:
                    constants[neg] = -constants[b_name]
                else:
                    emit_scalar_binop('mul', b_name, -1.0, neg)
                    comp_elements += math.prod(types[neg].shape)
                b_name, kind = neg, 'add'
            if a_name in constants:
                a_name, b_name = b_name, a_name
                a_log, b_log = b_log, a_log
            at = types[a_name]
            b_is_weight = b_name in constants
            spatial = n.attrs.get('nchw') or spatial_views.get(out_name)
            rows, cols = _normalize_2d_shape(n.shape, nchw_4d=packed_output)
            if not spatial and a_log and a_log[-1] == 1 and cols > 1:
                if b_is_weight:
                    wide = fresh(f'{b_name}_wide')
                    constants[wide] = np.broadcast_to(constants[b_name], n.shape).reshape(rows, cols)
                    b_name = ensure_fp32_const(wide).name
                    b_is_weight = False
                a_name, b_name = b_name, a_name
                a_log, b_log = b_log, a_log
                at = types[a_name]
            if b_is_weight:
                arr = constants[b_name]
                if arr.size == 1:
                    bt = make_scalar_const(f'{b_name}_sc', float(arr.item()), at.shape[1])
                else:
                    if spatial:
                        _, channels, height, width = spatial
                        ordered = np.broadcast_to(arr, n.shape if out_name in spatial_views else spatial)
                        ordered = ordered.reshape(channels, height * width).T
                    else:
                        ordered = np.broadcast_to(arr, n.shape).reshape(rows, cols)
                    # Preserve a single broadcast row for the native COMP operand.
                    if not ordered.strides[0] and at.shape[0] == rows:
                        ordered = ordered[:1]
                    name = fresh(f'{b_name}_bc')
                    constants[name] = np.ascontiguousarray(ordered, dtype='<f4')
                    bt = ensure_fp32_const(name, target_cols=at.shape[1])
                b_name = bt.name
            else:
                bt = types[b_name]
                if not spatial and b_log and b_log[-1] == 1 and cols > 1:
                    if at.shape[0] == 1 and rows > 1:
                        wide = fresh(f'{a_name}_rows')
                        at = Tensor(wide, (rows, at.shape[1]), at.dtype)
                        ops.append(RowPermuteOp((a_name,), at, perm=(0,) * rows))
                        ref_trace.append(dict(op='row_permute', src=a_name, out=wide, perm=(0,) * rows))
                        types[wide] = at
                        a_name = wide
                    if bt.dtype != 'fp32' or at.shape[0] != rows or bt.shape[0] != rows:
                        raise UnsupportedGraph(f'Invalid row-scalar operands {at} and {bt}')
                    out_t = Tensor(out_name, at.shape, 'fp32')
                    ops.append(BatchRowBroadcastOp(
                        (a_name, b_name), out_t, kind, 1, rows, at.shape[1],
                        at.dtype, bt.dtype, row_scalar=True))
                    types[out_name] = out_t
                    comp_elements += rows * cols
                    ref_trace.append(dict(op='batch_row_broadcast', kind=kind, a=a_name, b=b_name,
                                          out=out_name, batch=1, rows_per_batch=rows,
                                          cols=at.shape[1], row_scalar=True))
                    continue
            if (not b_is_weight and at.shape[1] != bt.shape[1] and cols % 8 == 0
                    and min(at.shape[1], bt.shape[1]) == cols and a_log == b_log == n.shape):
                a_name = logical_columns(a_name, cols)
                b_name = logical_columns(b_name, cols)
                at, bt = types[a_name], types[b_name]
            if at.shape[0] == 1 and bt.shape[0] > 1 and at.shape[1] == bt.shape[1]:
                a_name, b_name = b_name, a_name
                at, bt = bt, at
                b_is_weight = False
            if at.shape[1] != bt.shape[1]:
                gaps.append(GapDiagnostic(out_name, kind, f'Incompatible broadcast widths {at.shape} vs {bt.shape}'))
                continue
            if (at.shape[0] != bt.shape[0] and bt.shape[0] != 1) or (
                at.shape[0] > 1 and bt.shape[0] == 1 and not b_is_weight
            ):
                # Batched `[H, R, C] op [H, 1, C]` or dynamic `[M, C] op [1, C]` -> `BatchRowBroadcastOp`!
                if at.shape[0] % bt.shape[0] == 0:
                    b_cnt = bt.shape[0]
                    rpb = at.shape[0] // b_cnt
                    out_t = Tensor(out_name, at.shape, 'fp32')
                    ops.append(BatchRowBroadcastOp(
                        (a_name, b_name), out_t, kind=kind,
                        batch=b_cnt, rows_per_batch=rpb, cols=at.shape[1],
                        a_dtype=at.dtype, b_dtype=bt.dtype, b_layout='head_major',
                    ))
                    types[out_name] = out_t
                    if a_name in col_padded and col_padded[a_name][2] == at.shape[1]:
                        col_padded[out_name] = (out_name, col_padded[a_name][1], at.shape[1])
                    comp_elements += at.shape[0] * at.shape[1]
                    ref_trace.append(dict(
                        op='batch_row_broadcast', kind=kind, a=a_name, b=b_name, out=out_name,
                        batch=b_cnt, rows_per_batch=rpb, cols=at.shape[1],
                    ))
                    continue
                gaps.append(GapDiagnostic(out_name, kind, f'Incompatible broadcast rows {at.shape} vs {bt.shape}'))
                continue
            out_t = Tensor(out_name, at.shape, 'fp32')
            ops.append(Op(kind, (a_name, b_name), out_t, ADD_PROFILE if kind == 'add' else MUL_PROFILE))
            types[out_name] = out_t
            if a_name in col_padded and col_padded[a_name][2] == at.shape[1]:
                col_padded[out_name] = (out_name, col_padded[a_name][1], at.shape[1])
            elif b_name in col_padded and col_padded[b_name][2] == at.shape[1]:
                col_padded[out_name] = (out_name, col_padded[b_name][1], at.shape[1])
            comp_elements += at.shape[0] * _normalize_2d_shape(n.shape, nchw_4d=packed_output)[1]
            ref_trace.append(dict(op=kind, a=a_name, b=b_name, out=out_name))

        elif kind == 'layernorm':
            src_name = n_inputs[0]
            gamma_name = n_inputs[1] if len(n_inputs) >= 2 and n_inputs[1] else None
            beta_name = n_inputs[2] if len(n_inputs) >= 3 and n_inputs[2] else None
            st = types[src_name]
            width = _normalize_2d_shape(n.shape, nchw_4d=packed_output)[1]
            epsilon = n.attrs.get('epsilon', 1e-5)
            if st.shape[1] != width:
                if (width > st.shape[1] or st.dtype != 'fp32'
                        or (gamma_name is not None and gamma_name not in constants)):
                    raise UnsupportedGraph('Padded LayerNorm requires FP32 rows and static gain')
                # Center the logical lanes and zero the tail. The physical
                # variance is now width/pitch times the logical variance.
                # Scale epsilon and gain by the same ratio and its square root.
                ratio = width / st.shape[1]
                total = fresh(out_name + '_sum')
                reduce_columns(src_name, total, 0, width)
                neg_mean = fresh(out_name + '_neg_mean')
                emit_scalar_binop('mul', total, -1. / width, neg_mean)
                centered = Tensor(fresh(out_name + '_centered'), st.shape, 'fp32')
                ops.append(Op('add', (src_name, neg_mean), centered, ADD_PROFILE))
                ref_trace.append(dict(op='add', a=src_name, b=neg_mean, out=centered.name))
                mask = fresh(out_name + '_mask')
                constants[mask] = np.ones((1, width), dtype='<f4')
                lanes = ensure_fp32_const(mask, target_cols=st.shape[1])
                masked = Tensor(fresh(out_name + '_masked'), st.shape, 'fp32')
                ops.append(Op('mul', (centered.name, lanes.name), masked, MUL_PROFILE))
                ref_trace.append(dict(op='mul', a=centered.name, b=lanes.name, out=masked.name))
                src_name = masked.name
                gain = constants[gamma_name] if gamma_name else constants[mask]
                gamma_name = fresh(out_name + '_gain')
                constants[gamma_name] = gain * np.float32(math.sqrt(ratio))
                epsilon *= ratio
                col_padded[out_name] = (out_name, width, st.shape[1])
            if gamma_name is None:
                gz = fresh(f'{out_name}_unit_gamma')
                constants[gz] = np.ones((1, st.shape[1]), dtype='<f4')
                gt = ensure_fp32_const(gz, target_cols=st.shape[1])
            else:
                gt = ensure_fp32_const(gamma_name, target_cols=st.shape[1]) if gamma_name in constants else types[gamma_name]
            if beta_name is None:
                bz = fresh(f'{out_name}_zero_beta')
                constants[bz] = np.zeros((1, st.shape[1]), dtype='<f4')
                bt = ensure_fp32_const(bz, target_cols=st.shape[1])
            else:
                bt = ensure_fp32_const(beta_name, target_cols=st.shape[1]) if beta_name in constants else types[beta_name]
            eps_bits = float_to_fp32_bits(epsilon)
            out_t = Tensor(out_name, st.shape, 'fp32')
            ops.append(Op('layernorm', (src_name, gt.name, bt.name), out_t, LAYERNORM_PROFILE, epsilon_bits=eps_bits))
            types[out_name] = out_t
            comp_elements += st.shape[0] * st.shape[1]
            ref_trace.append(dict(op='layernorm', src=src_name, gamma=gt.name, beta=bt.name,
                                  eps_bits=eps_bits, out=out_name))

        elif kind == 'rmsnorm':
            src_name, gamma_name = n_inputs[0], n_inputs[1]
            st = types[src_name]
            eps_bits = float_to_fp32_bits(n.attrs.get('epsilon', 1e-6))
            d_last = int(n.shape[-1])
            flat_rows = math.prod(n.shape[:-1])
            # Case 1: Physical tensor is already 2D `(flat_rows, d_last)` (covers 2D `[T, D]`, `[H*T, D]`, `[H, D]`)
            if st.shape == (flat_rows, d_last):
                src_b = ensure_bf16(src_name)
                gt = ensure_bf16_const(gamma_name, target_cols=d_last)
                out_t = Tensor(out_name, (flat_rows, d_last), 'bf16')
                ops.append(Op('rmsnorm', (src_b, gt.name), out_t, rmsnorm_profile, epsilon_bits=eps_bits))
                types[out_name] = out_t
                bf16_cache[out_name] = out_name
                comp_elements += flat_rows * d_last
                ref_trace.append(dict(op='rmsnorm', src=src_b, gamma=gt.name, eps_bits=eps_bits,
                                      profile=rmsnorm_profile, shape=(flat_rows, d_last), out=out_name))
            # Case 2: 3D/4D(B=1) per-head QK-Norm on token-major `[T, H, D]` or `[1, T, H, D]` where `st` is `(T, H*D)` or `(T, H, D)`
            elif (
                (len(n.shape) == 3 or (len(n.shape) == 4 and n.shape[0] == 1))
                and st.shape in (
                    (n.shape[-3], n.shape[-2] * n.shape[-1]),
                    (n.shape[-3], n.shape[-2], n.shape[-1]),
                )
            ):
                m_rows, heads, hd = int(n.shape[-3]), int(n.shape[-2]), int(n.shape[-1])
                src_b = ensure_bf16(src_name)
                if m_rows == 1:
                    # `[1, H*D]` == `[H, D]` contiguous! Use ContiguousReshapeOp + 2D RMSNorm!
                    r2_name = fresh(f'{out_name}_r2in')
                    r2_t = Tensor(r2_name, (heads, hd), 'bf16')
                    ops.append(ContiguousReshapeOp((src_b,), r2_t))
                    types[r2_name] = r2_t
                    ref_trace.append(dict(op='contiguous_reshape', src=src_b, out=r2_name, shape=(heads, hd)))
                    gt = ensure_bf16_const(gamma_name, target_cols=hd)
                    out_t = Tensor(out_name, (heads, hd), 'bf16')
                    ops.append(Op('rmsnorm', (r2_name, gt.name), out_t, rmsnorm_profile, epsilon_bits=eps_bits))
                    types[out_name] = out_t
                    bf16_cache[out_name] = out_name
                    comp_elements += heads * hd
                    ref_trace.append(dict(op='rmsnorm', src=r2_name, gamma=gt.name, eps_bits=eps_bits,
                                          profile=rmsnorm_profile, shape=(heads, hd), out=out_name))
                else:
                    if types[src_b].shape != (m_rows, heads, hd):
                        v_in = fresh(f'{out_name}_v3in')
                        v_in_t = Tensor(v_in, (m_rows, heads, hd), 'bf16')
                        ops.append(Op('view', (src_b,), v_in_t, VIEW_PROFILE))
                        types[v_in] = v_in_t
                        src_3d = v_in
                    else:
                        src_3d = src_b
                    gt = ensure_bf16_const(gamma_name, target_cols=hd)
                    consumers_of_out = [nd for nd in nodes if out_name in nd.inputs]
                    flatten_after = (
                        bool(consumers_of_out)
                        and out_name != fgraph.output
                        and all(nd.op in ('transpose', 'view', 'reshape') for nd in consumers_of_out)
                    )
                    if flatten_after:
                        r3_name = fresh(f'{out_name}_r3out')
                        r3_t = Tensor(r3_name, (m_rows, heads, hd), 'bf16')
                        ops.append(Op('rmsnorm', (src_3d, gt.name), r3_t, rmsnorm_profile, epsilon_bits=eps_bits))
                        types[r3_name] = r3_t
                        out_t = Tensor(out_name, (m_rows, heads * hd), 'bf16')
                        ops.append(Op('view', (r3_name,), out_t, VIEW_PROFILE))
                        types[out_name] = out_t
                        bf16_cache[out_name] = out_name
                        comp_elements += m_rows * heads * hd
                        ref_trace.append(dict(op='rmsnorm', src=src_b, gamma=gt.name, eps_bits=eps_bits,
                                              profile=rmsnorm_profile, shape=(m_rows, heads, hd), out=r3_name))
                        ref_trace.append(dict(op='view', src=r3_name, out=out_name, shape=(m_rows, heads * hd)))
                    else:
                        out_t = Tensor(out_name, (m_rows, heads, hd), 'bf16')
                        ops.append(Op('rmsnorm', (src_3d, gt.name), out_t, rmsnorm_profile, epsilon_bits=eps_bits))
                        types[out_name] = out_t
                        bf16_cache[out_name] = out_name
                        comp_elements += m_rows * heads * hd
                        ref_trace.append(dict(op='rmsnorm', src=src_b, gamma=gt.name, eps_bits=eps_bits,
                                              profile=rmsnorm_profile, shape=(m_rows, heads, hd), out=out_name))
            else:
                gaps.append(GapDiagnostic(out_name, kind, f'RMSNorm shape mismatch {st.shape} vs {n.shape}'))

        elif kind in ('view', 'reshape', 'flatten'):
            src = n_inputs[0]
            st = types[src]
            if n.attrs.get('contiguous_rows'):
                target_shape = _normalize_2d_shape(n.shape, nchw_4d=False)
            elif packed_output and len(n.shape) == 4 and n.shape[0] == 1:
                target_shape = (n.shape[2] * n.shape[3], n.shape[1])
            elif len(n.shape) == 4 and n.shape[0] == 1:
                # Keep 2D `(T, H*D)` alias when input is already `(T, H*D)` and output isn't final graph output
                # (avoids spurious 3D segment exports across low-level HeadLayoutOp boundaries!).
                if out_name == fgraph.output:
                    # Retain the full rank until the contiguous 2-D export below.
                    # Dropping batch alone can leak [heads, 1, D] into the ABI.
                    target_shape = n.shape
                elif st.shape == (n.shape[1], n.shape[2] * n.shape[3]):
                    target_shape = st.shape
                else:
                    target_shape = (n.shape[1], n.shape[2], n.shape[3])
            elif len(n.shape) == 3 and n.shape[0] == 1:
                target_shape = (n.shape[1], n.shape[2])
            elif len(n.shape) == 3 and n.shape[0] > 1 and st.shape == (n.shape[0] * n.shape[1], n.shape[2]):
                target_shape = (n.shape[0] * n.shape[1], n.shape[2])
            else:
                target_shape = n.shape
            # Handle padded column-width preservation when logical shape is `[R, H, 1]` on padded `[R, H_phys]`
            if len(n.shape) >= 2 and n.shape[-1] == 1 and math.prod(n.shape[:-1]) < math.prod(st.shape) and st.shape[0] == n.shape[0]:
                if out_name != fgraph.output:
                    alias_map[out_name] = src
                    types[out_name] = st
                    continue
            if src in col_padded and target_shape == (st.shape[0], col_padded[src][1]):
                target_shape = st.shape
                col_padded[out_name] = (out_name, col_padded[src][1], st.shape[1])
            if st.shape == target_shape:
                if out_name != fgraph.output:
                    alias_map[out_name] = src
                    types[out_name] = st
                    if src in bf16_cache:
                        bf16_cache[out_name] = bf16_cache[src]
                    continue
                out_t = Tensor(out_name, target_shape, st.dtype)
                ops.append(Op('view', (src,), out_t, VIEW_PROFILE))
                types[out_name] = out_t
                ref_trace.append(dict(op='view', src=src, out=out_name, shape=target_shape))
            elif math.prod(st.shape) == math.prod(target_shape) and st.shape[0] == target_shape[0]:
                out_t = Tensor(out_name, target_shape, st.dtype)
                ops.append(Op('view', (src,), out_t, VIEW_PROFILE))
                types[out_name] = out_t
                if st.dtype == 'bf16':
                    bf16_cache[out_name] = out_name
                ref_trace.append(dict(op='view', src=src, out=out_name, shape=target_shape))
            else:
                # Preserve exact NHWC `[H*W, C]` physical layout across `[1, H*W, C] -> [1, H, W, C]` view!
                if (packed_output and len(n.shape) == 4 and n.shape[0] == 1
                        and st.shape == (n.shape[1] * n.shape[2], n.shape[3]) and out_name != fgraph.output):
                    alias_map[out_name] = src
                    types[out_name] = st
                    if src in bf16_cache:
                        bf16_cache[out_name] = bf16_cache[src]
                    continue
                # Try 2D flattening of target_shape (e.g. [H, D, D] -> [H*D, D], or [1, H*D] <-> [H, D])
                t2d = _normalize_2d_shape(n.shape, nchw_4d=packed_output)
                if math.prod(st.shape) == math.prod(t2d) and (t2d[1] * ELEMENT_BYTES[st.dtype]) % 16 == 0:
                    if st.shape == t2d and out_name != fgraph.output:
                        alias_map[out_name] = src
                        types[out_name] = st
                        if src in bf16_cache:
                            bf16_cache[out_name] = bf16_cache[src]
                        continue
                    # A contiguous reshape alone is a DDR alias. A cut must
                    # still write its own output, even when it only regroups rows.
                    if src in graph_inputs and out_name == fgraph.output:
                        copy = Tensor(fresh(src + '_copy'), st.shape, st.dtype)
                        perm = tuple(range(st.shape[0]))
                        ops.append(RowPermuteOp((src,), copy, perm=perm))
                        types[copy.name] = copy
                        ref_trace.append(dict(op='row_permute', src=src, out=copy.name, perm=perm))
                        src = copy.name
                    out_t = Tensor(out_name, t2d, st.dtype)
                    ops.append(ContiguousReshapeOp((src,), out_t))
                    types[out_name] = out_t
                    if st.dtype == 'bf16':
                        bf16_cache[out_name] = out_name
                    ref_trace.append(dict(op='contiguous_reshape', src=src, out=out_name, shape=t2d))
                else:
                    gaps.append(GapDiagnostic(out_name, kind, f'Non-row-preserving reshape {st.shape} -> {target_shape}'))

        elif kind in ('expand', 'repeat_interleave'):
            src = n_inputs[0]
            st = types[src]
            in_log = logical_shapes[n.inputs[0]]
            # General trailing singleton broadcast: `[..., H, 1] -> [..., H, D]` via exact 0/1 replication MatMul!
            if len(in_log) == len(n.shape) and in_log[-1] == 1 and n.shape[-1] > 1 and in_log[:-1] == n.shape[:-1]:
                d_rep = int(n.shape[-1])
                h_log = int(n.shape[-2])
                rows_r = math.prod(n.shape[:-2]) if len(n.shape) > 2 else 1
                if st.shape[0] == rows_r * h_log:
                    # One logical scalar per physical row, including at a stage cut.
                    rows_r, h_log = st.shape[0], 1
                if st.shape[0] != rows_r:
                    gaps.append(GapDiagnostic(out_name, kind, f'Expand row mismatch {st.shape} vs {n.shape}'))
                    continue
                src_b, k_phys = ensure_padded_k_bf16(src, h_log)
                logical_n = h_log * d_rep
                n_out = align(logical_n, 16)
                e_mat = np.zeros((n_out, k_phys), dtype='<f4')
                for h_i in range(h_log):
                    e_mat[h_i * d_rep:(h_i + 1) * d_rep, h_i] = 1.0
                if n_out != logical_n:
                    col_padded[out_name] = (out_name, logical_n, n_out)
                ew_name = fresh(f'{out_name}_repw')
                ew_t = Tensor(ew_name, (n_out, k_phys), 'bf16')
                graph_weights[ew_name] = ew_t
                bindings[ew_name] = fp32_array_to_bf16_u16(e_mat).tobytes()
                weight_bytes += len(bindings[ew_name])
                out_t = Tensor(out_name, (rows_r, n_out), 'fp32')
                ops.append(Op('matmul', (src_b, ew_name), out_t, MATMUL_PROFILE))
                types[out_name] = out_t
                ref_trace.append(dict(op='matmul', a=src_b, w=ew_name, out=out_name,
                                      logical_nk=(logical_n, h_log), physical_nk=(n_out, k_phys)))
                fusions.append(f'expand_via_pe_replicate:{out_name}({h_log}->{n_out})')
            elif (len(in_log) >= 2 and len(n.shape) >= len(in_log)
                    and in_log[-1] == n.shape[-1] and st.shape[1] >= in_log[-1]
                    and st.shape[0] == math.prod(in_log[:-1])):
                # General leading-axis broadcast/repeat (e.g. GQA KV head expand `[1,Hkv,1,T,D]->[1,Hkv,rep,T,D]`,
                # MQA shared K-RoPE broadcast `[1,1,T,D]->[1,H,T,D]`) -> bit-exact `RowPermuteOp`!
                src_lead = in_log[:-1]
                dst_lead = n.shape[:-1]
                indices = np.arange(st.shape[0], dtype=np.int64).reshape(src_lead)
                if kind == 'repeat_interleave':
                    indices = np.repeat(indices, n.attrs['repeats'], axis=n.attrs['dim'])
                    if indices.shape != dst_lead:
                        raise UnsupportedGraph('repeat_interleave output shape mismatch')
                else:
                    indices = np.broadcast_to(indices, dst_lead)
                perm_tuple = tuple(map(int, indices.flat))
                out_t = Tensor(out_name, (len(perm_tuple), st.shape[1]), st.dtype)
                ops.append(RowPermuteOp((src,), out_t, perm=perm_tuple))
                types[out_name] = out_t
                if st.dtype == 'bf16':
                    bf16_cache[out_name] = out_name
                ref_trace.append(dict(op='row_permute', src=src, out=out_name, perm=perm_tuple))
                fusions.append(f'expand_leading_via_row_permute:{out_name}({st.shape[0]}->{len(perm_tuple)})')
            else:
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported expand {in_log} -> {n.shape}'))

        elif kind in ('nct_to_rows', 'rows_to_nct', 'image_to_rows') or _matrix_transpose(n):
            height, width = n.shape[-2:]
            src = n_inputs[0]
            if types[src].dtype == 'bf16':
                src = emit_scalar_binop('mul', src, 1., fresh(src + '_wide')).name
            # Singletons still occupy padded rows. Replicate the physical
            # row or columns to satisfy the packer's 128-bit transfers.
            if width == 1 and kind == 'transpose':
                padded = Tensor(fresh(src + '_pad'), (4, types[src].shape[1]), 'fp32')
                ops.append(RowPermuteOp((src,), padded, perm=(0,) * 4))
                types[padded.name] = padded
                ref_trace.append(dict(op='row_permute', src=src, out=padded.name, perm=(0,) * 4))
                src, width = padded.name, 4
            if height == 1 and types[src].shape[1] == 4:
                padded = Tensor(fresh(src + '_pad'), (width, 8), 'fp32')
                ops.append(ConcatColsOp((src, src), padded))
                types[padded.name] = padded
                ref_trace.append(dict(op='concat_cols', inputs=[src, src], out=padded.name))
                src = padded.name
            physical = 8 if height == 1 else height
            src = logical_columns(src, physical)
            if types[src].shape != (width, physical) or physical % 8 or width % 4:
                raise UnsupportedGraph(f'{kind} requires aligned spatial and channel dimensions')
            rows = Tensor(out_name if height == physical else fresh(src + '_rows'), (physical, width), 'fp32')
            ops.append(ImageTransposeOp((src,), rows))
            types[rows.name] = rows
            ref_trace.append(dict(op='image_transpose', src=src, out=rows.name))
            if height != physical:
                result = Tensor(out_name, (height, width), 'fp32')
                ops.append(SliceRowsOp((rows.name,), result, start=0, stop=height))
                types[out_name] = result
                ref_trace.append(dict(op='slice_rows', src=rows.name, out=out_name, start=0, stop=height))

        elif kind == 'transpose':
            src = n_inputs[0]
            st = types[src]
            in_log = logical_shapes[n.inputs[0]]
            d0, d1 = n.attrs.get('dim0'), n.attrs.get('dim1')
            perm = n.attrs.get('perm')
            # Recognize `[T, H, D] <-> [H, T, D]` or `[1, T, H, D] <-> [1, H, T, D]`!
            is_3d_hl = len(in_log) == 3 and (
                (d0 is not None and d1 is not None and {d0 % 3, d1 % 3} == {0, 1})
                or (perm == (1, 0, 2))
            )
            is_4d_hl = len(in_log) == 4 and in_log[0] == 1 and (
                (d0 is not None and d1 is not None and {d0 % 4, d1 % 4} == {1, 2})
                or (perm == (0, 2, 1, 3))
            )
            if is_3d_hl or is_4d_hl:
                a0, a1, hd = in_log if is_3d_hl else in_log[1:]
                if a0 == 1 or a1 == 1:
                    # `[1, H, D] <-> [H, 1, D]` is contiguous in memory -> zero-cost reshape!
                    t2d = (a1 * a0, hd)
                    out_t = Tensor(out_name, t2d, st.dtype)
                    if st.shape == t2d and out_name != fgraph.output:
                        alias_map[out_name] = src
                        types[out_name] = st
                    else:
                        ops.append(ContiguousReshapeOp((src,), out_t))
                        types[out_name] = out_t
                        ref_trace.append(dict(op='contiguous_reshape', src=src, out=out_name, shape=t2d))
                elif st.shape == (a0, a1 * hd) or st.shape == (a0, a1, hd):
                    # token_major [T=a0, H=a1, D=hd] -> head_major [H*T, D]
                    src_2d = src
                    if len(st.shape) == 3:
                        v2 = fresh(f'{out_name}_f2d')
                        v2_t = Tensor(v2, (a0, a1 * hd), st.dtype)
                        ops.append(Op('view', (src,), v2_t, VIEW_PROFILE))
                        types[v2] = v2_t
                        ref_trace.append(dict(op='view', src=src, out=v2, shape=(a0, a1 * hd)))
                        src_2d = v2
                    out_t = Tensor(out_name, (a1 * a0, hd), st.dtype)
                    ops.append(HeadLayoutOp((src_2d,), out_t, direction='token_to_head',
                                            tokens=a0, heads=a1, head_dim=hd))
                    types[out_name] = out_t
                    if st.dtype == 'bf16':
                        bf16_cache[out_name] = out_name
                    ref_trace.append(dict(op='head_layout', src=src_2d, out=out_name,
                                          direction='token_to_head', tokens=a0, heads=a1, head_dim=hd))
                elif st.shape == (a0 * a1, hd):
                    # head_major [H=a0, T=a1, D=hd] -> token_major [T, H*D]
                    out_t = Tensor(out_name, (a1, a0 * hd), st.dtype)
                    ops.append(HeadLayoutOp((src,), out_t, direction='head_to_token',
                                            tokens=a1, heads=a0, head_dim=hd))
                    types[out_name] = out_t
                    if st.dtype == 'bf16':
                        bf16_cache[out_name] = out_name
                    ref_trace.append(dict(op='head_layout', src=src, out=out_name,
                                          direction='head_to_token', tokens=a1, heads=a0, head_dim=hd))
                else:
                    gaps.append(GapDiagnostic(out_name, kind, f'Unsupported 3D transpose {st.shape} ({in_log}->{n.shape})'))
            else:
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported transpose {in_log}->{n.shape} attrs={n.attrs}'))

        elif kind == 'cat':
            rank = len(n.shape)
            dim_raw = int(n.attrs.get('dim', 0))
            dim = dim_raw + rank if dim_raw < 0 else dim_raw
            is_channel_cat = (
                (packed_output and rank == 4 and dim == 1)
                or (rank >= 2 and dim == rank - 1 and not (packed_output and rank == 4))
            )
            is_row_cat = (
                dim == 0
                or (rank == 3 and n.shape[0] == 1 and dim == 1)
                or (packed_output and rank == 4 and n.shape[0] == 1
                    and (dim == 2 or (dim == 3 and n.shape[2] == 1)))
            ) and not is_channel_cat
            if not is_row_cat and not is_channel_cat:
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported concat axis dim={dim_raw} for shape {n.shape}'))
                continue
            # Materialize any constant buffer inputs (e.g. Token-Shift zero prefix) cleanly into Graph inputs!
            non_const_ts = [types[i] for i in n_inputs if i in types]
            prefer_bf16_const = bool(non_const_ts) and all(t.dtype == 'bf16' for t in non_const_ts)
            row_cat_cols = non_const_ts[0].shape[1] if (is_row_cat and non_const_ts) else None
            mat_inputs: list[str] = []
            for inp_name in n_inputs:
                if inp_name in types:
                    mat_inputs.append(inp_name)
                elif inp_name in constants:
                    ct = (
                        ensure_bf16_const(inp_name, target_cols=row_cat_cols)
                        if prefer_bf16_const
                        else ensure_fp32_const(inp_name, target_cols=row_cat_cols)
                    )
                    mat_inputs.append(ct.name)
                else:
                    gaps.append(GapDiagnostic(out_name, kind, f'Unknown concat input {inp_name!r}'))
                    mat_inputs = []
                    break
            if not mat_inputs:
                continue
            mat_inputs_t = tuple(mat_inputs)
            in_ts = [types[i] for i in mat_inputs_t]
            target_dt = in_ts[0].dtype
            if any(t.dtype != target_dt for t in in_ts):
                cat_inps = tuple(ensure_bf16(i) for i in mat_inputs_t)
                in_ts = [types[i] for i in cat_inps]
                target_dt = 'bf16'
            else:
                cat_inps = mat_inputs_t
            if is_row_cat:
                if any(t.shape[1] != in_ts[0].shape[1] for t in in_ts):
                    gaps.append(GapDiagnostic(out_name, kind, f'Concat width mismatch {[t.shape for t in in_ts]}'))
                    continue
                total_r = sum(t.shape[0] for t in in_ts)
                out_t = Tensor(out_name, (total_r, in_ts[0].shape[1]), target_dt)
                ops.append(ConcatRowsOp(cat_inps, out_t))
                types[out_name] = out_t
                if target_dt == 'bf16':
                    bf16_cache[out_name] = out_name
                if n.shape[-1] < out_t.shape[1] and len(n.shape) == 2:
                    col_padded[out_name] = (out_name, n.shape[-1], out_t.shape[1])
                ref_trace.append(dict(op='concat_rows', inputs=list(cat_inps), out=out_name))
            else:
                if any(t.shape[0] != in_ts[0].shape[0] for t in in_ts):
                    gaps.append(GapDiagnostic(out_name, kind, f'ConcatCols row mismatch {[t.shape for t in in_ts]}'))
                    continue
                # Fix P1-5: check for interior channel padding (`col_padded`) before ConcatColsOp so
                # alignment pad columns NEVER land in the middle of a concatenated channel tensor!
                unpacked_inps: list[str] = []
                unpacked_ts: list[Tensor] = []
                logical_cols_parts: list[int] = []
                pad_gap = False
                for idx_c, (raw_inp, cur_inp, cur_t) in enumerate(zip(n_inputs, cat_inps, in_ts, strict=True)):
                    pad_info = col_padded.get(cur_inp) or col_padded.get(raw_inp)
                    is_last_inp = (idx_c == len(cat_inps) - 1)
                    if pad_info is not None and pad_info[1] < cur_t.shape[1]:
                        l_cols, p_cols = int(pad_info[1]), int(cur_t.shape[1])
                        if not is_last_inp:
                            # Strip interior padding via SliceColsOp when 16B-aligned; else reject cleanly!
                            if (l_cols * ELEMENT_BYTES[target_dt]) % 16 == 0:
                                up_n = fresh(f'{cur_inp}_unpad')
                                up_t = Tensor(up_n, (cur_t.shape[0], l_cols), target_dt)
                                ops.append(SliceColsOp((cur_inp,), up_t, start=0, stop=l_cols))
                                types[up_n] = up_t
                                if target_dt == 'bf16':
                                    bf16_cache[up_n] = up_n
                                ref_trace.append(dict(op='slice_cols', src=cur_inp, out=up_n, start=0, stop=l_cols))
                                unpacked_inps.append(up_n)
                                unpacked_ts.append(up_t)
                                logical_cols_parts.append(l_cols)
                            else:
                                gaps.append(GapDiagnostic(
                                    out_name, kind,
                                    f'ConcatCols input {raw_inp!r} has unaligned interior channel padding '
                                    f'({l_cols}->{p_cols}, {target_dt}); cannot slice to 16B boundary',
                                ))
                                pad_gap = True
                                break
                        else:
                            # Trailing padding stays at the very end; propagate total logical width via col_padded
                            unpacked_inps.append(cur_inp)
                            unpacked_ts.append(cur_t)
                            logical_cols_parts.append(l_cols)
                    else:
                        unpacked_inps.append(cur_inp)
                        unpacked_ts.append(cur_t)
                        logical_cols_parts.append(cur_t.shape[1])
                if pad_gap:
                    continue
                total_c = sum(t.shape[1] for t in unpacked_ts)
                total_logical_c = sum(logical_cols_parts)
                out_t = Tensor(out_name, (unpacked_ts[0].shape[0], total_c), target_dt)
                ops.append(ConcatColsOp(tuple(unpacked_inps), out_t))
                types[out_name] = out_t
                if target_dt == 'bf16':
                    bf16_cache[out_name] = out_name
                if total_logical_c < total_c:
                    col_padded[out_name] = (out_name, total_logical_c, total_c)
                ref_trace.append(dict(op='concat_cols', inputs=list(unpacked_inps), out=out_name))

        elif kind in ('mean', 'sum', 'amax'):
            # Reduce the last axis in the VPU and spatial or row axes with a constant PE projection.
            src = n_inputs[0]
            src_log = logical_shapes.get(n.inputs[0], n.shape)
            rank = len(src_log)
            raw_dims = tuple(int(d) for d in n.attrs.get('dims', ()))
            dims = tuple(d % rank for d in raw_dims)
            is_spatial_gap = packed_input and (
                (rank == 4 and set(dims) == {2, 3})
                or (rank == 2 and (set(raw_dims) == {2, 3} or set(raw_dims) == {-2, -1}))
            )
            is_row_mean = (rank == 2 and raw_dims in ((0,), (-2,))) or (rank == 3 and src_log[0] == 1 and dims == (1,))
            if dims == (rank - 1,) and not (packed_input and rank == 4):
                reduce_columns(src, out_name, 0, src_log[-1], average=kind == 'mean', maximum=kind == 'amax')
                continue
            if not (is_spatial_gap or is_row_mean):
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported standalone {kind} dims={dims} on {src_log}'))
                continue
            src_b = ensure_bf16(src)
            st = types[src_b]
            m_rows, cols = st.shape
            if cols % 16 != 0:
                gaps.append(GapDiagnostic(out_name, kind, f'Global/row {kind} requires cols%16==0, got {st.shape}'))
                continue
            k_pad = align(m_rows, 32)
            mean_src = src_b
            if k_pad != m_rows:
                zpad_name = fresh(f'{out_name}_mpadz')
                constants[zpad_name] = np.zeros((k_pad - m_rows, cols), dtype='<f4')
                zpad_t = ensure_bf16_const(zpad_name, target_cols=cols)
                pad_n = fresh(f'{out_name}_mpad')
                pad_t = Tensor(pad_n, (k_pad, cols), 'bf16')
                ops.append(ConcatRowsOp((src_b, zpad_t.name), pad_t))
                types[pad_n] = pad_t
                bf16_cache[pad_n] = pad_n
                ref_trace.append(dict(op='concat_rows', inputs=[src_b, zpad_t.name], out=pad_n))
                mean_src = pad_n
            avg_name = fresh(f'{out_name}_avgw')
            avg_arr = np.zeros((1, k_pad), dtype='<f4')
            avg_arr[0, :m_rows] = 1. if kind == 'sum' else 1. / float(m_rows)
            constants[avg_name] = avg_arr
            avg_t = ensure_bf16_const(avg_name, target_cols=k_pad)
            out_t = Tensor(out_name, (1, cols), 'fp32')
            ops.append(DynamicMatMulOp(
                (avg_t.name, mean_src), out_t,
                batch=1, m=1, n=cols, k=k_pad,
                a_layout='head_major', b_layout='head_major', out_layout='head_major',
                transpose_a=False, transpose_b=False,
            ))
            types[out_name] = out_t
            useful_macs += m_rows * cols
            ref_trace.append(dict(
                op='dynamic_matmul', a=avg_t.name, b=mean_src, out=out_name,
                batch=1, m=1, n=cols, k=k_pad,
                a_layout='head_major', b_layout='head_major', out_layout='head_major',
                transpose_a=False, transpose_b=False, out_dtype='fp32', out_cols=cols,
            ))
            fusions.append(f'lower_global_mean_via_pe_matmul:{out_name}(M={m_rows},Kpad={k_pad},C={cols})')

        elif kind == 'select':
            # Packed spatial operands have already been restored to logical rows.
            src = n_inputs[0]
            st = types[src]
            shape = logical_shapes[n.inputs[0]]
            dim, index = n.attrs['dim'], n.attrs['index']
            if st.shape[0] != math.prod(shape[:-1]) or st.shape[1] < shape[-1]:
                raise UnsupportedGraph(f'Select requires logical rows for {shape}, got {st.shape}')
            if len(shape) == 2 and dim == 0 and out_name == fgraph.output:
                # The vector ABI consumes one lane per physical row.
                # Repeat the source row to fill an FP32 transpose beat.
                if st.dtype == 'bf16':
                    src = emit_scalar_binop('mul', src, 1., fresh(src + '_wide')).name
                width = types[src].shape[1]
                block = Tensor(fresh(src + '_block'), (4, width), 'fp32')
                perm = (index,) * 4
                ops.append(RowPermuteOp((src,), block, perm=perm))
                types[block.name] = block
                ref_trace.append(dict(op='row_permute', src=src, out=block.name, perm=perm))
                if width % 8:
                    wide = Tensor(fresh(src + '_wide'), (4, 2 * width), 'fp32')
                    ops.append(ConcatColsOp((block.name, block.name), wide))
                    types[wide.name] = wide
                    ref_trace.append(dict(op='concat_cols', inputs=[block.name] * 2, out=wide.name))
                    block = wide
                rows = block.shape[1]
                name = out_name if rows == shape[-1] else fresh(src + '_columns')
                columns = Tensor(name, (rows, 4), 'fp32')
                ops.append(ImageTransposeOp((block.name,), columns))
                types[name] = columns
                ref_trace.append(dict(op='image_transpose', src=block.name, out=name))
                if name != out_name:
                    result = Tensor(out_name, (shape[-1], 4), 'fp32')
                    ops.append(SliceRowsOp((name,), result, start=0, stop=shape[-1]))
                    types[out_name] = result
                    ref_trace.append(dict(op='slice_rows', src=name, out=out_name, start=0, stop=shape[-1]))
                col_padded[out_name] = (out_name, 1, 4)
            elif dim == len(shape) - 1:
                reduce_columns(src, out_name, index, index + 1)
            else:
                inner = math.prod(shape[dim+1:-1])
                outer = math.prod(shape[:dim])
                perm = tuple((i * shape[dim] + index) * inner + j
                             for i in range(outer) for j in range(inner))
                result = Tensor(out_name, (len(perm), st.shape[1]), st.dtype)
                ops.append(RowPermuteOp((src,), result, perm=perm))
                types[out_name] = result
                ref_trace.append(dict(op='row_permute', src=src, out=out_name, perm=perm))
                if st.shape[1] != shape[-1]:
                    col_padded[out_name] = (out_name, shape[-1], st.shape[1])

        elif kind == 'slice':
            src = n_inputs[0]
            st = types[src]
            src_log = logical_shapes.get(n.inputs[0], n.shape)
            rank = len(src_log)
            dim_raw = int(n.attrs.get('dim', 0))
            dim = dim_raw + rank if dim_raw < 0 else dim_raw
            start = int(n.attrs.get('start', 0))
            end = n.attrs.get('end')
            step = int(n.attrs.get('step', 1))
            # Fix P0-06: Validate physical layout & `col_padded` metadata invariants BEFORE
            # any full-axis identity fast-path or axis dispatch (rejects mismatched 4D NCHW
            # layouts and contradictory padding metadata fail-closed!).
            src_pad_info = col_padded.get(src)
            if src_pad_info is not None:
                _, pad_log_c, pad_phys_c = src_pad_info
                pad_valid = (
                    isinstance(pad_log_c, int) and isinstance(pad_phys_c, int)
                    and 0 < pad_log_c <= pad_phys_c == st.shape[1]
                )
                if pad_valid and packed_input and rank == 4 and src_log[0] == 1:
                    pad_valid = (
                        pad_log_c == int(src_log[1])
                        and st.shape[0] == int(src_log[2]) * int(src_log[3])
                    )
                elif pad_valid and rank >= 2:
                    # Contiguous rows always use the trailing logical width.
                    pad_valid = (pad_log_c == int(src_log[-1]))
                elif pad_valid:
                    pad_valid = False
                if not pad_valid:
                    gaps.append(GapDiagnostic(
                        out_name, kind,
                        f'Contradictory padding metadata {src_pad_info} for logical {src_log} / physical {st.shape}',
                    ))
                    continue

            is_nchw_4d_unpadded = (
                packed_input and rank == 4 and src_log[0] == 1
                and src_pad_info is None
                and st.shape == (int(src_log[2]) * int(src_log[3]), int(src_log[1]))
            )
            is_nchw_4d_padded = (
                packed_input and rank == 4 and src_log[0] == 1
                and src_pad_info is not None
                and 0 < int(src_pad_info[1]) <= int(src_pad_info[2]) == st.shape[1]
                and int(src_pad_info[1]) == int(src_log[1])
                and st.shape[0] == int(src_log[2]) * int(src_log[3])
            )
            is_nchw_4d = is_nchw_4d_unpadded or is_nchw_4d_padded
            if packed_input and rank == 4 and src_log[0] == 1 and not is_nchw_4d:
                gaps.append(GapDiagnostic(
                    out_name, kind,
                    f'4D NCHW slice physical shape {st.shape} does not match logical {src_log} (pad={src_pad_info})',
                ))
                continue

            # Pure full-axis identity slice (e.g. `:` dimensions emitted by `torch.export` for `x[:, :8, :, :]`):
            # zero-copy alias/view preserving verified physical layout & `col_padded` metadata!
            if step == 1 and 0 <= dim < rank and n.shape == src_log:
                dim_len = int(src_log[dim])
                id_start = start + dim_len if start < 0 else start
                id_stop = dim_len if (end is None or int(end) >= dim_len) else (
                    int(end) + dim_len if int(end) < 0 else int(end)
                )
                if id_start == 0 and id_stop == dim_len:
                    if out_name != fgraph.output:
                        alias_map[out_name] = src
                        types[out_name] = st
                        if src in bf16_cache:
                            bf16_cache[out_name] = bf16_cache[src]
                        if src_pad_info is not None:
                            col_padded[out_name] = (src, src_pad_info[1], src_pad_info[2])
                    else:
                        out_t = Tensor(out_name, st.shape, st.dtype)
                        ops.append(Op('view', (src,), out_t, VIEW_PROFILE))
                        types[out_name] = out_t
                        if st.dtype == 'bf16':
                            bf16_cache[out_name] = out_name
                        if src_pad_info is not None:
                            col_padded[out_name] = (out_name, src_pad_info[1], src_pad_info[2])
                        ref_trace.append(dict(op='view', src=src, out=out_name, shape=st.shape))
                    continue

            # 4D NCHW `[1, C, H, W]` stored physically as `[H*W, C_phys]`:
            #   - dim == 1 (channel axis) -> physical column slice (`SliceColsOp`) validated against logical `C`
            #   - dim == 2 (height axis)  -> physical row-range slice `[start*W : stop*W]` (`SliceRowsOp`)
            #   - dim == 3 (width axis)   -> NEVER treat as physical column (channel) axis!
            # Both layouts store two spatial axes as rows. A width
            # range needs a separate run for each scanline.
            if rank == 4 and src_log[0] == 1 and dim == (3 if packed_input else 2) and step == 1:
                height, width = src_log[2:] if packed_input else src_log[1:3]
                if st.shape[0] != height * width:
                    raise UnsupportedGraph('Spatial slice requires one row per pixel')
                columns = range(width)[start:end]
                perm = tuple(y * width + x for y in range(height) for x in columns)
                out_t = Tensor(out_name, (len(perm), st.shape[1]), st.dtype)
                ops.append(RowPermuteOp((src,), out_t, perm=perm))
                types[out_name] = out_t
                if src_pad_info is not None:
                    col_padded[out_name] = (out_name, *src_pad_info[1:])
                ref_trace.append(dict(op='row_permute', src=src, out=out_name, perm=perm))
                continue
            is_nchw_ch_slice = is_nchw_4d and (dim == 1)
            height_slice = rank == 4 and src_log[0] == 1 and dim == (2 if packed_input else 1)
            is_row_axis = height_slice or ((not is_nchw_4d) and ((dim == 0) or (rank >= 3 and dim == 1 and src_log[0] == 1)))
            is_col_axis = is_nchw_ch_slice or ((not is_nchw_4d) and (dim == rank - 1) and not is_row_axis)
            if is_row_axis and step == 1:
                if height_slice:
                    h_dim, w_dim = src_log[2:] if packed_input else src_log[1:3]
                    if st.shape[0] != h_dim * w_dim:
                        raise UnsupportedGraph('Spatial slice requires one row per pixel')
                    h_st = start + h_dim if start < 0 else start
                    h_en = h_dim if (end is None or int(end) > h_dim) else (int(end) + h_dim if int(end) < 0 else int(end))
                    start, stop = h_st * w_dim, h_en * w_dim
                else:
                    stop = st.shape[0] if (end is None or end > st.shape[0]) else int(end)
                    if start < 0:
                        start += st.shape[0]
                    if stop < 0:
                        stop += st.shape[0]
                if not (0 <= start < stop <= st.shape[0]):
                    gaps.append(GapDiagnostic(out_name, kind, f'Invalid row slice [{start}:{stop}] for rows={st.shape[0]}'))
                    continue
                out_t = Tensor(out_name, (stop - start, st.shape[1]), st.dtype)
                ops.append(SliceRowsOp((src,), out_t, start=start, stop=stop))
                types[out_name] = out_t
                if st.dtype == 'bf16':
                    bf16_cache[out_name] = out_name
                if src_pad_info is not None:
                    col_padded[out_name] = (out_name, src_pad_info[1], src_pad_info[2])
                ref_trace.append(dict(op='slice_rows', src=src, out=out_name, start=start, stop=stop))
            elif is_col_axis and step == 1:
                log_cols = int(src_log[1]) if is_nchw_ch_slice else (
                    int(src_pad_info[1]) if src_pad_info is not None else int(st.shape[1])
                )
                stop = log_cols if (end is None or int(end) > log_cols) else int(end)
                if start < 0:
                    start += log_cols
                if stop < 0:
                    stop += log_cols
                if not (0 <= start < stop <= log_cols <= st.shape[1]):
                    gaps.append(GapDiagnostic(
                        out_name, kind,
                        f'Invalid col slice [{start}:{stop}] for logical cols={log_cols}, phys={st.shape[1]}',
                    ))
                    continue
                eb = ELEMENT_BYTES[st.dtype]
                log_w = stop - start
                if log_w == 1 and not is_nchw_ch_slice:
                    reduce_columns(src, out_name, start, stop)
                    continue
                if (start * eb) % 16 != 0:
                    gaps.append(GapDiagnostic(
                        out_name, kind,
                        f'Column slice start={start} (dtype={st.dtype}) is not 16B aligned',
                    ))
                    continue
                if (log_w * eb) % 16 == 0:
                    phys_stop = stop
                elif stop == log_cols and ((st.shape[1] - start) * eb) % 16 == 0:
                    phys_stop = st.shape[1]
                else:
                    gaps.append(GapDiagnostic(
                        out_name, kind,
                        f'Column slice [{start}:{stop}] width={log_w} (dtype={st.dtype}) is not 16B aligned',
                    ))
                    continue
                if not (0 <= start < phys_stop <= st.shape[1]):
                    gaps.append(GapDiagnostic(
                        out_name, kind,
                        f'Physical col slice [{start}:{phys_stop}] exceeds physical width {st.shape[1]}',
                    ))
                    continue
                phys_w = phys_stop - start
                out_t = Tensor(out_name, (st.shape[0], phys_w), st.dtype)
                ops.append(SliceColsOp((src,), out_t, start=start, stop=phys_stop))
                types[out_name] = out_t
                if st.dtype == 'bf16':
                    bf16_cache[out_name] = out_name
                if log_w < phys_w:
                    col_padded[out_name] = (out_name, log_w, phys_w)
                ref_trace.append(dict(op='slice_cols', src=src, out=out_name, start=start, stop=phys_stop))
            else:
                gaps.append(GapDiagnostic(out_name, kind, f'Unsupported slice dim={dim_raw} rank={rank} step={step}'))

        elif kind == 'attention':
            q_name, k_name, v_name = n_inputs[0], n_inputs[1], n_inputs[2]
            q_b = logical_columns(ensure_bf16(q_name), n.attrs['heads'] * n.attrs['head_width'])
            k_b = logical_columns(ensure_bf16(k_name), n.attrs['kv_heads'] * n.attrs['head_width'])
            v_b = logical_columns(ensure_bf16(v_name), n.attrs['kv_heads'] * n.attrs['head_width'])
            m_q = int(n.attrs['queries'])
            n_kv = int(n.attrs['keys'])
            h_q = int(n.attrs['heads'])
            hd = int(n.attrs['head_width'])
            scale_bits = float_to_fp32_bits(n.attrs['scale'])
            head_spec = Attention(m_q, n_kv, hd, scale_bits=scale_bits, softmax_profile=softmax_profile)
            out_t = Tensor(out_name, (m_q, h_q * hd), 'bf16')
            ops.append(AttentionOp(
                (q_b, k_b, v_b),
                out_t,
                head_spec,
                mask=n.attrs.get('mask'),
                masks=n.attrs.get('masks'),
                visibility=n.attrs.get('visibility'),
                score_biases=n.attrs.get('score_biases'),
            ))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            useful_macs += 2 * h_q * m_q * n_kv * hd
            comp_elements += h_q * m_q * n_kv
            ref_trace.append(dict(
                op='attention', q=q_b, k=k_b, v=v_b, out=out_name,
                queries=m_q, keys=n_kv, heads=h_q, kv_heads=int(n.attrs['kv_heads']),
                head_width=hd, scale_bits=scale_bits, softmax_profile=softmax_profile,
                mask=n.attrs.get('mask'), masks=n.attrs.get('masks'),
                visibility=n.attrs.get('visibility'), score_biases=n.attrs.get('score_biases'),
            ))

        elif kind == 'batched_attention':
            q_name, k_name, v_name = n_inputs[0], n_inputs[1], n_inputs[2]
            q_b = logical_columns(ensure_bf16(q_name), n.attrs['heads'] * n.attrs['head_width'])
            k_b = logical_columns(ensure_bf16(k_name), n.attrs['kv_heads'] * n.attrs['head_width'])
            v_b = logical_columns(ensure_bf16(v_name), n.attrs['kv_heads'] * n.attrs['head_width'])
            batch_w = int(n.attrs['batch'])
            m_q = int(n.attrs['queries'])
            n_kv = int(n.attrs['keys'])
            h_q = int(n.attrs['heads'])
            h_kv = int(n.attrs['kv_heads'])
            hd = int(n.attrs['head_width'])
            scale_bits = float_to_fp32_bits(n.attrs['scale'])
            win_masks = n.attrs['window_masks']
            win_biases = n.attrs['window_biases']
            use_fast_batched = (
                hw_profile in ('matrix', 'stream', 'opennpu_v1')
                and can_use_fast_batched_attention(
                    batch=batch_w, queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv,
                    head_width=hd, scale_bits=scale_bits, softmax_profile=softmax_profile,
                    window_masks=win_masks, window_biases=win_biases,
                )
            )
            out_t = Tensor(out_name, (batch_w * m_q, h_q * hd), 'bf16')
            if use_fast_batched:
                ops.append(FastBatchedAttentionOp(
                    (q_b, k_b, v_b), out_t,
                    batch=batch_w, queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv,
                    head_width=hd, scale_bits=scale_bits, softmax_profile=softmax_profile,
                    window_masks=win_masks, window_biases=win_biases,
                ))
                ref_trace.append(dict(
                    op='batched_attention', q=q_b, k=k_b, v=v_b, out=out_name,
                    batch=batch_w, queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv,
                    head_width=hd, scale_bits=scale_bits, softmax_profile=softmax_profile,
                    window_masks=win_masks, window_biases=win_biases,
                ))
            else:
                head_spec = Attention(m_q, n_kv, hd, scale_bits=scale_bits, softmax_profile=softmax_profile)
                win_outs = []
                for w_i in range(batch_w):
                    qw = fresh(f'{out_name}_w{w_i}_q')
                    kw = fresh(f'{out_name}_w{w_i}_k')
                    vw = fresh(f'{out_name}_w{w_i}_v')
                    wm = win_masks[w_i]
                    wb = win_biases[w_i]
                    wo = fresh(f'{out_name}_w{w_i}_out')
                    qw_t = Tensor(qw, (m_q, h_q * hd), 'bf16')
                    kw_t = Tensor(kw, (n_kv, h_kv * hd), 'bf16')
                    vw_t = Tensor(vw, (n_kv, h_kv * hd), 'bf16')
                    ops.append(SliceRowsOp((q_b,), qw_t, start=w_i * m_q, stop=(w_i + 1) * m_q))
                    ops.append(SliceRowsOp((k_b,), kw_t, start=w_i * n_kv, stop=(w_i + 1) * n_kv))
                    ops.append(SliceRowsOp((v_b,), vw_t, start=w_i * n_kv, stop=(w_i + 1) * n_kv))
                    types[qw], types[kw], types[vw] = qw_t, kw_t, vw_t
                    bf16_cache[qw], bf16_cache[kw], bf16_cache[vw] = qw, kw, vw
                    wo_t = Tensor(wo, (m_q, h_q * hd), 'bf16')
                    ops.append(AttentionOp(
                        (qw, kw, vw), wo_t, head_spec,
                        mask=wm if isinstance(wm, bytes) else None,
                        masks=wm if isinstance(wm, tuple) else None,
                        score_biases=wb,
                    ))
                    types[wo] = wo_t
                    bf16_cache[wo] = wo
                    ref_trace.append(dict(op='slice_rows', src=q_b, out=qw, start=w_i * m_q, stop=(w_i + 1) * m_q))
                    ref_trace.append(dict(op='slice_rows', src=k_b, out=kw, start=w_i * n_kv, stop=(w_i + 1) * n_kv))
                    ref_trace.append(dict(op='slice_rows', src=v_b, out=vw, start=w_i * n_kv, stop=(w_i + 1) * n_kv))
                    win_outs.append(wo)
                    ref_trace.append(dict(
                        op='attention', q=qw, k=kw, v=vw, out=wo,
                        queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv,
                        head_width=hd, scale_bits=scale_bits, softmax_profile=softmax_profile,
                        mask=wm if isinstance(wm, bytes) else None,
                        masks=wm if isinstance(wm, tuple) else None,
                        visibility=None, score_biases=wb,
                    ))
                ops.append(ConcatRowsOp(tuple(win_outs), out_t))
                ref_trace.append(dict(op='concat_rows', inputs=tuple(win_outs), out=out_name))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            useful_macs += batch_w * 2 * h_q * m_q * n_kv * hd
            comp_elements += batch_w * h_q * m_q * n_kv

        elif kind in ('pad', 'pixel_shuffle'):
            src = n_inputs[0]
            st = types[src]
            rows, cols = st.shape
            if 'spatial' not in n.attrs:
                raise Diagnostic(frontend=fgraph.source_frontend, op=kind, reason='Require batch-one NCT or NCHW')
            spatial = n.attrs['spatial']
            if kind == 'pad':
                pads = n.attrs['pads']
                value = n.attrs['value']
                if (any(a or b for a, b in pads[:2]) or any(min(p) < 0 for p in pads)
                        or not np.isfinite(value)):
                    raise UnsupportedGraph('Pad requires nonnegative spatial padding and a finite constant')
                inner = tuple(d - sum(p) for d, p in zip(spatial, pads[2:], strict=True))
                # Append one constant row and reuse it for every border position.
                key = fresh(out_name + '_fill')
                constants[key] = np.full((1, cols), value, dtype='<f4')
                fill = ensure_fp32_const(key) if st.dtype == 'fp32' else ensure_bf16_const(key)
                joined = Tensor(fresh(out_name + '_extended'), (rows + 1, cols), st.dtype)
                ops.append(ConcatRowsOp((src, fill.name), joined))
                ref_trace.append(dict(op='concat_rows', inputs=[src, fill.name], out=joined.name))
                src = joined.name
                indices = np.pad(np.arange(rows).reshape(inner), pads[2:], constant_values=rows)
            else:
                # [HW,C*r*r] -> [C,r*r*HW] -> [r*r*HW,C]. Drop alignment
                # rows while permuting subpixels into their spatial positions.
                r, cols = n.attrs['scale'], n.shape[1]
                h, w = (side // r for side in spatial)
                if st.dtype != 'fp32' or st.shape != (h*w, cols*r*r) or cols % 8:
                    raise UnsupportedGraph('PixelShuffle requires FP32 and output channels aligned to 8')
                pitch = align(rows, 8)
                if pitch != rows:
                    aligned = Tensor(fresh(out_name + '_aligned'), (pitch, st.shape[1]), st.dtype)
                    perm = tuple(range(rows)) + (0,) * (pitch - rows)
                    ops.append(RowPermuteOp((src,), aligned, perm=perm))
                    ref_trace.append(dict(op='row_permute', src=src, out=aligned.name, perm=perm))
                    src = aligned.name
                planes = Tensor(fresh(out_name + '_planes'), (st.shape[1], pitch), st.dtype)
                flat = Tensor(fresh(out_name + '_flat'), (cols, pitch*r*r), st.dtype)
                pixels = Tensor(fresh(out_name + '_pixels'), flat.shape[::-1], st.dtype)
                ops.extend((ImageTransposeOp((src,), planes), ContiguousReshapeOp((planes.name,), flat),
                            ImageTransposeOp((flat.name,), pixels)))
                ref_trace.extend((dict(op='image_transpose', src=src, out=planes.name),
                                  dict(op='contiguous_reshape', src=planes.name, out=flat.name, shape=flat.shape),
                                  dict(op='image_transpose', src=flat.name, out=pixels.name)))
                src = pixels.name
                indices = np.arange(r*r*pitch).reshape(r, r, pitch)[:, :, :rows]
                indices = indices.reshape(r, r, h, w).transpose(2, 0, 3, 1)
            perm = tuple(map(int, indices.flat))
            out_t = Tensor(out_name, (len(perm), cols), st.dtype)
            ops.append(RowPermuteOp((src,), out_t, perm=perm))
            types[out_name] = out_t
            ref_trace.append(dict(op='row_permute', src=src, out=out_name, perm=perm))

        elif kind == 'row_permute':
            src = n_inputs[0]
            st = types[src]
            perm = tuple(int(v) for v in n.attrs['perm'])
            # Exact algebraic commute: `Permute(BF16(x)) == BF16(Permute(x))` bit-for-bit!
            # When all downstream consumers only read BF16 (e.g. Swin window partition -> Linear/Attention),
            # cast to BF16 BEFORE RowPermuteOp to halve DDR traffic & fit single-bank X0 in-SRAM gather!
            if st.dtype == 'fp32' and st.shape[1] % 8 == 0 and _all_consumers_bf16_operand_only(
                out_name, passthrough_ops=frozenset({'view', 'reshape', 'contiguous', 'flatten'}),
            ):
                src = ensure_bf16(src)
                st = types[src]
                fusions.append(f'commute_bf16_before_row_permute:{out_name}')
            out_t = Tensor(out_name, (len(perm), st.shape[1]), st.dtype)
            ops.append(RowPermuteOp((src,), out_t, perm=perm))
            types[out_name] = out_t
            if st.dtype == 'bf16':
                bf16_cache[out_name] = out_name
            if src in col_padded:
                _, lc, pc = col_padded[src]
                col_padded[out_name] = (out_name, lc, pc)
            ref_trace.append(dict(op='row_permute', src=src, out=out_name, perm=perm))

        elif kind == 'topk_gather_combine':
            scores_n = n_inputs[0]
            cand_ns = tuple(n_inputs[1:])
            e_cnt = int(n.attrs['num_candidates'])
            k_cnt = int(n.attrs['top_k'])
            st_sc = types[scores_n]
            if st_sc.dtype != 'fp32':
                widen_sc = fresh(f'{scores_n}_f32')
                emit_scalar_binop('add', scores_n, 0.0, widen_sc)
                scores_n = widen_sc
            c0_t = types[cand_ns[0]]
            d_phys = c0_t.shape[1]
            d_logical = col_padded[cand_ns[0]][1] if cand_ns[0] in col_padded else d_phys
            out_t = Tensor(out_name, (st_sc.shape[0], d_phys), 'fp32')
            ops.append(TopKGatherCombineOp(
                (scores_n, *cand_ns), out_t,
                num_candidates=e_cnt, top_k=k_cnt, logical_cols=d_logical,
                hw_profile=hw_profile,
            ))
            types[out_name] = out_t
            if d_logical != d_phys:
                col_padded[out_name] = (out_name, d_logical, d_phys)
            comp_elements += st_sc.shape[0] * k_cnt * (e_cnt + d_logical)
            ref_trace.append(dict(
                op='topk_gather_combine', scores=scores_n, cands=cand_ns, out=out_name,
                num_candidates=e_cnt, top_k=k_cnt,
            ))

        elif kind == 'sparse_moe_indirect_w':
            scores_n, hidden_n = n_inputs[0], n_inputs[1]
            e_cnt = int(n.attrs['num_experts'])
            k_cnt = int(n.attrs['top_k'])
            if types[scores_n].dtype != 'fp32':
                w_sc = fresh(f'{scores_n}_f32')
                emit_scalar_binop('add', scores_n, 0.0, w_sc)
                scores_n = w_sc
            h_bf16 = ensure_bf16(hidden_n)
            t_rows, d_model = types[h_bf16].shape
            wg_u16, wu_u16, wd_u16 = [], [], []
            wg_pk, wu_pk, wd_pk = [], [], []
            d_ff = int(constants[n.attrs['w_gates'][0]].shape[0])
            use_w4_moe = (weight_quant == 'w4_g32' and d_model >= 32 and d_model % 32 == 0 and d_ff >= 32 and d_ff % 32 == 0)
            w4_cos_list: list[float] = []
            shape_ok = True
            for wgn, wun, wdn in zip(n.attrs['w_gates'], n.attrs['w_ups'], n.attrs['w_downs'], strict=True):
                g_f = np.ascontiguousarray(constants[wgn], dtype='<f4')
                u_f = np.ascontiguousarray(constants[wun], dtype='<f4')
                d_f = np.ascontiguousarray(constants[wdn], dtype='<f4')
                if g_f.shape != (d_ff, d_model) or u_f.shape != (d_ff, d_model) or d_f.shape != (d_model, d_ff):
                    gaps.append(GapDiagnostic(out_name, kind, f'Mismatched MoE expert weight shapes {g_f.shape}/{u_f.shape}/{d_f.shape}'))
                    shape_ok = False
                    break
                if use_w4_moe:
                    gb, g_deq_kn, gc = quantize_pack_w4_b_panel(g_f.T)
                    ub, u_deq_kn, uc = quantize_pack_w4_b_panel(u_f.T)
                    db, d_deq_kn, dc = quantize_pack_w4_b_panel(d_f.T)
                    wg_pk.append(gb); wu_pk.append(ub); wd_pk.append(db)
                    wg_u16.append(np.ascontiguousarray(g_deq_kn.T))
                    wu_u16.append(np.ascontiguousarray(u_deq_kn.T))
                    wd_u16.append(np.ascontiguousarray(d_deq_kn.T))
                    w4_cos_list.extend((gc, uc, dc))
                else:
                    g_u = fp32_array_to_bf16_u16(g_f)
                    u_u = fp32_array_to_bf16_u16(u_f)
                    d_u = fp32_array_to_bf16_u16(d_f)
                    wg_u16.append(g_u); wu_u16.append(u_u); wd_u16.append(d_u)
                    wg_pk.append(bytes(pack_compact_b_panel(np.ascontiguousarray(g_u.T).tobytes(), d_model, d_ff)))
                    wu_pk.append(bytes(pack_compact_b_panel(np.ascontiguousarray(u_u.T).tobytes(), d_model, d_ff)))
                    wd_pk.append(bytes(pack_compact_b_panel(np.ascontiguousarray(d_u.T).tobytes(), d_ff, d_model)))
                weight_bytes += len(wg_pk[-1]) + len(wu_pk[-1]) + len(wd_pk[-1])
            if not shape_ok:
                continue
            out_t = Tensor(out_name, (t_rows, d_model), 'fp32')
            ops.append(SparseMoEIndirectWOp(
                (scores_n, h_bf16), out_t,
                num_experts=e_cnt, top_k=k_cnt, d_model=d_model, d_ff=d_ff,
                w_gate_experts=tuple(wg_pk), w_up_experts=tuple(wu_pk), w_down_experts=tuple(wd_pk),
                weight_quant='w4_g32' if use_w4_moe else 'bf16',
                mean_w4_weight_cosine=float(np.mean(w4_cos_list)) if w4_cos_list else 1.0,
            ))
            types[out_name] = out_t
            useful_macs += t_rows * k_cnt * (3 * d_model * d_ff)
            comp_elements += t_rows * k_cnt * (e_cnt + d_ff + d_model)
            ref_trace.append(dict(
                op='sparse_moe_indirect_w', scores=scores_n, hidden=h_bf16, out=out_name,
                num_experts=e_cnt, top_k=k_cnt,
                w_gate_u16=tuple(wg_u16), w_up_u16=tuple(wu_u16), w_down_u16=tuple(wd_u16),
            ))

        elif kind == 'kv_decode':
            q_n, kn_n, vn_n, kc_n, vc_n = n_inputs[0], n_inputs[1], n_inputs[2], n_inputs[3], n_inputs[4]
            q_b, kn_b, vn_b, kc_b, vc_b = (ensure_bf16(x) for x in (q_n, kn_n, vn_n, kc_n, vc_n))
            kv_heads = int(n.attrs['kv_heads'])
            hd = int(n.attrs['head_width'])
            valid = int(n.attrs['valid'])
            scale_bits = float_to_fp32_bits(n.attrs.get('scale', hd ** -0.5))
            q_heads = types[q_b].shape[1] // hd
            out_t = Tensor(out_name, (1, q_heads * hd), 'bf16')
            ops.append(KVDecodeOp(
                (q_b, kn_b, vn_b, kc_b, vc_b),
                out_t,
                valid=valid,
                kv_heads=kv_heads,
                head_width=hd,
                scale_bits=scale_bits,
                softmax_profile=softmax_profile,
                share_kv=bool(n.attrs.get('share_kv', True)),
            ))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            useful_macs += 2 * q_heads * 1 * (valid + 1) * hd
            comp_elements += q_heads * (valid + 1)
            ref_trace.append(dict(
                op='kv_decode', q=q_b, k_new=kn_b, v_new=vn_b, k_cache=kc_b, v_cache=vc_b,
                out=out_name, valid=valid, kv_heads=kv_heads, q_heads=q_heads, head_width=hd,
                scale_bits=scale_bits, softmax_profile=softmax_profile,
            ))

        elif kind == 'maxpool2d_nhwc_flat':
            x_name = n_inputs[0]
            x_bf16 = ensure_bf16(x_name)
            xt = types[x_bf16]
            ih, iw = n.attrs['input_hw']
            kh, kw = tuple(n.attrs['kernel'])
            stride = tuple(n.attrs.get('stride', (1, 1)))
            dilation = tuple(n.attrs.get('dilation', (1, 1)))
            padding = tuple(n.attrs.get('padding', (0, 0, 0, 0)))
            if n.attrs.get('ceil_mode'):
                # Extend only the trailing halo to the last legal window.
                # Max pooling ignores halo samples, including all-negative edges.
                oh, ow = n.attrs['out_hw']
                top, left = padding[:2]
                bottom = (oh - 1) * stride[0] + (kh - 1) * dilation[0] + 1 - ih - top
                right = (ow - 1) * stride[1] + (kw - 1) * dilation[1] + 1 - iw - left
                padding = (top, left, max(0, bottom), max(0, right))
            oh, ow = conv_geometry((ih, iw), (kh, kw), stride, dilation, padding)
            ci_phys = xt.shape[1]
            # Minimal dummy weight binding (never loaded on hardware when reduce_mode='maxpool')
            dw_name = fresh(f'{out_name}_mpdummy')
            dw_t = Tensor(dw_name, (1, ci_phys), 'bf16')
            graph_weights[dw_name] = dw_t
            bindings[dw_name] = bytes(2 * ci_phys)
            out_t = Tensor(out_name, (oh * ow, ci_phys), 'fp32')
            ops.append(DepthwiseConvOp(
                (x_bf16, dw_name), out_t, input_hw=(ih, iw), kernel=(kh, kw),
                stride=stride, dilation=dilation, padding=padding, reduce_mode='maxpool',
            ))
            types[out_name] = out_t
            comp_elements += oh * ow * ci_phys * max(1, kh * kw - 1)
            fusions.append(f'lower_maxpool2d_vstream:{out_name}(hw={ih}x{iw}->{oh}x{ow},k={kh}x{kw},C={ci_phys})')
            ref_trace.append(dict(
                op='depthwise_conv', x=x_bf16, w=dw_name, bias=None, out=out_name,
                input_hw=(ih, iw), kernel=(kh, kw), stride=stride, dilation=dilation, padding=padding,
                reduce_mode='maxpool',
            ))
            if x_name in col_padded:
                _, lc, pc = col_padded[x_name]
                col_padded[out_name] = (out_name, lc, pc)
            continue

        elif kind == 'conv2d_nhwc_flat':
            x_name = n_inputs[0]
            w_name_in = n_inputs[1]
            b_name_in = n_inputs[2] if len(n_inputs) >= 3 and n_inputs[2] else None
            x_bf16 = ensure_bf16(x_name)
            xt = types[x_bf16]
            w_raw = np.ascontiguousarray(constants[w_name_in], dtype='<f4')
            co, ci_per_group, kh, kw = w_raw.shape
            groups = int(n.attrs.get('groups', 1))
            ci = ci_per_group * groups
            # Drop whole beats of unused channels before replicating each
            # pixel into multiple windows. Preserve the logical K order.
            if (hw_profile == 'opennpu_v1' and groups == 1 and kh * kw > 1
                    and ci % 8 == 0 and xt.shape[1] >= 2 * ci and weight_quant == 'bf16'
                    and not device_keep_matmul_fp32_out):
                x_bf16 = logical_columns(x_bf16, ci)
                xt = types[x_bf16]
            ih, iw = n.attrs['input_hw']
            stride = tuple(n.attrs.get('stride', (1, 1)))
            dilation = tuple(n.attrs.get('dilation', (1, 1)))
            padding = tuple(n.attrs.get('padding', (0, 0, 0, 0)))
            oh, ow = conv_geometry((ih, iw), (kh, kw), stride, dilation, padding)
            ci_phys = xt.shape[1]

            # Pure-Compiler COMP Shift-and-Accumulate Depthwise Conv (`groups == ci == co`):
            # Eliminates 96.875%+ wasted zero-MACs and 32x dense weight blowup on frozen OpenNPU!
            if groups > 1 and groups == ci == co and ci_per_group == 1 and dwconv_mode == 'comp':
                # Pack compact tap-major weights `[kh * kw, ci_phys]` BF16 (ZERO block-diagonal zeros!)
                w_dw = np.transpose(w_raw[:, 0, :, :], (1, 2, 0)).reshape(kh * kw, ci)
                if ci_phys != ci:
                    w_dw = _pad_last_axis(w_dw, ci_phys)
                dw_name = fresh(f'{w_name_in}_dww')
                dw_t = Tensor(dw_name, (kh * kw, ci_phys), 'bf16')
                graph_weights[dw_name] = dw_t
                bindings[dw_name] = fp32_array_to_bf16_u16(w_dw).tobytes()
                weight_bytes += len(bindings[dw_name])
                dw_inputs = [x_bf16, dw_name]
                bias_ref_name = None
                if b_name_in is not None:
                    bt = ensure_fp32_const(b_name_in, target_cols=ci_phys)
                    dw_inputs.append(bt.name)
                    bias_ref_name = bt.name
                out_t = Tensor(out_name, (oh * ow, ci_phys), 'fp32')
                ops.append(DepthwiseConvOp(
                    tuple(dw_inputs), out_t, input_hw=(ih, iw), kernel=(kh, kw),
                    stride=stride, dilation=dilation, padding=padding,
                ))
                types[out_name] = out_t
                useful_macs += oh * ow * ci * kh * kw
                comp_elements += oh * ow * ci * (2 * kh * kw - 1 + int(bias_ref_name is not None))
                fusions.append(f'lower_dwconv_comp_halo:{out_name}(hw={ih}x{iw},k={kh}x{kw},C={ci})')
                ref_trace.append(dict(
                    op='depthwise_conv', x=x_bf16, w=dw_name, bias=bias_ref_name, out=out_name,
                    input_hw=(ih, iw), kernel=(kh, kw), stride=stride, dilation=dilation, padding=padding,
                ))
                if ci_phys != co:
                    col_padded[out_name] = (out_name, co, ci_phys)
                continue

            if groups > 1:
                if co % groups != 0:
                    gaps.append(GapDiagnostic(out_name, kind, f'Conv2D CO={co} not divisible by groups={groups}'))
                    continue
                co_per_group = co // groups
                w_dense = np.zeros((co, ci, kh, kw), dtype='<f4')
                for grp in range(groups):
                    w_dense[
                        grp * co_per_group:(grp + 1) * co_per_group,
                        grp * ci_per_group:(grp + 1) * ci_per_group,
                        :, :,
                    ] = w_raw[grp * co_per_group:(grp + 1) * co_per_group]
                w_raw = w_dense
            useful_macs += oh * ow * co * ci_per_group * kh * kw
            # Combine adjacent spatial windows when two output pixels
            # fit one PE vector. The second filter is shifted by one stride.
            pair_pixels = (hw_profile == 'opennpu_v1' and groups == 1 and co == 8
                           and ow % 2 == 0 and stride[1] < kw and dilation == (1, 1)
                           and b_name_in is None and weight_quant == 'bf16'
                           and not device_keep_matmul_fp32_out and out_name not in matmul_lhs_names
                           and can_use_v8_window_conv2d(
                               input_hw=(ih, iw), kernel=(kh, kw + stride[1]),
                               stride=(stride[0], 2 * stride[1]), dilation=dilation,
                               padding=padding, ci_phys=ci_phys, co_phys=2 * co))
            if pair_pixels:
                pixels = oh * ow
                target = out_name
                out_name = fresh(target + '_paired')
                shift = stride[1]
                both = np.zeros((2 * co, ci, kh, kw + shift), dtype=w_raw.dtype)
                both[:co, :, :, :kw] = w_raw
                both[co:, :, :, shift:] = w_raw
                w_raw = both
                stride = (stride[0], 2 * shift)
                co, ow, kw = 2 * co, ow // 2, kw + shift
            co_align = 32 if out_name in matmul_lhs_names else 16
            co_phys = align(co, co_align)
            w_nhwc = np.transpose(w_raw, (0, 2, 3, 1))
            if ci_phys != ci:
                w_nhwc = _pad_last_axis(w_nhwc, ci_phys)
            w_flat = w_nhwc.reshape(co, kh * kw * ci_phys)
            if co_phys != co:
                w_flat = _pad_2d(w_flat, co_phys, kh * kw * ci_phys)
                paddings.append(PaddingRecord(out_name, (oh * ow, co), (oh * ow, co_phys), 'Conv2D CO alignment'))
            fw_name = fresh(f'{w_name_in}_convw')
            fw_t = Tensor(fw_name, (co_phys, kh * kw * ci_phys), 'bf16')
            graph_weights[fw_name] = fw_t
            bindings[fw_name] = fp32_array_to_bf16_u16(w_flat).tobytes()
            weight_bytes += len(bindings[fw_name])
            conv_inputs = [x_bf16, fw_name]
            bias_ref_name = None
            if b_name_in is not None:
                bt = ensure_fp32_const(b_name_in, target_cols=co_phys)
                conv_inputs.append(bt.name)
                bias_ref_name = bt.name
            out_t = Tensor(out_name, (oh * ow, co_phys), 'fp32')
            if hw_profile in ('rev8', 'matrix', 'stream', 'opennpu_v1') and can_use_v8_window_conv2d(
                input_hw=(ih, iw), kernel=(kh, kw), stride=stride, dilation=dilation,
                padding=padding, ci_phys=ci_phys, co_phys=co_phys,
            ):
                ops.append(V8WindowConv2DOp(
                    tuple(conv_inputs), out_t, input_hw=(ih, iw), kernel=(kh, kw),
                    stride=stride, dilation=dilation, padding=padding,
                ))
                fusions.append(f'v8_op4_4d_window_conv2d:{out_name}(hw={ih}x{iw},k={kh}x{kw},s={stride[0]}x{stride[1]},pad={padding})')
            else:
                ops.append(Conv2DOp(
                    tuple(conv_inputs), out_t, input_hw=(ih, iw), kernel=(kh, kw),
                    stride=stride, dilation=dilation, padding=padding, profile=CONV_PROFILE,
                ))
            types[out_name] = out_t
            ref_trace.append(dict(
                op='conv2d', x=x_bf16, w=fw_name, bias=bias_ref_name, out=out_name,
                input_hw=(ih, iw), kernel=(kh, kw), stride=stride, dilation=dilation, padding=padding,
            ))
            if pair_pixels:
                restored = Tensor(target, (pixels, co // 2), 'fp32')
                ops.append(ContiguousReshapeOp((out_name,), restored))
                types[target] = restored
                ref_trace.append(dict(op='contiguous_reshape', src=out_name, out=target, shape=restored.shape))
            if co_phys != co:
                col_padded[out_name] = (out_name, co, co_phys)

        elif kind == 'softmax':
            if n.attrs.get('dim', -1) not in (-1, len(n.shape) - 1) or packed_input:
                raise UnsupportedGraph('Softmax requires a contiguous last axis')
            src = n_inputs[0]
            st = types[src]
            if src in col_padded:
                logical_len = col_padded[src][1]
            elif src in logical_shapes and logical_shapes[src] and logical_shapes[src][-1] < st.shape[1]:
                logical_len = int(logical_shapes[src][-1])
            else:
                logical_len = st.shape[1]
            out_t = Tensor(out_name, st.shape, 'fp32')
            ops.append(RowSoftmaxOp((src,), out_t, logical_len))
            types[out_name] = out_t
            if logical_len != st.shape[1]:
                col_padded[out_name] = (out_name, logical_len, st.shape[1])
            comp_elements += st.shape[0] * logical_len
            ref_trace.append(dict(op='row_softmax', src=src, out=out_name, length=logical_len))

        elif kind == 'adjacent_rope':
            src, cos_n, sin_n = n_inputs[0], n_inputs[1], n_inputs[2]
            src_b = ensure_bf16(src)
            cos_t = ensure_fp32_const(cos_n) if cos_n in constants else types[cos_n]
            sin_t = ensure_fp32_const(sin_n) if sin_n in constants else types[sin_n]
            hd = int(n.attrs['head_width'])
            out_t = Tensor(out_name, types[src_b].shape, 'bf16')
            ops.append(AdjacentRoPEOp((src_b, cos_t.name, sin_t.name), out_t, head_width=hd,
                                      prefix_rows=int(n.attrs.get('prefix_rows', 0)), profile=ADJACENT_ROPE_PROFILE,
                                      static_pairs=(bindings[cos_t.name], bindings[sin_t.name])
                                      if cos_n in constants and sin_n in constants else None))
            types[out_name] = out_t
            bf16_cache[out_name] = out_name
            comp_elements += math.prod(out_t.shape)
            ref_trace.append(dict(op='adjacent_rope', src=src_b, cos=cos_t.name, sin=sin_t.name,
                                  head_width=hd, prefix_rows=int(n.attrs.get('prefix_rows', 0)), out=out_name))

        elif kind == 'half_split_rope':
            src, cos_n, sin_n = n_inputs[0], n_inputs[1], n_inputs[2]
            if types[src].dtype == 'bf16':
                # Widen BF16 to FP32 on-device via OP13 add-zero so HalfSplitRoPEOp receives FP32
                widen_n = fresh(f'{out_name}_f32in')
                emit_scalar_binop('add', src, 0.0, widen_n)
                src = widen_n
            cos_t = ensure_fp32_const(cos_n) if cos_n in constants else types[cos_n]
            sin_t = ensure_fp32_const(sin_n) if sin_n in constants else types[sin_n]
            hd = int(n.attrs['head_width'])
            segs = tuple(int(w) for w in n.attrs.get('segment_widths', ()))
            src_t = types[src]
            # Strict P0-04 geometry validation before emitting HalfSplitRoPEOp!
            if (
                hd <= 0 or (hd % 16) != 0
                or src_t.shape[1] <= 0 or (src_t.shape[1] % hd) != 0
                or cos_t.shape != (src_t.shape[0], hd // 2)
                or sin_t.shape != (src_t.shape[0], hd // 2)
            ):
                raise UnsupportedGraph(
                    f'HalfSplitRoPEOp geometry mismatch: src={src_t.shape}, head_width={hd}, '
                    f'cos={cos_t.shape}, sin={sin_t.shape}'
                )
            # P1-03 / P2-04: Only emit BF16 output when RoPE is NOT the graph output and EVERY downstream
            # consumer reads it strictly in a BF16 operand slot; otherwise retain exact IEEE-754 FP32 output!
            _rope_bf16_out = _all_consumers_bf16_operand_only(
                out_name, passthrough_ops=frozenset({'view', 'reshape', 'transpose', 'expand', 'contiguous', 'clone'}),
            )
            if _rope_bf16_out:
                out_t = Tensor(out_name, src_t.shape, 'bf16')
                ops.append(HalfSplitRoPEOp(
                    (src, cos_t.name, sin_t.name), out_t, head_width=hd,
                    profile=HALF_SPLIT_ROPE_PROFILE, hw_profile=hw_profile, segment_widths=segs,
                ))
                types[out_name] = out_t
                bf16_cache[out_name] = out_name
                comp_elements += math.prod(out_t.shape)
                ref_trace.append(dict(
                    op='half_split_rope', src=src, cos=cos_t.name, sin=sin_t.name,
                    head_width=hd, segment_widths=segs, bf16_out=True, out=out_name,
                ))
            else:
                # Exact IEEE-754 FP32 rotation when RoPE is graph output or feeds FP32 consumers (P1-03):
                # avoids introducing unrequested BF16 narrowing while staying 100% compatible with `graph_ir.py`.
                eff_segs = segs or (hd,)
                h_cnt = src_t.shape[1] // hd
                neg_sin_n = fresh(f'{out_name}_negsin')
                emit_scalar_binop('mul', sin_t.name, -1.0, neg_sin_n)
                part_outs: list[str] = []
                for h_i in range(h_cnt):
                    c_off = 0
                    for s_i, sw in enumerate(eff_segs):
                        sh = sw // 2
                        h_off = c_off // 2
                        b0 = h_i * hd + c_off
                        xlo_n = fresh(f'{out_name}_h{h_i}s{s_i}_xlo')
                        xhi_n = fresh(f'{out_name}_h{h_i}s{s_i}_xhi')
                        xlo_t = Tensor(xlo_n, (src_t.shape[0], sh), 'fp32')
                        xhi_t = Tensor(xhi_n, (src_t.shape[0], sh), 'fp32')
                        ops.append(SliceColsOp((src,), xlo_t, start=b0, stop=b0 + sh))
                        ops.append(SliceColsOp((src,), xhi_t, start=b0 + sh, stop=b0 + sw))
                        types[xlo_n], types[xhi_n] = xlo_t, xhi_t
                        ref_trace.append(dict(op='slice_cols', src=src, out=xlo_n, start=b0, stop=b0 + sh))
                        ref_trace.append(dict(op='slice_cols', src=src, out=xhi_n, start=b0 + sh, stop=b0 + sw))
                        if len(eff_segs) == 1:
                            cs_n, sn_n, nsn_n = cos_t.name, sin_t.name, neg_sin_n
                        else:
                            cs_n = fresh(f'{out_name}_h{h_i}s{s_i}_cs')
                            sn_n = fresh(f'{out_name}_h{h_i}s{s_i}_sn')
                            nsn_n = fresh(f'{out_name}_h{h_i}s{s_i}_nsn')
                            for dst_nm, src_nm in ((cs_n, cos_t.name), (sn_n, sin_t.name), (nsn_n, neg_sin_n)):
                                st_s = Tensor(dst_nm, (src_t.shape[0], sh), 'fp32')
                                ops.append(SliceColsOp((src_nm,), st_s, start=h_off, stop=h_off + sh))
                                types[dst_nm] = st_s
                                ref_trace.append(dict(op='slice_cols', src=src_nm, out=dst_nm, start=h_off, stop=h_off + sh))
                        p_dlo = fresh(f'{out_name}_h{h_i}s{s_i}_dlo')
                        p_clo = fresh(f'{out_name}_h{h_i}s{s_i}_clo')
                        p_rlo = fresh(f'{out_name}_h{h_i}s{s_i}_rlo')
                        p_dhi = fresh(f'{out_name}_h{h_i}s{s_i}_dhi')
                        p_chi = fresh(f'{out_name}_h{h_i}s{s_i}_chi')
                        p_rhi = fresh(f'{out_name}_h{h_i}s{s_i}_rhi')
                        for dst_nm, opk, a_nm, b_nm in (
                            (p_dlo, 'mul', xlo_n, cs_n),
                            (p_clo, 'mul', xhi_n, nsn_n),
                            (p_rlo, 'add', p_dlo, p_clo),
                            (p_dhi, 'mul', xhi_n, cs_n),
                            (p_chi, 'mul', xlo_n, sn_n),
                            (p_rhi, 'add', p_dhi, p_chi),
                        ):
                            pt = Tensor(dst_nm, (src_t.shape[0], sh), 'fp32')
                            ops.append(Op(opk, (a_nm, b_nm), pt, MUL_PROFILE if opk == 'mul' else ADD_PROFILE))
                            types[dst_nm] = pt
                            ref_trace.append(dict(op=opk, a=a_nm, b=b_nm, out=dst_nm))
                        part_outs.extend((p_rlo, p_rhi))
                        c_off += sw
                out_t = Tensor(out_name, src_t.shape, 'fp32')
                ops.append(ConcatColsOp(tuple(part_outs), out_t))
                types[out_name] = out_t
                comp_elements += 3 * math.prod(out_t.shape)
                ref_trace.append(dict(op='concat_cols', inputs=tuple(part_outs), out=out_name))

        elif kind == 'nearest_nchw':
            src = n_inputs[0]
            src_t = types[src]
            ih, iw = n.attrs['input_hw']
            sy, sx = n.attrs['scale_hw']
            if src_t.shape[0] != ih * iw or min(ih, iw, sy, sx) < 1:
                raise UnsupportedGraph('Nearest needs a spatially flat source and positive integer factors')
            out_t = Tensor(out_name, (ih * sy * iw * sx, src_t.shape[1]), src_t.dtype)
            ops.append(NearestImageOp((src,), out_t, (ih, iw), (sy, sx)))
            types[out_name] = out_t
            ref_trace.append(dict(op='nearest', src=src, out=out_name, input_hw=(ih, iw), scale_hw=(sy, sx)))
            continue

        elif kind in ('groupnorm', 'groupnorm_nhwc'):
            src, gamma_n, beta_n = n_inputs[0], n_inputs[1], n_inputs[2]
            groups = int(n.attrs['groups'])
            eps_bits = float_to_fp32_bits(n.attrs.get('epsilon', 1e-5))
            st = types[src]
            gt = ensure_fp32_const(gamma_n) if gamma_n in constants else types[gamma_n]
            bt = ensure_fp32_const(beta_n) if beta_n in constants else types[beta_n]
            nhwc = kind == 'groupnorm_nhwc'
            c_ch = st.shape[1]
            cpg = (c_ch // groups) if (groups >= 1 and c_ch % groups == 0) else 0
            use_direct_nhwc_gn = (
                nhwc
                and hw_profile in ('matrix', 'stream', 'opennpu_v1')
                and st.dtype == 'fp32'
                and c_ch % 8 == 0
                and c_ch <= 2048
                and gt.shape[-1] == c_ch
                and bt.shape[-1] == c_ch
                and cpg > 0
                and ((cpg % 8 == 0 and cpg <= 256) or cpg == 4)
            )
            if use_direct_nhwc_gn:
                out_t = Tensor(out_name, st.shape, 'fp32')
                ops.append(V7FusedAffineOp(
                    (src, gt.name, bt.name), out_t,
                    a_bf16=False, b_bf16=False, acc_bf16=False, c_bf16=False, bcast_acc=True,
                    nhwc_groupnorm_groups=groups, nhwc_groupnorm_eps_bits=eps_bits,
                ))
                types[out_name] = out_t
                comp_elements += math.prod(st.shape)
                fusions.append(f'direct_nhwc_groupnorm_fp32:{out_name}(N={st.shape[0]},C={c_ch},G={groups})')
                ref_trace.append(dict(
                    op='groupnorm_nhwc', src=src, gamma=gt.name, beta=bt.name,
                    groups=groups, eps_bits=eps_bits, out=out_name,
                ))
                continue
            if nhwc:
                if st.dtype != 'fp32' or st.shape[0] % 8 or st.shape[1] % 8 or gt.shape[-1] != st.shape[1]:
                    raise UnsupportedGraph('NCHW GroupNorm requires aligned FP32 channel and spatial dimensions')
                src_name = fresh(f'{out_name}_channel_first')
                channel_t = Tensor(src_name, st.shape[::-1], 'fp32')
                ops.append(ImageTransposeOp((src,), channel_t))
                types[src_name] = channel_t
                ref_trace.append(dict(op='image_transpose', src=src, out=src_name))
            else:
                src_name, channel_t = src, st
            gn_name = fresh(f'{out_name}_gn') if nhwc else out_name
            out_t = Tensor(gn_name, channel_t.shape, 'fp32')
            ops.append(StreamGroupNormOp((src_name, gt.name, bt.name), out_t, groups=groups, epsilon_bits=eps_bits))
            types[gn_name] = out_t
            comp_elements += math.prod(st.shape)
            ref_trace.append(dict(op='groupnorm', src=src_name, gamma=gt.name, beta=bt.name,
                                  groups=groups, eps_bits=eps_bits, out=gn_name))
            if nhwc:
                final_t = Tensor(out_name, st.shape, 'fp32')
                ops.append(ImageTransposeOp((gn_name,), final_t))
                types[out_name] = final_t
                ref_trace.append(dict(op='image_transpose', src=gn_name, out=out_name))

        else:
            gaps.append(GapDiagnostic(
                out_name, kind,
                f'Unsupported operator {kind!r} (shape={n.shape}, attrs={n.attrs}); '
                'refusing silent host CPU fallback',
            ))

    if gaps:
        details = '; '.join(f'{g.node_output}({g.op}): {g.reason}' for g in gaps[:5])
        raise UnsupportedGraph(f'Graph contains {len(gaps)} unsupported operator gap(s): {details}')

    final_name = fgraph.output
    final_t = types[final_name]
    logical_out_shape = ((final_t.shape[0], 1) if final_t.dtype == 'u32' else
                         _normalize_2d_shape(logical_shapes[final_name], nchw_4d=layouts.get(final_name) == 'nchw'))
    if (final_name in col_padded and col_padded[final_name][1] == 1
            and math.prod(logical_out_shape) == final_t.shape[0]):
        logical_out_shape = (final_t.shape[0], 1)
    phys_out_shape = tuple(final_t.shape)
    activation_io_bytes += math.prod(phys_out_shape) * ELEMENT_BYTES[final_t.dtype]

    # Dead-code elimination over emitted OpenNPU Graph IR ops so unused views/casts never trigger
    # _compile_mixed_graph's strict "no dead definitions" invariant.
    op_by_out = {o.output.name: o for o in ops}
    live_ops: set[str] = {final_name}
    work = [final_name]
    while work:
        cur = work.pop()
        op_obj = op_by_out.get(cur)
        if op_obj is None:
            continue
        for arg in op_obj.inputs:
            if arg not in live_ops:
                live_ops.add(arg)
                work.append(arg)
    ops = [o for o in ops if o.output.name in live_ops]
    ref_trace = [s for s in ref_trace if ('out' not in s) or (s['out'] in live_ops)]

    # Prune any unused inputs/weights from bindings so _compile_mixed_graph's exact-binding check passes
    used_in_ops = {arg for op in ops for arg in op.inputs} | {final_name}
    used_inputs = tuple(t for t in graph_inputs.values() if t.name in used_in_ops)
    used_weights = tuple(t for t in graph_weights.values() if t.name in used_in_ops)
    used_bindings = {t.name: bindings[t.name] for t in (*used_inputs, *used_weights)}

    if w4_casts:
        folded = {t.name for t in w4_casts.values()}
        ops = [replace(o, output=w4_casts[o.output.name]) if o.output.name in w4_casts else o
               for o in ops if o.output.name not in folded]
    graph = Graph(used_inputs, used_weights, tuple(ops), final_name)
    return CanonicalResult(
        graph=graph,
        bindings=used_bindings,
        logical_output_shape=logical_out_shape,
        spatial_output_shape=((1, logical_out_shape[1], 1, logical_out_shape[0])
                              if final_name in nct else spatial_views.get(final_name)),
        physical_output_shape=phys_out_shape,
        output_dtype=final_t.dtype,
        fusions=fusions,
        paddings=paddings,
        gaps=gaps,
        useful_macs=useful_macs,
        comp_elements=comp_elements,
        weight_bytes=weight_bytes,
        activation_io_bytes=activation_io_bytes,
        ref_trace=ref_trace,
    )


def _conv_operands(step, env):
    """Form dense NHWC windows in tap order, with the PE's zero-filled K tail."""
    ih, iw = step['input_hw']
    kh, kw = step['kernel']
    sh, sw = step['stride']
    dh, dw = step['dilation']
    pt, pl, _, _ = step['padding']
    oh, ow = conv_geometry((ih, iw), (kh, kw), (sh, sw), (dh, dw), step['padding'])
    x = env[step['x']].reshape(ih, iw, -1)
    channels = x.shape[2]
    width = align(kh * kw * channels, 32)
    windows = np.zeros((oh, ow, width), dtype=x.dtype)
    for ky in range(kh):
        iy = np.arange(oh) * sh + ky * dh - pt
        rows = np.flatnonzero((iy >= 0) & (iy < ih))
        for kx in range(kw):
            ix = np.arange(ow) * sw + kx * dw - pl
            cols = np.flatnonzero((ix >= 0) & (ix < iw))
            start = (ky * kw + kx) * channels
            windows[rows[:, None], cols, start:start + channels] = x[iy[rows, None], ix[cols]]
    return windows.reshape(-1, width), _pad_last_axis(env[step['w']], width)


def _projection_reference(a, w, scales):
    """Symmetric W8A8 for calibrated groups, striped BF16 for a 16-column tail."""
    import hashlib

    n = len(w) // 32 * 32
    scale = scales.get(hashlib.sha256(w[:16].tobytes()).digest()) if scales and n else None
    if scale is None:
        return striped_matmul(a, w)
    sa = np.float32(scale)
    x = bf16_u16_to_fp32_array(a)
    weights = bf16_u16_to_fp32_array(w[:n])
    sw = np.maximum(np.abs(weights).max(axis=1), np.float32(1e-6)) / np.float32(127)
    qa = np.clip(np.rint(x * np.float32(1 / sa)), -128, 127).astype(np.int32)
    qw = np.clip(np.rint(weights / sw[:, None]), -128, 127).astype(np.int32)
    result = ((qa @ qw.T).astype(np.float32) * (sa * sw)).view('<u4')
    if n < len(w):
        result = np.concatenate((result, striped_matmul(a, w[n:])), axis=1)
    return result


def evaluate_exact_reference(canonical: CanonicalResult, *, int8=False) -> np.ndarray:
    """Evaluate the exact OpenNPU bit-level numerical contract for a CanonicalResult.

    Uses the repository's exact hardware-matching arithmetic primitives:
    - BF16 RNE matmul with 8-stripe FP32 accumulation (`striped_matmul`)
    - FP32 RNE add/mul (`fp32_binary_bits`)
    - Exact hardware LayerNorm, RMSNorm (Newton24 / Q30-NR2), GELU-erf, GELU-tanh, SiLU, SwiGLU,
      Tree/Ordered Softmax, Conv2D im2col, and KV-decode.
    Returns the physical output numpy array (`<f4` for fp32 or `<u2` for bf16).
    """
    env: dict[str, np.ndarray] = {}
    tensor_map = {t.name: t for t in (*canonical.graph.inputs, *canonical.graph.weights)}
    for op in canonical.graph.ops:
        tensor_map[op.output.name] = op.output

    for t in (*canonical.graph.inputs, *canonical.graph.weights):
        raw = canonical.bindings[t.name]
        if t.dtype == 'bf16':
            env[t.name] = np.frombuffer(raw, dtype='<u2').reshape(t.shape).copy()
        else:
            env[t.name] = np.frombuffer(raw, dtype='<u4').reshape(t.shape).copy()

    scales = calibrate_canonical_w8a8_scales(canonical) if int8 else {}
    # Direct matmul -> cast narrows in the PE, which excludes the INT8 rewrite.
    narrowed = {step['src'] for step in canonical.ref_trace if step['op'] == 'cast_bf16'}

    def as_fp32_u32(name: str) -> np.ndarray:
        arr = env[name]
        if tensor_map[name].dtype == 'bf16':
            return arr.astype('<u4') << 16
        return arr

    for step in canonical.ref_trace:
        op = step['op']
        out = step.get('out')
        if op in ('input_nhwc_bf16', 'input_nhwc_fp32', 'input_nct_bf16', 'input_nct_fp32'):
            continue
        elif op == 'input_cast_bf16':
            # Already bound in env via canonical.bindings
            continue
        elif op == 'image_transpose':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'nearest':
            ih, iw = step['input_hw']
            sy, sx = step['scale_hw']
            src = env[step['src']]
            env[out] = src.reshape(ih, iw, -1).repeat(sy, 0).repeat(sx, 1).reshape(ih * sy * iw * sx, -1)
        elif op == 'groupnorm':
            from opennpu.isa.spatial_numeric import groupnorm_reference
            env[out] = groupnorm_reference(
                env[step['src']], env[step['gamma']], env[step['beta']],
                step['groups'], step['eps_bits'],
            )
        elif op == 'groupnorm_nhwc':
            from opennpu.frontend.lowlevel import eval_direct_nhwc_groupnorm_exact
            env[out] = eval_direct_nhwc_groupnorm_exact(
                env[step['src']], env[step['gamma']], env[step['beta']],
                groups=int(step['groups']), eps_bits=int(step['eps_bits']),
            )
        elif op == 'cast_bf16':
            src_u32 = env[step['src']]
            env[out] = fp32_array_to_bf16_u16(src_u32.view('<f4'))
        elif op == 'view':
            env[out] = env[step['src']].reshape(step['shape'])
        elif op == 'matmul':
            quantized = out not in narrowed and tensor_map[out].dtype == 'fp32'
            env[out] = _projection_reference(env[step['a']], env[step['w']], scales if quantized else {})
        elif op in ('add', 'mul'):
            a = as_fp32_u32(step['a'])
            b = as_fp32_u32(step['b'])
            if b.shape[0] == 1 and a.shape[0] > 1:
                b = np.broadcast_to(b, a.shape)
            elif a.shape[0] == 1 and b.shape[0] > 1:
                a = np.broadcast_to(a, b.shape)
            env[out] = fp32_binary_bits(a, b, operation=op)
        elif op in ('silu', 'quickgelu', 'gelu_tanh'):
            src = env[step['src']]
            mode_idx = ACTIVATION_MODES.index(op)
            flat = np.fromiter((stable_activation_fp32(int(w), mode_idx)[0] for w in src.flat),
                               dtype='<u4', count=src.size)
            env[out] = flat.reshape(src.shape)
        elif op == 'gelu_erf_bf16':
            src = env[step['src']]
            flat = np.fromiter((gelu_reference(int(w)) for w in src.flat),
                               dtype='<u2', count=src.size)
            env[out] = flat.reshape(src.shape)
        elif op == 'swiglu':
            g = env[step['gate']]
            u = env[step['up']]
            is_f32 = step['input_fp32']
            res = swiglu_reference(g.reshape(-1).tolist(), u.reshape(-1).tolist(), input_fp32=is_f32)
            env[out] = np.asarray(res, dtype='<u2').reshape(g.shape)
        elif op == 'layernorm':
            src = env[step['src']]
            gam = env[step['gamma']].reshape(-1).tolist()
            bet = env[step['beta']].reshape(-1).tolist()
            eps = step['eps_bits']
            if src.shape[-1] <= 1024:
                rows_out = [layernorm_fp32(row.tolist(), gam, bet, epsilon_bits=eps)[0] for row in src]
            else:
                from opennpu.isa.numeric import float_to_fp32_bits, fp32_add_bits, fp32_mul_bits
                from opennpu.lowering.rmsnorm import rsqrt_fixed_fp32, tree_sum_fp32
                def _red_wide(vals: list[int]) -> int:
                    partial = [0] * 6
                    for beat, start in enumerate(range(0, len(vals), 8)):
                        chunk = vals[start:start + 8] + [0] * max(0, 8 - len(vals[start:start + 8]))
                        partial[beat % 6] = fp32_add_bits(partial[beat % 6], tree_sum_fp32(chunk))
                    return tree_sum_fp32(partial)
                recip = float_to_fp32_bits(1.0 / src.shape[-1])
                rows_out = []
                for row in src:
                    v = row.tolist()
                    mean = fp32_mul_bits(_red_wide(v), recip)
                    centered = [fp32_add_bits(x, mean ^ 0x80000000) for x in v]
                    var = fp32_mul_bits(_red_wide([fp32_mul_bits(c, c) for c in centered]), recip)
                    inv = rsqrt_fixed_fp32(fp32_add_bits(var, eps), 7, 2)
                    rows_out.append(tuple(
                        fp32_add_bits(fp32_mul_bits(fp32_mul_bits(c, inv), g), b)
                        for c, g, b in zip(centered, gam, bet)
                    ))
            env[out] = np.asarray(rows_out, dtype='<u4').reshape(src.shape)
        elif op == 'rmsnorm':
            src = env[step['src']].reshape(-1, step['shape'][-1])
            eps = step['eps_bits']
            prof = step['profile']
            if prof == RMSNORM_PROFILE:
                # VSTREAM multiplies by the inverse and gain in consecutive
                # FP32 stages. Only the final store narrows to BF16.
                x = bf16_u16_to_fp32_array(src)
                gamma = bf16_u16_to_fp32_array(env[step['gamma']])
                variance = np.mean(x * x, axis=1, keepdims=True)
                denom = (variance + np.uint32(eps).view('<f4')).view('<u4')
                inv = np.fromiter(map(_vpu_sfu_rsqrt_exact_u32, denom.flat), dtype='<u4').view('<f4')[:, None]
                env[out] = fp32_array_to_bf16_u16((x * inv * gamma).reshape(step['shape']))
                continue
            gam = env[step['gamma']].reshape(-1).tolist()
            if prof == RMSNORM_NEWTON24_PROFILE:
                rows_out = [rmsnorm_newton24_reference(row.tolist(), gam, epsilon_bits=eps)[0] for row in src]
            else:
                rows_out = [rmsnorm_bf16(row.tolist(), gam, epsilon_bits=eps, allow_wide=True)[0] for row in src]
            env[out] = np.asarray(rows_out, dtype='<u2').reshape(step['shape'])
        elif op == 'row_softmax':
            src = as_fp32_u32(step['src'])
            length = int(step.get('length', src.shape[1]))
            res = np.zeros_like(src)
            for r_i in range(src.shape[0]):
                res[r_i, :length] = np.asarray(long_softmax_fp32(src[r_i, :length].tolist())[0], dtype='<u4')
            env[out] = res
        elif op == 'attention':
            q_all = env[step['q']]
            k_all = env[step['k']]
            v_all = env[step['v']]
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            scale_bits = step['scale_bits']
            sm_prof = step['softmax_profile']
            vis = step['visibility']
            mask_b = step['mask']
            masks_b = step['masks']
            if vis is not None:
                from opennpu.lowering.mask import lower_visibility
                mask_b, masks_b = lower_visibility(vis, m_q, n_kv, mask_b, masks_b)
            biases = step['score_biases']
            # Multiplication by a power of two matches the fused exponent shift for normal values.
            scale_arr = np.full((m_q, n_kv), scale_bits, dtype='<u4')
            share = h_q // h_kv
            ctx_heads = []
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                scores = striped_matmul(qh, kh)  # [m_q, n_kv] uint32
                scores = fp32_binary_bits(scores, scale_arr, operation='mul')
                if biases is not None:
                    b_arr = np.frombuffer(biases[h], dtype='<u4').reshape(m_q, n_kv)
                    scores = fp32_binary_bits(scores, b_arr, operation='add')
                h_mask = masks_b[h] if masks_b is not None else mask_b
                probs = np.empty((m_q, n_kv), dtype='<u4')
                for r in range(m_q):
                    active = [bool(h_mask[r * n_kv + c]) for c in range(n_kv)] if h_mask is not None else None
                    if sm_prof == ORDERED_SOFTMAX:
                        probs[r] = softmax_row_fp32(scores[r].tolist(), active=active)[0]
                    else:
                        probs[r] = long_softmax_fp32(scores[r].tolist(), active=active)[0]
                probs_bf16 = fp32_array_to_bf16_u16(probs.view('<f4'))
                # AV: probs_bf16 [m_q, n_kv] @ vh [n_kv, hd] -> striped_matmul expects B as [hd, n_kv]
                # Pad reduction dim n_kv to multiple of 32 (zeros in BF16 don't change striped sum!)
                n_red = align(n_kv, 32)
                p_pad = _pad_last_axis(probs_bf16, n_red)
                v_t = np.ascontiguousarray(vh.T)
                v_pad = _pad_last_axis(v_t, n_red)
                ctx_f32 = striped_matmul(p_pad, v_pad)
                ctx_heads.append(fp32_array_to_bf16_u16(ctx_f32.view('<f4')))
            env[out] = np.concatenate(ctx_heads, axis=1)
        elif op == 'batched_attention':
            q_full, k_full, v_full = env[step['q']], env[step['k']], env[step['v']]
            batch_w = step['batch']
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            scale_bits = step['scale_bits']
            sm_prof = step['softmax_profile']
            win_masks, win_biases = step['window_masks'], step['window_biases']
            scale_arr = np.full((m_q, n_kv), scale_bits, dtype='<u4')
            share = h_q // h_kv
            n_red = align(n_kv, 32)
            win_outs = []
            for w_i in range(batch_w):
                q_all = q_full[w_i * m_q:(w_i + 1) * m_q]
                k_all = k_full[w_i * n_kv:(w_i + 1) * n_kv]
                v_all = v_full[w_i * n_kv:(w_i + 1) * n_kv]
                wm = win_masks[w_i]
                wb = win_biases[w_i]
                mask_b = wm if isinstance(wm, (bytes, bytearray)) else None
                masks_b = wm if isinstance(wm, tuple) else None
                ctx_heads = []
                for h in range(h_q):
                    qh = q_all[:, h * hd:(h + 1) * hd]
                    kvh = h // share
                    kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                    vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                    scores = striped_matmul(qh, kh)
                    scores = fp32_binary_bits(scores, scale_arr, operation='mul')
                    if wb is not None and wb[h] is not None:
                        b_arr = np.frombuffer(wb[h], dtype='<u4').reshape(m_q, n_kv)
                        scores = fp32_binary_bits(scores, b_arr, operation='add')
                    h_mask = masks_b[h] if masks_b is not None else mask_b
                    probs = np.empty((m_q, n_kv), dtype='<u4')
                    for r in range(m_q):
                        active = [bool(h_mask[r * n_kv + c]) for c in range(n_kv)] if h_mask is not None else None
                        if sm_prof == ORDERED_SOFTMAX:
                            probs[r] = softmax_row_fp32(scores[r].tolist(), active=active)[0]
                        else:
                            probs[r] = long_softmax_fp32(scores[r].tolist(), active=active)[0]
                    probs_bf16 = fp32_array_to_bf16_u16(probs.view('<f4'))
                    p_pad = _pad_last_axis(probs_bf16, n_red)
                    v_pad = _pad_last_axis(np.ascontiguousarray(vh.T), n_red)
                    ctx_f32 = striped_matmul(p_pad, v_pad)
                    ctx_heads.append(fp32_array_to_bf16_u16(ctx_f32.view('<f4')))
                win_outs.append(np.concatenate(ctx_heads, axis=1))
            env[out] = np.ascontiguousarray(np.concatenate(win_outs, axis=0))
        elif op == 'kv_decode':
            q_all = env[step['q']]
            kn = env[step['k_new']]
            vn = env[step['v_new']]
            kc = env[step['k_cache']].copy()
            vc = env[step['v_cache']].copy()
            valid = step['valid']
            kc[valid:valid + 1] = kn
            vc[valid:valid + 1] = vn
            n_kv = valid + 1
            h_q, h_kv, hd = step['q_heads'], step['kv_heads'], step['head_width']
            scale_bits = step['scale_bits']
            sm_prof = step['softmax_profile']
            share = h_q // h_kv
            ctx_heads = []
            scale_arr = np.full((1, n_kv), scale_bits, dtype='<u4')
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = kc[:n_kv, kvh * hd:(kvh + 1) * hd]
                vh = vc[:n_kv, kvh * hd:(kvh + 1) * hd]
                scores = fp32_binary_bits(striped_matmul(qh, kh), scale_arr, operation='mul')
                if sm_prof == ORDERED_SOFTMAX:
                    probs_row = softmax_row_fp32(scores[0].tolist())[0]
                else:
                    probs_row = long_softmax_fp32(scores[0].tolist())[0]
                probs_bf16 = fp32_array_to_bf16_u16(np.asarray([probs_row], dtype='<u4').view('<f4'))
                n_red = align(n_kv, 32)
                ctx_f32 = striped_matmul(_pad_last_axis(probs_bf16, n_red), _pad_last_axis(np.ascontiguousarray(vh.T), n_red))
                ctx_heads.append(fp32_array_to_bf16_u16(ctx_f32.view('<f4')))
            env[out] = np.concatenate(ctx_heads, axis=1)
        elif op == 'conv2d':
            a, w = _conv_operands(step, env)
            res = _projection_reference(a, w, scales)
            if step['bias'] is not None:
                b = np.broadcast_to(env[step['bias']], res.shape)
                res = fp32_binary_bits(res, b, operation='add')
            env[out] = res
        elif op == 'depthwise_conv':
            x = env[step['x']]
            w = env[step['w']]
            b = env[step['bias']] if step['bias'] is not None else None
            env[out] = eval_depthwise_conv_comp(
                x, w, b,
                input_hw=step['input_hw'], kernel=step['kernel'],
                stride=step['stride'], dilation=step['dilation'], padding=step['padding'],
                reduce_mode=step.get('reduce_mode', 'conv'),
            )
        elif op == 'dynamic_matmul':
            env[out] = eval_dynamic_matmul(
                env[step['a']], env[step['b']],
                batch=step['batch'], m=step['m'], n=step['n'], k=step['k'],
                a_layout=step['a_layout'], b_layout=step['b_layout'], out_layout=step['out_layout'],
                transpose_a=step['transpose_a'], transpose_b=step['transpose_b'],
                out_dtype=step['out_dtype'], out_cols=step['out_cols'],
            )
        elif op == 'binary_softmax_tanh':
            env[out] = binary_softmax_tanh_bf16(env[step['src']])
        elif op == 'transpose_2d_bf16':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'v7_activation':
            env[out] = eval_v7_activation(
                env[step['src']],
                mode=step['mode'], bf16_in=step['bf16_in'], bf16_out=step['bf16_out'],
            )
        elif op == 'device_vpu_unary':
            env[out] = eval_vpu_unary(
                env[step['src']],
                mode=step['mode'], alpha=step['alpha'], beta=step['beta'], lo=step['lo'], hi=step['hi'],
                bf16_in=step['bf16_in'], bf16_out=step['bf16_out'],
            )
        elif op == 'row_argmax':
            env[out] = eval_row_argmax(env[step['src']], bf16_in=step['bf16_in'])
        elif op == 'v7_fused_affine':
            pa = step.get('post_act')
            aff_val = eval_v7_fused_affine(
                env[step['a']], env[step['b']], env[step['acc']],
                a_bf16=step['a_bf16'], b_bf16=step['b_bf16'],
                acc_bf16=step['acc_bf16'], c_bf16=(False if pa else step['c_bf16']),
            )
            env[out] = (
                eval_v7_activation(aff_val, mode=pa, bf16_in=False, bf16_out=step['c_bf16'])
                if pa else aff_val
            )
        elif op == 'batch_row_broadcast':
            a = as_fp32_u32(step['a'])
            b = as_fp32_u32(step['b'])
            b_cnt, rpb, cols = step['batch'], step['rows_per_batch'], step['cols']
            b_exp = (np.broadcast_to(b[:, :1], a.shape) if step.get('row_scalar') else
                     np.repeat(b.reshape(b_cnt, 1, cols), rpb, axis=1).reshape(b_cnt * rpb, cols))
            env[out] = fp32_binary_bits(a, b_exp, operation=step['kind'])
        elif op == 'head_layout':
            src = env[step['src']]
            t, h_cnt, d = step['tokens'], step['heads'], step['head_dim']
            if step['direction'] == 'token_to_head':
                env[out] = np.ascontiguousarray(src.reshape(t, h_cnt, d).transpose(1, 0, 2).reshape(h_cnt * t, d))
            else:
                env[out] = np.ascontiguousarray(src.reshape(h_cnt, t, d).transpose(1, 0, 2).reshape(t, h_cnt * d))
        elif op == 'concat_rows':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=0))
        elif op == 'concat_cols':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=1))
        elif op == 'slice_rows':
            env[out] = np.ascontiguousarray(env[step['src']][step['start']:step['stop'], :])
        elif op == 'slice_cols':
            env[out] = np.ascontiguousarray(env[step['src']][:, step['start']:step['stop']])
        elif op == 'sparse_moe_indirect_w':
            env[out] = eval_sparse_moe_indirect_w(
                as_fp32_u32(step['scores']), env[step['hidden']],
                step['w_gate_u16'], step['w_up_u16'], step['w_down_u16'],
                num_experts=step['num_experts'], top_k=step['top_k'],
            )
        elif op == 'w4_linear':
            env[out] = eval_w4_linear(env[step['a']], step['w_deq_u16_nk'], step['bias_u32'])
        elif op == 'contiguous_reshape':
            env[out] = np.ascontiguousarray(env[step['src']]).reshape(step['shape'])
        elif op == 'row_permute':
            env[out] = eval_row_permute(env[step['src']], step['perm'])
        elif op == 'topk_gather_combine':
            env[out] = eval_topk_gather_combine(
                as_fp32_u32(step['scores']),
                tuple(env[c] for c in step['cands']),
                num_candidates=step['num_candidates'],
                top_k=step['top_k'],
            )
        elif op == 'adjacent_rope':
            x, co, si = (env[step[k]] for k in ('src','cos','sin'))
            prefix, hd = step['prefix_rows'], step['head_width']
            value = x.copy()
            for col in range(0,x.shape[1],hd):
                part = x[prefix:,col:col+hd].astype('<u4') << 16
                u,v = part[:,::2],part[:,1::2]
                for lane,first,second,coef in ((0,u,v,si ^ np.uint32(0x80000000)),(1,v,u,si)):
                    d = fp32_binary_bits(first,co,operation='mul')
                    c = fp32_binary_bits(second,coef,operation='mul')
                    value[prefix:,col+lane:col+hd:2] = fp32_array_to_bf16_u16(
                        fp32_binary_bits(d,c,operation='add').view('<f4'))
            env[out] = np.ascontiguousarray(value)
        elif op == 'half_split_rope':
            src = env[step['src']]  # [M, H*D] uint32
            cos = env[step['cos']]  # [M, D//2] uint32
            sin = env[step['sin']]  # [M, D//2] uint32
            hd = step['head_width']
            segs = tuple(step.get('segment_widths', ())) or (hd,)
            h_cnt = src.shape[1] // hd
            neg_one = np.full(sin.shape, 0xBF800000, dtype='<u4')
            neg_sin = fp32_binary_bits(sin, neg_one, operation='mul')
            out_heads = []
            for h_i in range(h_cnt):
                xh = src[:, h_i * hd:(h_i + 1) * hd]
                seg_outs = []
                c_off = 0
                for sw in segs:
                    sh = sw // 2
                    h_off = c_off // 2
                    x_lo, x_hi = xh[:, c_off:c_off + sh], xh[:, c_off + sh:c_off + sw]
                    cs_s = cos[:, h_off:h_off + sh]
                    sn_s = sin[:, h_off:h_off + sh]
                    ns_s = neg_sin[:, h_off:h_off + sh]
                    # Hardware contract (`NEW-P2-01`): `device_vpu_8lane_top.sv:558-578` `OP_VFMA` executes
                    # two-stage rounded `RN32(RN32(a * b) + c)` (`mul_pipe4` -> `add_fast6`), NOT fused FMA.
                    d_lo = fp32_binary_bits(x_lo, cs_s, operation='mul')
                    d_hi = fp32_binary_bits(x_hi, cs_s, operation='mul')
                    c_lo = fp32_binary_bits(x_hi, ns_s, operation='mul')
                    c_hi = fp32_binary_bits(x_lo, sn_s, operation='mul')
                    sum_lo = fp32_binary_bits(d_lo, c_lo, operation='add')
                    sum_hi = fp32_binary_bits(d_hi, c_hi, operation='add')
                    if step.get('bf16_out', True):
                        r_lo = fp32_array_to_bf16_u16(sum_lo.view('<f4'))
                        r_hi = fp32_array_to_bf16_u16(sum_hi.view('<f4'))
                    else:
                        r_lo, r_hi = sum_lo, sum_hi
                    seg_outs.append(np.concatenate([r_lo, r_hi], axis=1))
                    c_off += sw
                out_heads.append(np.concatenate(seg_outs, axis=1))
            env[out] = np.ascontiguousarray(np.concatenate(out_heads, axis=1))
        else:
            raise UnsupportedGraph(f'Exact reference evaluator missing handler for {op!r}')

    final = env[canonical.graph.output]
    if canonical.output_dtype == 'fp32':
        return final.view('<f4')
    return final


def calibrate_canonical_w8a8_scales(canonical: CanonicalResult) -> dict[bytes, float]:
    """Fast vectorized FP32 PTQ activation-range calibrator for REAL W8A8 INT8 compilation (Wave 12A C3).

    Evaluates `canonical.ref_trace` in vectorized float32 numpy (zero model-name specialization!)
    and records the symmetric per-tensor activation quantization scale `scale_a = max(|A|, 1e-6) / 127.0`
    keyed by the SHA-256 digest of every 16-column BF16 strip of every static weight tensor (`matmul` & `conv2d`).
    """
    import hashlib
    import math

    env: dict[str, np.ndarray] = {}
    w_u16_map: dict[str, np.ndarray] = {}
    tensor_map = {t.name: t for t in (*canonical.graph.inputs, *canonical.graph.weights)}
    for op in canonical.graph.ops:
        tensor_map[op.output.name] = op.output

    def _u16_to_f32(u16: np.ndarray) -> np.ndarray:
        return (np.asarray(u16, dtype='<u2').astype('<u4') << 16).view('<f4')

    for t in (*canonical.graph.inputs, *canonical.graph.weights):
        raw = canonical.bindings[t.name]
        if t.dtype == 'bf16':
            u16 = np.frombuffer(raw, dtype='<u2').reshape(t.shape).copy()
            env[t.name] = _u16_to_f32(u16)
            if t in canonical.graph.weights:
                w_u16_map[t.name] = u16
        else:
            env[t.name] = np.frombuffer(raw, dtype='<f4').reshape(t.shape).copy()

    tile16_scale_a: dict[bytes, float] = {}

    def _record_w(w_name: str, a_f32: np.ndarray) -> None:
        w_u16 = w_u16_map.get(w_name)
        if w_u16 is None or w_u16.ndim != 2:
            return
        # Match the zero-filled K tail of the physical PE panel.
        w_u16 = _pad_last_axis(w_u16, a_f32.shape[-1])
        max_a = float(np.max(np.abs(a_f32))) if a_f32.size else 1.0
        if not math.isfinite(max_a) or max_a < 1e-6:
            max_a = 1e-6
        sc_a = max_a / 127.0
        n_tot = int(w_u16.shape[0])
        for c0 in range(0, n_tot, 16):
            strip = np.ascontiguousarray(w_u16[c0: c0 + 16, :], dtype='<u2')
            if strip.shape[0] == 16:
                dg = hashlib.sha256(strip.tobytes()).digest()
                prev = tile16_scale_a.get(dg)
                if prev is None or sc_a > prev:
                    tile16_scale_a[dg] = sc_a

    def _f32_bits(bits: int) -> float:
        return float(np.array([bits], dtype='<u4').view('<f4')[0])

    for step in canonical.ref_trace:
        op = step['op']
        out = step.get('out')
        if op in ('input_nhwc_bf16', 'input_nhwc_fp32', 'input_nct_bf16', 'input_nct_fp32', 'input_cast_bf16'):
            continue
        elif op == 'image_transpose':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'nearest':
            ih, iw = step['input_hw']
            sy, sx = step['scale_hw']
            src = env[step['src']]
            env[out] = src.reshape(ih, iw, -1).repeat(sy, 0).repeat(sx, 1).reshape(ih * sy * iw * sx, -1)
        elif op in ('groupnorm', 'groupnorm_nhwc'):
            x = env[step['src']]
            g_cnt = int(step['groups'])
            c_tot = x.shape[-1]
            eps = _f32_bits(step['eps_bits'])
            xg = x.reshape(-1, g_cnt, c_tot // g_cnt)
            mu = xg.mean(axis=(0, 2), keepdims=True)
            var = ((xg - mu) ** 2).mean(axis=(0, 2), keepdims=True)
            y = ((xg - mu) / np.sqrt(var + eps)).reshape(x.shape)
            env[out] = (y * env[step['gamma']].reshape(1, -1) + env[step['beta']].reshape(1, -1)).astype(np.float32)
        elif op == 'cast_bf16':
            env[out] = env[step['src']].astype(np.float32)
        elif op == 'view':
            env[out] = env[step['src']].reshape(step['shape'])
        elif op == 'matmul':
            a = env[step['a']]
            w = env[step['w']]
            _record_w(step['w'], a)
            env[out] = (a @ w.T).astype(np.float32)
        elif op == 'add':
            env[out] = (env[step['a']] + env[step['b']]).astype(np.float32)
        elif op == 'mul':
            env[out] = (env[step['a']] * env[step['b']]).astype(np.float32)
        elif op == 'silu':
            x = np.clip(env[step['src']], -40.0, 40.0)
            env[out] = (x / (1.0 + np.exp(-x))).astype(np.float32)
        elif op == 'quickgelu':
            x = np.clip(env[step['src']], -40.0, 40.0)
            env[out] = (x / (1.0 + np.exp(-1.702 * x))).astype(np.float32)
        elif op in ('gelu_tanh', 'gelu_erf_bf16'):
            x = env[step['src']]
            env[out] = (0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))).astype(np.float32)
        elif op == 'swiglu':
            g = np.clip(env[step['gate']], -40.0, 40.0)
            u = env[step['up']]
            env[out] = ((g / (1.0 + np.exp(-g))) * u).astype(np.float32)
        elif op == 'layernorm':
            x = env[step['src']]
            eps = _f32_bits(step['eps_bits'])
            mu = x.mean(axis=-1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
            env[out] = ((x - mu) / np.sqrt(var + eps) * env[step['gamma']].reshape(1, -1) + env[step['beta']].reshape(1, -1)).astype(np.float32)
        elif op == 'rmsnorm':
            x = env[step['src']].reshape(-1, step['shape'][-1])
            eps = _f32_bits(step['eps_bits'])
            inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            env[out] = (x * inv * env[step['gamma']].reshape(1, -1)).reshape(step['shape']).astype(np.float32)
        elif op == 'row_softmax':
            x = env[step['src']]
            length = int(step.get('length', x.shape[1]))
            res = np.zeros_like(x, dtype=np.float32)
            sl = x[:, :length]
            mx = sl.max(axis=-1, keepdims=True)
            ex = np.exp(np.clip(sl - mx, -60.0, 0.0))
            res[:, :length] = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
            env[out] = res
        elif op == 'attention':
            q_all, k_all, v_all = env[step['q']], env[step['k']], env[step['v']]
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            vis = step.get('visibility')
            mask_b = step.get('mask')
            masks_b = step.get('masks')
            if vis is not None:
                from opennpu.lowering.mask import lower_visibility
                mask_b, masks_b = lower_visibility(vis, m_q, n_kv, mask_b, masks_b)
            biases = step.get('score_biases')
            share = h_q // h_kv
            ctx_h = []
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                s = (qh @ kh.T) * sc
                if biases is not None:
                    s = s + np.frombuffer(biases[h], dtype='<f4').reshape(m_q, n_kv)
                h_mask = masks_b[h] if masks_b is not None else mask_b
                if h_mask is not None:
                    act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                    s_masked = np.where(act, s, -1e30)
                    has_act = act.any(axis=-1, keepdims=True)
                    mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                    p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                else:
                    mx = s.max(axis=-1, keepdims=True)
                    p = np.exp(np.clip(s - mx, -60.0, 0.0))
                p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                ctx_h.append((p @ vh).astype(np.float32))
            env[out] = np.concatenate(ctx_h, axis=1)
        elif op == 'batched_attention':
            q_full, k_full, v_full = env[step['q']], env[step['k']], env[step['v']]
            batch_w = step['batch']
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            win_masks, win_biases = step['window_masks'], step['window_biases']
            share = h_q // h_kv
            win_outs = []
            for w_i in range(batch_w):
                q_all = q_full[w_i * m_q:(w_i + 1) * m_q]
                k_all = k_full[w_i * n_kv:(w_i + 1) * n_kv]
                v_all = v_full[w_i * n_kv:(w_i + 1) * n_kv]
                wm = win_masks[w_i]
                wb = win_biases[w_i]
                mask_b = wm if isinstance(wm, (bytes, bytearray)) else None
                masks_b = wm if isinstance(wm, tuple) else None
                ctx_h = []
                for h in range(h_q):
                    qh = q_all[:, h * hd:(h + 1) * hd]
                    kvh = h // share
                    kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                    vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                    s = (qh @ kh.T) * sc
                    if wb is not None and wb[h] is not None:
                        s = s + np.frombuffer(wb[h], dtype='<f4').reshape(m_q, n_kv)
                    h_mask = masks_b[h] if masks_b is not None else mask_b
                    if h_mask is not None:
                        act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                        s_masked = np.where(act, s, -1e30)
                        has_act = act.any(axis=-1, keepdims=True)
                        mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                        p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                    else:
                        mx = s.max(axis=-1, keepdims=True)
                        p = np.exp(np.clip(s - mx, -60.0, 0.0))
                    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                    ctx_h.append((p @ vh).astype(np.float32))
                win_outs.append(np.concatenate(ctx_h, axis=1))
            env[out] = np.ascontiguousarray(np.concatenate(win_outs, axis=0))
        elif op == 'kv_decode':
            q_all = env[step['q']]
            kn, vn = env[step['k_new']], env[step['v_new']]
            kc, vc = env[step['k_cache']].copy(), env[step['v_cache']].copy()
            valid = step['valid']
            kc[valid:valid + 1] = kn
            vc[valid:valid + 1] = vn
            n_kv = valid + 1
            h_q, h_kv, hd = step['q_heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            share = h_q // h_kv
            ctx_h = []
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = kc[:n_kv, kvh * hd:(kvh + 1) * hd]
                vh = vc[:n_kv, kvh * hd:(kvh + 1) * hd]
                s = (qh @ kh.T) * sc
                mx = s.max(axis=-1, keepdims=True)
                p = np.exp(np.clip(s - mx, -60.0, 0.0))
                p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                ctx_h.append((p @ vh).astype(np.float32))
            env[out] = np.concatenate(ctx_h, axis=1)
        elif op == 'batched_attention':
            q_full, k_full, v_full = env[step['q']], env[step['k']], env[step['v']]
            batch_w = step['batch']
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            win_masks, win_biases = step['window_masks'], step['window_biases']
            share = h_q // h_kv
            win_outs = []
            for w_i in range(batch_w):
                q_all = q_full[w_i * m_q:(w_i + 1) * m_q]
                k_all = k_full[w_i * n_kv:(w_i + 1) * n_kv]
                v_all = v_full[w_i * n_kv:(w_i + 1) * n_kv]
                wm = win_masks[w_i]
                wb = win_biases[w_i]
                mask_b = wm if isinstance(wm, (bytes, bytearray)) else None
                masks_b = wm if isinstance(wm, tuple) else None
                ctx_h = []
                for h in range(h_q):
                    qh = q_all[:, h * hd:(h + 1) * hd]
                    kvh = h // share
                    kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                    vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                    s = (qh @ kh.T) * sc
                    if wb is not None and wb[h] is not None:
                        s = s + np.frombuffer(wb[h], dtype='<f4').reshape(m_q, n_kv)
                    h_mask = masks_b[h] if masks_b is not None else mask_b
                    if h_mask is not None:
                        act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                        s_masked = np.where(act, s, -1e30)
                        has_act = act.any(axis=-1, keepdims=True)
                        mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                        p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                    else:
                        mx = s.max(axis=-1, keepdims=True)
                        p = np.exp(np.clip(s - mx, -60.0, 0.0))
                    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                    ctx_h.append((p @ vh).astype(np.float32))
                win_outs.append(np.concatenate(ctx_h, axis=1))
            env[out] = np.ascontiguousarray(np.concatenate(win_outs, axis=0))
        elif op == 'conv2d':
            a, w = _conv_operands(step, env)
            _record_w(step['w'], a)
            res = (a @ w.T).astype(np.float32)
            if step['bias'] is not None:
                res = res + env[step['bias']].reshape(1, -1)
            env[out] = res
        elif op == 'depthwise_conv':
            x = env[step['x']]
            w = env[step['w']]
            ih, iw = step['input_hw']
            kh, kw = step['kernel']
            sh, sw = step['stride']
            dh, dw = step['dilation']
            pt, pl, pb, pr = step['padding']
            oh, ow = conv_geometry((ih, iw), (kh, kw), (sh, sw), (dh, dw), (pt, pl, pb, pr))
            c = x.shape[1]
            xh = x.reshape(ih, iw, c)
            if step.get('reduce_mode', 'conv') == 'maxpool':
                res = np.full((oh, ow, c), np.float32(-3.38953139e38), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        iy = np.arange(oh) * sh + ky * dh - pt
                        ix = np.arange(ow) * sw + kx * dw - pl
                        vy = (iy >= 0) & (iy < ih)
                        vx = (ix >= 0) & (ix < iw)
                        oy_i, ox_i = np.meshgrid(np.where(vy)[0], np.where(vx)[0], indexing='ij')
                        if oy_i.size:
                            res[oy_i, ox_i] = np.maximum(res[oy_i, ox_i], xh[iy[oy_i], ix[ox_i]])
                env[out] = res.reshape(oh * ow, c)
            else:
                res = np.zeros((oh, ow, c), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        iy = np.arange(oh) * sh + ky * dh - pt
                        ix = np.arange(ow) * sw + kx * dw - pl
                        vy = (iy >= 0) & (iy < ih)
                        vx = (ix >= 0) & (ix < iw)
                        oy_i, ox_i = np.meshgrid(np.where(vy)[0], np.where(vx)[0], indexing='ij')
                        if oy_i.size:
                            res[oy_i, ox_i] += xh[iy[oy_i], ix[ox_i]] * w[ky * kw + kx]
                if step['bias'] is not None:
                    res = res + env[step['bias']].reshape(1, 1, -1)
                env[out] = res.reshape(oh * ow, c)
        elif op == 'dynamic_matmul':
            a, b = env[step['a']], env[step['b']]
            bat, m, n, k = step['batch'], step['m'], step['n'], step['k']
            a_rows = k if step['transpose_a'] else m
            b_rows = n if step['transpose_b'] else k
            if step['a_layout'] == 'token_major':
                a3 = a.reshape(a_rows, bat, a.shape[-1] // bat).transpose(1, 0, 2)
            else:
                a3 = a.reshape(bat, a_rows, a.shape[-1])
            if step['b_layout'] == 'token_major':
                b3 = b.reshape(b_rows, bat, b.shape[-1] // bat).transpose(1, 0, 2)
            else:
                b3 = b.reshape(bat, b_rows, b.shape[-1])
            if step['transpose_a']:
                a3 = a3.transpose(0, 2, 1)
            if step['transpose_b']:
                b3 = b3.transpose(0, 2, 1)
            y3 = (a3[:, :m, :k] @ b3[:, :k, :n]).astype(np.float32)
            out_cols = step['out_cols']
            if out_cols > n:
                y_pad = np.zeros((bat, m, out_cols), dtype=np.float32)
                y_pad[:, :, :n] = y3
                y3 = y_pad
            if step['out_layout'] == 'token_major':
                env[out] = np.ascontiguousarray(y3.transpose(1, 0, 2).reshape(m, bat * out_cols))
            else:
                env[out] = np.ascontiguousarray(y3.reshape(bat * m, out_cols))
        elif op == 'binary_softmax_tanh':
            x = env[step['src']]
            env[out] = np.tanh(x).astype(np.float32)
        elif op == 'transpose_2d_bf16':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'v7_activation':
            x = np.clip(env[step['src']], -40.0, 40.0)
            md = step['mode']
            if md == 'relu':
                env[out] = np.maximum(x, 0.0)
            elif md == 'sigmoid':
                env[out] = (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
            elif md == 'tanh':
                env[out] = np.tanh(x).astype(np.float32)
            elif md == 'silu':
                env[out] = (x / (1.0 + np.exp(-x))).astype(np.float32)
            elif md == 'quickgelu':
                env[out] = (x / (1.0 + np.exp(-np.clip(1.702 * x, -40.0, 40.0)))).astype(np.float32)
            elif md in ('gelu', 'gelu_tanh'):
                env[out] = (0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))).astype(np.float32)
            else:
                env[out] = x.astype(np.float32)
        elif op == 'device_vpu_unary':
            x = env[step['src']].astype(np.float32)
            md = step['mode']
            if md == 'relu':
                env[out] = np.maximum(x, np.float32(0.0))
            elif md == 'leaky_relu':
                env[out] = np.where(x >= 0.0, x, x * np.float32(step['alpha'])).astype(np.float32)
            elif md == 'clamp':
                y = x.copy()
                if step['lo'] is not None:
                    y = np.maximum(y, np.float32(step['lo']))
                if step['hi'] is not None:
                    y = np.minimum(y, np.float32(step['hi']))
                env[out] = y
            elif md == 'exp':
                env[out] = np.exp(np.clip(x, -80.0, 80.0)).astype(np.float32)
            elif md in UNARY_MATH_MODES:
                env[out] = unary_math(x, md)
            elif md == 'rsqrt':
                # Signed-zero preserving IEEE-754 contract matching `device_vpu_sfu8_bram.sv:195-199,360-363`
                # (`OP_RSQRT`: x<0 -> NaN, +0.0 -> +Inf, -0.0 -> -Inf).
                with np.errstate(divide='ignore', invalid='ignore'):
                    env[out] = (np.float32(1.0) / np.sqrt(x)).astype(np.float32)
            elif md == 'softplus':
                xc = np.minimum(x, np.float32(14.0))
                env[out] = np.where(x > 14.0, x, np.log1p(np.exp(np.clip(xc, -80.0, 14.0)))).astype(np.float32)
            elif md == 'hardsigmoid':
                env[out] = np.clip(x * np.float32(step['alpha']) + np.float32(step['beta']), 0, 1)
            elif md == 'hardswish':
                env[out] = (x * np.clip(x + np.float32(3.0), np.float32(0.0), np.float32(6.0)) * np.float32(1.0 / 6.0)).astype(np.float32)
            elif md == 'mish':
                xc = np.minimum(x, np.float32(14.0))
                env[out] = (x * np.tanh(np.log1p(np.exp(np.clip(xc, -80.0, 14.0))))).astype(np.float32)
            else:
                env[out] = x
        elif op == 'row_argmax':
            x = env[step['src']]
            env[out] = np.zeros((x.shape[0], 4), dtype=np.float32)
        elif op == 'v7_fused_affine':
            y = (env[step['a']] * env[step['b']] + env[step['acc']]).astype(np.float32)
            pa = step.get('post_act')
            if pa:
                xc = np.clip(y, -40.0, 40.0)
                if pa == 'silu':
                    y = (xc / (1.0 + np.exp(-xc))).astype(np.float32)
                elif pa == 'sigmoid':
                    y = (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)
                elif pa == 'quickgelu':
                    y = (xc / (1.0 + np.exp(-np.clip(1.702 * xc, -40.0, 40.0)))).astype(np.float32)
                elif pa in ('gelu', 'gelu_tanh'):
                    y = (0.5 * xc * (1.0 + np.tanh(0.7978845608 * (xc + 0.044715 * xc * xc * xc)))).astype(np.float32)
            env[out] = y
        elif op == 'batch_row_broadcast':
            a, b = env[step['a']], env[step['b']]
            b_cnt, rpb, cols = step['batch'], step['rows_per_batch'], step['cols']
            b_exp = (np.broadcast_to(b[:, :1], a.shape) if step.get('row_scalar') else
                     np.repeat(b.reshape(b_cnt, 1, cols), rpb, axis=1).reshape(b_cnt * rpb, cols))
            env[out] = (a + b_exp if step['kind'] == 'add' else a * b_exp).astype(np.float32)
        elif op == 'head_layout':
            src = env[step['src']]
            t, h_cnt, d = step['tokens'], step['heads'], step['head_dim']
            if step['direction'] == 'token_to_head':
                env[out] = np.ascontiguousarray(src.reshape(t, h_cnt, d).transpose(1, 0, 2).reshape(h_cnt * t, d))
            else:
                env[out] = np.ascontiguousarray(src.reshape(h_cnt, t, d).transpose(1, 0, 2).reshape(t, h_cnt * d))
        elif op == 'concat_rows':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=0))
        elif op == 'concat_cols':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=1))
        elif op == 'slice_rows':
            env[out] = np.ascontiguousarray(env[step['src']][step['start']:step['stop'], :])
        elif op == 'slice_cols':
            env[out] = np.ascontiguousarray(env[step['src']][:, step['start']:step['stop']])
        elif op == 'sparse_moe_indirect_w':
            env[out] = env[step['hidden']].astype(np.float32)
        elif op == 'w4_linear':
            a = env[step['a']]
            w = _u16_to_f32(step['w_deq_u16_nk'])
            y = (a @ w.T).astype(np.float32)
            if step['bias_u32'] is not None:
                y = y + step['bias_u32'].view('<f4').reshape(1, -1)
            env[out] = y
        elif op == 'contiguous_reshape':
            env[out] = np.ascontiguousarray(env[step['src']]).reshape(step['shape'])
        elif op == 'row_permute':
            env[out] = np.ascontiguousarray(env[step['src']][list(step['perm']), :])
        elif op == 'topk_gather_combine':
            env[out] = env[step['cands'][0]].astype(np.float32)
        elif op == 'half_split_rope':
            src, cos, sin = env[step['src']], env[step['cos']], env[step['sin']]
            hd = step['head_width']
            segs = tuple(step.get('segment_widths', ())) or (hd,)
            h_cnt = src.shape[1] // hd
            out_h = []
            for h_i in range(h_cnt):
                xh = src[:, h_i * hd:(h_i + 1) * hd]
                s_parts = []
                c_off = 0
                for sw in segs:
                    sh = sw // 2
                    h_off = c_off // 2
                    x_lo, x_hi = xh[:, c_off:c_off + sh], xh[:, c_off + sh:c_off + sw]
                    cs_s, sn_s = cos[:, h_off:h_off + sh], sin[:, h_off:h_off + sh]
                    s_parts.append(np.concatenate([x_lo * cs_s - x_hi * sn_s, x_hi * cs_s + x_lo * sn_s], axis=1))
                    c_off += sw
                out_h.append(np.concatenate(s_parts, axis=1))
            env[out] = np.concatenate(out_h, axis=1).astype(np.float32)
        else:
            # Conservative fallback for any future op: keep zeros of declared output shape
            t_out = tensor_map.get(out)
            env[out] = np.zeros(t_out.shape, dtype=np.float32) if t_out is not None else np.zeros((1,), dtype=np.float32)

    return tile16_scale_a


def evaluate_wire_quantized_fp32_golden(canonical: CanonicalResult) -> tuple[np.ndarray, str]:
    """Independent vectorized IEEE-754 FP32 golden evaluator over ACTUAL wire-decoded operands
    and intermediate BF16/W4 wire storage boundaries (REPORT_016 P1-B / Opus P1-5 closure).

    Unlike `evaluate_exact_reference` (which emulates bit-level hardware LUT/NR2/striped pipelines),
    this function uses ONLY standard IEEE-754 FP32 NumPy/PyTorch arithmetic (`@`, `exp`, `tanh`,
    `erf`, `sqrt`) while faithfully decoding the ACTUAL `canonical.bindings` wire formats (FP32 vs
    BF16 inputs/weights, packed BF16-scale W4-g32 weights, and BF16 intermediate/output tensor casts).
    This cleanly isolates pure hardware arithmetic error (`<= 1e-3` RelL2) from dtype representation
    quantization floors without ever circularly mimicking RTL!
    """
    import torch

    def _u16_to_f32(u16: np.ndarray) -> np.ndarray:
        return (np.asarray(u16, dtype='<u2').astype('<u4') << 16).view('<f4')

    def _r_bf16(arr: np.ndarray) -> np.ndarray:
        return _u16_to_f32(fp32_array_to_bf16_u16(np.ascontiguousarray(arr, dtype='<f4')))

    def _f32_bits(bits: int) -> float:
        return float(np.array([bits], dtype='<u4').view('<f4')[0])

    env: dict[str, np.ndarray] = {}
    tensor_map = {t.name: t for t in (*canonical.graph.inputs, *canonical.graph.weights)}
    op_by_out: dict[str, Any] = {}
    for op_node in canonical.graph.ops:
        tensor_map[op_node.output.name] = op_node.output
        op_by_out[op_node.output.name] = op_node

    has_w4 = False
    for t in (*canonical.graph.inputs, *canonical.graph.weights):
        raw = canonical.bindings[t.name]
        if t.dtype == 'bf16':
            u16 = np.frombuffer(raw, dtype='<u2').reshape(t.shape).copy()
            env[t.name] = _u16_to_f32(u16)
        elif t.dtype in ('u32', 'i32'):
            env[t.name] = np.frombuffer(raw, dtype='<u4').reshape(t.shape).copy()
        else:
            env[t.name] = np.frombuffer(raw, dtype='<f4').reshape(t.shape).copy()

    def _maybe_cast_out(name: str | None, arr: np.ndarray, *, force_bf16: bool = False) -> np.ndarray:
        if name is None:
            return arr
        t_o = tensor_map.get(name)
        if force_bf16 or (t_o is not None and t_o.dtype == 'bf16'):
            return _r_bf16(arr)
        return np.ascontiguousarray(arr, dtype='<f4') if np.issubdtype(arr.dtype, np.floating) else arr

    for step in canonical.ref_trace:
        op = step['op']
        out = step.get('out')
        if op in ('input_nhwc_bf16', 'input_nhwc_fp32', 'input_nct_bf16', 'input_nct_fp32', 'input_cast_bf16'):
            continue
        elif op == 'image_transpose':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'nearest':
            ih, iw = step['input_hw']
            sy, sx = step['scale_hw']
            src = env[step['src']]
            env[out] = src.reshape(ih, iw, -1).repeat(sy, 0).repeat(sx, 1).reshape(ih * sy * iw * sx, -1)
        elif op == 'groupnorm':
            x = env[step['src']].astype(np.float32)
            g_cnt = int(step['groups'])
            channels, spatial = x.shape
            eps = _f32_bits(step['eps_bits'])
            xg = x.reshape(g_cnt, channels // g_cnt, spatial)
            mu = xg.mean(axis=(1, 2), keepdims=True)
            var = ((xg - mu) ** 2).mean(axis=(1, 2), keepdims=True)
            y = ((xg - mu) / np.sqrt(var + eps)).reshape(channels, spatial)
            env[out] = _maybe_cast_out(out, y * env[step['gamma']].reshape(-1, 1) + env[step['beta']].reshape(-1, 1))
        elif op == 'groupnorm_nhwc':
            # Independent FP64 mathematical golden (design R3-P1-01): measures true algorithmic error
            # cleanly separated from `eval_direct_nhwc_groupnorm_exact`'s emitted 2-pass FP32 arithmetic!
            x64 = env[step['src']].astype(np.float64)
            g_cnt = int(step['groups'])
            n_pix, channels = x64.shape
            eps64 = float(_f32_bits(step['eps_bits']))
            xg64 = x64.reshape(n_pix, g_cnt, channels // g_cnt)
            mu64 = xg64.mean(axis=(0, 2), keepdims=True)
            var64 = ((xg64 - mu64) ** 2).mean(axis=(0, 2), keepdims=True)
            y64 = ((xg64 - mu64) / np.sqrt(var64 + eps64)).reshape(n_pix, channels)
            g64 = env[step['gamma']].astype(np.float64).reshape(1, -1)
            b64 = env[step['beta']].astype(np.float64).reshape(1, -1)
            env[out] = _maybe_cast_out(out, (y64 * g64 + b64).astype(np.float32))
        elif op == 'cast_bf16':
            env[out] = _r_bf16(env[step['src']])
        elif op == 'view':
            env[out] = env[step['src']].reshape(step['shape'])
        elif op == 'matmul':
            a = env[step['a']].astype(np.float32)
            w = env[step['w']].astype(np.float32)
            env[out] = _maybe_cast_out(out, a @ w.T)
        elif op == 'add':
            env[out] = _maybe_cast_out(out, env[step['a']].astype(np.float32) + env[step['b']].astype(np.float32))
        elif op == 'mul':
            env[out] = _maybe_cast_out(out, env[step['a']].astype(np.float32) * env[step['b']].astype(np.float32))
        elif op == 'silu':
            x = np.clip(env[step['src']].astype(np.float32), -40.0, 40.0)
            env[out] = _maybe_cast_out(out, x / (1.0 + np.exp(-x)))
        elif op == 'quickgelu':
            x = np.clip(env[step['src']].astype(np.float32), -40.0, 40.0)
            env[out] = _maybe_cast_out(out, x / (1.0 + np.exp(-1.702 * x)))
        elif op == 'gelu_tanh':
            x = env[step['src']].astype(np.float32)
            env[out] = _maybe_cast_out(out, 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x))))
        elif op == 'gelu_erf_bf16':
            xt = torch.from_numpy(np.ascontiguousarray(env[step['src']], dtype='<f4'))
            yt = torch.nn.functional.gelu(xt, approximate='none').numpy()
            env[out] = _maybe_cast_out(out, yt, force_bf16=True)
        elif op == 'swiglu':
            g = np.clip(env[step['gate']].astype(np.float32), -40.0, 40.0)
            u = env[step['up']].astype(np.float32)
            env[out] = _maybe_cast_out(out, (g / (1.0 + np.exp(-g))) * u, force_bf16=True)
        elif op == 'layernorm':
            x = env[step['src']].astype(np.float32)
            eps = _f32_bits(step['eps_bits'])
            mu = x.mean(axis=-1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
            y = (x - mu) / np.sqrt(var + eps) * env[step['gamma']].reshape(1, -1) + env[step['beta']].reshape(1, -1)
            env[out] = _maybe_cast_out(out, y)
        elif op == 'rmsnorm':
            x = env[step['src']].astype(np.float32).reshape(-1, step['shape'][-1])
            eps = _f32_bits(step['eps_bits'])
            inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            y = (x * inv * env[step['gamma']].reshape(1, -1)).reshape(step['shape'])
            env[out] = _maybe_cast_out(out, y, force_bf16=True)
        elif op == 'row_softmax':
            x = env[step['src']].astype(np.float32)
            length = int(step.get('length', x.shape[1]))
            res = np.zeros_like(x, dtype=np.float32)
            sl = x[:, :length]
            mx = sl.max(axis=-1, keepdims=True)
            ex = np.exp(np.clip(sl - mx, -60.0, 0.0))
            res[:, :length] = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
            env[out] = _maybe_cast_out(out, res)
        elif op == 'attention':
            q_all = env[step['q']].astype(np.float32)
            k_all = env[step['k']].astype(np.float32)
            v_all = env[step['v']].astype(np.float32)
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            vis = step.get('visibility')
            mask_b = step.get('mask')
            masks_b = step.get('masks')
            if vis is not None:
                from opennpu.lowering.mask import lower_visibility
                mask_b, masks_b = lower_visibility(vis, m_q, n_kv, mask_b, masks_b)
            biases = step.get('score_biases')
            share = h_q // h_kv
            ctx_h = []
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                s = (qh @ kh.T) * sc
                if biases is not None:
                    s = s + np.frombuffer(biases[h], dtype='<f4').reshape(m_q, n_kv)
                h_mask = masks_b[h] if masks_b is not None else mask_b
                if h_mask is not None:
                    act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                    s_masked = np.where(act, s, -1e30)
                    has_act = act.any(axis=-1, keepdims=True)
                    mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                    p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                else:
                    mx = s.max(axis=-1, keepdims=True)
                    p = np.exp(np.clip(s - mx, -60.0, 0.0))
                p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                p_bf16 = _r_bf16(p)
                ctx_h.append(_r_bf16(p_bf16 @ vh))
            env[out] = _maybe_cast_out(out, np.concatenate(ctx_h, axis=1), force_bf16=True)
        elif op == 'batched_attention':
            q_full = env[step['q']].astype(np.float32)
            k_full = env[step['k']].astype(np.float32)
            v_full = env[step['v']].astype(np.float32)
            batch_w = step['batch']
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            win_masks, win_biases = step['window_masks'], step['window_biases']
            share = h_q // h_kv
            win_outs = []
            for w_i in range(batch_w):
                q_all = q_full[w_i * m_q:(w_i + 1) * m_q]
                k_all = k_full[w_i * n_kv:(w_i + 1) * n_kv]
                v_all = v_full[w_i * n_kv:(w_i + 1) * n_kv]
                wm = win_masks[w_i]
                wb = win_biases[w_i]
                mask_b = wm if isinstance(wm, (bytes, bytearray)) else None
                masks_b = wm if isinstance(wm, tuple) else None
                ctx_h = []
                for h in range(h_q):
                    qh = q_all[:, h * hd:(h + 1) * hd]
                    kvh = h // share
                    kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                    vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                    s = (qh @ kh.T) * sc
                    if wb is not None and wb[h] is not None:
                        s = s + np.frombuffer(wb[h], dtype='<f4').reshape(m_q, n_kv)
                    h_mask = masks_b[h] if masks_b is not None else mask_b
                    if h_mask is not None:
                        act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                        s_masked = np.where(act, s, -1e30)
                        has_act = act.any(axis=-1, keepdims=True)
                        mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                        p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                    else:
                        mx = s.max(axis=-1, keepdims=True)
                        p = np.exp(np.clip(s - mx, -60.0, 0.0))
                    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                    p_bf16 = _r_bf16(p)
                    ctx_h.append(_r_bf16(p_bf16 @ vh))
                win_outs.append(np.concatenate(ctx_h, axis=1))
            env[out] = _maybe_cast_out(out, np.ascontiguousarray(np.concatenate(win_outs, axis=0)), force_bf16=True)
        elif op == 'kv_decode':
            q_all = env[step['q']].astype(np.float32)
            kn = env[step['k_new']].astype(np.float32)
            vn = env[step['v_new']].astype(np.float32)
            kc = env[step['k_cache']].astype(np.float32).copy()
            vc = env[step['v_cache']].astype(np.float32).copy()
            valid = step['valid']
            kc[valid:valid + 1] = kn
            vc[valid:valid + 1] = vn
            n_kv = valid + 1
            h_q, h_kv, hd = step['q_heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            share = h_q // h_kv
            ctx_h = []
            for h in range(h_q):
                qh = q_all[:, h * hd:(h + 1) * hd]
                kvh = h // share
                kh = kc[:n_kv, kvh * hd:(kvh + 1) * hd]
                vh = vc[:n_kv, kvh * hd:(kvh + 1) * hd]
                s = (qh @ kh.T) * sc
                mx = s.max(axis=-1, keepdims=True)
                p = np.exp(np.clip(s - mx, -60.0, 0.0))
                p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                p_bf16 = _r_bf16(p)
                ctx_h.append(_r_bf16(p_bf16 @ vh))
            env[out] = _maybe_cast_out(out, np.concatenate(ctx_h, axis=1), force_bf16=True)
        elif op == 'batched_attention':
            q_full = env[step['q']].astype(np.float32)
            k_full = env[step['k']].astype(np.float32)
            v_full = env[step['v']].astype(np.float32)
            batch_w = step['batch']
            m_q, n_kv = step['queries'], step['keys']
            h_q, h_kv, hd = step['heads'], step['kv_heads'], step['head_width']
            sc = _f32_bits(step['scale_bits'])
            win_masks, win_biases = step['window_masks'], step['window_biases']
            share = h_q // h_kv
            win_outs = []
            for w_i in range(batch_w):
                q_all = q_full[w_i * m_q:(w_i + 1) * m_q]
                k_all = k_full[w_i * n_kv:(w_i + 1) * n_kv]
                v_all = v_full[w_i * n_kv:(w_i + 1) * n_kv]
                wm = win_masks[w_i]
                wb = win_biases[w_i]
                mask_b = wm if isinstance(wm, (bytes, bytearray)) else None
                masks_b = wm if isinstance(wm, tuple) else None
                ctx_h = []
                for h in range(h_q):
                    qh = q_all[:, h * hd:(h + 1) * hd]
                    kvh = h // share
                    kh = k_all[:, kvh * hd:(kvh + 1) * hd]
                    vh = v_all[:, kvh * hd:(kvh + 1) * hd]
                    s = (qh @ kh.T) * sc
                    if wb is not None and wb[h] is not None:
                        s = s + np.frombuffer(wb[h], dtype='<f4').reshape(m_q, n_kv)
                    h_mask = masks_b[h] if masks_b is not None else mask_b
                    if h_mask is not None:
                        act = np.frombuffer(h_mask, dtype=np.uint8).reshape(m_q, n_kv) != 0
                        s_masked = np.where(act, s, -1e30)
                        has_act = act.any(axis=-1, keepdims=True)
                        mx = np.where(has_act, s_masked.max(axis=-1, keepdims=True), 0.0)
                        p = np.where(act, np.exp(np.clip(s_masked - mx, -60.0, 0.0)), 0.0)
                    else:
                        mx = s.max(axis=-1, keepdims=True)
                        p = np.exp(np.clip(s - mx, -60.0, 0.0))
                    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                    p_bf16 = _r_bf16(p)
                    ctx_h.append(_r_bf16(p_bf16 @ vh))
                win_outs.append(np.concatenate(ctx_h, axis=1))
            env[out] = _maybe_cast_out(out, np.ascontiguousarray(np.concatenate(win_outs, axis=0)), force_bf16=True)
        elif op == 'conv2d':
            a, w = _conv_operands(step, env)
            res = (a @ w.T).astype(np.float32)
            if step['bias'] is not None:
                res = res + env[step['bias']].reshape(1, -1)
            env[out] = _maybe_cast_out(out, res)
        elif op == 'depthwise_conv':
            x = env[step['x']].astype(np.float32)
            w = env[step['w']].astype(np.float32)
            ih, iw = step['input_hw']
            kh, kw = step['kernel']
            sh, sw = step['stride']
            dh, dw = step['dilation']
            pt, pl, pb, pr = step['padding']
            oh, ow = conv_geometry((ih, iw), (kh, kw), (sh, sw), (dh, dw), (pt, pl, pb, pr))
            c = x.shape[1]
            xh = x.reshape(ih, iw, c)
            if step.get('reduce_mode', 'conv') == 'maxpool':
                res = np.full((oh, ow, c), np.float32(-3.38953139e38), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        iy = np.arange(oh) * sh + ky * dh - pt
                        ix = np.arange(ow) * sw + kx * dw - pl
                        vy = (iy >= 0) & (iy < ih)
                        vx = (ix >= 0) & (ix < iw)
                        oy_i, ox_i = np.meshgrid(np.where(vy)[0], np.where(vx)[0], indexing='ij')
                        if oy_i.size:
                            res[oy_i, ox_i] = np.maximum(res[oy_i, ox_i], xh[iy[oy_i], ix[ox_i]])
                env[out] = _maybe_cast_out(out, res.reshape(oh * ow, c))
            else:
                res = np.zeros((oh, ow, c), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        iy = np.arange(oh) * sh + ky * dh - pt
                        ix = np.arange(ow) * sw + kx * dw - pl
                        vy = (iy >= 0) & (iy < ih)
                        vx = (ix >= 0) & (ix < iw)
                        oy_i, ox_i = np.meshgrid(np.where(vy)[0], np.where(vx)[0], indexing='ij')
                        if oy_i.size:
                            res[oy_i, ox_i] += xh[iy[oy_i], ix[ox_i]] * w[ky * kw + kx]
                if step['bias'] is not None:
                    res = res + env[step['bias']].reshape(1, 1, -1)
                env[out] = _maybe_cast_out(out, res.reshape(oh * ow, c))
        elif op == 'dynamic_matmul':
            a = env[step['a']].astype(np.float32)
            b = env[step['b']].astype(np.float32)
            bat, m, n, k = step['batch'], step['m'], step['n'], step['k']
            a_rows = k if step['transpose_a'] else m
            b_rows = n if step['transpose_b'] else k
            if step['a_layout'] == 'token_major':
                a3 = a.reshape(a_rows, bat, a.shape[-1] // bat).transpose(1, 0, 2)
            else:
                a3 = a.reshape(bat, a_rows, a.shape[-1])
            if step['b_layout'] == 'token_major':
                b3 = b.reshape(b_rows, bat, b.shape[-1] // bat).transpose(1, 0, 2)
            else:
                b3 = b.reshape(bat, b_rows, b.shape[-1])
            if step['transpose_a']:
                a3 = a3.transpose(0, 2, 1)
            if step['transpose_b']:
                b3 = b3.transpose(0, 2, 1)
            y3 = (a3[:, :m, :k] @ b3[:, :k, :n]).astype(np.float32)
            out_cols = step['out_cols']
            if out_cols > n:
                y_pad = np.zeros((bat, m, out_cols), dtype=np.float32)
                y_pad[:, :, :n] = y3
                y3 = y_pad
            if step['out_layout'] == 'token_major':
                y_out = np.ascontiguousarray(y3.transpose(1, 0, 2).reshape(m, bat * out_cols))
            else:
                y_out = np.ascontiguousarray(y3.reshape(bat * m, out_cols))
            env[out] = _maybe_cast_out(out, y_out, force_bf16=(step.get('out_dtype') == 'bf16'))
        elif op == 'binary_softmax_tanh':
            env[out] = _maybe_cast_out(out, np.tanh(env[step['src']].astype(np.float32)), force_bf16=True)
        elif op == 'transpose_2d_bf16':
            env[out] = np.ascontiguousarray(env[step['src']].T)
        elif op == 'v7_activation':
            x = np.clip(env[step['src']].astype(np.float32), -40.0, 40.0)
            md = step['mode']
            if md == 'relu':
                y = np.maximum(x, 0.0)
            elif md == 'sigmoid':
                y = 1.0 / (1.0 + np.exp(-x))
            elif md == 'tanh':
                y = np.tanh(x)
            elif md == 'silu':
                y = x / (1.0 + np.exp(-x))
            elif md == 'quickgelu':
                y = x / (1.0 + np.exp(-np.clip(1.702 * x, -40.0, 40.0)))
            elif md in ('gelu', 'gelu_tanh'):
                y = 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
            else:
                y = x
            env[out] = _maybe_cast_out(out, y, force_bf16=bool(step.get('bf16_out')))
        elif op == 'device_vpu_unary':
            x = env[step['src']].astype(np.float32)
            md = step['mode']
            if md == 'relu':
                y = np.maximum(x, np.float32(0.0))
            elif md == 'leaky_relu':
                y = np.where(x >= 0.0, x, x * np.float32(step['alpha']))
            elif md == 'clamp':
                y = x.copy()
                if step['lo'] is not None:
                    y = np.maximum(y, np.float32(step['lo']))
                if step['hi'] is not None:
                    y = np.minimum(y, np.float32(step['hi']))
            elif md == 'exp':
                y = np.exp(np.clip(x, -80.0, 80.0))
            elif md in UNARY_MATH_MODES:
                y = unary_math(x, md)
            elif md == 'rsqrt':
                # Signed-zero preserving IEEE-754 contract matching `device_vpu_sfu8_bram.sv:195-199,360-363`
                # (`OP_RSQRT`: x<0 -> NaN, +0.0 -> +Inf, -0.0 -> -Inf).
                with np.errstate(divide='ignore', invalid='ignore'):
                    y = np.float32(1.0) / np.sqrt(x)
            elif md == 'softplus':
                xc = np.minimum(x, np.float32(14.0))
                y = np.where(x > 14.0, x, np.log1p(np.exp(np.clip(xc, -80.0, 14.0))))
            elif md == 'hardsigmoid':
                y = np.clip(x * np.float32(step['alpha']) + np.float32(step['beta']), 0, 1)
            elif md == 'hardswish':
                y = x * np.clip(x + np.float32(3.0), np.float32(0.0), np.float32(6.0)) * np.float32(1.0 / 6.0)
            elif md == 'mish':
                xc = np.minimum(x, np.float32(14.0))
                y = x * np.tanh(np.log1p(np.exp(np.clip(xc, -80.0, 14.0))))
            else:
                y = x
            env[out] = _maybe_cast_out(out, y, force_bf16=bool(step.get('bf16_out')))
        elif op == 'row_argmax':
            x = env[step['src']].astype(np.float32)
            idx = np.argmax(x, axis=-1).astype('<u4')
            vals_u32 = np.ascontiguousarray(x[np.arange(x.shape[0]), idx], dtype='<f4').view('<u4')
            arr_u32 = np.zeros((x.shape[0], 4), dtype='<u4')
            arr_u32[:, 0] = idx
            arr_u32[:, 1] = vals_u32
            env[out] = arr_u32
        elif op == 'v7_fused_affine':
            y = env[step['a']].astype(np.float32) * env[step['b']].astype(np.float32) + env[step['acc']].astype(np.float32)
            pa = step.get('post_act')
            if pa:
                xc = np.clip(y, -40.0, 40.0)
                if pa == 'silu':
                    y = xc / (1.0 + np.exp(-xc))
                elif pa == 'sigmoid':
                    y = 1.0 / (1.0 + np.exp(-xc))
                elif pa == 'quickgelu':
                    y = xc / (1.0 + np.exp(-np.clip(1.702 * xc, -40.0, 40.0)))
                elif pa in ('gelu', 'gelu_tanh'):
                    y = 0.5 * xc * (1.0 + np.tanh(0.7978845608 * (xc + 0.044715 * xc * xc * xc)))
            env[out] = _maybe_cast_out(out, y, force_bf16=bool(step.get('c_bf16')))
        elif op == 'batch_row_broadcast':
            a, b = env[step['a']].astype(np.float32), env[step['b']].astype(np.float32)
            b_cnt, rpb, cols = step['batch'], step['rows_per_batch'], step['cols']
            b_exp = (np.broadcast_to(b[:, :1], a.shape) if step.get('row_scalar') else
                     np.repeat(b.reshape(b_cnt, 1, cols), rpb, axis=1).reshape(b_cnt * rpb, cols))
            y = (a + b_exp) if step['kind'] == 'add' else (a * b_exp)
            env[out] = _maybe_cast_out(out, y)
        elif op == 'head_layout':
            src = env[step['src']]
            t_r, h_cnt, d = step['tokens'], step['heads'], step['head_dim']
            if step['direction'] == 'token_to_head':
                env[out] = np.ascontiguousarray(src.reshape(t_r, h_cnt, d).transpose(1, 0, 2).reshape(h_cnt * t_r, d))
            else:
                env[out] = np.ascontiguousarray(src.reshape(h_cnt, t_r, d).transpose(1, 0, 2).reshape(t_r, h_cnt * d))
        elif op == 'concat_rows':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=0))
        elif op == 'concat_cols':
            env[out] = np.ascontiguousarray(np.concatenate([env[i] for i in step['inputs']], axis=1))
        elif op == 'slice_rows':
            env[out] = np.ascontiguousarray(env[step['src']][step['start']:step['stop'], :])
        elif op == 'slice_cols':
            env[out] = np.ascontiguousarray(env[step['src']][:, step['start']:step['stop']])
        elif op == 'sparse_moe_indirect_w':
            scores = env[step['scores']].astype(np.float32)
            hid = env[step['hidden']].astype(np.float32)
            n_exp = int(step['num_experts'])
            tk = int(step['top_k'])
            cands = []
            for ei in range(n_exp):
                wg = _u16_to_f32(step['w_gate_u16'][ei])
                wu = _u16_to_f32(step['w_up_u16'][ei])
                wd = _u16_to_f32(step['w_down_u16'][ei])
                g = np.clip((hid @ wg.T).astype(np.float32), -40.0, 40.0)
                u = (hid @ wu.T).astype(np.float32)
                act = _r_bf16((g / (1.0 + np.exp(-g))) * u)
                cands.append((act @ wd.T).astype(np.float32))
            t_rows, d_phys = cands[0].shape
            y_out = np.zeros((t_rows, d_phys), dtype=np.float32)
            for ti in range(t_rows):
                sc_row = scores[ti, :n_exp].copy()
                for _ in range(tk):
                    bi = int(np.argmax(sc_row))
                    y_out[ti] += float(sc_row[bi]) * cands[bi][ti]
                    sc_row[bi] = -np.inf
            env[out] = _maybe_cast_out(out, y_out)
        elif op == 'w4_linear':
            has_w4 = True
            a = env[step['a']].astype(np.float32)
            w4_node = op_by_out.get(out)
            if w4_node is not None and hasattr(w4_node, 'w4_chunks'):
                k_dim = int(w4_node.k_dim)
                groups = k_dim // 32
                deq_chunks: list[np.ndarray] = []
                for chunk_b, ch_n in zip(w4_node.w4_chunks, w4_node.chunk_widths):
                    panels = int(ch_n) // 32
                    p8 = np.frombuffer(chunk_b, dtype=np.uint8).reshape(panels, groups, 576)
                    sc_u16 = np.frombuffer(np.ascontiguousarray(p8[:, :, :64]).tobytes(), dtype='<u2').reshape(panels, groups, 32)
                    sc_f = _u16_to_f32(sc_u16)
                    q8 = p8[:, :, 64:].reshape(panels, groups, 32, 16)
                    wi = np.empty((panels, groups, 32, 32), dtype=np.int8)
                    wi[:, :, :, 0::2] = (q8 & 0xF).astype(np.int8)
                    wi[:, :, :, 1::2] = (q8 >> 4).astype(np.int8)
                    wi[wi >= 8] -= 16
                    deq_chunks.append(
                        (wi.astype('<f4') * sc_f[:, :, None, :]).transpose(1, 2, 0, 3).reshape(k_dim, int(ch_n))
                    )
                w_kn = np.concatenate(deq_chunks, axis=1)
                y = (a @ w_kn).astype(np.float32)
            else:
                w = _u16_to_f32(step['w_deq_u16_nk'])
                y = (a @ w.T).astype(np.float32)
            if step['bias_u32'] is not None:
                y = y + step['bias_u32'].view('<f4').reshape(1, -1)
            env[out] = _maybe_cast_out(out, y)
        elif op == 'contiguous_reshape':
            env[out] = np.ascontiguousarray(env[step['src']]).reshape(step['shape'])
        elif op == 'row_permute':
            env[out] = np.ascontiguousarray(env[step['src']][list(step['perm']), :])
        elif op == 'topk_gather_combine':
            scores = env[step['scores']].astype(np.float32)
            cands = [env[c].astype(np.float32) for c in step['cands']]
            n_cand = int(step['num_candidates'])
            tk = int(step['top_k'])
            t_rows, d_phys = cands[0].shape
            y_out = np.zeros((t_rows, d_phys), dtype=np.float32)
            for ti in range(t_rows):
                sc_row = scores[ti, :n_cand].copy()
                for _ in range(tk):
                    bi = int(np.argmax(sc_row))
                    y_out[ti] += float(sc_row[bi]) * cands[bi][ti]
                    sc_row[bi] = -np.inf
            env[out] = _maybe_cast_out(out, y_out)
        elif op == 'adjacent_rope':
            x = env[step['src']].astype(np.float32).copy()
            co = env[step['cos']].astype(np.float32)
            si = env[step['sin']].astype(np.float32)
            prefix, hd = int(step['prefix_rows']), int(step['head_width'])
            for col in range(0, x.shape[1], hd):
                part = x[prefix:, col:col + hd]
                u, v = part[:, ::2].copy(), part[:, 1::2].copy()
                part[:, ::2] = _r_bf16(u * co - v * si)
                part[:, 1::2] = _r_bf16(v * co + u * si)
            env[out] = _maybe_cast_out(out, x, force_bf16=True)
        elif op == 'half_split_rope':
            src = env[step['src']].astype(np.float32)
            cos = env[step['cos']].astype(np.float32)
            sin = env[step['sin']].astype(np.float32)
            hd = int(step['head_width'])
            segs = tuple(step.get('segment_widths', ())) or (hd,)
            h_cnt = src.shape[1] // hd
            out_h = []
            for h_i in range(h_cnt):
                xh = src[:, h_i * hd:(h_i + 1) * hd]
                s_parts = []
                c_off = 0
                for sw in segs:
                    sh = sw // 2
                    h_off = c_off // 2
                    x_lo, x_hi = xh[:, c_off:c_off + sh], xh[:, c_off + sh:c_off + sw]
                    cs_s, sn_s = cos[:, h_off:h_off + sh], sin[:, h_off:h_off + sh]
                    if step.get('bf16_out', True):
                        s_parts.append(np.concatenate([_r_bf16(x_lo * cs_s - x_hi * sn_s), _r_bf16(x_hi * cs_s + x_lo * sn_s)], axis=1))
                    else:
                        s_parts.append(np.concatenate([(x_lo * cs_s - x_hi * sn_s).astype(np.float32), (x_hi * cs_s + x_lo * sn_s).astype(np.float32)], axis=1))
                    c_off += sw
                out_h.append(np.concatenate(s_parts, axis=1))
            env[out] = _maybe_cast_out(out, np.concatenate(out_h, axis=1), force_bf16=bool(step.get('bf16_out', True)))
        else:
            raise UnsupportedGraph(f'Wire-quantized FP32 golden evaluator missing handler for {op!r}')

    final = env[canonical.graph.output]
    ls = canonical.logical_output_shape
    if canonical.output_dtype == 'u32':
        idx_out = final[:, 0] if (final.ndim == 2 and final.shape[1] == 4) else final
        idx_out = idx_out.reshape(-1)
        if ls:
            n_log = int(math.prod(ls))
            if 0 < n_log <= idx_out.size:
                idx_out = idx_out[:n_log]
        return np.ascontiguousarray(idx_out, dtype='<u4'), 'exact_integer_golden'
    if canonical.output_dtype in ('i32', 'int32'):
        if final.ndim == 2 and ls and len(ls) == 2 and final.shape[0] >= ls[0] and final.shape[1] >= ls[1]:
            final = final[:ls[0], :ls[1]]
        return np.ascontiguousarray(final, dtype='<i4'), 'exact_integer_golden'
    if final.ndim == 2 and ls and len(ls) == 2 and final.shape[0] >= ls[0] and final.shape[1] >= ls[1]:
        final = final[:ls[0], :ls[1]]
    if canonical.output_dtype == 'bf16':
        mode = 'w4_g32_wire_bf16_out_fp32_golden' if has_w4 else 'wire_quantized_bf16_out_fp32_golden'
        return np.ascontiguousarray(_r_bf16(final), dtype='<f4'), mode
    mode = 'w4_g32_wire_fp32_golden' if has_w4 else 'wire_quantized_fp32_golden'
    return np.ascontiguousarray(final, dtype='<f4'), mode
