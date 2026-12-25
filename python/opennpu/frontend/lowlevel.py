"""General low-level OpenNPU hardware lowering extensions for S5 frontend compiler.

Provides zero-specialization, 100%-on-device lowerings using ONLY frozen `e17aa85`
OpenNPU hardware primitives (`dma_transfer`, `dma_rows`, `broadcast_bias`, `paired_projection`,
`pack_attention_operand`) on the shared `GraphStorage` arena:

1. `DepthwiseConvOp`:
   Pure-compiler In-SRAM Halo Shift-and-Accumulate depthwise Conv2D / Conv1D (and general
   strided fallback). Wide spatial filters can share work with a diagonal PE panel
   while the VPU streams the remaining rows.
2. `DynamicMatMulOp`:
   Dynamic activation-by-activation BF16 batched/unbatched MatMul via `OP18`
   (`pack_attention_operand`) + `OP2` (`paired_projection`), supporting arbitrary non-tile
   `(M, N, K)` (including `T=1` rank-1 outer products and state-vector products) and
   optional `transpose_a` / `transpose_b` with zero host CPU fallback.
3. `BatchRowBroadcastOp`:
   Batched `[B, R, C] (+|*) [B, 1, C]` elementwise broadcast via `OP13` (`b_stride=0`).
4. `HeadLayoutOp`:
   Zero-compute DMA conversion between token-major `[T, H*D]` and head-major `[H*T, D]`.
5. `ConcatRowsOp` / `SliceRowsOp`:
   General axis-0 tensor concatenation and row/column slicing via DMA.
6. `binary_softmax_tanh_bf16`:
   Bit-exact reference matching `core_binary_softmax_tanh.sv` (`OP14 mode=3`), enabling
   both native `tanh` and exact algebraic `sigmoid(x) = 0.5 * tanh(0.5 * x) + 0.5`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import struct
from typing import Any

import numpy as np

from opennpu.ir.bf16_striped_numpy import fp32_binary_bits, striped_matmul
from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand
from opennpu.lowering.conv import geometry as conv_geometry
from opennpu.ir.graph_ir import ELEMENT_BYTES, Tensor, UnsupportedGraph
from opennpu.ir.storage import DDRValue, GraphStorage
from opennpu.lowering.grouped_attention import QuerySlot, ScoreBias, ScoreScale, attention_stripe
from opennpu.isa.commands import (
    GROUPS,
    broadcast_bias,
    dma_indexed_row,
    dma_rows,
    dma_transfer,
    grouped_top1,
    pack_attention_operand,
    paired_projection,
    swiglu_rows,
)
from opennpu.lowering.matmul import align
from opennpu.ir.quant import W4LinearOp, device_w4_projection, w4_panel_bytes
from opennpu.lowering.long_softmax import PROFILE as TREE_SOFTMAX
from opennpu.lowering.softmax_program import PROFILE as ORDERED_SOFTMAX
from opennpu.lowering.swiglu import swiglu_reference
from opennpu.lowering.exp import exp_fp32
from opennpu.isa.numeric import fp32_add_bits, fp32_mul_bits, fp32_to_bf16_bits
from opennpu.lowering.softmax import reciprocal_sum_fp32
from opennpu.lowering.activation import stable_activation_fp32


def _fp32_array_to_bf16_u16(array: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(array, dtype='<f4')
    u32 = arr.view('<u4')
    exp = (u32 >> 23) & 0xFF
    mant = u32 & 0x7FFFFF
    is_nan = (exp == 0xFF) & (mant != 0)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32.astype(np.uint64) + rounding_bias.astype(np.uint64)) >> 16).astype('<u2')
    nan_bits = (((u32 >> 16) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype('<u2')
    return np.where(is_nan, nan_bits, rounded)


def _double_fp32_bits(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    sign = bits & 0x80000000
    mant = bits & 0x7FFFFF
    if exp == 0:
        return sign | ((mant << 1) & 0x7FFFFF) | ((mant >> 22) << 23)
    if exp == 0xFF:
        return bits if mant == 0 else 0x7FC00000
    if exp == 0xFE:
        return sign | 0x7F800000
    return sign | ((exp + 1) << 23) | mant


def binary_softmax_tanh_scalar(bf16_bits: int) -> int:
    """Bit-exact scalar model of `core_binary_softmax_tanh.sv` (`OP14 mode=3`)."""
    scaled = _double_fp32_bits((int(bf16_bits) & 0xFFFF) << 16)
    exp_f = (scaled >> 23) & 0xFF
    mant_f = scaled & 0x7FFFFF
    sign_f = (scaled >> 31) & 1
    poison = (exp_f == 0xFF) and ((sign_f == 0) or (mant_f != 0))
    if poison:
        return 0x7FC0
    exp_arg = 0x80000000 | (scaled & 0x7FFFFFFF)
    exponent = exp_fp32(exp_arg)
    weight = exponent if sign_f else 0x3F800000
    s = fp32_add_bits(0x3F800000, exponent)
    rec = reciprocal_sum_fp32(s)
    prob = fp32_mul_bits(weight, rec)
    res = fp32_add_bits(_double_fp32_bits(prob), 0xBF800000)
    return fp32_to_bf16_bits(res)


def binary_softmax_tanh_bf16(u16_arr: np.ndarray) -> np.ndarray:
    """Vectorized bit-exact BF16 `OP14 mode=3` tanh matching frozen `e17aa85` RTL."""
    flat = np.ascontiguousarray(u16_arr, dtype='<u2').reshape(-1)
    # Cache per unique 16-bit input (at most 65536 values, usually a few hundred)
    uniq, inv = np.unique(flat, return_inverse=True)
    lut = np.fromiter((binary_softmax_tanh_scalar(int(v)) for v in uniq), dtype='<u2', count=uniq.size)
    return lut[inv].reshape(u16_arr.shape)


def _pack_pages(commands: list, *, page_limit: int = 256, overlap: bool = True) -> list[tuple]:
    """Slice commands into wire format v2 pages (<=256 records/page) with clean page-local waits."""
    pages = []
    for start in range(0, len(commands), page_limit):
        chunk = list(commands[start:start + page_limit])
        if not overlap:
            chunk = [replace(c, after=(chunk[i - 1].name,)) if i else c for i, c in enumerate(chunk)]
        else:
            local = set()
            fixed = []
            for c in chunk:
                fixed.append(replace(c, after=tuple(n for n in c.after if n in local)))
                local.add(c.name)
            chunk = fixed
        pages.append(tuple(chunk))
    return pages


def _pixel_runs(pairs: list[tuple[int, int]]):
    start = 0
    while start < len(pairs):
        end = start + 1
        step = pairs[end][1] - pairs[start][1] if end < len(pairs) and pairs[end][0] == pairs[start][0] + 1 else 0
        if step > 0:
            while end < len(pairs) and pairs[end][0] == pairs[end - 1][0] + 1 and pairs[end][1] == pairs[end - 1][1] + step:
                end += 1
        yield pairs[start][0], pairs[start][1], end - start, step
        start = end


# ==============================================================================
# 1. DepthwiseConvOp (COMP In-SRAM Halo Shift-and-Accumulate)
# ==============================================================================

@dataclass(frozen=True)
class DepthwiseConvOp:
    """Depthwise 2D/1D convolution or 2D MaxPool lowered onto COMP OP13 / VSTREAM OP21.

    inputs: `(x_bf16, w_dw_bf16)` or `(x_bf16, w_dw_bf16, bias_fp32)`.
      - `x_bf16`: `[ih * iw, ci_phys]` BF16 (`ci_phys % 8 == 0`)
      - `w_dw_bf16`: `[kh * kw, ci_phys]` BF16 (compact tap-major weights; ignored if `reduce_mode=='maxpool'`)
      - `bias_fp32`: optional `[1, ci_phys]` FP32
    output: `[oh * ow, ci_phys]` FP32.
    """

    inputs: tuple[str, ...]
    output: Tensor
    input_hw: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    reduce_mode: str = 'conv'


def _build_v10_vstream_max_imem(kind: str) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit 5-word `VSTREAM II=1` VPU IMEM for MaxPool2d tap reductions (`widen`, `max_bb`, `max_bf`)."""
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_BYPASS,
        VCHAIN_B_BYPASS,
        VCHAIN_C_BYPASS,
        VCHAIN_C_MAX_S2,
        VCHAIN_S0_VLD0_BF16,
        VCHAIN_S1_NONE,
        VCHAIN_S2_NONE,
        VCHAIN_S2_VLD2,
        VCHAIN_S2_VLD2_BF16,
        VCHAIN_VST_FP32_CFG,
        VPUHardwareAssembler,
        validate_vpu_hw_program,
    )
    a = VPUHardwareAssembler()
    if kind == 'widen':
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
            s0_src=VCHAIN_S0_VLD0_BF16, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_NONE,
            sink_vst=VCHAIN_VST_FP32_CFG,
        )
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    elif kind == 'max_bb':
        # max(AGU0[bf16], AGU1[bf16]) -> AGU3[fp32] at TRUE II=1 (Port A=AGU0, Port B=AGU1 via S2!)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
            s0_src=VCHAIN_S0_VLD0_BF16, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_VLD2_BF16,
            sink_vst=VCHAIN_VST_FP32_CFG,
        )
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src2=1)
        a.loop_end(0)
    elif kind == 'max_bf':
        # max(AGU0[bf16], AGU1[fp32]) -> AGU3[fp32] at TRUE II=1 (Port A=AGU0, Port B=AGU1 via S2!)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
            s0_src=VCHAIN_S0_VLD0_BF16, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_VLD2,
            sink_vst=VCHAIN_VST_FP32_CFG,
        )
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src2=1)
        a.loop_end(0)
    else:
        raise ValueError(f'Unknown maxpool vstream kernel kind: {kind!r}')
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _depthwise_pair_imem(channels: int, cols: int) -> tuple[int, ...]:
    """Seed a short row of accumulators from adjacent BF16 taps without a scratch spill."""
    from opennpu.lowering.vpu_microcode import VPUHardwareAssembler, schedule_vpu_2wide_dual_issue
    a = VPUHardwareAssembler()
    width, vectors = channels // 8, cols // 8
    for i in range(2 * width):
        a.vld(8 + i, 2, bf16=True)
    a.loop_begin(0, 1)
    for i in range(vectors):
        a.vld(i, 0, bf16=True)
        a.vld(4 + i, 1, bf16=True)
    for i in range(vectors):
        a.vmul(i, i, 8 + i % width)
    for i in range(vectors):
        a.vfma(i, 4 + i, 8 + width + i % width, i)
    for i in range(vectors):
        a.vst(3, i)
    a.loop_end(0)
    a.halt()
    return schedule_vpu_2wide_dual_issue(a.code, any2_pipes=False)[0]


def _depthwise_panel(tag, x, y, weights, storage, bias_ddr, *, ih, iw, ow, stop, kh, kw, pt, pl):
    """Use the other tensor bank to process independent rows on the PE."""
    taps, c = weights.shape
    k = taps * c
    diag = np.zeros((c, taps, c), dtype='<u2')
    channels = np.arange(c)
    diag[channels, :, channels] = weights.T
    wire = _pack_paired_b_panel_fast(diag.reshape(c, k), 0, c, k)
    yield dma_transfer(tag+'.diag', group='W0', sram=0, ddr=storage.place(wire), size=len(wire))
    pitch = 2 * iw * c
    m = 2 * ow
    acc = 2 * m * k
    result = acc
    if bias_ddr is not None:
        result += 4 * m * c
        bias = result + 4 * m * c
        yield dma_transfer(tag+'.panel_bias', group='X1', sram=bias, ddr=bias_ddr, size=4*c)
    for row in range(0, stop, 2):
        name = f'{tag}.panel{row}'
        first = max(0, row - pt)
        yield rev8_window_load(
            name+'.load', group='X1', src_byte=x.address + first * pitch, dst_byte=0,
            strip_bytes=2 * kw * c, kh=kh, out_w=ow, out_h=2,
            ky_ddr=pitch, ky_sram=2 * kw * c, ox_ddr=2 * c, ox_sram=2 * k,
            oy_ddr=pitch, oy_sram=2 * k * ow, coalesce=False, pad_en=True,
            in_h=ih-first, stride_h=1, pad_top=max(0, pt-row),
            in_w_w=pitch//16, sw_w=c//8, pl_w=pl*c//8, r_cols=max(0, ow+kw-1-pl-iw),
        )
        yield paired_projection(name+'.pe', m=m, n=c, k=k, a_group='X1', b_group='W0',
                                c_group='X1', a=0, b=0, c=acc, c_stride=4*c)
        if bias_ddr is not None:
            yield broadcast_bias(name+'.bias', group='X1', rows=m, columns=c,
                                 a=acc, bias=bias, c=result, a_stride=4*c, c_stride=4*c, bf16=False)
        yield dma_transfer(name+'.store', group='X1', sram=result, store=True,
                           ddr=y.address+row*ow*4*c, size=4*m*c)


def lower_depthwise_conv_comp(
    op: DepthwiseConvOp,
    *,
    x_val: DDRValue,
    w_bytes: bytes,
    bias_bytes: bytes | None,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    hw_profile: str = 'opennpu_v1',
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower DepthwiseConvOp (`conv` or `maxpool`) into DMA + COMP OP13 / VSTREAM OP21 commands."""
    import hashlib
    ih, iw = op.input_hw
    kh, kw = op.kernel
    sh, sw = op.stride
    dh, dw = op.dilation
    pt, pl, pb, pr = op.padding
    oh, ow = conv_geometry(op.input_hw, op.kernel, op.stride, op.dilation, op.padding)
    c = op.output.shape[1]
    if c % 8 != 0:
        raise ValueError(f'DepthwiseConvOp requires C % 8 == 0, got {c}')

    is_maxpool = (op.reduce_mode == 'maxpool')
    has_matrix_engine = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    if is_maxpool and not has_matrix_engine:
        raise UnsupportedGraph(f'MaxPool2d DepthwiseConvOp requires matrix/stream VSTREAM, got hw_profile={hw_profile!r}')

    storage.require(x_val, ih * iw, 2 * c)
    w_u16 = None if is_maxpool else np.frombuffer(w_bytes, dtype='<u2').reshape(kh * kw, c)
    bias_u32 = None if (is_maxpool or bias_bytes is None) else np.frombuffer(bias_bytes, dtype='<u4').reshape(c)

    y_val = storage.allocate(oh * ow, 4 * c)
    tag = op.output.name
    num_taps = kh * kw

    # Pre-place MaxPool VSTREAM IMEM kernels in DDR once (automatically deduped/relocated by matrix_compiler)
    mp_imem: dict[str, tuple[int, int, int]] = {}  # kind -> (ddr_byte, num_words, khash32)
    if is_maxpool:
        from opennpu.isa.contract import (
            OP21_AUX_DTYPE_META_VALID,
            OP21_AUX_IN1_BF16,
            make_op20_command,
            make_op21_command,
        )
        for mk in ('widen', 'max_bb', 'max_bf'):
            mw, _ = _build_v10_vstream_max_imem(mk)
            mraw = b''.join(struct.pack('<Q', int(w)) for w in mw)
            mpad = (-len(mraw)) % 16
            mddr = int(storage.place(mraw + bytes(mpad)))
            mh = int.from_bytes(hashlib.sha256(f'v10_mp_{mk}:'.encode() + mraw).digest()[:4], 'little') or 1
            mp_imem[mk] = (mddr, len(mw), mh)

    # Fast path: In-SRAM Halo Shift-and-Accumulate (valid whenever stride_w == 1 and x is contiguous).
    # For `matrix`/`stream`, tile `ow` into column strips (`ow_tile * c <= 4096`) whenever full-row width
    # exceeds 4096 elems or replicated weights overflow X0: this cuts SRAM weight footprint up to 4x,
    # keeps `MobileNetV4 5x5 C=384` in-SRAM, and unlocks `matrix_compiler` RowBuf-hoisted `II=1` FUSED_AFFINE!
    w_pad = iw + pl + pr
    in_row_bytes = 2 * w_pad * c
    a_stride = sh * in_row_bytes
    full_out_row_bytes_f32 = 4 * ow * c

    if has_matrix_engine and c <= 4096:
        max_ow_4k = max(1, min(ow, 4096 // c))
    else:
        max_ow_4k = ow

    ow_tile = ow
    if has_matrix_engine and ow > max_ow_4k:
        ow_tile = max_ow_4k

    def _halo_geom(tile_w: int) -> tuple[int, int, int, int, int, bool, int]:
        scols = tile_w * c
        s_out_rb = 4 * scols
        wt_s = 0 if is_maxpool else align(2 * (c if planes > 1 else scols), 64)
        all_w = 0 if is_maxpool else num_taps * wt_s
        b_sram = 0 if bias_u32 is None else align(s_out_rb, 64)
        can_mac = (
            (not is_maxpool)
            and hw_profile in ('rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1')
            and scols % 8 == 0
            and (
                (has_matrix_engine and scols <= 65535 and a_stride <= 0xFFFF and s_out_rb <= 0xFFFF)
                or ((not has_matrix_engine) and scols <= 512)
            )
        )
        if is_maxpool:
            nb = 2
        elif can_mac and has_matrix_engine:
            nb = 2 if (num_taps > 1 or bias_u32 is not None) else 1
        else:
            nb = 3 if (num_taps > 1) else (2 if bias_u32 is not None else 1)
        return scols, s_out_rb, wt_s, all_w, b_sram, can_mac, nb

    def _halo_sram_bytes(slab_oh: int, all_w: int, b_sram: int, s_out_rb: int, nb: int, pitch: int = 0) -> int:
        slab_ih_pad = (slab_oh - 1) * sh + (kh - 1) * dh + 1
        buf_sz = align(slab_oh * s_out_rb, 64)
        x_sz = align(slab_ih_pad * (pitch or in_row_bytes * planes), 64)
        return x_sz + all_w + b_sram + nb * buf_sz

    # One dense plane per horizontal shift makes every vertical tap a
    # contiguous VSTREAM. Amortize the extra loads over several taps and
    # require enough space for at least half the output in each X bank.
    planes = 1
    if (hw_profile == 'opennpu_v1' and not is_maxpool and sh == sw == 1
            and ow_tile == ow and oh >= 8 and kh >= 3 and kw > 1
            and x_val.pitch == 2 * c and ow * c <= 4096
            and not np.any((w_u16 & 0x7f80) == 0x7f80)):
        _, rb, _, weights, bias, _, buffers = _halo_geom(ow)
        pitch = ow * 2 * c
        if _halo_sram_bytes((oh + 1) // 2, weights, bias, rb, buffers, kw * pitch) <= CAPACITY['X0']:
            planes = kw
            w_pad = ow
            a_stride = in_row_bytes = pitch

    strip_cols, strip_out_rb, w_tap_stride, all_w_bytes, bias_sram_bytes, can_v7_mac_halo, num_acc_bufs = _halo_geom(ow_tile)
    while has_matrix_engine and ow_tile > 1 and _halo_sram_bytes(1, all_w_bytes, bias_sram_bytes, strip_out_rb, num_acc_bufs) > CAPACITY['X0']:
        ow_tile = max(1, ow_tile // 2)
        strip_cols, strip_out_rb, w_tap_stride, all_w_bytes, bias_sram_bytes, can_v7_mac_halo, num_acc_bufs = _halo_geom(ow_tile)

    can_halo = (
        sw == 1
        and x_val.pitch == 2 * c
        and strip_cols <= (4096 if (has_matrix_engine and not is_maxpool) else 65535)
        and a_stride < (1 << 20)
        and (2 * iw * c) < (1 << 20)
        and in_row_bytes < (1 << 20)
        and ((not is_maxpool) or (a_stride <= 0xFFFF and strip_out_rb <= 0xFFFF))
    )

    if can_halo and _halo_sram_bytes(1, all_w_bytes, bias_sram_bytes, strip_out_rb, num_acc_bufs) <= CAPACITY['X0']:
        max_slab_oh = oh
        while max_slab_oh > 1 and _halo_sram_bytes(max_slab_oh, all_w_bytes, bias_sram_bytes, strip_out_rb, num_acc_bufs) > CAPACITY['X0']:
            max_slab_oh -= 1
        # Keep a fitting convolution together to avoid reloading taps and halo rows.
        if overlap and oh >= 2 and (is_maxpool or oh > max_slab_oh):
            slab_oh = min(max_slab_oh, (oh + 1) // 2)
        else:
            slab_oh = max_slab_oh

        # Two X windows and both weights fit in the VRF. For wider
        # rows the streams amortize their startup and drain faster.
        pair = (hw_profile == 'opennpu_v1' and not is_maxpool and planes == 1
                and kw >= 2 and ow_tile == ow and ow >= 2
                and strip_cols <= 4 * 8 and a_stride <= 65535)
        if pair:
            from opennpu.isa.contract import (
                OP21_AUX_DTYPE_META_VALID, OP21_AUX_IN1_BF16, OP21_AUX_IN2_BF16,
                make_op20_command, make_op21_command,
            )
            code = _depthwise_pair_imem(c, strip_cols)
            raw = struct.pack(f'<{len(code)}Q', *code)
            program = storage.place(raw.ljust(align(len(raw), 16), b'\0'))
            key = int.from_bytes(hashlib.sha256(raw).digest()[:4], 'little') or 1
        w_ddr = 0
        w_rep_len = 0
        if not is_maxpool:
            assert w_u16 is not None
            w_rep_buf = bytearray()
            for t_idx in range(num_taps):
                rep = np.tile(w_u16[t_idx], 1 if planes > 1 else ow_tile).tobytes()
                w_rep_buf.extend(rep)
                if w_tap_stride > len(rep):
                    w_rep_buf.extend(bytes(w_tap_stride - len(rep)))
            if pair:
                w_rep_buf[:4 * c] = w_u16[:2].tobytes()
            w_rep_len = len(w_rep_buf)
            w_ddr = storage.place(bytes(w_rep_buf))

        bias_ddr = None
        if bias_u32 is not None:
            b_rep = np.tile(bias_u32, ow_tile).tobytes()
            bias_ddr = storage.place(b_rep.ljust(bias_sram_bytes, b'\0'))

        # Compute slab list and column strips
        # Reserve X1 for paired PE windows if the remaining halo fits X0.
        # Wider filters spend more dense MACs per useful channel. Account
        # for both FP32 output buffers and the resident bias vector.
        split = 0
        k = num_taps * c
        panel_bytes = 2 * ow * (2 * k + 4 * c)
        if bias_ddr is not None:
            panel_bytes += (2 * ow + 1) * 4 * c
        candidate = align((oh + 1) // 2 if c <= 32 else (oh + 2) // 3, 4)
        # Avoid a diagonal PE product when a channel has taps beyond
        # the shared exponent range. Zeros do not set the exponent.
        safe = False
        if planes > 1:
            exponents = (w_u16 >> 7) & 255
            smallest = np.where(w_u16 & 0x7fff, exponents, 255).min(axis=0)
            safe = np.all(exponents.max(axis=0) < smallest + 15)
        if (safe and 0 < oh - candidate <= max_slab_oh and overlap
                and dh == dw == 1 and kw >= 3 and c <= 64 and c % 16 == 0
                and 2 * k * c <= CAPACITY['W0'] and y_val.pitch == 4 * c
                and k % 32 == 0 and ow % 4 == 0 and panel_bytes <= CAPACITY['X1']
                and ih <= 65535 and iw * c // 8 <= 4095 and pt < kh and pb < kh and pl < kw and pr < kw
                and can_use_v8_window_conv2d(input_hw=op.input_hw, kernel=op.kernel,
                                             stride=op.stride, dilation=op.dilation,
                                             padding=op.padding, ci_phys=c, co_phys=c)):
            split = candidate
            slab_oh = oh - split
        slabs = [(oy0, min(slab_oh, oh - oy0)) for oy0 in range(split, oh, slab_oh)]
        col_strips = [(ox0, min(ow_tile, ow - ox0)) for ox0 in range(0, ow, ow_tile)]
        max_x_pad_bytes = max(
            align(((cnt - 1) * sh + (kh - 1) * dh + 1) * in_row_bytes * planes, 64)
            for _, cnt in slabs
        )
        # Pad fill buffer: `0.0` for conv, `-FLT_MAX` (`0xFF7F` finite BF16) for maxpool!
        if is_maxpool:
            pad_fill_ddr = storage.place(b'\x7f\xff' * (max_x_pad_bytes // 2))
        else:
            pad_fill_ddr = storage.place(bytes(max_x_pad_bytes))

        # Fixed SRAM offsets per group (weights/bias stay resident at offset 0 across slabs!)
        w_off = 0
        bias_off = all_w_bytes
        x_pad_off = align(bias_off + bias_sram_bytes, 64)
        buf_base = align(x_pad_off + max_x_pad_bytes, 64)
        buf_sz = align(slab_oh * strip_out_rb, 64)
        acc0_off = buf_base
        acc1_off = buf_base + buf_sz
        prod_off = buf_base + 2 * buf_sz
        peak_x = buf_base + num_acc_bufs * buf_sz
        assert peak_x <= CAPACITY['X0']

        commands = []
        active_groups = ('X0', 'X1') if (overlap and len(slabs) >= 2) else ('X0',)
        if not is_maxpool:
            for g in active_groups:
                commands.append(dma_transfer(f'{tag}.{g}.wload', group=g, sram=w_off, ddr=w_ddr, size=all_w_bytes))
                if bias_ddr is not None:
                    commands.append(dma_transfer(f'{tag}.{g}.bload', group=g, sram=bias_off, ddr=bias_ddr, size=bias_sram_bytes))

        pending_store = None
        for s_idx, (oy0, cnt) in enumerate(slabs):
            g = f'X{s_idx % 2}' if (overlap and len(slabs) >= 2) else 'X0'
            st = f'{tag}.s{s_idx}'
            iy_min = oy0 * sh - pt
            iy_max = (oy0 + cnt - 1) * sh + (kh - 1) * dh - pt
            slab_ih_pad = iy_max - iy_min + 1
            x_sz = align(slab_ih_pad * in_row_bytes * planes, 64)
            needs_zero = (iy_min < 0) or (iy_max >= ih) or (pl > 0) or (pr > 0)
            v0 = max(0, iy_min)
            v1 = min(ih, iy_max + 1)
            if planes > 1 and v1 > v0:
                # Only the borders are missing. Clear top/bottom across
                # all planes, then the two gutters of each shifted view.
                for start, end in ((iy_min, v0), (v1, iy_max + 1)):
                    if start < end:
                        size = (end - start) * in_row_bytes
                        commands.append(dma_rows(
                            f'{st}.pad{start}', group=g, ddr=pad_fill_ddr,
                            sram=x_pad_off + (start - iy_min) * in_row_bytes,
                            rows=planes, row_bytes=size, sram_pitch=slab_ih_pad * in_row_bytes,
                            ddr_pitch=size,
                        ))
            elif needs_zero or planes > 1:
                if (planes == 1 and pl == pr == 0 and v1 > v0
                        and in_row_bytes == 2 * iw * c and in_row_bytes % 16 == 0):
                    top_z = v0 - iy_min
                    bot_z = (iy_max + 1) - v1
                    if top_z > 0:
                        commands.append(dma_transfer(
                            f'{st}.ztop', group=g, sram=x_pad_off, ddr=pad_fill_ddr, size=top_z * in_row_bytes,
                        ))
                    if bot_z > 0:
                        bot_off = x_pad_off + (v1 - iy_min) * in_row_bytes
                        commands.append(dma_transfer(
                            f'{st}.zbot', group=g, sram=bot_off, ddr=pad_fill_ddr, size=bot_z * in_row_bytes,
                        ))
                else:
                    commands.append(dma_transfer(f'{st}.zero', group=g, sram=x_pad_off, ddr=pad_fill_ddr, size=x_sz))
            if planes > 1 and v1 > v0:
                for kx in range(kw):
                    dx = kx * dw - pl
                    first, last = min(ow, max(0, -dx)), max(0, min(ow, iw - dx))
                    base = x_pad_off + (kx * slab_ih_pad + v0 - iy_min) * in_row_bytes
                    for start, end in ((0, first), (last, ow)):
                        if start < end:
                            size = (end - start) * 2 * c
                            commands.append(dma_rows(
                                f'{st}.pad{kx}.{start}', group=g, ddr=pad_fill_ddr,
                                sram=base + start * 2 * c, rows=v1 - v0, row_bytes=size,
                                sram_pitch=in_row_bytes, ddr_pitch=size,
                            ))
                    if first < last:
                        commands.append(dma_rows(
                            f'{st}.xload{kx}', group=g,
                            sram=base + first * 2 * c,
                            ddr=x_val.address + (v0 * iw + first + dx) * 2 * c,
                            rows=v1 - v0, row_bytes=(last - first) * 2 * c,
                            sram_pitch=in_row_bytes, ddr_pitch=2 * iw * c,
                        ))
            elif v1 > v0:
                valid_rows = v1 - v0
                sram_dst = x_pad_off + (v0 - iy_min) * in_row_bytes + pl * 2 * c
                ddr_src = x_val.address + v0 * (2 * iw * c)
                commands.append(dma_rows(
                    f'{st}.xload', group=g, sram=sram_dst, ddr=ddr_src,
                    rows=valid_rows, row_bytes=2 * iw * c,
                    sram_pitch=in_row_bytes, ddr_pitch=2 * iw * c,
                ))

            for cs_i, (ox0, ox_cnt) in enumerate(col_strips):
                cst = st if len(col_strips) == 1 else f'{st}.c{cs_i}'
                cur_cols = ox_cnt * c
                cur_out_rb = 4 * cur_cols
                use_v7_mac = can_v7_mac_halo and (has_matrix_engine or cnt > 1)
                cur_acc = acc0_off
                nxt_acc = acc1_off

                if is_maxpool:
                    tap_addrs = [
                        x_pad_off + (ky * dh * w_pad + ox0 * sw + kx * dw) * 2 * c
                        for ky in range(kh) for kx in range(kw)
                    ]
                    in_span_sz = (cnt - 1) * a_stride + 2 * cur_cols
                    out_span_sz = cnt * cur_out_rb
                    if num_taps == 1:
                        mddr, mnw, mh = mp_imem['widen']
                        ld_w = f'{cst}.mp_ld_widen'
                        commands.append(make_op20_command(
                            ld_w, ddr_src_byte=mddr, imem_dst_word=0,
                            num_words=mnw, kernel_hash32=mh, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{cst}.t0.mp', x_group=g, start_pc=0, imem_words=mnw, kernel_hash32=mh,
                            rows=cnt, cols=cur_cols,
                            reads=(Span(g, tap_addrs[0], tap_addrs[0] + in_span_sz),),
                            writes=(Span(g, cur_acc, cur_acc + out_span_sz),),
                            in_row_stride_bytes=a_stride, out_row_stride_bytes=cur_out_rb,
                            bf16_in=True, bf16_out=False, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(ld_w,),
                        ))
                    else:
                        # Fuse tap 0 & tap 1 into 1 single II=1 VSTREAM `max(BF16, BF16) -> FP32`!
                        mddr_bb, mnw_bb, mh_bb = mp_imem['max_bb']
                        ld_bb = f'{cst}.mp_ld_bb'
                        commands.append(make_op20_command(
                            ld_bb, ddr_src_byte=mddr_bb, imem_dst_word=0,
                            num_words=mnw_bb, kernel_hash32=mh_bb, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{cst}.t01.mp', x_group=g, start_pc=0, imem_words=mnw_bb, kernel_hash32=mh_bb,
                            rows=cnt, cols=cur_cols,
                            reads=(
                                Span(g, tap_addrs[0], tap_addrs[0] + in_span_sz),
                                Span(g, tap_addrs[1], tap_addrs[1] + in_span_sz),
                            ),
                            writes=(Span(g, cur_acc, cur_acc + out_span_sz),),
                            in_row_stride_bytes=a_stride, out_row_stride_bytes=cur_out_rb,
                            bf16_in=True, bf16_out=False, use_inst_dtype=True,
                            kernel_kind='CUSTOM',
                            aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID | OP21_AUX_IN1_BF16,
                            after=(ld_bb,),
                        ))
                        if num_taps > 2:
                            mddr_bf, mnw_bf, mh_bf = mp_imem['max_bf']
                            ld_bf = f'{cst}.mp_ld_bf'
                            commands.append(make_op20_command(
                                ld_bf, ddr_src_byte=mddr_bf, imem_dst_word=0,
                                num_words=mnw_bf, kernel_hash32=mh_bf, hp4_burst=True, invalidate_tag=False,
                            ))
                            for t_idx in range(2, num_taps):
                                commands.append(make_op21_command(
                                    f'{cst}.t{t_idx}.mp', x_group=g, start_pc=0, imem_words=mnw_bf, kernel_hash32=mh_bf,
                                    rows=cnt, cols=cur_cols,
                                    reads=(
                                        Span(g, tap_addrs[t_idx], tap_addrs[t_idx] + in_span_sz),
                                        Span(g, cur_acc, cur_acc + out_span_sz),
                                    ),
                                    writes=(Span(g, nxt_acc, nxt_acc + out_span_sz),),
                                    in_row_stride_bytes=a_stride, out_row_stride_bytes=cur_out_rb,
                                    bf16_in=True, bf16_out=False,
                                    in1_use_out_stride=True, use_inst_dtype=True,
                                    kernel_kind='CUSTOM',
                                    aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                                    after=(ld_bf,) if t_idx == 2 else (),
                                ))
                                cur_acc, nxt_acc = nxt_acc, cur_acc
                else:
                    # On a dense plane each pixel is a row. The VSTREAM row
                    # buffer wraps at C, so a single weight vector suffices.
                    pixels, ncols = (ow, c) if planes > 1 else (1, cur_cols)
                    step = 2 * c if planes > 1 else a_stride
                    if pair:
                        load = f'{cst}.pair_load'
                        commands.append(make_op20_command(
                            load, ddr_src_byte=program, imem_dst_word=0, num_words=len(code),
                            kernel_hash32=key, hp4_burst=True, invalidate_tag=False,
                        ))
                        size = (cnt - 1) * a_stride + 2 * cur_cols
                        commands.append(make_op21_command(
                            f'{cst}.pair', x_group=g, start_pc=0, imem_words=len(code), kernel_hash32=key,
                            rows=cnt, cols=cur_cols, in_row_stride_bytes=a_stride, out_row_stride_bytes=cur_out_rb,
                            reads=(Span(g, x_pad_off, x_pad_off + size),
                                   Span(g, x_pad_off + dw * 2 * c, x_pad_off + dw * 2 * c + size),
                                   Span(g, w_off, w_off + 2 * cur_cols)),
                            writes=(Span(g, cur_acc, cur_acc + cnt * cur_out_rb),),
                            bf16_in=True, bf16_out=False, use_inst_dtype=True, in2_broadcast_row=True,
                            aux_meta=OP21_AUX_DTYPE_META_VALID | OP21_AUX_IN1_BF16 | OP21_AUX_IN2_BF16,
                            after=(load,),
                        ))
                    for ky in range(kh):
                        for kx in range(kw):
                            t_idx = ky * kw + kx
                            if pair and t_idx < 2:
                                continue
                            shift = kx * slab_ih_pad * ow if planes > 1 else kx * dw
                            tap_a = x_pad_off + (ky * dh * w_pad + ox0 * sw + shift) * 2 * c
                            tap_w = w_off + t_idx * w_tap_stride
                            if t_idx == 0:
                                commands.append(broadcast_bias(
                                    f'{cst}.t{t_idx}.mul', group=g, rows=cnt * pixels, columns=ncols,
                                    a=tap_a, bias=tap_w, c=cur_acc,
                                    a_stride=step, b_stride=0, c_stride=4 * ncols,
                                    bf16=False, multiply=True, a_bf16=True, b_bf16=True,
                                ))
                            elif use_v7_mac:
                                # Clip pairs together. After two ping-pong writes
                                # the untouched rows are still in the right buffer.
                                lo, hi = 0, cnt
                                first_tap = (t_idx - 1) | 1
                                if planes > 1 and first_tap + 1 < num_taps:
                                    lo = max(0, -iy_min - (first_tap + 1) // kw * dh)
                                    hi = min(cnt, ih - iy_min - first_tap // kw * dh)
                                    if lo >= hi:
                                        continue
                                offset = lo * cur_out_rb
                                commands.append(rev7_fused_affine(
                                    f'{cst}.t{t_idx}.mac', group=g, rows=(hi - lo) * pixels, columns=ncols,
                                    a=tap_a + lo * a_stride, b=tap_w, acc=cur_acc + offset, c=nxt_acc + offset,
                                    a_stride=step, c_stride=4 * ncols, acc_stride=4 * ncols,
                                    a_bf16=True, b_bf16=True, acc_bf16=False, c_bf16=False,
                                    allow_v9_large=has_matrix_engine,
                                ))
                                cur_acc, nxt_acc = nxt_acc, cur_acc
                            else:
                                commands.append(broadcast_bias(
                                    f'{cst}.t{t_idx}.mul', group=g, rows=cnt, columns=cur_cols,
                                    a=tap_a, bias=tap_w, c=prod_off,
                                    a_stride=a_stride, b_stride=0, c_stride=cur_out_rb,
                                    bf16=False, multiply=True, a_bf16=True, b_bf16=True,
                                ))
                                commands.append(broadcast_bias(
                                    f'{cst}.t{t_idx}.add', group=g, rows=cnt, columns=cur_cols,
                                    a=cur_acc, bias=prod_off, c=nxt_acc,
                                    a_stride=cur_out_rb, b_stride=cur_out_rb, c_stride=cur_out_rb,
                                    bf16=False, multiply=False, a_bf16=False, b_bf16=False,
                                ))
                                cur_acc, nxt_acc = nxt_acc, cur_acc

                    if bias_ddr is not None:
                        commands.append(broadcast_bias(
                            f'{cst}.bias', group=g, rows=cnt, columns=cur_cols,
                            a=cur_acc, bias=bias_off, c=nxt_acc,
                            a_stride=cur_out_rb, b_stride=0, c_stride=cur_out_rb,
                            bf16=False, multiply=False, a_bf16=False, b_bf16=False,
                        ))
                        cur_acc = nxt_acc

                if len(col_strips) == 1 and y_val.pitch == 4 * c:
                    store_cmd = dma_transfer(
                        f'{cst}.store', group=g, sram=cur_acc,
                        ddr=y_val.address + oy0 * full_out_row_bytes_f32,
                        size=cnt * full_out_row_bytes_f32, store=True,
                    )
                elif len(col_strips) == 1:
                    store_cmd = dma_rows(
                        f'{cst}.store', group=g, sram=cur_acc,
                        ddr=y_val.address + (oy0 * ow) * y_val.pitch,
                        rows=cnt * ow, row_bytes=4 * c,
                        sram_pitch=4 * c, ddr_pitch=y_val.pitch, store=True,
                    )
                elif y_val.pitch == 4 * c:
                    store_cmd = dma_rows(
                        f'{cst}.store', group=g, sram=cur_acc,
                        ddr=y_val.address + (oy0 * ow + ox0) * 4 * c,
                        rows=cnt, row_bytes=cur_out_rb,
                        sram_pitch=cur_out_rb, ddr_pitch=full_out_row_bytes_f32, store=True,
                    )
                else:
                    raise ValueError(
                        f'DepthwiseConvOp multi-strip halo store requires tight destination pitch '
                        f'y_val.pitch={y_val.pitch} == {4 * c}'
                    )

                is_last_strip = (cs_i == len(col_strips) - 1)
                if overlap and len(slabs) >= 2 and is_last_strip:
                    if pending_store is not None:
                        commands.append(pending_store)
                    pending_store = store_cmd
                else:
                    commands.append(store_cmd)

        if pending_store is not None:
            commands.append(pending_store)

        if split:
            commands.extend(_depthwise_panel(tag, x_val, y_val, w_u16, storage, bias_ddr,
                                             ih=ih, iw=iw, ow=ow, stop=split,
                                             kh=kh, kw=kw, pt=pt, pl=pl))
        pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
        meta = dict(
            strategy='in_sram_halo_maxpool' if is_maxpool else 'in_sram_halo_shift_accumulate',
            pe_rows=split,
            slabs=len(slabs),
            slab_oh=slab_oh,
            ow_tile=ow_tile,
            col_strips=len(col_strips),
            peak_x_bytes=max(peak_x, panel_bytes if split else 0),
            weight_bytes=w_rep_len + (2 * k * c if split else 0),
            commands=len(commands),
            pages=len(pages),
        )
        return pages, y_val, meta

    # General fallback: Strided per-tap pixel gather + COMP shift-accumulate / VSTREAM MaxPool (any stride/dilation/width)
    # On matrix/v10, coalesce `pix_grp` contiguous pixels per VPU row (`pix_grp * c <= 4096`) to cut
    # per-row VSTREAM VS_DRAIN stalls by up to 8x while keeping RowBuf weight preloads < 3%!
    count = oh * ow
    pix_grp = 1
    if has_matrix_engine and (not is_maxpool) and c % 8 == 0:
        # One pixel already supplies eight vectors at this width.
        # A single broadcast vector also avoids a separate tail command.
        for cand_g in (() if hw_profile == 'opennpu_v1' and c >= 64 else (8, 4, 2)):
            gc = cand_g * c
            if (
                gc <= 4096
                and 4 * gc <= 0xFFFF
                and count >= 4 * cand_g
                and num_taps * align(2 * gc, 64) <= CAPACITY['X0'] // 6
            ):
                pix_grp = cand_g
                break

    eff_c = pix_grp * c
    w_tap_s = 0 if is_maxpool else align(2 * eff_c, 64)
    all_w_s = 0 if is_maxpool else num_taps * w_tap_s
    bias_s = align(4 * eff_c, 64) if bias_u32 is not None else 0
    w_ddr = 0
    w_buf_len = 0
    if not is_maxpool:
        assert w_u16 is not None
        w_buf = bytearray()
        for t_idx in range(num_taps):
            raw = (np.tile(w_u16[t_idx], pix_grp) if pix_grp > 1 else w_u16[t_idx]).tobytes()
            w_buf.extend(raw.ljust(w_tap_s, b'\0'))
        w_buf_len = len(w_buf)
        w_ddr = storage.place(bytes(w_buf))
    bias_ddr = (
        storage.place((np.tile(bias_u32, pix_grp) if pix_grp > 1 else bias_u32).tobytes().ljust(bias_s, b'\0'))
        if bias_u32 is not None else None
    )

    can_v7_mac_fb = (
        (not is_maxpool)
        and hw_profile in ('rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1')
        and eff_c % 8 == 0
        and (
            (has_matrix_engine and eff_c <= 65535 and 4 * eff_c <= 0xFFFF)
            or ((not has_matrix_engine) and eff_c <= 512)
        )
    )
    num_acc_bufs_fb = 2 if (is_maxpool or (can_v7_mac_fb and has_matrix_engine)) else (
        3 if (num_taps > 1) else (2 if bias_u32 is not None else 1)
    )

    if is_maxpool and (2 * c > 0xFFFF or 4 * c > 0xFFFF or c > 65535):
        raise ValueError(
            f'DepthwiseConvOp MaxPool fallback OP21 stride/width limit exceeded: '
            f'C={c}, in_stride={2 * c}, out_stride={4 * c} > 65535'
        )

    per_pix = 2 * c + num_acc_bufs_fb * 4 * c
    avail_fb = CAPACITY['X0'] - all_w_s - bias_s - 512
    max_pix = avail_fb // per_pix if avail_fb > 0 else 0
    if max_pix < 1 and pix_grp > 1:
        # Retry without pixel grouping (`pix_grp = 1`) before failing closed
        pix_grp = 1
        eff_c = c
        w_tap_s = 0 if is_maxpool else align(2 * eff_c, 64)
        all_w_s = 0 if is_maxpool else num_taps * w_tap_s
        bias_s = align(4 * eff_c, 64) if bias_u32 is not None else 0
        if not is_maxpool:
            assert w_u16 is not None
            w_buf = bytearray()
            for t_idx in range(num_taps):
                rep = w_u16[t_idx].tobytes()
                w_buf.extend(rep)
                if w_tap_s > len(rep):
                    w_buf.extend(bytes(w_tap_s - len(rep)))
            w_buf_len = len(w_buf)
            w_ddr = storage.place(bytes(w_buf))
        if bias_u32 is not None:
            bias_ddr = storage.place(bias_u32.tobytes().ljust(bias_s, b'\0'))
        avail_fb = CAPACITY['X0'] - all_w_s - bias_s - 512
        max_pix = avail_fb // per_pix if avail_fb > 0 else 0
    if max_pix < 1:
        raise ValueError(
            f'DepthwiseConvOp fallback cannot fit 1 output pixel in X0 '
            f'(C={c}, taps={num_taps}, weights={all_w_s}B, bias={bias_s}B, per_pix={per_pix}B, X0={CAPACITY["X0"]}B)'
        )
    tile_pix = min(count, max_pix, (count + 1) // 2 if (overlap and count >= 2) else count)
    if pix_grp > 1 and tile_pix >= 2 * pix_grp:
        tile_pix = (tile_pix // pix_grp) * pix_grp
    x_buf_sz = align(tile_pix * 2 * c, 64)
    acc_sz = align(tile_pix * 4 * c, 64)
    # Note: Hardware `device_vpu_8lane_top.sv` (`nan_inf_sticky`) raises `0x1001` if any VPU store
    # writes `+/-Inf` or `NaN` to SRAM, so MaxPool border padding uses finite BF16 `-FLT_MAX` (`0xFF7F`).
    if is_maxpool:
        pad_fill_fb = storage.place(b'\x7f\xff' * (x_buf_sz // 2))
    else:
        pad_fill_fb = storage.place(bytes(x_buf_sz))

    w_off = 0
    bias_off = all_w_s
    x_off = align(bias_off + bias_s, 64)
    acc0_off = align(x_off + x_buf_sz, 64)
    acc1_off = acc0_off + acc_sz
    prod_off = acc0_off + 2 * acc_sz
    peak_x = acc0_off + num_acc_bufs_fb * acc_sz
    if peak_x > CAPACITY['X0']:
        raise ValueError(
            f'DepthwiseConvOp fallback SRAM peak {peak_x}B exceeds X0 capacity {CAPACITY["X0"]}B'
        )

    tiles = [(p0, min(tile_pix, count - p0)) for p0 in range(0, count, tile_pix)]
    commands = []
    active_groups = ('X0', 'X1') if (overlap and len(tiles) >= 2) else ('X0',)
    if not is_maxpool:
        for g in active_groups:
            commands.append(dma_transfer(f'{tag}.{g}.wload', group=g, sram=w_off, ddr=w_ddr, size=all_w_s))
            if bias_ddr is not None:
                commands.append(dma_transfer(f'{tag}.{g}.bload', group=g, sram=bias_off, ddr=bias_ddr, size=bias_s))

    pending_store = None
    for s_idx, (p0, cnt) in enumerate(tiles):
        g = f'X{s_idx % 2}' if (overlap and len(tiles) >= 2) else 'X0'
        st = f'{tag}.p{s_idx}'
        cur_acc, nxt_acc = acc0_off, acc1_off

        # Split `cnt` into `(full_rows, eff_c)` main body + optional `< pix_grp` tail (0 extra weights!)
        grp_rows = (cnt // pix_grp) if (pix_grp > 1 and cnt >= 2 * pix_grp) else 0
        grp_pix = grp_rows * pix_grp
        rem_pix = cnt - grp_pix

        def _emit_fb_tap_chunk(
            cname: str, *, r_cnt: int, cols_w: int, x_base_o: int, tap_w_o: int,
            acc_in_o: int, acc_out_o: int, t_i: int,
        ) -> None:
            use_mac = can_v7_mac_fb and (has_matrix_engine or r_cnt > 1)
            if t_i == 0:
                commands.append(broadcast_bias(
                    f'{cname}.mul', group=g, rows=r_cnt, columns=cols_w,
                    a=x_base_o, bias=tap_w_o, c=acc_in_o,
                    a_stride=2 * cols_w, b_stride=0, c_stride=4 * cols_w,
                    bf16=False, multiply=True, a_bf16=True, b_bf16=True,
                ))
            elif use_mac:
                commands.append(rev7_fused_affine(
                    f'{cname}.mac', group=g, rows=r_cnt, columns=cols_w,
                    a=x_base_o, b=tap_w_o, acc=acc_in_o, c=acc_out_o,
                    a_stride=2 * cols_w, c_stride=4 * cols_w, acc_stride=4 * cols_w,
                    a_bf16=True, b_bf16=True, acc_bf16=False, c_bf16=False,
                    allow_v9_large=has_matrix_engine,
                ))
            else:
                commands.append(broadcast_bias(
                    f'{cname}.mul', group=g, rows=r_cnt, columns=cols_w,
                    a=x_base_o, bias=tap_w_o, c=prod_off,
                    a_stride=2 * cols_w, b_stride=0, c_stride=4 * cols_w,
                    bf16=False, multiply=True, a_bf16=True, b_bf16=True,
                ))
                commands.append(broadcast_bias(
                    f'{cname}.add', group=g, rows=r_cnt, columns=cols_w,
                    a=acc_in_o, bias=prod_off, c=acc_out_o,
                    a_stride=4 * cols_w, b_stride=4 * cols_w, c_stride=4 * cols_w,
                    bf16=False, multiply=False, a_bf16=False, b_bf16=False,
                ))

        for ky in range(kh):
            for kx in range(kw):
                t_idx = ky * kw + kx
                pixels = []
                for j in range(cnt):
                    oy, ox = divmod(p0 + j, ow)
                    iy = oy * sh + ky * dh - pt
                    ix = ox * sw + kx * dw - pl
                    if 0 <= iy < ih and 0 <= ix < iw:
                        pixels.append((j, iy * iw + ix))
                if len(pixels) < cnt:
                    commands.append(dma_transfer(f'{st}.t{t_idx}.z', group=g, sram=x_off, ddr=pad_fill_fb, size=cnt * 2 * c))
                for r_i, (row, pix, num, step) in enumerate(_pixel_runs(pixels)):
                    commands.append(dma_rows(
                        f'{st}.t{t_idx}.r{r_i}', group=g, sram=x_off + row * 2 * c,
                        ddr=x_val.address + pix * x_val.pitch, rows=num, row_bytes=2 * c,
                        sram_pitch=2 * c, ddr_pitch=(step or 1) * x_val.pitch,
                    ))
                if is_maxpool:
                    if t_idx == 0:
                        mddr_w, mnw_w, mh_w = mp_imem['widen']
                        ld_w = f'{st}.t0.mp_ld_widen'
                        commands.append(make_op20_command(
                            ld_w, ddr_src_byte=mddr_w, imem_dst_word=0,
                            num_words=mnw_w, kernel_hash32=mh_w, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{st}.t0.mp', x_group=g, start_pc=0, imem_words=mnw_w, kernel_hash32=mh_w,
                            rows=cnt, cols=c,
                            reads=(Span(g, x_off, x_off + cnt * 2 * c),),
                            writes=(Span(g, cur_acc, cur_acc + cnt * 4 * c),),
                            in_row_stride_bytes=2 * c, out_row_stride_bytes=4 * c,
                            bf16_in=True, bf16_out=False, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(ld_w,),
                        ))
                    else:
                        mddr_bf, mnw_bf, mh_bf = mp_imem['max_bf']
                        ld_bf = f'{st}.t{t_idx}.mp_ld_bf'
                        commands.append(make_op20_command(
                            ld_bf, ddr_src_byte=mddr_bf, imem_dst_word=0,
                            num_words=mnw_bf, kernel_hash32=mh_bf, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{st}.t{t_idx}.mp', x_group=g, start_pc=0, imem_words=mnw_bf, kernel_hash32=mh_bf,
                            rows=cnt, cols=c,
                            reads=(
                                Span(g, x_off, x_off + cnt * 2 * c),
                                Span(g, cur_acc, cur_acc + cnt * 4 * c),
                            ),
                            writes=(Span(g, nxt_acc, nxt_acc + cnt * 4 * c),),
                            in_row_stride_bytes=2 * c, out_row_stride_bytes=4 * c,
                            bf16_in=True, bf16_out=False,
                            in1_use_out_stride=True, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(ld_bf,),
                        ))
                        cur_acc, nxt_acc = nxt_acc, cur_acc
                else:
                    tap_w = w_off + t_idx * w_tap_s
                    if grp_rows > 0:
                        _emit_fb_tap_chunk(
                            f'{st}.t{t_idx}', r_cnt=grp_rows, cols_w=eff_c,
                            x_base_o=x_off, tap_w_o=tap_w,
                            acc_in_o=cur_acc, acc_out_o=nxt_acc, t_i=t_idx,
                        )
                    if rem_pix > 0:
                        _emit_fb_tap_chunk(
                            f'{st}.t{t_idx}.rem', r_cnt=rem_pix, cols_w=c,
                            x_base_o=x_off + grp_pix * 2 * c, tap_w_o=tap_w,
                            acc_in_o=cur_acc + grp_pix * 4 * c, acc_out_o=nxt_acc + grp_pix * 4 * c, t_i=t_idx,
                        )
                    if t_idx > 0:
                        cur_acc, nxt_acc = nxt_acc, cur_acc
        if bias_ddr is not None:
            if grp_rows > 0:
                commands.append(broadcast_bias(
                    f'{st}.bias', group=g, rows=grp_rows, columns=eff_c,
                    a=cur_acc, bias=bias_off, c=nxt_acc,
                    a_stride=4 * eff_c, b_stride=0, c_stride=4 * eff_c,
                    bf16=False, multiply=False, a_bf16=False, b_bf16=False,
                ))
            if rem_pix > 0:
                commands.append(broadcast_bias(
                    f'{st}.bias.rem', group=g, rows=rem_pix, columns=c,
                    a=cur_acc + grp_pix * 4 * c, bias=bias_off, c=nxt_acc + grp_pix * 4 * c,
                    a_stride=4 * c, b_stride=0, c_stride=4 * c,
                    bf16=False, multiply=False, a_bf16=False, b_bf16=False,
                ))
            cur_acc = nxt_acc
        store_cmd = dma_rows(
            f'{st}.store', group=g, sram=cur_acc, ddr=y_val.address + p0 * y_val.pitch,
            rows=cnt, row_bytes=4 * c, sram_pitch=4 * c, ddr_pitch=y_val.pitch, store=True,
        )
        if overlap and len(tiles) >= 2:
            if pending_store is not None:
                commands.append(pending_store)
            pending_store = store_cmd
        else:
            commands.append(store_cmd)
    if pending_store is not None:
        commands.append(pending_store)
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    meta = dict(
        strategy='per_tap_pixel_gather_maxpool' if is_maxpool else 'per_tap_pixel_gather_comp',
        slabs=len(tiles),
        pix_grp=pix_grp,
        peak_x_bytes=peak_x,
        weight_bytes=w_buf_len,
        commands=len(commands),
        pages=len(pages),
    )
    return pages, y_val, meta


def eval_depthwise_conv_comp(
    x_u16: np.ndarray,
    w_u16: np.ndarray,
    bias_u32: np.ndarray | None,
    *,
    input_hw: tuple[int, int],
    kernel: tuple[int, int],
    stride: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int, int, int],
    reduce_mode: str = 'conv',
) -> np.ndarray:
    """Bit-exact hardware reference for `DepthwiseConvOp` (`conv` or `maxpool`)."""
    ih, iw = input_hw
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    pt, pl, pb, pr = padding
    oh, ow = conv_geometry(input_hw, kernel, stride, dilation, padding)
    c = x_u16.shape[1]
    x_hwc = x_u16.reshape(ih, iw, c)
    if reduce_mode == 'maxpool':
        x_pad = np.full((ih + pt + pb, iw + pl + pr, c), np.uint16(0xFF7F), dtype='<u2')
        x_pad[pt:pt + ih, pl:pl + iw, :] = x_hwc
        acc_f: np.ndarray | None = None
        for ky in range(kh):
            for kx in range(kw):
                ys = ky * dh + np.arange(oh) * sh
                xs = kx * dw + np.arange(ow) * sw
                x_tap = (x_pad[np.ix_(ys, xs)].reshape(oh * ow, c).astype('<u4') << 16).view('<f4')
                acc_f = x_tap.copy() if acc_f is None else np.maximum(acc_f, x_tap)
        assert acc_f is not None
        return np.ascontiguousarray(acc_f, dtype='<f4').view('<u4')
    w_taps = w_u16.reshape(kh, kw, c)
    x_pad = np.zeros((ih + pt + pb, iw + pl + pr, c), dtype='<u2')
    x_pad[pt:pt + ih, pl:pl + iw, :] = x_hwc

    acc = None
    for ky in range(kh):
        for kx in range(kw):
            ys = ky * dh + np.arange(oh) * sh
            xs = kx * dw + np.arange(ow) * sw
            x_tap = x_pad[np.ix_(ys, xs)].reshape(oh * ow, c).astype('<u4') << 16
            w_tap = np.broadcast_to((w_taps[ky, kx].astype('<u4') << 16)[None, :], (oh * ow, c))
            prod = fp32_binary_bits(x_tap, w_tap, operation='mul')
            acc = prod if acc is None else fp32_binary_bits(acc, prod, operation='add')
    if bias_u32 is not None:
        b = np.broadcast_to(bias_u32.reshape(1, c), (oh * ow, c))
        acc = fp32_binary_bits(acc, b, operation='add')
    return acc


# ==============================================================================
# 2. DynamicMatMulOp (Activation x Activation BF16 MatMul via OP18 + OP2)
# ==============================================================================

@dataclass(frozen=True)
class DynamicMatMulOp:
    """Batched or unbatched dynamic activation x activation BF16 MatMul.

    Computes for each batch `h in 0..batch-1`:
      `Y[h] = opA(A[h]) @ opB(B[h])`  where `opA(A[h])` is `[m, k]` and `opB(B[h])` is `[k, n]`.
    Uses ONLY frozen `e17aa85` OpenNPU primitives: `OP18` (`pack_attention_operand`) to pack
    live B into `W0/W1` (and optional `transpose_a` via `OP18`) + `OP2` (`paired_projection`).
    """

    inputs: tuple[str, str]
    output: Tensor
    batch: int
    m: int
    n: int
    k: int
    a_layout: str = 'head_major'   # 'head_major' or 'token_major'
    b_layout: str = 'head_major'   # 'head_major' or 'token_major'
    out_layout: str = 'head_major' # 'head_major' or 'token_major'
    transpose_a: bool = False
    transpose_b: bool = False


def _batch_slice(val: DDRValue, h: int, batch: int, rows_per_batch: int, cols_bytes: int, layout: str) -> DDRValue:
    if batch == 1:
        return val
    if layout == 'head_major':
        return val.row_slice(h * rows_per_batch, rows_per_batch)
    if layout == 'token_major':
        return val.columns(h * cols_bytes, cols_bytes)
    raise ValueError(f'Unknown layout {layout!r}')


def lower_dynamic_matmul(
    op: DynamicMatMulOp,
    *,
    a_val: DDRValue,
    b_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    max_k: int = 12288,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower DynamicMatMulOp using frozen OpenNPU `OP18` + `OP2` on `storage`."""
    batch, m, n, k = op.batch, op.m, op.n, op.k
    m_pad = align(m, 8)
    n_pad = align(n, 16)
    k_pad = align(k, 32)
    out_bf16 = op.output.dtype == 'bf16'
    out_eb = ELEMENT_BYTES[op.output.dtype]
    out_cols = op.output.shape[1] // (batch if op.out_layout == 'token_major' else 1)
    if out_cols < n or (out_eb * out_cols) % 16 != 0:
        raise ValueError(f'DynamicMatMulOp output cols {out_cols} invalid for logical n={n}')

    if op.out_layout == 'token_major':
        y_val = storage.allocate(m, out_eb * batch * out_cols)
    else:
        y_val = storage.allocate(batch * m, out_eb * out_cols)

    # Determine source row/col dimensions per batch for A and B
    a_rows = k if op.transpose_a else m
    a_cols = (a_val.row_bytes // 2) // (batch if op.a_layout == 'token_major' else 1)
    b_rows = n if op.transpose_b else k
    b_cols = (b_val.row_bytes // 2) // (batch if op.b_layout == 'token_major' else 1)

    # Pack geometry for B into W0/W1:
    # - transpose_b=True: B is [n, k] -> pack(tokens=n, padded_tokens=n_pad, channels=k_pad, transpose=True)
    # - transpose_b=False: B is [k, n] -> pack(tokens=k, padded_tokens=k_pad, channels=n_pad, transpose=False)
    b_pack_tokens = b_rows
    b_pack_padded = n_pad if op.transpose_b else k_pad
    b_pack_channels = k_pad if op.transpose_b else n_pad
    b_stage_bytes = b_pack_tokens * 2 * b_pack_channels
    w_bytes = 2 * n_pad * k_pad
    if b_stage_bytes > CAPACITY['X1'] or w_bytes > CAPACITY['W0']:
        raise ValueError(
            f'DynamicMatMulOp B[{b_rows},{b_cols}] exceeds single-W SRAM fit '
            f'(stage={b_stage_bytes}, W={w_bytes})'
        )

    # A/C stripe planning inside X0/X1
    a_stride = 2 * k_pad
    c_stride = out_eb * n_pad
    max_stripe = min(m_pad, (CAPACITY['X0'] - 256) // (a_stride + c_stride))
    max_stripe = max(8, (max_stripe // 8) * 8)
    if max_stripe * (a_stride + c_stride) > CAPACITY['X0']:
        raise ValueError('DynamicMatMulOp 8-row stripe exceeds X0 capacity')
    # Preserve a contiguous result for short products. Transposed B
    # benefits from overlapping the pack and the two X-bank stripes.
    stripe_rows = max_stripe
    if overlap and (m >= 32 or op.transpose_b):
        stripe_rows = min(64, max_stripe, align((m + 1) // 2, 8))
    c_off = align(stripe_rows * a_stride, 64)

    # Zero buffer for padding A/B tails and optional transpose_a scratch clear
    m_ch = align(m, 16)
    max_zero = max(
        stripe_rows * a_stride,
        b_stage_bytes,
        (16 * 2 * m_ch) if op.transpose_a else 0,
        (m * 2 * k_pad) if op.transpose_a else 0,
    )
    zero_ddr = storage.place(bytes(max_zero))
    at_scratch = storage.allocate(m, 2 * k_pad, fill=0) if op.transpose_a else None

    tag = op.output.name
    commands = []
    peak_x = max(b_stage_bytes, c_off + stripe_rows * c_stride)

    for h in range(batch):
        ht = f'{tag}.h{h}'
        wg = f'W{h % 2}' if (overlap and batch >= 2) else 'W0'
        a_h = _batch_slice(a_val, h, batch, a_rows, 2 * a_cols, op.a_layout)
        b_h = _batch_slice(b_val, h, batch, b_rows, 2 * b_cols, op.b_layout)
        y_h = _batch_slice(y_val, h, batch, m, out_eb * out_cols, op.out_layout)

        # Optional on-device transpose_a: A_h [k, m] -> at_scratch [m, k_pad] via OP18 16-row stripes
        if op.transpose_a:
            assert at_scratch is not None
            # Stateless on-device clear of at_scratch when k_pad > align(k, 16)
            if k_pad > align(k, 16):
                commands.append(dma_transfer(f'{ht}.at.zld', group='X0', sram=0, ddr=zero_ddr, size=m * 2 * k_pad))
                commands.append(dma_transfer(f'{ht}.at.zst', group='X0', sram=0, ddr=at_scratch.address,
                                             size=m * 2 * k_pad, store=True))
            for r0 in range(0, k, 16):
                live_r = min(16, k - r0)
                if a_cols < m_ch:
                    commands.append(dma_transfer(f'{ht}.at.{r0}.z', group='X0', sram=0, ddr=zero_ddr,
                                                 size=live_r * 2 * m_ch))
                commands.append(dma_rows(
                    f'{ht}.at.{r0}.ld', group='X0', sram=0,
                    ddr=a_h.address + r0 * a_h.pitch, rows=live_r, row_bytes=2 * a_cols,
                    sram_pitch=2 * m_ch, ddr_pitch=a_h.pitch,
                ))
                commands.append(pack_attention_operand(
                    f'{ht}.at.{r0}.tr', source_group='X0', target_group=wg,
                    tokens=live_r, padded_tokens=16, channels=m_ch,
                    source=0, target=0, source_stride=2 * m_ch, transpose=True,
                ))
                commands.append(dma_rows(
                    f'{ht}.at.{r0}.st', group=wg, sram=0,
                    ddr=at_scratch.address + 2 * r0, rows=m, row_bytes=32,
                    sram_pitch=32, ddr_pitch=2 * k_pad, store=True,
                ))
            a_eff = at_scratch
            a_eff_cols = k_pad
        else:
            a_eff = a_h
            a_eff_cols = a_cols

        # Stage B_h into X1 and pack into W{h%2} via OP18!
        if b_cols < b_pack_channels:
            commands.append(dma_transfer(f'{ht}.b.z', group='X1', sram=0, ddr=zero_ddr, size=b_stage_bytes))
        commands.append(dma_rows(
            f'{ht}.b.ld', group='X1', sram=0, ddr=b_h.address,
            rows=b_pack_tokens, row_bytes=2 * b_cols,
            sram_pitch=2 * b_pack_channels, ddr_pitch=b_h.pitch,
        ))
        commands.append(pack_attention_operand(
            f'{ht}.b.pk', source_group='X1', target_group=wg,
            tokens=b_pack_tokens, padded_tokens=b_pack_padded, channels=b_pack_channels,
            source=0, target=0, source_stride=2 * b_pack_channels, transpose=op.transpose_b,
        ))

        # Stream A stripes across X0/X1 -> paired_projection -> store Y_h
        stripes = [(r0, min(stripe_rows, m - r0)) for r0 in range(0, m, stripe_rows)]
        pending_store = None
        for s_idx, (r0, live) in enumerate(stripes):
            xg = f'X{s_idx % 2}' if (overlap and len(stripes) >= 2) else 'X0'
            st = f'{ht}.s{s_idx}'
            h_pad = align(live, 8)
            if live < h_pad or a_eff_cols < k_pad:
                commands.append(dma_transfer(f'{st}.a.z', group=xg, sram=0, ddr=zero_ddr, size=h_pad * a_stride))
            commands.append(dma_rows(
                f'{st}.a.ld', group=xg, sram=0, ddr=a_eff.address + r0 * a_eff.pitch,
                rows=live, row_bytes=2 * a_eff_cols, sram_pitch=a_stride, ddr_pitch=a_eff.pitch,
            ))
            commands.append(paired_projection(
                f'{st}.pe', m=h_pad, n=n_pad, k=k_pad,
                a_group=xg, b_group=wg, c_group=xg,
                a=0, b=0, c=c_off, c_stride=c_stride, bf16=out_bf16, max_k=max_k,
            ))
            store_cmd = dma_rows(
                f'{st}.st', group=xg, sram=c_off, ddr=y_h.address + r0 * y_h.pitch,
                rows=live, row_bytes=out_eb * out_cols, sram_pitch=c_stride, ddr_pitch=y_h.pitch,
                store=True,
            )
            if overlap and len(stripes) >= 2:
                if pending_store is not None:
                    commands.append(pending_store)
                pending_store = store_cmd
            else:
                commands.append(store_cmd)
        if pending_store is not None:
            commands.append(pending_store)

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    meta = dict(
        batch=batch, m=m, n=n, k=k,
        m_pad=m_pad, n_pad=n_pad, k_pad=k_pad,
        transpose_a=op.transpose_a, transpose_b=op.transpose_b,
        peak_x_bytes=peak_x,
        commands=len(commands),
        pages=len(pages),
    )
    return pages, y_val, meta


def eval_dynamic_matmul(
    a_u16: np.ndarray,
    b_u16: np.ndarray,
    *,
    batch: int,
    m: int,
    n: int,
    k: int,
    a_layout: str,
    b_layout: str,
    out_layout: str,
    transpose_a: bool,
    transpose_b: bool,
    out_dtype: str,
    out_cols: int,
) -> np.ndarray:
    """Bit-exact hardware reference for `DynamicMatMulOp` (`striped_matmul` + K%32 pad)."""
    k_pad = align(k, 32)
    n_pad = align(n, 16)
    a_rows = k if transpose_a else m
    a_cols = a_u16.shape[1] // (batch if a_layout == 'token_major' else 1)
    b_rows = n if transpose_b else k
    b_cols = b_u16.shape[1] // (batch if b_layout == 'token_major' else 1)

    outs = []
    for h in range(batch):
        ah = a_u16[h * a_rows:(h + 1) * a_rows, :] if a_layout == 'head_major' else a_u16[:, h * a_cols:(h + 1) * a_cols]
        bh = b_u16[h * b_rows:(h + 1) * b_rows, :] if b_layout == 'head_major' else b_u16[:, h * b_cols:(h + 1) * b_cols]
        if transpose_a:
            ah = np.ascontiguousarray(ah[:k, :m].T)
        else:
            ah = np.ascontiguousarray(ah[:m, :k])
        if transpose_b:
            bh_nk = np.ascontiguousarray(bh[:n, :k])
        else:
            bh_nk = np.ascontiguousarray(bh[:k, :n].T)

        if ah.shape[1] < k_pad:
            ah = np.pad(ah, ((0, 0), (0, k_pad - ah.shape[1])), mode='constant')
        if bh_nk.shape[0] < n_pad or bh_nk.shape[1] < k_pad:
            bh_nk = np.pad(bh_nk, ((0, n_pad - bh_nk.shape[0]), (0, k_pad - bh_nk.shape[1])), mode='constant')
        c_u32 = striped_matmul(ah, bh_nk)  # [m, n_pad]
        if out_dtype == 'bf16':
            c_out = _fp32_array_to_bf16_u16(c_u32.view('<f4'))[:, :out_cols]
        else:
            c_out = c_u32[:, :out_cols]
        outs.append(np.ascontiguousarray(c_out))

    if out_layout == 'token_major':
        return np.concatenate(outs, axis=1)
    return np.concatenate(outs, axis=0)


# ==============================================================================
# 3. BatchRowBroadcastOp, HeadLayoutOp, ConcatRowsOp, SliceRowsOp
# ==============================================================================

@dataclass(frozen=True)
class BatchRowBroadcastOp:
    """Batched `[B, R, C] (add|mul) [B, 1, C]` elementwise op via COMP OP13 (`b_stride=0`)."""

    inputs: tuple[str, str]
    output: Tensor
    kind: str  # 'add' or 'mul'
    batch: int
    rows_per_batch: int
    cols: int
    a_dtype: str
    b_dtype: str
    b_layout: str = 'head_major'  # 'head_major' [B, C] or 'token_major' [1, B*C]
    row_scalar: bool = False


def lower_batch_row_broadcast(
    op: BatchRowBroadcastOp,
    *,
    a_val: DDRValue,
    b_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    a_eb = ELEMENT_BYTES[op.a_dtype]
    b_eb = ELEMENT_BYTES[op.b_dtype]
    c_eb = ELEMENT_BYTES[op.output.dtype]
    b_cnt, rpb, cols = op.batch, op.rows_per_batch, op.cols
    a_rb, b_rb, c_rb = a_eb * cols, b_eb * cols, c_eb * cols
    if op.row_scalar:
        b_rb = 16  # first FP32 lane of each logical row
    y_val = storage.allocate(b_cnt * rpb, c_rb)

    b_sz = align(b_rb * (rpb if op.row_scalar else 1), 64)
    a_sz = align(rpb * a_rb, 64)
    c_sz = align(rpb * c_rb, 64)
    b_off = a_sz
    c_off = align(b_off + b_sz, 64)
    peak_x = c_off + c_sz
    if peak_x <= CAPACITY['X0']:
        chunk_r = rpb
    else:
        avail = CAPACITY['X0'] - (0 if op.row_scalar else b_sz) - 192
        row_bytes = a_rb + c_rb + (b_rb if op.row_scalar else 0)
        if avail < row_bytes:
            raise ValueError('BatchRowBroadcastOp single row exceeds X0 capacity')
        max_r = avail // row_bytes
        if op.row_scalar:
            b_sz = align(max_r * b_rb, 64)
        chunk_r = (max_r // 8) * 8 if max_r >= 8 else max_r
        a_sz = align(chunk_r * a_rb, 64)
        c_sz = align(chunk_r * c_rb, 64)
        b_off = a_sz
        c_off = align(b_off + b_sz, 64)
        peak_x = c_off + c_sz

    tag = op.output.name
    commands = []
    pending_store = None
    slabs: list[tuple[int, int, int]] = [
        (h, r0, min(chunk_r, rpb - r0))
        for h in range(b_cnt)
        for r0 in range(0, rpb, chunk_r)
    ]
    use_pingpong = overlap and len(slabs) >= 2
    for s_idx, (h, r0, cur_r) in enumerate(slabs):
        g = f'X{s_idx % 2}' if use_pingpong else 'X0'
        ht = f'{tag}.h{h}' if chunk_r == rpb else f'{tag}.h{h}.r{r0}'
        a_h = a_val.row_slice(h * rpb + r0, cur_r)
        b_h = (b_val.row_slice(h * rpb + r0, cur_r) if op.row_scalar
               else _batch_slice(b_val, h, b_cnt, 1, b_rb, op.b_layout))
        y_h = y_val.row_slice(h * rpb + r0, cur_r)
        commands.append(dma_rows(f'{ht}.a', group=g, sram=0, ddr=a_h.address,
                                 rows=cur_r, row_bytes=a_rb, sram_pitch=a_rb, ddr_pitch=a_h.pitch))
        commands.append(dma_rows(f'{ht}.b', group=g, sram=b_off, ddr=b_h.address,
                                 rows=cur_r if op.row_scalar else 1, row_bytes=b_rb,
                                 sram_pitch=b_rb, ddr_pitch=b_h.pitch))
        # The OP21 scalar lane is loaded once before LOOP0. Bind a new
        # scalar for each row, sharing the tiled DMA transfers.
        for row in range(cur_r if op.row_scalar else 1):
            commands.append(broadcast_bias(
                f'{ht}.op{row}', group=g, rows=1 if op.row_scalar else cur_r, columns=cols,
                a=row * a_rb, bias=b_off + row * b_rb, c=c_off + row * c_rb,
                a_stride=a_rb, c_stride=c_rb, row_scalar=op.row_scalar,
                bf16=(op.output.dtype == 'bf16'), multiply=(op.kind == 'mul'),
                a_bf16=(op.a_dtype == 'bf16'), b_bf16=(op.b_dtype == 'bf16'),
            ))
        st = dma_rows(f'{ht}.st', group=g, sram=c_off, ddr=y_h.address,
                      rows=cur_r, row_bytes=c_rb, sram_pitch=c_rb, ddr_pitch=y_h.pitch, store=True)
        if use_pingpong:
            if pending_store is not None:
                commands.append(pending_store)
            pending_store = st
        else:
            commands.append(st)
    if pending_store is not None:
        commands.append(pending_store)
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(peak_x_bytes=peak_x, commands=len(commands), pages=len(pages))


@dataclass(frozen=True)
class HeadLayoutOp:
    """DMA-only layout transpose between token-major `[T, H*D]` and head-major `[H*T, D]`."""

    inputs: tuple[str]
    output: Tensor
    direction: str  # 'token_to_head' or 'head_to_token'
    tokens: int
    heads: int
    head_dim: int


def lower_head_layout(
    op: HeadLayoutOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    eb = ELEMENT_BYTES[op.output.dtype]
    t, h_cnt, d = op.tokens, op.heads, op.head_dim
    hd_bytes = eb * d
    if op.direction == 'token_to_head':
        y_val = storage.allocate(h_cnt * t, hd_bytes)
    else:
        y_val = storage.allocate(t, h_cnt * hd_bytes)

    max_rows = min(t, max(1, CAPACITY['X0'] // hd_bytes))
    tag = op.output.name
    commands = []
    for h in range(h_cnt):
        g = f'X{h % 2}' if (overlap and h_cnt >= 2) else 'X0'
        for r0 in range(0, t, max_rows):
            cnt = min(max_rows, t - r0)
            st = f'{tag}.h{h}.r{r0}'
            if op.direction == 'token_to_head':
                s_addr = src_val.address + r0 * src_val.pitch + h * hd_bytes
                s_pitch = src_val.pitch
                d_addr = y_val.address + (h * t + r0) * y_val.pitch
                d_pitch = y_val.pitch
            else:
                s_addr = src_val.address + (h * t + r0) * src_val.pitch
                s_pitch = src_val.pitch
                d_addr = y_val.address + r0 * y_val.pitch + h * hd_bytes
                d_pitch = y_val.pitch
            commands.append(dma_rows(f'{st}.ld', group=g, sram=0, ddr=s_addr,
                                     rows=cnt, row_bytes=hd_bytes, sram_pitch=hd_bytes, ddr_pitch=s_pitch))
            commands.append(dma_rows(f'{st}.st', group=g, sram=0, ddr=d_addr,
                                     rows=cnt, row_bytes=hd_bytes, sram_pitch=hd_bytes, ddr_pitch=d_pitch, store=True))
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(peak_x_bytes=max_rows * hd_bytes, commands=len(commands), pages=len(pages))


@dataclass(frozen=True)
class ConcatRowsOp:
    """Concatenate 2+ 2D tensors with matching row width along axis 0 via DMA."""

    inputs: tuple[str, ...]
    output: Tensor


def lower_concat_rows(
    op: ConcatRowsOp,
    *,
    src_vals: tuple[DDRValue, ...],
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    rb = src_vals[0].row_bytes
    total_rows = sum(v.rows for v in src_vals)
    y_val = storage.allocate(total_rows, rb)
    max_rows = max(1, CAPACITY['X0'] // rb)
    tag = op.output.name
    commands = []
    dst_row = 0
    for idx, sv in enumerate(src_vals):
        g = f'X{idx % 2}' if (overlap and len(src_vals) >= 2) else 'X0'
        for r0 in range(0, sv.rows, max_rows):
            cnt = min(max_rows, sv.rows - r0)
            st = f'{tag}.i{idx}.r{r0}'
            commands.append(dma_rows(f'{st}.ld', group=g, sram=0, ddr=sv.address + r0 * sv.pitch,
                                     rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=sv.pitch))
            commands.append(dma_rows(f'{st}.st', group=g, sram=0, ddr=y_val.address + (dst_row + r0) * y_val.pitch,
                                     rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=y_val.pitch, store=True))
        dst_row += sv.rows
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(peak_x_bytes=min(total_rows, max_rows) * rb, commands=len(commands), pages=len(pages))


@dataclass(frozen=True)
class SliceRowsOp:
    """Extract contiguous row slice `[start:stop, :]` via DMA."""

    inputs: tuple[str]
    output: Tensor
    start: int
    stop: int


def lower_slice_rows(
    op: SliceRowsOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    allow_internal_view: bool = False,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    cnt_total = op.stop - op.start
    rb = src_val.row_bytes
    if allow_internal_view:
        # SSA operands in GraphStorage are write-once; returning a zero-copy row_slice DDR view
        # eliminates redundant DMA copy records while preserving exact span dependencies.
        if (op.output.shape != (cnt_total, rb // ELEMENT_BYTES[op.output.dtype])
                or src_val.arena is not storage):
            raise ValueError('Slice descriptor differs from its backing allocation')
        view = src_val.row_slice(op.start, cnt_total)
        return [], view, dict(zero_copy=True, peak_x_bytes=0, commands=0, pages=0)
    y_val = storage.allocate(cnt_total, rb)
    max_rows = max(1, CAPACITY['X0'] // rb)
    tag = op.output.name
    commands = []
    for r0 in range(0, cnt_total, max_rows):
        cnt = min(max_rows, cnt_total - r0)
        st = f'{tag}.r{r0}'
        commands.append(dma_rows(f'{st}.ld', group='X0', sram=0, ddr=src_val.address + (op.start + r0) * src_val.pitch,
                                 rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=src_val.pitch))
        commands.append(dma_rows(f'{st}.st', group='X0', sram=0, ddr=y_val.address + r0 * y_val.pitch,
                                 rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=y_val.pitch, store=True))
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(peak_x_bytes=min(cnt_total, max_rows) * rb, commands=len(commands), pages=len(pages))


@dataclass(frozen=True)
class ContiguousReshapeOp:
    """Reinterpret contiguous 2D DDR tensor `[R0, C0]` as `[R1, OpenNPU]` (`R0*C0 == R1*OpenNPU`, 0 cycles if contiguous)."""

    inputs: tuple[str]
    output: Tensor


def lower_contiguous_reshape(
    op: ContiguousReshapeOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    eb = ELEMENT_BYTES[op.output.dtype]
    new_rows, new_cols = op.output.shape
    new_rb = eb * new_cols
    if src_val.rows * src_val.row_bytes != new_rows * new_rb or new_rb % 16 != 0:
        raise ValueError(f'ContiguousReshapeOp byte mismatch or unaligned width {op.output.shape}')
    if src_val.pitch == src_val.row_bytes:
        # Zero-cycle, zero-copy DDR view reinterpretation!
        y_val = DDRValue(storage, src_val.address, new_rows, new_rb, new_rb)
        return [], y_val, dict(zero_copy=True, peak_x_bytes=0, commands=0, pages=0)
    # Compact pitched source into contiguous destination via DMA
    y_val = storage.allocate(new_rows, new_rb)
    rb = src_val.row_bytes
    max_rows = max(1, CAPACITY['X0'] // rb)
    tag = op.output.name
    commands = []
    for r0 in range(0, src_val.rows, max_rows):
        cnt = min(max_rows, src_val.rows - r0)
        commands.append(dma_rows(f'{tag}.r{r0}.ld', group='X0', sram=0, ddr=src_val.address + r0 * src_val.pitch,
                                 rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=src_val.pitch))
        commands.append(dma_transfer(f'{tag}.r{r0}.st', group='X0', sram=0, ddr=y_val.address + r0 * rb,
                                     size=cnt * rb, store=True))
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(zero_copy=False, peak_x_bytes=min(src_val.rows, max_rows) * rb, commands=len(commands), pages=len(pages))


@dataclass(frozen=True)
class RowPermuteOp:
    """Bit-preserving static row permutation `[M_in, C] -> [M_out, C]` via ping-pong DMA runs."""

    inputs: tuple[str]
    output: Tensor
    perm: tuple[int, ...]


def lower_row_permute(
    op: RowPermuteOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower arbitrary leading-dim roll/window-partition/window-reverse permutations via run-coalesced DMA."""
    m_out = len(op.perm)
    rb = src_val.row_bytes
    if m_out != op.output.shape[0] or rb != op.output.shape[1] * ELEMENT_BYTES[op.output.dtype]:
        raise ValueError(f'RowPermuteOp shape mismatch: perm={m_out}, output={op.output.shape}')
    if rb > min(CAPACITY['X0'], CAPACITY['X1']):
        raise ValueError('RowPermuteOp row width exceeds X bank capacity')
    y_val = storage.allocate(m_out, rb)
    max_rows = max(1, min(CAPACITY['X0'], CAPACITY['X1']) // rb)

    # Coalesce consecutive output rows with constant positive source stride (typically stride=+1)
    runs: list[tuple[int, int, int, int]] = []  # (dst_start, src_start, count, src_step)
    i = 0
    while i < m_out:
        s0 = op.perm[i]
        if i + 1 < m_out:
            step = op.perm[i + 1] - s0
            if step > 0 and step * src_val.pitch < (1 << 20):
                cnt = 2
                while i + cnt < m_out and op.perm[i + cnt] == s0 + cnt * step and cnt < max_rows:
                    cnt += 1
                runs.append((i, s0, cnt, step))
                i += cnt
                continue
        runs.append((i, s0, 1, 1))
        i += 1

    tag = op.output.name
    commands: list[TileCommand] = []
    cap_x = min(CAPACITY['X0'], CAPACITY['X1'])
    if src_val.rows * rb <= cap_x:
        # In-SRAM full-tensor gather: ONE contiguous load of the entire source into X0,
        # followed by direct strided stores from SRAM offsets (halves DMA command count & latency!).
        peak_x = src_val.rows * rb
        commands.append(dma_rows(
            f'{tag}.ld_all', group='X0', sram=0, ddr=src_val.address,
            rows=src_val.rows, row_bytes=rb, sram_pitch=rb, ddr_pitch=src_val.pitch,
        ))
        for ridx, (dst_r0, src_r0, cnt, step) in enumerate(runs):
            commands.append(dma_rows(
                f'{tag}.st{ridx}', group='X0', sram=src_r0 * rb,
                ddr=y_val.address + dst_r0 * y_val.pitch,
                rows=cnt, row_bytes=rb,
                sram_pitch=step * rb if cnt > 1 else rb,
                ddr_pitch=y_val.pitch, store=True,
            ))
    elif (
        rb > 0
        and (CAPACITY['X0'] // rb) > 0
        and (CAPACITY['X1'] // rb) > 0
        and src_val.rows <= (CAPACITY['X0'] // rb) + (CAPACITY['X1'] // rb)
    ):
        # Dual-Bank X0 + X1 In-SRAM Gather (exact independent per-bank whole-row bounds!):
        # load rows [0..r_split) into X0 and [r_split..rows) into X1, then emit strided stores!
        max_x0_rows = CAPACITY['X0'] // rb
        max_x1_rows = CAPACITY['X1'] // rb
        r_split = min(src_val.rows - 1, max_x0_rows)
        rows_x1 = src_val.rows - r_split
        if r_split <= 0 or rows_x1 <= 0 or r_split * rb > CAPACITY['X0'] or rows_x1 * rb > CAPACITY['X1']:
            raise ValueError(
                f'RowPermute dual-bank split overflow: x0={r_split * rb}/{CAPACITY["X0"]}, '
                f'x1={rows_x1 * rb}/{CAPACITY["X1"]}'
            )
        peak_x = max(r_split * rb, rows_x1 * rb)
        commands.append(dma_rows(
            f'{tag}.ld_x0', group='X0', sram=0, ddr=src_val.address,
            rows=r_split, row_bytes=rb, sram_pitch=rb, ddr_pitch=src_val.pitch,
        ))
        commands.append(dma_rows(
            f'{tag}.ld_x1', group='X1', sram=0, ddr=src_val.address + r_split * src_val.pitch,
            rows=rows_x1, row_bytes=rb, sram_pitch=rb, ddr_pitch=src_val.pitch,
        ))
        st_idx = 0
        for dst_r0, src_r0, cnt, step in runs:
            src_last = src_r0 + (cnt - 1) * step
            if src_last < r_split:
                commands.append(dma_rows(
                    f'{tag}.st{st_idx}', group='X0', sram=src_r0 * rb,
                    ddr=y_val.address + dst_r0 * y_val.pitch,
                    rows=cnt, row_bytes=rb,
                    sram_pitch=step * rb if cnt > 1 else rb,
                    ddr_pitch=y_val.pitch, store=True,
                ))
                st_idx += 1
            elif src_r0 >= r_split:
                commands.append(dma_rows(
                    f'{tag}.st{st_idx}', group='X1', sram=(src_r0 - r_split) * rb,
                    ddr=y_val.address + dst_r0 * y_val.pitch,
                    rows=cnt, row_bytes=rb,
                    sram_pitch=step * rb if cnt > 1 else rb,
                    ddr_pitch=y_val.pitch, store=True,
                ))
                st_idx += 1
            else:
                # Split run cleanly at the X0/X1 boundary (`r_split`)
                cnt0 = (r_split - 1 - src_r0) // step + 1
                cnt1 = cnt - cnt0
                commands.append(dma_rows(
                    f'{tag}.st{st_idx}', group='X0', sram=src_r0 * rb,
                    ddr=y_val.address + dst_r0 * y_val.pitch,
                    rows=cnt0, row_bytes=rb,
                    sram_pitch=step * rb if cnt0 > 1 else rb,
                    ddr_pitch=y_val.pitch, store=True,
                ))
                st_idx += 1
                if cnt1 > 0:
                    src_r1 = src_r0 + cnt0 * step
                    commands.append(dma_rows(
                        f'{tag}.st{st_idx}', group='X1', sram=(src_r1 - r_split) * rb,
                        ddr=y_val.address + (dst_r0 + cnt0) * y_val.pitch,
                        rows=cnt1, row_bytes=rb,
                        sram_pitch=step * rb if cnt1 > 1 else rb,
                        ddr_pitch=y_val.pitch, store=True,
                    ))
                    st_idx += 1
    else:
        max_run_rows = (min(CAPACITY['X0'], CAPACITY['X1']) // rb) if rb > 0 else 0
        if max_run_rows < 1:
            raise ValueError(f'RowPermute single row ({rb}B) exceeds X bank capacity')
        peak_x = 0
        sub_idx = 0
        for dst_r0, src_r0, cnt, step in runs:
            off = 0
            while off < cnt:
                chunk = min(max_run_rows, cnt - off)
                grp = f'X{sub_idx % 2 if overlap else 0}'
                peak_x = max(peak_x, chunk * rb)
                commands.append(dma_rows(
                    f'{tag}.r{sub_idx}.ld', group=grp, sram=0,
                    ddr=src_val.address + (src_r0 + off * step) * src_val.pitch,
                    rows=chunk, row_bytes=rb, sram_pitch=rb,
                    ddr_pitch=step * src_val.pitch if chunk > 1 else src_val.pitch,
                ))
                commands.append(dma_rows(
                    f'{tag}.r{sub_idx}.st', group=grp, sram=0,
                    ddr=y_val.address + (dst_r0 + off) * y_val.pitch,
                    rows=chunk, row_bytes=rb, sram_pitch=rb,
                    ddr_pitch=y_val.pitch, store=True,
                ))
                off += chunk
                sub_idx += 1
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(
        runs=len(runs), peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


def eval_row_permute(src_arr: np.ndarray, perm: tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(src_arr[np.asarray(perm, dtype=np.int64), :])


# Exact IEEE-754 `-inf` (`0xFF800000`) sentinel used ONLY on legacy pre-v9 (OpenNPU / rev4..v8)
# `OP13 + OP18` Top-K paths (which have no VPU `nan_inf_sticky` check and strictly order
# `-inf < -FLT_MAX` across the entire closed finite FP32 domain `[-FLT_MAX, +FLT_MAX]`).
# On `matrix`/`stream`, ALL Top-K and MoE lowerers use hardware `VCHAIN_S1_VLD1_U8M` masking
# (`0 -> -inf` strictly inside VSTREAM, zero `-inf` stored to SRAM, `nan_inf_sticky = 0`).
_TOPK_MASK_NEG_INF_BITS = 0xFF800000
_FP32_ONE_BITS = 0x3F800000


@dataclass(frozen=True)
class TopKGatherCombineOp:
    """Hardware-routed Sparse Top-K gather & weighted combine via OP12/OP17/OP13 or batched VSTREAM OP21.

    Inputs: `(scores, cand_0, ..., cand_{E-1})` where `scores` is `[T, E_phys]` FP32 and
    each `cand_e` is `[T, D_phys]` FP32 or BF16. For each token `t`, dynamically selects
    the Top-K indices & weights on-device using `OP12` / batched `ARGMAX` + one-hot masking,
    gathers the selected candidate rows via `OP17` (`dma_indexed_row`), scales each by its
    winning FP32 score, and accumulates in FP32.
    """

    inputs: tuple[str, ...]
    output: Tensor
    num_candidates: int
    top_k: int
    logical_cols: int
    hw_profile: str = 'opennpu_v1'


def _build_v10_batched_argmax_imem() -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit 8-word multi-row `VSTREAM II=1` ArgMax microprogram writing `{u32 idx, f32 val, 0, 0}` per row."""
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_BYPASS,
        VCHAIN_RED_MAX_ARG,
        VCHAIN_S0_VLD0,
        VPUHardwareAssembler,
        validate_vpu_hw_program,
    )
    a = VPUHardwareAssembler()
    a.vchain_cfg(stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0, tap_red=VCHAIN_RED_MAX_ARG)
    a.loop_begin(0, 1)
    a.vred_clr(False, True)
    a.vchain_run(agu_dst=3, src0=0)
    a.vred_get_max(4, argmax_sd=5)
    a.vmov_pair_s(1, 5, 4)
    a.vst(3, 1, bf16=False, raw16=False)
    a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _build_v10_batched_argmax_masked_imem() -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit 8-word multi-row `VSTREAM II=1` U8-masked ArgMax microprogram (`P1-04` closed-domain Top-K).

    AGU0 = unmodified finite `scores` (`[cnt, E]` FP32), AGU1 = `s_u8m` (`[cnt, u8m_rb]` uint8 active mask,
    `1 = active`, `0 = excluded`), AGU3 = `s_top` (`{u32 idx, f32 val, 0, 0}` per row).
    `VCHAIN_S1_VLD1_U8M` maps `u8m == 0 -> -inf` strictly inside the VSTREAM pipeline before `VRED_MAX_ARG`,
    so `-FLT_MAX` (`0xFF7FFFFF`) strictly beats excluded `-inf` slots across all of `[-FLT_MAX, +FLT_MAX]`
    without ever storing `-inf` to SRAM (`nan_inf_sticky = 0`).
    """
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_ADD,
        VCHAIN_RED_MAX_ARG,
        VCHAIN_S0_VLD0,
        VCHAIN_S1_VLD1_U8M,
        VPUHardwareAssembler,
        validate_vpu_hw_program,
    )
    a = VPUHardwareAssembler()
    a.vchain_cfg(
        stage_a=VCHAIN_A_ADD,
        s0_src=VCHAIN_S0_VLD0,
        s1_src=VCHAIN_S1_VLD1_U8M,
        tap_red=VCHAIN_RED_MAX_ARG,
    )
    a.loop_begin(0, 1)
    a.vred_clr(False, True)
    a.vchain_run(agu_dst=3, src0=0, src1=1)
    a.vred_get_max(4, argmax_sd=5)
    a.vmov_pair_s(1, 5, 4)
    a.vst(3, 1, bf16=False, raw16=False)
    a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _build_v10_f32_to_u8m_imem() -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit 6-word `VSTREAM II=1` FP32 (`0.0`/`1.0`) -> packed uint8 (`0`/`1`) active mask converter."""
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_BYPASS,
        VCHAIN_B_VF2I,
        VCHAIN_C_BYPASS,
        VCHAIN_S0_VLD0,
        VCHAIN_VST_I8_PACKED,
        VPU_HW_VF2I_I8_PACKED,
        VPUHardwareAssembler,
        validate_vpu_hw_program,
    )
    a = VPUHardwareAssembler()
    a.vchain_cfg(
        stage_a=VCHAIN_A_BYPASS,
        stage_b=VCHAIN_B_VF2I,
        stage_c=VCHAIN_C_BYPASS,
        s0_src=VCHAIN_S0_VLD0,
        cvt_subop=VPU_HW_VF2I_I8_PACKED,
        sink_vst=VCHAIN_VST_I8_PACKED,
    )
    a.loop_begin(0, 1)
    a.vchain_run(agu_dst=3, src0=0)
    a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _build_v10_batched_row_scale_imem(
    batch_rows: int,
    d_vecs: int,
    *,
    vld_step: int,
    cand_bf16: bool,
    accumulate: bool,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit unrolled `VSTREAM II=1` batched per-token scalar scale (+ fused FP32 accumulate) microprogram.

    AGU0 = gathered `[B, D]` rows (contiguous), AGU1 = `s_top` (`in1_broadcast_row=True`, `B` rows of
    `32*vld_step` bytes with `val_t` at lane 1), [AGU2 = `cur_acc` `[B, D]` FP32], AGU3 = `nxt_acc` `[B, D]` FP32.
    Arithmetic contract (`NEW-P2-01`): `VCHAIN_A_FMA` shares Execution Unit 0 (`device_vpu_8lane_top.sv:558-578`,
    4c FP32 `mul_pipe4` -> rounded FP32 `mul_od` -> 6c FP32 `add_fast6`), implementing exact two-rounding
    `RN32(RN32(cand * score) + acc)` — NOT single-rounding IEEE-754 FMA — matching `eval_topk_gather_combine`
    bit-for-bit (0 ULP), including on `a = 1 + 2^-23, b = 1 - 2^-23, c = -1 -> 0.0`.
    """
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_FMA,
        VCHAIN_A_MUL,
        VCHAIN_B_BYPASS,
        VCHAIN_C_BYPASS,
        VCHAIN_S0_VLD0,
        VCHAIN_S0_VLD0_BF16,
        VCHAIN_S1_SRF,
        VCHAIN_S2_NONE,
        VCHAIN_S2_VLD2,
        VCHAIN_VST_FP32_CFG,
        VPUHardwareAssembler,
        validate_vpu_hw_program,
    )
    a = VPUHardwareAssembler()
    s0_in = VCHAIN_S0_VLD0_BF16 if cand_bf16 else VCHAIN_S0_VLD0
    a.vchain_cfg(
        stage_a=(VCHAIN_A_FMA if accumulate else VCHAIN_A_MUL),
        stage_b=VCHAIN_B_BYPASS,
        stage_c=VCHAIN_C_BYPASS,
        s0_src=s0_in,
        s1_src=VCHAIN_S1_SRF,
        s2_src=(VCHAIN_S2_VLD2 if accumulate else VCHAIN_S2_NONE),
        sink_vst=VCHAIN_VST_FP32_CFG,
    )
    for _ in range(batch_rows):
        a.vld(15, 1, bf16=False)
        for _skip in range(vld_step - 1):
            a.vld(14, 1, bf16=False)
        a.vext_s(2, 15, lane=1)
        a.vchain_run(
            agu_dst=3, src0=0, src1=2, src2=(2 if accumulate else 0),
            vec_count=d_vecs, use_imm_cnt=True, no_reset_agu=True,
        )
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _place_v10_u8m_topk_imems(
    storage: GraphStorage,
    *,
    need_masked: bool,
) -> tuple[tuple[int, int, int], tuple[int, int, int] | None, tuple[int, int, int] | None]:
    """Place reusable `VSTREAM II=1` closed-domain U8-masked Top-K IMEM microprograms in DDR."""
    import hashlib
    am_words, _ = _build_v10_batched_argmax_imem()
    am_raw = b''.join(struct.pack('<Q', int(w)) for w in am_words)
    am_ddr = int(storage.place(am_raw + bytes((-len(am_raw)) % 16)))
    am_khash = int.from_bytes(hashlib.sha256(b'v10_topk_am:' + am_raw).digest()[:4], 'little') or 1
    am_info = (am_ddr, len(am_words), am_khash)
    if not need_masked:
        return am_info, None, None
    am_m_words, _ = _build_v10_batched_argmax_masked_imem()
    am_m_raw = b''.join(struct.pack('<Q', int(w)) for w in am_m_words)
    am_m_ddr = int(storage.place(am_m_raw + bytes((-len(am_m_raw)) % 16)))
    am_m_khash = int.from_bytes(hashlib.sha256(b'v10_topk_am_u8m:' + am_m_raw).digest()[:4], 'little') or 1
    f2u_words, _ = _build_v10_f32_to_u8m_imem()
    f2u_raw = b''.join(struct.pack('<Q', int(w)) for w in f2u_words)
    f2u_ddr = int(storage.place(f2u_raw + bytes((-len(f2u_raw)) % 16)))
    f2u_khash = int.from_bytes(hashlib.sha256(b'v10_topk_f2u8m:' + f2u_raw).digest()[:4], 'little') or 1
    return am_info, (am_m_ddr, len(am_m_words), am_m_khash), (f2u_ddr, len(f2u_words), f2u_khash)


def _emit_v10_u8m_single_top1(
    commands: list[TileCommand],
    *,
    kt: str,
    grp: str,
    e_cnt: int,
    score_rb: int,
    u8m_rb: int,
    s_scores: int,
    s_u8m: int,
    s_top: int,
    top_write_bytes: int,
    k: int,
    am_info: tuple[int, int, int],
    am_m_info: tuple[int, int, int] | None,
) -> None:
    """Emit a single-token (`rows=1`) closed-domain U8-masked VSTREAM ArgMax (`[-FLT_MAX, +FLT_MAX]`)."""
    from opennpu.isa.contract import (
        OP21_AUX_DTYPE_META_VALID,
        OP21_AUX_IN1_TRUE_U8_MASK,
        make_op20_command,
        make_op21_command,
    )
    if k == 0:
        am_ddr, am_nw, am_kh = am_info
        ld_nm = f'{kt}.am_ld'
        commands.append(make_op20_command(
            ld_nm, ddr_src_byte=am_ddr, imem_dst_word=0,
            num_words=am_nw, kernel_hash32=am_kh, hp4_burst=True, invalidate_tag=False,
        ))
        commands.append(make_op21_command(
            f'{kt}.top1', x_group=grp, start_pc=0, imem_words=am_nw, kernel_hash32=am_kh,
            rows=1, cols=e_cnt,
            reads=(Span(grp, s_scores, s_scores + score_rb),),
            writes=(Span(grp, s_top, s_top + top_write_bytes),),
            in_row_stride_bytes=score_rb, out_row_stride_bytes=top_write_bytes,
            bf16_in=False, bf16_out=False, use_inst_dtype=True,
            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
            after=(ld_nm,),
        ))
    else:
        assert am_m_info is not None
        amm_ddr, amm_nw, amm_kh = am_m_info
        ld_nm = f'{kt}.am_m_ld'
        commands.append(make_op20_command(
            ld_nm, ddr_src_byte=amm_ddr, imem_dst_word=0,
            num_words=amm_nw, kernel_hash32=amm_kh, hp4_burst=True, invalidate_tag=False,
        ))
        commands.append(make_op21_command(
            f'{kt}.top1', x_group=grp, start_pc=0, imem_words=amm_nw, kernel_hash32=amm_kh,
            rows=1, cols=e_cnt,
            reads=(
                Span(grp, s_scores, s_scores + score_rb),
                Span(grp, s_u8m, s_u8m + u8m_rb),
            ),
            writes=(Span(grp, s_top, s_top + top_write_bytes),),
            in_row_stride_bytes=score_rb, out_row_stride_bytes=top_write_bytes,
            scalar1_f32_bits=u8m_rb,
            bf16_in=False, bf16_out=False, in1_u8_mask=True, use_inst_dtype=True,
            kernel_kind='CUSTOM',
            aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID | OP21_AUX_IN1_TRUE_U8_MASK,
            after=(ld_nm,),
        ))


def _emit_v10_u8m_single_mask_update(
    commands: list[TileCommand],
    *,
    kt: str,
    grp: str,
    e_cnt: int,
    score_rb: int,
    u8m_rb: int,
    s_top: int,
    s_keep: int,
    cur_act: int,
    nxt_act: int,
    s_u8m: int,
    keep_mask_ddr: int,
    f2u_info: tuple[int, int, int],
) -> None:
    """Update per-token FP32 active mask (`cur_act * keep -> nxt_act`) and pack to uint8 `s_u8m`."""
    from opennpu.isa.contract import (
        OP21_AUX_DTYPE_META_VALID,
        make_op20_command,
        make_op21_command,
    )
    commands.append(dma_indexed_row(
        f'{kt}.keep_ld', index_group=grp, index=s_top,
        group=grp, sram=s_keep, table=keep_mask_ddr,
        rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
    ))
    commands.append(broadcast_bias(
        f'{kt}.act_mul', group=grp, rows=1, columns=e_cnt,
        a=cur_act, bias=s_keep, c=nxt_act,
        a_stride=score_rb, b_stride=score_rb, c_stride=score_rb,
        bf16=False, multiply=True,
    ))
    f2u_ddr, f2u_nw, f2u_kh = f2u_info
    ld_nm = f'{kt}.f2u_ld'
    commands.append(make_op20_command(
        ld_nm, ddr_src_byte=f2u_ddr, imem_dst_word=0,
        num_words=f2u_nw, kernel_hash32=f2u_kh, hp4_burst=True, invalidate_tag=False,
    ))
    commands.append(make_op21_command(
        f'{kt}.u8m_pk', x_group=grp, start_pc=0, imem_words=f2u_nw, kernel_hash32=f2u_kh,
        rows=1, cols=e_cnt,
        reads=(Span(grp, nxt_act, nxt_act + score_rb),),
        writes=(Span(grp, s_u8m, s_u8m + u8m_rb),),
        in_row_stride_bytes=score_rb, out_row_stride_bytes=u8m_rb,
        bf16_in=False, bf16_out=False, i8_out=True, use_inst_dtype=False,
        kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
        after=(ld_nm,),
    ))


def _scalar_lane_broadcast_mul(
    name: str, *, group: str, columns: int, a: int, scalar_word: int, c: int,
    a_stride: int, c_stride: int, a_bf16: bool, scalar_lane: int = 1,
) -> TileCommand:
    """Emit frozen-OpenNPU OP13 (`flags[5]=1`, `flags[7:6]=scalar_lane`) FP32 scalar-broadcast multiply."""
    if not (0 < columns <= 512 and 0 <= scalar_lane <= 3):
        raise ValueError(f'OP13 scalar_b requires 1<=columns<=512 and lane in 0..3, got cols={columns}')
    flags = (
        int(group == 'X1')
        | (0 << 1)               # FP32 output
        | (1 << 2)               # multiply
        | (int(a_bf16) << 3)     # a_bf16
        | (0 << 4)               # b must be FP32 for scalar_b
        | (1 << 5)               # cmd_scalar_b
        | (scalar_lane << 6)     # cmd_scalar_lane (lane 1 = OP12 best_bits)
    )
    reads = (Span(group, a, a + a_stride), Span(group, scalar_word, scalar_word + 16))
    writes = (Span(group, c, c + c_stride),)
    payload = (13, flags, 1, columns, a, scalar_word, c, a_stride, c_stride, 16)
    return TileCommand(name, Engine.COMP, payload, reads, writes)


def lower_topk_gather_combine(
    op: TopKGatherCombineOp,
    *,
    scores_val: DDRValue,
    cand_vals: tuple[DDRValue, ...],
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower Sparse Top-K routing + indexed gather + weighted combine (batched VSTREAM on matrix/v10, OpenNPU fallback)."""
    import hashlib
    t_rows = scores_val.rows
    e_cnt = op.num_candidates
    k_cnt = op.top_k
    d_phys = op.output.shape[1]
    hw_profile = getattr(op, 'hw_profile', 'opennpu_v1')
    has_matrix_engine = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    if len(cand_vals) != e_cnt or not 1 <= k_cnt <= e_cnt:
        raise ValueError(f'Invalid TopKGatherCombineOp geometry E={e_cnt}, K={k_cnt}')
    if (not has_matrix_engine) and d_phys > 512:
        raise ValueError(f'TopKGatherCombineOp requires physical width <= 512 (OP13 scalar_b limit), got {d_phys}')
    if has_matrix_engine and d_phys > 4096:
        raise ValueError(f'TopKGatherCombineOp physical width {d_phys} exceeds 4096')

    cand_rb = cand_vals[0].row_bytes
    cand_bf16 = cand_rb == 2 * d_phys
    if not cand_bf16 and cand_rb != 4 * d_phys:
        raise ValueError(f'Unexpected candidate row_bytes={cand_rb} for width={d_phys}')
    for cv in cand_vals:
        if cv.rows != t_rows or cv.row_bytes != cand_rb:
            raise ValueError('All TopK candidates must share identical (T, row_bytes)')

    out_rb = 4 * d_phys
    score_rb = align(4 * e_cnt, 16)
    if scores_val.row_bytes < score_rb:
        raise ValueError(f'Scores row_bytes {scores_val.row_bytes} < aligned {score_rb}')

    # 1. Pack E separate [T, D] candidate tensors into a contiguous [T, E, D] DDR table
    #    so token t's E candidate rows start at `table.address + t * E * cand_rb` with stride `cand_rb`.
    table = storage.allocate(t_rows * e_cnt, cand_rb)
    dst = storage.allocate(t_rows, out_rb)
    tag = op.output.name
    commands: list[TileCommand] = []
    max_pack_rows = max(1, min(CAPACITY['X0'], CAPACITY['X1']) // cand_rb)
    if t_rows > max_pack_rows:
        raise ValueError('TopKGatherCombineOp token count exceeds SRAM pack capacity')
    for e_idx, cv in enumerate(cand_vals):
        grp = f'X{e_idx % 2 if overlap else 0}'
        commands.append(dma_rows(
            f'{tag}.pk{e_idx}.ld', group=grp, sram=0, ddr=cv.address,
            rows=t_rows, row_bytes=cand_rb, sram_pitch=cand_rb, ddr_pitch=cv.pitch,
        ))
        commands.append(dma_rows(
            f'{tag}.pk{e_idx}.st', group=grp, sram=0,
            ddr=table.address + e_idx * cand_rb,
            rows=t_rows, row_bytes=cand_rb, sram_pitch=cand_rb,
            ddr_pitch=e_cnt * cand_rb if t_rows > 1 else cand_rb, store=True,
        ))

    # 2. Constant E x E overwrite mask tables in DDR:
    #    - On `matrix`/`stream`: `keep[e,e]=0, else 1` drives immutable-score `VCHAIN_S1_VLD1_U8M`
    #      (`0 -> -inf` strictly inside VSTREAM, `nan_inf_sticky = 0`).
    #    - On earlier profiles (`baseline`/`rev4..v8`): `fill[e,e] = -inf (0xFF800000)` guarantees exact
    #      distinct Top-K across `[-FLT_MAX, +FLT_MAX]` (`-inf < -FLT_MAX`; previously masked `-inf`
    #      slots multiply by `keep = 1.0`, never `0.0`, avoiding `0 * -inf = NaN`).
    keep_mask_ddr = None
    fill_mask_ddr = None
    if k_cnt > 1:
        keep_arr = np.full((e_cnt, score_rb // 4), _FP32_ONE_BITS, dtype='<u4')
        for e_idx in range(e_cnt):
            keep_arr[e_idx, e_idx] = 0
        keep_mask_ddr = storage.place(keep_arr.tobytes())
        if not has_matrix_engine:
            fill_arr = np.zeros((e_cnt, score_rb // 4), dtype='<u4')
            for e_idx in range(e_cnt):
                fill_arr[e_idx, e_idx] = _TOPK_MASK_NEG_INF_BITS
            fill_mask_ddr = storage.place(fill_arr.tobytes())

    # 3. Batched multi-row (and B=1 wide-E/narrow-D) VSTREAM U8M path for matrix/stream:
    #    Handles ALL T>=1, E>=1, D_phys%8==0 (including `4*D_phys < align(score_rb, 32)` via `batch_b=1, vld_step=1`!)
    #    with 100% closed-domain `VCHAIN_S1_VLD1_U8M` masking over `[-FLT_MAX, +FLT_MAX]`.
    top_stride = align(score_rb, 32)
    u8m_rb = align(e_cnt, 16)
    vld_step = top_stride // 32
    max_b_by_agu1 = (4 * d_phys) // top_stride if top_stride > 0 else 0
    if max_b_by_agu1 == 0 and d_phys >= 8:
        # When `4*D_phys < top_stride` (e.g. E=32, D_phys=16), `rows=1` only reads 1 vector (32B) from `s_top`
        # (`vpu_out_st_ok` is unconditionally True for `rows==1`) -> `batch_b=1, vld_step=1`!
        max_b_by_agu1 = 1
        vld_step = 1
    cap_x = min(CAPACITY['X0'], CAPACITY['X1'])
    # For `batch_b == 1`, `_build_v10_batched_row_scale_imem` uses `eff_vld_step = 1` (5 words <= 64,
    # independent of `top_stride // 32`), so admit single-token VSTREAM independently (`max(1, ...)`),
    # while still verifying actual assembled `len(probe_sw) <= 64` before committing (design R4-P1-02).
    max_b_imem = max(1, min(16, (56 - 2) // (2 + vld_step))) if vld_step >= 1 else 0
    top_buf_sz = align(max(4 * d_phys, top_stride, 32), 64)
    per_tok_b = (4 * score_rb + u8m_rb if k_cnt > 1 else score_rb) + cand_rb + 2 * out_rb
    avail_topk_b = cap_x - top_buf_sz - 384
    max_b_sram = (avail_topk_b // per_tok_b) if (avail_topk_b > 0 and per_tok_b > 0) else 0
    use_v10_batched = (
        has_matrix_engine
        and (t_rows >= 1)
        and (d_phys % 8 == 0)
        and (max_b_by_agu1 >= 1)
        and (max_b_imem >= 1)
        and (max_b_sram >= 1)
        and (out_rb <= 0xFFFF)
        and (cand_rb <= 0xFFFF)
        and (top_stride <= 0xFFFF)
        and (u8m_rb <= 0xFFFF)
    )
    if use_v10_batched:
        from opennpu.isa.contract import (
            OP21_AUX_DTYPE_META_VALID,
            OP21_AUX_IN1_TRUE_U8_MASK,
            make_op20_command,
            make_op21_command,
        )
        batch_b = min(t_rows, max_b_by_agu1, max_b_imem, max_b_sram)
        if overlap and t_rows >= 2 and batch_b == t_rows:
            batch_b = max(1, (t_rows + 1) // 2)
        eff_vld_step = 1 if batch_b == 1 else (top_stride // 32)
        # Verify actual assembled scale microprogram fits strict IMEM64 capacity before committing!
        probe_sw, _ = _build_v10_batched_row_scale_imem(
            batch_b, d_phys // 8, vld_step=eff_vld_step, cand_bf16=cand_bf16, accumulate=(k_cnt > 1),
        )
        while batch_b > 1 and len(probe_sw) > 64:
            batch_b -= 1
            eff_vld_step = 1 if batch_b == 1 else (top_stride // 32)
            probe_sw, _ = _build_v10_batched_row_scale_imem(
                batch_b, d_phys // 8, vld_step=eff_vld_step, cand_bf16=cand_bf16, accumulate=(k_cnt > 1),
            )
        imem_fits = len(probe_sw) <= 64

        s_scores = 0
        if k_cnt > 1:
            s_act_0 = align(s_scores + batch_b * score_rb, 64)
            s_act_1 = align(s_act_0 + batch_b * score_rb, 64)
            s_keep = align(s_act_1 + batch_b * score_rb, 64)
            s_u8m = align(s_keep + batch_b * score_rb, 64)
            s_top = align(s_u8m + batch_b * u8m_rb, 64)
        else:
            s_act_0 = s_act_1 = s_keep = s_u8m = 0
            s_top = align(s_scores + batch_b * score_rb, 64)
        s_row = align(s_top + top_buf_sz, 64)
        s_acc_0 = align(s_row + batch_b * cand_rb, 64)
        s_acc_1 = align(s_acc_0 + batch_b * out_rb, 64)
        peak_x = max(t_rows * cand_rb, s_acc_1 + batch_b * out_rb)
        if imem_fits and peak_x <= cap_x:
            zero_top_ddr = storage.place(bytes(top_buf_sz))
            ones_act_ddr = (
                storage.place(np.full((batch_b, score_rb // 4), _FP32_ONE_BITS, dtype='<u4').tobytes())
                if k_cnt > 1 else None
            )
            am_info, am_m_info, f2u_info = _place_v10_u8m_topk_imems(storage, need_masked=(k_cnt > 1))
            am_ddr, am_nw, am_khash = am_info

            scale_imem_cache: dict[tuple[int, bool], tuple[int, int, int]] = {}

            def _get_scale_imem(b_cnt: int, acc_flag: bool) -> tuple[int, int, int]:
                key = (b_cnt, acc_flag)
                if key not in scale_imem_cache:
                    b_vld_step = 1 if b_cnt == 1 else (top_stride // 32)
                    sw, _ = _build_v10_batched_row_scale_imem(
                        b_cnt, d_phys // 8, vld_step=b_vld_step, cand_bf16=cand_bf16, accumulate=acc_flag,
                    )
                    sraw = b''.join(struct.pack('<Q', int(w)) for w in sw)
                    sddr = int(storage.place(sraw + bytes((-len(sraw)) % 16)))
                    sh = int.from_bytes(
                        hashlib.sha256(f'v10_topk_sc_{b_cnt}_{b_vld_step}_{int(acc_flag)}_{int(cand_bf16)}_{d_phys}:'.encode() + sraw).digest()[:4],
                        'little',
                    ) or 1
                    scale_imem_cache[key] = (sddr, len(sw), sh)
                return scale_imem_cache[key]

            batches = [(t0, min(batch_b, t_rows - t0)) for t0 in range(0, t_rows, batch_b)]
            # Zero-init `s_top` once per active bank so `[s_top .. s_top + 4*d_phys)` is 100% SymMemory-initialized!
            for g in (('X0', 'X1') if (overlap and len(batches) >= 2) else ('X0',)):
                commands.append(dma_transfer(f'{tag}.{g}.top_z', group=g, sram=s_top, ddr=zero_top_ddr, size=top_buf_sz))

            for b_idx, (t0, cnt) in enumerate(batches):
                grp = f'X{b_idx % 2 if (overlap and len(batches) >= 2) else 0}'
                bt = f'{tag}.b{b_idx}'
                # Load `cnt` score rows ONCE (kept immutable across all K steps; masking uses separate u8m!)
                if scores_val.pitch == score_rb or cnt == 1:
                    commands.append(dma_transfer(
                        f'{bt}.sc_ld', group=grp, sram=s_scores,
                        ddr=scores_val.address + t0 * scores_val.pitch, size=cnt * score_rb,
                    ))
                else:
                    commands.append(dma_rows(
                        f'{bt}.sc_ld', group=grp, sram=s_scores,
                        ddr=scores_val.address + t0 * scores_val.pitch,
                        rows=cnt, row_bytes=score_rb, sram_pitch=score_rb, ddr_pitch=scores_val.pitch,
                    ))
                if k_cnt > 1:
                    assert ones_act_ddr is not None
                    commands.append(dma_transfer(
                        f'{bt}.act_init', group=grp, sram=s_act_0, ddr=ones_act_ddr, size=cnt * score_rb,
                    ))
                cur_act, nxt_act = s_act_0, s_act_1
                cur_acc, nxt_acc = s_acc_0, s_acc_1

                sc0_ddr, sc0_nw, sc0_kh = _get_scale_imem(cnt, False)
                sc1_info = _get_scale_imem(cnt, True) if k_cnt > 1 else None

                for k in range(k_cnt):
                    kt = f'{bt}.k{k}'
                    # Emit OP20 immediately before its OP21 so VPUIMEMCache eviction never invalidates an upcoming launch!
                    if k == 0:
                        am_ld = f'{kt}.am_ld'
                        commands.append(make_op20_command(
                            am_ld, ddr_src_byte=am_ddr, imem_dst_word=0,
                            num_words=am_nw, kernel_hash32=am_khash, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{kt}.top1', x_group=grp, start_pc=0, imem_words=am_nw, kernel_hash32=am_khash,
                            rows=cnt, cols=e_cnt,
                            reads=(Span(grp, s_scores, s_scores + cnt * score_rb),),
                            writes=(Span(grp, s_top, s_top + cnt * top_stride),),
                            in_row_stride_bytes=score_rb, out_row_stride_bytes=top_stride,
                            bf16_in=False, bf16_out=False, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(am_ld,),
                        ))
                    else:
                        assert am_m_info is not None
                        amm_ddr, amm_nw, amm_kh = am_m_info
                        am_ld = f'{kt}.am_m_ld'
                        commands.append(make_op20_command(
                            am_ld, ddr_src_byte=amm_ddr, imem_dst_word=0,
                            num_words=amm_nw, kernel_hash32=amm_kh, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{kt}.top1', x_group=grp, start_pc=0, imem_words=amm_nw, kernel_hash32=amm_kh,
                            rows=cnt, cols=e_cnt,
                            reads=(
                                Span(grp, s_scores, s_scores + cnt * score_rb),
                                Span(grp, s_u8m, s_u8m + cnt * u8m_rb),
                            ),
                            writes=(Span(grp, s_top, s_top + cnt * top_stride),),
                            in_row_stride_bytes=score_rb, out_row_stride_bytes=top_stride,
                            scalar1_f32_bits=u8m_rb,
                            bf16_in=False, bf16_out=False, in1_u8_mask=True, use_inst_dtype=True,
                            kernel_kind='CUSTOM',
                            aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID | OP21_AUX_IN1_TRUE_U8_MASK,
                            after=(am_ld,),
                        ))
                    # Gather `cnt` winning candidate rows into contiguous `s_row[0..cnt-1]`
                    for ti in range(cnt):
                        tok_tbl = table.address + (t0 + ti) * e_cnt * cand_rb
                        commands.append(dma_indexed_row(
                            f'{kt}.g{ti}', index_group=grp, index=s_top + ti * top_stride,
                            group=grp, sram=s_row + ti * cand_rb, table=tok_tbl,
                            rows=e_cnt, row_stride=cand_rb, row_bytes=cand_rb,
                        ))
                    # 1 batched VSTREAM II=1 scale (`k==0`) or fused scale+acc (`k>0`) OP21!
                    if k == 0:
                        sc0_ld = f'{kt}.sc0_ld'
                        commands.append(make_op20_command(
                            sc0_ld, ddr_src_byte=sc0_ddr, imem_dst_word=0,
                            num_words=sc0_nw, kernel_hash32=sc0_kh, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{kt}.scale', x_group=grp, start_pc=0, imem_words=sc0_nw, kernel_hash32=sc0_kh,
                            rows=cnt, cols=d_phys,
                            reads=(
                                Span(grp, s_row, s_row + cnt * cand_rb),
                                Span(grp, s_top, s_top + 4 * d_phys),
                            ),
                            writes=(Span(grp, cur_acc, cur_acc + cnt * out_rb),),
                            in_row_stride_bytes=cand_rb, out_row_stride_bytes=out_rb,
                            bf16_in=cand_bf16, bf16_out=False,
                            in1_broadcast_row=True, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(sc0_ld,),
                        ))
                    else:
                        assert sc1_info is not None
                        sc1_ddr, sc1_nw, sc1_kh = sc1_info
                        sc1_ld = f'{kt}.sc1_ld'
                        commands.append(make_op20_command(
                            sc1_ld, ddr_src_byte=sc1_ddr, imem_dst_word=0,
                            num_words=sc1_nw, kernel_hash32=sc1_kh, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{kt}.scale_acc', x_group=grp, start_pc=0, imem_words=sc1_nw, kernel_hash32=sc1_kh,
                            rows=cnt, cols=d_phys,
                            reads=(
                                Span(grp, s_row, s_row + cnt * cand_rb),
                                Span(grp, s_top, s_top + 4 * d_phys),
                                Span(grp, cur_acc, cur_acc + cnt * out_rb),
                            ),
                            writes=(Span(grp, nxt_acc, nxt_acc + cnt * out_rb),),
                            in_row_stride_bytes=cand_rb, out_row_stride_bytes=out_rb,
                            bf16_in=cand_bf16, bf16_out=False,
                            in1_broadcast_row=True, in2_use_out_stride=True, use_inst_dtype=True,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(sc1_ld,),
                        ))
                        cur_acc, nxt_acc = nxt_acc, cur_acc

                    if k + 1 < k_cnt:
                        assert keep_mask_ddr is not None and f2u_info is not None
                        for ti in range(cnt):
                            commands.append(dma_indexed_row(
                                f'{kt}.mk{ti}', index_group=grp, index=s_top + ti * top_stride,
                                group=grp, sram=s_keep + ti * score_rb, table=keep_mask_ddr,
                                rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                            ))
                        commands.append(broadcast_bias(
                            f'{kt}.act_mul', group=grp, rows=cnt, columns=e_cnt,
                            a=cur_act, bias=s_keep, c=nxt_act,
                            a_stride=score_rb, b_stride=score_rb, c_stride=score_rb,
                            bf16=False, multiply=True,
                        ))
                        cur_act, nxt_act = nxt_act, cur_act
                        f2u_ddr, f2u_nw, f2u_kh = f2u_info
                        f2u_ld = f'{kt}.f2u_ld'
                        commands.append(make_op20_command(
                            f2u_ld, ddr_src_byte=f2u_ddr, imem_dst_word=0,
                            num_words=f2u_nw, kernel_hash32=f2u_kh, hp4_burst=True, invalidate_tag=False,
                        ))
                        commands.append(make_op21_command(
                            f'{kt}.u8m_pk', x_group=grp, start_pc=0, imem_words=f2u_nw, kernel_hash32=f2u_kh,
                            rows=cnt, cols=e_cnt,
                            reads=(Span(grp, cur_act, cur_act + cnt * score_rb),),
                            writes=(Span(grp, s_u8m, s_u8m + cnt * u8m_rb),),
                            in_row_stride_bytes=score_rb, out_row_stride_bytes=u8m_rb,
                            bf16_in=False, bf16_out=False, i8_out=True, use_inst_dtype=False,
                            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=(f2u_ld,),
                        ))

                # Store `cnt` combined output rows (pitch-safe!)
                if dst.pitch == out_rb or cnt == 1:
                    commands.append(dma_transfer(
                        f'{bt}.st', group=grp, sram=cur_acc,
                        ddr=dst.address + t0 * dst.pitch, size=cnt * out_rb, store=True,
                    ))
                else:
                    commands.append(dma_rows(
                        f'{bt}.st', group=grp, sram=cur_acc,
                        ddr=dst.address + t0 * dst.pitch,
                        rows=cnt, row_bytes=out_rb, sram_pitch=out_rb, ddr_pitch=dst.pitch, store=True,
                    ))

            pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
            return pages, dst, dict(
                strategy='v10_batched_topk_vstream_u8m',
                tokens=t_rows, batch_b=batch_b, batches=len(batches),
                num_candidates=e_cnt, top_k=k_cnt,
                peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
            )

    if d_phys > 512:
        raise ValueError(f'TopKGatherCombineOp per-token fallback requires physical width <= 512, got {d_phys}')

    # 3 (Per-token fallback: closed-domain VSTREAM U8M on matrix/v10 for non-8-aligned D_phys,
    #    or `-inf` (`0xFF800000`) OP13+OP18 masking on legacy pre-v9 OpenNPU/v4..v8):
    if has_matrix_engine:
        top_w_sz = align(max(score_rb, 32), 32)
        s_scores_0 = 0
        s_act_0 = align(s_scores_0 + score_rb, 64)
        s_act_1 = align(s_act_0 + score_rb, 64)
        s_keep = align(s_act_1 + score_rb, 64)
        s_u8m = align(s_keep + score_rb, 64)
        s_top = align(s_u8m + u8m_rb, 64)
        s_row = align(s_top + top_w_sz, 64)
        s_scaled = align(s_row + cand_rb, 64)
        s_acc_0 = align(s_scaled + out_rb, 64)
        s_acc_1 = align(s_acc_0 + out_rb, 64)
        peak_x = max(t_rows * cand_rb, s_acc_1 + out_rb)
        if peak_x > min(CAPACITY['X0'], CAPACITY['X1']):
            raise ValueError('TopKGatherCombineOp SRAM workspace exceeds X bank capacity')
        ones_act_ddr = (
            storage.place(np.full((1, score_rb // 4), _FP32_ONE_BITS, dtype='<u4').tobytes())
            if k_cnt > 1 else None
        )
        am_info, am_m_info, f2u_info = _place_v10_u8m_topk_imems(storage, need_masked=(k_cnt > 1))
        for t in range(t_rows):
            grp = f'X{t % 2 if overlap else 0}'
            t_tag = f'{tag}.t{t}'
            token_table = table.address + t * e_cnt * cand_rb
            commands.append(dma_transfer(
                f'{t_tag}.sc_ld', group=grp, sram=s_scores_0,
                ddr=scores_val.address + t * scores_val.pitch, size=score_rb,
            ))
            if k_cnt > 1:
                assert ones_act_ddr is not None
                commands.append(dma_transfer(
                    f'{t_tag}.act_init', group=grp, sram=s_act_0, ddr=ones_act_ddr, size=score_rb,
                ))
            cur_act, nxt_act = s_act_0, s_act_1
            cur_acc, nxt_acc = s_acc_0, s_acc_1
            for k in range(k_cnt):
                kt = f'{t_tag}.k{k}'
                _emit_v10_u8m_single_top1(
                    commands, kt=kt, grp=grp, e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                    s_scores=s_scores_0, s_u8m=s_u8m, s_top=s_top, top_write_bytes=top_w_sz,
                    k=k, am_info=am_info, am_m_info=am_m_info,
                )
                commands.append(dma_indexed_row(
                    f'{kt}.gather', index_group=grp, index=s_top,
                    group=grp, sram=s_row, table=token_table,
                    rows=e_cnt, row_stride=cand_rb, row_bytes=cand_rb,
                ))
                mul_dst = cur_acc if k == 0 else s_scaled
                commands.append(_scalar_lane_broadcast_mul(
                    f'{kt}.scale', group=grp, columns=d_phys,
                    a=s_row, scalar_word=s_top, c=mul_dst,
                    a_stride=cand_rb, c_stride=out_rb, a_bf16=cand_bf16, scalar_lane=1,
                ))
                if k > 0:
                    commands.append(broadcast_bias(
                        f'{kt}.acc', group=grp, rows=1, columns=d_phys,
                        a=cur_acc, bias=s_scaled, c=nxt_acc,
                        a_stride=out_rb, b_stride=out_rb, c_stride=out_rb, bf16=False,
                    ))
                    cur_acc, nxt_acc = nxt_acc, cur_acc
                if k + 1 < k_cnt:
                    assert keep_mask_ddr is not None and f2u_info is not None
                    _emit_v10_u8m_single_mask_update(
                        commands, kt=kt, grp=grp, e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                        s_top=s_top, s_keep=s_keep, cur_act=cur_act, nxt_act=nxt_act,
                        s_u8m=s_u8m, keep_mask_ddr=keep_mask_ddr, f2u_info=f2u_info,
                    )
                    cur_act, nxt_act = nxt_act, cur_act
            commands.append(dma_transfer(
                f'{t_tag}.st', group=grp, sram=cur_acc,
                ddr=dst.address + t * dst.pitch, size=out_rb, store=True,
            ))
        pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
        return pages, dst, dict(
            strategy='v10_per_token_topk_vstream_u8m',
            tokens=t_rows, num_candidates=e_cnt, top_k=k_cnt,
            peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
        )

    s_scores_0 = 0
    s_scores_1 = s_scores_0 + score_rb
    s_keep = s_scores_1 + score_rb
    s_fill = s_keep + score_rb
    s_tmp_sc = s_fill + score_rb
    s_top = s_tmp_sc + score_rb
    s_row = s_top + 16
    s_scaled = s_row + cand_rb
    s_acc_0 = s_scaled + out_rb
    s_acc_1 = s_acc_0 + out_rb
    peak_x = max(t_rows * cand_rb, s_acc_1 + out_rb)
    if peak_x > min(CAPACITY['X0'], CAPACITY['X1']):
        raise ValueError('TopKGatherCombineOp SRAM workspace exceeds X bank capacity')

    for t in range(t_rows):
        grp = f'X{t % 2 if overlap else 0}'
        t_tag = f'{tag}.t{t}'
        token_table = table.address + t * e_cnt * cand_rb
        # Load token t's router scores (aligned prefix covering E FP32 values)
        commands.append(dma_transfer(
            f'{t_tag}.sc_ld', group=grp, sram=s_scores_0,
            ddr=scores_val.address + t * scores_val.pitch, size=score_rb,
        ))
        cur_sc = s_scores_0
        nxt_sc = s_scores_1
        cur_acc = s_acc_0
        nxt_acc = s_acc_1

        for k in range(k_cnt):
            kt = f'{t_tag}.k{k}'
            commands.append(grouped_top1(
                f'{kt}.top1', group=grp, count=e_cnt,
                input_base=cur_sc, output_base=s_top, dtype='fp32',
            ))
            commands.append(dma_indexed_row(
                f'{kt}.gather', index_group=grp, index=s_top,
                group=grp, sram=s_row, table=token_table,
                rows=e_cnt, row_stride=cand_rb, row_bytes=cand_rb,
            ))
            mul_dst = cur_acc if k == 0 else s_scaled
            commands.append(_scalar_lane_broadcast_mul(
                f'{kt}.scale', group=grp, columns=d_phys,
                a=s_row, scalar_word=s_top, c=mul_dst,
                a_stride=cand_rb, c_stride=out_rb, a_bf16=cand_bf16, scalar_lane=1,
            ))
            if k > 0:
                commands.append(broadcast_bias(
                    f'{kt}.acc', group=grp, rows=1, columns=d_phys,
                    a=cur_acc, bias=s_scaled, c=nxt_acc,
                    a_stride=out_rb, b_stride=out_rb, c_stride=out_rb, bf16=False,
                ))
                cur_acc, nxt_acc = nxt_acc, cur_acc
            if k + 1 < k_cnt:
                assert keep_mask_ddr is not None and fill_mask_ddr is not None
                commands.append(dma_indexed_row(
                    f'{kt}.keep_ld', index_group=grp, index=s_top,
                    group=grp, sram=s_keep, table=keep_mask_ddr,
                    rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                ))
                commands.append(dma_indexed_row(
                    f'{kt}.fill_ld', index_group=grp, index=s_top,
                    group=grp, sram=s_fill, table=fill_mask_ddr,
                    rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                ))
                commands.append(broadcast_bias(
                    f'{kt}.mask_mul', group=grp, rows=1, columns=e_cnt,
                    a=cur_sc, bias=s_keep, c=s_tmp_sc,
                    a_stride=score_rb, b_stride=score_rb, c_stride=score_rb,
                    bf16=False, multiply=True,
                ))
                commands.append(broadcast_bias(
                    f'{kt}.mask_add', group=grp, rows=1, columns=e_cnt,
                    a=s_tmp_sc, bias=s_fill, c=nxt_sc,
                    a_stride=score_rb, b_stride=score_rb, c_stride=score_rb,
                    bf16=False, multiply=False,
                ))
                cur_sc, nxt_sc = nxt_sc, cur_sc

        commands.append(dma_transfer(
            f'{t_tag}.st', group=grp, sram=cur_acc,
            ddr=dst.address + t * dst.pitch, size=out_rb, store=True,
        ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, dst, dict(
        tokens=t_rows, num_candidates=e_cnt, top_k=k_cnt,
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


def _argmax_order_key(u32: int) -> int:
    """Bit-exact order key matching `core_argmax_kernel_pipelined.sv`."""
    if (u32 & 0x7FFFFFFF) == 0:
        return 0x80000000
    return (~u32) & 0xFFFFFFFF if (u32 & 0x80000000) else (u32 ^ 0x80000000)


def eval_topk_gather_combine(
    scores_u32: np.ndarray,
    cand_arrs: tuple[np.ndarray, ...],
    *,
    num_candidates: int,
    top_k: int,
) -> np.ndarray:
    """Bit-exact hardware reference matching closed-domain U8-masked VSTREAM Top-K (`[-FLT_MAX, +FLT_MAX]`).

    Arithmetic contract (`NEW-P2-01`): Hardware `VCHAIN_A_FMA` (`device_vpu_8lane_top.sv:558-578`) executes
    unfused two-rounding `RN32(RN32(cand * score) + acc)` via `mul_pipe4` -> `add_fast6`, matching
    separate `fp32_binary_bits(..., 'mul')` followed by `fp32_binary_bits(..., 'add')` bit-for-bit (0 ULP).
    """
    t_rows = scores_u32.shape[0]
    d_phys = cand_arrs[0].shape[1]
    cands_u32 = [
        (c.astype('<u4') << 16) if c.dtype == np.uint16 else np.ascontiguousarray(c, dtype='<u4')
        for c in cand_arrs
    ]
    out = np.zeros((t_rows, d_phys), dtype='<u4')
    for t in range(t_rows):
        sc = [int(scores_u32[t, e]) for e in range(num_candidates)]
        selected: set[int] = set()
        acc = None
        for k in range(top_k):
            best_idx = -1
            best_bits = 0
            best_key = -1
            for e in range(num_candidates):
                if e in selected:
                    continue
                bits = sc[e]
                key = _argmax_order_key(bits)
                if best_idx < 0 or key > best_key:  # strict > keeps lowest index on tie (matches RTL)
                    best_key = key
                    best_idx = e
                    best_bits = bits
            assert best_idx >= 0
            selected.add(best_idx)
            # Match IEEE-754 `score + (+0.0)` inside U8-masked VSTREAM (`k > 0`) for `-0.0`
            if k > 0 and best_bits == 0x80000000:
                best_bits = 0x00000000
            row_u32 = cands_u32[best_idx][t:t + 1, :]
            val_arr = np.full((1, d_phys), best_bits, dtype='<u4')
            scaled = fp32_binary_bits(row_u32, val_arr, operation='mul')
            if acc is None:
                acc = scaled
            else:
                acc = fp32_binary_bits(acc, scaled, operation='add')
        assert acc is not None
        out[t, :] = acc[0, :]
    return out


@dataclass(frozen=True)
class SliceColsOp:
    """Slice contiguous trailing-axis columns `[M, C] -> [M, stop-start]` (0-copy pitched DDR view when aligned)."""

    inputs: tuple[str]
    output: Tensor
    start: int
    stop: int


def lower_slice_cols(
    op: SliceColsOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    allow_internal_view: bool = False,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    eb = ELEMENT_BYTES[op.output.dtype]
    start_b = op.start * eb
    width_b = (op.stop - op.start) * eb
    rows = src_val.rows
    if start_b % 16 != 0 or width_b <= 0 or width_b % 16 != 0 or start_b + width_b > src_val.row_bytes:
        raise ValueError(f'SliceColsOp requires 16B-aligned column slice, got [{op.start}:{op.stop}] eb={eb}')
    if allow_internal_view and src_val.arena is storage and rows == op.output.shape[0]:
        view = DDRValue(storage, src_val.address + start_b, rows, width_b, src_val.pitch)
        return [], view, dict(zero_copy=True, peak_x_bytes=0, commands=0, pages=0)
    y_val = storage.allocate(rows, width_b)
    max_rows = max(1, min(CAPACITY['X0'], CAPACITY['X1']) // width_b)
    tag = op.output.name
    commands: list[TileCommand] = []
    for r0 in range(0, rows, max_rows):
        cnt = min(max_rows, rows - r0)
        grp = f'X{(r0 // max_rows) % 2 if overlap else 0}'
        commands.append(dma_rows(
            f'{tag}.r{r0}.ld', group=grp, sram=0,
            ddr=src_val.address + r0 * src_val.pitch + start_b,
            rows=cnt, row_bytes=width_b, sram_pitch=width_b, ddr_pitch=src_val.pitch,
        ))
        commands.append(dma_rows(
            f'{tag}.r{r0}.st', group=grp, sram=0,
            ddr=y_val.address + r0 * y_val.pitch,
            rows=cnt, row_bytes=width_b, sram_pitch=width_b, ddr_pitch=y_val.pitch, store=True,
        ))
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(
        zero_copy=False, peak_x_bytes=min(rows, max_rows) * width_b,
        commands=len(commands), pages=len(pages),
    )


def _dma_indexed_weight(
    name: str, *, index_group: str, index: int, target_group: str, sram: int,
    table: int, experts: int, panel_bytes: int, hp4: bool = True,
) -> TileCommand:
    """Opt-in OpenNPU v5 ISA extension: OP17 indirect weight-panel load into W0/W1 over 4xHP (`flags[4]=1`)."""
    if index_group not in ('X0', 'X1') or target_group not in ('W0', 'W1'):
        raise ValueError('OpenNPU OP17 indirect weight load requires X index_group and W target_group')
    if ((sram | panel_bytes | table) % 64 != 0 or panel_bytes <= 0
            or panel_bytes >= (1 << 24) or panel_bytes > CAPACITY[target_group]):
        raise ValueError(f'Invalid OpenNPU OP17 weight panel geometry sram={sram} bytes={panel_bytes}')
    idx_span = Span(index_group, index, index + 16)
    tbl_span = Span('DDR', table, table + experts * panel_bytes)
    dst_span = Span(target_group, sram, sram + panel_bytes)
    flags = GROUPS.index(target_group) | (int(index_group == 'X1') << 2) | (int(hp4) << 4)
    return TileCommand(
        name, Engine.DMA,
        (17, flags, table, sram, panel_bytes, experts, panel_bytes, index),
        (idx_span, tbl_span), (dst_span,),
    )


@dataclass(frozen=True)
class SparseMoEIndirectWOp:
    """Opt-in OpenNPU v5 True-Sparse MoE lowering using OP12 + OpenNPU OP17(->W0/W1 4xHP) + PE OP2 (BF16 or W4-g32) + COMP OP6.

    Skips all `(E - K)` inactive experts' weight DMA and PE MACs per token and overlaps
    W0 <-> W1 indirect weight fetches with PE/COMP via split-bank X1-router / X0-compute.
    Requires `--sparse-moe-mode indirect_w` (NEVER emitted under default frozen-OpenNPU mode).
    """

    inputs: tuple[str, str]   # (scores_fp32 [T, E_phys], hidden_bf16 [T, D])
    output: Tensor            # [T, D] FP32
    num_experts: int
    top_k: int
    d_model: int
    d_ff: int
    w_gate_experts: tuple[bytes, ...]  # E packed panels (BF16 paired-B or W4-g32)
    w_up_experts: tuple[bytes, ...]    # E packed panels (BF16 paired-B or W4-g32)
    w_down_experts: tuple[bytes, ...]  # E packed panels (BF16 paired-B or W4-g32)
    weight_quant: str = 'bf16'         # 'bf16' or 'w4_g32'
    mean_w4_weight_cosine: float = 1.0


def choose_moe_dispatch_strategy(
    *,
    t_rows: int,
    num_experts: int,
    top_k: int,
    d_model: int,
    d_ff: int,
    weight_quant: str = 'bf16',
    hw_profile: str = 'opennpu_v1',
    requested_mode: str = 'auto',
) -> dict[str, Any]:
    """Physics-based hardware cost model choosing between per-token OP17 sparse vs fused-SRAM batched expert MoE.

    Zero model-specific heuristics: directly compares modeled weight-DMA + PE-MAC + router cycles
    under the active `HWProfile` (considering `T*K` per-token loads vs `E` batched expert loads):
    - Decode / large-E sparse (`T*K < E`, e.g. T=1, E=8, K=2): picks `per_token_indirect_w` (`OP17->W0/W1`).
    - Prefill / small-E dense-active (`T*K >= E`, e.g. T=8, E=4, K=2) or frozen OpenNPU: picks
      `batched_expert_fused_sram` (each expert weight loaded ONCE for all T tokens with W0/W1 ping-pong,
      resident hidden in X0, zero intermediate DDR spills, and optional W4-g32 4x32 dual-slice GEMM).
    """
    is_w4 = weight_quant == 'w4_g32'
    supports_op17_w = hw_profile in ('rev4', 'rev5', 'rev6', 'rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1')
    dma_bpc = 64.0 if hw_profile != 'baseline' else 16.0
    dma_startup = 12.0 if hw_profile != 'baseline' else 16.0

    panel_gh = w4_panel_bytes(d_model, d_ff) if is_w4 else (2 * d_ff * d_model)
    panel_dn = w4_panel_bytes(d_ff, d_model) if is_w4 else (2 * d_model * d_ff)
    w_exp_bytes = 2 * panel_gh + panel_dn
    w_fits = max(panel_gh, panel_dn) <= min(CAPACITY['W0'], CAPACITY['W1'])

    # Effective PE MAC throughput per cycle (W4 dual-slice 4x32 doubles effective throughput on M<=4 / M%4==0)
    pe_macs_per_cyc = 256.0 if is_w4 else 128.0

    # Candidate A: per-token OP17->W0/W1 sparse (executes T * K active experts)
    m_tok = 1 if is_w4 else 8
    dma_tok = w_exp_bytes / dma_bpc + 3.0 * dma_startup
    pe_tok = (3.0 * m_tok * d_model * d_ff) / pe_macs_per_cyc
    cyc_per_token = t_rows * (top_k * max(dma_tok, pe_tok) + top_k * 120.0)

    # Candidate B: fused-SRAM batched expert GEMM (loads each of E experts ONCE across all T tokens)
    m_batch = (t_rows if t_rows <= 4 else align(t_rows, 4)) if is_w4 else align(t_rows, 8)
    sram_batch = (
        align(m_batch * 2 * d_model, 64)
        + 2 * align(m_batch * 4 * d_ff, 64)
        + align(m_batch * 2 * d_ff, 64)
        + 2 * align(m_batch * 4 * d_model, 64)
    )
    batch_fits = w_fits and sram_batch <= CAPACITY['X0']
    dma_exp = w_exp_bytes / dma_bpc + 3.0 * dma_startup
    pe_exp = (3.0 * m_batch * d_model * d_ff) / pe_macs_per_cyc
    cyc_batched = num_experts * max(dma_exp, pe_exp) + t_rows * (top_k * 140.0 + 40.0)

    if requested_mode == 'batched_expert' or not supports_op17_w:
        if not batch_fits:
            raise ValueError('batched_expert_fused_sram workspace exceeds X0/W capacity')
        strategy = 'batched_expert_fused_sram'
    elif requested_mode == 'indirect_w':
        strategy = 'per_token_indirect_w'
    elif not batch_fits:
        strategy = 'per_token_indirect_w'
    elif cyc_batched < cyc_per_token:
        strategy = 'batched_expert_fused_sram'
    else:
        strategy = 'per_token_indirect_w'

    return dict(
        dispatch_strategy=strategy,
        modeled_cycles_per_token=round(cyc_per_token, 1),
        modeled_cycles_batched_expert=round(cyc_batched, 1),
        m_per_token=m_tok,
        m_batched=m_batch,
        batched_sram_bytes=sram_batch,
    )


def lower_batched_expert_moe(
    op: SparseMoEIndirectWOp,
    *,
    scores_val: DDRValue,
    hidden_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    hw_profile: str = 'opennpu_v1',
    cost_meta: dict[str, Any] | None = None,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower Prefill/Batched Top-K SwiGLU MoE with fused-SRAM resident hidden, W0<->W1 ping-pong across
    all E experts (each expert loaded ONCE for all T tokens, zero gate/up/act DDR spills), strided
    token-major candidate writeback, and double-buffered X0/X1 Top-K gather-combine.

    100% legal on frozen signed OpenNPU (`bf16`) AND `hardware/v5`/`v6` (`bf16` & `w4_g32`), 0-ULP bit-exact!
    """
    t_rows = scores_val.rows
    e_cnt, k_cnt = op.num_experts, op.top_k
    d, h = op.d_model, op.d_ff
    is_w4 = op.weight_quant == 'w4_g32'
    if d % 32 or h % 32 or not 1 <= k_cnt <= e_cnt:
        raise ValueError(f'lower_batched_expert_moe requires d,h % 32 == 0 and 1<=K<=E, got d={d}, h={h}')
    panel_gh = w4_panel_bytes(d, h) if is_w4 else (2 * h * d)
    panel_dn = w4_panel_bytes(h, d) if is_w4 else (2 * d * h)
    if max(panel_gh, panel_dn) > min(CAPACITY['W0'], CAPACITY['W1']):
        raise ValueError('Expert weight panel exceeds W bank capacity')

    m_pe = (t_rows if t_rows <= 4 else align(t_rows, 4)) if is_w4 else align(t_rows, 8)
    in_rb = 2 * d
    out_rb = 4 * d
    mid_fp32_rb = 4 * h
    mid_bf16_rb = 2 * h
    score_rb = align(4 * e_cnt, 16)

    # Place each expert's packed panels in DDR (64B-aligned)
    gate_ddrs = [storage.place(p) for p in op.w_gate_experts]
    up_ddrs = [storage.place(p) for p in op.w_up_experts]
    down_ddrs = [storage.place(p) for p in op.w_down_experts]

    has_matrix_engine = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    u8m_rb = align(e_cnt, 16)
    top_w_sz = align(max(score_rb, 32), 32) if has_matrix_engine else 16
    keep_mask_ddr = None
    fill_mask_ddr = None
    ones_act_ddr = None
    am_info = am_m_info = f2u_info = None
    if k_cnt > 1:
        keep_arr = np.full((e_cnt, score_rb // 4), _FP32_ONE_BITS, dtype='<u4')
        for ei in range(e_cnt):
            keep_arr[ei, ei] = 0
        keep_mask_ddr = storage.place(keep_arr.tobytes())
        if has_matrix_engine:
            ones_act_ddr = storage.place(np.full((1, score_rb // 4), _FP32_ONE_BITS, dtype='<u4').tobytes())
        else:
            fill_arr = np.zeros((e_cnt, score_rb // 4), dtype='<u4')
            for ei in range(e_cnt):
                fill_arr[ei, ei] = _TOPK_MASK_NEG_INF_BITS
            fill_mask_ddr = storage.place(fill_arr.tobytes())
    if has_matrix_engine:
        am_info, am_m_info, f2u_info = _place_v10_u8m_topk_imems(storage, need_masked=(k_cnt > 1))

    # Token-major candidate table `[T, E, D]` FP32 in DDR -> direct OP17 row gather with 0 transpose pass!
    cand_tbl = storage.allocate(t_rows * e_cnt, out_rb)
    dst = storage.allocate(t_rows, out_rb)
    zero_pad_ddr = storage.place(bytes(m_pe * in_rb)) if m_pe > t_rows else None

    # Phase-1 SRAM layout on X0: hidden stays resident; s0_down0/s0_down1 ping-pong stores with next expert PE
    s0_x = 0
    s0_gate = align(s0_x + m_pe * in_rb, 64)
    s0_up = align(s0_gate + m_pe * mid_fp32_rb, 64)
    s0_act = align(s0_up + m_pe * mid_fp32_rb, 64)
    s0_down0 = align(s0_act + m_pe * mid_bf16_rb, 64)
    s0_down1 = align(s0_down0 + m_pe * out_rb, 64)
    peak_x_p1 = s0_down1 + m_pe * out_rb

    # Phase-2 SRAM layout (reused on X0/X1 for double-buffered Top-K combine)
    p2_sc0 = 0
    p2_sc1 = align(p2_sc0 + score_rb, 64)
    p2_keep = align(p2_sc1 + score_rb, 64)
    p2_fill = align(p2_keep + score_rb, 64)
    p2_tmp = align(p2_fill + score_rb, 64)
    p2_u8m = align(p2_tmp + score_rb, 64)
    p2_top = align(p2_u8m + u8m_rb, 64)
    p2_vec = align(p2_top + top_w_sz, 64)
    p2_scl = align(p2_vec + out_rb, 64)
    p2_acc0 = align(p2_scl + out_rb, 64)
    p2_acc1 = align(p2_acc0 + out_rb, 64)
    peak_x_p2 = p2_acc1 + out_rb
    peak_x = max(peak_x_p1, peak_x_p2)
    if peak_x > min(CAPACITY['X0'], CAPACITY['X1']):
        raise ValueError('lower_batched_expert_moe SRAM workspace exceeds X bank capacity')

    def _emit_pe(name: str, *, n: int, k: int, b_group: str, a: int, c: int, c_stride: int) -> TileCommand:
        if is_w4:
            return device_w4_projection(
                name, m=m_pe, n=n, k=k, a_group='X0', b_group=b_group, c_group='X0',
                a=a, b=0, c=c, c_stride=c_stride, bf16=False,
            )
        return paired_projection(
            name, m=m_pe, n=n, k=k, a_group='X0', b_group=b_group, c_group='X0',
            a=a, b=0, c=c, c_stride=c_stride, bf16=False,
        )

    tag = op.output.name
    commands: list[TileCommand] = []
    if zero_pad_ddr is not None:
        commands.append(dma_transfer(f'{tag}.x_zpad', group='X0', sram=s0_x, ddr=zero_pad_ddr, size=m_pe * in_rb))
    if hidden_val.pitch == in_rb or t_rows == 1:
        commands.append(dma_transfer(
            f'{tag}.x_ld', group='X0', sram=s0_x, ddr=hidden_val.address, size=t_rows * in_rb,
        ))
    else:
        commands.append(dma_rows(
            f'{tag}.x_ld', group='X0', sram=s0_x, ddr=hidden_val.address,
            rows=t_rows, row_bytes=in_rb, sram_pitch=in_rb, ddr_pitch=hidden_val.pitch,
        ))

    # Build alternating W0/W1 schedule across all 3*E weight panels for uninterrupted DMA/PE overlap
    w_slot = 0
    w_plan: list[tuple[str, str, str]] = []
    for _ in range(e_cnt):
        wg_b = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
        wu_b = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
        wd_b = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
        w_plan.append((wg_b, wu_b, wd_b))

    commands.append(dma_transfer(f'{tag}.e0.wg_ld', group=w_plan[0][0], sram=0, ddr=gate_ddrs[0], size=panel_gh))
    for e in range(e_cnt):
        et = f'{tag}.e{e}'
        wg_b, wu_b, wd_b = w_plan[e]
        s0_dn = s0_down0 if (e % 2 == 0) else s0_down1
        # Prefetch W_up(e) -> overlaps gate_pe(e)
        commands.append(dma_transfer(f'{et}.wu_ld', group=wu_b, sram=0, ddr=up_ddrs[e], size=panel_gh))
        commands.append(_emit_pe(f'{et}.gate_pe', n=h, k=d, b_group=wg_b, a=s0_x, c=s0_gate, c_stride=mid_fp32_rb))
        # Prefetch W_down(e) -> overlaps up_pe(e) + swiglu(e)
        commands.append(dma_transfer(f'{et}.wd_ld', group=wd_b, sram=0, ddr=down_ddrs[e], size=panel_dn))
        commands.append(_emit_pe(f'{et}.up_pe', n=h, k=d, b_group=wu_b, a=s0_x, c=s0_up, c_stride=mid_fp32_rb))
        commands.append(swiglu_rows(
            f'{et}.swiglu', group='X0', rows=m_pe, columns=h, gate=s0_gate, up=s0_up, output=s0_act,
            gate_stride=mid_fp32_rb, up_stride=mid_fp32_rb, output_stride=mid_bf16_rb, input_bf16=False,
        ))
        # Prefetch next expert's W_gate(e+1) -> overlaps down_pe(e)!
        if e + 1 < e_cnt:
            commands.append(dma_transfer(
                f'{tag}.e{e + 1}.wg_ld', group=w_plan[e + 1][0], sram=0, ddr=gate_ddrs[e + 1], size=panel_gh,
            ))
        commands.append(_emit_pe(f'{et}.down_pe', n=d, k=h, b_group=wd_b, a=s0_act, c=s0_dn, c_stride=out_rb))
        if t_rows == 1:
            commands.append(dma_transfer(
                f'{et}.cand_st', group='X0', sram=s0_dn, ddr=cand_tbl.address + e * out_rb, size=out_rb, store=True,
            ))
        else:
            commands.append(dma_rows(
                f'{et}.cand_st', group='X0', sram=s0_dn, ddr=cand_tbl.address + e * out_rb,
                rows=t_rows, row_bytes=out_rb, sram_pitch=out_rb, ddr_pitch=e_cnt * out_rb, store=True,
            ))

    # Phase 2: Double-buffered X1/X0 Top-K Gather & Weighted Combine (starts on X1 to overlap last X0 store!)
    for t in range(t_rows):
        grp = f'X{(t + 1) % 2 if overlap else 0}'
        tt = f'{tag}.t{t}'
        tok_tbl = cand_tbl.address + t * (e_cnt * out_rb)
        commands.append(dma_transfer(
            f'{tt}.sc_ld', group=grp, sram=p2_sc0, ddr=scores_val.address + t * scores_val.pitch, size=score_rb,
        ))
        if has_matrix_engine and k_cnt > 1:
            assert ones_act_ddr is not None
            commands.append(dma_transfer(
                f'{tt}.act_init', group=grp, sram=p2_sc1, ddr=ones_act_ddr, size=score_rb,
            ))
        cur_sc, nxt_sc = p2_sc0, p2_sc1
        cur_act, nxt_act = p2_sc1, p2_tmp
        cur_acc, nxt_acc = p2_acc0, p2_acc1
        for k in range(k_cnt):
            kt = f'{tt}.k{k}'
            if has_matrix_engine:
                assert am_info is not None
                _emit_v10_u8m_single_top1(
                    commands, kt=kt, grp=grp, e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                    s_scores=p2_sc0, s_u8m=p2_u8m, s_top=p2_top, top_write_bytes=top_w_sz,
                    k=k, am_info=am_info, am_m_info=am_m_info,
                )
            else:
                commands.append(grouped_top1(
                    f'{kt}.top1', group=grp, count=e_cnt, input_base=cur_sc, output_base=p2_top, dtype='fp32',
                ))
            commands.append(dma_indexed_row(
                f'{kt}.gather', index_group=grp, index=p2_top, group=grp, sram=p2_vec,
                table=tok_tbl, rows=e_cnt, row_stride=out_rb, row_bytes=out_rb,
            ))
            mul_dst = cur_acc if k == 0 else p2_scl
            commands.append(_scalar_lane_broadcast_mul(
                f'{kt}.scale', group=grp, columns=d, a=p2_vec, scalar_word=p2_top, c=mul_dst,
                a_stride=out_rb, c_stride=out_rb, a_bf16=False, scalar_lane=1,
            ))
            if k > 0:
                commands.append(broadcast_bias(
                    f'{kt}.acc', group=grp, rows=1, columns=d, a=cur_acc, bias=p2_scl, c=nxt_acc,
                    a_stride=out_rb, b_stride=out_rb, c_stride=out_rb, bf16=False,
                ))
                cur_acc, nxt_acc = nxt_acc, cur_acc
            if k + 1 < k_cnt:
                assert keep_mask_ddr is not None
                if has_matrix_engine:
                    assert f2u_info is not None
                    _emit_v10_u8m_single_mask_update(
                        commands, kt=kt, grp=grp, e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                        s_top=p2_top, s_keep=p2_keep, cur_act=cur_act, nxt_act=nxt_act,
                        s_u8m=p2_u8m, keep_mask_ddr=keep_mask_ddr, f2u_info=f2u_info,
                    )
                    cur_act, nxt_act = nxt_act, cur_act
                else:
                    assert fill_mask_ddr is not None
                    commands.append(dma_indexed_row(
                        f'{kt}.keep_ld', index_group=grp, index=p2_top, group=grp, sram=p2_keep,
                        table=keep_mask_ddr, rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                    ))
                    commands.append(dma_indexed_row(
                        f'{kt}.fill_ld', index_group=grp, index=p2_top, group=grp, sram=p2_fill,
                        table=fill_mask_ddr, rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                    ))
                    commands.append(broadcast_bias(
                        f'{kt}.mask_mul', group=grp, rows=1, columns=e_cnt, a=cur_sc, bias=p2_keep, c=p2_tmp,
                        a_stride=score_rb, b_stride=score_rb, c_stride=score_rb, bf16=False, multiply=True,
                    ))
                    commands.append(broadcast_bias(
                        f'{kt}.mask_add', group=grp, rows=1, columns=e_cnt, a=p2_tmp, bias=p2_fill, c=nxt_sc,
                        a_stride=score_rb, b_stride=score_rb, c_stride=score_rb, bf16=False, multiply=False,
                    ))
                    cur_sc, nxt_sc = nxt_sc, cur_sc
        commands.append(dma_transfer(
            f'{tt}.st', group=grp, sram=cur_acc, ddr=dst.address + t * dst.pitch, size=out_rb, store=True,
        ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    bf16_dense_bytes = e_cnt * (2 * h * d * 2 + 2 * d * h)
    actual_bytes = e_cnt * (2 * panel_gh + panel_dn)
    meta = dict(
        **(cost_meta or {}),
        isa_extension='batched_expert_w4' if is_w4 else 'base_compatible_batched_expert_bf16',
        weight_quant=op.weight_quant,
        w_bank_ping_pong=overlap,
        tokens=t_rows, total_experts=e_cnt, active_experts=k_cnt,
        m_pe=m_pe,
        weight_dma_reduction_x=round(bf16_dense_bytes / actual_bytes, 3),
        pe_mac_reduction_x=round(2.0 if is_w4 else 1.0, 3),
        mean_w4_weight_cosine=round(op.mean_w4_weight_cosine, 6),
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )
    meta['dispatch_strategy'] = 'batched_expert_fused_sram'
    return pages, dst, meta


def lower_sparse_moe_indirect_w(
    op: SparseMoEIndirectWOp,
    *,
    scores_val: DDRValue,
    hidden_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    hw_profile: str = 'opennpu_v1',
    dispatch_mode: str = 'auto',
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower Top-K SwiGLU MoE using hardware cost-model auto-selection between:
      - `per_token_indirect_w`: OpenNPU OP17->W0/W1 (4xHP) + split-bank W0/W1 ping-pong (optimal when T*K < E)
      - `batched_expert_fused_sram`: fused-SRAM resident hidden + W0/W1 ping-pong across E experts
        (optimal when T*K >= E or on frozen OpenNPU, zero intermediate gate/up/act DDR spills).
    """
    t_rows = scores_val.rows
    e_cnt, k_cnt = op.num_experts, op.top_k
    d, h = op.d_model, op.d_ff
    cost_meta = choose_moe_dispatch_strategy(
        t_rows=t_rows, num_experts=e_cnt, top_k=k_cnt, d_model=d, d_ff=h,
        weight_quant=op.weight_quant, hw_profile=hw_profile, requested_mode=dispatch_mode,
    )
    if cost_meta['dispatch_strategy'] == 'batched_expert_fused_sram':
        return lower_batched_expert_moe(
            op, scores_val=scores_val, hidden_val=hidden_val, storage=storage,
            page_limit=page_limit, overlap=overlap, hw_profile=hw_profile, cost_meta=cost_meta,
        )
    is_w4 = op.weight_quant == 'w4_g32'
    if d % 32 or h % 32 or not 1 <= k_cnt <= e_cnt:
        raise ValueError(f'SparseMoEIndirectWOp requires d,h % 32 == 0 and 1<=K<=E, got d={d}, h={h}')
    panel_gh = w4_panel_bytes(d, h) if is_w4 else (2 * h * d)
    panel_dn = w4_panel_bytes(h, d) if is_w4 else (2 * d * h)
    w_bank_cap = min(CAPACITY['W0'], CAPACITY['W1'])
    if is_w4 and max(panel_gh, panel_dn) > w_bank_cap:
        raise ValueError('W4 expert weight panel exceeds W bank capacity')

    def _slice_compact_b_cols(raw: bytes, k_dim: int, n_dim: int, n0: int, nc: int) -> bytes:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(k_dim // 2, n_dim // 16, 64)
        return np.ascontiguousarray(arr[:, n0 // 16:(n0 + nc) // 16, :]).tobytes()

    max_n_gh = h if (is_w4 or panel_gh <= w_bank_cap) else max(32, (w_bank_cap // (2 * d)) // 32 * 32)
    max_n_dn = d if (is_w4 or panel_dn <= w_bank_cap) else max(32, (w_bank_cap // (2 * h)) // 32 * 32)
    gh_tiles = [(n0, min(max_n_gh, h - n0)) for n0 in range(0, h, max_n_gh)]
    dn_tiles = [(n0, min(max_n_dn, d - n0)) for n0 in range(0, d, max_n_dn)]

    # Place contiguous [E, chunk_bytes] expert weight tables in DDR (GraphStorage.place is 64B-aligned)
    if len(gh_tiles) == 1:
        gate_tbls = [(0, h, panel_gh, storage.place(b''.join(op.w_gate_experts)))]
        up_tbls = [(0, h, panel_gh, storage.place(b''.join(op.w_up_experts)))]
    else:
        gate_tbls = [
            (n0, nc, 2 * d * nc, storage.place(b''.join(_slice_compact_b_cols(w, d, h, n0, nc) for w in op.w_gate_experts)))
            for n0, nc in gh_tiles
        ]
        up_tbls = [
            (n0, nc, 2 * d * nc, storage.place(b''.join(_slice_compact_b_cols(w, d, h, n0, nc) for w in op.w_up_experts)))
            for n0, nc in gh_tiles
        ]
    if len(dn_tiles) == 1:
        down_tbls = [(0, d, panel_dn, storage.place(b''.join(op.w_down_experts)))]
    else:
        down_tbls = [
            (n0, nc, 2 * h * nc, storage.place(b''.join(_slice_compact_b_cols(w, h, d, n0, nc) for w in op.w_down_experts)))
            for n0, nc in dn_tiles
        ]

    has_matrix_engine = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    score_rb = align(4 * e_cnt, 16)
    u8m_rb = align(e_cnt, 16)
    top_slot_sz = align(max(score_rb, 32), 32) if has_matrix_engine else 16
    keep_mask_ddr = None
    fill_mask_ddr = None
    ones_act_ddr = None
    am_info = am_m_info = f2u_info = None
    if k_cnt > 1:
        keep_arr = np.full((e_cnt, score_rb // 4), _FP32_ONE_BITS, dtype='<u4')
        for ei in range(e_cnt):
            keep_arr[ei, ei] = 0
        keep_mask_ddr = storage.place(keep_arr.tobytes())
        if has_matrix_engine:
            ones_act_ddr = storage.place(np.full((1, score_rb // 4), _FP32_ONE_BITS, dtype='<u4').tobytes())
        else:
            fill_arr = np.zeros((e_cnt, score_rb // 4), dtype='<u4')
            for ei in range(e_cnt):
                fill_arr[ei, ei] = _TOPK_MASK_NEG_INF_BITS
            fill_mask_ddr = storage.place(fill_arr.tobytes())
    if has_matrix_engine:
        am_info, am_m_info, f2u_info = _place_v10_u8m_topk_imems(storage, need_masked=(k_cnt > 1))

    # W4-g32 uses M=1 dual-slice 4x32 vector-GEMV (0 padding!); BF16 uses physical M=8 with clean zero pad
    m_run = 1 if is_w4 else 8
    in_rb = 2 * d
    out_rb = 4 * d
    mid_fp32_rb = 4 * h
    mid_bf16_rb = 2 * h
    dst = storage.allocate(t_rows, out_rb)
    top_scratch = storage.allocate(1, 16 * k_cnt)
    zero_pad_ddr = storage.place(bytes(m_run * max(in_rb, mid_bf16_rb))) if m_run > 1 else None
    tops_zpad_ddr = storage.place(bytes(top_slot_sz * k_cnt)) if (has_matrix_engine and e_cnt < 4) else None

    # Split-bank SRAM layout unlocking 100% disjoint `{X1, W_next}` vs `{X0, W_cur}` PE/DMA concurrency:
    #   X1 holds router scores + mask + Top-K `(idx, score)` structs `s1_tops[0..K-1]`
    #   X0 holds activation `s0_x`, expert intermediates `s0_gate/s0_up/s0_act/s0_down`, accumulators, and `s0_tops`
    s1_sc0 = 0
    s1_sc1 = align(s1_sc0 + score_rb, 64)
    s1_keep = align(s1_sc1 + score_rb, 64)
    s1_fill = align(s1_keep + score_rb, 64)
    s1_tmp = align(s1_fill + score_rb, 64)
    s1_u8m = align(s1_tmp + score_rb, 64)
    s1_tops_base = align(s1_u8m + u8m_rb, 64)
    peak_x1 = s1_tops_base + top_slot_sz * k_cnt

    s0_x = 0
    s0_gate = align(s0_x + m_run * in_rb, 64)
    s0_up = align(s0_gate + m_run * mid_fp32_rb, 64)
    s0_act = align(s0_up + m_run * mid_fp32_rb, 64)
    s0_down = align(s0_act + m_run * mid_bf16_rb, 64)
    s0_scaled = align(s0_down + m_run * out_rb, 64)
    s0_acc0 = align(s0_scaled + out_rb, 64)
    s0_acc1 = align(s0_acc0 + out_rb, 64)
    s0_tops_base = align(s0_acc1 + out_rb, 64)
    peak_x0 = s0_tops_base + 16 * k_cnt
    peak_x = max(peak_x0, peak_x1)
    if peak_x > min(CAPACITY['X0'], CAPACITY['X1']):
        raise ValueError('SparseMoEIndirectWOp SRAM workspace exceeds X bank capacity')

    def _emit_pe(name: str, *, n: int, k: int, b_group: str, a: int, c: int, c_stride: int) -> TileCommand:
        if is_w4:
            return device_w4_projection(
                name, m=m_run, n=n, k=k, a_group='X0', b_group=b_group, c_group='X0',
                a=a, b=0, c=c, c_stride=c_stride, bf16=False,
            )
        return paired_projection(
            name, m=m_run, n=n, k=k, a_group='X0', b_group=b_group, c_group='X0',
            a=a, b=0, c=c, c_stride=c_stride, bf16=False,
        )

    tag = op.output.name
    commands: list[TileCommand] = []
    if zero_pad_ddr is not None:
        commands.append(dma_transfer(
            f'{tag}.x_zpad', group='X0', sram=s0_x, ddr=zero_pad_ddr, size=m_run * in_rb,
        ))
        # Zero-pad s0_act rows [1..m_run-1] once before the token loop: swiglu_rows writes row 0 only,
        # while down_pe reads m_run=8 BF16 rows, so prior-page FP32 bytes in rows 1..7 could decode as BF16 NaN/Inf!
        commands.append(dma_transfer(
            f'{tag}.act_zpad', group='X0', sram=s0_act, ddr=zero_pad_ddr, size=m_run * mid_bf16_rb,
        ))
    if tops_zpad_ddr is not None:
        commands.append(dma_transfer(
            f'{tag}.tops_zpad', group='X1', sram=s1_tops_base, ddr=tops_zpad_ddr, size=top_slot_sz * k_cnt,
        ))

    w_slot = 0
    for t in range(t_rows):
        tt = f'{tag}.t{t}'
        # 1. Load token hidden vector into X0 & router scores into X1
        commands.append(dma_transfer(
            f'{tt}.x_ld', group='X0', sram=s0_x, ddr=hidden_val.address + t * hidden_val.pitch, size=in_rb,
        ))
        commands.append(dma_transfer(
            f'{tt}.sc_ld', group='X1', sram=s1_sc0, ddr=scores_val.address + t * scores_val.pitch, size=score_rb,
        ))

        # 2. Resolve ALL K active (expert_id, score) pairs inside X1 BEFORE streaming weights
        if has_matrix_engine and k_cnt > 1:
            assert ones_act_ddr is not None
            commands.append(dma_transfer(
                f'{tt}.act_init', group='X1', sram=s1_sc1, ddr=ones_act_ddr, size=score_rb,
            ))
        cur_sc, nxt_sc = s1_sc0, s1_sc1
        cur_act, nxt_act = s1_sc1, s1_tmp
        for k in range(k_cnt):
            kt = f'{tt}.r{k}'
            s1_tk = s1_tops_base + top_slot_sz * k
            if has_matrix_engine:
                assert am_info is not None
                _emit_v10_u8m_single_top1(
                    commands, kt=kt, grp='X1', e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                    s_scores=s1_sc0, s_u8m=s1_u8m, s_top=s1_tk, top_write_bytes=top_slot_sz,
                    k=k, am_info=am_info, am_m_info=am_m_info,
                )
            else:
                commands.append(grouped_top1(
                    f'{kt}.top1', group='X1', count=e_cnt, input_base=cur_sc, output_base=s1_tk, dtype='fp32',
                ))
            if k + 1 < k_cnt:
                assert keep_mask_ddr is not None
                if has_matrix_engine:
                    assert f2u_info is not None
                    _emit_v10_u8m_single_mask_update(
                        commands, kt=kt, grp='X1', e_cnt=e_cnt, score_rb=score_rb, u8m_rb=u8m_rb,
                        s_top=s1_tk, s_keep=s1_keep, cur_act=cur_act, nxt_act=nxt_act,
                        s_u8m=s1_u8m, keep_mask_ddr=keep_mask_ddr, f2u_info=f2u_info,
                    )
                    cur_act, nxt_act = nxt_act, cur_act
                else:
                    assert fill_mask_ddr is not None
                    commands.append(dma_indexed_row(
                        f'{kt}.keep_ld', index_group='X1', index=s1_tk, group='X1', sram=s1_keep,
                        table=keep_mask_ddr, rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                    ))
                    commands.append(dma_indexed_row(
                        f'{kt}.fill_ld', index_group='X1', index=s1_tk, group='X1', sram=s1_fill,
                        table=fill_mask_ddr, rows=e_cnt, row_stride=score_rb, row_bytes=score_rb,
                    ))
                    commands.append(broadcast_bias(
                        f'{kt}.mask_mul', group='X1', rows=1, columns=e_cnt, a=cur_sc, bias=s1_keep, c=s1_tmp,
                        a_stride=score_rb, b_stride=score_rb, c_stride=score_rb, bf16=False, multiply=True,
                    ))
                    commands.append(broadcast_bias(
                        f'{kt}.mask_add', group='X1', rows=1, columns=e_cnt, a=s1_tmp, bias=s1_fill, c=nxt_sc,
                        a_stride=score_rb, b_stride=score_rb, c_stride=score_rb, bf16=False, multiply=False,
                    ))
                    cur_sc, nxt_sc = nxt_sc, cur_sc

        # Mirror tiny 16B `{idx, val, 0, 0}` top-K slots into X0[s0_tops_base] for OP13 scalar_b while X1 stays read-only for OP17!
        if k_cnt == 1 or top_slot_sz == 16:
            commands.append(dma_transfer(
                f'{tt}.tops_st', group='X1', sram=s1_tops_base, ddr=top_scratch.address, size=16 * k_cnt, store=True,
            ))
        else:
            commands.append(dma_rows(
                f'{tt}.tops_st', group='X1', sram=s1_tops_base, ddr=top_scratch.address,
                rows=k_cnt, row_bytes=16, sram_pitch=top_slot_sz, ddr_pitch=16, store=True,
            ))
        commands.append(dma_transfer(
            f'{tt}.tops_ld', group='X0', sram=s0_tops_base, ddr=top_scratch.address, size=16 * k_cnt,
        ))

        # 3. Stream ONLY K active experts with full W0 <-> W1 ping-pong PE/DMA overlap (including N-tiled >512KiB panels)!
        cur_acc, nxt_acc = s0_acc0, s0_acc1
        steps: list[tuple[str, int, int, int, int, int, int, str]] = []
        for k in range(k_cnt):
            for ci, (n0, nc, cb, tbl) in enumerate(gate_tbls):
                wb = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
                steps.append(('gate', k, ci, n0, nc, cb, tbl, wb))
            for ci, (n0, nc, cb, tbl) in enumerate(up_tbls):
                wb = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
                steps.append(('up', k, ci, n0, nc, cb, tbl, wb))
            for ci, (n0, nc, cb, tbl) in enumerate(down_tbls):
                wb = f'W{w_slot % 2 if overlap else 0}'; w_slot += 1
                steps.append(('down', k, ci, n0, nc, cb, tbl, wb))

        def _emit_step_ld(st_idx: int) -> None:
            kind, ek, ci, _n0, _nc, cb, tbl, wb = steps[st_idx]
            suf = f'_{ci}' if (len(gate_tbls) > 1 or len(down_tbls) > 1) else ''
            tag_k = {'gate': 'wg', 'up': 'wu', 'down': 'wd'}[kind]
            commands.append(_dma_indexed_weight(
                f'{tt}.k{ek}.{tag_k}{suf}_ld', index_group='X1', index=s1_tops_base + top_slot_sz * ek,
                target_group=wb, sram=0, table=tbl, experts=e_cnt, panel_bytes=cb, hp4=True,
            ))

        _emit_step_ld(0)
        for si, (kind, k, ci, n0, nc, _cb, _tbl, wb) in enumerate(steps):
            kt = f'{tt}.k{k}'
            s0_tk = s0_tops_base + 16 * k
            suf = f'_{ci}' if (len(gate_tbls) > 1 or len(down_tbls) > 1) else ''
            # Prefetch NEXT weight chunk into opposite W bank -> overlaps 100% with current PE/COMP!
            if si + 1 < len(steps):
                _emit_step_ld(si + 1)
            if kind == 'gate':
                commands.append(_emit_pe(
                    f'{kt}.gate{suf}_pe', n=nc, k=d, b_group=wb, a=s0_x, c=s0_gate + 4 * n0, c_stride=mid_fp32_rb,
                ))
            elif kind == 'up':
                commands.append(_emit_pe(
                    f'{kt}.up{suf}_pe', n=nc, k=d, b_group=wb, a=s0_x, c=s0_up + 4 * n0, c_stride=mid_fp32_rb,
                ))
                if ci == len(up_tbls) - 1:
                    commands.append(swiglu_rows(
                        f'{kt}.swiglu', group='X0', rows=1, columns=h, gate=s0_gate, up=s0_up, output=s0_act,
                        gate_stride=mid_fp32_rb, up_stride=mid_fp32_rb, output_stride=mid_bf16_rb, input_bf16=False,
                    ))
            else:  # down
                commands.append(_emit_pe(
                    f'{kt}.down{suf}_pe', n=nc, k=h, b_group=wb, a=s0_act, c=s0_down + 4 * n0, c_stride=out_rb,
                ))
                if ci == len(down_tbls) - 1:
                    mul_dst = cur_acc if k == 0 else s0_scaled
                    commands.append(_scalar_lane_broadcast_mul(
                        f'{kt}.scale', group='X0', columns=d, a=s0_down, scalar_word=s0_tk, c=mul_dst,
                        a_stride=out_rb, c_stride=out_rb, a_bf16=False, scalar_lane=1,
                    ))
                    if k > 0:
                        commands.append(broadcast_bias(
                            f'{kt}.acc', group='X0', rows=1, columns=d, a=cur_acc, bias=s0_scaled, c=nxt_acc,
                            a_stride=out_rb, b_stride=out_rb, c_stride=out_rb, bf16=False,
                        ))
                        cur_acc, nxt_acc = nxt_acc, cur_acc

        commands.append(dma_transfer(
            f'{tt}.st', group='X0', sram=cur_acc, ddr=dst.address + t * dst.pitch, size=out_rb, store=True,
        ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    bf16_dense_bytes = e_cnt * (2 * h * d * 2 + 2 * d * h)
    actual_active_bytes = k_cnt * (2 * panel_gh + panel_dn)
    meta = dict(
        **cost_meta,
        isa_extension='op17_indirect_w_bank_w4' if is_w4 else 'op17_indirect_w_bank',
        weight_quant=op.weight_quant,
        w_bank_ping_pong=overlap,
        tokens=t_rows, total_experts=e_cnt, active_experts=k_cnt,
        skipped_experts_per_token=e_cnt - k_cnt,
        weight_dma_reduction_x=round(bf16_dense_bytes / actual_active_bytes, 3),
        pe_mac_reduction_x=round((e_cnt / k_cnt) * (2.0 if is_w4 else 1.0), 3),
        mean_w4_weight_cosine=round(op.mean_w4_weight_cosine, 6),
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )
    meta['dispatch_strategy'] = 'per_token_indirect_w'
    return pages, dst, meta


def eval_sparse_moe_indirect_w(
    scores_u32: np.ndarray,
    hidden_u16: np.ndarray,
    w_gate_u16: tuple[np.ndarray, ...],
    w_up_u16: tuple[np.ndarray, ...],
    w_down_u16: tuple[np.ndarray, ...],
    *,
    num_experts: int,
    top_k: int,
) -> np.ndarray:
    """Bit-exact reference for OpenNPU True-Sparse MoE (matches dense_gather output bit-for-bit)."""
    cand_outs = []
    for ei in range(num_experts):
        g = striped_matmul(hidden_u16, w_gate_u16[ei])
        u = striped_matmul(hidden_u16, w_up_u16[ei])
        act = np.asarray(
            swiglu_reference(g.reshape(-1).tolist(), u.reshape(-1).tolist(), input_fp32=True),
            dtype='<u2',
        ).reshape(g.shape)
        cand_outs.append(striped_matmul(act, w_down_u16[ei]))
    return eval_topk_gather_combine(scores_u32, tuple(cand_outs), num_candidates=num_experts, top_k=top_k)


@dataclass(frozen=True)
class ConcatColsOp:
    """Concatenate `[M, C_i]` tensors along the trailing/channel axis into `[M, sum(C_i)]` (frozen OpenNPU DMA)."""

    inputs: tuple[str, ...]
    output: Tensor


def lower_concat_cols(
    op: ConcatColsOp,
    *,
    src_vals: tuple[DDRValue, ...],
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    eb = ELEMENT_BYTES[op.output.dtype]
    rows = op.output.shape[0]
    out_rb = op.output.shape[1] * eb
    if out_rb % 16 != 0:
        raise ValueError(f'ConcatColsOp output row_bytes={out_rb} must be 16B-aligned')
    y_val = storage.allocate(rows, out_rb)
    tag = op.output.name
    commands: list[TileCommand] = []
    col_off = 0
    peak_x = 0
    for idx, sv in enumerate(src_vals):
        if sv.rows != rows or sv.row_bytes % 16 != 0:
            raise ValueError(f'ConcatColsOp input {idx} incompatible: rows={sv.rows} rb={sv.row_bytes}')
        wb = sv.row_bytes
        max_rows = max(1, min(CAPACITY['X0'], CAPACITY['X1']) // wb)
        for r0 in range(0, rows, max_rows):
            cnt = min(max_rows, rows - r0)
            grp = f'X{((idx + r0 // max_rows) % 2) if overlap else 0}'
            peak_x = max(peak_x, cnt * wb)
            if cnt == 1:
                commands.append(dma_transfer(
                    f'{tag}.i{idx}.r{r0}.ld', group=grp, sram=0,
                    ddr=sv.address + r0 * sv.pitch, size=wb,
                ))
                commands.append(dma_transfer(
                    f'{tag}.i{idx}.r{r0}.st', group=grp, sram=0,
                    ddr=y_val.address + r0 * y_val.pitch + col_off, size=wb, store=True,
                ))
            else:
                commands.append(dma_rows(
                    f'{tag}.i{idx}.r{r0}.ld', group=grp, sram=0,
                    ddr=sv.address + r0 * sv.pitch,
                    rows=cnt, row_bytes=wb, sram_pitch=wb, ddr_pitch=sv.pitch,
                ))
                commands.append(dma_rows(
                    f'{tag}.i{idx}.r{r0}.st', group=grp, sram=0,
                    ddr=y_val.address + r0 * y_val.pitch + col_off,
                    rows=cnt, row_bytes=wb, sram_pitch=wb, ddr_pitch=y_val.pitch, store=True,
                ))
        col_off += wb
    if col_off != out_rb:
        raise ValueError(f'ConcatColsOp width sum {col_off} != output row_bytes {out_rb}')
    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(peak_x_bytes=peak_x, commands=len(commands), pages=len(pages))


# ==============================================================================
# 10. Transpose2DBf16Op (1-Command Frozen-OpenNPU OP18 Dense Transpose [M, C] -> [C, M])
# ==============================================================================

@dataclass(frozen=True)
class Transpose2DBf16Op:
    """Bit-exact 2D BF16 matrix transpose `[M, C] -> [C, M]` via single frozen-OpenNPU OP18 dense transpose."""

    inputs: tuple[str]
    output: Tensor


def lower_transpose_2d_bf16(
    op: Transpose2DBf16Op,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    if op.output.dtype != 'bf16':
        raise ValueError(f'Transpose2DBf16Op requires bf16 output, got {op.output.dtype}')
    cols, rows = op.output.shape  # transposed shape [C, M] from src [M, C]
    if rows % 16 or cols % 16 or max(rows, cols) > 4096:
        raise ValueError(f'Transpose2DBf16Op requires rows,cols % 16 == 0 and <= 4096, got ({rows}, {cols})')
    in_rb = 2 * cols
    out_rb = 2 * rows
    size = rows * in_rb
    if size > min(CAPACITY['X0'], CAPACITY['W0']):
        raise ValueError(f'Transpose2DBf16Op size {size} exceeds SRAM bank capacity')
    storage.require(src_val, rows, in_rb)
    dst = storage.allocate(cols, out_rb)
    tag = op.output.name
    pack = pack_attention_operand(
        f'{tag}.op18', source_group='X0', target_group='W0',
        tokens=rows, padded_tokens=rows, channels=cols,
        source=0, target=0, source_stride=in_rb, transpose=True,
    )
    # Set flags[3]=1 (`cmd_dense=1`) for contiguous row-major `[C, M]` output in W0
    pack_dense = replace(pack, payload=(pack.payload[0], pack.payload[1] | 8, *pack.payload[2:]))
    cmds: list[TileCommand] = []
    if src_val.pitch == in_rb:
        cmds.append(dma_transfer(f'{tag}.ld', group='X0', sram=0, ddr=src_val.address, size=size))
    else:
        cmds.append(dma_rows(
            f'{tag}.ld', group='X0', sram=0, ddr=src_val.address,
            rows=rows, row_bytes=in_rb, sram_pitch=in_rb, ddr_pitch=src_val.pitch,
        ))
    cmds.append(pack_dense)
    cmds.append(dma_transfer(f'{tag}.st', group='W0', sram=0, ddr=dst.address, size=size, store=True))
    pages = _pack_pages(cmds, page_limit=page_limit, overlap=overlap)
    return pages, dst, dict(peak_x_bytes=size, commands=len(cmds), pages=len(pages), layout='bf16_op18_dense')


# ==============================================================================
# 11. hardware/v7 Native Primitives:
#     - OP14 mode=5 (4-lane Sigmoid) & flags[5]=1 (4-lane BF16-in SiLU/QuickGELU/GELU-tanh/Sigmoid)
#     - OP13 flags[8..9] (Fused 3-Op Affine C = A * B + Acc, BF16 broadcast/strided or FP32 2D Acc)
# ==============================================================================

V7_ACT_MODE_MAP: dict[str, int] = {
    'silu': 0,
    'quickgelu': 1,
    'gelu_tanh': 2,
    'sigmoid': 5,
}


def stable_sigmoid_fp32(x: int) -> int:
    """Bit-exact scalar hardware model of `hardware/v7` `core_stable_activation.sv` (`OP14 mode=5`)."""
    u = exp_fp32((x & 0x7FFFFFFF) | 0x80000000)
    d = fp32_add_bits(0x3F800000, u)
    r = reciprocal_sum_fp32(d)
    gate = fp32_mul_bits(u, r) if (x >> 31) else r
    return fp32_mul_bits(0x3F800000, gate)


def eval_v7_activation(
    src_arr: np.ndarray,
    *,
    mode: str,
    bf16_in: bool,
    bf16_out: bool,
) -> np.ndarray:
    """Bit-exact reference matching `hardware/v7` `OP14` (`mode in {0,1,2,5}`, `flags[5]` BF16-in)."""
    mode_id = V7_ACT_MODE_MAP[mode]
    if bf16_in:
        u32 = np.ascontiguousarray(src_arr, dtype='<u2').astype('<u4') << 16
    else:
        u32 = np.ascontiguousarray(src_arr, dtype='<u4')
    flat = u32.reshape(-1)
    if mode_id == 5:
        out_u32 = np.fromiter((stable_sigmoid_fp32(int(w)) for w in flat), dtype='<u4', count=flat.size)
    else:
        out_u32 = np.fromiter((stable_activation_fp32(int(w), mode_id)[0] for w in flat), dtype='<u4', count=flat.size)
    out_u32 = out_u32.reshape(src_arr.shape)
    if bf16_out:
        return _fp32_array_to_bf16_u16(out_u32.view('<f4'))
    return out_u32


def validate_v7_command(cmd: TileCommand, *, allow_v9_large: bool = False) -> None:
    """Bidirectional ISA-compiler contract validator mirroring `hardware/v7` `core_grouped_record_check.sv`."""
    op = cmd.payload[0]
    flags = cmd.payload[1]
    if cmd.engine == Engine.COMP and op == 14:
        mode = (flags >> 2) & 0x7
        bf16_out = bool(flags & 2)
        bf16_in = bool(flags & 32)
        if mode > 5:
            raise ValueError(f'OP14 invalid mode {mode}')
        if mode in (3, 4) and (not bf16_out or bf16_in):
            raise ValueError(f'OP14 mode={mode} requires bf16_out=1 and bf16_in=0')
        rows, length, x, arg5, y, x_stride, y_stride = cmd.payload[2:9]
        if rows <= 0 or length <= 0 or ((not allow_v9_large) and rows * length > 12288) or arg5 != 0:
            raise ValueError(f'OP14 invalid geometry rows={rows} length={length} arg5={arg5}')
        x_row = align((2 if (mode == 3 or bf16_in) else 4) * length, 16)
        y_row = align((2 if bf16_out else 4) * length, 16)
        if any(v % 16 != 0 for v in (x, y, x_stride, y_stride)) or x_stride < x_row or y_stride < y_row:
            raise ValueError('OP14 unaligned or undersized base/stride')
        grp = 'X1' if (flags & 1) else 'X0'
        x_end = x + (rows - 1) * x_stride + x_row
        y_end = y + (rows - 1) * y_stride + y_row
        if x_end > CAPACITY[grp] or y_end > CAPACITY[grp] or (x < y_end and y < x_end):
            raise ValueError('OP14 SRAM range or alias violation')
        if cmd.reads != (Span(grp, x, x_end),) or cmd.writes != (Span(grp, y, y_end),):
            raise ValueError('OP14 TileCommand reads/writes mismatch hardware spans')
    elif cmd.engine == Engine.COMP and op == 13 and (flags & 256):
        if len(cmd.payload) != 12:
            raise ValueError(f'OP13 MAC8 requires 12 payload words, got {len(cmd.payload)}')
        _, _, rows, cols, a, b, c, a_s, c_s, b_s, acc, acc_s = cmd.payload
        c_bf16 = bool(flags & 2)
        mul = bool(flags & 4)
        a_bf16 = bool(flags & 8)
        b_bf16 = bool(flags & 16)
        scalar_b = bool(flags & 32)
        acc_bf16 = bool(flags & 512)
        max_cols = 65535 if allow_v9_large else 512
        if not mul or scalar_b or b_s != 0 or rows <= 0 or cols <= 0 or cols > max_cols or (cols % 8) != 0:
            raise ValueError(f'OP13 MAC8 invalid flags/geometry rows={rows} cols={cols} b_s={b_s} flags={flags:#x}')
        if not acc_bf16 and (not a_bf16 or not b_bf16 or c_bf16 or ((not allow_v9_large) and rows <= 1)):
            raise ValueError('OP13 MAC8 FP32-Acc mode requires a_bf16=1, b_bf16=1, c_bf16=0, rows>1')
        a_row = align((2 if a_bf16 else 4) * cols, 16)
        b_row = align((2 if b_bf16 else 4) * cols, 16)
        c_row = align((2 if c_bf16 else 4) * cols, 16)
        acc_row = align((2 if acc_bf16 else 4) * cols, 16)
        if any(v % 16 != 0 for v in (a, b, c, acc, a_s, c_s, acc_s)):
            raise ValueError('OP13 MAC8 unaligned base/stride')
        if a_s < a_row or c_s < c_row:
            raise ValueError('OP13 MAC8 a_stride/c_stride smaller than row width')
        if not ((acc_bf16 and (rows == 1 or acc_s == 0)) or acc_s >= acc_row):
            raise ValueError(f'OP13 MAC8 invalid acc_stride={acc_s} for acc_row={acc_row} acc_bf16={acc_bf16}')
        grp = 'X1' if (flags & 1) else 'X0'
        a_end = a + (rows - 1) * a_s + a_row
        b_end = b + b_row
        acc_end = acc + (0 if (acc_bf16 and acc_s == 0) else (rows - 1) * acc_s) + acc_row
        c_end = c + (rows - 1) * c_s + c_row
        if max(a_end, b_end, acc_end, c_end) > CAPACITY[grp]:
            raise ValueError('OP13 MAC8 SRAM capacity exceeded')
        if (c < a_end and a < c_end) or (c < b_end and b < c_end) or (c < acc_end and acc < c_end):
            raise ValueError('OP13 MAC8 output aliases an input operand')
        exp_reads = (Span(grp, a, a_end), Span(grp, b, b_end), Span(grp, acc, acc_end))
        exp_writes = (Span(grp, c, c_end),)
        if cmd.reads != exp_reads or cmd.writes != exp_writes:
            raise ValueError('OP13 MAC8 TileCommand reads/writes mismatch hardware spans')


def rev7_activation(
    name: str,
    *,
    group: str,
    mode: int,
    rows: int,
    length: int,
    x: int,
    y: int,
    x_stride: int,
    y_stride: int,
    bf16_in: bool,
    bf16_out: bool,
    after: tuple[str, ...] = (),
    allow_v9_large: bool = False,
) -> TileCommand:
    """Emit a `hardware/v7` OP14 activation record (`mode in {0,1,2,5}`, `flags[5]` BF16-in)."""
    if group not in ('X0', 'X1') or mode not in (0, 1, 2, 5):
        raise ValueError(f'Invalid rev7 OP14 group={group!r} mode={mode}')
    x_row = align((2 if bf16_in else 4) * length, 16)
    y_row = align((2 if bf16_out else 4) * length, 16)
    x_end = x + (rows - 1) * x_stride + x_row
    y_end = y + (rows - 1) * y_stride + y_row
    flags = int(group == 'X1') | (int(bf16_out) << 1) | (mode << 2) | (int(bf16_in) << 5)
    cmd = TileCommand(
        name=name,
        engine=Engine.COMP,
        payload=(14, flags, rows, length, x, 0, y, x_stride, y_stride),
        reads=(Span(group, x, x_end),),
        writes=(Span(group, y, y_end),),
        after=after,
    )
    validate_v7_command(cmd, allow_v9_large=allow_v9_large)
    return cmd


def rev7_fused_affine(
    name: str,
    *,
    group: str,
    rows: int,
    columns: int,
    a: int,
    b: int,
    acc: int,
    c: int,
    a_stride: int,
    c_stride: int,
    acc_stride: int,
    a_bf16: bool,
    b_bf16: bool,
    acc_bf16: bool,
    c_bf16: bool,
    after: tuple[str, ...] = (),
    allow_v9_large: bool = False,
) -> TileCommand:
    """Emit a `hardware/v7` OP13 Fused 3-Op Affine / MAC8 record (`flags[8]=1`, `flags[9]=acc_bf16`)."""
    if group not in ('X0', 'X1'):
        raise ValueError(f'Invalid rev7 OP13 MAC8 group={group!r}')
    a_row = align((2 if a_bf16 else 4) * columns, 16)
    b_row = align((2 if b_bf16 else 4) * columns, 16)
    acc_row = align((2 if acc_bf16 else 4) * columns, 16)
    c_row = align((2 if c_bf16 else 4) * columns, 16)
    a_end = a + (rows - 1) * a_stride + a_row
    b_end = b + b_row
    acc_end = acc + (0 if (acc_bf16 and acc_stride == 0) else (rows - 1) * acc_stride) + acc_row
    c_end = c + (rows - 1) * c_stride + c_row
    flags = (
        int(group == 'X1')
        | (int(c_bf16) << 1)
        | (1 << 2)  # multiply=1 required for MAC8
        | (int(a_bf16) << 3)
        | (int(b_bf16) << 4)
        | (1 << 8)  # cmd_mac=1
        | (int(acc_bf16) << 9)  # cmd_acc_bf16
    )
    cmd = TileCommand(
        name=name,
        engine=Engine.COMP,
        payload=(13, flags, rows, columns, a, b, c, a_stride, c_stride, 0, acc, acc_stride),
        reads=(Span(group, a, a_end), Span(group, b, b_end), Span(group, acc, acc_end)),
        writes=(Span(group, c, c_end),),
        after=after,
    )
    validate_v7_command(cmd, allow_v9_large=allow_v9_large)
    return cmd


@dataclass(frozen=True)
class V7ActivationOp:
    """`hardware/v7` native 4-lane OP14 activation (`mode=5` Sigmoid or `flags[5]=1` BF16-in)."""

    inputs: tuple[str]
    output: Tensor
    mode: str
    bf16_in: bool
    bf16_out: bool


def lower_v7_activation(
    op: V7ActivationOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    hw_profile: str = 'opennpu_v1',
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    rows, cols = op.output.shape
    mode_id = V7_ACT_MODE_MAP[op.mode]
    in_rb = align((2 if op.bf16_in else 4) * cols, 16)
    out_rb = align((2 if op.bf16_out else 4) * cols, 16)
    storage.require(src_val, rows, in_rb)
    dst = storage.allocate(rows, out_rb)

    # On matrix/v10, OP14 is always stripped & lowered to OP21 VSTREAM (no legacy 12288-elem cap!).
    is_v9_op21 = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    max_el_rows = rows if is_v9_op21 else max(1, 12288 // cols)
    max_sram_rows = max(1, (min(CAPACITY['X0'], CAPACITY['X1']) - 64) // (in_rb + out_rb))
    max_strip = min(rows, max_el_rows, max_sram_rows)
    if overlap and rows >= 2:
        strip_rows = min(max_strip, (rows + 1) // 2)
    else:
        strip_rows = max_strip

    slabs = [(r0, min(strip_rows, rows - r0)) for r0 in range(0, rows, strip_rows)]
    x_sram = 0
    y_sram = align(strip_rows * in_rb, 64)
    peak_x = y_sram + strip_rows * out_rb
    assert peak_x <= min(CAPACITY['X0'], CAPACITY['X1'])

    tag = op.output.name
    commands: list[TileCommand] = []
    pending_store = None
    for s_idx, (r0, cnt) in enumerate(slabs):
        g = f'X{s_idx % 2}' if (overlap and len(slabs) >= 2) else 'X0'
        st = f'{tag}.s{s_idx}'
        if cnt == 1 or src_val.pitch == in_rb:
            commands.append(dma_transfer(
                f'{st}.ld', group=g, sram=x_sram, ddr=src_val.address + r0 * src_val.pitch, size=cnt * in_rb,
            ))
        else:
            commands.append(dma_rows(
                f'{st}.ld', group=g, sram=x_sram, ddr=src_val.address + r0 * src_val.pitch,
                rows=cnt, row_bytes=in_rb, sram_pitch=in_rb, ddr_pitch=src_val.pitch,
            ))
        commands.append(rev7_activation(
            f'{st}.act', group=g, mode=mode_id, rows=cnt, length=cols,
            x=x_sram, y=y_sram, x_stride=in_rb, y_stride=out_rb,
            bf16_in=op.bf16_in, bf16_out=op.bf16_out, allow_v9_large=is_v9_op21,
        ))
        store_cmd = dma_transfer(
            f'{st}.st', group=g, sram=y_sram, ddr=dst.address + r0 * dst.pitch, size=cnt * out_rb, store=True,
        )
        if overlap and len(slabs) >= 2:
            if pending_store is not None:
                commands.append(pending_store)
            pending_store = store_cmd
        else:
            commands.append(store_cmd)
    if pending_store is not None:
        commands.append(pending_store)

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, dst, dict(
        isa_extension=f'v7_op14_mode{mode_id}_bf16in{int(op.bf16_in)}_bf16out{int(op.bf16_out)}',
        mode=op.mode, bf16_in=op.bf16_in, bf16_out=op.bf16_out,
        slabs=len(slabs), peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


@dataclass(frozen=True)
class V7FusedAffineOp:
    """`hardware/v7` Fused 3-Op Affine `C = A * B + Acc` via single OP13 `flags[8..9]` command.

    inputs: `(a_name, b_name, acc_name)` where:
      - `a`: `[rows, cols]` (`bf16` or `fp32`)
      - `b`: `[1, cols]` broadcast vector (`bf16` or `fp32`)
      - `acc`: `[1, cols]` broadcast (`bcast_acc=True`, `acc_bf16=True`) or `[rows, cols]` 2D (`bcast_acc=False`)
    """

    inputs: tuple[str, str, str]
    output: Tensor
    a_bf16: bool
    b_bf16: bool
    acc_bf16: bool
    c_bf16: bool
    bcast_acc: bool
    post_act: str | None = None
    nhwc_groupnorm_groups: int = 0
    nhwc_groupnorm_eps_bits: int = 0


# Exact 256-entry minimax PWL LUT for `device_vpu_sfu8_bram.sv` `OP_RSQRT` (`device_fast_rsqrt_lut.svh`, Q23 `c0[24:0], c1[15:0]`)
_N2_VPU_SFU_RSQRT_LUT: tuple[int, ...] = (
    0x1000000fe82, 0x0ff014ffb91, 0x0fe05bff8ae, 0x0fd0d11f5da, 0x0fc1738f312, 0x0fb2427f059, 0x0fa33cfedac, 0x0f94624eb0b,
    0x0f85b19e877, 0x0f772a3e5ef, 0x0f68cb4e373, 0x0f5a942e102, 0x0f4c841de9c, 0x0f3e9a5dc41, 0x0f30d65d9f1, 0x0f23375d7aa,
    0x0f15bcbd56e, 0x0f0865ed33c, 0x0efb323d113, 0x0eee210cef4, 0x0ee131dccde, 0x0ed4640cad0, 0x0ec7b70c8cc, 0x0ebb2a5c6cf,
    0x0eaebd6c4dc, 0x0ea26fbc2f0, 0x0e9640cc10c, 0x0e8a300bf30, 0x0e7e3d0bd5c, 0x0e72675bb8f, 0x0e66ae6b9c9, 0x0e5b11db80b,
    0x0e4f913b653, 0x0e442c0b4a2, 0x0e38e1eb2f8, 0x0e2db27b154, 0x0e229d3afb7, 0x0e17a1cae20, 0x0e0cbfdac8f, 0x0e01f6eab04,
    0x0df746ba97f, 0x0decaeca7ff, 0x0de22eda686, 0x0dd7c68a511, 0x0dcd757a3a2, 0x0dc33b5a239, 0x0db917da0d4, 0x0daf0a99f75,
    0x0da51349e1a, 0x0d9b31a9cc5, 0x0d916569b74, 0x0d87ae29a28, 0x0d7e0ba98e0, 0x0d747da979d, 0x0d6b03d965f, 0x0d619df9525,
    0x0d584ba93ef, 0x0d4f0cc92bd, 0x0d45e0f918f, 0x0d3cc819065, 0x0d33c1b8f40, 0x0d2acdc8e1e, 0x0d21ebf8d00, 0x0d191bf8be5,
    0x0d105da8acf, 0x0d07b0c89bb, 0x0cff15188ac, 0x0cf68a587a0, 0x0cee1068697, 0x0ce5a6f8592, 0x0cdd4dd8490, 0x0cd504e8391,
    0x0ccccbd8295, 0x0cc4a28819d, 0x0cbc88c80a7, 0x0cb47e57fb5, 0x0cac8307ec5, 0x0ca496c7dd9, 0x0c9cb937cef, 0x0c94ea57c08,
    0x0c8d29d7b24, 0x0c857797a42, 0x0c7dd377964, 0x0c763d47887, 0x0c6eb4d77ae, 0x0c6739f76d7, 0x0c5fcc87602, 0x0c586c67530,
    0x0c511967461, 0x0c49d357393, 0x0c429a272c9, 0x0c3b6da7200, 0x0c344da713a, 0x0c2d3a07076, 0x0c2632b6fb4, 0x0c1f3776ef4,
    0x0c184836e36, 0x0c1164d6d7b, 0x0c0a8d26cc2, 0x0c03c116c0a, 0x0bfd0076b55, 0x0bf64b26aa1, 0x0befa1169f0, 0x0be90216940,
    0x0be26e06893, 0x0bdbe4e67e7, 0x0bd5667673d, 0x0bcef2a6695, 0x0bc889565ef, 0x0bc22a7654a, 0x0bbbd5d64a7, 0x0bb58b66406,
    0x0baf4b06366, 0x0ba914a62c8, 0x0ba2e82622c, 0x0b9cc566191, 0x0b96ac560f8, 0x0b909cc6061, 0x0b8a96c5fcb, 0x0b849a15f36,
    0x0b7ea6b5ea3, 0x0b78bc75e12, 0x0b72db65d82, 0x0b6d0345cf3, 0x0b673415c66, 0x0b616db5bda, 0x0b5bb015b50, 0x0b55fb15ac7,
    0x0b504d2b3f7, 0x0b450dbb1e3, 0x0b39ef9afd8, 0x0b2ef22add8, 0x0b2414babe1, 0x0b1956aa9f3, 0x0b0eb78a80f, 0x0b04369a634,
    0x0af9d36a461, 0x0aef8d6a297, 0x0ae5640a0d5, 0x0adb56c9f1b, 0x0ad16519d69, 0x0ac78e99bbe, 0x0abdd2c9a1b, 0x0ab43119880,
    0x0aaaa9296eb, 0x0aa13a7955d, 0x0a97e4a93d7, 0x0a8ea749256, 0x0a8581e90dd, 0x0a7c7428f69, 0x0a737d98dfc, 0x0a6a9de8c95,
    0x0a61d498b33, 0x0a5921789d7, 0x0a508408881, 0x0a47fbe8731, 0x0a3f88e85e6, 0x0a372a984a0, 0x0a2ee09835f, 0x0a26aab8223,
    0x0a1e88880ec, 0x0a1679c7fba, 0x0a0e7e27e8d, 0x0a069557d64, 0x09febf27c40, 0x09f6fb27b20, 0x09ef4927a04, 0x09e7a8e78ed,
    0x09e01a177da, 0x09d89c876cb, 0x09d12fd75c0, 0x09c9d3e74b8, 0x09c288673b5, 0x09bb4d172b5, 0x09b421c71b9, 0x09ad06370c1,
    0x09a5fa36fcc, 0x099efd76eda, 0x09980fd6dec, 0x09913116d01, 0x098a6106c1a, 0x09839f76b35, 0x097cec26a54, 0x097646e6976,
    0x096faf9689b, 0x096925e67c2, 0x0962a9c66ed, 0x095c3af661a, 0x0955d95654b, 0x094f84a647e, 0x09493cd63b3, 0x094301a62ec,
    0x093cd2e6227, 0x0936b076164, 0x09309a360a4, 0x092a8ff5fe7, 0x09249195f2b, 0x091e9ee5e73, 0x0918b7b5dbc, 0x0912dbf5d08,
    0x090d0b85c56, 0x09074625ba6, 0x09018bc5af9, 0x08fbdc35a4d, 0x08f637659a4, 0x08f09d258fd, 0x08eb0d65857, 0x08e587f57b4,
    0x08e00cb5713, 0x08da9b85673, 0x08d534555d6, 0x08cfd70553a, 0x08ca83654a0, 0x08c53965408, 0x08bff8e5372, 0x08bac1c52dd,
    0x08b593f524b, 0x08b06f451b9, 0x08ab53b512a, 0x08a6411509c, 0x08a13755010, 0x089c3654f85, 0x08973e04efc, 0x08924e34e75,
    0x088d66f4def, 0x08888804d6a, 0x0883b164ce7, 0x087ee2f4c65, 0x087a1ca4be5, 0x08755e54b66, 0x0870a7f4ae9, 0x086bf964a6d,
    0x086752a49f2, 0x0862b384978, 0x085e1c04900, 0x08598c04889, 0x08550374814, 0x0850823479f, 0x084c084472c, 0x084795846ba,
    0x084329e4649, 0x083ec5545da, 0x083a67b456b, 0x083611044fe, 0x0831c134491, 0x082d7814426, 0x082935b43bc, 0x0824f9f4353,
    0x0820c4c42eb, 0x081c9614284, 0x08186dc421f, 0x08144be41ba, 0x08103044156, 0x080c1ae40f3, 0x08080bb4091, 0x080402a4030,
)


def _vpu_sfu_rsqrt_exact_u32(x_u32: int) -> int:
    """0-ULP bit-exact model of `device_vpu_sfu8_bram.sv` `OP_RSQRT` (lines 96-112, 195-215, 260-265, 291-294, 310-364)."""
    x = int(x_u32) & 0xFFFFFFFF
    sign = (x >> 31) & 1
    mag = x & 0x7FFFFFFF
    if mag > 0x7F800000 or (sign and mag != 0):
        return 0x7FC00000
    if mag == 0:
        return (sign << 31) | 0x7F800000
    if mag == 0x7F800000:
        return 0
    exp_raw = (x >> 23) & 0xFF
    if exp_raw != 0:
        p = exp_raw - 127
        m = x & 0x7FFFFF
    else:
        frac = x & 0x7FFFFF
        lead = frac.bit_length() - 1
        p = lead - 149
        m = (frac << (23 - lead)) & 0x7FFFFF
    par = p & 1
    half_e = (p - par) >> 1
    idx = (par << 7) | ((m >> 16) & 0x7F)
    d = (m >> 4) & 0xFFF
    ent = _N2_VPU_SFU_RSQRT_LUT[idx]
    c0 = (ent >> 16) & 0x1FFFFFF
    c1 = ent & 0xFFFF
    pwl = (c0 - ((c1 * d) >> 12)) & 0x1FFFFFF
    mc = (pwl >> 24) & 1
    bexp = (127 if mc else 126) - half_e
    mant = ((pwl >> 1) if mc else pwl) & 0x7FFFFF
    return ((bexp & 0xFF) << 23) | mant


def _dgn_tiles(n_pix: int, c_ch: int) -> list[tuple[int, int]]:
    """Shared deterministic balanced tile partitioning for Direct NHWC GroupNorm (`cnt >= 2` for all `n_pix >= 2`)."""
    rb = 4 * c_ch
    off = 0
    for _ in range(7):
        off = align(off + rb, 64)
    s_hdr_end = off
    cap_x = CAPACITY['X0']
    max_tile_rows = (cap_x - s_hdr_end - 192) // (2 * rb)
    if max_tile_rows < 3:
        raise ValueError(f'Direct NHWC GroupNorm requires max_tile_rows >= 3 in X0, got {max_tile_rows}')
    if n_pix <= 1:
        return [(0, n_pix)] if n_pix == 1 else []
    num_t = (n_pix + max_tile_rows - 1) // max_tile_rows
    # Genuinely balanced quotient/remainder partition (design R4-P1-01): since `max_tile_rows >= 3`,
    # every chunk for `n_pix >= 2` satisfies `2 <= cnt <= max_tile_rows` (no singleton `[M, ..., M, 1]` tile!).
    base, rem = divmod(n_pix, num_t)
    tiles: list[tuple[int, int]] = []
    r0 = 0
    for i in range(num_t):
        cnt = base + (1 if i < rem else 0)
        tiles.append((r0, cnt))
        r0 += cnt
    return tiles


def eval_direct_nhwc_groupnorm_exact(
    x_u32: np.ndarray,
    gamma_u32: np.ndarray,
    beta_u32: np.ndarray,
    *,
    groups: int,
    eps_bits: int,
) -> np.ndarray:
    """1:1 0-ULP hardware-exact reference matching fast 2-pass centered IEEE-FP32 `_lower_direct_nhwc_groupnorm`.

    Reproduces the exact Pass-1 vertical FP32 reduction (including 8-way unrolled row tree sum for
    `C == 8` first tiles with `cnt % 8 == 0`), `k2a`/`k2b` `OP_VSWAP_NEG` pair-swap + balanced tree
    group reduction, Pass-2 reverse-tile centered variance `(x + neg_mu)^2` reduction, 0-ULP bit-exact
    `device_vpu_sfu8_bram.sv` `OP_RSQRT(var + eps)`, and two-rounding unfused `VCHAIN_A_FMA` affine output.
    """
    x_f = np.ascontiguousarray(x_u32, dtype='<u4').view('<f4')
    g_f = np.ascontiguousarray(gamma_u32, dtype='<u4').view('<f4').reshape(1, -1)
    b_f = np.ascontiguousarray(beta_u32, dtype='<u4').view('<f4').reshape(1, -1)
    n_pix, c_ch = x_f.shape
    cpg = c_ch // groups
    tiles = _dgn_tiles(n_pix, c_ch)
    eps_f = np.array([eps_bits], dtype='<u4').view('<f4')[0]
    n_tot = float(n_pix * cpg)
    neg_inv_n_f = np.float32(-1.0 / n_tot)
    pos_inv_n_f = np.float32(1.0 / n_tot)
    rb = 4 * c_ch
    off = 0
    for _ in range(7):
        off = align(off + rb, 64)
    tile_rows = max((cnt for _, cnt in tiles), default=1)
    s_out_e = align(off + tile_rows * rb, 64)
    use_r8_p2 = (c_ch == 8) and (align(s_out_e + tile_rows * rb, 64) + tile_rows * rb <= CAPACITY['X0'])

    def _fp32_vert_sum(mat: np.ndarray, tile_order: list[tuple[int, int]], *, allow_r8: bool) -> np.ndarray:
        if n_pix == 1:
            return mat[0].astype(np.float32, copy=True)
        s = np.zeros(c_ch, dtype=np.float32)
        for step_i, (r0, cnt) in enumerate(tile_order):
            if allow_r8 and c_ch == 8 and step_i == 0 and cnt >= 8 and (cnt % 8 == 0):
                acc = np.zeros((8, 8), dtype=np.float32)
                for rb_i in range(0, cnt, 8):
                    for lane_r in range(8):
                        acc[lane_r] = np.float32(acc[lane_r] + mat[r0 + rb_i + lane_r])
                v01 = np.float32(acc[0] + acc[1])
                v23 = np.float32(acc[2] + acc[3])
                v45 = np.float32(acc[4] + acc[5])
                v67 = np.float32(acc[6] + acc[7])
                s = np.float32(np.float32(v01 + v23) + np.float32(v45 + v67))
            else:
                for r in range(r0, r0 + cnt):
                    s = np.float32(s + mat[r])
        return s

    def _fp32_grp_reduce(s_vec: np.ndarray) -> np.ndarray:
        gs_out = np.zeros(groups, dtype=np.float32)
        for g in range(groups):
            gh = s_vec[g * cpg:(g + 1) * cpg]
            if cpg >= 16:
                v = np.zeros(8, dtype=np.float32)
                for vi in range(cpg // 8):
                    v = np.float32(v + gh[vi * 8:(vi + 1) * 8])
            elif cpg == 8:
                v = gh.copy()
            else:  # cpg == 4
                v = np.zeros(8, dtype=np.float32)
                v[:4] = gh
            p1 = np.float32(v[1] + v[0])
            p3 = np.float32(v[3] + v[2])
            if cpg == 4:
                gs_out[g] = np.float32(p1 + p3)
            else:
                p5 = np.float32(v[5] + v[4])
                p7 = np.float32(v[7] + v[6])
                gs_out[g] = np.float32(np.float32(p1 + p3) + np.float32(p5 + p7))
        return gs_out

    # Pass 1: Mean `neg_mu = -mean(x)`
    s_x = _fp32_vert_sum(x_f, tiles, allow_r8=True)
    gs_m = _fp32_grp_reduce(s_x)
    neg_mu = np.zeros(c_ch, dtype=np.float32)
    for g in range(groups):
        neg_mu[g * cpg:(g + 1) * cpg] = np.float32(gs_m[g] * neg_inv_n_f)

    # Pass 2: Centered variance (reverse tile order matching hardware bounce)
    d_mat = np.float32(x_f + neg_mu.reshape(1, -1))
    sq_mat = np.float32(d_mat * d_mat)
    s_v = _fp32_vert_sum(sq_mat, list(reversed(tiles)), allow_r8=use_r8_p2)
    gvs = _fp32_grp_reduce(s_v)
    rstd = np.zeros(c_ch, dtype=np.float32)
    for g in range(groups):
        var_g = np.float32(gvs[g] * pos_inv_n_f)
        denom = np.float32(var_g + eps_f)
        denom_u32 = int(np.array([denom], dtype='<f4').view('<u4')[0])
        rstd_u32 = _vpu_sfu_rsqrt_exact_u32(denom_u32)
        rstd_g = np.array([rstd_u32], dtype='<u4').view('<f4')[0]
        rstd[g * cpg:(g + 1) * cpg] = rstd_g

    # Pass 3: Centered normalize + two-rounding unfused `VCHAIN_A_FMA` affine
    x_hat = np.float32(d_mat * rstd.reshape(1, -1))
    y = np.float32(np.float32(x_hat * g_f) + b_f)
    return np.ascontiguousarray(y, dtype='<f4').view('<u4')


def _lower_direct_nhwc_groupnorm(
    op: V7FusedAffineOp,
    *,
    x_val: DDRValue,
    gamma_val: DDRValue,
    beta_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Fast 2-Pass Centered Pure-FP32 Direct NHWC GroupNorm (`0` transposes, `0` BF16 rounding, IMEM64-safe).

    Computes standard PyTorch-aligned 2-pass centered variance `Var = mean((x - mu)^2)` completely
    eliminating 1-pass `E[x^2] - E[x]^2` catastrophic cancellation AND anchor-outlier drift, while
    running 10-30x faster than Double-Float via 8-way/4-way dual-issue pipelined vertical FP32
    accumulation (`blk_v = 8` for `C % 64 == 0`, 8-row unrolled `k1_vsum_r8_zero` for `C == 8`),
    in-place Pass-2 variance reduction (keeping `s_x` resident across passes), fused `k2b` reduction +
    broadcast (`<= 20` words via zero-bubble `loop 1`), and `VSTREAM II=1` centering/normalization/affine.
    """
    import hashlib
    from opennpu.isa.contract import (
        OP21_AUX_DTYPE_META_VALID,
        make_op20_command,
        make_op21_command,
    )
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_ADD,
        VCHAIN_A_BYPASS,
        VCHAIN_A_FMA,
        VCHAIN_B_BYPASS,
        VCHAIN_B_MUL_S2,
        VCHAIN_B_SQR,
        VCHAIN_C_BYPASS,
        VCHAIN_S0_VLD0,
        VCHAIN_RB_S0,
        VCHAIN_S1_RB,
        VCHAIN_S1_VLD1,
        VCHAIN_S2_NONE,
        VCHAIN_S2_VLD2,
        VCHAIN_VST_FP32_CFG,
        VPU_HW_SFU_RSQRT,
        VPUHardwareAssembler,
        schedule_vpu_2wide_dual_issue,
    )

    n_pix, c_ch = op.output.shape
    groups = int(op.nhwc_groupnorm_groups)
    eps_bits = int(op.nhwc_groupnorm_eps_bits)
    if groups < 1 or c_ch % 8 != 0 or c_ch > 2048 or c_ch % groups != 0:
        raise ValueError(f'Direct NHWC GroupNorm requires C%8==0, C<=2048, G>=1, C%G==0; got C={c_ch}, G={groups}')
    cpg = c_ch // groups
    if not ((cpg % 8 == 0 and cpg <= 256) or cpg == 4):
        raise ValueError(f'Direct NHWC GroupNorm unsupported cpg={cpg} (G={groups}, C={c_ch})')

    rb = 4 * c_ch
    storage.require(x_val, n_pix, rb)
    storage.require(gamma_val, 1, rb)
    storage.require(beta_val, 1, rb)
    dst = storage.allocate(n_pix, rb)

    # Fixed X0 header buffers (7 * rb bytes, all 64B-aligned)
    s_zero = 0
    s_gamma = align(s_zero + rb, 64)
    s_beta = align(s_gamma + rb, 64)
    s_psum = align(s_beta + rb, 64)
    s_grp_hi = align(s_psum + rb, 64)
    s_neg_mu = align(s_grp_hi + rb, 64)
    s_rstd = align(s_neg_mu + rb, 64)
    s_hdr_end = align(s_rstd + rb, 64)

    tiles = _dgn_tiles(n_pix, c_ch)
    tile_rows = max(cnt for _, cnt in tiles)
    cap_x = CAPACITY['X0']
    s_x = s_hdr_end
    s_out = align(s_x + tile_rows * rb, 64)
    scratch = align(s_out + tile_rows * rb, 64)
    batch_variance = (c_ch in (8, 16, 32) and tiles[-1][1] % 8 == 0
                      and scratch + tile_rows * rb <= cap_x)
    sum_scratch = scratch if batch_variance else -1
    peak_x = (sum_scratch + tile_rows * rb) if batch_variance else (s_out + tile_rows * rb)
    if peak_x > cap_x:
        raise ValueError(f'Direct NHWC GroupNorm peak X0 {peak_x} > {cap_x}')

    def _place_imem(tag_k: str, words: tuple[int, ...]) -> tuple[int, int, int]:
        words, _ = schedule_vpu_2wide_dual_issue(words, any2_pipes=False)
        if len(words) > 64:
            raise ValueError(f'Direct NHWC GroupNorm kernel {tag_k} ({len(words)} words) exceeds IMEM64')
        raw = b''.join(struct.pack('<Q', int(w)) for w in words)
        ddr = int(storage.place(raw + bytes((-len(raw)) % 16)))
        kh = int.from_bytes(hashlib.sha256(tag_k.encode() + raw).digest()[:4], 'little') or 1
        return ddr, len(words), kh

    # K1: Pipelined vertical FP32 sum over `cnt >= 2` rows in `blk_v` (8/4/2/1) 8-lane vector strips
    # (36/20/12/8 words, dual-issue pipelined, reads all `cnt` rows before storing row 0 -> safe in-place!)
    blk_v = 8 if (c_ch % 64 == 0) else (4 if (c_ch % 32 == 0) else (2 if (c_ch % 16 == 0) else 1))
    blk_c = 8 * blk_v
    blk_rb = 4 * blk_c
    k1_imem: tuple[int, int, int] | None = None
    k1_r8_imem: tuple[int, int, int] | None = None
    if n_pix >= 2:
        a1 = VPUHardwareAssembler()
        for b in range(blk_v):
            a1.vld(b, 1, bf16=False)
        a1.loop_begin(0, 1)
        if blk_v == 8:
            a1.vld(8, 0, bf16=False)
            a1.vld(9, 0, bf16=False)
            a1.vld(10, 0, bf16=False)
            for b in range(5):
                a1.vld(11 + b, 0, bf16=False)
                a1.vadd(b, b, 8 + b)
            for b in range(5, 8):
                a1.vadd(b, b, 8 + b)
        elif blk_v == 4:
            a1.vld(4, 0, bf16=False)
            a1.vld(5, 0, bf16=False)
            a1.vld(6, 0, bf16=False)
            a1.vld(7, 0, bf16=False)
            a1.vadd(0, 0, 4)
            a1.vadd(1, 1, 5)
            a1.vadd(2, 2, 6)
            a1.vadd(3, 3, 7)
        elif blk_v == 2:
            a1.vld(2, 0, bf16=False)
            a1.vld(3, 0, bf16=False)
            a1.vadd(0, 0, 2)
            a1.vadd(1, 1, 3)
        else:
            a1.vld(1, 0, bf16=False)
            a1.vadd(0, 0, 1)
        a1.loop_end(0)
        a1.aset_base(3, 0)
        for b in range(blk_v):
            a1.vst(3, b, bf16=False)
        a1.halt()
        k1_imem = _place_imem(f'v10_dgn_fp32_vsum_{blk_v}:', tuple(a1.code))

        # K1_r8_zero: 8-row unrolled dual-issue vertical FP32 sum for `C == 8`, first tile (`cnt % 8 == 0`, 37 words!)
        if c_ch == 8 and any((cnt >= 8 and cnt % 8 == 0) for _, cnt in (tiles[0], tiles[-1])):
            a1r = VPUHardwareAssembler()
            a1r.smovi(15, 0.0)
            for b in range(8):
                a1r.vmov(b, 15, from_scalar=True)
            a1r.loop_begin(0, 1)
            a1r.vld(8, 0, bf16=False)
            a1r.vld(9, 0, bf16=False)
            a1r.vld(10, 0, bf16=False)
            for b in range(5):
                a1r.vld(11 + b, 0, bf16=False)
                a1r.vadd(b, b, 8 + b)
            for b in range(5, 8):
                a1r.vadd(b, b, 8 + b)
            a1r.loop_end(0)
            a1r.vadd(0, 0, 1)
            a1r.vadd(2, 2, 3)
            a1r.vadd(4, 4, 5)
            a1r.vadd(6, 6, 7)
            a1r.vadd(0, 0, 2)
            a1r.vadd(4, 4, 6)
            a1r.vadd(0, 0, 4)
            a1r.aset_base(3, 0)
            a1r.vst(3, 0, bf16=False)
            a1r.halt()
            k1_r8_imem = _place_imem('v10_dgn_fp32_vsum_r8z:', tuple(a1r.code))

    # For narrow contiguous tiles, load several complete rows per trip.
    # Independent vector loads overlap adds without changing channel sums.
    vectors = c_ch // 8
    batch = max(1, 8 // vectors)
    sum_batch = None
    if vectors in (2, 4) and (tiles[0][1] % batch == 0 or batch_variance):
        a = VPUHardwareAssembler()
        a.smovi(15, 0.)
        for b in range(vectors):
            a.vmov(b, 15, from_scalar=True)
        a.loop_begin(0, 1)
        for b in range(8):
            a.vld(8 + b, 0, bf16=False)
        for b in range(8):
            a.vadd(b % vectors, b % vectors, 8 + b)
        a.loop_end(0)
        a.aset_base(3, 0)
        for b in range(vectors):
            a.vst(3, b, bf16=False)
        a.halt()
        sum_batch = _place_imem('vsum_batch:', tuple(a.code))

    # K2_var_vsum: Fused Pass-2 centered variance accumulation `acc = RN32(RN32((x + neg_mu)^2) + acc)`
    # (`s_x + prev + s_neg_mu -> s_out`, ZERO `s_out` tile writes, ZERO OP21 span aliasing, 10/16/28 words!)
    blk_v2 = 4 if (c_ch % 32 == 0) else (2 if (c_ch % 16 == 0) else 1)
    blk_c2 = 8 * blk_v2
    blk_rb2 = 4 * blk_c2
    k2_var_imem: tuple[int, int, int] | None = None
    if n_pix >= 2:
        a2v = VPUHardwareAssembler()
        for b in range(blk_v2):
            a2v.vld(b, 1, bf16=False)
        for b in range(blk_v2):
            a2v.vld(blk_v2 + b, 2, bf16=False)
        a2v.loop_begin(0, 1)
        if blk_v2 == 4:
            a2v.vld(8, 0, bf16=False)
            a2v.vld(9, 0, bf16=False)
            a2v.vld(10, 0, bf16=False)
            a2v.vadd(8, 8, 4)
            a2v.vld(11, 0, bf16=False)
            a2v.vadd(9, 9, 5)
            a2v.vadd(10, 10, 6)
            a2v.vadd(11, 11, 7)
            a2v.vfma(0, 8, 8, 0)
            a2v.vfma(1, 9, 9, 1)
            a2v.vfma(2, 10, 10, 2)
            a2v.vfma(3, 11, 11, 3)
        elif blk_v2 == 2:
            a2v.vld(4, 0, bf16=False)
            a2v.vld(5, 0, bf16=False)
            a2v.vadd(4, 4, 2)
            a2v.vadd(5, 5, 3)
            a2v.vfma(0, 4, 4, 0)
            a2v.vfma(1, 5, 5, 1)
        else:
            a2v.vld(2, 0, bf16=False)
            a2v.vadd(2, 2, 1)
            a2v.vfma(0, 2, 2, 0)
        a2v.loop_end(0)
        a2v.aset_base(3, 0)
        for b in range(blk_v2):
            a2v.vst(3, b, bf16=False)
        a2v.halt()
        k2_var_imem = _place_imem(f'v10_dgn_fp32_varvsum_{blk_v2}:', tuple(a2v.code))

    # K_copy: 1-row FP32 copy `[1, C]` (used across multi-tile boundaries, 3 words)
    ac = VPUHardwareAssembler()
    ac.vchain_cfg(stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0, sink_vst=VCHAIN_VST_FP32_CFG)
    ac.vchain_run(agu_dst=3, src0=0)
    ac.halt()
    kc_imem = _place_imem('v10_dgn_copy1:', tuple(ac.code))

    # K2a: Multi-vector per-group FP32 reduction (`cpg >= 16`, 10 words -> 1st vector of each group slot)
    k2a_imem: tuple[int, int, int] | None = None
    if cpg >= 16:
        a2a = VPUHardwareAssembler()
        a2a.smovi(15, 0.0)
        a2a.loop_begin(0, 1)
        a2a.vmov(0, 15, from_scalar=True)
        a2a.loop_begin(1, 1)
        a2a.vld(1, 0, bf16=False)
        a2a.vadd(0, 0, 1)
        a2a.loop_end(1, no_reset=True)
        a2a.vst(3, 0, bf16=False)
        a2a.loop_end(0)
        a2a.halt()
        k2a_imem = _place_imem('v10_dgn_fp32_k2a:', tuple(a2a.code))

    # K2b_mu_bcast & K2b_rstd_bcast: Fused intra-vector `OP_VSWAP_NEG` tree reduce + scale/rsqrt + broadcast (`<= 20` words!)
    def _build_k2b_bcast(is_rstd: bool) -> tuple[int, int, int]:
        ab = VPUHardwareAssembler()
        ab.loop_begin(0, 1)
        ab.vld(0, 0, bf16=False)
        ab.vswap_neg(1, 0)
        ab.vadd(0, 0, 1)
        if cpg == 4:
            ab.vext_s(2, 0, lane=1)
            ab.vext_s(3, 0, lane=3)
            ab.sadd(2, 2, 3)
        else:
            ab.vext_s(2, 0, lane=1)
            ab.vext_s(3, 0, lane=3)
            ab.vext_s(4, 0, lane=5)
            ab.vext_s(5, 0, lane=7)
            ab.sadd(2, 2, 3)
            ab.sadd(4, 4, 5)
            ab.sadd(2, 2, 4)
        ab.smul(2, 2, 0)
        if is_rstd:
            ab.sadd(2, 2, 1)
            ab.ssfu(2, 2, VPU_HW_SFU_RSQRT)
        ab.vmov(0, 2, from_scalar=True)
        if cpg >= 16:
            ab.loop_begin(1, 1)
            ab.vst(3, 0, bf16=False)
            ab.loop_end(1, no_reset=True)
        else:
            ab.vst(3, 0, bf16=False)
        ab.loop_end(0)
        ab.halt()
        mode_s = 'rstd' if is_rstd else 'mu'
        cpg_tag = 'loop' if cpg >= 16 else str(cpg)
        return _place_imem(f'v10_dgn_fp32_k2b_{mode_s}_{cpg_tag}:', tuple(ab.code))

    k2b_mu_imem = _build_k2b_bcast(is_rstd=False)
    k2b_rstd_imem = _build_k2b_bcast(is_rstd=True)

    # K3: Centered `(x + neg_mu)^2` over `[cnt, C]` FP32 -> `s_out` (VSTREAM II=1, 5 words)
    a3 = VPUHardwareAssembler()
    a3.vchain_cfg(
        stage_a=VCHAIN_A_ADD, stage_b=VCHAIN_B_SQR, stage_c=VCHAIN_C_BYPASS,
        s0_src=VCHAIN_S0_VLD0, s1_src=VCHAIN_S1_VLD1, s2_src=VCHAIN_S2_NONE,
        sink_vst=VCHAIN_VST_FP32_CFG,
    )
    a3.vchain_run(agu_dst=3, src0=0, src1=1, vec_count=tiles[-1][1] * vectors, use_imm_cnt=True)
    a3.halt()
    k3_imem = _place_imem('v10_dgn_subsqr:', tuple(a3.code))

    def final_pass(affine: bool, count: int):
        # A dense tile needs only one stream. Cache the first broadcast
        # row in the row buffer and wrap the second on the other port.
        a = VPUHardwareAssembler()
        a.vchain_cfg(stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0, tap_rb=VCHAIN_RB_S0)
        a.vchain_run(agu_dst=3, src0=1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_FMA if affine else VCHAIN_A_ADD,
            stage_b=VCHAIN_B_BYPASS if affine else VCHAIN_B_MUL_S2,
            s0_src=VCHAIN_S0_VLD0, s1_src=VCHAIN_S1_RB, s2_src=VCHAIN_S2_VLD2,
            sink_vst=VCHAIN_VST_FP32_CFG,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=2, vec_count=count * vectors, use_imm_cnt=True)
        a.halt()
        return _place_imem('v10_dgn_affine:' if affine else 'v10_dgn_norm:', tuple(a.code))

    # The balanced tiler produces at most two distinct vector counts.
    passes = {n: (final_pass(False, n), final_pass(True, n)) for n in sorted({n for _, n in tiles})}
    zero_ddr = int(storage.place(bytes(rb)))
    n_tot = float(n_pix * cpg)
    neg_inv_n_bits = struct.unpack('<I', struct.pack('<f', -1.0 / n_tot))[0]
    pos_inv_n_bits = struct.unpack('<I', struct.pack('<f', 1.0 / n_tot))[0]
    grp_st = 4 * cpg

    tag = op.output.name
    grp = 'X0'
    cmds: list[TileCommand] = []
    op20_seq = 0

    def _emit_op20(imem_info: tuple[int, int, int], label: str) -> str:
        nonlocal op20_seq
        op20_seq += 1
        nm = f'{tag}.ld_{label}_{op20_seq}'
        ddr, nw, kh = imem_info
        cmds.append(make_op20_command(
            nm, ddr_src_byte=ddr, imem_dst_word=0, num_words=nw,
            kernel_hash32=kh, hp4_burst=True, invalidate_tag=False,
        ))
        return nm

    def _load_tile_x(t_idx: int, label: str) -> None:
        r0, cnt = tiles[t_idx]
        if x_val.pitch == rb or cnt == 1:
            cmds.append(dma_transfer(
                f'{tag}.{label}.ldx', group=grp, sram=s_x,
                ddr=x_val.address + r0 * x_val.pitch, size=cnt * rb,
            ))
        else:
            cmds.append(dma_rows(
                f'{tag}.{label}.ldx', group=grp, sram=s_x,
                ddr=x_val.address + r0 * x_val.pitch,
                rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=x_val.pitch,
            ))

    def _emit_fp32_vert_sum_tile(
        src_addr: int, dst_addr: int, prev_addr: int, cnt: int, is_first: bool, label: str,
    ) -> int:
        if is_first and cnt % batch == 0 and (sum_batch or k1_r8_imem):
            info = sum_batch or k1_r8_imem
            ld_k1r = _emit_op20(info, f'k1r8_{label}')
            cmds.append(make_op21_command(
                f'{tag}.{label}.sum_r8', x_group=grp, start_pc=0,
                imem_words=info[1], kernel_hash32=info[2],
                rows=cnt // batch, cols=64,
                reads=(Span(grp, src_addr, src_addr + cnt * rb),),
                writes=(Span(grp, dst_addr, dst_addr + cnt * rb),),
                in_row_stride_bytes=256, out_row_stride_bytes=256,
                bf16_in=False, bf16_out=False,
                kernel_kind='CUSTOM', aux_meta=OP21_AUX_DTYPE_META_VALID,
                after=(ld_k1r,),
            ))
            return dst_addr
        assert k1_imem is not None and cnt >= 2
        for ch_off in range(0, rb, blk_rb):
            ld_k1 = _emit_op20(k1_imem, f'k1_{label}_{ch_off}')
            cmds.append(make_op21_command(
                f'{tag}.{label}.sum_{ch_off}', x_group=grp, start_pc=0,
                imem_words=k1_imem[1], kernel_hash32=k1_imem[2],
                rows=cnt, cols=blk_c,
                reads=(
                    Span(grp, src_addr + ch_off, src_addr + (cnt - 1) * rb + ch_off + blk_rb),
                    Span(grp, prev_addr + ch_off, prev_addr + ch_off + blk_rb),
                ),
                writes=(Span(grp, dst_addr + ch_off, dst_addr + (cnt - 1) * rb + ch_off + blk_rb),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False, in1_broadcast_row=True,
                kernel_kind='CUSTOM', aux_meta=OP21_AUX_DTYPE_META_VALID,
                after=(ld_k1,),
            ))
        return dst_addr

    def _emit_fp32_grp_reduce_bcast(
        sum_addr: int,
        out_addr: int,
        k2b_info: tuple[int, int, int],
        *,
        scalar0_bits: int,
        scalar1_bits: int,
        label: str,
    ) -> None:
        in_2b = sum_addr
        if cpg >= 16:
            assert k2a_imem is not None
            ld_2a = _emit_op20(k2a_imem, f'k2a_{label}')
            cmds.append(make_op21_command(
                f'{tag}.{label}.k2a', x_group=grp, start_pc=0,
                imem_words=k2a_imem[1], kernel_hash32=k2a_imem[2],
                rows=groups, cols=cpg,
                reads=(Span(grp, sum_addr, sum_addr + rb),),
                writes=(Span(grp, s_grp_hi, s_grp_hi + rb),),
                in_row_stride_bytes=grp_st, out_row_stride_bytes=grp_st,
                bf16_in=False, bf16_out=False,
                kernel_kind='CUSTOM', aux_meta=OP21_AUX_DTYPE_META_VALID,
                after=(ld_2a,),
            ))
            in_2b = s_grp_hi
        ld_2b = _emit_op20(k2b_info, f'k2b_{label}')
        cmds.append(make_op21_command(
            f'{tag}.{label}.k2b', x_group=grp, start_pc=0,
            imem_words=k2b_info[1], kernel_hash32=k2b_info[2],
            rows=groups, cols=cpg,
            reads=(Span(grp, in_2b, in_2b + rb),),
            writes=(Span(grp, out_addr, out_addr + rb),),
            in_row_stride_bytes=grp_st, out_row_stride_bytes=grp_st,
            scalar0_f32_bits=scalar0_bits, scalar1_f32_bits=scalar1_bits,
            bf16_in=False, bf16_out=False,
            kernel_kind='CUSTOM', aux_meta=OP21_AUX_DTYPE_META_VALID,
            after=(ld_2b,),
        ))

    # Initial header loads (once per GroupNorm op)
    cmds.append(dma_transfer(f'{tag}.ld_zero', group=grp, sram=s_zero, ddr=zero_ddr, size=rb))
    if cpg >= 16:
        cmds.append(dma_transfer(f'{tag}.ld_grphi_z', group=grp, sram=s_grp_hi, ddr=zero_ddr, size=rb))
    cmds.append(dma_transfer(f'{tag}.ld_gamma', group=grp, sram=s_gamma, ddr=gamma_val.address, size=rb))
    cmds.append(dma_transfer(f'{tag}.ld_beta', group=grp, sram=s_beta, ddr=beta_val.address, size=rb))

    # --- Pass 1: Vertical FP32 sum of raw `x` across tiles (0 -> T-1) ---
    resident_tile = -1
    sum_addr = s_x
    for step_i, t_idx in enumerate(range(len(tiles))):
        _, cnt = tiles[t_idx]
        if resident_tile != t_idx:
            _load_tile_x(t_idx, f'p1t{t_idx}')
            resident_tile = t_idx
        if n_pix == 1:
            sum_addr = s_x
            break
        prev_addr = s_zero if step_i == 0 else s_psum
        sum_addr = _emit_fp32_vert_sum_tile(
            s_x, s_out, prev_addr, cnt, step_i == 0, f'p1t{t_idx}',
        )
        if step_i + 1 < len(tiles):
            ld_kc = _emit_op20(kc_imem, f'kc_p1_{step_i}')
            cmds.append(make_op21_command(
                f'{tag}.p1t{t_idx}.cp', x_group=grp, start_pc=0, imem_words=kc_imem[1], kernel_hash32=kc_imem[2],
                rows=1, cols=c_ch,
                reads=(Span(grp, sum_addr, sum_addr + rb),),
                writes=(Span(grp, s_psum, s_psum + rb),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False,
                kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                after=(ld_kc,),
            ))

    # --- Step 1b: Group FP32 reduction -> `neg_mu = sum * (-1/N)` broadcast ---
    _emit_fp32_grp_reduce_bcast(
        sum_addr, s_neg_mu, k2b_mu_imem,
        scalar0_bits=neg_inv_n_bits, scalar1_bits=0, label='mu',
    )

    def _emit_fp32_var_vsum_tile(
        src_addr: int, dst_addr: int, prev_addr: int, cnt: int, label: str,
    ) -> int:
        assert k2_var_imem is not None and cnt >= 2
        for ch_off in range(0, rb, blk_rb2):
            ld_k2v = _emit_op20(k2_var_imem, f'k2v_{label}_{ch_off}')
            cmds.append(make_op21_command(
                f'{tag}.{label}.vsum_{ch_off}', x_group=grp, start_pc=0,
                imem_words=k2_var_imem[1], kernel_hash32=k2_var_imem[2],
                rows=cnt, cols=blk_c2,
                reads=(
                    Span(grp, src_addr + ch_off, src_addr + (cnt - 1) * rb + ch_off + blk_rb2),
                    Span(grp, prev_addr + ch_off, prev_addr + ch_off + blk_rb2),
                    Span(grp, s_neg_mu + ch_off, s_neg_mu + ch_off + blk_rb2),
                ),
                writes=(Span(grp, dst_addr + ch_off, dst_addr + (cnt - 1) * rb + ch_off + blk_rb2),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False, in1_broadcast_row=True, in2_broadcast_row=True,
                kernel_kind='CUSTOM', aux_meta=OP21_AUX_DTYPE_META_VALID,
                after=(ld_k2v,),
            ))
        return dst_addr

    # --- Pass 2: Fused centered `(x + neg_mu)^2` vertical FP32 sum (reverse tile order, keeps `s_x` resident!) ---
    vsum_addr = s_out
    for step_i, t_idx in enumerate(reversed(range(len(tiles)))):
        _, cnt = tiles[t_idx]
        if resident_tile != t_idx:
            _load_tile_x(t_idx, f'p2t{t_idx}')
            resident_tile = t_idx
        if n_pix == 1:
            ld_k3 = _emit_op20(k3_imem, f'k3_p2_{step_i}')
            cmds.append(make_op21_command(
                f'{tag}.p2t{t_idx}.sq', x_group=grp, start_pc=0,
                imem_words=k3_imem[1], kernel_hash32=k3_imem[2],
                rows=1, cols=c_ch,
                reads=(Span(grp, s_x, s_x + rb), Span(grp, s_neg_mu, s_neg_mu + rb)),
                writes=(Span(grp, s_out, s_out + rb),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False, in1_broadcast_row=True,
                kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                after=(ld_k3,),
            ))
            vsum_addr = s_out
            break
        if batch_variance and step_i == 0:
            ld_k3 = _emit_op20(k3_imem, f'k3_p2_{step_i}')
            cmds.append(make_op21_command(
                f'{tag}.p2t{t_idx}.sq', x_group=grp, start_pc=0,
                imem_words=k3_imem[1], kernel_hash32=k3_imem[2],
                rows=cnt, cols=c_ch,
                reads=(Span(grp, s_x, s_x + cnt * rb), Span(grp, s_neg_mu, s_neg_mu + rb)),
                writes=(Span(grp, s_out, s_out + cnt * rb),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False, in1_broadcast_row=True,
                kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                after=(ld_k3,),
            ))
            vsum_addr = _emit_fp32_vert_sum_tile(
                s_out, sum_scratch, s_zero, cnt, True, f'p2t{t_idx}',
            )
        else:
            prev_addr = s_zero if step_i == 0 else s_psum
            vsum_addr = _emit_fp32_var_vsum_tile(
                s_x, s_out, prev_addr, cnt, f'p2t{t_idx}',
            )
        if step_i + 1 < len(tiles):
            ld_kc = _emit_op20(kc_imem, f'kc_p2_{step_i}')
            cmds.append(make_op21_command(
                f'{tag}.p2t{t_idx}.cp', x_group=grp, start_pc=0, imem_words=kc_imem[1], kernel_hash32=kc_imem[2],
                rows=1, cols=c_ch,
                reads=(Span(grp, vsum_addr, vsum_addr + rb),),
                writes=(Span(grp, s_psum, s_psum + rb),),
                in_row_stride_bytes=rb, out_row_stride_bytes=rb,
                bf16_in=False, bf16_out=False,
                kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                after=(ld_kc,),
            ))

    # --- Step 2b: Group FP32 variance reduction -> `rstd = rsqrt(var + eps)` broadcast ---
    _emit_fp32_grp_reduce_bcast(
        vsum_addr, s_rstd, k2b_rstd_imem,
        scalar0_bits=pos_inv_n_bits, scalar1_bits=eps_bits, label='var',
    )

    # --- Pass 3: Centered `y = ((x + neg_mu) * rstd) * gamma + beta` (`s_x -> s_out -> s_x`, tile 0 resident!) ---
    for step_i, t_idx in enumerate(range(len(tiles))):
        r0, cnt = tiles[t_idx]
        if resident_tile != t_idx:
            _load_tile_x(t_idx, f'p3t{t_idx}')
            resident_tile = t_idx
        k4a_imem, k4b_imem = passes[cnt]
        ld_k4a = _emit_op20(k4a_imem, f'k4a_p3_{step_i}')
        cmds.append(make_op21_command(
            f'{tag}.p3t{t_idx}.norm', x_group=grp, start_pc=0,
            imem_words=k4a_imem[1], kernel_hash32=k4a_imem[2],
            rows=cnt, cols=c_ch,
            reads=(
                Span(grp, s_x, s_x + cnt * rb),
                Span(grp, s_neg_mu, s_neg_mu + rb),
                Span(grp, s_rstd, s_rstd + rb),
            ),
            writes=(Span(grp, s_out, s_out + cnt * rb),),
            in_row_stride_bytes=rb, out_row_stride_bytes=rb,
            bf16_in=False, bf16_out=False, in1_broadcast_row=True, in2_broadcast_row=True,
            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
            after=(ld_k4a,),
        ))
        ld_k4b = _emit_op20(k4b_imem, f'k4b_p3_{step_i}')
        cmds.append(make_op21_command(
            f'{tag}.p3t{t_idx}.out', x_group=grp, start_pc=0,
            imem_words=k4b_imem[1], kernel_hash32=k4b_imem[2],
            rows=cnt, cols=c_ch,
            reads=(
                Span(grp, s_out, s_out + cnt * rb),
                Span(grp, s_gamma, s_gamma + rb),
                Span(grp, s_beta, s_beta + rb),
            ),
            writes=(Span(grp, s_x, s_x + cnt * rb),),
            in_row_stride_bytes=rb, out_row_stride_bytes=rb,
            bf16_in=False, bf16_out=False, in1_broadcast_row=True, in2_broadcast_row=True,
            kernel_kind='CUSTOM', aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
            after=(ld_k4b,),
        ))
        resident_tile = -1
        if dst.pitch == rb:
            cmds.append(dma_transfer(
                f'{tag}.p3t{t_idx}.st', group=grp, sram=s_x,
                ddr=dst.address + r0 * dst.pitch, size=cnt * rb, store=True,
            ))
        else:
            cmds.append(dma_rows(
                f'{tag}.p3t{t_idx}.st', group=grp, sram=s_x,
                ddr=dst.address + r0 * dst.pitch,
                rows=cnt, row_bytes=rb, sram_pitch=rb, ddr_pitch=dst.pitch, store=True,
            ))

    pages = _pack_pages(cmds, page_limit=page_limit, overlap=False)
    return pages, dst, dict(
        mode='direct_nhwc_groupnorm_fp32', n_pix=n_pix, channels=c_ch, groups=groups, cpg=cpg,
        tiles=len(tiles), peak_x_bytes=peak_x, commands=len(cmds), pages=len(pages),
    )


def eval_v7_fused_affine(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    acc_arr: np.ndarray,
    *,
    a_bf16: bool,
    b_bf16: bool,
    acc_bf16: bool,
    c_bf16: bool,
) -> np.ndarray:
    """Bit-exact 0-ULP reference matching `hardware/v7` `device_comp_mac8` (unfused FP32 mul then add)."""
    a_u32 = (np.ascontiguousarray(a_arr, dtype='<u2').astype('<u4') << 16) if a_bf16 else np.ascontiguousarray(a_arr, dtype='<u4')
    b_u32 = (np.ascontiguousarray(b_arr, dtype='<u2').astype('<u4') << 16) if b_bf16 else np.ascontiguousarray(b_arr, dtype='<u4')
    acc_u32 = (np.ascontiguousarray(acc_arr, dtype='<u2').astype('<u4') << 16) if acc_bf16 else np.ascontiguousarray(acc_arr, dtype='<u4')
    if b_u32.shape[0] == 1 and a_u32.shape[0] > 1:
        b_u32 = np.broadcast_to(b_u32, a_u32.shape)
    if acc_u32.shape[0] == 1 and a_u32.shape[0] > 1:
        acc_u32 = np.broadcast_to(acc_u32, a_u32.shape)
    prod = fp32_binary_bits(a_u32, b_u32, operation='mul')
    res = fp32_binary_bits(prod, acc_u32, operation='add')
    if c_bf16:
        return _fp32_array_to_bf16_u16(res.view('<f4'))
    return res


def lower_v7_fused_affine(
    op: V7FusedAffineOp,
    *,
    a_val: DDRValue,
    b_val: DDRValue,
    acc_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    hw_profile: str = 'opennpu_v1',
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    if getattr(op, 'nhwc_groupnorm_groups', 0) > 0:
        return _lower_direct_nhwc_groupnorm(
            op, x_val=a_val, gamma_val=b_val, beta_val=acc_val,
            storage=storage, page_limit=page_limit,
        )
    rows, cols = op.output.shape
    if cols % 8 != 0 or cols <= 0:
        raise ValueError(f'V7FusedAffineOp requires cols % 8 == 0, got {cols}')
    is_v9_op21 = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    has_post_act = bool(op.post_act is not None)
    if has_post_act and not is_v9_op21:
        raise ValueError('V7FusedAffineOp post_act requires matrix/stream OP21 VPU lowering')
    a_eb = 2 if op.a_bf16 else 4
    b_eb = 2 if op.b_bf16 else 4
    acc_eb = 2 if op.acc_bf16 else 4
    c_eb = 2 if op.c_bf16 else 4
    a_rb, b_rb, acc_rb, c_rb = cols * a_eb, cols * b_eb, cols * acc_eb, cols * c_eb
    mid_rb = (4 * cols) if has_post_act else 0
    storage.require(a_val, rows, a_rb)
    storage.require(b_val, 1, b_rb)
    storage.require(acc_val, 1 if op.bcast_acc else rows, acc_rb)
    dst = storage.allocate(rows, c_rb)

    # On matrix/v10 OP21, VSTREAM handles up to 4096 cols directly without 512-col MAC8 chunking!
    col_lim = 4096 if is_v9_op21 else 512
    col_chunks = [(c0, min(col_lim, cols - c0)) for c0 in range(0, cols, col_lim)]
    per_row_sram = a_rb + (0 if op.bcast_acc else acc_rb) + mid_rb + c_rb
    fixed_sram = align(b_rb, 64) + (align(acc_rb, 64) if op.bcast_acc else 0)
    # Reserve full-FP32 final-row headroom (`4 * cols`) for OP21 flags[17] AGU3 endpoint bounds check!
    tail_guard = max(320, 4 * cols + 256)
    max_slab = max(1, (min(CAPACITY['X0'], CAPACITY['X1']) - fixed_sram - tail_guard) // per_row_sram)
    max_slab = min(rows, max_slab)
    if overlap and rows >= 4:
        # With post_act, 4-way X0/X1 ping-pong hides DMA behind VPU when rows >= 128
        target_div = 4 if (has_post_act and rows >= 128 and max_slab >= 32) else 2
        slab_rows = min(max_slab, (rows + target_div - 1) // target_div)
    elif overlap and rows >= 2 and op.acc_bf16:
        slab_rows = min(max_slab, (rows + 1) // 2)
    else:
        slab_rows = max_slab
    # FP32-Acc mode (`acc_bf16=False`) requires rows > 1 on EVERY slab!
    if not op.acc_bf16 and rows > 1:
        if slab_rows < 2:
            slab_rows = min(rows, 2)
        if rows % slab_rows == 1:
            slab_rows = rows if rows <= max_slab else max(2, slab_rows - 1)

    slabs: list[tuple[int, int]] = []
    r_cur = 0
    while r_cur < rows:
        cnt = min(slab_rows, rows - r_cur)
        if not op.acc_bf16 and rows - (r_cur + cnt) == 1 and cnt + 1 <= max_slab:
            cnt += 1
        slabs.append((r_cur, cnt))
        r_cur += cnt

    b_off = 0
    acc_bcast_off = align(b_off + b_rb, 64)
    a_off = align(acc_bcast_off + (acc_rb if op.bcast_acc else 0), 64)
    max_cnt = max(cnt for _, cnt in slabs)
    acc_2d_off = align(a_off + max_cnt * a_rb, 64)
    mid_off = align(acc_2d_off + (0 if op.bcast_acc else max_cnt * acc_rb), 64)
    c_off = align(mid_off + (max_cnt * mid_rb if has_post_act else 0), 64)
    peak_x = c_off + max_cnt * c_rb
    assert peak_x <= min(CAPACITY['X0'], CAPACITY['X1'])

    tag = op.output.name
    commands: list[TileCommand] = []
    active_groups = ('X0', 'X1') if (overlap and len(slabs) >= 2) else ('X0',)
    for g in active_groups:
        commands.append(dma_transfer(f'{tag}.{g}.bld', group=g, sram=b_off, ddr=b_val.address, size=b_rb))
        if op.bcast_acc:
            commands.append(dma_transfer(f'{tag}.{g}.accld', group=g, sram=acc_bcast_off, ddr=acc_val.address, size=acc_rb))

    act_mode_id = V7_ACT_MODE_MAP[op.post_act] if has_post_act else -1
    pending_store = None
    for s_idx, (r0, cnt) in enumerate(slabs):
        g = f'X{s_idx % 2}' if (overlap and len(slabs) >= 2) else 'X0'
        st = f'{tag}.s{s_idx}'
        if cnt == 1 or a_val.pitch == a_rb:
            commands.append(dma_transfer(
                f'{st}.ald', group=g, sram=a_off, ddr=a_val.address + r0 * a_val.pitch, size=cnt * a_rb,
            ))
        else:
            commands.append(dma_rows(
                f'{st}.ald', group=g, sram=a_off, ddr=a_val.address + r0 * a_val.pitch,
                rows=cnt, row_bytes=a_rb, sram_pitch=a_rb, ddr_pitch=a_val.pitch,
            ))
        if not op.bcast_acc:
            if cnt == 1 or acc_val.pitch == acc_rb:
                commands.append(dma_transfer(
                    f'{st}.accld', group=g, sram=acc_2d_off, ddr=acc_val.address + r0 * acc_val.pitch, size=cnt * acc_rb,
                ))
            else:
                commands.append(dma_rows(
                    f'{st}.accld', group=g, sram=acc_2d_off, ddr=acc_val.address + r0 * acc_val.pitch,
                    rows=cnt, row_bytes=acc_rb, sram_pitch=acc_rb, ddr_pitch=acc_val.pitch,
                ))
        for ci, (c0, c_w) in enumerate(col_chunks):
            acc_base = (acc_bcast_off if op.bcast_acc else acc_2d_off) + c0 * acc_eb
            if has_post_act:
                commands.append(rev7_fused_affine(
                    f'{st}.c{ci}.mac', group=g, rows=cnt, columns=c_w,
                    a=a_off + c0 * a_eb, b=b_off + c0 * b_eb, acc=acc_base, c=mid_off + c0 * 4,
                    a_stride=a_rb, c_stride=mid_rb, acc_stride=(0 if op.bcast_acc else acc_rb),
                    a_bf16=op.a_bf16, b_bf16=op.b_bf16, acc_bf16=op.acc_bf16, c_bf16=False,
                    allow_v9_large=True,
                ))
                commands.append(rev7_activation(
                    f'{st}.c{ci}.act', group=g, mode=act_mode_id, rows=cnt, length=c_w,
                    x=mid_off + c0 * 4, y=c_off + c0 * c_eb, x_stride=mid_rb, y_stride=c_rb,
                    bf16_in=False, bf16_out=op.c_bf16, allow_v9_large=True,
                ))
            else:
                commands.append(rev7_fused_affine(
                    f'{st}.c{ci}.mac', group=g, rows=cnt, columns=c_w,
                    a=a_off + c0 * a_eb, b=b_off + c0 * b_eb, acc=acc_base, c=c_off + c0 * c_eb,
                    a_stride=a_rb, c_stride=c_rb, acc_stride=(0 if op.bcast_acc else acc_rb),
                    a_bf16=op.a_bf16, b_bf16=op.b_bf16, acc_bf16=op.acc_bf16, c_bf16=op.c_bf16,
                    allow_v9_large=is_v9_op21,
                ))
        store_cmd = dma_transfer(
            f'{st}.st', group=g, sram=c_off, ddr=dst.address + r0 * dst.pitch, size=cnt * c_rb, store=True,
        )
        if overlap and len(slabs) >= 2:
            if pending_store is not None:
                commands.append(pending_store)
            pending_store = store_cmd
        else:
            commands.append(store_cmd)
    if pending_store is not None:
        commands.append(pending_store)

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, dst, dict(
        isa_extension='v7_op13_fused_affine_mac8',
        bcast_acc=op.bcast_acc, acc_bf16=op.acc_bf16, c_bf16=op.c_bf16,
        col_chunks=len(col_chunks), slabs=len(slabs),
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


# ==============================================================================
# 16. hardware/v8 OP4 flags[7]=1 4D Sliding-Window / Zero-Pad / Coalesced Load
# ==============================================================================


def validate_v8_window_command(cmd: TileCommand) -> None:
    """Strict bidirectional RTL contract validator for `hardware/v8` `OP4 flags[7]=1` 4D Window DMA.

    Matches `core_grouped_record_check.sv` L184-188, `core_group_hp4_dma.sv` L63-68,
    and `device_hp4_window_ctrl.sv` bit-for-bit!
    """
    p = cmd.payload
    if cmd.engine != Engine.DMA or len(p) != 14 or p[0] != 4:
        raise ValueError(f'{cmd.name}: expected 14-word DMA OP4 command, got engine={cmd.engine} len={len(p)}')
    flags = p[1]
    if (flags & 128) == 0:
        raise ValueError(f'{cmd.name}: v8 4D window OP4 requires flags[7]=1, got {flags:#x}')
    if flags & ~0x383:
        raise ValueError(f'{cmd.name}: v8 4D window OP4 has unsupported flags bits {flags:#x}')
    coalesce = bool(flags & 256)
    pad_en = bool(flags & 512)
    if coalesce and pad_en:
        raise ValueError(f'{cmd.name}: v8 4D window OP4 cannot set both coalesce (flags[8]) and pad_en (flags[9])')
    grp = GROUPS[flags & 3]
    src = p[2]
    dst = p[3]
    strip_b = p[4]
    kh = p[5] & 0xFFFF
    out_w = (p[5] >> 16) & 0xFFFF
    ky_ddr = p[6]
    ky_sram = p[7]
    ox_ddr = p[8]
    ox_sram = p[9]
    out_h = p[10] & 0xFFFF
    in_h = (p[10] >> 16) & 0xFFFF
    oy_ddr = p[11] & 0xFFFFF
    stride_h = (p[11] >> 20) & 0xFF
    pad_top = (p[11] >> 28) & 0xF
    oy_sram = p[12]
    pad_cfg = p[13]

    if strip_b == 0 or strip_b >= 65536 or kh == 0 or out_w == 0 or out_h == 0:
        raise ValueError(
            f'{cmd.name}: invalid 4D window geometry strip_b={strip_b} kh={kh} out_w={out_w} out_h={out_h}'
        )
    if (src | dst | strip_b | ky_ddr | ky_sram | ox_ddr | ox_sram | oy_ddr | oy_sram) & 0xF:
        raise ValueError(f'{cmd.name}: all 4D window addresses and strides must be 16B aligned')
    for lbl, val in (('ky_ddr', ky_ddr), ('ky_sram', ky_sram), ('ox_ddr', ox_ddr),
                     ('ox_sram', ox_sram), ('oy_ddr', oy_ddr), ('oy_sram', oy_sram)):
        if val >= (1 << 20):
            raise ValueError(f'{cmd.name}: {lbl}={val} exceeds 20-bit hardware pitch limit')
    if src >= 0x80000000 or dst >= CAPACITY[grp]:
        raise ValueError(f'{cmd.name}: src={src:#x} or dst={dst:#x} out of aperture')
    max_sram_end = dst + (out_h - 1) * oy_sram + (out_w - 1) * ox_sram + (kh - 1) * ky_sram + strip_b
    if max_sram_end > CAPACITY[grp]:
        raise ValueError(f'{cmd.name}: SRAM footprint end {max_sram_end} exceeds {grp} capacity {CAPACITY[grp]}')
    if pad_en:
        in_w_w = pad_cfg & 0xFFF
        sw_w = (pad_cfg >> 12) & 0xFF
        pl_w = (pad_cfg >> 20) & 0x3F
        r_cols = (pad_cfg >> 26) & 0x3F
        strip_w = strip_b // 16
        if in_h == 0 or stride_h == 0 or in_w_w == 0 or sw_w == 0 or pad_top > 15 or r_cols > 63:
            raise ValueError(
                f'{cmd.name}: invalid pad_cfg in_h={in_h} stride_h={stride_h} in_w_w={in_w_w} sw_w={sw_w} pad_top={pad_top}'
            )
        # REPORT_002 D1 defense-in-depth: forbid pad_left_words > strip_words (prevents 16b left-pad underflow)
        if pl_w > strip_w:
            raise ValueError(
                f'{cmd.name}: 4D window pad_left_words={pl_w} > strip_words={strip_w} forbidden (REPORT_002 D1 guard)'
            )
        max_ddr_end = src + (in_h - 1) * ky_ddr + in_w_w * 16
    elif coalesce:
        max_ddr_end = src + (out_h - 1) * oy_ddr + (kh - 1) * ky_ddr + out_w * strip_b
    else:
        max_ddr_end = src + (out_h - 1) * oy_ddr + (kh - 1) * ky_ddr + (out_w - 1) * ox_ddr + strip_b
    if max_ddr_end > 0x80000000:
        raise ValueError(f'{cmd.name}: DDR footprint end {max_ddr_end:#x} exceeds 2GB aperture')


def rev8_window_load(
    name: str,
    *,
    group: str,
    src_byte: int,
    dst_byte: int,
    strip_bytes: int,
    kh: int,
    out_w: int,
    out_h: int,
    ky_ddr: int,
    ky_sram: int,
    ox_ddr: int,
    ox_sram: int,
    oy_ddr: int,
    oy_sram: int,
    coalesce: bool = False,
    pad_en: bool = False,
    in_h: int = 0,
    stride_h: int = 1,
    pad_top: int = 0,
    in_w_w: int = 0,
    sw_w: int = 0,
    pl_w: int = 0,
    r_cols: int = 0,
    after: tuple[str, ...] = (),
) -> TileCommand:
    """Emit a validated `hardware/v8` `OP4 flags[7]=1` 4D Sliding-Window / Zero-Pad / Coalesced Load."""
    if group not in GROUPS:
        raise ValueError(f'Invalid v8 window target group={group!r}')
    if not (1 <= kh <= 65535 and 1 <= out_w <= 65535 and 1 <= out_h <= 65535 and 0 <= in_h <= 65535):
        raise ValueError(f'{name}: 4D window dim out of 16-bit range kh={kh} out_w={out_w} out_h={out_h} in_h={in_h}')
    if not (0 <= pad_top <= 15 and 0 <= stride_h <= 255 and 0 <= oy_ddr < (1 << 20)):
        raise ValueError(f'{name}: 4D window pad_top={pad_top} stride_h={stride_h} oy_ddr={oy_ddr} out of hardware range')
    if pad_en and not (1 <= in_w_w <= 4095 and 1 <= sw_w <= 255 and 0 <= pl_w <= 63 and 0 <= r_cols <= 63):
        raise ValueError(f'{name}: 4D window pad_cfg fields out of range in_w_w={in_w_w} sw_w={sw_w} pl_w={pl_w} r_cols={r_cols}')
    flags = GROUPS.index(group) | (1 << 7) | (int(coalesce) << 8) | (int(pad_en) << 9)
    w5 = ((out_w & 0xFFFF) << 16) | (kh & 0xFFFF)
    w10 = ((in_h & 0xFFFF) << 16) | (out_h & 0xFFFF)
    w11 = ((pad_top & 0xF) << 28) | ((stride_h & 0xFF) << 20) | (oy_ddr & 0xFFFFF)
    pad_cfg = (
        (in_w_w & 0xFFF)
        | ((sw_w & 0xFF) << 12)
        | ((pl_w & 0x3F) << 20)
        | ((r_cols & 0x3F) << 26)
    ) if pad_en else 0
    payload = (
        4, flags, src_byte, dst_byte, strip_bytes, w5,
        ky_ddr, ky_sram, ox_ddr, ox_sram, w10, w11, oy_sram, pad_cfg,
    )
    if pad_en:
        ddr_end = src_byte + max(1, in_h - 1) * ky_ddr + max(16, in_w_w * 16) if in_h > 1 else src_byte + max(16, in_w_w * 16)
    elif coalesce:
        ddr_end = src_byte + (out_h - 1) * oy_ddr + (kh - 1) * ky_ddr + out_w * strip_bytes
    else:
        ddr_end = src_byte + (out_h - 1) * oy_ddr + (kh - 1) * ky_ddr + (out_w - 1) * ox_ddr + strip_bytes
    sram_end = dst_byte + (out_h - 1) * oy_sram + (out_w - 1) * ox_sram + (kh - 1) * ky_sram + strip_bytes
    cmd = TileCommand(
        name=name,
        engine=Engine.DMA,
        payload=payload,
        reads=(Span('DDR', src_byte, ddr_end),),
        writes=(Span(group, dst_byte, sram_end),),
        after=after,
    )
    validate_v8_window_command(cmd)
    return cmd


def can_use_v8_window_conv2d(
    *,
    input_hw: tuple[int, int],
    kernel: tuple[int, int],
    stride: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int, int, int],
    ci_phys: int,
    co_phys: int,
    max_k: int = 4096,
) -> bool:
    """Return True iff general Conv2D cleanly fits `hardware/v8` `OP4 flags[7]=1` 4D Window hardware."""
    ih, iw = input_hw
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    pt, pl, pb, pr = padding
    if kh * kw <= 1 or ci_phys % 8 != 0 or co_phys % 16 != 0:
        return False
    oh, ow = conv_geometry(input_hw, kernel, stride, dilation, padding)
    k_phys = align(kh * kw * ci_phys, 32)
    if k_phys > max_k:
        return False
    strip_b = kw * ci_phys * 2
    if strip_b <= 0 or strip_b >= 65536 or strip_b % 16 != 0:
        return False
    ky_ddr = iw * ci_phys * 2 * dh
    ox_ddr = sw * ci_phys * 2
    oy_ddr = sh * iw * ci_phys * 2
    ox_sram = 2 * k_phys
    if max(ky_ddr, ox_ddr, oy_ddr, ox_sram, strip_b) >= (1 << 20):
        return False
    if any(padding):
        if dilation != (1, 1):
            return False
        in_w_w = (iw * ci_phys * 2) // 16
        sw_w = ox_ddr // 16
        pl_w = (pl * ci_phys * 2) // 16
        strip_w = strip_b // 16
        r_cols = sum(1 for ox in range(ow) if (ox * sw_w + strip_w) > (pl_w + in_w_w))
        if (
            pt > 15 or sh > 255 or in_w_w == 0 or in_w_w > 4095
            or sw_w == 0 or sw_w > 255 or pl_w > 63 or pl_w > strip_w or pl > kw or r_cols > 63
        ):
            return False
    else:
        if dw != 1:
            return False
    # Check 1 output row fits SRAM + W panel
    panel_limit = min(co_phys, (min(CAPACITY['W0'], CAPACITY['W1']) // (32 * k_phys)) * 16)
    if panel_limit < 16:
        return False
    m_min = align(ow, 8)
    min_x = align(m_min * 2 * k_phys, 64) + align(m_min * 4 * 16, 64) * 2 + 64 * 2
    return min_x <= min(CAPACITY['X0'], CAPACITY['X1'])


def _pack_paired_b_panel_fast(w_u16: np.ndarray, col0: int, width: int, k_phys: int) -> bytes:
    """Vectorized bit-exact paired-B weight packer matching `graph_ir._packed_weight`."""
    co, k_raw = w_u16.shape
    sub = np.zeros((width, k_phys), dtype='<u2')
    valid_c = min(width, co - col0)
    sub[:valid_c, :k_raw] = w_u16[col0:col0 + valid_c, :]
    return np.ascontiguousarray(
        sub.reshape(width // 16, 16, k_phys // 2, 2).transpose(2, 0, 3, 1),
        dtype='<u2',
    ).tobytes()


@dataclass(frozen=True)
class V8WindowConv2DOp:
    """`hardware/v8` general Conv2D lowered via `OP4 flags[7]=1` 4D Sliding-Window / Zero-Pad / Coalesced Load.

    inputs: `(x_bf16, w_conv_bf16)` or `(x_bf16, w_conv_bf16, bias_fp32)`:
      - `x_bf16`: `[ih * iw, ci_phys]` BF16 (`ci_phys % 8 == 0`)
      - `w_conv_bf16`: `[co_phys, kh * kw * ci_phys]` BF16
      - `bias_fp32`: optional `[1, co_phys]` FP32
    output: `[oh * ow, co_phys]` FP32 (0-ULP bit-identical to `Conv2DOp`).
    """

    inputs: tuple[str, ...]
    output: Tensor
    input_hw: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)


def lower_v8_window_conv2d(
    op: V8WindowConv2DOp,
    *,
    x_val: DDRValue,
    w_bytes: bytes,
    bias_bytes: bytes | None,
    storage: GraphStorage,
    max_k: int = 4096,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower general `V8WindowConv2DOp` onto `hardware/v8` `OP4 flags[7]=1` + `OP2 PE` + `OP13 Bias`."""
    ih, iw = op.input_hw
    kh, kw = op.kernel
    sh, sw = op.stride
    dh, dw = op.dilation
    pt, pl, pb, pr = op.padding
    oh, ow = conv_geometry(op.input_hw, op.kernel, op.stride, op.dilation, op.padding)
    ci_phys = x_val.row_bytes // 2
    co_phys = op.output.shape[1]
    k_raw = kh * kw * ci_phys
    k_phys = align(k_raw, 32)
    storage.require(x_val, ih * iw, 2 * ci_phys)
    if x_val.pitch != 2 * ci_phys:
        raise ValueError(f'V8WindowConv2DOp requires contiguous NHWC input pitch={2*ci_phys}, got {x_val.pitch}')

    y_val = storage.allocate(oh * ow, 4 * co_phys)
    w_u16 = np.frombuffer(w_bytes, dtype='<u2').reshape(co_phys, k_raw)
    has_bias = bias_bytes is not None

    # Weight panels in W0/W1
    w_cap = min(CAPACITY['W0'], CAPACITY['W1'])
    x_cap = min(CAPACITY['X0'], CAPACITY['X1'])
    panel_limit = min(co_phys, (w_cap // (32 * k_phys)) * 16)
    m_min = align(ow, 8)
    avail_for_c = x_cap - align(m_min * 2 * k_phys, 64) - 256
    c_per_col = m_min * (8 if has_bias else 4) + (4 if has_bias else 0)
    panel_limit = min(panel_limit, (avail_for_c // c_per_col) // 16 * 16)
    if panel_limit < 16:
        raise ValueError('V8WindowConv2DOp panel does not fit X/W SRAM')
    # Wave 13 ROI #2: When CO is 32-aligned and rounding panel_limit down to a multiple of 32
    # adds ZERO extra panels (e.g. CO=256, 112->96 keeps 3 panels [96,96,64] instead of [112,112,32]),
    # keep all panels 32-aligned so WP486 INT8 W8A8 runs 100% int8_full with zero odd-16 BF16 tails!
    if co_phys >= 32 and (co_phys % 32) == 0 and panel_limit >= 32 and (panel_limit % 32) != 0:
        cand_32 = (panel_limit // 32) * 32
        if (co_phys + cand_32 - 1) // cand_32 <= (co_phys + panel_limit - 1) // panel_limit:
            panel_limit = cand_32

    panels: list[tuple[int, int, int, int, int | None]] = []
    tot_w_bytes = 0
    for col0 in range(0, co_phys, panel_limit):
        width = min(panel_limit, co_phys - col0)
        wire = _pack_paired_b_panel_fast(w_u16, col0, width, k_phys)
        w_ddr = storage.place(wire)
        tot_w_bytes += len(wire)
        b_ddr = None
        if bias_bytes is not None:
            b_ddr = storage.place(bytes(bias_bytes[4 * col0:4 * (col0 + width)]).ljust(4 * width, b'\0'))
        panels.append((col0, width, w_ddr, len(wire), b_ddr))

    oy_sram_full = ow * 2 * k_phys

    def _tile_sram_layout(cnt_oh: int) -> tuple[int, int, int, int, int]:
        m_pe = align(cnt_oh * ow, 8)
        a_sz = align(m_pe * 2 * k_phys, 64)
        c_sz = align(m_pe * 4 * panel_limit, 64)
        b_off = align(a_sz + c_sz, 64)
        b_sz = align(4 * panel_limit, 64) if has_bias else 0
        adj_off = align(b_off + b_sz, 64)
        peak = (adj_off + c_sz) if has_bias else (a_sz + c_sz)
        return a_sz, b_off, adj_off, m_pe, peak

    max_tile_oh = oh
    while max_tile_oh > 1:
        _, _, _, _, pk = _tile_sram_layout(max_tile_oh)
        if pk <= x_cap and oy_sram_full < (1 << 20):
            break
        max_tile_oh -= 1
    if overlap and oh >= 2:
        tile_oh = min(max_tile_oh, (oh + 1) // 2)
        # Alternate banks often enough to hide the next long window load.
        if ci_phys >= 16 and k_raw >= 128 and ow >= 16 and sh == sw == 1:
            tile_oh = min(tile_oh, 4)
    else:
        tile_oh = max_tile_oh
    # Prefer tile_oh yielding tile_rows % 8 == 0 to avoid wasted PE rows & zero-fill!
    if (tile_oh * ow) % 8 != 0 and tile_oh > 1:
        for cand in range(tile_oh, 0, -1):
            if (cand * ow) % 8 == 0:
                tile_oh = cand
                break

    slabs = [(oy0, min(tile_oh, oh - oy0)) for oy0 in range(0, oh, tile_oh)]
    has_pad = any(op.padding)
    strip_b = kw * ci_phys * 2
    ky_ddr = iw * ci_phys * 2 * dh
    ox_ddr = sw * ci_phys * 2
    oy_ddr = sh * iw * ci_phys * 2
    ox_sram = 2 * k_phys
    ky_sram = strip_b
    use_coalesce = (
        not has_pad
        and sw == kw
        and dw == 1
        and ox_ddr == strip_b
        and (ow * strip_b) <= ky_ddr
    )
    win_mode = 'coalesced_patch' if use_coalesce else ('hw_zero_pad' if has_pad else 'strided_4d')

    # Only allocate DDR zero pad buffer if any slab has k_phys > k_raw or m_pe > tile_rows or all-oob
    max_a_bytes = max(align(cnt_oh * ow, 8) * 2 * k_phys for _, cnt_oh in slabs)
    any_tail_zero = (k_phys > k_raw) or any((cnt_oh * ow) % 8 != 0 for _, cnt_oh in slabs)
    zero_ddr = storage.place(bytes(max_a_bytes)) if any_tail_zero else None

    tag = op.output.name
    commands: list[TileCommand] = []
    # Preload weights once if <= 2 panels fit resident in W0/W1 across all oy tiles!
    resident_w = (len(panels) <= 2)
    if resident_w:
        for p_idx, (_, _, w_ddr, w_sz, _) in enumerate(panels):
            commands.append(dma_transfer(
                f'{tag}.w{p_idx}', group=f'W{p_idx % 2}', sram=0, ddr=w_ddr, size=w_sz,
            ))

    peak_x = 0
    for s_idx, (oy0, cnt_oh) in enumerate(slabs):
        g = f'X{s_idx % 2}' if (overlap and len(slabs) >= 2) else 'X0'
        st = f'{tag}.s{s_idx}'
        c_off, b_off, adj_off, m_pe, pk = _tile_sram_layout(cnt_oh)
        peak_x = max(peak_x, pk)
        tile_rows = cnt_oh * ow

        if k_phys > k_raw or tile_rows < m_pe:
            assert zero_ddr is not None
            # The window writes all live K elements. Clear only the gaps
            # unless the PE also reads padded rows.
            if tile_rows == m_pe:
                gap = 2 * (k_phys - k_raw)
                commands.append(dma_rows(f'{st}.zpad', group=g, sram=2 * k_raw, ddr=zero_ddr,
                                         rows=m_pe, row_bytes=gap, sram_pitch=2 * k_phys, ddr_pitch=gap))
            else:
                commands.append(dma_transfer(f'{st}.zpad', group=g, sram=0, ddr=zero_ddr, size=m_pe * 2 * k_phys))

        if has_pad:
            iy_min = max(0, oy0 * sh - pt)
            iy_max = min(ih - 1, (oy0 + cnt_oh - 1) * sh + (kh - 1) - pt)
            if iy_max < iy_min:
                if zero_ddr is None:
                    zero_ddr = storage.place(bytes(max_a_bytes))
                commands.append(dma_transfer(f'{st}.allz', group=g, sram=0, ddr=zero_ddr, size=m_pe * 2 * k_phys))
            else:
                src_sub = x_val.address + iy_min * (2 * iw * ci_phys)
                in_h_sub = iy_max - iy_min + 1
                pad_top_sub = max(0, pt - oy0 * sh)
                in_w_w = (iw * ci_phys * 2) // 16
                sw_w = ox_ddr // 16
                pl_w = (pl * ci_phys * 2) // 16
                strip_w = strip_b // 16
                r_cols = sum(1 for ox in range(ow) if (ox * sw_w + strip_w) > (pl_w + in_w_w))
                commands.append(rev8_window_load(
                    f'{st}.win', group=g, src_byte=src_sub, dst_byte=0,
                    strip_bytes=strip_b, kh=kh, out_w=ow, out_h=cnt_oh,
                    ky_ddr=ky_ddr, ky_sram=ky_sram, ox_ddr=ox_ddr, ox_sram=ox_sram,
                    oy_ddr=oy_ddr, oy_sram=(oy_sram_full if cnt_oh > 1 else 0),
                    coalesce=False, pad_en=True,
                    in_h=in_h_sub, stride_h=sh, pad_top=pad_top_sub,
                    in_w_w=in_w_w, sw_w=sw_w, pl_w=pl_w, r_cols=r_cols,
                ))
        else:
            src_sub = x_val.address + oy0 * sh * (2 * iw * ci_phys)
            commands.append(rev8_window_load(
                f'{st}.win', group=g, src_byte=src_sub, dst_byte=0,
                strip_bytes=strip_b, kh=kh, out_w=ow, out_h=cnt_oh,
                ky_ddr=ky_ddr, ky_sram=ky_sram, ox_ddr=ox_ddr, ox_sram=ox_sram,
                oy_ddr=oy_ddr, oy_sram=(oy_sram_full if cnt_oh > 1 else 0),
                coalesce=use_coalesce, pad_en=False,
            ))

        for p_idx, (col0, width, w_ddr, w_sz, b_ddr) in enumerate(panels):
            wg = f'W{p_idx % 2}'
            ptag = f'{st}.p{p_idx}'
            if not resident_w:
                commands.append(dma_transfer(f'{ptag}.w', group=wg, sram=0, ddr=w_ddr, size=w_sz))
            commands.append(paired_projection(
                f'{ptag}.pe', m=m_pe, n=width, k=k_phys,
                a_group=g, b_group=wg, c_group=g, a=0, b=0, c=c_off, c_stride=4 * width, max_k=max_k,
            ))
            res_off = c_off
            if b_ddr is not None:
                commands.append(dma_transfer(f'{ptag}.bld', group=g, sram=b_off, ddr=b_ddr, size=4 * width))
                commands.append(broadcast_bias(
                    f'{ptag}.bias', group=g, rows=tile_rows, columns=width,
                    a=c_off, bias=b_off, c=adj_off, a_stride=4 * width, c_stride=4 * width, bf16=False,
                ))
                res_off = adj_off
            out_ddr = y_val.address + (oy0 * ow) * y_val.pitch + 4 * col0
            if len(panels) == 1:
                commands.append(dma_transfer(
                    f'{ptag}.st', group=g, sram=res_off, ddr=out_ddr, size=tile_rows * 4 * width, store=True,
                ))
            else:
                commands.append(dma_rows(
                    f'{ptag}.st', group=g, sram=res_off, ddr=out_ddr,
                    rows=tile_rows, row_bytes=4 * width, sram_pitch=4 * width, ddr_pitch=y_val.pitch, store=True,
                ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(
        isa_extension=f'v8_op4_4d_window_{win_mode}',
        win_mode=win_mode, slabs=len(slabs), tile_oh=tile_oh, panels=len(panels),
        resident_weights=resident_w, zero_ddr_fill=any_tail_zero,
        weight_bytes=tot_w_bytes, peak_x_bytes=peak_x,
        commands=len(commands), pages=len(pages),
    )


_ROW_REDUCTIONS = ('log_softmax', 'row_sum', 'row_max')
UNARY_MATH_MODES = ('abs', 'sqrt', 'square', 'reciprocal', 'erf', 'log', 'tanh', *_ROW_REDUCTIONS)


@dataclass(frozen=True)
class VpuUnaryOp:
    """Elementwise operation or independent row reduction on the streaming VPU."""
    inputs: tuple[str, ...]
    output: Tensor
    mode: str
    alpha: float = 0.01
    lo: float | None = None
    hi: float | None = None
    bf16_in: bool = False
    bf16_out: bool = False
    beta: float = 0.5


def unary_math(x, mode):
    import math
    if mode in ('row_sum', 'row_max'):
        reduce = np.sum if mode == 'row_sum' else np.max
        return np.broadcast_to(reduce(x, axis=-1, keepdims=True), x.shape).copy()
    if mode == 'log_softmax':
        shifted = x - x.max(axis=-1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    if mode == 'erf':
        return np.vectorize(math.erf, otypes=[np.float32])(x)
    with np.errstate(divide='ignore', invalid='ignore'):
        return getattr(np, mode)(x)


def eval_vpu_unary(
    src_arr: np.ndarray,
    *,
    mode: str,
    beta: float = 0.5,
    alpha: float = 0.01,
    lo: float | None = None,
    hi: float | None = None,
    bf16_in: bool = False,
    bf16_out: bool = False,
) -> np.ndarray:
    """Float32/BF16 reference matching `build_v10_vstream_unary_imem`."""
    if bf16_in:
        x = (np.ascontiguousarray(src_arr, dtype='<u2').astype('<u4') << 16).view('<f4')
    else:
        x = np.ascontiguousarray(src_arr, dtype='<u4').view('<f4')
    x = x.astype(np.float32)
    if mode == 'relu':
        y = np.maximum(x, np.float32(0.0))
    elif mode == 'leaky_relu':
        y = np.where(x >= 0.0, x, x * np.float32(alpha)).astype(np.float32)
    elif mode == 'clamp':
        y = x.copy()
        if lo is not None:
            y = np.maximum(y, np.float32(lo))
        if hi is not None:
            y = np.minimum(y, np.float32(hi))
    elif mode == 'exp':
        y = np.exp(np.clip(x, -80.0, 80.0)).astype(np.float32)
    elif mode in UNARY_MATH_MODES:
        y = unary_math(x, mode)
    elif mode == 'rsqrt':
        # Signed-zero preserving IEEE-754 domain matching `device_vpu_sfu8_bram.sv:195-199,360-363`
        # (`OP_RSQRT`: x<0 -> NaN, +0.0 -> +Inf, -0.0 -> -Inf, +Inf -> +0.0).
        with np.errstate(divide='ignore', invalid='ignore'):
            y = (np.float32(1.0) / np.sqrt(x)).astype(np.float32)
    elif mode == 'softplus':
        # Overflow-safe softplus matching VSTREAM SFU(EXP+LOG2) path (FP32 exp finite up to ~88.7)
        xc = np.minimum(x, np.float32(80.0))
        y = np.where(x > 80.0, x, np.log1p(np.exp(np.clip(xc, -80.0, 80.0)))).astype(np.float32)
    elif mode == 'hardsigmoid':
        y = np.clip(x * np.float32(alpha) + np.float32(beta), np.float32(0), np.float32(1))
    elif mode == 'hardswish':
        y = (x * np.clip(x + np.float32(3.0), np.float32(0.0), np.float32(6.0)) * np.float32(1.0 / 6.0)).astype(np.float32)
    elif mode == 'mish':
        xc = np.minimum(x, np.float32(14.0))
        sp = np.log1p(np.exp(np.clip(xc, -80.0, 14.0))).astype(np.float32)
        y = (x * np.tanh(sp)).astype(np.float32)
    elif mode == 'quickgelu':
        y = (x / (np.float32(1.0) + np.exp(np.clip(-np.float32(1.702) * x, -80.0, 80.0)))).astype(np.float32)
    elif mode == 'softcap30':
        y = (np.float32(30.0) * np.tanh(x / np.float32(30.0))).astype(np.float32)
    elif mode == 'softcap50':
        y = (np.float32(50.0) * np.tanh(x / np.float32(50.0))).astype(np.float32)
    else:
        raise ValueError(f'Unsupported VpuUnaryOp mode: {mode!r}')
    if bf16_out:
        return _fp32_array_to_bf16_u16(y)
    return np.ascontiguousarray(y, dtype='<f4').view('<u4')


def build_v10_vstream_unary_imem(
    mode: str,
    *,
    bf16_in: bool = False,
    bf16_out: bool = False,
    beta: float = 0.5,
    alpha: float = 0.01,
    lo: float | None = None,
    hi: float | None = None,
    use_pwl64: bool = True,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Emit compact `VSTREAM II=1` 64-bit VPU IMEM microprogram for programmable 1D unary ops.

    When `use_pwl64=True` (default for `hardware/packed`), `softplus`, `mish`,
    `quickgelu`, `softcap30`, `softcap50` emit the single-pass `II=1` 64-entry programmable
    PWL LUT microkernel (`OP_VPU_LOAD_PWL`, `ACT mode = 6`, 98.7% efficiency, CosSim >= 0.999999!).
    """
    import math
    from opennpu.lowering.vpu_microcode import (
        PWL64_UNARY_PROFILES,
        VCHAIN_A_ACT,
        VCHAIN_A_ADD, VCHAIN_A_SQR, VCHAIN_B_ACT, VPU_HW_SFU_RECIP,
        VCHAIN_A_BYPASS,
        VCHAIN_A_MUL,
        VCHAIN_A_SFU,
        VCHAIN_A_SUB,
        VCHAIN_B_ADD_S2,
        VCHAIN_B_BYPASS,
        VCHAIN_B_FMA_S1_S2,
        VCHAIN_B_MUL_S1,
        VCHAIN_B_MUL_S2,
        VCHAIN_B_SFU,
        VCHAIN_C_BYPASS,
        VCHAIN_C_MAX_S2,
        VCHAIN_C_MIN_S2,
        VCHAIN_RB_AFTER_A,
        VCHAIN_RB_AFTER_C,
        VCHAIN_RB_NONE,
        VCHAIN_RED_MAX,
        VCHAIN_RED_SUM,
        VCHAIN_S0_RB,
        VCHAIN_S0_VLD0,
        VCHAIN_S0_VLD0_BF16,
        VCHAIN_S1_NONE,
        VCHAIN_S1_RB,
        VCHAIN_S1_SRF,
        VCHAIN_S1_VLD1,
        VCHAIN_S1_VLD1_BF16,
        VCHAIN_S2_NONE,
        VCHAIN_S2_SRF,
        VCHAIN_S2_VLD2,
        VCHAIN_S2_VLD2_BF16,
        VCHAIN_VST_BF16,
        VCHAIN_VST_FP32_CFG,
        VCHAIN_VST_NONE,
        VPU_HW_ACT_PWL,
        VPU_HW_ACT_TANH,
        VPU_HW_SFU_EXP,
        VPU_HW_SFU_LOG2,
        VPU_HW_SFU_RSQRT,
        VPUHardwareAssembler,
        _f32_to_u32,
        validate_vpu_hw_program,
    )

    s0_in = VCHAIN_S0_VLD0_BF16 if bf16_in else VCHAIN_S0_VLD0
    s1_in = VCHAIN_S1_VLD1_BF16 if bf16_in else VCHAIN_S1_VLD1
    s2_in = VCHAIN_S2_VLD2_BF16 if bf16_in else VCHAIN_S2_VLD2
    vst_out = VCHAIN_VST_BF16 if bf16_out else VCHAIN_VST_FP32_CFG
    a = VPUHardwareAssembler()

    # Wave 12B (`packed`): Single-pass II=1 64-entry Programmable PWL LUT (`OP_VPU_LOAD_PWL`, `ACT mode = 6`)
    if use_pwl64 and mode in PWL64_UNARY_PROFILES:
        prof = PWL64_UNARY_PROFILES[mode]
        a.aset(1, 0, 2, 0)  # AGU1 = 256B PWL table (8 x 32B FP32-width packed vectors; base overridden by OP21!)
        a.smovi(2, float(prof['lo_val']))
        a.smovi(3, float(prof['hi_val']))
        a.pwl_cfg(prof['dom_exp'], prof['out_sh'], prof['lo_mode'], prof['hi_mode'], 2, 3)
        for grp in range(8):
            a.vld(grp, 1, bf16=False)
        for grp in range(8):
            a.pwl_load_vrf(grp, grp=grp, use_l1_idx=False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_ACT, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_NONE,
            sfu_act_subop=VPU_HW_ACT_PWL, sink_vst=vst_out,
        )
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
        a.halt()
        words = tuple(a.code)
        val = validate_vpu_hw_program(words)
        val['vstream'] = True
        val['pwl64'] = True
        return words, val

    # IMPORTANT: `device_vpu_8lane_top` OP_SMOVI overrides `srf[0..1]` with `r_cfg_srf0/1`
    # whenever `override_scalars=1` (OP21 default). Always use `srf[2..7]` for IMEM constants!
    if mode == 'relu':
        a.smovi(2, 0.0)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
            s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
            sink_vst=vst_out,
        )
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src2=2)
        a.loop_end(0)
    elif mode in ('row_sum', 'row_max'):
        maximum = mode == 'row_max'
        # Broadcast the scalar into the row. Subsequent column-scalar ops read lane zero.
        a.smovi(2, 0.)
        a.loop_begin(0, 1)
        a.vred_clr(not maximum, maximum)
        a.vchain_cfg(s0_src=s0_in, tap_red=VCHAIN_RED_MAX if maximum else VCHAIN_RED_SUM,
                     tap_rb=VCHAIN_RB_AFTER_A)
        a.vchain_run(agu_dst=3, src0=0)
        if maximum:
            a.vred_get_max(3)
        else:
            a.vred_get_sum(3)
        a.vchain_cfg(stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_ADD_S2, s0_src=VCHAIN_S0_RB,
                     s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_SRF, sink_vst=vst_out)
        a.vchain_run(agu_dst=3, src0=0, src1=2, src2=3)
        a.loop_end(0)
    elif mode == 'log_softmax':
        # Retain x-max at the stage A tap while reducing exp(x-max) after B.
        a.smovi(2, math.log(2.0))
        a.loop_begin(0, 1)
        a.vred_clr(True, True)
        a.vchain_cfg(stage_a=VCHAIN_A_BYPASS, s0_src=s0_in,
                     tap_red=VCHAIN_RED_MAX, tap_rb=VCHAIN_RB_AFTER_A)
        a.vchain_run(agu_dst=3, src0=0)
        a.vred_get_max(4)
        a.vred_clr(True, False)
        a.vchain_cfg(stage_a=VCHAIN_A_SUB, stage_b=VCHAIN_B_SFU,
                     s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF, sfu_act_subop=VPU_HW_SFU_EXP,
                     tap_red=VCHAIN_RED_SUM, tap_rb=VCHAIN_RB_AFTER_A)
        a.vchain_run(agu_dst=3, src0=0, src1=4)
        a.vred_get_sum(5)
        a.ssfu(6, 5, VPU_HW_SFU_LOG2)
        a.smul(7, 6, 2)
        a.vchain_cfg(stage_a=VCHAIN_A_SUB, s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF,
                     sink_vst=vst_out)
        a.vchain_run(agu_dst=3, src0=0, src1=7)
        a.loop_end(0)
    elif mode == 'tanh':
        a.vchain_cfg(stage_a=VCHAIN_A_ACT, s0_src=s0_in, sfu_act_subop=VPU_HW_ACT_TANH, sink_vst=vst_out)
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    elif mode == 'log':
        a.smovi(2, math.log(2.0))
        a.vchain_cfg(stage_a=VCHAIN_A_SFU, stage_b=VCHAIN_B_MUL_S2, s0_src=s0_in,
                     s2_src=VCHAIN_S2_SRF, sfu_act_subop=VPU_HW_SFU_LOG2, sink_vst=vst_out)
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src2=2)
        a.loop_end(0)
    elif mode in ('exp', 'rsqrt', 'sqrt', 'reciprocal', 'square'):
        # sqrt(x) = reciprocal(rsqrt(x)), including +0. Avoid the 0 * Inf case.
        sfu = {'exp': VPU_HW_SFU_EXP, 'rsqrt': VPU_HW_SFU_RSQRT,
               'sqrt': VPU_HW_SFU_RSQRT, 'reciprocal': VPU_HW_SFU_RECIP}
        a.loop_begin(0, 1)
        for index in range(2 if mode == 'sqrt' else 1):
            intermediate = mode == 'sqrt' and index == 0
            a.vchain_cfg(
                stage_a=VCHAIN_A_SQR if mode == 'square' else VCHAIN_A_SFU,
                stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
                s0_src=VCHAIN_S0_RB if index else s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_NONE,
                sfu_act_subop=VPU_HW_SFU_RECIP if index else sfu.get(mode, 0),
                tap_rb=VCHAIN_RB_AFTER_A if intermediate else VCHAIN_RB_NONE,
                sink_vst=VCHAIN_VST_NONE if intermediate else vst_out,
            )
            a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    elif mode == 'erf':
        # Odd cubic tanh approximation, obtained by rescaling GELU's argument.
        a.smovi(2, 2.0 / math.sqrt(math.pi))
        a.smovi(3, 4.0 * 0.044715 / math.sqrt(math.pi))
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SQR, stage_b=VCHAIN_B_FMA_S1_S2, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=3, src2=2)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_ACT, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_RB, s2_src=VCHAIN_S2_NONE,
            sfu_act_subop=VPU_HW_ACT_TANH, sink_vst=vst_out,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    elif mode == 'clamp':
        if lo is not None and hi is not None:
            a.smovi(2, float(lo))
            a.smovi(3, float(hi))
            a.loop_begin(0, 1)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
                s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=2)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MIN_S2,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                sink_vst=vst_out,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=3)
            a.loop_end(0)
        elif lo is not None:
            a.smovi(2, float(lo))
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
                s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                sink_vst=vst_out,
            )
            a.loop_begin(0, 1)
            a.vchain_run(agu_dst=3, src0=0, src2=2)
            a.loop_end(0)
        elif hi is not None:
            a.smovi(2, float(hi))
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MIN_S2,
                s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                sink_vst=vst_out,
            )
            a.loop_begin(0, 1)
            a.vchain_run(agu_dst=3, src0=0, src2=2)
            a.loop_end(0)
        else:
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
                s0_src=s0_in, sink_vst=vst_out,
            )
            a.loop_begin(0, 1)
            a.vchain_run(agu_dst=3, src0=0)
            a.loop_end(0)
    elif mode in ('leaky_relu', 'abs'):
        alpha = -1.0 if mode == 'abs' else alpha
        # Exact II=1 using ONLY AGU0 (VLD0) + RowBuf: leaky_relu(x) = x + (alpha - 1) * min(x, 0)
        a.smovi(2, 0.0)
        a.smovi(3, float(alpha) - 1.0)
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MIN_S2,
            s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=2)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
            s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_NONE,
            tap_rb=VCHAIN_RB_AFTER_A, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=3)
        a.vchain_cfg(
            stage_a=VCHAIN_A_ADD, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_RB, s2_src=VCHAIN_S2_NONE,
            sink_vst=vst_out,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    elif mode == 'hardsigmoid':
        # Keep the affine result in the FP32 row buffer through both bounds.
        for reg, value in enumerate((alpha, beta, 0.0, 1.0), start=2):
            a.smovi(reg, value)
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_ADD_S2, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=2, src2=3)
        for stage, reg in ((VCHAIN_C_MAX_S2, 4), (VCHAIN_C_MIN_S2, 5)):
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=stage,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                tap_rb=VCHAIN_RB_AFTER_C if reg == 4 else VCHAIN_RB_NONE,
                sink_vst=VCHAIN_VST_NONE if reg == 4 else vst_out,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=reg)
        a.loop_end(0)
    elif mode == 'hardswish':
        # PWL interpolation has a nonzero intercept at zero. Small signals
        # need FP32 arithmetic and a single optional BF16 rounding at store.
        # Exact 3-pass II=1 using ONLY AGU0 (VLD0) + RowBuf: hardswish(x) = x * min(max(x + 3, 0), 6) * (1/6)
        a.smovi(2, 3.0)
        a.smovi(3, 0.0)
        a.smovi(4, 6.0)
        a.smovi(5, 1.0 / 6.0)
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_ADD, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MAX_S2,
            s0_src=s0_in, s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=2, src2=3)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MIN_S2,
            s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=4)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_MUL_S2, stage_c=VCHAIN_C_BYPASS,
            s0_src=s0_in, s1_src=VCHAIN_S1_RB, s2_src=VCHAIN_S2_SRF,
            sink_vst=vst_out,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=5)
        a.loop_end(0)
    elif mode in ('softplus', 'mish'):
        # 3-pass II=1 Softplus: ln(1 + exp(min(x, cap))) ; +1 pass for Mish: x * tanh(softplus(x))
        # Uses ONLY AGU0 (VLD0) + RowBuf! Note: tanh(14.0)==1.0 in FP32 so Mish is exact for ALL x!
        a.smovi(2, 80.0 if mode == 'softplus' else 14.0)
        a.smovi(3, 1.0)
        a.smovi(4, math.log(2.0))
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_MIN_S2,
            s0_src=s0_in, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
            tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=2)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SFU, stage_b=VCHAIN_B_ADD_S2, stage_c=VCHAIN_C_BYPASS,
            s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
            sfu_act_subop=VPU_HW_SFU_EXP, tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, src2=3)
        if mode == 'softplus':
            a.vchain_cfg(
                stage_a=VCHAIN_A_SFU, stage_b=VCHAIN_B_MUL_S2, stage_c=VCHAIN_C_BYPASS,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                sfu_act_subop=VPU_HW_SFU_LOG2, sink_vst=vst_out,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=4)
        else:
            a.vchain_cfg(
                stage_a=VCHAIN_A_SFU, stage_b=VCHAIN_B_MUL_S2, stage_c=VCHAIN_C_BYPASS,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_SRF,
                sfu_act_subop=VPU_HW_SFU_LOG2, tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=4)
            a.vchain_cfg(
                stage_a=VCHAIN_A_ACT, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_NONE, s2_src=VCHAIN_S2_NONE,
                sfu_act_subop=VPU_HW_ACT_TANH, tap_rb=VCHAIN_RB_AFTER_A, sink_vst=VCHAIN_VST_NONE,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
                s0_src=s0_in, s1_src=VCHAIN_S1_RB, s2_src=VCHAIN_S2_NONE,
                sink_vst=vst_out,
            )
            a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
    else:
        raise ValueError(f'Unsupported VSTREAM unary mode: {mode!r}')

    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def lower_vpu_unary(
    op: VpuUnaryOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
    use_pwl64: bool = True,
    producer_page: tuple[TileCommand, ...] = (),
) -> tuple[tuple[tuple[TileCommand, ...], ...], DDRValue, dict[str, Any]]:
    """Tile a unary kernel across X0/X1, keeping each reduction in a single VSTREAM row."""
    import hashlib
    import struct
    from opennpu.isa.contract import make_op20_command, make_op21_command
    from opennpu.lowering.vpu_microcode import PWL64_UNARY_PROFILES, compile_pwl64_table

    rows, cols = op.output.shape
    reduction = op.mode in _ROW_REDUCTIONS
    if reduction and cols > 4096:
        raise UnsupportedGraph(f'{op.mode} requires at most 4096 columns per row')
    in_elem_b = 2 if op.bf16_in else 4
    out_elem_b = 2 if op.bf16_out else 4
    out_row_b = align(cols * out_elem_b, 16)
    # With dimension override, VLD masks the table loads at cfg_cols too.
    # Every one of the 64 entries must be readable before launching ACT.
    # The Mish table has a nonzero intercept at x=0. Preserve exact zeros.
    is_pwl = bool(use_pwl64 and cols >= 64 and op.mode != 'mish' and op.mode in PWL64_UNARY_PROFILES)
    # Split long rows into independent vector strips. Preserve the DDR
    # pitches of the original tensor, including the final partial strip.
    strip = min(cols, 4096) if not is_pwl else cols

    words, _ = build_v10_vstream_unary_imem(
        op.mode, bf16_in=op.bf16_in, bf16_out=op.bf16_out,
        alpha=op.alpha, beta=op.beta, lo=op.lo, hi=op.hi, use_pwl64=is_pwl,
    )
    imem_raw = b''.join(struct.pack('<Q', int(w)) for w in words)
    pad = (-len(imem_raw)) % 16
    imem_ddr = int(storage.place(imem_raw + bytes(pad)))
    k_hash32 = int.from_bytes(hashlib.sha256(f'v10_unary:{op.mode}:pwl={int(is_pwl)}:'.encode() + imem_raw).digest()[:4], 'little') or 1

    tbl_ddr: int | None = None
    tbl_reserve = 0
    if is_pwl:
        prof = PWL64_UNARY_PROFILES[op.mode]
        tbl_bytes, _ = compile_pwl64_table(prof['fn'], dom_exp=prof['dom_exp'], out_sh=prof['out_sh'])
        tbl_ddr = int(storage.place(tbl_bytes))
        tbl_reserve = 256

    out_bytes = rows * out_row_b
    y_addr = storage.place(bytes(out_bytes))
    y_val = DDRValue(storage, y_addr, rows, out_row_b, out_row_b)

    cap = min(CAPACITY['X0'], CAPACITY['X1']) - tbl_reserve
    strip_in = align(strip * in_elem_b, 16)
    strip_out = align(strip * out_elem_b, 16)
    tile_rows = min(rows, cap // (strip_in + strip_out))
    # Match a producer's full-row stores so SRAM promotion can forward each tile.
    if strip == cols and src_val.pitch == strip_in:
        for cmd in producer_page:
            if len(cmd.payload) == 5 and cmd.payload[0] == 5 and cmd.payload[2] == src_val.address:
                count, tail = divmod(cmd.payload[4], strip_in)
                if not tail and count * 2 >= rows:
                    tile_rows = min(tile_rows, count)
                break
    while tile_rows > 1 and align(tile_rows * strip_in, 64) + align(tile_rows * strip_out, 64) > cap:
        tile_rows -= 1
    if tile_rows < 1:
        raise UnsupportedGraph(f'VpuUnaryOp {op.mode} row exceeds SRAM capacity')
    n_tiles = (rows + tile_rows - 1) // tile_rows

    ld_name = f'{op.output.name}.vpu_ld_imem'
    op20 = make_op20_command(
        ld_name, ddr_src_byte=imem_ddr, imem_dst_word=0,
        num_words=len(words), kernel_hash32=k_hash32, hp4_burst=True, invalidate_tag=True,
    )
    commands: list[TileCommand] = [op20]
    if is_pwl and tbl_ddr is not None:
        commands.append(dma_transfer(f'{op.output.name}.pwl_x0', group='X0', sram=0, ddr=tbl_ddr, size=256))
        if n_tiles >= 2:
            commands.append(dma_transfer(f'{op.output.name}.pwl_x1', group='X1', sram=0, ddr=tbl_ddr, size=256))

    peak_x = tbl_reserve
    tiles = ((r, c) for r in range(0, rows, tile_rows) for c in range(0, cols, strip))
    for ti, (r0, c0) in enumerate(tiles):
        width = min(strip, cols - c0)
        rb_in = align(width * in_elem_b, 16)
        rb_out = align(width * out_elem_b, 16)
        rc = min(tile_rows, rows - r0)
        grp = 'X0' if (ti & 1) == 0 else 'X1'
        in_sz = rc * rb_in
        out_sz = rc * rb_out
        in_off = tbl_reserve
        out_off = align(in_off + in_sz, 64)
        peak_x = max(peak_x, out_off + out_sz)
        tag = f'{op.output.name}.u{ti}'
        if src_val.pitch == rb_in:
            commands.append(dma_transfer(
                f'{tag}.ld', group=grp, sram=in_off, ddr=src_val.address + r0 * src_val.pitch + c0 * in_elem_b, size=in_sz,
            ))
        else:
            commands.append(dma_rows(
                f'{tag}.ld', group=grp, sram=in_off, ddr=src_val.address + r0 * src_val.pitch + c0 * in_elem_b,
                rows=rc, row_bytes=rb_in, sram_pitch=rb_in, ddr_pitch=src_val.pitch,
            ))
        reads_op21 = (
            (Span(grp, in_off, in_off + in_sz), Span(grp, 0, 256))
            if is_pwl else (Span(grp, in_off, in_off + in_sz),)
        )
        # Only aligned elementwise rows can share a VSTREAM row.
        pack = 1
        if width % 8 == 0 and not is_pwl and not reduction:
            pack = min(rc, 4096 // width)
            while rc % pack:
                pack -= 1
        commands.append(make_op21_command(
            f'{tag}.vpu', x_group=grp, start_pc=0, imem_words=len(words),
            kernel_hash32=k_hash32, rows=rc // pack, cols=width * pack,
            reads=reads_op21,
            writes=(Span(grp, out_off, out_off + out_sz),),
            in_row_stride_bytes=rb_in * pack, out_row_stride_bytes=rb_out * pack,
            bf16_in=op.bf16_in, bf16_out=op.bf16_out,
            in1_broadcast_row=is_pwl, use_inst_dtype=is_pwl,
            kernel_kind='ACT' if is_pwl else 'CUSTOM', aux_meta=(1 << 26) | (1 << 27),
            after=(ld_name,) if ti == 0 else (),
        ))
        address = y_addr + r0 * out_row_b + c0 * out_elem_b
        if rb_out == out_row_b:
            commands.append(dma_transfer(
                f'{tag}.st', group=grp, sram=out_off, ddr=address, size=out_sz, store=True,
            ))
        else:
            commands.append(dma_rows(
                f'{tag}.st', group=grp, sram=out_off, ddr=address, rows=rc, row_bytes=rb_out,
                sram_pitch=rb_out, ddr_pitch=out_row_b, store=True,
            ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(
        isa_extension=f'packed_pwl64_{op.mode}' if is_pwl else f'v10_vstream_unary_{op.mode}',
        mode=op.mode, pwl64=is_pwl, imem_words=len(words), tile_rows=tile_rows,
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


# ==============================================================================
# 15. Wave 12A: Native Row-Wise ArgMax (`OP12 grouped_top1` -> `VSTREAM II=1 ARGMAX`)
#     Writes 16-byte hardware result `{uint32 idx, fp32 max_val, 0, 0}` per row!
# ==============================================================================
@dataclass(frozen=True)
class RowArgMaxOp:
    """Native per-row ArgMax lowered to `OP12 grouped_top1` (1-pass `II=1` `VSTREAM ARGMAX` on OpenNPU, native `OP12` on OpenNPU)."""
    inputs: tuple[str, ...]
    output: Tensor  # shape=(rows, 4), dtype='u32' -> word[0]=u32 idx, word[1]=f32 max_val
    bf16_in: bool = False


def eval_row_argmax(src_arr: np.ndarray, *, bf16_in: bool = False) -> np.ndarray:
    """Bit-exact reference matching `OP12 grouped_top1` / `VSTREAM ARGMAX` (`[rows, 4]` uint32)."""
    if bf16_in:
        u32 = np.ascontiguousarray(src_arr, dtype='<u2').astype('<u4') << 16
    else:
        u32 = np.ascontiguousarray(src_arr, dtype='<u4')
    rows, cols = u32.shape
    out = np.zeros((rows, 4), dtype='<u4')
    for r in range(rows):
        best_i = 0
        best_bits = int(u32[r, 0])
        best_key = _argmax_order_key(best_bits)
        for c in range(1, cols):
            bits = int(u32[r, c])
            key = _argmax_order_key(bits)
            if key > best_key:
                best_key = key
                best_bits = bits
                best_i = c
        out[r, 0] = np.uint32(best_i)
        out[r, 1] = np.uint32(best_bits)
    return out


def lower_row_argmax(
    op: RowArgMaxOp,
    *,
    src_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[tuple[tuple[TileCommand, ...], ...], DDRValue, dict[str, Any]]:
    """Lower `RowArgMaxOp` to native `OP12 grouped_top1` across double-buffered `X0/X1`."""
    rows = op.output.shape[0]
    elem_b = 2 if op.bf16_in else 4
    cols = src_val.row_bytes // elem_b
    in_row_b = align(cols * elem_b, 16)
    out_bytes = rows * 16
    y_addr = storage.place(bytes(out_bytes))
    y_val = DDRValue(storage, y_addr, rows, 16, 16)

    cap = min(CAPACITY['X0'], CAPACITY['X1'])
    tile_rows = max(1, min(rows, cap // max(1, in_row_b + 16)))
    while tile_rows > 1 and align(tile_rows * in_row_b, 64) + align(tile_rows * 16, 64) > cap:
        tile_rows -= 1
    if align(in_row_b, 64) + 16 > cap:
        raise UnsupportedGraph(f'RowArgMaxOp row_bytes={in_row_b} exceeds X0/X1 capacity {cap}')

    dtype_str = 'bf16' if op.bf16_in else 'fp32'
    commands: list[TileCommand] = []
    peak_x = 0
    for ti, r0 in enumerate(range(0, rows, tile_rows)):
        rc = min(tile_rows, rows - r0)
        grp = 'X0' if (ti & 1) == 0 else 'X1'
        in_sz = rc * in_row_b
        out_sz = rc * 16
        out_off = align(in_sz, 64)
        peak_x = max(peak_x, out_off + out_sz)
        tag = f'{op.output.name}.am{ti}'
        if src_val.pitch == in_row_b:
            commands.append(dma_transfer(
                f'{tag}.ld', group=grp, sram=0, ddr=src_val.address + r0 * src_val.pitch, size=in_sz,
            ))
        else:
            commands.append(dma_rows(
                f'{tag}.ld', group=grp, sram=0, ddr=src_val.address + r0 * src_val.pitch,
                rows=rc, row_bytes=in_row_b, sram_pitch=in_row_b, ddr_pitch=src_val.pitch,
            ))
        for rr in range(rc):
            commands.append(grouped_top1(
                f'{tag}.t{rr}', group=grp, count=cols,
                input_base=rr * in_row_b, output_base=out_off + rr * 16, dtype=dtype_str,
            ))
        commands.append(dma_transfer(
            f'{tag}.st', group=grp, sram=out_off, ddr=y_addr + r0 * 16, size=out_sz, store=True,
        ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, y_val, dict(
        rows=rows, cols=cols, tile_rows=tile_rows, peak_x_bytes=peak_x,
        commands=len(commands), pages=len(pages),
    )


# ==============================================================================
# 16. Wave 13 ROI #3: Fused Multi-Window / Batched Attention (`FastBatchedAttentionOp`)
#     Zero-CORE5 multi-slot (X0/X1 + W0/W1) pipelined small-window batched attention:
#     - Eliminates per-window SliceRowsOp/ConcatRowsOp barriers and half-query splitting
#     - Hoists head-stationary FP32 score biases once per head/bank/page (-98% bias DMA)
#     - Deduplicates repeated bias/mask tables in DDR and packs ~20 heads per page
#     - Emits standard OpenNPU attention_stripe commands so OpenNPU-V10 automatically fuses
#       `scale * scores + bias [+ u8_mask] -> softmax` into 1 II=1 VSTREAM OP21!
# ==============================================================================
@dataclass(frozen=True)
class FastBatchedAttentionOp:
    """Fused multi-window batched BF16 attention lowered onto disjoint (X0/X1, W0/W1) rings."""
    inputs: tuple[str, ...]  # (q_bf16, k_bf16, v_bf16)
    output: Tensor           # shape=(batch * queries, heads * head_width), dtype='bf16'
    batch: int
    queries: int
    keys: int
    heads: int
    kv_heads: int
    head_width: int
    scale_bits: int
    softmax_profile: str
    window_masks: tuple[Any, ...]
    window_biases: tuple[Any, ...]


def _extract_batched_win_bias(window_biases: tuple[Any, ...], w: int, h: int) -> bytes | None:
    wb = window_biases[w]
    if wb is None:
        return None
    return wb[h]


def _extract_batched_win_mask(window_masks: tuple[Any, ...], w: int, h: int) -> bytes | None:
    wm = window_masks[w]
    if wm is None:
        return None
    if isinstance(wm, (bytes, bytearray)):
        return bytes(wm)
    return wm[h]


def _plan_fast_batched_attn_layout(
    *,
    batch: int,
    queries: int,
    keys: int,
    heads: int,
    kv_heads: int,
    head_width: int,
    window_masks: tuple[Any, ...],
    window_biases: tuple[Any, ...],
) -> dict[str, Any] | None:
    if (
        batch < 2
        or not (1 <= queries <= 64)
        or not (1 <= keys <= 256)
        or heads < 1
        or kv_heads < 1
        or (heads % kv_heads) != 0
        or head_width < 8
        or (head_width % 8) != 0
        or head_width > 256
    ):
        return None
    if 2 * heads * head_width >= (1 << 20) or 2 * kv_heads * head_width >= (1 << 20):
        return None
    if batch * queries * 2 * heads * head_width > (1 << 27):
        return None

    any_mask = any(
        _extract_batched_win_mask(window_masks, w, h) is not None
        for w in range(batch) for h in range(heads)
    )
    any_bias = any(
        _extract_batched_win_bias(window_biases, w, h) is not None
        for w in range(batch) for h in range(heads)
    )
    canon_biases: list[bytes | None] = [None] * heads
    head_stationary_bias = False
    if any_bias:
        head_stationary_bias = True
        for h in range(heads):
            b0 = _extract_batched_win_bias(window_biases, 0, h)
            if all(_extract_batched_win_bias(window_biases, w, h) == b0 for w in range(1, batch)):
                canon_biases[h] = b0
                continue
            if not any_mask or any(_extract_batched_win_bias(window_biases, w, h) is None for w in range(batch)):
                head_stationary_bias = False
                break
            # Mask-aware check: masked entries are overridden to -inf by u8_mask in Softmax,
            # so biases that are bit-identical on all active (unmasked) positions share one table!
            canon = np.zeros((queries, keys), dtype='<u4')
            known = np.zeros((queries, keys), dtype=bool)
            ok_h = True
            for w in range(batch):
                bw = _extract_batched_win_bias(window_biases, w, h)
                b_u32 = np.frombuffer(bw, dtype='<u4').reshape(queries, keys)
                mw = _extract_batched_win_mask(window_masks, w, h)
                if mw is not None:
                    act = np.frombuffer(mw, dtype=np.uint8).reshape(queries, keys) != 0
                else:
                    act = np.ones((queries, keys), dtype=bool)
                both = known & act
                if bool(np.any(b_u32[both] != canon[both])):
                    ok_h = False
                    break
                new_p = act & (~known)
                if bool(np.any(new_p)):
                    canon[new_p] = b_u32[new_p]
                    known |= new_p
            if not ok_h:
                head_stationary_bias = False
                break
            canon_biases[h] = canon.tobytes()

    h_rows = align(queries, 8)
    qk = align(head_width, 32)
    av = align(head_width, 16)
    cols = align(keys, 16)
    reduction = align(keys, 32)
    mask_pitch = align(keys, 16)
    bias_pitch = 4 * cols
    key_bytes = align(2 * cols * qk, 64)
    val_bytes = align(2 * reduction * av, 64)

    off_factor = 0
    bump_sh = align(4 * cols, 64)
    off_shared_bias = bump_sh if head_stationary_bias else 0
    if head_stationary_bias:
        bump_sh = align(off_shared_bias + h_rows * bias_pitch, 64)
    slots_base = bump_sh

    rel_off: dict[str, int] = {}
    bump = 0
    for nm, sz in (
        ('q', 2 * h_rows * qk),
        ('k_stage', 2 * keys * qk),
        ('v_stage', 2 * keys * av),
        ('scores', 4 * h_rows * cols),
        ('scaled', 4 * h_rows * cols),
        ('p', 2 * h_rows * reduction),
        ('c', 2 * h_rows * av),
        ('mask', h_rows * mask_pitch if any_mask else 0),
        ('bias', h_rows * bias_pitch if (any_bias and not head_stationary_bias) else 0),
    ):
        rel_off[nm] = align(bump, 64)
        bump = rel_off[nm] + sz
    slot_stride = align(bump, 64)

    x_cap = min(CAPACITY['X0'], CAPACITY['X1'])
    if slots_base + slot_stride > x_cap:
        return None
    max_x_slots = (x_cap - slots_base) // slot_stride
    max_w_slots = min(CAPACITY['W0'] // key_bytes, CAPACITY['W1'] // val_bytes)
    slots_per_bank = min(2, max_x_slots, max_w_slots // 2)
    if slots_per_bank < 1:
        return None

    return dict(
        h_rows=h_rows, qk=qk, av=av, cols=cols, reduction=reduction,
        mask_pitch=mask_pitch, bias_pitch=bias_pitch,
        key_bytes=key_bytes, val_bytes=val_bytes,
        any_mask=any_mask, any_bias=any_bias, head_stationary_bias=head_stationary_bias,
        canon_biases=tuple(canon_biases),
        off_factor=off_factor, off_shared_bias=off_shared_bias,
        slots_base=slots_base, rel_off=rel_off, slot_stride=slot_stride,
        slots_per_bank=slots_per_bank, num_slots=2 * slots_per_bank,
        peak_x_bytes=slots_base + slots_per_bank * slot_stride,
    )


def can_use_fast_batched_attention(
    *,
    batch: int,
    queries: int,
    keys: int,
    heads: int,
    kv_heads: int,
    head_width: int,
    scale_bits: int,
    softmax_profile: str,
    window_masks: tuple[Any, ...],
    window_biases: tuple[Any, ...],
) -> bool:
    if softmax_profile not in (TREE_SOFTMAX, ORDERED_SOFTMAX):
        return False
    if not (isinstance(scale_bits, int) and 0 < scale_bits < 0x7F800000):
        return False
    return _plan_fast_batched_attn_layout(
        batch=batch, queries=queries, keys=keys, heads=heads, kv_heads=kv_heads,
        head_width=head_width, window_masks=window_masks, window_biases=window_biases,
    ) is not None


def lower_fast_batched_attention(
    op: FastBatchedAttentionOp,
    *,
    q_val: DDRValue,
    k_val: DDRValue,
    v_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple[TileCommand, ...]], DDRValue, dict[str, Any]]:
    """Lower `FastBatchedAttentionOp` into self-contained multi-slot pipelined pages."""
    batch_w = op.batch
    m_q, n_kv, h_q, h_kv, hd = op.queries, op.keys, op.heads, op.kv_heads, op.head_width
    layout = _plan_fast_batched_attn_layout(
        batch=batch_w, queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv,
        head_width=hd, window_masks=op.window_masks, window_biases=op.window_biases,
    )
    if layout is None:
        raise ValueError('FastBatchedAttentionOp geometry exceeds fast batched layout limits')

    storage.require(q_val, batch_w * m_q, 2 * h_q * hd)
    storage.require(k_val, batch_w * n_kv, 2 * h_kv * hd)
    storage.require(v_val, batch_w * n_kv, 2 * h_kv * hd)

    h_rows = layout['h_rows']
    qk, av = layout['qk'], layout['av']
    cols, reduction = layout['cols'], layout['reduction']
    mask_pitch, bias_pitch = layout['mask_pitch'], layout['bias_pitch']
    key_bytes, val_bytes = layout['key_bytes'], layout['val_bytes']
    head_stationary_bias = layout['head_stationary_bias']
    canon_biases = layout['canon_biases']
    off_factor, off_shared_bias = layout['off_factor'], layout['off_shared_bias']
    slots_base, rel_off, slot_stride = layout['slots_base'], layout['rel_off'], layout['slot_stride']
    num_slots = layout['num_slots']

    y_val = storage.allocate(batch_w * m_q, 2 * h_q * hd)
    scale_ddr = storage.place(struct.pack('<I', op.scale_bits) * cols)

    max_zero = max(
        2 * h_rows * qk if (h_rows != m_q or qk != hd) else 0,
        2 * n_kv * max(qk, av) if (qk != hd or av != hd) else 0,
        2 * h_rows * reduction if reduction != n_kv else 0,
    )
    zero_ddr = storage.place(bytes(max_zero)) if max_zero > 0 else 0

    bias_ddr_cache: dict[bytes, int] = {}
    def _bias_ddr(raw_b: bytes) -> int:
        addr = bias_ddr_cache.get(raw_b)
        if addr is None:
            packed = bytearray(h_rows * bias_pitch)
            for rr in range(m_q):
                packed[rr * bias_pitch: rr * bias_pitch + 4 * n_kv] = raw_b[rr * 4 * n_kv: (rr + 1) * 4 * n_kv]
            addr = storage.place(bytes(packed))
            bias_ddr_cache[raw_b] = addr
        return addr

    mask_ddr_cache: dict[bytes, int] = {}
    def _mask_ddr(raw_m: bytes) -> int:
        addr = mask_ddr_cache.get(raw_m)
        if addr is None:
            packed = bytearray(h_rows * mask_pitch)
            for rr in range(m_q):
                packed[rr * mask_pitch: rr * mask_pitch + n_kv] = raw_m[rr * n_kv: (rr + 1) * n_kv]
            addr = storage.place(bytes(packed))
            mask_ddr_cache[raw_m] = addr
        return addr

    def _slot_addrs(local_i: int) -> dict[str, int]:
        base = slots_base + local_i * slot_stride
        return {k: base + v for k, v in rel_off.items()}

    def _dma_mat_rows(
        name: str, *, group: str, sram: int, ddr: int,
        count: int, row_bytes: int, sram_pitch: int, ddr_pitch: int, store: bool = False,
    ) -> TileCommand:
        if count == 1:
            return dma_transfer(name, group=group, sram=sram, ddr=ddr, size=row_bytes, store=store)
        if sram_pitch == row_bytes and ddr_pitch == row_bytes:
            return dma_transfer(name, group=group, sram=sram, ddr=ddr, size=count * row_bytes, store=store)
        return dma_rows(
            name, group=group, sram=sram, ddr=ddr,
            rows=count, row_bytes=row_bytes, sram_pitch=sram_pitch, ddr_pitch=ddr_pitch, store=store,
        )

    # Choose optimal head/window iteration order:
    # - MHA + head-stationary bias: outer head `h`, inner window `w` (loads each head's bias ONCE!)
    # - GQA (`sharing > 1`): outer window `w`, KV group `g`, inner Q head `sub` (reuses packed W0/W1!)
    # - General MHA: outer window `w`, inner head `h` (maximizes Q/K/V DDR row locality)
    sharing = h_q // h_kv
    tasks: list[tuple[int, int, int, int, int]] = []  # (w, h, g, x_slot, w_slot)
    if sharing == 1 and head_stationary_bias:
        idx = 0
        for h in range(h_q):
            # Group unmasked vs masked windows in snake order across heads to maximize VPU IMEM reuse!
            w_order = sorted(
                range(batch_w),
                key=lambda w: (_extract_batched_win_mask(op.window_masks, w, h) is not None) ^ bool(h & 1),
            )
            for w in w_order:
                sl = idx % num_slots
                tasks.append((w, h, h, sl, sl))
                idx += 1
    elif sharing > 1:
        idx = 0
        kv_idx = 0
        for w in range(batch_w):
            for g in range(h_kv):
                ws = kv_idx % num_slots
                kv_idx += 1
                for sub in range(sharing):
                    xs = idx % num_slots
                    tasks.append((w, g * sharing + sub, g, xs, ws))
                    idx += 1
    else:
        idx = 0
        for w in range(batch_w):
            for h in range(h_q):
                sl = idx % num_slots
                tasks.append((w, h, h, sl, sl))
                idx += 1

    # Reserve 24 slots/page so V9/V10 OP20 IMEM loads never trigger mid-head page splits.
    raw_limit = max(32, min(page_limit, 232))
    clears_per_slot = (
        (1 if (h_rows != m_q or qk != hd) else 0)
        + (1 if qk != hd else 0)
        + (1 if av != hd else 0)
        + (1 if reduction != n_kv else 0)
    )
    ordered_sum = (op.softmax_profile == ORDERED_SOFTMAX)
    tag = op.output.name

    pages: list[tuple[TileCommand, ...]] = []
    t_pos = 0
    page_idx = 0
    total_cmds = 0
    bias_dma_count = 0

    while t_pos < len(tasks):
        # Greedily pack the maximum number of complete tasks into one self-contained page
        used_banks: set[str] = set()
        used_x_slots: set[int] = set()
        sim_bias_h: dict[str, int | None] = {'X0': None, 'X1': None}
        sim_kv_wg: dict[int, tuple[int, int]] = {}
        est_body = 0
        end_pos = t_pos
        while end_pos < len(tasks):
            w, h, g, xs, ws = tasks[end_pos]
            xg = 'X0' if (xs % 2 == 0) else 'X1'
            raw_b = _extract_batched_win_bias(op.window_biases, w, h)
            raw_m = _extract_batched_win_mask(op.window_masks, w, h)
            add_cmds = 0
            if sim_kv_wg.get(ws) != (w, g):
                add_cmds += 4  # k_ld, v_ld, k_pack, v_pack
            add_cmds += 1  # q_ld
            if raw_m is not None:
                add_cmds += 1  # mask_ld
            if raw_b is not None:
                if head_stationary_bias:
                    if sim_bias_h[xg] != h:
                        add_cmds += 1  # shared bias_ld
                else:
                    add_cmds += 1  # per-window bias_ld
            # attention_stripe: qk + scale + [score_bias] + softmax + av + c_st
            add_cmds += 5 + (1 if raw_b is not None else 0)

            next_banks = used_banks | {xg}
            next_slots = used_x_slots | {xs}
            setup_cmds = len(next_banks) + len(next_slots) * clears_per_slot
            if end_pos > t_pos and (setup_cmds + est_body + add_cmds) > raw_limit:
                break
            used_banks = next_banks
            used_x_slots = next_slots
            sim_kv_wg[ws] = (w, g)
            if head_stationary_bias and raw_b is not None:
                sim_bias_h[xg] = h
            est_body += add_cmds
            end_pos += 1

        chunk = tasks[t_pos:end_pos]
        t_pos = end_pos
        ptag = f'{tag}.p{page_idx}'
        page_idx += 1
        cmds: list[TileCommand] = []

        # 1. Self-contained page setup: scale factor + one-time per-slot tail clears
        for bank in sorted(used_banks):
            cmds.append(dma_transfer(
                f'{ptag}.fac_{bank}', group=bank, sram=off_factor, ddr=scale_ddr, size=4 * cols,
            ))
        for xs in sorted(used_x_slots):
            xg = 'X0' if (xs % 2 == 0) else 'X1'
            sl = _slot_addrs(xs // 2)
            if h_rows != m_q or qk != hd:
                if qk == hd:
                    cmds.append(dma_transfer(
                        f'{ptag}.s{xs}.qt', group=xg,
                        sram=sl['q'] + 2 * m_q * qk, ddr=zero_ddr, size=2 * (h_rows - m_q) * qk,
                    ))
                else:
                    cmds.append(dma_transfer(
                        f'{ptag}.s{xs}.qt', group=xg,
                        sram=sl['q'], ddr=zero_ddr, size=2 * h_rows * qk,
                    ))
            if qk != hd:
                cmds.append(dma_transfer(
                    f'{ptag}.s{xs}.kz', group=xg, sram=sl['k_stage'], ddr=zero_ddr, size=2 * n_kv * qk,
                ))
            if av != hd:
                cmds.append(dma_transfer(
                    f'{ptag}.s{xs}.vz', group=xg, sram=sl['v_stage'], ddr=zero_ddr, size=2 * n_kv * av,
                ))
            if reduction != n_kv:
                cmds.append(dma_transfer(
                    f'{ptag}.s{xs}.pt', group=xg, sram=sl['p'], ddr=zero_ddr, size=2 * h_rows * reduction,
                ))

        # 2. Emit pipelined heads across disjoint (X0/X1, W0/W1) slots
        loaded_bias_h: dict[str, int | None] = {'X0': None, 'X1': None}
        loaded_kv_wg: dict[int, tuple[int, int]] = {}

        for w, h, g, xs, ws in chunk:
            xg = 'X0' if (xs % 2 == 0) else 'X1'
            sl = _slot_addrs(xs // 2)
            w0_b = ws * key_bytes
            w1_b = ws * val_bytes
            htag = f'{ptag}.w{w}h{h}'
            raw_b = _extract_batched_win_bias(op.window_biases, w, h)
            raw_m = _extract_batched_win_mask(op.window_masks, w, h)

            if loaded_kv_wg.get(ws) != (w, g):
                k_ddr = k_val.address + (w * n_kv) * k_val.pitch + 2 * g * hd
                v_ddr = v_val.address + (w * n_kv) * v_val.pitch + 2 * g * hd
                cmds.append(_dma_mat_rows(
                    f'{htag}.k_ld', group=xg, sram=sl['k_stage'], ddr=k_ddr,
                    count=n_kv, row_bytes=2 * hd, sram_pitch=2 * qk, ddr_pitch=k_val.pitch,
                ))
                cmds.append(_dma_mat_rows(
                    f'{htag}.v_ld', group=xg, sram=sl['v_stage'], ddr=v_ddr,
                    count=n_kv, row_bytes=2 * hd, sram_pitch=2 * av, ddr_pitch=v_val.pitch,
                ))
                cmds.append(pack_attention_operand(
                    f'{htag}.k_pk', source_group=xg, target_group='W0',
                    tokens=n_kv, padded_tokens=cols, channels=qk,
                    source=sl['k_stage'], target=w0_b, source_stride=2 * qk, transpose=True,
                ))
                cmds.append(pack_attention_operand(
                    f'{htag}.v_pk', source_group=xg, target_group='W1',
                    tokens=n_kv, padded_tokens=reduction, channels=av,
                    source=sl['v_stage'], target=w1_b, source_stride=2 * av, transpose=False,
                ))
                loaded_kv_wg[ws] = (w, g)

            q_ddr = q_val.address + (w * m_q) * q_val.pitch + 2 * h * hd
            cmds.append(_dma_mat_rows(
                f'{htag}.q_ld', group=xg, sram=sl['q'], ddr=q_ddr,
                count=m_q, row_bytes=2 * hd, sram_pitch=2 * qk, ddr_pitch=q_val.pitch,
            ))
            if raw_m is not None:
                cmds.append(dma_transfer(
                    f'{htag}.m_ld', group=xg, sram=sl['mask'],
                    ddr=_mask_ddr(raw_m), size=h_rows * mask_pitch,
                ))
            score_bias = None
            if raw_b is not None:
                if head_stationary_bias:
                    if loaded_bias_h[xg] != h:
                        cb = canon_biases[h] if canon_biases[h] is not None else raw_b
                        cmds.append(dma_transfer(
                            f'{htag}.sb_ld', group=xg, sram=off_shared_bias,
                            ddr=_bias_ddr(cb), size=h_rows * bias_pitch,
                        ))
                        loaded_bias_h[xg] = h
                        bias_dma_count += 1
                    score_bias = ScoreBias(off_shared_bias, sl['scores'])
                else:
                    cmds.append(dma_transfer(
                        f'{htag}.b_ld', group=xg, sram=sl['bias'],
                        ddr=_bias_ddr(raw_b), size=h_rows * bias_pitch,
                    ))
                    bias_dma_count += 1
                    score_bias = ScoreBias(sl['bias'], sl['scores'])

            q_slot = QuerySlot(xg, sl['q'], sl['scores'], 0, sl['p'], sl['c'], 0)
            ops_st = attention_stripe(
                htag, q_slot, rows=h_rows, columns=n_kv, head_width=hd,
                key=w0_b, value=w1_b, weight_group='W0', value_group='W1',
                scale_shift=0,
                mask=sl['mask'] if raw_m is not None else None,
                mask_stride=mask_pitch if raw_m is not None else 0,
                score_scale=ScoreScale(off_factor, sl['scaled']),
                direct_probability=True, ordered_sum=ordered_sum,
                max_keys=1024, score_bias=score_bias,
            )
            cmds.extend(ops_st)
            c_ddr = y_val.address + (w * m_q) * y_val.pitch + 2 * h * hd
            cmds.append(_dma_mat_rows(
                f'{htag}.c_st', group=xg, sram=sl['c'], ddr=c_ddr,
                count=m_q, row_bytes=2 * hd, sram_pitch=2 * av, ddr_pitch=y_val.pitch, store=True,
            ))

        if not overlap:
            cmds = [replace(c, after=(cmds[i - 1].name,)) if i else c for i, c in enumerate(cmds)]
        total_cmds += len(cmds)
        pages.append(tuple(cmds))

    return pages, y_val, dict(
        batch=batch_w, queries=m_q, keys=n_kv, heads=h_q, kv_heads=h_kv, head_width=hd,
        stripe_rows=h_rows, num_slots=num_slots,
        head_stationary_bias=head_stationary_bias,
        unique_biases=len(bias_ddr_cache), unique_masks=len(mask_ddr_cache),
        bias_dmas=bias_dma_count,
        peak_x_bytes=layout['peak_x_bytes'],
        commands=total_cmds, pages=len(pages),
    )


LOWLEVEL_OP_TYPES = (
    DepthwiseConvOp,
    DynamicMatMulOp,
    BatchRowBroadcastOp,
    HeadLayoutOp,
    ConcatRowsOp,
    ConcatColsOp,
    SliceRowsOp,
    SliceColsOp,
    ContiguousReshapeOp,
    RowPermuteOp,
    TopKGatherCombineOp,
    SparseMoEIndirectWOp,
    W4LinearOp,
    Transpose2DBf16Op,
    V7ActivationOp,
    V7FusedAffineOp,
    V8WindowConv2DOp,
    VpuUnaryOp,
    RowArgMaxOp,
    FastBatchedAttentionOp,
)
