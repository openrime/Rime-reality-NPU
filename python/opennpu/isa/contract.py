"""Authoritative Full-Chip ISA Contract for OpenNPU-Next (`hardware/v9`).

Single source of truth shared by:
  - Compiler (`opennpu/lowering/compiler.py`, `opennpu/scheduler/engine_scheduler.py`, `cli.py`)
  - Non-circular dual verification referee & Day-0 Golden Stimulus Generator
  - `@s3-timing` Wave 4B `hardware/v9` full-chip RTL integration

Every command conforms strictly to the frozen 64-byte wire format v2 command record ABI
(`8B ctl + 56B / 14 x uint32 payload`), preserving 100% compatibility with:
  - Frozen `base_grouped_page.py` & `base_engine_graph.py` (`CORE5_DIFF=0`)
  - ZCU102 `commission.py` automatic DMA relocation (`Engine.DMA` record `w[2]` @ `+16B`)
  - `hardware/v6..v8` `OP32/33` 1D/2D hardware Micro-Loop compression
  - `hardware/v8` `OP4 flags[7]=1` 4D sliding-window / coalesced DMA load
  - `hardware/v5..v8` `OP17` sparse indirect MoE weight gather & `OP2 flags[4]` W4-g32

Three `hardware/v9` ISA extensions frozen in this contract:
  1. `OP20` (`VPU_LOAD_IMEM`, `Engine.DMA`): 64B record loading `1..256` 64-bit Wave 3B
     `device_vpu_8lane_top.sv` instructions from 16B-aligned DDR (`w[2]`, auto-relocated!)
     into VPU private IMEM `[imem_dst_word .. imem_dst_word + num_words)`.
  2. `OP21` (`VPU_LAUNCH`, `Engine.COMP`): 64B record launching `device_vpu_8lane_top.sv`
     at `start_pc` with optional hardware parameter overrides (`AGU0..AGU3` 16B-aligned
     SRAM byte bases in `w[5..8]`, `rows/cols` in `w[4]`, `SRF[0..1]` FP32 scalars in
     `w[10..11]`, row byte strides in `w[9]`), enabling static cross-tile / cross-layer
     IMEM kernel reuse & native S5 X0<->X1 bank coloring / disjoint slot packing.
  3. `OP2 flags[13:8]` (`MORPH_PE_GEMM`, `Engine.PE`): backward-compatible extension of
     `OP2` (`paired_projection`) selecting Wave 3B `device_morph_pe_256_top.sv` geometry &
     numeric mode:
       - `flags[9:8]`   : `morph_mode` (`0=16x16`, `1=4x64`, `2=4x16x4K`, `3=forbidden`)
       - `flags[10]`    : `is_int8` (WP486 dual-packed 512 INT8 MAC/cyc)
       - `flags[11]`    : `is_w4` (zero-DSP W4-g32 hardware dequant; requires `flags[4]=1`,
                          mutually exclusive with `is_int8=1`)
       - `flags[13:12]` : `k_group_enc` (`0=16`, `1=32`, `2=64`, `3=reserved/forbidden`)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand
from opennpu.lowering.matmul import align

V9_CONTRACT_VERSION = 'coupled_matrix_isa_contract_v1.0'

# ---------------------------------------------------------------------------
# Opcodes & Hardware Limits (exact match to Wave 3B signed RTL)
# ---------------------------------------------------------------------------
OP_MORPH_PE_GEMM = 2
OP_DMA_LOAD = 4
OP_DMA_STORE = 5
OP_DMA_INDEXED_ROW = 17
OP_DMA_GRIDSAMPLE = 18   # ASIC Perception Extension (`Engine.DMA`): 2D Gather + Bilinear Interpolation (RAFT / ZipDepth)
OP_DMA_UNFOLD3X3 = 19    # ASIC Perception Extension (`Engine.DMA`): 3x3 Spatial Unfold (RAFT Convex 8x Upsample / ERP Wrap-X)
OP_VPU_LOAD_IMEM = 20
OP_VPU_LAUNCH = 21
OP_DMA_PANO_PROJECT = 22 # ASIC Panoramic Projection Engine (`Engine.DMA`): NV12 -> Phase-Aligned RGB8 Resample -> L2 + NV12 DDR
OP_MICROLOOP_1D = 32
OP_MICROLOOP_2D = 33
OP_CMDQ_LOOP_CTRL = 34   # ASIC Hardware Command Queue: Autonomous iterative loop (RAFT 6-12 ConvGRU iters)
OP_CMDQ_BARRIER = 35     # ASIC Hardware Command Queue: Dual-core barrier & Gemma 4 PLE async prefetch sync

VPU_IMEM_DEPTH = 256
VPU_IMEM_WORD_BYTES = 8
VPU_LANES = 8
VPU_MAX_INPUTS = 3

# ---------------------------------------------------------------------------
# OP20 (VPU_LOAD_IMEM) Flag Bit Definitions
# ---------------------------------------------------------------------------
OP20_FLAG_HP4_BURST = 1 << 0
OP20_FLAG_INVALIDATE_TAG = 1 << 1
OP20_VALID_FLAGS_MASK = OP20_FLAG_HP4_BURST | OP20_FLAG_INVALIDATE_TAG

# ---------------------------------------------------------------------------
# OP21 (VPU_LAUNCH) Flag Bit Definitions & Kernel Kinds
# ---------------------------------------------------------------------------
OP21_FLAG_X1 = 1 << 0
OP21_FLAG_CROSS_X_EN = 1 << 1
OP21_FLAG_BF16_IN = 1 << 2
OP21_FLAG_BF16_OUT = 1 << 3
OP21_FLAG_OVERRIDE_DIMS = 1 << 4
OP21_FLAG_OVERRIDE_AGU = 1 << 5
OP21_FLAG_OVERRIDE_SCALARS = 1 << 6
OP21_IN_COUNT_SHIFT = 7
OP21_IN_COUNT_MASK = 0x7 << OP21_IN_COUNT_SHIFT
OP21_KERNEL_KIND_SHIFT = 10
OP21_KERNEL_KIND_MASK = 0x1F << OP21_KERNEL_KIND_SHIFT
OP21_FLAG_IN1_BROADCAST_ROW = 1 << 15
OP21_FLAG_IN2_BROADCAST_ROW = 1 << 16
# Wave 7A-R (`hardware/v9p1`, V9_STRIP_LEGACY=1) VPU extensions for OP12/13/15/19:
OP21_FLAG_USE_INST_DTYPE = 1 << 17      # VLD/VST respect per-instruction dec_bf16 & istride
OP21_FLAG_IN1_USE_OUT_STRIDE = 1 << 18  # AGU1 outer stride = out_row_stride_bytes (mixed dtype)
OP21_FLAG_IN2_USE_OUT_STRIDE = 1 << 19  # AGU2 outer stride = out_row_stride_bytes (mixed dtype)
OP21_FLAG_IN1_U8_MASK = 1 << 20         # AGU1 is 1B/elem uint8 mask (outer stride = w[11][15:4])
OP21_FLAG_I8_IN = 1 << 21               # Wave 12B packed: AGU0 input rows are packed 1B/elem INT8
OP21_FLAG_I8_OUT = 1 << 22              # Wave 12B packed: AGU3 output rows are packed 1B/elem INT8
OP21_VALID_FLAGS_MASK = (1 << 23) - 1

# Wave 12B OpenNPU: Software-proven per-operand dtype metadata in `aux_meta` (`w[12][31:27]`, ignored by RTL).
# Cleanly decouples actual microcode operand byte widths from hardware stride-source bit `flags[20]` (`SRF1`).
OP21_AUX_LEGACY_I8_IN = 1 << 22         # Legacy v9p4 (no flags[21]): AGU0 reads 1B/elem VLD.i8 under flags[17]
OP21_AUX_LEGACY_I8_OUT = 1 << 23        # Legacy v9p4 (no flags[22]): AGU3 writes 1B/elem VST.i8 under flags[17]
OP21_AUX_DTYPE_META_VALID = 1 << 27     # bits [31:28] encode exact compiler-emitted operand widths
OP21_AUX_IN1_BF16 = 1 << 28             # AGU1 reads 2B/elem BF16 (when not true U8 mask)
OP21_AUX_IN2_BF16 = 1 << 29             # AGU2 reads 2B/elem BF16
OP21_AUX_IN1_TRUE_U8_MASK = 1 << 30     # AGU1 reads genuine 1B/elem uint8 Softmax mask
OP21_AUX_IN1_SCALAR_LANE = 1 << 31      # AGU1 reads broadcast FP32 scalar lane (row 0 only)

VPU_KERNEL_KINDS: dict[str, int] = {
    'CUSTOM': 0,
    'RMSNORM': 1,
    'LAYERNORM': 2,
    'SWIGLU': 3,
    'SOFTMAX': 4,
    'ROPE': 5,
    'ACT': 6,
    'ELTWISE': 7,
    'FUSED_AFFINE': 8,
    'GRN': 9,
    'ADALN': 10,
    'ARGMAX': 11,
    'GROUPNORM': 12,
    # Wave 8A Breakthrough 2: Single-pass multi-op VRF fused VPU kernels (zero RTL changes!)
    'FUSED_ELTWISE2': 13,
    'FUSED_ELTWISE_ACT': 14,
    'FUSED_ACT_ELTWISE': 15,
    'FUSED_PRE_SOFTMAX': 16,
    'FUSED_PRE_RMSNORM': 17,
    'FUSED_RMSNORM_POST': 18,
    'FUSED_ACT2': 19,
}
VPU_KERNEL_KIND_NAMES: dict[int, str] = {v: k for k, v in VPU_KERNEL_KINDS.items()}

# ---------------------------------------------------------------------------
# OP2 flags[13:8] (Morph-PE 256-DSP Array) Bit Definitions
# ---------------------------------------------------------------------------
OP2_FLAG_A_X1 = 1 << 0
OP2_FLAG_B_W1 = 1 << 1
OP2_FLAG_C_X1 = 1 << 2
OP2_FLAG_BF16_OUT = 1 << 3
OP2_FLAG_LEGACY_W4 = 1 << 4
OP2_FLAG_GEMV_M1_FOLD = 1 << 7  # Stage E5 (fold): M=1 W4-g32 N-axis Vector-Fold (18 -> 10 core_clk/stripe, 0-ULP!)
OP2_MORPH_MODE_SHIFT = 8
OP2_MORPH_MODE_MASK = 0x3 << OP2_MORPH_MODE_SHIFT
OP2_FLAG_MORPH_INT8 = 1 << 10
OP2_FLAG_MORPH_W4 = 1 << 11
OP2_MORPH_KGROUP_SHIFT = 12
OP2_MORPH_KGROUP_MASK = 0x3 << OP2_MORPH_KGROUP_SHIFT
OP2_V9_VALID_FLAGS_MASK = 0x1F | (0x3F << 8)  # bits [4:0] + bits [13:8]
OP2_FOLD_VALID_FLAGS_MASK = OP2_V9_VALID_FLAGS_MASK | OP2_FLAG_GEMV_M1_FOLD  # + bit [7] gemv_m1_fold

# ASIC 12nm/6nm Multi-Precision & Dual-Core Extensions (`bits [16:14]`):
OP2_FLAG_ASIC_W8A16 = 1 << 14        # Half-speed 0.5x INT8 weight x INT16/BF16 act (DINOv3/ZipDepth/RAFT ConvGRU)
OP2_FLAG_ASIC_NATIVE_BF16 = 1 << 15  # Quarter-speed 0.25x native IEEE BF16 -> FP32 (VGGT-Mobile 3D heads)
OP2_FLAG_ASIC_TP2_REDUCE = 1 << 16   # Dual-Core L2 atomic All-Reduce writeback
OP2_ASIC_VALID_FLAGS_MASK = (
    OP2_FOLD_VALID_FLAGS_MASK
    | OP2_FLAG_ASIC_W8A16
    | OP2_FLAG_ASIC_NATIVE_BF16
    | OP2_FLAG_ASIC_TP2_REDUCE
)

MORPH_MODE_16X16 = 0
MORPH_MODE_4X64 = 1
MORPH_MODE_4X16X4K = 2
MORPH_MODE_NAMES: dict[int, str] = {
    MORPH_MODE_16X16: 'MODE0_16x16',
    MORPH_MODE_4X64: 'MODE1_4x64',
    MORPH_MODE_4X16X4K: 'MODE2_4x16x4K',
}

KGROUP_TO_ENC: dict[int, int] = {16: 0, 32: 1, 64: 2}
ENC_TO_KGROUP: dict[int, int] = {0: 16, 1: 32, 2: 64}


def _check_u32(val: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 0xFFFFFFFF):
        raise ValueError(f'{name} must be uint32, got {val!r}')
    return val


def _check_range(val: int, lo: int, hi: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= hi):
        raise ValueError(f'{name} out of range [{lo}, {hi}], got {val!r}')
    return val


# ===========================================================================
# 1. OP20 — VPU_LOAD_IMEM (`Engine.DMA`)
# ===========================================================================
def encode_op20_vpu_load_imem(
    *,
    ddr_src_byte: int,
    imem_dst_word: int,
    num_words: int,
    kernel_hash32: int,
    hp4_burst: bool = True,
    invalidate_tag: bool = True,
) -> tuple[int, ...]:
    """Encode a 14-word canonical `OP20 VPU_LOAD_IMEM` payload with strict pre-pack validation."""
    _check_u32(ddr_src_byte, 'ddr_src_byte')
    if ddr_src_byte % 16 != 0:
        raise ValueError(f'OP20 ddr_src_byte must be 16-byte aligned, got {ddr_src_byte:#x}')
    _check_range(imem_dst_word, 0, VPU_IMEM_DEPTH - 1, 'imem_dst_word')
    _check_range(num_words, 1, VPU_IMEM_DEPTH, 'num_words')
    if imem_dst_word + num_words > VPU_IMEM_DEPTH:
        raise ValueError(
            f'OP20 IMEM write [{imem_dst_word}..{imem_dst_word + num_words}) exceeds {VPU_IMEM_DEPTH}'
        )
    _check_u32(kernel_hash32, 'kernel_hash32')
    flags = (OP20_FLAG_HP4_BURST if hp4_burst else 0) | (
        OP20_FLAG_INVALIDATE_TAG if invalidate_tag else 0
    )
    return (
        OP_VPU_LOAD_IMEM,
        flags,
        ddr_src_byte,
        imem_dst_word,
        num_words,
        kernel_hash32,
        0, 0, 0, 0, 0, 0, 0, 0,
    )


def decode_op20_vpu_load_imem(payload: tuple[int, ...]) -> dict[str, Any]:
    """Decode & validate an `OP20 VPU_LOAD_IMEM` payload."""
    if len(payload) not in (6, 14):
        raise ValueError(f'OP20 payload length must be 6 or 14, got {len(payload)}')
    op, flags, ddr_src, imem_dst, num_words, khash = payload[:6]
    if op != OP_VPU_LOAD_IMEM:
        raise ValueError(f'Expected OP20 ({OP_VPU_LOAD_IMEM}), got {op}')
    if flags & ~OP20_VALID_FLAGS_MASK:
        raise ValueError(f'OP20 has illegal reserved flag bits set: {flags:#x}')
    if len(payload) == 14 and any(w != 0 for w in payload[6:]):
        raise ValueError(f'OP20 reserved words w[6..13] must be 0, got {payload[6:]}')
    _check_u32(ddr_src, 'ddr_src_byte')
    if ddr_src % 16 != 0:
        raise ValueError(f'OP20 ddr_src_byte not 16B aligned: {ddr_src:#x}')
    _check_range(imem_dst, 0, VPU_IMEM_DEPTH - 1, 'imem_dst_word')
    _check_range(num_words, 1, VPU_IMEM_DEPTH, 'num_words')
    if imem_dst + num_words > VPU_IMEM_DEPTH:
        raise ValueError(f'OP20 exceeds IMEM depth {VPU_IMEM_DEPTH}: {imem_dst} + {num_words}')
    _check_u32(khash, 'kernel_hash32')
    return {
        'op': op,
        'flags': flags,
        'hp4_burst': bool(flags & OP20_FLAG_HP4_BURST),
        'invalidate_tag': bool(flags & OP20_FLAG_INVALIDATE_TAG),
        'ddr_src_byte': ddr_src,
        'imem_dst_word': imem_dst,
        'num_words': num_words,
        'ddr_bytes': align(num_words * VPU_IMEM_WORD_BYTES, 16),
        'kernel_hash32': khash,
    }


def make_op20_command(
    name: str,
    *,
    ddr_src_byte: int,
    imem_dst_word: int,
    num_words: int,
    kernel_hash32: int,
    hp4_burst: bool = True,
    invalidate_tag: bool = True,
    after: tuple[str, ...] = (),
) -> TileCommand:
    """Build a validated `TileCommand` for `OP20 VPU_LOAD_IMEM` (`Engine.DMA`)."""
    payload = encode_op20_vpu_load_imem(
        ddr_src_byte=ddr_src_byte,
        imem_dst_word=imem_dst_word,
        num_words=num_words,
        kernel_hash32=kernel_hash32,
        hp4_burst=hp4_burst,
        invalidate_tag=invalidate_tag,
    )
    ddr_bytes = align(num_words * VPU_IMEM_WORD_BYTES, 16)
    cmd = TileCommand(
        name=name,
        engine=Engine.DMA,
        payload=payload,
        reads=(Span('DDR', ddr_src_byte, ddr_src_byte + ddr_bytes),),
        writes=(),  # Writes VPU private IMEM; ordered with OP21 via explicit `after` edges
        after=after,
    )
    validate_v9_command(cmd)
    return cmd


# ===========================================================================
# 2. OP21 — VPU_LAUNCH (`Engine.COMP`)
# ===========================================================================
def encode_op21_vpu_launch(
    *,
    x_group: str,
    start_pc: int,
    imem_words: int,
    kernel_hash32: int,
    rows: int,
    cols: int,
    agu0_sram_byte: int,
    out_sram_byte: int,
    in_count: int = 1,
    agu1_sram_byte: int = 0,
    agu2_sram_byte: int = 0,
    in_row_stride_bytes: int = 0,
    out_row_stride_bytes: int = 0,
    scalar0_f32_bits: int = 0,
    scalar1_f32_bits: int = 0,
    bf16_in: bool = True,
    bf16_out: bool = True,
    override_dims: bool = True,
    override_agu: bool = True,
    override_scalars: bool = True,
    kernel_kind: str | int = 'CUSTOM',
    in1_broadcast_row: bool = False,
    in2_broadcast_row: bool = False,
    use_inst_dtype: bool = False,
    in1_use_out_stride: bool = False,
    in2_use_out_stride: bool = False,
    in1_u8_mask: bool = False,
    i8_in: bool = False,
    i8_out: bool = False,
    aux_meta: int = 0,
    est_vpu_cycles: int = 0,
) -> tuple[int, ...]:
    """Encode a 14-word canonical `OP21 VPU_LAUNCH` payload with strict pre-pack validation."""
    if x_group not in ('X0', 'X1'):
        raise ValueError(f'OP21 x_group must be X0 or X1, got {x_group!r}')
    _check_range(start_pc, 0, VPU_IMEM_DEPTH - 1, 'start_pc')
    _check_range(imem_words, 1, VPU_IMEM_DEPTH, 'imem_words')
    if start_pc + imem_words > VPU_IMEM_DEPTH:
        raise ValueError(f'OP21 IMEM slice [{start_pc}..{start_pc + imem_words}) exceeds {VPU_IMEM_DEPTH}')
    _check_u32(kernel_hash32, 'kernel_hash32')
    _check_range(rows, 1, 0xFFFF, 'rows')
    _check_range(cols, 1, 0xFFFF, 'cols')
    _check_range(in_count, 1, VPU_MAX_INPUTS, 'in_count')
    if isinstance(kernel_kind, str):
        if kernel_kind not in VPU_KERNEL_KINDS:
            raise ValueError(f'Unknown OP21 kernel_kind {kernel_kind!r}')
        kind_code = VPU_KERNEL_KINDS[kernel_kind]
    else:
        kind_code = _check_range(kernel_kind, 0, 31, 'kernel_kind')
    if in_count < 2 and agu1_sram_byte != 0:
        raise ValueError(f'OP21 agu1_sram_byte must be 0 when in_count={in_count}')
    if in_count < 3 and agu2_sram_byte != 0:
        raise ValueError(f'OP21 agu2_sram_byte must be 0 when in_count={in_count}')

    cap = CAPACITY[x_group]
    for nm, addr in (
        ('agu0_sram_byte', agu0_sram_byte),
        ('agu1_sram_byte', agu1_sram_byte),
        ('agu2_sram_byte', agu2_sram_byte),
        ('out_sram_byte', out_sram_byte),
    ):
        _check_range(addr, 0, cap - 1, nm)
        if addr % 16 != 0:
            raise ValueError(f'OP21 {nm} must be 16-byte aligned, got {addr:#x}')
    _check_range(in_row_stride_bytes, 0, 0xFFFF, 'in_row_stride_bytes')
    _check_range(out_row_stride_bytes, 0, 0xFFFF, 'out_row_stride_bytes')
    if in_row_stride_bytes % 16 != 0 or out_row_stride_bytes % 16 != 0:
        raise ValueError(
            f'OP21 strides must be 16-byte aligned: in={in_row_stride_bytes}, out={out_row_stride_bytes}'
        )
    _check_u32(scalar0_f32_bits, 'scalar0_f32_bits')
    _check_u32(scalar1_f32_bits, 'scalar1_f32_bits')
    _check_u32(aux_meta, 'aux_meta')
    _check_u32(est_vpu_cycles, 'est_vpu_cycles')

    flags = (
        (OP21_FLAG_X1 if x_group == 'X1' else 0)
        | (OP21_FLAG_BF16_IN if bf16_in else 0)
        | (OP21_FLAG_BF16_OUT if bf16_out else 0)
        | (OP21_FLAG_OVERRIDE_DIMS if override_dims else 0)
        | (OP21_FLAG_OVERRIDE_AGU if override_agu else 0)
        | (OP21_FLAG_OVERRIDE_SCALARS if override_scalars else 0)
        | ((in_count & 0x7) << OP21_IN_COUNT_SHIFT)
        | ((kind_code & 0x1F) << OP21_KERNEL_KIND_SHIFT)
        | (OP21_FLAG_IN1_BROADCAST_ROW if in1_broadcast_row else 0)
        | (OP21_FLAG_IN2_BROADCAST_ROW if in2_broadcast_row else 0)
        | (OP21_FLAG_USE_INST_DTYPE if use_inst_dtype else 0)
        | (OP21_FLAG_IN1_USE_OUT_STRIDE if in1_use_out_stride else 0)
        | (OP21_FLAG_IN2_USE_OUT_STRIDE if in2_use_out_stride else 0)
        | (OP21_FLAG_IN1_U8_MASK if in1_u8_mask else 0)
        | (OP21_FLAG_I8_IN if i8_in else 0)
        | (OP21_FLAG_I8_OUT if i8_out else 0)
    )
    w2 = (imem_words << 16) | start_pc
    w4 = (rows << 16) | cols
    w9 = (in_row_stride_bytes << 16) | out_row_stride_bytes
    return (
        OP_VPU_LAUNCH,
        flags,
        w2,
        kernel_hash32,
        w4,
        agu0_sram_byte,
        agu1_sram_byte,
        agu2_sram_byte,
        out_sram_byte,
        w9,
        scalar0_f32_bits,
        scalar1_f32_bits,
        aux_meta,
        est_vpu_cycles,
    )


def decode_op21_vpu_launch(payload: tuple[int, ...]) -> dict[str, Any]:
    """Decode & validate a 14-word `OP21 VPU_LAUNCH` payload."""
    if len(payload) != 14:
        raise ValueError(f'OP21 payload length must be 14, got {len(payload)}')
    op, flags, w2, khash, w4, agu0, agu1, agu2, out_addr, w9, s0, s1, aux, est = payload
    if op != OP_VPU_LAUNCH:
        raise ValueError(f'Expected OP21 ({OP_VPU_LAUNCH}), got {op}')
    if flags & ~OP21_VALID_FLAGS_MASK:
        raise ValueError(f'OP21 has illegal reserved flag bits set: {flags:#x}')
    if flags & OP21_FLAG_CROSS_X_EN:
        raise ValueError('OP21 cross_x_en=1 is reserved in hardware/v9 v1.0')
    x_group = 'X1' if (flags & OP21_FLAG_X1) else 'X0'
    in_count = (flags & OP21_IN_COUNT_MASK) >> OP21_IN_COUNT_SHIFT
    _check_range(in_count, 1, VPU_MAX_INPUTS, 'in_count')
    kind_code = (flags & OP21_KERNEL_KIND_MASK) >> OP21_KERNEL_KIND_SHIFT
    if (w2 & 0x0000FF00) or (w2 & 0xFE000000):
        raise ValueError(f'OP21 w[2] reserved bits non-zero: {w2:#x}')
    start_pc = w2 & 0xFF
    imem_words = (w2 >> 16) & 0x1FF
    _check_range(imem_words, 1, VPU_IMEM_DEPTH, 'imem_words')
    if start_pc + imem_words > VPU_IMEM_DEPTH:
        raise ValueError(f'OP21 IMEM slice [{start_pc}..{start_pc + imem_words}) exceeds {VPU_IMEM_DEPTH}')
    rows = (w4 >> 16) & 0xFFFF
    cols = w4 & 0xFFFF
    _check_range(rows, 1, 0xFFFF, 'rows')
    _check_range(cols, 1, 0xFFFF, 'cols')
    in_stride = (w9 >> 16) & 0xFFFF
    out_stride = w9 & 0xFFFF
    if in_stride % 16 != 0 or out_stride % 16 != 0:
        raise ValueError(f'OP21 strides not 16B aligned: in={in_stride}, out={out_stride}')
    cap = CAPACITY[x_group]
    for nm, addr in (('agu0', agu0), ('agu1', agu1), ('agu2', agu2), ('out', out_addr)):
        if not (0 <= addr < cap) or (addr % 16 != 0):
            raise ValueError(f'OP21 {nm} invalid SRAM byte address {addr:#x}')
    if in_count < 2 and agu1 != 0:
        raise ValueError('OP21 agu1 must be 0 when in_count < 2')
    if in_count < 3 and agu2 != 0:
        raise ValueError('OP21 agu2 must be 0 when in_count < 3')
    return {
        'op': op,
        'flags': flags,
        'x_group': x_group,
        'bf16_in': bool(flags & OP21_FLAG_BF16_IN),
        'bf16_out': bool(flags & OP21_FLAG_BF16_OUT),
        'override_dims': bool(flags & OP21_FLAG_OVERRIDE_DIMS),
        'override_agu': bool(flags & OP21_FLAG_OVERRIDE_AGU),
        'override_scalars': bool(flags & OP21_FLAG_OVERRIDE_SCALARS),
        'in_count': in_count,
        'kernel_kind_code': kind_code,
        'kernel_kind': VPU_KERNEL_KIND_NAMES.get(kind_code, f'UNKNOWN_{kind_code}'),
        'in1_broadcast_row': bool(flags & OP21_FLAG_IN1_BROADCAST_ROW),
        'in2_broadcast_row': bool(flags & OP21_FLAG_IN2_BROADCAST_ROW),
        'use_inst_dtype': bool(flags & OP21_FLAG_USE_INST_DTYPE),
        'in1_use_out_stride': bool(flags & OP21_FLAG_IN1_USE_OUT_STRIDE),
        'in2_use_out_stride': bool(flags & OP21_FLAG_IN2_USE_OUT_STRIDE),
        'in1_u8_mask': bool(flags & OP21_FLAG_IN1_U8_MASK),
        'i8_in': bool(flags & OP21_FLAG_I8_IN),
        'i8_out': bool(flags & OP21_FLAG_I8_OUT),
        'start_pc': start_pc,
        'imem_words': imem_words,
        'kernel_hash32': khash,
        'rows': rows,
        'cols': cols,
        'agu0_sram_byte': agu0,
        'agu1_sram_byte': agu1,
        'agu2_sram_byte': agu2,
        'out_sram_byte': out_addr,
        'in_row_stride_bytes': in_stride,
        'out_row_stride_bytes': out_stride,
        'scalar0_f32_bits': s0,
        'scalar1_f32_bits': s1,
        'aux_meta': aux,
        'est_vpu_cycles': est,
    }


def make_op21_command(
    name: str,
    *,
    x_group: str,
    start_pc: int,
    imem_words: int,
    kernel_hash32: int,
    rows: int,
    cols: int,
    reads: tuple[Span, ...],
    writes: tuple[Span, ...],
    in_row_stride_bytes: int = 0,
    out_row_stride_bytes: int = 0,
    scalar0_f32_bits: int = 0,
    scalar1_f32_bits: int = 0,
    bf16_in: bool = True,
    bf16_out: bool = True,
    kernel_kind: str | int = 'CUSTOM',
    in1_broadcast_row: bool = False,
    in2_broadcast_row: bool = False,
    use_inst_dtype: bool = False,
    in1_use_out_stride: bool = False,
    in2_use_out_stride: bool = False,
    in1_u8_mask: bool = False,
    i8_in: bool = False,
    i8_out: bool = False,
    aux_meta: int = 0,
    est_vpu_cycles: int = 0,
    after: tuple[str, ...] = (),
) -> TileCommand:
    """Build a validated `TileCommand` for `OP21 VPU_LAUNCH` (`Engine.COMP`)."""
    if not (1 <= len(reads) <= VPU_MAX_INPUTS):
        raise ValueError(f'OP21 requires 1..{VPU_MAX_INPUTS} read spans, got {len(reads)}')
    if len(writes) != 1:
        raise ValueError(f'OP21 requires exactly 1 write span, got {len(writes)}')
    for sp in (*reads, *writes):
        if sp.space != x_group:
            raise ValueError(f'OP21 span space {sp.space!r} mismatches x_group {x_group!r}')
    agu0 = reads[0].start
    agu1 = reads[1].start if len(reads) >= 2 else 0
    agu2 = reads[2].start if len(reads) >= 3 else 0
    out_addr = writes[0].start
    payload = encode_op21_vpu_launch(
        x_group=x_group,
        start_pc=start_pc,
        imem_words=imem_words,
        kernel_hash32=kernel_hash32,
        rows=rows,
        cols=cols,
        agu0_sram_byte=agu0,
        agu1_sram_byte=agu1,
        agu2_sram_byte=agu2,
        out_sram_byte=out_addr,
        in_count=len(reads),
        in_row_stride_bytes=in_row_stride_bytes,
        out_row_stride_bytes=out_row_stride_bytes,
        scalar0_f32_bits=scalar0_f32_bits,
        scalar1_f32_bits=scalar1_f32_bits,
        bf16_in=bf16_in,
        bf16_out=bf16_out,
        kernel_kind=kernel_kind,
        in1_broadcast_row=in1_broadcast_row,
        in2_broadcast_row=in2_broadcast_row,
        use_inst_dtype=use_inst_dtype,
        in1_use_out_stride=in1_use_out_stride,
        in2_use_out_stride=in2_use_out_stride,
        in1_u8_mask=in1_u8_mask,
        i8_in=i8_in,
        i8_out=i8_out,
        aux_meta=aux_meta,
        est_vpu_cycles=est_vpu_cycles,
    )
    cmd = TileCommand(
        name=name,
        engine=Engine.COMP,
        payload=payload,
        reads=reads,
        writes=writes,
        after=after,
    )
    validate_v9_command(cmd)
    return cmd


# ===========================================================================
# 3. OP2 flags[13:8] — MORPH_PE_GEMM (`Engine.PE`)
# ===========================================================================
def encode_v9_op2_morph_flags(
    base_flags: int,
    *,
    morph_mode: int,
    is_int8: bool = False,
    is_w4: bool = False,
    k_group: int = 32,
    gemv_m1_fold: bool = False,
) -> int:
    """Encode `OP2 flags[13:8]` Morph-PE mode (and optional fold `flags[7]` M=1 W4-g32 fold) onto `base_flags[4:0]`."""
    _check_u32(base_flags, 'base_flags')
    if base_flags & ~0x1F:
        raise ValueError(f'OP2 base_flags must only use bits [4:0], got {base_flags:#x}')
    _check_range(morph_mode, 0, 2, 'morph_mode')
    if is_int8 and is_w4:
        raise ValueError('OP2 Morph-PE forbids simultaneous is_int8=1 and is_w4=1')
    if k_group not in KGROUP_TO_ENC:
        raise ValueError(f'OP2 Morph-PE k_group must be in {sorted(KGROUP_TO_ENC)}, got {k_group!r}')
    if is_w4 and k_group != 32:
        raise ValueError(f'OP2 Morph-PE W4-g32 requires k_group=32, got {k_group}')
    low_flags = base_flags
    if is_int8:
        # WP486 INT8 outputs 32-bit INT32 (`bf16_out` bit[3] MUST be 0 per core_grouped_record_ports.sv)
        low_flags &= ~OP2_FLAG_BF16_OUT
    if is_w4:
        low_flags |= OP2_FLAG_LEGACY_W4
    elif (base_flags & OP2_FLAG_LEGACY_W4) and is_int8:
        raise ValueError('Cannot set is_int8=1 when legacy W4 flag bit[4]=1 is set')
    elif base_flags & OP2_FLAG_LEGACY_W4:
        # Preserve legacy W4 contract consistency: flags[4]==1 implies is_w4=1
        is_w4 = True
        if k_group != 32:
            raise ValueError(f'Legacy W4 OP2 requires k_group=32, got {k_group}')
    if gemv_m1_fold:
        # Stage E5 (fold) record_check legality: W4-g32, !int8, morph_mode=1 (4x64), K32, flags[6:5]=0
        if not (is_w4 and (not is_int8) and morph_mode == MORPH_MODE_4X64 and k_group == 32):
            raise ValueError(
                f'OP2 gemv_m1_fold (flags[7]=1) requires W4-g32, !int8, morph_mode=1 (4x64), k_group=32; '
                f'got is_w4={is_w4}, is_int8={is_int8}, morph_mode={morph_mode}, k_group={k_group}'
            )
    k_enc = KGROUP_TO_ENC[k_group]
    return (
        low_flags
        | (OP2_FLAG_GEMV_M1_FOLD if gemv_m1_fold else 0)
        | ((morph_mode & 0x3) << OP2_MORPH_MODE_SHIFT)
        | (OP2_FLAG_MORPH_INT8 if is_int8 else 0)
        | (OP2_FLAG_MORPH_W4 if is_w4 else 0)
        | ((k_enc & 0x3) << OP2_MORPH_KGROUP_SHIFT)
    )


def decode_v9_op2_morph_flags(flags: int, *, allow_m1_fold: bool = False) -> dict[str, Any]:
    """Decode & validate `OP2` flags including `hardware/v9` bits `[13:8]` and fold `flags[7]`."""
    _check_u32(flags, 'flags')
    valid_mask = OP2_FOLD_VALID_FLAGS_MASK if allow_m1_fold else OP2_V9_VALID_FLAGS_MASK
    if flags & ~valid_mask:
        raise ValueError(f'OP2 flags contain illegal reserved bits: {flags:#x}')
    gemv_m1_fold = bool(flags & OP2_FLAG_GEMV_M1_FOLD)
    morph_mode = (flags & OP2_MORPH_MODE_MASK) >> OP2_MORPH_MODE_SHIFT
    if morph_mode == 3:
        raise ValueError(f'OP2 Morph-PE morph_mode=3 is forbidden (flags={flags:#x})')
    is_int8 = bool(flags & OP2_FLAG_MORPH_INT8)
    is_w4 = bool(flags & OP2_FLAG_MORPH_W4)
    legacy_w4 = bool(flags & OP2_FLAG_LEGACY_W4)
    bf16_out = bool(flags & OP2_FLAG_BF16_OUT)
    if is_int8 and bf16_out:
        raise ValueError(f'OP2 Morph-PE WP486 INT8 forbids bf16_out=1 (flags={flags:#x}, record_ports.sv:22)')
    if is_int8 and (is_w4 or legacy_w4):
        raise ValueError(f'OP2 Morph-PE forbids simultaneous is_int8 and is_w4 (flags={flags:#x})')
    if is_w4 != legacy_w4 and (flags >> 8) != 0:
        # Enforce strict consistency between legacy bit[4] and v9 bit[11]
        if is_w4 and not legacy_w4:
            raise ValueError(f'OP2 v9 is_w4=1 requires legacy flags[4]=1 (flags={flags:#x})')
        if legacy_w4 and not is_w4:
            raise ValueError(f'OP2 legacy flags[4]=1 with v9 bits set requires is_w4=1 (flags={flags:#x})')
    k_enc = (flags & OP2_MORPH_KGROUP_MASK) >> OP2_MORPH_KGROUP_SHIFT
    if k_enc not in ENC_TO_KGROUP:
        raise ValueError(f'OP2 Morph-PE k_group_enc=3 is reserved/forbidden (flags={flags:#x})')
    k_group = ENC_TO_KGROUP[k_enc]
    if is_w4 and k_group != 32:
        raise ValueError(f'OP2 Morph-PE W4-g32 requires k_group=32, got {k_group}')
    if gemv_m1_fold and not (is_w4 and legacy_w4 and (not is_int8) and morph_mode == MORPH_MODE_4X64 and k_group == 32):
        raise ValueError(f'OP2 gemv_m1_fold (flags[7]=1) violates Stage E5 legality (flags={flags:#x})')
    return {
        'a_group': 'X1' if (flags & OP2_FLAG_A_X1) else 'X0',
        'b_group': 'W1' if (flags & OP2_FLAG_B_W1) else 'W0',
        'c_group': 'X1' if (flags & OP2_FLAG_C_X1) else 'X0',
        'bf16_out': bool(flags & OP2_FLAG_BF16_OUT),
        'legacy_w4': legacy_w4,
        'gemv_m1_fold': gemv_m1_fold,
        'morph_mode': morph_mode,
        'morph_mode_name': MORPH_MODE_NAMES[morph_mode],
        'is_int8': is_int8,
        'is_w4': is_w4 or legacy_w4,
        'k_group': k_group,
        'precision': 'int8' if is_int8 else ('w4_g32' if (is_w4 or legacy_w4) else 'bf16'),
    }


def upgrade_op2_to_v9_morph_cmd(
    cmd: TileCommand,
    *,
    morph_mode: int,
    is_int8: bool = False,
    is_w4: bool | None = None,
    k_group: int = 32,
    gemv_m1_fold: bool = False,
) -> TileCommand:
    """Upgrade an existing `Engine.PE OP2` TileCommand to carry `hardware/v9/fold` Morph-PE flags."""
    if cmd.engine != Engine.PE or not cmd.payload or cmd.payload[0] != OP_MORPH_PE_GEMM:
        raise ValueError(f'Expected Engine.PE OP2 command, got {cmd.name} ({cmd.engine}, op={cmd.payload[:1]})')
    if gemv_m1_fold:
        m_rows = int(cmd.payload[2]) & 0xFFFF
        if m_rows != 1:
            raise ValueError(f'OP2 gemv_m1_fold=True requires M==1, got M={m_rows} in {cmd.name}')
    base_flags = cmd.payload[1] & 0x1F
    eff_w4 = bool(base_flags & OP2_FLAG_LEGACY_W4) if is_w4 is None else bool(is_w4)
    new_flags = encode_v9_op2_morph_flags(
        base_flags,
        morph_mode=morph_mode,
        is_int8=is_int8,
        is_w4=eff_w4,
        k_group=k_group,
        gemv_m1_fold=gemv_m1_fold,
    )
    upgraded = replace(cmd, payload=(cmd.payload[0], new_flags, *cmd.payload[2:]))
    validate_v9_command(upgraded, allow_m1_fold=gemv_m1_fold)
    return upgraded


# ===========================================================================
# Unified Contract Validator & Machine-Readable JSON Export (for @s3-timing)
# ===========================================================================
def validate_v9_command(
    cmd: TileCommand,
    *,
    strict_strip_legacy: bool = False,
    allow_m1_fold: bool = False,
    strict_v10_p0_pe: bool = False,
) -> dict[str, Any]:
    """Validate any `hardware/v9` / `v9p1` TileCommand against 1:1 RTL `record_ports/record_check` predicates."""
    if not cmd.payload:
        raise ValueError(f'{cmd.name}: empty payload')
    if len(cmd.payload) > 14:
        raise ValueError(f'{cmd.name}: payload length {len(cmd.payload)} exceeds 14-word (64B) wire format v2 limit')
    for idx, w in enumerate(cmd.payload):
        _check_u32(w, f'{cmd.name}.payload[{idx}]')

    op = cmd.payload[0]
    if op == OP_VPU_LOAD_IMEM:
        if cmd.engine != Engine.DMA:
            raise ValueError(f'{cmd.name}: OP20 must run on Engine.DMA, got {cmd.engine}')
        info = decode_op20_vpu_load_imem(cmd.payload)
        if len(cmd.reads) != 1 or cmd.reads[0].space != 'DDR':
            raise ValueError(f'{cmd.name}: OP20 must have exactly 1 DDR read span')
        if cmd.reads[0].start != info['ddr_src_byte']:
            raise ValueError(f'{cmd.name}: OP20 read span start mismatches ddr_src_byte')
        if (cmd.reads[0].end - cmd.reads[0].start) < info['num_words'] * VPU_IMEM_WORD_BYTES:
            raise ValueError(f'{cmd.name}: OP20 read span shorter than num_words*8')
        if cmd.writes:
            raise ValueError(f'{cmd.name}: OP20 writes private IMEM and must have empty SRAM/DDR writes')
        return info

    if op == OP_VPU_LAUNCH:
        if cmd.engine != Engine.COMP:
            raise ValueError(f'{cmd.name}: OP21 must run on Engine.COMP, got {cmd.engine}')
        info = decode_op21_vpu_launch(cmd.payload)
        if len(cmd.reads) != info['in_count']:
            raise ValueError(f'{cmd.name}: OP21 reads len {len(cmd.reads)} != in_count {info["in_count"]}')
        if len(cmd.writes) != 1:
            raise ValueError(f'{cmd.name}: OP21 writes len {len(cmd.writes)} != 1')
        x_cap = CAPACITY[info['x_group']]
        expected_addrs = (info['agu0_sram_byte'], info['agu1_sram_byte'], info['agu2_sram_byte'])
        for ri, r in enumerate(cmd.reads):
            if r.space != info['x_group']:
                raise ValueError(f'{cmd.name}: OP21 read[{ri}] space {r.space} != {info["x_group"]}')
            if r.start != expected_addrs[ri]:
                raise ValueError(f'{cmd.name}: OP21 read[{ri}] start {r.start:#x} != agu{ri} {expected_addrs[ri]:#x}')
            if r.end > x_cap:
                raise ValueError(f'{cmd.name}: OP21 read[{ri}] end {r.end:#x} exceeds {info["x_group"]} capacity {x_cap:#x}')
        w0 = cmd.writes[0]
        if w0.space != info['x_group'] or w0.start != info['out_sram_byte']:
            raise ValueError(f'{cmd.name}: OP21 write span mismatches x_group/out_sram_byte')
        if w0.end > x_cap:
            raise ValueError(f'{cmd.name}: OP21 write end {w0.end:#x} exceeds {info["x_group"]} capacity {x_cap:#x}')
        # P1-3 + Wave 12B OpenNPU/P1: Explicit AGU endpoint bounds AND row-pitch non-overlap checks mirroring
        # `core_grouped_record_check.sv` (`vpu_ok`):
        # - When `use_inst_dtype=1` (`flags[17]`), RTL conservatively checks 4B/elem last-row tail width!
        # - For row-pitch non-overlap (`rows > 1`), validate against actual microcode row width (fail-closed
        #   4B/elem output width when `use_inst_dtype=1` lacks `OP21_AUX_DTYPE_META_VALID`!).
        rows = info['rows']
        cols = info['cols']
        use_id = bool(info['use_inst_dtype'])
        aux = int(info['aux_meta'])
        has_dtype_meta = bool(aux & OP21_AUX_DTYPE_META_VALID)
        is_true_u8_mask = (
            bool(aux & OP21_AUX_IN1_TRUE_U8_MASK)
            if has_dtype_meta
            else (bool(info['in1_u8_mask']) and info['kernel_kind'] in ('SOFTMAX', 'FUSED_PRE_SOFTMAX'))
        )
        eff_i8_in = bool(info['i8_in']) or (has_dtype_meta and use_id and bool(aux & OP21_AUX_LEGACY_I8_IN))
        eff_i8_out = bool(info['i8_out']) or (has_dtype_meta and use_id and bool(aux & OP21_AUX_LEGACY_I8_OUT))
        nom_in0_eb = 1 if eff_i8_in else (2 if info['bf16_in'] else 4)
        nom_out_eb = 1 if eff_i8_out else (2 if info['bf16_out'] else 4)
        in0_bound_eb = 4 if use_id else nom_in0_eb
        out_bound_eb = 4 if use_id else nom_out_eb
        in_row_b = align(in0_bound_eb * cols, 16)
        out_row_b = 16 if info['kernel_kind'] == 'ARGMAX' else align(out_bound_eb * cols, 16)
        in0_min_row_b = align(nom_in0_eb * cols, 16)
        out_min_row_b = 16 if info['kernel_kind'] == 'ARGMAX' else align(
            (nom_out_eb if (not use_id or has_dtype_meta) else 4) * cols, 16,
        )
        in1_eb = (
            1 if is_true_u8_mask else (
                (2 if (aux & OP21_AUX_IN1_BF16) else 4) if has_dtype_meta else nom_in0_eb
            )
        )
        in1_min_row_b = align(in1_eb * cols, 16)
        in1_bound_row_b = align(cols, 16) if is_true_u8_mask else max(in1_min_row_b, in_row_b if use_id else in1_min_row_b)
        in2_eb = (2 if (aux & OP21_AUX_IN2_BF16) else 4) if has_dtype_meta else nom_in0_eb
        in2_min_row_b = align(in2_eb * cols, 16)
        in2_bound_row_b = max(in2_min_row_b, in_row_b if use_id else in2_min_row_b)

        in_st_raw = info['in_row_stride_bytes']
        out_st_raw = info['out_row_stride_bytes']
        in_st = in_st_raw or in_row_b
        out_st = out_st_raw or out_row_b
        if rows > 1:
            if in_st_raw > 0 and in_st_raw < in0_min_row_b:
                raise ValueError(
                    f'{cmd.name}: OP21 in_row_stride_bytes {in_st_raw} < row width {in0_min_row_b} '
                    f'(rows={rows}, cols={cols})'
                )
            if use_id and not has_dtype_meta and in_st_raw > 0:
                implied_in0_w = (cmd.reads[0].end - cmd.reads[0].start) - (rows - 1) * in_st_raw
                if implied_in0_w > in_st_raw:
                    raise ValueError(
                        f'{cmd.name}: OP21 flags[17] input span implies row width {implied_in0_w} > stride {in_st_raw}'
                    )
            if info['kernel_kind'] != 'ARGMAX' and out_st_raw > 0 and out_st_raw < out_min_row_b:
                raise ValueError(
                    f'{cmd.name}: OP21 out_row_stride_bytes {out_st_raw} < row width {out_min_row_b} '
                    f'(rows={rows}, cols={cols}, use_inst_dtype={use_id})'
                )
            if info['in_count'] >= 2 and not info['in1_broadcast_row']:
                if info['in1_u8_mask']:
                    if (info['scalar1_f32_bits'] & 0xF) != 0:
                        raise ValueError(
                            f'{cmd.name}: OP21 flags[20] SRF1 stride {info["scalar1_f32_bits"]:#x} not 16B aligned'
                        )
                    st1_chk = info['scalar1_f32_bits'] & 0xFFF0
                else:
                    st1_chk = out_st_raw if info['in1_use_out_stride'] else in_st_raw
                if st1_chk > 0 and st1_chk < in1_min_row_b:
                    raise ValueError(
                        f'{cmd.name}: OP21 AGU1 stride {st1_chk} < row width {in1_min_row_b} '
                        f'(rows={rows}, cols={cols}, true_u8_mask={is_true_u8_mask})'
                    )
            if info['in_count'] >= 3 and not info['in2_broadcast_row']:
                st2_chk = out_st_raw if info['in2_use_out_stride'] else in_st_raw
                if st2_chk > 0 and st2_chk < in2_min_row_b:
                    raise ValueError(
                        f'{cmd.name}: OP21 AGU2 stride {st2_chk} < row width {in2_min_row_b} '
                        f'(rows={rows}, cols={cols})'
                    )

        if info['agu0_sram_byte'] + (rows - 1) * in_st + in_row_b > x_cap:
            raise ValueError(f'{cmd.name}: OP21 AGU0 endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
        if info['in_count'] >= 2:
            if info['in1_broadcast_row']:
                if info['agu1_sram_byte'] + in1_bound_row_b > x_cap:
                    raise ValueError(f'{cmd.name}: OP21 AGU1 broadcast endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
            else:
                if info['in1_u8_mask']:
                    u8m_st = info['scalar1_f32_bits'] & 0xFFF0
                    st1 = u8m_st if u8m_st > 0 else in1_bound_row_b
                else:
                    st1 = out_st if info['in1_use_out_stride'] else in_st
                if info['agu1_sram_byte'] + (rows - 1) * st1 + in1_bound_row_b > x_cap:
                    raise ValueError(f'{cmd.name}: OP21 AGU1 endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
        if info['in_count'] >= 3:
            if info['in2_broadcast_row']:
                if info['agu2_sram_byte'] + in2_bound_row_b > x_cap:
                    raise ValueError(f'{cmd.name}: OP21 AGU2 broadcast endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
            else:
                st2 = out_st if info['in2_use_out_stride'] else in_st
                if info['agu2_sram_byte'] + (rows - 1) * st2 + in2_bound_row_b > x_cap:
                    raise ValueError(f'{cmd.name}: OP21 AGU2 endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
        if info['kernel_kind'] != 'ARGMAX':
            if info['out_sram_byte'] + (rows - 1) * out_st + out_row_b > x_cap:
                raise ValueError(f'{cmd.name}: OP21 AGU3 output endpoint exceeds {info["x_group"]} capacity {x_cap:#x}')
        # P2-3: RowBuf capacity bounds check (512 vectors total; in-place Softmax supports up to 512 vectors = 4096 cols)
        if info['kernel_kind'] in ('SOFTMAX', 'FUSED_PRE_SOFTMAX') and cols > 4096:
            raise ValueError(f'{cmd.name}: OP21 {info["kernel_kind"]} cols={cols} exceeds 512-vector RowBuf limit (4096)')
        if info['kernel_kind'] in ('RMSNORM', 'LAYERNORM', 'FUSED_PRE_RMSNORM', 'FUSED_RMSNORM_POST') and cols > 4096:
            raise ValueError(f'{cmd.name}: OP21 {info["kernel_kind"]} cols={cols} exceeds 512-vector RowBuf limit (4096)')
        is_vstream_op = bool((info['aux_meta'] >> 26) & 1)
        in0_eb = 1 if info['i8_in'] else (2 if info['bf16_in'] else 4)
        out_eb = 1 if info['i8_out'] else (2 if info['bf16_out'] else 4)
        for r_idx, r in enumerate(cmd.reads):
            if r.space == w0.space and r.start < w0.end and w0.start < r.end:
                # Allow strictly monotonic forward-streaming VSTREAM in-place on reads[0] ONLY
                # (same base address, shrinking or equal byte rate & row stride, single-pass elementwise:
                # hardware pipeline latency guarantees write(t) strictly trails read(t) for every vector t!).
                safe_inplace_vstream = (
                    is_vstream_op
                    and r_idx == 0
                    and info['kernel_kind'] in (
                        'ACT', 'ELTWISE', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE',
                        'FUSED_AFFINE', 'FUSED_ELTWISE2',
                    )
                    and r.start == w0.start
                    and w0.end <= r.end
                    and out_eb <= in0_eb
                    and (rows <= 1 or (out_st == in_st if out_eb == in0_eb else out_st <= in_st))
                )
                if not safe_inplace_vstream:
                    raise ValueError(f'{cmd.name}: OP21 input span {r} aliases output span {w0}')
        return info

    if cmd.engine == Engine.PE and op == OP_MORPH_PE_GEMM:
        if len(cmd.payload) < 8:
            raise ValueError(f'{cmd.name}: OP2 payload length {len(cmd.payload)} < 8')
        if strict_strip_legacy and ((cmd.payload[1] >> 8) & 0x3F) == 0:
            raise ValueError(f'{cmd.name}: legacy OP2 flags[13:8]==0 forbidden under V9_STRIP_LEGACY=1')
        info = decode_v9_op2_morph_flags(cmd.payload[1], allow_m1_fold=allow_m1_fold)
        m_rows = cmd.payload[2] & 0xFFFF
        n_cols = (cmd.payload[2] >> 16) & 0xFFFF
        k_dim = cmd.payload[3]
        a_addr = cmd.payload[4]
        b_addr = cmd.payload[5]
        c_addr = cmd.payload[6]
        c_stride = cmd.payload[7]
        if m_rows == 0 or n_cols == 0 or k_dim == 0:
            raise ValueError(f'{cmd.name}: OP2 dimensions must be > 0, got ({m_rows}, {n_cols}, {k_dim})')
        # 1:1 mirror of `core_grouped_record_check.sv:130-137` (`pe_morph_ok`)
        if k_dim > 12288:
            raise ValueError(f'{cmd.name}: OP2 k={k_dim} exceeds RTL limit 12288 (record_check.sv:133)')
        if info['is_w4'] or info['is_int8']:
            if n_cols % 32 != 0:
                raise ValueError(
                    f'{cmd.name}: OP2 {info["precision"]} requires N%32==0, got N={n_cols} (record_check.sv:131)'
                )
            if k_dim < 32 or k_dim % 32 != 0:
                raise ValueError(
                    f'{cmd.name}: OP2 {info["precision"]} requires K>=32 and K%32==0, got K={k_dim} (record_check.sv:132)'
                )
        else:
            if n_cols % 16 != 0:
                raise ValueError(f'{cmd.name}: OP2 BF16/BFP requires N%16==0, got N={n_cols} (record_check.sv:131)')
            if k_dim < 16 or k_dim % 16 != 0:
                raise ValueError(f'{cmd.name}: OP2 BF16/BFP requires K>=16 and K%16==0, got K={k_dim} (record_check.sv:132)')
            # REPORT_002 P0-PE: closed in packed RTL (`matrix_morph_pe_frontend.sv` 11/11 0-ULP);
            # enforce optional guard only when explicitly targeting legacy unpatched `v10` RTL.
            if strict_v10_p0_pe and m_rows > 1 and (k_dim % 32) != 0:
                raise ValueError(
                    f'{cmd.name}: OP2 multi-row BF16 (M={m_rows}) requires K%32==0 (REPORT_002 P0-PE guard), got K={k_dim}'
                )
        if (a_addr % 64) != 0 or (b_addr % 64) != 0:
            raise ValueError(f'{cmd.name}: OP2 requires 64B-aligned A ({a_addr:#x}) and B ({b_addr:#x}) (record_check.sv:134)')
        if (c_addr % 16) != 0 or (c_stride % 16) != 0 or c_stride >= (1 << 20):
            raise ValueError(f'{cmd.name}: OP2 invalid C alignment/stride ({c_addr:#x}, {c_stride}) (record_check.sv:133-134)')
        result_row = (2 if info['bf16_out'] else 4) * n_cols
        if c_stride < result_row:
            raise ValueError(f'{cmd.name}: OP2 c_stride {c_stride} < result_row {result_row} (record_check.sv:133)')
        x_cap = CAPACITY[info['a_group']]
        w_cap = CAPACITY[info['b_group']]
        a_bytes = m_rows * k_dim * (1 if info['is_int8'] else 2)
        if info['is_w4']:
            # W4-g32 layout: (N/32) panels * (K/32) groups * 32 rows * 18 bytes = N * K * 9 / 16
            b_bytes = (n_cols * k_dim * 9) // 16
        elif info['is_int8']:
            b_bytes = n_cols * k_dim
        else:
            b_bytes = 2 * n_cols * k_dim
        c_row_aligned = align(result_row, 16)
        c_end = c_addr + (m_rows - 1) * c_stride + c_row_aligned
        a_end = a_addr + a_bytes
        b_end = b_addr + b_bytes
        if a_end > x_cap or b_end > w_cap or c_end > CAPACITY[info['c_group']]:
            raise ValueError(
                f'{cmd.name}: OP2 SRAM bounds exceeded: a_end={a_end:#x}/{x_cap:#x}, '
                f'b_end={b_end:#x}/{w_cap:#x}, c_end={c_end:#x}/{CAPACITY[info["c_group"]]:#x}'
            )
        if info['a_group'] == info['c_group'] and a_addr < c_end and c_addr < a_end:
            raise ValueError(f'{cmd.name}: OP2 A [{a_addr:#x},{a_end:#x}) aliases C [{c_addr:#x},{c_end:#x})')
        if len(cmd.reads) != 2 or len(cmd.writes) != 1:
            raise ValueError(f'{cmd.name}: OP2 must have 2 reads and 1 write')
        if cmd.reads[0].space != info['a_group'] or cmd.reads[1].space != info['b_group'] or cmd.writes[0].space != info['c_group']:
            raise ValueError(f'{cmd.name}: OP2 span spaces mismatch decoded flags {info}')
        return {**info, 'm': m_rows, 'n': n_cols, 'k': k_dim}

    if strict_strip_legacy and cmd.engine == Engine.DMA and op == OP_DMA_LOAD and (cmd.payload[1] & 4):
        raise ValueError(f'{cmd.name}: legacy OP4 DPB1 (flags[2]=1) forbidden under V9_STRIP_LEGACY=1')
    if strict_strip_legacy and cmd.engine == Engine.COMP and op in (3, 6, 11, 12, 13, 14, 15, 16, 19):
        raise ValueError(f'{cmd.name}: legacy math COMP OP{op} forbidden under V9_STRIP_LEGACY=1')
    return {'op': op, 'engine': int(cmd.engine), 'legacy_passthrough': True}


def export_v9_isa_contract_spec() -> dict[str, Any]:
    """Export the frozen machine-readable `hardware/v9` ISA contract for `@s3-timing` RTL signoff."""
    return {
        'contract_version': V9_CONTRACT_VERSION,
        'record_abi': {
            'bytes_per_record': 64,
            'ctl_header_bytes': 8,
            'payload_words_u32': 14,
            'zcu102_relocation_rule': 'Engine.DMA (engine=2) w[2] at record+16B is auto-relocated by commission.py',
            'microloop_2d_compatible': True,
            'frozen_core_backend_compatible': True,
        },
        'wave3b_silicon_engines': {
            'vpu': {
                'rtl_top': 'device_vpu_8lane_top.sv',
                'signed_fmax_mhz': 200.6,
                'lanes': VPU_LANES,
                'imem_depth_words': VPU_IMEM_DEPTH,
                'imem_word_bits': 64,
                'rowbuf_depth_words': 512,
                'vrf_regs': 16,
                'srf_regs': 16,
                'agus': 4,
            },
            'morph_pe': {
                'rtl_top': 'device_morph_pe_256_top.sv',
                'dsp48e2': 256,
                'bfp_mac_per_cycle': 256,
                'int8_mac_per_cycle': 512,
                'modes': {
                    '0': {'name': 'MODE0_16x16', 'bfp_tile': [16, 16, 1], 'int8_tile': [16, 32, 1]},
                    '1': {'name': 'MODE1_4x64', 'bfp_tile': [4, 64, 1], 'int8_tile': [4, 128, 1]},
                    '2': {'name': 'MODE2_4x16x4K', 'bfp_tile': [4, 16, 4], 'int8_tile': [4, 32, 4]},
                },
            },
        },
        'opcodes': {
            'OP20_VPU_LOAD_IMEM': {
                'opcode': OP_VPU_LOAD_IMEM,
                'engine': 'DMA (2)',
                'words': {
                    'w[0]': '20 (OP_VPU_LOAD_IMEM)',
                    'w[1]': 'flags: bit[0]=hp4_burst, bit[1]=invalidate_tag, bits[31:2]=0',
                    'w[2]': 'ddr_src_byte (16B-aligned, ZCU102 auto-relocated)',
                    'w[3]': 'imem_dst_word (0..255)',
                    'w[4]': 'num_words (1..256, imem_dst_word + num_words <= 256)',
                    'w[5]': 'kernel_hash32 (SHA-256[31:0] of packed 64-bit VPU IMEM stream)',
                    'w[6..13]': '0 (reserved)',
                },
                'ordering': 'Writes private VPU IMEM; consumer OP21 waits on OP20 via Engine.DMA retirement sequence (TileCommand.after)',
            },
            'OP21_VPU_LAUNCH': {
                'opcode': OP_VPU_LAUNCH,
                'engine': 'COMP (1)',
                'words': {
                    'w[0]': '21 (OP_VPU_LAUNCH)',
                    'w[1]': (
                        'flags: bit[0]=x_group(0=X0,1=X1), bit[1]=cross_x_en(0), '
                        'bit[2]=bf16_in, bit[3]=bf16_out, bit[4]=override_dims, '
                        'bit[5]=override_agu, bit[6]=override_scalars, bits[9:7]=in_count(1..3), '
                        'bits[14:10]=kernel_kind(0..31), bit[15]=in1_broadcast_row, '
                        'bit[16]=in2_broadcast_row, bits[31:17]=0'
                    ),
                    'w[2]': '(imem_words[24:16] << 16) | start_pc[7:0]',
                    'w[3]': 'kernel_hash32 (must match resident OP20 kernel at start_pc)',
                    'w[4]': '(rows[31:16] << 16) | cols[15:0]',
                    'w[5]': 'agu0_sram_byte (16B-aligned primary read base in x_group)',
                    'w[6]': 'agu1_sram_byte (16B-aligned secondary read base in x_group, or 0)',
                    'w[7]': 'agu2_sram_byte (16B-aligned tertiary read base in x_group, or 0)',
                    'w[8]': 'out_sram_byte (16B-aligned write base in x_group)',
                    'w[9]': '(in_row_stride_bytes[31:16] << 16) | out_row_stride_bytes[15:0] (16B-aligned, 0=packed)',
                    'w[10]': 'scalar0_f32_bits (IEEE-754 FP32 preloaded into SRF[0])',
                    'w[11]': 'scalar1_f32_bits (IEEE-754 FP32 preloaded into SRF[1])',
                    'w[12]': 'aux_meta (op submode / causal / head_dim / tile row offset)',
                    'w[13]': 'est_vpu_cycles (static 8-lane VPU cycle budget)',
                },
                'kernel_kinds': VPU_KERNEL_KINDS,
            },
            'OP2_MORPH_PE_GEMM': {
                'opcode': OP_MORPH_PE_GEMM,
                'engine': 'PE (0)',
                'flags_extension': {
                    'bits[4:0]': 'legacy OpenNPU/DEVICE_v5..v8 flags (a_x1, b_w1, c_x1, bf16_out, legacy_w4)',
                    'bits[7:5]': '0 (reserved)',
                    'bits[9:8]': 'morph_mode (0=16x16, 1=4x64, 2=4x16x4K, 3=forbidden)',
                    'bit[10]': 'is_int8 (1=WP486 512 INT8 MAC/cyc; mutually exclusive with is_w4)',
                    'bit[11]': 'is_w4 (1=zero-DSP W4-g32 dequant; must mirror bit[4]=1 and k_group=32)',
                    'bits[13:12]': 'k_group_enc (0=16, 1=32, 2=64, 3=forbidden)',
                    'bits[31:14]': '0 (reserved)',
                },
            },
            'PRESERVED_V5_TO_V8_OPCODES': {
                'OP4_flags7_4D_WINDOW': 'Preserved 100% verbatim from hardware/v8',
                'OP17_SPARSE_MOE_INDIRECT_W': 'Preserved 100% verbatim from hardware/v5..v8',
                'OP32_OP33_MICROLOOP_2D': 'Preserved 100% verbatim from hardware/v6..v8',
            },
        },
        'numeric_contracts': {
            'VPU_RED8_Q38': VPU_RED8_Q38_CONTRACT,
        },
    }


# ---------------------------------------------------------------------------
# VPU `u_red8` Q38 Two-Band Reduction Numerical Contract (REPORT_012 + REPORT_004C P1 + Opus P2-1 Closure)
# ---------------------------------------------------------------------------
VPU_RED8_Q38_BAND_SHIFT_BITS = 38
VPU_RED8_Q38_SIGNED_1ULP_HEADROOM_BITS = 10   # M=1 & A_max/|sum| <= 2^10 => mathematically proven <= 1 ULP
VPU_RED8_Q38_SIGNED_8ULP_HEADROOM_BITS = 14   # M=1 & A_max/|sum| <= 2^14 => mathematically proven <= 8 ULP (NOT 0.5 ULP!)
VPU_RED8_Q38_SIGNED_HEADROOM_BITS = VPU_RED8_Q38_SIGNED_8ULP_HEADROOM_BITS
VPU_RED8_SUM_SQ_MANTISSA_BITS = 16            # device_vpu_reduce8.sv:165-166 sq_m17 = {1'b1, in_vec[32*gl+7 +: 16]}
VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR = 2.0 ** -15  # One-sided truncation bound for 17x17 DSP48E2 squarer (~3.05e-5)

VPU_RED8_Q38_CONTRACT: dict[str, Any] = {
    'rtl_module': 'device_vpu_reduce8.sv',
    'band_boundary_exp_diff': VPU_RED8_Q38_BAND_SHIFT_BITS,
    'high_band_frac_bits': VPU_RED8_Q38_BAND_SHIFT_BITS,
    'signed_1ulp_headroom_bits': VPU_RED8_Q38_SIGNED_1ULP_HEADROOM_BITS,
    'signed_8ulp_headroom_bits': VPU_RED8_Q38_SIGNED_8ULP_HEADROOM_BITS,
    'extra_precision_bits_vs_fp32': VPU_RED8_Q38_SIGNED_8ULP_HEADROOM_BITS,
    'sum_sq_mantissa_frac_bits': VPU_RED8_SUM_SQ_MANTISSA_BITS,
    'sum_sq_max_rel_trunc_err': VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR,
    'analytical_abs_error_formula': '|hw_sum - exact_sum| <= 8 * M * 2^-37 * A_max + 0.5 * ulp(exact_sum)',
    'non_negative_reductions': (
        'Softmax exp(x-max) (non-negative VRED_SUM): zero signed cancellation, Q38 error <= 2^-23 '
        '(RelL2 <= 5e-6). RMSNorm / L2-Norm SUM_SQ: zero signed cancellation, but device_vpu_reduce8.sv:165-166 '
        'truncates each FP32 mantissa to top 16 fractional bits ({1\'b1, mant[22:7]}) before the 17x17 DSP48E2 '
        'squarer, introducing a one-sided non-positive per-term error <= 2^-15 (~3.05e-5).'
    ),
    'rmsnorm_sum_sq_truncation_disclosure': (
        'device_vpu_reduce8.sv:165-166 sq_m17={1\'b1, in_vec[32*gl+7 +: 16]} truncates the 7 LSBs of each FP32 '
        'significand before squaring, giving 0 <= (x^2 - fl_sq(x^2)) / x^2 <= 2^-15 (one-sided negative bias, '
        'no signed cancellation) over the normal-product domain |x| >= 2^-63.'
    ),
    'sum_sq_normal_input_min_abs': float(2.0 ** -63),
    'sum_sq_underflow_ftz_disclosure': (
        'device_vpu_reduce8.sv:234-242 flushes subnormal inputs (|x| < 2^-126) and underflowed square products '
        '(|x| < 2^-63 => x^2 < 2^-126) to zero; inputs with |x| < 2^-63 are excluded from the <=2^-15 normal '
        'SUM_SQ contract unless their flushed mass is negligible, and flushed square mass is always included in abs_error_upper_bound.'
    ),
    'fp32_overflow_policy': (
        'Finite inputs whose exact sum or sum-of-squares overflows IEEE-754 binary32 (|S| >= 2^128, or |x| >= 2^64 in SUM_SQ) '
        'saturate to +/-Inf in device_vpu_reduce8.sv and are explicitly classified out_of_contract_fp32_overflow.'
    ),
    'signed_vred_sum_guarantee': (
        'For signed VRED_SUM over M beats (8M lanes, peak A_max = max|x_i|, exact sum S), per-lane towards-zero '
        'Q38 shift truncation + cross-beat slot alignment obeys the provable analytical upper bound '
        '|err| <= 8 * M * 2^-37 * A_max + 0.5 * ulp(S). Therefore for single-beat (M=1): '
        '(a) A_max / |S| <= 2^10 guarantees <= 1 ULP; '
        '(b) A_max / |S| <= 2^14 guarantees <= 8 ULP (explicitly NOT 0.5-ULP / full 24-bit, closing REPORT_004C '
        'signed6 5-ULP witness); '
        '(c) zero-truncation single-band or exact two-band fallback guarantees <= 0.5 ULP (exact RNE pack).'
    ),
    'out_of_contract_signed_cancellation': (
        'Single-pass VRED_SUM does NOT promise tight relative accuracy on multi-tier signed cancellation inputs '
        'where A_max / |S| > 2^14 with non-zero shift truncation or discarded low-band residual '
        '(e.g. band1/band2/band4/band7 or signed14).'
    ),
}


def _fp32_ulp_at(val: float) -> float:
    """Return IEEE-754 binary32 ULP spacing at finite `val` (minimum subnormal 2^-149 at 0)."""
    import math as _m
    a = abs(float(val))
    if not _m.isfinite(a):
        return float('inf')
    if a == 0.0 or a < float(2.0 ** -126):
        return float(2.0 ** -149)
    exp = _m.floor(_m.log2(a))
    return float(2.0 ** (exp - 23))


def classify_vpu_red8_q38_vector(
    values: tuple[float, ...] | list[float],
    *,
    num_beats: int | None = None,
    mode: str = 'vred_sum',
) -> dict[str, Any]:
    """Classify an FP32 reduction vector against the `device_vpu_reduce8.sv` Q38 two-band contract.

    Implements the provable analytical error bound closing `REPORT_004C §A1.3` (P1) and `Opus P2-1`:
      - `mode == 'sum_sq'` (`RMSNorm / L2-Norm` via `device_vpu_reduce8.sv:165-166`):
          non-negative with one-sided 16-bit mantissa squarer truncation bound `<= 2^-15`;
      - `non_negative` (all terms >= 0 or <= 0):
          zero signed cancellation, Q38 error `<= 2^-23` (`RelL2 <= 5e-6`);
      - `exact_single_band_q38` / `exact_two_band_fallback` (`M == 1`, zero shift truncation & zero band drop):
          exact Q38 sum before RNE pack -> `<= 0.5 ULP`;
      - `within_signed_1ulp_headroom` (`M == 1`, `A_max / |sum| <= 2^10`):
          mathematically proven `<= 1 ULP` (even across binade boundaries);
      - `within_signed_8ulp_headroom` (`M == 1`, `A_max / |sum| <= 2^14`):
          mathematically proven `<= 8 ULP` (replaces revoked 0.5-ULP claim; covers `signed0/6/9/11`);
      - `signed_multi_beat_bounded` (`M > 1`, `8 * M * 2^-37 * A_max <= 8 * ulp(sum)`):
          multi-beat signed sum with proven `<= 8 ULP + 0.5 ULP` analytical bound;
      - `out_of_contract_cross_band`:
          signed cancellation outside the provable relative-accuracy contract (analytical `abs_error_upper_bound`
          is still reported transparently).
    """
    from fractions import Fraction as _Frac
    import math as _m
    import struct as _st

    if mode not in ('vred_sum', 'sum_sq'):
        raise ValueError(f'Unknown u_red8 mode {mode!r}; expected vred_sum or sum_sq')

    f32s = [_st.unpack('<f', _st.pack('<f', float(v)))[0] for v in values]
    m_beats = int(num_beats) if num_beats is not None else max(1, (len(f32s) + 7) // 8)
    if m_beats < 1:
        raise ValueError(f'num_beats must be >= 1, got {m_beats}')

    if any(not _m.isfinite(x) for x in f32s):
        return {
            'in_contract': False,
            'regime': 'non_finite',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': float('inf'),
            'max_abs': float('inf'),
            'exact_sum': float('nan'),
            'abs_error_upper_bound': float('inf'),
            'guaranteed_max_ulp': None,
            'guaranteed_rel_bound': None,
        }

    nz = [x for x in f32s if x != 0.0]
    if not nz:
        return {
            'in_contract': True,
            'regime': 'zero',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': 0.0,
            'max_abs': 0.0,
            'exact_sum': 0.0,
            'abs_error_upper_bound': 0.0,
            'guaranteed_max_ulp': 0.0,
            'guaranteed_rel_bound': 0.0,
        }

    _FP32_OVF_LIMIT = _Frac(2) ** 128 - (_Frac(2) ** 103)  # (2 - 2^-24) * 2^127: IEEE-754 binary32 RNE overflow threshold
    _FP32_MIN_NORMAL = _Frac(2) ** -126
    _SUM_SQ_MIN_NORMAL_INPUT = _Frac(2) ** -63  # (2^-63)^2 = 2^-126 (smallest normal FP32 product)

    if mode == 'sum_sq':
        exact_sq_frac = sum((_Frac(x) * _Frac(x) for x in nz), _Frac(0))
        exact_sq = float(exact_sq_frac)
        max_sq = float(max((_Frac(x) * _Frac(x) for x in nz), default=_Frac(0)))
        if exact_sq_frac >= _FP32_OVF_LIMIT or any(abs(_Frac(x)) >= (_Frac(2) ** 64) for x in nz):
            return {
                'in_contract': False,
                'regime': 'out_of_contract_fp32_overflow',
                'mode': mode,
                'num_beats': m_beats,
                'condition_number': 1.0,
                'max_abs': max_sq,
                'exact_sum': exact_sq,
                'expected_hw_result': float('inf'),
                'overflow_policy': 'saturate_to_inf_non_finite',
                'abs_error_upper_bound': float('inf'),
                'guaranteed_max_ulp': None,
                'guaranteed_rel_bound': None,
                'sum_sq_16bit_truncation_bound': VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR,
            }
        kept = [x for x in nz if abs(_Frac(x)) >= _SUM_SQ_MIN_NORMAL_INPUT]
        flushed = [x for x in nz if abs(_Frac(x)) < _SUM_SQ_MIN_NORMAL_INPUT]
        flushed_sq_frac = sum((_Frac(x) * _Frac(x) for x in flushed), _Frac(0))
        kept_sq_frac = sum((_Frac(x) * _Frac(x) for x in kept), _Frac(0))
        kept_sq = float(kept_sq_frac)
        max_kept_sq = float(max((_Frac(x) * _Frac(x) for x in kept), default=_Frac(0)))
        ulp_kept = _fp32_ulp_at(kept_sq) if kept else 0.0
        q38_term = 8.0 * m_beats * (2.0 ** -37) * max_kept_sq
        trunc_term = VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR * kept_sq
        flushed_mass = float(flushed_sq_frac)
        abs_ub = flushed_mass + trunc_term + q38_term + (0.5 * ulp_kept if kept else 0.0)
        rel_ub = abs_ub / exact_sq if exact_sq > 0.0 else 0.0
        if flushed and ((not kept) or rel_ub > VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR * (1.0 + 1e-6)):
            return {
                'in_contract': False,
                'regime': 'out_of_contract_sum_sq_underflow_ftz',
                'mode': mode,
                'num_beats': m_beats,
                'condition_number': 1.0,
                'max_abs': max_sq,
                'exact_sum': exact_sq,
                'expected_hw_result': 0.0 if not kept else None,
                'flushed_lane_count': len(flushed),
                'flushed_sq_mass': flushed_mass,
                'abs_error_upper_bound': abs_ub,
                'guaranteed_max_ulp': None,
                'guaranteed_rel_bound': None,
                'sum_sq_16bit_truncation_bound': VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR,
            }
        return {
            'in_contract': True,
            'regime': 'rmsnorm_sum_sq',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': 1.0,
            'max_abs': max_sq,
            'exact_sum': exact_sq,
            'flushed_lane_count': len(flushed),
            'flushed_sq_mass': flushed_mass,
            'abs_error_upper_bound': abs_ub,
            'guaranteed_max_ulp': None,
            'guaranteed_rel_bound': max(VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR, rel_ub),
            'sum_sq_16bit_truncation_bound': VPU_RED8_SUM_SQ_MAX_REL_TRUNC_ERR,
        }

    exact_frac = sum((_Frac(x) for x in nz), _Frac(0))
    exact_sum = float(exact_frac)
    abs_sum = abs(exact_sum)
    max_abs = max(abs(x) for x in nz)
    kappa = (max_abs / abs_sum) if abs_sum != 0.0 else float('inf')

    # Guard finite inputs whose exact sum overflows binary32 (|S| >= (2 - 2^-24)*2^127 -> hardware +/-Inf)
    if abs(exact_frac) >= _FP32_OVF_LIMIT:
        return {
            'in_contract': False,
            'regime': 'out_of_contract_fp32_overflow',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': kappa,
            'max_abs': max_abs,
            'exact_sum': exact_sum,
            'expected_hw_result': _m.copysign(float('inf'), exact_sum),
            'overflow_policy': 'saturate_to_inf_non_finite',
            'abs_error_upper_bound': float('inf'),
            'guaranteed_max_ulp': None,
            'guaranteed_rel_bound': None,
        }

    # Guard subnormal inputs flushed to zero by device_vpu_reduce8.sv (0 < |x| < 2^-126)
    sub_inputs = [x for x in nz if abs(_Frac(x)) < _FP32_MIN_NORMAL]
    sub_mass = float(sum((abs(_Frac(x)) for x in sub_inputs), _Frac(0)))
    if sub_inputs and len(sub_inputs) == len(nz):
        return {
            'in_contract': False,
            'regime': 'out_of_contract_subnormal_ftz',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': kappa,
            'max_abs': max_abs,
            'exact_sum': exact_sum,
            'expected_hw_result': 0.0,
            'flushed_lane_count': len(sub_inputs),
            'flushed_abs_mass': sub_mass,
            'abs_error_upper_bound': sub_mass,
            'guaranteed_max_ulp': None,
            'guaranteed_rel_bound': None,
        }

    ulp_s = _fp32_ulp_at(exact_sum)
    # Exact analytical bound across M beats: |err| <= 8 * M * 2^-37 * A_max + 0.5 * ulp(S) + flushed_subnormal_mass
    trunc_ub = 8.0 * m_beats * (2.0 ** -37) * max_abs
    abs_ub = trunc_ub + 0.5 * ulp_s + sub_mass

    if all(x >= 0.0 for x in nz) or all(x <= 0.0 for x in nz):
        rel_ub = min(2.0 ** -23, abs_ub / abs_sum) if (m_beats == 1 and abs_sum > 0.0) else (abs_ub / abs_sum if abs_sum > 0.0 else 0.0)
        ulp_ub = 1.0 if m_beats == 1 else float(_m.ceil(abs_ub / ulp_s)) if ulp_s > 0.0 else None
        return {
            'in_contract': True,
            'regime': 'non_negative',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': 1.0,
            'max_abs': max_abs,
            'exact_sum': exact_sum,
            'abs_error_upper_bound': abs_ub,
            'guaranteed_max_ulp': ulp_ub,
            'guaranteed_rel_bound': max(2.0 ** -23, rel_ub) if m_beats == 1 else rel_ub,
        }

    # For single-beat vectors (M == 1), check exact zero-truncation single-band and two-band fallback first
    def _exp_u(x: float) -> int:
        bits = _st.unpack('<I', _st.pack('<f', x))[0]
        return (bits >> 23) & 0xFF

    if m_beats == 1 and len(f32s) <= 8:
        max_exp = max(_exp_u(x) for x in nz)
        hi = [x for x in nz if (max_exp - _exp_u(x)) < VPU_RED8_Q38_BAND_SHIFT_BITS]
        lo = [x for x in nz if (max_exp - _exp_u(x)) >= VPU_RED8_Q38_BAND_SHIFT_BITS]

        hi_scale = _Frac(2) ** (max_exp - 127 - (VPU_RED8_Q38_BAND_SHIFT_BITS - 1))
        hi_trunc_loss = any((_Frac(x) / hi_scale).denominator != 1 for x in hi)
        hi_sum_frac = sum((_Frac(x) for x in hi), _Frac(0))

        if not hi_trunc_loss and not lo:
            return {
                'in_contract': True,
                'regime': 'exact_single_band_q38',
                'mode': mode,
                'num_beats': m_beats,
                'condition_number': kappa,
                'max_abs': max_abs,
                'exact_sum': exact_sum,
                'abs_error_upper_bound': 0.5 * ulp_s,
                'guaranteed_max_ulp': 0.5,
                'guaranteed_rel_bound': (0.5 * ulp_s / abs_sum) if abs_sum > 0.0 else 0.0,
            }

        if hi_sum_frac == 0 and not hi_trunc_loss:
            if not lo:
                return {
                    'in_contract': True,
                    'regime': 'exact_two_band_fallback',
                    'mode': mode,
                    'num_beats': m_beats,
                    'condition_number': float('inf'),
                    'max_abs': max_abs,
                    'exact_sum': 0.0,
                    'abs_error_upper_bound': 0.0,
                    'guaranteed_max_ulp': 0.0,
                    'guaranteed_rel_bound': 0.0,
                }
            lo_max_exp = max(_exp_u(x) for x in lo)
            lo_in_band = [x for x in lo if (lo_max_exp - _exp_u(x)) < VPU_RED8_Q38_BAND_SHIFT_BITS]
            lo_dropped = [x for x in lo if (lo_max_exp - _exp_u(x)) >= VPU_RED8_Q38_BAND_SHIFT_BITS]
            lo_scale = _Frac(2) ** (lo_max_exp - 127 - (VPU_RED8_Q38_BAND_SHIFT_BITS - 1))
            lo_trunc_loss = any((_Frac(x) / lo_scale).denominator != 1 for x in lo_in_band)
            if not lo_dropped and not lo_trunc_loss:
                return {
                    'in_contract': True,
                    'regime': 'exact_two_band_fallback',
                    'mode': mode,
                    'num_beats': m_beats,
                    'condition_number': kappa,
                    'max_abs': max_abs,
                    'exact_sum': exact_sum,
                    'abs_error_upper_bound': 0.5 * ulp_s,
                    'guaranteed_max_ulp': 0.5,
                    'guaranteed_rel_bound': (0.5 * ulp_s / abs_sum) if abs_sum > 0.0 else 0.0,
                }

        # Single-beat signed headroom tiers (proven mathematically for all finite FP32 inputs!)
        if abs_sum != 0.0 and kappa <= float(1 << VPU_RED8_Q38_SIGNED_1ULP_HEADROOM_BITS):
            return {
                'in_contract': True,
                'regime': 'within_signed_1ulp_headroom',
                'mode': mode,
                'num_beats': m_beats,
                'condition_number': kappa,
                'max_abs': max_abs,
                'exact_sum': exact_sum,
                'abs_error_upper_bound': abs_ub,
                'guaranteed_max_ulp': 1.0,
                'guaranteed_rel_bound': abs_ub / abs_sum,
            }
        if abs_sum != 0.0 and kappa <= float(1 << VPU_RED8_Q38_SIGNED_8ULP_HEADROOM_BITS):
            return {
                'in_contract': True,
                'regime': 'within_signed_8ulp_headroom',
                'mode': mode,
                'num_beats': m_beats,
                'condition_number': kappa,
                'max_abs': max_abs,
                'exact_sum': exact_sum,
                'abs_error_upper_bound': abs_ub,
                'guaranteed_max_ulp': 8.0,
                'guaranteed_rel_bound': abs_ub / abs_sum,
            }
    elif abs_sum != 0.0 and trunc_ub <= 8.0 * ulp_s:
        ulp_ub = float(_m.ceil(abs_ub / ulp_s)) if ulp_s > 0.0 else None
        return {
            'in_contract': True,
            'regime': 'signed_multi_beat_bounded',
            'mode': mode,
            'num_beats': m_beats,
            'condition_number': kappa,
            'max_abs': max_abs,
            'exact_sum': exact_sum,
            'abs_error_upper_bound': abs_ub,
            'guaranteed_max_ulp': ulp_ub,
            'guaranteed_rel_bound': abs_ub / abs_sum,
        }

    return {
        'in_contract': False,
        'regime': 'out_of_contract_cross_band',
        'mode': mode,
        'num_beats': m_beats,
        'condition_number': kappa,
        'max_abs': max_abs,
        'exact_sum': exact_sum,
        'abs_error_upper_bound': abs_ub,
        'guaranteed_max_ulp': None,
        'guaranteed_rel_bound': None,
    }


# ===========================================================================
# 4. Rime-reality-NPU (12nm/6nm ASIC) Perception & Multimodal ISA Extensions
# ===========================================================================
OP18_GS_FLAG_DST_GROUP_MASK = 0x3       # bits [1:0]: destination group (0=W0, 1=W1, 2=X0, 3=X1)
OP18_GS_FLAG_CLAMP_BORDER = 1 << 2      # 0 = zero-pad OOB, 1 = clamp border
OP18_GS_FLAG_DTYPE_INT8 = 1 << 3        # 0 = 16-bit BF16/Q8.8, 1 = signed INT8 -> 16-bit Q8.8 out
OP18_GS_FLAG_MCAST_BOTH = 1 << 4        # 1 = 1-to-2 broadcast sampled tensor to Core 0 & Core 1
OP18_GS_FLAG_WRAP_X = 1 << 5            # 1 = periodic horizontal longitude wrap across +/-180 deg ERP seam
OP18_GS_VALID_FLAGS_MASK = 0x3F

# Panoramic Projection Transformer (`OP22 = OP_DMA_PANO_PROJECT`, `Engine.DMA`) Constants
PANO_TGT_ERP = 0
PANO_TGT_PINHOLE = 1
PANO_TGT_UNIFIED_SPHERE = 2
PANO_TGT_COARSE_MESH = 3                # 16x16 Q16.8 Control-Mesh extensibility slot (e.g. DoubleSphere lowering)

PANO_LENS_ERP = 0
PANO_LENS_EQUIDISTANT = 1
PANO_LENS_EXT_SLOT = 2                  # Reserved lens extension slot (DoubleSphere; requires COARSE_MESH lowering)
PANO_LENS_MEI = 3
PANO_LENS_PINHOLE_RADTAN = 4
PANO_LENS_OMNI_RADTAN_PRO = 6

PANO_SRC_NV12_BT601 = 0                 # Unified external projector input: NV12 (YUV420) BT.601
PANO_SRC_NV12_BT709 = 1                 # Unified external projector input: NV12 (YUV420) BT.709

PANO_ONCHIP_RGB8 = 0                    # Phase-aligned resampled RGB8 -> Shared L2 / Core L1
PANO_ONCHIP_NORM_INT8 = 1               # Phase-aligned RGB8 + fused ImageNet Norm INT8 -> L2 / Core L1
PANO_ONCHIP_NORM_Q88 = 2                # Phase-aligned RGB8 + fused ImageNet Norm Q8.8/BF16 -> L2 / Core L1

PANO_CFG_DUAL_EYE = 1 << 12
PANO_CFG_WRITE_ONCHIP = 1 << 13
PANO_CFG_WRITE_DDR_NV12 = 1 << 14
PANO_CFG_WRAP_X = 1 << 15
PANO_VALID_FLAGS_MASK = (1 << 23) - 1


def pack_pano_cfg16(
    *,
    target_model: int = PANO_TGT_ERP,
    lens_model: int = PANO_LENS_EQUIDISTANT,
    src_fmt: int = PANO_SRC_NV12_BT601,
    onchip_fmt: int = PANO_ONCHIP_RGB8,
    dual_eye: bool = False,
    write_onchip: bool = True,
    write_ddr_nv12: bool = False,
    wrap_x: bool = True,
) -> int:
    """Pack the 16-bit `pano_cfg16` word shared by RTL (`opennpu_cmd_queue.sv`), RV32 FW, and `OP22`."""
    if target_model not in (PANO_TGT_ERP, PANO_TGT_PINHOLE, PANO_TGT_UNIFIED_SPHERE, PANO_TGT_COARSE_MESH):
        raise ValueError(f'Invalid panoramic target_model {target_model!r}')
    if lens_model not in (
        PANO_LENS_ERP,
        PANO_LENS_EQUIDISTANT,
        PANO_LENS_EXT_SLOT,
        PANO_LENS_MEI,
        PANO_LENS_PINHOLE_RADTAN,
        PANO_LENS_OMNI_RADTAN_PRO,
    ):
        raise ValueError(f'Invalid panoramic lens_model {lens_model!r}')
    if src_fmt not in (PANO_SRC_NV12_BT601, PANO_SRC_NV12_BT709):
        raise ValueError(
            f'OP22 strictly accepts NV12 (YUV420) external input (0=BT.601, 1=BT.709), got src_fmt={src_fmt!r}'
        )
    if onchip_fmt not in (PANO_ONCHIP_RGB8, PANO_ONCHIP_NORM_INT8, PANO_ONCHIP_NORM_Q88):
        raise ValueError(f'Invalid panoramic onchip_fmt {onchip_fmt!r}')
    if not (write_onchip or write_ddr_nv12):
        raise ValueError('OP22 requires at least one active output branch (write_onchip or write_ddr_nv12)')
    if lens_model == PANO_LENS_EXT_SLOT and target_model != PANO_TGT_COARSE_MESH:
        raise ValueError(
            'Reserved lens slot 2 (DoubleSphere) must be lowered to target_model=PANO_TGT_COARSE_MESH (3)'
        )
    return (
        (target_model & 0x7)
        | ((lens_model & 0x7) << 3)
        | ((src_fmt & 0x7) << 6)
        | ((onchip_fmt & 0x7) << 9)
        | (PANO_CFG_DUAL_EYE if dual_eye else 0)
        | (PANO_CFG_WRITE_ONCHIP if write_onchip else 0)
        | (PANO_CFG_WRITE_DDR_NV12 if write_ddr_nv12 else 0)
        | (PANO_CFG_WRAP_X if wrap_x else 0)
    )


def unpack_pano_cfg16(cfg16: int) -> dict[str, Any]:
    """Unpack and validate a 16-bit `pano_cfg16` configuration word."""
    _check_range(cfg16, 0, 0xFFFF, 'pano_cfg16')
    return {
        'target_model': cfg16 & 0x7,
        'lens_model': (cfg16 >> 3) & 0x7,
        'src_fmt': (cfg16 >> 6) & 0x7,
        'onchip_fmt': (cfg16 >> 9) & 0x7,
        'dual_eye': bool(cfg16 & PANO_CFG_DUAL_EYE),
        'write_onchip': bool(cfg16 & PANO_CFG_WRITE_ONCHIP),
        'write_ddr_nv12': bool(cfg16 & PANO_CFG_WRITE_DDR_NV12),
        'wrap_x': bool(cfg16 & PANO_CFG_WRAP_X),
    }


def encode_op18_dma_gridsample(
    *,
    dst_group: str = 'X0',
    feat_base_byte: int,
    grid_base_byte: int,
    dst_sram_byte: int,
    in_h: int,
    in_w: int,
    num_queries: int,
    feat_row_pitch: int,
    clamp_border: bool = False,
    dtype_int8: bool = False,
    mcast_both: bool = False,
    wrap_x: bool = False,
) -> tuple[int, ...]:
    """Encode a 64-byte (`14 x uint32`) `OP18 OP_DMA_GRIDSAMPLE` descriptor (`Engine.DMA`)."""
    groups = ('W0', 'W1', 'X0', 'X1')
    if dst_group not in groups:
        raise ValueError(f'OP18 dst_group must be in {groups}, got {dst_group!r}')
    for nm, val in (
        ('feat_base_byte', feat_base_byte),
        ('grid_base_byte', grid_base_byte),
        ('dst_sram_byte', dst_sram_byte),
        ('feat_row_pitch', feat_row_pitch),
    ):
        _check_u32(val, nm)
        if val % 16 != 0:
            raise ValueError(f'OP18 {nm} must be 16-byte aligned, got {val:#x}')
    _check_range(in_h, 1, 0xFFFF, 'in_h')
    _check_range(in_w, 1, 0xFFFF, 'in_w')
    _check_range(num_queries, 1, 0xFFFF, 'num_queries')
    _check_range(feat_row_pitch, 16, 0xFFFF0, 'feat_row_pitch')
    min_pitch = align(in_w * (8 if dtype_int8 else 16), 16)
    if feat_row_pitch < min_pitch:
        raise ValueError(f'OP18 feat_row_pitch {feat_row_pitch} < row width {min_pitch}')
    flags = (
        groups.index(dst_group)
        | (OP18_GS_FLAG_CLAMP_BORDER if clamp_border else 0)
        | (OP18_GS_FLAG_DTYPE_INT8 if dtype_int8 else 0)
        | (OP18_GS_FLAG_MCAST_BOTH if mcast_both else 0)
        | (OP18_GS_FLAG_WRAP_X if wrap_x else 0)
    )
    hw_packed = ((in_h & 0xFFFF) << 16) | (in_w & 0xFFFF)
    return (
        OP_DMA_GRIDSAMPLE,
        flags,
        feat_base_byte,
        dst_sram_byte,
        grid_base_byte,
        hw_packed,
        num_queries,
        feat_row_pitch,
        0, 0, 0, 0, 0, 0,
    )


def decode_op18_dma_gridsample(payload: tuple[int, ...]) -> dict[str, Any]:
    """Decode & validate an `OP18 OP_DMA_GRIDSAMPLE` descriptor (`Engine.DMA`)."""
    if len(payload) not in (8, 14):
        raise ValueError(f'OP18 payload length must be 8 or 14, got {len(payload)}')
    op, flags, feat_base, dst_sram, grid_base, hw_packed, num_q, pitch = payload[:8]
    if op != OP_DMA_GRIDSAMPLE:
        raise ValueError(f'Expected OP18 ({OP_DMA_GRIDSAMPLE}), got {op}')
    if flags & ~OP18_GS_VALID_FLAGS_MASK:
        raise ValueError(f'OP18 illegal reserved flags: {flags:#x}')
    if len(payload) == 14 and any(w != 0 for w in payload[8:]):
        raise ValueError(f'OP18 reserved words w[8..13] must be 0')
    in_h = (hw_packed >> 16) & 0xFFFF
    in_w = hw_packed & 0xFFFF
    if in_h == 0 or in_w == 0 or num_q == 0 or num_q > 0xFFFF:
        raise ValueError(f'OP18 invalid dimensions ({in_h}x{in_w}, queries={num_q})')
    if (feat_base | dst_sram | grid_base | pitch) & 0xF:
        raise ValueError('OP18 addresses and row pitch must be 16-byte aligned')
    groups = ('W0', 'W1', 'X0', 'X1')
    return {
        'op': op,
        'flags': flags,
        'dst_group': groups[flags & 3],
        'clamp_border': bool(flags & OP18_GS_FLAG_CLAMP_BORDER),
        'dtype_int8': bool(flags & OP18_GS_FLAG_DTYPE_INT8),
        'mcast_both': bool(flags & OP18_GS_FLAG_MCAST_BOTH),
        'wrap_x': bool(flags & OP18_GS_FLAG_WRAP_X),
        'feat_base_byte': feat_base,
        'dst_sram_byte': dst_sram,
        'grid_base_byte': grid_base,
        'in_h': in_h,
        'in_w': in_w,
        'num_queries': num_q,
        'feat_row_pitch': pitch,
        'out_bytes': num_q * 16,
        'grid_bytes': align(num_q * 8, 16),
        'feat_span_bytes': (in_h - 1) * pitch + align(in_w * (8 if (flags & OP18_GS_FLAG_DTYPE_INT8) else 16), 16),
    }


def encode_op19_dma_unfold3x3(
    *,
    dst_group: str = 'X0',
    feat_base_byte: int,
    dst_sram_byte: int,
    in_h: int,
    in_w: int,
    feat_row_pitch: int,
    clamp_border: bool = False,
    wrap_x: bool = False,
) -> tuple[int, ...]:
    """Encode a 64-byte `OP19 OP_DMA_UNFOLD3X3` descriptor (`Engine.DMA`) for RAFT / ERP Circular Unfold."""
    groups = ('W0', 'W1', 'X0', 'X1')
    if dst_group not in groups:
        raise ValueError(f'OP19 dst_group must be in {groups}, got {dst_group!r}')
    _check_u32(feat_base_byte, 'feat_base_byte')
    _check_u32(dst_sram_byte, 'dst_sram_byte')
    _check_range(in_h, 1, 0xFFFF, 'in_h')
    _check_range(in_w, 1, 0xFFFF, 'in_w')
    num_pixels = in_h * in_w
    _check_range(num_pixels, 1, 0xFFFF, 'num_pixels')
    if (feat_base_byte | dst_sram_byte | feat_row_pitch) & 0xF:
        raise ValueError('OP19 addresses and pitch must be 16-byte aligned')
    flags = (
        groups.index(dst_group)
        | (OP18_GS_FLAG_CLAMP_BORDER if clamp_border else 0)
        | (OP18_GS_FLAG_WRAP_X if wrap_x else 0)
    )
    hw_packed = ((in_h & 0xFFFF) << 16) | (in_w & 0xFFFF)
    return (
        OP_DMA_UNFOLD3X3,
        flags,
        feat_base_byte,
        dst_sram_byte,
        0,
        hw_packed,
        num_pixels,
        feat_row_pitch,
        0, 0, 0, 0, 0, 0,
    )


def encode_op22_dma_pano_project(
    *,
    dst_group: str = 'X0',
    src_nv12_base_byte: int,
    dst_sram_byte: int = 0,
    dst_nv12_ddr_byte: int = 0,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
    src_row_pitch: int,
    target_model: int = PANO_TGT_ERP,
    lens_model: int = PANO_LENS_EQUIDISTANT,
    src_fmt: int = PANO_SRC_NV12_BT601,
    onchip_fmt: int = PANO_ONCHIP_RGB8,
    dual_eye: bool = False,
    write_onchip: bool = True,
    write_ddr_nv12: bool = False,
    wrap_x: bool = True,
    num_views: int = 1,
    mcast_both: bool = False,
    calib_or_mesh_ddr_byte: int = 0,
    imu_quat_wxyz_q14: tuple[int, int, int, int] = (16384, 0, 0, 0),
    sphere_dist_q14: int | None = None,
) -> tuple[int, ...]:
    """Encode a 64-byte (`14 x uint32`) `OP22 OP_DMA_PANO_PROJECT` descriptor (`Engine.DMA`).

    Unified external input is strictly `NV12 (YUV420)` (`src_fmt` in `{0=BT.601, 1=BT.709}`).
    Internal resampling operates in phase-aligned `RGB8` (compensating `NV12` chroma siting phase
    at all 4 bilinear corners before `Q0.16` 4-tap interpolation and dual-eye seam blending),
    feeding:
      - Branch 1 (`write_onchip=True`): Phase-aligned `RGB8` or fused normalized `INT8`/`Q8.8` -> L1/L2.
      - Branch 2 (`write_ddr_nv12=True`): `RGB2YUV` dual-plane `NV12` -> LPDDR for Display / Bring-Up.
    """
    groups = ('W0', 'W1', 'X0', 'X1')
    if dst_group not in groups:
        raise ValueError(f'OP22 dst_group must be in {groups}, got {dst_group!r}')
    cfg16 = pack_pano_cfg16(
        target_model=target_model,
        lens_model=lens_model,
        src_fmt=src_fmt,
        onchip_fmt=onchip_fmt,
        dual_eye=dual_eye,
        write_onchip=write_onchip,
        write_ddr_nv12=write_ddr_nv12,
        wrap_x=wrap_x,
    )
    _check_range(num_views, 1, 8, 'num_views')
    if target_model != PANO_TGT_PINHOLE and num_views != 1:
        raise ValueError(f'OP22 num_views > 1 requires target_model=PANO_TGT_PINHOLE, got target={target_model}')
    for nm, val in (
        ('src_nv12_base_byte', src_nv12_base_byte),
        ('dst_sram_byte', dst_sram_byte),
        ('dst_nv12_ddr_byte', dst_nv12_ddr_byte),
        ('src_row_pitch', src_row_pitch),
        ('calib_or_mesh_ddr_byte', calib_or_mesh_ddr_byte),
    ):
        _check_u32(val, nm)
        if val % 16 != 0:
            raise ValueError(f'OP22 {nm} must be 16-byte aligned, got {val:#x}')
    if not write_onchip and dst_sram_byte != 0:
        raise ValueError('OP22 dst_sram_byte must be 0 when write_onchip=False')
    if not write_ddr_nv12 and dst_nv12_ddr_byte != 0:
        raise ValueError('OP22 dst_nv12_ddr_byte must be 0 when write_ddr_nv12=False')
    if target_model == PANO_TGT_COARSE_MESH and calib_or_mesh_ddr_byte == 0:
        raise ValueError('OP22 PANO_TGT_COARSE_MESH requires non-zero 16B-aligned calib_or_mesh_ddr_byte')

    _check_range(src_h, 2, 0xFFFE, 'src_h')
    _check_range(src_w, 2, 0xFFFE, 'src_w')
    _check_range(dst_h, 2, 0xFFFE, 'dst_h')
    _check_range(dst_w, 2, 0xFFFE, 'dst_w')
    if (src_h & 1) or (src_w & 1) or (dst_h & 1) or (dst_w & 1):
        raise ValueError(
            f'OP22 NV12 requires even heights and even widths, got src=({src_h},{src_w}) dst=({dst_h},{dst_w})'
        )
    if src_row_pitch < src_w:
        raise ValueError(f'OP22 src_row_pitch {src_row_pitch} < src_w {src_w}')
    if len(imu_quat_wxyz_q14) != 4:
        raise ValueError('OP22 imu_quat_wxyz_q14 must be a 4-tuple (qw, qx, qy, qz) in signed Q2.14')
    qw, qx, qy, qz = (int(v) & 0xFFFF for v in imu_quat_wxyz_q14)
    if sphere_dist_q14 is not None:
        _check_range(sphere_dist_q14, -32768, 32767, 'sphere_dist_q14')
        dist_w11 = (1 << 16) | (int(sphere_dist_q14) & 0xFFFF)
    else:
        dist_w11 = 0

    grp_idx = groups.index(dst_group) if write_onchip else 0
    flags = (
        grp_idx
        | (cfg16 << 2)
        | ((num_views & 0xF) << 18)
        | ((1 << 22) if mcast_both else 0)
    )
    src_hw = ((src_h & 0xFFFF) << 16) | (src_w & 0xFFFF)
    dst_hw = ((dst_h & 0xFFFF) << 16) | (dst_w & 0xFFFF)
    imu_lo = (qx << 16) | qw
    imu_hi = (qz << 16) | qy
    return (
        OP_DMA_PANO_PROJECT,
        flags,
        src_nv12_base_byte,
        dst_sram_byte,
        dst_nv12_ddr_byte,
        src_hw,
        dst_hw,
        src_row_pitch,
        calib_or_mesh_ddr_byte,
        imu_lo,
        imu_hi,
        dist_w11, 0, 0,
    )


def decode_op22_dma_pano_project(payload: tuple[int, ...]) -> dict[str, Any]:
    """Decode & validate a 14-word `OP22 OP_DMA_PANO_PROJECT` descriptor (`Engine.DMA`)."""
    if len(payload) != 14:
        raise ValueError(f'OP22 payload length must be 14, got {len(payload)}')
    op, flags, src_base, dst_sram, dst_ddr, src_hw, dst_hw, pitch, calib_ddr, imu_lo, imu_hi, dist_w11, *tail = payload
    if op != OP_DMA_PANO_PROJECT:
        raise ValueError(f'Expected OP22 ({OP_DMA_PANO_PROJECT}), got {op}')
    if (flags & ~PANO_VALID_FLAGS_MASK) or (dist_w11 >> 17) != 0 or any(w != 0 for w in tail):
        raise ValueError(f'OP22 illegal reserved flags {flags:#x}, dist_w11={dist_w11:#x} or non-zero tail {tail}')
    cfg16 = (flags >> 2) & 0xFFFF
    cfg = unpack_pano_cfg16(cfg16)
    # Re-validate through pack_pano_cfg16 to enforce NV12-only & extension-slot invariants
    pack_pano_cfg16(**cfg)
    num_views = (flags >> 18) & 0xF
    _check_range(num_views, 1, 8, 'num_views')
    if cfg['target_model'] != PANO_TGT_PINHOLE and num_views != 1:
        raise ValueError('OP22 num_views > 1 is only valid for PANO_TGT_PINHOLE')
    src_h, src_w = (src_hw >> 16) & 0xFFFF, src_hw & 0xFFFF
    dst_h, dst_w = (dst_hw >> 16) & 0xFFFF, dst_hw & 0xFFFF
    if src_h < 2 or src_w < 2 or dst_h < 2 or dst_w < 2 or (src_h & 1) or (src_w & 1) or (dst_h & 1) or (dst_w & 1):
        raise ValueError(f'OP22 invalid NV12 geometry src=({src_h},{src_w}) dst=({dst_h},{dst_w})')
    if pitch < src_w or ((src_base | dst_sram | dst_ddr | pitch | calib_ddr) & 0xF):
        raise ValueError('OP22 16-byte alignment or row_pitch violation')
    if not cfg['write_onchip'] and dst_sram != 0:
        raise ValueError('OP22 dst_sram_byte must be 0 when write_onchip=False')
    if not cfg['write_ddr_nv12'] and dst_ddr != 0:
        raise ValueError('OP22 dst_nv12_ddr_byte must be 0 when write_ddr_nv12=False')
    if cfg['target_model'] == PANO_TGT_COARSE_MESH and calib_ddr == 0:
        raise ValueError('OP22 PANO_TGT_COARSE_MESH requires non-zero calib_or_mesh_ddr_byte')

    def _s16(u: int) -> int:
        return u - 0x10000 if (u & 0x8000) else u

    groups = ('W0', 'W1', 'X0', 'X1')
    bpp = 8 if cfg['onchip_fmt'] == PANO_ONCHIP_NORM_Q88 else 4
    onchip_row_pitch = align(dst_w * bpp, 32)
    onchip_bytes = num_views * dst_h * onchip_row_pitch if cfg['write_onchip'] else 0
    nv12_exact_bytes = num_views * ((dst_h * dst_w * 3) // 2) if cfg['write_ddr_nv12'] else 0
    nv12_alloc_bytes = align(nv12_exact_bytes, 16) if cfg['write_ddr_nv12'] else 0
    nv12_src_rows = src_h + (src_h // 2)
    src_span_bytes = (nv12_src_rows - 1) * pitch + align(src_w, 16)
    dist_present = bool(dist_w11 & (1 << 16))
    return {
        'op': op,
        'flags': flags,
        'dst_group': groups[flags & 3],
        'pano_cfg16': cfg16,
        **cfg,
        'num_views': num_views,
        'mcast_both': bool(flags & (1 << 22)),
        'src_nv12_base_byte': src_base,
        'dst_sram_byte': dst_sram,
        'dst_nv12_ddr_byte': dst_ddr,
        'src_h': src_h,
        'src_w': src_w,
        'dst_h': dst_h,
        'dst_w': dst_w,
        'src_row_pitch': pitch,
        'calib_or_mesh_ddr_byte': calib_ddr,
        'imu_quat_wxyz_q14': (
            _s16(imu_lo & 0xFFFF),
            _s16((imu_lo >> 16) & 0xFFFF),
            _s16(imu_hi & 0xFFFF),
            _s16((imu_hi >> 16) & 0xFFFF),
        ),
        'sphere_dist_present': dist_present,
        'sphere_dist_q14': _s16(dist_w11 & 0xFFFF) if dist_present else 8192,
        'onchip_row_pitch_bytes': onchip_row_pitch,
        'onchip_out_bytes': onchip_bytes,
        'nv12_ddr_out_bytes': nv12_exact_bytes,
        'nv12_ddr_alloc_bytes': nv12_alloc_bytes,
        'nv12_src_span_bytes': src_span_bytes,
    }


def encode_asic_op2_flags(
    base_flags: int,
    *,
    morph_mode: int = 0,
    precision: str = 'int8',
    k_group: int = 32,
    gemv_m1_fold: bool = False,
    tp2_all_reduce: bool = False,
) -> int:
    """Encode ASIC multi-precision (`int8`, `w4_g32`, `w8a16`, `bf16`) and TP=2 flags onto OP2."""
    if precision == 'int8':
        fl = encode_v9_op2_morph_flags(base_flags, morph_mode=morph_mode, is_int8=True, is_w4=False, k_group=k_group)
    elif precision == 'w4_g32':
        fl = encode_v9_op2_morph_flags(
            base_flags, morph_mode=morph_mode, is_int8=False, is_w4=True, k_group=32, gemv_m1_fold=gemv_m1_fold
        )
    elif precision == 'w8a16':
        fl = encode_v9_op2_morph_flags(base_flags, morph_mode=morph_mode, is_int8=False, is_w4=False, k_group=k_group)
        fl |= OP2_FLAG_ASIC_W8A16
    elif precision == 'bf16':
        fl = encode_v9_op2_morph_flags(base_flags, morph_mode=morph_mode, is_int8=False, is_w4=False, k_group=k_group)
        fl |= OP2_FLAG_ASIC_NATIVE_BF16
    else:
        raise ValueError(f'Unsupported ASIC OP2 precision {precision!r}')
    if tp2_all_reduce:
        fl |= OP2_FLAG_ASIC_TP2_REDUCE
    return fl


def encode_cmdq_descriptor_128b(
    kind: str,
    *,
    iter_count: int = 1,
    core_mask: int = 0x3,
    c0_table_addr: int = 0,
    c1_table_addr: int = 0,
    pages: int = 1,
    tag: int = 1,
    barrier_mask: int = 0xF,
    raise_irq: bool = False,
    sleep_core1: bool = False,
) -> bytes:
    """Pack a 128-bit Hardware Command Queue descriptor matching `rtl/control/opennpu_cmd_queue.sv`."""
    import struct as _st

    if kind == 'DISPATCH_CORES':
        w0 = 0x01 | ((core_mask & 0x3) << 8)
        return _st.pack('<4I', w0, c0_table_addr & 0xFFFFFFFF, c1_table_addr & 0xFFFFFFFF,
                        ((tag & 0xFFFF) << 16) | (pages & 0xFFFF))
    if kind == 'LOOP_BEGIN':
        _check_range(iter_count, 1, 0xFFFF, 'iter_count')
        w0 = 0x22 | ((iter_count & 0xFFFF) << 16)
        return _st.pack('<4I', w0, 0, 0, 0)
    if kind == 'LOOP_END':
        return _st.pack('<4I', 0x23, 0, 0, 0)
    if kind == 'HW_BARRIER':
        w0 = 0x24 | ((barrier_mask & 0xF) << 8) | ((1 << 15) if raise_irq else 0)
        return _st.pack('<4I', w0, 0, 0, 0)
    if kind == 'SET_CORE1_PG':
        w0 = 0x25 | ((1 << 8) if sleep_core1 else 0)
        return _st.pack('<4I', w0, 0, 0, 0)
    if kind == 'DISPATCH_PANO_DMA':
        # Lossless 128-bit descriptor matching `opennpu_cmd_queue.sv` DISPATCH_DMA (`0x02`) + `OP22`
        # w0: [7:0]=0x02, [15:8]=22, [17:16]=route, [31:18]=dst_w[13:0]
        # w2: [1:0]=dst_w[15:14], [23:2]=onchip_addr[23:2], [31:24]=pano_cfg16[7:0]
        # w3: [7:0]=src_pa[39:32], [15:8]=pano_cfg16[15:8], [31:16]=dst_h[15:0]
        dst_w = max(2, pages & 0xFFFE)
        w0 = 0x02 | (OP_DMA_PANO_PROJECT << 8) | ((core_mask & 0x3) << 16) | ((dst_w & 0x3FFF) << 18)
        w2 = ((dst_w >> 14) & 0x3) | (c1_table_addr & 0x00FFFFFC) | ((tag & 0xFF) << 24)
        w3 = (iter_count & 0xFFFF) << 16 | (((tag >> 8) & 0xFF) << 8)
        return _st.pack('<4I', w0, c0_table_addr & 0xFFFFFFFF, w2, w3)
    if kind == 'SET_PANO_EXT':
        w0 = 0x26 | (1 << 8) | ((core_mask & 0xF) << 12) | ((pages & 0xFFFF) << 16)
        return _st.pack('<4I', w0, c0_table_addr & 0xFFFFFFFF, c1_table_addr & 0xFFFFFFFF, iter_count & 0xFFFF)
    raise ValueError(f'Unknown Hardware Command Queue descriptor kind {kind!r}')
