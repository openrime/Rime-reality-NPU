"""End-to-End `hardware/v9` Full-Chip Compiler, Static IMEM Cache, Non-Circular Dual Referee
& Quantitative ZCU102 Memory-Bandwidth Roofline Analyzer.

Zero model specialization: operates purely on generic `wire format v2` `TileCommand` pages and
`FrontendGraph` operators, targeting Wave 3B signed silicon engines integrated in `hardware/v9`:
  - 8-Lane Programmable SIMD VPU (`device_vpu_8lane_top.sv`, signed `200.6 MHz`, `30,493 LUT`, `72 DSP`)
  - 256-DSP Reconfigurable Morph-PE (`device_morph_pe_256_top.sv`, signed `266.0 MHz`, `65,624 LUT`, `256 DSP`)
  - Full `v5..v8` inheritance (`4xHP DMA`, `OP4 flags[7]=1` 4D Window, `W4-g32`, `OP17` Sparse MoE,
    `OP32/33` 2D Micro-Loop)

Modules inside this file:
  1. Parameterized 64-bit Wave 3B VPU IMEM Kernel Emitter (`build_v9_vpu_kernel_imem`) +
     IMEM PC Relocator (`relocate_vpu_imem_words`, `unrelocate_vpu_imem_words`) +
     Static 256-word Resident IMEM Hash-Deduplication Cache (`VPUIMEMCache`).
  2. Full-Program `hardware/v9` Lowering & 3-Engine `DMA || Morph-PE || 8-Lane VPU`
     Overlap Scheduler (`lower_and_schedule`) gated by BOTH `prove_schedule_equivalence`
     and non-circular `verify_symbolic_program_equivalence` (with IMEM byte provenance!).
  3. Non-Circular Dual Verification Referee & Day-0 Golden Stimulus Generator
     (`verify_matrix_golden_package`): independently parses `image.bin` 64B records, validates every
     `OP20/OP21/OP2-Morph/OP4-4D/OP17/OP32-33` descriptor against `matrix_isa_contract.py`, verifies
     SHA-256 IMEM integrity, executes emitted `OP21` kernels LIVE on Wave 3B `Vtb_opennpu_vpu`
     AND `OP2` Morph-PE tiles LIVE on Wave 3B `Vopennpu_matrix`, and emits a complete Day-0
     joint stimulus package for `@s3-timing` Wave 4B `hardware/v9` RTL verification.
  4. Quantitative ZCU102 Memory Bandwidth Roofline Study (`analyze_zcu102_v9_bandwidth_roofline`):
     evaluates `4xHP` (`7.36 / 10.2 / 12.8 GB/s`) vs `6xAXI (4xHP+2xHPC = 15.4 GB/s)` across all
     34 unseen families (`40` cases) + `25` production blocks x `{BF16, W4-g32, INT8}`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from opennpu.isa.profile import OPENNPU_WIRE_MAGIC
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand, lower_engine_graph
from opennpu.lowering.matmul import align
from opennpu.lowering import templates as r4
from opennpu.ir.microloop import analyze_microloop_2d_image, decode_v6_microloop_stream
from opennpu.scheduler.engine_scheduler import (
    _exact_must_write_intervals,
    _exact_read_intervals,
    _exact_write_intervals,
    _expand_v8_window_ops,
    _page_sram_live_in_out,
    attach_vpu_imem_after_edges,
    coalesce_and_schedule_pages,
    estimate_command_cycles,
)
from opennpu.lowering.pe_planner import (
    PRODUCTION_25_BLOCKS,
    LayerGEMM,
    compile_gemm_to_morph_pe_hw,
    evaluate_production_25_blocks,
    run_morph_pe_hw_verilator,
    select_morph_pe_mode,
)
from opennpu.isa.contract import (
    MORPH_MODE_4X16X4K,
    MORPH_MODE_4X64,
    MORPH_MODE_16X16,
    MORPH_MODE_NAMES,
    OP2_FLAG_BF16_OUT,
    OP21_AUX_DTYPE_META_VALID,
    OP21_AUX_IN1_BF16,
    OP21_AUX_IN1_SCALAR_LANE,
    OP21_AUX_IN1_TRUE_U8_MASK,
    OP21_AUX_IN2_BF16,
    OP21_FLAG_BF16_IN,
    OP21_FLAG_BF16_OUT,
    OP21_FLAG_I8_IN,
    OP21_FLAG_I8_OUT,
    OP21_FLAG_IN1_BROADCAST_ROW,
    OP21_FLAG_IN1_U8_MASK,
    OP21_FLAG_IN1_USE_OUT_STRIDE,
    OP21_FLAG_IN2_BROADCAST_ROW,
    OP21_FLAG_IN2_USE_OUT_STRIDE,
    OP21_FLAG_OVERRIDE_AGU,
    OP21_FLAG_OVERRIDE_DIMS,
    OP21_FLAG_OVERRIDE_SCALARS,
    OP21_FLAG_USE_INST_DTYPE,
    OP_MORPH_PE_GEMM,
    OP_VPU_LAUNCH,
    OP_VPU_LOAD_IMEM,
    VPU_IMEM_DEPTH,
    VPU_IMEM_WORD_BYTES,
    VPU_KERNEL_KIND_NAMES,
    VPU_KERNEL_KINDS,
    decode_op20_vpu_load_imem,
    decode_op21_vpu_launch,
    decode_v9_op2_morph_flags,
    export_v9_isa_contract_spec,
    make_op20_command,
    make_op21_command,
    upgrade_op2_to_v9_morph_cmd,
    validate_v9_command,
)
from opennpu.lowering.vpu_microcode import (
    VCHAIN_A_ACT,
    VCHAIN_A_ADD,
    VCHAIN_A_BYPASS,
    VCHAIN_A_FMA,
    VCHAIN_A_MUL,
    VCHAIN_A_MUL_SAUX,
    VCHAIN_A_ROPE_FUSED,
    VCHAIN_A_SQR,
    VCHAIN_A_SUB,
    VCHAIN_A_VI2F,
    VCHAIN_B_ACT,
    VCHAIN_B_ADD_S2,
    VCHAIN_B_BYPASS,
    VCHAIN_B_FMA_S1_S2,
    VCHAIN_B_MUL_S1,
    VCHAIN_B_MUL_S2,
    VCHAIN_B_SFU,
    VCHAIN_B_SQR,
    VCHAIN_C_ACT,
    VCHAIN_C_BYPASS,
    VCHAIN_C_MAX_S2,
    VCHAIN_C_MIN_S2,
    VCHAIN_C_MUL_S2,
    VCHAIN_C_VF2I,
    VCHAIN_RB_AFTER_A,
    VCHAIN_RB_AFTER_C,
    VCHAIN_RB_S0,
    VCHAIN_RED_MAX,
    VCHAIN_RED_MAX_ARG,
    VCHAIN_RED_SUM,
    VCHAIN_S0_RB,
    VCHAIN_S0_VLD0,
    VCHAIN_S0_VLD0_BF16,
    VCHAIN_S0_VLD0_I8,
    VCHAIN_S1_NONE,
    VCHAIN_S1_RB,
    VCHAIN_S1_SRF,
    VCHAIN_S1_VLD1,
    VCHAIN_S1_VLD1_BF16,
    VCHAIN_S1_VLD1_U8M,
    VCHAIN_S2_NONE,
    VCHAIN_S2_SRF,
    VCHAIN_S2_VLD2,
    VCHAIN_S2_VLD2_BF16,
    VCHAIN_VST_BF16,
    VCHAIN_VST_FP32_CFG,
    VCHAIN_VST_I8_PACKED,
    VCHAIN_VST_NONE,
    VPU_HW_ACT_GELU_ERF,
    VPU_HW_ACT_GELU_TANH,
    VPU_HW_ACT_QGELU,
    VPU_HW_ACT_SIGMOID,
    VPU_HW_ACT_SILU,
    VPU_HW_ACT_TANH,
    VPU_HW_F_BF16,
    VPU_HW_OP_ASET_BASE,
    VPU_HW_OP_ASET_STRIDE,
    VPU_HW_OP_HALT,
    VPU_HW_OP_LOOP_END,
    VPU_HW_OP_LOOP_SET,
    VPU_HW_OP_SADD,
    VPU_HW_OP_SMAX,
    VPU_HW_OP_SMOVI,
    VPU_HW_OP_SMUL,
    VPU_HW_OP_SSFU,
    VPU_HW_OP_VCHAIN_CFG,
    VPU_HW_OP_VCHAIN_RUN,
    VPU_HW_OP_VEXT_S,
    VPU_HW_OP_VLD,
    VPU_HW_OP_VRED_GET_MAX,
    VPU_HW_OP_VRED_GET_SUM,
    VPU_HW_OP_VST,
    VPU_HW_SFU_EXP,
    VPU_HW_SFU_RECIP,
    VPU_HW_SFU_RSQRT,
    VPU_HW_VF2I_I8_PACKED,
    VPU_HW_VI2F_S32,
    VPUHardwareAssembler,
    VPUHardwareBundle,
    _VPUSramPacker,
    _f32_to_u32,
    decode_vpu_hw_word,
    encode_vpu_hw_word,
    run_vpu_hw_verilator,
    schedule_vpu_2wide_dual_issue,
    validate_vpu_hw_program,
)


def _u32_to_f32(bits: int) -> float:
    return float(struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0])


def _words_hash32(words: Sequence[int]) -> int:
    raw = b''.join(struct.pack('<Q', w & 0xFFFFFFFFFFFFFFFF) for w in words)
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'little')


def _words_to_ddr_bytes(words: Sequence[int]) -> bytes:
    raw = b''.join(struct.pack('<Q', w & 0xFFFFFFFFFFFFFFFF) for w in words)
    pad = (-len(raw)) % 16
    return raw + bytes(pad)


def relocate_vpu_imem_words(words: Sequence[int], base_pc: int) -> tuple[int, ...]:
    """Relocate all `LOOP_SET` target PCs in an unrelocated VPU IMEM kernel by `+base_pc`."""
    if not (0 <= base_pc < VPU_IMEM_DEPTH):
        raise ValueError(f'base_pc out of range: {base_pc}')
    if base_pc + len(words) > VPU_IMEM_DEPTH:
        raise ValueError(f'Relocated kernel [{base_pc}..{base_pc + len(words)}) exceeds {VPU_IMEM_DEPTH}')
    if base_pc == 0:
        return tuple(words)
    out: list[int] = []
    for w in words:
        d = decode_vpu_hw_word(w)
        if d['op'] == VPU_HW_OP_LOOP_SET:
            old_pc = (d['imm'] >> 16) & 0xFF
            new_pc = old_pc + base_pc
            if not (base_pc <= new_pc < base_pc + len(words)):
                raise ValueError(f'Relocated LOOP_SET start_pc {new_pc} out of bounds')
            new_imm = (d['imm'] & 0xFF00FFFF) | ((new_pc & 0xFF) << 16)
            out.append(encode_vpu_hw_word(
                d['op'], rd=d['rd'], rs0=d['rs0'], rs1=d['rs1'], rs2=d['rs2'],
                flags=d['flags'], subop=d['subop'], imm=new_imm,
            ))
        else:
            out.append(w)
    return tuple(out)


def unrelocate_vpu_imem_words(words: Sequence[int], base_pc: int) -> tuple[int, ...]:
    """Undo `+base_pc` relocation on `LOOP_SET` target PCs so the slice validates at PC=0."""
    if base_pc == 0:
        return tuple(words)
    out: list[int] = []
    for w in words:
        d = decode_vpu_hw_word(w)
        if d['op'] == VPU_HW_OP_LOOP_SET:
            abs_pc = (d['imm'] >> 16) & 0xFF
            rel_pc = abs_pc - base_pc
            if not (0 <= rel_pc < len(words)):
                raise ValueError(
                    f'LOOP_SET target {abs_pc} outside kernel slice [{base_pc}..{base_pc + len(words)})'
                )
            new_imm = (d['imm'] & 0xFF00FFFF) | ((rel_pc & 0xFF) << 16)
            out.append(encode_vpu_hw_word(
                d['op'], rd=d['rd'], rs0=d['rs0'], rs1=d['rs1'], rs2=d['rs2'],
                flags=d['flags'], subop=d['subop'], imm=new_imm,
            ))
        else:
            out.append(w)
    return tuple(out)


# ===========================================================================
# 1. Parameterized 64-bit Wave 3B/11B `device_vpu_8lane_top.sv` Kernel Templates
#    (`v9/v9p4` 2-Wide Microcode + `v10` `VSTREAM` `II=1` Hardware Vector Chaining)
# ===========================================================================
def _default_r6_vpu() -> bool:
    """Enable `packed-r6` VPU ISA extensions (`H1-Lite` broadcast wrap + `LN-2Pass-RealGB` `tap_red_a_sq`).
    Set `DEVICE_V10_R6_VPU=0` only when running legacy `packed-r5d` Verilator A/B regressions."""
    return os.environ.get('DEVICE_V10_R6_VPU', '1') != '0'


def build_v10_vstream_kernel_imem(
    kernel_kind: str,
    *,
    bf16_in: bool = True,
    bf16_in1: bool | None = None,
    bf16_in2: bool | None = None,
    bf16_out: bool = True,
    submode: int = 0,
    has_mask: bool = False,
    scalar_lane: int | None = None,
    sanitize_bf16_out: bool = False,
    cols: int | None = None,
    rows: int | None = None,
    in1_bcast: bool = False,
    in2_bcast: bool = False,
    flat_vecs: int | None = None,
    max_imem_words: int = 256,
    r6_vpu: bool | None = None,
    ln_real_gb_range_proved: bool = False,
    causal_mask: bool = False,
    softmax_unit_scale: bool = False,
    quant_scale_bits: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]] | None:
    """Wave 11A/11B (`hardware/v10`): Assemble a shape-independent `VSTREAM` `II=1` hardware
    vector-chaining kernel (`OP_VCHAIN_CFG 6'd30` + `OP_VCHAIN_RUN 6'd31`).

    Exploits `v10`'s 0-extra-DSP/0-extra-BRAM superpowers (`#301 + #302 + #320` locked ISA):
      - Dual-port X-SRAM (`comp_a + comp_b`): 1 OR 2 VLD sources BOTH stream at TRUE `II=1` (8 elem/cyc);
      - Net `+0 DSP` 2nd MUL (`u_mul8_b`): 1-pass `II=1` `RMSNorm Pass 2`, `LN Pass 3`, `FUSED_RMSNORM_POST`;
      - `stage_a=11` (`ROPE_FUSED`): 1-pass `II=2` adjacent-pair RoPE;
      - `VCHAIN_C_MAX/MIN`: `II=1` mixed-INT8->BF16 saturation (`[-16, +16]`) via RowBuf for `cols <= 4096`.
    """
    if quant_scale_bits is not None and not (
        kernel_kind == 'LAYERNORM' and submode == 3 and rows is not None and rows >= 2
        and cols is not None and 0 < cols <= 2048 and cols % 16 == 0 and not bf16_out
        and 0 < quant_scale_bits < 0x7f800000
    ):
        raise ValueError('Invalid direct LayerNorm quantization configuration')
    do_sanitize = bool(sanitize_bf16_out and bf16_out)
    use_r6 = _default_r6_vpu() if r6_vpu is None else bool(r6_vpu)
    if do_sanitize and cols is not None and cols > 4096:
        return None
    if kernel_kind == 'FUSED_ACT2':
        return None

    in1_bf16 = bf16_in if bf16_in1 is None else bf16_in1
    in2_bf16 = bf16_in if bf16_in2 is None else bf16_in2

    def _s0_vld(is_bf16: bool) -> int:
        return VCHAIN_S0_VLD0_BF16 if is_bf16 else VCHAIN_S0_VLD0

    def _s1_vld(is_bf16: bool) -> int:
        return VCHAIN_S1_VLD1_BF16 if is_bf16 else VCHAIN_S1_VLD1

    def _s2_vld(is_bf16: bool) -> int:
        return VCHAIN_S2_VLD2_BF16 if is_bf16 else VCHAIN_S2_VLD2

    def _vst_sink(is_bf16: bool) -> int:
        return VCHAIN_VST_BF16 if is_bf16 else VCHAIN_VST_FP32_CFG

    act_map = {
        0: VPU_HW_ACT_SILU,
        1: VPU_HW_ACT_QGELU,
        2: VPU_HW_ACT_GELU_TANH,
        3: VPU_HW_ACT_TANH,
        4: VPU_HW_ACT_GELU_ERF,
        5: VPU_HW_ACT_SIGMOID,
    }

    a = VPUHardwareAssembler()
    has_2wide_mix = False
    # Unmasked, full-vector rows can use the register-resident softmax
    # reduction below without the extra pre-op or three VSTREAM drains.
    short_softmax = (
        kernel_kind == 'SOFTMAX' and not has_mask and not do_sanitize
        and rows is not None and rows >= 4 and max_imem_words >= 128
        and cols is not None and 0 < cols <= 64 and cols % 8 == 0
    )
    if do_sanitize:
        a.smovi(14, -16.0)
        a.smovi(15, 16.0)

    def _emit_final_pass(
        *,
        stage_a: int,
        stage_b: int = VCHAIN_B_BYPASS,
        s0_src: int,
        s1_src: int = VCHAIN_S1_NONE,
        s2_src: int = VCHAIN_S2_NONE,
        sfu_act_subop: int = 0,
        src0: int = 0,
        src1: int = 1,
        src2: int = 2,
        s_aux: int = 0,
        wrap_loop0: bool = False,
        allow_flat: bool = True,
    ) -> None:
        if not do_sanitize:
            if wrap_loop0 and allow_flat and flat_vecs is not None:
                a.vchain_cfg(
                    stage_a=stage_a, stage_b=stage_b,
                    s0_src=s0_src, s1_src=s1_src, s2_src=s2_src,
                    sink_vst=_vst_sink(bf16_out), sfu_act_subop=sfu_act_subop,
                )
                a.vchain_run(
                    agu_dst=3, src0=src0, src1=src1, src2=src2, s_aux=s_aux,
                    vec_count=flat_vecs, use_imm_cnt=True,
                )
            elif wrap_loop0:
                a.vchain_cfg(
                    stage_a=stage_a, stage_b=stage_b,
                    s0_src=s0_src, s1_src=s1_src, s2_src=s2_src,
                    sink_vst=_vst_sink(bf16_out), sfu_act_subop=sfu_act_subop,
                )
                a.loop_begin(0, 1)
                a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=src2, s_aux=s_aux)
                a.loop_end(0)
            else:
                a.vchain_cfg(
                    stage_a=stage_a, stage_b=stage_b,
                    s0_src=s0_src, s1_src=s1_src, s2_src=s2_src,
                    sink_vst=_vst_sink(bf16_out), sfu_act_subop=sfu_act_subop,
                )
                a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=src2, s_aux=s_aux)
            return
        if wrap_loop0:
            a.loop_begin(0, 1)
        if s2_src == VCHAIN_S2_NONE:
            # Fuse MAX(x, -16.0) for FREE into Stage C -> RowBuf, then 1 II=1 pass MIN(rb, +16.0) -> BF16!
            a.vchain_cfg(
                stage_a=stage_a, stage_b=stage_b, stage_c=VCHAIN_C_MAX_S2,
                s0_src=s0_src, s1_src=s1_src, s2_src=VCHAIN_S2_SRF,
                tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
                sfu_act_subop=sfu_act_subop,
            )
            a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=14, s_aux=s_aux)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_c=VCHAIN_C_MIN_S2,
                s0_src=VCHAIN_S0_RB, s2_src=VCHAIN_S2_SRF,
                sink_vst=VCHAIN_VST_BF16,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=15)
        else:
            # S2 occupied -> spill to RowBuf, then 2 II=1 RowBuf LUT clamp passes (MAX -16, MIN +16 -> BF16)!
            a.vchain_cfg(
                stage_a=stage_a, stage_b=stage_b,
                s0_src=s0_src, s1_src=s1_src, s2_src=s2_src,
                tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
                sfu_act_subop=sfu_act_subop,
            )
            a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=src2, s_aux=s_aux)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_c=VCHAIN_C_MAX_S2,
                s0_src=VCHAIN_S0_RB, s2_src=VCHAIN_S2_SRF,
                tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=14)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, stage_c=VCHAIN_C_MIN_S2,
                s0_src=VCHAIN_S0_RB, s2_src=VCHAIN_S2_SRF,
                sink_vst=VCHAIN_VST_BF16,
            )
            a.vchain_run(agu_dst=3, src0=0, src2=15)
        if wrap_loop0:
            a.loop_end(0)

    if kernel_kind == 'RMSNORM':
        # Wave 13 ROI #2: 1-effective-pass TRUE II=1 RowBuf VSTREAM RMSNorm using C-02 `bg_pf_mode=2`
        # (overlaps Pass 1 `x[r+1]` prefetch + `RED_SUM_SQ` on Port A with Pass 2 `gamma` on Port B!)
        # for `rows >= 2 and cols <= 2048`; fallback to clean 2-pass VSTREAM for single-row or wide rows.
        if (not do_sanitize) and (rows is not None and rows >= 2) and (cols is not None and cols <= 2048):
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SQR,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.loop_begin(0, 1)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)
            a.sadd(5, 5, 0)
            a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
                s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
                sink_vst=_vst_sink(bf16_out),
                bg_pf_mode=2, bg_pf_bf16=bf16_in,
            )
            a.vchain_run(
                agu_dst=3, src0=0, src1=1, s_aux=6,
                rb_pingpong=True, bg_pf_guard_last=True,
            )
            a.loop_end(0)
            a.halt()
        else:
            a.loop_begin(0, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SQR,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)
            a.sadd(5, 5, 0)
            a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
            _emit_final_pass(
                stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
                s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
                src0=0, src1=1, s_aux=6,
            )
            a.loop_end(0)
            a.halt()
    elif kernel_kind == 'LAYERNORM':
        # Numerically stable centered-variance LayerNorm (mu = mean(x), d = x - mu, var = mean(d^2);
        # ZERO catastrophic cancellation!).
        # Wave 13 ROI #1:
        #   - submode 1 (beta==0, arbitrary gamma), 2 (gamma==1, arbitrary beta), 3 (gamma==1 & beta==0):
        #     Pass 3 uses at most ONE SRAM read port (Port B!), leaving Port A 100% FREE for C-02
        #     `bg_pf_mode=1` (prefetch x[r+1] + RED_SUM(x[r+1]) into ping-pong RowBuf half) -> TRUE II=1
        #     2-Pass LayerNorm for ALL rows >= 2 and cols <= 2048 (~2.35x-2.45x vs E17, <= 1e-5 rel_l2)!
        #   - submode 0 (arbitrary non-constant gamma & beta):
        #     overlap bg_pf_mode=1 on narrow rows (cols <= 256 & rows >= 2) where saving 1 VCHAIN drain/row
        #     beats Port-A beta/x sharing; keep clean 3-pass II=1 for wider arbitrary (gamma, beta) rows.
        # design P1-02: Only allow early `d * gamma` ordering (`LN-2Pass-RealGB`) when static immutable
        # `gamma` is proven bounded (`gamma == 0` or `2^-16 <= |gamma| <= 2^16`), guaranteeing 48+ bits
        # of FP32 exponent headroom against overflow for all finite-variance inputs (`|d| < 2^64`).
        ln_r6_real_2pass = (
            use_r6
            and ln_real_gb_range_proved
            and (submode == 0)
            and (not do_sanitize)
            and (rows is not None and rows >= 2)
            and (cols is not None and 0 < cols <= 2048)
        )
        ln_const_2pass = (
            (submode in (1, 2, 3))
            and (not do_sanitize)
            and (rows is not None and rows >= 2)
            and (cols is not None and cols <= 2048)
        )
        # design P1-02: Unproved `use_r6=True` inputs universally fall back to safe 3-pass ordering
        # `(d * inv_std) * gamma + beta` across ALL widths (including `cols <= 256`).
        ln_narrow_2pass = (
            (not use_r6)
            and (submode == 0)
            and (not do_sanitize)
            and (rows is not None and rows >= 2)
            and (cols is not None and cols <= 256)
        )
        # The last RSQRT interpolation bin can undershoot the normalized
        # mantissa and double the result. A slightly smaller operand moves
        # it off that endpoint. Keep the smaller of the two estimates.
        a.smovi(10, 1. - 2. ** -18)
        a.smul(12, 0, 10)
        a.smul(10, 1, 10)

        def inverse_std():
            a.vred_get_sum(6)
            a.smul(7, 6, 1)
            a.smul(11, 6, 10)
            a.sadd(7, 7, 0)
            a.sadd(11, 11, 12)
            a.ssfu(8, 7, VPU_HW_SFU_RSQRT)
            a.ssfu(11, 11, VPU_HW_SFU_RSQRT)

        if ln_r6_real_2pass:
            # Wave 14 (`packed-r6` `#651` `LN-2Pass-RealGB`): TRUE 2-Pass II=1 LayerNorm for
            # arbitrary non-trivial `gamma/beta` (`rows >= 2, cols <= 2048`) via `imm[17] = tap_red_a_sq`:
            #   - Pass 2 computes `d = x - mean` (Stage A) -> `SUM(d^2)` via `tap_red_a_sq=True`,
            #     while Stage B multiplies `d * gamma` (Port B, `src2=1`) -> `RB` (`AFTER_C`)!
            #   - Pass 3 computes `(d * gamma) * inv_std + beta` (Port B, `src2=2`) while
            #     `bg_pf_mode=1` prefetches `x[r+1] + SUM(x[r+1])` on Port A (ZERO port contention!).
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.loop_begin(0, 1)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)  # S5 = mean
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SUB,
                stage_b=VCHAIN_B_MUL_S2,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_SRF,
                s2_src=_s2_vld(in1_bf16),
                tap_rb=VCHAIN_RB_AFTER_C,
                tap_red=VCHAIN_RED_SUM,
                tap_red_a_sq=True,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=5, src2=1, rb_pingpong=True)
            inverse_std()
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL_SAUX,
                stage_b=VCHAIN_B_ADD_S2,
                s0_src=VCHAIN_S0_RB,
                s2_src=_s2_vld(in2_bf16),
                sink_vst=_vst_sink(bf16_out),
                bg_pf_mode=1, bg_pf_bf16=bf16_in,
            )
            a.smax(8, 8, 11, is_min=True)
            a.vchain_run(
                agu_dst=3, src0=0, src2=2, s_aux=8,
                rb_pingpong=True, bg_pf_guard_last=True,
            )
            a.loop_end(0)
            a.halt()
        elif ln_const_2pass or ln_narrow_2pass:
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.loop_begin(0, 1)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)  # S5 = mean
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SUB,
                stage_b=VCHAIN_B_SQR,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_SRF,
                tap_rb=VCHAIN_RB_AFTER_A,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=5, rb_pingpong=True)
            inverse_std()
            a.vred_clr(True, False)
            if submode == 3 and quant_scale_bits is not None:
                # Preserve both FP32 multiplies in order, then round/saturate
                # once. Only the explicit direct-FP32 quantization policy can
                # omit the intermediate BF16 store.
                a.smovi(9, _u32_to_f32(quant_scale_bits))
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1, stage_c=VCHAIN_C_VF2I,
                    s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF, sink_vst=VCHAIN_VST_I8_PACKED,
                    cvt_subop=VPU_HW_VF2I_I8_PACKED, use_cfg_out_dtype=True,
                    bg_pf_mode=1, bg_pf_bf16=bf16_in,
                )
                a.smax(8, 8, 11, is_min=True)
                a.vchain_run(agu_dst=3, src0=0, src1=9, s_aux=8,
                             rb_pingpong=True, bg_pf_guard_last=True)
            elif submode == 3:
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX,
                    s0_src=VCHAIN_S0_RB,
                    sink_vst=_vst_sink(bf16_out),
                    bg_pf_mode=1, bg_pf_bf16=bf16_in,
                )
                a.smax(8, 8, 11, is_min=True)
                a.vchain_run(
                    agu_dst=3, src0=0, s_aux=8,
                    rb_pingpong=True, bg_pf_guard_last=True,
                )
            elif submode == 1:
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
                    sink_vst=_vst_sink(bf16_out),
                    bg_pf_mode=1, bg_pf_bf16=bf16_in,
                )
                a.smax(8, 8, 11, is_min=True)
                a.vchain_run(
                    agu_dst=3, src0=0, src1=1, s_aux=8,
                    rb_pingpong=True, bg_pf_guard_last=True,
                )
            elif submode == 2:
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_ADD_S2,
                    s0_src=VCHAIN_S0_RB, s2_src=_s2_vld(in2_bf16),
                    sink_vst=_vst_sink(bf16_out),
                    bg_pf_mode=1, bg_pf_bf16=bf16_in,
                )
                a.smax(8, 8, 11, is_min=True)
                a.vchain_run(
                    agu_dst=3, src0=0, src2=2, s_aux=8,
                    rb_pingpong=True, bg_pf_guard_last=True,
                )
            else:
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_FMA_S1_S2,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
                    sink_vst=_vst_sink(bf16_out),
                    bg_pf_mode=1, bg_pf_bf16=bf16_in,
                )
                a.smax(8, 8, 11, is_min=True)
                a.vchain_run(
                    agu_dst=3, src0=0, src1=1, src2=2, s_aux=8,
                    rb_pingpong=True, bg_pf_guard_last=True,
                )
            a.loop_end(0)
            a.halt()
        else:
            # 3-pass TRUE II=1 RowBuf VSTREAM LayerNorm (18 IMEM words vs 105 words 2-Wide!)
            a.loop_begin(0, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)  # S5 = mean
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SUB,
                stage_b=VCHAIN_B_SQR,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_SRF,
                tap_rb=VCHAIN_RB_AFTER_A,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=5)
            inverse_std()
            a.smax(8, 8, 11, is_min=True)
            _emit_final_pass(
                stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_FMA_S1_S2,
                s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
                src0=0, src1=1, src2=2, s_aux=8,
            )
            a.loop_end(0)
            a.halt()
    elif kernel_kind == 'SWIGLU':
        _emit_final_pass(
            stage_a=VCHAIN_A_ACT, stage_b=VCHAIN_B_MUL_S1,
            s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16),
            sfu_act_subop=VPU_HW_ACT_SILU, src0=0, src1=1, wrap_loop0=True,
        )
        a.halt()
    elif kernel_kind == 'ROPE':
        _emit_final_pass(
            stage_a=VCHAIN_A_ROPE_FUSED,
            s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
            src0=0, src1=1, src2=2, wrap_loop0=True, allow_flat=False,
        )
        a.halt()
    elif kernel_kind == 'SOFTMAX' and not short_softmax:
        a.loop_begin(0, 1)
        a.vred_clr(True, True)
        if has_mask:
            a.vchain_cfg(
                stage_a=VCHAIN_A_ADD,
                stage_b=VCHAIN_B_MUL_S2,
                s0_src=_s0_vld(bf16_in),
                s1_src=VCHAIN_S1_VLD1_U8M,
                s2_src=VCHAIN_S2_SRF,
                tap_rb=VCHAIN_RB_AFTER_C,
                tap_red=VCHAIN_RED_MAX,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=1, src2=0)
        else:
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL,
                s0_src=_s0_vld(bf16_in),
                s1_src=VCHAIN_S1_SRF,
                tap_rb=VCHAIN_RB_AFTER_A,
                tap_red=VCHAIN_RED_MAX,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=0)
        a.vred_get_max(4)
        if has_mask:
            a.smovi(7, -1.0e30)
            a.smax(4, 4, 7)
        a.vred_clr(True, False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SUB,
            stage_b=VCHAIN_B_SFU,
            s0_src=VCHAIN_S0_RB,
            s1_src=VCHAIN_S1_SRF,
            tap_rb=VCHAIN_RB_AFTER_C,
            tap_red=VCHAIN_RED_SUM,
            sfu_act_subop=VPU_HW_SFU_EXP,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=4)
        a.vred_get_sum(5)
        if has_mask:
            a.smovi(7, 1.0e-30)
            a.smax(5, 5, 7)
        a.ssfu(6, 5, VPU_HW_SFU_RECIP)
        _emit_final_pass(
            stage_a=VCHAIN_A_MUL, s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF,
            src0=0, src1=6,
        )
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'ACT':
        hw_act = act_map.get(submode, VPU_HW_ACT_SILU)
        _emit_final_pass(
            stage_a=VCHAIN_A_ACT, s0_src=_s0_vld(bf16_in),
            sfu_act_subop=hw_act, src0=0, wrap_loop0=True,
        )
        a.halt()
    elif kernel_kind == 'ELTWISE':
        st_a = VCHAIN_A_MUL if submode == 1 else VCHAIN_A_ADD
        if scalar_lane is not None:
            a.vld(15, 1, bf16=False)
            a.vext_s(2, 15, lane=scalar_lane)
            _emit_final_pass(
                stage_a=st_a, s0_src=_s0_vld(bf16_in), s1_src=VCHAIN_S1_SRF,
                src0=0, src1=2, wrap_loop0=True,
            )
            a.halt()
        elif (
            flat_vecs is None
            and (not do_sanitize)
            and (rows is not None and rows >= 4)
            and (cols is not None and cols in (8, 16, 24, 32))
        ):
            # Short-row non-contiguous/broadcast ELTWISE (1..4 vecs/row):
            # Eliminates ~20-cycle per-row VSTREAM VS_DRAIN stall via zero-drain LOOP0 2-Wide MEM||ALU!
            # When in1 is broadcast, hoist its 1..4 vectors into V12..V15 ONCE before LOOP0.
            v_short = cols // 8
            has_2wide_mix = True
            if in1_bcast:
                for k in range(v_short):
                    a.vld(12 + k, 1, bf16=in1_bf16)
                a.loop_begin(0, 1)
                for k in range(v_short):
                    a.vld(k, 0, bf16=bf16_in)
                for k in range(v_short):
                    if submode == 1:
                        a.vmul(4 + k, k, 12 + k)
                    else:
                        a.vadd(4 + k, k, 12 + k)
                for k in range(v_short):
                    a.vst(3, 4 + k, bf16=bf16_out)
                a.loop_end(0)
                a.halt()
            else:
                a.loop_begin(0, 1)
                for k in range(v_short):
                    a.vld(k, 0, bf16=bf16_in)
                for k in range(v_short):
                    a.vld(4 + k, 1, bf16=in1_bf16)
                for k in range(v_short):
                    if submode == 1:
                        a.vmul(8 + k, k, 4 + k)
                    else:
                        a.vadd(8 + k, k, 4 + k)
                for k in range(v_short):
                    a.vst(3, 8 + k, bf16=bf16_out)
                a.loop_end(0)
                a.halt()
        else:
            _emit_final_pass(
                stage_a=st_a, s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16),
                src0=0, src1=1, wrap_loop0=True,
            )
            a.halt()
    elif kernel_kind == 'FUSED_AFFINE':
        # submode=0: pure FMA (x*scale + bias); submode=1..6: fused FMA + ACT(mode = submode - 1)!
        st_b = VCHAIN_B_ACT if submode >= 1 else VCHAIN_B_BYPASS
        hw_act = act_map.get(submode - 1, VPU_HW_ACT_SILU) if submode >= 1 else 0
        if (
            in1_bcast
            and (not do_sanitize)
            and (rows is not None and rows >= 2)
            and (cols is not None and cols <= 4096)
        ):
            # Hoist broadcast s1 (scale) into RowBuf ONCE before LOOP0 -> frees Port B for s2 (bias)!
            # Upgrades 3-VLD II=2 to TRUE II=1 (2.0x throughput for BatchNorm / AdaLN / Affine+Act)!
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=_s0_vld(in1_bf16),
                tap_rb=VCHAIN_RB_S0,
            )
            a.vchain_run(agu_dst=3, src0=1)
            a.vchain_cfg(
                stage_a=VCHAIN_A_FMA, stage_b=st_b,
                s0_src=_s0_vld(bf16_in), s1_src=VCHAIN_S1_RB, s2_src=_s2_vld(in2_bf16),
                sink_vst=_vst_sink(bf16_out), sfu_act_subop=hw_act,
            )
            if flat_vecs is not None:
                a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2, vec_count=flat_vecs, use_imm_cnt=True)
            else:
                a.loop_begin(0, 1)
                a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2)
                a.loop_end(0)
            a.halt()
        else:
            _emit_final_pass(
                stage_a=VCHAIN_A_FMA, stage_b=st_b,
                s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
                sfu_act_subop=hw_act, src0=0, src1=1, src2=2, wrap_loop0=True,
            )
            a.halt()
    elif kernel_kind == 'ARGMAX':
        # 1-pass TRUE II=1 ArgMax -> 16B raw `{u32 idx, f32 val, 0, 0}`
        a.vred_clr(False, True)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS,
            s0_src=_s0_vld(bf16_in),
            tap_red=VCHAIN_RED_MAX_ARG,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.vred_get_max(4, argmax_sd=5)
        a.vmov_pair_s(1, 5, 4)
        a.vst(3, 1, bf16=False, raw16=True)
        a.halt()
    elif kernel_kind == 'GROUPNORM':
        # 3-pass TRUE II=1 GroupNorm (folded scalar affine: `x * (inv_std*gamma) + (beta - mean*inv_std*gamma)`)
        a.smovi(12, 0.0)
        a.vchain_cfg(stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0, tap_red=VCHAIN_RED_SUM)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.vchain_run(agu_dst=3, src0=0)
        a.vred_get_sum(4)
        a.sadd(12, 12, 4)
        a.loop_end(0)
        a.smul(5, 12, 1)  # S5 = global mean
        a.aset_base(0, 0)
        a.smovi(12, 0.0)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SUB, stage_b=VCHAIN_B_SQR,
            s0_src=VCHAIN_S0_VLD0, s1_src=VCHAIN_S1_SRF, tap_red=VCHAIN_RED_SUM,
        )
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.vchain_run(agu_dst=3, src0=0, src1=5)
        a.vred_get_sum(6)
        a.sadd(12, 12, 6)
        a.loop_end(0)
        a.smul(7, 12, 1)
        a.sadd(7, 7, 0)
        a.ssfu(8, 7, VPU_HW_SFU_RSQRT)  # S8 = inv_std
        a.aset_base(0, 0)
        a.aset_base(1, 0)
        a.aset_base(2, 0)
        a.aset_base(3, 0)
        a.vld(14, 1, bf16=False)
        a.vld(15, 2, bf16=False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_FMA,
            s0_src=VCHAIN_S0_VLD0, s1_src=VCHAIN_S1_SRF, s2_src=VCHAIN_S2_SRF,
            sink_vst=VCHAIN_VST_FP32_CFG,
        )
        a.loop_begin(0, 1)
        a.vext_s(9, 14, dynamic_loop0=True)   # S9  = gamma[c]
        a.vext_s(10, 15, dynamic_loop0=True)  # S10 = beta[c]
        a.smul(11, 8, 9)                      # S11 = inv_std * gamma[c]
        a.smul(13, 5, 11)                     # S13 = mean * S11
        a.sadd(12, 10, 13, neg_b=True)        # S12 = beta[c] - mean * S11
        a.vchain_run(agu_dst=3, src0=0, src1=11, src2=12)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_ELTWISE2':
        op1_mul = bool(submode & 1)
        op2_mul = bool(submode & 2)
        two_inp = bool(submode & 4)
        if two_inp or ((not op1_mul) and (not op2_mul)):
            return None
        if op1_mul and (not op2_mul):
            st_a, st_b = VCHAIN_A_FMA, VCHAIN_B_BYPASS
        elif op1_mul and op2_mul:
            st_a, st_b = VCHAIN_A_MUL, VCHAIN_B_MUL_S2
        else:
            st_a, st_b = VCHAIN_A_ADD, VCHAIN_B_MUL_S2
        if (
            in1_bcast
            and (not do_sanitize)
            and (rows is not None and rows >= 2)
            and (cols is not None and cols <= 4096)
        ):
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=_s0_vld(in1_bf16),
                tap_rb=VCHAIN_RB_S0,
            )
            a.vchain_run(agu_dst=3, src0=1)
            a.vchain_cfg(
                stage_a=st_a, stage_b=st_b,
                s0_src=_s0_vld(bf16_in), s1_src=VCHAIN_S1_RB, s2_src=_s2_vld(in2_bf16),
                sink_vst=_vst_sink(bf16_out),
            )
            if flat_vecs is not None:
                a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2, vec_count=flat_vecs, use_imm_cnt=True)
            else:
                a.loop_begin(0, 1)
                a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2)
                a.loop_end(0)
            a.halt()
        else:
            _emit_final_pass(
                stage_a=st_a, stage_b=st_b,
                s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
                src0=0, src1=1, src2=2, wrap_loop0=True,
            )
            a.halt()
    elif kernel_kind == 'FUSED_ELTWISE_ACT':
        op1_mul = bool(submode & 1)
        hw_act = act_map.get((submode >> 1) & 0x7, VPU_HW_ACT_SILU)
        _emit_final_pass(
            stage_a=(VCHAIN_A_MUL if op1_mul else VCHAIN_A_ADD), stage_b=VCHAIN_B_ACT,
            s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16),
            sfu_act_subop=hw_act, src0=0, src1=1, wrap_loop0=True,
        )
        a.halt()
    elif kernel_kind == 'FUSED_ACT_ELTWISE':
        op2_mul = bool(submode & 1)
        hw_act = act_map.get((submode >> 1) & 0x7, VPU_HW_ACT_SILU)
        if op2_mul:
            _emit_final_pass(
                stage_a=VCHAIN_A_ACT, stage_b=VCHAIN_B_MUL_S1,
                s0_src=_s0_vld(bf16_in), s1_src=_s1_vld(in1_bf16),
                sfu_act_subop=hw_act, src0=0, src1=1, wrap_loop0=True,
            )
            a.halt()
        else:
            _emit_final_pass(
                stage_a=VCHAIN_A_ACT, stage_b=VCHAIN_B_ADD_S2,
                s0_src=_s0_vld(bf16_in), s1_src=VCHAIN_S1_NONE, s2_src=_s2_vld(in1_bf16),
                sfu_act_subop=hw_act, src0=0, src1=0, src2=1, wrap_loop0=True,
            )
            a.halt()
    elif kernel_kind == 'FUSED_PRE_SOFTMAX' or short_softmax:
        is_3op_scale_bias = (submode == 2)
        op1_mul = bool(submode & 1)
        b_agu = 2 if (has_mask or is_3op_scale_bias) else 1
        b_bf16 = in2_bf16 if (has_mask or is_3op_scale_bias) else in1_bf16
        b_bcast = in2_bcast if (has_mask or is_3op_scale_bias) else in1_bcast
        v_sm = ((cols + 7) // 8) if cols is not None else 999
        max_v_sm = 6 if max_imem_words >= 128 else 2
        if (
            is_3op_scale_bias
            and (not in2_bcast)
            and (not do_sanitize)
            and (rows is not None and rows >= 4)
            and (1 <= v_sm <= (7 if max_imem_words >= 128 else 2))
        ):
            # Wave 13 ROI #3: Short-row VRF-resident 3-Op FUSED_PRE_SOFTMAX (`1..7` vecs/row, e.g. 7x7=49 cols):
            # Eliminates 3..4 per-row VSTREAM VS_DRAIN stalls (~22 cyc each -> ~66-88 cyc/row!) & RowBuf round-trips,
            # while dual-issuing `VMUL(S0) || VLD(bias)` and `VADD(bias) || VLD_U8MASK` at 2 instructions/cycle!
            has_2wide_mix = True
            a.loop_begin(0, 1)
            a.vred_clr(True, True)
            for k in range(v_sm):
                a.vld(k, 0, bf16=bf16_in)
            for k in range(v_sm):
                a.vmul(k, k, 0, vb_s=True)
                a.vld(7 + k, 2, bf16=in2_bf16)
            if has_mask:
                a.vadd(0, 0, 7)
                for k in range(1, v_sm):
                    a.vadd(k, k, 7 + k)
                    a.vld_u8mask(7 + k - 1, 1, hi_half=((k - 1) & 1))
                a.vld_u8mask(7 + v_sm - 1, 1, hi_half=((v_sm - 1) & 1))
                for k in range(v_sm):
                    a.vadd(k, k, 7 + k)
            else:
                for k in range(v_sm):
                    a.vadd(k, k, 7 + k)
            for k in range(v_sm):
                a.vred_max(k)
            a.vred_get_max(4)
            if has_mask:
                a.smovi(7, -1.0e30)
                a.smax(4, 4, 7)
            a.vred_clr(True, False)
            for k in range(v_sm):
                a.vadd(k, k, 4, vb_s=True, neg_b=True)
            for k in range(v_sm):
                a.vsfu(k, k, VPU_HW_SFU_EXP)
            for k in range(v_sm):
                a.vred_sum(k)
            a.vred_get_sum(5)
            if has_mask:
                a.smovi(7, 1.0e-30)
                a.smax(5, 5, 7)
            a.ssfu(6, 5, VPU_HW_SFU_RECIP)
            for k in range(v_sm):
                a.vmul(k, k, 6, vb_s=True)
            for k in range(v_sm):
                a.vst(3, k, bf16=bf16_out)
            a.loop_end(0)
            a.halt()
        elif short_softmax or (
            (not is_3op_scale_bias)
            and (not do_sanitize)
            and (rows is not None and rows >= 4)
            and (1 <= v_sm <= max_v_sm)
        ):
            # Short-row VRF-resident FUSED_PRE_SOFTMAX (1..6 vecs/row):
            # Eliminates 3..4 per-row VSTREAM VS_DRAIN stalls (~20 cyc each!) and RowBuf round-trips!
            # Entire row lives in V0..V(v-1); broadcast b hoisted into V8..V(8+v-1) ONCE before LOOP0.
            has_2wide_mix = True
            if scalar_lane is not None:
                a.vld(15, b_agu, bf16=False)
                a.vext_s(2, 15, lane=scalar_lane)
            elif b_bcast:
                for k in range(v_sm):
                    a.vld(8 + k, b_agu, bf16=b_bf16)
            a.loop_begin(0, 1)
            a.vred_clr(True, True)
            for k in range(v_sm):
                a.vld(k, 0, bf16=bf16_in)
            if scalar_lane is not None:
                for k in range(v_sm):
                    if op1_mul:
                        a.vmul(k, k, 2, vb_s=True)
                    else:
                        a.vadd(k, k, 2, vb_s=True)
            elif b_bcast:
                for k in range(v_sm):
                    if op1_mul:
                        a.vmul(k, k, 8 + k)
                    else:
                        a.vadd(k, k, 8 + k)
            elif not short_softmax:
                for k in range(v_sm):
                    a.vld(8 + k, b_agu, bf16=b_bf16)
                for k in range(v_sm):
                    if op1_mul:
                        a.vmul(k, k, 8 + k)
                    else:
                        a.vadd(k, k, 8 + k)
            # For a proved triangular mask, LOOP0 supplies the query
            # index. Each vector covers eight keys starting at 8*k.
            if causal_mask:
                for k in range(v_sm):
                    a.vmask_causal(k, k, chunk_off=k)
            elif has_mask:
                m_regs = (6, 7, 14, 15) if b_bcast else tuple(8 + k for k in range(v_sm))
                for k in range(v_sm):
                    mr = m_regs[k % len(m_regs)]
                    a.vld_u8mask(mr, 1, hi_half=(k & 1))
                    a.vadd(k, k, mr)
            # The fused operand may already supply the entire scale.
            if not softmax_unit_scale:
                for k in range(v_sm):
                    a.vmul(k, k, 0, vb_s=True)
            for k in range(v_sm):
                a.vred_max(k)
            a.vred_get_max(4)
            if has_mask:
                a.smovi(7, -1.0e30)
                a.smax(4, 4, 7)
            # LOOP0 clears both accumulators. The MAX pass leaves
            # the sum and its lane mask untouched.
            for k in range(v_sm):
                a.vadd(k, k, 4, vb_s=True, neg_b=True)
            for k in range(v_sm):
                a.vsfu(k, k, VPU_HW_SFU_EXP)
            for k in range(v_sm):
                a.vred_sum(k)
            a.vred_get_sum(5)
            if has_mask:
                a.smovi(7, 1.0e-30)
                a.smax(5, 5, 7)
            a.ssfu(6, 5, VPU_HW_SFU_RECIP)
            for k in range(v_sm):
                a.vmul(k, k, 6, vb_s=True)
            for k in range(v_sm):
                a.vst(3, k, bf16=bf16_out)
            a.loop_end(0)
            a.halt()
        else:
            if scalar_lane is not None:
                a.vld(15, b_agu, bf16=False)
                a.vext_s(2, 15, lane=scalar_lane)
            a.loop_begin(0, 1)
            a.vred_clr(True, True)
            if is_3op_scale_bias:
                # Wave 13 ROI #3: TRUE II=1 3-Op Pre-Softmax (`scores * S0(scale) + AGU2(rel_pos_bias) [+ AGU1(u8_mask)]`):
                # `s1 = SRF(0)` leaves Port B 100% FREE so hardware auto-routes `s2 = VLD2(rel_pos_bias)` to Port B!
                if not has_mask:
                    a.vchain_cfg(
                        stage_a=VCHAIN_A_MUL,
                        stage_b=VCHAIN_B_ADD_S2,
                        s0_src=_s0_vld(bf16_in),
                        s1_src=VCHAIN_S1_SRF,
                        s2_src=_s2_vld(in2_bf16),
                        tap_rb=VCHAIN_RB_AFTER_C,
                        tap_red=VCHAIN_RED_MAX,
                    )
                    a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2)
                else:
                    a.vchain_cfg(
                        stage_a=VCHAIN_A_MUL,
                        stage_b=VCHAIN_B_ADD_S2,
                        s0_src=_s0_vld(bf16_in),
                        s1_src=VCHAIN_S1_SRF,
                        s2_src=_s2_vld(in2_bf16),
                        tap_rb=VCHAIN_RB_AFTER_C,
                    )
                    a.vchain_run(agu_dst=3, src0=0, src1=0, src2=2)
                    a.vchain_cfg(
                        stage_a=VCHAIN_A_ADD,
                        s0_src=VCHAIN_S0_RB,
                        s1_src=VCHAIN_S1_VLD1_U8M,
                        tap_rb=VCHAIN_RB_AFTER_C,
                        tap_red=VCHAIN_RED_MAX,
                    )
                    a.vchain_run(agu_dst=3, src0=0, src1=1)
            elif not has_mask:
                a.vchain_cfg(
                    stage_a=(VCHAIN_A_MUL if op1_mul else VCHAIN_A_ADD),
                    stage_b=VCHAIN_B_MUL_S2,
                    s0_src=_s0_vld(bf16_in),
                    s1_src=(VCHAIN_S1_SRF if scalar_lane is not None else _s1_vld(b_bf16)),
                    s2_src=VCHAIN_S2_SRF,
                    tap_rb=VCHAIN_RB_AFTER_C,
                    tap_red=VCHAIN_RED_MAX,
                )
                a.vchain_run(agu_dst=3, src0=0, src1=(2 if scalar_lane is not None else 1), src2=0)
            else:
                # 100% pure II=1 VSTREAM masked pre-softmax (replaces slow unroll=1 scalar loop!):
                # Pass 1a: (scores op1 b) -> RowBuf at TRUE II=1 (100% sign-safe for any b / scalar_lane)
                # Pass 1b: (RowBuf + u8mask) * shift_scale -> RowBuf + RED_MAX at TRUE II=1 (since shift_scale=2^-shift > 0!)
                a.vchain_cfg(
                    stage_a=(VCHAIN_A_MUL if op1_mul else VCHAIN_A_ADD),
                    s0_src=_s0_vld(bf16_in),
                    s1_src=(VCHAIN_S1_SRF if scalar_lane is not None else _s1_vld(b_bf16)),
                    tap_rb=VCHAIN_RB_AFTER_A,
                )
                a.vchain_run(agu_dst=3, src0=0, src1=(2 if scalar_lane is not None else b_agu))
                a.vchain_cfg(
                    stage_a=VCHAIN_A_ADD,
                    stage_b=VCHAIN_B_MUL_S2,
                    s0_src=VCHAIN_S0_RB,
                    s1_src=VCHAIN_S1_VLD1_U8M,
                    s2_src=VCHAIN_S2_SRF,
                    tap_rb=VCHAIN_RB_AFTER_C,
                    tap_red=VCHAIN_RED_MAX,
                )
                a.vchain_run(agu_dst=3, src0=0, src1=1, src2=0)
            a.vred_get_max(4)
            if has_mask:
                a.smovi(7, -1.0e30)
                a.smax(4, 4, 7)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SUB,
                stage_b=VCHAIN_B_SFU,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_SRF,
                tap_rb=VCHAIN_RB_AFTER_C,
                tap_red=VCHAIN_RED_SUM,
                sfu_act_subop=VPU_HW_SFU_EXP,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=4)
            a.vred_get_sum(5)
            if has_mask:
                a.smovi(7, 1.0e-30)
                a.smax(5, 5, 7)
            a.ssfu(6, 5, VPU_HW_SFU_RECIP)
            _emit_final_pass(
                stage_a=VCHAIN_A_MUL, s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF,
                src0=0, src1=6,
            )
            a.loop_end(0)
            a.halt()
    elif kernel_kind == 'FUSED_PRE_RMSNORM':
        op1_mul = bool(submode & 1)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.vchain_cfg(
            stage_a=(VCHAIN_A_MUL if op1_mul else VCHAIN_A_ADD),
            stage_b=VCHAIN_B_SQR,
            s0_src=_s0_vld(bf16_in),
            s1_src=_s1_vld(in2_bf16),
            tap_rb=VCHAIN_RB_AFTER_A,
            tap_red=VCHAIN_RED_SUM,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=2)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        _emit_final_pass(
            stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
            s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
            src0=0, src1=1, s_aux=6,
        )
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_RMSNORM_POST':
        op2_mul = bool(submode & 1)
        if op2_mul:
            if cols is not None and cols > 4096:
                return None
            # True II=1 RowBuf VSTREAM for `((x * inv_rms) * gamma) * b` (e.g., GRN / Gated RMSNorm)!
            # When cols <= 2048 & rows >= 2: overlap Pass 1 of row r+1 (bg_pf_mode=2 RB+RED_SUM_SQ)
            # with Pass 3 of row r (Port B reads b, Port A prefetches x[r+1] -> 2 effective II=1 passes!).
            if (not do_sanitize) and (rows is not None and rows >= 2) and (cols is not None and cols <= 2048):
                a.vred_clr(True, False)
                a.vchain_cfg(
                    stage_a=VCHAIN_A_SQR,
                    s0_src=_s0_vld(bf16_in),
                    tap_rb=VCHAIN_RB_S0,
                    tap_red=VCHAIN_RED_SUM,
                )
                a.vchain_run(agu_dst=3, src0=0)
                a.loop_begin(0, 1)
                a.vred_get_sum(4)
                a.smul(5, 4, 1)
                a.sadd(5, 5, 0)
                a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
                a.vred_clr(True, False)
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
                    tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
                )
                a.vchain_run(agu_dst=3, src0=0, src1=1, s_aux=6, rb_pingpong=True)
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in2_bf16),
                    sink_vst=_vst_sink(bf16_out),
                    bg_pf_mode=2, bg_pf_bf16=bf16_in,
                )
                a.vchain_run(
                    agu_dst=3, src0=0, src1=2,
                    rb_pingpong=True, bg_pf_guard_last=True,
                )
                a.loop_end(0)
                a.halt()
            else:
                a.loop_begin(0, 1)
                a.vred_clr(True, False)
                a.vchain_cfg(
                    stage_a=VCHAIN_A_SQR,
                    s0_src=_s0_vld(bf16_in),
                    tap_rb=VCHAIN_RB_S0,
                    tap_red=VCHAIN_RED_SUM,
                )
                a.vchain_run(agu_dst=3, src0=0)
                a.vred_get_sum(4)
                a.smul(5, 4, 1)
                a.sadd(5, 5, 0)
                a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
                a.vchain_cfg(
                    stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_MUL_S1,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16),
                    tap_rb=VCHAIN_RB_AFTER_C, sink_vst=VCHAIN_VST_NONE,
                )
                a.vchain_run(agu_dst=3, src0=0, src1=1, s_aux=6)
                _emit_final_pass(
                    stage_a=VCHAIN_A_MUL,
                    s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in2_bf16),
                    src0=0, src1=2,
                )
                a.loop_end(0)
                a.halt()
        else:
            a.loop_begin(0, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SQR,
                s0_src=_s0_vld(bf16_in),
                tap_rb=VCHAIN_RB_S0,
                tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)
            a.sadd(5, 5, 0)
            a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
            _emit_final_pass(
                stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_FMA_S1_S2,
                s0_src=VCHAIN_S0_RB, s1_src=_s1_vld(in1_bf16), s2_src=_s2_vld(in2_bf16),
                src0=0, src1=1, src2=2, s_aux=6,
            )
            a.loop_end(0)
            a.halt()
    else:
        return None

    code_words: tuple[int, ...] = tuple(a.code)
    if has_2wide_mix:
        code_words, val = schedule_vpu_2wide_dual_issue(code_words, any2_pipes=False)
    else:
        val = validate_vpu_hw_program(code_words)
    val['unroll_sh'] = 0
    val['unroll_factor'] = 1
    val['vstream'] = True
    return code_words, val


def build_v9_vpu_kernel_imem(
    kernel_kind: str,
    *,
    bf16_in: bool = True,
    bf16_in1: bool | None = None,
    bf16_in2: bool | None = None,
    bf16_out: bool = True,
    submode: int = 0,
    has_mask: bool = False,
    scalar_lane: int | None = None,
    unroll_sh: int = 0,
    sanitize_bf16_out: bool = False,
    schedule_2wide: bool = True,
    any2_pipes: bool = True,
    use_vstream: bool = False,
    cols: int | None = None,
    rows: int | None = None,
    in1_bcast: bool = False,
    in2_bcast: bool = False,
    flat_vecs: int | None = None,
    max_imem_words: int = 256,
    r6_vpu: bool | None = None,
    ln_real_gb_range_proved: bool = False,
    causal_mask: bool = False,
    softmax_unit_scale: bool = False,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Assemble a reusable, shape- & address-independent 64-bit `v9/v9p4/v10` VPU microprogram.

    When `use_vstream=True` (`hardware/v10`), emits `OP_VCHAIN_CFG/RUN` `II=1` hardware vector
    chaining microcode (with automatic fallback to 2-Wide microcode for `ROPE` / irregular ops).
    """
    if use_vstream:
        vs = build_v10_vstream_kernel_imem(
            kernel_kind,
            bf16_in=bf16_in,
            bf16_in1=bf16_in1,
            bf16_in2=bf16_in2,
            bf16_out=bf16_out,
            submode=submode,
            has_mask=has_mask,
            scalar_lane=scalar_lane,
            sanitize_bf16_out=sanitize_bf16_out,
            cols=cols,
            rows=rows,
            in1_bcast=in1_bcast,
            in2_bcast=in2_bcast,
            flat_vecs=flat_vecs,
            max_imem_words=max_imem_words,
            r6_vpu=r6_vpu,
            ln_real_gb_range_proved=ln_real_gb_range_proved,
            causal_mask=causal_mask,
            softmax_unit_scale=softmax_unit_scale,
        )
        if vs is not None:
            return vs
        any2_pipes = False  # v10 base uses high-Fmax v9p3 MEM||ALU 2-Wide for fallback ops!
    if unroll_sh not in (0, 1, 2):
        raise ValueError(f'unroll_sh must be 0, 1, or 2, got {unroll_sh!r}')
    in1_bf16 = bf16_in if bf16_in1 is None else bf16_in1
    in2_bf16 = bf16_in if bf16_in2 is None else bf16_in2
    if kernel_kind in ('ROPE', 'GROUPNORM'):
        eff_sh = min(unroll_sh, 1)
    elif kernel_kind == 'ARGMAX':
        eff_sh = 0
    else:
        eff_sh = unroll_sh
    u = 1 << eff_sh

    a = VPUHardwareAssembler()
    do_sanitize = bool(sanitize_bf16_out and bf16_out)
    if do_sanitize:
        # Mixed INT8->BF16 boundary saturation: clamp NaN/Inf from raw INT32 PE outputs to finite [-16, +16]
        # before BF16 quantization so downstream BF16 attention ops (`N%32!=0`) never hit sticky `pe_nan_inf_flag`.
        a.smovi(14, -16.0)
        a.smovi(15, 16.0)

    def _emit_vst_vec(vregs: Sequence[int]) -> None:
        if do_sanitize:
            for vr in vregs:
                a.vmax_min(vr, vr, 14, is_min=False, vb_s=True)
            for vr in vregs:
                a.vmax_min(vr, vr, 15, is_min=True, vb_s=True)
        for vr in vregs:
            a.vst(3, vr, bf16=bf16_out)

    if kernel_kind == 'RMSNORM':
        # Single-pass RowBuf RMSNorm: SRF[0]=eps, SRF[1]=1/cols, AGU0=x, AGU1=gamma, AGU3=y
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vrst(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, k, k)
        for k in range(u):
            a.vred_sum(u + k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(2 * u + k, k, 6, vb_s=True)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vmul(3 * u + k, 2 * u + k, u + k)
        _emit_vst_vec([3 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'LAYERNORM':
        # Single-pass RowBuf LayerNorm: SRF[0]=eps, SRF[1]=1/cols, AGU0=x, AGU1=gamma, AGU2=beta, AGU3=y
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vrst(k, k, sh=eff_sh)
        for k in range(u):
            a.vred_sum(k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)  # S5 = mean
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vadd(u + k, k, 5, vb_s=True, neg_b=True)
        for k in range(u):
            a.vrst(u + k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(2 * u + k, u + k, u + k)
        for k in range(u):
            a.vred_sum(2 * u + k)
        a.loop_end(1)
        a.vred_get_sum(6)
        a.smul(7, 6, 1)
        a.sadd(7, 7, 0)
        a.ssfu(8, 7, VPU_HW_SFU_RSQRT)  # S8 = inv_std
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, k, 8, vb_s=True)
        for k in range(u):
            a.vld(2 * u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vld(3 * u + k, 2, bf16=in2_bf16)
        for k in range(u):
            a.vfma(k, u + k, 2 * u + k, 3 * u + k)
        _emit_vst_vec(list(range(u)))
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'SWIGLU':
        # Fused 8-lane SwiGLU: out = SiLU(AGU0) * AGU1 (hides AGU1 VLD behind 8-cyc VACT!)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vact(2 * u + k, k, VPU_HW_ACT_SILU)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vmul(3 * u + k, 2 * u + k, u + k)
        _emit_vst_vec([3 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'SOFTMAX':
        # Single-pass RowBuf Softmax: SRF[0]=scale(2^-shift), AGU0=scores, [AGU1=uint8 mask], AGU3=prob
        # RowBuf[0..511] stores scaled/masked scores in Pass 1 and overwrites in-place with exp(x-max) in Pass 2!
        a.loop_begin(0, 1)
        a.vred_clr(True, True)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vmul(u + k, k, 0, vb_s=True)
        if has_mask:
            # v9p1 VLD_U8MASK (subop=2): reads 1B/elem uint8 mask -> {0.0, -inf}
            for k in range(u):
                a.vld_u8mask(k, 1, hi_half=(k & 1))
            for k in range(u):
                a.vadd(u + k, u + k, k)
        for k in range(u):
            a.vrst(u + k, k, sh=eff_sh)
        for k in range(u):
            a.vred_max(u + k)
        a.loop_end(1)
        a.vred_get_max(4)
        if has_mask:
            # All-masked row guard (e.g. align(m,8) zero-padded rows): clamp max >= -1e30 so (-inf)-(-1e30)=-inf, not NaN!
            a.smovi(7, -1.0e30)
            a.smax(4, 4, 7)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vadd(u + k, k, 4, vb_s=True, neg_b=True)
        for k in range(u):
            a.vsfu(2 * u + k, u + k, VPU_HW_SFU_EXP)
        for k in range(u):
            a.vrst(2 * u + k, k, sh=eff_sh)
        for k in range(u):
            a.vred_sum(2 * u + k)
        a.loop_end(1)
        a.vred_get_sum(5)
        if has_mask:
            # Clamp sum >= 1e-30 so all-masked row computes 0.0 * recip(1e-30) = 0.0 (zero NaN/Inf!)
            a.smovi(7, 1.0e-30)
            a.smax(5, 5, 7)
        a.ssfu(6, 5, VPU_HW_SFU_RECIP)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, k, 6, vb_s=True)
        _emit_vst_vec([u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'ROPE':
        # Fused 8-lane Adjacent-Pair RoPE: AGU0=x, AGU1=cos, AGU2=sin, AGU3=y
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vswap_neg(3 * u + k, k)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vmul(4 * u + k, k, u + k)
        for k in range(u):
            a.vld(2 * u + k, 2, bf16=in2_bf16)
        for k in range(u):
            a.vfma(5 * u + k, 3 * u + k, 2 * u + k, 4 * u + k)
        _emit_vst_vec([5 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'ACT':
        # Exact OpenNPU OP14 mode identity:
        # 0=SILU, 1=QGELU, 2=GELU_TANH, 3=TANH, 4=GELU_ERF, 5=SIGMOID
        act_map = {
            0: VPU_HW_ACT_SILU,
            1: VPU_HW_ACT_QGELU,
            2: VPU_HW_ACT_GELU_TANH,
            3: VPU_HW_ACT_TANH,
            4: VPU_HW_ACT_GELU_ERF,
            5: VPU_HW_ACT_SIGMOID,
        }
        hw_act = act_map.get(submode, VPU_HW_ACT_SILU)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vact(u + k, k, hw_act)
        _emit_vst_vec([u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'ELTWISE':
        # submode: 0=VADD, 1=VMUL; optional `scalar_lane` extracts FP32 scalar from AGU1 word!
        if scalar_lane is not None:
            a.vld(15, 1, bf16=False)
            a.vext_s(2, 15, lane=scalar_lane)
            a.loop_begin(0, 1)
            a.loop_begin(1, 1, subop=eff_sh)
            for k in range(u):
                a.vld(k, 0, bf16=bf16_in)
            for k in range(u):
                if submode == 1:
                    a.vmul(u + k, k, 2, vb_s=True)
                else:
                    a.vadd(u + k, k, 2, vb_s=True)
            _emit_vst_vec([u + k for k in range(u)])
            a.loop_end(1)
            a.loop_end(0)
            a.halt()
        else:
            a.loop_begin(0, 1)
            a.loop_begin(1, 1, subop=eff_sh)
            for k in range(u):
                a.vld(k, 0, bf16=bf16_in)
            for k in range(u):
                a.vld(u + k, 1, bf16=in1_bf16)
            for k in range(u):
                if submode == 1:
                    a.vmul(2 * u + k, k, u + k)
                else:
                    a.vadd(2 * u + k, k, u + k)
            _emit_vst_vec([2 * u + k for k in range(u)])
            a.loop_end(1)
            a.loop_end(0)
            a.halt()
    elif kernel_kind == 'FUSED_AFFINE':
        # 3-operand Fused Affine / MAC8: out = AGU0 * AGU1 + AGU2 (supports mixed BF16/FP32 + optional post-ACT!)
        act_map = {
            0: VPU_HW_ACT_SILU,
            1: VPU_HW_ACT_QGELU,
            2: VPU_HW_ACT_GELU_TANH,
            3: VPU_HW_ACT_TANH,
            4: VPU_HW_ACT_GELU_ERF,
            5: VPU_HW_ACT_SIGMOID,
        }
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vld(2 * u + k, 2, bf16=in2_bf16)
        for k in range(u):
            a.vfma(3 * u + k, k, u + k, 2 * u + k)
        if submode >= 1:
            hw_act = act_map.get(submode - 1, VPU_HW_ACT_SILU)
            for k in range(u):
                a.vact(3 * u + k, 3 * u + k, hw_act)
        _emit_vst_vec([3 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'ARGMAX':
        # OP12 Top-1 / ArgMax -> writes exact 16B `{uint32 idx, fp32 val, 0, 0}` via VMOV_PAIR_S + VST.raw16
        a.vred_clr(False, True)
        a.loop_begin(1, 1, subop=0)
        a.vld(0, 0, bf16=bf16_in)
        a.vred_max(0)
        a.loop_end(1)
        a.vred_get_max(4, argmax_sd=5)      # S4 = max_val, S5 = argmax_idx
        a.vmov_pair_s(1, 5, 4)              # V1[0]=idx, V1[1]=val, V1[2..7]=0
        a.vst(3, 1, bf16=False, raw16=True) # exact 16B raw store (exempt from tail_mask)
        a.halt()
    elif kernel_kind == 'GROUPNORM':
        # OP19 GroupNorm over `[channels, spatial]` FP32 (channels <= 8), per-channel gamma(AGU1)/beta(AGU2).
        # SRF[0] = eps, SRF[1] = 1/(channels * spatial). Reset `red_sum_vec_idx` per channel row and
        # accumulate global sum/sum-of-sq into S12 across `LOOP 0` so P0-3 tail mask applies cleanly per row!
        a.smovi(12, 0.0)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=False)
        for k in range(u):
            a.vred_sum(k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.sadd(12, 12, 4)
        a.loop_end(0)
        a.smul(5, 12, 1)  # S5 = global mean
        a.aset_base(0, 0)
        a.smovi(12, 0.0)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=False)
        for k in range(u):
            a.vadd(u + k, k, 5, vb_s=True, neg_b=True)
        for k in range(u):
            a.vmul(2 * u + k, u + k, u + k)
        for k in range(u):
            a.vred_sum(2 * u + k)
        a.loop_end(1)
        a.vred_get_sum(6)
        a.sadd(12, 12, 6)
        a.loop_end(0)
        a.smul(7, 12, 1)
        a.sadd(7, 7, 0)
        a.ssfu(8, 7, VPU_HW_SFU_RSQRT)  # S8 = inv_std
        a.aset_base(0, 0)
        a.aset_base(1, 0)
        a.aset_base(2, 0)
        a.aset_base(3, 0)
        a.vld(14, 1, bf16=False)  # V14 = gamma[0..7]
        a.vld(15, 2, bf16=False)  # V15 = beta[0..7]
        a.loop_begin(0, 1)
        a.vext_s(9, 14, dynamic_loop0=True)   # S9  = gamma[c]
        a.vext_s(10, 15, dynamic_loop0=True)  # S10 = beta[c]
        a.smul(11, 8, 9)                      # S11 = inv_std * gamma[c]
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=False)
        for k in range(u):
            a.vadd(u + k, k, 5, vb_s=True, neg_b=True)
        for k in range(u):
            a.vmul(2 * u + k, u + k, 11, vb_s=True)
        for k in range(u):
            a.vadd(k, 2 * u + k, 10, vb_s=True)
        for k in range(u):
            a.vst(3, k, bf16=False)
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_ELTWISE2':
        # Wave 8A Breakthrough 2: Single-pass VRF fusion of 2 consecutive OP13 (ADD/MUL) ops!
        # submode: bit0=op1(0=ADD,1=MUL), bit1=op2(0=ADD,1=MUL), bit2=two_inp, bit3=reuse_in1
        op1_mul = bool(submode & 1)
        op2_mul = bool(submode & 2)
        two_inp = bool(submode & 4)
        reuse_in1 = bool(submode & 8)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            if op1_mul:
                a.vmul(2 * u + k, k, u + k)
            else:
                a.vadd(2 * u + k, k, u + k)
        if two_inp:
            for k in range(u):
                src2 = (u + k) if reuse_in1 else k
                dst2 = k if reuse_in1 else (u + k)
                if op2_mul:
                    a.vmul(dst2, 2 * u + k, src2)
                else:
                    a.vadd(dst2, 2 * u + k, src2)
            _emit_vst_vec([(k if reuse_in1 else (u + k)) for k in range(u)])
        else:
            for k in range(u):
                a.vld(k, 2, bf16=in2_bf16)
            for k in range(u):
                if op2_mul:
                    a.vmul(u + k, 2 * u + k, k)
                else:
                    a.vadd(u + k, 2 * u + k, k)
            _emit_vst_vec([u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_ELTWISE_ACT':
        # Single-pass VRF fusion of OP13 (ADD/MUL) -> OP14 (ACT): out = act(op1(AGU0, AGU1))
        # submode: bit0=op1(0=ADD,1=MUL), bits[3:1]=act_mode(0..5)
        op1_mul = bool(submode & 1)
        act_m = (submode >> 1) & 0x7
        act_map = {
            0: VPU_HW_ACT_SILU, 1: VPU_HW_ACT_QGELU, 2: VPU_HW_ACT_GELU_TANH,
            3: VPU_HW_ACT_TANH, 4: VPU_HW_ACT_GELU_ERF, 5: VPU_HW_ACT_SIGMOID,
        }
        hw_act = act_map.get(act_m, VPU_HW_ACT_SILU)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            if op1_mul:
                a.vmul(2 * u + k, k, u + k)
            else:
                a.vadd(2 * u + k, k, u + k)
        for k in range(u):
            a.vact(k, 2 * u + k, hw_act)
        _emit_vst_vec(list(range(u)))
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_ACT_ELTWISE':
        # Single-pass VRF fusion of OP14 (ACT) -> OP13 (ADD/MUL): out = op2(act(AGU0), AGU1)
        # Hides AGU1 VLD behind 8-cycle VACT latency (automatically fuses GeGLU = GELU(gate)*up!)
        # submode: bit0=op2(0=ADD,1=MUL), bits[3:1]=act_mode(0..5)
        op2_mul = bool(submode & 1)
        act_m = (submode >> 1) & 0x7
        act_map = {
            0: VPU_HW_ACT_SILU, 1: VPU_HW_ACT_QGELU, 2: VPU_HW_ACT_GELU_TANH,
            3: VPU_HW_ACT_TANH, 4: VPU_HW_ACT_GELU_ERF, 5: VPU_HW_ACT_SIGMOID,
        }
        hw_act = act_map.get(act_m, VPU_HW_ACT_SILU)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vact(2 * u + k, k, hw_act)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            if op2_mul:
                a.vmul(k, 2 * u + k, u + k)
            else:
                a.vadd(k, 2 * u + k, u + k)
        _emit_vst_vec(list(range(u)))
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_ACT2':
        # Single-pass VRF fusion of OP14 (ACT1) -> OP14 (ACT2): out = act2(act1(AGU0))
        act1_m = submode & 0x7
        act2_m = (submode >> 3) & 0x7
        act_map = {
            0: VPU_HW_ACT_SILU, 1: VPU_HW_ACT_QGELU, 2: VPU_HW_ACT_GELU_TANH,
            3: VPU_HW_ACT_TANH, 4: VPU_HW_ACT_GELU_ERF, 5: VPU_HW_ACT_SIGMOID,
        }
        hw_act1 = act_map.get(act1_m, VPU_HW_ACT_SILU)
        hw_act2 = act_map.get(act2_m, VPU_HW_ACT_SILU)
        a.loop_begin(0, 1)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vact(u + k, k, hw_act1)
        for k in range(u):
            a.vact(2 * u + k, u + k, hw_act2)
        _emit_vst_vec([2 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_PRE_SOFTMAX':
        # Single-pass VRF fusion of OP13 (ADD/MUL) -> OP15 (SOFTMAX):
        #   Unmasked: AGU0=a, AGU1=b, AGU3=out
        #   Masked:   AGU0=a, AGU1=u8mask (in1_u8_mask=True), AGU2=b, AGU3=out
        # submode: bit0=op1(0=ADD,1=MUL)
        op1_mul = bool(submode & 1)
        b_agu = 2 if has_mask else 1
        b_bf16 = in2_bf16 if has_mask else in1_bf16
        if scalar_lane is not None:
            a.vld(15, b_agu, bf16=False)
            a.vext_s(2, 15, lane=scalar_lane)
        a.loop_begin(0, 1)
        a.vred_clr(True, True)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        if scalar_lane is not None:
            for k in range(u):
                if op1_mul:
                    a.vmul(2 * u + k, k, 2, vb_s=True)
                else:
                    a.vadd(2 * u + k, k, 2, vb_s=True)
        else:
            for k in range(u):
                a.vld(u + k, b_agu, bf16=b_bf16)
            for k in range(u):
                if op1_mul:
                    a.vmul(2 * u + k, k, u + k)
                else:
                    a.vadd(2 * u + k, k, u + k)
        for k in range(u):
            a.vmul(u + k, 2 * u + k, 0, vb_s=True)
        if has_mask:
            for k in range(u):
                a.vld_u8mask(k, 1, hi_half=(k & 1))
            for k in range(u):
                a.vadd(u + k, u + k, k)
        for k in range(u):
            a.vrst(u + k, k, sh=eff_sh)
        for k in range(u):
            a.vred_max(u + k)
        a.loop_end(1)
        a.vred_get_max(4)
        if has_mask:
            a.smovi(7, -1.0e30)
            a.smax(4, 4, 7)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vadd(u + k, k, 4, vb_s=True, neg_b=True)
        for k in range(u):
            a.vsfu(2 * u + k, u + k, VPU_HW_SFU_EXP)
        for k in range(u):
            a.vrst(2 * u + k, k, sh=eff_sh)
        for k in range(u):
            a.vred_sum(2 * u + k)
        a.loop_end(1)
        a.vred_get_sum(5)
        if has_mask:
            a.smovi(7, 1.0e-30)
            a.smax(5, 5, 7)
        a.ssfu(6, 5, VPU_HW_SFU_RECIP)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, k, 6, vb_s=True)
        _emit_vst_vec([u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_PRE_RMSNORM':
        # Single-pass VRF fusion of OP13 (ADD/MUL) -> OP3 (RMSNORM):
        #   AGU0=a, AGU1=gamma (in1_bcast=True), AGU2=b, AGU3=out; SRF[0]=eps, SRF[1]=1/cols
        op1_mul = bool(submode & 1)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vld(u + k, 2, bf16=in2_bf16)
        for k in range(u):
            if op1_mul:
                a.vmul(2 * u + k, k, u + k)
            else:
                a.vadd(2 * u + k, k, u + k)
        for k in range(u):
            a.vrst(2 * u + k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, 2 * u + k, 2 * u + k)
        for k in range(u):
            a.vred_sum(u + k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(2 * u + k, k, 6, vb_s=True)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vmul(3 * u + k, 2 * u + k, u + k)
        _emit_vst_vec([3 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif kernel_kind == 'FUSED_RMSNORM_POST':
        # Single-pass VRF fusion of OP3 (RMSNORM) -> OP13 (ADD/MUL):
        #   AGU0=a, AGU1=gamma (in1_bcast=True), AGU2=b, AGU3=out; SRF[0]=eps, SRF[1]=1/cols
        op2_mul = bool(submode & 1)
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vld(k, 0, bf16=bf16_in)
        for k in range(u):
            a.vrst(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(u + k, k, k)
        for k in range(u):
            a.vred_sum(u + k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.loop_begin(1, 1, subop=eff_sh)
        for k in range(u):
            a.vrld(k, k, sh=eff_sh)
        for k in range(u):
            a.vmul(2 * u + k, k, 6, vb_s=True)
        for k in range(u):
            a.vld(u + k, 1, bf16=in1_bf16)
        for k in range(u):
            a.vmul(k, 2 * u + k, u + k)
        for k in range(u):
            a.vld(u + k, 2, bf16=in2_bf16)
        for k in range(u):
            if op2_mul:
                a.vmul(2 * u + k, k, u + k)
            else:
                a.vadd(2 * u + k, k, u + k)
        _emit_vst_vec([2 * u + k for k in range(u)])
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    else:
        raise ValueError(f'Unsupported VPU kernel_kind: {kernel_kind!r}')

    code_words: tuple[int, ...] = tuple(a.code)
    if schedule_2wide:
        code_words, val = schedule_vpu_2wide_dual_issue(code_words, any2_pipes=any2_pipes)
    else:
        val = validate_vpu_hw_program(code_words)
    val['unroll_sh'] = eff_sh
    val['unroll_factor'] = u
    return code_words, val


# ===========================================================================
# 2. Static 256-Word Resident IMEM Hash-Deduplication Cache
# ===========================================================================
@dataclass
class IMEMCacheEntry:
    cache_key: tuple[Any, ...]
    kernel_kind: str
    start_pc: int
    imem_words: int
    relocated_words: tuple[int, ...]
    kernel_hash32: int
    ddr_src_byte: int
    ddr_bytes: int
    load_cmd_name: str
    last_use_step: int
    validation: dict[str, Any]
    eviction_reset: bool = False


class VPUIMEMCache:
    """Static 256-word / 16-tag-slot VPU IMEM allocator with hash deduplication & epoch rollover."""

    def __init__(self, *, depth: int = VPU_IMEM_DEPTH, max_tag_slots: int = 16) -> None:
        self.depth = depth
        self.max_tag_slots = max_tag_slots
        self.next_free_pc = 0
        self.step = 0
        self.peak_imem_words_used = 0
        self.entries: dict[tuple[Any, ...], IMEMCacheEntry] = {}
        self.all_loaded: list[IMEMCacheEntry] = []
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.imem_bytes_loaded = 0
        self.imem_bytes_saved_by_cache = 0
        self._load_counter = 0

    def lookup_or_allocate(
        self,
        *,
        cache_key: tuple[Any, ...],
        kernel_kind: str,
        unrelocated_words: tuple[int, ...],
        validation: dict[str, Any],
        alloc_ddr_fn,
    ) -> tuple[IMEMCacheEntry, bool]:
        """Return `(entry, cache_hit)`. Allocates IMEM & DDR blob on miss (epoch rollover if full)."""
        self.step += 1
        existing = self.entries.get(cache_key)
        if existing is not None:
            self.hits += 1
            existing.last_use_step = self.step
            self.imem_bytes_saved_by_cache += existing.ddr_bytes
            return existing, True

        n = len(unrelocated_words)
        if n > self.depth:
            raise ValueError(f'Kernel {kernel_kind} requires {n} IMEM words > {self.depth}')

        rollover = not (self.next_free_pc + n <= self.depth and len(self.entries) < self.max_tag_slots)
        start_pc = 0 if rollover else self.next_free_pc
        eviction_reset = True if rollover else (not self.all_loaded)

        # Perform relocation and DDR allocation BEFORE mutating any cache state (exception-safe!)
        reloc = relocate_vpu_imem_words(unrelocated_words, start_pc)
        khash = _words_hash32(reloc)
        blob = _words_to_ddr_bytes(reloc)
        ddr_addr = int(alloc_ddr_fn(blob))

        self.misses += 1
        if rollover:
            # Deterministic full-bank epoch rollover when IMEM depth or 16 hardware tag slots fill!
            if self.next_free_pc > self.peak_imem_words_used:
                self.peak_imem_words_used = self.next_free_pc
            self.evictions += len(self.entries)
            self.entries.clear()
            self.next_free_pc = n
        else:
            self.next_free_pc += n
        if self.next_free_pc > self.peak_imem_words_used:
            self.peak_imem_words_used = self.next_free_pc
        self._load_counter += 1
        load_name = f'v9_op20_imem_{self._load_counter}_{kernel_kind.lower()}'
        entry = IMEMCacheEntry(
            cache_key=cache_key,
            kernel_kind=kernel_kind,
            start_pc=start_pc,
            imem_words=n,
            relocated_words=reloc,
            kernel_hash32=khash,
            ddr_src_byte=ddr_addr,
            ddr_bytes=len(blob),
            load_cmd_name=load_name,
            last_use_step=self.step,
            validation=validation,
            eviction_reset=eviction_reset,
        )
        self.entries[cache_key] = entry
        self.all_loaded.append(entry)
        self.imem_bytes_loaded += len(blob)
        return entry, False

    def summary(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            'imem_depth_words': self.depth,
            'peak_imem_words_used': self.peak_imem_words_used,
            'final_next_free_pc': self.next_free_pc,
            'unique_kernels_loaded': len(self.all_loaded),
            'op20_loads_emitted': self.misses,
            'imem_cache_hits': self.hits,
            'imem_cache_misses': self.misses,
            'imem_cache_hit_rate': round(self.hits / total, 4) if total > 0 else 1.0,
            'imem_evictions': self.evictions,
            'imem_ddr_bytes_loaded': self.imem_bytes_loaded,
            'imem_ddr_bytes_saved_by_cache': self.imem_bytes_saved_by_cache,
            'kernels': [
                {
                    'load_cmd': e.load_cmd_name,
                    'kernel_kind': e.kernel_kind,
                    'start_pc': e.start_pc,
                    'imem_words': e.imem_words,
                    'kernel_hash32': f'0x{e.kernel_hash32:08x}',
                    'ddr_src_byte': e.ddr_src_byte,
                    'ddr_bytes': e.ddr_bytes,
                    'peak_vrf_regs': e.validation['peak_vrf_regs'],
                    'peak_srf_regs': e.validation['peak_srf_regs'],
                    'uses_rowbuf': e.validation['uses_rowbuf'],
                }
                for e in self.all_loaded
            ],
        }


# ===========================================================================
# 3. Full-Program `hardware/v9` Lowering & 3-Engine Overlap Scheduler
# ===========================================================================
def _select_v9_morph_mode_for_op2(
    m_rows: int,
    n_cols: int,
    k_dim: int,
    *,
    precision_mode: str,
    enable_m1_fold: bool = False,
) -> int:
    """Zero-specialization live-V9P1-calibrated Morph-PE mode selector (`MODE0 / MODE1 / MODE2`).

    Calibrated directly against live `PACKED_BIN` 16-bank SRAM measurements (`512b` B-port):
      - `BF16`:
          - `M >= 5`: `MODE0_16x16` ALWAYS wins (`1` M-pass for `5 <= M <= 16` -> `1x` W0/W1 SRAM read
            instead of `2` M-passes in `MODE1_4x64`, cutting BF16 `M_pad=8` decode/LM-Head cycles by `1.37x–1.54x`
            and boosting `PE∩DMA` overlap `3.1x`!)
          - `1 <= M <= 4`: `MODE1_4x64` wins for `N >= 48` (`1` M-pass), `MODE2_4x16x4K` for `N <= 32`
      - `INT8` (Wave 14 Route-A fix):
          - Hardware `matrix_morph_pe_frontend.sv:1189` reads `b_total_lines = 4 * (K/2) = 128` 64B lines
            per `K=64` stripe in `MODE1_4x128` vs `32 core_clk` compute (`4.0x` W-SRAM starvation!) while
            `MODE0_16x32` reads `32` lines (`100%` matched to `32 core_clk` compute, `0` `N%128` waste, and
            `3.5x-4.0x` fewer weight reloads for `M >= 5`). Thus `MODE0_16x32` strictly dominates for `M >= 5`!
      - `W4-g32`: delegate to `select_morph_pe_mode` (W4 packs 4b weights -> `9`/`18` lines/stripe, never starves).
    """
    if enable_m1_fold and precision_mode == 'w4_g32' and m_rows == 1:
        # Stage E5 (fold): M=1 W4-g32 Vector-Fold requires MODE1_4x64 (18 -> 10 core_clk/stripe, 0-ULP!)
        return MORPH_MODE_4X64
    if precision_mode == 'bf16':
        if m_rows >= 5:
            return MORPH_MODE_16X16
        return MORPH_MODE_4X64 if n_cols >= 48 else MORPH_MODE_4X16X4K
    if precision_mode == 'int8':
        if m_rows >= 5:
            return MORPH_MODE_16X16
        return MORPH_MODE_16X16 if (n_cols % 128) != 0 else MORPH_MODE_4X64
    dec = select_morph_pe_mode(
        LayerGEMM(name='op2', op_kind='op2', m=m_rows, n=n_cols, k=k_dim),
        precision_mode=precision_mode,
    )
    return int(dec.chosen_mode)


def _estimate_v9_op21_cycles(
    kernel_kind: str,
    rows: int,
    cols: int,
    *,
    unroll_sh: int = 0,
    use_vstream: bool = False,
) -> int:
    """Live `V9P1/V10` silicon-calibrated 8-Lane VPU cycle estimate."""
    v_vecs = (cols + 7) // 8
    if use_vstream:
        # Wave 11B `v10` VSTREAM II=1 cycle model (1 or 2 VLD -> II=1, 3 VLD -> II=2, + drain/scalar epilogue)
        if kernel_kind in ('RMSNORM', 'FUSED_PRE_RMSNORM', 'FUSED_RMSNORM_POST'):
            return 24 + rows * (2 * v_vecs + 44)
        if kernel_kind == 'LAYERNORM':
            return 24 + rows * (3 * v_vecs + 66)
        if kernel_kind in ('SOFTMAX', 'FUSED_PRE_SOFTMAX'):
            return 24 + rows * (3 * v_vecs + 62)
        if kernel_kind == 'GROUPNORM':
            return 64 + rows * (3 * v_vecs + 36)
        if kernel_kind == 'ARGMAX':
            return 28 + v_vecs
        if kernel_kind in ('FUSED_AFFINE', 'FUSED_ELTWISE2'):
            return 20 + rows * (2 * v_vecs + 14)
        # SWIGLU, ACT, ELTWISE, FUSED_ELTWISE_ACT, FUSED_ACT_ELTWISE (TRUE II=1!)
        return 18 + rows * (v_vecs + 16)
    # Unrolled pipelines hide 3..9 cycle VRF scoreboard stalls across 2x/4x vectors!
    u_div = 1 << unroll_sh
    iters = max(1, (v_vecs + u_div - 1) // u_div)
    if kernel_kind in ('RMSNORM', 'FUSED_PRE_RMSNORM', 'FUSED_RMSNORM_POST'):
        per_iter = {0: 27, 1: 35, 2: 44}[unroll_sh] + (4 if kernel_kind != 'RMSNORM' else 0)
        return 24 + rows * (iters * per_iter + 24)
    if kernel_kind == 'LAYERNORM':
        per_iter = {0: 46, 1: 61, 2: 79}[unroll_sh]
        return 28 + rows * (iters * per_iter + 44)
    if kernel_kind in ('SOFTMAX', 'FUSED_PRE_SOFTMAX'):
        per_iter = {0: 37, 1: 46, 2: 56}[unroll_sh] + (4 if kernel_kind == 'FUSED_PRE_SOFTMAX' else 0)
        return 28 + rows * (iters * per_iter + 38)
    if kernel_kind == 'GROUPNORM':
        per_iter = {0: 32, 1: 42, 2: 54}[unroll_sh]
        return 80 + rows * (iters * per_iter + 18)
    if kernel_kind == 'ARGMAX':
        return 32 + v_vecs * 8
    if kernel_kind in ('SWIGLU', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE', 'FUSED_ACT2'):
        per_iter = {0: 17, 1: 20, 2: 24}[unroll_sh] + (4 if kernel_kind == 'FUSED_ACT2' else 0)
        return 20 + rows * (iters * per_iter + 6)
    if kernel_kind == 'ACT':
        per_iter = {0: 12, 1: 12, 2: 12}[unroll_sh]
        return 18 + rows * (iters * per_iter + 5)
    if kernel_kind in ('FUSED_AFFINE', 'FUSED_ELTWISE2'):
        per_iter = {0: 16, 1: 19, 2: 22}[unroll_sh]
        return 18 + rows * (iters * per_iter + 5)
    # ELTWISE / ROPE
    per_iter = {0: 13, 1: 16, 2: 18}[unroll_sh]
    return 18 + rows * (iters * per_iter + 8)


def _parse_comp_to_vpu_spec(cmd: TileCommand) -> dict[str, Any] | None:
    """Parse any legacy math `Engine.COMP` command (`OP3/6/12/13/14/15/16/19`) into a normalized VPU spec dict."""
    if cmd.engine != Engine.COMP or not cmd.payload:
        return None
    p = cmd.payload
    op = p[0]
    flags = p[1]
    x_group = 'X1' if (flags & 1) else 'X0'

    kernel_kind: str | None = None
    submode = 0
    has_mask = False
    scalar_lane: int | None = None
    bf16_in = True
    bf16_in1: bool | None = None
    bf16_in2: bool | None = None
    bf16_out = True
    use_inst_dtype = False
    in1_use_out_stride = False
    in2_use_out_stride = False
    in1_u8_mask = False
    rows = 1
    cols = 1
    in_stride = 0
    out_stride = 0
    in1_stride = 0
    in2_stride = 0
    scalar0 = 0
    scalar1 = 0
    in1_bcast = False
    in2_bcast = False
    aux_meta = 0
    reads = cmd.reads
    writes = cmd.writes

    if op == 3 and len(p) >= 10:  # RMSNorm
        rows, cols = p[2], p[3]
        if cols > 4096:
            return None
        kernel_kind = 'RMSNORM'
        in_stride, out_stride = p[7], p[8]
        bf16_in = True
        bf16_in1 = True
        bf16_out = True
        scalar0 = p[9]
        scalar1 = _f32_to_u32(1.0 / float(max(1, cols)))
        in1_bcast = True
        aux_meta = flags & 0x7
    elif op == 16 and len(p) >= 11:  # LayerNorm
        if flags & 4:
            return None
        rows, cols = p[2], p[3]
        if cols > 4096:
            return None
        kernel_kind = 'LAYERNORM'
        in_stride, out_stride = p[7], p[8]
        bf16_in = False
        bf16_in1 = False
        bf16_in2 = False
        bf16_out = bool(flags & 2)
        scalar0 = p[10]
        scalar1 = _f32_to_u32(1.0 / float(max(1, cols)))
        in1_bcast = True
        in2_bcast = True
        aux_meta = flags & 0x3
    elif op == 6 and len(p) >= 10:  # SwiGLU
        rows, cols = p[2], p[3]
        in_stride, out_stride = p[7], p[8]
        if p[9] != in_stride:
            return None
        in1_stride = p[9]
        kernel_kind = 'SWIGLU'
        bf16_in = bool(flags & 8)
        bf16_in1 = bf16_in
        bf16_out = bool(flags & 2)
        aux_meta = flags & 0x1F
    elif op == 15 and len(p) >= 10:  # Softmax
        if flags & 128:
            return None
        rows, cols = p[2], p[3]
        if cols > 4096:
            return None
        kernel_kind = 'SOFTMAX'
        in_stride, out_stride = p[7], p[9]
        bf16_in = False
        bf16_out = bool(flags & 2)
        has_mask = bool(flags & 4) and len(reads) == 2
        shift = (flags >> 3) & 0x7
        scalar0 = _f32_to_u32(float(2.0 ** (-shift)))
        if has_mask:
            in1_u8_mask = True
            use_inst_dtype = True
            in1_stride = int(p[8])
            scalar1 = int(p[8])
        aux_meta = (shift << 8) | (1 if has_mask else 0)
    elif op == 12 and len(p) >= 5:  # ArgMax
        kernel_kind = 'ARGMAX'
        rows = 1
        cols = p[2]
        bf16_in = not bool(flags & 2)
        bf16_out = False
        _raw_in_st = align((2 if bf16_in else 4) * cols, 16)
        in_stride = 0 if _raw_in_st > 0xFFFF else _raw_in_st
        out_stride = 16
        aux_meta = 0
    elif op == 19 and len(p) >= 11:  # GroupNorm
        channels, spatial = p[2], p[3]
        if channels > 8:
            return None
        kernel_kind = 'GROUPNORM'
        rows = channels
        cols = spatial
        bf16_in = False
        bf16_in1 = False
        bf16_in2 = False
        bf16_out = False
        in_stride = align(4 * spatial, 16)
        out_stride = in_stride
        scalar0 = p[9]
        scalar1 = p[10]
        in1_bcast = True
        in2_bcast = True
        aux_meta = channels & 0xF
    elif op == 14 and len(p) >= 9:  # Activation
        kernel_kind = 'ACT'
        rows, cols = p[2], p[3]
        in_stride, out_stride = p[7], p[8]
        act_mode = (flags >> 2) & 0x7
        submode = act_mode
        bf16_in = bool(act_mode == 3 or (flags & 32))
        bf16_out = bool(flags & 2)
        aux_meta = act_mode
    elif op == 13 and len(p) >= 10:  # Elementwise / Scalar-Broadcast / Fused Affine
        rows, cols = p[2], p[3]
        in_stride, out_stride = p[7], p[8]
        bf16_out = bool(flags & 2)
        if flags & 32:
            if len(reads) != 2:
                return None
            kernel_kind = 'ELTWISE'
            submode = 1 if (flags & 4) else 0
            bf16_in = bool(flags & 8)
            bf16_in1 = False
            in1_bcast = True
            use_inst_dtype = True
            scalar_lane = (flags >> 6) & 0x3
            aux_meta = submode | (scalar_lane << 4) | 0x80
        elif (flags & 256) and len(reads) == 3 and len(p) >= 12:
            a_bf16 = bool(flags & 8)
            b_bf16 = bool(flags & 16)
            c_bf16 = bool(flags & 512)
            b_stride = p[9]
            acc_stride = p[11]
            in1_bcast = (b_stride == 0)
            in2_bcast = (acc_stride == 0)
            if not in1_bcast and b_stride not in (in_stride, out_stride):
                return None
            if not in2_bcast and acc_stride not in (in_stride, out_stride):
                return None
            kernel_kind = 'FUSED_AFFINE'
            bf16_in = a_bf16
            bf16_in1 = b_bf16
            bf16_in2 = c_bf16
            in1_stride = b_stride
            in2_stride = acc_stride
            in1_use_out_stride = (not in1_bcast) and (b_stride == out_stride) and (b_stride != in_stride)
            in2_use_out_stride = (not in2_bcast) and (acc_stride == out_stride) and (acc_stride != in_stride)
            use_inst_dtype = not (a_bf16 == b_bf16 == c_bf16)
            aux_meta = 2
        else:
            a_bf16 = bool(flags & 8)
            b_bf16 = bool(flags & 16)
            if len(reads) != 2:
                return None
            b_stride = p[9]
            kernel_kind = 'ELTWISE'
            submode = 1 if (flags & 4) else 0
            if b_stride != 0 and b_stride != in_stride and b_stride != out_stride:
                if in_stride == out_stride:
                    reads = (reads[1], reads[0])
                    a_bf16, b_bf16 = b_bf16, a_bf16
                    in_stride = b_stride
                    b_stride = out_stride
                elif b_stride <= 0xFFFF and (b_stride % 16) == 0:
                    in1_u8_mask = True
                    scalar1 = int(b_stride)
                else:
                    return None
            bf16_in = a_bf16
            bf16_in1 = b_bf16
            in1_stride = b_stride
            in1_bcast = (b_stride == 0)
            in1_use_out_stride = (not in1_bcast) and (not in1_u8_mask) and (b_stride == out_stride) and (b_stride != in_stride)
            use_inst_dtype = (a_bf16 != b_bf16) or in1_u8_mask
            aux_meta = submode
    else:
        return None

    if not (1 <= rows <= 0xFFFF and 1 <= cols <= 0xFFFF):
        return None
    if in_stride > 0xFFFF or out_stride > 0xFFFF or (in_stride % 16) or (out_stride % 16):
        return None
    if any(r.space != x_group for r in reads) or len(writes) != 1 or writes[0].space != x_group:
        return None

    return {
        'name': cmd.name,
        'after': cmd.after,
        'kernel_kind': kernel_kind,
        'x_group': x_group,
        'rows': rows,
        'cols': cols,
        'reads': reads,
        'writes': writes,
        'in_stride': in_stride,
        'out_stride': out_stride,
        'in1_stride': in1_stride,
        'in2_stride': in2_stride,
        'bf16_in': bf16_in,
        'bf16_in1': bf16_in if bf16_in1 is None else bf16_in1,
        'bf16_in2': bf16_in if bf16_in2 is None else bf16_in2,
        'bf16_out': bf16_out,
        'in1_bcast': in1_bcast,
        'in2_bcast': in2_bcast,
        'in1_use_out_stride': in1_use_out_stride,
        'in2_use_out_stride': in2_use_out_stride,
        'in1_u8_mask': in1_u8_mask,
        'use_inst_dtype': use_inst_dtype,
        'scalar0': scalar0,
        'scalar1': scalar1,
        'scalar_lane': scalar_lane,
        'submode': submode,
        'has_mask': has_mask,
        'aux_meta': aux_meta,
    }


def _vpu_spec_passes_rtl_vpu_ok(spec: dict[str, Any], *, allow_inplace_vstream: bool = False) -> bool:
    """1:1 mirror of `core_grouped_record_check.sv:293-324` (`vpu_ok`) + non-aliasing check."""
    x_cap = CAPACITY[spec['x_group']]
    rows, cols = spec['rows'], spec['cols']
    in_st, out_st = spec['in_stride'], spec['out_stride']
    if in_st > 0xFFFF or out_st > 0xFFFF or (in_st % 16) or (out_st % 16):
        return False
    reads = spec['reads']
    writes = spec['writes']
    if not (1 <= len(reads) <= 3) or len(writes) != 1:
        return False
    w0 = writes[0]
    if w0.space != spec['x_group'] or w0.start % 16 != 0 or w0.end > x_cap:
        return False
    in0_eb = 2 if spec['bf16_in'] else 4
    out_eb = 2 if spec['bf16_out'] else 4
    for r_idx, r in enumerate(reads):
        if r.space != spec['x_group'] or r.start % 16 != 0 or r.end > x_cap:
            return False
        if r.start < w0.end and w0.start < r.end:
            # 1:1 mirror of `validate_v9_command` (`matrix_isa_contract.py:837-848`):
            # allow strictly monotonic forward-streaming VSTREAM in-place on `reads[0]` ONLY!
            safe_inplace = (
                allow_inplace_vstream
                and r_idx == 0
                and spec['kernel_kind'] in (
                    'ACT', 'ELTWISE', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE',
                    'FUSED_AFFINE', 'FUSED_ELTWISE2',
                )
                and r.start == w0.start
                and w0.end <= r.end
                and out_eb <= in0_eb
                and (rows <= 1 or (out_st == in_st if out_eb == in0_eb else out_st <= in_st))
            )
            if not safe_inplace:
                return False
    if spec['in1_u8_mask'] and (spec['scalar1'] & 0xF) != 0:
        return False
    in0_rb = align((2 if spec['bf16_in'] else 4) * cols, 16)
    in1_rb = align((2 if spec['bf16_in1'] else 4) * cols, 16)
    in2_rb = align((2 if spec['bf16_in2'] else 4) * cols, 16)
    out_rb = align((2 if spec['bf16_out'] else 4) * cols, 16)
    fp32_rb = align(4 * cols, 16)
    u8m_rb = align(cols, 16)
    is_true_u8_mask = bool(spec.get('has_mask')) and spec['kernel_kind'] in ('SOFTMAX', 'FUSED_PRE_SOFTMAX')
    # 1:1 frozen RTL `core_grouped_record_check.sv:424`: flags[17] (USE_INST_DTYPE) checks full FP32
    # final-row width `fp32_rb` on AGU0/AGU1(non-u8mask)/AGU2/AGU3 even for BF16 operands!
    a0_rb = fp32_rb if spec['use_inst_dtype'] else in0_rb
    a1_rb = u8m_rb if is_true_u8_mask else (
        fp32_rb if spec['use_inst_dtype'] else (
            in1_rb if spec['in1_u8_mask'] else max(in1_rb, out_rb if spec['in1_use_out_stride'] else in0_rb)
        )
    )
    a2_rb = fp32_rb if spec['use_inst_dtype'] else max(in2_rb, out_rb if spec['in2_use_out_stride'] else in0_rb)
    a3_rb = fp32_rb if spec['use_inst_dtype'] else out_rb
    in_span = (rows - 1) * in_st
    out_span = (rows - 1) * out_st
    u8m_span = (rows - 1) * (spec['scalar1'] & 0xFFF0)
    if reads[0].start + in_span + a0_rb > x_cap:
        return False
    if len(reads) >= 2:
        a1_span = 0 if spec['in1_bcast'] else (u8m_span if spec['in1_u8_mask'] else (out_span if spec['in1_use_out_stride'] else in_span))
        if reads[1].start + a1_span + a1_rb > x_cap:
            return False
    if len(reads) >= 3:
        a2_span = 0 if spec['in2_bcast'] else (out_span if spec['in2_use_out_stride'] else in_span)
        if reads[2].start + a2_span + a2_rb > x_cap:
            return False
    if w0.start + out_span + a3_rb > x_cap:
        return False
    return True


def _try_fuse_two_vpu_specs(
    s1: dict[str, Any],
    s2: dict[str, Any],
    *,
    keep_rms_chain: bool = False,
    use_vstream: bool = False,
) -> dict[str, Any] | None:
    """Generic zero-model-specialization 2-op VRF fusion rules (Wave 8A Breakthrough 2)."""
    if s1['x_group'] != s2['x_group'] or s1['rows'] != s2['rows'] or s1['cols'] != s2['cols']:
        return None
    t_span = s1['writes'][0]
    matches = [
        idx for idx, r in enumerate(s2['reads'])
        if (r.space, r.start, r.end) == (t_span.space, t_span.start, t_span.end)
    ]
    if len(matches) != 1:
        return None
    t_idx = matches[0]
    k1, k2 = s1['kernel_kind'], s2['kernel_kind']
    cols = s1['cols']
    merged_after = tuple(dict.fromkeys(
        [a for a in (*s1['after'], *s2['after']) if a != s1['name']]
    ))

    def _fit_stride(st: int, bcast: bool, in_st: int, out_st: int) -> tuple[bool, bool] | None:
        if bcast or st == 0:
            return True, False
        if st == in_st:
            return False, False
        if st == out_st:
            return False, True
        return None

    fused: dict[str, Any] | None = None

    # 1. ELTWISE -> ELTWISE => FUSED_ELTWISE2
    if k1 == 'ELTWISE' and k2 == 'ELTWISE' and s1['scalar_lane'] is None and s2['scalar_lane'] is None:
        if not s1['in1_u8_mask'] and not s2['in1_u8_mask']:
            c_idx = 1 - t_idx
            c_span = s2['reads'][c_idx]
            c_bf16 = s2['bf16_in1'] if c_idx == 1 else s2['bf16_in']
            c_bcast = s2['in1_bcast'] if c_idx == 1 else False
            c_st = 0 if c_bcast else (s2['in1_stride'] if c_idx == 1 else s2['in_stride'])
            in_st, out_st = s1['in_stride'], s2['out_stride']
            b_fit = _fit_stride(s1['in1_stride'], s1['in1_bcast'], in_st, out_st)
            if b_fit is not None:
                a_span, b_span = s1['reads'][0], s1['reads'][1]
                same_a = (c_span.space, c_span.start, c_span.end) == (a_span.space, a_span.start, a_span.end) and (not c_bcast) and c_st == in_st and c_bf16 == s1['bf16_in']
                same_b = (c_span.space, c_span.start, c_span.end) == (b_span.space, b_span.start, b_span.end) and c_bcast == s1['in1_bcast'] and c_st == s1['in1_stride'] and c_bf16 == s1['bf16_in1']
                if same_a or same_b:
                    # On VSTREAM (`stream`), `two_inp` `FUSED_ELTWISE2` falls back to 2-Wide (`~2.8x` slower than
                    # two `II=1` VSTREAM ops); keep separate so both stay `II=1` VSTREAM!
                    if not use_vstream:
                        sub = (s1['submode'] & 1) | ((s2['submode'] & 1) << 1) | 4 | (8 if same_b else 0)
                        fused = {
                            **s2,
                            'name': s2['name'], 'after': merged_after,
                            'kernel_kind': 'FUSED_ELTWISE2',
                            'reads': (a_span, b_span), 'writes': s2['writes'],
                            'in_stride': in_st, 'out_stride': out_st,
                            'bf16_in': s1['bf16_in'], 'bf16_in1': s1['bf16_in1'], 'bf16_in2': s1['bf16_in'],
                            'bf16_out': s2['bf16_out'],
                            'in1_bcast': b_fit[0], 'in1_use_out_stride': b_fit[1],
                            'in2_bcast': False, 'in2_use_out_stride': False,
                            'in1_u8_mask': False,
                            'use_inst_dtype': not (s1['bf16_in'] == s1['bf16_in1'] == s2['bf16_out']),
                            'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
                            'submode': sub, 'has_mask': False, 'aux_meta': sub,
                        }
                else:
                    c_fit = _fit_stride(c_st, c_bcast, in_st, out_st)
                    sub = (s1['submode'] & 1) | ((s2['submode'] & 1) << 1)
                    # On VSTREAM (`stream`), `ADD -> ADD` (`sub == 0`) cannot dual-use single `u_add8` and would
                    # fall back to 2-Wide (`vs=0`, `~2.84x` slower than two `FLAT` `II=1` VSTREAM `ADD` ops!).
                    if c_fit is not None and not (use_vstream and sub == 0):
                        fused = {
                            **s2,
                            'name': s2['name'], 'after': merged_after,
                            'kernel_kind': 'FUSED_ELTWISE2',
                            'reads': (a_span, b_span, c_span), 'writes': s2['writes'],
                            'in_stride': in_st, 'out_stride': out_st,
                            'bf16_in': s1['bf16_in'], 'bf16_in1': s1['bf16_in1'], 'bf16_in2': c_bf16,
                            'bf16_out': s2['bf16_out'],
                            'in1_bcast': b_fit[0], 'in1_use_out_stride': b_fit[1],
                            'in2_bcast': c_fit[0], 'in2_use_out_stride': c_fit[1],
                            'in1_u8_mask': False,
                            'use_inst_dtype': not (s1['bf16_in'] == s1['bf16_in1'] == c_bf16 == s2['bf16_out']),
                            'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
                            'submode': sub, 'has_mask': False, 'aux_meta': sub,
                        }

    # 2. ELTWISE -> ACT => FUSED_ELTWISE_ACT
    elif k1 == 'ELTWISE' and k2 == 'ACT' and s1['scalar_lane'] is None and not s1['in1_u8_mask']:
        in_st, out_st = s1['in_stride'], s2['out_stride']
        b_fit = _fit_stride(s1['in1_stride'], s1['in1_bcast'], in_st, out_st)
        if b_fit is not None:
            sub = (s1['submode'] & 1) | ((s2['submode'] & 0x7) << 1)
            fused = {
                **s2,
                'name': s2['name'], 'after': merged_after,
                'kernel_kind': 'FUSED_ELTWISE_ACT',
                'reads': s1['reads'], 'writes': s2['writes'],
                'in_stride': in_st, 'out_stride': out_st,
                'bf16_in': s1['bf16_in'], 'bf16_in1': s1['bf16_in1'], 'bf16_in2': s1['bf16_in'],
                'bf16_out': s2['bf16_out'],
                'in1_bcast': b_fit[0], 'in1_use_out_stride': b_fit[1],
                'in2_bcast': False, 'in2_use_out_stride': False,
                'in1_u8_mask': False,
                'use_inst_dtype': not (s1['bf16_in'] == s1['bf16_in1'] == s2['bf16_out']),
                'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
                'submode': sub, 'has_mask': False, 'aux_meta': sub,
            }

    # 3. ACT -> ELTWISE => FUSED_ACT_ELTWISE (automatically fuses GeGLU = GELU(gate) * up!)
    elif k1 == 'ACT' and k2 == 'ELTWISE' and s2['scalar_lane'] is None and not s2['in1_u8_mask']:
        b_idx = 1 - t_idx
        b_span = s2['reads'][b_idx]
        b_bf16 = s2['bf16_in1'] if b_idx == 1 else s2['bf16_in']
        b_bcast = s2['in1_bcast'] if b_idx == 1 else False
        b_st = 0 if b_bcast else (s2['in1_stride'] if b_idx == 1 else s2['in_stride'])
        in_st, out_st = s1['in_stride'], s2['out_stride']
        b_fit = _fit_stride(b_st, b_bcast, in_st, out_st)
        if b_fit is not None:
            sub = (s2['submode'] & 1) | ((s1['submode'] & 0x7) << 1)
            fused = {
                **s2,
                'name': s2['name'], 'after': merged_after,
                'kernel_kind': 'FUSED_ACT_ELTWISE',
                'reads': (s1['reads'][0], b_span), 'writes': s2['writes'],
                'in_stride': in_st, 'out_stride': out_st,
                'bf16_in': s1['bf16_in'], 'bf16_in1': b_bf16, 'bf16_in2': s1['bf16_in'],
                'bf16_out': s2['bf16_out'],
                'in1_bcast': b_fit[0], 'in1_use_out_stride': b_fit[1],
                'in2_bcast': False, 'in2_use_out_stride': False,
                'in1_u8_mask': False,
                'use_inst_dtype': not (s1['bf16_in'] == b_bf16 == s2['bf16_out']),
                'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
                'submode': sub, 'has_mask': False, 'aux_meta': sub,
            }

    # 4. ACT -> ACT => FUSED_ACT2
    elif k1 == 'ACT' and k2 == 'ACT':
        sub = (s1['submode'] & 0x7) | ((s2['submode'] & 0x7) << 3)
        fused = {
            **s2,
            'name': s2['name'], 'after': merged_after,
            'kernel_kind': 'FUSED_ACT2',
            'reads': s1['reads'], 'writes': s2['writes'],
            'in_stride': s1['in_stride'], 'out_stride': s2['out_stride'],
            'bf16_in': s1['bf16_in'], 'bf16_in1': s1['bf16_in'], 'bf16_in2': s1['bf16_in'],
            'bf16_out': s2['bf16_out'],
            'in1_bcast': False, 'in1_use_out_stride': False,
            'in2_bcast': False, 'in2_use_out_stride': False,
            'in1_u8_mask': False,
            'use_inst_dtype': (s1['bf16_in'] != s2['bf16_out']),
            'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
            'submode': sub, 'has_mask': False, 'aux_meta': sub,
        }

    # 5. ELTWISE -> SOFTMAX => FUSED_PRE_SOFTMAX (unmasked & uint8-masked!)
    elif k1 == 'ELTWISE' and k2 == 'SOFTMAX' and t_idx == 0 and not s1['in1_u8_mask'] and cols <= 2048:
        sc_lane = s1['scalar_lane']
        if sc_lane is None or sc_lane < cols:
            in_st, out_st = s1['in_stride'], s2['out_stride']
            b_fit = _fit_stride(s1['in1_stride'], s1['in1_bcast'], in_st, out_st)
            if b_fit is not None:
                a_span, b_span = s1['reads'][0], s1['reads'][1]
                has_m = s2['has_mask']
                if has_m:
                    u8_span = s2['reads'][1]
                    reads_f = (a_span, u8_span, b_span)
                    in1_bc, in1_uo, in1_u8 = False, False, True
                    in2_bc, in2_uo = b_fit[0], b_fit[1]
                    bf1, bf2 = False, s1['bf16_in1']
                    sc1 = s2['scalar1']
                else:
                    reads_f = (a_span, b_span)
                    in1_bc, in1_uo, in1_u8 = b_fit[0], b_fit[1], False
                    in2_bc, in2_uo = False, False
                    bf1, bf2 = s1['bf16_in1'], s1['bf16_in']
                    sc1 = 0
                sub = s1['submode'] & 1
                fused = {
                    **s2,
                    'name': s2['name'], 'after': merged_after,
                    'kernel_kind': 'FUSED_PRE_SOFTMAX',
                    'reads': reads_f, 'writes': s2['writes'],
                    'in_stride': in_st, 'out_stride': out_st,
                    'bf16_in': s1['bf16_in'], 'bf16_in1': bf1, 'bf16_in2': bf2,
                    'bf16_out': s2['bf16_out'],
                    'in1_bcast': in1_bc, 'in1_use_out_stride': in1_uo, 'in1_u8_mask': in1_u8,
                    'in2_bcast': in2_bc, 'in2_use_out_stride': in2_uo,
                    'use_inst_dtype': True,
                    'scalar0': s2['scalar0'], 'scalar1': sc1, 'scalar_lane': sc_lane,
                    'submode': sub, 'has_mask': has_m,
                    'aux_meta': sub | (2 if has_m else 0) | ((sc_lane & 3) << 4 if sc_lane is not None else 0),
                }

    # 6. ELTWISE -> RMSNORM => FUSED_PRE_RMSNORM (`Residual Add -> RMSNorm`)
    elif k1 == 'ELTWISE' and k2 == 'RMSNORM' and t_idx == 0 and s1['scalar_lane'] is None and not s1['in1_u8_mask'] and cols <= 4096:
        in_st, out_st = s1['in_stride'], s2['out_stride']
        b_fit = _fit_stride(s1['in1_stride'], s1['in1_bcast'], in_st, out_st)
        if b_fit is not None:
            a_span, b_span = s1['reads'][0], s1['reads'][1]
            gamma_span = s2['reads'][1]
            sub = s1['submode'] & 1
            fused = {
                **s2,
                'name': s2['name'], 'after': merged_after,
                'kernel_kind': 'FUSED_PRE_RMSNORM',
                'reads': (a_span, gamma_span, b_span), 'writes': s2['writes'],
                'in_stride': in_st, 'out_stride': out_st,
                'bf16_in': s1['bf16_in'], 'bf16_in1': True, 'bf16_in2': s1['bf16_in1'],
                'bf16_out': s2['bf16_out'],
                'in1_bcast': True, 'in1_use_out_stride': False, 'in1_u8_mask': False,
                'in2_bcast': b_fit[0], 'in2_use_out_stride': b_fit[1],
                'use_inst_dtype': True,
                'scalar0': s2['scalar0'], 'scalar1': s2['scalar1'], 'scalar_lane': None,
                'submode': sub, 'has_mask': False, 'aux_meta': sub,
            }

    # 7. RMSNORM -> ELTWISE => FUSED_RMSNORM_POST (`RMSNorm -> Scale/Add`)
    elif k1 == 'RMSNORM' and k2 == 'ELTWISE' and s2['scalar_lane'] is None and not s2['in1_u8_mask'] and cols <= 4096:
        # When r4_jointslim `rms_chain` is active and s1 qualifies for zero-drain hardware `rms_chain`,
        # running `rms_chain` + 2D-flat `ELTWISE MUL` beats 3-MUL `FUSED_RMSNORM_POST` (~1.7x faster!).
        if keep_rms_chain and (s2['submode'] & 1) == 1 and r4.assess(s1, hw_profile=r4.PROFILE) == 'rms_chain':
            return None
        b_idx = 1 - t_idx
        b_span = s2['reads'][b_idx]
        b_bf16 = s2['bf16_in1'] if b_idx == 1 else s2['bf16_in']
        b_bcast = s2['in1_bcast'] if b_idx == 1 else False
        b_st = 0 if b_bcast else (s2['in1_stride'] if b_idx == 1 else s2['in_stride'])
        in_st, out_st = s1['in_stride'], s2['out_stride']
        b_fit = _fit_stride(b_st, b_bcast, in_st, out_st)
        if b_fit is not None:
            sub = s2['submode'] & 1
            fused = {
                **s2,
                'name': s2['name'], 'after': merged_after,
                'kernel_kind': 'FUSED_RMSNORM_POST',
                'reads': (s1['reads'][0], s1['reads'][1], b_span), 'writes': s2['writes'],
                'in_stride': in_st, 'out_stride': out_st,
                'bf16_in': s1['bf16_in'], 'bf16_in1': True, 'bf16_in2': b_bf16,
                'bf16_out': s2['bf16_out'],
                'in1_bcast': True, 'in1_use_out_stride': False, 'in1_u8_mask': False,
                'in2_bcast': b_fit[0], 'in2_use_out_stride': b_fit[1],
                'use_inst_dtype': True,
                'scalar0': s1['scalar0'], 'scalar1': s1['scalar1'], 'scalar_lane': None,
                'submode': sub, 'has_mask': False, 'aux_meta': sub,
            }

    # 8. FUSED_AFFINE -> ACT => FUSED_AFFINE (with fused post-ACT submode = 1 + act_mode)
    elif k1 == 'FUSED_AFFINE' and k2 == 'ACT' and s1['submode'] == 0 and not s1['in1_u8_mask']:
        in_st, out_st = s1['in_stride'], s2['out_stride']
        b_fit = _fit_stride(s1['in1_stride'], s1['in1_bcast'], in_st, out_st)
        c_fit = _fit_stride(s1['in2_stride'], s1['in2_bcast'], in_st, out_st)
        if b_fit is not None and c_fit is not None:
            sub = 1 + (s2['submode'] & 0x7)
            fused = {
                **s2,
                'name': s2['name'], 'after': merged_after,
                'kernel_kind': 'FUSED_AFFINE',
                'reads': s1['reads'], 'writes': s2['writes'],
                'in_stride': in_st, 'out_stride': out_st,
                'in1_stride': s1['in1_stride'], 'in2_stride': s1['in2_stride'],
                'bf16_in': s1['bf16_in'], 'bf16_in1': s1['bf16_in1'], 'bf16_in2': s1['bf16_in2'],
                'bf16_out': s2['bf16_out'],
                'in1_bcast': b_fit[0], 'in1_use_out_stride': b_fit[1],
                'in2_bcast': c_fit[0], 'in2_use_out_stride': c_fit[1],
                'in1_u8_mask': False,
                'use_inst_dtype': True,
                'scalar0': 0, 'scalar1': 0, 'scalar_lane': None,
                'submode': sub, 'has_mask': False, 'aux_meta': 2 | (sub << 4),
            }

    if fused is None or not _vpu_spec_passes_rtl_vpu_ok(fused, allow_inplace_vstream=use_vstream):
        return None
    return fused


def _validate_final_vpu_launch_contract(
    op21_cmd: TileCommand,
    unreloc_words: Sequence[int],
    *,
    imem_depth: int,
) -> tuple[bool, str]:
    """Final launch-boundary `0x1001`, alias & `IMEM64` hardware contract verifier (design P1-03/05/07 + r6c).

    Validates encoded `OP21` launch metadata, operand-level aliasing, per-AGU cleanliness across loops,
    and every `OP_VCHAIN_CFG`/`OP_VCHAIN_RUN` word against exact `packed-r6` RTL stride, RowBuf capacity,
    `tap_red_a_sq`, `run_rms`, `run_rb_pingpong`, and IMEM placement invariants.
    """
    n_words = len(unreloc_words)
    if n_words < 1 or n_words > imem_depth:
        return False, f'imem_words={n_words} outside [1..{imem_depth}]'
    ki = decode_op21_vpu_launch(op21_cmd.payload)
    start_pc = int(ki['start_pc'])
    imem_w = int(ki['imem_words'])
    if imem_w != n_words or start_pc < 0 or start_pc + n_words > imem_depth:
        return False, f'imem placement [{start_pc}..{start_pc + n_words}) exceeds depth {imem_depth}'

    flags = int(op21_cmd.payload[1])
    rows = int(ki['rows'])
    cols = int(ki['cols'])
    in_st = int(ki['in_row_stride_bytes'])
    out_st = int(ki['out_row_stride_bytes'])
    aux_meta = int(ki['aux_meta'])
    is_vstream_launch = bool((aux_meta >> 26) & 1)
    override_dims = bool(flags & OP21_FLAG_OVERRIDE_DIMS)
    override_agu = bool(flags & OP21_FLAG_OVERRIDE_AGU)
    use_inst_dt = bool(flags & OP21_FLAG_USE_INST_DTYPE)
    bf16_in = bool(flags & OP21_FLAG_BF16_IN)
    bf16_out = bool(flags & OP21_FLAG_BF16_OUT)
    in1_bcast = bool(flags & OP21_FLAG_IN1_BROADCAST_ROW)
    in2_bcast = bool(flags & OP21_FLAG_IN2_BROADCAST_ROW)
    in1_use_out = bool(flags & OP21_FLAG_IN1_USE_OUT_STRIDE)
    in2_use_out = bool(flags & OP21_FLAG_IN2_USE_OUT_STRIDE)
    in1_u8m = bool(flags & OP21_FLAG_IN1_U8_MASK)
    i8_in = bool(flags & OP21_FLAG_I8_IN)
    i8_out = bool(flags & OP21_FLAG_I8_OUT)

    # design P1-07: Final operand-level alias validation after any operand reordering / late fusion.
    # Output may alias ONLY primary operand r0 under proven forward-streaming VSTREAM monotonicity!
    r0_aliased = False
    if len(op21_cmd.writes) == 1:
        w0 = op21_cmd.writes[0]
        in0_el_cmd = 1 if i8_in else (2 if bf16_in else 4)
        out_el_cmd = 1 if i8_out else (2 if bf16_out else 4)
        for r_idx, r_sp in enumerate(op21_cmd.reads):
            if r_sp.space == w0.space and r_sp.start < w0.end and w0.start < r_sp.end:
                if r_idx != 0:
                    return False, f'P1-07 OP21 output aliases non-primary operand r{r_idx}'
                r0_aliased = True
                if not (
                    is_vstream_launch
                    and ki['kernel_kind'] in (
                        'ACT', 'ELTWISE', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE',
                        'FUSED_AFFINE', 'FUSED_ELTWISE2',
                    )
                    and r_sp.start == w0.start
                    and w0.end <= r_sp.end
                    and out_el_cmd <= in0_el_cmd
                    and (rows <= 1 or (out_st == in_st if out_el_cmd == in0_el_cmd else out_st <= in_st))
                ):
                    return False, f'P1-07 OP21 illegal in-place aliasing on primary operand r0 ({ki["kernel_kind"]})'

    decoded_words = [decode_vpu_hw_word(int(w)) for w in unreloc_words]
    # design P1-03: Exact monotone dataflow fixed-point over the full VPU CFG (`LOOP_SET`/`LOOP_END`).
    # Proves per-AGU cleanliness, inner-stride density, active `VCHAIN_CFG`, and operand/span containment
    # across ALL reachable loop iterations `1..inf` and arbitrarily nested loops (never bounded to 1 replay!).
    _ST_UNSET = '__UNSET__'
    _ST_CONFLICT = '__CONFLICT__'

    def _join_flat(a: Any, b: Any) -> Any:
        return a if a == b else _ST_CONFLICT

    def _join_state(
        s1: tuple[int, int, Any, tuple[Any, Any]] | None,
        s2: tuple[int, int, Any, tuple[Any, Any]],
    ) -> tuple[int, int, Any, tuple[Any, Any]]:
        if s1 is None:
            return s2
        return (
            s1[0] | s2[0],
            s1[1] | s2[1],
            _join_flat(s1[2], s2[2]),
            (_join_flat(s1[3][0], s2[3][0]), _join_flat(s1[3][1], s2[3][1])),
        )

    init_dirty = 0xF0 if override_agu else 0xFF
    in_states: list[tuple[int, int, Any, tuple[Any, Any]] | None] = [None] * n_words
    in_states[0] = (init_dirty, 0, _ST_UNSET, (_ST_UNSET, _ST_UNSET))
    worklist: list[int] = [0]
    enq_counts = [0] * n_words
    enq_counts[0] = 1
    max_enq = 40
    cfg_by_pc: dict[int, dict[str, int]] = {}

    def _push_succ(dst_pc: int, st: tuple[int, int, Any, tuple[Any, Any]]) -> tuple[bool, str]:
        if not (0 <= dst_pc < n_words):
            return False, f'VPU control flow falls outside [0..{n_words}) without HALT (design P1-03)'
        merged = _join_state(in_states[dst_pc], st)
        if merged != in_states[dst_pc]:
            in_states[dst_pc] = merged
            enq_counts[dst_pc] += 1
            if enq_counts[dst_pc] > max_enq:
                return False, 'VPU loop fixed-point iteration budget exceeded (design P1-03)'
            worklist.append(dst_pc)
        return True, ''

    while worklist:
        pc = worklist.pop(0)
        st_in = in_states[pc]
        assert st_in is not None
        dirty_m, custom_m, cfg_st, loop_t = st_in
        d = decoded_words[pc]
        op = int(d['op'])
        if op == VPU_HW_OP_HALT:
            continue
        elif op == VPU_HW_OP_LOOP_SET:
            lvl = int(d['rd'])
            if lvl not in (0, 1):
                return False, f'LOOP_SET invalid loop level={lvl} (expected 0 or 1)'
            t_pc = (int(d['imm']) >> 16) & 0xFF
            if not (0 <= t_pc < n_words):
                return False, f'LOOP_SET target_pc={t_pc} out of bounds [0..{n_words})'
            nxt_loop = (t_pc, loop_t[1]) if lvl == 0 else (loop_t[0], t_pc)
            ok_p, msg_p = _push_succ(pc + 1, (dirty_m, custom_m, cfg_st, nxt_loop))
            if not ok_p:
                return False, msg_p
            continue
        elif op == VPU_HW_OP_LOOP_END:
            lvl = int(d['rd'])
            if lvl not in (0, 1):
                return False, f'LOOP_END invalid loop level={lvl} (expected 0 or 1)'
            t_pc_v = loop_t[lvl]
            if not isinstance(t_pc_v, int):
                return False, f'unmatched or conflicting LOOP_END level={lvl} ({t_pc_v})'
            # Explore BOTH back-edge (arbitrary iterations 1..inf) and loop exit (clearing completed level!)
            ok_b, msg_b = _push_succ(t_pc_v, st_in)
            if not ok_b:
                return False, msg_b
            exit_loop_t = (_ST_UNSET, loop_t[1]) if lvl == 0 else (loop_t[0], _ST_UNSET)
            ok_e, msg_e = _push_succ(pc + 1, (dirty_m, custom_m, cfg_st, exit_loop_t))
            if not ok_e:
                return False, msg_e
            continue
        elif op in (VPU_HW_OP_VLD, VPU_HW_OP_VST):
            a_idx = int(d['rs0'])
            nxt_dirty = dirty_m | (1 << a_idx) if 0 <= a_idx < 8 else dirty_m
            ok_p, msg_p = _push_succ(pc + 1, (nxt_dirty, custom_m, cfg_st, loop_t))
            if not ok_p:
                return False, msg_p
            continue
        elif op == VPU_HW_OP_ASET_BASE:
            a_idx = int(d['rd'])
            nxt_dirty = dirty_m
            if 0 <= a_idx < 8:
                if override_agu or (int(d['imm']) % 16) != 0:
                    nxt_dirty |= (1 << a_idx)
                else:
                    nxt_dirty &= ~(1 << a_idx)
            ok_p, msg_p = _push_succ(pc + 1, (nxt_dirty, custom_m, cfg_st, loop_t))
            if not ok_p:
                return False, msg_p
            continue
        elif op == VPU_HW_OP_ASET_STRIDE:
            a_idx = int(d['rd'])
            nxt_dirty = dirty_m | (1 << a_idx) if 0 <= a_idx < 8 else dirty_m
            nxt_custom = custom_m | (1 << a_idx) if 0 <= a_idx < 8 else custom_m
            ok_p, msg_p = _push_succ(pc + 1, (nxt_dirty, nxt_custom, cfg_st, loop_t))
            if not ok_p:
                return False, msg_p
            continue
        elif op == VPU_HW_OP_VCHAIN_CFG:
            imm = int(d['imm'])
            fl = int(d['flags'])
            rs2 = int(d['rs2'])
            stage_a = int(d['rd'])
            stage_b = int(d['rs0'])
            stage_c = int(d['rs1'])
            sink_vst = (rs2 >> 2) & 0x3
            tap_red = rs2 & 0x3
            tap_rb = (fl >> 3) & 0x3
            s0_src = imm & 0x7
            s1_src = (imm >> 3) & 0x7
            s2_src = (imm >> 6) & 0x7
            use_cfg_in = (imm >> 9) & 1
            use_cfg_out = (imm >> 10) & 1
            bg_pf_mode = (imm >> 14) & 0x3
            bg_pf_bf16 = (imm >> 16) & 1  # design P1-08: bit 16 = bg_pf_bf16 (bit 13 is rb_reset_after!)
            tap_red_a_sq = (imm >> 17) & 1
            if s0_src == VCHAIN_S0_RB and s1_src == VCHAIN_S1_RB:
                return False, 'illegal simultaneous s0_is_rb and s1_is_rb'
            if tap_red_a_sq:
                if (
                    not override_dims
                    or tap_red != VCHAIN_RED_SUM
                    or stage_b == VCHAIN_B_BYPASS
                    or bg_pf_mode != 0
                    or stage_a == 12
                    or cols <= 0
                ):
                    return False, 'illegal tap_red_a_sq VCHAIN_CFG (r6c P0-03)'
            cfg_key = (
                stage_a, stage_b, stage_c, sink_vst, tap_red, tap_rb,
                s0_src, s1_src, s2_src, use_cfg_in, use_cfg_out,
                bg_pf_bf16, bg_pf_mode, tap_red_a_sq, int(unreloc_words[pc]),
            )
            cfg_by_pc[pc] = {
                'stage_a': stage_a, 'stage_b': stage_b, 'stage_c': stage_c,
                'sink_vst': sink_vst, 'tap_red': tap_red, 'tap_rb': tap_rb,
                's0_src': s0_src, 's1_src': s1_src, 's2_src': s2_src,
                'use_cfg_in': use_cfg_in, 'use_cfg_out': use_cfg_out,
                'bg_pf_bf16': bg_pf_bf16, 'bg_pf_mode': bg_pf_mode,
                'tap_red_a_sq': tap_red_a_sq,
            }
            ok_p, msg_p = _push_succ(pc + 1, (dirty_m, custom_m, cfg_key, loop_t))
            if not ok_p:
                return False, msg_p
            continue
        elif op == VPU_HW_OP_VCHAIN_RUN:
            if not isinstance(cfg_st, tuple):
                return False, f'VCHAIN_RUN at pc={pc} has unconfigured or conflicting VCHAIN_CFG ({cfg_st}) (design P1-03)'
            (
                c_sa, c_sb, c_sc, c_sink, c_tred, c_trb,
                c_s0, c_s1, c_s2, c_uci, c_uco, c_bpbf, c_bpm, c_trasq, _c_raw,
            ) = cfg_st
            fl = int(d['flags'])
            no_reset_agu = bool(fl & 1)
            use_imm_cnt = bool((fl >> 1) & 1)
            nxt_dirty = dirty_m
            if no_reset_agu or use_imm_cnt:
                s0_v = c_s0 in (VCHAIN_S0_VLD0, VCHAIN_S0_VLD0_BF16, VCHAIN_S0_VLD0_I8)
                s1_v = c_s1 in (VCHAIN_S1_VLD1, VCHAIN_S1_VLD1_BF16, VCHAIN_S1_VLD1_U8M)
                s2_v = c_s2 in (VCHAIN_S2_VLD2, VCHAIN_S2_VLD2_BF16)
                dst_v = (c_sink != VCHAIN_VST_NONE)
                for cond_a, a_idx in (
                    (s0_v, int(d['rs0'])),
                    (s1_v, int(d['rs1'])),
                    (s2_v, int(d['rs2'])),
                    (dst_v, int(d['rd'])),
                ):
                    if cond_a and 0 <= a_idx < 8:
                        nxt_dirty |= (1 << a_idx)
            ok_p, msg_p = _push_succ(pc + 1, (nxt_dirty, custom_m, cfg_st, loop_t))
            if not ok_p:
                return False, msg_p
            continue
        else:
            ok_p, msg_p = _push_succ(pc + 1, st_in)
            if not ok_p:
                return False, msg_p
            continue

    # Verify EVERY reachable `VCHAIN_RUN` at its converged fixed-point invariant state!
    r0_vld_runs_first: set[int] = set()
    for pc, st_in in enumerate(in_states):
        if st_in is None:
            continue
        d = decoded_words[pc]
        if int(d['op']) != VPU_HW_OP_VCHAIN_RUN:
            continue
        dirty_m, custom_m, cfg_st, _ = st_in
        if not isinstance(cfg_st, tuple):
            return False, f'VCHAIN_RUN at pc={pc} has unconfigured or conflicting VCHAIN_CFG ({cfg_st}) (design P1-03)'
        cfg = {
            'stage_a': cfg_st[0], 'stage_b': cfg_st[1], 'stage_c': cfg_st[2],
            'sink_vst': cfg_st[3], 'tap_red': cfg_st[4], 'tap_rb': cfg_st[5],
            's0_src': cfg_st[6], 's1_src': cfg_st[7], 's2_src': cfg_st[8],
            'use_cfg_in': cfg_st[9], 'use_cfg_out': cfg_st[10],
            'bg_pf_bf16': cfg_st[11], 'bg_pf_mode': cfg_st[12],
            'tap_red_a_sq': cfg_st[13],
        }
        imm = int(d['imm'])
        fl = int(d['flags'])
        agu_dst = int(d['rd'])
        src0 = int(d['rs0'])
        src1 = int(d['rs1'])
        src2 = int(d['rs2'])
        vec_count = imm & 0xFFFF
        rb_base = (imm >> 16) & 0x1FF
        run_rms = bool((imm >> 31) & 1)
        no_reset_agu = bool(fl & 1)
        use_imm_cnt = bool((fl >> 1) & 1)
        run_rb_pingpong = bool((fl >> 2) & 1)
        bg_pf_guard_last = bool((fl >> 3) & 1)
        packed_cs = (cfg['stage_a'] == 12)
        s0_is_vld = cfg['s0_src'] in (VCHAIN_S0_VLD0, VCHAIN_S0_VLD0_BF16, VCHAIN_S0_VLD0_I8)
        s1_is_vld = cfg['s1_src'] in (VCHAIN_S1_VLD1, VCHAIN_S1_VLD1_BF16, VCHAIN_S1_VLD1_U8M)
        s2_is_vld = cfg['s2_src'] in (VCHAIN_S2_VLD2, VCHAIN_S2_VLD2_BF16)
        dst_is_vst = (cfg['sink_vst'] != VCHAIN_VST_NONE)
        active_vld_vst_agus: list[int] = []
        if s0_is_vld:
            active_vld_vst_agus.append(src0)
        if s1_is_vld:
            active_vld_vst_agus.append(src1)
        if s2_is_vld:
            active_vld_vst_agus.append(src2)
        if dst_is_vst:
            active_vld_vst_agus.append(agu_dst)

        def _agu_is_dirty(a_idx: int) -> bool:
            return a_idx < 0 or a_idx >= 8 or bool(dirty_m & (1 << a_idx))

        def _agu_is_custom_stride(a_idx: int) -> bool:
            return a_idx < 0 or a_idx >= 8 or bool(custom_m & (1 << a_idx))

        def _override_read_stride(a_idx: int) -> int:
            if a_idx == 0:
                return in_st
            if a_idx == 1:
                return out_st if in1_use_out else in_st
            return out_st if in2_use_out else in_st

        # design P1-03: Under `override_agu=True`, EVERY reachable `VCHAIN_RUN` (clean OR dirty, row-loop OR flat!)
        # MUST unconditionally bind active VLD AGUs to declared reads (`0..2 < len(reads)`) and active VST to `agu_dst==3`
        # with `len(writes)==1` — dirty back-edge convergence can NEVER suppress operand/destination validation!
        if override_agu:
            for lbl, is_v, a_idx in (('s0', s0_is_vld, src0), ('s1', s1_is_vld, src1), ('s2', s2_is_vld, src2)):
                if is_v and (a_idx not in (0, 1, 2) or a_idx >= len(op21_cmd.reads)):
                    return False, f'VCHAIN_RUN {lbl} AGU {a_idx} has no declared read span (reads={len(op21_cmd.reads)}) (design P1-03)'
            if dst_is_vst and (agu_dst != 3 or len(op21_cmd.writes) != 1):
                return False, f'VCHAIN_RUN dst requires agu_dst==3 and len(writes)==1, got agu_dst={agu_dst} writes={len(op21_cmd.writes)} (design P1-03)'

        if r0_aliased:
            if cfg['bg_pf_mode'] != 0:
                return False, 'P1-07 in-place OP21 forbids bg_pf_mode != 0'
            if s0_is_vld and src0 == 0:
                r0_vld_runs_first.add(pc)
                if len(r0_vld_runs_first) > 1 or not dst_is_vst:
                    return False, 'P1-07 in-place OP21 must consume r0 in a single forward VST pass'

        # design P1-03 / r6c P0-03: tap_red_a_sq RUN predicates (override_dims, cols>0, !run_rms, clean row AGU!)
        if cfg['tap_red_a_sq']:
            if not override_dims or cols <= 0 or run_rms or use_imm_cnt or no_reset_agu:
                return False, 'tap_red_a_sq forbids !override_dims/cols<=0/run_rms/use_imm_cnt/no_reset_agu (r6c P0-03)'
            if any(a >= 4 or _agu_is_dirty(a) or _agu_is_custom_stride(a) for a in active_vld_vst_agus):
                return False, 'tap_red_a_sq requires clean row-aligned AGU state (design P1-03)'

        # RTL `rb_lin_oob` (device_vpu_vstream_engine.sv:1164-1167)
        start_bg_pf = (
            cfg['bg_pf_mode'] != 0
            and cfg['s0_src'] == VCHAIN_S0_RB
            and cfg['tap_red'] == 0
            and cfg['tap_rb'] == 0
        )
        start_cnt = vec_count if use_imm_cnt else ((cols + 7) // 8)
        rb_wrap = (use_imm_cnt and not packed_cs and cfg['s1_src'] == VCHAIN_S1_RB)
        rb_lin_use = (
            cfg['s0_src'] == VCHAIN_S0_RB
            or (cfg['s1_src'] == VCHAIN_S1_RB and not rb_wrap)
            or cfg['tap_rb'] != 0
            or start_bg_pf
        )
        rb_half_mode = run_rb_pingpong or start_bg_pf
        rb_lin_end = ((rb_base & 0xFF) if rb_half_mode else 0) + start_cnt
        if rb_lin_use and rb_lin_end > (256 if rb_half_mode else 512):
            return False, f'RowBuf linear/half overflow rb_lin_end={rb_lin_end} (r6c P1-06)'

        # RTL `rms_layout_ok` (device_vpu_vstream_engine.sv:1132-1139)
        if run_rms:
            st_pf_bf16 = bf16_in if cfg['use_cfg_in'] else bool(cfg['bg_pf_bf16'])
            if not (
                override_agu and override_dims and use_inst_dt
                and (not use_imm_cnt) and (not bg_pf_guard_last) and (not run_rb_pingpong)
                and rb_base == 0 and 1 <= start_cnt <= 256 and rows > 0
                and start_bg_pf and cfg['bg_pf_mode'] == 2 and st_pf_bf16
                and cfg['stage_a'] == 9 and cfg['stage_b'] == 3 and cfg['stage_c'] == 0
                and cfg['s1_src'] == 2 and cfg['sink_vst'] == 2
                and in_st == 16 * start_cnt and out_st == 16 * start_cnt and in1_bcast
            ):
                return False, 'run_rms violates rms_layout_ok hardware contract'

        if use_imm_cnt and not packed_cs:
            if not (override_dims and override_agu):
                return False, 'H1-Lite flat run requires override_dims=1 and override_agu=1'
            if rows <= 0 or cols <= 0 or (cols % 8) != 0 or not (1 <= vec_count <= 65535):
                return False, f'H1-Lite invalid flat geometry rows={rows} cols={cols} vec_count={vec_count}'
            # design P1-03: flat transfer count must NEVER exceed declared `rows * (cols // 8)` geometry!
            if vec_count > rows * (cols // 8):
                return False, f'H1-Lite vec_count={vec_count} exceeds rows*(cols//8)={rows * (cols // 8)} (design P1-03)'
            if no_reset_agu or run_rms or run_rb_pingpong or cfg['bg_pf_mode'] != 0 or cfg['tap_rb'] != 0:
                return False, 'H1-Lite flat run forbids no_reset_agu/run_rms/run_rb_pingpong/bg_pf_mode/tap_rb'
            if any(a >= 4 or _agu_is_dirty(a) or _agu_is_custom_stride(a) for a in active_vld_vst_agus):
                return False, 'H1-Lite flat run requires clean initial AGU state & dense inner strides (design P1-03)'
            s0_i8 = (cfg['s0_src'] == VCHAIN_S0_VLD0_I8) or i8_in
            dst_i8 = (cfg['sink_vst'] == VCHAIN_VST_I8_PACKED) or i8_out
            if (s0_i8 or dst_i8) and (cols % 16) != 0:
                return False, f'H1-Lite INT8 flat run requires cols%16==0, got {cols}'
            s1_wrap = s1_is_vld and ((src1 == 1 and in1_bcast) or (src1 == 2 and in2_bcast))
            s2_wrap = s2_is_vld and ((src2 == 2 and in2_bcast) or (src2 == 1 and in1_bcast))
            if rb_wrap and (cols > 4096 or rb_base + (cols // 8) > 512):
                return False, f'H1-Lite rb_wrap RowBuf overflow rb_base={rb_base} cols={cols} (r6c P0-02)'
            if s0_is_vld:
                if src0 not in (0, 1, 2) or src0 >= len(op21_cmd.reads):
                    return False, f'H1-Lite s0 AGU {src0} missing declared read span (reads={len(op21_cmd.reads)}) (design P1-03)'
                if (src0 == 1 and (in1_bcast or in1_u8m)) or (src0 == 2 and in2_bcast):
                    return False, f'H1-Lite forbids broadcast/u8_mask on s0 AGU {src0}'
                s0_el = (
                    1 if cfg['s0_src'] == VCHAIN_S0_VLD0_I8 else (
                        2 if (cfg['s0_src'] == VCHAIN_S0_VLD0_BF16 or (cfg['use_cfg_in'] and bf16_in)) else 4
                    )
                )
                s0_st = _override_read_stride(src0)
                if s0_st != align(s0_el * cols, 16):
                    return False, f'H1-Lite non-contiguous s0 stride {s0_st} != {align(s0_el * cols, 16)}'
                if op21_cmd.reads[src0].start + vec_count * 8 * s0_el > op21_cmd.reads[src0].end:
                    return False, f'H1-Lite s0 flat transfer {vec_count * 8 * s0_el}B exceeds declared span'
            if s1_is_vld:
                if src1 not in (0, 1, 2) or src1 >= len(op21_cmd.reads):
                    return False, f'H1-Lite s1 AGU {src1} missing declared read span (reads={len(op21_cmd.reads)}) (design P1-03)'
                s1_el = 1 if cfg['s1_src'] == VCHAIN_S1_VLD1_U8M else (
                    2 if (cfg['s1_src'] == VCHAIN_S1_VLD1_BF16 or (cfg['use_cfg_in'] and bf16_in)) else 4
                )
                if not s1_wrap:
                    if cfg['s1_src'] == VCHAIN_S1_VLD1_U8M or (src1 == 1 and in1_u8m):
                        return False, 'H1-Lite forbids non-wrapping u8_mask s1'
                    s1_st = _override_read_stride(src1)
                    if s1_st != align(s1_el * cols, 16):
                        return False, f'H1-Lite non-contiguous s1 stride {s1_st} != {align(s1_el * cols, 16)}'
                    if op21_cmd.reads[src1].start + vec_count * 8 * s1_el > op21_cmd.reads[src1].end:
                        return False, f'H1-Lite s1 flat transfer {vec_count * 8 * s1_el}B exceeds declared span'
                elif op21_cmd.reads[src1].start + cols * s1_el > op21_cmd.reads[src1].end:
                    return False, f'H1-Lite s1 wrap row {cols * s1_el}B exceeds declared span'
            if s2_is_vld:
                if src2 not in (0, 1, 2) or src2 >= len(op21_cmd.reads):
                    return False, f'H1-Lite s2 AGU {src2} missing declared read span (reads={len(op21_cmd.reads)}) (design P1-03)'
                s2_el = 2 if (cfg['s2_src'] == VCHAIN_S2_VLD2_BF16 or (cfg['use_cfg_in'] and bf16_in)) else 4
                if not s2_wrap:
                    if src2 == 1 and in1_u8m:
                        return False, 'H1-Lite forbids non-wrapping u8_mask s2'
                    s2_st = _override_read_stride(src2)
                    if s2_st != align(s2_el * cols, 16):
                        return False, f'H1-Lite non-contiguous s2 stride {s2_st} != {align(s2_el * cols, 16)}'
                    if op21_cmd.reads[src2].start + vec_count * 8 * s2_el > op21_cmd.reads[src2].end:
                        return False, f'H1-Lite s2 flat transfer {vec_count * 8 * s2_el}B exceeds declared span'
                elif op21_cmd.reads[src2].start + cols * s2_el > op21_cmd.reads[src2].end:
                    return False, f'H1-Lite s2 wrap row {cols * s2_el}B exceeds declared span'
            if dst_is_vst:
                if agu_dst != 3 or len(op21_cmd.writes) != 1:
                    return False, f'H1-Lite dst requires agu_dst==3 and len(writes)==1, got agu_dst={agu_dst} writes={len(op21_cmd.writes)} (design P1-03)'
                dst_el = (
                    1 if dst_i8 else (
                        2 if (cfg['sink_vst'] == VCHAIN_VST_BF16 or (cfg['use_cfg_out'] and bf16_out)) else 4
                    )
                )
                if out_st != align(dst_el * cols, 16):
                    return False, f'H1-Lite non-contiguous dst stride {out_st} != {align(dst_el * cols, 16)}'
                if op21_cmd.writes[0].start + vec_count * 8 * dst_el > op21_cmd.writes[0].end:
                    return False, f'H1-Lite dst flat transfer {vec_count * 8 * dst_el}B exceeds declared span'
    return True, 'ok'


def _paired_layernorm(bf16_in, bf16_out, vectors):
    """Interleave two independent short rows in one register file.

    V0..7 hold centered inputs, V8..15 their squares. Start the next
    reduction while the previous scalar operation is in flight. Preserve
    both estimates near the final reciprocal square root bin.
    """
    a = VPUHardwareAssembler()
    a.smovi(10, 1. - 2. ** -18)
    a.smul(12, 0, 10)
    a.smul(10, 1, 10)
    a.loop_begin(0, 1)
    first, second = range(vectors), range(vectors, 2 * vectors)

    def reduce_into(indices, offset, dest):
        for i in indices:
            a.vred_sum(i + offset)
        a.vred_get_sum(dest)

    for i in first:
        a.vld(i, 0, bf16=bf16_in)
    a.vred_clr(True, False)
    reduce_into(first, 0, 4)
    for i in second:
        a.vld(i, 0, bf16=bf16_in)
    a.vred_clr(True, False)
    a.smul(6, 4, 1)
    reduce_into(second, 0, 5)
    a.vred_clr(True, False)
    a.smul(7, 5, 1)
    for i in first:
        a.vadd(i, i, 6, vb_s=True, neg_b=True)
    for i in first:
        a.vmul(i + 8, i, i)
    for i in second:
        a.vadd(i, i, 7, vb_s=True, neg_b=True)
    reduce_into(first, 8, 4)
    a.vred_clr(True, False)
    for i in second:
        a.vmul(i + 8, i, i)
    a.smul(6, 4, 1)
    a.smul(8, 4, 10)
    reduce_into(second, 8, 5)
    a.sadd(6, 6, 0)
    a.sadd(8, 8, 12)
    a.smul(7, 5, 1)
    a.smul(9, 5, 10)
    a.ssfu(6, 6, VPU_HW_SFU_RSQRT)
    a.ssfu(8, 8, VPU_HW_SFU_RSQRT)
    a.sadd(7, 7, 0)
    a.sadd(9, 9, 12)
    a.ssfu(7, 7, VPU_HW_SFU_RSQRT)
    a.ssfu(9, 9, VPU_HW_SFU_RSQRT)
    for j, indices in enumerate((first, second)):
        a.smax(6 + j, 6 + j, 8 + j, is_min=True)
        for i in indices:
            a.vmul(i, i, 6 + j, vb_s=True)
    for i in range(2 * vectors):
        a.vst(3, i, bf16=bf16_out)
    a.loop_end(0)
    a.halt()
    code, validation = schedule_vpu_2wide_dual_issue(a.code, any2_pipes=False)
    validation['vstream'] = True
    return code, validation, 0


def _emit_v9_op21_from_spec(
    spec: dict[str, Any],
    *,
    cache: VPUIMEMCache,
    alloc_ddr_fn,
    page_loaded_cmds: dict[tuple[Any, ...], str],
    cmd_name_map: dict[str, str],
    v9_opt_level: int = 2,
    sanitize_int8_bf16: bool = False,
    use_vstream: bool = False,
    template: str | None = None,
) -> list[TileCommand]:
    """Emit a complete kernel and the corresponding cache-backed launch."""
    kernel_kind = spec['kernel_kind']
    rows, cols = spec['rows'], spec['cols']
    bf16_in = spec['bf16_in']
    bf16_in1 = spec['bf16_in1']
    bf16_in2 = spec['bf16_in2']
    bf16_out = spec['bf16_out']
    submode = spec['submode']
    has_mask = spec['has_mask']
    scalar_lane = spec['scalar_lane']
    do_sanitize = bool(
        sanitize_int8_bf16
        and bf16_out
        and (not (bf16_in and bf16_in1 and bf16_in2))
    )

    # Only the identity affine variant has no gamma/beta loads. A pair
    # must fit both register halves and have no padding between rows.
    paired = (kernel_kind == 'LAYERNORM' and submode == 3 and use_vstream
              and not template and not do_sanitize and cache.depth >= 128
              and rows >= 2 and rows % 2 == 0 and 0 < cols <= 32 and cols % 8 == 0
              and spec['in_stride'] == cols * (2 if bf16_in else 4)
              and spec['out_stride'] == cols * (2 if bf16_out else 4))
    if paired:
        rows //= 2
        cols *= 2
        # This program reads only the source. Advertising two affine
        # operands would imply twice their actual SRAM row lengths.
        spec = dict(spec, reads=spec['reads'][:1], in1_bcast=False, in2_bcast=False,
                    in_stride=2 * spec['in_stride'], out_stride=2 * spec['out_stride'])

    if v9_opt_level >= 1 and kernel_kind != 'ARGMAX':
        vecs = (cols + 7) // 8
        if vecs >= 4 and kernel_kind not in ('ROPE', 'GROUPNORM'):
            unroll_sh = 2
        elif vecs >= 2:
            unroll_sh = 1
        else:
            unroll_sh = 0
    else:
        unroll_sh = 0

    # Generic 2D contiguous flattening (`use_imm_cnt=True`, zero per-row VS_DRAIN!)
    # With `packed-r6` `H1-Lite` (`s1_wrap`/`s2_wrap`/`rb_wrap`, `#651`), ALSO flattens broadcast
    # `ELTWISE`, `FUSED_ELTWISE_ACT`, `FUSED_ACT_ELTWISE`, `FUSED_ELTWISE2`, and `FUSED_AFFINE`!
    # (Excludes `ROPE`: `ROPE_FUSED` reads `cols/2` cos/sin, not `cols`, and uses `r4_jointslim` `rope12`.)
    use_r6 = _default_r6_vpu()
    flat_vecs: int | None = None
    _flat_kinds = (
        ('ACT', 'ELTWISE', 'SWIGLU', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE', 'FUSED_ELTWISE2', 'FUSED_AFFINE')
        if use_r6 else
        ('ACT', 'ELTWISE', 'SWIGLU', 'FUSED_ELTWISE_ACT', 'FUSED_ACT_ELTWISE', 'FUSED_ELTWISE2')
    )
    _flat_min_rows = 2 if (use_r6 and cache.depth >= 128) else 4
    _flat_bcast_ok = True if use_r6 else ((not spec['in1_bcast']) and (not spec['in2_bcast']))
    _flat_scalar_ok = (scalar_lane is None) or (use_r6 and kernel_kind == 'ELTWISE')
    if (
        use_vstream
        and template is None
        and (not do_sanitize)
        and kernel_kind in _flat_kinds
        and rows >= _flat_min_rows
        and cols >= 8
        and (cols % 8 == 0)
        and _flat_scalar_ok
        and (not spec['in1_u8_mask'])
        and _flat_bcast_ok
    ):
        tot_v = rows * (cols // 8)
        in0_rb = align((2 if bf16_in else 4) * cols, 16)
        out_rb = align((2 if bf16_out else 4) * cols, 16)
        dense_ok = (tot_v <= 65535) and (spec['in_stride'] == in0_rb) and (spec['out_stride'] == out_rb)
        if dense_ok and len(spec['reads']) >= 2 and scalar_lane is None and (not spec['in1_bcast']):
            in1_rb = align((2 if bf16_in1 else 4) * cols, 16)
            in1_st = spec['out_stride'] if spec['in1_use_out_stride'] else spec['in_stride']
            dense_ok = (in1_st == in1_rb)
        if dense_ok and len(spec['reads']) >= 3 and (not spec['in2_bcast']):
            in2_rb = align((2 if bf16_in2 else 4) * cols, 16)
            in2_st = spec['out_stride'] if spec['in2_use_out_stride'] else spec['in_stride']
            dense_ok = (in2_st == in2_rb)
        # Protect IMEM=64 against eviction thrashing (each flat kernel is only 3-5 words)
        if dense_ok and (cache.depth >= 128 or (cache.next_free_pc + 16 < cache.depth and rows >= 8)):
            flat_vecs = tot_v

    is_true_u8_mask = bool(spec['has_mask']) and kernel_kind in ('SOFTMAX', 'FUSED_PRE_SOFTMAX')
    dtype_meta_bits = (
        OP21_AUX_DTYPE_META_VALID
        | (OP21_AUX_IN1_BF16 if (bf16_in1 and not is_true_u8_mask) else 0)
        | (OP21_AUX_IN2_BF16 if bf16_in2 else 0)
        | (OP21_AUX_IN1_TRUE_U8_MASK if is_true_u8_mask else 0)
        | (OP21_AUX_IN1_SCALAR_LANE if scalar_lane is not None else 0)
    )

    def _assemble_for_flat(f_vecs: int | None) -> tuple[tuple[int, ...], dict[str, Any], int]:
        if template:
            uw = r4.words_for(template, spec)
            vi = {
                'vstream': True, 'jointslim': template, 'peak_vrf_regs': 0,
                'peak_srf_regs': {'rms_chain': 7, 'sm11': 2, 'rope12': 0}[template],
                'uses_rowbuf': template != 'rope12',
            }
            return uw, vi, 0
        if paired:
            return _paired_layernorm(bf16_in, bf16_out, cols // 16)
        sh = unroll_sh
        while True:
            uw, vi = build_v9_vpu_kernel_imem(
                kernel_kind,
                bf16_in=bf16_in,
                bf16_in1=bf16_in1,
                bf16_in2=bf16_in2,
                bf16_out=bf16_out,
                submode=submode,
                has_mask=has_mask,
                scalar_lane=scalar_lane,
                unroll_sh=sh,
                sanitize_bf16_out=do_sanitize,
                schedule_2wide=(v9_opt_level >= 2),
                use_vstream=use_vstream,
                cols=cols,
                rows=rows,
                in1_bcast=bool(spec['in1_bcast']),
                in2_bcast=bool(spec['in2_bcast']),
                flat_vecs=f_vecs,
                max_imem_words=cache.depth,
                r6_vpu=use_r6,
                ln_real_gb_range_proved=bool(spec.get('ln_real_gb_range_proved', False)),
                causal_mask=spec.get('causal_mask', False),
                softmax_unit_scale=spec['scalar0'] == _f32_to_u32(1.),
            )
            if len(uw) <= cache.depth or sh == 0:
                return uw, vi, sh
            sh -= 1

    # Assemble & pre-validate against launch-boundary 0x1001 + IMEM64 + actual-backend in-place rules!
    # If a flat H1-Lite candidate fails launch-boundary checks, cleanly fall back to row-loop.
    unreloc_words, val_info, sel_sh = _assemble_for_flat(flat_vecs)
    if flat_vecs is not None and not template:
        probe_op21 = make_op21_command(
            spec['name'],
            x_group=spec['x_group'],
            start_pc=0,
            imem_words=len(unreloc_words),
            kernel_hash32=1,
            rows=rows,
            cols=cols,
            reads=spec['reads'],
            writes=spec['writes'],
            in_row_stride_bytes=spec['in_stride'],
            out_row_stride_bytes=spec['out_stride'],
            scalar0_f32_bits=spec['scalar0'],
            scalar1_f32_bits=spec['scalar1'],
            bf16_in=bf16_in,
            bf16_out=bf16_out,
            kernel_kind=kernel_kind,
            in1_broadcast_row=spec['in1_bcast'],
            in2_broadcast_row=spec['in2_bcast'],
            use_inst_dtype=spec['use_inst_dtype'],
            in1_use_out_stride=spec['in1_use_out_stride'],
            in2_use_out_stride=spec['in2_use_out_stride'],
            in1_u8_mask=spec['in1_u8_mask'],
            aux_meta=(spec['aux_meta'] & 0x00FFFFFF) | (1 << 26) | dtype_meta_bits,
        )
        ok_flat, _ = _validate_final_vpu_launch_contract(probe_op21, unreloc_words, imem_depth=cache.depth)
        if not ok_flat:
            flat_vecs = None
            unreloc_words, val_info, sel_sh = _assemble_for_flat(None)

    did_vstream = bool(val_info.get('vstream', False))
    # design P1-05: If VSTREAM assembly fell back to 2-Wide on an in-place spec, revalidate alias safety!
    if (not did_vstream) and any(
        w.space == r.space and w.start < r.end and r.start < w.end
        for w in spec['writes'] for r in spec['reads']
    ):
        if not _vpu_spec_passes_rtl_vpu_ok(spec, allow_inplace_vstream=False):
            raise RuntimeError(
                f'P1-05 fail-closed: in-place spec {spec["name"]} ({kernel_kind}) fell back to non-VSTREAM backend'
            )
    if len(unreloc_words) > cache.depth:
        raise RuntimeError(
            f'P1-05 fail-closed: {spec["name"]} ({kernel_kind}) IMEM size {len(unreloc_words)} > depth {cache.depth}'
        )
    eff_unroll_sh = 0 if did_vstream else sel_sh
    est_cyc = _estimate_v9_op21_cycles(
        kernel_kind, rows, cols, unroll_sh=eff_unroll_sh, use_vstream=did_vstream,
    )
    if template:
        # Immediate-count programs are distinct even at identical dtype and flags.
        cache_key = ('jointslim', template, unreloc_words)
        est_cyc = r4.r4_cost(template, rows, cols, len(unreloc_words))
    elif did_vstream:
        cache_key = ('vstream', kernel_kind, unreloc_words)
    else:
        cache_key = (
            (kernel_kind, bf16_in, bf16_in1, bf16_in2, bf16_out, submode, has_mask, scalar_lane, sel_sh, True)
            if do_sanitize else
            (kernel_kind, bf16_in, bf16_in1, bf16_in2, bf16_out, submode, has_mask, scalar_lane, sel_sh)
        )
    entry, hit = cache.lookup_or_allocate(
        cache_key=cache_key,
        kernel_kind=kernel_kind,
        unrelocated_words=unreloc_words,
        validation=val_info,
        alloc_ddr_fn=alloc_ddr_fn,
    )

    emitted: list[TileCommand] = []
    after_list = [cmd_name_map.get(a, a) for a in spec['after']]
    if not hit:
        op20_cmd = make_op20_command(
            entry.load_cmd_name,
            ddr_src_byte=entry.ddr_src_byte,
            imem_dst_word=entry.start_pc,
            num_words=entry.imem_words,
            kernel_hash32=entry.kernel_hash32,
            hp4_burst=True,
            invalidate_tag=entry.eviction_reset,
        )
        emitted.append(op20_cmd)
        page_loaded_cmds[cache_key] = op20_cmd.name
        after_list.append(op20_cmd.name)
    elif cache_key in page_loaded_cmds:
        lname = page_loaded_cmds[cache_key]
        if lname not in after_list:
            after_list.append(lname)

    aux_with_unroll = (
        (spec['aux_meta'] & 0x00FFFFFF)
        | ((eff_unroll_sh & 0x3) << 24)
        | ((1 if did_vstream else 0) << 26)
        | dtype_meta_bits
    )
    op21_cmd = make_op21_command(
        spec['name'],
        x_group=spec['x_group'],
        start_pc=entry.start_pc,
        imem_words=entry.imem_words,
        kernel_hash32=entry.kernel_hash32,
        rows=rows,
        cols=cols,
        reads=spec['reads'],
        writes=spec['writes'],
        in_row_stride_bytes=spec['in_stride'],
        out_row_stride_bytes=spec['out_stride'],
        scalar0_f32_bits=spec['scalar0'],
        scalar1_f32_bits=spec['scalar1'],
        bf16_in=bf16_in,
        bf16_out=bf16_out,
        kernel_kind=kernel_kind,
        in1_broadcast_row=spec['in1_bcast'],
        in2_broadcast_row=spec['in2_bcast'],
        use_inst_dtype=spec['use_inst_dtype'],
        in1_use_out_stride=spec['in1_use_out_stride'],
        in2_use_out_stride=spec['in2_use_out_stride'],
        in1_u8_mask=spec['in1_u8_mask'],
        aux_meta=aux_with_unroll,
        est_vpu_cycles=est_cyc,
        after=tuple(after_list),
    )
    ok_final, msg_final = _validate_final_vpu_launch_contract(op21_cmd, unreloc_words, imem_depth=cache.depth)
    if not ok_final:
        raise RuntimeError(f'P1-03/05 final VPU launch contract violated on {spec["name"]}: {msg_final}')
    emitted.append(op21_cmd)
    return emitted


def _stream_softmax(spec):
    # The frozen SM11 controller overlaps three rows, but only accepts
    # unmasked FP32 scores with unit scale and disjoint input and output.
    return (spec['kernel_kind'] == 'SOFTMAX' and spec['rows'] >= 8
            and r4.assess(spec, hw_profile=r4.PROFILE) == 'sm11')


def _try_lower_comp_to_op21(
    cmd: TileCommand,
    *,
    cache: VPUIMEMCache,
    alloc_ddr_fn,
    page_loaded_cmds: dict[tuple[Any, ...], str],
    cmd_name_map: dict[str, str],
    v9_opt_level: int = 2,
    hybrid_cost_select: bool = False,
    sanitize_int8_bf16: bool = False,
    use_vstream: bool = False,
    session: r4.Session | None = None,
    stream_softmax: bool = False,
) -> tuple[list[TileCommand], bool]:
    """Lower EVERY math `Engine.COMP` command (`OP3/6/12/13/14/15/16/19`) to `[OP20?, OP21]`
    for `hardware/v9p1..v10` (`V9_STRIP_LEGACY=1`), leaving ONLY pure `X->W` layout `OP18 packer`."""
    if isinstance(cmd, r4.AdjacentLaunch):
        if not use_vstream or (cmd.packed and session is None):
            raise ValueError('Adjacent coefficient layout requires matching VPU capability')
        spec = r4.rope_spec(cmd)
    else:
        spec = _parse_comp_to_vpu_spec(cmd)
    if spec is None:
        return [cmd], False
    template = session.choose(cmd, spec) if session else None
    if stream_softmax and _stream_softmax(spec):
        spec.update(use_inst_dtype=True, bf16_in1=False, bf16_in2=False)
        template = 'sm11'
    emitted = _emit_v9_op21_from_spec(
        spec,
        cache=cache,
        alloc_ddr_fn=alloc_ddr_fn,
        page_loaded_cmds=page_loaded_cmds,
        cmd_name_map=cmd_name_map,
        v9_opt_level=v9_opt_level,
        sanitize_int8_bf16=sanitize_int8_bf16,
        use_vstream=use_vstream,
        template=template,
    )
    if stream_softmax and template:
        r4.verify_wire(r4.SM11, emitted[-1].payload)
    elif template:
        session.bind(cmd, template, spec, emitted[-1])
    return emitted, True


_FULL_ROW_WRITE_VPU_KINDS = frozenset({
    'RMSNORM', 'LAYERNORM', 'SWIGLU', 'ROPE', 'SOFTMAX', 'ACT', 'ELTWISE',
    'FUSED_AFFINE', 'GROUPNORM', 'FUSED_ELTWISE2', 'FUSED_ELTWISE_ACT',
    'FUSED_ACT_ELTWISE', 'FUSED_ACT2', 'FUSED_PRE_SOFTMAX',
    'FUSED_PRE_RMSNORM', 'FUSED_RMSNORM_POST',
})


def _spec_exact_must_write_intervals(spec: dict[str, Any], w: Span) -> list[tuple[int, int]]:
    """Return ONLY exact byte intervals unconditionally overwritten by a VPU spec (design P0-02 + P2-05).

    Uses a strict positive whitelist of proven full-row-write VPU kernel kinds, validates required
    metadata field types without coercion/truncation, never subtracts padding gaps between strided
    rows, and never rounds partial tail widths up to 16B.
    Returns `[]` (fail-closed) for `ARGMAX`, unknown/missing kernel kinds, or malformed/unsupported geometry.
    """
    if not isinstance(spec, dict):
        return []
    kk = spec.get('kernel_kind')
    if not isinstance(kk, str) or kk not in _FULL_ROW_WRITE_VPU_KINDS:
        return []
    if not isinstance(w, Span) or w.space not in ('X0', 'X1'):
        return []
    if 'i8_out' in spec:
        if type(spec['i8_out']) is not bool or spec['i8_out']:
            return []
    if 'bf16_out' not in spec or type(spec['bf16_out']) is not bool:
        return []
    bf16_o = spec['bf16_out']
    if 'writes' in spec:
        sp_w = spec['writes']
        if not isinstance(sp_w, (tuple, list)) or len(sp_w) != 1 or sp_w[0] != w:
            return []
    rows = spec.get('rows')
    cols = spec.get('cols')
    out_st = spec.get('out_stride')
    if type(rows) is not int or type(cols) is not int or type(out_st) is not int:
        return []
    el_b = 2 if bf16_o else 4
    active_w = cols * el_b
    base = w.start
    if rows <= 0 or cols <= 0 or active_w <= 0 or out_st < active_w:
        return []
    if base + (rows - 1) * out_st + active_w > w.end:
        return []
    if rows == 1 or out_st == active_w:
        return [(base, base + rows * active_w)]
    return [(base + r * out_st, base + r * out_st + active_w) for r in range(rows)]


def _plan_page_vpu_fusions(
    pages: Sequence[tuple[TileCommand, ...]],
    *,
    stream_softmax: bool = False,
    keep_rms_chain: bool = False,
    use_vstream: bool = False,
) -> tuple[list[dict[int, dict[str, Any]]], list[set[int]], dict[str, int]]:
    """Whole-program exact deadness analysis + intra-page multi-op VRF fusion planner (Wave 8A Breakthrough 2)."""
    def _ov(a: Span, b: Span) -> bool:
        return a.space == b.space and a.start < b.end and b.start < a.end

    def _sub_iv(rem: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
        if hi <= lo or not rem:
            return rem
        nxt: list[tuple[int, int]] = []
        for a, b in rem:
            if hi <= a or lo >= b:
                nxt.append((a, b))
            else:
                if a < lo:
                    nxt.append((a, lo))
                if hi < b:
                    nxt.append((hi, b))
        return nxt

    fused_at_j: list[dict[int, dict[str, Any]]] = [{} for _ in pages]
    removed_i: list[set[int]] = [set() for _ in pages]
    fusion_counts: dict[str, int] = {}

    def _span_dead_after_live(pg_idx: int, cmd_idx: int, target: Span) -> bool:
        # design P0-02: conservative read intervals + EXACT must-write kills (never raw strided bounding spans!).
        rem: list[tuple[int, int]] = [(target.start, target.end)]
        for p_i in range(pg_idx, len(pages)):
            pg = pages[p_i]
            start_k = (cmd_idx + 1) if p_i == pg_idx else 0
            for k in range(start_k, len(pg)):
                if k in removed_i[p_i]:
                    continue
                ck = pg[k]
                f_k = fused_at_j[p_i].get(k)
                ck_reads = f_k['reads'] if f_k is not None else ck.reads
                ck_writes = f_k['writes'] if f_k is not None else ck.writes
                for r in ck_reads:
                    if r.space == target.space and any(a < r.end and r.start < b for a, b in rem):
                        return False
                for w in ck_writes:
                    if w.space == target.space:
                        mw_ivs = (
                            _spec_exact_must_write_intervals(f_k, w)
                            if f_k is not None else
                            _exact_must_write_intervals(ck, w)
                        )
                        for ws, we in mw_ivs:
                            rem = _sub_iv(rem, ws, we)
                            if not rem:
                                return True
        return True

    for p_i, pg in enumerate(pages):
        specs = [_parse_comp_to_vpu_spec(c) for c in pg]
        used_j: set[int] = set()
        # Two-priority pass: fuse high-value SFU/Norm/Act chains (`-> SOFTMAX`, `-> RMSNORM`,
        # `-> ACT`, `ACT ->`, etc.) BEFORE `ELTWISE -> ELTWISE` so `FUSED_ELTWISE2` can never
        # steal a bias/mask `ELTWISE` away from `FUSED_PRE_SOFTMAX` / `FUSED_PRE_SOFTMAX_3OP`!
        for allow_eltwise2 in (False, True):
            for i in range(len(pg)):
                if i in removed_i[p_i] or i in used_j:
                    continue
                s1 = specs[i]
                if s1 is None:
                    continue
                cmd1 = pg[i]
                t_span = cmd1.writes[0]
                j_found: int | None = None
                conflict = False
                for k in range(i + 1, len(pg)):
                    if k in removed_i[p_i]:
                        continue
                    ck = pg[k]
                    f_k = fused_at_j[p_i].get(k)
                    ck_reads = f_k['reads'] if f_k is not None else ck.reads
                    ck_writes = f_k['writes'] if f_k is not None else ck.writes
                    ck_after = f_k['after'] if f_k is not None else ck.after
                    reads_t = any(_ov(r, t_span) for r in ck_reads)
                    writes_t = any(_ov(w, t_span) for w in ck_writes)
                    if reads_t:
                        j_found = k
                        break
                    if writes_t:
                        conflict = True
                        break
                    if cmd1.name in ck_after:
                        conflict = True
                        break
                    if any(_ov(w, r1) for w in ck_writes for r1 in cmd1.reads):
                        conflict = True
                        break
                if conflict or j_found is None or j_found in used_j or j_found in removed_i[p_i]:
                    continue
                s2 = specs[j_found]
                if s2 is None or (stream_softmax and _stream_softmax(s2)):
                    continue
                is_elt2 = (s1['kernel_kind'] == 'ELTWISE' and s2['kernel_kind'] == 'ELTWISE')
                if is_elt2 != allow_eltwise2:
                    continue
                if not _span_dead_after_live(p_i, j_found, t_span):
                    continue
                if any(
                    cmd1.name in (fused_at_j[p_i][m]['after'] if m in fused_at_j[p_i] else pg[m].after)
                    for m in range(j_found + 1, len(pg))
                    if m not in removed_i[p_i]
                ):
                    continue
                fused = _try_fuse_two_vpu_specs(
                    s1, s2, keep_rms_chain=keep_rms_chain, use_vstream=use_vstream,
                )
                if fused is None:
                    continue
                removed_i[p_i].add(i)
                fused_at_j[p_i][j_found] = fused
                used_j.add(j_found)
                fk = fused['kernel_kind']
                fusion_counts[fk] = fusion_counts.get(fk, 0) + 1

    return fused_at_j, removed_i, fusion_counts


def _classify_op2_int8_mode(cmd: TileCommand) -> tuple[str, int, int, int]:
    """Classify a raw `Engine.PE OP2` command for WP486 INT8 lowering (`int8_full` / `int8_split` / `other`)."""
    m_rows = cmd.payload[2] & 0xFFFF
    n_cols = (cmd.payload[2] >> 16) & 0xFFFF
    k_dim = cmd.payload[3]
    is_w4 = bool(cmd.payload[1] & 16)
    can_i8_base = (
        (not is_w4)
        and ((cmd.payload[1] & OP2_FLAG_BF16_OUT) == 0)
        and (cmd.payload[7] >= 4 * n_cols)
        and (k_dim >= 32)
        and (k_dim % 32 == 0)
    )
    if can_i8_base and (n_cols % 32 == 0):
        return 'int8_full', m_rows, n_cols, k_dim
    if (
        can_i8_base
        and (n_cols >= 48)
        and (n_cols % 32 == 16)
        and len(cmd.reads) == 2
        and len(cmd.writes) == 1
    ):
        return 'int8_split', m_rows, n_cols, k_dim
    return 'other', m_rows, n_cols, k_dim


def _plan_int8_weight_dma_packing(
    pages_seq: tuple[tuple[TileCommand, ...], ...],
    storage: Any,
    alloc_ddr_fn,
) -> tuple[dict[tuple[int, int], TileCommand], dict[tuple[int, int], int], dict[str, int]]:
    """Wave 10A Breakthrough 1 (Zero-CORE5): Native `1 B/elem` INT8 Weight DMA Packing.

    Frozen `CORE5` emits `2 B/elem` (`2*N*K`) flat `OP4 -> W0/W1` weight loads even when `OP2`
    runs in WP486 INT8 (`flags[10]=1`), where hardware `core_grouped_record_check.sv:53,117`
    only reads `N*K` bytes (`1 B/elem`). Whole-program reaching-definition analysis safely:
      - Pure INT8 (`N % 32 == 0`): halves `OP4` transfer size `2*N*K -> N*K` (0 extra DDR).
      - Odd-16 Split (`N = n_hi + 16`): packs `n_hi*K` (INT8 head) + `32*K` (BF16 tail) into
        `(n_hi + 32)*K` contiguous bytes and re-targets `up_lo` `b_tail_addr = sram + n_hi*K`
        (guaranteed 1024B-aligned since `n_hi%32==0` and `K%32==0`), preserving bit-exact inputs.
    """
    def _sub_iv(ivs: list[tuple[int, int]], st: int, en: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for a, b in ivs:
            if en <= a or b <= st:
                out.append((a, b))
            else:
                if a < st:
                    out.append((a, st))
                if en < b:
                    out.append((en, b))
        return out

    def _cov_iv(ivs: list[tuple[int, int]], st: int, en: int) -> bool:
        cur = st
        for a, b in sorted(ivs):
            if b <= cur:
                continue
            if a > cur:
                return False
            if b >= en:
                return True
            cur = b
        return cur >= en

    ddr_writes = [w for pg in pages_seq for c in pg for w in c.writes if w.space == 'DDR']
    op2_modes: dict[tuple[int, int], tuple[str, int, int, int]] = {}
    for p_i, pg in enumerate(pages_seq):
        for c_i, c in enumerate(pg):
            if c.engine == Engine.PE and c.payload and c.payload[0] == OP_MORPH_PE_GEMM:
                op2_modes[(p_i, c_i)] = _classify_op2_int8_mode(c)

    packed_op4_map: dict[tuple[int, int], TileCommand] = {}
    packed_split_b_tail: dict[tuple[int, int], int] = {}
    packed_blob_cache: dict[tuple[int, int, int], int] = {}
    packed_full_ops = 0
    packed_split_ops = 0
    bytes_saved = 0
    orig_w_bytes_total = 0

    for p_i, pg in enumerate(pages_seq):
        for c_i, cmd in enumerate(pg):
            if not (
                cmd.engine == Engine.DMA
                and cmd.payload
                and cmd.payload[0] == 4
                and len(cmd.payload) == 5
                and (cmd.payload[1] & 4) == 0
                and (cmd.payload[1] & 128) == 0
                and len(cmd.reads) == 1
                and cmd.reads[0].space == 'DDR'
                and len(cmd.writes) == 1
                and cmd.writes[0].space in ('W0', 'W1')
            ):
                continue
            ddr, sram, orig_size = cmd.payload[2], cmd.payload[3], cmd.payload[4]
            d_sp = cmd.reads[0]
            w_sp = cmd.writes[0]
            if d_sp.start != ddr or d_sp.end != ddr + orig_size:
                continue
            if w_sp.start != sram or w_sp.end != sram + orig_size:
                continue
            orig_w_bytes_total += orig_size
            space = w_sp.space

            # Wave 12A C2 fix: trace EXACT per-row read/write intervals across the ENTIRE program!
            # NEVER kill live bytes with a contiguous envelope `[w.start, w.end)` on strided 2D/4D writes!
            live: list[tuple[int, int]] = [(sram, sram + orig_size)]
            consumers: list[tuple[int, int, str, int, int, int]] = []
            unsafe = False
            for p2 in range(p_i, len(pages_seq)):
                pg2 = pages_seq[p2]
                start_k = (c_i + 1) if p2 == p_i else 0
                for k2 in range(start_k, len(pg2)):
                    ck = pg2[k2]
                    for r_idx, r in enumerate(ck.reads):
                        if r.space != space:
                            continue
                        r_ivs = _exact_read_intervals(ck, r_idx, r)
                        if not any(a < re and rs < b for a, b in live for rs, re in r_ivs):
                            continue
                        if (
                            (p2, k2) in op2_modes
                            and r_idx == 1
                            and r.start >= sram
                            and r.end <= sram + orig_size
                            and all(_cov_iv(live, rs, re) for rs, re in r_ivs)
                        ):
                            mode, _, n_cols, k_dim = op2_modes[(p2, k2)]
                            consumers.append((p2, k2, mode, r.start, n_cols, k_dim))
                        else:
                            unsafe = True
                            break
                    if unsafe:
                        break
                    for w in ck.writes:
                        if w.space == space:
                            # Only subtract bytes PROVEN written by exact per-row intervals (never envelope!)
                            if ck.engine == Engine.DMA and ck.payload and ck.payload[0] == 4 and (ck.payload[1] & 4):
                                # Compressed DPB1 DMA: fail-closed (do not assume kill)
                                continue
                            for ws, we in _exact_must_write_intervals(ck, w):
                                live = _sub_iv(live, ws, we)
                    if not live:
                        break
                if unsafe or not live:
                    break

            if unsafe or not consumers:
                continue

            modes = {x[2] for x in consumers}
            if modes == {'int8_full'}:
                needed_end = max((b_st - sram) + n_c * k_d for (_, _, _, b_st, n_c, k_d) in consumers)
                if 0 < needed_end < orig_size and (needed_end % 16) == 0 and (sram + needed_end) <= CAPACITY[space]:
                    new_cmd = replace(
                        cmd,
                        payload=(4, cmd.payload[1], ddr, sram, needed_end),
                        reads=(Span('DDR', ddr, ddr + needed_end),),
                        writes=(Span(space, sram, sram + needed_end),),
                    )
                    packed_op4_map[(p_i, c_i)] = new_cmd
                    packed_full_ops += 1
                    bytes_saved += orig_size - needed_end
            elif modes == {'int8_split'}:
                shapes = {(b_st, n_c, k_d) for (_, _, _, b_st, n_c, k_d) in consumers}
                if len(shapes) != 1:
                    continue
                b_st, n_c, k_d = next(iter(shapes))
                if b_st != sram or orig_size != 2 * n_c * k_d:
                    continue
                if not hasattr(storage, 'image') or ddr + orig_size > len(storage.image):
                    continue
                if any(dw.start < ddr + orig_size and ddr < dw.end for dw in ddr_writes):
                    continue
                n_hi = n_c - 16
                packed_size = (n_hi + 32) * k_d
                b_tail_packed = sram + n_hi * k_d
                if not (0 < packed_size < orig_size and (packed_size % 16) == 0 and (b_tail_packed % 64) == 0):
                    continue
                if sram + packed_size > CAPACITY[space]:
                    continue
                if any((p2, k2) in packed_split_b_tail and packed_split_b_tail[(p2, k2)] != b_tail_packed for p2, k2, *_ in consumers):
                    continue
                bkey = (ddr, n_hi, k_d)
                if bkey not in packed_blob_cache:
                    o_raw = bytes(storage.image[ddr: ddr + orig_size])
                    head_b = o_raw[: n_hi * k_d]
                    # True pair-major trailing 16 columns (NEVER raw contiguous suffix!)
                    o_u16, _ = _unpack_bf16_weight_panel(o_raw, n_c, k_d)
                    tail_b = np.ascontiguousarray(
                        o_u16[n_hi:n_c, :].reshape(1, 16, k_d // 2, 2).transpose(2, 0, 3, 1),
                        dtype='<u2',
                    ).tobytes()
                    packed_blob_cache[bkey] = alloc_ddr_fn(head_b + tail_b)
                new_ddr = packed_blob_cache[bkey]
                new_cmd = replace(
                    cmd,
                    payload=(4, cmd.payload[1], new_ddr, sram, packed_size),
                    reads=(Span('DDR', new_ddr, new_ddr + packed_size),),
                    writes=(Span(space, sram, sram + packed_size),),
                )
                packed_op4_map[(p_i, c_i)] = new_cmd
                for p2, k2, *_ in consumers:
                    packed_split_b_tail[(p2, k2)] = b_tail_packed
                packed_split_ops += 1
                bytes_saved += orig_size - packed_size

    stats = {
        'int8_w_dma_packed_full_ops': packed_full_ops,
        'int8_w_dma_packed_split_ops': packed_split_ops,
        'int8_w_dma_bytes_saved': bytes_saved,
        'int8_w_dma_orig_bytes': orig_w_bytes_total,
        'int8_w_dma_reduction_pct': round(100.0 * bytes_saved / max(1, orig_w_bytes_total), 2),
    }
    return packed_op4_map, packed_split_b_tail, stats


# ===========================================================================
# Wave 12A C3: True End-to-End General W8A8 INT8 Lowering (ZERO Fake INT8!)
# ===========================================================================
def build_v10_w8a8_quant_a_imem(
    *,
    flat_vecs: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """`VSTREAM II=1` kernel: `BF16 A[M,K] * SRF[0](inv_scale_a) -> VF2I.i8 -> VST.i8[M,K]`.

    When `flat_vecs` is provided (`1 <= flat_vecs <= 65535`), emits a 3-word 2D-flattened
    contiguous stream (`use_imm_cnt=True`) eliminating per-row `VS_DRAIN` overhead!
    """
    a = VPUHardwareAssembler()
    if flat_vecs is not None and 1 <= flat_vecs <= 65535:
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL_SAUX,
            stage_c=VCHAIN_C_VF2I,
            s0_src=VCHAIN_S0_VLD0_BF16,
            sink_vst=VCHAIN_VST_I8_PACKED,
            cvt_subop=VPU_HW_VF2I_I8_PACKED,
        )
        a.vchain_run(agu_dst=3, src0=0, s_aux=0, vec_count=flat_vecs, use_imm_cnt=True)
        a.halt()
    else:
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL_SAUX,
            stage_c=VCHAIN_C_VF2I,
            s0_src=VCHAIN_S0_VLD0_BF16,
            sink_vst=VCHAIN_VST_I8_PACKED,
            cvt_subop=VPU_HW_VF2I_I8_PACKED,
        )
        a.vchain_run(agu_dst=3, src0=0, s_aux=0)
        a.loop_end(0)
        a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def build_v10_w8a8_dequant_c_imem(
    *,
    bf16_out: bool = False,
    fuse_add: bool = False,
    add_bf16: bool = False,
    fuse_mul: bool = False,
    mul_bf16: bool = False,
    act_subop: int | None = None,
    preload_sw_rb: bool = False,
    flat_vecs: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """`VSTREAM II=1` W8A8 dequantizer (optionally fused with `+ bias/acc`, `* gate`, `ACT`, and/or `BF16` out!).

    - Standalone / `+ ACT`: `VI2F(INT32 C) * AGU1_bcast(deq_scale) [-> ACT] -> VST` (5 words row-loop,
      or 3 words 1-launch flat zero-drain via `packed-r6` `H1-Lite` `s1_wrap` when `flat_vecs` is set!).
    - Fused `+ ADD (+ ACT)` / `* MUL` with `preload_sw_rb=True` (`cols <= 4096`): preloads broadcast
      `deq_scale` into `RowBuf` once, then streams at TRUE `II=1` (`8 elem/clk`) in 8 words row-loop
      or 5 words 1-launch flat zero-drain via `packed-r6` `H1-Lite` `rb_wrap` (+ optional `s2_wrap`)!
    """
    if fuse_add and fuse_mul:
        raise ValueError('build_v10_w8a8_dequant_c_imem: fuse_add and fuse_mul are mutually exclusive')
    if fuse_mul and act_subop is not None:
        raise ValueError('build_v10_w8a8_dequant_c_imem: fuse_mul uses Stage C so act_subop must be None')
    a = VPUHardwareAssembler()
    use_cfg_out = (not bf16_out) and (not add_bf16) and (not mul_bf16)
    sink = VCHAIN_VST_BF16 if bf16_out else VCHAIN_VST_FP32_CFG
    st_c = VCHAIN_C_ACT if act_subop is not None else 0
    sfu_op = int(act_subop) if act_subop is not None else 0
    use_flat = (flat_vecs is not None and 1 <= flat_vecs <= 65535)

    def _emit_dq_run(src0: int, src1: int, src2: int | None = None) -> None:
        if use_flat:
            if src2 is not None:
                a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=src2, vec_count=int(flat_vecs), use_imm_cnt=True)
            else:
                a.vchain_run(agu_dst=3, src0=src0, src1=src1, vec_count=int(flat_vecs), use_imm_cnt=True)
        else:
            a.loop_begin(0, 1)
            if src2 is not None:
                a.vchain_run(agu_dst=3, src0=src0, src1=src1, src2=src2)
            else:
                a.vchain_run(agu_dst=3, src0=src0, src1=src1)
            a.loop_end(0)

    if fuse_mul:
        if preload_sw_rb:
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=VCHAIN_S0_VLD0,
                tap_rb=VCHAIN_RB_S0,
            )
            a.vchain_run(agu_dst=3, src0=1)
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=VCHAIN_B_MUL_S1,
                stage_c=VCHAIN_C_MUL_S2,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_RB,
                s2_src=(VCHAIN_S2_VLD2_BF16 if mul_bf16 else VCHAIN_S2_VLD2),
                sink_vst=sink,
                cvt_subop=VPU_HW_VI2F_S32,
                use_cfg_out_dtype=use_cfg_out,
            )
            _emit_dq_run(0, 1, 2)
            a.halt()
        else:
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=VCHAIN_B_MUL_S1,
                stage_c=VCHAIN_C_MUL_S2,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_VLD1,
                s2_src=(VCHAIN_S2_VLD2_BF16 if mul_bf16 else VCHAIN_S2_VLD2),
                sink_vst=sink,
                cvt_subop=VPU_HW_VI2F_S32,
                use_cfg_out_dtype=use_cfg_out,
            )
            _emit_dq_run(0, 1, 2)
            a.halt()
    elif fuse_add:
        if preload_sw_rb:
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS,
                s0_src=VCHAIN_S0_VLD0,
                tap_rb=VCHAIN_RB_S0,
            )
            a.vchain_run(agu_dst=3, src0=1)
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=VCHAIN_B_FMA_S1_S2,
                stage_c=st_c,
                sfu_act_subop=sfu_op,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_RB,
                s2_src=(VCHAIN_S2_VLD2_BF16 if add_bf16 else VCHAIN_S2_VLD2),
                sink_vst=sink,
                cvt_subop=VPU_HW_VI2F_S32,
                use_cfg_out_dtype=use_cfg_out,
            )
            _emit_dq_run(0, 1, 2)
            a.halt()
        else:
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=VCHAIN_B_FMA_S1_S2,
                stage_c=st_c,
                sfu_act_subop=sfu_op,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_VLD1,
                s2_src=(VCHAIN_S2_VLD2_BF16 if add_bf16 else VCHAIN_S2_VLD2),
                sink_vst=sink,
                cvt_subop=VPU_HW_VI2F_S32,
                use_cfg_out_dtype=use_cfg_out,
            )
            _emit_dq_run(0, 1, 2)
            a.halt()
    else:
        a.vchain_cfg(
            stage_a=VCHAIN_A_VI2F,
            stage_b=VCHAIN_B_MUL_S1,
            stage_c=st_c,
            sfu_act_subop=sfu_op,
            s0_src=VCHAIN_S0_VLD0,
            s1_src=VCHAIN_S1_VLD1,
            sink_vst=sink,
            cvt_subop=VPU_HW_VI2F_S32,
            use_cfg_out_dtype=use_cfg_out,
        )
        _emit_dq_run(0, 1)
        a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def build_v10_w8a8_act_quant_imem(
    *,
    act_subop: int,
    inv_scale_a_bits: int,
    bf16_in: bool = True,
    flat_vecs: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Wave 14: Fused single-pass TRUE II=1 `ACT(x) * inv_scale_a -> VF2I.i8 -> VST.i8` kernel!"""
    a = VPUHardwareAssembler()
    s0_vld = VCHAIN_S0_VLD0_BF16 if bf16_in else VCHAIN_S0_VLD0
    a.smovi(7, _u32_to_f32(inv_scale_a_bits))
    a.vchain_cfg(
        stage_a=VCHAIN_A_ACT,
        stage_b=VCHAIN_B_MUL_S1,
        stage_c=VCHAIN_C_VF2I,
        sfu_act_subop=int(act_subop),
        s0_src=s0_vld,
        s1_src=VCHAIN_S1_SRF,
        sink_vst=VCHAIN_VST_I8_PACKED,
        cvt_subop=VPU_HW_VF2I_I8_PACKED,
        use_cfg_out_dtype=True,
    )
    if flat_vecs is not None and 1 <= flat_vecs <= 65535:
        a.vchain_run(agu_dst=3, src0=0, src1=7, vec_count=flat_vecs, use_imm_cnt=True)
    else:
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src1=7)
        a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def build_v10_w8a8_eltwise_quant_imem(
    *,
    is_mul: bool,
    inv_scale_a_bits: int,
    bf16_in: bool = True,
    in1_bf16: bool = True,
    flat_vecs: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Wave 14: Fused single-pass TRUE II=1 `(a +/* b) * inv_scale_a -> VF2I.i8 -> VST.i8` kernel!"""
    a = VPUHardwareAssembler()
    s0_vld = VCHAIN_S0_VLD0_BF16 if bf16_in else VCHAIN_S0_VLD0
    s1_vld = VCHAIN_S1_VLD1_BF16 if in1_bf16 else VCHAIN_S1_VLD1
    a.smovi(7, _u32_to_f32(inv_scale_a_bits))
    a.vchain_cfg(
        stage_a=(VCHAIN_A_MUL if is_mul else VCHAIN_A_ADD),
        stage_b=VCHAIN_B_MUL_S2,
        stage_c=VCHAIN_C_VF2I,
        s0_src=s0_vld,
        s1_src=s1_vld,
        s2_src=VCHAIN_S2_SRF,
        sink_vst=VCHAIN_VST_I8_PACKED,
        cvt_subop=VPU_HW_VF2I_I8_PACKED,
        use_cfg_out_dtype=True,
    )
    if flat_vecs is not None and 1 <= flat_vecs <= 65535:
        a.vchain_run(agu_dst=3, src0=0, src1=1, src2=7, vec_count=flat_vecs, use_imm_cnt=True)
    else:
        a.loop_begin(0, 1)
        a.vchain_run(agu_dst=3, src0=0, src1=1, src2=7)
        a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def build_v10_w8a8_rmsnorm_quant_imem(
    *,
    inv_scale_a_bits: int,
    bf16_in: bool = True,
    in1_bf16: bool = True,
    rows: int = 1,
    cols: int = 64,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Wave 13 ROI #2: Fused single-pass TRUE II=1 `RMSNORM -> VF2I(INT8)` VSTREAM kernel!

    Folds `inv_scale_a` directly into scalar `S6 = rsqrt(mean(x^2)+eps) * inv_scale_a` and runs
    `Stage C = VCHAIN_C_VF2I`, `sink_vst = VCHAIN_VST_I8_PACKED` (with `bg_pf_mode=2` overlap for
    `rows >= 2 and cols <= 2048`), eliminating the standalone `W8A8_QUANT_A` pass completely!
    """
    a = VPUHardwareAssembler()
    s0_vld = VCHAIN_S0_VLD0_BF16 if bf16_in else VCHAIN_S0_VLD0
    s1_vld = VCHAIN_S1_VLD1_BF16 if in1_bf16 else VCHAIN_S1_VLD1
    a.smovi(7, _u32_to_f32(inv_scale_a_bits))
    if rows >= 2 and cols <= 2048:
        a.vred_clr(True, False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SQR,
            s0_src=s0_vld,
            tap_rb=VCHAIN_RB_S0,
            tap_red=VCHAIN_RED_SUM,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_begin(0, 1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.smul(6, 6, 7)
        a.vred_clr(True, False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL_SAUX,
            stage_b=VCHAIN_B_MUL_S1,
            stage_c=VCHAIN_C_VF2I,
            s0_src=VCHAIN_S0_RB,
            s1_src=s1_vld,
            sink_vst=VCHAIN_VST_I8_PACKED,
            cvt_subop=VPU_HW_VF2I_I8_PACKED,
            use_cfg_out_dtype=True,
            bg_pf_mode=2,
            bg_pf_bf16=bf16_in,
        )
        a.vchain_run(
            agu_dst=3, src0=0, src1=1, s_aux=6,
            rb_pingpong=True, bg_pf_guard_last=True,
        )
        a.loop_end(0)
        a.halt()
    else:
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.vchain_cfg(
            stage_a=VCHAIN_A_SQR,
            s0_src=s0_vld,
            tap_rb=VCHAIN_RB_S0,
            tap_red=VCHAIN_RED_SUM,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.smul(6, 6, 7)
        a.vchain_cfg(
            stage_a=VCHAIN_A_MUL_SAUX,
            stage_b=VCHAIN_B_MUL_S1,
            stage_c=VCHAIN_C_VF2I,
            s0_src=VCHAIN_S0_RB,
            s1_src=s1_vld,
            sink_vst=VCHAIN_VST_I8_PACKED,
            cvt_subop=VPU_HW_VF2I_I8_PACKED,
            use_cfg_out_dtype=True,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=1, s_aux=6)
        a.loop_end(0)
        a.halt()
    words = tuple(a.code)
    val = validate_vpu_hw_program(words)
    val['vstream'] = True
    return words, val


def _unpack_bf16_weight_panel(raw_bytes: bytes, n_cols: int, k_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit inverse of `graph_ir._packed_weight` for a `(n_cols, k_dim)` BF16 panel."""
    if len(raw_bytes) != 2 * n_cols * k_dim or (n_cols % 16) != 0 or (k_dim % 2) != 0:
        raise ValueError(f'Invalid OpenNPU BF16 panel bytes={len(raw_bytes)} for ({n_cols}, {k_dim})')
    arr = np.frombuffer(raw_bytes, dtype='<u2').reshape(k_dim // 2, n_cols // 16, 2, 16)
    w_u16 = np.ascontiguousarray(arr.transpose(1, 3, 0, 2).reshape(n_cols, k_dim), dtype='<u2')
    w_f32 = (w_u16.astype(np.uint32) << 16).view(np.float32)
    return w_u16, w_f32


def _pack_wp486_int8_weights_fast(q_w_nk: np.ndarray) -> bytes:
    """Exact WP486 `1 B/elem` `(K//2, N//32, 2, 32)` int8 hardware weight layout."""
    w = np.asarray(q_w_nk, dtype=np.int8)
    n_c, k_d = int(w.shape[0]), int(w.shape[1])
    return np.ascontiguousarray(
        w.reshape(n_c // 32, 32, k_d // 2, 2).transpose(2, 0, 3, 1),
        dtype=np.int8,
    ).tobytes()


def _find_free_hole(
    busy_spans: Sequence[tuple[int, int]],
    size: int,
    capacity: int,
    *,
    align_b: int = 64,
    prefer_high: bool = True,
) -> int | None:
    """Find a non-overlapping `align_b`-aligned `[off, off + size)` inside `[0, capacity]`."""
    if size <= 0 or size > capacity:
        return None
    ivs = sorted((max(0, int(a)), min(capacity, int(b))) for a, b in busy_spans if a < b)
    merged: list[tuple[int, int]] = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    holes: list[tuple[int, int]] = []
    cur = 0
    for a, b in merged:
        if a > cur:
            holes.append((cur, a))
        cur = max(cur, b)
    if cur < capacity:
        holes.append((cur, capacity))
    if prefer_high:
        for h0, h1 in reversed(holes):
            cand = ((h1 - size) // align_b) * align_b
            if cand >= h0 and cand + size <= h1:
                return cand
    else:
        for h0, h1 in holes:
            cand = align(h0, align_b)
            if cand + size <= h1:
                return cand
    return None


def _plan_real_w8a8_int8(
    pages_seq: tuple[tuple[TileCommand, ...], ...],
    storage: Any,
    alloc_ddr_fn: Any,
    w8a8_tile_scale_a: dict[bytes, float] | None,
) -> tuple[
    dict[tuple[int, int], TileCommand],
    dict[tuple[int, int], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Wave 12A C3: Plan 100% REAL End-to-End W8A8 INT8 lowering on `hardware/v10`!

    Guarantees ZERO fake INT8:
      1. Unpacks real BF16 weights from `storage.image`, quantizes per-output-channel to real `int8`
         (`RNE + [-128, +127]`), packs exact WP486 `1 B/elem` layout into a FRESH DDR buffer (NEVER
         aliases or slices BF16 prefix bytes!).
      2. Requires explicit calibrated `scale_a` per weight strip (fail-closed to BF16 if missing!).
      3. Uses exact `C2` per-row read/write interval tracking on `W0/W1` (rejects mixed/gap users!).
      4. Allocates verified non-overlapping scratch slots `(a_i8, c_i32, deq_scale)` on `X_a`/`X_c`
         via conservative per-page liveness (deduplicating `a_i8` across shared-input projections like
         Q/K/V, Gate/Up, and multi-panel column tiles; fail-closed to BF16 if SRAM is tight!).
    """
    empty_pack = {
        'int8_w_dma_packed_full_ops': 0,
        'int8_w_dma_packed_split_ops': 0,
        'int8_w_dma_bytes_saved': 0,
        'int8_w_dma_orig_bytes': 0,
        'int8_w_dma_reduction_pct': 0.0,
    }
    empty_w8a8 = {
        'int8_contract': 'real_w8a8_symmetric_ptq_vstream_cvt8_fp32_out',
        'w8a8_op2_converted': 0,
        'w8a8_op2_kept_bf16': 0,
        'w8a8_quant_a_emitted': 0,
        'w8a8_dequant_c_emitted': 0,
        'zero_bf16_prefix_reuse': True,
    }
    if not w8a8_tile_scale_a or not hasattr(storage, 'image'):
        return {}, {}, empty_pack, empty_w8a8

    def _sub_iv(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for a, b in ivs:
            if hi <= a or lo >= b:
                out.append((a, b))
            else:
                if a < lo:
                    out.append((a, lo))
                if hi < b:
                    out.append((hi, b))
        return out

    def _cov_iv(ivs: list[tuple[int, int]], lo: int, hi: int) -> bool:
        cur = lo
        for a, b in sorted(ivs):
            if b <= cur:
                continue
            if a > cur:
                return False
            cur = max(cur, b)
            if cur >= hi:
                return True
        return cur >= hi

    # 1. Identify all candidate OP2s with valid WP486 geometry + FP32 output
    op2_info: dict[tuple[int, int], tuple[str, str, str, int, int, int, int, int, int, int]] = {}
    ddr_writes: list[Span] = []
    total_op2_seen = 0
    for p_i, pg in enumerate(pages_seq):
        for c_i, cmd in enumerate(pg):
            for w in cmd.writes:
                if w.space == 'DDR':
                    ddr_writes.append(w)
            if not (cmd.engine == Engine.PE and cmd.payload and cmd.payload[0] == OP_MORPH_PE_GEMM):
                continue
            total_op2_seen += 1
            fl = cmd.payload[1]
            is_w4 = bool(fl & 16)
            m_r = cmd.payload[2] & 0xFFFF
            n_c = (cmd.payload[2] >> 16) & 0xFFFF
            k_d = cmd.payload[3]
            a_off, b_off, c_off, c_stride = cmd.payload[4], cmd.payload[5], cmd.payload[6], cmd.payload[7]
            if (
                is_w4
                or (fl & OP2_FLAG_BF16_OUT) != 0
                or m_r <= 0
                or k_d < 32
                or (k_d % 32) != 0
                or c_stride < 4 * n_c
                or c_stride > 0xFFFF
                or (c_stride % 16) != 0
                or (2 * k_d) > 0xFFFF
                or (a_off % 64) != 0
                or (c_off % 16) != 0
                or len(cmd.reads) != 2
                or len(cmd.writes) != 1
                or cmd.reads[0].space not in ('X0', 'X1')
                or cmd.reads[1].space not in ('W0', 'W1')
                or cmd.writes[0].space not in ('X0', 'X1')
            ):
                continue
            if n_c >= 32 and (n_c % 32) == 0:
                mode = 'int8_full'
            elif n_c >= 48 and (n_c % 32) == 16:
                mode = 'int8_split'
            else:
                continue
            op2_info[(p_i, c_i)] = (
                mode, cmd.reads[0].space, cmd.writes[0].space,
                m_r, n_c, k_d, a_off, b_off, c_off, c_stride,
            )

    # 2. Compute EXACT whole-program backward X0/X1 liveness at every `(p_i, k_i)`!
    #    Covers intra-page, cross-page, AND live-through buffers (written on p-1, read on p+1)
    #    so W8A8 scratch (`a_i8`, `c_i32`, `sw`) can NEVER clobber ANY live activation!
    def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(ivs) <= 1:
            return list(ivs)
        s = sorted((a, b) for a, b in ivs if a < b)
        out: list[tuple[int, int]] = []
        for a, b in s:
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out

    page_busy: list[dict[str, list[list[tuple[int, int]]]]] = [
        {'X0': [[] for _ in range(len(pg))], 'X1': [[] for _ in range(len(pg))]}
        for pg in pages_seq
    ]
    cur_live: dict[str, list[tuple[int, int]]] = {'X0': [], 'X1': []}
    for p_i in range(len(pages_seq) - 1, -1, -1):
        pg = pages_seq[p_i]
        for k_i in range(len(pg) - 1, -1, -1):
            ck = pg[k_i]
            for bk in ('X0', 'X1'):
                live_after = cur_live[bk]
                busy = list(live_after)
                nxt = list(live_after)
                # Conservative kill: only subtract exact writes that are NOT conditional/unknown-dtype
                is_uncertain_kill = (
                    (ck.engine == Engine.COMP and ck.payload and ck.payload[0] == OP_VPU_LAUNCH and (ck.payload[1] & OP21_FLAG_USE_INST_DTYPE))
                    or (ck.engine == Engine.DMA and ck.payload and ck.payload[0] == 4 and (ck.payload[1] & 4))
                )
                for w in ck.writes:
                    if w.space == bk:
                        busy.append((w.start, w.end))
                        if not is_uncertain_kill:
                            for ws, we in _exact_must_write_intervals(ck, w):
                                nxt = _sub_iv(nxt, ws, we)
                for ri, r in enumerate(ck.reads):
                    if r.space == bk:
                        busy.append((r.start, r.end))
                        for rs, re in _exact_read_intervals(ck, ri, r):
                            nxt.append((rs, re))
                page_busy[p_i][bk][k_i] = _merge_ivs(busy)
                cur_live[bk] = _merge_ivs(nxt)

    # 2b. Pre-compute maximal non-clobbered activation-reuse spans per `(p2, xa_bk, a_off, m_r, k_d)`!
    #     Allows distinct row tiles (`0x0`, `0xc000`, `0x18000`, `0x24000`) on a weight-stationary page
    #     to receive DISJOINT persistent `a_i8` slots when free SRAM permits, avoiding BOTH aliasing
    #     and redundant re-quantization across column panels!
    a_reuse_last_k: dict[tuple[int, int], int] = {}
    per_page_a_groups: dict[tuple[int, str, int, int, int], list[int]] = {}
    for (p2, k2), info2 in sorted(op2_info.items()):
        _, xa_bk2, _, m_r2, _, k_d2, a_off2, _, _, _ = info2
        per_page_a_groups.setdefault((p2, xa_bk2, a_off2, m_r2, k_d2), []).append(k2)
    for (p2, xa_bk2, a_off2, m_r2, k_d2), ks in per_page_a_groups.items():
        ks.sort()
        pg2 = pages_seq[p2]
        a_end2 = a_off2 + 2 * m_r2 * k_d2
        # Partition ks into maximal contiguous runs with NO intervening write to [a_off2, a_end2)
        run: list[int] = [ks[0]]
        for nxt_k in ks[1:]:
            clob = False
            for t in range(run[-1], nxt_k):
                for w in pg2[t].writes:
                    if w.space == xa_bk2 and w.start < a_end2 and a_off2 < w.end:
                        clob = True
                        break
                if clob:
                    break
            if clob:
                for rk in run:
                    a_reuse_last_k[(p2, rk)] = run[-1]
                run = [nxt_k]
            else:
                run.append(nxt_k)
        for rk in run:
            a_reuse_last_k[(p2, rk)] = run[-1]

    # 3. Track ALL W8A8 scratch allocations (`a_i8`, `c_i32`, `sw`) with exact live windows & write timestamps!
    #    - `a_i8_cache`: `(p2, xa_bk, a_off, m_r, k_d, inv_scale_a_bits)` -> `(a_i8_off, a_i8_end, prod_k, last_k)`
    #    - `extra_live[(p, bk)]`: `[(k_lo, k_hi, s0, s1, owner_tag)]` (ALL live a_i8, c_i32, sw!)
    #    - `extra_writes[(p, bk)]`: `[(k_at, s0, s1, owner_tag)]` (ALL W8A8 scratch writes!)
    a_i8_cache: dict[tuple[int, str, int, int, int, int], tuple[int, int, int, int]] = {}
    extra_live: dict[tuple[int, str], list[tuple[int, int, int, int, Any]]] = {}
    extra_writes: dict[tuple[int, str], list[tuple[int, int, int, Any]]] = {}

    def _get_busy_range(
        p2: int,
        bk: str,
        k_lo: int,
        k_hi: int,
        *,
        staged_live: Sequence[tuple[int, str, int, int, int, int, Any]] = (),
        ignore_owner: Any = None,
    ) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for t in range(k_lo, k_hi + 1):
            out.extend(page_busy[p2][bk][t])
        for elo, ehi, s0, s1, own in extra_live.get((p2, bk), ()):
            if ignore_owner is not None and own == ignore_owner:
                continue
            if not (ehi < k_lo or elo > k_hi):
                out.append((s0, s1))
        for sp2, sbk, elo, ehi, s0, s1, own in staged_live:
            if sp2 != p2 or sbk != bk:
                continue
            if ignore_owner is not None and own == ignore_owner:
                continue
            if not (ehi < k_lo or elo > k_hi):
                out.append((s0, s1))
        return out

    packed_op4_map: dict[tuple[int, int], TileCommand] = {}
    op2_w8a8_plan: dict[tuple[int, int], dict[str, Any]] = {}
    packed_blob_cache: dict[tuple[int, int, int, str, int], tuple[int, int, int]] = {}
    packed_full_ops = 0
    packed_split_ops = 0
    bytes_saved = 0
    orig_w_bytes_total = 0

    # 4. Collect all valid flat static `OP4 -> W0/W1` weight-load candidates first so atomic
    #    in-place `A_i8 = orig_a_off` groups can verify EVERY sibling reader before committing!
    w_candidates: list[dict[str, Any]] = []
    op2_to_cand: dict[tuple[int, int], int] = {}
    for p_i, pg in enumerate(pages_seq):
        for c_i, cmd in enumerate(pg):
            if not (
                cmd.engine == Engine.DMA
                and cmd.payload
                and cmd.payload[0] == 4
                and len(cmd.payload) == 5
                and (cmd.payload[1] & 4) == 0
                and (cmd.payload[1] & 128) == 0
                and len(cmd.reads) == 1
                and cmd.reads[0].space == 'DDR'
                and len(cmd.writes) == 1
                and cmd.writes[0].space in ('W0', 'W1')
            ):
                continue
            ddr, sram, orig_size = cmd.payload[2], cmd.payload[3], cmd.payload[4]
            if cmd.reads[0].start != ddr or cmd.reads[0].end != ddr + orig_size:
                continue
            if cmd.writes[0].start != sram or cmd.writes[0].end != sram + orig_size:
                continue
            if ddr + orig_size > len(storage.image):
                continue
            if any(dw.start < ddr + orig_size and ddr < dw.end for dw in ddr_writes):
                continue
            orig_w_bytes_total += orig_size
            space = cmd.writes[0].space

            # Exact C2 per-row reaching-def scan across the entire program
            live: list[tuple[int, int]] = [(sram, sram + orig_size)]
            consumers: list[tuple[int, int]] = []
            unsafe = False
            for p2 in range(p_i, len(pages_seq)):
                pg2 = pages_seq[p2]
                start_k = (c_i + 1) if p2 == p_i else 0
                for k2 in range(start_k, len(pg2)):
                    ck = pg2[k2]
                    for r_idx, r in enumerate(ck.reads):
                        if r.space != space:
                            continue
                        r_ivs = _exact_read_intervals(ck, r_idx, r)
                        if not any(a < re and rs < b for a, b in live for rs, re in r_ivs):
                            continue
                        if (
                            (p2, k2) in op2_info
                            and r_idx == 1
                            and r.start == sram
                            and r.end == sram + orig_size
                            and all(_cov_iv(live, rs, re) for rs, re in r_ivs)
                        ):
                            consumers.append((p2, k2))
                        else:
                            unsafe = True
                            break
                    if unsafe:
                        break
                    for w in ck.writes:
                        if w.space == space:
                            if ck.engine == Engine.DMA and ck.payload and ck.payload[0] == 4 and (ck.payload[1] & 4):
                                continue
                            for ws, we in _exact_must_write_intervals(ck, w):
                                live = _sub_iv(live, ws, we)
                    if not live:
                        break
                if unsafe or not live:
                    break

            if unsafe or not consumers:
                continue
            shapes = {(op2_info[k][0], op2_info[k][4], op2_info[k][5]) for k in consumers}
            if len(shapes) != 1:
                continue
            mode, n_c, k_d = next(iter(shapes))
            if orig_size != 2 * n_c * k_d:
                continue

            # Unpack REAL BF16 weights & match calibrated activation scale_a (fail-closed if missing!)
            raw_bf16 = bytes(storage.image[ddr: ddr + orig_size])
            w_u16, w_f32 = _unpack_bf16_weight_panel(raw_bf16, n_c, k_d)
            tile0_dg = hashlib.sha256(np.ascontiguousarray(w_u16[0:16, :], dtype='<u2').tobytes()).digest()
            scale_a = w8a8_tile_scale_a.get(tile0_dg)
            if scale_a is None or not math.isfinite(scale_a) or scale_a <= 0.0:
                continue
            scale_a_f32 = float(np.float32(scale_a))
            inv_scale_a_bits = _f32_to_u32(1.0 / scale_a_f32)
            n_eff = n_c if mode == 'int8_full' else (n_c - 16)
            if (4 * n_eff) > 0xFFFF:
                continue
            if mode == 'int8_split' and ((sram + n_eff * k_d) % 64) != 0:
                continue

            cidx = len(w_candidates)
            w_candidates.append({
                'p_i': p_i, 'c_i': c_i, 'cmd': cmd, 'ddr': ddr, 'sram': sram,
                'orig_size': orig_size, 'space': space, 'consumers': sorted(consumers),
                'mode': mode, 'n_c': n_c, 'k_d': k_d, 'n_eff': n_eff,
                'scale_a_f32': scale_a_f32, 'inv_scale_a_bits': inv_scale_a_bits,
                'w_u16': w_u16, 'w_f32': w_f32,
            })
            for pk in consumers:
                op2_to_cand[pk] = cidx

    # Helper: prove ALL future readers of `xa_bk[a_off .. a_off + 2*m_r*k_d)` from `(p2, k2)` until
    # complete overwrite are same-page `int8_full` W8A8 candidates sharing the EXACT same `(a_off, m_r, k_d, inv_scale_a_bits)`!
    def _find_inplace_a_readers(
        p2: int, k2: int, xa_bk: str, a_off: int, m_r: int, k_d: int, inv_bits: int,
    ) -> list[tuple[int, int]] | None:
        a_end = a_off + 2 * m_r * k_d
        # Strict flags[17] record_check headroom for both BF16 read & INT8 write at `a_off`
        if a_off + max(2 * m_r * k_d, (m_r - 1) * 2 * k_d + 4 * k_d) > CAPACITY[xa_bk]:
            return None
        rem: list[tuple[int, int]] = [(a_off, a_end)]
        readers: list[tuple[int, int]] = []
        for p_u in range(p2, len(pages_seq)):
            pg_u = pages_seq[p_u]
            start_ku = k2 if p_u == p2 else 0
            for k_u in range(start_ku, len(pg_u)):
                ck = pg_u[k_u]
                reads_a = False
                for r_idx, r in enumerate(ck.reads):
                    if r.space != xa_bk:
                        continue
                    r_ivs = _exact_read_intervals(ck, r_idx, r)
                    if any(lo < re and rs < hi for lo, hi in rem for rs, re in r_ivs):
                        reads_a = True
                        break
                if reads_a:
                    if (p_u, k_u) not in op2_to_cand:
                        return None
                    c_u = w_candidates[op2_to_cand[(p_u, k_u)]]
                    inf_u = op2_info[(p_u, k_u)]
                    if (
                        c_u['mode'] != 'int8_full'
                        or c_u['inv_scale_a_bits'] != inv_bits
                        or inf_u[1] != xa_bk
                        or inf_u[3] != m_r
                        or inf_u[5] != k_d
                        or inf_u[6] != a_off
                    ):
                        return None
                    # Ensure OP2 itself does not alias `a_off` with `orig_c`
                    if inf_u[2] == xa_bk:
                        c_u_end = inf_u[8] + (m_r - 1) * inf_u[9] + 4 * c_u['n_eff']
                        if inf_u[8] < a_end and a_off < c_u_end:
                            return None
                    readers.append((p_u, k_u))
                # Conservative kill on writes to `xa_bk`
                is_uncertain_kill = (
                    (ck.engine == Engine.COMP and ck.payload and ck.payload[0] == OP_VPU_LAUNCH and (ck.payload[1] & OP21_FLAG_USE_INST_DTYPE))
                    or (ck.engine == Engine.DMA and ck.payload and ck.payload[0] == 4 and (ck.payload[1] & 4))
                )
                if not is_uncertain_kill:
                    for w in ck.writes:
                        if w.space == xa_bk:
                            for ws, we in _exact_must_write_intervals(ck, w):
                                rem = _sub_iv(rem, ws, we)
                    if not rem:
                        return readers
        return readers

    committed_cands: set[int] = set()
    rejected_cands: set[int] = set()
    # akey_ip = (xa_bk, a_off, m_r, k_d, inv_scale_a_bits) -> [(a_off, (p_first, k_first), (p_last, k_last)), ...]
    inplace_a_owners: dict[tuple[str, int, int, int, int], list[tuple[int, tuple[int, int], tuple[int, int]]]] = {}

    def _commit_cand_cluster(
        cluster_idxs: list[int],
        forced_inplace_keys: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]],
        *,
        allow_a_reuse: bool = True,
    ) -> bool:
        """Atomically stage and commit 1 or more weight candidates (with in-place `C_i32 = orig_c_off`
        and optional cross-page atomic in-place `A_i8 = orig_a_off`). Returns True on commit, False on abort."""
        nonlocal packed_full_ops, packed_split_ops, bytes_saved
        all_cons: list[tuple[int, int, int]] = []
        for ci_idx in cluster_idxs:
            for p2, k2 in w_candidates[ci_idx]['consumers']:
                all_cons.append((p2, k2, ci_idx))
        all_cons.sort()

        staged_consumers_by_cand: dict[int, list[tuple[int, int, dict[str, Any]]]] = {ci_idx: [] for ci_idx in cluster_idxs}
        staged_a_updates: list[tuple[tuple[int, str, int, int, int, int], tuple[int, int, int, int]]] = []
        staged_live: list[tuple[int, str, int, int, int, int, Any]] = []
        staged_writes: list[tuple[int, str, int, int, int, Any]] = []
        staged_a_cache_view: dict[tuple[int, str, int, int, int, int], tuple[int, int, int, int]] = {}
        staged_inplace_a: list[tuple[tuple[str, int, int, int, int], tuple[int, tuple[int, int], tuple[int, int]]]] = []

        for p2, k2, ci_idx in all_cons:
            cand = w_candidates[ci_idx]
            mode = cand['mode']
            n_eff = cand['n_eff']
            n_c = cand['n_c']
            k_d = cand['k_d']
            sram = cand['sram']
            inv_scale_a_bits = cand['inv_scale_a_bits']
            _, xa_bk, xc_bk, m_r, _, _, a_off, b_off, c_off, c_stride = op2_info[(p2, k2)]
            a_i8_res = align(max(m_r * k_d, (m_r - 1) * k_d + 4 * k_d), 64)
            sw_sz = align(4 * n_eff, 64)
            akey = (p2, xa_bk, a_off, m_r, k_d, inv_scale_a_bits)
            akey_ip = (xa_bk, a_off, m_r, k_d, inv_scale_a_bits)
            need_quant_a = True
            a_i8_off: int | None = None
            is_inplace_a = False

            if (p2, k2) in forced_inplace_keys:
                pk_first, pk_last = forced_inplace_keys[(p2, k2)]
                a_i8_off = a_off
                is_inplace_a = True
                need_quant_a = ((p2, k2) == pk_first)
                owner_tag = (akey_ip, pk_first)
                a_i8_end = a_off + 2 * m_r * k_d
                # Verify no staged/committed scratch write in [pk_first, pk_last] overlaps `orig_a`
                for p_x in range(pk_first[0], pk_last[0] + 1):
                    k_lo = pk_first[1] if p_x == pk_first[0] else 0
                    k_hi = pk_last[1] if p_x == pk_last[0] else (len(pages_seq[p_x]) - 1)
                    for wk, ws0, ws1, own in extra_writes.get((p_x, xa_bk), ()):
                        if own != owner_tag and k_lo <= wk <= k_hi and ws0 < a_i8_end and a_off < ws1:
                            return False
                for sp2, sbk, wk, ws0, ws1, own in staged_writes:
                    if sbk == xa_bk and own != owner_tag and pk_first <= (sp2, wk) <= pk_last and ws0 < a_i8_end and a_off < ws1:
                        return False
                if need_quant_a:
                    staged_inplace_a.append((akey_ip, (a_off, pk_first, pk_last)))
                    for p_x in range(pk_first[0], pk_last[0] + 1):
                        k_lo = pk_first[1] if p_x == pk_first[0] else 0
                        k_hi = pk_last[1] if p_x == pk_last[0] else (len(pages_seq[p_x]) - 1)
                        staged_live.append((p_x, xa_bk, k_lo, k_hi, a_off, a_i8_end, owner_tag))
                    staged_writes.append((p2, xa_bk, k2, a_off, a_off + m_r * k_d, owner_tag))
            elif akey_ip in inplace_a_owners:
                for ip_off, ip_first, ip_last in inplace_a_owners[akey_ip]:
                    if ip_first <= (p2, k2) <= ip_last:
                        a_i8_off = ip_off
                        is_inplace_a = True
                        need_quant_a = False
                        break
            if a_i8_off is None:
                cached_entry = staged_a_cache_view.get(akey, a_i8_cache.get(akey)) if allow_a_reuse else None
                if cached_entry is not None:
                    cached_off, cached_end, prod_k, prev_lk = cached_entry
                    if prod_k < k2:
                        hi_k = max(prev_lk, k2)
                        clobbered = False
                        for t in range(prod_k, hi_k + 1):
                            for w in pages_seq[p2][t].writes:
                                if w.space != xa_bk:
                                    continue
                                if t < k2 and (w.start < a_off + 2 * m_r * k_d and a_off < w.end):
                                    clobbered = True
                                    break
                                if w.start < cached_end and cached_off < w.end:
                                    clobbered = True
                                    break
                            if clobbered:
                                break
                        owner_tag = (akey, prod_k)
                        if not clobbered:
                            for wk, ws0, ws1, own in extra_writes.get((p2, xa_bk), ()):
                                if own == owner_tag:
                                    continue
                                if prod_k <= wk <= hi_k and ws0 < cached_end and cached_off < ws1:
                                    clobbered = True
                                    break
                        if not clobbered:
                            for sp2, sbk, wk, ws0, ws1, own in staged_writes:
                                if sp2 == p2 and sbk == xa_bk and own != owner_tag:
                                    if prod_k <= wk <= hi_k and ws0 < cached_end and cached_off < ws1:
                                        clobbered = True
                                        break
                        if not clobbered:
                            b_span = _get_busy_range(
                                p2, xa_bk, prod_k, hi_k,
                                staged_live=staged_live, ignore_owner=owner_tag,
                            )
                            if any(s0 < cached_end and cached_off < s1 for s0, s1 in b_span):
                                clobbered = True
                        if not clobbered:
                            a_i8_off = cached_off
                            need_quant_a = False
                            new_val = (cached_off, cached_end, prod_k, hi_k)
                            staged_a_cache_view[akey] = new_val
                            staged_a_updates.append((akey, new_val))
                            staged_live.append((p2, xa_bk, prod_k, hi_k, cached_off, cached_end, owner_tag))

                if a_i8_off is None:
                    reuse_hi = max(k2, a_reuse_last_k.get((p2, k2), k2)) if allow_a_reuse else k2
                    alloc_hi = reuse_hi
                    b_xa_full = _get_busy_range(p2, xa_bk, k2, reuse_hi, staged_live=staged_live)
                    a_i8_off = _find_free_hole(b_xa_full, a_i8_res, CAPACITY[xa_bk], align_b=64, prefer_high=True)
                    if a_i8_off is None and reuse_hi > k2:
                        alloc_hi = k2
                        b_xa = _get_busy_range(p2, xa_bk, k2, k2, staged_live=staged_live)
                        a_i8_off = _find_free_hole(b_xa, a_i8_res, CAPACITY[xa_bk], align_b=64, prefer_high=True)
                    if a_i8_off is None:
                        return False
                    owner_tag = (akey, k2)
                    a_i8_end = a_i8_off + a_i8_res
                    new_val = (a_i8_off, a_i8_end, k2, alloc_hi)
                    staged_a_cache_view[akey] = new_val
                    staged_a_updates.append((akey, new_val))
                    staged_live.append((p2, xa_bk, k2, alloc_hi, a_i8_off, a_i8_end, owner_tag))
                    staged_writes.append((p2, xa_bk, k2, a_i8_off, a_i8_end, owner_tag))

            # Wave 13 ROI #2: In-place `C_i32 = orig_c_off` (ZERO separate `c_i32` scratch buffer!).
            # Allocate tiny per-channel `sw` (`4 * n_eff` bytes) disjoint from all live spans & `a_i8`,
            # preferring a wider `[k2, sw_hi]` window so adjacent pipelined OP2_i8s get distinct `sw`
            # slots (enables PE||VPU||DMA overlap and avoids cross-OP2 scale table contention!).
            c_i32_off = c_off
            sw_hi = min(len(pages_seq[p2]) - 1, k2 + 6)
            b_xc_wide = list(_get_busy_range(p2, xc_bk, k2, sw_hi, staged_live=staged_live))
            if xa_bk == xc_bk:
                b_xc_wide.append((a_i8_off, a_i8_off + (2 * m_r * k_d if is_inplace_a else a_i8_res)))
            sw_off = _find_free_hole(b_xc_wide, sw_sz, CAPACITY[xc_bk], align_b=64, prefer_high=True)
            if sw_off is None:
                sw_hi = k2
                b_xc = list(_get_busy_range(p2, xc_bk, k2, k2, staged_live=staged_live))
                if xa_bk == xc_bk:
                    b_xc.append((a_i8_off, a_i8_off + (2 * m_r * k_d if is_inplace_a else a_i8_res)))
                sw_off = _find_free_hole(b_xc, sw_sz, CAPACITY[xc_bk], align_b=64, prefer_high=True)
            if sw_off is None:
                return False
            sw_end = sw_off + sw_sz
            staged_live.append((p2, xc_bk, k2, sw_hi, sw_off, sw_end, None))
            staged_writes.append((p2, xc_bk, k2, sw_off, sw_end, None))

            staged_consumers_by_cand[ci_idx].append((p2, k2, {
                'mode': mode,
                'n_eff': n_eff,
                'n_orig': n_c,
                'k_dim': k_d,
                'm_rows': m_r,
                'xa_bank': xa_bk,
                'xc_bank': xc_bk,
                'orig_a_off': a_off,
                'a_i8_off': a_i8_off,
                'inplace_a': is_inplace_a,
                'need_quant_a': need_quant_a,
                'inv_scale_a_bits': inv_scale_a_bits,
                'c_i32_off': c_i32_off,
                'c_i32_stride': c_stride,
                'sw_off': sw_off,
                'orig_c_off': c_off,
                'orig_c_stride': c_stride,
                'b_tail_packed': (sram + n_eff * k_d) if mode == 'int8_split' else None,
            }))

        # Verify all weight blobs pack within W0/W1 bounds before mutating ANY state
        packed_meta: dict[int, tuple[int, int, int]] = {}
        for ci_idx in cluster_idxs:
            cand = w_candidates[ci_idx]
            ddr, n_c, k_d, mode = cand['ddr'], cand['n_c'], cand['k_d'], cand['mode']
            n_eff, sram, space = cand['n_eff'], cand['sram'], cand['space']
            inv_bits = cand['inv_scale_a_bits']
            bkey = (ddr, n_c, k_d, mode, inv_bits)
            if bkey not in packed_blob_cache:
                w_hi = cand['w_f32'][:n_eff, :]
                sc_w = (np.maximum(np.max(np.abs(w_hi), axis=1), np.float32(1e-6)) / np.float32(127.0)).astype(np.float32)
                q_w = np.clip(np.rint(w_hi / sc_w[:, None]), -128.0, 127.0).astype(np.int8)
                packed_hi = _pack_wp486_int8_weights_fast(q_w)
                if mode == 'int8_full':
                    new_w_bytes = packed_hi
                else:
                    tail_b = np.ascontiguousarray(
                        cand['w_u16'][n_eff:n_c, :].reshape(1, 16, k_d // 2, 2).transpose(2, 0, 3, 1),
                        dtype='<u2',
                    ).tobytes()
                    new_w_bytes = packed_hi + tail_b
                new_ddr_w = int(alloc_ddr_fn(new_w_bytes))
                deq_sc = (np.float32(cand['scale_a_f32']) * sc_w).astype('<f4')
                ddr_deq = int(alloc_ddr_fn(deq_sc.tobytes()))
                packed_blob_cache[bkey] = (new_ddr_w, len(new_w_bytes), ddr_deq)
            new_ddr_w, packed_sz, ddr_deq = packed_blob_cache[bkey]
            if (packed_sz % 16) != 0 or (sram + packed_sz) > CAPACITY[space]:
                return False
            packed_meta[ci_idx] = (new_ddr_w, packed_sz, ddr_deq)

        # Commit entire atomic cluster!
        for ci_idx in cluster_idxs:
            cand = w_candidates[ci_idx]
            new_ddr_w, packed_sz, ddr_deq = packed_meta[ci_idx]
            cmd = cand['cmd']
            sram, space, orig_size = cand['sram'], cand['space'], cand['orig_size']
            packed_op4_map[(cand['p_i'], cand['c_i'])] = replace(
                cmd,
                payload=(4, cmd.payload[1], new_ddr_w, sram, packed_sz),
                reads=(Span('DDR', new_ddr_w, new_ddr_w + packed_sz),),
                writes=(Span(space, sram, sram + packed_sz),),
            )
            for p2, k2, info in staged_consumers_by_cand[ci_idx]:
                info['ddr_deq'] = ddr_deq
                info['deq_bytes'] = 4 * cand['n_eff']
                op2_w8a8_plan[(p2, k2)] = info
            if cand['mode'] == 'int8_full':
                packed_full_ops += 1
            else:
                packed_split_ops += 1
            bytes_saved += orig_size - packed_sz
            committed_cands.add(ci_idx)

        for akey, val in staged_a_updates:
            a_i8_cache[akey] = val
        for akey, val in staged_inplace_a:
            inplace_a_owners.setdefault(akey, []).append(val)
        for sp2, sbk, elo, ehi, s0, s1, own in staged_live:
            extra_live.setdefault((sp2, sbk), []).append((elo, ehi, s0, s1, own))
        for sp2, sbk, wk, ws0, ws1, own in staged_writes:
            extra_writes.setdefault((sp2, sbk), []).append((wk, ws0, ws1, own))
        return True

    # DMA lookahead can invert weight arrival order. Allocate the shared
    # quantized activation at its first PE use so later panels can reuse it.
    for cidx in sorted(range(len(w_candidates)), key=lambda i: w_candidates[i]['consumers'][0]):
        if cidx in committed_cands or cidx in rejected_cands:
            continue
        if _commit_cand_cluster([cidx], {}):
            continue
        # Tight X-SRAM fallback #1: build cross-page atomic in-place `A_i8 = orig_a_off` closure!
        # Quantizes each activation tile ONCE in-place across all sibling weight panels & pages.
        cluster: set[int] = {cidx}
        forced_ip: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]] = {}
        queue = [cidx]
        ok_cluster = True
        while queue and ok_cluster:
            cur_ci = queue.pop()
            cand = w_candidates[cur_ci]
            if cand['mode'] != 'int8_full':
                ok_cluster = False
                break
            for p2, k2 in cand['consumers']:
                _, xa_bk, _, m_r, _, k_d, a_off, _, _, _ = op2_info[(p2, k2)]
                if (p2, k2) in forced_ip:
                    continue
                readers = _find_inplace_a_readers(p2, k2, xa_bk, a_off, m_r, k_d, cand['inv_scale_a_bits'])
                if not readers:
                    ok_cluster = False
                    break
                pk_first = min(readers)
                pk_last = max(readers)
                for rp, rk in readers:
                    r_ci = op2_to_cand[(rp, rk)]
                    if r_ci in rejected_cands or r_ci in committed_cands:
                        ok_cluster = False
                        break
                    forced_ip[(rp, rk)] = (pk_first, pk_last)
                    if r_ci not in cluster:
                        cluster.add(r_ci)
                        queue.append(r_ci)
                if not ok_cluster:
                    break
        if ok_cluster and _commit_cand_cluster(sorted(cluster), forced_ip):
            continue
        # Tight X-SRAM fallback #2: temporary single-consumer `a_i8` hole (no page-long reuse pin)
        if _commit_cand_cluster([cidx], {}, allow_a_reuse=False):
            continue
        rejected_cands.add(cidx)

    pack_stats = {
        'int8_w_dma_packed_full_ops': packed_full_ops,
        'int8_w_dma_packed_split_ops': packed_split_ops,
        'int8_w_dma_bytes_saved': bytes_saved,
        'int8_w_dma_orig_bytes': orig_w_bytes_total,
        'int8_w_dma_reduction_pct': round(100.0 * bytes_saved / max(1, orig_w_bytes_total), 2),
    }
    w8a8_stats = {
        'int8_contract': 'real_w8a8_symmetric_ptq_vstream_cvt8_fp32_out',
        'w8a8_op2_converted': len(op2_w8a8_plan),
        'w8a8_op2_kept_bf16': max(0, total_op2_seen - len(op2_w8a8_plan)),
        'w8a8_quant_a_emitted': sum(1 for v in op2_w8a8_plan.values() if v['need_quant_a']),
        'w8a8_dequant_c_emitted': len(op2_w8a8_plan),
        'zero_bf16_prefix_reuse': True,
    }
    return packed_op4_map, op2_w8a8_plan, pack_stats, w8a8_stats


def _verify_w_packing_provenance(
    orig_pages: Sequence[Sequence[TileCommand]],
    lowered_pages: Sequence[Sequence[TileCommand]],
    *,
    storage: Any = None,
    split_tail_reloc: dict[tuple[int, int], tuple[int, int, int]] | None = None,
) -> bool:
    """Wave 12A C2 formal verifier: prove EVERY non-INT8 `OP2` read of `W0/W1` in `lowered_pages`
    receives the EXACT same original DDR byte offsets (or bit-identical explicitly relocated
    odd-16 split tail bytes) as in `orig_pages` (zero gap corruption!)."""
    img = getattr(storage, 'image', None)
    reloc = split_tail_reloc or {}

    def _set_iv(ivs: list[tuple[int, int, int]], lo: int, hi: int, d0: int) -> list[tuple[int, int, int]]:
        out: list[tuple[int, int, int]] = []
        for a, b, da in ivs:
            if hi <= a or lo >= b:
                out.append((a, b, da))
            else:
                if a < lo:
                    out.append((a, lo, da))
                if hi < b:
                    out.append((hi, b, da + (hi - a)))
        out.append((lo, hi, d0))
        out.sort()
        return out

    def _slice_iv(ivs: list[tuple[int, int, int]], lo: int, hi: int) -> tuple[tuple[int, int, int], ...]:
        out: list[tuple[int, int, int]] = []
        for a, b, da in ivs:
            if b <= lo:
                continue
            if a >= hi:
                break
            x0, x1 = max(a, lo), min(b, hi)
            # Store normalized relative offset `(x0 - lo, x1 - lo, ddr_start)`!
            out.append((x0 - lo, x1 - lo, da + (x0 - a)))
        return tuple(out)

    def _is_full_cover(prov: tuple[tuple[int, int, int], ...], sz: int) -> bool:
        if sz <= 0 or not prov:
            return False
        cur = 0
        for a, b, _ in prov:
            if a != cur or b <= a:
                return False
            cur = b
        return cur == sz

    def _trace_non_i8_w_reads(
        pages_in: Sequence[Sequence[TileCommand]],
    ) -> list[tuple[str, int, tuple[tuple[int, int, int], ...]]]:
        mem: dict[str, list[tuple[int, int, int]]] = {'W0': [], 'W1': []}
        reads_out: list[tuple[str, int, tuple[tuple[int, int, int], ...]]] = []
        dyn_w_seq = 0
        for pg in pages_in:
            for cmd in pg:
                p = cmd.payload
                if not p:
                    continue
                if cmd.engine == Engine.DMA and p[0] == 4 and (p[1] & 4) == 0 and (p[1] & 128) == 0 and (p[1] & 3) < 2:
                    bk = 'W0' if (p[1] & 3) == 0 else 'W1'
                    ddr, sram, rb = int(p[2]), int(p[3]), int(p[4])
                    rows, dp, sp = (int(p[5]), int(p[6]), int(p[7])) if len(p) == 8 else (1, 0, 0)
                    ivs = mem[bk]
                    for r in range(rows):
                        ivs = _set_iv(ivs, sram + r * sp, sram + r * sp + rb, ddr + r * dp)
                    mem[bk] = ivs
                elif cmd.engine == Engine.PE and p[0] == OP_MORPH_PE_GEMM and len(cmd.reads) >= 2:
                    fl = int(p[1])
                    # Classify strictly by hardware precision flags (bit 10=INT8, bit 4=W4); NEVER exempt by command name!
                    if (fl & (1 << 10)) != 0 or (fl & 16) != 0:
                        continue
                    bk = 'W1' if (fl & 2) else 'W0'
                    b_st = int(p[5])
                    n_c = (int(p[2]) >> 16) & 0xFFFF
                    k_d = int(p[3])
                    sz = 2 * n_c * k_d
                    reads_out.append((bk, sz, _slice_iv(mem[bk], b_st, b_st + sz)))
                else:
                    # Any dynamic writer into W0/W1 (e.g. OP18 dynamic K/V packer in attention)
                    # cleanly replaces prior static OP4 provenance on the exact bytes it writes.
                    for w in cmd.writes:
                        if w.space in ('W0', 'W1'):
                            dyn_w_seq += 1
                            tag = -((dyn_w_seq << 32) | (int(p[0]) & 0xFF))
                            mem[w.space] = _set_iv(mem[w.space], int(w.start), int(w.end), tag)
        return reads_out

    orig_r = _trace_non_i8_w_reads(orig_pages)
    new_r = _trace_non_i8_w_reads(lowered_pages)
    if not new_r:
        return True
    it = iter(orig_r)
    for nbk, nsz, nprov in new_r:
        if not _is_full_cover(nprov, nsz):
            raise ValueError(
                f'C2 W0/W1 packing provenance violation: non-INT8 OP2 read ({nbk}, {nsz}B) has undefined/unwritten W bytes!'
            )
        found = False
        for obk, osz, oprov in it:
            if not _is_full_cover(oprov, osz):
                continue
            if obk == nbk and osz == nsz and oprov == nprov:
                found = True
                break
            if obk == nbk and osz > nsz and len(nprov) == 1 and nprov[0][0] == 0 and nprov[0][1] == nsz:
                # Odd-16 split BF16 tail MUST verify bit-exact pair-major trailing 16 columns from actual image payload!
                # Fail-closed: NEVER accept missing image payload or contiguous raw-suffix shortcuts!
                spec_rel = reloc.get((nprov[0][2], nsz))
                if (
                    spec_rel is not None
                    and img is not None
                    and len(oprov) == 1 and oprov[0][0] == 0 and oprov[0][1] == osz
                    and spec_rel[0] == oprov[0][2] and spec_rel[1] == osz
                ):
                    orig_ddr_base, orig_sz_b, k_d_rel = spec_rel
                    if (
                        k_d_rel > 0
                        and nsz == 32 * k_d_rel
                        and orig_sz_b % (2 * k_d_rel) == 0
                        and orig_ddr_base >= 0
                        and orig_ddr_base + orig_sz_b <= len(img)
                        and nprov[0][2] >= 0
                        and nprov[0][2] + nsz <= len(img)
                    ):
                        n_orig_c = orig_sz_b // (2 * k_d_rel)
                        if n_orig_c >= 16 and (n_orig_c % 16) == 0:
                            o_raw = bytes(img[orig_ddr_base: orig_ddr_base + orig_sz_b])
                            t_raw = bytes(img[nprov[0][2]: nprov[0][2] + nsz])
                            o_u16, _ = _unpack_bf16_weight_panel(o_raw, n_orig_c, k_d_rel)
                            t_u16, _ = _unpack_bf16_weight_panel(t_raw, 16, k_d_rel)
                            if np.array_equal(t_u16, o_u16[-16:, :]):
                                found = True
                                break
        if not found:
            raise ValueError(f'C2 W0/W1 packing provenance violation: non-INT8 OP2 read ({nbk}, {nsz}B) lost original DDR source!')
    return True


def _verify_real_w8a8_chain_contract(
    lowered_pages: Sequence[Sequence[TileCommand]],
    *,
    op2_contracts: dict[Any, dict[str, Any]] | None = None,
    allowed_sw_ddrs: frozenset[int] | None = None,
    expected_op2_i8_count: int | None = None,
    imem_image: bytes | bytearray | memoryview | None = None,
    require_complete_contracts: bool = False,
) -> bool:
    """Wave 12B C3 end-to-end W8A8 typed-chain verifier (fail-closed!).

    Proves across the entire lowered program that EVERY real W8A8 `OP2_INT8`:
      1. Reads an unclobbered, live `a_i8` span produced by its exact matching `W8A8_QUANT_A` (`OP21 i8_out`)
         from the exact expected BF16 source span (rejects A overwrite & wrong A source same region);
      2. Writes `C_i32` (`INT32`) that stays completely unclobbered and unread by non-dequant consumers until
         consumed by its unique matching `OP21` dequantizer (`VI2F * deq_scale -> FP32`) (rejects C overwrite,
         non-dequant INT32 consumption, and missing dequant);
      3. Its `OP21` dequantizer reads a live, unclobbered per-channel scale table (`OP4 -> X0/X1`) from the
         exact expected DDR scale address (rejects scale overwrite).
    """
    contracts = op2_contracts or {}
    if require_complete_contracts:
        if not contracts:
            raise RuntimeError('W8A8 C3 invariant violated: require_complete_contracts=True with empty op2_contracts!')
        if imem_image is None:
            raise RuntimeError('W8A8 C3 invariant violated: require_complete_contracts=True requires non-None imem_image!')
    consumed_ct_ids: set[int] = set()
    op2_i8_seen = 0
    # live_a_i8[(bk, st, en)] -> {'src_span': (sb, ss, se), 'qa_name': str, 'consumed': int}
    live_a_i8: dict[tuple[str, int, int], dict[str, Any]] = {}
    # live_sw[(bk, st, en)] -> {'ddr': int, 'sw_name': str, 'gen': tuple[int, int]}
    live_sw: dict[tuple[str, int, int], dict[str, Any]] = {}
    # live_w[bk] -> sorted non-overlapping list of (s_lo, s_hi, ddr_lo) for W0/W1 liveness check
    live_w: dict[str, list[tuple[int, int, int]]] = {'W0': [], 'W1': []}
    # live_ddr_i8 -> sorted non-overlapping list of (d_lo, d_hi, scale_bits) written by OP5 from verified live_a_i8
    # design P1-04: retains quantization scale provenance; adjacent intervals merge ONLY when scale_bits match!
    live_ddr_i8: list[tuple[int, int, int | None]] = []
    # pending_c_i32[(bk, st, en)] -> {'pe_name': str, 'contract': dict | None, 'sw_snapshot': dict}
    pending_c_i32: dict[tuple[str, int, int], dict[str, Any]] = {}
    # design P1-04: live IMEM word image tracked from OP20 loads so quantizer scale extraction
    # verifies the ACTUAL microprogram (`SMOVI r7` for fused producers, `MUL_SAUX s_aux=0` for QUANT_A).
    imem_model: dict[int, int] = {}

    def _ddr_i8_kill(lo: int, hi: int) -> None:
        nonlocal live_ddr_i8
        nxt: list[tuple[int, int, int | None]] = []
        for a, b, sc in live_ddr_i8:
            if b <= lo or hi <= a:
                nxt.append((a, b, sc))
            else:
                if a < lo:
                    nxt.append((a, lo, sc))
                if hi < b:
                    nxt.append((hi, b, sc))
        live_ddr_i8 = nxt

    def _ddr_i8_add(lo: int, hi: int, scale_bits: int | None) -> None:
        nonlocal live_ddr_i8
        _ddr_i8_kill(lo, hi)
        live_ddr_i8.append((lo, hi, scale_bits))
        live_ddr_i8.sort()
        merged: list[tuple[int, int, int | None]] = []
        for a, b, sc in live_ddr_i8:
            if merged and a <= merged[-1][1] and merged[-1][2] == sc:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b), sc)
            else:
                merged.append((a, b, sc))
        live_ddr_i8 = merged

    def _ddr_i8_covered_scale(r_ivs: Sequence[tuple[int, int]]) -> tuple[bool, int | None]:
        if not r_ivs:
            return False, None
        seen_sc: set[int | None] = set()
        for lo, hi in r_ivs:
            cur = lo
            for a, b, sc in live_ddr_i8:
                if b <= cur:
                    continue
                if a > cur:
                    return False, None
                seen_sc.add(sc)
                cur = min(b, hi)
                if cur >= hi:
                    break
            if cur < hi:
                return False, None
        if len(seen_sc) != 1:
            return False, None
        sc_val = next(iter(seen_sc))
        if sc_val is None:
            return False, None
        return True, sc_val

    def _w_write_iv(bk: str, lo: int, hi: int, ddr_lo: int) -> None:
        nxt: list[tuple[int, int, int]] = []
        for a, b, da in live_w[bk]:
            if b <= lo or hi <= a:
                nxt.append((a, b, da))
            else:
                if a < lo:
                    nxt.append((a, lo, da))
                if hi < b:
                    nxt.append((hi, b, da + (hi - a)))
        if ddr_lo >= 0:
            nxt.append((lo, hi, ddr_lo))
        nxt.sort()
        live_w[bk] = nxt

    def _w_is_covered(bk: str, lo: int, hi: int) -> bool:
        cur = lo
        for a, b, _ in live_w[bk]:
            if b <= cur:
                continue
            if a > cur:
                return False
            cur = min(b, hi)
            if cur >= hi:
                return True
        return cur >= hi

    for lpi, lpg in enumerate(lowered_pages):
        for lci, lcmd in enumerate(lpg):
            lop = lcmd.payload[0] if lcmd.payload else -1
            lfl = lcmd.payload[1] if len(lcmd.payload) > 1 else 0
            if lcmd.engine == Engine.DMA and lop == OP_VPU_LOAD_IMEM and len(lcmd.payload) in (6, 14):
                oi20 = decode_op20_vpu_load_imem(lcmd.payload)
                if oi20['invalidate_tag']:
                    imem_model.clear()
                d_off20 = int(oi20['ddr_src_byte'])
                n_w20 = int(oi20['num_words'])
                dst_pc20 = int(oi20['imem_dst_word'])
                if imem_image is not None and d_off20 >= 0 and d_off20 + 8 * n_w20 <= len(imem_image):
                    loaded_w = struct.unpack_from(f'<{n_w20}Q', imem_image, d_off20)
                    for wi20, wval20 in enumerate(loaded_w):
                        imem_model[dst_pc20 + wi20] = int(wval20)
                else:
                    # design P1-04: Unresolvable/out-of-image OP20 MUST invalidate destination words (never leave stale words!).
                    for wi20 in range(n_w20):
                        imem_model.pop(dst_pc20 + wi20, None)
            is_op2_i8 = (lcmd.engine == Engine.PE and lop == OP_MORPH_PE_GEMM and bool(lfl & (1 << 10)))
            is_qa = (
                lcmd.engine == Engine.COMP
                and lop == OP_VPU_LAUNCH
                and bool(lfl & (1 << 22))
                and bool(lcmd.writes)
            )
            is_flat_op4_x = (
                lcmd.engine == Engine.DMA
                and lop == 4
                and (lfl & 4) == 0
                and (lfl & 128) == 0
                and len(lcmd.payload) in (2, 5)
                and len(lcmd.writes) == 1
                and lcmd.writes[0].space in ('X0', 'X1')
            )
            is_flat_op5_ddr = (
                lcmd.engine == Engine.DMA
                and lop == 5
                and len(lcmd.payload) == 5
                and len(lcmd.reads) == 1
                and lcmd.reads[0].space in ('X0', 'X1')
                and len(lcmd.writes) == 1
                and lcmd.writes[0].space == 'DDR'
            )
            is_op4_4d_x = (
                lcmd.engine == Engine.DMA
                and lop == 4
                and (lfl & 128) != 0
                and len(lcmd.payload) == 14
                and len(lcmd.writes) == 1
                and lcmd.writes[0].space in ('X0', 'X1')
            )
            is_op21 = (lcmd.engine == Engine.COMP and lop == OP_VPU_LAUNCH)

            op5_stores_live_i8 = False
            op5_scale_bits: int | None = None
            if is_flat_op5_ddr:
                r0_5 = lcmd.reads[0]
                r0_5k = (r0_5.space, r0_5.start, r0_5.end)
                if r0_5k in live_a_i8:
                    op5_stores_live_i8 = True
                    op5_scale_bits = live_a_i8[r0_5k].get('scale_bits')
                    live_a_i8[r0_5k]['consumed'] += 1
            op4_4d_loads_live_i8 = False
            op4_4d_scale_bits: int | None = None
            if is_op4_4d_x and live_ddr_i8:
                r_ivs_4d, _, _ = _expand_v8_window_ops(lcmd.payload)
                cov_ok, cov_sc = _ddr_i8_covered_scale(r_ivs_4d)
                if cov_ok:
                    op4_4d_loads_live_i8 = True
                    op4_4d_scale_bits = cov_sc

            # 1. Check READS before writes
            if is_op2_i8:
                op2_i8_seen += 1
                if not lcmd.reads or not lcmd.writes:
                    raise RuntimeError(f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): missing reads/writes')
                a_r = lcmd.reads[0]
                akey = (a_r.space, a_r.start, a_r.end)
                a_info = live_a_i8.get(akey)
                if a_info is None:
                    raise RuntimeError(
                        f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                        f'OP2_INT8 reads unclobbered-check failed on {a_r.space}[{a_r.start:#x}..{a_r.end:#x})!'
                    )
                if len(lcmd.reads) >= 2 and lcmd.reads[1].space in ('W0', 'W1'):
                    w_r = lcmd.reads[1]
                    if (live_w['W0'] or live_w['W1']) and not _w_is_covered(w_r.space, w_r.start, w_r.end):
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'OP2_INT8 reads unwritten/clobbered packed INT8 weight {w_r.space}[{w_r.start:#x}..{w_r.end:#x})!'
                        )
                ct = contracts.get((lpi, lcmd.name))
                if ct is None:
                    ct = contracts.get(lcmd.name)
                if (contracts or require_complete_contracts) and ct is None:
                    raise RuntimeError(
                        f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                        f'missing or ambiguous W8A8 contract identity!'
                    )
                if ct is not None:
                    if require_complete_contracts:
                        if id(ct) in consumed_ct_ids:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'duplicate consumption of W8A8 contract identity!'
                            )
                        consumed_ct_ids.add(id(ct))
                        if ct.get('inv_scale_a_bits') is None or ct.get('sw_ddr') is None:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'incomplete W8A8 contract missing inv_scale_a_bits or sw_ddr!'
                            )
                    if ct.get('orig_a_span') is not None and a_info['src_span'] != ct['orig_a_span']:
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'a_i8 source mismatch {a_info["src_span"]} != expected {ct["orig_a_span"]}'
                        )
                    if ct.get('qa_name') is not None and a_info['qa_name'] != ct['qa_name']:
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'a_i8 producer mismatch {a_info["qa_name"]} != expected {ct["qa_name"]}'
                        )
                    if ct.get('inv_scale_a_bits') is not None:
                        if a_info.get('scale_bits') is None:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'a_i8 has unknown (None) quantization scale provenance, expected {ct["inv_scale_a_bits"]:#x}'
                            )
                        if int(a_info['scale_bits']) != int(ct['inv_scale_a_bits']):
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'a_i8 quantization scale mismatch {a_info["scale_bits"]:#x} != expected {ct["inv_scale_a_bits"]:#x}'
                            )
                a_info['consumed'] += 1

            consumed_ckey: tuple[str, int, int] | None = None
            if is_op21 and (not is_qa) and len(lcmd.reads) >= 2:
                r0, r1 = lcmd.reads[0], lcmd.reads[1]
                r0_key = (r0.space, r0.start, r0.end)
                if r0_key in pending_c_i32:
                    c_rec = pending_c_i32[r0_key]
                    r1_key = (r1.space, r1.start, r1.end)
                    sw_info = live_sw.get(r1_key)
                    if sw_info is None:
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'dequant scale table {r1_key} was overwritten or never loaded!'
                        )
                    ct = c_rec.get('contract')
                    sw_snap = c_rec.get('sw_snapshot', {})
                    if ct is not None and ct.get('sw_name') is not None:
                        exp_sw = ct['sw_name']
                        if not (sw_info['sw_name'] == exp_sw or sw_info['sw_name'].startswith(exp_sw + '_cp')):
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'dequant scale table {r1_key} producer mismatch '
                                f'{sw_info["sw_name"]!r} != expected {exp_sw!r}!'
                            )
                    elif ct is not None and ct.get('sw_ddr') is not None:
                        if sw_info['ddr'] != ct['sw_ddr']:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'dequant scale DDR {sw_info["ddr"]:#x} != expected {ct["sw_ddr"]:#x}'
                            )
                    elif r1_key in sw_snap and (sw_info['ddr'], sw_info['sw_name'], sw_info['gen']) != sw_snap[r1_key]:
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'dequant scale table {r1_key} was overwritten between OP2_INT8 and dequant '
                            f'({sw_snap[r1_key]} -> {(sw_info["ddr"], sw_info["sw_name"], sw_info["gen"])})!'
                        )
                    if allowed_sw_ddrs is not None and sw_info['ddr'] not in allowed_sw_ddrs:
                        raise RuntimeError(
                            f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                            f'dequant scale DDR {sw_info["ddr"]:#x} not in verified W8A8 scale set!'
                        )
                    if ct is not None:
                        if ct.get('sw_span') is not None and r1_key != ct['sw_span']:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'dequant scale span {r1_key} != expected {ct["sw_span"]}'
                            )
                        if ct.get('sw_ddr') is not None and sw_info['ddr'] != ct['sw_ddr']:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'dequant scale DDR {sw_info["ddr"]:#x} != expected {ct["sw_ddr"]:#x}'
                            )
                        if ct.get('dq_name') is not None and lcmd.name != ct['dq_name']:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'dequant consumer mismatch {lcmd.name} != expected {ct["dq_name"]}'
                            )
                    sw_info['consumed'] += 1
                    consumed_ckey = r0_key

            # Reject ANY non-dequant reader touching a live pending C_i32 buffer!
            if pending_c_i32:
                for ri, lr in enumerate(lcmd.reads):
                    if lr.space not in ('X0', 'X1'):
                        continue
                    if consumed_ckey is not None and ri == 0:
                        continue
                    for rs, re in _exact_read_intervals(lcmd, ri, lr):
                        for ck in pending_c_i32:
                            if ck[0] == lr.space and ck[1] < re and rs < ck[2]:
                                raise RuntimeError(
                                    f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                    f'non-dequant reader touched raw INT32 C_i32 {ck}!'
                                )

            if consumed_ckey is not None:
                del pending_c_i32[consumed_ckey]

            # 2. Check WRITES (clobbers / kills)
            for lw in lcmd.writes:
                if lw.space == 'DDR':
                    if op5_stores_live_i8:
                        _ddr_i8_add(lw.start, lw.end, op5_scale_bits)
                    else:
                        _ddr_i8_kill(lw.start, lw.end)
                    continue
                if lw.space in ('W0', 'W1'):
                    if lcmd.engine == Engine.DMA and lop == 4 and (lfl & 4) == 0 and (lfl & 128) == 0 and len(lcmd.payload) == 5:
                        _w_write_iv(lw.space, lw.start, lw.end, int(lcmd.payload[2]))
                    elif lcmd.engine == Engine.DMA and lop == 4 and (lfl & 4) == 0 and (lfl & 128) == 0 and len(lcmd.payload) == 8:
                        _, _, ddr_w, sram_w, rb_w, rows_w, dp_w, sp_w = lcmd.payload
                        for r_w in range(int(rows_w)):
                            _w_write_iv(lw.space, int(sram_w) + r_w * int(sp_w), int(sram_w) + r_w * int(sp_w) + int(rb_w), int(ddr_w) + r_w * int(dp_w))
                    else:
                        for ws, we in _exact_write_intervals(lcmd, lw):
                            _w_write_iv(lw.space, ws, we, -1)
                    continue
                if lw.space not in ('X0', 'X1'):
                    continue
                for ws, we in _exact_write_intervals(lcmd, lw):
                    # Any overwrite of pending C_i32 before dequant is a fatal C3 violation!
                    for ck in list(pending_c_i32):
                        if ck[0] == lw.space and ck[1] < we and ws < ck[2]:
                            raise RuntimeError(
                                f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                f'pending C_i32 {ck} overwritten before dequant!'
                            )
                    # Kill overwritten live_sw entries
                    for sk in [k for k in live_sw if k[0] == lw.space and k[1] < we and ws < k[2]]:
                        del live_sw[sk]
                    # Kill overwritten live_a_i8 entries (and flag clobbered unconsumed W8A8_QUANT_A!)
                    for lk in [k for k in live_a_i8 if k[0] == lw.space and k[1] < we and ws < k[2]]:
                        prev_a = live_a_i8[lk]
                        if is_qa and prev_a['consumed'] == 0:
                            new_src = (lcmd.reads[0].space, lcmd.reads[0].start, lcmd.reads[0].end) if lcmd.reads else None
                            if new_src != prev_a['src_span']:
                                raise RuntimeError(
                                    f'W8A8 C3 invariant violated at p{lpi}:c{lci} ({lcmd.name}): '
                                    f'unconsumed a_i8 from {prev_a["qa_name"]} ({prev_a["src_span"]}) '
                                    f'clobbered by different source {new_src}!'
                                )
                        del live_a_i8[lk]

            # 3. Register NEW typed W8A8 producers
            if is_qa:
                aw = lcmd.writes[0]
                src_sp = (lcmd.reads[0].space, lcmd.reads[0].start, lcmd.reads[0].end) if lcmd.reads else None
                qa_sc: int | None = None
                if len(lcmd.payload) >= 10:
                    qa_ki = decode_op21_vpu_launch(lcmd.payload)
                    if imem_image is not None:
                        # design P1-04 + R3-P1-01: Exact monotone fixed-point scalar dataflow over the full
                        # VPU CFG (`LOOP_SET`/`LOOP_END`, arbitrary iterations `1..inf` & nested loops!).
                        # Lattice per SRF reg 0..15: UNSET | ('CONST', bits) | 'DYN' | ('SCALED', bits) < TOP.
                        spc = int(qa_ki['start_pc'])
                        nw = int(qa_ki['imem_words'])
                        if nw > 0 and all((spc + wi) in imem_model for wi in range(nw)):
                            prog_dec = [decode_vpu_hw_word(imem_model[spc + wi]) for wi in range(nw)]
                            _Q_UNSET = '__UNSET__'
                            _Q_DYN = '__DYN__'
                            _Q_TOP = '__TOP__'
                            _Q_CONFLICT = '__CONFLICT__'

                            def _jq_val(a: Any, b: Any) -> Any:
                                return a if a == b else _Q_TOP

                            def _jq_flat(a: Any, b: Any) -> Any:
                                return a if a == b else _Q_CONFLICT

                            def _jq_state(
                                s1: tuple[tuple[Any, ...], Any, tuple[Any, Any]] | None,
                                s2: tuple[tuple[Any, ...], Any, tuple[Any, Any]],
                            ) -> tuple[tuple[Any, ...], Any, tuple[Any, Any]]:
                                if s1 is None:
                                    return s2
                                return (
                                    tuple(_jq_val(a, b) for a, b in zip(s1[0], s2[0])),
                                    _jq_flat(s1[1], s2[1]),
                                    (_jq_flat(s1[2][0], s2[2][0]), _jq_flat(s1[2][1], s2[2][1])),
                                )

                            init_srf: list[Any] = [_Q_UNSET] * 16
                            if bool(lfl & OP21_FLAG_OVERRIDE_SCALARS):
                                if int(qa_ki['scalar0_f32_bits']) != 0:
                                    init_srf[0] = ('CONST', int(qa_ki['scalar0_f32_bits']))
                                if int(qa_ki['scalar1_f32_bits']) != 0:
                                    init_srf[1] = ('CONST', int(qa_ki['scalar1_f32_bits']))
                            qa_states: list[tuple[tuple[Any, ...], Any, tuple[Any, Any]] | None] = [None] * nw
                            qa_states[0] = (tuple(init_srf), _Q_UNSET, (_Q_UNSET, _Q_UNSET))
                            qa_wl: list[int] = [0]
                            qa_enq = [0] * nw
                            qa_enq[0] = 1
                            max_qa_enq = 64
                            valid_flow = True

                            def _qa_push(dst_pc: int, st: tuple[tuple[Any, ...], Any, tuple[Any, Any]]) -> bool:
                                if not (0 <= dst_pc < nw):
                                    return False
                                merged = _jq_state(qa_states[dst_pc], st)
                                if merged != qa_states[dst_pc]:
                                    qa_states[dst_pc] = merged
                                    qa_enq[dst_pc] += 1
                                    if qa_enq[dst_pc] > max_qa_enq:
                                        return False
                                    qa_wl.append(dst_pc)
                                return True

                            while qa_wl and valid_flow:
                                pc_q = qa_wl.pop(0)
                                st_q_in = qa_states[pc_q]
                                assert st_q_in is not None
                                srf_t, cfg_q, loop_q = st_q_in
                                dw = prog_dec[pc_q]
                                dop = int(dw['op'])
                                if dop == VPU_HW_OP_HALT:
                                    continue
                                elif dop == VPU_HW_OP_LOOP_SET:
                                    lvl_q = int(dw['rd'])
                                    rel_t = ((int(dw['imm']) >> 16) & 0xFF) - spc
                                    if lvl_q not in (0, 1) or not (0 <= rel_t < nw):
                                        valid_flow = False
                                        break
                                    nxt_lq = (rel_t, loop_q[1]) if lvl_q == 0 else (loop_q[0], rel_t)
                                    if not _qa_push(pc_q + 1, (srf_t, cfg_q, nxt_lq)):
                                        valid_flow = False
                                    continue
                                elif dop == VPU_HW_OP_LOOP_END:
                                    lvl_q = int(dw['rd'])
                                    if lvl_q not in (0, 1) or not isinstance(loop_q[lvl_q], int):
                                        valid_flow = False
                                        break
                                    exit_lq = (_Q_UNSET, loop_q[1]) if lvl_q == 0 else (loop_q[0], _Q_UNSET)
                                    if not _qa_push(loop_q[lvl_q], st_q_in) or not _qa_push(pc_q + 1, (srf_t, cfg_q, exit_lq)):
                                        valid_flow = False
                                    continue
                                elif dop == VPU_HW_OP_SMOVI:
                                    rd_q = int(dw['rd'])
                                    nxt_s = list(srf_t)
                                    if 0 <= rd_q < 16:
                                        nxt_s[rd_q] = ('CONST', int(dw['imm']))
                                    if not _qa_push(pc_q + 1, (tuple(nxt_s), cfg_q, loop_q)):
                                        valid_flow = False
                                    continue
                                elif dop == VPU_HW_OP_SMUL:
                                    # design R3-P1-01: Snapshot BOTH source values BEFORE writing `rd_q` (safe under rd==r0 / rd==r1 alias!).
                                    rd_q, r0_q, r1_q = int(dw['rd']), int(dw['rs0']), int(dw['rs1'])
                                    v0 = srf_t[r0_q] if 0 <= r0_q < 16 else _Q_TOP
                                    v1 = srf_t[r1_q] if 0 <= r1_q < 16 else _Q_TOP
                                    if isinstance(v0, tuple) and v0[0] == 'CONST' and isinstance(v1, tuple) and v1[0] == 'CONST':
                                        new_v: Any = ('CONST', _f32_to_u32(_u32_to_f32(v0[1]) * _u32_to_f32(v1[1])))
                                    elif v0 == _Q_DYN and isinstance(v1, tuple) and v1[0] == 'CONST':
                                        new_v = ('SCALED', v1[1])
                                    elif v1 == _Q_DYN and isinstance(v0, tuple) and v0[0] == 'CONST':
                                        new_v = ('SCALED', v0[1])
                                    else:
                                        new_v = _Q_TOP
                                    nxt_s = list(srf_t)
                                    if 0 <= rd_q < 16:
                                        nxt_s[rd_q] = new_v
                                    if not _qa_push(pc_q + 1, (tuple(nxt_s), cfg_q, loop_q)):
                                        valid_flow = False
                                    continue
                                elif dop == VPU_HW_OP_SSFU:
                                    rd_q = int(dw['rd'])
                                    nxt_s = list(srf_t)
                                    if 0 <= rd_q < 16:
                                        nxt_s[rd_q] = _Q_DYN if int(dw['subop']) == VPU_HW_SFU_RSQRT else _Q_TOP
                                    if not _qa_push(pc_q + 1, (tuple(nxt_s), cfg_q, loop_q)):
                                        valid_flow = False
                                    continue
                                elif dop in (
                                    VPU_HW_OP_SADD, VPU_HW_OP_SMAX,
                                    VPU_HW_OP_VRED_GET_SUM, VPU_HW_OP_VRED_GET_MAX, VPU_HW_OP_VEXT_S,
                                ):
                                    rd_q = int(dw['rd'])
                                    nxt_s = list(srf_t)
                                    if 0 <= rd_q < 16:
                                        nxt_s[rd_q] = _Q_TOP
                                    if not _qa_push(pc_q + 1, (tuple(nxt_s), cfg_q, loop_q)):
                                        valid_flow = False
                                    continue
                                elif dop == VPU_HW_OP_VST:
                                    # Quantizer microprograms must store INT8 exclusively via verified VCHAIN_VST_I8_PACKED!
                                    valid_flow = False
                                    break
                                elif dop == VPU_HW_OP_VCHAIN_CFG:
                                    imm_c = int(dw['imm'])
                                    cfg_k = (
                                        int(dw['rd']),
                                        int(dw['rs0']),
                                        int(dw['rs1']),
                                        (int(dw['rs2']) >> 2) & 0x3,
                                        (imm_c >> 3) & 0x7,
                                        (imm_c >> 6) & 0x7,
                                        int(dw['flags']) & 0x7,
                                        (imm_c >> 11) & 1,
                                        (imm_c >> 12) & 1,
                                        int(imem_model[spc + pc_q]),
                                    )
                                    if not _qa_push(pc_q + 1, (srf_t, cfg_k, loop_q)):
                                        valid_flow = False
                                    continue
                                else:
                                    if dop == VPU_HW_OP_VCHAIN_RUN and not isinstance(cfg_q, tuple):
                                        valid_flow = False
                                        break
                                    if not _qa_push(pc_q + 1, st_q_in):
                                        valid_flow = False
                                    continue

                            # Evaluate EVERY reachable `VCHAIN_RUN` at the converged fixed-point invariant state!
                            found_scales: set[int | None] = set()
                            if valid_flow:
                                for pc_q, st_q_in in enumerate(qa_states):
                                    if st_q_in is None:
                                        continue
                                    dw = prog_dec[pc_q]
                                    if int(dw['op']) != VPU_HW_OP_VCHAIN_RUN:
                                        continue
                                    srf_t, cfg_q, _ = st_q_in
                                    if not isinstance(cfg_q, tuple):
                                        valid_flow = False
                                        break
                                    sa_q, sb_q, sc_q, sink_q, s1s_q, s2s_q, cvt_q, s1n_q, s2n_q, _raw_c = cfg_q
                                    # design R4-P1-01: Reject ANY active VSTREAM store sink other than `VCHAIN_VST_I8_PACKED`!
                                    if sink_q == VCHAIN_VST_NONE:
                                        continue
                                    if sink_q != VCHAIN_VST_I8_PACKED:
                                        valid_flow = False
                                        break
                                    # design P1-04: Strictly whitelist complete single-scale quantizer topologies
                                    # (rejecting any second multiplier, negation, or non-I8_PACKED conversion!).
                                    sc_run: int | None = None
                                    if sc_q == VCHAIN_C_VF2I and cvt_q == VPU_HW_VF2I_I8_PACKED and s1n_q == 0 and s2n_q == 0:
                                        if sa_q == VCHAIN_A_MUL_SAUX and sb_q == VCHAIN_B_BYPASS:
                                            r_sx = (int(dw['imm']) >> 25) & 0xF
                                            vv = srf_t[r_sx]
                                            if isinstance(vv, tuple) and vv[0] in ('CONST', 'SCALED'):
                                                sc_run = int(vv[1])
                                        elif (
                                            sa_q == VCHAIN_A_MUL_SAUX
                                            and sb_q == VCHAIN_B_MUL_S1
                                            and s1s_q in (VCHAIN_S1_VLD1, VCHAIN_S1_VLD1_BF16)
                                        ):
                                            r_sx = (int(dw['imm']) >> 25) & 0xF
                                            vv = srf_t[r_sx]
                                            if isinstance(vv, tuple) and vv[0] == 'SCALED':
                                                sc_run = int(vv[1])
                                        elif (
                                            (sa_q in (VCHAIN_A_ACT, VCHAIN_A_BYPASS)
                                             or (sa_q == VCHAIN_A_MUL_SAUX
                                                 and srf_t[(int(dw['imm']) >> 25) & 15] == _Q_DYN))
                                            and sb_q == VCHAIN_B_MUL_S1
                                            and s1s_q == VCHAIN_S1_SRF
                                        ):
                                            vv = srf_t[int(dw['rs1'])] if 0 <= int(dw['rs1']) < 16 else _Q_TOP
                                            if isinstance(vv, tuple) and vv[0] == 'CONST':
                                                sc_run = int(vv[1])
                                        elif (
                                            sa_q in (VCHAIN_A_ADD, VCHAIN_A_MUL)
                                            and s1s_q in (VCHAIN_S1_VLD1, VCHAIN_S1_VLD1_BF16)
                                            and sb_q == VCHAIN_B_MUL_S2
                                            and s2s_q == VCHAIN_S2_SRF
                                        ):
                                            vv = srf_t[int(dw['rs2'])] if 0 <= int(dw['rs2']) < 16 else _Q_TOP
                                            if isinstance(vv, tuple) and vv[0] == 'CONST':
                                                sc_run = int(vv[1])
                                    found_scales.add(sc_run if (sc_run is not None and sc_run != 0) else None)
                            if valid_flow and len(found_scales) == 1:
                                qa_sc = next(iter(found_scales))
                    elif (not require_complete_contracts) and qa_ki['kernel_kind'] == 'ACT' and int(qa_ki['scalar0_f32_bits']) != 0:
                        qa_sc = int(qa_ki['scalar0_f32_bits'])
                live_a_i8[(aw.space, aw.start, aw.end)] = {
                    'src_span': src_sp,
                    'qa_name': lcmd.name,
                    'scale_bits': qa_sc,
                    'consumed': 0,
                }
            elif op4_4d_loads_live_i8:
                aw = lcmd.writes[0]
                src_sp = (lcmd.reads[0].space, lcmd.reads[0].start, lcmd.reads[0].end) if lcmd.reads else None
                live_a_i8[(aw.space, aw.start, aw.end)] = {
                    'src_span': src_sp,
                    'qa_name': lcmd.name,
                    'scale_bits': op4_4d_scale_bits,
                    'consumed': 0,
                }
            elif is_flat_op4_x:
                sw_w = lcmd.writes[0]
                live_sw[(sw_w.space, sw_w.start, sw_w.end)] = {
                    'ddr': int(lcmd.payload[2]) if len(lcmd.payload) >= 5 else -1,
                    'sw_name': lcmd.name,
                    'gen': (lpi, lci),
                    'consumed': 0,
                }
            elif is_op2_i8:
                cw = lcmd.writes[0]
                ct_reg = contracts.get((lpi, lcmd.name))
                if ct_reg is None:
                    ct_reg = contracts.get(lcmd.name)
                pending_c_i32[(cw.space, cw.start, cw.end)] = {
                    'pe_name': lcmd.name,
                    'contract': ct_reg,
                    'sw_snapshot': {
                        k: (v['ddr'], v['sw_name'], v['gen'])
                        for k, v in live_sw.items()
                        if v['consumed'] == 0
                    },
                }

    if expected_op2_i8_count is not None and op2_i8_seen != expected_op2_i8_count:
        raise RuntimeError(
            f'W8A8 C3 invariant violated: expected {expected_op2_i8_count} INT8 OP2s, saw {op2_i8_seen}'
        )
    if require_complete_contracts and expected_op2_i8_count is not None and len(consumed_ct_ids) != expected_op2_i8_count:
        raise RuntimeError(
            f'W8A8 C3 invariant violated: consumed {len(consumed_ct_ids)} unique contracts != expected {expected_op2_i8_count}'
        )
    if pending_c_i32:
        raise RuntimeError(
            f'W8A8 C3 invariant violated: {len(pending_c_i32)} INT32 C_i32 outputs never consumed by dequant: '
            f'{sorted(pending_c_i32.keys())[:4]}'
        )
    return True


def _interchange_multihead_adjacent_rope_pages(
    pages_seq: tuple[tuple[TileCommand, ...], ...],
    storage: Any,
) -> tuple[tuple[tuple[TileCommand, ...], ...], int]:
    """Generic multi-head adjacent-pair RoPE (`ROPE12`) loop-interchange pass.

    Transforms a contiguous group of `H >= 2` tiled packed `AdjacentLaunch` heads
    (`R >= 2` tokens x `D` cols, `pitch = H * 2 * D`, strided table `dma_rows`)
    into `R` per-token 3-word flat zero-drain `ROPE12` launches (`H` heads x `D` cols,
    `in_stride = out_stride = 2 * D`, `in1_bcast = True`) fed by a single flat
    contiguous `dma_transfer` (`R * 4 * D` bytes).

    Eliminates `(H - 1) * R` per-row `VS_DRAIN` stalls (`21 * (H - 1) * R` cycles)
    and replaces `R` strided table DMA bursts with 1 contiguous burst, while
    preserving exact bit-for-bit output and `r4.verify_schedule` provenance.
    Zero model specialization; strictly fail-closed on every alignment, aliasing,
    `flags[17]` endpoint, page-cap (`<= 240`), and forward-liveness invariant.
    """
    if not hasattr(storage, 'image'):
        return pages_seq, 0
    img = storage.image
    img_len = len(img)
    ddr_writes = [w for pg in pages_seq for c in pg for w in c.writes if w.space == 'DDR']

    def _iv_sub(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
        if hi <= lo or not ivs:
            return ivs
        out_s: list[tuple[int, int]] = []
        for a, b in ivs:
            if hi <= a or lo >= b:
                out_s.append((a, b))
            else:
                if a < lo:
                    out_s.append((a, lo))
                if hi < b:
                    out_s.append((hi, b))
        return out_s

    def _overlaps_any(ivs: list[tuple[int, int]], lo: int, hi: int) -> bool:
        return any(a < hi and lo < b for a, b in ivs)

    def _span_dead_after(
        pg_tail: list[TileCommand],
        later_pages: list[tuple[TileCommand, ...]],
        bank: str,
        lo: int,
        hi: int,
    ) -> bool:
        rem = [(lo, hi)]
        for ck in pg_tail:
            if not rem:
                return True
            if any(r.space == bank and _overlaps_any(rem, r.start, r.end) for r in ck.reads):
                return False
            for w in ck.writes:
                if w.space == bank:
                    for wlo, whi in _exact_must_write_intervals(ck, w):
                        rem = _iv_sub(rem, wlo, whi)
        for pg_n in later_pages:
            for ck in pg_n:
                if not rem:
                    return True
                if any(r.space == bank and _overlaps_any(rem, r.start, r.end) for r in ck.reads):
                    return False
                for w in ck.writes:
                    if w.space == bank:
                        for wlo, whi in _exact_must_write_intervals(ck, w):
                            rem = _iv_sub(rem, wlo, whi)
        return True

    out_pages = list(pages_seq)
    total_groups = 0

    # Process pages & groups in reverse order so multi-tile reuse on the same SRAM
    # bank compacts cleanly under conservative exact forward-deadness checking.
    for pi in range(len(out_pages) - 1, -1, -1):
        pg_cur = list(out_pages[pi])
        later_pages = out_pages[pi + 1:]
        i0 = len(pg_cur) - 1
        while i0 >= 0:
            c0 = pg_cur[i0]
            if (
                not isinstance(c0, r4.AdjacentLaunch)
                or not c0.packed
                or c0.broadcast
                or len(c0.constants) != 1
                or len(c0.reads) != 2
                or len(c0.writes) != 1
            ):
                i0 -= 1
                continue
            p0 = c0.payload
            if len(p0) != 13 or p0[0] != 11 or p0[1] not in (0, 1) or p0[8] != 0:
                i0 -= 1
                continue
            g = 'X1' if p0[1] else 'X0'
            rows = int(p0[2])
            cols = 2 * int(p0[3])
            x0, y0, cs0, cs0_b = int(p0[4]), int(p0[5]), int(p0[6]), int(p0[7])
            xs, ys, csp0, csp1 = int(p0[9]), int(p0[10]), int(p0[11]), int(p0[12])
            head_b = 2 * cols
            cs_row_b = 4 * cols
            if (
                rows < 2
                or cols < 32 or cols > 2048 or (cols % 32) != 0
                or cs0_b != cs0
                or not (xs == ys == csp0 == csp1)
                or xs < 2 * head_b or (xs % head_b) != 0
            ):
                i0 -= 1
                continue
            pitch = xs
            heads = pitch // head_b
            if (
                heads < 2 or heads > 65535
                or heads * (cols // 8) > 65535
                or (x0 % 64) != 0 or (y0 % 16) != 0 or (cs0 % 128) != 0 or (pitch % 64) != 0
                or i0 + heads > len(pg_cur)
                or (len(pg_cur) - heads + rows) > 240
            ):
                i0 -= 1
                continue
            group = pg_cur[i0 : i0 + heads]
            orig_cs_span = Span(g, cs0, cs0 + (rows - 1) * pitch + cs_row_b)
            ok_group = True
            for k, ck in enumerate(group):
                xk = x0 + k * head_b
                yk = y0 + k * head_b
                exp_p = (11, int(g == 'X1'), rows, cols // 2, xk, yk, cs0, cs0, 0, pitch, pitch, pitch, pitch)
                exp_r = (
                    Span(g, xk, xk + (rows - 1) * pitch + head_b),
                    orig_cs_span,
                )
                exp_w = (Span(g, yk, yk + (rows - 1) * pitch + head_b),)
                if (
                    not isinstance(ck, r4.AdjacentLaunch)
                    or not ck.packed
                    or ck.broadcast
                    or ck.constants != c0.constants
                    or ck.payload != exp_p
                    or ck.reads != exp_r
                    or ck.writes != exp_w
                ):
                    ok_group = False
                    break
            if not ok_group:
                i0 -= 1
                continue
            ddr_addr, raw_bytes = c0.constants[0]
            if (
                type(ddr_addr) is not int
                or type(raw_bytes) is not bytes
                or len(raw_bytes) != rows * cs_row_b
                or ddr_addr < 0 or ddr_addr + len(raw_bytes) > img_len
                or bytes(img[ddr_addr : ddr_addr + len(raw_bytes)]) != raw_bytes
                or any(w.start < ddr_addr + len(raw_bytes) and ddr_addr < w.end for w in ddr_writes)
            ):
                i0 -= 1
                continue
            full_x_end = x0 + rows * pitch
            full_y_end = y0 + rows * pitch
            cs_cmp_end = cs0 + rows * cs_row_b
            # Verify flags[17] FP32 endpoint headroom on last token + strict pairwise non-aliasing
            if (
                full_x_end + head_b > CAPACITY[g]
                or full_y_end + head_b > CAPACITY[g]
                or cs_cmp_end > CAPACITY[g]
                or (x0 < full_y_end and y0 < full_x_end)
                or (cs0 < full_y_end and y0 < cs_cmp_end)
                or (cs0 < full_x_end and x0 < cs_cmp_end)
            ):
                i0 -= 1
                continue
            # Locate exact sole producer `table_dma` before `i0` with zero intervening readers/writers
            idx_tbl: int | None = None
            for k in range(i0 - 1, -1, -1):
                ck = pg_cur[k]
                if any(w.space == g and w.start < orig_cs_span.end and orig_cs_span.start < w.end for w in ck.writes):
                    idx_tbl = k
                    break
                if any(r.space == g and r.start < orig_cs_span.end and orig_cs_span.start < r.end for r in ck.reads):
                    idx_tbl = None
                    break
            if idx_tbl is None:
                i0 -= 1
                continue
            c_tbl = pg_cur[idx_tbl]
            exp_tbl_p = (4, 2 if g == 'X0' else 3, ddr_addr, cs0, cs_row_b, rows, cs_row_b, pitch)
            exp_tbl_r = (Span('DDR', ddr_addr, ddr_addr + rows * cs_row_b),)
            if (
                c_tbl.engine != Engine.DMA
                or c_tbl.payload != exp_tbl_p
                or c_tbl.reads != exp_tbl_r
                or c_tbl.writes != (orig_cs_span,)
            ):
                i0 -= 1
                continue
            # Prove `orig_cs_span` is completely dead after `group[-1]` across rest of program
            if not _span_dead_after(pg_cur[i0 + heads :], later_pages, g, orig_cs_span.start, orig_cs_span.end):
                i0 -= 1
                continue

            group_names = {c.name for c in group}
            ext_after = tuple(dict.fromkeys(
                a for c in group for a in c.after if a not in group_names
            ))
            stem = c0.name[:-6] if c0.name.endswith('.head0') else c0.name
            other_names = {
                c.name for idx_o, c in enumerate(pg_cur) if not (i0 <= idx_o < i0 + heads)
            }
            if any(f'{stem}.tok{t}' in other_names for t in range(rows)):
                stem = f'{stem}_r{i0}'
                if any(f'{stem}.tok{t}' in other_names for t in range(rows)):
                    i0 -= 1
                    continue
            tok_names = tuple(f'{stem}.tok{t}' for t in range(rows))

            compact_tbl = TileCommand(
                name=c_tbl.name,
                engine=Engine.DMA,
                payload=(4, 2 if g == 'X0' else 3, ddr_addr, cs0, rows * cs_row_b),
                reads=exp_tbl_r,
                writes=(Span(g, cs0, cs_cmp_end),),
                after=c_tbl.after,
            )
            tok_cmds: list[TileCommand] = []
            for t in range(rows):
                tx = x0 + t * pitch
                ty = y0 + t * pitch
                tcs = cs0 + t * cs_row_b
                tddr = ddr_addr + t * cs_row_b
                tbytes = raw_bytes[t * cs_row_b : (t + 1) * cs_row_b]
                tok_cmds.append(r4.AdjacentLaunch(
                    name=tok_names[t],
                    engine=Engine.COMP,
                    payload=(11, int(g == 'X1'), heads, cols // 2, tx, ty, tcs, tcs, 0,
                             head_b, head_b, head_b, head_b),
                    reads=(Span(g, tx, tx + pitch), Span(g, tcs, tcs + cs_row_b)),
                    writes=(Span(g, ty, ty + pitch),),
                    after=ext_after,
                    packed=True,
                    broadcast=True,
                    constants=((tddr, tbytes),),
                ))

            pg_cand: list[TileCommand] = []
            for idx_c, orig_c in enumerate(pg_cur):
                if idx_c == idx_tbl:
                    pg_cand.append(compact_tbl)
                elif idx_c == i0:
                    pg_cand.extend(tok_cmds)
                elif i0 < idx_c < i0 + heads:
                    continue
                else:
                    if orig_c.after and any(a in group_names for a in orig_c.after):
                        new_aft: list[str] = []
                        for a in orig_c.after:
                            if a in group_names:
                                new_aft.extend(tok_names)
                            else:
                                new_aft.append(a)
                        na = tuple(dict.fromkeys(a for a in new_aft if a != orig_c.name))
                        pg_cand.append(replace(orig_c, after=na))
                    else:
                        pg_cand.append(orig_c)
            try:
                lower_engine_graph(pg_cand)
            except ValueError:
                i0 -= 1
                continue
            pg_cur = pg_cand
            total_groups += 1
            i0 -= 1
        out_pages[pi] = tuple(pg_cur)

    return tuple(out_pages), total_groups


def lower_and_schedule(
    pages: tuple[tuple[TileCommand, ...], ...] | list[tuple[TileCommand, ...]],
    storage: Any,
    *,
    live_out_ddr_spans: tuple[tuple[int, int], ...] | None = None,
    precision_mode: str = 'bf16',
    weight_quant: str = 'bf16',
    schedule_mode: str = 's5',
    page_limit: int = 256,
    v9_opt_level: int = 2,
    hybrid_cost_select: bool = False,
    strict_strip_legacy: bool = True,
    imem_depth: int = VPU_IMEM_DEPTH,
    use_vstream: bool = False,
    w8a8_tile_scale_a: dict[bytes, float] | None = None,
    block_page_bounds: Sequence[int] = (),
    hw_profile: str | None = 'opennpu_v1',
    r4_features: Sequence[str] = tuple(sorted(r4.FEATURES)),
    r4_empty_rows: str = 'zero',
    w8a8_fused_fp32_to_i8: bool = False,
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, Any]]:
    """Lower compiled pages to `hardware/v9p1` (`V9_STRIP_LEGACY=1`: `OP20+OP21` VPU +
    `OP2 flags[13:8]` Morph-PE + pure layout `OP18 packer`) and schedule with formal proof.

    `v9_opt_level`:
      - `0`: Unrolled=1x baseline, Morph-PE k_group=32
      - `1`: Software-pipelined 4x/2x VPU loop unrolling + Morph-PE k_group=64 + OP20 hoisting
      - `2`: Full Wave 7A-R default (`1` + silicon-calibrated scheduler)
    `w8a8_fused_fp32_to_i8` (design P1-01 explicit opt-in numerical-semantics policy):
      - `False` (default, fail-closed): preserves exact intermediate BF16 rounding before standalone `W8A8_QUANT_A`.
      - `True` (explicit opt-in for authorized W8A8 pipelines): fuses dead-intermediate
        `RMSNORM/identity-affine LAYERNORM/ACT/ELTWISE -> W8A8_QUANT_A` directly from FP32 VPU accumulators to INT8
        (eliminating intermediate FP32->BF16->FP32 double-rounding under W8A8 `cos >= 0.995` signoff).
    """
    if precision_mode not in ('bf16', 'w4_g32', 'int8'):
        raise ValueError(f'Unsupported matrix precision_mode {precision_mode!r}')
    eff_prec = 'w4_g32' if (weight_quant == 'w4_g32' and precision_mode == 'bf16') else precision_mode

    session = None
    if hw_profile == r4.PROFILE and use_vstream and eff_prec in ('bf16', 'int8'):
        session = r4.Session(hw_profile, r4_features, r4_empty_rows)
    cache = VPUIMEMCache(depth=int(imem_depth))
    morph_mode_counts: dict[str, int] = {nm: 0 for nm in MORPH_MODE_NAMES.values()}
    morph_kgroup_counts: dict[int, int] = {16: 0, 32: 0, 64: 0}
    vpu_kind_counts: dict[str, int] = {}
    vpu_unroll_counts: dict[int, int] = {1: 0, 2: 0, 4: 0}
    op2_upgraded = 0
    op2_m1_fold_count = 0
    op21_lowered = 0
    enable_m1_fold = (hw_profile == 'opennpu_v1')
    vstream_op21_count = 0
    vstream_fallback_op21_count = 0
    op18_pack_ops = 0
    legacy_math_comp_ops = 0
    dma_4d_count = 0
    op17_count = 0

    def _alloc_imem_blob(blob: bytes) -> int:
        # Allocate 64-byte aligned DDR space inside `GraphStorage` (`place`) or compatible arena
        if hasattr(storage, 'place'):
            return int(storage.place(blob))
        if hasattr(storage, 'allocate'):
            return int(storage.allocate(blob, alignment=16))
        if hasattr(storage, 'alloc'):
            return int(storage.alloc(blob, alignment=16))
        raise TypeError(f'Unsupported storage object for IMEM allocation: {type(storage)}')

    pages_seq = tuple(tuple(pg) for pg in pages)
    use_r6 = _default_r6_vpu()
    use_real_w8a8 = bool(eff_prec == 'int8' and use_vstream)

    def _w8a8_dq_flat_vecs(
        m_r: int, n_e: int, c_st: int, out_st: int, out_bf16: bool,
        has_s2: bool, s2_bcast: bool, s2_bf16: bool, s2_use_out: bool,
        preload_rb: bool,
    ) -> int | None:
        if (not use_r6) or m_r < 2 or n_e < 8 or (n_e % 8) != 0:
            return None
        if preload_rb and n_e > 4096:
            return None
        tot_v = m_r * (n_e // 8)
        if tot_v > 65535:
            return None
        if c_st != align(4 * n_e, 16):
            return None
        if out_st != align((2 if out_bf16 else 4) * n_e, 16):
            return None
        if has_s2 and (not s2_bcast):
            s2_st = out_st if s2_use_out else c_st
            if s2_st != align((2 if s2_bf16 else 4) * n_e, 16):
                return None
        if cache.depth < 128 and not (cache.next_free_pc + 16 < cache.depth and m_r >= 8):
            return None
        return tot_v
    sanitize_int8_bf16 = False
    real_w8a8_op2_plan: dict[tuple[int, int], dict[str, Any]] = {}
    real_w8a8_stats: dict[str, Any] = {
        'int8_contract': (
            'real_w8a8_symmetric_ptq_vstream_cvt8_fp32_out' if use_real_w8a8
            else ('legacy_v9p1_structural_only_requires_stream_for_real_w8a8' if eff_prec == 'int8' else 'bf16_or_w4')
        ),
        'w8a8_op2_converted': 0,
        'w8a8_op2_kept_bf16': 0,
        'w8a8_quant_a_emitted': 0,
        'w8a8_dequant_c_emitted': 0,
        'zero_bf16_prefix_reuse': True,
    }
    if use_vstream and v9_opt_level >= 2:
        # Wave 14: Exact backward dead-row trimming on `X0`/`X1` (`OP2` Morph-PE + row-wise COMP ops).
        # Legacy `CORE5` builders pad `rows` up to `align(rows, 8)` (e.g., `1 -> 8` on T=1 decode &
        # 1xC pooling/SE, `5 -> 8` or `25 -> 32` on sequence tails), whereas `v10` Morph-PE & VPU
        # accept arbitrary `rows >= 1`. Trimming provably-unread trailing rows unlocks `MODE1_4x64`
        # for `1 <= M <= 4`, eliminates 7x wasted VPU rows, and drops dead zero-padding `OP4` tails!
        def _iv_merge(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            if len(ivs) <= 1:
                return ivs
            ivs.sort()
            out_m: list[tuple[int, int]] = [ivs[0]]
            for a, b in ivs[1:]:
                if a <= out_m[-1][1]:
                    if b > out_m[-1][1]:
                        out_m[-1] = (out_m[-1][0], b)
                else:
                    out_m.append((a, b))
            return out_m

        def _iv_add(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
            if hi <= lo:
                return ivs
            ivs.append((lo, hi))
            return _iv_merge(ivs)

        def _iv_sub(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
            if hi <= lo or not ivs:
                return ivs
            out_s: list[tuple[int, int]] = []
            for a, b in ivs:
                if hi <= a or lo >= b:
                    out_s.append((a, b))
                else:
                    if a < lo:
                        out_s.append((a, lo))
                    if hi < b:
                        out_s.append((hi, b))
            return out_s

        def _iv_overlaps(ivs: list[tuple[int, int]], lo: int, hi: int) -> bool:
            return any(a < hi and lo < b for a, b in ivs)

        _ROW_INDEP_COMP = frozenset(('RMSNORM', 'LAYERNORM', 'SWIGLU', 'SOFTMAX', 'ACT', 'ELTWISE', 'FUSED_AFFINE'))

        def _exact_semantic_x_reads(cmd_r: TileCommand) -> list[tuple[str, int, int]]:
            """Return exact active semantic X-bank read byte intervals (symmetric with `_exact_must_write_intervals`).
            Row-wise VPU ops mask lanes `>= cols`, so unused alignment-tail bytes `[cols*el_b..stride)` are not
            semantically read; flat DMA stores (e.g. `st_all48`) retain their full `[start, end)` span."""
            pr = cmd_r.payload
            opr = pr[0] if pr else -1
            if (
                cmd_r.engine == Engine.PE and opr == OP_MORPH_PE_GEMM and len(pr) >= 8
                and len(cmd_r.reads) == 2 and cmd_r.reads[0].space in ('X0', 'X1')
                and cmd_r.reads[1].space in ('W0', 'W1') and (pr[1] & (1 << 10)) == 0
            ):
                mr_r = int(pr[2]) & 0xFFFF
                kd_r = int(pr[3])
                a0_r = int(pr[4])
                return [(cmd_r.reads[0].space, a0_r, a0_r + mr_r * 2 * kd_r)]
            if cmd_r.engine == Engine.COMP:
                sp_r = _parse_comp_to_vpu_spec(cmd_r)
                if sp_r is not None and sp_r['kernel_kind'] in _ROW_INDEP_COMP and len(sp_r['reads']) == len(cmd_r.reads):
                    mr_r = int(sp_r['rows'])
                    nc_r = int(sp_r['cols'])
                    r1_st_r = (
                        0 if (sp_r['in1_bcast'] or sp_r['scalar_lane'] is not None)
                        else (int(sp_r['in1_stride']) if sp_r['in1_stride'] else (int(sp_r['out_stride']) if sp_r['in1_use_out_stride'] else int(sp_r['in_stride'])))
                    )
                    r2_st_r = (
                        0 if sp_r['in2_bcast']
                        else (int(sp_r['in2_stride']) if sp_r['in2_stride'] else (int(sp_r['out_stride']) if sp_r['in2_use_out_stride'] else int(sp_r['in_stride'])))
                    )
                    r_sts = (int(sp_r['in_stride']), r1_st_r, r2_st_r)
                    r_bfs = (bool(sp_r['bf16_in']), bool(sp_r['bf16_in1']), bool(sp_r['bf16_in2']))
                    is_true_u8_mask_r = bool(sp_r['has_mask']) and sp_r['kernel_kind'] in ('SOFTMAX', 'FUSED_PRE_SOFTMAX')
                    out_r: list[tuple[str, int, int]] = []
                    # Iterate `sp_r['reads']` (NOT raw `cmd_r.reads`!) because `_parse_comp_to_vpu_spec`
                    # swaps `(reads[1], reads[0])` alongside `in_stride/in1_stride` and `bf16_in/bf16_in1`
                    # on mixed-precision `OP13` (`in_stride == out_stride != b_stride`) (#677)!
                    for ridx_r, rsp_r in enumerate(sp_r['reads']):
                        if rsp_r.space not in ('X0', 'X1'):
                            continue
                        if ridx_r >= 3 or (ridx_r == 1 and sp_r['scalar_lane'] is not None):
                            out_r.append((rsp_r.space, rsp_r.start, rsp_r.end))
                            continue
                        rst_r = r_sts[ridx_r]
                        elb_r = 1 if (ridx_r == 1 and is_true_u8_mask_r) else (2 if r_bfs[ridx_r] else 4)
                        act_w = elb_r * nc_r
                        if rst_r <= 0:
                            out_r.append((rsp_r.space, rsp_r.start, min(rsp_r.end, rsp_r.start + act_w)))
                        elif rst_r == act_w:
                            out_r.append((rsp_r.space, rsp_r.start, min(rsp_r.end, rsp_r.start + mr_r * act_w)))
                        elif rst_r > act_w:
                            for ri_r in range(mr_r):
                                lo_r = rsp_r.start + ri_r * rst_r
                                out_r.append((rsp_r.space, lo_r, min(rsp_r.end, lo_r + act_w)))
                        else:
                            out_r.append((rsp_r.space, rsp_r.start, rsp_r.end))
                    return out_r
            if (
                cmd_r.engine == Engine.DMA and opr == 5 and len(pr) == 8
                and len(cmd_r.reads) == 1 and cmd_r.reads[0].space in ('X0', 'X1')
            ):
                sbk_r = cmd_r.reads[0].space
                s0_r, srb_r, sr_r, sp_r2 = int(pr[3]), int(pr[4]), int(pr[5]), int(pr[7])
                return [(sbk_r, s0_r + ri_r * sp_r2, s0_r + ri_r * sp_r2 + srb_r) for ri_r in range(sr_r)]
            return [(rt.space, rt.start, rt.end) for rt in cmd_r.reads if rt.space in ('X0', 'X1')]

        # Compute exact-kill (`_exact_must_write_intervals`) / exact-semantic-read cross-page SRAM live-out intervals
        # (design P1-06: never assumes aligned tail padding bytes are overwritten!).
        _pg_live_out: list[dict[str, list[tuple[int, int]]]] = [{'X0': [], 'X1': []} for _ in pages_seq]
        _run_live: dict[str, list[tuple[int, int]]] = {'X0': [], 'X1': []}
        for _pi_b in range(len(pages_seq) - 1, -1, -1):
            _pg_live_out[_pi_b] = {'X0': list(_run_live['X0']), 'X1': list(_run_live['X1'])}
            for _c_b in reversed(pages_seq[_pi_b]):
                for _wb in _c_b.writes:
                    if _wb.space in ('X0', 'X1'):
                        for _klo, _khi in _exact_must_write_intervals(_c_b, _wb):
                            _run_live[_wb.space] = _iv_sub(_run_live[_wb.space], _klo, _khi)
                for _gbk, _glo, _ghi in _exact_semantic_x_reads(_c_b):
                    _run_live[_gbk] = _iv_add(_run_live[_gbk], _glo, _ghi)

        _trimmed_pages: list[tuple[TileCommand, ...]] = []
        for _pi_t, _pg_t in enumerate(pages_seq):
            _after_refs = {a for _c_a in _pg_t for a in _c_a.after}
            _lx: dict[str, list[tuple[int, int]]] = {
                'X0': list(_pg_live_out[_pi_t]['X0']),
                'X1': list(_pg_live_out[_pi_t]['X1']),
            }
            _rev_out: list[TileCommand] = []
            _any_trimmed = False
            for _c_t in reversed(_pg_t):
                _p_t = _c_t.payload
                _op_t = _p_t[0] if _p_t else -1
                # Drop 100% dead flat OP4 -> X0/X1 zero-padding tail loads
                if (
                    _c_t.engine == Engine.DMA and _op_t == 4
                    and (_p_t[1] & 132) == 0 and len(_p_t) == 5
                    and len(_c_t.writes) == 1 and _c_t.writes[0].space in ('X0', 'X1')
                    and _c_t.name not in _after_refs
                ):
                    _wt = _c_t.writes[0]
                    if not _iv_overlaps(_lx[_wt.space], _wt.start, _wt.end):
                        _any_trimmed = True
                        continue
                    for _klo, _khi in _exact_must_write_intervals(_c_t, _wt):
                        _lx[_wt.space] = _iv_sub(_lx[_wt.space], _klo, _khi)
                    _rev_out.append(_c_t)
                    continue

                # Try exact dead-row trimming on strict 2-operand `(X, W)` OP2 (PE) or row-wise COMP
                _cur_cmd = _c_t
                if (
                    _c_t.engine == Engine.PE and _op_t == OP_MORPH_PE_GEMM and len(_p_t) >= 8
                    and len(_c_t.reads) == 2 and len(_c_t.writes) == 1
                    and _c_t.reads[0].space in ('X0', 'X1') and _c_t.reads[1].space in ('W0', 'W1')
                    and _c_t.writes[0].space in ('X0', 'X1')
                    and (_p_t[1] & (1 << 10)) == 0
                ):
                    _mr = int(_p_t[2]) & 0xFFFF
                    _nc = (int(_p_t[2]) >> 16) & 0xFFFF
                    _kd = int(_p_t[3])
                    _a0 = int(_p_t[4])
                    _c0 = int(_p_t[6])
                    _cs = int(_p_t[7])
                    _bfo = bool(_p_t[1] & OP2_FLAG_BF16_OUT)
                    _crb_act = (2 if _bfo else 4) * _nc
                    _crb = align(_crb_act, 16)
                    _abk, _cbk = _c_t.reads[0].space, _c_t.writes[0].space
                    if _mr > 1 and _cs >= _crb and _c0 == _c_t.writes[0].start and _a0 == _c_t.reads[0].start:
                        _max_r = -1
                        for _ri in range(_mr - 1, -1, -1):
                            if _iv_overlaps(_lx[_cbk], _c0 + _ri * _cs, _c0 + _ri * _cs + _crb_act):
                                _max_r = _ri
                                break
                        _nr = (_max_r + 1) if _max_r >= 0 else _mr
                        if 1 <= _nr < _mr:
                            _np = list(_p_t)
                            _np[2] = (_nc << 16) | _nr
                            _na_end = _a0 + _nr * 2 * _kd
                            _nc_end = _c0 + (_nr - 1) * _cs + _crb
                            if _na_end <= _c_t.reads[0].end and _nc_end <= _c_t.writes[0].end:
                                _cur_cmd = replace(
                                    _c_t,
                                    payload=tuple(_np),
                                    reads=(Span(_abk, _a0, _na_end), _c_t.reads[1]),
                                    writes=(Span(_cbk, _c0, _nc_end),),
                                )
                                _any_trimmed = True
                elif _c_t.engine == Engine.COMP:
                    _sp_t = _parse_comp_to_vpu_spec(_c_t)
                    if (
                        _sp_t is not None
                        and _sp_t['kernel_kind'] in _ROW_INDEP_COMP
                        and len(_c_t.writes) == 1
                        and _c_t.writes[0].space in ('X0', 'X1')
                    ):
                        _mr = int(_sp_t['rows'])
                        _nc = int(_sp_t['cols'])
                        _os = int(_sp_t['out_stride'])
                        _ob = _c_t.writes[0].start
                        _obk = _c_t.writes[0].space
                        _orb_act = (2 if _sp_t['bf16_out'] else 4) * _nc
                        _orb = align(_orb_act, 16)
                        if _mr > 1 and _os >= _orb:
                            _max_r = -1
                            for _ri in range(_mr - 1, -1, -1):
                                if _iv_overlaps(_lx[_obk], _ob + _ri * _os, _ob + _ri * _os + _orb_act):
                                    _max_r = _ri
                                    break
                            _nr = (_max_r + 1) if _max_r >= 0 else _mr
                            if 1 <= _nr < _mr and len(_sp_t['reads']) == len(_c_t.reads):
                                _is_swapped_2 = (
                                    len(_c_t.reads) == 2
                                    and _sp_t['reads'] != _c_t.reads
                                    and _sp_t['reads'] == (_c_t.reads[1], _c_t.reads[0])
                                )
                                _trim_ok = (_sp_t['reads'] == _c_t.reads) or _is_swapped_2
                                _new_reads_sp: list[Span] = []
                                _r1_st_t = (
                                    0 if (_sp_t['in1_bcast'] or _sp_t['scalar_lane'] is not None)
                                    else (int(_sp_t['in1_stride']) if _sp_t['in1_stride'] else (int(_sp_t['out_stride']) if _sp_t['in1_use_out_stride'] else int(_sp_t['in_stride'])))
                                )
                                _r2_st_t = (
                                    0 if _sp_t['in2_bcast']
                                    else (int(_sp_t['in2_stride']) if _sp_t['in2_stride'] else (int(_sp_t['out_stride']) if _sp_t['in2_use_out_stride'] else int(_sp_t['in_stride'])))
                                )
                                _r_strides = (int(_sp_t['in_stride']), _r1_st_t, _r2_st_t)
                                _r_bf16 = (bool(_sp_t['bf16_in']), bool(_sp_t['bf16_in1']), bool(_sp_t['bf16_in2']))
                                _is_true_u8_t = bool(_sp_t['has_mask']) and _sp_t['kernel_kind'] in ('SOFTMAX', 'FUSED_PRE_SOFTMAX')
                                if _trim_ok:
                                    for _ridx, _rsp in enumerate(_sp_t['reads']):
                                        _rst = _r_strides[_ridx] if _ridx < 3 else 0
                                        if _rst <= 0 or _rsp.space not in ('X0', 'X1'):
                                            _new_reads_sp.append(_rsp)
                                            continue
                                        _el_b = 1 if (_ridx == 1 and _is_true_u8_t) else (2 if _r_bf16[_ridx] else 4)
                                        _rrb = align(_el_b * _nc, 16)
                                        _nre = _rsp.start + (_nr - 1) * _rst + _rrb
                                        if _nre > _rsp.end:
                                            _trim_ok = False
                                            break
                                        _new_reads_sp.append(Span(_rsp.space, _rsp.start, _nre))
                                _new_reads_l = [_new_reads_sp[1], _new_reads_sp[0]] if (_trim_ok and _is_swapped_2) else _new_reads_sp
                                _nwe = _ob + (_nr - 1) * _os + _orb
                                if _trim_ok and _nwe <= _c_t.writes[0].end:
                                    _np = list(_p_t)
                                    _np[2] = _nr
                                    _cur_cmd = replace(
                                        _c_t,
                                        payload=tuple(_np),
                                        reads=tuple(_new_reads_l),
                                        writes=(Span(_obk, _ob, _nwe),),
                                    )
                                    _any_trimmed = True

                # Exact must-write kill (`_exact_must_write_intervals`) & symmetric semantic-read gen on `_lx`
                for _wk in _cur_cmd.writes:
                    if _wk.space in ('X0', 'X1'):
                        for _klo, _khi in _exact_must_write_intervals(_cur_cmd, _wk):
                            _lx[_wk.space] = _iv_sub(_lx[_wk.space], _klo, _khi)
                for _gbk, _glo, _ghi in _exact_semantic_x_reads(_cur_cmd):
                    _lx[_gbk] = _iv_add(_lx[_gbk], _glo, _ghi)
                _rev_out.append(_cur_cmd)
            if not _any_trimmed:
                _trimmed_pages.append(_pg_t)
                continue
            _pg_tr = list(reversed(_rev_out))
            try:
                lower_engine_graph(_pg_tr)
                _trimmed_pages.append(tuple(_pg_tr))
            except ValueError:
                _trimmed_pages.append(_pg_t)
        pages_seq = tuple(_trimmed_pages)

        # Wave 14 (design P0-01 fix): Coalesce contiguous horizontal `OP14` (`ACT`) column slices
        # ONE merge at a time, rebuilding the effective command list after EVERY merge so intervening
        # dependency & memory-conflict checks NEVER skip an already-anchored replacement command!
        def _is_coal_op14(c: TileCommand) -> bool:
            if c.engine != Engine.COMP or not c.payload or c.payload[0] != 14 or len(c.payload) < 9:
                return False
            if len(c.reads) != 1 or len(c.writes) != 1:
                return False
            fl = int(c.payload[1])
            md = (fl >> 2) & 0x7
            r, col, x_a, y_a, xs, ys = (
                int(c.payload[2]), int(c.payload[3]), int(c.payload[4]),
                int(c.payload[6]), int(c.payload[7]), int(c.payload[8]),
            )
            return (
                md in (0, 1, 2, 3, 4, 5)
                and r >= 1 and col >= 8 and (col % 8) == 0
                and (xs % 16) == 0 and (ys % 16) == 0
                and (x_a % 16) == 0 and (y_a % 16) == 0
            )

        coal_pages: list[tuple[TileCommand, ...]] = []
        for pg in pages_seq:
            pg_cur = list(pg)
            while True:
                did_step = False
                for i14 in range(len(pg_cur)):
                    if not _is_coal_op14(pg_cur[i14]):
                        continue
                    c0 = pg_cur[i14]
                    fl0 = int(c0.payload[1])
                    md0 = (fl0 >> 2) & 0x7
                    grp0 = 'X1' if (fl0 & 1) else 'X0'
                    r0, col0, x0, y0, xs0, ys0 = (
                        int(c0.payload[2]), int(c0.payload[3]), int(c0.payload[4]),
                        int(c0.payload[6]), int(c0.payload[7]), int(c0.payload[8]),
                    )
                    in_el0 = 2 if (md0 == 3 or (fl0 & 32)) else 4
                    out_el0 = 2 if (fl0 & 2) else 4
                    full_x_hi = x0 + (r0 - 1) * xs0 + xs0
                    full_y_hi = y0 + (r0 - 1) * ys0 + ys0
                    chain14 = [i14]
                    cum_c = col0
                    for j14 in range(i14 + 1, len(pg_cur)):
                        cj = pg_cur[j14]
                        if (
                            _is_coal_op14(cj)
                            and int(cj.payload[1]) == fl0
                            and int(cj.payload[2]) == r0
                            and int(cj.payload[7]) == xs0
                            and int(cj.payload[8]) == ys0
                            and int(cj.payload[4]) == x0 + cum_c * in_el0
                            and int(cj.payload[6]) == y0 + cum_c * out_el0
                        ):
                            nxt_c = cum_c + int(cj.payload[3])
                            if (
                                nxt_c <= 65535
                                and align(in_el0 * nxt_c, 16) <= xs0
                                and align(out_el0 * nxt_c, 16) <= ys0
                            ):
                                chain14.append(j14)
                                cum_c = nxt_c
                                continue
                        # Stop scan if any intervening command touches the full row-strided input/output buffer
                        if any(
                            s.space == grp0 and (
                                (s.start < full_x_hi and x0 < s.end)
                                or (s.start < full_y_hi and y0 < s.end)
                            )
                            for s in (*cj.reads, *cj.writes)
                        ):
                            break
                    if len(chain14) < 2:
                        continue
                    src_m = Span(grp0, x0, x0 + (r0 - 1) * xs0 + align(in_el0 * cum_c, 16))
                    dst_m = Span(grp0, y0, y0 + (r0 - 1) * ys0 + align(out_el0 * cum_c, 16))
                    if (
                        src_m.end > CAPACITY[grp0]
                        or dst_m.end > CAPACITY[grp0]
                        or (src_m.start < dst_m.end and dst_m.start < src_m.end)
                    ):
                        continue
                    chain_set = set(chain14)
                    chain_names = {pg_cur[k].name for k in chain14}
                    inter_idxs = [u for u in range(chain14[0] + 1, chain14[-1]) if u not in chain_set]
                    inter_names = {pg_cur[u].name for u in inter_idxs}
                    # Exact symmetric conflict check against ALL intervening effective commands in `pg_cur`
                    inter_conflicts_mem = any(
                        any(w.space == grp0 and w.start < src_m.end and src_m.start < w.end for w in pg_cur[u].writes)
                        or any(s.space == grp0 and s.start < dst_m.end and dst_m.start < s.end for s in (*pg_cur[u].reads, *pg_cur[u].writes))
                        for u in inter_idxs
                    )
                    if inter_conflicts_mem:
                        continue
                    chain_aft_inter = any(a in inter_names for k in chain14[1:] for a in pg_cur[k].after)
                    inter_aft_chain = any(
                        a in chain_names
                        for u in inter_idxs
                        for a in pg_cur[u].after
                    )
                    if chain_aft_inter and inter_aft_chain:
                        continue
                    anchor14 = chain14[-1] if chain_aft_inter else chain14[0]
                    anc_name = pg_cur[anchor14].name
                    merged_aft = tuple(dict.fromkeys(
                        a for k in chain14 for a in pg_cur[k].after
                        if a not in chain_names and a != anc_name
                    ))
                    merged_cmd = TileCommand(
                        name=anc_name,
                        engine=Engine.COMP,
                        payload=(14, fl0, r0, cum_c, x0, 0, y0, xs0, ys0),
                        reads=(src_m,),
                        writes=(dst_m,),
                        after=merged_aft,
                    )
                    pg_cand: list[TileCommand] = []
                    for idx14, orig_c in enumerate(pg_cur):
                        if idx14 == anchor14:
                            pg_cand.append(merged_cmd)
                        elif idx14 in chain_set:
                            continue
                        else:
                            if orig_c.after and any(a in chain_names for a in orig_c.after):
                                na = tuple(dict.fromkeys(
                                    (anc_name if a in chain_names else a)
                                    for a in orig_c.after
                                    if (anc_name if a in chain_names else a) != orig_c.name
                                ))
                                pg_cand.append(replace(orig_c, after=na))
                            else:
                                pg_cand.append(orig_c)
                    try:
                        lower_engine_graph(pg_cand)
                    except ValueError:
                        continue
                    pg_cur = pg_cand
                    did_step = True
                    break
                if not did_step:
                    break
            coal_pages.append(tuple(pg_cur))
        pages_seq = tuple(coal_pages)

        if session is not None and 'rope12' in session.features:
            pages_seq, _rope_interchanged = _interchange_multihead_adjacent_rope_pages(
                pages_seq, storage,
            )

    if use_real_w8a8 and v9_opt_level >= 2:
        # Wave 14: Canonicalize independent `(OP2_up, OP2_gate)` pairs feeding `SWIGLU(gate, up)` so
        # `OP2_gate` precedes `OP2_up` whenever hazard-free — unlocks 100% 2-pass `DEQ_gate+SILU` +
        # `DEQ_up*silu_gate` fusion (0 standalone `SWIGLU` or `ELTWISE MUL` passes!).
        def _cmd_conflicts(a: TileCommand, b: TileCommand) -> bool:
            if a.name in b.after or b.name in a.after:
                return True
            for wa in a.writes:
                for sb in (*b.reads, *b.writes):
                    if wa.space == sb.space and wa.start < sb.end and sb.start < wa.end:
                        return True
            for wb in b.writes:
                for ra in a.reads:
                    if wb.space == ra.space and wb.start < ra.end and ra.start < wb.end:
                        return True
            return False

        canon_pages: list[tuple[TileCommand, ...]] = []
        for pg in pages_seq:
            pg_l = list(pg)
            for ci, c_sw in enumerate(pg_l):
                sp_sw = _parse_comp_to_vpu_spec(c_sw)
                if sp_sw is None or sp_sw['kernel_kind'] != 'SWIGLU' or len(sp_sw['reads']) != 2:
                    continue
                g_sp, u_sp = sp_sw['reads'][0], sp_sw['reads'][1]
                i_gate = i_up = None
                for k in range(ci - 1, -1, -1):
                    ck = pg_l[k]
                    if i_gate is None and any(w.space == g_sp.space and w.start < g_sp.end and g_sp.start < w.end for w in ck.writes):
                        if ck.engine == Engine.PE and ck.payload and ck.payload[0] == OP_MORPH_PE_GEMM and len(ck.writes) == 1 and ck.writes[0] == g_sp:
                            i_gate = k
                        else:
                            i_gate = -1
                    if i_up is None and any(w.space == u_sp.space and w.start < u_sp.end and u_sp.start < w.end for w in ck.writes):
                        if ck.engine == Engine.PE and ck.payload and ck.payload[0] == OP_MORPH_PE_GEMM and len(ck.writes) == 1 and ck.writes[0] == u_sp:
                            i_up = k
                        else:
                            i_up = -1
                    if i_gate is not None and i_up is not None:
                        break
                if i_up is not None and i_gate is not None and 0 <= i_up < i_gate:
                    c_up, c_gate = pg_l[i_up], pg_l[i_gate]
                    if (
                        not _cmd_conflicts(c_up, c_gate)
                        and not any(_cmd_conflicts(c_up, pg_l[m]) for m in range(i_up + 1, i_gate))
                        and not any(_cmd_conflicts(pg_l[m], c_gate) for m in range(i_up + 1, i_gate))
                    ):
                        pg_l[i_up], pg_l[i_gate] = c_gate, c_up
            try:
                lower_engine_graph(pg_l)
                canon_pages.append(tuple(pg_l))
            except ValueError:
                canon_pages.append(pg)
        pages_seq = tuple(canon_pages)

    if use_real_w8a8:
        # Wave 12A C3: 100% REAL End-to-End W8A8 INT8 (NEVER reuses BF16 weight prefix, NEVER skips
        # A-quant or C-dequant, NEVER emits ±16 sanitize hacks, fail-closed to BF16 if uncalibrated!)
        packed_op4_map, real_w8a8_op2_plan, int8_w_pack_stats, real_w8a8_stats = _plan_real_w8a8_int8(
            pages_seq, storage, _alloc_imem_blob, w8a8_tile_scale_a,
        )
        packed_split_b_tail = {
            k: int(v['b_tail_packed']) for k, v in real_w8a8_op2_plan.items() if v.get('b_tail_packed') is not None
        }
    elif eff_prec == 'int8':
        for _pg in pages_seq:
            for _c in _pg:
                if _c.engine == Engine.PE and _c.payload and _c.payload[0] == OP_MORPH_PE_GEMM:
                    _is_w4 = bool(_c.payload[1] & 16)
                    _n_cols = (_c.payload[2] >> 16) & 0xFFFF
                    _k_dim = _c.payload[3]
                    _can_i8 = (
                        (not _is_w4)
                        and ((_c.payload[1] & OP2_FLAG_BF16_OUT) == 0)
                        and (_c.payload[7] >= 4 * _n_cols)
                        and (_n_cols % 32 == 0)
                        and (_k_dim >= 32)
                        and (_k_dim % 32 == 0)
                    )
                    if not _can_i8:
                        sanitize_int8_bf16 = True
                        break
            if sanitize_int8_bf16:
                break
        packed_op4_map, packed_split_b_tail, int8_w_pack_stats = _plan_int8_weight_dma_packing(
            pages_seq, storage, _alloc_imem_blob,
        )
    else:
        packed_op4_map = {}
        packed_split_b_tail = {}
        int8_w_pack_stats = {
            'int8_w_dma_packed_full_ops': 0,
            'int8_w_dma_packed_split_ops': 0,
            'int8_w_dma_bytes_saved': 0,
            'int8_w_dma_orig_bytes': 0,
            'int8_w_dma_reduction_pct': 0.0,
        }
    stream_softmax = (hw_profile == 'opennpu_v1' and use_vstream and not sanitize_int8_bf16
                      and r4_empty_rows == 'zero' and 'sm11' in r4_features)
    if v9_opt_level >= 2:
        keep_rc = bool(session is not None and 'rms_chain' in session.features)
        fused_at_j, removed_i, vpu_fusion_counts = _plan_page_vpu_fusions(
            pages_seq, keep_rms_chain=keep_rc, use_vstream=use_vstream, stream_softmax=stream_softmax,
        )
    else:
        fused_at_j = [{} for _ in pages_seq]
        removed_i = [set() for _ in pages_seq]
        vpu_fusion_counts = {}

    # Wave 13 ROI #1 + design P1-02: Exact static DDR provenance analysis for LayerNorm constant-parameter
    # algebraic folding (`gamma == 1.0` -> bit 1, `beta == 0.0` -> bit 0) AND static `gamma` range proof
    # (`gamma == 0` or `2^-16 <= |gamma| <= 2^16`) gating `LN-2Pass-RealGB` against intermediate FP32 overflow.
    # Fail-closed whenever parameters are dynamic, mutated, non-finite, or out of proven safe exponent range.
    ln_const_submode: dict[tuple[int, int], int] = {}
    ln_r6_safe_gamma: set[tuple[int, int]] = set()
    if use_vstream and v9_opt_level >= 2 and hasattr(storage, 'image'):
        _img_bytes = storage.image
        _ddr_written: list[tuple[int, int]] = []
        for _pg in pages_seq:
            for _c in _pg:
                for _w in _c.writes:
                    if _w.space == 'DDR':
                        _ddr_written.append((_w.start, _w.end))
        # Track active static flat OP4->X0/X1 definitions across the program
        _static_x_defs: dict[str, list[tuple[int, int, int]]] = {'X0': [], 'X1': []}

        def static_operand(span, size, dtype):
            for start, end, ddr in _static_x_defs.get(span.space, ()):
                if start <= span.start and span.start + size <= min(end, span.end):
                    offset = ddr + span.start - start
                    if offset + size <= len(_img_bytes):
                        return np.frombuffer(_img_bytes[offset:offset + size], dtype=dtype)
            return None

        for _pi, _pg in enumerate(pages_seq):
            for _ci, _c in enumerate(_pg):
                _op = _c.payload[0] if _c.payload else -1
                if (
                    _c.engine == Engine.COMP
                    and _op == 16
                    and len(_c.payload) >= 11
                    and (_c.payload[1] & 4) == 0
                    and len(_c.reads) == 3
                ):
                    _cols = int(_c.payload[3])
                    _need_b = 4 * _cols
                    _g_sp, _b_sp = _c.reads[1], _c.reads[2]
                    if _g_sp.space in ('X0', 'X1') and _b_sp.space in ('X0', 'X1') and _cols <= 2048:
                        _g_u32 = static_operand(_g_sp, _need_b, '<u4')
                        _b_u32 = static_operand(_b_sp, _need_b, '<u4')
                        _sm = 0
                        if _b_u32 is not None and bool(np.all((_b_u32 & np.uint32(0x7FFFFFFF)) == np.uint32(0))):
                            _sm |= 1
                        if _g_u32 is not None and bool(np.all(_g_u32 == np.uint32(0x3F800000))):
                            _sm |= 2
                        if _sm:
                            ln_const_submode[(_pi, _ci)] = _sm
                        elif _g_u32 is not None:
                            _g_f32 = _g_u32.view('<f4')
                            _g_abs = np.abs(_g_f32)
                            if bool(np.all(
                                np.isfinite(_g_f32)
                                & ((_g_f32 == np.float32(0.0)) | ((_g_abs >= np.float32(2.0**-16)) & (_g_abs <= np.float32(2.0**16))))
                            )):
                                ln_r6_safe_gamma.add((_pi, _ci))
                # Wave 13 ROI #3: Upgrade 2-op `FUSED_PRE_SOFTMAX` (`ADD(rel_pos_bias) -> SOFTMAX`) to
                # 3-op `FUSED_PRE_SOFTMAX` (`scores * scale + rel_pos_bias [+ u8_mask] -> SOFTMAX`) when
                # preceded by a dead-intermediate broadcast scalar `ELTWISE MUL(scores, factor_const)`!
                if _ci in fused_at_j[_pi]:
                    _fsp = fused_at_j[_pi][_ci]
                    # Only immutable, tightly packed visibility rows qualify.
                    # Include the physical padding in the provenance check.
                    if (_fsp['kernel_kind'] == 'FUSED_PRE_SOFTMAX' and _fsp['has_mask']
                            and _fsp['submode'] == 1 and _fsp['rows'] == _fsp['cols'] <= 48):
                        length = _fsp['cols']
                        pitch = align(length, 16)
                        if _fsp['in1_stride'] == pitch:
                            mask = static_operand(_fsp['reads'][1], length * pitch, 'u1')
                            if mask is not None:
                                flags = mask.reshape(length, pitch)[:, :length]
                                _fsp['causal_mask'] = np.array_equal(flags, np.tri(length))
                    if (
                        _fsp['kernel_kind'] == 'FUSED_PRE_SOFTMAX'
                        and _fsp['submode'] == 0
                        and _fsp['scalar0'] == 0x3F800000
                        and _fsp['scalar_lane'] is None
                        and _fsp['cols'] <= 2048
                        and not _fsp['bf16_in']
                    ):
                        _scaled_sp = _fsp['reads'][0]
                        _i_mul: int | None = None
                        _s1_mul: dict[str, Any] | None = None
                        for _j_m in range(_ci - 1, -1, -1):
                            if _j_m in removed_i[_pi]:
                                continue
                            _cm = _pg[_j_m]
                            _cm_r = fused_at_j[_pi][_j_m]['reads'] if _j_m in fused_at_j[_pi] else _cm.reads
                            _cm_w = fused_at_j[_pi][_j_m]['writes'] if _j_m in fused_at_j[_pi] else _cm.writes
                            if any(w.space == _scaled_sp.space and w.start < _scaled_sp.end and _scaled_sp.start < w.end for w in _cm_w):
                                if (
                                    _j_m not in fused_at_j[_pi]
                                    and _cm.engine == Engine.COMP
                                    and len(_cm.writes) == 1
                                    and _cm.writes[0] == _scaled_sp
                                ):
                                    _sp_m = _parse_comp_to_vpu_spec(_cm)
                                    if (
                                        _sp_m is not None
                                        and _sp_m['kernel_kind'] == 'ELTWISE'
                                        and _sp_m['submode'] == 1
                                        and _sp_m['in1_bcast']
                                        and not _sp_m['bf16_in']
                                        and not _sp_m['bf16_in1']
                                        and not _sp_m['bf16_out']
                                        and _sp_m['rows'] == _fsp['rows']
                                        and _sp_m['cols'] == _fsp['cols']
                                        and _sp_m['in_stride'] == _fsp['in_stride']
                                        and _sp_m['x_group'] == _fsp['x_group']
                                    ):
                                        _i_mul = _j_m
                                        _s1_mul = _sp_m
                                break
                            if any(s.space == _scaled_sp.space and s.start < _scaled_sp.end and _scaled_sp.start < s.end for s in (*_cm_r, *_cm_w)):
                                break
                        if _i_mul is not None and _s1_mul is not None:
                            _fac_sp = _s1_mul['reads'][1]
                            _need_fb = 4 * _fsp['cols']
                            _fac_u32 = None
                            for ds0, ds1, ddr0 in _static_x_defs[_fac_sp.space]:
                                if ds0 <= _fac_sp.start and _fac_sp.start + _need_fb <= ds1:
                                    off_f = ddr0 + (_fac_sp.start - ds0)
                                    if off_f + _need_fb <= len(_img_bytes):
                                        _fac_u32 = np.frombuffer(bytes(_img_bytes[off_f: off_f + _need_fb]), dtype='<u4')
                                        break
                            _sc_u32: int | None = None
                            if _fac_u32 is not None and len(_fac_u32) == _fsp['cols']:
                                _v0 = int(_fac_u32[0])
                                if 0 < _v0 < 0x7F800000 and bool(np.all(_fac_u32 == np.uint32(_v0))):
                                    _sc_u32 = _v0
                            if _sc_u32 is not None:
                                _scores_sp = _s1_mul['reads'][0]
                                _mul_name = _pg[_i_mul].name
                                # Verify `scores` & `factor` not written between `_i_mul` and `_ci`,
                                # `_i_mul` not waited on by any intervening live cmd (`_t < _ci`), and `scaled` dead after `_ci`.
                                _scores_ok = True
                                for _t in range(_i_mul + 1, _ci):
                                    if _t in removed_i[_pi]:
                                        continue
                                    _ct_aft = fused_at_j[_pi][_t]['after'] if _t in fused_at_j[_pi] else _pg[_t].after
                                    if _mul_name in _ct_aft:
                                        _scores_ok = False
                                        break
                                    _ct_w = fused_at_j[_pi][_t]['writes'] if _t in fused_at_j[_pi] else _pg[_t].writes
                                    if any(
                                        (w.space == _scores_sp.space and w.start < _scores_sp.end and _scores_sp.start < w.end)
                                        or (w.space == _fac_sp.space and w.start < _fac_sp.end and _fac_sp.start < w.end)
                                        for w in _ct_w
                                    ):
                                        _scores_ok = False
                                        break
                                _scaled_dead = True
                                _rem_sc = [(_scaled_sp.start, _scaled_sp.end)]
                                for _pu in range(_pi, len(pages_seq)):
                                    _pgu = pages_seq[_pu]
                                    _ks = (_ci + 1) if _pu == _pi else 0
                                    for _ku in range(_ks, len(_pgu)):
                                        if _ku in removed_i[_pu]:
                                            continue
                                        _cu = _pgu[_ku]
                                        _cu_r = fused_at_j[_pu][_ku]['reads'] if _ku in fused_at_j[_pu] else _cu.reads
                                        _cu_w = fused_at_j[_pu][_ku]['writes'] if _ku in fused_at_j[_pu] else _cu.writes
                                        if any(r.space == _scaled_sp.space and any(lo < r.end and r.start < hi for lo, hi in _rem_sc) for r in _cu_r):
                                            _scaled_dead = False
                                            break
                                        for w in _cu_w:
                                            if w.space == _scaled_sp.space:
                                                _nr = []
                                                for lo, hi in _rem_sc:
                                                    if w.end <= lo or w.start >= hi:
                                                        _nr.append((lo, hi))
                                                    else:
                                                        if lo < w.start:
                                                            _nr.append((lo, w.start))
                                                        if w.end < hi:
                                                            _nr.append((w.end, hi))
                                                _rem_sc = _nr
                                        if not _rem_sc:
                                            break
                                    if (not _scaled_dead) or (not _rem_sc):
                                        break
                                if _scores_ok and _scaled_dead:
                                    if _fsp['has_mask']:
                                        _new_reads = (_scores_sp, _fsp['reads'][1], _fsp['reads'][2])
                                        _in1_bc, _in1_uo, _in1_u8 = False, False, True
                                        _in2_bc, _in2_uo = _fsp['in2_bcast'], _fsp['in2_use_out_stride']
                                        _bf1, _bf2 = False, _fsp['bf16_in2']
                                    else:
                                        _bias_sp = _fsp['reads'][1]
                                        _new_reads = (_scores_sp, _fac_sp, _bias_sp)
                                        _in1_bc, _in1_uo, _in1_u8 = True, False, False
                                        _in2_bc, _in2_uo = _fsp['in1_bcast'], _fsp['in1_use_out_stride']
                                        _bf1, _bf2 = False, _fsp['bf16_in1']
                                    _cand_3op = {
                                        **_fsp,
                                        'reads': _new_reads,
                                        'in1_bcast': _in1_bc, 'in1_use_out_stride': _in1_uo, 'in1_u8_mask': _in1_u8,
                                        'in2_bcast': _in2_bc, 'in2_use_out_stride': _in2_uo,
                                        'bf16_in1': _bf1, 'bf16_in2': _bf2,
                                        'scalar0': _sc_u32,
                                        'submode': 2,
                                        'aux_meta': (_fsp['aux_meta'] & ~0x3) | 2,
                                        'after': tuple(dict.fromkeys(
                                            a for a in (*_s1_mul['after'], *_fsp['after']) if a != _pg[_i_mul].name
                                        )),
                                        'absorbed_names': (*_fsp.get('absorbed_names', ()), _pg[_i_mul].name),
                                    }
                                    if _vpu_spec_passes_rtl_vpu_ok(_cand_3op):
                                        fused_at_j[_pi][_ci] = _cand_3op
                                        removed_i[_pi].add(_i_mul)
                                        vpu_fusion_counts['FUSED_PRE_SOFTMAX_3OP'] = vpu_fusion_counts.get('FUSED_PRE_SOFTMAX_3OP', 0) + 1
                # Update reaching-def map for X0/X1 writes (conservative kill on overlap)
                for _w in _c.writes:
                    if _w.space in ('X0', 'X1'):
                        _static_x_defs[_w.space] = [
                            (a, b, d) for (a, b, d) in _static_x_defs[_w.space]
                            if b <= _w.start or a >= _w.end
                        ]
                if (
                    _c.engine == Engine.DMA
                    and _op == 4
                    and len(_c.payload) == 5
                    and (_c.payload[1] & 4) == 0
                    and (_c.payload[1] & 128) == 0
                    and len(_c.reads) == 1
                    and _c.reads[0].space == 'DDR'
                    and len(_c.writes) == 1
                    and _c.writes[0].space in ('X0', 'X1')
                ):
                    _ddr0, _sram0, _sz0 = int(_c.payload[2]), int(_c.payload[3]), int(_c.payload[4])
                    if _ddr0 + _sz0 <= len(_img_bytes) and not any(
                        dw0 < _ddr0 + _sz0 and _ddr0 < dw1 for dw0, dw1 in _ddr_written
                    ):
                        _static_x_defs[_c.writes[0].space].append((_sram0, _sram0 + _sz0, _ddr0))

    # Wave 13 ROI #2 + Wave 14: Fuse standalone `RMSNORM / ACT / ELTWISE -> W8A8_QUANT_A` directly into
    # 1-pass `*_VF2I` (`Stage C = VF2I -> VST.i8`) when `orig_a` is dead after W8A8 consumers!
    w8a8_fused_prod: dict[tuple[int, int], dict[str, Any]] = {}
    w8a8_skip_qa: set[tuple[int, int]] = set()
    w8a8_pre_im2col_groups: dict[int, list[dict[str, Any]]] = {}
    w8a8_rewritten_op4_4d: dict[tuple[int, int], TileCommand] = {}
    _act_hw_map_prod = {
        0: VPU_HW_ACT_SILU,
        1: VPU_HW_ACT_QGELU,
        2: VPU_HW_ACT_GELU_TANH,
        3: VPU_HW_ACT_TANH,
        4: VPU_HW_ACT_GELU_ERF,
        5: VPU_HW_ACT_SIGMOID,
    }
    if use_real_w8a8 and real_w8a8_op2_plan and use_vstream and v9_opt_level >= 2:
        def _ov_sp_rn(a: Span, b: Span) -> bool:
            return a.space == b.space and a.start < b.end and b.start < a.end

        for (p2, k2), w8i in (sorted(real_w8a8_op2_plan.items()) if w8a8_fused_fp32_to_i8 else ()):
            if (not w8i.get('need_quant_a')) or w8i.get('mode') != 'int8_full':
                continue
            xa_bk = w8i['xa_bank']
            m_r = int(w8i['m_rows'])
            k_d = int(w8i['k_dim'])
            orig_a_off = int(w8i['orig_a_off'])
            a_i8_off = int(w8i['a_i8_off'])
            if k_d > 4096 or (k_d % 16) != 0 or (a_i8_off % 16) != 0:
                continue
            orig_a_sp = Span(xa_bk, orig_a_off, orig_a_off + m_r * 2 * k_d)
            a_i8_sp = Span(xa_bk, a_i8_off, a_i8_off + m_r * k_d)
            pg2 = pages_seq[p2]
            prod_j: int | None = None
            prod_kind: str | None = None
            for j in range(k2 - 1, -1, -1):
                cj = pg2[j]
                writes_orig = any(_ov_sp_rn(w, orig_a_sp) for w in cj.writes)
                if writes_orig:
                    if (
                        j not in removed_i[p2]
                        and j not in fused_at_j[p2]
                        and (p2, j) not in w8a8_fused_prod
                        and cj.engine == Engine.COMP
                        and len(cj.writes) == 1
                        and cj.writes[0] == orig_a_sp
                    ):
                        sp_j = _parse_comp_to_vpu_spec(cj)
                        if (
                            sp_j is not None
                            and sp_j['x_group'] == xa_bk
                            and sp_j['rows'] == m_r
                            and sp_j['cols'] == k_d
                            and sp_j['bf16_out']
                            and sp_j['out_stride'] == 2 * k_d
                        ):
                            fp32_rb = align(4 * k_d, 16)
                            kk_j = sp_j['kernel_kind']
                            if (
                                kk_j in ('RMSNORM', 'LAYERNORM')
                                and (kk_j == 'RMSNORM' or (m_r >= 2 and ln_const_submode.get((p2, j)) == 3))
                                and not any(_ov_sp_rn(r, a_i8_sp) for r in sp_j['reads'])
                            ):
                                r0_j, r1_j = sp_j['reads'][0], sp_j['reads'][1]
                                if (
                                    r0_j.start + (m_r - 1) * sp_j['in_stride'] + fp32_rb <= CAPACITY[xa_bk]
                                    and r1_j.start + fp32_rb <= CAPACITY[xa_bk]
                                    and a_i8_off + (m_r - 1) * k_d + fp32_rb <= CAPACITY[xa_bk]
                                ):
                                    prod_j = j
                                    prod_kind = kk_j
                            elif (
                                kk_j == 'ACT'
                                and sp_j['submode'] in _act_hw_map_prod
                                and len(sp_j['reads']) == 1
                                and (
                                    (not _ov_sp_rn(sp_j['reads'][0], a_i8_sp))
                                    or (sp_j['reads'][0].start == a_i8_off and sp_j['in_stride'] >= k_d)
                                )
                            ):
                                r0_j = sp_j['reads'][0]
                                if (
                                    r0_j.start + (m_r - 1) * sp_j['in_stride'] + fp32_rb <= CAPACITY[xa_bk]
                                    and a_i8_off + (m_r - 1) * k_d + fp32_rb <= CAPACITY[xa_bk]
                                ):
                                    prod_j = j
                                    prod_kind = 'ACT'
                            elif (
                                kk_j == 'ELTWISE'
                                and sp_j['scalar_lane'] is None
                                and not sp_j['in1_u8_mask']
                                and len(sp_j['reads']) == 2
                                and not sp_j['in1_use_out_stride']
                                and (sp_j['in1_bcast'] or sp_j['in1_stride'] == sp_j['in_stride'])
                                and not any(_ov_sp_rn(r, a_i8_sp) for r in sp_j['reads'])
                            ):
                                r0_j, r1_j = sp_j['reads'][0], sp_j['reads'][1]
                                r1_span_b = 0 if sp_j['in1_bcast'] else (m_r - 1) * sp_j['in_stride']
                                if (
                                    r0_j.start + (m_r - 1) * sp_j['in_stride'] + fp32_rb <= CAPACITY[xa_bk]
                                    and r1_j.start + r1_span_b + fp32_rb <= CAPACITY[xa_bk]
                                    and a_i8_off + (m_r - 1) * k_d + fp32_rb <= CAPACITY[xa_bk]
                                ):
                                    prod_j = j
                                    prod_kind = 'ELTWISE'
                    break
                if any(_ov_sp_rn(s, orig_a_sp) or _ov_sp_rn(s, a_i8_sp) for s in (*cj.reads, *cj.writes)):
                    break
            if prod_j is None or prod_kind is None:
                continue
            # Prove `orig_a_sp` has NO non-W8A8 live readers after `k2` until complete overwrite!
            orig_dead = bool(w8i.get('inplace_a'))
            if not orig_dead:
                rem_iv = [(orig_a_sp.start, orig_a_sp.end)]
                safe_dead = True
                for pu in range(p2, len(pages_seq)):
                    pgu = pages_seq[pu]
                    ks = (k2 + 1) if pu == p2 else 0
                    for ku in range(ks, len(pgu)):
                        cu = pgu[ku]
                        if any(r.space == xa_bk and any(lo < r.end and r.start < hi for lo, hi in rem_iv) for r in cu.reads):
                            uw8 = real_w8a8_op2_plan.get((pu, ku))
                            if not (
                                uw8 is not None
                                and uw8.get('mode') == 'int8_full'
                                and (not uw8.get('need_quant_a'))
                                and uw8['xa_bank'] == xa_bk
                                and int(uw8['orig_a_off']) == orig_a_off
                                and int(uw8['a_i8_off']) == a_i8_off
                            ):
                                safe_dead = False
                                break
                        for w in cu.writes:
                            if w.space == xa_bk:
                                nxt_rem = []
                                for lo, hi in rem_iv:
                                    if w.end <= lo or w.start >= hi:
                                        nxt_rem.append((lo, hi))
                                    else:
                                        if lo < w.start:
                                            nxt_rem.append((lo, w.start))
                                        if w.end < hi:
                                            nxt_rem.append((w.end, hi))
                                rem_iv = nxt_rem
                        if not rem_iv:
                            break
                    if (not safe_dead) or (not rem_iv):
                        break
                orig_dead = safe_dead
            if orig_dead:
                w8a8_fused_prod[(p2, prod_j)] = {
                    'kind': prod_kind,
                    'a_i8_off': a_i8_off,
                    'a_i8_span': a_i8_sp,
                    'inv_scale_a_bits': int(w8i['inv_scale_a_bits']),
                }
                w8a8_skip_qa.add((p2, k2))

        # Wave 14 ROI #1: Pre-`im2col` `W8A8_QUANT_A` before `4D Window OP4` (any 2D spatial Conv with >=2x expansion)!
        # Quantize `[H*W, C_in]` BF16 -> INT8 ONCE before the Conv page (symmetric `zero_point=0` makes
        # hardware zero-padding 100% 0-ULP bit-exact!), halve ALL `OP4_4D` byte strides (`2x` less DDR!),
        # and eliminate ALL redundant post-im2col `W8A8_QUANT_A` launches (`9x` less VPU on 3x3 Conv!)!
        from opennpu.frontend.lowlevel import validate_v8_window_command as _val_win4d
        _pages_live_in, _ = _page_sram_live_in_out([list(pg) for pg in pages_seq])
        win_cands_by_page: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for p_w, pg_w in enumerate(pages_seq):
            if 'X0' in _pages_live_in[p_w]:
                continue
            for j_w, c_w in enumerate(pg_w):
                if not (
                    c_w.engine == Engine.DMA
                    and c_w.payload
                    and c_w.payload[0] == 4
                    and len(c_w.payload) == 14
                    and (c_w.payload[1] & 128) != 0
                    and len(c_w.writes) == 1
                    and c_w.writes[0].space in ('X0', 'X1')
                ):
                    continue
                pw = c_w.payload
                fl_w = int(pw[1])
                bk_w = c_w.writes[0].space
                src_w, dst_w, strip_w = int(pw[2]), int(pw[3]), int(pw[4])
                ky_d, ky_s, ox_d, ox_s = int(pw[6]), int(pw[7]), int(pw[8]), int(pw[9])
                oy_d = int(pw[11]) & 0xFFFFF
                oy_s = int(pw[12])
                pad_en_w = bool(fl_w & 512) and not bool(fl_w & 256)
                pad_cfg_w = int(pw[13])
                if strip_w < 32 or ((dst_w | strip_w | ky_d | ky_s | ox_d | ox_s | oy_d | oy_s) % 32) != 0:
                    continue
                if pad_en_w:
                    in_w_16 = pad_cfg_w & 0xFFF
                    sw_16 = (pad_cfg_w >> 12) & 0xFF
                    pl_16 = (pad_cfg_w >> 20) & 0x3F
                    if in_w_16 < 2 or sw_16 < 2 or ((in_w_16 | sw_16 | pl_16) & 1) != 0:
                        continue
                w_sp = c_w.writes[0]
                # design P0-04 fix: Collect ALL readers of `w_sp` across the program using effective accesses
                # & exact must-write kills, and REJECT if ANY partial overwrite occurs before a consumer!
                rem_w = [(w_sp.start, w_sp.end)]
                full_intact = True
                win_cons: list[tuple[int, int]] = []
                win_ok = True
                for pu in range(p_w, len(pages_seq)):
                    pgu = pages_seq[pu]
                    ks = (j_w + 1) if pu == p_w else 0
                    for ku in range(ks, len(pgu)):
                        if ku in removed_i[pu]:
                            continue
                        cu = pgu[ku]
                        fu = fused_at_j[pu].get(ku)
                        fpu = w8a8_fused_prod.get((pu, ku))
                        cu_reads = tuple(fu['reads']) if fu is not None else cu.reads
                        cu_writes = (
                            tuple(fu['writes']) if fu is not None
                            else ((fpu['a_i8_span'],) if fpu is not None else cu.writes)
                        )
                        if any(r.space == bk_w and any(lo < r.end and r.start < hi for lo, hi in rem_w) for r in cu_reads):
                            uw8 = real_w8a8_op2_plan.get((pu, ku))
                            if (
                                (not full_intact)
                                or fu is not None
                                or fpu is not None
                                or uw8 is None
                                or uw8.get('mode') != 'int8_full'
                                or uw8['xa_bank'] != bk_w
                                or int(uw8['orig_a_off']) != dst_w
                                or (pu, ku) in w8a8_skip_qa
                                or Span(bk_w, dst_w, dst_w + 2 * int(uw8['m_rows']) * int(uw8['k_dim'])) != w_sp
                            ):
                                win_ok = False
                                break
                            win_cons.append((pu, ku))
                        for w2 in cu_writes:
                            if w2.space != bk_w:
                                continue
                            touched_w = (w2.start < w_sp.end and w_sp.start < w2.end)
                            if fu is not None:
                                mw_ivs = _spec_exact_must_write_intervals(fu, w2)
                            elif fpu is not None:
                                mw_ivs = [(w2.start, w2.end)]
                            else:
                                mw_ivs = _exact_must_write_intervals(cu, w2)
                            for mlo, mhi in mw_ivs:
                                nxt_w = []
                                for lo, hi in rem_w:
                                    if mhi <= lo or mlo >= hi:
                                        nxt_w.append((lo, hi))
                                    else:
                                        if lo < mlo:
                                            nxt_w.append((lo, mlo))
                                        if mhi < hi:
                                            nxt_w.append((mhi, hi))
                                rem_w = nxt_w
                            if not rem_w:
                                break
                            if touched_w:
                                full_intact = False
                        if not rem_w:
                            break
                    if (not win_ok) or (not rem_w):
                        break
                if (not win_ok) or (not win_cons):
                    continue
                scales = {int(real_w8a8_op2_plan[pk]['inv_scale_a_bits']) for pk in win_cons}
                shapes = {(int(real_w8a8_op2_plan[pk]['m_rows']), int(real_w8a8_op2_plan[pk]['k_dim'])) for pk in win_cons}
                if len(scales) != 1 or len(shapes) != 1:
                    continue
                inv_sc_w = next(iter(scales))
                m_w, k_w = next(iter(shapes))
                r_ivs_w, _, ops_w = _expand_v8_window_ops(pw)
                if not r_ivs_w:
                    continue
                d_lo_w = min(src_w, min(a for a, _ in r_ivs_w))
                d_hi_w = max(int(c_w.reads[0].end), max(b for _, b in r_ivs_w))
                phys_bf16_b = sum(int(nb) for kind, _, _, nb in ops_w if kind == 'copy')
                win_cands_by_page.setdefault((p_w, inv_sc_w), []).append({
                    'p_w': p_w, 'j_w': j_w, 'cmd': c_w, 'bk': bk_w,
                    'm_r': m_w, 'k_d': k_w, 'dst_w': dst_w, 'src_w': src_w,
                    'd_lo': d_lo_w, 'd_hi': d_hi_w, 'phys_bf16_bytes': phys_bf16_b,
                    'consumers': win_cons,
                })

        for (p_w, inv_sc_w), wlist in sorted(win_cands_by_page.items()):
            ddr_min = min(x['d_lo'] for x in wlist)
            ddr_max = max(x['d_hi'] for x in wlist)
            tot_bf16_b = ddr_max - ddr_min
            if tot_bf16_b <= 0 or (ddr_min % 16) != 0 or (tot_bf16_b % 32) != 0:
                continue
            if any(((x['src_w'] - ddr_min) % 32) != 0 for x in wlist):
                continue
            # Ensure NO DDR writes overlap `[ddr_min, ddr_max)` inside `pages_seq[p_w]`
            last_j_w = max(x['j_w'] for x in wlist)
            if any(
                w.space == 'DDR' and w.start < ddr_max and ddr_min < w.end
                for c_chk in pages_seq[p_w][:last_j_w + 1]
                for w in c_chk.writes
            ):
                continue
            # Cost gate (design P2-03): compare ACTUAL physical valid-data DDR traffic (excluding hardware
            # zero-padding and without double-counting shared window consumers!).
            # Original physical DDR bytes = sum(phys_bf16_bytes); pre-im2col requires 2*E (read) + E (store) + rewritten reads.
            pre_elems = tot_bf16_b // 2
            orig_phys_ddr_bytes = sum(int(x['phys_bf16_bytes']) for x in wlist)
            if orig_phys_ddr_bytes <= 6 * pre_elems:
                continue
            # Stage & validate ALL halved OP4_4D commands (including dense SRAM write coverage & exact rewritten DDR traffic!)
            # BEFORE allocating DDR scratch storage (design P0-04 + P2-03).
            staged_rel: list[tuple[dict[str, Any], tuple[int, ...], int, int, int]] = []
            total_new_win_ddr_bytes = 0
            all_win_valid = True
            for x in wlist:
                cw = x['cmd']
                pw = cw.payload
                fl_w = int(pw[1])
                pad_en_w = bool(fl_w & 512) and not bool(fl_w & 256)
                rel_src = (x['src_w'] - ddr_min) // 2
                new_dst = x['dst_w']
                new_strip = int(pw[4]) // 2
                new_kyd = int(pw[6]) // 2
                new_kys = int(pw[7]) // 2
                new_oxd = int(pw[8]) // 2
                new_oxs = int(pw[9]) // 2
                new_w11 = (int(pw[11]) & ~0xFFFFF) | ((int(pw[11]) & 0xFFFFF) // 2)
                new_oys = int(pw[12]) // 2
                if pad_en_w:
                    pc0 = int(pw[13])
                    new_pc = (
                        ((pc0 & 0xFFF) // 2)
                        | ((((pc0 >> 12) & 0xFF) // 2) << 12)
                        | ((((pc0 >> 20) & 0x3F) // 2) << 20)
                        | (pc0 & (0x3F << 26))
                    )
                else:
                    new_pc = 0
                probe_p = (
                    4, fl_w, rel_src, new_dst, new_strip, int(pw[5]),
                    new_kyd, new_kys, new_oxd, new_oxs, int(pw[10]), new_w11, new_oys, new_pc,
                )
                kh_w = max(1, int(pw[5]) & 0xFFFF)
                ow_w = max(1, (int(pw[5]) >> 16) & 0xFFFF)
                oh_w = max(1, int(pw[10]) & 0xFFFF)
                inh_w = (int(pw[10]) >> 16) & 0xFFFF
                if pad_en_w:
                    in_w_b_n = (new_pc & 0xFFF) * 16
                    rel_ddr_end = rel_src + max(1, inh_w - 1) * new_kyd + max(16, in_w_b_n) if inh_w > 1 else rel_src + max(16, in_w_b_n)
                elif bool(fl_w & 256):
                    rel_ddr_end = rel_src + (oh_w - 1) * (new_w11 & 0xFFFFF) + (kh_w - 1) * new_kyd + ow_w * new_strip
                else:
                    rel_ddr_end = rel_src + (oh_w - 1) * (new_w11 & 0xFFFFF) + (kh_w - 1) * new_kyd + (ow_w - 1) * new_oxd + new_strip
                new_sram_end = new_dst + (oh_w - 1) * new_oys + (ow_w - 1) * new_oxs + (kh_w - 1) * new_kys + new_strip
                expected_a_i8_end = new_dst + x['m_r'] * x['k_d']
                if new_sram_end != expected_a_i8_end or rel_ddr_end > pre_elems:
                    all_win_valid = False
                    break
                probe_cmd = replace(
                    cw,
                    payload=probe_p,
                    reads=(Span('DDR', rel_src, rel_ddr_end),),
                    writes=(Span(x['bk'], new_dst, new_sram_end),),
                )
                try:
                    _val_win4d(probe_cmd)
                except ValueError:
                    all_win_valid = False
                    break
                # Prove dense SRAM write coverage across entire `[new_dst, expected_a_i8_end)`!
                w_ivs_cov = _exact_write_intervals(probe_cmd, probe_cmd.writes[0])
                w_ivs_cov.sort()
                cov_cur = new_dst
                for ws_c, we_c in w_ivs_cov:
                    if ws_c > cov_cur:
                        break
                    cov_cur = max(cov_cur, we_c)
                if cov_cur < expected_a_i8_end:
                    all_win_valid = False
                    break
                _, _, ops_new = _expand_v8_window_ops(probe_p)
                total_new_win_ddr_bytes += sum(int(nb) for kind, _, _, nb in ops_new if kind == 'copy')
                staged_rel.append((x, probe_p, rel_src, rel_ddr_end, new_sram_end))
            if not all_win_valid or not staged_rel:
                continue
            if 3 * pre_elems + total_new_win_ddr_bytes >= orig_phys_ddr_bytes:
                continue
            ddr_i8_base = int(_alloc_imem_blob(bytes(pre_elems)))
            if (ddr_i8_base % 16) != 0:
                continue
            staged_win: list[tuple[dict[str, Any], TileCommand]] = []
            for x, probe_p, rel_src, rel_ddr_end, new_sram_end in staged_rel:
                new_src = ddr_i8_base + rel_src
                new_p = (probe_p[0], probe_p[1], new_src, *probe_p[3:])
                new_wcmd = replace(
                    x['cmd'],
                    payload=new_p,
                    reads=(Span('DDR', new_src, ddr_i8_base + rel_ddr_end),),
                    writes=(Span(x['bk'], x['dst_w'], new_sram_end),),
                )
                staged_win.append((x, new_wcmd))
            # Commit entire pre-im2col group!
            w8a8_pre_im2col_groups.setdefault(p_w, []).append({
                'ddr_bf16': ddr_min,
                'ddr_i8': ddr_i8_base,
                'total_elems': pre_elems,
                'inv_scale_a_bits': inv_sc_w,
                'use_x1': ('X1' not in _pages_live_in[p_w]),
            })
            for x, new_wcmd in staged_win:
                w8a8_rewritten_op4_4d[(x['p_w'], x['j_w'])] = new_wcmd
                for pk in x['consumers']:
                    real_w8a8_op2_plan[pk]['a_i8_off'] = x['dst_w']
                    real_w8a8_op2_plan[pk]['inplace_a'] = True
                    w8a8_skip_qa.add(pk)
            vpu_fusion_counts['W8A8_PRE_IM2COL_QUANT'] = vpu_fusion_counts.get('W8A8_PRE_IM2COL_QUANT', 0) + len(staged_win)

    lowered_pages: list[tuple[TileCommand, ...]] = []
    orig_to_lowered_start: list[int] = []
    pre_op20_map: dict[int, tuple[Any, str, tuple[Any, ...]]] = {}
    w8a8_op2_contracts: dict[str, dict[str, Any]] = {}
    w8a8_active_qa_name: dict[tuple[str, int, int], str] = {}
    w8a8_active_qa_src: dict[tuple[str, int, int], tuple[str, int, int]] = {}
    for pg_idx, pg in enumerate(pages_seq):
        orig_to_lowered_start.append(len(lowered_pages))
        # Emit any pre-im2col W8A8 quantization page immediately before `pg_idx`!
        if pg_idx in w8a8_pre_im2col_groups:
            pre_cmds: list[TileCommand] = []
            pre_loaded: dict[tuple[Any, ...], str] = {}
            for g_idx, g_info in enumerate(w8a8_pre_im2col_groups[pg_idx]):
                tot_el = int(g_info['total_elems'])
                d_bf0 = int(g_info['ddr_bf16'])
                d_i80 = int(g_info['ddr_i8'])
                inv_b = int(g_info['inv_scale_a_bits'])
                can_pp = bool(g_info['use_x1'])
                max_ce = 131072  # 256 KiB BF16 -> 128 KiB INT8 (fits in half of X0/X1 with headroom!)
                off_el = 0
                c_idx_q = 0
                while off_el < tot_el:
                    ce = min(max_ce, tot_el - off_el)
                    bk_q = 'X1' if (can_pp and (c_idx_q & 1)) else 'X0'
                    bk_code = 2 if bk_q == 'X0' else 3
                    q_cols = 16
                    for cand_c in (1024, 512, 256, 128, 64, 32, 16):
                        if (ce % cand_c) == 0:
                            q_cols = cand_c
                            break
                    q_rows = ce // q_cols
                    q_flat = (
                        ce // 8
                        if (q_rows >= 2 and cache.depth > 64 and (ce // 8) <= 65535)
                        else None
                    )
                    q_words, q_val = build_v10_w8a8_quant_a_imem(flat_vecs=q_flat)
                    q_key = ('v10_w8a8_quant_a_flat', q_flat) if q_flat is not None else ('v10_w8a8_quant_a',)
                    q_entry, q_hit = cache.lookup_or_allocate(
                        cache_key=q_key, kernel_kind='ACT', unrelocated_words=q_words,
                        validation=q_val, alloc_ddr_fn=_alloc_imem_blob,
                    )
                    q_aft: list[str] = []
                    if not q_hit:
                        op20_p = make_op20_command(
                            q_entry.load_cmd_name,
                            ddr_src_byte=q_entry.ddr_src_byte,
                            imem_dst_word=q_entry.start_pc,
                            num_words=q_entry.imem_words,
                            kernel_hash32=q_entry.kernel_hash32,
                            hp4_burst=True,
                            invalidate_tag=q_entry.eviction_reset,
                        )
                        pre_cmds.append(op20_p)
                        pre_loaded[q_key] = op20_p.name
                        q_aft.append(op20_p.name)
                    elif q_key in pre_loaded:
                        q_aft.append(pre_loaded[q_key])
                    ld_n = f'p{pg_idx}_preim2col_g{g_idx}_c{c_idx_q}_ld'
                    qa_n = f'p{pg_idx}_preim2col_g{g_idx}_c{c_idx_q}_qa'
                    st_n = f'p{pg_idx}_preim2col_g{g_idx}_c{c_idx_q}_st'
                    d_src_c = d_bf0 + 2 * off_el
                    d_dst_c = d_i80 + off_el
                    pre_cmds.append(TileCommand(
                        name=ld_n, engine=Engine.DMA,
                        payload=(4, bk_code, d_src_c, 0, 2 * ce),
                        reads=(Span('DDR', d_src_c, d_src_c + 2 * ce),),
                        writes=(Span(bk_q, 0, 2 * ce),),
                    ))
                    pre_op21_qa = make_op21_command(
                        qa_n, x_group=bk_q,
                        start_pc=q_entry.start_pc, imem_words=q_entry.imem_words,
                        kernel_hash32=q_entry.kernel_hash32,
                        rows=q_rows, cols=q_cols,
                        reads=(Span(bk_q, 0, 2 * ce),),
                        writes=(Span(bk_q, 0, ce),),
                        in_row_stride_bytes=2 * q_cols,
                        out_row_stride_bytes=q_cols,
                        scalar0_f32_bits=inv_b, scalar1_f32_bits=0,
                        bf16_in=True, bf16_out=False, i8_out=True,
                        kernel_kind='ACT', use_inst_dtype=True,
                        aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                        after=tuple(dict.fromkeys([*q_aft, ld_n])),
                    )
                    _ok_pq, _msg_pq = _validate_final_vpu_launch_contract(pre_op21_qa, q_words, imem_depth=cache.depth)
                    if not _ok_pq:
                        raise RuntimeError(f'P1-03/05 pre-im2col QA contract violated: {_msg_pq}')
                    pre_cmds.append(pre_op21_qa)
                    pre_cmds.append(TileCommand(
                        name=st_n, engine=Engine.DMA,
                        payload=(5, bk_code, d_dst_c, 0, ce),
                        reads=(Span(bk_q, 0, ce),),
                        writes=(Span('DDR', d_dst_c, d_dst_c + ce),),
                        after=(qa_n,),
                    ))
                    op21_lowered += 1
                    vstream_op21_count += 1
                    vpu_kind_counts['ACT'] = vpu_kind_counts.get('ACT', 0) + 1
                    off_el += ce
                    c_idx_q += 1
            for ch0 in range(0, len(pre_cmds), page_limit):
                ch = pre_cmds[ch0: ch0 + page_limit]
                ch_names = {c.name for c in ch}
                lowered_pages.append(tuple(
                    replace(c, after=tuple(a for a in c.after if a in ch_names))
                    if any(a not in ch_names for a in c.after) else c
                    for c in ch
                ))
        cur_page: list[TileCommand] = []
        page_loaded_cmds: dict[tuple[Any, ...], str] = {}
        cmd_name_map: dict[str, str] = {}
        w8a8_sunk_deq: dict[int, dict[str, Any]] = {}

        def _flush_if_full(add_n: int) -> None:
            nonlocal cur_page, page_loaded_cmds
            if cur_page and len(cur_page) + add_n > page_limit:
                # Never orphan a trailing `OP4 -> W0/W1` weight load at the end of a flushed page
                # right before its `OP2` consumer (avoids artificial cross-page W0/W1 live-out locks!).
                carry: list[TileCommand] = []
                while (
                    len(cur_page) > 1
                    and cur_page[-1].engine == Engine.DMA
                    and cur_page[-1].payload
                    and cur_page[-1].payload[0] == 4
                    and len(cur_page[-1].writes) == 1
                    and cur_page[-1].writes[0].space in ('W0', 'W1')
                ):
                    c_tail = cur_page.pop()
                    carry.append(replace(c_tail, after=()) if c_tail.after else c_tail)
                carry.reverse()
                lowered_pages.append(tuple(cur_page))
                cur_page = carry
                page_loaded_cmds = {}

        def _prune_after_for_cur(c: TileCommand) -> TileCommand:
            if not c.after:
                return c
            cur_names = {x.name for x in cur_page}
            mapped = tuple(dict.fromkeys(cmd_name_map.get(a, a) for a in c.after))
            kept = tuple(a for a in mapped if a in cur_names and a != c.name)
            if kept == c.after:
                return c
            return replace(c, after=kept)

        for cmd_idx, cmd in enumerate(pg):
            if cmd_idx in removed_i[pg_idx]:
                continue
            op = cmd.payload[0] if cmd.payload else -1
            if cmd.engine == Engine.DMA:
                if op == OP_VPU_LOAD_IMEM:
                    # Relocate pre-emitted custom `OP20` (e.g. `VpuUnaryOp`) through whole-program VPUIMEMCache!
                    oinfo = decode_op20_vpu_load_imem(cmd.payload)
                    raw_w = struct.unpack_from(f'<{oinfo["num_words"]}Q', storage.image, oinfo['ddr_src_byte'])
                    val_w = validate_vpu_hw_program(raw_w)
                    ckey = ('pre_op20', oinfo['kernel_hash32'], raw_w)
                    entry, hit = cache.lookup_or_allocate(
                        cache_key=ckey,
                        kernel_kind='CUSTOM',
                        unrelocated_words=raw_w,
                        validation=val_w,
                        alloc_ddr_fn=_alloc_imem_blob,
                    )
                    pre_op20_map[oinfo['kernel_hash32']] = (entry, cmd.name, ckey)
                    cmd_name_map[cmd.name] = entry.load_cmd_name
                    if not hit:
                        rel_op20 = make_op20_command(
                            entry.load_cmd_name,
                            ddr_src_byte=entry.ddr_src_byte,
                            imem_dst_word=entry.start_pc,
                            num_words=entry.imem_words,
                            kernel_hash32=entry.kernel_hash32,
                            hp4_burst=True,
                            invalidate_tag=entry.eviction_reset,
                        )
                        _flush_if_full(1)
                        cur_page.append(rel_op20)
                        page_loaded_cmds[ckey] = rel_op20.name
                    continue
                if (pg_idx, cmd_idx) in w8a8_rewritten_op4_4d:
                    dma_cmd = w8a8_rewritten_op4_4d[(pg_idx, cmd_idx)]
                    _w4_sp = dma_cmd.writes[0]
                    _r4_sp = dma_cmd.reads[0]
                    _ak_4d = (_w4_sp.space, _w4_sp.start, _w4_sp.end)
                    w8a8_active_qa_name[_ak_4d] = dma_cmd.name
                    w8a8_active_qa_src[_ak_4d] = (_r4_sp.space, _r4_sp.start, _r4_sp.end)
                else:
                    dma_cmd = packed_op4_map.get((pg_idx, cmd_idx), cmd)
                if op == 4 and (dma_cmd.payload[1] & 128):
                    dma_4d_count += 1
                elif op == 17:
                    op17_count += 1
                _flush_if_full(1)
                cur_page.append(_prune_after_for_cur(dma_cmd))
            elif cmd.engine == Engine.PE and op == OP_MORPH_PE_GEMM:
                m_rows = cmd.payload[2] & 0xFFFF
                n_cols = (cmd.payload[2] >> 16) & 0xFFFF
                k_dim = cmd.payload[3]
                is_w4 = bool(cmd.payload[1] & 16)
                w8_info = real_w8a8_op2_plan.get((pg_idx, cmd_idx)) if use_real_w8a8 else None
                if w8_info is not None:
                    # Wave 12A C3: Emit REAL End-to-End W8A8 hardware sequence:
                    #   [OP20+] W8A8_QUANT_A (BF16->INT8, deduped!) -> OP4(deq_scale) ->
                    #   WP486 INT8 OP2 (A_i8 @ W_i8 -> C_i32) -> [OP20+] W8A8_DEQUANT_C (INT32->FP32)
                    #   [+ BF16 tail OP2 for odd-16 splits]
                    xa_bk = w8_info['xa_bank']
                    xc_bk = w8_info['xc_bank']
                    n_eff = int(w8_info['n_eff'])
                    orig_a_off = int(w8_info['orig_a_off'])
                    a_i8_off = int(w8_info['a_i8_off'])
                    c_i32_off = int(w8_info['c_i32_off'])
                    sw_off = int(w8_info['sw_off'])
                    orig_c_off = int(w8_info['orig_c_off'])
                    orig_c_stride = int(w8_info['orig_c_stride'])
                    mapped_after = tuple(cmd_name_map.get(a, a) for a in cmd.after)
                    grp_cmds: list[TileCommand] = []

                    # 1. On-chip VSTREAM II=1 activation quantization (`A_bf16 * inv_scale_a -> A_i8`)
                    #    Wave 13 ROI #2: 2D contiguous flattening (`use_imm_cnt=True`, 3-word IMEM)
                    #    eliminates per-row `VS_DRAIN` overhead for `m_rows >= 2` (when IMEM > 64)!
                    if w8_info['need_quant_a'] and (pg_idx, cmd_idx) not in w8a8_skip_qa:
                        qa_flat = (
                            m_rows * (k_dim // 8)
                            if (m_rows >= 2 and cache.depth > 64 and m_rows * (k_dim // 8) <= 65535)
                            else None
                        )
                        q_words, q_val = build_v10_w8a8_quant_a_imem(flat_vecs=qa_flat)
                        q_key = ('v10_w8a8_quant_a_flat', qa_flat) if qa_flat is not None else ('v10_w8a8_quant_a',)
                        q_entry, q_hit = cache.lookup_or_allocate(
                            cache_key=q_key, kernel_kind='ACT', unrelocated_words=q_words,
                            validation=q_val, alloc_ddr_fn=_alloc_imem_blob,
                        )
                        q_after = list(mapped_after)
                        if not q_hit:
                            op20_q = make_op20_command(
                                q_entry.load_cmd_name,
                                ddr_src_byte=q_entry.ddr_src_byte,
                                imem_dst_word=q_entry.start_pc,
                                num_words=q_entry.imem_words,
                                kernel_hash32=q_entry.kernel_hash32,
                                hp4_burst=True,
                                invalidate_tag=q_entry.eviction_reset,
                            )
                            grp_cmds.append(op20_q)
                            page_loaded_cmds[q_key] = op20_q.name
                            q_after.append(op20_q.name)
                        elif q_key in page_loaded_cmds:
                            q_after.append(page_loaded_cmds[q_key])
                        op21_qa = make_op21_command(
                            f'{cmd.name}_w8qa',
                            x_group=xa_bk,
                            start_pc=q_entry.start_pc,
                            imem_words=q_entry.imem_words,
                            kernel_hash32=q_entry.kernel_hash32,
                            rows=m_rows,
                            cols=k_dim,
                            reads=(Span(xa_bk, orig_a_off, orig_a_off + m_rows * 2 * k_dim),),
                            writes=(Span(xa_bk, a_i8_off, a_i8_off + m_rows * k_dim),),
                            in_row_stride_bytes=2 * k_dim,
                            out_row_stride_bytes=k_dim,
                            scalar0_f32_bits=int(w8_info['inv_scale_a_bits']),
                            scalar1_f32_bits=0,
                            bf16_in=True,
                            bf16_out=False,
                            i8_out=True,
                            kernel_kind='ACT',
                            use_inst_dtype=True,
                            aux_meta=(1 << 26) | OP21_AUX_DTYPE_META_VALID,
                            after=tuple(dict.fromkeys(q_after)),
                        )
                        _ok_qa, _msg_qa = _validate_final_vpu_launch_contract(op21_qa, q_words, imem_depth=cache.depth)
                        if not _ok_qa:
                            raise RuntimeError(f'P1-03/05 W8A8_QUANT_A contract violated on {cmd.name}: {_msg_qa}')
                        grp_cmds.append(op21_qa)
                        _a_key_cur = (xa_bk, a_i8_off, a_i8_off + m_rows * k_dim)
                        w8a8_active_qa_name[_a_key_cur] = op21_qa.name
                        w8a8_active_qa_src[_a_key_cur] = (xa_bk, orig_a_off, orig_a_off + m_rows * 2 * k_dim)
                        op21_lowered += 1
                        vstream_op21_count += 1
                        vpu_kind_counts['ACT'] = vpu_kind_counts.get('ACT', 0) + 1

                    # 2. Prepare per-output-channel fused `deq_scale[n] = scale_a * scale_w[n]` into `X_c[sw_off]`
                    xc_code = 2 if xc_bk == 'X0' else 3
                    sw_sz = int(w8_info['deq_bytes'])
                    sw_span = Span(xc_bk, sw_off, sw_off + sw_sz)
                    op4_sw = TileCommand(
                        name=f'{cmd.name}_w8sw',
                        engine=Engine.DMA,
                        payload=(4, xc_code, int(w8_info['ddr_deq']), sw_off, sw_sz),
                        reads=(Span('DDR', int(w8_info['ddr_deq']), int(w8_info['ddr_deq']) + sw_sz),),
                        writes=(sw_span,),
                    )
                    sw_insert_idx = len(grp_cmds)

                    # 3. WP486 INT8 Morph-PE `OP2`: `A_i8[M, K] @ W_i8[n_eff, K]^T -> INT32 C_i32[M, n_eff]`
                    #    Wave 13 ROI #2: writes `C_i32` IN-PLACE at `orig_c_off` (`c_stride = orig_c_stride`)!
                    c_i32_stride = int(w8_info.get('c_i32_stride', orig_c_stride))
                    deq_out_end = orig_c_off + (m_rows - 1) * orig_c_stride + 4 * n_eff
                    c_i32_span = Span(xc_bk, c_i32_off, c_i32_off + (m_rows - 1) * c_i32_stride + 4 * n_eff)
                    p_i8 = list(cmd.payload)
                    p_i8[2] = (n_eff << 16) | m_rows
                    p_i8[4] = a_i8_off
                    p_i8[6] = c_i32_off
                    p_i8[7] = c_i32_stride
                    b_sp = cmd.reads[1]
                    _a_key_pe = (xa_bk, a_i8_off, a_i8_off + m_rows * k_dim)
                    _pe_after = list(mapped_after)
                    _qa_dep = w8a8_active_qa_name.get(_a_key_pe)
                    if _qa_dep and _qa_dep not in _pe_after:
                        _pe_after.append(_qa_dep)
                    op2_i8_raw = TileCommand(
                        name=f'{cmd.name}_w8pe',
                        engine=Engine.PE,
                        payload=tuple(p_i8),
                        reads=(
                            Span(xa_bk, a_i8_off, a_i8_off + m_rows * k_dim),
                            Span(b_sp.space, b_sp.start, b_sp.start + n_eff * k_dim),
                        ),
                        writes=(c_i32_span,),
                        after=tuple(dict.fromkeys(_pe_after)),
                    )
                    mm_i8 = _select_v9_morph_mode_for_op2(m_rows, n_eff, k_dim, precision_mode='int8')
                    kg_i8 = 64 if (v9_opt_level >= 1 and k_dim >= 64 and (k_dim % 64 == 0)) else 32
                    op2_i8 = upgrade_op2_to_v9_morph_cmd(
                        op2_i8_raw, morph_mode=mm_i8, is_int8=True, is_w4=False, k_group=kg_i8,
                    )
                    grp_cmds.append(op2_i8)
                    op2_upgraded += 1
                    morph_mode_counts[MORPH_MODE_NAMES[mm_i8]] += 1
                    morph_kgroup_counts[kg_i8] = morph_kgroup_counts.get(kg_i8, 0) + 1

                    # 4. On-chip VSTREAM II=1 dequantization (Wave 13/14: optionally FUSED with
                    #    sole dead-intermediate consumer `ELTWISE ADD/MUL`, `ACT`, `FUSED_ELTWISE_ACT`,
                    #    split-fused `SWIGLU(gate, up)`, OR sunk down to `j_cand` when `j_cand` cannot hoist!)
                    dq_fuse_add = False
                    dq_add_bf16 = False
                    dq_fuse_mul = False
                    dq_mul_bf16 = False
                    dq_act_subop: int | None = None
                    dq_bf16_out = False
                    dq_reads: tuple[Span, ...] = (c_i32_span, sw_span)
                    dq_out_span = Span(xc_bk, orig_c_off, deq_out_end)
                    dq_out_stride = orig_c_stride
                    dq_in2_bcast = False
                    dq_in2_use_out_st = False
                    dq_name = f'{cmd.name}_w8dq' if w8_info['mode'] == 'int8_split' else cmd.name
                    dq_extra_after: list[str] = []
                    dq_absorbed_j: int | None = None
                    dq_sink_to_j: int | None = None
                    dq_sink_j_after_raw: list[str] = []
                    dq_sink_j_abs_names: tuple[str, ...] = ()

                    if w8_info['mode'] == 'int8_full' and v9_opt_level >= 2:
                        def _ov_sp(a: Span, b: Span) -> bool:
                            return a.space == b.space and a.start < b.end and b.start < a.end

                        def _eff_access(p_u: int, k_u: int) -> tuple[tuple[Span, ...], tuple[Span, ...], list[tuple[str, int, int]], tuple[str, ...]]:
                            """design P0-03: Unified effective-command reads, raw writes, exact must-write
                            intervals, and `.after` dependencies resolving `removed_i`, `fused_at_j`,
                            `w8a8_fused_prod`, `w8a8_rewritten_op4_4d`, and pending `w8a8_sunk_deq`."""
                            if k_u in removed_i[p_u]:
                                return (), (), [], ()
                            c_u = w8a8_rewritten_op4_4d.get((p_u, k_u), pages_seq[p_u][k_u])
                            f_u = fused_at_j[p_u].get(k_u)
                            fp_u = w8a8_fused_prod.get((p_u, k_u))
                            if f_u is not None:
                                r_list = list(f_u['reads'])
                                w_list = list(f_u['writes'])
                                mw_list: list[tuple[str, int, int]] = [
                                    (w.space, lo, hi)
                                    for w in w_list
                                    for lo, hi in _spec_exact_must_write_intervals(f_u, w)
                                ]
                                a_list = list(f_u['after'])
                            elif fp_u is not None:
                                r_list = list(c_u.reads)
                                w_sp_fp = fp_u['a_i8_span']
                                w_list = [w_sp_fp]
                                mw_list = [(w_sp_fp.space, w_sp_fp.start, w_sp_fp.end)]
                                a_list = list(c_u.after)
                            else:
                                w8_u = real_w8a8_op2_plan.get((p_u, k_u)) if use_real_w8a8 else None
                                if w8_u is not None:
                                    # design P0-03: Model full future W8A8 expansion accesses (`a_i8`, `sw`, `c_i32`)!
                                    # Upward-exposed reads include `a_i8` (when not produced locally) & weight/orig_a;
                                    # raw writes include `sw_u`, `c_i32_u`, and (if `will_qa`) `a_i8_u` so motion checks
                                    # never hoist/sink across future synthesized scratch writes; must-write KILL stays
                                    # strictly conservative (`c_u` only, never assuming future `sw_u` stays unsunk!).
                                    xa_u = w8_u['xa_bank']
                                    xc_u = w8_u['xc_bank']
                                    mr_u = int(w8_u['m_rows'])
                                    kd_u = int(w8_u['k_dim'])
                                    ne_u = int(w8_u['n_eff'])
                                    a_i8_u = Span(xa_u, int(w8_u['a_i8_off']), int(w8_u['a_i8_off']) + mr_u * kd_u)
                                    sw_u = Span(xc_u, int(w8_u['sw_off']), int(w8_u['sw_off']) + int(w8_u['deq_bytes']))
                                    c_i32_st_u = int(w8_u.get('c_i32_stride', w8_u['orig_c_stride']))
                                    c_i32_u = Span(
                                        xc_u, int(w8_u['c_i32_off']),
                                        int(w8_u['c_i32_off']) + (mr_u - 1) * c_i32_st_u + 4 * ne_u,
                                    )
                                    will_qa_u = bool(w8_u.get('need_quant_a')) and (p_u, k_u) not in w8a8_skip_qa
                                    if will_qa_u or w8_u.get('mode') == 'int8_split':
                                        r_list = list(c_u.reads)
                                        if not will_qa_u:
                                            r_list.append(a_i8_u)
                                    else:
                                        r_list = [a_i8_u, *c_u.reads[1:]]
                                    w_list = [*c_u.writes, sw_u, c_i32_u]
                                    if will_qa_u:
                                        w_list.append(a_i8_u)
                                else:
                                    r_list = list(c_u.reads)
                                    w_list = list(c_u.writes)
                                mw_list = [
                                    (w.space, lo, hi)
                                    for w in c_u.writes
                                    for lo, hi in _exact_must_write_intervals(c_u, w)
                                ]
                                a_list = list(c_u.after)
                            if p_u == pg_idx and k_u in w8a8_sunk_deq:
                                sd_u = w8a8_sunk_deq[k_u]
                                r_list.extend(sd_u['dq_reads'])
                                w_list.append(sd_u['op4_sw'].writes[0])
                                w_list.append(sd_u['dq_out_span'])
                                sw_w0 = sd_u['op4_sw'].writes[0]
                                mw_list.append((sw_w0.space, sw_w0.start, sw_w0.end))
                                a_list.extend(sd_u['j_after_raw'])
                            return tuple(r_list), tuple(w_list), mw_list, tuple(a_list)

                        def _sub_rem(rem_iv: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
                            if hi <= lo or not rem_iv:
                                return rem_iv
                            nxt_iv: list[tuple[int, int]] = []
                            for a, b in rem_iv:
                                if hi <= a or lo >= b:
                                    nxt_iv.append((a, b))
                                else:
                                    if a < lo:
                                        nxt_iv.append((a, lo))
                                    if hi < b:
                                        nxt_iv.append((hi, b))
                            return nxt_iv

                        def _c_dead_after_j(j_idx: int) -> bool:
                            rem_iv = [(orig_c_off, deq_out_end)]
                            for p_chk in range(pg_idx, len(pages_seq)):
                                pg_chk = pages_seq[p_chk]
                                st_k = (j_idx + 1) if p_chk == pg_idx else 0
                                for k_chk in range(st_k, len(pg_chk)):
                                    e_reads, _, e_mwrites, _ = _eff_access(p_chk, k_chk)
                                    for r_chk in e_reads:
                                        if r_chk.space == xc_bk and any(a < r_chk.end and r_chk.start < b for a, b in rem_iv):
                                            return False
                                    for msp, mlo, mhi in e_mwrites:
                                        if msp == xc_bk:
                                            rem_iv = _sub_rem(rem_iv, mlo, mhi)
                                            if not rem_iv:
                                                return True
                            return True

                        def _sw_dead_at_j(j_idx: int) -> bool:
                            # Verify `sw_span` holds no live effective SRAM value across `j_idx`
                            # and collides with no active/future `a_i8` or pending sunk `c_i32`/`op4_sw`.
                            if _ov_sp(sw_span, c_i32_span):
                                return False
                            rem_iv = [(sw_span.start, sw_span.end)]
                            for p_chk in range(pg_idx, len(pages_seq)):
                                pg_chk = pages_seq[p_chk]
                                st_k = j_idx if p_chk == pg_idx else 0
                                for k_chk in range(st_k, len(pg_chk)):
                                    e_reads, _, e_mwrites, _ = _eff_access(p_chk, k_chk)
                                    for r_chk in e_reads:
                                        if r_chk.space == xc_bk and any(a < r_chk.end and r_chk.start < b for a, b in rem_iv):
                                            return False
                                    for msp, mlo, mhi in e_mwrites:
                                        if msp == xc_bk:
                                            rem_iv = _sub_rem(rem_iv, mlo, mhi)
                                            if not rem_iv:
                                                break
                                if not rem_iv:
                                    break
                            for (abk, as0, as1) in w8a8_active_qa_name:
                                if abk == xc_bk and as0 < sw_span.end and sw_span.start < as1:
                                    return False
                            for (p_o, k_o), w8_o in real_w8a8_op2_plan.items():
                                if p_o == pg_idx and k_o >= j_idx and w8_o['xa_bank'] == xc_bk:
                                    ao0 = int(w8_o['a_i8_off'])
                                    ao1 = ao0 + int(w8_o['m_rows']) * int(w8_o['k_dim'])
                                    if ao0 < sw_span.end and sw_span.start < ao1:
                                        return False
                            for j_other, sd_o in w8a8_sunk_deq.items():
                                if j_other != j_idx:
                                    if _ov_sp(sd_o['c_i32_span'], sw_span) or _ov_sp(sd_o['op4_sw'].writes[0], sw_span):
                                        return False
                            return True

                        act_hw_map = {
                            0: VPU_HW_ACT_SILU,
                            1: VPU_HW_ACT_QGELU,
                            2: VPU_HW_ACT_GELU_TANH,
                            3: VPU_HW_ACT_TANH,
                            4: VPU_HW_ACT_GELU_ERF,
                            5: VPU_HW_ACT_SIGMOID,
                        }
                        # Scan forward in current page using effective accesses for the unique first consumer of `orig_c_span`
                        j_cand: int | None = None
                        for k_scan in range(cmd_idx + 1, len(pg)):
                            e_reads, e_writes, _, e_after = _eff_access(pg_idx, k_scan)
                            if not e_reads and not e_writes and not e_after:
                                continue
                            if any(_ov_sp(r, dq_out_span) for r in e_reads):
                                j_cand = k_scan
                                break
                            if any(_ov_sp(w, dq_out_span) for w in e_writes):
                                break
                            if cmd.name in e_after:
                                break
                        if (
                            j_cand is not None
                            and j_cand not in w8a8_sunk_deq
                            and (pg_idx, j_cand) not in w8a8_fused_prod
                            and _c_dead_after_j(j_cand)
                        ):
                            if not any(cmd.name in _eff_access(pg_idx, m)[3] for m in range(j_cand + 1, len(pg))):
                                j_spec = fused_at_j[pg_idx].get(j_cand)
                                if j_spec is None:
                                    j_spec = _parse_comp_to_vpu_spec(pg[j_cand])
                                if (
                                    j_spec is not None
                                    and j_spec['x_group'] == xc_bk
                                    and j_spec['rows'] == m_rows
                                    and j_spec['cols'] == n_eff
                                    and j_spec['in_stride'] == orig_c_stride
                                    and len(j_spec['writes']) == 1
                                    and j_spec['writes'][0].space == xc_bk
                                ):
                                    jk = j_spec['kernel_kind']
                                    j_out_sp = j_spec['writes'][0]
                                    j_out_st = int(j_spec['out_stride'])
                                    j_bf16_o = bool(j_spec['bf16_out'])
                                    c_matches = [
                                        idx for idx, r in enumerate(j_spec['reads'])
                                        if (r.space, r.start, r.end) == (dq_out_span.space, dq_out_span.start, dq_out_span.end)
                                    ]
                                    # Wave 14: Split-fuse `SWIGLU(gate, up)` when `gate` is lowered first:
                                    # `DEQ_gate` computes `SiLU(dequant(gate))` in-place (no hoist!), and
                                    # `j_cand` is rewritten to `ELTWISE(MUL, up, silu_gate)` so `DEQ_up`
                                    # immediately absorbs the `MUL` into 1-pass `II=1` `VI2F * RB(sw) * silu_gate`!
                                    if (
                                        jk == 'SWIGLU'
                                        and len(c_matches) == 1
                                        and c_matches[0] == 0
                                        and j_cand not in fused_at_j[pg_idx]
                                        and len(j_spec['reads']) == 2
                                        and not j_spec['bf16_in']
                                        and not j_spec['bf16_in1']
                                        and int(j_spec.get('in1_stride', orig_c_stride)) == orig_c_stride
                                        and not _ov_sp(j_spec['reads'][0], j_spec['reads'][1])
                                    ):
                                        dq_act_subop = VPU_HW_ACT_SILU
                                        gate_sp, up_sp = j_spec['reads'][0], j_spec['reads'][1]
                                        fused_at_j[pg_idx][j_cand] = {
                                            **j_spec,
                                            'kernel_kind': 'ELTWISE',
                                            'reads': (up_sp, gate_sp),
                                            'in_stride': orig_c_stride,
                                            'in1_stride': orig_c_stride,
                                            'out_stride': j_out_st,
                                            'bf16_in': False,
                                            'bf16_in1': False,
                                            'bf16_in2': False,
                                            'bf16_out': j_bf16_o,
                                            'in1_bcast': False,
                                            'in1_use_out_stride': False,
                                            'in2_bcast': False,
                                            'in2_use_out_stride': False,
                                            'in1_u8_mask': False,
                                            'use_inst_dtype': j_bf16_o,
                                            'scalar0': 0,
                                            'scalar1': 0,
                                            'scalar_lane': None,
                                            'submode': 1,  # MUL!
                                            'has_mask': False,
                                            'aux_meta': 1,
                                        }
                                        vpu_fusion_counts['W8A8_DEQUANT_SWIGLU_GATE'] = (
                                            vpu_fusion_counts.get('W8A8_DEQUANT_SWIGLU_GATE', 0) + 1
                                        )
                                    elif len(c_matches) == 1 and not _ov_sp(sw_span, j_out_sp):
                                        c_idx_in_j = c_matches[0]
                                        other_reads = [r for idx, r in enumerate(j_spec['reads']) if idx != c_idx_in_j]
                                        if not any(_ov_sp(sw_span, r) for r in other_reads):
                                            # Check hoisting `j_cand` to `cmd_idx` using EFFECTIVE accesses;
                                            # if blocked, verify `c_i32_span` & `sw_span` safety before sinking!
                                            inter_names = {pg[m].name for m in range(cmd_idx + 1, j_cand) if m not in removed_i[pg_idx]}
                                            for m in range(cmd_idx + 1, j_cand):
                                                if m in fused_at_j[pg_idx]:
                                                    inter_names.update(fused_at_j[pg_idx][m].get('absorbed_names', ()))
                                            j_aft_clean = [a for a in j_spec['after'] if a != cmd.name]
                                            safe_hoist = not any(a in inter_names for a in j_aft_clean)
                                            if safe_hoist:
                                                for m in range(cmd_idx + 1, j_cand):
                                                    m_reads, m_writes, _, _ = _eff_access(pg_idx, m)
                                                    if any(_ov_sp(w, r) for w in m_writes for r in other_reads):
                                                        safe_hoist = False
                                                        break
                                                    if any(_ov_sp(r, j_out_sp) for r in m_reads) or any(_ov_sp(w, j_out_sp) for w in m_writes):
                                                        safe_hoist = False
                                                        break
                                            c_i32_intact = True
                                            if not safe_hoist:
                                                for m in range(cmd_idx + 1, j_cand):
                                                    m_reads, m_writes, _, _ = _eff_access(pg_idx, m)
                                                    if any(_ov_sp(s, c_i32_span) for s in (*m_reads, *m_writes)):
                                                        c_i32_intact = False
                                                        break
                                                if c_i32_intact:
                                                    for sd_o in w8a8_sunk_deq.values():
                                                        if _ov_sp(sd_o['c_i32_span'], c_i32_span) or _ov_sp(sd_o['op4_sw'].writes[0], c_i32_span):
                                                            c_i32_intact = False
                                                            break
                                            safe_sink = (not safe_hoist) and c_i32_intact and _sw_dead_at_j(j_cand)
                                            if safe_hoist or safe_sink:
                                                matched_fuse = False

                                                def _dq_inplace_ok(out_sp: Span, out_st: int) -> bool:
                                                    # design P1-07: Dequant output may alias ONLY primary operand r0 (`c_i32_span`)
                                                    # under strictly monotonic forward-streaming in-place layout (`start` equal,
                                                    # `out_st <= c_i32_stride`, `out_end <= c_i32_end`, `out_el <= 4`).
                                                    if _ov_sp(sw_span, out_sp):
                                                        return False
                                                    if not _ov_sp(c_i32_span, out_sp):
                                                        return True
                                                    return (
                                                        out_sp.start == c_i32_span.start
                                                        and out_sp.end <= c_i32_span.end
                                                        and (m_rows <= 1 or out_st <= c_i32_stride)
                                                    )

                                                if jk == 'ACT' and j_spec['submode'] in act_hw_map and len(j_spec['reads']) == 1:
                                                    need_inst_dt = j_bf16_o
                                                    rb_ok = (not need_inst_dt) or (
                                                        j_out_sp.start + (m_rows - 1) * j_out_st + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                        and orig_c_off + (m_rows - 1) * orig_c_stride + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                        and sw_off + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                    )
                                                    if rb_ok and _dq_inplace_ok(j_out_sp, j_out_st):
                                                        dq_act_subop = act_hw_map[j_spec['submode']]
                                                        dq_bf16_out = j_bf16_o
                                                        dq_out_span = j_out_sp
                                                        dq_out_stride = j_out_st
                                                        dq_name = pg[j_cand].name
                                                        matched_fuse = True
                                                elif (
                                                    (
                                                        (jk in ('ELTWISE', 'FUSED_ELTWISE_ACT') and (j_spec['submode'] & 1) == 0)
                                                        or (jk == 'ELTWISE' and (j_spec['submode'] & 1) == 1)
                                                    )
                                                    and j_spec.get('scalar_lane') is None
                                                    and not j_spec.get('in1_u8_mask')
                                                    and len(j_spec['reads']) == 2
                                                ):
                                                    is_mul_j = (jk == 'ELTWISE' and (j_spec['submode'] & 1) == 1)
                                                    act_k = ((j_spec['submode'] >> 1) & 0x7) if jk == 'FUSED_ELTWISE_ACT' else None
                                                    if act_k is None or act_k in act_hw_map:
                                                        o_idx = 1 - c_idx_in_j
                                                        o_sp = j_spec['reads'][o_idx]
                                                        o_bf16 = bool(j_spec['bf16_in1'] if o_idx == 1 else j_spec['bf16_in'])
                                                        o_bcast = bool(j_spec['in1_bcast'] if o_idx == 1 else False)
                                                        o_use_out = bool(j_spec.get('in1_use_out_stride', False) if o_idx == 1 else False)
                                                        stride_ok = True
                                                        if not o_bcast and o_idx == 1 and not o_use_out:
                                                            o_st_raw = int(j_spec.get('in1_stride', orig_c_stride))
                                                            if o_st_raw == 0:
                                                                o_bcast = True
                                                            elif o_st_raw == j_out_st and o_st_raw != orig_c_stride:
                                                                o_use_out = True
                                                            elif o_st_raw != orig_c_stride:
                                                                stride_ok = False
                                                        if stride_ok:
                                                            need_inst_dt = j_bf16_o or o_bf16
                                                            o_span_b = 0 if o_bcast else (m_rows - 1) * (j_out_st if o_use_out else orig_c_stride)
                                                            rb_ok = (not need_inst_dt) or (
                                                                j_out_sp.start + (m_rows - 1) * j_out_st + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                                and orig_c_off + (m_rows - 1) * orig_c_stride + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                                and sw_off + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                                and o_sp.start + o_span_b + align(4 * n_eff, 16) <= CAPACITY[xc_bk]
                                                            )
                                                            if (
                                                                rb_ok
                                                                and not _ov_sp(o_sp, c_i32_span)
                                                                and not _ov_sp(o_sp, j_out_sp)
                                                                and _dq_inplace_ok(j_out_sp, j_out_st)
                                                            ):
                                                                if is_mul_j:
                                                                    dq_fuse_mul = True
                                                                    dq_mul_bf16 = o_bf16
                                                                else:
                                                                    dq_fuse_add = True
                                                                    dq_add_bf16 = o_bf16
                                                                    dq_act_subop = act_hw_map[act_k] if act_k is not None else None
                                                                dq_bf16_out = j_bf16_o
                                                                dq_reads = (c_i32_span, sw_span, o_sp)
                                                                dq_out_span = j_out_sp
                                                                dq_out_stride = j_out_st
                                                                dq_in2_bcast = o_bcast
                                                                dq_in2_use_out_st = o_use_out
                                                                dq_name = pg[j_cand].name
                                                                matched_fuse = True
                                                if matched_fuse:
                                                    if safe_hoist:
                                                        dq_extra_after = [cmd_name_map.get(a, a) for a in j_aft_clean]
                                                        dq_absorbed_j = j_cand
                                                    else:
                                                        dq_sink_to_j = j_cand
                                                        dq_sink_j_after_raw = list(j_aft_clean)
                                                        dq_sink_j_abs_names = tuple(j_spec.get('absorbed_names', ()))

                    _a_key_ct = (xa_bk, a_i8_off, a_i8_off + m_rows * k_dim)
                    if dq_sink_to_j is not None:
                        # Sink `op4_sw + op21_dq` cleanly down to `j_cand` (only emit `qa + op2_i8` here!).
                        w8a8_sunk_deq[dq_sink_to_j] = {
                            'orig_pe_name': cmd.name,
                            'op2_i8_name': op2_i8.name,
                            'op4_sw': op4_sw,
                            'xc_bk': xc_bk,
                            'm_rows': m_rows,
                            'n_eff': n_eff,
                            'c_i32_span': c_i32_span,
                            'c_i32_stride': c_i32_stride,
                            'dq_bf16_out': dq_bf16_out,
                            'dq_fuse_add': dq_fuse_add,
                            'dq_add_bf16': dq_add_bf16,
                            'dq_fuse_mul': dq_fuse_mul,
                            'dq_mul_bf16': dq_mul_bf16,
                            'dq_act_subop': dq_act_subop,
                            'dq_reads': dq_reads,
                            'dq_out_span': dq_out_span,
                            'dq_out_stride': dq_out_stride,
                            'dq_in2_bcast': dq_in2_bcast,
                            'dq_in2_use_out_st': dq_in2_use_out_st,
                            'dq_name': dq_name,
                            'j_after_raw': dq_sink_j_after_raw,
                            'j_abs_names': dq_sink_j_abs_names,
                        }
                        cmd_name_map[cmd.name] = op2_i8.name
                        op2_i8_contract_entry = {
                            'orig_a_span': w8a8_active_qa_src.get(_a_key_ct, (xa_bk, orig_a_off, orig_a_off + m_rows * 2 * k_dim)),
                            'qa_name': w8a8_active_qa_name.get(_a_key_ct),
                            'inv_scale_a_bits': int(w8_info['inv_scale_a_bits']),
                            'sw_span': (xc_bk, sw_off, sw_off + sw_sz),
                            'sw_ddr': int(w8_info['ddr_deq']),
                            'sw_name': op4_sw.name,
                            'c_i32_span': (c_i32_span.space, c_i32_span.start, c_i32_span.end),
                            'dq_name': dq_name,
                            'dq_lpi': None,
                        }
                        _flush_if_full(len(grp_cmds))
                        op2_lpi = len(lowered_pages)
                        w8a8_sunk_deq[dq_sink_to_j]['contract_key'] = (op2_lpi, op2_i8.name)
                        w8a8_op2_contracts[(op2_lpi, op2_i8.name)] = op2_i8_contract_entry
                        for gc in grp_cmds:
                            cur_page.append(_prune_after_for_cur(gc))
                        continue

                    grp_cmds.insert(sw_insert_idx, op4_sw)
                    dq_preload_rb = bool((dq_fuse_add or dq_fuse_mul) and n_eff <= 4096)
                    dq_in2_bf16 = bool(dq_add_bf16 or dq_mul_bf16)
                    dq_flat_vecs = _w8a8_dq_flat_vecs(
                        m_rows, n_eff, c_i32_stride, dq_out_stride, dq_bf16_out,
                        bool(dq_fuse_add or dq_fuse_mul), dq_in2_bcast, dq_in2_bf16,
                        dq_in2_use_out_st, dq_preload_rb,
                    )
                    d_words, d_val = build_v10_w8a8_dequant_c_imem(
                        bf16_out=dq_bf16_out,
                        fuse_add=dq_fuse_add,
                        add_bf16=dq_add_bf16,
                        fuse_mul=dq_fuse_mul,
                        mul_bf16=dq_mul_bf16,
                        act_subop=dq_act_subop,
                        preload_sw_rb=dq_preload_rb,
                        flat_vecs=dq_flat_vecs,
                    )
                    d_key = (
                        'v10_w8a8_dequant_c', dq_bf16_out, dq_fuse_add, dq_add_bf16,
                        dq_fuse_mul, dq_mul_bf16, dq_act_subop, dq_preload_rb, dq_flat_vecs,
                    )
                    d_entry, d_hit = cache.lookup_or_allocate(
                        cache_key=d_key, kernel_kind='ELTWISE', unrelocated_words=d_words,
                        validation=d_val, alloc_ddr_fn=_alloc_imem_blob,
                    )
                    d_after = [op2_i8.name, op4_sw.name, *dq_extra_after]
                    if not d_hit:
                        op20_d = make_op20_command(
                            d_entry.load_cmd_name,
                            ddr_src_byte=d_entry.ddr_src_byte,
                            imem_dst_word=d_entry.start_pc,
                            num_words=d_entry.imem_words,
                            kernel_hash32=d_entry.kernel_hash32,
                            hp4_burst=True,
                            invalidate_tag=d_entry.eviction_reset,
                        )
                        grp_cmds.append(op20_d)
                        page_loaded_cmds[d_key] = op20_d.name
                        d_after.append(op20_d.name)
                    elif d_key in page_loaded_cmds:
                        d_after.append(page_loaded_cmds[d_key])
                    dq_in2_bf16 = bool(dq_add_bf16 or dq_mul_bf16)
                    dq_use_inst_dt = bool(dq_bf16_out or dq_in2_bf16)
                    dq_aux = (
                        (1 << 26)
                        | OP21_AUX_DTYPE_META_VALID
                        | (OP21_AUX_IN2_BF16 if dq_in2_bf16 else 0)
                    )
                    op21_dq = make_op21_command(
                        dq_name,
                        x_group=xc_bk,
                        start_pc=d_entry.start_pc,
                        imem_words=d_entry.imem_words,
                        kernel_hash32=d_entry.kernel_hash32,
                        rows=m_rows,
                        cols=n_eff,
                        reads=dq_reads,
                        writes=(dq_out_span,),
                        in_row_stride_bytes=c_i32_stride,
                        out_row_stride_bytes=dq_out_stride,
                        bf16_in=False,
                        bf16_out=dq_bf16_out,
                        kernel_kind='ELTWISE',
                        in1_broadcast_row=True,
                        in2_broadcast_row=dq_in2_bcast,
                        in2_use_out_stride=dq_in2_use_out_st,
                        use_inst_dtype=dq_use_inst_dt,
                        aux_meta=dq_aux,
                        after=tuple(dict.fromkeys(d_after)),
                    )
                    _ok_dq, _msg_dq = _validate_final_vpu_launch_contract(op21_dq, d_words, imem_depth=cache.depth)
                    if not _ok_dq:
                        raise RuntimeError(f'P1-03/05 W8A8_DEQUANT contract violated on {dq_name}: {_msg_dq}')
                    grp_cmds.append(op21_dq)
                    if dq_absorbed_j is not None:
                        removed_i[pg_idx].add(dq_absorbed_j)
                        cmd_name_map[cmd.name] = op21_dq.name
                        cmd_name_map[pg[dq_absorbed_j].name] = op21_dq.name
                        vpu_fusion_counts['W8A8_DEQUANT_FUSED'] = vpu_fusion_counts.get('W8A8_DEQUANT_FUSED', 0) + 1
                    op2_i8_contract_entry = {
                        'orig_a_span': w8a8_active_qa_src.get(_a_key_ct, (xa_bk, orig_a_off, orig_a_off + m_rows * 2 * k_dim)),
                        'qa_name': w8a8_active_qa_name.get(_a_key_ct),
                        'inv_scale_a_bits': int(w8_info['inv_scale_a_bits']),
                        'sw_span': (xc_bk, sw_off, sw_off + sw_sz),
                        'sw_ddr': int(w8_info['ddr_deq']),
                        'sw_name': op4_sw.name,
                        'c_i32_span': (c_i32_span.space, c_i32_span.start, c_i32_span.end),
                        'dq_name': op21_dq.name,
                    }
                    op21_lowered += 1
                    vstream_op21_count += 1
                    vpu_kind_counts['ELTWISE'] = vpu_kind_counts.get('ELTWISE', 0) + 1

                    # 5. Odd-16 split BF16 tail (`16` cols, exact original BF16 A & W -> FP32 `orig_c_off + 4*n_eff`)
                    if w8_info['mode'] == 'int8_split':
                        b_tail_addr = int(w8_info['b_tail_packed'])
                        c_tail_addr = orig_c_off + 4 * n_eff
                        p_lo = list(cmd.payload)
                        p_lo[2] = (16 << 16) | m_rows
                        p_lo[5] = b_tail_addr
                        p_lo[6] = c_tail_addr
                        cmd_lo_raw = TileCommand(
                            name=cmd.name,
                            engine=Engine.PE,
                            payload=tuple(p_lo),
                            reads=(cmd.reads[0], Span(b_sp.space, b_tail_addr, b_tail_addr + 16 * 2 * k_dim)),
                            writes=(Span(xc_bk, c_tail_addr, c_tail_addr + (m_rows - 1) * orig_c_stride + 64),),
                            after=(op21_dq.name,),
                        )
                        mm_lo = _select_v9_morph_mode_for_op2(m_rows, 16, k_dim, precision_mode='bf16')
                        kg_lo = 64 if (v9_opt_level >= 1 and k_dim >= 64) else 32
                        up_lo = upgrade_op2_to_v9_morph_cmd(
                            cmd_lo_raw, morph_mode=mm_lo, is_int8=False, is_w4=False, k_group=kg_lo,
                        )
                        grp_cmds.append(up_lo)
                        op2_upgraded += 1
                        morph_mode_counts[MORPH_MODE_NAMES[mm_lo]] += 1
                        morph_kgroup_counts[kg_lo] = morph_kgroup_counts.get(kg_lo, 0) + 1

                    _flush_if_full(len(grp_cmds))
                    op2_i8_contract_entry['dq_lpi'] = len(lowered_pages)
                    w8a8_op2_contracts[(len(lowered_pages), op2_i8.name)] = op2_i8_contract_entry
                    for gc in grp_cmds:
                        cur_page.append(_prune_after_for_cur(gc))
                    continue

                # Non-real-W8A8 path: under `use_real_w8a8=True` (`stream`), any uncalibrated/dynamic/tight OP2
                # cleanly fails closed to BF16 (`is_int8=False`, ZERO fake INT8!).
                can_i8_base = (
                    (eff_prec == 'int8')
                    and (not use_real_w8a8)
                    and (not is_w4)
                    and ((cmd.payload[1] & OP2_FLAG_BF16_OUT) == 0)  # bit 3 (`8`): 32-bit output required by record_check.sv:127,133 (`!(int8 && bf16_out)`)
                    and (cmd.payload[7] >= 4 * n_cols)
                    and (k_dim >= 32)
                    and (k_dim % 32 == 0)
                )
                is_int8 = can_i8_base and (n_cols % 32 == 0)
                # Wave 8A Breakthrough 4 + Wave 10A Breakthrough 1:
                # Odd-16 panel width (`N = 32*q + 16 >= 48`): split into `(N-16, WP486 INT8) + (16, BF16 tail)`
                # with packed `1 B/elem` head + `2 B/elem` tail DMA (`(n_hi+32)*K` instead of `2*N*K`).
                if (
                    can_i8_base
                    and (n_cols >= 48)
                    and (n_cols % 32 == 16)
                    and ((pg_idx, cmd_idx) in packed_split_b_tail)
                    and len(cmd.reads) == 2
                    and len(cmd.writes) == 1
                ):
                    n_hi = n_cols - 16
                    a_sp, b_sp = cmd.reads[0], cmd.reads[1]
                    c_sp = cmd.writes[0]
                    mapped_after = tuple(cmd_name_map.get(a, a) for a in cmd.after)
                    # Head: n_hi (divisible by 32) in hardware WP486 INT8
                    p_hi = list(cmd.payload)
                    p_hi[2] = (n_hi << 16) | m_rows
                    cmd_hi_raw = TileCommand(
                        name=f'{cmd.name}_i8hi',
                        engine=Engine.PE,
                        payload=tuple(p_hi),
                        reads=(a_sp, Span(b_sp.space, b_sp.start, b_sp.start + n_hi * k_dim)),
                        writes=(c_sp,),
                        after=mapped_after,
                    )
                    mm_hi = _select_v9_morph_mode_for_op2(m_rows, n_hi, k_dim, precision_mode='int8')
                    kg_hi = 64 if (v9_opt_level >= 1 and k_dim >= 64 and (k_dim % 64 == 0)) else 32
                    up_hi = upgrade_op2_to_v9_morph_cmd(
                        cmd_hi_raw, morph_mode=mm_hi, is_int8=True, is_w4=False, k_group=kg_hi,
                    )
                    # Tail: trailing 16 columns in BF16 (packed at `sram + n_hi*K` when DMA was compacted!)
                    b_tail_addr = packed_split_b_tail.get((pg_idx, cmd_idx), cmd.payload[5] + n_hi * 2 * k_dim)
                    c_tail_addr = cmd.payload[6] + n_hi * 4
                    p_lo = list(cmd.payload)
                    p_lo[2] = (16 << 16) | m_rows
                    p_lo[5] = b_tail_addr
                    p_lo[6] = c_tail_addr
                    cmd_lo_raw = TileCommand(
                        name=cmd.name,
                        engine=Engine.PE,
                        payload=tuple(p_lo),
                        reads=(a_sp, Span(b_sp.space, b_tail_addr, b_tail_addr + 16 * 2 * k_dim)),
                        writes=(c_sp,),
                        after=(up_hi.name,),
                    )
                    mm_lo = _select_v9_morph_mode_for_op2(m_rows, 16, k_dim, precision_mode='bf16')
                    kg_lo = 64 if (v9_opt_level >= 1 and k_dim >= 64) else 32
                    up_lo = upgrade_op2_to_v9_morph_cmd(
                        cmd_lo_raw, morph_mode=mm_lo, is_int8=False, is_w4=False, k_group=kg_lo,
                    )
                    _flush_if_full(2)
                    cur_page.append(_prune_after_for_cur(up_hi))
                    cur_page.append(_prune_after_for_cur(up_lo))
                    op2_upgraded += 2
                    morph_mode_counts[MORPH_MODE_NAMES[mm_hi]] += 1
                    morph_mode_counts[MORPH_MODE_NAMES[mm_lo]] += 1
                    morph_kgroup_counts[kg_hi] = morph_kgroup_counts.get(kg_hi, 0) + 1
                    morph_kgroup_counts[kg_lo] = morph_kgroup_counts.get(kg_lo, 0) + 1
                else:
                    prec_for_sel = 'int8' if is_int8 else ('w4_g32' if is_w4 else 'bf16')
                    mmode = _select_v9_morph_mode_for_op2(
                        m_rows, n_cols, k_dim, precision_mode=prec_for_sel,
                        enable_m1_fold=enable_m1_fold,
                    )
                    if is_w4:
                        k_group = 32
                    elif v9_opt_level >= 1 and k_dim >= 64 and not (is_int8 and (k_dim % 64 != 0)):
                        k_group = 64
                    else:
                        # Keep k_group_enc=1 (`32`) even for K=16 so flags[13:8]!=0 under V9_STRIP_LEGACY=1;
                        # RTL `matrix_morph_pe_frontend.sv:164` automatically clamps next_stripe_k = min(32, k_rem) = 16!
                        k_group = 32
                    use_m1_fold = bool(
                        enable_m1_fold
                        and m_rows == 1
                        and is_w4
                        and (not is_int8)
                        and mmode == MORPH_MODE_4X64
                        and k_group == 32
                    )
                    cmd_for_up = cmd
                    if is_int8 and len(cmd.reads) == 2 and cmd.reads[1].space in ('W0', 'W1'):
                        b_sp = cmd.reads[1]
                        if b_sp.end > b_sp.start + n_cols * k_dim:
                            cmd_for_up = replace(
                                cmd,
                                reads=(cmd.reads[0], Span(b_sp.space, b_sp.start, b_sp.start + n_cols * k_dim)),
                            )
                    up_cmd = upgrade_op2_to_v9_morph_cmd(
                        cmd_for_up,
                        morph_mode=mmode,
                        is_int8=is_int8,
                        is_w4=is_w4,
                        k_group=k_group,
                        gemv_m1_fold=use_m1_fold,
                    )
                    _flush_if_full(1)
                    cur_page.append(_prune_after_for_cur(up_cmd))
                    op2_upgraded += 1
                    if use_m1_fold:
                        op2_m1_fold_count += 1
                    morph_mode_counts[MORPH_MODE_NAMES[mmode]] += 1
                    morph_kgroup_counts[k_group] = morph_kgroup_counts.get(k_group, 0) + 1
            elif cmd.engine == Engine.COMP:
                if op == OP_VPU_LAUNCH:
                    kinfo = decode_op21_vpu_launch(cmd.payload)
                    pre = pre_op20_map.get(kinfo['kernel_hash32'])
                    if pre is not None:
                        entry, orig_ld_name, ckey = pre
                        p_new = list(cmd.payload)
                        p_new[2] = (entry.start_pc & 0xFFFF) | ((entry.imem_words & 0xFFFF) << 16)
                        p_new[3] = entry.kernel_hash32
                        aft = tuple(a for a in cmd.after if a != orig_ld_name)
                        if ckey in page_loaded_cmds and page_loaded_cmds[ckey] not in aft:
                            aft = (*aft, page_loaded_cmds[ckey])
                        rel_cmd = replace(cmd, payload=tuple(p_new), after=aft)
                    else:
                        rel_cmd = cmd
                    _flush_if_full(1)
                    cur_page.append(_prune_after_for_cur(rel_cmd))
                    op21_lowered += 1
                    kk = kinfo['kernel_kind']
                    vpu_kind_counts[kk] = vpu_kind_counts.get(kk, 0) + 1
                    if (kinfo['aux_meta'] >> 26) & 1:
                        vstream_op21_count += 1
                    continue
                if cmd_idx in w8a8_sunk_deq:
                    sd = w8a8_sunk_deq.pop(cmd_idx)
                    sd_preload_rb = bool((sd['dq_fuse_add'] or sd['dq_fuse_mul']) and sd['n_eff'] <= 4096)
                    sd_in2_bf16 = bool(sd['dq_add_bf16'] or sd['dq_mul_bf16'])
                    sd_flat_vecs = _w8a8_dq_flat_vecs(
                        sd['m_rows'], sd['n_eff'], sd['c_i32_stride'], sd['dq_out_stride'], sd['dq_bf16_out'],
                        bool(sd['dq_fuse_add'] or sd['dq_fuse_mul']), sd['dq_in2_bcast'], sd_in2_bf16,
                        sd['dq_in2_use_out_st'], sd_preload_rb,
                    )
                    sd_words, sd_val = build_v10_w8a8_dequant_c_imem(
                        bf16_out=sd['dq_bf16_out'],
                        fuse_add=sd['dq_fuse_add'],
                        add_bf16=sd['dq_add_bf16'],
                        fuse_mul=sd['dq_fuse_mul'],
                        mul_bf16=sd['dq_mul_bf16'],
                        act_subop=sd['dq_act_subop'],
                        preload_sw_rb=sd_preload_rb,
                        flat_vecs=sd_flat_vecs,
                    )
                    sd_key = (
                        'v10_w8a8_dequant_c', sd['dq_bf16_out'], sd['dq_fuse_add'], sd['dq_add_bf16'],
                        sd['dq_fuse_mul'], sd['dq_mul_bf16'], sd['dq_act_subop'], sd_preload_rb, sd_flat_vecs,
                    )
                    sd_entry, sd_hit = cache.lookup_or_allocate(
                        cache_key=sd_key, kernel_kind='ELTWISE', unrelocated_words=sd_words,
                        validation=sd_val, alloc_ddr_fn=_alloc_imem_blob,
                    )
                    sd_cmds: list[TileCommand] = [sd['op4_sw']]
                    sd_after = [
                        *(cmd_name_map.get(a, a) for a in sd['j_after_raw']),
                        sd['op2_i8_name'],
                        sd['op4_sw'].name,
                    ]
                    if not sd_hit:
                        sd_op20 = make_op20_command(
                            sd_entry.load_cmd_name,
                            ddr_src_byte=sd_entry.ddr_src_byte,
                            imem_dst_word=sd_entry.start_pc,
                            num_words=sd_entry.imem_words,
                            kernel_hash32=sd_entry.kernel_hash32,
                            hp4_burst=True,
                            invalidate_tag=sd_entry.eviction_reset,
                        )
                        sd_cmds.append(sd_op20)
                        page_loaded_cmds[sd_key] = sd_op20.name
                        sd_after.append(sd_op20.name)
                    elif sd_key in page_loaded_cmds:
                        sd_after.append(page_loaded_cmds[sd_key])
                    sd_in2_bf16 = bool(sd['dq_add_bf16'] or sd['dq_mul_bf16'])
                    sd_use_inst_dt = bool(sd['dq_bf16_out'] or sd_in2_bf16)
                    sd_aux = (
                        (1 << 26)
                        | OP21_AUX_DTYPE_META_VALID
                        | (OP21_AUX_IN2_BF16 if sd_in2_bf16 else 0)
                    )
                    sd_op21 = make_op21_command(
                        sd['dq_name'],
                        x_group=sd['xc_bk'],
                        start_pc=sd_entry.start_pc,
                        imem_words=sd_entry.imem_words,
                        kernel_hash32=sd_entry.kernel_hash32,
                        rows=sd['m_rows'],
                        cols=sd['n_eff'],
                        reads=sd['dq_reads'],
                        writes=(sd['dq_out_span'],),
                        in_row_stride_bytes=sd['c_i32_stride'],
                        out_row_stride_bytes=sd['dq_out_stride'],
                        bf16_in=False,
                        bf16_out=sd['dq_bf16_out'],
                        kernel_kind='ELTWISE',
                        in1_broadcast_row=True,
                        in2_broadcast_row=sd['dq_in2_bcast'],
                        in2_use_out_stride=sd['dq_in2_use_out_st'],
                        use_inst_dtype=sd_use_inst_dt,
                        aux_meta=sd_aux,
                        after=tuple(dict.fromkeys(sd_after)),
                    )
                    _ok_sd, _msg_sd = _validate_final_vpu_launch_contract(sd_op21, sd_words, imem_depth=cache.depth)
                    if not _ok_sd:
                        raise RuntimeError(f'P1-03/05 sunk W8A8_DEQUANT contract violated on {sd["dq_name"]}: {_msg_sd}')
                    sd_cmds.append(sd_op21)
                    _flush_if_full(len(sd_cmds))
                    # design R3-P1-02: Record sunk dequantizer's OWN final lowered-page index (may split across pages!).
                    w8a8_op2_contracts[sd['contract_key']]['dq_lpi'] = len(lowered_pages)
                    for sc in sd_cmds:
                        cur_page.append(_prune_after_for_cur(sc))
                    cmd_name_map[sd['orig_pe_name']] = sd_op21.name
                    cmd_name_map[cmd.name] = sd_op21.name
                    for _ab_n in sd['j_abs_names']:
                        cmd_name_map[_ab_n] = sd_op21.name
                    op21_lowered += 1
                    vstream_op21_count += 1
                    vpu_kind_counts['ELTWISE'] = vpu_kind_counts.get('ELTWISE', 0) + 1
                    vpu_fusion_counts['W8A8_DEQUANT_FUSED'] = vpu_fusion_counts.get('W8A8_DEQUANT_FUSED', 0) + 1
                    continue
                if cmd_idx in fused_at_j[pg_idx]:
                    _fsp_emit = fused_at_j[pg_idx][cmd_idx]
                    new_cmds = _emit_v9_op21_from_spec(
                        _fsp_emit,
                        cache=cache,
                        alloc_ddr_fn=_alloc_imem_blob,
                        page_loaded_cmds=page_loaded_cmds,
                        cmd_name_map=cmd_name_map,
                        v9_opt_level=v9_opt_level,
                        sanitize_int8_bf16=sanitize_int8_bf16,
                        use_vstream=use_vstream,
                    )
                    for _ab_n in _fsp_emit.get('absorbed_names', ()):
                        cmd_name_map[_ab_n] = new_cmds[-1].name
                    did_lower = True
                elif (pg_idx, cmd_idx) in w8a8_fused_prod:
                    _rn_sp = _parse_comp_to_vpu_spec(cmd)
                    _rn_fi = w8a8_fused_prod[(pg_idx, cmd_idx)]
                    _fp_kind = _rn_fi['kind']
                    _fp_r, _fp_c = int(_rn_sp['rows']), int(_rn_sp['cols'])
                    _fp_in_rb = align((2 if _rn_sp['bf16_in'] else 4) * _fp_c, 16)
                    if _fp_kind == 'LAYERNORM':
                        _rn_words, _rn_val = build_v10_vstream_kernel_imem(
                            _fp_kind, rows=_fp_r, cols=_fp_c, submode=3, bf16_in=_rn_sp['bf16_in'],
                            bf16_out=False, quant_scale_bits=_rn_fi['inv_scale_a_bits'],
                        )
                        _rn_key = ('ln_quant', _rn_sp['bf16_in'], _rn_fi['inv_scale_a_bits'])
                        _fp_in1_bc = _fp_in1_bf = False
                        _fp_cnt_key = 'W8A8_LAYERNORM_VF2I'
                    elif _fp_kind == 'RMSNORM':
                        _rn_bg = (_fp_r >= 2 and _fp_c <= 2048)
                        _rn_words, _rn_val = build_v10_w8a8_rmsnorm_quant_imem(
                            inv_scale_a_bits=_rn_fi['inv_scale_a_bits'],
                            bf16_in=_rn_sp['bf16_in'],
                            in1_bf16=_rn_sp['bf16_in1'],
                            rows=_fp_r,
                            cols=_fp_c,
                        )
                        _rn_key = (
                            'v10_w8a8_rmsnorm_vf2i',
                            _rn_fi['inv_scale_a_bits'],
                            _rn_sp['bf16_in'],
                            _rn_sp['bf16_in1'],
                            _rn_bg,
                        )
                        _fp_in1_bc = True
                        _fp_in1_bf = bool(_rn_sp['bf16_in1'])
                        _fp_cnt_key = 'W8A8_RMSNORM_VF2I'
                    elif _fp_kind == 'ACT':
                        _act_sub = _act_hw_map_prod[_rn_sp['submode']]
                        _fp_flat = (
                            _fp_r * (_fp_c // 8)
                            if (
                                _fp_r >= 2
                                and (_fp_c % 16) == 0
                                and cache.depth > 64
                                and _rn_sp['in_stride'] == _fp_in_rb
                                and _fp_r * (_fp_c // 8) <= 65535
                            )
                            else None
                        )
                        _rn_words, _rn_val = build_v10_w8a8_act_quant_imem(
                            act_subop=_act_sub,
                            inv_scale_a_bits=_rn_fi['inv_scale_a_bits'],
                            bf16_in=_rn_sp['bf16_in'],
                            flat_vecs=_fp_flat,
                        )
                        _rn_key = (
                            'v10_w8a8_act_vf2i',
                            _act_sub,
                            _rn_fi['inv_scale_a_bits'],
                            _rn_sp['bf16_in'],
                            _fp_flat,
                        )
                        _fp_in1_bc = False
                        _fp_in1_bf = False
                        _fp_cnt_key = 'W8A8_ACT_VF2I'
                    else:  # 'ELTWISE'
                        _is_mul_p = bool(_rn_sp['submode'] & 1)
                        _in1_rb_p = align((2 if _rn_sp['bf16_in1'] else 4) * _fp_c, 16)
                        _in1_st_p = _rn_sp['out_stride'] if _rn_sp['in1_use_out_stride'] else _rn_sp['in_stride']
                        _fp_flat = (
                            _fp_r * (_fp_c // 8)
                            if (
                                _fp_r >= 2
                                and (_fp_c % 16) == 0
                                and cache.depth > 64
                                and _rn_sp['in_stride'] == _fp_in_rb
                                and (
                                    (use_r6 and _rn_sp['in1_bcast'])
                                    or ((not _rn_sp['in1_bcast']) and _in1_st_p == _in1_rb_p)
                                )
                                and _fp_r * (_fp_c // 8) <= 65535
                            )
                            else None
                        )
                        _rn_words, _rn_val = build_v10_w8a8_eltwise_quant_imem(
                            is_mul=_is_mul_p,
                            inv_scale_a_bits=_rn_fi['inv_scale_a_bits'],
                            bf16_in=_rn_sp['bf16_in'],
                            in1_bf16=_rn_sp['bf16_in1'],
                            flat_vecs=_fp_flat,
                        )
                        _rn_key = (
                            'v10_w8a8_eltwise_vf2i',
                            _is_mul_p,
                            _rn_fi['inv_scale_a_bits'],
                            _rn_sp['bf16_in'],
                            _rn_sp['bf16_in1'],
                            _fp_flat,
                        )
                        _fp_in1_bc = bool(_rn_sp['in1_bcast'])
                        _fp_in1_bf = bool(_rn_sp['bf16_in1'])
                        _fp_cnt_key = 'W8A8_ELTWISE_VF2I'
                    _rn_entry, _rn_hit = cache.lookup_or_allocate(
                        cache_key=_rn_key, kernel_kind=_fp_kind, unrelocated_words=_rn_words,
                        validation=_rn_val, alloc_ddr_fn=_alloc_imem_blob,
                    )
                    _rn_cmds: list[TileCommand] = []
                    _rn_after = [cmd_name_map.get(a, a) for a in cmd.after]
                    if not _rn_hit:
                        _op20_rn = make_op20_command(
                            _rn_entry.load_cmd_name,
                            ddr_src_byte=_rn_entry.ddr_src_byte,
                            imem_dst_word=_rn_entry.start_pc,
                            num_words=_rn_entry.imem_words,
                            kernel_hash32=_rn_entry.kernel_hash32,
                            hp4_burst=True,
                            invalidate_tag=_rn_entry.eviction_reset,
                        )
                        _rn_cmds.append(_op20_rn)
                        page_loaded_cmds[_rn_key] = _op20_rn.name
                        _rn_after.append(_op20_rn.name)
                    elif _rn_key in page_loaded_cmds:
                        _rn_after.append(page_loaded_cmds[_rn_key])
                    _a_sp_rn = _rn_fi['a_i8_span']
                    _op21_rn = make_op21_command(
                        cmd.name,
                        x_group=_rn_sp['x_group'],
                        start_pc=_rn_entry.start_pc,
                        imem_words=_rn_entry.imem_words,
                        kernel_hash32=_rn_entry.kernel_hash32,
                        rows=_fp_r,
                        cols=_fp_c,
                        reads=_rn_sp['reads'][:1] if _fp_kind == 'LAYERNORM' else _rn_sp['reads'],
                        writes=(_a_sp_rn,),
                        in_row_stride_bytes=_rn_sp['in_stride'],
                        out_row_stride_bytes=_fp_c,
                        scalar0_f32_bits=_rn_sp['scalar0'],
                        scalar1_f32_bits=_rn_sp['scalar1'],
                        bf16_in=_rn_sp['bf16_in'],
                        bf16_out=False,
                        i8_out=True,
                        kernel_kind=_fp_kind,
                        in1_broadcast_row=_fp_in1_bc,
                        use_inst_dtype=True,
                        aux_meta=(
                            (1 << 26)
                            | OP21_AUX_DTYPE_META_VALID
                            | (OP21_AUX_IN1_BF16 if _fp_in1_bf else 0)
                        ),
                        after=tuple(dict.fromkeys(_rn_after)),
                    )
                    _ok_rn, _msg_rn = _validate_final_vpu_launch_contract(_op21_rn, _rn_words, imem_depth=cache.depth)
                    if not _ok_rn:
                        raise RuntimeError(f'P1-03/05 {_fp_cnt_key} contract violated on {cmd.name}: {_msg_rn}')
                    _rn_cmds.append(_op21_rn)
                    _ak_rn = (_a_sp_rn.space, _a_sp_rn.start, _a_sp_rn.end)
                    _r0_rn = _rn_sp['reads'][0]
                    w8a8_active_qa_name[_ak_rn] = _op21_rn.name
                    w8a8_active_qa_src[_ak_rn] = (_r0_rn.space, _r0_rn.start, _r0_rn.end)
                    vpu_fusion_counts[_fp_cnt_key] = vpu_fusion_counts.get(_fp_cnt_key, 0) + 1
                    new_cmds = _rn_cmds
                    did_lower = True
                elif (pg_idx, cmd_idx) in ln_const_submode or (pg_idx, cmd_idx) in ln_r6_safe_gamma:
                    _ln_spec = _parse_comp_to_vpu_spec(cmd)
                    if _ln_spec is not None and _ln_spec['kernel_kind'] == 'LAYERNORM':
                        if (pg_idx, cmd_idx) in ln_const_submode:
                            _ln_spec['submode'] = ln_const_submode[(pg_idx, cmd_idx)]
                        if (pg_idx, cmd_idx) in ln_r6_safe_gamma:
                            _ln_spec['ln_real_gb_range_proved'] = True
                        new_cmds = _emit_v9_op21_from_spec(
                            _ln_spec,
                            cache=cache,
                            alloc_ddr_fn=_alloc_imem_blob,
                            page_loaded_cmds=page_loaded_cmds,
                            cmd_name_map=cmd_name_map,
                            v9_opt_level=v9_opt_level,
                            sanitize_int8_bf16=sanitize_int8_bf16,
                            use_vstream=use_vstream,
                        )
                        did_lower = True
                    else:
                        new_cmds, did_lower = _try_lower_comp_to_op21(
                            cmd,
                            session=session, stream_softmax=stream_softmax,
                            cache=cache,
                            alloc_ddr_fn=_alloc_imem_blob,
                            page_loaded_cmds=page_loaded_cmds,
                            cmd_name_map=cmd_name_map,
                            v9_opt_level=v9_opt_level,
                            hybrid_cost_select=hybrid_cost_select,
                            sanitize_int8_bf16=sanitize_int8_bf16,
                            use_vstream=use_vstream,
                        )
                else:
                    new_cmds, did_lower = _try_lower_comp_to_op21(
                        cmd,
                        session=session, stream_softmax=stream_softmax,
                        cache=cache,
                        alloc_ddr_fn=_alloc_imem_blob,
                        page_loaded_cmds=page_loaded_cmds,
                        cmd_name_map=cmd_name_map,
                        v9_opt_level=v9_opt_level,
                        hybrid_cost_select=hybrid_cost_select,
                        sanitize_int8_bf16=sanitize_int8_bf16,
                        use_vstream=use_vstream,
                    )
                # Ensure page_limit is never exceeded by OP20 insertions
                _flush_if_full(len(new_cmds))
                for nc in new_cmds:
                    cur_page.append(_prune_after_for_cur(nc))
                if did_lower:
                    op21_lowered += 1
                    kinfo = decode_op21_vpu_launch(new_cmds[-1].payload)
                    kk = kinfo['kernel_kind']
                    vpu_kind_counts[kk] = vpu_kind_counts.get(kk, 0) + 1
                    u_sh = (kinfo['aux_meta'] >> 24) & 0x3
                    u_fac = 1 << u_sh
                    vpu_unroll_counts[u_fac] = vpu_unroll_counts.get(u_fac, 0) + 1
                    if (kinfo['aux_meta'] >> 26) & 1:
                        vstream_op21_count += 1
                    elif use_vstream:
                        vstream_fallback_op21_count += 1
                elif op == 18:
                    # Pure X->W 16x16 transpose layout mover (`packer`, 4.16K LUT / 0 BRAM / 0 DSP)
                    op18_pack_ops += 1
                else:
                    legacy_math_comp_ops += 1
            else:
                _flush_if_full(1)
                cur_page.append(_prune_after_for_cur(cmd))
        if cur_page:
            if len(cur_page) <= page_limit:
                lowered_pages.append(tuple(cur_page))
            else:
                # Inserting OP20 IMEM loads can push a near-full page past `page_limit` (256).
                # Split deterministically into `<= page_limit` barrier-separated pages and prune
                # `.after` names belonging to earlier chunks (page barriers already enforce ordering!).
                for chunk_start in range(0, len(cur_page), page_limit):
                    chunk = cur_page[chunk_start: chunk_start + page_limit]
                    chunk_names = {c.name for c in chunk}
                    cleaned_chunk = tuple(
                        replace(c, after=tuple(a for a in c.after if a in chunk_names))
                        if any(a not in chunk_names for a in c.after) else c
                        for c in chunk
                    )
                    lowered_pages.append(cleaned_chunk)

    if strict_strip_legacy and legacy_math_comp_ops > 0:
        raise RuntimeError(
            f'V9_STRIP_LEGACY=1 violation: {legacy_math_comp_ops} legacy math COMP ops were not lowered to OP21!'
        )

    split_tail_reloc: dict[tuple[int, int], tuple[int, int, int]] = {}
    if use_real_w8a8:
        for (p_i, c_i), new_cmd in packed_op4_map.items():
            old_cmd = pages_seq[p_i][c_i]
            old_ddr, old_sz = int(old_cmd.payload[2]), int(old_cmd.payload[4])
            new_ddr, new_sz = int(new_cmd.payload[2]), int(new_cmd.payload[4])
            if new_sz > old_sz // 2:
                # Odd-16 split: trailing 32*K bytes are the exact pair-major repacked trailing 16 columns!
                tail_sz = 2 * (new_sz - old_sz // 2)
                if 0 < tail_sz < new_sz and (tail_sz % 32) == 0:
                    k_d_rel = tail_sz // 32
                    split_tail_reloc[(new_ddr + new_sz - tail_sz, tail_sz)] = (old_ddr, old_sz, k_d_rel)
    elif eff_prec == 'int8':
        for (p_i, c_i), new_cmd in packed_op4_map.items():
            old_cmd = pages_seq[p_i][c_i]
            old_ddr, old_sz = int(old_cmd.payload[2]), int(old_cmd.payload[4])
            new_ddr, new_sz = int(new_cmd.payload[2]), int(new_cmd.payload[4])
            if new_sz > old_sz // 2:
                tail_sz = 2 * (new_sz - old_sz // 2)
                if 0 < tail_sz < new_sz and (tail_sz % 32) == 0:
                    k_d_rel = tail_sz // 32
                    split_tail_reloc[(new_ddr + new_sz - tail_sz, tail_sz)] = (old_ddr, old_sz, k_d_rel)

    # Wave 12A C2 formal provenance check: verify EVERY remaining BF16 OP2 reads exact original DDR W0/W1 bytes!
    w_packing_provenance_proved = _verify_w_packing_provenance(
        pages_seq, lowered_pages, storage=storage, split_tail_reloc=split_tail_reloc,
    )
    # Wave 12B C3 defense-in-depth: formally prove EVERY W8A8 INT8 OP2 reads an unclobbered, live `a_i8`
    # from its exact expected BF16 source, writes `C_i32` consumed uniquely by its matching dequantizer,
    # and reads an unclobbered scale table from the expected DDR address!
    if use_real_w8a8 and real_w8a8_op2_plan:
        _verify_real_w8a8_chain_contract(
            lowered_pages,
            op2_contracts=w8a8_op2_contracts,
            expected_op2_i8_count=len(w8a8_op2_contracts),
            imem_image=storage.image if hasattr(storage, 'image') else None,
            require_complete_contracts=True,
        )

    # Protect all DDR IMEM blobs as live-in spans (already read before write)
    imem_ddr_spans = tuple(
        (e.ddr_src_byte, e.ddr_src_byte + e.ddr_bytes) for e in cache.all_loaded
    )
    all_live = tuple(live_out_ddr_spans or ()) + imem_ddr_spans

    cross_page_stats: dict[str, Any] = {
        'cross_page_w_dedup_ops': 0,
        'cross_page_w_dedup_bytes': 0,
        'cross_page_w_prefetched_ops': 0,
        'cross_page_w_prefetched_bytes': 0,
        'cross_page_symbolic_proved': True,
    }
    if schedule_mode == 's5':
        # Map natural multi-block articulation boundaries to lowered page indices so each major
        # block preserves its optimal intra-block X0/X1 + W0/W1 ping-pong schedule while sharing
        # the single whole-program VPU IMEM cache + whole-program cross-page Zero-Copy & prefetch!
        low_cuts: list[int] = [0]
        for ob in sorted(set(int(b) for b in block_page_bounds)):
            if 0 < ob < len(orig_to_lowered_start):
                lb = orig_to_lowered_start[ob]
                if lb > low_cuts[-1] and lb < len(lowered_pages):
                    low_cuts.append(lb)
        low_cuts.append(len(lowered_pages))

        hw_p = 'opennpu_v1' if hw_profile == 'opennpu_v1' else ('stream' if use_vstream else 'matrix')
        ddr4_op4_fusion_stats: dict[str, int] = {'op4_fused_pairs': 0, 'op4_reqs_before': 0, 'op4_reqs_after': 0}
        block_sched_ranges: list[tuple[int, int, int, int]] = []
        if len(low_cuts) <= 2:
            sched_pages, sched_stats = coalesce_and_schedule_pages(
                tuple(lowered_pages),
                hw_profile=hw_p,
                live_out_ddr_spans=all_live if all_live else None,
                page_limit=page_limit,
            )
            block_sched_ranges.append((0, len(lowered_pages), 0, len(sched_pages)))
        else:
            # Schedule each articulation-bounded block independently, protecting DDR spans read by later blocks!
            sched_list: list[tuple[TileCommand, ...]] = []
            sum_keys = (
                'pages_before', 'pages_after', 'records', 'dma_coalesced',
                'bank_flips', 'web_color_flips', 'w_slots_packed', 'w_loads_deduplicated',
                'w_dedup_bytes_eliminated', 'x_slots_packed', 'sram_reloads_removed',
                'sram_stores_removed', 'sram_ddr_bytes_eliminated',
                'cross_page_reloads_removed', 'cross_page_stores_removed',
                'cross_page_ddr_bytes_eliminated', 'dma_hoists', 'dma_hoists_rejected',
                'dma_stores_deferred', 'triple_list_improved', 'tile_screen_improved',
                'model_cycles_before', 'model_cycles_after', 'cross_page_moves',
            )
            agg_stats: dict[str, Any] = {
                'hw_profile': hw_p, 'proved': True, 'symbolic_proved': True,
                'articulation_blocks': len(low_cuts) - 1,
                **{k: 0 for k in sum_keys},
            }
            carried_imem_state: dict[str, Any] | None = None
            shared_block_intern: dict[Any, int] = {}
            for bi in range(len(low_cuts) - 1):
                b0, b1 = low_cuts[bi], low_cuts[bi + 1]
                later_reads: list[tuple[int, int]] = []
                for lpg in lowered_pages[b1:]:
                    for lc in lpg:
                        for lr in lc.reads:
                            if lr.space == 'DDR':
                                later_reads.append((int(lr.start), int(lr.end)))
                blk_live = tuple(all_live) + tuple(later_reads)
                next_imem_state: dict[str, Any] = {}
                b_sched, b_st = coalesce_and_schedule_pages(
                    tuple(lowered_pages[b0:b1]),
                    hw_profile=hw_p,
                    live_out_ddr_spans=blk_live if blk_live else None,
                    page_limit=page_limit,
                    initial_imem_state=carried_imem_state,
                    imem_state_out=next_imem_state,
                    shared_intern=shared_block_intern,
                )
                carried_imem_state = next_imem_state
                s_start = len(sched_list)
                sched_list.extend(b_sched)
                block_sched_ranges.append((b0, b1, s_start, len(sched_list)))
                for k in sum_keys:
                    agg_stats[k] += int(b_st.get(k, 0))
                agg_stats['proved'] = bool(agg_stats['proved'] and b_st.get('proved', True))
                agg_stats['symbolic_proved'] = bool(agg_stats['symbolic_proved'] and b_st.get('symbolic_proved', True))
            sched_pages = tuple(sched_list)
            # Whole-task end-to-end IMEM prefix & residency check across all stitched articulation blocks!
            from opennpu.scheduler.engine_scheduler import _check_task_imem_prefix, _simulate_symbolic_pages
            _check_task_imem_prefix(sched_pages)
            _simulate_symbolic_pages(sched_pages, {}, enforce_imem_hb=True)
            sched_stats = agg_stats

        if len(sched_pages) >= 1:
            from opennpu.lowering.graph_planner import optimize_pages_cross_page
            sched_pages, cross_page_stats = optimize_pages_cross_page(
                sched_pages,
                orig_pages=sched_pages,
                live_out_ddr_spans=all_live,
                page_limit=page_limit,
            )
        if hw_profile == 'opennpu_v1' and len(sched_pages) >= 1:
            from opennpu.scheduler.engine_scheduler import verify_symbolic_program_equivalence
            from opennpu.scheduler.ddr_layout import fuse_adjacent_contiguous_op4
            pre_fusion_pages = tuple(tuple(pg) for pg in sched_pages)
            fused_sched, ddr4_op4_fusion_stats = fuse_adjacent_contiguous_op4(pre_fusion_pages)
            if ddr4_op4_fusion_stats['op4_fused_pairs'] > 0:
                verify_symbolic_program_equivalence(
                    pre_fusion_pages, fused_sched,
                    live_out_ddr_spans=all_live if all_live else None,
                )
            sched_pages = fused_sched
    else:
        # P1-2: Unconditionally attach IMEM RAW/WAR/WAW `.after` edges even in legacy schedule mode!
        sched_pages = tuple(tuple(attach_vpu_imem_after_edges(pg)) for pg in lowered_pages)
        sched_stats = {
            'hw_profile': 'opennpu_v1' if hw_profile == 'opennpu_v1' else ('stream' if use_vstream else 'matrix'),
            'pages_before': len(lowered_pages),
            'pages_after': len(sched_pages),
            'records': sum(len(pg) for pg in sched_pages),
            'proved': True,
            'symbolic_proved': True,
        }

    # Final independent validation of EVERY command against 1:1 RTL predicates (including V9_STRIP_LEGACY=1!)
    # + Wave 12B C3 post-schedule typed W8A8 chain contract + honest final-wire & MAC-share accounting!
    if use_real_w8a8 and real_w8a8_op2_plan:
        # design P1-04: Map post-schedule contract keys by exact `(sched_pi, prefixed_name)` (s5) or
        # `(orig_lpi, op2_n)` (legacy) — 100% injective, rejecting any duplicate/ambiguous identity!
        post_sched_contracts: dict[Any, dict[str, Any]] = {}
        ambiguous_post_keys: set[Any] = set()

        def _reg_post_ct(k_id: Any, entry: dict[str, Any]) -> None:
            if k_id in ambiguous_post_keys:
                return
            if k_id in post_sched_contracts:
                post_sched_contracts.pop(k_id, None)
                ambiguous_post_keys.add(k_id)
            else:
                post_sched_contracts[k_id] = entry

        if schedule_mode == 's5':
            for (orig_lpi, op2_n), ct in w8a8_op2_contracts.items():
                matched_rng = None
                for b0, b1, s_start, s_end in block_sched_ranges:
                    if b0 <= orig_lpi < b1:
                        matched_rng = (b0, s_start, s_end)
                        break
                if matched_rng is None:
                    raise RuntimeError(f'W8A8 C3 post-schedule block mapping missing for p{orig_lpi}:{op2_n}')
                b0, s_start, s_end = matched_rng
                dq_lpi = ct.get('dq_lpi')
                if dq_lpi is None:
                    raise RuntimeError(f'W8A8 C3 post-schedule dq_lpi missing for p{orig_lpi}:{op2_n}')
                dq_b0 = None
                for b0_d, b1_d, _, _ in block_sched_ranges:
                    if b0_d <= dq_lpi < b1_d:
                        dq_b0 = b0_d
                        break
                if dq_b0 is None:
                    raise RuntimeError(f'W8A8 C3 post-schedule dq block mapping missing for p{dq_lpi}:{ct.get("dq_name")}')
                pref = f'p{orig_lpi - b0}.'
                dq_pref = f'p{dq_lpi - dq_b0}.'
                ct_entry = {
                    'inv_scale_a_bits': ct.get('inv_scale_a_bits'),
                    'sw_ddr': ct.get('sw_ddr'),
                    'dq_name': f'{dq_pref}{ct["dq_name"]}' if ct.get('dq_name') else None,
                }
                for sched_pi in range(s_start, s_end):
                    _reg_post_ct((sched_pi, f'{pref}{op2_n}'), ct_entry)
        else:
            for (orig_lpi, op2_n), ct in w8a8_op2_contracts.items():
                _reg_post_ct(
                    (orig_lpi, op2_n),
                    {
                        'inv_scale_a_bits': ct.get('inv_scale_a_bits'),
                        'sw_ddr': ct.get('sw_ddr'),
                        'dq_name': ct.get('dq_name'),
                    },
                )
        _verify_real_w8a8_chain_contract(
            sched_pages,
            op2_contracts=post_sched_contracts,
            allowed_sw_ddrs=frozenset(int(ct['sw_ddr']) for ct in w8a8_op2_contracts.values()),
            expected_op2_i8_count=len(w8a8_op2_contracts),
            imem_image=storage.image if hasattr(storage, 'image') else None,
            require_complete_contracts=True,
        )
    from opennpu.scheduler.engine_scheduler import _expand_v8_window_ops as _exp_win_ops
    total_engine_cycles = {'DMA': 0, 'PE': 0, 'COMP': 0}
    final_int8_op2 = 0
    final_bf16_op2 = 0
    final_w4_op2 = 0
    final_int8_macs = 0
    final_bf16_macs = 0
    final_w4_macs = 0
    final_op4_w_wire_bytes = 0
    final_total_bus_wire_bytes = 0
    eff_hw_p = 'opennpu_v1' if hw_profile == 'opennpu_v1' else ('stream' if use_vstream else 'matrix')
    for pg in sched_pages:
        lower_engine_graph(pg)
        for cmd in pg:
            validate_v9_command(cmd, strict_strip_legacy=strict_strip_legacy, allow_m1_fold=enable_m1_fold)
            cyc = estimate_command_cycles(cmd, hw_profile=eff_hw_p)
            total_engine_cycles[cmd.engine.name] += cyc
            p_c = cmd.payload
            if not p_c:
                continue
            op_c = p_c[0]
            fl_c = p_c[1] if len(p_c) > 1 else 0
            if cmd.engine == Engine.PE and op_c == OP_MORPH_PE_GEMM:
                mm_c = p_c[2] & 0xFFFF
                nn_c = (p_c[2] >> 16) & 0xFFFF
                kk_c = p_c[3]
                macs_c = int(mm_c) * int(nn_c) * int(kk_c)
                if fl_c & (1 << 10):
                    final_int8_op2 += 1
                    final_int8_macs += macs_c
                elif fl_c & 16:
                    final_w4_op2 += 1
                    final_w4_macs += macs_c
                else:
                    final_bf16_op2 += 1
                    final_bf16_macs += macs_c
            elif cmd.engine == Engine.DMA:
                if op_c in (4, 5):
                    if op_c == 4 and (fl_c & 128) and len(p_c) == 14:
                        _, _, mv_c = _exp_win_ops(p_c)
                        wb_c = sum(int(nb) for kd, _, _, nb in mv_c if kd == 'copy')
                    elif op_c == 4 and (fl_c & 4):
                        wb_c = int(p_c[5]) if len(p_c) > 5 else int(p_c[4])
                    elif len(p_c) == 8:
                        wb_c = int(p_c[4]) * int(p_c[5])
                    else:
                        wb_c = int(p_c[4])
                    final_total_bus_wire_bytes += wb_c
                    if op_c == 4 and (fl_c & 4) == 0 and (fl_c & 128) == 0 and (fl_c & 3) < 2:
                        final_op4_w_wire_bytes += wb_c
                elif op_c == 20 and len(p_c) >= 5:
                    final_total_bus_wire_bytes += ((int(p_c[4]) + 1) // 2) * 16
                elif op_c == 17 and len(p_c) >= 5:
                    final_total_bus_wire_bytes += int(p_c[4])

    final_total_macs = final_int8_macs + final_bf16_macs + final_w4_macs
    int8_mac_share_pct = round(100.0 * final_int8_macs / max(1, final_total_macs), 2) if final_total_macs > 0 else 0.0
    int8_w_pack_stats = {
        **int8_w_pack_stats,
        'gross_pack_bytes_saved': int(int8_w_pack_stats.get('int8_w_dma_bytes_saved', 0)),
        'final_op4_w_wire_bytes': int(final_op4_w_wire_bytes),
        'final_total_bus_wire_bytes': int(final_total_bus_wire_bytes),
    }
    real_w8a8_stats = {
        **real_w8a8_stats,
        'final_int8_op2_count': int(final_int8_op2),
        'final_bf16_op2_count': int(final_bf16_op2),
        'final_w4_op2_count': int(final_w4_op2),
        'final_int8_macs': int(final_int8_macs),
        'final_bf16_macs': int(final_bf16_macs),
        'final_w4_macs': int(final_w4_macs),
        'final_total_macs': int(final_total_macs),
        'int8_mac_share_pct': float(int8_mac_share_pct),
        'final_op4_w_wire_bytes': int(final_op4_w_wire_bytes),
        'final_total_bus_wire_bytes': int(final_total_bus_wire_bytes),
    }

    v9_meta = {
        'contract_version': export_v9_isa_contract_spec()['contract_version'],
        'v9_strip_legacy': strict_strip_legacy,
        'precision_mode': eff_prec,
        'v9_opt_level': v9_opt_level,
        'use_vstream': use_vstream,
        'hybrid_cost_select': hybrid_cost_select,
        'device_cross_page_planner': cross_page_stats,
        'op2_morph_pe_upgraded': op2_upgraded,
        'op2_m1_fold_count': op2_m1_fold_count,
        'hw_profile': hw_profile or ('stream' if use_vstream else 'matrix'),
        'ddr4_op4_fusion': ddr4_op4_fusion_stats if schedule_mode == 's5' else {'op4_fused_pairs': 0, 'op4_reqs_before': 0, 'op4_reqs_after': 0},
        'morph_mode_counts': morph_mode_counts,
        'morph_kgroup_counts': morph_kgroup_counts,
        'op21_vpu_lowered': op21_lowered,
        'vstream_op21_count': vstream_op21_count,
        'vstream_fallback_op21_count': vstream_fallback_op21_count,
        'vpu_kernel_kind_counts': vpu_kind_counts,
        'vpu_unroll_counts': vpu_unroll_counts,
        'vpu_fusions': vpu_fusion_counts,
        'vpu_fusions_total': sum(vpu_fusion_counts.values()),
        'int8_weight_dma_packing': int8_w_pack_stats,
        'real_w8a8_int8': real_w8a8_stats,
        'w_packing_provenance_proved': w_packing_provenance_proved,
        'op18_attention_pack_ops': op18_pack_ops,
        'legacy_math_comp_ops': legacy_math_comp_ops,
        'comp_passthrough_ops': legacy_math_comp_ops,
        'dma_4d_window_ops': dma_4d_count,
        'sparse_moe_op17_ops': op17_count,
        'imem_cache': cache.summary(),
        'engine_cycle_totals': total_engine_cycles,
        'scheduler': sched_stats,
    }
    if session:
        v9_meta['jointslim'] = session.prove(
            lowered_pages, sched_pages, storage, cache.depth, live_out_ddr_spans)
    return sched_pages, v9_meta


# ===========================================================================
# 4. Non-Circular Dual Referee & Day-0 Golden Stimulus Generator
# ===========================================================================
def _instantiate_v9_op21_for_wave3b_verilator(
    *,
    name: str,
    kernel_kind: str,
    unrelocated_words: Sequence[int],
    rows: int,
    cols: int,
    scalar0_bits: int,
    scalar1_bits: int,
    has_mask: bool = False,
    in1_bcast: bool = False,
    in2_bcast: bool = False,
    submode: int = 0,
    seed: int = 20261211,
) -> tuple[VPUHardwareBundle, np.ndarray]:
    """Simulate the exact `hardware/v9` `OP21` hardware parameter-injection wrapper to run
    the compiler-emitted 64-bit IMEM kernel LIVE on standalone Wave 3B `Vtb_opennpu_vpu`!"""
    # Use a compact, representative multiple-of-8 test shape preserving exact kernel logic & unroll alignment
    max_subop = 0
    for w in unrelocated_words:
        dw = decode_vpu_hw_word(w)
        if dw['op'] == VPU_HW_OP_LOOP_SET and dw['rd'] == 1:
            max_subop = max(max_subop, dw['subop'] & 0x3)
    align_cols = 8 << max_subop
    t_rows = max(2, min(rows, 8))
    t_cols = max(align_cols, min(((cols + align_cols - 1) // align_cols) * align_cols, 64))
    w_words = t_cols // 8
    rng = np.random.default_rng(seed)

    packer = _VPUSramPacker()
    pre = VPUHardwareAssembler()

    x = (rng.standard_normal((t_rows, t_cols)) * 0.6).astype(np.float32)
    b0, os0 = packer.alloc_tensor(x, rows=t_rows, cols=t_cols)
    pre.aset(0, b0, 1, os0)

    eps = _u32_to_f32(scalar0_bits) if scalar0_bits else 1e-5
    if not (1e-8 <= abs(eps) <= 10.0) or not math.isfinite(eps):
        eps = 1e-5
    inv_cols = 1.0 / float(t_cols)

    ref: np.ndarray
    if kernel_kind == 'RMSNORM':
        g = (rng.uniform(0.7, 1.3, size=(t_cols,))).astype(np.float32)
        b1, os1 = packer.alloc_tensor(g, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        pre.smovi(0, eps)
        pre.smovi(1, inv_cols)
        x64 = x.astype(np.float64)
        rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
        ref = (x64 / rms * g.astype(np.float64)).astype(np.float32)
    elif kernel_kind == 'LAYERNORM':
        g = rng.uniform(0.7, 1.3, size=(t_cols,)).astype(np.float32)
        b = rng.uniform(-0.2, 0.2, size=(t_cols,)).astype(np.float32)
        b1, os1 = packer.alloc_tensor(g, rows=t_rows, cols=t_cols)
        b2, os2 = packer.alloc_tensor(b, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        pre.aset(2, b2, 1, os2)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        pre.smovi(0, eps)
        pre.smovi(1, inv_cols)
        x64 = x.astype(np.float64)
        mu = np.mean(x64, axis=-1, keepdims=True)
        var = np.mean((x64 - mu) ** 2, axis=-1, keepdims=True)
        ref = ((x64 - mu) / np.sqrt(var + float(eps)) * g.astype(np.float64) + b.astype(np.float64)).astype(np.float32)
    elif kernel_kind == 'SWIGLU':
        u = (rng.standard_normal((t_rows, t_cols)) * 0.6).astype(np.float32)
        b1, os1 = packer.alloc_tensor(u, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        x64 = x.astype(np.float64)
        ref = ((x64 / (1.0 + np.exp(-x64))) * u.astype(np.float64)).astype(np.float32)
    elif kernel_kind == 'SOFTMAX':
        scale = _u32_to_f32(scalar0_bits) if scalar0_bits else 1.0
        if not (1e-4 <= scale <= 4.0) or not math.isfinite(scale):
            scale = 1.0
        pre.smovi(0, scale)
        x64 = x.astype(np.float64) * float(scale)
        if has_mask:
            mask = np.where(rng.random((t_rows, t_cols)) > 0.25, 0.0, -8.0).astype(np.float32)
            b1, os1 = packer.alloc_tensor(mask, rows=t_rows, cols=t_cols)
            pre.aset(1, b1, 1, os1)
            x64 = x64 + mask.astype(np.float64)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        mx = np.max(x64, axis=-1, keepdims=True)
        ex = np.exp(x64 - mx)
        ref = (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)
    elif kernel_kind == 'ROPE':
        theta = rng.uniform(-math.pi, math.pi, size=(t_rows, t_cols // 2)).astype(np.float64)
        cos_t = np.repeat(np.cos(theta), 2, axis=-1).astype(np.float32)
        sin_t = np.repeat(np.sin(theta), 2, axis=-1).astype(np.float32)
        b1, os1 = packer.alloc_tensor(cos_t, rows=t_rows, cols=t_cols)
        b2, os2 = packer.alloc_tensor(sin_t, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        pre.aset(2, b2, 1, os2)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        x_swap = np.empty_like(x, dtype=np.float64)
        x_swap[:, 0::2] = -x[:, 1::2].astype(np.float64)
        x_swap[:, 1::2] = x[:, 0::2].astype(np.float64)
        ref = (x.astype(np.float64) * cos_t.astype(np.float64) + x_swap * sin_t.astype(np.float64)).astype(np.float32)
    elif kernel_kind == 'ACT':
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        x64 = x.astype(np.float64)
        if submode == 0:  # SiLU
            ref = (x64 / (1.0 + np.exp(-x64))).astype(np.float32)
        elif submode == 1:  # QuickGELU
            ref = (x64 / (1.0 + np.exp(-1.702 * x64))).astype(np.float32)
        elif submode in (2, 4):  # GELU (tanh / erf)
            ref = (0.5 * x64 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64 ** 3)))).astype(np.float32)
        elif submode == 3:  # Tanh
            ref = np.tanh(x64).astype(np.float32)
        elif submode == 5:  # Sigmoid
            ref = (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)
        else:
            ref = (x64 / (1.0 + np.exp(-x64))).astype(np.float32)
    elif kernel_kind == 'ELTWISE':
        y = (rng.standard_normal((t_rows, t_cols)) * 0.5).astype(np.float32)
        y_in = y[0] if in1_bcast else y
        b1, os1 = packer.alloc_tensor(y_in, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        ref = (x * y_in if submode == 1 else x + y_in).astype(np.float32)
    elif kernel_kind == 'FUSED_AFFINE':
        y = (rng.standard_normal((t_rows, t_cols)) * 0.5).astype(np.float32)
        z = (rng.standard_normal((t_rows, t_cols)) * 0.5).astype(np.float32)
        y_in = y[0] if in1_bcast else y
        z_in = z[0] if in2_bcast else z
        b1, os1 = packer.alloc_tensor(y_in, rows=t_rows, cols=t_cols)
        b2, os2 = packer.alloc_tensor(z_in, rows=t_rows, cols=t_cols)
        pre.aset(1, b1, 1, os1)
        pre.aset(2, b2, 1, os2)
        out_w, out_n = packer.alloc_output(t_rows, t_cols)
        pre.aset(3, out_w, 1, w_words)
        ref = (x * y_in + z_in).astype(np.float32)
    else:
        raise ValueError(f'Unsupported kernel_kind for Wave 3B live verification: {kernel_kind}')

    # Instantiate the compiler-emitted kernel verbatim (forcing FP32 SRAM I/O for standalone
    # `Vtb_opennpu_vpu` FP32 dump harness, patching `count=0` LOOP_SET sentinels with `(t_rows, w_words)`)
    pre_len = len(pre.code)
    inst_words: list[int] = list(pre.code)
    for w in unrelocated_words:
        d = decode_vpu_hw_word(w)
        op = d['op']
        fl = d['flags']
        imm = d['imm']
        if op in (8, 9):  # VLD / VST: clear VPU_HW_F_BF16 flag for standalone FP32 sram_in/out harness
            fl = fl & ~VPU_HW_F_BF16
        elif op == VPU_HW_OP_LOOP_SET:
            rel_pc = (imm >> 16) & 0xFF
            cnt = imm & 0xFFFF
            if cnt == 1:
                cnt = t_rows if d['rd'] == 0 else max(1, w_words >> (d['subop'] & 0x3))
            imm = (((rel_pc + pre_len) & 0xFF) << 16) | (cnt & 0xFFFF)
        inst_words.append(encode_vpu_hw_word(
            op, rd=d['rd'], rs0=d['rs0'], rs1=d['rs1'], rs2=d['rs2'],
            flags=fl, subop=d['subop'], imm=imm,
        ))

    val = validate_vpu_hw_program(inst_words)
    bundle = VPUHardwareBundle(
        name=name,
        family=kernel_kind.lower(),
        rows=t_rows,
        cols=t_cols,
        output_shape=(t_rows, t_cols),
        imem_words=tuple(inst_words),
        sram_in_f32=packer.finalize(),
        out_base_word=out_w,
        out_words=out_n,
        validation=val,
        meta=dict(instantiated_from_v9_op21=True, orig_rows=rows, orig_cols=cols),
    )
    return bundle, ref


def verify_matrix_golden_package(
    compile_dir: Path,
    *,
    golden_out_dir: Path | None = None,
    run_live_wave3b_rtl: bool = False,
    run_live_v9p1_rtl: bool = False,
    v9p1_bin: Path | None = None,
    strict_strip_legacy: bool = True,
    vpu_bin: Path | None = None,
    morph_pe_bin: Path | None = None,
    max_vpu_live_kernels: int = 8,
    max_pe_live_tiles: int = 3,
    r4_jointslim: bool = False,
) -> dict[str, Any]:
    """Non-circular dual verification referee for a compiled `--hw-profile matrix` package.

    Independently parses `image.bin` & `task.json` from disk (ZERO reliance on compiler in-memory state):
      1. Validates wire format v2 page headers, 64B command records (including `OP32/33` Micro-Loop decode
         when compressed), and ZCU102 `commission.py` relocation compatibility.
      2. Decodes EVERY `OP20`, `OP21`, and `OP2 flags[13:8]` record against `matrix_isa_contract.py`.
      3. Replays `OP20` DDR -> 256-word IMEM loads, verifies SHA-256 `kernel_hash32` and Wave 3B
         64-bit ISA validity (`validate_vpu_hw_program`) on EVERY resident kernel slice, and asserts
         EVERY `OP21` references a live resident IMEM kernel matching `kernel_hash32`!
      4. When `run_live_wave3b_rtl=True`, executes emitted `OP21` kernels LIVE on Wave 3B
         `Vtb_opennpu_vpu` AND representative `OP2` Morph-PE tiles LIVE on Wave 3B
         `Vopennpu_matrix` (verifying `CosSim >= 0.9999`, INT8 `0-ULP`).
      5. When `golden_out_dir` is set, exports a self-contained Day-0 `hardware/v9` joint stimulus
         package (`v9_golden_manifest.json`, `v9_isa_contract.json`, `v9_imem_bank.hex`,
         `v9_program_pages.json`) ready for `@s3-timing` Wave 4B RTL!
    """
    compile_dir = Path(compile_dir)
    img = (compile_dir / 'image.bin').read_bytes()
    task = json.loads((compile_dir / 'task.json').read_text(encoding='utf-8'))
    diag = json.loads((compile_dir / 'diagnostics.json').read_text(encoding='utf-8'))

    table = int(task['table'])
    pages = int(task['pages'])
    pkg_hw_profile = str(diag.get('hw_profile') or task.get('hw_profile') or '')
    pkg_allow_m1_fold = (pkg_hw_profile == 'opennpu_v1')
    imem_bank: list[int | None] = [None] * VPU_IMEM_DEPTH
    imem_hashes: dict[tuple[int, int], int] = {}

    op20_count = 0
    op21_count = 0
    op2_count = 0
    op18_count = 0
    legacy_math_comp_count = 0
    dpb1_count = 0
    op4_4d_count = 0
    op17_count = 0
    total_records = 0
    morph_modes_seen: dict[str, int] = {}
    vpu_kinds_seen: dict[str, int] = {}
    unique_vpu_live_specs: dict[tuple[int, int, int], dict[str, Any]] = {}
    unique_pe_live_specs: dict[tuple[int, str], dict[str, Any]] = {}
    decoded_pages_dump: list[list[dict[str, Any]]] = []
    reloc_dma_records = 0

    for pi in range(pages):
        h = table + 128 * pi
        magic, version, cmd_addr, rec_field, counts, dma_cnt = struct.unpack_from('<6I', img, h)
        if (magic, version) != (OPENNPU_WIRE_MAGIC, 2):
            raise ValueError(f'Invalid wire format v2 header on page {pi}')
        nrecs = rec_field & 0x7FFFFFFF
        if rec_field & 0x80000000:
            phys_beats = struct.unpack_from('<H', img, h + 22)[0]
            beats = [img[cmd_addr + b * 16: cmd_addr + (b + 1) * 16] for b in range(phys_beats)]
            raw_recs = decode_v6_microloop_stream(beats)
            if len(raw_recs) != nrecs:
                raise ValueError(f'Page {pi} Micro-Loop decode count {len(raw_recs)} != {nrecs}')
        else:
            raw_recs = [img[cmd_addr + ri * 64: cmd_addr + (ri + 1) * 64] for ri in range(nrecs)]

        page_dump: list[dict[str, Any]] = []
        for ri, raw in enumerate(raw_recs):
            total_records += 1
            ctl, op, flags = struct.unpack_from('<QII', raw, 0)
            args = struct.unpack_from('<12I', raw, 16)
            payload = (op, flags, *args)
            eng = (ctl >> 56) & 0xFF
            if eng == int(Engine.DMA):
                reloc_dma_records += 1

            if eng == int(Engine.DMA) and op == OP_VPU_LOAD_IMEM:
                info = decode_op20_vpu_load_imem(payload)
                op20_count += 1
                ddr_src = info['ddr_src_byte']
                dst = info['imem_dst_word']
                nw = info['num_words']
                blob = img[ddr_src: ddr_src + nw * VPU_IMEM_WORD_BYTES]
                if len(blob) != nw * VPU_IMEM_WORD_BYTES:
                    raise ValueError(f'Page {pi} rec {ri} OP20 DDR blob truncated at {ddr_src:#x}')
                words = struct.unpack(f'<{nw}Q', blob)
                actual_hash = _words_hash32(words)
                if actual_hash != info['kernel_hash32']:
                    raise ValueError(
                        f'Page {pi} rec {ri} OP20 hash mismatch: DDR={actual_hash:#x} != cmd={info["kernel_hash32"]:#x}'
                    )
                unreloc = unrelocate_vpu_imem_words(words, dst)
                template = r4.segment_mode(unreloc) if r4_jointslim else None
                if template:
                    if run_live_wave3b_rtl:
                        raise ValueError('Wave3B does not implement jointslim programs')
                    val = {'valid': True, 'jointslim': template, 'imem_words': nw}
                else:
                    val = validate_vpu_hw_program(unreloc)
                if r4_jointslim:
                    if not actual_hash or ddr_src + ((nw+1)//2)*16 > min(len(img),1<<31):
                        raise ValueError('jointslim OP20 padded bytes or tag invalid')
                    if payload[1]&2:
                        imem_hashes.clear()
                    imem_hashes = {key: h for key,h in imem_hashes.items()
                                   if key[0]+key[1] <= dst or key[0] >= dst+nw}
                    if len(imem_hashes) >= 16:
                        raise ValueError('IMEM tag capacity')
                for idx_w, wv in enumerate(words):
                    imem_bank[dst + idx_w] = wv
                imem_hashes[(dst, nw)] = actual_hash
                page_dump.append({'rec': ri, 'engine': 'DMA', 'opcode': 'OP20_VPU_LOAD_IMEM', **info, 'imem_val': val})
            elif eng == int(Engine.COMP) and op == OP_VPU_LAUNCH:
                info = decode_op21_vpu_launch(payload)
                op21_count += 1
                pc = info['start_pc']
                nw = info['imem_words']
                if any(imem_bank[pc + k] is None for k in range(nw)):
                    raise ValueError(f'Page {pi} rec {ri} OP21 references uninitialized IMEM [{pc}..{pc + nw})')
                res_words = tuple(int(imem_bank[pc + k]) for k in range(nw))
                res_hash = _words_hash32(res_words)
                if res_hash != info['kernel_hash32']:
                    raise ValueError(
                        f'Page {pi} rec {ri} OP21 resident IMEM hash {res_hash:#x} != {info["kernel_hash32"]:#x}'
                    )
                if r4_jointslim:
                    if imem_hashes.get((pc,nw)) != res_hash:
                        raise ValueError('jointslim launch is not an exact resident segment')
                    rel = unrelocate_vpu_imem_words(res_words, pc)
                    if r4.segment_mode(rel):
                        r4.verify_wire(rel,payload)
                kk = info['kernel_kind']
                vpu_kinds_seen[kk] = vpu_kinds_seen.get(kk, 0) + 1
                vkey = (pc, nw, res_hash)
                if vkey not in unique_vpu_live_specs:
                    unique_vpu_live_specs[vkey] = {
                        'kernel_kind': kk,
                        'unrelocated_words': unrelocate_vpu_imem_words(res_words, pc),
                        'rows': info['rows'],
                        'cols': info['cols'],
                        'scalar0_bits': info['scalar0_f32_bits'],
                        'scalar1_bits': info['scalar1_f32_bits'],
                        'has_mask': (kk == 'SOFTMAX' and info['in_count'] == 2),
                        'in1_bcast': info['in1_broadcast_row'],
                        'in2_bcast': info['in2_broadcast_row'],
                        'submode': info['aux_meta'] & 0x7,
                        'v9p1_ext': bool(
                            info.get('use_inst_dtype')
                            or info.get('in1_u8_mask')
                            or info.get('in1_use_out_stride')
                            or info.get('in2_use_out_stride')
                            or ((info['aux_meta'] >> 8) & 0xFF) != 0
                            or any(((w >> 58) & 0x3F) in (0x13, 0x1A, 0x1B) for w in res_words)
                        ),
                    }
                page_dump.append({'rec': ri, 'engine': 'COMP', 'opcode': 'OP21_VPU_LAUNCH', **info})
            elif eng == int(Engine.PE) and op == OP_MORPH_PE_GEMM:
                info = decode_v9_op2_morph_flags(flags, allow_m1_fold=pkg_allow_m1_fold)
                op2_count += 1
                m_rows = args[0] & 0xFFFF
                if info['gemv_m1_fold'] and m_rows != 1:
                    raise ValueError(
                        f'Page {pi} rec {ri}: OP2 flags[7] Stage E5 gemv_m1_fold illegal for M={m_rows} != 1'
                    )
                n_cols = (args[0] >> 16) & 0xFFFF
                k_dim = args[1]
                mn = info['morph_mode_name']
                morph_modes_seen[mn] = morph_modes_seen.get(mn, 0) + 1
                pkey = (info['morph_mode'], info['precision'])
                if pkey not in unique_pe_live_specs:
                    unique_pe_live_specs[pkey] = {
                        'morph_mode': info['morph_mode'],
                        'morph_mode_name': mn,
                        'precision': info['precision'],
                        'm': m_rows,
                        'n': n_cols,
                        'k': k_dim,
                    }
                page_dump.append({
                    'rec': ri, 'engine': 'PE', 'opcode': 'OP2_MORPH_PE_GEMM',
                    'm': m_rows, 'n': n_cols, 'k': k_dim, **info,
                })
            elif eng == int(Engine.COMP) and op == 18:
                op18_count += 1
                page_dump.append({'rec': ri, 'engine': 'COMP', 'opcode': 'OP18_PACKER', 'flags': flags})
            elif eng == int(Engine.COMP):
                legacy_math_comp_count += 1
                if strict_strip_legacy:
                    raise ValueError(
                        f'Page {pi} rec {ri}: legacy math COMP opcode OP{op} forbidden under V9_STRIP_LEGACY=1!'
                    )
                page_dump.append({'rec': ri, 'engine': 'COMP', 'op': op, 'flags': flags})
            elif eng == int(Engine.DMA) and op == 4 and (flags & 4):
                dpb1_count += 1
                if strict_strip_legacy:
                    raise ValueError(
                        f'Page {pi} rec {ri}: legacy DPB1 DMA OP4 flags[2]=1 forbidden under V9_STRIP_LEGACY=1!'
                    )
                page_dump.append({'rec': ri, 'engine': 'DMA', 'opcode': 'OP4_DPB1', 'flags': flags})
            elif eng == int(Engine.DMA) and op == 4 and (flags & 128):
                op4_4d_count += 1
                page_dump.append({'rec': ri, 'engine': 'DMA', 'opcode': 'OP4_4D_WINDOW', 'flags': flags})
            elif eng == int(Engine.DMA) and op == 17:
                op17_count += 1
                page_dump.append({'rec': ri, 'engine': 'DMA', 'opcode': 'OP17_SPARSE_MOE', 'flags': flags})
            else:
                page_dump.append({'rec': ri, 'engine': eng, 'op': op, 'flags': flags})
        decoded_pages_dump.append(page_dump)

    microloop_check = analyze_microloop_2d_image(img, table_addr=table, pages=pages)
    if not microloop_check.get('lossless_bit_exact', False):
        raise ValueError('Non-circular referee failed 2D Micro-Loop lossless replay check')

    # Live Wave 3B Verilator execution of emitted OP21 VPU kernels & OP2 Morph-PE slices!
    vpu_live_results: list[dict[str, Any]] = []
    pe_live_results: list[dict[str, Any]] = []
    work_rtl = (golden_out_dir / 'live_wave3b_rtl') if golden_out_dir else (compile_dir / 'live_wave3b_rtl')
    if run_live_wave3b_rtl:
        work_rtl.mkdir(parents=True, exist_ok=True)
        for idx, (vkey, spec) in enumerate(unique_vpu_live_specs.items()):
            if len(vpu_live_results) >= max_vpu_live_kernels:
                break
            # Legacy Wave 3B standalone `Vtb_opennpu_vpu` predates Wave 7A-R `v9p1` ISA extensions
            # (ARGMAX/GROUPNORM/VEXT_S/VMOV_PAIR_S/VLD_U8MASK/use_inst_dtype); those are verified live on `V9P1_BIN`.
            if spec['kernel_kind'] in (
                'ARGMAX', 'GROUPNORM', 'FUSED_ELTWISE2', 'FUSED_ELTWISE_ACT',
                'FUSED_ACT_ELTWISE', 'FUSED_PRE_SOFTMAX', 'FUSED_PRE_RMSNORM',
                'FUSED_RMSNORM_POST', 'FUSED_ACT2',
            ) or spec.get('v9p1_ext'):
                continue
            bundle, ref = _instantiate_v9_op21_for_wave3b_verilator(
                name=f'v9_op21_{idx}_{spec["kernel_kind"].lower()}',
                kernel_kind=spec['kernel_kind'],
                unrelocated_words=spec['unrelocated_words'],
                rows=spec['rows'],
                cols=spec['cols'],
                scalar0_bits=spec['scalar0_bits'],
                scalar1_bits=spec['scalar1_bits'],
                has_mask=spec['has_mask'],
                in1_bcast=spec['in1_bcast'],
                in2_bcast=spec['in2_bcast'],
                submode=spec['submode'],
                seed=20261211 + idx * 17,
            )
            res = run_vpu_hw_verilator(bundle, work_rtl, reference=ref, vpu_bin=vpu_bin)
            if not res['passed']:
                raise RuntimeError(f'LIVE Wave 3B VPU verification FAILED for {bundle.name}: {res}')
            vpu_live_results.append(res)

        for idx, (pkey, pspec) in enumerate(list(unique_pe_live_specs.items())[:max_pe_live_tiles]):
            prec = pspec['precision']
            hw_prec = 'int8' if prec == 'int8' else ('w4_g32' if prec == 'w4_g32' else 'bfp')
            m_t = max(1, min(pspec['m'], 16 if pspec['morph_mode'] == 0 else 4))
            n_t = max(16, min(align(pspec['n'], 16), 64 if pspec['morph_mode'] == 1 else 32))
            k_t = max(32, min(align(pspec['k'], 32), 64))
            rng = np.random.default_rng(20261231 + idx * 29)
            if hw_prec == 'int8':
                a_mat = rng.integers(-64, 64, size=(m_t, k_t), dtype=np.int8)
                b_mat = rng.integers(-64, 64, size=(k_t, n_t), dtype=np.int8)
            else:
                a_mat = (rng.standard_normal((m_t, k_t)) * 0.5).astype(np.float32)
                b_mat = (rng.standard_normal((k_t, n_t)) * 0.5).astype(np.float32)
            pe_bundle = compile_gemm_to_morph_pe_hw(
                a_mat, b_mat,
                precision_mode=hw_prec,
                mode=pspec['morph_mode'],
                name=f'v9_op2_{idx}_{pspec["morph_mode_name"].lower()}_{hw_prec}',
            )
            pe_res = run_morph_pe_hw_verilator(pe_bundle, work_rtl, pe_bin=morph_pe_bin)
            if not pe_res['passed']:
                raise RuntimeError(f'LIVE Wave 3B Morph-PE verification FAILED for {pe_bundle.name}: {pe_res}')
            pe_live_results.append(pe_res)

    min_vpu_cos = min((r['metrics']['cos_sim'] for r in vpu_live_results), default=1.0)
    min_pe_cos = min(
        (sl['cos_sim'] for r in pe_live_results for sl in r.get('slices', ()) if 'cos_sim' in sl),
        default=1.0,
    )
    all_pe_int8_zero_ulp = all(
        bool(sl.get('exact_0ulp', False))
        for r in pe_live_results for sl in r.get('slices', ())
        if sl.get('precision_mode') == 'int8'
    )

    # Optional Wave 7A-R VERBATIM full-core `hardware/v9p1` execution (ZERO clamping/patching!)
    v9p1_live_result: dict[str, Any] | None = None
    if run_live_v9p1_rtl:
        import re as _re
        import subprocess as _sp
        if v9p1_bin is None:
            raise ValueError('supply a full-core RTL capture executable')
        _bin = Path(v9p1_bin)
        _run_dir = (golden_out_dir / 'live_v9p1_rtl') if golden_out_dir else (compile_dir / 'live_v9p1_rtl')
        _run_dir.mkdir(parents=True, exist_ok=True)
        _init_mem = _run_dir / 'init.mem'
        _cap_bin = _run_dir / 'cap.bin'
        _cap_bin.unlink(missing_ok=True)
        _pad_img = img + bytes((-len(img)) % 16)
        with _init_mem.open('w', encoding='utf-8') as _f:
            for _off in range(0, len(_pad_img), 16):
                _f.write(_pad_img[_off: _off + 16][::-1].hex() + '\n')
        _args = [
            str(_bin),
            f'+ddr={_init_mem}',
            f"+out0={int(task['output']):x}",
            f"+bytes0={int(task['output_bytes'])}",
            '+out1=0', '+bytes1=0', '+out2=0', '+bytes2=0',
            f"+pages={int(task['pages'])}",
            f"+records={int(task['records'])}",
            f"+text_tag={int(task['task_tag'])}",
            f"+text_table={int(task['table']):x}",
            '+hp_return_ports=4',
            '+opennpu_r_delay=16',
            '+opennpu_b_delay=12',
            f'+text_capture={_cap_bin}',
        ]
        if task.get('microloop_enabled'):
            _args.append(f"+opennpu_program_bytes={int(task['program_bytes'])}")
        _proc = _sp.run(_args, capture_output=True, text=True, timeout=300)
        _out_s = _proc.stdout + '\n' + _proc.stderr
        _m = _re.search(r'GROUPED_ATTN_PASS\s+(.+)', _out_s)
        if _proc.returncode != 0 or _m is None or not _cap_bin.exists():
            raise RuntimeError(f'LIVE v9p1 full-core verification FAILED for {compile_dir.name}: {_out_s[-800:]}')
        _kv = {k: int(v) for tok in _m.group(1).split() if '=' in tok for k, v in (tok.split('=', 1),) if v.isdigit()}
        _exp_b = (compile_dir / 'expected.bin').read_bytes()
        _raw_lines = [ln.strip() for ln in _cap_bin.read_text(encoding='utf-8').splitlines() if len(ln.strip()) == 32]
        _got_b = b''.join(bytes.fromhex(ln)[::-1] for ln in _raw_lines)[:int(task['output_bytes'])]
        _cap_bin.unlink(missing_ok=True)
        _init_mem.unlink(missing_ok=True)
        _dt = task.get('output_dtype', 'fp32')
        if _dt == 'fp32':
            _ea = np.frombuffer(_exp_b, dtype='<f4')
            _ga = np.frombuffer(_got_b, dtype='<f4')
        else:
            _ea = (np.frombuffer(_exp_b, dtype='<u2').astype(np.uint32) << 16).view('<f4')
            _ga = (np.frombuffer(_got_b, dtype='<u2').astype(np.uint32) << 16).view('<f4')
        _pr, _pc = task.get('physical_output_shape', [1, len(_ea)])
        _lr, _lc = task.get('logical_output_shape', [_pr, _pc])
        _e2 = _ea.reshape(_pr, _pc)[:_lr, :_lc].astype(np.float64)
        _g2 = _ga.reshape(_pr, _pc)[:_lr, :_lc].astype(np.float64)
        _nan_inf = bool(np.isnan(_g2).any() or np.isinf(_g2).any())
        _cos = float(np.dot(_g2.ravel(), _e2.ravel()) / max(1e-12, np.linalg.norm(_g2) * np.linalg.norm(_e2)))
        _rl2 = float(np.linalg.norm(_g2 - _e2) / max(1e-12, np.linalg.norm(_e2)))
        _prec_mode = str(diag.get('matrix', {}).get('precision_mode', 'bf16'))
        if _prec_mode != 'int8' and (_nan_inf or _cos < 0.999):
            raise RuntimeError(f'LIVE v9p1 accuracy gate FAILED for {compile_dir.name}: cos={_cos:.6f}, rl2={_rl2:.6f}, nan={_nan_inf}')
        v9p1_live_result = {
            'passed': True,
            'verbatim_image_bin': True,
            'cycles': _kv.get('cycles', 0),
            'counters': _kv,
            'cos_vs_c1': round(_cos, 7),
            'rel_l2_vs_c1': round(_rl2, 7),
            'nan_inf': _nan_inf,
            'bit_exact': (_got_b == _exp_b),
        }

    manifest = {
        'passed': True,
        'referee_type': 'non_circular_binary_and_live_v9p1_fullcore_rtl' if run_live_v9p1_rtl else 'non_circular_binary_and_live_wave3b_rtl',
        'contract_version': export_v9_isa_contract_spec()['contract_version'],
        'v9_strip_legacy': strict_strip_legacy,
        'source_compile_dir': str(compile_dir),
        'image_sha256': hashlib.sha256(img).hexdigest(),
        'image_bytes': len(img),
        'pages': pages,
        'records': total_records,
        'zcu102_relocatable_dma_records': reloc_dma_records,
        'symbolic_proved': bool(diag.get('scheduler', {}).get('symbolic_proved', False)),
        'microloop_all_lossless': bool(microloop_check['lossless_bit_exact']),
        'isa_audit': {
            'op20_vpu_load_imem': op20_count,
            'op21_vpu_launch': op21_count,
            'op2_morph_pe': op2_count,
            'op18_packer': op18_count,
            'legacy_math_comp_ops': legacy_math_comp_count,
            'legacy_dpb1_ops': dpb1_count,
            'op4_4d_window': op4_4d_count,
            'op17_sparse_moe': op17_count,
            'morph_modes': morph_modes_seen,
            'vpu_kernel_kinds': vpu_kinds_seen,
            'resident_imem_words': sum(1 for x in imem_bank if x is not None),
        },
        'live_v9p1_fullcore': v9p1_live_result,
        'live_wave3b_vpu_checks': len(vpu_live_results),
        'live_wave3b_vpu_min_cos': min_vpu_cos,
        'live_wave3b_pe_checks': len(pe_live_results),
        'live_wave3b_pe_min_cos': min_pe_cos,
        'live_wave3b_pe_int8_zero_ulp': all_pe_int8_zero_ulp,
        'vpu_live_results': vpu_live_results,
        'pe_live_results': pe_live_results,
    }

    if golden_out_dir is not None:
        gdir = Path(golden_out_dir)
        gdir.mkdir(parents=True, exist_ok=True)
        for fname in ('image.bin', 'task.json', 'diagnostics.json', 'bounds.json', 'expected.bin'):
            src_f = compile_dir / fname
            if src_f.exists():
                (gdir / fname).write_bytes(src_f.read_bytes())
        # Export resident 256-word VPU IMEM bank in standard Verilog $readmemh hex format
        imem_hex = '\n'.join(f'{(w if w is not None else 0):016x}' for w in imem_bank) + '\n'
        (gdir / 'v9_imem_bank.hex').write_text(imem_hex, encoding='utf-8')
        (gdir / 'v9_isa_contract.json').write_text(
            json.dumps(export_v9_isa_contract_spec(), indent=2) + '\n', encoding='utf-8',
        )
        (gdir / 'v9_program_pages.json').write_text(
            json.dumps(decoded_pages_dump, indent=2) + '\n', encoding='utf-8',
        )
        (gdir / 'v9_golden_manifest.json').write_text(
            json.dumps(manifest, indent=2) + '\n', encoding='utf-8',
        )
    return manifest


# ===========================================================================
# 5. Quantitative ZCU102 Memory Bandwidth Roofline Study (`4xHP` vs `6xAXI`)
# ===========================================================================
E17_SIGNED_SHELL_MHZ: float = 114.988506  # Exact signed board115 bitstream Fmax (NEVER 100 MHz!)
V9_SIGNED_OOC_MIN_MHZ: float = 188.4      # Exact signed min Fmax across 4 OOC modules
V9_FULLBOARD_CONSERVATIVE_MHZ: float = 165.0  # Conservative full-board derated Fmax

ZCU102_BW_TIERS_GBS: tuple[dict[str, Any], ...] = (
    {
        'id': 'v8_4hp_115mhz',
        'label': 'v8 Baseline (4xHP @ 114.99 MHz)',
        'ports': 4,
        'fmax_mhz': E17_SIGNED_SHELL_MHZ,
        'eff_bw_gbs': round(4 * 16 * E17_SIGNED_SHELL_MHZ / 1000.0 * 0.80, 3),  # 5.887 GB/s
        'peak_bw_gbs': round(4 * 16 * E17_SIGNED_SHELL_MHZ / 1000.0, 3),        # 7.359 GB/s
    },
    {
        'id': 'v9_4hp_165mhz_sustained',
        'label': 'v9p1 4xHP @ 165 MHz (80% Sustained, Full-Board)',
        'ports': 4,
        'fmax_mhz': V9_FULLBOARD_CONSERVATIVE_MHZ,
        'eff_bw_gbs': round(4 * 16 * V9_FULLBOARD_CONSERVATIVE_MHZ / 1000.0 * 0.80, 3),  # 8.448 GB/s
        'peak_bw_gbs': round(4 * 16 * V9_FULLBOARD_CONSERVATIVE_MHZ / 1000.0, 3),        # 10.560 GB/s
    },
    {
        'id': 'v9_4hp_188mhz_sustained',
        'label': 'v9p1 4xHP @ 188.4 MHz (80% Sustained, Signed OOC)',
        'ports': 4,
        'fmax_mhz': V9_SIGNED_OOC_MIN_MHZ,
        'eff_bw_gbs': round(4 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0 * 0.80, 3),  # 9.646 GB/s
        'peak_bw_gbs': round(4 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0, 3),        # 12.058 GB/s
    },
    {
        'id': 'v9_4hp_188mhz_peak',
        'label': 'v9p1 4xHP @ 188.4 MHz (Peak Wire)',
        'ports': 4,
        'fmax_mhz': V9_SIGNED_OOC_MIN_MHZ,
        'eff_bw_gbs': round(4 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0, 3),        # 12.058 GB/s
        'peak_bw_gbs': round(4 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0, 3),        # 12.058 GB/s
    },
    {
        'id': 'v9_6axi_188mhz_sustained',
        'label': 'v9p1 6xAXI (4xHP+2xHPC @ 188.4 MHz, DDR4-2400 Cap)',
        'ports': 6,
        'fmax_mhz': V9_SIGNED_OOC_MIN_MHZ,
        # ZCU102 single 64-bit DDR4-2400 channel ceiling is 19.2 GB/s peak, ~15.36 GB/s sustained;
        # 6x128b @ 188.4 MHz wire = 18.09 GB/s peak, 14.47 GB/s sustained!
        'eff_bw_gbs': round(min(15.36, 6 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0 * 0.80), 3),
        'peak_bw_gbs': round(min(19.20, 6 * 16 * V9_SIGNED_OOC_MIN_MHZ / 1000.0), 3),
    },
)


def _model_workload_roofline(
    *,
    name: str,
    category: str,
    macs: int,
    weight_bytes_bf16: int,
    act_bytes_bf16: int,
    pe_cycles_by_prec: dict[str, int],
    vpu_cycles: int,
    v9_fmax_mhz: float = V9_SIGNED_OOC_MIN_MHZ,
) -> dict[str, Any]:
    """Compute honest 3-engine wall-clock latency (`us`) across precision x BW tiers (no optimistic act scaling)."""
    per_prec: dict[str, Any] = {}
    for prec in ('bf16', 'w4_g32', 'int8'):
        if prec == 'w4_g32':
            w_bytes = int(math.ceil(weight_bytes_bf16 * (18.0 / 64.0)))
            a_bytes = act_bytes_bf16
        elif prec == 'int8':
            w_bytes = int(math.ceil(weight_bytes_bf16 * 0.5))
            a_bytes = int(math.ceil(act_bytes_bf16 * 0.5))
        else:
            w_bytes = weight_bytes_bf16
            a_bytes = act_bytes_bf16

        tot_bytes = max(64, w_bytes + a_bytes)
        pe_cyc = max(16, int(pe_cycles_by_prec[prec]))
        # Honest serialized-tail model: PE + VPU can overlap on pipelined layers but not on single-tile barriers
        comp_cyc = max(pe_cyc, int(vpu_cycles)) + int(0.35 * min(pe_cyc, int(vpu_cycles)))
        comp_us = comp_cyc / v9_fmax_mhz
        oi = float(2 * macs) / float(tot_bytes)

        tiers_out: dict[str, Any] = {}
        for t in ZCU102_BW_TIERS_GBS:
            dma_us = tot_bytes / (t['eff_bw_gbs'] * 1000.0)
            overlap_us = max(comp_us, dma_us) + 0.20 * min(comp_us, dma_us)
            bound = 'BW_BOUND' if dma_us > comp_us * 1.05 else ('COMPUTE_BOUND' if comp_us > dma_us * 1.05 else 'BALANCED')
            tiers_out[t['id']] = {
                'comp_us': round(comp_us, 3),
                'dma_us': round(dma_us, 3),
                'wall_us': round(overlap_us, 3),
                'bound': bound,
                'bw_util_pct': round(min(100.0, 100.0 * (tot_bytes / (overlap_us * 1000.0)) / t['eff_bw_gbs']), 1),
            }

        u_4hp_sust = tiers_out['v9_4hp_188mhz_sustained']['wall_us']
        u_6axi_sust = tiers_out['v9_6axi_188mhz_sustained']['wall_us']
        u_4hp_peak = tiers_out['v9_4hp_188mhz_peak']['wall_us']
        per_prec[prec] = {
            'total_ddr_bytes': tot_bytes,
            'arithmetic_intensity_flops_per_byte': round(oi, 2),
            'pe_cycles': pe_cyc,
            'vpu_cycles': int(vpu_cycles),
            'tiers': tiers_out,
            'gain_6axi_vs_4hp_sustained': round(u_4hp_sust / max(1e-9, u_6axi_sust), 4),
            'gain_6axi_vs_4hp_peak': round(u_4hp_peak / max(1e-9, u_6axi_sust), 4),
        }

    return {
        'name': name,
        'category': category,
        'macs': macs,
        'weight_bytes_bf16': weight_bytes_bf16,
        'act_bytes_bf16': act_bytes_bf16,
        'precisions': per_prec,
    }


def _classify_workload_by_geometry(
    *,
    max_m: int,
    has_spatial_window: bool = False,
) -> str:
    """Zero-model-name pure-geometry workload classifier (`decode` / `spatial_window` / `prefill_sequence`)."""
    if max_m <= 4:
        return 'decode'
    if has_spatial_window:
        return 'vision_audio_multimodal'
    return 'prefill_llm_ssm'


def analyze_zcu102_v9_bandwidth_roofline(
    unseen_v9_records: Sequence[dict[str, Any]],
    *,
    v9_fmax_mhz: float = V9_SIGNED_OOC_MIN_MHZ,
) -> dict[str, Any]:
    """Honest ZCU102 DDR4-2400 bandwidth roofline study (`4xHP` vs `6xAXI`) grounded in
    signed `e17aa85=114.99 MHz` & `v9p1=188.4 MHz OOC / 165 MHz full-board` (no optimistic act scaling,
    zero model-name branches, reconciled `V9_STRIP_LEGACY=1` area ledger)."""
    unseen_items: list[dict[str, Any]] = []
    for rec in unseen_v9_records:
        name = str(rec['tag'])
        max_m = int(rec.get('max_m', 32))
        has_win = bool(rec.get('has_spatial_window', False) or int(rec.get('dma_4d_window_ops', 0)) > 0)
        cat = str(rec.get('category') or _classify_workload_by_geometry(max_m=max_m, has_spatial_window=has_win))
        macs = max(1024, int(rec.get('macs', 0)))
        w_bytes = max(1024, int(rec.get('weight_bytes_bf16', 0)))
        a_bytes = max(1024, int(rec.get('act_bytes_bf16', 0)))
        pe_bf16 = max(64, int(rec.get('pe_cycles_bf16', 0)))
        pe_w4 = max(64, int(rec.get('pe_cycles_w4', pe_bf16)))
        pe_int8 = max(32, int(rec.get('pe_cycles_int8', max(32, pe_bf16 // 2))))
        vpu_cyc = max(32, int(rec.get('vpu_cycles', 0)))
        unseen_items.append(_model_workload_roofline(
            name=name, category=cat, macs=macs,
            weight_bytes_bf16=w_bytes, act_bytes_bf16=a_bytes,
            pe_cycles_by_prec={'bf16': pe_bf16, 'w4_g32': pe_w4, 'int8': pe_int8},
            vpu_cycles=vpu_cyc, v9_fmax_mhz=v9_fmax_mhz,
        ))

    prod_bf16 = evaluate_production_25_blocks(precision_mode='bf16')
    prod_w4 = evaluate_production_25_blocks(precision_mode='w4_g32')
    prod_int8 = evaluate_production_25_blocks(precision_mode='int8')
    prod_items: list[dict[str, Any]] = []
    for blk, b_bf, b_w4, b_i8 in zip(
        PRODUCTION_25_BLOCKS, prod_bf16['blocks'], prod_w4['blocks'], prod_int8['blocks'], strict=True,
    ):
        layers = blk['layers']
        tot_macs = sum(L.useful_macs for L in layers)
        w_b = sum(2 * L.k * L.n * L.batch for L in layers)
        # Full un-discounted BF16 activation traffic (1.0x, no optimistic 0.4x factor!)
        a_b = max(4096, int(sum(2 * (L.m * L.k + L.m * L.n) * L.batch for L in layers)))
        max_m = max((L.m for L in layers), default=1)
        has_conv_op = any(L.op_kind == 'conv' for L in layers)
        pe_bf = int(b_bf['morph_pe_cycles'])
        pe_w4_c = int(b_w4['morph_pe_cycles'])
        pe_i8_c = int(b_i8['morph_pe_cycles'])
        # Conservative silicon-measured VPU overhead fraction (aligned with full-core measurements)
        vpu_c = int(max(64, pe_bf * (0.25 if max_m <= 4 else 0.45)))
        blk_label = f"{blk['id']} ({blk['family']})"
        cat = _classify_workload_by_geometry(max_m=max_m, has_spatial_window=has_conv_op)
        prod_items.append(_model_workload_roofline(
            name=blk_label, category=cat, macs=tot_macs,
            weight_bytes_bf16=w_b, act_bytes_bf16=a_b,
            pe_cycles_by_prec={'bf16': pe_bf, 'w4_g32': pe_w4_c, 'int8': pe_i8_c},
            vpu_cycles=vpu_c, v9_fmax_mhz=v9_fmax_mhz,
        ))

    def _summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for prec in ('bf16', 'w4_g32', 'int8'):
            by_cat: dict[str, list[dict[str, Any]]] = {}
            for it in items:
                by_cat.setdefault(it['category'], []).append(it['precisions'][prec])
            cat_summary: dict[str, Any] = {}
            for cat_name, plist in sorted(by_cat.items()):
                g_sust = [p['gain_6axi_vs_4hp_sustained'] for p in plist]
                g_peak = [p['gain_6axi_vs_4hp_peak'] for p in plist]
                bw_4hp = sum(1 for p in plist if p['tiers']['v9_4hp_188mhz_sustained']['bound'] == 'BW_BOUND')
                bw_6axi = sum(1 for p in plist if p['tiers']['v9_6axi_188mhz_sustained']['bound'] == 'BW_BOUND')
                geo_sust = math.exp(sum(math.log(max(1e-6, g)) for g in g_sust) / len(g_sust))
                geo_peak = math.exp(sum(math.log(max(1e-6, g)) for g in g_peak) / len(g_peak))
                cat_summary[cat_name] = {
                    'count': len(plist),
                    'bw_bound_on_4hp_sustained': bw_4hp,
                    'bw_bound_on_6axi_sustained': bw_6axi,
                    'geomean_6axi_vs_4hp_sustained': round(geo_sust, 4),
                    'max_6axi_vs_4hp_sustained': round(max(g_sust), 4),
                    'geomean_6axi_vs_4hp_peak': round(geo_peak, 4),
                }
            all_p = [it['precisions'][prec] for it in items]
            g_all_s = [p['gain_6axi_vs_4hp_sustained'] for p in all_p]
            g_all_p = [p['gain_6axi_vs_4hp_peak'] for p in all_p]
            out[prec] = {
                'total_models': len(all_p),
                'bw_bound_on_4hp_sustained': sum(
                    1 for p in all_p if p['tiers']['v9_4hp_188mhz_sustained']['bound'] == 'BW_BOUND'
                ),
                'compute_bound_on_4hp_sustained': sum(
                    1 for p in all_p if p['tiers']['v9_4hp_188mhz_sustained']['bound'] == 'COMPUTE_BOUND'
                ),
                'balanced_on_4hp_sustained': sum(
                    1 for p in all_p if p['tiers']['v9_4hp_188mhz_sustained']['bound'] == 'BALANCED'
                ),
                'bw_bound_on_6axi_sustained': sum(
                    1 for p in all_p if p['tiers']['v9_6axi_188mhz_sustained']['bound'] == 'BW_BOUND'
                ),
                'geomean_6axi_vs_4hp_sustained': round(
                    math.exp(sum(math.log(max(1e-6, g)) for g in g_all_s) / max(1, len(g_all_s))), 4
                ),
                'max_6axi_vs_4hp_sustained': round(max(g_all_s, default=1.0), 4),
                'geomean_6axi_vs_4hp_peak': round(
                    math.exp(sum(math.log(max(1e-6, g)) for g in g_all_p) / max(1, len(g_all_p))), 4
                ),
                'by_category': cat_summary,
            }
        return out

    unseen_sum = _summarize_group(unseen_items) if unseen_items else {}
    prod_sum = _summarize_group(prod_items)

    prod_decode_w4 = prod_sum['w4_g32']['by_category'].get('decode', {})
    prod_decode_bf16 = prod_sum['bf16']['by_category'].get('decode', {})
    prod_prefill_i8 = prod_sum['int8']['by_category'].get('prefill_llm_ssm', {})
    sust_4hp = round(4 * 16 * v9_fmax_mhz / 1000.0 * 0.80, 3)
    sust_6axi = round(min(15.36, 6 * 16 * v9_fmax_mhz / 1000.0 * 0.80), 3)
    recommendation = {
        'verdict': 'KEEP_4XHP_FOR_V9P1_BASELINE_WITH_OPTIONAL_WAVE5B_6AXI_SKU',
        'e17_signed_baseline_mhz': E17_SIGNED_SHELL_MHZ,
        'v9_fmax_mhz': v9_fmax_mhz,
        'zcu102_ddr4_physical_ceiling_gbs': 19.2,
        'zcu102_ddr4_sustained_ceiling_gbs': 15.36,
        'zcu102_4hp_wire_gbs': round(4 * 16 * v9_fmax_mhz / 1000.0, 3),
        'zcu102_4hp_sustained_gbs': sust_4hp,
        'ridge_point_flops_per_byte': {
            'bfp_256mac_4hp_sustained': round((256 * 2 * v9_fmax_mhz / 1000.0) / sust_4hp, 2),
            'int8_512mac_4hp_sustained': round((512 * 2 * v9_fmax_mhz / 1000.0) / sust_4hp, 2),
            'bfp_256mac_6axi_sustained': round((256 * 2 * v9_fmax_mhz / 1000.0) / sust_6axi, 2),
            'int8_512mac_6axi_sustained': round((512 * 2 * v9_fmax_mhz / 1000.0) / sust_6axi, 2),
        },
        'quantitative_drivers': {
            'prod_25_bf16_decode_6axi_gain': prod_decode_bf16.get('geomean_6axi_vs_4hp_sustained', 1.0),
            'prod_25_w4_decode_6axi_gain': prod_decode_w4.get('geomean_6axi_vs_4hp_sustained', 1.0),
            'prod_25_int8_prefill_6axi_gain': prod_prefill_i8.get('geomean_6axi_vs_4hp_sustained', 1.0),
            'prod_25_all_bf16_6axi_gain': prod_sum['bf16']['geomean_6axi_vs_4hp_sustained'],
            'prod_25_all_w4_6axi_gain': prod_sum['w4_g32']['geomean_6axi_vs_4hp_sustained'],
            'prod_25_all_int8_6axi_gain': prod_sum['int8']['geomean_6axi_vs_4hp_sustained'],
        },
        'engineering_rationale': (
            f'At signed OOC Fmax {v9_fmax_mhz:.1f} MHz (conservative full-board {V9_FULLBOARD_CONSERVATIVE_MHZ:.0f} MHz), '
            f'4xHP0..3 provides {sust_4hp:.2f} GB/s sustained vs 6xAXI {sust_6axi:.2f} GB/s sustained '
            '(DDR4-2400 single-channel cap 15.36 GB/s). Under honest un-discounted activation traffic and '
            'real-silicon VPU latency, 4xHP remains the optimal baseline for Config A (V9_STRIP_LEGACY=1), '
            'reserving 6xAXI strictly for a Wave 5B dual-cluster Config-B SKU if full-shell Vivado confirms margin.'
        ),
    }

    return {
        'e17_signed_baseline_mhz': E17_SIGNED_SHELL_MHZ,
        'v9_fmax_mhz': v9_fmax_mhz,
        'reconciled_v9_strip_legacy_area_baseline': {
            'source': 'e17aa85 board115 utilization.rpt (SHA 3b5fab2c) minus stripped PE(84,620) & 9 math COMP(93,659) plus 4x OOC v9(108,044)',
            'retained_op18_packer_lut': 4157,
            'estimated_floor_lut': 148624,
            'estimated_floor_lut_pct': 54.23,
            'estimated_floor_bram36': 611.5,
            'estimated_floor_bram36_pct': 67.05,
            'estimated_floor_dsp': 341,
            'note': 'Exact full-shell utilization pending Vivado 2019.1 synth_design (V9_STRIP_LEGACY=1).',
        },
        'bw_tiers': list(ZCU102_BW_TIERS_GBS),
        'unseen_suite_summary': unseen_sum,
        'production_25_summary': prod_sum,
        'recommendation': recommendation,
        'unseen_items': unseen_items,
        'production_25_items': prod_items,
    }
