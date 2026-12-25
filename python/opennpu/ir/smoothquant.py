"""Wave 10A Breakthrough 3: True End-to-End SmoothQuant W8A8 Compiler & Live `v9p4` Verifier.

Zero model specialization, frozen `CORE5` untouched (`CORE5_DIFF=0`), 100% native hardware execution
on `hardware/v9p4` (`OpenNPU-ISA v1.0`):
  - `OP4` (`1 B/elem`): Packed WP486 INT8 weights (`N*K` bytes) & INT8 activations (`M*K` bytes)
  - `OP2` (`flags[10]=1`): Morph-PE-256 WP486 INT8 (`512 INT8 MAC/mat_clk` @ `2x mat_clk` -> exact INT32)
  - `OP21` (`v9p4` 8-Lane ANY-2 VPU):
      * `OP_VI2F` (`6'd28`, `subop=0/1/2`): exact 2-cycle IEEE-754 RNE INT32/UINT32/8xINT8 -> FP32
      * `OP_VF2I` (`6'd29`, `subop=0/1/2/3`): exact 2-cycle RNE + NaN->0 + saturating FP32 -> INT8/INT32/UINT8
      * `OP_VST.i8` (`OP_VST`, `subop=2`): packed 8-byte INT8 store directly in WP486 `A`-matrix layout
      * `OP_VLD.i8` (`OP_VLD`, `subop=3`): packed 8-byte INT8 load into `vd[63:0]`
  - Full SmoothQuant (Xiao et al., ICML 2023, `alpha=0.5`) per-channel migration fused directly into
    Norm/Act/SwiGLU VPU epilogues with zero host CPU trips between layers and zero clamp hacks!
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand, lower_engine_graph
from opennpu.ir.graph_ir import GraphStorage
from opennpu.isa.commands import dma_transfer, paired_projection
from opennpu.lowering.matmul import align
from opennpu.ir.microloop import emit_v6_microloop_image
from opennpu.scheduler.engine_scheduler import coalesce_and_schedule_pages
from opennpu.lowering.compiler import VPUIMEMCache, _select_v9_morph_mode_for_op2
from opennpu.isa.contract import (
    make_op20_command,
    make_op21_command,
    upgrade_op2_to_v9_morph_cmd,
    validate_v9_command,
)
from opennpu.lowering.vpu_microcode import (
    VCHAIN_A_BYPASS,
    VCHAIN_A_MUL,
    VCHAIN_A_MUL_SAUX,
    VCHAIN_A_SQR,
    VCHAIN_A_SUB,
    VCHAIN_A_VI2F,
    VCHAIN_B_BYPASS,
    VCHAIN_B_FMA_S1_S2,
    VCHAIN_B_MUL_S1,
    VCHAIN_B_SQR,
    VCHAIN_B_VF2I,
    VCHAIN_C_ACT,
    VCHAIN_C_BYPASS,
    VCHAIN_C_MUL_S2,
    VCHAIN_C_VF2I,
    VCHAIN_RB_AFTER_A,
    VCHAIN_RB_AFTER_C,
    VCHAIN_RB_S0,
    VCHAIN_RED_MAX,
    VCHAIN_RED_SUM,
    VCHAIN_S0_RB,
    VCHAIN_S0_VLD0,
    VCHAIN_S1_SRF,
    VCHAIN_S1_VLD1,
    VCHAIN_S2_NONE,
    VCHAIN_S2_VLD2,
    VCHAIN_VST_FP32_CFG,
    VCHAIN_VST_I8_PACKED,
    VPU_HW_ACT_GELU_TANH,
    VPU_HW_ACT_SILU,
    VPU_HW_SFU_RSQRT,
    VPU_HW_VF2I_I8_PACKED,
    VPU_HW_VF2I_S8_32B,
    VPU_HW_VF2I_S32,
    VPU_HW_VF2I_U8_32B,
    VPU_HW_VI2F_I8_PACKED,
    VPU_HW_VI2F_S32,
    VPU_HW_VI2F_U32,
    VPUHardwareAssembler,
    _f32_to_u32,
    schedule_vpu_2wide_dual_issue,
    validate_vpu_hw_program,
)


# ===========================================================================
# 1. Exact WP486 INT8 Weight Packer & SmoothQuant Mathematical Calibration
# ===========================================================================
def pack_wp486_int8_weights(q_w_nk: np.ndarray) -> bytes:
    """Pack `(N, K)` int8 weights (`N%32==0, K%32==0`) into exact `matrix_morph_pe_frontend.sv`
    WP486 64B-line `W0/W1` layout (`1 B/elem`: `(K//2, N//32, 2, 32)` contiguous int8)."""
    w = np.asarray(q_w_nk, dtype=np.int8)
    if w.ndim != 2:
        raise ValueError(f'Expected 2D (N, K) weight tensor, got shape {w.shape}')
    n, k = int(w.shape[0]), int(w.shape[1])
    if n <= 0 or k <= 0 or (n % 32) != 0 or (k % 32) != 0:
        raise ValueError(f'WP486 INT8 requires N%32==0 and K%32==0, got ({n}, {k})')
    packed = np.ascontiguousarray(
        w.reshape(n // 32, 32, k // 2, 2).transpose(2, 0, 3, 1),
        dtype=np.int8,
    )
    return packed.tobytes()


def quantize_fp32_to_int8_rne(x: np.ndarray, inv_scale: float | np.ndarray) -> np.ndarray:
    """Exact numpy reference for `device_vpu_cvt8.sv` `OP_VF2I` RNE + NaN->0 + `[-128, +127]` clamp."""
    scaled = np.asarray(x, dtype=np.float32) * np.asarray(inv_scale, dtype=np.float32)
    scaled = np.where(np.isnan(scaled), np.float32(0.0), scaled)
    rounded = np.rint(scaled)
    return np.clip(rounded, -128.0, 127.0).astype(np.int8)


def smoothquant_calibrate_linear(
    x_calib: np.ndarray,
    w_nk: np.ndarray,
    *,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Xiao et al. (ICML 2023) SmoothQuant calibration:
      `s_j = max(|x[:, j]|)^alpha / max(|W[:, j]|)^(1 - alpha)`
      `x_sm = x / s`, `W_sm = W * s` (exact algebraic identity `x_sm @ W_sm^T == x @ W^T`).
    Returns per-channel migration vector `smooth_s`, symmetric activation `scale_x`/`inv_scale_x`,
    per-output-channel weight scales `scale_w`, packed WP486 INT8 weights `q_w_nk`, and combined
    per-output-channel dequantization vector `deq_scale = scale_x * scale_w`.
    """
    x = np.asarray(x_calib, dtype=np.float32)
    w = np.asarray(w_nk, dtype=np.float32)
    x2 = x.reshape(-1, x.shape[-1])
    act_max = np.maximum(np.max(np.abs(x2), axis=0), np.float32(1e-5))
    w_max_in = np.maximum(np.max(np.abs(w), axis=0), np.float32(1e-5))
    smooth_s = np.power(act_max, alpha) / np.power(w_max_in, 1.0 - alpha)
    smooth_s = np.clip(smooth_s, 1e-3, 1e3).astype(np.float32)

    x_sm = x2 / smooth_s[None, :]
    w_sm = w * smooth_s[None, :]

    max_x = float(np.max(np.abs(x_sm)))
    scale_x = np.float32(max(max_x, 1e-6) / 127.0)
    inv_scale_x = np.float32(1.0 / float(scale_x))
    q_x = quantize_fp32_to_int8_rne(x_sm, inv_scale_x).reshape(x.shape)

    max_w_out = np.maximum(np.max(np.abs(w_sm), axis=1), np.float32(1e-6))
    scale_w = (max_w_out / np.float32(127.0)).astype(np.float32)
    q_w = quantize_fp32_to_int8_rne(w_sm, (np.float32(1.0) / scale_w)[:, None])
    deq_scale = (scale_x * scale_w).astype(np.float32)

    return {
        'smooth_s': smooth_s,
        'inv_smooth_s': (np.float32(1.0) / smooth_s).astype(np.float32),
        'scale_x': float(scale_x),
        'inv_scale_x': float(inv_scale_x),
        'q_x': q_x,
        'scale_w': scale_w,
        'q_w': q_w,
        'deq_scale': deq_scale,
    }


# ===========================================================================
# 2. Reusable `hardware/v9p4` W8A8 VPU Microcode Kernels (ANY-2 Scheduled!)
# ===========================================================================
def build_v9p4_w8a8_norm_quant_imem(
    *,
    norm_kind: str = 'rmsnorm',
    unroll_sh: int = 2,
    schedule_2wide: bool = True,
    any2_pipes: bool = True,
    use_vstream: bool = False,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Single-SRAM-trip `Norm(FP32 X) * fused_gamma_inv_smooth_scale -> VF2I.i8 -> VST.i8`!

    Fuses RMSNorm/LayerNorm + SmoothQuant channel migration + symmetric INT8 quantization into ONE
    `OP21` launch (output written directly in WP486 `1 B/elem` INT8 layout for next `OP2`!):
      - `AGU0`: input FP32 `x[rows, cols]`
      - `AGU1`: broadcast row FP32 `eff_gamma[cols] = gamma * inv_smooth_s * inv_scale_x`
      - `AGU2` (LayerNorm only): broadcast row FP32 `eff_beta[cols] = beta * inv_smooth_s * inv_scale_x`
      - `AGU3`: output packed INT8 `q_x[rows, cols]` (`out_row_stride_bytes = cols`)
      - `SRF[0]`: `eps`, `SRF[1]`: `1.0 / cols`
    """
    if use_vstream:
        a = VPUHardwareAssembler()
        if norm_kind == 'rmsnorm':
            a.loop_begin(0, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SQR, s0_src=VCHAIN_S0_VLD0,
                tap_rb=VCHAIN_RB_S0, tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)
            a.sadd(5, 5, 0)
            a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL_SAUX,
                stage_b=VCHAIN_B_MUL_S1,
                stage_c=VCHAIN_C_VF2I,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_VLD1,
                sink_vst=VCHAIN_VST_I8_PACKED,
                cvt_subop=VPU_HW_VF2I_I8_PACKED,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=1, s_aux=6)
            a.loop_end(0)
            a.halt()
        elif norm_kind == 'layernorm':
            a.loop_begin(0, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0,
                tap_rb=VCHAIN_RB_S0, tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0)
            a.vred_get_sum(4)
            a.smul(5, 4, 1)
            a.vred_clr(True, False)
            a.vchain_cfg(
                stage_a=VCHAIN_A_SUB, stage_b=VCHAIN_B_SQR,
                s0_src=VCHAIN_S0_RB, s1_src=VCHAIN_S1_SRF,
                tap_rb=VCHAIN_RB_AFTER_A, tap_red=VCHAIN_RED_SUM,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=5)
            a.vred_get_sum(6)
            a.smul(7, 6, 1)
            a.sadd(7, 7, 0)
            a.ssfu(8, 7, VPU_HW_SFU_RSQRT)
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL_SAUX,
                stage_b=VCHAIN_B_FMA_S1_S2,
                stage_c=VCHAIN_C_VF2I,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_VLD1,
                s2_src=VCHAIN_S2_VLD2,
                sink_vst=VCHAIN_VST_I8_PACKED,
                cvt_subop=VPU_HW_VF2I_I8_PACKED,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=1, src2=2, s_aux=8)
            a.loop_end(0)
            a.halt()
        else:
            raise ValueError(f'Unsupported norm_kind={norm_kind!r}')
        words = tuple(a.code)
        val = validate_vpu_hw_program(words)
        val['vstream'] = True
        return words, val
    u = 1 << unroll_sh
    a = VPUHardwareAssembler()
    if norm_kind == 'rmsnorm':
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=unroll_sh)
        for k in range(u):
            a.vld(k, 0, bf16=False)
        for k in range(u):
            a.vrst(k, k, sh=unroll_sh)
        for k in range(u):
            a.vmul(u + k, k, k)
        for k in range(u):
            a.vred_sum(u + k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)
        a.sadd(5, 5, 0)
        a.ssfu(6, 5, VPU_HW_SFU_RSQRT)
        a.loop_begin(1, 1, subop=unroll_sh)
        for k in range(u):
            a.vrld(k, k, sh=unroll_sh)
        for k in range(u):
            a.vmul(2 * u + k, k, 6, vb_s=True)
        for k in range(u):
            a.vld(u + k, 1, bf16=False)
        for k in range(u):
            a.vmul(3 * u + k, 2 * u + k, u + k)
        for k in range(u):
            a.vf2i(k, 3 * u + k, VPU_HW_VF2I_I8_PACKED)
        for k in range(u):
            a.vst_i8(3, k)
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    elif norm_kind == 'layernorm':
        a.loop_begin(0, 1)
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=unroll_sh)
        for k in range(u):
            a.vld(k, 0, bf16=False)
        for k in range(u):
            a.vrst(k, k, sh=unroll_sh)
        for k in range(u):
            a.vred_sum(k)
        a.loop_end(1)
        a.vred_get_sum(4)
        a.smul(5, 4, 1)  # S5 = mean
        a.vred_clr(True, False)
        a.loop_begin(1, 1, subop=unroll_sh)
        for k in range(u):
            a.vrld(k, k, sh=unroll_sh)
        for k in range(u):
            a.vadd(u + k, k, 5, vb_s=True, neg_b=True)
        for k in range(u):
            a.vrst(u + k, k, sh=unroll_sh)
        for k in range(u):
            a.vmul(2 * u + k, u + k, u + k)
        for k in range(u):
            a.vred_sum(2 * u + k)
        a.loop_end(1)
        a.vred_get_sum(6)
        a.smul(7, 6, 1)
        a.sadd(7, 7, 0)
        a.ssfu(8, 7, VPU_HW_SFU_RSQRT)  # S8 = inv_std
        a.loop_begin(1, 1, subop=unroll_sh)
        for k in range(u):
            a.vrld(k, k, sh=unroll_sh)
        for k in range(u):
            a.vmul(u + k, k, 8, vb_s=True)
        for k in range(u):
            a.vld(2 * u + k, 1, bf16=False)
        for k in range(u):
            a.vld(3 * u + k, 2, bf16=False)
        for k in range(u):
            a.vfma(k, u + k, 2 * u + k, 3 * u + k)
        for k in range(u):
            a.vf2i(u + k, k, VPU_HW_VF2I_I8_PACKED)
        for k in range(u):
            a.vst_i8(3, u + k)
        a.loop_end(1)
        a.loop_end(0)
        a.halt()
    else:
        raise ValueError(f'Unsupported norm_kind={norm_kind!r}')

    words: tuple[int, ...] = tuple(a.code)
    if schedule_2wide:
        words, val = schedule_vpu_2wide_dual_issue(words, any2_pipes=any2_pipes)
    else:
        val = validate_vpu_hw_program(words)
    return words, val


def build_v9p4_w8a8_dequant_act_requant_imem(
    *,
    act_kind: str = 'GELU',
    with_bias: bool = True,
    requant_i8: bool = True,
    with_residual_out: bool = False,
    unroll_sh: int = 2,
    schedule_2wide: bool = True,
    any2_pipes: bool = True,
    use_vstream: bool = False,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Fused W8A8 `OP2(INT32) -> VI2F -> dequant -> [bias] -> [act] -> [requant VF2I + VST.i8 | res + VST.fp32]`.

    - `AGU0`: INT32 GEMM output `[rows, cols]`
    - `AGU1`: broadcast row FP32 `deq_scale[cols]`
    - `AGU2`: optional broadcast row FP32 `bias[cols]` (or full 2D FP32 `residual[rows, cols]` when `with_residual_out=True`)
    - `AGU3`: packed INT8 output (`out_row_stride_bytes = cols`) if `requant_i8` else FP32 output
    - `SRF[0]`: `inv_scale_next` (scalar FP32) when `requant_i8=True`
    """
    if use_vstream:
        has_s2 = bool(with_bias or with_residual_out)
        if act_kind == 'SILU':
            st_c, act_sub = VCHAIN_C_ACT, VPU_HW_ACT_SILU
        elif act_kind == 'GELU':
            st_c, act_sub = VCHAIN_C_ACT, VPU_HW_ACT_GELU_TANH
        elif act_kind == 'NONE':
            st_c, act_sub = VCHAIN_C_BYPASS, 0
        else:
            raise ValueError(f'Unsupported act_kind={act_kind!r}')
        a = VPUHardwareAssembler()
        if not requant_i8:
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=(VCHAIN_B_FMA_S1_S2 if has_s2 else VCHAIN_B_MUL_S1),
                stage_c=st_c,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_VLD1,
                s2_src=(VCHAIN_S2_VLD2 if has_s2 else VCHAIN_S2_NONE),
                sink_vst=VCHAIN_VST_FP32_CFG,
                sfu_act_subop=act_sub,
                cvt_subop=VPU_HW_VI2F_S32,
            )
            a.loop_begin(0, 1)
            a.vchain_run(agu_dst=3, src0=0, src1=1, src2=(2 if has_s2 else 0))
            a.loop_end(0)
            a.halt()
        else:
            # 2-pass RowBuf VSTREAM: Pass 1 (VI2F + FMA/MUL + ACT -> RB), Pass 2 (RB * SRF[0] -> VF2I -> VST.i8)
            a.loop_begin(0, 1)
            a.vchain_cfg(
                stage_a=VCHAIN_A_VI2F,
                stage_b=(VCHAIN_B_FMA_S1_S2 if has_s2 else VCHAIN_B_MUL_S1),
                stage_c=st_c,
                s0_src=VCHAIN_S0_VLD0,
                s1_src=VCHAIN_S1_VLD1,
                s2_src=(VCHAIN_S2_VLD2 if has_s2 else VCHAIN_S2_NONE),
                tap_rb=VCHAIN_RB_AFTER_C,
                sfu_act_subop=act_sub,
                cvt_subop=VPU_HW_VI2F_S32,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=1, src2=(2 if has_s2 else 0))
            a.vchain_cfg(
                stage_a=VCHAIN_A_MUL,
                stage_b=VCHAIN_B_VF2I,
                s0_src=VCHAIN_S0_RB,
                s1_src=VCHAIN_S1_SRF,
                sink_vst=VCHAIN_VST_I8_PACKED,
                cvt_subop=VPU_HW_VF2I_I8_PACKED,
            )
            a.vchain_run(agu_dst=3, src0=0, src1=0)
            a.loop_end(0)
            a.halt()
        words = tuple(a.code)
        val = validate_vpu_hw_program(words)
        val['vstream'] = True
        return words, val
    u = 1 << unroll_sh
    a = VPUHardwareAssembler()
    a.loop_begin(0, 1)
    a.loop_begin(1, 1, subop=unroll_sh)
    for k in range(u):
        a.vld(k, 0, bf16=False)
    for k in range(u):
        a.vi2f(u + k, k, VPU_HW_VI2F_S32)
    for k in range(u):
        a.vld(2 * u + k, 1, bf16=False)
    if with_bias or with_residual_out:
        for k in range(u):
            a.vld(3 * u + k, 2, bf16=False)
        for k in range(u):
            a.vfma(k, u + k, 2 * u + k, 3 * u + k)
    else:
        for k in range(u):
            a.vmul(k, u + k, 2 * u + k)

    cur_base = 0
    if act_kind == 'SILU':
        for k in range(u):
            a.vact(u + k, cur_base + k, VPU_HW_ACT_SILU)
        cur_base = u
    elif act_kind == 'GELU':
        for k in range(u):
            a.vact(u + k, cur_base + k, VPU_HW_ACT_GELU_TANH)
        cur_base = u
    elif act_kind != 'NONE':
        raise ValueError(f'Unsupported act_kind={act_kind!r}')

    if requant_i8:
        for k in range(u):
            a.vmul(2 * u + k, cur_base + k, 0, vb_s=True)
        for k in range(u):
            a.vf2i(3 * u + k, 2 * u + k, VPU_HW_VF2I_I8_PACKED)
        for k in range(u):
            a.vst_i8(3, 3 * u + k)
    else:
        for k in range(u):
            a.vst(3, cur_base + k, bf16=False)
    a.loop_end(1)
    a.loop_end(0)
    a.halt()

    words: tuple[int, ...] = tuple(a.code)
    if schedule_2wide:
        words, val = schedule_vpu_2wide_dual_issue(words, any2_pipes=any2_pipes)
    else:
        val = validate_vpu_hw_program(words)
    return words, val


def build_v9p4_w8a8_dequant_mul_requant_imem(
    *,
    unroll_sh: int = 2,
    schedule_2wide: bool = True,
    any2_pipes: bool = True,
    use_vstream: bool = False,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """SwiGLU/GeGLU 2nd half: `VI2F(up_i32) * deq_scale_u * act_gate_fp32 * inv_scale_down -> VF2I.i8 -> VST.i8`.

    - `AGU0`: `up_i32[rows, cols]` (INT32)
    - `AGU1`: broadcast row FP32 `deq_scale_u[cols]` (already folded with `inv_smooth_s_down * inv_scale_down`!)
    - `AGU2`: 2D FP32 `act_gate[rows, cols]` (same stride as `AGU0`!)
    - `AGU3`: packed INT8 `[rows, cols]` (`out_row_stride_bytes = cols`)
    """
    if use_vstream:
        a = VPUHardwareAssembler()
        a.loop_begin(0, 1)
        a.vchain_cfg(
            stage_a=VCHAIN_A_VI2F,
            stage_b=VCHAIN_B_MUL_S1,
            stage_c=VCHAIN_C_MUL_S2,
            s0_src=VCHAIN_S0_VLD0,
            s1_src=VCHAIN_S1_VLD1,
            s2_src=VCHAIN_S2_VLD2,
            tap_rb=VCHAIN_RB_AFTER_C,
            cvt_subop=VPU_HW_VI2F_S32,
        )
        a.vchain_run(agu_dst=3, src0=0, src1=1, src2=2)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS,
            stage_b=VCHAIN_B_VF2I,
            s0_src=VCHAIN_S0_RB,
            sink_vst=VCHAIN_VST_I8_PACKED,
            cvt_subop=VPU_HW_VF2I_I8_PACKED,
        )
        a.vchain_run(agu_dst=3, src0=0)
        a.loop_end(0)
        a.halt()
        words = tuple(a.code)
        val = validate_vpu_hw_program(words)
        val['vstream'] = True
        return words, val
    u = 1 << unroll_sh
    a = VPUHardwareAssembler()
    a.loop_begin(0, 1)
    a.loop_begin(1, 1, subop=unroll_sh)
    for k in range(u):
        a.vld(k, 0, bf16=False)
    for k in range(u):
        a.vi2f(u + k, k, VPU_HW_VI2F_S32)
    for k in range(u):
        a.vld(2 * u + k, 1, bf16=False)
    for k in range(u):
        a.vmul(k, u + k, 2 * u + k)
    for k in range(u):
        a.vld(3 * u + k, 2, bf16=False)
    for k in range(u):
        a.vmul(u + k, k, 3 * u + k)
    for k in range(u):
        a.vf2i(2 * u + k, u + k, VPU_HW_VF2I_I8_PACKED)
    for k in range(u):
        a.vst_i8(3, 2 * u + k)
    a.loop_end(1)
    a.loop_end(0)
    a.halt()

    words: tuple[int, ...] = tuple(a.code)
    if schedule_2wide:
        words, val = schedule_vpu_2wide_dual_issue(words, any2_pipes=any2_pipes)
    else:
        val = validate_vpu_hw_program(words)
    return words, val


def build_v9p4_cvt8_torture_imem(
    mode: str,
    *,
    schedule_2wide: bool = True,
    any2_pipes: bool = True,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Bit-exact `device_vpu_cvt8.sv` + `VLD.i8`/`VST.i8` micro-kernel for standalone/fullcore RTL verification."""
    a = VPUHardwareAssembler()
    a.loop_begin(0, 1)
    a.loop_begin(1, 1, subop=0)
    if mode == 'vi2f_s32':
        a.vld(0, 0, bf16=False)
        a.vi2f(1, 0, VPU_HW_VI2F_S32)
        a.vst(3, 1, bf16=False)
    elif mode == 'vi2f_u32':
        a.vld(0, 0, bf16=False)
        a.vi2f(1, 0, VPU_HW_VI2F_U32)
        a.vst(3, 1, bf16=False)
    elif mode == 'vf2i_s8_32b':
        a.vld(0, 0, bf16=False)
        a.vf2i(1, 0, VPU_HW_VF2I_S8_32B)
        a.vst(3, 1, bf16=False)
    elif mode == 'vf2i_s32':
        a.vld(0, 0, bf16=False)
        a.vf2i(1, 0, VPU_HW_VF2I_S32)
        a.vst(3, 1, bf16=False)
    elif mode == 'vf2i_u8_32b':
        a.vld(0, 0, bf16=False)
        a.vf2i(1, 0, VPU_HW_VF2I_U8_32B)
        a.vst(3, 1, bf16=False)
    elif mode == 'i8_roundtrip_pack_unpack':
        # FP32 -> VF2I(i8_packed) -> VI2F(i8_packed) -> FP32 (tests packed 8xINT8 format!)
        a.vld(0, 0, bf16=False)
        a.vf2i(1, 0, VPU_HW_VF2I_I8_PACKED)
        a.vi2f(2, 1, VPU_HW_VI2F_I8_PACKED)
        a.vst(3, 2, bf16=False)
    elif mode == 'vld_i8_vi2f':
        # Packed 1B/elem INT8 in SRAM -> VLD.i8 -> VI2F(subop=2) -> FP32 out!
        a.vld_i8(0, 0)
        a.vi2f(1, 0, VPU_HW_VI2F_I8_PACKED)
        a.vst(3, 1, bf16=False)
    else:
        raise ValueError(f'Unknown cvt8 torture mode: {mode!r}')
    a.loop_end(1)
    a.loop_end(0)
    a.halt()
    words: tuple[int, ...] = tuple(a.code)
    if schedule_2wide:
        words, val = schedule_vpu_2wide_dual_issue(words, any2_pipes=any2_pipes)
    else:
        val = validate_vpu_hw_program(words)
    return words, val


# ===========================================================================
# 3. End-to-End Multi-Layer SmoothQuant W8A8 wire format v2 Program Builder
# ===========================================================================
W8A8_SIGNOFF_SPECS: tuple[dict[str, Any], ...] = (
    # All 7 required Wave 10A true end-to-end W8A8 SmoothQuant verification blocks (`#278`):
    # Real Transformer/DiT/ConvNeXt multi-layer blocks (Norm -> SmoothQuant W8A8 Proj1 -> Act/SwiGLU -> Requant VST.i8 -> W8A8 Proj2 -> Dequant + Residual)!
    {'id': 'blk01_qwen3_prefill',  'arch': 'swiglu_rms', 'm': 16, 'd': 256, 'ffn': 512, 'seed': 1001, 'label': 'Qwen3 RMSNorm+SwiGLU W8A8'},
    {'id': 'blk08_dit_xl2',        'arch': 'gelu_ln',    'm': 16, 'd': 256, 'ffn': 512, 'seed': 1008, 'label': 'DiT-XL/2 LayerNorm+GELU W8A8'},
    {'id': 'blk14_internvl_qwen2', 'arch': 'swiglu_rms', 'm': 16, 'd': 384, 'ffn': 768, 'seed': 1014, 'label': 'InternVL-Qwen2 RMSNorm+SwiGLU W8A8'},
    {'id': 'blk15_qwen3vl_text',   'arch': 'swiglu_rms', 'm': 16, 'd': 512, 'ffn': 1024, 'seed': 1015, 'label': 'Qwen3-VL-Text RMSNorm+SwiGLU W8A8'},
    {'id': 'b1a_gqa_swiglu',       'arch': 'swiglu_rms', 'm': 16, 'd': 128, 'ffn': 256, 'seed': 1021, 'label': 'B1a GQA+SwiGLU FFN W8A8'},
    {'id': 'b16_dit_adaln',        'arch': 'gelu_ln',    'm': 16, 'd': 128, 'ffn': 256, 'seed': 1026, 'label': 'B16 DiT AdaLN-MLP W8A8'},
    {'id': 'b22_convnextv2_mlp',   'arch': 'gelu_ln',    'm': 16, 'd': 128, 'ffn': 512, 'seed': 1032, 'label': 'B22 ConvNeXt-V2 Inverted-MLP W8A8'},
)


def _silu_fp32(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def _gelu_tanh_fp32(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64 ** 3)))).astype(np.float32)


def build_w8a8_smoothquant_package(
    spec: dict[str, Any],
    out_dir: Path,
    *,
    alpha: float = 0.5,
    emit_microloop: bool = True,
    any2_pipes: bool = True,
    use_vstream: bool = False,
    packed_i8_flags: bool | None = None,
) -> dict[str, Any]:
    """Compile a REAL multi-layer SmoothQuant W8A8 block directly into a self-contained wire format v2
    `hardware/v9p4` executable package (`image.bin` + `task.json` + `expected_fp32.npy`).

    Executes 100% on-chip with ZERO host intervention between layers:
      - `swiglu_rms` (`blk01`, `blk14`, `blk15`, `b1a`):
          `X_fp32 -> OP21(RMSNorm + SmoothQuant + VF2I + VST.i8)`
          `-> OP2_i8(Gate) & OP2_i8(Up)` (1B/elem packed weights & activations!)
          `-> OP21(VI2F + dequant_g + SiLU)`
          `-> OP21(VI2F + dequant_u_folded * silu_gate + VF2I + VST.i8)`
          `-> OP2_i8(Down)` (1B/elem!)
          `-> OP21(VI2F + dequant_d + X_fp32 residual -> VST.fp32) -> OP5(DDR)`
      - `gelu_ln` (`blk08`, `b16`, `b22`):
          `X_fp32 -> OP21(LayerNorm + SmoothQuant + VF2I + VST.i8)`
          `-> OP2_i8(FC1)` (1B/elem!)
          `-> OP21(VI2F + dequant_1 + bias_1 + GELU + inv_scale_2 + VF2I + VST.i8)`
          `-> OP2_i8(FC2)` (1B/elem!)
          `-> OP21(VI2F + dequant_2 + X_fp32 residual -> VST.fp32) -> OP5(DDR)`
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = int(spec['m'])
    d = int(spec['d'])
    ffn = int(spec['ffn'])
    arch = str(spec['arch'])
    seed = int(spec['seed'])
    assert d % 32 == 0 and ffn % 32 == 0 and m >= 4

    rng = np.random.default_rng(seed)
    # Realistic activation distribution WITH heavy-tail channel outliers (3x-8x across random channels!)
    # to genuinely stress SmoothQuant migration!
    ch_scale = np.ones((d,), dtype=np.float32)
    outlier_idx = rng.choice(d, size=max(4, d // 16), replace=False)
    ch_scale[outlier_idx] = rng.uniform(3.5, 8.0, size=outlier_idx.size).astype(np.float32)
    x_fp32 = (rng.standard_normal((m, d)) * 0.45 * ch_scale[None, :]).astype(np.float32)
    eps = np.float32(1e-5)

    # Generate realistic normalized FP32 weights & compute exact FP32 PyTorch-equivalent ground truth
    gamma = rng.uniform(0.75, 1.25, size=(d,)).astype(np.float32)
    beta = rng.uniform(-0.15, 0.15, size=(d,)).astype(np.float32)

    if arch == 'swiglu_rms':
        rms = np.sqrt(np.mean(x_fp32.astype(np.float64) ** 2, axis=-1, keepdims=True) + float(eps))
        h_norm = (x_fp32.astype(np.float64) / rms * gamma.astype(np.float64)).astype(np.float32)
        w_gate = (rng.standard_normal((ffn, d)) * (1.0 / math.sqrt(d))).astype(np.float32)
        w_up = (rng.standard_normal((ffn, d)) * (1.0 / math.sqrt(d))).astype(np.float32)
        w_down = (rng.standard_normal((d, ffn)) * (1.0 / math.sqrt(ffn))).astype(np.float32)

        gate_fp32 = (h_norm.astype(np.float64) @ w_gate.T.astype(np.float64)).astype(np.float32)
        up_fp32 = (h_norm.astype(np.float64) @ w_up.T.astype(np.float64)).astype(np.float32)
        mid_fp32 = (_silu_fp32(gate_fp32) * up_fp32).astype(np.float32)
        down_fp32 = (mid_fp32.astype(np.float64) @ w_down.T.astype(np.float64)).astype(np.float32)
        ref_fp32 = (x_fp32 + down_fp32).astype(np.float32)

        # Shared SmoothQuant calibration for Gate & Up on h_norm (stacked W_gu = [W_gate; W_up])
        w_gu = np.concatenate([w_gate, w_up], axis=0)
        sq1 = smoothquant_calibrate_linear(h_norm, w_gu, alpha=alpha)
        q_w_gate = sq1['q_w'][:ffn]
        q_w_up = sq1['q_w'][ffn:]
        deq_g = sq1['deq_scale'][:ffn]
        deq_u = sq1['deq_scale'][ffn:]
        # Fold SmoothQuant migration + inv_scale_x1 directly into RMSNorm gamma!
        eff_gamma = (gamma * sq1['inv_smooth_s'] * np.float32(sq1['inv_scale_x'])).astype(np.float32)

        # SmoothQuant calibration for Down on mid_fp32
        sq2 = smoothquant_calibrate_linear(mid_fp32, w_down, alpha=alpha)
        q_w_down = sq2['q_w']
        deq_d = sq2['deq_scale']
        # Fold Down's SmoothQuant inv_smooth_s * inv_scale_x2 directly into Up's deq_scale!
        deq_u_folded = (deq_u * sq2['inv_smooth_s'] * np.float32(sq2['inv_scale_x'])).astype(np.float32)
    elif arch == 'gelu_ln':
        mu = np.mean(x_fp32.astype(np.float64), axis=-1, keepdims=True)
        var = np.mean((x_fp32.astype(np.float64) - mu) ** 2, axis=-1, keepdims=True)
        h_norm = ((x_fp32.astype(np.float64) - mu) / np.sqrt(var + float(eps)) * gamma.astype(np.float64) + beta.astype(np.float64)).astype(np.float32)
        w1 = (rng.standard_normal((ffn, d)) * (1.0 / math.sqrt(d))).astype(np.float32)
        b1 = (rng.standard_normal((ffn,)) * 0.05).astype(np.float32)
        w2 = (rng.standard_normal((d, ffn)) * (1.0 / math.sqrt(ffn))).astype(np.float32)

        fc1_fp32 = (h_norm.astype(np.float64) @ w1.T.astype(np.float64) + b1.astype(np.float64)).astype(np.float32)
        mid_fp32 = _gelu_tanh_fp32(fc1_fp32)
        fc2_fp32 = (mid_fp32.astype(np.float64) @ w2.T.astype(np.float64)).astype(np.float32)
        ref_fp32 = (x_fp32 + fc2_fp32).astype(np.float32)

        sq1 = smoothquant_calibrate_linear(h_norm, w1, alpha=alpha)
        q_w1 = sq1['q_w']
        deq_1 = sq1['deq_scale']
        eff_gamma = (gamma * sq1['inv_smooth_s'] * np.float32(sq1['inv_scale_x'])).astype(np.float32)
        eff_beta = (beta * sq1['inv_smooth_s'] * np.float32(sq1['inv_scale_x'])).astype(np.float32)

        # Standard symmetric per-tensor quantization for GELU output (scalar inv_scale_2 in SRF[0]!)
        max_mid = float(np.max(np.abs(mid_fp32)))
        scale_mid = np.float32(max(max_mid, 1e-6) / 127.0)
        inv_scale_mid = np.float32(1.0 / float(scale_mid))
        max_w2 = np.maximum(np.max(np.abs(w2), axis=1), np.float32(1e-6))
        scale_w2 = (max_w2 / np.float32(127.0)).astype(np.float32)
        q_w2 = quantize_fp32_to_int8_rne(w2, (np.float32(1.0) / scale_w2)[:, None])
        deq_2 = (scale_mid * scale_w2).astype(np.float32)
    else:
        raise ValueError(f'Unknown arch={arch!r}')

    # Allocate DDR arena (`GraphStorage`) & assemble 100% native `v9p4` commands
    storage = GraphStorage()
    cache = VPUIMEMCache()
    cmds: list[TileCommand] = []
    loaded_imem: dict[tuple[Any, ...], str] = {}

    def _alloc(arr_or_bytes: np.ndarray | bytes) -> int:
        raw = arr_or_bytes if isinstance(arr_or_bytes, (bytes, bytearray)) else np.ascontiguousarray(arr_or_bytes).tobytes()
        pad = (-len(raw)) % 16
        return int(storage.place(raw + bytes(pad)))

    def _emit_op21(
        name: str,
        *,
        ckey: tuple[Any, ...],
        kkind: str,
        words: tuple[int, ...],
        val: dict[str, Any],
        rows: int,
        cols: int,
        reads: tuple[Span, ...],
        writes: tuple[Span, ...],
        in_stride: int,
        out_stride: int,
        s0: float = 0.0,
        s1: float = 0.0,
        bf16_out: bool = False,
        in1_bcast: bool = False,
        in2_bcast: bool = False,
    ) -> None:
        entry, hit = cache.lookup_or_allocate(
            cache_key=ckey, kernel_kind=kkind, unrelocated_words=words, validation=val, alloc_ddr_fn=_alloc,
        )
        after_l: list[str] = []
        if not hit:
            op20 = make_op20_command(
                entry.load_cmd_name,
                ddr_src_byte=entry.ddr_src_byte,
                imem_dst_word=entry.start_pc,
                num_words=entry.imem_words,
                kernel_hash32=entry.kernel_hash32,
                hp4_burst=True,
                invalidate_tag=entry.eviction_reset,
            )
            cmds.append(op20)
            loaded_imem[ckey] = op20.name
            after_l.append(op20.name)
        elif ckey in loaded_imem:
            after_l.append(loaded_imem[ckey])
        use_i8_fl = (not any2_pipes) if packed_i8_flags is None else bool(packed_i8_flags)
        is_i8_o = out_stride < cols * 2
        cmds.append(make_op21_command(
            name,
            x_group='X0',
            start_pc=entry.start_pc,
            imem_words=entry.imem_words,
            kernel_hash32=entry.kernel_hash32,
            rows=rows,
            cols=cols,
            reads=reads,
            writes=writes,
            in_row_stride_bytes=in_stride,
            out_row_stride_bytes=out_stride,
            scalar0_f32_bits=_f32_to_u32(s0),
            scalar1_f32_bits=_f32_to_u32(s1),
            bf16_in=False,
            bf16_out=(False if (is_i8_o and use_i8_fl) else bf16_out),
            i8_out=(is_i8_o and use_i8_fl),
            kernel_kind=kkind,
            in1_broadcast_row=in1_bcast,
            in2_broadcast_row=in2_bcast,
            use_inst_dtype=True,
            aux_meta=((1 << 26) if use_vstream else 0) | (1 << 27) | ((1 << 23) if (is_i8_o and not use_i8_fl) else 0),
            after=tuple(after_l),
        ))

    def _emit_op2_i8(
        name: str,
        *,
        m_r: int,
        n_c: int,
        k_d: int,
        a_off: int,
        b_bank: str,
        b_off: int,
        c_off: int,
        c_stride: int,
    ) -> None:
        base_flags = int(b_bank == 'W1') << 1  # A=X0 (0), C=X0 (0), bf16_out=0
        raw_op2 = TileCommand(
            name=name,
            engine=Engine.PE,
            payload=(2, base_flags, m_r | (n_c << 16), k_d, a_off, b_off, c_off, c_stride),
            reads=(Span('X0', a_off, a_off + m_r * k_d), Span(b_bank, b_off, b_off + n_c * k_d)),
            writes=(Span('X0', c_off, c_off + (m_r - 1) * c_stride + 4 * n_c),),
        )
        mm = _select_v9_morph_mode_for_op2(m_r, n_c, k_d, precision_mode='int8')
        kg = 64 if (k_d >= 64 and (k_d % 64 == 0)) else 32
        cmds.append(upgrade_op2_to_v9_morph_cmd(raw_op2, morph_mode=mm, is_int8=True, is_w4=False, k_group=kg))

    def _emit_tiled_i8_linear(
        prefix: str,
        *,
        q_w: np.ndarray,
        a_off: int,
        c_off: int,
    ) -> None:
        """Tile any `(N, K)` WP486 INT8 weight matrix across `W0/W1` (`<= 512 KiB/panel`) with ping-pong."""
        n_tot, k_tot = int(q_w.shape[0]), int(q_w.shape[1])
        c_stride = 4 * n_tot
        # Max N columns per panel fitting in `512 KiB` W0/W1 (`1 B/elem`, multiple of 32!)
        max_n_panel = max(32, (CAPACITY['W0'] // k_tot) // 32 * 32)
        panel_idx = 0
        for n0 in range(0, n_tot, max_n_panel):
            pn = min(max_n_panel, n_tot - n0)
            w_bytes = pack_wp486_int8_weights(q_w[n0: n0 + pn, :])
            w_ddr = _alloc(w_bytes)
            w_bank = 'W0' if (panel_idx % 2 == 0) else 'W1'
            cmds.append(dma_transfer(
                f'{prefix}_wld_{panel_idx}', group=w_bank, sram=0, ddr=w_ddr, size=len(w_bytes),
            ))
            _emit_op2_i8(
                f'{prefix}_pe_{panel_idx}',
                m_r=m, n_c=pn, k_d=k_tot,
                a_off=a_off, b_bank=w_bank, b_off=0,
                c_off=c_off + n0 * 4, c_stride=c_stride,
            )
            panel_idx += 1

    # X0 SRAM layout (640 KiB, 64B aligned):
    #   x_in_off  : FP32 input `[M, D]` (also kept intact for residual add!)
    #   p_off     : FP32 1D param vectors (`eff_gamma`, `eff_beta`, `deq_*`, `bias`)
    #   q1_off    : INT8 `[M, D]` (`1 B/elem`, written by Norm+Quant `OP_VST.i8`!)
    #   base_off    : INT32 `[M, FFN]` (Gate / FC1 output)
    #   c1b_off   : INT32 `[M, FFN]` (Up output for SwiGLU) or FP32 `[M, FFN]`
    #   tmp_off   : FP32 `[M, FFN]` (SiLU(Gate) for SwiGLU)
    #   q2_off    : INT8 `[M, FFN]` (`1 B/elem`, written by Act/SwiGLU+Requant `OP_VST.i8`!)
    #   c2_off    : INT32 `[M, D]` (Down / FC2 output)
    #   out_off   : FP32 `[M, D]` (Final dequantized + residual output!)
    x_in_bytes = m * d * 4
    x_in_ddr = _alloc(x_fp32)
    out_ddr = _alloc(bytes(x_in_bytes))

    cur_x = 0
    x_in_off = cur_x
    cur_x = align(cur_x + x_in_bytes, 64)
    cmds.append(dma_transfer('ld_x_in', group='X0', sram=x_in_off, ddr=x_in_ddr, size=x_in_bytes))

    def _load_vec(name: str, vec: np.ndarray) -> tuple[int, int]:
        nonlocal cur_x
        b = np.ascontiguousarray(vec, dtype=np.float32).tobytes()
        ddr_a = _alloc(b)
        off = cur_x
        cur_x = align(cur_x + len(b), 64)
        cmds.append(dma_transfer(name, group='X0', sram=off, ddr=ddr_a, size=len(b)))
        return off, len(b)

    if arch == 'swiglu_rms':
        eg_off, eg_sz = _load_vec('ld_eff_gamma', eff_gamma)
        dg_off, dg_sz = _load_vec('ld_deq_g', deq_g)
        du_off, du_sz = _load_vec('ld_deq_u', deq_u_folded)
        dd_off, dd_sz = _load_vec('ld_deq_d', deq_d)

        q1_off = cur_x
        cur_x = align(cur_x + m * d, 64)
        base_off = cur_x
        cur_x = align(cur_x + m * ffn * 4, 64)
        c1b_off = cur_x
        cur_x = align(cur_x + m * ffn * 4, 64)
        tmp_off = cur_x
        cur_x = align(cur_x + m * ffn * 4, 64)
        # Reuse `base_off` for `q2_off` after Gate is consumed, or allocate clean non-aliasing slots!
        # Check fit in 640 KiB X0:
        if cur_x + m * ffn + m * d * 4 + x_in_bytes + 512 <= CAPACITY['X0']:
            q2_off = cur_x
            cur_x = align(cur_x + m * ffn, 64)
            c2_off = cur_x
            cur_x = align(cur_x + m * d * 4, 64)
            out_off = cur_x
            cur_x = align(cur_x + x_in_bytes, 64)
        else:
            # Reuse `base_off` safely after Gate->SiLU completes!
            q2_off = base_off
            c2_off = tmp_off
            out_off = c1b_off
        assert cur_x <= CAPACITY['X0'], f'X0 overflow: {cur_x} > {CAPACITY["X0"]}'

        # 1. RMSNorm + SmoothQuant + VF2I.i8 + VST.i8 -> `q1_off` (`1 B/elem`)
        w_n, v_n = build_v9p4_w8a8_norm_quant_imem(
            norm_kind='rmsnorm', unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_rms_quant_i8',
            ckey=('w8a8_rms_q', any2_pipes, use_vstream), kkind='RMSNORM', words=w_n, val=v_n,
            rows=m, cols=d,
            reads=(Span('X0', x_in_off, x_in_off + x_in_bytes), Span('X0', eg_off, eg_off + eg_sz)),
            writes=(Span('X0', q1_off, q1_off + m * d),),
            in_stride=4 * d, out_stride=d,
            s0=float(eps), s1=1.0 / float(d), bf16_out=True, in1_bcast=True,
        )
        # 2. WP486 INT8 Gate (`q1 @ q_w_gate^T -> base_off`) & Up (`q1 @ q_w_up^T -> c1b_off`)
        _emit_tiled_i8_linear('gate', q_w=q_w_gate, a_off=q1_off, c_off=base_off)
        _emit_tiled_i8_linear('up', q_w=q_w_up, a_off=q1_off, c_off=c1b_off)
        # 3. Dequant Gate + SiLU -> `tmp_off` (FP32)
        w_gs, v_gs = build_v9p4_w8a8_dequant_act_requant_imem(
            act_kind='SILU', with_bias=False, requant_i8=False,
            unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_deq_gate_silu',
            ckey=('w8a8_deq_silu', any2_pipes, use_vstream), kkind='ACT', words=w_gs, val=v_gs,
            rows=m, cols=ffn,
            reads=(Span('X0', base_off, base_off + m * ffn * 4), Span('X0', dg_off, dg_off + dg_sz)),
            writes=(Span('X0', tmp_off, tmp_off + m * ffn * 4),),
            in_stride=4 * ffn, out_stride=4 * ffn, bf16_out=False, in1_bcast=True,
        )
        # 4. Dequant Up * SiLU(Gate) * SmoothQuant_down -> VF2I.i8 + VST.i8 -> `q2_off` (`1 B/elem`!)
        w_um, v_um = build_v9p4_w8a8_dequant_mul_requant_imem(
            unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_deq_up_mul_quant_i8',
            ckey=('w8a8_deq_mul_q', any2_pipes, use_vstream), kkind='ELTWISE', words=w_um, val=v_um,
            rows=m, cols=ffn,
            reads=(
                Span('X0', c1b_off, c1b_off + m * ffn * 4),
                Span('X0', du_off, du_off + du_sz),
                Span('X0', tmp_off, tmp_off + m * ffn * 4),
            ),
            writes=(Span('X0', q2_off, q2_off + m * ffn),),
            in_stride=4 * ffn, out_stride=ffn, bf16_out=True, in1_bcast=True, in2_bcast=False,
        )
        # 5. WP486 INT8 Down (`q2 @ q_w_down^T -> c2_off`)
        _emit_tiled_i8_linear('down', q_w=q_w_down, a_off=q2_off, c_off=c2_off)
        # 6. Final Dequant + Residual Add (`VI2F(c2) * deq_d + x_in -> out_off FP32`)
        w_dr, v_dr = build_v9p4_w8a8_dequant_act_requant_imem(
            act_kind='NONE', with_bias=False, requant_i8=False, with_residual_out=True,
            unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_deq_down_res',
            ckey=('w8a8_deq_res', any2_pipes, use_vstream), kkind='FUSED_AFFINE', words=w_dr, val=v_dr,
            rows=m, cols=d,
            reads=(
                Span('X0', c2_off, c2_off + m * d * 4),
                Span('X0', dd_off, dd_off + dd_sz),
                Span('X0', x_in_off, x_in_off + x_in_bytes),
            ),
            writes=(Span('X0', out_off, out_off + x_in_bytes),),
            in_stride=4 * d, out_stride=4 * d, bf16_out=False, in1_bcast=True, in2_bcast=False,
        )
    else:  # gelu_ln
        eg_off, eg_sz = _load_vec('ld_eff_gamma', eff_gamma)
        eb_off, eb_sz = _load_vec('ld_eff_beta', eff_beta)
        d1_off, d1_sz = _load_vec('ld_deq_1', deq_1)
        b1_off, b1_sz = _load_vec('ld_b1', b1)
        d2_off, d2_sz = _load_vec('ld_deq_2', deq_2)

        q1_off = cur_x
        cur_x = align(cur_x + m * d, 64)
        base_off = cur_x
        cur_x = align(cur_x + m * ffn * 4, 64)
        q2_off = cur_x
        cur_x = align(cur_x + m * ffn, 64)
        c2_off = cur_x
        cur_x = align(cur_x + m * d * 4, 64)
        out_off = cur_x
        cur_x = align(cur_x + x_in_bytes, 64)
        assert cur_x <= CAPACITY['X0'], f'X0 overflow: {cur_x} > {CAPACITY["X0"]}'

        # 1. LayerNorm + SmoothQuant + VF2I.i8 + VST.i8 -> `q1_off` (`1 B/elem`)
        w_n, v_n = build_v9p4_w8a8_norm_quant_imem(
            norm_kind='layernorm', unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_ln_quant_i8',
            ckey=('w8a8_ln_q', any2_pipes, use_vstream), kkind='LAYERNORM', words=w_n, val=v_n,
            rows=m, cols=d,
            reads=(
                Span('X0', x_in_off, x_in_off + x_in_bytes),
                Span('X0', eg_off, eg_off + eg_sz),
                Span('X0', eb_off, eb_off + eb_sz),
            ),
            writes=(Span('X0', q1_off, q1_off + m * d),),
            in_stride=4 * d, out_stride=d,
            s0=float(eps), s1=1.0 / float(d), bf16_out=True, in1_bcast=True, in2_bcast=True,
        )
        # 2. WP486 INT8 FC1 (`q1 @ q_w1^T -> base_off`)
        _emit_tiled_i8_linear('fc1', q_w=q_w1, a_off=q1_off, c_off=base_off)
        # 3. Dequant FC1 + Bias + GELU + Requant (`VF2I.i8 + VST.i8`) -> `q2_off` (`1 B/elem`!)
        w_g, v_g = build_v9p4_w8a8_dequant_act_requant_imem(
            act_kind='GELU', with_bias=True, requant_i8=True,
            unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_deq_fc1_gelu_quant_i8',
            ckey=('w8a8_deq_gelu_q', any2_pipes, use_vstream), kkind='ACT', words=w_g, val=v_g,
            rows=m, cols=ffn,
            reads=(
                Span('X0', base_off, base_off + m * ffn * 4),
                Span('X0', d1_off, d1_off + d1_sz),
                Span('X0', b1_off, b1_off + b1_sz),
            ),
            writes=(Span('X0', q2_off, q2_off + m * ffn),),
            in_stride=4 * ffn, out_stride=ffn,
            s0=float(inv_scale_mid), bf16_out=True, in1_bcast=True, in2_bcast=True,
        )
        # 4. WP486 INT8 FC2 (`q2 @ q_w2^T -> c2_off`)
        _emit_tiled_i8_linear('fc2', q_w=q_w2, a_off=q2_off, c_off=c2_off)
        # 5. Final Dequant + Residual Add (`VI2F(c2) * deq_2 + x_in -> out_off FP32`)
        w_dr, v_dr = build_v9p4_w8a8_dequant_act_requant_imem(
            act_kind='NONE', with_bias=False, requant_i8=False, with_residual_out=True,
            unroll_sh=2, any2_pipes=any2_pipes, use_vstream=use_vstream,
        )
        _emit_op21(
            'op21_deq_fc2_res',
            ckey=('w8a8_deq_res', any2_pipes, use_vstream), kkind='FUSED_AFFINE', words=w_dr, val=v_dr,
            rows=m, cols=d,
            reads=(
                Span('X0', c2_off, c2_off + m * d * 4),
                Span('X0', d2_off, d2_off + d2_sz),
                Span('X0', x_in_off, x_in_off + x_in_bytes),
            ),
            writes=(Span('X0', out_off, out_off + x_in_bytes),),
            in_stride=4 * d, out_stride=4 * d, bf16_out=False, in1_bcast=True, in2_bcast=False,
        )

    # Store final FP32 output to DDR
    cmds.append(dma_transfer('st_out', group='X0', sram=out_off, ddr=out_ddr, size=x_in_bytes, store=True))

    # Schedule through full formal S5 verifier (`prove_schedule_equivalence` + `verify_symbolic_program_equivalence`!)
    imem_spans = tuple((e.ddr_src_byte, e.ddr_src_byte + e.ddr_bytes) for e in cache.all_loaded)
    live_spans = ((out_ddr, out_ddr + x_in_bytes),) + imem_spans
    sched_pages, sched_stats = coalesce_and_schedule_pages(
        (tuple(cmds),), hw_profile=('stream' if use_vstream else 'matrix'), live_out_ddr_spans=live_spans,
    )
    for pg in sched_pages:
        lower_engine_graph(pg)
        for cmd in pg:
            validate_v9_command(cmd, strict_strip_legacy=True)

    storage.encode(sched_pages)
    img_bytes = bytes(storage.image)
    ml_info = None
    if emit_microloop:
        img_bytes, ml_info = emit_v6_microloop_image(
            img_bytes, table_addr=storage.table, pages=len(sched_pages),
        )

    (out_dir / 'image.bin').write_bytes(img_bytes)
    np.save(out_dir / 'ref_fp32.npy', ref_fp32)
    (out_dir / 'expected.bin').write_bytes(np.ascontiguousarray(ref_fp32, dtype='<f4').tobytes())
    program_bytes = (
        int(ml_info['compressed_program_bytes']) if ml_info is not None
        else sum(len(pg) * 64 for pg in sched_pages)
    )
    task = {
        'name': spec['id'],
        'task_tag': 1,
        'table': int(storage.table),
        'pages': len(sched_pages),
        'records': sum(len(pg) for pg in sched_pages),
        'microloop_enabled': bool(ml_info is not None),
        'program_bytes': program_bytes,
        'image_sha256': hashlib.sha256(img_bytes).hexdigest(),
        'output': int(out_ddr),
        'output_address': int(out_ddr),
        'output_bytes': int(x_in_bytes),
        'output_shape': [m, d],
        'physical_output_shape': [m, d],
        'logical_output_shape': [m, d],
        'output_dtype': 'fp32',
        'w8a8_smoothquant': True,
        'use_vstream': bool(use_vstream),
        'alpha': alpha,
        'arch': arch,
        'imem_words': sum(e.imem_words for e in cache.all_loaded),
        'symbolic_proved': bool(sched_stats['symbolic_proved']),
    }
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2), encoding='utf-8')
    diag = {
        'hw_profile': 'stream' if use_vstream else 'matrix',
        'w8a8_smoothquant': True,
        'use_vstream': bool(use_vstream),
        'scheduler': sched_stats,
        'matrix': {
            'precision_mode': 'w8a8_smoothquant',
            'imem_cache': cache.summary(),
            'scheduler': sched_stats,
        },
    }
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2), encoding='utf-8')
    return {'task': task, 'ref_fp32': ref_fp32, 'sched_stats': sched_stats}


def build_cvt8_edge_test_package(
    mode: str,
    input_arr: np.ndarray,
    out_dir: Path,
    *,
    any2_pipes: bool = True,
    packed_i8_flags: bool | None = None,
) -> dict[str, Any]:
    """Build a minimal wire format v2 full-core `v9p4` `OP20+OP21` package testing `OP_VI2F/VF2I/VLD.i8/VST.i8` edge cases."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(input_arr)
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    assert cols % 8 == 0
    in_bytes = int(arr.nbytes)
    out_bytes = rows * cols * 4
    in_stride = cols if mode == 'vld_i8_vi2f' else cols * 4

    storage = GraphStorage()
    cache = VPUIMEMCache()

    def _alloc(raw: bytes) -> int:
        pad = (-len(raw)) % 16
        return int(storage.place(raw + bytes(pad)))

    in_ddr = _alloc(arr.tobytes())
    out_ddr = _alloc(bytes(out_bytes))
    words, val = build_v9p4_cvt8_torture_imem(mode, any2_pipes=any2_pipes)
    entry, _ = cache.lookup_or_allocate(
        cache_key=('cvt8_torture', mode), kernel_kind='CUSTOM',
        unrelocated_words=words, validation=val, alloc_ddr_fn=_alloc,
    )
    in_off = 0
    out_off = align(in_bytes, 64)
    op20 = make_op20_command(
        entry.load_cmd_name, ddr_src_byte=entry.ddr_src_byte,
        imem_dst_word=entry.start_pc, num_words=entry.imem_words,
        kernel_hash32=entry.kernel_hash32, hp4_burst=True, invalidate_tag=True,
    )
    use_i8_fl = (not any2_pipes) if packed_i8_flags is None else bool(packed_i8_flags)
    is_i8_in = (mode == 'vld_i8_vi2f')
    cmds = [
        op20,
        dma_transfer('ld_in', group='X0', sram=in_off, ddr=in_ddr, size=in_bytes),
        make_op21_command(
            'op21_cvt8', x_group='X0', start_pc=entry.start_pc, imem_words=entry.imem_words,
            kernel_hash32=entry.kernel_hash32, rows=rows, cols=cols,
            reads=(Span('X0', in_off, in_off + in_bytes),),
            writes=(Span('X0', out_off, out_off + out_bytes),),
            in_row_stride_bytes=in_stride, out_row_stride_bytes=cols * 4,
            bf16_in=(is_i8_in and not use_i8_fl), bf16_out=False,
            i8_in=(is_i8_in and use_i8_fl), kernel_kind='CUSTOM',
            use_inst_dtype=True, aux_meta=(1 << 27) | ((1 << 22) if (is_i8_in and not use_i8_fl) else 0), after=(op20.name,),
        ),
        dma_transfer('st_out', group='X0', sram=out_off, ddr=out_ddr, size=out_bytes, store=True),
    ]
    for c in cmds:
        validate_v9_command(c, strict_strip_legacy=True)
    lower_engine_graph(cmds)
    storage.encode((tuple(cmds),))
    img_bytes = bytes(storage.image)
    (out_dir / 'image.bin').write_bytes(img_bytes)
    (out_dir / 'expected.bin').write_bytes(bytes(out_bytes))
    task = {
        'name': f'cvt8_{mode}',
        'task_tag': 1,
        'table': int(storage.table),
        'pages': 1,
        'records': len(cmds),
        'microloop_enabled': False,
        'program_bytes': len(cmds) * 64,
        'image_sha256': hashlib.sha256(img_bytes).hexdigest(),
        'output': int(out_ddr),
        'output_address': int(out_ddr),
        'output_bytes': int(out_bytes),
        'output_shape': [rows, cols],
        'physical_output_shape': [rows, cols],
        'logical_output_shape': [rows, cols],
    }
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2), encoding='utf-8')
    return task


def cvt8_bit_exact_cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Canonical 7 bit-exact edge-case torture vectors for `device_vpu_cvt8.sv` + `VLD.i8` / `VST.i8`.

    Every vector is shape `(2, 16)` (32 elements = 2 rows x 2 8-lane chunks, so even 1B/elem INT8
    has exact 16B-aligned row stride `16B = 1 SRAM word` AND exercises both `agu_half8 = 0 & 1`
    plus multi-row stepping!). Tests exact IEEE-754 RNE half-to-even ties (`±0.5, ±1.5, ±2.5, ±3.5`),
    `INT32_MIN=-2^31`, `INT32_MAX=2^31-1`, `UINT32_MAX`, `NaN -> 0`, `±Inf -> clamp`, subnormals,
    and packed 8xINT8 byte ordering.
    Returns `(mode, input_arr, expected_raw_u32_words)`.
    """
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []

    # 1. VI2F_S32: exact INT32 -> FP32 RNE including INT32_MIN=-2^31, INT32_MAX, odd/even rounding ties
    s32_in = np.array([
        [0, 1, -1, 127, -128, 16777216, 16777217, 16777218,
         16777219, -16777217, -16777219, 2147483647, -2147483648, -2147483647, 1000000003, -1000000003],
        [42, -42, 33554433, 33554434, 33554435, 33554436, -33554435, -33554434,
         67108868, 67108869, 2147483584, 2147483583, -2147483584, -2147483585, 0x3FFFFFFF, -0x3FFFFFFF],
    ], dtype=np.int32)
    s32_exp = s32_in.astype(np.float32).view(np.uint32)
    cases.append(('vi2f_s32', s32_in, s32_exp))

    # 2. VI2F_U32: exact UINT32 -> FP32 RNE including 0, 2^24+1, 2^31, UINT32_MAX
    u32_in = np.array([
        [0, 1, 255, 65535, 16777216, 16777217, 16777218, 16777219,
         0x80000000, 0x80000001, 0xFFFFFF00, 0xFFFFFF80, 0xFFFFFF81, 0xFFFFFFFE, 0xFFFFFFFF, 0x12345679],
        [2, 3, 128, 16777220, 33554434, 33554435, 33554436, 33554437,
         0x80000040, 0x800000C0, 0x800000C1, 0xC0000040, 0xC00000C0, 0xF0000080, 0xFFFFFF7F, 0x7FFFFFFF],
    ], dtype=np.uint32)
    u32_exp = u32_in.astype(np.float32).view(np.uint32)
    cases.append(('vi2f_u32', u32_in, u32_exp))

    # 3. VF2I_S8_32B: FP32 -> sign-extended INT8 in 32-bit lane (exact RNE + NaN->0 + clamp [-128, 127])
    f_edge = np.array([
        [0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5,
         127.4, 127.5, -128.4, -128.6, float('inf'), float('-inf'), float('nan'), 1e-30],
        [3.5, 4.5, -3.5, -4.5, 126.5, 127.0, -127.5, -128.0,
         0.49999997, 0.50000006, -0.49999997, -0.50000006, 9999.0, -9999.0, -1e-30, 63.5],
    ], dtype=np.float32)
    f_edge_clean = np.where(np.isnan(f_edge), np.float32(0.0), f_edge)
    s8_exp = np.clip(np.rint(f_edge_clean), -128.0, 127.0).astype(np.int32).view(np.uint32)
    cases.append(('vf2i_s8_32b', f_edge, s8_exp))

    # 4. VF2I_S32: FP32 -> INT32 (exact RNE + NaN->0 + saturate [-2^31, 2^31-1])
    f_s32 = np.array([
        [0.0, 0.5, 1.5, -0.5, -1.5, 123456.5, -123456.5, 16777215.0,
         2147483520.0, 2147483648.0, -2147483648.0, -4294967296.0, float('inf'), float('-inf'), float('nan'), -1e-20],
        [2.5, 3.5, -2.5, -3.5, 8388607.5, 8388608.0, -8388607.5, -8388608.0,
         1073741824.0, -1073741824.0, 2147483392.0, -2147483520.0, 1e38, -1e38, 1e-38, -0.0],
    ], dtype=np.float32)
    s32_out = []
    for v in f_s32.reshape(-1):
        if math.isnan(float(v)):
            s32_out.append(0)
        elif float(v) >= 2147483648.0:
            s32_out.append(2147483647)
        elif float(v) <= -2147483648.0:
            s32_out.append(-2147483648)
        else:
            s32_out.append(int(np.rint(np.float64(v))))
    cases.append(('vf2i_s32', f_s32, np.array(s32_out, dtype=np.int32).reshape(2, 16).view(np.uint32)))

    # 5. VF2I_U8_32B: FP32 -> zero-extended UINT8 in 32-bit lane (exact RNE + NaN->0 + clamp [0, 255])
    f_u8 = np.array([
        [-100.0, -0.6, -0.5, 0.0, 0.5, 1.5, 2.5, 127.5,
         254.5, 255.0, 255.4, 255.5, 999.0, float('inf'), float('-inf'), float('nan')],
        [-0.0, -1e-20, 0.49999997, 0.50000006, 3.5, 4.5, 128.5, 129.5,
         253.5, 254.4, 254.6, 256.0, 1e20, -1e20, 100.5, 101.5],
    ], dtype=np.float32)
    f_u8_clean = np.where(np.isnan(f_u8), np.float32(0.0), f_u8)
    u8_exp = np.clip(np.rint(f_u8_clean), 0.0, 255.0).astype(np.uint32)
    cases.append(('vf2i_u8_32b', f_u8, u8_exp))

    # 6. i8_roundtrip_pack_unpack: FP32 -> VF2I(i8_packed) -> VI2F(i8_packed) -> FP32
    #    Pass through actual int8 so -0.0 / -0.5 -> int8(0) -> +0.0 (0x00000000), exact IEEE integer conversion!
    rt_exp = np.clip(np.rint(f_edge_clean), -128.0, 127.0).astype(np.int8).astype(np.float32).view(np.uint32)
    cases.append(('i8_roundtrip_pack_unpack', f_edge, rt_exp))

    # 7. vld_i8_vi2f: Packed 1B/elem INT8 in SRAM -> VLD.i8 (half8=0 & 1, 2 rows!) -> VI2F(subop=2) -> FP32
    i8_in = np.array([
        [-128, -127, -64, -1, 0, 1, 64, 127, -100, -55, -13, -2, 3, 17, 88, 126],
        [125, 111, 99, 77, 55, 33, 11, 2, -3, -11, -33, -55, -77, -99, -111, -125],
    ], dtype=np.int8)
    i8_exp = i8_in.astype(np.float32).view(np.uint32)
    cases.append(('vld_i8_vi2f', i8_in, i8_exp))

    return cases


def build_raw_int8_pe_0ulp_package(
    out_dir: Path,
    *,
    m: int = 128,
    k: int = 1024,
    n: int = 3072,
    seed: int = 1201,
    emit_microloop: bool = True,
) -> dict[str, Any]:
    """Wave 12A C3: Build a standalone bit-exact (`0-ULP`) raw INT8 x INT8 -> INT32 WP486 Morph-PE
    atomic verification package (`output_dtype='int32'`, ZERO BF16 prefix reuse, `1 B/elem` W0/W1
    ping-pong + `X0/X1` double buffering).

    Directly verifies that `Morph-PE-256` WP486 INT8 produces exact `0-ULP` integer matrix products
    `C_i32 = A_i8 @ W_i8^T` on real-scale LLM dimensions (`128 x 1024 x 3072 = 402.6M INT8 MACs`).
    """
    if (m % 8) != 0 or (k % 32) != 0 or (n % 32) != 0:
        raise ValueError(f'WP486 INT8 requires M%8==0, K%32==0, N%32==0; got ({m}, {k}, {n})')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    a_i8 = rng.integers(-127, 128, size=(m, k), dtype=np.int8)
    w_i8 = rng.integers(-127, 128, size=(n, k), dtype=np.int8)
    c_i32 = np.ascontiguousarray(a_i8.astype(np.int32) @ w_i8.astype(np.int32).T, dtype='<i4')

    storage = GraphStorage(table=0x4000, payload_base=0x30000)

    def _alloc(raw: bytes) -> int:
        pad = (-len(raw)) % 16
        return int(storage.place(raw + bytes(pad)))

    a_ddr = _alloc(a_i8.tobytes())
    out_bytes = m * n * 4
    out_ddr = _alloc(bytes(out_bytes))

    # Choose N_tile <= 256 fitting cleanly in 512 KiB W0/W1 (`N_tile * K <= 256 KiB`)
    n_tile = min(n, max(32, (262144 // max(1, k)) // 32 * 32))
    # Choose M_tile <= 64 fitting `A` in X0 (`M_tile * K <= 256 KiB`) and 2 `C` ping-pong tiles in X1 (`2 * M_tile * N_tile * 4 <= 512 KiB`)
    m_tile = min(m, 64)
    while m_tile > 8 and (m_tile * k > 262144 or 2 * m_tile * n_tile * 4 > CAPACITY['X1']):
        m_tile = (m_tile // 2) // 8 * 8 or 8

    # Pack each N_tile slice of W_i8 independently in exact WP486 1B/elem layout
    n_tiles: list[tuple[int, int, int]] = []
    for n0 in range(0, n, n_tile):
        nc = min(n_tile, n - n0)
        w_packed = pack_wp486_int8_weights(w_i8[n0:n0 + nc, :])
        n_tiles.append((n0, nc, _alloc(w_packed)))

    pages: list[tuple[TileCommand, ...]] = []
    for mi, m0 in enumerate(range(0, m, m_tile)):
        mc = min(m_tile, m - m0)
        a_sz = mc * k
        a_sram = 0
        cmds: list[TileCommand] = [
            dma_transfer(
                f'ld_a_m{mi}', group='X0', sram=a_sram,
                ddr=a_ddr + m0 * k, size=a_sz,
            ),
        ]
        c_slot_bytes = align(mc * n_tile * 4, 64)
        for ni, (n0, nc, w_ddr) in enumerate(n_tiles):
            wb = 'W0' if (ni & 1) == 0 else 'W1'
            c_off = 0 if (ni & 1) == 0 else c_slot_bytes
            w_sz = nc * k
            c_sz = mc * nc * 4
            cmds.append(
                dma_transfer(f'ld_w_m{mi}_n{ni}', group=wb, sram=0, ddr=w_ddr, size=w_sz)
            )
            raw_op2 = paired_projection(
                f'pe_i8_m{mi}_n{ni}',
                m=mc, n=nc, k=k,
                a_group='X0', b_group=wb, c_group='X1',
                a=a_sram, b=0, c=c_off, c_stride=nc * 4,
                bf16=False,
            )
            raw_op2 = TileCommand(
                raw_op2.name,
                raw_op2.engine,
                raw_op2.payload,
                (Span('X0', a_sram, a_sram + a_sz), Span(wb, 0, w_sz)),
                raw_op2.writes,
                raw_op2.after,
            )
            mm = _select_v9_morph_mode_for_op2(mc, nc, k, precision_mode='int8')
            kg = 64 if (k >= 64 and (k % 64 == 0)) else 32
            op2 = upgrade_op2_to_v9_morph_cmd(
                raw_op2, morph_mode=mm, is_int8=True, is_w4=False, k_group=kg,
            )
            validate_v9_command(op2, strict_strip_legacy=True)
            cmds.append(op2)
            # Store C_i32 tile to DDR using 2D strided OP5 (`row_bytes = nc*4, ddr_stride = n*4`)
            if nc == n:
                cmds.append(
                    dma_transfer(
                        f'st_c_m{mi}_n{ni}', group='X1', sram=c_off,
                        ddr=out_ddr + m0 * n * 4, size=c_sz, store=True,
                    )
                )
            else:
                row_b = nc * 4
                ddr_st = out_ddr + m0 * n * 4 + n0 * 4
                ddr_stride = n * 4
                ddr_en = ddr_st + (mc - 1) * ddr_stride + row_b
                cmds.append(
                    TileCommand(
                        f'st_c_m{mi}_n{ni}',
                        Engine.DMA,
                        (5, 3, ddr_st, c_off, row_b, mc, ddr_stride, row_b),
                        (Span('X1', c_off, c_off + c_sz),),
                        (Span('DDR', ddr_st, ddr_en),),
                    )
                )
        pages.append(tuple(cmds))

    opt_pages, sched_meta = coalesce_and_schedule_pages(
        tuple(pages), hw_profile='matrix',
        live_out_ddr_spans=((out_ddr, out_ddr + out_bytes),),
    )
    for pg in opt_pages:
        lower_engine_graph(pg)
    storage.encode(opt_pages)
    img_bytes = bytes(storage.image)
    if len(img_bytes) % 16:
        img_bytes += bytes(16 - len(img_bytes) % 16)
    ml_meta: dict[str, Any] = {'enabled': False}
    if emit_microloop:
        img_bytes, ml_meta = emit_v6_microloop_image(
            img_bytes, table_addr=int(storage.table), pages=len(opt_pages),
        )
    (out_dir / 'image.bin').write_bytes(img_bytes)
    exp_bytes = c_i32.tobytes()
    (out_dir / 'expected.bin').write_bytes(exp_bytes)
    task = {
        'name': f'raw_int8_pe_0ulp_{m}x{k}x{n}',
        'task_tag': 1,
        'table': int(storage.table),
        'pages': len(opt_pages),
        'records': sum(len(pg) for pg in opt_pages),
        'microloop_enabled': bool(emit_microloop),
        'program_bytes': int(ml_meta.get('compressed_program_bytes', sum(len(pg) for pg in opt_pages) * 64)),
        'uncompressed_program_bytes': sum(len(pg) for pg in opt_pages) * 64,
        'image_sha256': hashlib.sha256(img_bytes).hexdigest(),
        'output': int(out_ddr),
        'output_address': int(out_ddr),
        'output_bytes': int(out_bytes),
        'output_dtype': 'int32',
        'output_shape': [m, n],
        'physical_output_shape': [m, n],
        'logical_output_shape': [m, n],
        'int8_contract': 'raw_wp486_int8_to_int32_0ulp',
        'symbolic_proved': bool(sched_meta.get('symbolic_proved', False)),
    }
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2) + '\n', encoding='utf-8')
    diag = {
        'scheduler': sched_meta,
        'matrix': {
            'scheduler': sched_meta,
            'vstream_op21_count': 0,
            'vstream_fallback_op21_count': 0,
            'device_cross_page_planner': {},
            'int8_weight_dma_packing': {'int8_w_dma_reduction_pct': 50.0},
            'imem_cache': {'peak_imem_words_used': 0, 'imem_evictions': 0, 'op20_loads_emitted': 0},
        },
    }
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2) + '\n', encoding='utf-8')
    return task


def build_vpu_smoothquant_absmax_vf2i_package(
    out_dir: Path,
    *,
    rows: int = 128,
    cols: int = 1024,
    seed: int = 1211,
    emit_microloop: bool = True,
) -> dict[str, Any]:
    """Wave 12A V21: Standalone `VSTREAM II=1` Dynamic Per-Token SmoothQuant Quantization
    (`x -> max(x^2) -> rsqrt -> *127.0 -> VF2I -> VST.i8`, `output_dtype='int8'`, ZERO SRAM re-read!)."""
    if (cols % 16) != 0 or cols > 4096:
        raise ValueError(f'V21 requires cols%16==0 and cols<=4096; got {cols}')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)).astype(np.float32) * 2.5)
    # Match exact hardware path: scale = 127.0 / sqrt(max_j(x_j^2) + 1e-12), RNE int8 saturate
    max_sq = np.max(x * x, axis=-1, keepdims=True)
    inv_scale = np.float32(127.0) / np.sqrt(max_sq + np.float32(1e-12))
    q_i8 = np.clip(np.rint(x * inv_scale), -127.0, 127.0).astype(np.int8)

    # 2-pass VSTREAM II=1 using RowBuf (NO srf[0..1] override hazard: constants in srf[2..3]!)
    a = VPUHardwareAssembler()
    a.smovi(2, 1e-12)
    a.smovi(3, 127.0)
    a.loop_begin(0, 1)
    a.vred_clr(False, True)
    a.vchain_cfg(
        stage_a=VCHAIN_A_SQR, stage_b=VCHAIN_B_BYPASS, stage_c=VCHAIN_C_BYPASS,
        s0_src=VCHAIN_S0_VLD0, tap_rb=VCHAIN_RB_S0, tap_red=VCHAIN_RED_MAX,
    )
    a.vchain_run(agu_dst=3, src0=0)
    a.vred_get_max(4)
    a.sadd(4, 4, 2)
    a.ssfu(5, 4, VPU_HW_SFU_RSQRT)
    a.smul(6, 5, 3)
    a.vchain_cfg(
        stage_a=VCHAIN_A_MUL_SAUX, stage_b=VCHAIN_B_VF2I, stage_c=VCHAIN_C_BYPASS,
        s0_src=VCHAIN_S0_RB, sink_vst=VCHAIN_VST_I8_PACKED,
        cvt_subop=VPU_HW_VF2I_I8_PACKED,
    )
    a.vchain_run(agu_dst=3, src0=0, s_aux=6)
    a.loop_end(0)
    a.halt()
    words = tuple(a.code)
    validate_vpu_hw_program(words)

    storage = GraphStorage(table=0x4000, payload_base=0x30000)

    def _alloc(raw: bytes) -> int:
        pad = (-len(raw)) % 16
        return int(storage.place(raw + bytes(pad)))

    imem_raw = b''.join(struct.pack('<Q', int(w)) for w in words)
    imem_ddr = _alloc(imem_raw)
    k_hash32 = int.from_bytes(hashlib.sha256(b'v21_sq_absmax_vf2i:' + imem_raw).digest()[:4], 'little') or 1
    x_ddr = _alloc(np.ascontiguousarray(x, dtype='<f4').tobytes())
    out_bytes = rows * cols
    out_ddr = _alloc(bytes(out_bytes))

    in_row_b = cols * 4
    out_row_b = cols
    cap = min(CAPACITY['X0'], CAPACITY['X1']) - align(cols * 4, 64)
    tile_rows = max(1, min(rows // 2 or 1, cap // max(1, in_row_b + out_row_b)))
    while tile_rows > 1 and align(tile_rows * in_row_b, 64) + align(tile_rows * out_row_b, 64) > cap:
        tile_rows -= 1

    cmds: list[TileCommand] = [
        make_op20_command(
            'v21_ld_imem', ddr_src_byte=imem_ddr, imem_dst_word=0,
            num_words=len(words), kernel_hash32=k_hash32, hp4_burst=True, invalidate_tag=True,
        ),
    ]
    for ti, r0 in enumerate(range(0, rows, tile_rows)):
        rc = min(tile_rows, rows - r0)
        grp = 'X0' if (ti & 1) == 0 else 'X1'
        in_sz = rc * in_row_b
        out_sz = rc * out_row_b
        out_off = align(in_sz, 64)
        cmds.append(dma_transfer(f'v21_ld_{ti}', group=grp, sram=0, ddr=x_ddr + r0 * in_row_b, size=in_sz))
        cmds.append(make_op21_command(
            f'v21_vpu_{ti}', x_group=grp, start_pc=0, imem_words=len(words),
            kernel_hash32=k_hash32, rows=rc, cols=cols,
            reads=(Span(grp, 0, in_sz),),
            writes=(Span(grp, out_off, out_off + out_sz),),
            in_row_stride_bytes=in_row_b, out_row_stride_bytes=out_row_b,
            bf16_in=False, bf16_out=False, i8_out=True,
            kernel_kind='CUSTOM', aux_meta=(1 << 26) | (1 << 27),
            after=('v21_ld_imem',) if ti == 0 else (),
        ))
        cmds.append(dma_transfer(
            f'v21_st_{ti}', group=grp, sram=out_off, ddr=out_ddr + r0 * out_row_b, size=out_sz, store=True,
        ))

    opt_pages, sched_meta_v21 = coalesce_and_schedule_pages(
        (tuple(cmds),), hw_profile='stream',
        live_out_ddr_spans=((out_ddr, out_ddr + out_bytes),),
    )
    for pg in opt_pages:
        lower_engine_graph(pg)
    storage.encode(opt_pages)
    img_bytes = bytes(storage.image)
    if len(img_bytes) % 16:
        img_bytes += bytes(16 - len(img_bytes) % 16)
    ml_meta: dict[str, Any] = {'enabled': False}
    if emit_microloop:
        img_bytes, ml_meta = emit_v6_microloop_image(
            img_bytes, table_addr=int(storage.table), pages=len(opt_pages),
        )
    (out_dir / 'image.bin').write_bytes(img_bytes)
    (out_dir / 'expected.bin').write_bytes(np.ascontiguousarray(q_i8, dtype=np.int8).tobytes())
    task = {
        'name': f'v21_smoothquant_absmax_vf2i_{rows}x{cols}',
        'task_tag': 1,
        'table': int(storage.table),
        'pages': len(opt_pages),
        'records': sum(len(pg) for pg in opt_pages),
        'microloop_enabled': bool(emit_microloop),
        'program_bytes': int(ml_meta.get('compressed_program_bytes', sum(len(pg) for pg in opt_pages) * 64)),
        'uncompressed_program_bytes': sum(len(pg) for pg in opt_pages) * 64,
        'image_sha256': hashlib.sha256(img_bytes).hexdigest(),
        'output': int(out_ddr),
        'output_address': int(out_ddr),
        'output_bytes': int(out_bytes),
        'output_dtype': 'int8',
        'output_shape': [rows, cols],
        'physical_output_shape': [rows, cols],
        'logical_output_shape': [rows, cols],
        'vpu_contract': 'v21_smoothquant_absmax_vf2i_vstream_ii1',
        'symbolic_proved': bool(sched_meta_v21.get('symbolic_proved', False)),
    }
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2) + '\n', encoding='utf-8')
    diag_v21 = {
        'scheduler': sched_meta_v21,
        'matrix': {
            'scheduler': sched_meta_v21,
            'vstream_op21_count': sum(1 for pg in opt_pages for c in pg if c.payload and c.payload[0] == 21),
            'vstream_fallback_op21_count': 0,
            'device_cross_page_planner': {},
            'int8_weight_dma_packing': {},
            'imem_cache': {'peak_imem_words_used': len(words), 'imem_evictions': 0, 'op20_loads_emitted': 1},
        },
    }
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag_v21, indent=2) + '\n', encoding='utf-8')
    return task


def build_vpu_w8a8_dequant_bias_silu_package(
    out_dir: Path,
    *,
    rows: int = 128,
    cols: int = 3072,
    seed: int = 1221,
    emit_microloop: bool = True,
) -> dict[str, Any]:
    """Wave 12A V22: Standalone Single-Pass `VSTREAM II=1` W8A8 Epilogue
    (`INT32 -> VI2F -> FMA(deq_scale, bias) -> SiLU -> FP32`, 100% fused 5-word IMEM!)."""
    if (cols % 8) != 0:
        raise ValueError(f'V22 requires cols%8==0; got {cols}')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    x_i32 = rng.integers(-40000, 40000, size=(rows, cols), dtype=np.int32)
    scale = (rng.uniform(0.00005, 0.0002, size=(cols,)).astype(np.float32))
    bias = (rng.standard_normal((cols,)).astype(np.float32) * 0.25)
    y_fp32 = _silu_fp32(x_i32.astype(np.float32) * scale[None, :] + bias[None, :]).astype(np.float32)

    from opennpu.lowering.compiler import build_v10_w8a8_dequant_c_imem
    from opennpu.lowering.vpu_microcode import VPU_HW_ACT_SILU
    words, _ = build_v10_w8a8_dequant_c_imem(
        bf16_out=False, fuse_add=True, add_bf16=False,
        act_subop=VPU_HW_ACT_SILU, preload_sw_rb=(cols <= 4096),
    )
    storage = GraphStorage(table=0x4000, payload_base=0x30000)

    def _alloc(raw: bytes) -> int:
        pad = (-len(raw)) % 16
        return int(storage.place(raw + bytes(pad)))

    imem_raw = b''.join(struct.pack('<Q', int(w)) for w in words)
    imem_ddr = _alloc(imem_raw)
    k_hash32 = int.from_bytes(hashlib.sha256(b'v22_w8a8_deq_bias_silu:' + imem_raw).digest()[:4], 'little') or 1
    x_ddr = _alloc(np.ascontiguousarray(x_i32, dtype='<i4').tobytes())
    sc_ddr = _alloc(np.ascontiguousarray(scale, dtype='<f4').tobytes())
    b_ddr = _alloc(np.ascontiguousarray(bias, dtype='<f4').tobytes())
    out_bytes = rows * cols * 4
    out_ddr = _alloc(bytes(out_bytes))

    row_b = cols * 4
    cap = min(CAPACITY['X0'], CAPACITY['X1'])
    param_bytes = 2 * align(row_b, 64)
    tile_rows = max(1, min(rows, (cap - param_bytes) // max(1, 2 * row_b)))
    while tile_rows > 1 and param_bytes + 2 * align(tile_rows * row_b, 64) > cap:
        tile_rows -= 1

    cmds: list[TileCommand] = [
        make_op20_command(
            'v22_ld_imem', ddr_src_byte=imem_ddr, imem_dst_word=0,
            num_words=len(words), kernel_hash32=k_hash32, hp4_burst=True, invalidate_tag=True,
        ),
    ]
    sc_off = 0
    b_off = align(row_b, 64)
    in_off = b_off + align(row_b, 64)
    for grp in ('X0', 'X1'):
        cmds.append(dma_transfer(f'v22_ld_sc_{grp}', group=grp, sram=sc_off, ddr=sc_ddr, size=row_b))
        cmds.append(dma_transfer(f'v22_ld_b_{grp}', group=grp, sram=b_off, ddr=b_ddr, size=row_b))
    for ti, r0 in enumerate(range(0, rows, tile_rows)):
        rc = min(tile_rows, rows - r0)
        grp = 'X0' if (ti & 1) == 0 else 'X1'
        sz = rc * row_b
        out_off = in_off + align(sz, 64)
        cmds.append(dma_transfer(f'v22_ld_{ti}', group=grp, sram=in_off, ddr=x_ddr + r0 * row_b, size=sz))
        cmds.append(make_op21_command(
            f'v22_vpu_{ti}', x_group=grp, start_pc=0, imem_words=len(words),
            kernel_hash32=k_hash32, rows=rc, cols=cols,
            reads=(Span(grp, in_off, in_off + sz), Span(grp, sc_off, sc_off + row_b), Span(grp, b_off, b_off + row_b)),
            writes=(Span(grp, out_off, out_off + sz),),
            in_row_stride_bytes=row_b, out_row_stride_bytes=row_b,
            bf16_in=False, bf16_out=False,
            in1_broadcast_row=True, in2_broadcast_row=True,
            kernel_kind='CUSTOM', aux_meta=(1 << 26) | (1 << 27),
            after=('v22_ld_imem',) if ti == 0 else (),
        ))
        cmds.append(dma_transfer(
            f'v22_st_{ti}', group=grp, sram=out_off, ddr=out_ddr + r0 * row_b, size=sz, store=True,
        ))

    opt_pages, sched_meta_v22 = coalesce_and_schedule_pages(
        (tuple(cmds),), hw_profile='stream',
        live_out_ddr_spans=((out_ddr, out_ddr + out_bytes),),
    )
    for pg in opt_pages:
        lower_engine_graph(pg)
    storage.encode(opt_pages)
    img_bytes = bytes(storage.image)
    if len(img_bytes) % 16:
        img_bytes += bytes(16 - len(img_bytes) % 16)
    ml_meta: dict[str, Any] = {'enabled': False}
    if emit_microloop:
        img_bytes, ml_meta = emit_v6_microloop_image(
            img_bytes, table_addr=int(storage.table), pages=len(opt_pages),
        )
    (out_dir / 'image.bin').write_bytes(img_bytes)
    (out_dir / 'expected.bin').write_bytes(np.ascontiguousarray(y_fp32, dtype='<f4').tobytes())
    task = {
        'name': f'v22_w8a8_dequant_bias_silu_{rows}x{cols}',
        'task_tag': 1,
        'table': int(storage.table),
        'pages': len(opt_pages),
        'records': sum(len(pg) for pg in opt_pages),
        'microloop_enabled': bool(emit_microloop),
        'program_bytes': int(ml_meta.get('compressed_program_bytes', sum(len(pg) for pg in opt_pages) * 64)),
        'uncompressed_program_bytes': sum(len(pg) for pg in opt_pages) * 64,
        'image_sha256': hashlib.sha256(img_bytes).hexdigest(),
        'output': int(out_ddr),
        'output_address': int(out_ddr),
        'output_bytes': int(out_bytes),
        'output_dtype': 'fp32',
        'output_shape': [rows, cols],
        'physical_output_shape': [rows, cols],
        'logical_output_shape': [rows, cols],
        'vpu_contract': 'v22_w8a8_dequant_bias_silu_vstream_ii1',
        'symbolic_proved': bool(sched_meta_v22.get('symbolic_proved', False)),
    }
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2) + '\n', encoding='utf-8')
    diag_v22 = {
        'scheduler': sched_meta_v22,
        'matrix': {
            'scheduler': sched_meta_v22,
            'vstream_op21_count': sum(1 for pg in opt_pages for c in pg if c.payload and c.payload[0] == 21),
            'vstream_fallback_op21_count': 0,
            'device_cross_page_planner': {},
            'int8_weight_dma_packing': {},
            'imem_cache': {'peak_imem_words_used': len(words), 'imem_evictions': 0, 'op20_loads_emitted': 1},
        },
    }
    (out_dir / 'diagnostics.json').write_text(json.dumps(diag_v22, indent=2) + '\n', encoding='utf-8')
    return task
