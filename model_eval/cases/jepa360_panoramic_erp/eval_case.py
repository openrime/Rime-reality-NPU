# SPDX-License-Identifier: Apache-2.0
"""Case: Rime-360-JEPA Dual-Fisheye NV12 -> Phase-Aligned RGB8 ERP & Circular ViT-S/16 Evaluation."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.isa.contract import (
    PANO_LENS_ERP,
    PANO_ONCHIP_NORM_INT8,
    PANO_SRC_NV12_BT709,
    PANO_TGT_ERP,
)
from opennpu.lowering.panoramic_asic import (
    build_jepa360_panoramic_erp_schedule,
    build_pano_post_silicon_bringup_plan,
    conv3x3_circular_wrap_x,
    nv12_to_phase_aligned_rgb8_plane,
    rgb8_to_nv12,
    sample_rgb8_bilinear_q16,
    simulate_naive_unaligned_nv12_warp,
    simulate_pano_projection_pipeline,
)
from opennpu.lowering.perception_vlm_asic import audit_mixed_precision_contract
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def _psnr_db(ref_u8: np.ndarray, est_u8: np.ndarray) -> float:
    mse = float(np.mean((ref_u8.astype(np.float64) - est_u8.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 99.0
    return round(10.0 * float(np.log10((255.0 * 255.0) / mse)), 3)


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    jplan = build_jepa360_panoramic_erp_schedule(
        src_h=1280, src_w=2560, erp_h=256, erp_w=512, dual_eye=True, write_ddr_nv12=True
    )
    bringup = build_pano_post_silicon_bringup_plan(src_h=64, src_w=128, dst_h=64, dst_w=128)
    contract = audit_mixed_precision_contract("jepa360_vits16_erp", int8_gmacs=8.85, w8a16_gmacs=2.95)

    tier0 = {
        "graph_plan_bytes": len(jplan.autonomous_graph_plan_bytes),
        "sqe_preview_hex": jplan.umq_pano_sqe_64b_hex[:32],
        "sram_audit_summary": (
            f"OP22 NV12({jplan.src_nv12_hw[1]}x{jplan.src_nv12_hw[0]}) -> Phase-Aligned RGB8 ERP "
            f"({jplan.erp_hw[1]}x{jplan.erp_hw[0]} = {jplan.l2_erp_rgb8_bytes / 1024:.0f} KB in 4 MB L2) + "
            f"Dual-Plane NV12 Display Writeback ({jplan.ddr_display_nv12_bytes / 1024:.0f} KB, "
            f"Zero Spill = {jplan.l2_fits_without_ddr_spill})"
        ),
        "precision_contract_summary": (
            f"Unified NV12 Input -> Phase-Aligned RGB8 Internal Resampling + 75% INT8 + 25% W8A16 ViT-S/16 "
            f"(BF16 = {contract['bf16_ratio']:.1%}, Bring-Up symmem = {bringup['symmem_report']['passed']})"
        ),
    }

    slice_specs = [
        BottleneckSliceSpec(
            "op22_dual_eye_nv12_to_erp",
            "OP22 13-Param OmniRadtanPro Dual-Eye NV12 -> Phase-Aligned RGB8 L2 + NV12 DDR",
            "pano_project_op22",
            precision="int8",
            in_h=64,
            in_w=128,
            num_queries=1,
            layer_multiplier=4,
        ),
        BottleneckSliceSpec(
            "op22_nv12_display_bringup",
            "OP22 Standalone Dual-Plane NV12 Display Engine & Post-Silicon Bring-Up Writeback",
            "pano_project_nv12_bringup_op22",
            precision="int8",
            in_h=64,
            in_w=128,
            layer_multiplier=1,
        ),
        BottleneckSliceSpec(
            "op19_circular_wrapx_3x3",
            "OP19 3x3 Spatial Unfold with Periodic Horizontal Longitude Wrap-X",
            "unfold3x3_wrapx_op19",
            precision="w8a16",
            in_h=16,
            in_w=32,
            layer_multiplier=2,
        ),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Tier-2A: Prove Phase-Aligned RGB8 internal resampling eliminates NV12 chroma siting phase shift!
    h_t, w_t = 64, 128
    yy, xx = np.meshgrid(np.arange(h_t), np.arange(w_t), indexing="ij")
    # High-chroma-gradient diagonal color stripe pattern (red/cyan/yellow transitions at sub-2px pitch)
    stripe = (((xx + yy) // 2) % 2).astype(np.uint8)
    rgb_gt = np.stack([
        np.where(stripe == 1, 235, 30),
        np.where(((xx // 2) % 2) == 1, 210, 45),
        np.where(stripe == 1, 35, 230),
    ], axis=-1).astype(np.uint8)
    y_in, uv_in = rgb8_to_nv12(rgb_gt, bt709=True, wrap_x=True)

    # Sub-pixel non-linear spherical warp grid
    u_warp = (xx.astype(np.float64) + 0.65 + 1.5 * np.sin(2.0 * np.pi * yy / h_t)) % w_t
    v_warp = np.clip(yy.astype(np.float64) + 0.35, 0.0, h_t - 1.0)
    rgb_direct_ref = sample_rgb8_bilinear_q16(rgb_gt, u_warp, v_warp, wrap_x=True)
    rgb_phase_aligned = sample_rgb8_bilinear_q16(
        nv12_to_phase_aligned_rgb8_plane(y_in, uv_in, bt709=True, wrap_x=True),
        u_warp,
        v_warp,
        wrap_x=True,
    )
    rgb_naive_nv12 = simulate_naive_unaligned_nv12_warp(y_in, uv_in, u_warp, v_warp, bt709=True, wrap_x=True)

    psnr_phase_aligned = _psnr_db(rgb_direct_ref, rgb_phase_aligned)
    psnr_naive_nv12 = _psnr_db(rgb_direct_ref, rgb_naive_nv12)
    psnr_gain_db = round(psnr_phase_aligned - psnr_naive_nv12, 3)

    # Tier-2B: End-to-end dual-branch pipeline check + circular horizontal Wrap-X equivariance across +/-180 deg seam
    sim_out = simulate_pano_projection_pipeline(
        y_in,
        uv_in,
        dst_h=64,
        dst_w=128,
        target_model=PANO_TGT_ERP,
        lens_model=PANO_LENS_ERP,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_NORM_INT8,
        dual_eye=False,
        wrap_x=True,
        write_onchip=True,
        write_ddr_nv12=True,
    )
    rng = np.random.default_rng(360)
    erp_feat = rng.standard_normal((1, 8, 16, 32), dtype=np.float32)
    w_conv = rng.standard_normal((8, 8, 3, 3), dtype=np.float32) * 0.25
    y_orig = conv3x3_circular_wrap_x(erp_feat, w_conv)
    y_rolled = conv3x3_circular_wrap_x(np.roll(erp_feat, shift=11, axis=3), w_conv)
    seam_equiv_err = float(np.max(np.abs(np.roll(y_orig, shift=11, axis=3) - y_rolled)))

    ppa = extrapolate_dual_node_ppa(
        total_gmacs=11.8,
        int8_ratio=0.75,
        w8a16_ratio=0.25,
        bf16_ratio=0.0,
        ext_ddr_bytes=28 * 1024 * 1024,
        num_graph_stages_or_iters=14,
        mac_utilization=0.70,
    )
    acc_metrics = {
        "phase_aligned_rgb8_resample_psnr_db": psnr_phase_aligned,
        "naive_unaligned_nv12_resample_psnr_db": psnr_naive_nv12,
        "phase_aligned_rgb8_psnr_gain_db": psnr_gain_db,
        "circular_wrapx_seam_equivariance_max_err": round(seam_equiv_err, 8),
        "nv12_display_writeback_crc32_hex": f"0x{sim_out['out_crc32_sig']:08x}",
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa}

    passed = (
        jplan.l2_fits_without_ddr_spill
        and bringup["symmem_report"]["passed"]
        and tier1["all_symmem_passed"]
        and psnr_gain_db >= spec["pass_thresholds"]["min_phase_aligned_psnr_gain_db"]
        and seam_equiv_err <= spec["pass_thresholds"]["max_circular_seam_equivariance_err"]
        and ppa["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_fps"]
        and ppa["asic_n6_1ghz"]["throughput_val"] >= spec["pass_thresholds"]["min_n6_fps"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
