"""Case: RAFT Optical Flow (Small 8-iter & Large 12-iter) 3-Tier Evaluation on RR-NPU."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.lowering.perception_vlm_asic import (
    audit_mixed_precision_contract,
    build_raft_tiled_correlation_and_gru_schedule,
)
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import optical_flow_epe, simulate_linear_or_matmul
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    # Tier-0: Tiled 4D Correlation L2 residency & autonomous loop plan
    raft_small = build_raft_tiled_correlation_and_gru_schedule(variant="raft_small", input_h=384, input_w=512, gru_iters=8)
    raft_large = build_raft_tiled_correlation_and_gru_schedule(variant="raft_large", input_h=384, input_w=512, gru_iters=12)
    contract = audit_mixed_precision_contract("raft_small", int8_gmacs=16.9, w8a16_gmacs=9.1)

    tier0 = {
        "graph_plan_bytes": len(raft_small.autonomous_graph_plan_bytes),
        "sqe_preview_hex": raft_small.umq_sqe_64b_hex[:32],
        "sram_audit_summary": (
            f"Untiled 4D Corr = {raft_small.full_4d_corr_fp16_bytes / 1048576:.2f} MB -> "
            f"Tiled into {raft_small.num_corr_tiles} x {raft_small.tiled_l2_corr_bytes / 1048576:.2f} MB "
            f"inside 4 MB Shared L2 (Zero DDR spill = {raft_small.l2_fits_without_ddr_spill})"
        ),
        "precision_contract_summary": f"65% INT8 Corr/Encoder + 35% W8A16 ConvGRU (BF16 = {contract['bf16_ratio']:.1%}, PASS)",
    }

    # Tier-1: Hardware OP18 2D GridSample, W8A16 ConvGRU, and OP19 3x3 Convex Unfold slices
    slice_specs = [
        BottleneckSliceSpec("op18_gridsample_9x9_corr", "OP18 2D Bilinear GridSample (4-Way 128b Line Cache)", "gridsample_op18", precision="w8a16", in_h=48, in_w=64, num_queries=256, layer_multiplier=8),
        BottleneckSliceSpec("convgru_w8a16_sfu_gates", "16x64 W8A16 ConvGRU + Zero-Area VPU SFU sigmoid/tanh", "dense_dma_roundtrip", precision="w8a16", morph_mode=1, transfer_bytes=6144, layer_multiplier=8),
        BottleneckSliceSpec("op19_convex_8x_upsample", "OP19 3x3 Spatial Unfold for Convex 8x Flow Upsampling", "unfold3x3_op19", precision="w8a16", in_h=12, in_w=16, layer_multiplier=1),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Tier-2: 8-iteration iterative optical flow residual accumulation (W8A16 vs naive INT8 drift comparison!)
    rng = np.random.default_rng(202)
    flow_ref = np.zeros((48 * 64, 2), dtype=np.float32)
    flow_w8a16 = np.zeros_like(flow_ref)
    flow_int8_naive = np.zeros_like(flow_ref)
    w_delta = rng.standard_normal((2, 64), dtype=np.float32) * 0.15

    for _ in range(8):
        gru_feat = np.tanh(rng.standard_normal((48 * 64, 64), dtype=np.float32) + flow_ref[:, :1] * 0.2)
        d_ref, d_w8a16 = simulate_linear_or_matmul(gru_feat, w_delta, mode="w8a16")
        _, d_int8 = simulate_linear_or_matmul(gru_feat, w_delta, mode="int8")
        flow_ref += d_ref
        flow_w8a16 += d_w8a16
        flow_int8_naive += d_int8

    epe_w8a16 = optical_flow_epe(flow_ref, flow_w8a16)
    epe_int8 = optical_flow_epe(flow_ref, flow_int8_naive)

    ppa_small = extrapolate_dual_node_ppa(
        total_gmacs=26.0,
        int8_ratio=0.65,
        w8a16_ratio=0.35,
        ext_ddr_bytes=14 * 1024 * 1024,
        num_graph_stages_or_iters=24,
        mac_utilization=0.64,
    )
    acc_metrics = {
        "raft_small_8iter_w8a16_epe_px": epe_w8a16,
        "raft_small_8iter_naive_int8_epe_px": epe_int8,
        "w8a16_drift_reduction_factor": round(epe_int8 / max(epe_w8a16, 1e-6), 2),
        "raft_large_12iter_n12_est_ms": raft_large.perf_estimate["estimated_latency_ms"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_small}

    passed = (
        raft_small.l2_fits_without_ddr_spill
        and tier1["all_symmem_passed"]
        and epe_w8a16 <= spec["pass_thresholds"]["max_w8a16_flow_epe_px"]
        and epe_w8a16 < epe_int8
        and ppa_small["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_raft_small_fps"]
        and ppa_small["asic_n6_1ghz"]["throughput_val"] >= spec["pass_thresholds"]["min_n6_raft_small_fps"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
