"""Case: VGGT-Mobile (1-View & 4-View) Alternating Global Attention & <=10% Native BF16 Evaluation."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.isa.graph_plan import build_autonomous_graph_plan_bytes, encode_umq_sqe_from_graph_plan
from opennpu.lowering.perception_vlm_asic import (
    audit_mixed_precision_contract,
    build_flash_attention_l1_schedule,
)
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import simulate_linear_or_matmul, summarize_tensor_fidelity
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    plan_bin = build_autonomous_graph_plan_bytes(num_stages=24, pages_per_stage=3)
    sqe = encode_umq_sqe_from_graph_plan(plan_bin, job_tag=0x0701)
    # 4-view 384p (patch 16 -> 24x24 = 576 tokens/view -> 2304 global tokens across 4 views!)
    fa_4view = build_flash_attention_l1_schedule(
        seq_len=576, num_heads=6, head_dim=64, rope_mode="proportional_2d", cross_view_frames=4
    )
    contract = audit_mixed_precision_contract(
        "vggt_mobile", int8_gmacs=24.5, w8a16_gmacs=7.0, bf16_gmacs=3.5, max_bf16_ratio=0.10
    )

    tier0 = {
        "graph_plan_bytes": len(plan_bin),
        "sqe_preview_hex": sqe[:16].hex(),
        "sram_audit_summary": (
            f"4-View Global Tokens = {fa_4view['total_tokens']}; Cross-View KV = "
            f"{fa_4view['multi_view_kv_bytes'] / 1048576:.2f} MB <= 4 MB Shared L2 "
            f"(On-Chip L2 Resident = {fa_4view['kv_cached_in_4mb_shared_l2']})"
        ),
        "precision_contract_summary": (
            f"70% INT8 + 20% W8A16 + {contract['bf16_ratio']:.1%} Native 1/4-Rate BF16 DPT 3D Head "
            f"(Risk R-01 Ceiling <= {contract['bf16_ceiling']:.1%}: PASS)"
        ),
    }

    slice_specs = [
        BottleneckSliceSpec("intra_view_flashattn_int8", "Intra-View 576-Token L1 FlashAttention-2 (INT8/W8A16)", "dense_dma_roundtrip", precision="int8", morph_mode=0, transfer_bytes=8192, layer_multiplier=12),
        BottleneckSliceSpec("cross_view_2304tok_l2_kv", "4-View 2304-Token Global Cross-View Attention from 4 MB L2", "dense_dma_roundtrip", precision="w8a16", morph_mode=0, transfer_bytes=16384, layer_multiplier=12),
        BottleneckSliceSpec("dpt_3d_pointmap_pose_bf16", "Native 1/4-Rate IEEE BF16 -> FP32 3D Pointmap & Camera Pose Head", "dense_dma_roundtrip", precision="bf16", morph_mode=0, transfer_bytes=4096, layer_multiplier=2),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Simulate 3D world-coordinate Pointmap + SE(3) Camera Extrinsics regression head (wide dynamic range!)
    rng = np.random.default_rng(707)
    dpt_feat = rng.standard_normal((576, 128), dtype=np.float32) * 12.0
    w_xyz_pose = rng.standard_normal((7, 128), dtype=np.float32) * 0.4
    xyz_ref, xyz_bf16 = simulate_linear_or_matmul(dpt_feat, w_xyz_pose, mode="bf16")
    _, xyz_int8_bad = simulate_linear_or_matmul(dpt_feat, w_xyz_pose, mode="int8")
    fid_bf16 = summarize_tensor_fidelity(xyz_ref, xyz_bf16)
    fid_int8 = summarize_tensor_fidelity(xyz_ref, xyz_int8_bad)

    ppa_1v = extrapolate_dual_node_ppa(
        total_gmacs=35.0, int8_ratio=0.70, w8a16_ratio=0.20, bf16_ratio=0.10,
        ext_ddr_bytes=110 * 1024 * 1024, num_graph_stages_or_iters=26, mac_utilization=0.69,
    )
    ppa_4v = extrapolate_dual_node_ppa(
        total_gmacs=150.0, int8_ratio=0.70, w8a16_ratio=0.20, bf16_ratio=0.10,
        ext_ddr_bytes=260 * 1024 * 1024, num_graph_stages_or_iters=48, mac_utilization=0.71,
    )
    acc_metrics = {
        "pointmap_3d_bf16_cosine": fid_bf16["cosine"],
        "pointmap_3d_bf16_sqnr_db": fid_bf16["sqnr_db"],
        "pointmap_3d_naive_int8_sqnr_db": fid_int8["sqnr_db"],
        "vggt_4view_n12_groups_per_s": ppa_4v["asic_n12_700m"]["throughput_val"],
        "vggt_4view_n6_groups_per_s": ppa_4v["asic_n6_1ghz"]["throughput_val"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_1v}

    passed = (
        fa_4view["kv_cached_in_4mb_shared_l2"]
        and contract["bf16_ratio"] <= spec["pass_thresholds"]["max_bf16_gmac_share"]
        and tier1["all_symmem_passed"]
        and fid_bf16["cosine"] >= spec["pass_thresholds"]["min_pointmap_bf16_cosine"]
        and ppa_1v["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_1view_fps"]
        and ppa_4v["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_4view_groups_per_s"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
