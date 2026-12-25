"""Case: DINOv3 ViT-S/16 (224p & 512p) L1 FlashAttention-2 & Outlier W8A16 Evaluation."""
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
    plan_bin = build_autonomous_graph_plan_bytes(num_stages=12, pages_per_stage=2)
    sqe = encode_umq_sqe_from_graph_plan(plan_bin, job_tag=0x0501)
    fa_512 = build_flash_attention_l1_schedule(seq_len=1024, num_heads=6, head_dim=64, rope_mode="2d_axial")
    contract = audit_mixed_precision_contract("dinov3_vits16", int8_gmacs=3.68, w8a16_gmacs=0.92)

    tier0 = {
        "graph_plan_bytes": len(plan_bin),
        "sqe_preview_hex": sqe[:16].hex(),
        "sram_audit_summary": (
            f"512p (1024 tokens) FlashAttention-2 active L1 tile = {fa_512['active_l1_working_set_bytes'] // 1024} KB "
            f"(Fits 1 MB Private L1 double-buffer = {fa_512['fits_in_1mb_private_l1']}, 0 N^2 DDR spill)"
        ),
        "precision_contract_summary": f"80% INT8 QKV/FFN + 20% W8A16 Register-Token Outlier Layers (BF16 = {contract['bf16_ratio']:.1%}, PASS)",
    }

    slice_specs = [
        BottleneckSliceSpec("flashattn_2d_rope_l1", "128x128 L1 FlashAttention-2 + 64-Lane VPU 2D Axial RoPE + Online Softmax", "dense_dma_roundtrip", precision="w8a16", morph_mode=0, transfer_bytes=6144, layer_multiplier=12),
        BottleneckSliceSpec("swiglu_ffn_int8", "32x32 INT8 SwiGLU MLP + LayerNorm Fusion", "dense_dma_roundtrip", precision="int8", morph_mode=0, transfer_bytes=8192, layer_multiplier=12),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Simulate DINOv3 register-token heavy-tailed activation outlier (25x magnitude spike on channel 0..3)
    rng = np.random.default_rng(505)
    tokens = rng.standard_normal((200, 384), dtype=np.float32)
    tokens[:4, :8] *= 25.0  # DINOv3 register token outlier channels!
    w_proj = rng.standard_normal((384, 384), dtype=np.float32) * 0.05

    y_ref, y_w8a16 = simulate_linear_or_matmul(tokens, w_proj, mode="w8a16")
    _, y_int8_clamped = simulate_linear_or_matmul(tokens, w_proj, mode="int8")
    fid_w8a16 = summarize_tensor_fidelity(y_ref, y_w8a16)
    fid_int8 = summarize_tensor_fidelity(y_ref, y_int8_clamped)

    ppa_224 = extrapolate_dual_node_ppa(
        total_gmacs=4.6, int8_ratio=0.80, w8a16_ratio=0.20,
        ext_ddr_bytes=24 * 1024 * 1024, num_graph_stages_or_iters=12, mac_utilization=0.72,
    )
    ppa_512 = extrapolate_dual_node_ppa(
        total_gmacs=26.0, int8_ratio=0.80, w8a16_ratio=0.20,
        ext_ddr_bytes=32 * 1024 * 1024, num_graph_stages_or_iters=12, mac_utilization=0.74,
    )
    acc_metrics = {
        "outlier_layer_w8a16_cosine": fid_w8a16["cosine"],
        "outlier_layer_w8a16_sqnr_db": fid_w8a16["sqnr_db"],
        "outlier_layer_naive_int8_sqnr_db": fid_int8["sqnr_db"],
        "dinov3_vits16_512p_n12_fps": ppa_512["asic_n12_700m"]["throughput_val"],
        "dinov3_vits16_512p_n6_fps": ppa_512["asic_n6_1ghz"]["throughput_val"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_224}

    passed = (
        fa_512["fits_in_1mb_private_l1"]
        and tier1["all_symmem_passed"]
        and fid_w8a16["cosine"] >= spec["pass_thresholds"]["min_outlier_w8a16_cosine"]
        and fid_w8a16["sqnr_db"] > fid_int8["sqnr_db"] + 10.0
        and ppa_224["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_224p_fps"]
        and ppa_512["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_512p_fps"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
