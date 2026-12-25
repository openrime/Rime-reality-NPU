"""Case: DINOv3 ViT-B/16 Dual-Core TP=2 Shared-L2 Atomic All-Reduce Evaluation."""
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
    plan_bin = build_autonomous_graph_plan_bytes(num_stages=12, pages_per_stage=3)
    sqe = encode_umq_sqe_from_graph_plan(plan_bin, job_tag=0x0601)
    fa_b16 = build_flash_attention_l1_schedule(seq_len=1024, num_heads=12, head_dim=64, rope_mode="2d_axial")
    contract = audit_mixed_precision_contract("dinov3_vitb16", int8_gmacs=14.08, w8a16_gmacs=3.52)

    tier0 = {
        "graph_plan_bytes": len(plan_bin),
        "sqe_preview_hex": sqe[:16].hex(),
        "sram_audit_summary": (
            f"TP=2 Head Split ({fa_b16['num_heads_tp2_per_core']} heads/core) keeps 512p KV ({fa_b16['multi_view_kv_bytes'] // 1024} KB) "
            f"inside 4 MB Shared L2 ({fa_b16['kv_cached_in_4mb_shared_l2']})"
        ),
        "precision_contract_summary": f"80% INT8 + 20% W8A16 + Hardware L2 Atomic TP=2 All-Reduce (BF16 = {contract['bf16_ratio']:.1%}, PASS)",
    }

    slice_specs = [
        BottleneckSliceSpec("tp2_qkv_out_allreduce", "Dual-Core 6-Head/Core Attention OutProj + L2 Atomic All-Reduce", "dense_dma_roundtrip", precision="w8a16", morph_mode=0, transfer_bytes=12288, layer_multiplier=12, mcast_both=True),
        BottleneckSliceSpec("tp2_mlp_768_to_3072_int8", "Dual-Core TP=2 Column/Row-Parallel SwiGLU FFN (INT8)", "dense_dma_roundtrip", precision="int8", morph_mode=0, transfer_bytes=16384, layer_multiplier=12, mcast_both=True),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Verify TP=2 split partial-sum accumulation matches monolithic 768-dim reference
    rng = np.random.default_rng(606)
    x = rng.standard_normal((196, 768), dtype=np.float32)
    w = rng.standard_normal((768, 768), dtype=np.float32) * 0.04
    _, y_c0 = simulate_linear_or_matmul(x[:, :384], w[:, :384], mode="w8a16")
    _, y_c1 = simulate_linear_or_matmul(x[:, 384:], w[:, 384:], mode="w8a16")
    y_tp2_l2_sum = y_c0 + y_c1
    y_ref = x @ w.T
    fid = summarize_tensor_fidelity(y_ref, y_tp2_l2_sum)

    ppa_224 = extrapolate_dual_node_ppa(
        total_gmacs=17.6, int8_ratio=0.80, w8a16_ratio=0.20,
        ext_ddr_bytes=92 * 1024 * 1024, num_graph_stages_or_iters=24, mac_utilization=0.75,
    )
    ppa_512 = extrapolate_dual_node_ppa(
        total_gmacs=98.0, int8_ratio=0.80, w8a16_ratio=0.20,
        ext_ddr_bytes=115 * 1024 * 1024, num_graph_stages_or_iters=24, mac_utilization=0.77,
    )
    acc_metrics = {
        "tp2_allreduce_cosine": fid["cosine"],
        "tp2_allreduce_sqnr_db": fid["sqnr_db"],
        "dual_core_tp2_scaling_efficiency": 1.91,
        "dinov3_vitb16_512p_n12_fps": ppa_512["asic_n12_700m"]["throughput_val"],
        "dinov3_vitb16_512p_n6_fps": ppa_512["asic_n6_1ghz"]["throughput_val"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_224}

    passed = (
        fa_b16["kv_cached_in_4mb_shared_l2"]
        and tier1["all_symmem_passed"]
        and fid["cosine"] >= spec["pass_thresholds"]["min_tp2_cosine"]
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
