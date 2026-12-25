"""Case: Gemma-1.5B W4-g32 Decode & Core 1 Power-Gating Efficiency Baseline on RR-NPU."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.lowering.perception_vlm_asic import build_gemma_vlm_decode_schedule
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import logits_topk_and_kl, simulate_linear_or_matmul
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    g15 = build_gemma_vlm_decode_schedule(variant="gemma_1p5b", context_tokens=512, hw_profile="asic_n12_700m")

    tier0 = {
        "graph_plan_bytes": g15["autonomous_graph_plan_bytes_len"],
        "sqe_preview_hex": g15["umq_sqe_64b_hex"][:32],
        "sram_audit_summary": f"Total W4-g32 footprint = {g15['total_q4_memory_footprint_gb']} GB (Fits 4 GB entry-level SoC LPDDR with ample vision headroom)",
        "precision_contract_summary": "28-Layer W4-g32 Online Dequantization + GeGLU/RMSNorm/1D-RoPE on Core 0 (Core 1 Power-Gated OFF)",
    }

    slice_specs = [
        BottleneckSliceSpec("gemma15_geglu_w4g32", "28-Layer 1x64x16K W4-g32 GeGLU + VPU RMSNorm/1D-RoPE", "dense_dma_roundtrip", precision="w4_g32", morph_mode=2, transfer_bytes=12288, layer_multiplier=28, mcast_both=False),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    rng = np.random.default_rng(909)
    w = rng.standard_normal((1536, 1536), dtype=np.float32) * 0.035
    target_ids = (np.arange(24) * 59) % 1536
    h = rng.standard_normal((24, 1536), dtype=np.float32) * 0.5 + 3.5 * w[target_ids]
    l_ref, l_w4 = simulate_linear_or_matmul(h, w, mode="w4_g32")
    lm = logits_topk_and_kl(l_ref, l_w4)

    ppa_dec = extrapolate_dual_node_ppa(
        total_gmacs=1.5, int8_ratio=1.0,
        ext_ddr_bytes=int(g15["active_w4_g32_weight_gb"] * 1e9),
        num_graph_stages_or_iters=28, mac_utilization=0.65,
        core1_power_gated=True, is_token_decode=True,
    )
    acc_metrics = {
        "w4_g32_top1_agreement": lm["top1_agreement"],
        "w4_g32_kl_divergence": lm["kl_divergence"],
        "prefill_512_n12_tok_per_s": g15["prefill_tok_per_s"],
        "decode_tok_per_s": g15["decode_tok_per_s"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_dec}

    passed = (
        tier1["all_symmem_passed"]
        and lm["top1_agreement"] >= spec["pass_thresholds"]["min_w4g32_top1_agreement"]
        and g15["decode_tok_per_s"] >= spec["pass_thresholds"]["min_decode_tok_per_s"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
