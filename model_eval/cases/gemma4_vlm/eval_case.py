"""Case: Gemma 4 E2B (PLE + Shared KV) & Gemma-4B Dense Multimodal VLM Evaluation on RR-NPU."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.lowering.perception_vlm_asic import build_gemma_vlm_decode_schedule
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import logits_topk_and_kl, simulate_linear_or_matmul
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    e2b = build_gemma_vlm_decode_schedule(variant="gemma4_e2b", context_tokens=512, hw_profile="asic_n12_700m")
    g4b = build_gemma_vlm_decode_schedule(variant="gemma4_4b", context_tokens=512, hw_profile="asic_n12_700m")

    tier0 = {
        "graph_plan_bytes": e2b["autonomous_graph_plan_bytes_len"],
        "sqe_preview_hex": e2b["umq_sqe_64b_hex"][:32],
        "sram_audit_summary": (
            f"Gemma 4 E2B: 288 KB/tok PLE prefetched via OP17 into 2x32 KB Core 0 L1 ping-pong buffer; "
            f"Tail-10 Shared KV saves {e2b['shared_kv_cache_savings_pct']}% KV memory (Min System LPDDR: E2B=6GB, 4B=8GB)"
        ),
        "precision_contract_summary": "W4-g32 (4.5 bits/weight) Active Decode + W8A16 Vision Encoder + Core 1 Power-Gated OFF in Batch=1 Decode",
    }

    slice_specs = [
        BottleneckSliceSpec("op17_ple_async_pingpong", "OP17 Dynamic 40-bit Per-Layer Embedding (PLE) Gather -> Core 0 L1", "ple_gather_op17", precision="w4_g32", morph_mode=2, transfer_bytes=9216, layer_multiplier=32, mcast_both=False),
        BottleneckSliceSpec("w4_g32_1x64x16k_decode", "Core 0 1x64x16K W4-g32 Online Dequant GEMV (Core 1 Power-Gated OFF)", "dense_dma_roundtrip", precision="w4_g32", morph_mode=2, transfer_bytes=16384, layer_multiplier=32, mcast_both=False),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Simulate W4-g32 group-32 BF16-scaled output projection -> vocab logits distribution fidelity
    rng = np.random.default_rng(808)
    w_lm_head = rng.standard_normal((2048, 1024), dtype=np.float32) * 0.04
    target_ids = (np.arange(32) * 53) % 2048
    hidden = rng.standard_normal((32, 1024), dtype=np.float32) * 0.6 + 3.5 * w_lm_head[target_ids]
    logits_ref, logits_w4 = simulate_linear_or_matmul(hidden, w_lm_head, mode="w4_g32")
    lm_metrics = logits_topk_and_kl(logits_ref, logits_w4)

    # E2B Batch=1 Decode is 2.3B active W4-g32 (~1.29 GB) + 288 KB PLE -> LPDDR bandwidth bound!
    ppa_e2b_decode = extrapolate_dual_node_ppa(
        total_gmacs=2.3, int8_ratio=1.0,
        ext_ddr_bytes=int(e2b["active_w4_g32_weight_gb"] * 1e9) + 288 * 1024,
        num_graph_stages_or_iters=32, mac_utilization=0.65,
        core1_power_gated=True, is_token_decode=True,
    )
    acc_metrics = {
        "w4_g32_logits_top1_agreement": lm_metrics["top1_agreement"],
        "w4_g32_logits_kl_divergence": lm_metrics["kl_divergence"],
        "gemma4_e2b_prefill_512_n12_tok_per_s": e2b["prefill_tok_per_s"],
        "gemma4_e2b_decode_tok_per_s": e2b["decode_tok_per_s"],
        "gemma4_4b_dense_prefill_512_n12_tok_per_s": g4b["prefill_tok_per_s"],
        "gemma4_4b_dense_decode_tok_per_s": g4b["decode_tok_per_s"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_e2b_decode}

    passed = (
        e2b["ple_async_dma_op17_enabled"]
        and e2b["core1_power_gated_in_decode"]
        and tier1["all_symmem_passed"]
        and lm_metrics["top1_agreement"] >= spec["pass_thresholds"]["min_w4g32_top1_agreement"]
        and lm_metrics["kl_divergence"] <= spec["pass_thresholds"]["max_w4g32_kl_divergence"]
        and e2b["decode_tok_per_s"] >= spec["pass_thresholds"]["min_e2b_decode_tok_per_s"]
        and g4b["decode_tok_per_s"] >= spec["pass_thresholds"]["min_4b_dense_decode_tok_per_s"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
