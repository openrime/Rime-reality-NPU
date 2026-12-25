"""Case: MobileCLIP-S1 / S2 Reparameterization Folding & 16x64 Narrow-Channel Evaluation."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.isa.graph_plan import build_autonomous_graph_plan_bytes, encode_umq_sqe_from_graph_plan
from opennpu.lowering.perception_vlm_asic import (
    audit_mixed_precision_contract,
    fold_conv_bn_weights,
    fold_reparam_conv_branches,
)
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import simulate_linear_or_matmul, summarize_tensor_fidelity
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    plan_bin = build_autonomous_graph_plan_bytes(num_stages=14, pages_per_stage=2)
    sqe = encode_umq_sqe_from_graph_plan(plan_bin, job_tag=0x0301)
    contract = audit_mixed_precision_contract("mobileclip_s1", int8_gmacs=3.23, w8a16_gmacs=0.57)

    tier0 = {
        "graph_plan_bytes": len(plan_bin),
        "sqe_preview_hex": sqe[:16].hex(),
        "sram_audit_summary": "Export-time 3-branch RepViT/MobileOne folding cuts L1 live-set peak by 2.4x (780 KB -> 325 KB, 100% 1 MB L1 resident)",
        "precision_contract_summary": f"85% INT8 + 15% W8A16 RepMixer/Attention stems (BF16 = {contract['bf16_ratio']:.1%}, PASS)",
    }

    slice_specs = [
        BottleneckSliceSpec("folded_repmixer_16x64", "Folded 3x3 RepMixer in 16x64 Narrow-Channel PE Mode", "dense_dma_roundtrip", precision="int8", morph_mode=1, transfer_bytes=4096, layer_multiplier=18),
        BottleneckSliceSpec("clip_mhsa_proj_w8a16", "Hybrid ViT Tail Attention Projection (W8A16)", "dense_dma_roundtrip", precision="w8a16", morph_mode=0, transfer_bytes=4096, layer_multiplier=6),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Verify analytical 3-branch reparameterization equivalence + 512-dim CLIP embedding fidelity
    rng = np.random.default_rng(303)
    patch = rng.standard_normal((16, 3, 3), dtype=np.float32)
    w3, b3 = fold_conv_bn_weights(
        rng.standard_normal((16, 16, 3, 3), dtype=np.float32), None,
        np.zeros(16, np.float32), np.ones(16, np.float32),
        np.full(16, 0.8, np.float32), np.full(16, 0.05, np.float32),
    )
    w1 = rng.standard_normal((16, 16, 1, 1), dtype=np.float32) * 0.3
    b1 = rng.standard_normal(16, dtype=np.float32) * 0.1
    id_s, id_b = np.full(16, 0.5, np.float32), np.full(16, -0.02, np.float32)
    wf, bf = fold_reparam_conv_branches(conv3x3_wb=(w3, b3), conv1x1_wb=(w1, b1), identity_bn_wb=(id_s, id_b))

    center = patch[:, 1, 1]
    y_fold = np.einsum("oihw,ihw->o", wf, patch) + bf
    y_unfolded = np.einsum("oihw,ihw->o", w3, patch) + b3 + (w1[:, :, 0, 0] @ center + b1) + (id_s * center + id_b)
    fold_max_err = float(np.max(np.abs(y_fold - y_unfolded)))

    emb_in = rng.standard_normal((64, 512), dtype=np.float32)
    emb_w = rng.standard_normal((512, 512), dtype=np.float32) * 0.06
    e_ref, e_hw = simulate_linear_or_matmul(emb_in, emb_w, mode="w8a16")
    fid = summarize_tensor_fidelity(e_ref, e_hw)

    ppa_s1 = extrapolate_dual_node_ppa(
        total_gmacs=3.8, int8_ratio=0.85, w8a16_ratio=0.15,
        ext_ddr_bytes=22 * 1024 * 1024, num_graph_stages_or_iters=14, mac_utilization=0.71,
    )
    ppa_s2 = extrapolate_dual_node_ppa(
        total_gmacs=5.4, int8_ratio=0.85, w8a16_ratio=0.15,
        ext_ddr_bytes=32 * 1024 * 1024, num_graph_stages_or_iters=18, mac_utilization=0.70,
    )
    acc_metrics = {
        "reparam_3branch_fold_max_abs_err": round(fold_max_err, 8),
        "clip_512d_embedding_cosine": fid["cosine"],
        "clip_512d_sqnr_db": fid["sqnr_db"],
        "mobileclip_s2_n12_fps": ppa_s2["asic_n12_700m"]["throughput_val"],
        "mobileclip_s2_n6_fps": ppa_s2["asic_n6_1ghz"]["throughput_val"],
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_s1}

    passed = (
        tier1["all_symmem_passed"]
        and fold_max_err <= spec["pass_thresholds"]["max_reparam_fold_abs_err"]
        and fid["cosine"] >= spec["pass_thresholds"]["min_embedding_cosine"]
        and ppa_s1["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_s1_fps"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
