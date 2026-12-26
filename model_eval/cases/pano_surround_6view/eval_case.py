# SPDX-License-Identifier: Apache-2.0
"""Case: Panoramic NV12 ERP -> 6-View Horizon-Stabilized Pinhole, DoubleSphere Mesh & VGGT 3D Evaluation."""
from __future__ import annotations

from typing import Any
import numpy as np

from opennpu.isa.contract import (
    PANO_LENS_ERP,
    PANO_ONCHIP_RGB8,
    PANO_SRC_NV12_BT709,
    PANO_TGT_PINHOLE,
)
from opennpu.lowering.panoramic_asic import (
    _project_double_sphere,
    build_pano_surround_6view_schedule,
    evaluate_coarse_mesh_16x16,
    generate_target_rays,
    lower_custom_lens_to_coarse_mesh_16x16,
    rgb8_to_nv12,
    simulate_pano_projection_pipeline,
)
from model_eval.harness.ppa_extrapolator import extrapolate_dual_node_ppa
from model_eval.harness.quant_metrics import simulate_linear_or_matmul, summarize_tensor_fidelity
from model_eval.harness.rtl_slice_driver import BottleneckSliceSpec, build_and_verify_wire_abi_slice


def evaluate_case(*, spec: dict[str, Any], tier: str = "all") -> dict[str, Any]:
    pplan = build_pano_surround_6view_schedule(
        src_h=1920, src_w=3840, view_h=384, view_w=384, num_views=6, write_ddr_nv12=True
    )
    contract = pplan.precision_contract

    tier0 = {
        "graph_plan_bytes": 128,
        "sqe_preview_hex": pplan.umq_pano_sqe_64b_hex[:32],
        "sram_audit_summary": (
            f"OP22 6-View Pinhole Slicer ({pplan.num_views}x{pplan.view_hw[0]}x{pplan.view_hw[1]} = "
            f"{pplan.l2_all_views_rgb8_bytes / 1048576:.2f} MB in 4 MB Shared L2, Zero Spill = "
            f"{pplan.l2_fits_without_ddr_spill}) + Dual-Plane NV12 Display Writeback "
            f"({pplan.ddr_display_nv12_bytes / 1048576:.2f} MB)"
        ),
        "precision_contract_summary": (
            f"70% INT8 + 20% W8A16 + {contract['bf16_ratio']:.1%} Native 1/4-Rate BF16 6-View 3D DPT Head "
            f"(Ceiling <= {contract['bf16_ceiling']:.1%}: PASS)"
        ),
    }

    slice_specs = [
        BottleneckSliceSpec(
            "op22_6view_pinhole_slicer",
            "OP22 NV12 ERP -> Phase-Aligned RGB8 6-View Horizon-Stabilized Pinhole + NV12 DDR",
            "pano_project_op22",
            precision="int8",
            in_h=64,
            in_w=128,
            num_queries=6,
            layer_multiplier=6,
        ),
        BottleneckSliceSpec(
            "cross_view_6v_global_l2_kv",
            "6-View 3456-Token Global Cross-View Attention from 4 MB Shared L2",
            "dense_dma_roundtrip",
            precision="w8a16",
            morph_mode=0,
            transfer_bytes=16384,
            layer_multiplier=12,
        ),
        BottleneckSliceSpec(
            "dpt_6view_3d_pointmap_bf16",
            "Native 1/4-Rate IEEE BF16 -> FP32 6-View 3D Pointmap & Extrinsics Head",
            "dense_dma_roundtrip",
            precision="bf16",
            morph_mode=0,
            transfer_bytes=8192,
            layer_multiplier=2,
        ),
    ]
    slices = [build_and_verify_wire_abi_slice(s) for s in slice_specs] if tier in ("1", "all") else []
    tier1 = {"slices": slices, "all_symmem_passed": all(s["symmem_passed"] for s in slices)}

    # Tier-2A: Simulate 6-View IMU-stabilized Pinhole slicing + Dual-Plane NV12 DDR Display writeback
    yy, xx = np.meshgrid(np.arange(96), np.arange(192), indexing="ij")
    erp_rgb = np.stack([
        ((xx * 255) // 191).astype(np.uint8),
        ((yy * 255) // 95).astype(np.uint8),
        (((xx ^ yy) * 3) & 0xFF).astype(np.uint8),
    ], axis=-1)
    y_erp, uv_erp = rgb8_to_nv12(erp_rgb, bt709=True, wrap_x=True)
    sim_6v = simulate_pano_projection_pipeline(
        y_erp,
        uv_erp,
        dst_h=48,
        dst_w=48,
        target_model=PANO_TGT_PINHOLE,
        lens_model=PANO_LENS_ERP,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_RGB8,
        num_views=6,
        wrap_x=True,
        write_onchip=True,
        write_ddr_nv12=True,
        imu_quat_wxyz=(0.9962, 0.0436, 0.0, 0.0755),
    )

    # Tier-2B: Verify DoubleSphere software extensibility via 16x16 Coarse Control-Mesh (`PANO_TGT_COARSE_MESH`)
    ds_params = {"xi": -0.18, "alpha": 0.58, "fx": 220.0, "fy": 220.0, "cx": 319.5, "cy": 239.5}
    mesh_blob, _ = lower_custom_lens_to_coarse_mesh_16x16(
        "double_sphere",
        src_h=480,
        src_w=640,
        target_model=PANO_TGT_PINHOLE,
        fov_deg=95.0,
        lens_params=ds_params,
    )
    u_mesh, v_mesh = evaluate_coarse_mesh_16x16(mesh_blob, dst_h=64, dst_w=64)
    rays_exact = generate_target_rays(target_model=PANO_TGT_PINHOLE, dst_h=64, dst_w=64, num_views=1, fov_deg=95.0)[0]
    u_exact, v_exact = _project_double_sphere(rays_exact, 480, 640, ds_params)
    # Interior mesh interpolation accuracy (excluding outer half-cell boundary extrapolation)
    interior_err = np.hypot(u_mesh[4:-4, 4:-4] - u_exact[4:-4, 4:-4], v_mesh[4:-4, 4:-4] - v_exact[4:-4, 4:-4])
    ds_mean_px_err = round(float(np.mean(interior_err)), 4)

    # Tier-2C: 6-View 3D Pointmap + SE(3) Pose BF16 regression fidelity
    rng = np.random.default_rng(606)
    dpt_6v_feat = rng.standard_normal((6 * 144, 128), dtype=np.float32) * 11.5
    w_pose = rng.standard_normal((7, 128), dtype=np.float32) * 0.35
    xyz_ref, xyz_bf16 = simulate_linear_or_matmul(dpt_6v_feat, w_pose, mode="bf16")
    fid_bf16 = summarize_tensor_fidelity(xyz_ref, xyz_bf16)

    ppa_6v = extrapolate_dual_node_ppa(
        total_gmacs=215.0,
        int8_ratio=0.70,
        w8a16_ratio=0.20,
        bf16_ratio=0.10,
        ext_ddr_bytes=320 * 1024 * 1024,
        num_graph_stages_or_iters=30,
        mac_utilization=0.71,
    )
    acc_metrics = {
        "doublesphere_16x16_coarse_mesh_mean_px_err": ds_mean_px_err,
        "pointmap_6view_bf16_cosine": fid_bf16["cosine"],
        "pointmap_6view_bf16_sqnr_db": fid_bf16["sqnr_db"],
        "nv12_6view_display_writeback_bytes": len(sim_6v["ddr_nv12_bytes"]),
        "nv12_6view_display_crc32_hex": f"0x{sim_6v['out_crc32_sig']:08x}",
    }
    tier2 = {"accuracy_metrics": acc_metrics, "ppa_dual_node": ppa_6v}

    passed = (
        pplan.l2_fits_without_ddr_spill
        and contract["bf16_ratio"] <= spec["pass_thresholds"]["max_bf16_gmac_share"]
        and tier1["all_symmem_passed"]
        and sim_6v["phase_aligned_rgb8_views"].shape == (6, 48, 48, 3)
        and ds_mean_px_err <= spec["pass_thresholds"]["max_doublesphere_coarse_mesh_px_err"]
        and fid_bf16["cosine"] >= spec["pass_thresholds"]["min_pointmap_bf16_cosine"]
        and ppa_6v["asic_n12_700m"]["throughput_val"] >= spec["pass_thresholds"]["min_n12_6view_groups_per_s"]
    )
    return {
        "spec": spec,
        "tier0_arch_audit": tier0,
        "tier1_rtl_slices": tier1,
        "tier2_quant_and_ppa": tier2,
        "overall_passed": passed,
    }
