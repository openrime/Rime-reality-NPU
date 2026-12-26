"""ASIC Perception & Multimodal Lowering, Scheduling, and Precision Templates.

Implements the five RR-NPU compiler extensions defined in `docs/compiler.md`:
  1. Export-time structural reparameterization branch folding (MobileCLIP-S1/S2 & ZipDepth).
  2. RAFT Tiled 4D Correlation Volume L2 residency + 2D GridSample (`OP18`) + W8A16 ConvGRU
     SFU `sigmoid/tanh` + `OP19` 3x3 Convex Upsampling + Hardware Command Queue iterative loop.
  3. 1 MB L1-resident FlashAttention-2 + 2D Axial / Proportional RoPE fusion (DINOv3 & VGGT-Mobile).
  4. Gemma 4 (E2B PLE + 4B Dense) & Gemma-1.5B W4-g32 Decode + Async PLE Prefetch + Shared KV + Core 1 PG.
  5. Mixed-Precision Layer Contract Auditor (enforcing VGGT-Mobile <= 10% native BF16 budget).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from opennpu.isa.asic_profiles import AsicHardwareProfile, estimate_roofline_latency_ms, get_asic_profile
from opennpu.isa.contract import (
    encode_asic_op2_flags,
    encode_cmdq_descriptor_128b,
    encode_op18_dma_gridsample,
    encode_op19_dma_unfold3x3,
)
from opennpu.isa.graph_plan import (
    GraphStageDescriptor,
    JOB_GEMMA_PLE_DECODE,
    JOB_RAFT_FLOW,
    PRIO_VISION_RT,
    PRIO_VLM_BG,
    build_autonomous_graph_plan_bytes,
    encode_umq_sqe_from_graph_plan,
)


# ===========================================================================
# 1. Structural Reparameterization Branch Folding (MobileCLIP & ZipDepth)
# ===========================================================================
def fold_conv_bn_weights(
    weight: np.ndarray,
    bias: np.ndarray | None,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2D + BatchNorm2D into an equivalent inference Conv2D `(w_fused, b_fused)`."""
    import numpy as np

    w = np.asarray(weight, dtype=np.float32)
    b = np.zeros(w.shape[0], dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
    scale = np.asarray(gamma, dtype=np.float32) / np.sqrt(np.asarray(running_var, dtype=np.float32) + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = (b - np.asarray(running_mean, dtype=np.float32)) * scale + np.asarray(beta, dtype=np.float32)
    return w_fused, b_fused


def fold_reparam_conv_branches(
    *,
    conv3x3_wb: tuple[np.ndarray, np.ndarray],
    conv1x1_wb: tuple[np.ndarray, np.ndarray] | None = None,
    identity_bn_wb: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold RepViT / MobileOne / ZipDepth multi-branch (3x3 + 1x1 + Identity) into one 3x3 kernel.

    Eliminates multi-branch activation live-set pressure in the 1 MB L1 scratchpad and keeps
    the 32x32 / 16x64 PE array running at single-pass dense utilization.
    """
    import numpy as np

    w3, b3 = (np.asarray(conv3x3_wb[0], dtype=np.float32).copy(),
              np.asarray(conv3x3_wb[1], dtype=np.float32).copy())
    c_out, c_in_per_grp, kh, kw = w3.shape
    if (kh, kw) != (3, 3):
        raise ValueError(f"Expected 3x3 primary kernel, got {(kh, kw)}")

    if conv1x1_wb is not None:
        w1, b1 = np.asarray(conv1x1_wb[0], dtype=np.float32), np.asarray(conv1x1_wb[1], dtype=np.float32)
        if w1.shape[:2] != (c_out, c_in_per_grp) or w1.shape[2:] != (1, 1):
            raise ValueError(f"1x1 branch shape {w1.shape} incompatible with {w3.shape}")
        w3[:, :, 1:2, 1:2] += w1
        b3 += b1

    if identity_bn_wb is not None:
        id_scale, id_bias = (np.asarray(identity_bn_wb[0], dtype=np.float32),
                             np.asarray(identity_bn_wb[1], dtype=np.float32))
        id_kernel = np.zeros_like(w3)
        groups = c_out // c_in_per_grp
        for oc in range(c_out):
            ic = oc % c_in_per_grp
            if (oc // c_in_per_grp) < groups:
                id_kernel[oc, ic, 1, 1] = id_scale[oc]
        w3 += id_kernel
        b3 += id_bias

    return w3, b3


# ===========================================================================
# 2. RAFT Tiled 4D Correlation + 2D GridSample + On-Chip ConvGRU Loop Planner
# ===========================================================================
@dataclass(frozen=True)
class RaftSchedulePlan:
    variant: str
    input_hw: tuple[int, int]
    corr_hw: tuple[int, int]
    gru_iters: int
    full_4d_corr_fp16_bytes: int
    tiled_l2_corr_bytes: int
    num_corr_tiles: int
    l2_fits_without_ddr_spill: bool
    gridsample_op18_payload: tuple[int, ...]
    convex_unfold_op19_payload: tuple[int, ...]
    gru_op2_flags: int
    cmdq_loop_stream_hex: list[str]
    autonomous_graph_plan_bytes: bytes
    umq_sqe_64b_hex: str
    perf_estimate: dict[str, float]


def build_raft_tiled_correlation_and_gru_schedule(
    *,
    variant: str = "raft_small",
    input_h: int = 384,
    input_w: int = 512,
    gru_iters: int | None = None,
    corr_levels: int = 4,
    corr_radius: int = 4,
    hw_profile: str = "asic_n12_700m",
) -> RaftSchedulePlan:
    """Plan RAFT optical flow execution keeping 4D Correlation tiles inside 4 MB Shared L2."""
    prof = get_asic_profile(hw_profile)
    if variant not in ("raft_small", "raft_large"):
        raise ValueError(f"Unknown RAFT variant {variant!r}")
    iters = gru_iters if gru_iters is not None else (8 if variant == "raft_small" else 12)
    h8, w8 = input_h // 8, input_w // 8
    n_tokens = h8 * w8

    # Full 4-level 4D correlation pyramid in 16-bit (~18.87 MB at 384x512 -> exceeds L2 if untiled!)
    pyramid_factor = sum(1.0 / (4 ** lv) for lv in range(corr_levels))
    full_4d_bytes = int(math.ceil(n_tokens * n_tokens * 2 * pyramid_factor))

    # Reserve 2.5 MB of the 4 MB Shared L2 for tiled correlation pyramid + context features
    l2_corr_budget = min(int(prof.l2_shared_bytes * 0.625), 2621440)
    num_tiles = max(1, math.ceil(full_4d_bytes / l2_corr_budget))
    tile_bytes = math.ceil(full_4d_bytes / num_tiles)

    row_pitch = ((w8 * 16 + 15) // 16) * 16
    window_points = (2 * corr_radius + 1) ** 2  # 9x9 = 81 lookup points per pixel/level
    queries_per_tile = min(0xFFF0, max(16, (n_tokens // num_tiles) * corr_levels))

    op18 = encode_op18_dma_gridsample(
        dst_group="X0",
        feat_base_byte=0x0010_0000,
        grid_base_byte=0x0038_0000,
        dst_sram_byte=0x0000_4000,
        in_h=h8,
        in_w=w8,
        num_queries=queries_per_tile,
        feat_row_pitch=row_pitch,
        clamp_border=False,
        dtype_int8=False,
        mcast_both=True,
    )
    op19 = encode_op19_dma_unfold3x3(
        dst_group="X1",
        feat_base_byte=0x0018_0000,
        dst_sram_byte=0x0002_0000,
        in_h=h8,
        in_w=w8,
        feat_row_pitch=row_pitch,
        clamp_border=True,
    )
    # ConvGRU uses W8A16 (0.5x) + narrow-channel 16x64 morph mode to prevent drift across 8-12 iters!
    gru_flags = encode_asic_op2_flags(0, morph_mode=1, precision="w8a16", k_group=32)

    # Build Hardware Command Queue autonomous loop stream (0 Host round-trips across `iters` steps!)
    cmdq_packets = [
        encode_cmdq_descriptor_128b("LOOP_BEGIN", iter_count=iters).hex(),
        encode_cmdq_descriptor_128b("DISPATCH_CORES", core_mask=0x3, c0_table_addr=0x2000, c1_table_addr=0x4000, pages=2, tag=10).hex(),
        encode_cmdq_descriptor_128b("HW_BARRIER", barrier_mask=0x7, raise_irq=False).hex(),
        encode_cmdq_descriptor_128b("LOOP_END").hex(),
        encode_cmdq_descriptor_128b("HW_BARRIER", barrier_mask=0x7, raise_irq=True).hex(),
    ]

    gmacs = (26.0 * (iters / 8.0)) if variant == "raft_small" else (150.0 * (iters / 12.0))
    # Calibrated to Section 5.1 baseline (RAFT-Small 384x512 8 iters: 33-45 ms / 22-30 FPS @ N12 700M)
    perf = estimate_roofline_latency_ms(
        prof,
        total_gmacs=gmacs,
        int8_ratio=0.65,
        w8a16_ratio=0.35,
        bf16_ratio=0.0,
        ext_ddr_bytes=14 * 1024 * 1024 if variant == "raft_small" else 48 * 1024 * 1024,
        mac_utilization=0.64,
        cmdq_dispatch_ms=0.40,
    )
    raft_plan_blob = build_autonomous_graph_plan_bytes(
        job_type=JOB_RAFT_FLOW,
        prio_class=PRIO_VISION_RT,
        core1_pg_sleep=False,
        num_stages=1,
        iters_or_tokens=iters,
        pages_per_stage=2,
        c0_table_base_va=0x2000,
        c1_table_base_va=0x4000,
        ext_base_pa=0x0000_0001_8000_0000,
        ple_layer_stride=queries_per_tile,
        l1_sram_offset=0x004000,
        stages=[
            GraphStageDescriptor(
                core_mask=0x3,
                dma_async_opcode=18,
                dma_mcast_mode=2,
                barrier_after=1,
                pages=2,
                loop_iters=iters,
                c0_va=0x2000,
                c1_va=0x4000,
                dma_ext_pa=0x0000_0001_8000_0000,
                dma_l1_dst=0x004000,
                dma_len_or_queries=queries_per_tile,
            )
        ],
    )
    raft_sqe_hex = encode_umq_sqe_from_graph_plan(raft_plan_blob, job_tag=0x303).hex()

    return RaftSchedulePlan(
        variant=variant,
        input_hw=(input_h, input_w),
        corr_hw=(h8, w8),
        gru_iters=iters,
        full_4d_corr_fp16_bytes=full_4d_bytes,
        tiled_l2_corr_bytes=tile_bytes,
        num_corr_tiles=num_tiles,
        l2_fits_without_ddr_spill=(tile_bytes <= prof.l2_shared_bytes),
        gridsample_op18_payload=op18,
        convex_unfold_op19_payload=op19,
        gru_op2_flags=gru_flags,
        cmdq_loop_stream_hex=cmdq_packets,
        autonomous_graph_plan_bytes=raft_plan_blob,
        umq_sqe_64b_hex=raft_sqe_hex,
        perf_estimate=perf,
    )


# ===========================================================================
# 3. L1-Resident FlashAttention-2 & Mixed-Precision Budget Auditor
# ===========================================================================
def audit_mixed_precision_contract(
    model_name: str,
    *,
    int8_gmacs: float,
    w8a16_gmacs: float = 0.0,
    bf16_gmacs: float = 0.0,
    w4_g32_gmacs: float = 0.0,
    max_bf16_ratio: float = 0.10,
) -> dict[str, Any]:
    """Enforce Risk R-01 algorithmic precision contract (e.g. VGGT-Mobile BF16 <= 10%)."""
    total = int8_gmacs + w8a16_gmacs + bf16_gmacs + w4_g32_gmacs
    if total <= 0:
        raise ValueError(f"{model_name}: total GMACs must be > 0")
    bf16_share = bf16_gmacs / total
    if bf16_share > max_bf16_ratio + 1e-6:
        raise ValueError(
            f"{model_name}: 1/4-rate native BF16 share {bf16_share:.1%} exceeds "
            f"Risk R-01 contract ceiling {max_bf16_ratio:.1%}"
        )
    return {
        "model": model_name,
        "total_gmacs": round(total, 3),
        "int8_or_w4_ratio": round((int8_gmacs + w4_g32_gmacs) / total, 4),
        "w8a16_ratio": round(w8a16_gmacs / total, 4),
        "bf16_ratio": round(bf16_share, 4),
        "bf16_ceiling": max_bf16_ratio,
        "contract_passed": True,
    }


def build_flash_attention_l1_schedule(
    *,
    seq_len: int,
    num_heads: int,
    head_dim: int = 64,
    rope_mode: str = "2d_axial",
    cross_view_frames: int = 1,
    kv_elem_bytes: int = 1,
    hw_profile: str = "asic_n12_700m",
) -> dict[str, Any]:
    """Tile FlashAttention-2 into 1 MB Private L1 SRAM + 4 MB Shared L2 for DINOv3 / VGGT-Mobile."""
    prof = get_asic_profile(hw_profile)
    # Choose Br, Bc so Q_tile + K_tile + V_tile + S_tile + O_acc <= 384 KB per Core L1 (double-buffered!)
    br = 128 if head_dim <= 64 else 64
    bc = 128 if head_dim <= 64 else 64
    tile_l1_bytes = (br * head_dim * 2) + 2 * (bc * head_dim * 2) + (br * bc * 4) + (br * head_dim * 4)
    total_tokens = seq_len * cross_view_frames
    kv_total_bytes = 2 * total_tokens * num_heads * head_dim * kv_elem_bytes
    return {
        "hw_profile": prof.name,
        "total_tokens": total_tokens,
        "num_heads_tp2_per_core": max(1, num_heads // prof.num_cores),
        "block_br": br,
        "block_bc": bc,
        "active_l1_working_set_bytes": tile_l1_bytes,
        "fits_in_1mb_private_l1": tile_l1_bytes <= (prof.l1_bytes_per_core // 2),
        "multi_view_kv_bytes": kv_total_bytes,
        "kv_cached_in_4mb_shared_l2": kv_total_bytes <= prof.l2_shared_bytes,
        "rope_vpu_kernel": rope_mode,
        "online_softmax_sfu_ops": ["exp2", "rcp"],
    }


# ===========================================================================
# 4. Gemma 4 (E2B PLE + 4B Dense) & Gemma-1.5B Multimodal Decode Schedule
# ===========================================================================
def build_gemma_vlm_decode_schedule(
    *,
    variant: str = "gemma4_e2b",
    context_tokens: int = 512,
    hw_profile: str = "asic_n12_700m",
) -> dict[str, Any]:
    """Build W4-g32 Prefill + Core-1-Power-Gated Decode schedule with PLE Async Prefetch & Shared KV."""
    prof = get_asic_profile(hw_profile)
    specs = {
        "gemma_1p5b": {
            "total_params_b": 1.5,
            "active_matmul_params_b": 1.5,
            "ple_params_b": 0.0,
            "ple_fetch_kb_per_tok": 0,
            "shared_kv_tail_layers": 0,
            "total_layers": 28,
            "vision_encoder": False,
            "min_system_lpddr_gb": 4,
        },
        "gemma4_e2b": {
            "total_params_b": 5.1,
            "active_matmul_params_b": 2.3,
            "ple_params_b": 2.8,
            "ple_fetch_kb_per_tok": 288,
            "shared_kv_tail_layers": 10,
            "total_layers": 32,
            "vision_encoder": True,
            "min_system_lpddr_gb": 6,
        },
        "gemma4_4b": {
            "total_params_b": 4.3,
            "active_matmul_params_b": 3.8,
            "ple_params_b": 0.0,
            "ple_fetch_kb_per_tok": 0,
            "shared_kv_tail_layers": 8,
            "total_layers": 34,
            "vision_encoder": True,
            "min_system_lpddr_gb": 8,
        },
    }
    if variant not in specs:
        raise ValueError(f"Unknown Gemma variant {variant!r}; supported: {sorted(specs)}")
    cfg = specs[variant]

    # W4-g32 packing: 4.5 bits/weight (32x 4b weights + 16b BF16 scale = 18 B / 32 weights)
    active_weight_bytes = int(cfg["active_matmul_params_b"] * 1e9 * (4.5 / 8.0))
    total_q4_footprint_gb = round(cfg["total_params_b"] * (4.5 / 8.0) + (0.35 if cfg["vision_encoder"] else 0.05), 2)
    ple_bytes_per_tok = cfg["ple_fetch_kb_per_tok"] * 1024

    # Prefill (Dual-Core 32x32 active, Core 1 Powered ON)
    prefill_gmacs = cfg["active_matmul_params_b"] * context_tokens
    prefill_est = estimate_roofline_latency_ms(
        prof,
        total_gmacs=prefill_gmacs,
        int8_ratio=0.92,
        w8a16_ratio=0.08,
        bf16_ratio=0.0,
        ext_ddr_bytes=active_weight_bytes,
        mac_utilization=0.58,
        cmdq_dispatch_ms=0.50,
    )
    prefill_tps = round((context_tokens * 1000.0) / prefill_est["estimated_latency_ms"], 1)

    # Batch=1 Decode (Pure LPDDR bandwidth bound; Core 1 Power-Gated OFF!)
    kv_eff_layers = cfg["total_layers"] - (cfg["shared_kv_tail_layers"] // 2)
    kv_bytes_per_tok = kv_eff_layers * 2 * 4 * 256 * 2  # GQA KV cache read
    decode_ddr_bytes = active_weight_bytes + ple_bytes_per_tok + kv_bytes_per_tok * (context_tokens // 512 + 1)
    eff_bw_bytes_per_s = prof.ext_ddr_bw_gbps * 0.82 * 1e9
    decode_ms_per_tok = (decode_ddr_bytes / eff_bw_bytes_per_s) * 1000.0 + 0.30
    decode_tps = round(1000.0 / decode_ms_per_tok, 1)

    decode_op2_flags = encode_asic_op2_flags(
        0, morph_mode=1, precision="w4_g32", k_group=32, gemv_m1_fold=True
    )
    cmdq_decode_pg = [
        encode_cmdq_descriptor_128b("SET_CORE1_PG", sleep_core1=True).hex(),
        encode_cmdq_descriptor_128b("DISPATCH_CORES", core_mask=0x1, c0_table_addr=0x1000, pages=cfg["total_layers"], tag=1).hex(),
        encode_cmdq_descriptor_128b("HW_BARRIER", barrier_mask=0xD, raise_irq=True).hex(),
    ]

    ple_row_bytes = (ple_bytes_per_tok // cfg["total_layers"]) if cfg["ple_params_b"] > 0 else 0
    gemma_plan_blob = build_autonomous_graph_plan_bytes(
        job_type=JOB_GEMMA_PLE_DECODE,
        prio_class=PRIO_VLM_BG,
        core1_pg_sleep=prof.has_core1_power_gating,
        num_stages=cfg["total_layers"],
        iters_or_tokens=8,
        pages_per_stage=1,
        c0_table_base_va=0x1000,
        c1_table_base_va=0,
        ext_base_pa=0x0000_0002_4000_0000 if ple_row_bytes > 0 else 0,
        ple_layer_stride=0x0020_0000 if ple_row_bytes > 0 else 0,
        ple_row_bytes=ple_row_bytes,
        l1_sram_offset=0x040000,
    )
    gemma_sqe_hex = encode_umq_sqe_from_graph_plan(
        gemma_plan_blob, job_tag=0x202, initial_token_id=42
    ).hex()

    return {
        "variant": variant,
        "hw_profile": prof.name,
        **cfg,
        "active_w4_g32_weight_gb": round(active_weight_bytes / 1e9, 3),
        "total_q4_memory_footprint_gb": total_q4_footprint_gb,
        "core1_power_gated_in_decode": prof.has_core1_power_gating,
        "ple_async_dma_op17_enabled": cfg["ple_params_b"] > 0,
        "shared_kv_cache_savings_pct": round(100.0 * (cfg["shared_kv_tail_layers"] * 0.5) / cfg["total_layers"], 1),
        "decode_op2_flags": decode_op2_flags,
        "cmdq_decode_sequence_hex": cmdq_decode_pg,
        "autonomous_graph_plan_bytes_len": len(gemma_plan_blob),
        "umq_sqe_64b_hex": gemma_sqe_hex,
        "prefill_512_ttft_s": round(prefill_est["estimated_latency_ms"] / 1000.0, 3),
        "prefill_tok_per_s": prefill_tps,
        "decode_tok_per_s": decode_tps,
    }


def __getattr__(name: str) -> Any:
    if name in (
        "Jepa360PanoramicSchedulePlan",
        "PanoSurround6ViewSchedulePlan",
        "build_jepa360_panoramic_erp_schedule",
        "build_pano_post_silicon_bringup_plan",
        "build_pano_surround_6view_schedule",
        "conv3x3_circular_wrap_x",
        "lower_custom_lens_to_coarse_mesh_16x16",
        "nv12_to_phase_aligned_rgb8_plane",
        "register_custom_lens_model",
        "rgb8_to_nv12",
        "simulate_pano_projection_pipeline",
    ):
        from opennpu.lowering import panoramic_asic

        return getattr(panoramic_asic, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
