"""End-to-end RAFT Optical Flow ASIC Compilation & Schedule Demonstration.

Shows how Rime-reality-NPU (`asic_n12_700m` & `asic_n6_1ghz`) lowers RAFT-Small (384x512, 8 iters):
  1. Tiles the ~18.9 MB 4-level 4D Correlation Pyramid into the 4 MB Shared L2 SRAM (0 DDR spill).
  2. Emits 64-byte `OP18` (`OP_DMA_GRIDSAMPLE`) descriptors for 9x9 dynamic bilinear lookups.
  3. Schedules `W8A16` ConvGRU gates (`16x64` PE geometry + VPU SFU `sigmoid/tanh`).
  4. Wraps the 8 refinement iterations in an autonomous on-chip Hardware Command Queue loop.
  5. Emits `OP19` (`OP_DMA_UNFOLD3X3`) for learned Convex 8x optical flow upsampling.
"""
from __future__ import annotations

import json

from opennpu.lowering.perception_vlm_asic import build_raft_tiled_correlation_and_gru_schedule


def main() -> None:
    for profile in ("asic_n12_700m", "asic_n6_1ghz"):
        plan = build_raft_tiled_correlation_and_gru_schedule(
            variant="raft_small",
            input_h=384,
            input_w=512,
            gru_iters=8,
            hw_profile=profile,
        )
        print(json.dumps({
            "profile": profile,
            "variant": plan.variant,
            "input_hw": plan.input_hw,
            "corr_hw": plan.corr_hw,
            "gru_iters": plan.gru_iters,
            "full_4d_corr_mb": round(plan.full_4d_corr_fp16_bytes / (1024 * 1024), 2),
            "l2_tile_mb": round(plan.tiled_l2_corr_bytes / (1024 * 1024), 2),
            "num_corr_tiles": plan.num_corr_tiles,
            "l2_fits_without_ddr_spill": plan.l2_fits_without_ddr_spill,
            "op18_gridsample_words": list(plan.gridsample_op18_payload[:8]),
            "op19_unfold3x3_words": list(plan.convex_unfold_op19_payload[:8]),
            "cmdq_loop_descriptors": plan.cmdq_loop_stream_hex,
            "autonomous_graph_plan_bytes": len(plan.autonomous_graph_plan_bytes),
            "zero_syscall_umq_sqe_64b_hex": plan.umq_sqe_64b_hex,
            "perf_estimate": plan.perf_estimate,
        }, indent=2))


if __name__ == "__main__":
    main()
