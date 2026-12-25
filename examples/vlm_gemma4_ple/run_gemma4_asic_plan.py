"""Gemma 4 (E2B PLE & 4B Dense VLM) + Gemma-1.5B ASIC Scheduling Demonstration.

Demonstrates:
  - W4-g32 (`1x64x16K` / `M=1` Vector-Fold) weight-only online dequantization.
  - Asynchronous Host/DMA `OP17` Per-Layer Embedding (PLE) prefetching for Gemma 4 E2B
    (5.1B total params, only 2.3B active matmul params -> 17-22 tok/s @ 32 GB/s LPDDR).
  - Tail-layer Shared KV Cache & Core 1 Power-Gating (`PD_CORE1` OFF) during Batch=1 Decode.
  - Compatibility with ~4B Dense Multimodal VLM (`gemma4_4b` / `gemma_4b_w4`).
"""
from __future__ import annotations

import json

from opennpu.lowering.perception_vlm_asic import build_gemma_vlm_decode_schedule


def main() -> None:
    for variant in ("gemma4_e2b", "gemma4_4b", "gemma_1p5b"):
        report = build_gemma_vlm_decode_schedule(
            variant=variant,
            context_tokens=512,
            hw_profile="asic_n12_700m",
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
