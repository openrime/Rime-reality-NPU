---
id: rrnpu-rtl-dma
type: module-design
title: RR-NPU Unified AXI4 DMA, 2D GridSample/Unfold (OP18/19), PLE Gather (OP17) & Panoramic Projector (OP22)
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-memory]
references: [rrnpu-opennpu-isa, rrnpu-opennpu-lowering]
implements: [rrnpu-rtl-architecture]
covers: [rtl/dma/**]
tags: [rtl, dma, axi4, gridsample, unfold, panoramic-op22, nv12]
---

# RR-NPU Unified AXI4 DMA, 2D GridSample/Unfold (OP18/19), PLE Gather (OP17) & Panoramic Projector (OP22)

## Responsibility

Implements the unified SoC AXI4 DMA transport and in-flight spatial/panoramic perception hardware engines under `rtl/dma/`:

- `opennpu_axi4_unified_dma.sv`, `opennpu_dma.sv`, `opennpu_axi_read_stream.sv`, `opennpu_axi_write_stream.sv`, `opennpu_burst_load.sv`, `opennpu_strided_load.sv`, `opennpu_strided_store.sv`, `opennpu_store.sv`, `opennpu_dma_rows.sv`: Converge legacy multi-port FPGA streams into a unified `128/256-bit` AXI4 Master supporting 4D sliding-window loads (`opennpu_window_ctrl.sv`), hardware 1D/2D micro-loop expansion (`opennpu_micro_loop_sequencer.sv`), and attention KV packing (`opennpu_attention_pack.sv`).
- `opennpu_indexed_load.sv` (`OP17` `OP_DMA_INDEXED_ROW`): Asynchronous indirect row gather supporting sparse MoE routing and **Gemma 4 E2B Per-Layer Embedding (PLE)** table prefetches from 40-bit LPDDR into Core 0 L1 ping-pong scratchpads.
- `opennpu_gridsample_2d.sv` (`OP18` `OP_DMA_GRIDSAMPLE` & `OP19` `OP_DMA_UNFOLD3X3`): 4-way associative 128-bit line-cached 2D bilinear gather (`OP18` for RAFT 4D correlation & ZipDepth upsampling) and spatial $3 \times 3$ unfold (`OP19` for RAFT Convex $8\times$ upsampling), both supporting periodic horizontal longitude wrapping (`Wrap-X`) across $\pm 180^\circ$ panoramic `ERP` seams.
- `opennpu_pano_proj_2d.sv` (`OP22` `OP_DMA_PANO_PROJECT`): **Panoramic Projection Transformer** integrating a 16 KB (`512 x 256b`) Zero-TDP Single-Port 2D Tile Cache, 64-bit overflow-free ray & calibrated lens engine (`ERP`, `Equidistant`, `Mei`, `PinholeRadTan`, 13-param `OmniRadtanPro`, plus `2048 B` `16x16` `Q16.8` `CoarseMesh` extensibility + SO(3) `Q2.14` IMU stabilization), 2D `NV12` chroma phase alignment (horizontal 0.5-px + vertical `[3,1]/4`) -> 4-corner `YUV2RGB` -> `Q0.16` 4-tap `RGB8` bilinear resampling + dual-eye equatorial `smoothstep` seam blend, streaming dual branches to on-chip L2/L1 (`RGB8` / `NORM_INT8` / `NORM_Q88`) and LPDDR dual-plane `NV12` (`RGB2YUV` + `2x2` UV box average + `16x16` macro-tile IEEE 802.3 CRC-32 signature).

## Boundaries

- **In Scope**:
  - AXI4 master burst generation, 2D spatial/spherical resampling pipelines (`OP17`, `OP18`, `OP19`, `OP22`), and DMA-to-Crossbar/L1/L2 streaming interfaces.
- **Out of Scope**:
  - 40-bit virtual-to-physical segment translation tables (`rtl/memory/opennpu_seg_mmu.sv`) and compiler-side `DoubleSphere`-to-`16x16` control-mesh fitting (`python/opennpu/lowering/panoramic_asic.py`).

## Key Contracts & Invariants

- **Strict Unified `NV12` External Input on `OP22`**: `opennpu_pano_proj_2d.sv` accepts exclusively `PANO_FMT_NV12_BT601 (0)` or `PANO_FMT_NV12_BT709 (1)` external inputs; any other source format encoding fails closed (`ERR_BAD_PLAN`) identically across RTL, RV32 firmware, and `symmem`.
- **Phase-Aligned `RGB8` Resampling Prior to Bilinear Weighting**: `OP22` must reconstruct co-sited `RGB8` at all four integer corners before `Q0.16` bilinear interpolation to prevent subsampled `NV12` chroma phase fringing (`> 3 dB` PSNR advantage on high-frequency color edges).
- **Bit-Exact Cross-Stack CRC-32**: The `16x16` macro-tile `RGB8` IEEE 802.3 CRC-32 emitted into `CQE.w[6]` must match bit-for-bit across `opennpu_pano_proj_2d.sv`, `runtime/hal/opennpu_umq.c`, and `python/opennpu/lowering/panoramic_asic.py`.

## Verification & Guardrails

- Verified by `make asic-lint asic-sim`, `tests/unit/test_pano_projection_asic.py`, `tests/unit/test_asic_perception_vlm.py`, and `model_eval/cases/{raft_optical_flow,jepa360_panoramic_erp,pano_surround_6view}/`.
