# Panoramic Image / Video Projection & 360-Degree Perception (`examples/perception_pano_projection/`)

Demonstrates how **Rime-reality-NPU (`RR-NPU`)** schedules panoramic fisheye and $360^\circ$ equirectangular (`ERP`) vision pipelines (`Rime-360-JEPA` and `Rime-reality-view` 6-view 3D surround) using the hardware **Panoramic Projection Transformer (`OP22 = OP_DMA_PANO_PROJECT`)**:

1. **Unified External `NV12 (YUV420)` Input**:
   - Hardware `OP22` strictly consumes `NV12` (`BT.601` / `BT.709`) from LPDDR (`1.5 B/px`, saving $50\%$ input bandwidth vs. `RGB8`).
   - Static `RGB8` panoramic images are pre-converted upstream via `rgb8_to_nv12(...)`.
2. **Phase-Aligned `RGB8` Internal Resampling**:
   - Compensates MPEG-2/H.264 `NV12` chroma siting phase offsets at all 4 source bilinear corners via `YUV2RGB`, then performs `Q0.16` 4-tap bilinear resampling and dual-eye equatorial `smoothstep` seam blending purely in `RGB8` space.
3. **Dual-Branch Output (On-Chip NN + Display Engine / Post-Silicon Bring-Up `NV12` DDR Writeback)**:
   - **Branch 1 (`write_onchip=True`)**: Streams phase-aligned `RGB8` or fused ImageNet-normalized `INT8` / `Q8.8` directly into the 4 MB Shared L2 or Dual-Core L1.
   - **Branch 2 (`write_ddr_nv12=True`)**: Converts resampled `RGB8` via `RGB2YUV` with tile-local `2x2` chroma subsampling into dual-plane `NV12 (YUV420)` in LPDDR for Display Engine / VENC feed and post-silicon CRC-32 bring-up verification (`CQE.w[6]`).
4. **Model Extensibility (`DoubleSphere` via `16x16` Coarse Control-Mesh)**:
   - Compiles custom / post-silicon camera models (such as `DoubleSphere`) into a 2048-byte `16x16` `Q16.8` control mesh executed at line rate in `PANO_TGT_COARSE_MESH (3)` mode.

## Run

```bash
PYTHONPATH=python python3 -B examples/perception_pano_projection/run_pano_asic_plan.py
```
