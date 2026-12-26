# Rime-reality-NPU (RR-NPU) Examples (`examples/`)

- [`quickstart/`](quickstart/README.md): Compile a custom PyTorch / ONNX module to verified 64-byte Wire-ABI instruction streams and compare against Verilator RTL.
- [`offline_demo/`](offline_demo/): Sealed 2-stage golden bundle for zero-hardware `opennpu verify --strict` and `--backend mock` validation.
- [`custom_op/`](custom_op/README.md): Guide to adding a custom operator and parameterized 64-bit VPU microcode kernel.
- [`perception_raft_flow/`](perception_raft_flow/README.md): **RAFT-Small / RAFT-Large** optical flow scheduling with 4 MB L2 tiled 4D Correlation, `OP18` 2D GridSample, `W8A16` ConvGRU, `OP19` $3 \times 3$ Convex Upsampling, and on-chip Hardware Command Queue loops.
- [`perception_pano_projection/`](perception_pano_projection/README.md): **Panoramic Projection Transformer (`OP22`)** scheduling unified `NV12` fisheye / $360^\circ$ ERP inputs through phase-aligned `RGB8` internal resampling into 4 MB Shared L2 (`Rime-360-JEPA` & 6-view `VGGT-Mobile`) plus dual-plane `NV12` LPDDR Display Engine / Post-Silicon Bring-Up writeback and `16x16` Coarse Control-Mesh lens extensibility (`DoubleSphere`).
- [`vlm_gemma4_ple/`](vlm_gemma4_ple/README.md): **Gemma 4 E2B (PLE + Shared KV)**, **Gemma-4B Dense VLM**, and **Gemma-1.5B** `W4-g32` scheduling with asynchronous `OP17` PLE prefetching and Core 1 Power Gating.
