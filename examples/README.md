# Rime-reality-NPU (RR-NPU) Examples (`examples/`)

- [`quickstart/`](quickstart/README.md): Compile a custom PyTorch / ONNX module to verified 64-byte Wire-ABI instruction streams and compare against Verilator RTL.
- [`offline_demo/`](offline_demo/): Sealed 2-stage golden bundle for zero-hardware `opennpu verify --strict` and `--backend mock` validation.
- [`custom_op/`](custom_op/README.md): Guide to adding a custom operator and parameterized 64-bit VPU microcode kernel.
- [`perception_raft_flow/`](perception_raft_flow/README.md): **RAFT-Small / RAFT-Large** optical flow scheduling with 4 MB L2 tiled 4D Correlation, `OP18` 2D GridSample, `W8A16` ConvGRU, `OP19` $3 \times 3$ Convex Upsampling, and on-chip Hardware Command Queue loops.
- [`vlm_gemma4_ple/`](vlm_gemma4_ple/README.md): **Gemma 4 E2B (PLE + Shared KV)**, **Gemma-4B Dense VLM**, and **Gemma-1.5B** `W4-g32` scheduling with asynchronous `OP17` PLE prefetching and Core 1 Power Gating.
