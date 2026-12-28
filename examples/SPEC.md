---
id: rrnpu-examples
type: module-design
title: RR-NPU End-User Reference Workflows, Perception/VLM Planners & Sealed Golden Demo
status: active
parent: rrnpu-root
depends-on: [rrnpu-compiler-sdk-architecture, rrnpu-runtime-architecture, rrnpu-rtl-sim]
covers: [examples/**]
tags: [examples, quickstart, offline-demo, raft, panoramic, gemma4]
---

# RR-NPU End-User Reference Workflows, Perception/VLM Planners & Sealed Golden Demo

## Responsibility

Provides end-user runnable reference workflows and sealed golden verification bundles under `examples/`:

- `examples/quickstart/`: PyTorch/ONNX model export, compilation to 64-byte Wire-ABI bundles, and bit-exact / cosine comparison against Verilator RTL (`compare_pytorch_vs_rtl.py`).
- `examples/offline_demo/`: Sealed 2-stage golden Wire-ABI v2 bundle (`bundle_manifest.json`, `chain_plan.json`, `stages/stage_000..001`, `SHA256SUMS`) enabling zero-download `rrnpu verify examples/offline_demo --strict` and mock execution checks.
- `examples/custom_op/`: Walkthrough for adding a frontend importer rule and parameterized 64-bit VPU microcode kernel.
- `examples/perception_raft_flow/`: Turnkey `run_raft_asic_plan.py` demonstrating 4 MB L2 tiled 4D correlation, `OP18` GridSample, `W8A16` ConvGRU, `OP19` 3x3 Unfold, and `graph_plan.bin` + 64B SQE generation.
- `examples/perception_pano_projection/`: Turnkey `run_pano_asic_plan.py` demonstrating `OP22` unified `NV12` -> phase-aligned `RGB8` spherical resampling (`Rime-360-JEPA`, 6-view `VGGT-Mobile`, standalone post-silicon `NV12` bring-up, and `DoubleSphere` `16x16` Coarse Control-Mesh lowering).
- `examples/vlm_gemma4_ple/`: Turnkey `run_gemma4_asic_plan.py` demonstrating `W4-g32` decode, `OP17` async PLE gather, Shared KV aliasing, and Core 1 power gating (`PD_CORE1`).

## Boundaries

- **In Scope**:
  - Self-contained user tutorials, runnable ASIC plan demonstration scripts, and the sealed `offline_demo` verification fixture.
- **Out of Scope**:
  - Core compiler passes (owned by `python/opennpu/`) and systematic 12-case 3-tier regression benchmarking (owned by `model_eval/`).

## Key Contracts & Invariants

- **Immutability of `examples/offline_demo/`**: `python/opennpu/bundle.py` (`bundles.verify`) hashes every file present under `examples/offline_demo/` against `examples/offline_demo/SHA256SUMS`. No extra files (including `SPEC.md` or temporary outputs) may ever be added inside `examples/offline_demo/` without regenerating the sealed bundle checksums.
- **Zero-Network Reproducibility**: All example scripts and `offline_demo` verification must run offline without external checkpoint downloads.

## Verification & Guardrails

- Continuously validated by `rrnpu verify examples/offline_demo --strict` in `.github/workflows/ci.yml` and `tests/release/test_pr_architecture_guard.py` (`test_scheme_a_dual_track_rrnpu_sdk_and_offline_bundle`).
