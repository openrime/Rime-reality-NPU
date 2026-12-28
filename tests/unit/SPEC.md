---
id: rrnpu-tests-unit
type: submodule-design
title: RR-NPU Compiler Semantics, Perception/Pano/VLM Lowering & Board Unit Tests
status: active
parent: rrnpu-verification-suite
depends-on: [rrnpu-python-rrnpu, rrnpu-opennpu-lowering, rrnpu-opennpu-verifier, rrnpu-model-eval-harness, rrnpu-benchmarks]
covers: [tests/unit/**]
tags: [tests, unit-tests, compiler-semantics, panoramic, model-eval]
---

# RR-NPU Compiler Semantics, Perception/Pano/VLM Lowering & Board Unit Tests

## Responsibility

Owns the deterministic fast unit test modules under `tests/unit/`:

- `test_compiler_semantics.py`: Validates ONNX/PyTorch frontend import, SSA partitioning, 3-engine scheduling, and fail-closed `symmem` error codes on malformed programs.
- `test_layout_and_activations.py`: Verifies `BF16` striped matrix layouts, `INT8`/`W4-g32` quantization packing, VPU PWL activation/SFU 0-ULP numeric boundaries (including optional live `OPENNPU_SIM` Verilator cross-checks).
- `test_asic_perception_vlm.py`: Verifies scalable `asic_*` / `rrnpu_*` profiles, Reparam branch folding, RAFT L2 tiled correlation + `OP18`/`OP19` + CmdQueue loops, 1 MB L1 FlashAttention-2, VGGT-Mobile `BF16 <= 10%` auditor, Gemma 4 `OP17` PLE + `PD_CORE1` schedules, `graph_plan.bin` + 64B SQE codecs, and `symmem` legacy-profile isolation.
- `test_pano_projection_asic.py`: Verifies `OP22` unified `NV12` input enforcement, 2D chroma phase alignment PSNR gain (`> 3 dB` over naive subsampled interpolation), dual-eye `smoothstep` seam blending, `UnifiedSphere` (`dewarp`..`little_planet`), `DoubleSphere` `16x16` Coarse Control-Mesh lowering, cross-stack IEEE 802.3 CRC-32 parity (Python vs. C11 UMQ/RV32 FW), and `symmem` fail-closed checks (`ILLEGAL_PANO_SRC_FMT`, `UNLOWERED_PANO_EXT_LENS`, `PANO_DDR_ALIAS`).
- `test_board_and_resident.py`: Verifies multi-stage `chain_plan.json` patching, resident worker protocols, DMA sync discipline, and Seg-MMU stage handoff.
- `test_benchmarks.py`: Audits `benchmarks/receipts/asic_n12_n6_ppa_baseline.json` TSMC N12/N6 PPA invariants and target model zoo coverage.
- `test_model_eval_suite.py`: Runs all 12 `model_eval` cases across Tier-0, Tier-1, and Tier-2 and verifies Markdown report generation.

## Boundaries

- **In Scope**:
  - Subsystem-isolated Python `unittest` suites with zero network access and sub-minute execution.
- **Out of Scope**:
  - Full multi-stage temporary CLI bundle compilation/execution flows (`tests/integration/`) and repository hygiene/manifest guards (`tests/release/`).

## Key Contracts & Invariants

- **Offline Determinism**: All unit tests use fixed random seeds or deterministic synthetic tensors and never access external networks or modify tracked repository files.

## Verification & Guardrails

- Executed via `python3 -B -m unittest discover -s tests/unit -t . -v` inside `make test` and `.github/workflows/ci.yml`.
