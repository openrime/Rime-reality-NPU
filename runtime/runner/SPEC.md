---
id: rrnpu-runtime-runner
type: module-design
title: RR-NPU Single-Stage, Multi-Stage Chain & Resident Execution Runners
status: active
parent: rrnpu-runtime-architecture
depends-on: [rrnpu-runtime-hal]
references: [rrnpu-opennpu-board]
implements: [rrnpu-runtime-architecture]
covers: [runtime/runner/**]
tags: [runtime, runner, chain, resident, receipts]
---

# RR-NPU Single-Stage, Multi-Stage Chain & Resident Execution Runners

## Responsibility

Implements the host C11 single-stage, multi-stage chain, and resident worker execution binaries and library routines under `runtime/runner/`:

- `opennpu_runner.h` & `opennpu_runner.c`: Core stage execution driver managing Segment MMU slot binding (`OPENNPU_MEM_BACKEND_DRIVER`) or legacy flat CMA (`OPENNPU_MEM_BACKEND_UDMABUF`), cycle/fetch-byte counter reads, `hwmon` power sampling, and SHA-256 output digest receipt emission.
- `opennpu_run.c` (`runtime/build/opennpu-run`): CLI runner executing single-stage Program v2 packages against board UIO/DMA or deterministic host mock transport.
- `opennpu_chain.c` (`runtime/build/opennpu-chain`) & `resident.inc`: Multi-stage resident chain executor consuming `chain_plan.json`, retaining active Segment MMU context tables across dispatches, applying zero-reinterpretation byte-copy inter-stage patches (`from_stage`), and streaming persistent resident worker requests.
- `test_opennpu_runner.c`: C11 unit tests validating stage execution, inter-stage patching, fault propagation, and receipt integrity.

## Boundaries

- **In Scope**:
  - Stage binary loading, inter-stage byte-patch execution (`chain_plan.json`), resident worker request loop, and JSON execution receipt generation.
- **Out of Scope**:
  - Low-level register/ring primitives (`runtime/hal/`) and Python-side `chain_plan.json` construction (`python/opennpu/bundle.py`).

## Key Contracts & Invariants

- **Zero Implicit Type Reinterpretation**: Native `from_stage` patching in `opennpu_chain.c` is strictly a verified byte copy; incompatible `FP32 <-> BF16` or spatial layout conversions must be split into separate `run_<stage_id>.json` dispatches by `python/opennpu/bundle.py`.
- **Manifest SHA-256 Pinning**: `opennpu_chain.c`, `opennpu_run.c`, `opennpu_runner.c`, `opennpu_runner.h`, and `resident.inc` are all pinned in `CHAIN_SOURCES` and `release/SOURCE_MANIFEST.json`.

## Verification & Guardrails

- Verified by `make build`, `make -C runtime test` (`test_opennpu_runner`), and `tests/unit/test_board_and_resident.py`.
