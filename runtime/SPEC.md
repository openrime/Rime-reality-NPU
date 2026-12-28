---
id: rrnpu-runtime-architecture
type: architecture-design
title: RR-NPU Pure Apache-2.0 C11/C++17 Firmware, Zero-Syscall HAL & Runtime Architecture
status: active
parent: rrnpu-root
depends-on: [rrnpu-rtl-architecture]
references: [rrnpu-system-architecture, rrnpu-release-provenance]
implements: [rrnpu-root]
covers: [runtime/Makefile]
tags: [runtime, c11, cpp17, rv32imc, sqcq-doorbell, apache-2.0]
---

# RR-NPU Pure Apache-2.0 C11/C++17 Firmware, Zero-Syscall HAL & Runtime Architecture

## Responsibility

Governs the **100% pure `Apache-2.0` C11/C++17 on-chip firmware and host user-space runtime stack** (`runtime/`). Provides the shared binary wire contract between host and on-chip RV32IMC scheduler (`runtime/firmware/`), lock-free user-mode SQ/CQ doorbell & pluggable physical memory allocator (`runtime/hal/`), single-stage and multi-stage chain/resident execution runners (`runtime/runner/`), and the standalone/upstream-compatible GGML v3 W4-g32 backend (`runtime/llama_backend/`).

## Boundaries

- **In Scope**:
  - `runtime/Makefile` build orchestration producing `libopennpu_hal.a`, runner binaries (`opennpu-run`, `opennpu-chain`), GGML backend binaries, and C11/C++17 self-test executables.
  - Deterministic in-process mock execution models for both legacy CSR/Seg-MMU dispatch and autonomous RV32IMC SQ/CQ doorbell + `OP22` panoramic projection verification.
- **Out of Scope**:
  - Kernel-space device drivers (`runtime/driver/` is explicitly prohibited to guarantee zero `GPL-2.0` contamination).
  - Model graph compilation, static tiling, and symbolic memory verification (owned by `python/`).

## Key Contracts & Invariants

- **100% Apache-2.0 / Zero-GPL Guarantee**: `runtime/driver` must never exist, and every file under `runtime/` is strictly licensed under `Apache-2.0` (`tests/release/test_cleanroom_hygiene.py`).
- **Dual-Compiler Strict Cleanliness**: All C11 sources and public headers (including `runtime/hal/rrnpu_umq.h`) must compile with zero warnings under both GCC and Clang (`-std=c11 -Wall -Wextra -Werror -pedantic`), and C++17 consumers (`test_cpp17_consumer.cpp`) must link cleanly (`ci.yml`).
- **Cryptographic Source Manifest Binding**: Every runtime source/header listed in `CHAIN_SOURCES` (`python/opennpu/board/contract.py`) and `release/SOURCE_MANIFEST.json` is SHA-256 pinned; any edit to a tracked runtime file requires synchronized manifest updating (`tests/release/test_pr_architecture_guard.py`).

## Verification & Guardrails

- `make build` & `make -C runtime test`: Builds and executes all HAL, allocator, Command Queue, UMQ doorbell, runner, and GGML C11/C++17 unit tests under GCC and Clang.
- `tests/release/test_pr_architecture_guard.py`: Enforces SHA-256 parity against `release/SOURCE_MANIFEST.json`.
