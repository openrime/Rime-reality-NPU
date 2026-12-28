---
id: rrnpu-verification-suite
type: module-design
title: RR-NPU Full-Stack Unit, Integration & PR Architectural Guardrail Suite
status: active
parent: rrnpu-root
depends-on: [rrnpu-compiler-sdk-architecture, rrnpu-runtime-architecture, rrnpu-rtl-architecture, rrnpu-asic-physical, rrnpu-model-eval-architecture, rrnpu-release-provenance, rrnpu-benchmarks]
covers: [tests/__init__.py]
tags: [tests, ci, guardrails, cleanroom-hygiene, verification]
---

# RR-NPU Full-Stack Unit, Integration & PR Architectural Guardrail Suite

## Responsibility

Orchestrates the full-stack Python verification and PR guardrail test suites under `tests/`, organized into three specialized tiers:

- `tests/unit/`: Fast deterministic unit tests covering compiler semantics, tensor layouts/activations, ASIC perception/VLM lowering, `OP22` panoramic projection fidelity, board/resident runtime contracts, benchmark PPA ledgers, and the 12-case `model_eval` suite.
- `tests/integration/`: End-to-end compilation, stage partitioning, formal `symmem` verification, and mock/runner bundle execution tests.
- `tests/release/`: Cleanroom hygiene, 100% Apache-2.0 zero-GPL enforcement, `SOURCE_MANIFEST.json` SHA-256 binding, ASIC RTL synthesizability, `rrnpu_subsystem_top` 1:1 port parity, English-only `README.md`/`model_eval/**` checks, and TSMC N12/N6 documentation/SRAM manifest signoff gates.

## Boundaries

- **In Scope**:
  - Python `unittest` discovery tree (`python3 -B -m unittest discover -s tests -t . -v`).
- **Out of Scope**:
  - Native C11/C++17 test binaries (`runtime/hal/test_*.c`, `runtime/runner/test_*.c`, `runtime/llama_backend/test_*.c*`, owned by `runtime/`) and Verilator SystemVerilog testbenches (`rtl/sim/tb_*.sv`, owned by `rtl/sim/`).

## Key Contracts & Invariants

- **Bytecode-Clean Deterministic Execution**: All test runs execute under `PYTHONDONTWRITEBYTECODE=1` (`python3 -B`) so `__pycache__` and `.pyc` artifacts never pollute the working tree (`test_cleanroom_hygiene.py`).
- **Mandatory All-Green CI Gate**: `.github/workflows/ci.yml` blocks merges unless `tests.release.*`, `tests.unit.*`, and `tests.integration.*` all pass with zero failures.

## Verification & Guardrails

- Executed via `make test` and `.github/workflows/ci.yml` jobs `arch-hygiene-and-docs` and `compiler-verifier-and-model-eval`.
