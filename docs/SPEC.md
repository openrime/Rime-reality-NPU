---
id: rrnpu-system-architecture
type: architecture-design
title: RR-NPU Cross-Stack System Architecture & Wire-ABI Specification
status: active
parent: rrnpu-root
references: [rrnpu-rtl-architecture, rrnpu-asic-physical, rrnpu-runtime-architecture, rrnpu-compiler-sdk-architecture, rrnpu-model-eval-architecture]
implements: [rrnpu-root]
covers: [docs/**]
tags: [architecture, wire-abi, scheme-a, documentation]
---

# RR-NPU Cross-Stack System Architecture & Wire-ABI Specification

## Responsibility

Owns the cross-stack architectural documentation (`docs/architecture.md`, `docs/compiler.md`, `docs/asic_implementation.md`, `docs/model_zoo.md`, `docs/simulation.md`, `docs/third_party_licenses.md`, and visual assets under `docs/images/`). Serves as the human-readable system architecture contract binding together the parameterized SystemVerilog RTL (`rtl/`), TSMC N12/N6 foundry flows (`asic/`), C11/C++17 firmware & zero-syscall HAL (`runtime/`), and dual-track Python compiler/verifier (`python/`).

## Boundaries

- **In Scope**:
  - Cross-layer ABI tables (64B Wire-ABI `0x4E315047`, 64B `graph_plan.bin` header `0x47525048`, 64B SQE / 32B CQE rings, 128-bit Hardware Command Queue descriptors, and 40-bit Seg-MMU addressing).
  - Subsystem topology diagrams, scalable profile matrices (`1x256` through `4x1024`), TSMC N12 vs. N6 PPA tables, target model zoo precision/throughput baselines, Verilator simulation instructions, and third-party weight/checkpoint license disclosures.
- **Out of Scope**:
  - Executable implementation logic (owned by `rtl/`, `asic/`, `runtime/`, and `python/`).
  - Automated per-case generated evaluation reports (emitted under `model_eval/cases/*/reports/`).

## Key Contracts & Invariants

- **Mandatory Document Presence & Completeness**: `architecture.md`, `compiler.md`, `model_zoo.md`, `asic_implementation.md`, and `simulation.md` must each exist under `docs/` and remain substantive (`> 500` bytes), enforced by `tests/release/test_docs_site.py` and `make docs`.
- **Cross-Stack Constant Consistency**: Opcode numbers (`OP2`, `OP4`, `OP5`, `OP17`, `OP18`, `OP19`, `OP20`, `OP21`, `OP22`, `OP32`..`OP35`), SRAM capacities (`2 x 1 MB` L1 + `4 MB` L2 = `6 MB` / `6291456 B`), and PPA figures documented in `docs/` must match `rtl/top/opennpu_asic_pkg.sv`, `python/opennpu/isa/asic_profiles.py`, `asic/tsmc_*/sram_macros_*.json`, and `benchmarks/receipts/asic_n12_n6_ppa_baseline.json`.
- **Cleanroom Hygiene**: Documentation must never embed local user home directory paths or GPL SPDX headers.

## Verification & Guardrails

- Verified continuously via `make docs` (`python3 -B tests/release/test_docs_site.py`) and `tests.release.test_cleanroom_hygiene`.
