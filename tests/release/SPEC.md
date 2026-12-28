---
id: rrnpu-tests-release
type: submodule-design
title: RR-NPU Cleanroom Hygiene, Zero-GPL, Synthesizability & PR Architecture Guardrails
status: active
parent: rrnpu-verification-suite
depends-on: [rrnpu-release-provenance, rrnpu-asic-physical, rrnpu-rtl-top, rrnpu-python-rrnpu, rrnpu-model-eval-architecture]
covers: [tests/release/**]
tags: [tests, pr-guard, cleanroom-hygiene, zero-gpl, synthesizability]
---

# RR-NPU Cleanroom Hygiene, Zero-GPL, Synthesizability & PR Architecture Guardrails

## Responsibility

Enforces the repository-wide **Cleanroom Hygiene, 100% Apache-2.0 Zero-GPL, Cryptographic Source Manifest, RTL Synthesizability, Dual-Track Parity, and TSMC N12/N6 Documentation/Signoff Guardrails** under `tests/release/`:

- `test_cleanroom_hygiene.py`: Verifies presence of `release/SOURCE_MANIFEST.json`, absence of forbidden root clutter (`papers`, `PROVENANCE_MANIFEST*`, root `SHA256SUMS`), zero embedded host user-home directory paths across all tracked files, zero internal codenames in `benchmarks/receipts/`, zero `__pycache__` or stray binaries (`.pyc`, `.o`, `.ko`, `.so`, `.a`), absence of `runtime/driver` and GPL license files, and zero GPL SPDX headers outside `tests/`.
- `test_pr_architecture_guard.py`: Enforces (1) SHA-256 parity between `release/SOURCE_MANIFEST.json`, on-disk files, and `CHAIN_SOURCES`, (2) zero FPGA primitives (`MMCME4*`, `BUFGCE_DIV`, `use_dsp`, `ram_style`, `rom_style`, `X_INTERFACE_INFO`) or `$readmemh` and balanced `module`/`package` blocks across all `>= 60` synthesizable RTL files, (3) 1:1 port parity (`>= 70` ports) between `rrnpu_subsystem_top.sv` and `opennpu_subsystem_top.sv`, (4) 100% English prose in `README.md` and `model_eval/**` plus exactly 12 non-numbered `model_eval/cases/*` directories, and (5) Scheme-A `rrnpu` SDK profile aliasing, dry-run compilation, and strict `examples/offline_demo` verification.
- `test_docs_site.py`: Verifies all 5 required architecture/compiler/model-zoo/ASIC/simulation docs in `docs/` (`> 500` bytes) and all 10 required TSMC N12/N6 Tcl, SDC, UPF, DFT, SpyGlass, LEC, and Zero-TDP `6291456`-byte SRAM JSON artifacts in `asic/`.

## Boundaries

- **In Scope**:
  - Fast (`< 5 s`), zero-external-dependency repository invariant and PR branch-protection checks executed first in CI (`arch-hygiene-and-docs`).
- **Out of Scope**:
  - Long-running Verilator RTL builds (`rtl/sim/`) and multi-case numerical sweeps (`model_eval/`).

## Key Contracts & Invariants

- **Never Weaken Release Guardrails**: No guardrail assertion in `tests/release/` may be deleted, skipped, or relaxed to mask a manifest, license, synthesizability, or cleanroom violation.

## Verification & Guardrails

- Executed on every PR via `make docs`, `make test`, and `.github/workflows/ci.yml` (`arch-hygiene-and-docs`).
