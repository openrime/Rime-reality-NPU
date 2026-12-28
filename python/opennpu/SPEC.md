---
id: rrnpu-python-opennpu
type: module-design
title: OpenNPU Core Compiler API, CLI, Bundle Packaging & Dispatch Orchestrator
status: active
parent: rrnpu-compiler-sdk-architecture
depends-on: [rrnpu-opennpu-frontend, rrnpu-opennpu-ir, rrnpu-opennpu-isa, rrnpu-opennpu-lowering, rrnpu-opennpu-scheduler, rrnpu-opennpu-verifier, rrnpu-opennpu-recipes, rrnpu-opennpu-board]
implements: [rrnpu-compiler-sdk-architecture]
covers: [python/opennpu/*.py]
tags: [python, opennpu, compiler-api, bundle, manifest]
---

# OpenNPU Core Compiler API, CLI, Bundle Packaging & Dispatch Orchestrator

## Responsibility

Owns the top-level **OpenNPU Core Compiler API, CLI, Bundle Packager, Manifest Verifier, and Mock/Hardware Dispatch Orchestrator** (`python/opennpu/*.py`):

- `api.py`: Public `compile_model`, `verify_bundle`, and `run_bundle` functions enforcing strict argument validation, atomic temporary-directory builds (`.opennpu-build-*` -> `os.replace`), and mandatory post-build formal `symmem` + `SHA256SUMS` bundle verification.
- `cli.py` & `__main__.py`: Command-line interface (`opennpu` / `python -m opennpu`) exposing `compile`, `verify`, `run`, `list-profiles`, `list-recipes`, `op-matrix`, and `fetch`.
- `bundle.py` & `manifest.py`: Multi-stage bundle packaging (`bundle_manifest.json`, `chain_plan.json` vs. repack `run_<stage_id>.json`, `SHA256SUMS`), symlink/traversal hygiene checks, and stage output unpacking.
- `dispatch.py` & `mock.py`: Host execution dispatchers driving native C11 runners (`opennpu-run`, `opennpu-chain`), Verilator RTL simulators (`--rtl`), or deterministic mock backends (`--backend mock`).

## Boundaries

- **In Scope**:
  - Top-level Python orchestration across `frontend`, `ir`, `isa`, `lowering`, `scheduler`, `verifier`, `recipes`, and `board`.
- **Out of Scope**:
  - Individual operator lowering rules (`python/opennpu/lowering/`), ISA bit-packing (`python/opennpu/isa/`), and sparse symbolic memory tracking (`python/opennpu/verifier/`).

## Key Contracts & Invariants

- **Atomic Fail-Closed Bundle Emission**: `compile_model` builds inside a temporary sibling directory and runs full `bundles.verify` (which invokes `symmem` on every stage and checks `compiler_imports == 0`, `non_circular == True`, `sram_bounds_ok == True`, `output_ddr_100pct_written == True`) before atomically moving the directory to `out`. Failed compilations never leave partial output directories.
- **Symlink & Path-Traversal Rejection**: `manifest.py` and `bundle.py` strictly reject symlinked `bundle_manifest.json`, `SHA256SUMS`, or out-of-tree stage paths.

## Verification & Guardrails

- Verified by `tests/integration/test_end_to_end.py`, `tests/unit/test_compiler_semantics.py`, and `rrnpu verify examples/offline_demo --strict`.
