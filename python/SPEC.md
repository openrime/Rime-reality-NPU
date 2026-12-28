---
id: rrnpu-compiler-sdk-architecture
type: architecture-design
title: RR-NPU Dual-Track Python Compiler, Symbolic Verifier & SDK Architecture
status: active
parent: rrnpu-root
depends-on: [rrnpu-rtl-architecture, rrnpu-runtime-architecture]
references: [rrnpu-system-architecture]
implements: [rrnpu-root]
covers: [pyproject.toml]
tags: [compiler, sdk, python, rrnpu, opennpu, symmem]
---

# RR-NPU Dual-Track Python Compiler, Symbolic Verifier & SDK Architecture

## Responsibility

Governs the Python compiler toolchain, formal symbolic memory verifier, board deployment orchestrator, and **Scheme-A Dual-Track SDK** packaged from `python/` via `pyproject.toml`. Exposes both the primary **`rrnpu`** brand namespace (`python/rrnpu/`, `rrnpu` CLI) and the 100% backward-compatible **`opennpu`** compiler/verifier engine (`python/opennpu/`, `opennpu` CLI).

## Boundaries

- **In Scope**:
  - PyTorch (`nn.Module`) and ONNX static graph import, SSA canonicalization, `GraphIR` quantization (`BF16`, `INT8`, `W8A16`, `W4-g32`), operator lowering (including ASIC `OP18`/`OP19`/`OP22`, L1 FlashAttention-2, RAFT L2 tiled correlation, Gemma 4 PLE async gather), single-result stage partitioning, 3-engine vector-clock scheduling, `graph_plan.bin` + 64B SQE autonomous plan export, and non-circular formal `symmem` verification.
- **Out of Scope**:
  - Native C11 MMIO/shared-memory transport implementation (owned by `runtime/`).
  - Case-by-case 3-tier PPA extrapolation harness and evaluation reports (owned by `model_eval/`).

## Key Contracts & Invariants

- **Zero-Model-Specialization Core Compilation**: Stage partitioning (`partitioner.py`) and general graph lowering (`lowering/graph.py`) operate strictly on static tensor shapes, data types, and hardware profile capacities without branching on model names or checkpoint identifiers.
- **Lazy Heavy-Framework Loading**: Importing `rrnpu` or `opennpu` and running `--dry-run` recipe plans or `verify` on existing bundles require only lightweight core dependencies (`numpy>=1.21`); `torch` and `onnx` load lazily only when compiling a model graph (`api.py`).
- **Scheme-A Dual-Track Aliasing**: Every `rrnpu_*` hardware profile (`rrnpu_1x256`, `rrnpu_1x1024`, `rrnpu_2x1024`, `rrnpu_n12_700m`, `rrnpu_n6_1ghz`, `rrnpu_4x1024`) resolves deterministically to its canonical `AsicHardwareProfile` alongside `asic_*` and legacy `opennpu_v1`/`zcu102` identifiers.
- **Mandatory Post-Compile Formal Verification**: Every compiled bundle or stage directory is verified through `symmem` and `bundles.verify` before publication to `--out`, guaranteeing zero out-of-bounds SRAM/DDR accesses, valid vector-clock synchronization, and 100% DDR output write coverage.

## Verification & Guardrails

- Smoke-tested via `rrnpu` and `opennpu` CLI entry points (`list-profiles`, `list-recipes`, `compile --dry-run`, `verify examples/offline_demo --strict`) and full `unittest discover -s tests -t . -v` in `.github/workflows/ci.yml`.
