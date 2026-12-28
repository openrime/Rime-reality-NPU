---
id: rrnpu-python-rrnpu
type: module-design
title: RR-NPU Primary Brand Python SDK & CLI Namespace (Scheme-A Dual-Track)
status: active
parent: rrnpu-compiler-sdk-architecture
depends-on: [rrnpu-python-opennpu, rrnpu-opennpu-isa, rrnpu-opennpu-verifier]
implements: [rrnpu-compiler-sdk-architecture]
covers: [python/rrnpu/**]
tags: [python, rrnpu, sdk, cli, dual-track]
---

# RR-NPU Primary Brand Python SDK & CLI Namespace (Scheme-A Dual-Track)

## Responsibility

Implements the primary **`rrnpu` Brand Python SDK and CLI Entry Point** (`python/rrnpu/__init__.py`, `python/rrnpu/cli.py`) under **Scheme-A Dual-Track Architecture**:

- Exposes `import rrnpu` as the flagship SDK namespace re-exporting `compile_model`, `verify_bundle`, `run_bundle`, `ASIC_PROFILES`, `RRNPU_PROFILE_ALIASES`, `AsicHardwareProfile`, `get_asic_profile`, `is_asic_profile`, `build_autonomous_graph_plan_bytes`, `parse_autonomous_graph_plan_bytes`, `encode_umq_sqe_from_graph_plan`, `encode_pano_umq_sqe`, `isa`, and `verifier`, while lazily forwarding `rrnpu.{lowering,recipes,frontend,scheduler}` to `opennpu.*`.
- Exposes the `rrnpu` console script (`rrnpu = "rrnpu.cli:main"` in `pyproject.toml`) supporting `list-profiles`, `list-recipes`, `compile`, `verify`, `run`, `op-matrix`, and `fetch` with `rrnpu_n12_700m` / `rrnpu_n6_1ghz` first-class branding.

## Boundaries

- **In Scope**:
  - Branded Python public API surface, `rrnpu_*` profile ergonomic defaults, lazy submodule forwarding, and `rrnpu` CLI entry point.
- **Out of Scope**:
  - Core compiler IR, lowering algorithms, scheduler, and symbolic verifier implementations (delegated 1:1 without duplication to `python/opennpu/`).

## Key Contracts & Invariants

- **Zero Behavioral Divergence from `opennpu`**: Compiling or verifying any model/bundle via `rrnpu` with `rrnpu_<profile>` must produce identical Wire-ABI `image.bin`, `graph_plan.bin`, and `symmem` verification verdicts as `opennpu` with the corresponding `asic_<profile>`.
- **Guaranteed Profile Aliases**: `rrnpu.is_asic_profile(alias)` must return `True` for all canonical aliases (`rrnpu_1x256`, `rrnpu_1x1024`, `rrnpu_2x1024`, `rrnpu_n12_700m`, `rrnpu_n6_1ghz`, `rrnpu_4x1024`), enforced by `tests/release/test_pr_architecture_guard.py`.

## Verification & Guardrails

- Verified by `tests/release/test_pr_architecture_guard.py` (`test_scheme_a_dual_track_rrnpu_sdk_and_offline_bundle`) and CLI smoke gates in `.github/workflows/ci.yml`.
