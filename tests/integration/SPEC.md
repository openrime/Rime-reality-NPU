---
id: rrnpu-tests-integration
type: submodule-design
title: RR-NPU End-to-End Compilation, Bundle Verification & Execution Integration Tests
status: active
parent: rrnpu-verification-suite
depends-on: [rrnpu-python-opennpu, rrnpu-opennpu-verifier, rrnpu-runtime-runner]
covers: [tests/integration/**]
tags: [tests, integration-tests, end-to-end, symmem]
---

# RR-NPU End-to-End Compilation, Bundle Verification & Execution Integration Tests

## Responsibility

Implements end-to-end compiler-to-verifier-to-runner integration tests (`tests/integration/test_end_to_end.py`) exercising complete `compile_model -> verify_bundle --strict -> run_bundle --backend mock` pipelines across multi-stage graphs, custom operators, and sealed bundles.

## Boundaries

- **In Scope**:
  - Cross-component Python + native C11 runner (`runtime/build/opennpu-run`, `opennpu-chain`) integration workflows running inside temporary directories.
- **Out of Scope**:
  - Individual helper/math unit assertions (`tests/unit/`) and static repository hygiene checks (`tests/release/`).

## Key Contracts & Invariants

- **Clean Working-Tree Invariant**: All compiled bundles, mock receipts, and intermediate ONNX/NPY artifacts must be written exclusively to `tempfile.TemporaryDirectory` instances and cleaned up upon test exit.

## Verification & Guardrails

- Executed via `make test` and `.github/workflows/ci.yml` (`compiler-verifier-and-model-eval`).
