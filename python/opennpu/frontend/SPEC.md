---
id: rrnpu-opennpu-frontend
type: submodule-design
title: OpenNPU PyTorch & ONNX Static Graph Importers, Preflight & Exact Reference Evaluator
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-ir]
covers: [python/opennpu/frontend/**]
tags: [compiler, frontend, onnx, pytorch, reference]
---

# OpenNPU PyTorch & ONNX Static Graph Importers, Preflight & Exact Reference Evaluator

## Responsibility

Implements **Static PyTorch & ONNX Graph Import, Operator Preflight Validation, SSA Canonicalization, and Independent Exact Reference Evaluation** under `python/opennpu/frontend/`:

- `importer.py`, `onnx.py`, `graph_onnx.py`, `modern_onnx.py`: Load ONNX models (inlined functions/initializers, topological sort, shape inference, portable ASCII SSA value renaming), bind concrete `.npy`/`.npz` or static shape inputs (`<= 2^26` elements), and lower into `FrontendGraph`.
- `torch.py` & `lowlevel.py`: Import trusted `file.py:Factory` PyTorch `nn.Module` instances via direct FX/low-level tracing or deterministic ONNX export (`--torch-route auto|direct|onnx`).
- `ops.py`: Structured `Diagnostic` reporting, operator matrix generation (`opennpu op-matrix`), and static `preflight` screening before lowering.
- `canonical.py` & `reference.py`: Infer `NCHW` / `NCT` / `rows` layouts across stage cuts, canonicalize `FrontendGraph` into typed `GraphIR`, and compute independent `FP32`/`BF16`/`INT8` golden stage outputs (`expected.bin`) prior to instruction page emission.

## Boundaries

- **In Scope**:
  - Framework ingestion (`torch`, `onnx`), static shape/finite-input binding, layout tracking, `FrontendGraph -> GraphIR` canonicalization, and pre-lowering reference tensor evaluation.
- **Out of Scope**:
  - Hardware tile sizing, 64-byte Wire-ABI instruction encoding (`python/opennpu/lowering/`, `python/opennpu/isa/`), and post-compile binary verification (`python/opennpu/verifier/`).

## Key Contracts & Invariants

- **Non-Circular Reference Independence**: Stage golden reference tensors (`expected.bin`) must be computed by `reference.py` / `evaluate_exact_reference` directly from the imported graph before page construction, completely independent of emitted `image.bin` instructions.
- **Deterministic Static Shapes**: Dynamic, unbounded, non-finite (`NaN`/`Inf`), or external-data-unmerged ONNX graphs fail early during `preflight` / `onnx_import` with actionable `Diagnostic` messages.

## Verification & Guardrails

- Verified by `opennpu op-matrix`, `tests/unit/test_compiler_semantics.py`, and `tests/integration/test_end_to_end.py`.
