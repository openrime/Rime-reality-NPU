---
id: rrnpu-opennpu-ir
type: submodule-design
title: OpenNPU Typed GraphIR, Striped BF16/INT8/W4 Quantization & Storage Descriptors
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-isa]
covers: [python/opennpu/ir/**]
tags: [compiler, graph-ir, quantization, bf16, smoothquant]
---

# OpenNPU Typed GraphIR, Striped BF16/INT8/W4 Quantization & Storage Descriptors

## Responsibility

Defines the **Typed Intermediate Representation (`GraphIR`), Hardware-Aligned Tensor/Weight Layouts, Quantization Transforms, and Symbolic Storage Descriptors** under `python/opennpu/ir/`:

- `graph_ir.py`: Typed `Tensor`, `Op`, `AttentionOp`, and `GraphIR` structures bridging canonicalized frontend graphs to tile/microcode lowering passes while failing early on unsupported physical capabilities.
- `bf16_striped.py` & `bf16_striped_numpy.py`: Hardware-exact `BF16` RNE conversion and striped PE weight/activation packing matching `rtl/pe/` group aligners and stripe FP32 accumulators.
- `quant.py` & `smoothquant.py`: `INT8`, `W8A16`, and group-32 `W4-g32` calibration, SmoothQuant channel migration, and scale/zero-point packing.
- `storage.py` & `views.py`: Device memory descriptors (`DDRValue`, `IndexedRows`, `ScatteredRows`, ` GraphStorage`) and zero-copy `ConcatView` / slice tensor views with 16-byte row alignment invariants.
- `microloop.py`: 1D/2D hardware micro-loop (`OP32`/`OP33`) affine repetition descriptors compressing multi-tile instruction streams.

## Boundaries

- **In Scope**:
  - Intermediate graph types, striped `BF16`/`INT8`/`W4-g32` data packing, SmoothQuant math, DDR/SRAM storage abstractions, and micro-loop IR nodes.
- **Out of Scope**:
  - Concrete 64-byte Wire-ABI binary word packing (`python/opennpu/isa/`) and multi-engine queue scheduling (`python/opennpu/scheduler/`).

## Key Contracts & Invariants

- **16-Byte Row Storage Alignment**: `Tensor.storage_row_bytes` always pads logical `row_bytes` up to a 16-byte boundary (`align(row_bytes, 16)`) to satisfy DMA and VPU AGU alignment rules.
- **0-ULP Weight & Scale Packing Parity**: `bf16_striped` and `quant` bit layouts must match `rtl/pe/` and `runtime/llama_backend/opennpu_gguf_q4_repack.h` exactly.

## Verification & Guardrails

- Verified by `tests/unit/test_layout_and_activations.py` and `tests/unit/test_compiler_semantics.py`.
