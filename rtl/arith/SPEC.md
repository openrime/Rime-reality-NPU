---
id: rrnpu-rtl-arith
type: submodule-design
title: RR-NPU Pipelined IEEE-754 FP32 Adder & Multiplier Primitives
status: active
parent: rrnpu-rtl-pe
covers: [rtl/arith/**]
tags: [rtl, fp32, arithmetic, pipeline]
---

# RR-NPU Pipelined IEEE-754 FP32 Adder & Multiplier Primitives

## Responsibility

Provides Timing-Closed, Foundry-Portable IEEE-754 Single-Precision (`FP32`) Arithmetic Leaf Primitives under `rtl/arith/`:

- `opennpu_fp32_add_fast6.sv`: 6-stage pipelined FP32 adder supporting high-frequency (`700/800 MHz` @ TSMC N12, `1.0 GHz` @ TSMC N6) stripe accumulation and cross-cluster K-reduction trees.
- `opennpu_fp32_mul_pipe4.sv`: 4-stage pipelined FP32 multiplier used across PE scale/BF16 datapaths and VPU SIMD vector lanes.

## Boundaries

- **In Scope**:
  - Pure synthesizable SystemVerilog pipelined FP32 addition and multiplication leaf modules with deterministic cycle latency and rounding semantics.
- **Out of Scope**:
  - Array-level matrix tiling (`rtl/pe/`) and transcendental PWL lookup tables (`rtl/vpu/`).

## Key Contracts & Invariants

- **Fixed Pipeline Latency & Zero Vendor Macros**: `opennpu_fp32_add_fast6` (6 cycles) and `opennpu_fp32_mul_pipe4` (4 cycles) must remain pure behavioral/RTL SystemVerilog with zero FPGA DSP attributes (`use_dsp`) and bit-exact correspondence to `python/opennpu/isa/numeric.py`.

## Verification & Guardrails

- Verified via Verilator 0-ULP numeric boundary tests (`tests/unit/test_layout_and_activations.py`) and `tests/release/test_pr_architecture_guard.py`.
