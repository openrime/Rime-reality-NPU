---
id: rrnpu-rtl-vpu
type: module-design
title: RR-NPU 32-Lane/Core SIMD VPU & Zero-TDP Standard-Cell SFU Pipeline
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-arith, rrnpu-rtl-memory]
references: [rrnpu-opennpu-isa, rrnpu-opennpu-lowering]
implements: [rrnpu-rtl-architecture]
covers: [rtl/vpu/**]
tags: [rtl, vpu, simd, sfu, standard-cell-rom, rope]
---

# RR-NPU 32-Lane/Core SIMD VPU & Zero-TDP Standard-Cell SFU Pipeline

## Responsibility

Implements the **32-Lane per Core (64-Lane Chip-Wide) Programmable SIMD Vector Processing Unit (VPU) and Zero-TDP Standard-Cell Special Function Unit (SFU)** under `rtl/vpu/` (including `rtl/vpu/luts/`):

- `opennpu_vpu_32lane.sv`: Aggregates 4 row-striped 8-lane lockstep SIMD slices (`opennpu_vpu_8lane.sv`) per 1024-MAC core, maintaining a balanced `32:1` MAC:VPU ratio and 100% binary compatibility with `OP20` (`VPU_LOAD_IMEM`) and `OP21` (`VPU_LAUNCH`) 64-bit VPU microcode programs.
- `opennpu_vpu_imem_loader.sv`, `opennpu_vpu_vstream_engine.sv`, `opennpu_vpu_sram_bridge.sv`, `opennpu_vpu_vec_fifo16.sv`: 256-word x 64-bit IMEM management, 4-AGU (`AGU0..AGU3`) streaming address generation with `X0 <-> X1` bank coloring and per-instruction `BF16`/`INT8`/`FP32` stride overrides.
- `opennpu_vpu_sfu8_bram.sv`, `opennpu_simd_act8_fast.sv`, `opennpu_vpu_reduce8.sv`, `opennpu_vpu_cvt8.sv`, and `rtl/vpu/luts/*.svh`: Single-cycle pipelined PWL SFU (`exp`, `exp2`, `rcp`, `rsqrt`, `log2`), zero-area-overhead `sigmoid` (`SFU_OP_SIGMOID = 5`) and `tanh` (`SFU_OP_TANH = 6`) reusing `exp2 + rcp` for RAFT ConvGRU gates, tree reductions (Online Softmax, RMSNorm, LayerNorm), 1D/2D/Axial/Proportional RoPE, and RNE `FP32 <-> BF16 / INT8` conversions.

## Boundaries

- **In Scope**:
  - Multi-slice SIMD VPU execution, 64-bit microcode decoding, 4-AGU scratchpad streaming, reduction/conversion lanes, and synthesizable standard-cell SFU/activation ROMs (`rtl/vpu/luts/*.svh`).
- **Out of Scope**:
  - Compiler-side 64-bit VPU microprogram emission (`python/opennpu/lowering/vpu_microcode.py`).

## Key Contracts & Invariants

- **Zero-TDP Standard-Cell ROM Implementation**: All transcendental and activation PWL tables (`opennpu_fast_exp_lut.svh`, `opennpu_fast_log2_lut.svh`, `opennpu_fast_recip_lut.svh`, `opennpu_fast_rsqrt_lut.svh`, `opennpu_simd_act8_rom_fn.svh`) must be pure combinational/registered SystemVerilog `case` tables with zero `$readmemh`, zero `initial` Block-RAM inference, and 0-ULP equivalence against the compiler's numeric reference.
- **100% `OP20`/`OP21` Microcode Compatibility**: Existing 8-lane Wave 3B/v9 64-bit VPU microcode runs unmodified across the 32-lane row-striped core wrapper.

## Verification & Guardrails

- Verified by `make -C rtl/sim lint sim smoke`, `make asic-lint asic-sim`, `tests/unit/test_layout_and_activations.py`, and `tests/release/test_pr_architecture_guard.py`.
