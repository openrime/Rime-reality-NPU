---
id: rrnpu-rtl-pe
type: module-design
title: RR-NPU 4x256 Clustered 1024-MAC PE Core with 0-Cycle Morphing & Multi-Precision
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-arith, rrnpu-rtl-memory]
references: [rrnpu-asic-signoff, rrnpu-opennpu-isa]
implements: [rrnpu-rtl-architecture]
covers: [rtl/pe/**]
tags: [rtl, pe-array, clustered-mac, int8, w4g32, w8a16, bf16]
---

# RR-NPU 4x256 Clustered 1024-MAC PE Core with 0-Cycle Morphing & Multi-Precision

## Responsibility

Implements the clustered multi-precision matrix/tensor compute engine under `rtl/pe/`:

- `opennpu_pe_core_1024.sv`: **1024-MAC Clustered Core** aggregating **`4 x 256` physical golden sub-clusters** (`opennpu_pe_array.sv`) with per-cluster `CKLNQD` clock gating, operand isolation, and cross-cluster FP32 K-reduction trees. Eliminates monolithic $64 \times 64$ crossbar wire congestion for 1.0 GHz TSMC N6 timing closure while preserving 0-ULP single-cluster equivalence.
- `opennpu_pe_array.sv`, `opennpu_pe_frontend.sv`, `opennpu_pe_dsp_slice.sv`: Synthesizable standard-cell 256-MAC sub-cluster (free of FPGA `use_dsp` attributes) executing `OP2` (`OP_MORPH_PE_GEMM`).
- `opennpu_bfp_group_aligner.sv` & `opennpu_bfp_stripe_fp32_acc.sv`: Shared exponent / block-floating-point group alignment and exact IEEE-754 FP32 stripe accumulation pipelines.

## Boundaries

- **In Scope**:
  - `4 x 256` clustered PE datapaths, 0-cycle geometry reconfiguration muxing, INT8 / W4-g32 / W8A16 / native BF16 multi-precision execution, and FP32 partial-sum accumulation.
- **Out of Scope**:
  - Low-level pipelined FP32 adder/multiplier leaf cells (`rtl/arith/`) and post-GEMM SIMD activation/normalization microcode (`rtl/vpu/`).

## Key Contracts & Invariants

- **0-Cycle Three-Geometry Morphing (`pe_geom_e`)**:
  - `PE_GEOM_32X32 (0)`: 2x2 quadrant aggregation for dense Conv2D, ViT projections, RAFT correlation matmuls, and VLM prefill.
  - `PE_GEOM_16X64 (1)`: Narrow-channel wide-output geometry eliminating padding waste in MobileCLIP, ZipDepth, and RAFT ConvGRU.
  - `PE_GEOM_1X64X16K (2)` & `PE_GEOM_M1_FOLD (3)`: Zero-extra-multiplier `W4-g32` online weight dequantization + cross-cluster FP32 K-reduction for Gemma-1.5B / Gemma 4 E2B / Gemma-4B decode.
- **In-Array Multi-Precision Throughput & Numerics (`pe_prec_e` / `OP2 flags[16:14]`)**:
  - `1.00x` **INT8 / W4-g32** (`2048 MAC/cyc` @ `2x1024`).
  - `0.50x` **W8A16** (`OP2_EXT_W8A16_BIT = 14`, `1024 MAC/cyc` @ `2x1024`): Two-phase hi/lo byte composition with exact 32-bit/FP32 accumulation.
  - `0.25x` **Native IEEE BF16** (`OP2_EXT_NATIVE_BF16 = 15`, `512 MAC/cyc` @ `2x1024`): Exact `BF16 x BF16 -> FP32` accumulation.
- **0-ULP Golden Sub-Cluster Equivalence**: A single 256-MAC sub-cluster in legacy Wire-ABI mode must remain 0-ULP bit-exact against the OpenNPU v1.1.0 reference (`asic/signoff/lec_256pe_golden.do`).

## Verification & Guardrails

- Verified by `make -C rtl/sim lint sim smoke`, `tests.unit.test_layout_and_activations.ModelTests.test_numeric_boundaries`, `asic/signoff/lec_256pe_golden.do`, and `make asic-lint asic-sim`.
