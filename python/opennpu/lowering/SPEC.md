---
id: rrnpu-opennpu-lowering
type: submodule-design
title: OpenNPU Operator Lowering, VPU Microcode, Perception/VLM & Panoramic Spherical Planners
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-ir, rrnpu-opennpu-isa]
references: [rrnpu-rtl-pe, rrnpu-rtl-vpu, rrnpu-rtl-dma]
covers: [python/opennpu/lowering/**]
tags: [compiler, lowering, flash-attention, raft, panoramic-op22, gemma4-ple]
---

# OpenNPU Operator Lowering, VPU Microcode, Perception/VLM & Panoramic Spherical Planners

## Responsibility

Implements all **Operator-to-ISA Lowering Passes, 64-Bit VPU Microcode Generators, ASIC Perception/VLM Scheduling Templates, and Panoramic Spherical Projection Compilers** under `python/opennpu/lowering/`:

- **Core Matrix, Convolution, Attention & Vector Lowerings**:
  - `compiler.py`, `driver.py`, `graph.py`, `graph_planner.py`, `pe_planner.py`, `templates.py`: Graph-to-tile compilation drivers and PE geometry selection (`32x32`, `16x64`, `1x64x16K`, `M1_FOLD`).
  - `matmul.py`, `paired_b_matmul.py`, `matrix_b_pair_layout.py`, `conv.py`, `linear_bias_activation_codegen.py`, `wide_projection.py`, `projection_bands.py`, `dense_band.py`, `gated_bands.py`, `streamed_panels.py`, `lossless_weight_load.py`: Tiled GEMM/Conv2D and weight streaming passes.
  - `attention.py`, `grouped_attention.py`, `online_attention.py`, `online_fa2.py`, `online_fa2_prep.py`, `vision_qkv_resident.py`, `kv.py`, `mask.py`: Grouped-query attention, Online FlashAttention-2, and autoregressive KV-cache decode passes.
  - `vpu_microcode.py`, `rmsnorm*.py`, `layernorm.py`, `groupnorm*.py`, `norm.py`, `softmax*.py`, `long_softmax.py`, `row_softmax.py`, `binary_softmax_tanh.py`, `rope.py`, `adjacent_rope*.py`, `axial_rope.py`, `half_split_rope.py`, `swiglu.py`, `gelu_erf_bf16.py`, `silu.py`, `activation.py`, `exp.py`, `affine18.py`, `binary_broadcast.py`, `row_scalar.py`, `argmax_program.py`, `token.py`, `concat.py`, `transpose.py`, `spatial_moves.py`, `normalized_fanout.py`: 64-bit VPU microcode synthesis (`OP20`/`OP21`) and tensor reshape/token passes.
- **Five ASIC Perception & VLM Lowering Templates (`perception_vlm_asic.py`)**:
  - `fold_reparam_conv_branches` (MobileCLIP/ZipDepth 3-branch analytic folding), `build_raft_tiled_correlation_and_gru_schedule` (`<= 2.5 MB` 4 MB L2 tiled 4D correlation + `OP18`/`W8A16`/`OP19` + CmdQueue `LOOP_BEGIN..LOOP_END`), `build_flash_attention_l1_schedule` (`(128, 128)` 1 MB L1 FA2 + 2D RoPE + 4 MB L2 multi-view KV), `audit_mixed_precision_contract` (`BF16 <= 10%` GMACs guardrail on VGGT-Mobile), and `build_gemma_vlm_decode_schedule` (`W4-g32` + `OP17` async PLE ping-pong gather + Shared KV aliasing + `SET_CORE1_PG(sleep=True)`).
- **Panoramic Spherical Lowering & Custom Lens Mesh Compiler (`panoramic_asic.py`)**:
  - `rgb8_to_nv12` static preprocessing, bit-exact `simulate_pano_projection_pipeline` (`NV12` -> 2D chroma phase alignment -> 4-corner `YUV2RGB` -> `Q0.16` `RGB8` bilinear + dual-eye `smoothstep` blend -> L2/L1 + dual-plane `NV12` DDR + IEEE 802.3 CRC-32), `build_jepa360_panoramic_erp_schedule`, `build_pano_surround_6view_schedule`, `build_pano_post_silicon_bringup_plan` (`num_vision_stages = 0`), and `register_custom_lens_model` / `lower_custom_lens_to_coarse_mesh_16x16` (`DoubleSphere` -> `2048 B` `16x16` `Q16.8` control mesh).

## Boundaries

- **In Scope**:
  - Decomposition of `GraphIR` operators and perception/panoramic/VLM blocks into legal `TileCommand` sequences, VPU 64-bit IMEM programs, and `graph_plan.bin` stage descriptors.
- **Out of Scope**:
  - Whole-network single-cut SSA partitioning and 3-engine vector-clock queue assignment (`python/opennpu/scheduler/`).

## Key Contracts & Invariants

- **Compile-Time `BF16 <= 10%` Guardrail**: `audit_mixed_precision_contract` must reject any VGGT-Mobile schedule where 1/4-rate native `BF16` exceeds `10%` of total GMACs.
- **Zero-Respin Custom Lens Lowering**: `PANO_LENS_EXT_SLOT (2)` (`DoubleSphere` or user-registered optics) must always lower into `PANO_TGT_COARSE_MESH (3)` (`2048 B` `16x16` `Q16.8` control mesh) prior to binary emission so `symmem` never encounters an unlowered extension slot.

## Verification & Guardrails

- Verified by `tests/unit/test_asic_perception_vlm.py`, `tests/unit/test_pano_projection_asic.py`, `tests/unit/test_layout_and_activations.py`, and all 12 cases in `model_eval/`.
