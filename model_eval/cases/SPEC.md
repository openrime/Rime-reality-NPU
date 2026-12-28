---
id: rrnpu-model-eval-cases
type: module-design
title: RR-NPU 12 Canonical Target Model & Preemption Case Evaluation Contracts
status: active
parent: rrnpu-model-eval-architecture
depends-on: [rrnpu-model-eval-harness, rrnpu-opennpu-lowering, rrnpu-opennpu-recipes]
implements: [rrnpu-model-eval-architecture]
covers: [model_eval/cases/**]
tags: [model-eval, cases, vision, panoramic, vlm, preemption]
---

# RR-NPU 12 Canonical Target Model & Preemption Case Evaluation Contracts

## Responsibility

Governs the **12 Self-Contained Target Model & Preemption Evaluation Case Packages** under `model_eval/cases/`, each pairing a declarative `case_spec.json` contract with an `eval_case.py` (`evaluate_case(spec, tier)`) implementation:

1. `resnet50`: `32x32` `100% INT8` dense bottleneck Conv2D + 4D Halo DMA + 1-to-2 multicast broadcast (`200-240 FPS` N12 / `285-340 FPS` N6).
2. `raft_optical_flow`: `4 MB` Shared L2 tiled 4D correlation (`<= 2.5 MB` zero DDR spill) + `OP18` 2D GridSample + `W8A16` ConvGRU + SFU `sigmoid/tanh` + `OP19` 3x3 Unfold + CmdQueue 8/12-iter loop.
3. `mobileclip_s1_s2`: Export-time 3-branch reparameterization folding (`2.4x` L1 live-set reduction) + `16x64` narrow-channel PE + local `W8A16`.
4. `zipdepth`: `70% INT8` encoder + `30% W8A16` continuous depth decoder + `OP18` bilinear upsample + zero-syscall SQ/CQ doorbell gain.
5. `dinov3_vits16`: `224p/512p` `1 MB` L1-resident FlashAttention-2 `(128, 128)` + VPU 2D Axial RoPE + `80% INT8 / 20% W8A16`.
6. `dinov3_vitb16`: Dual-core `TP=2` head split + `4 MB` Shared L2 hardware atomic All-Reduce scaling.
7. `vggt_mobile`: 1/4-view alternating intra/cross-view global attention (`4 MB` L2 multi-view KV) + `<= 10%` native 1/4-rate `BF16` 3D DPT regression head.
8. `jepa360_panoramic_erp`: `OP22` dual-eye 13-param `OmniRadtanPro` `NV12 -> Phase-Aligned RGB8` `512x256` ERP + `OP19` circular `Wrap-X` ViT-S/16 + dual-plane `NV12` Display Engine writeback & CRC-32.
9. `pano_surround_6view`: `OP22` `3840x1920` `NV12` -> 6-view IMU horizon-stabilized Pinhole (`6 x 384x384`) + `DoubleSphere` `16x16` Coarse Control-Mesh extensibility + `4 MB` L2 zero-spill VGGT 3D reconstruction.
10. `gemma4_vlm`: Gemma 4 E2B (`W4-g32` + async `OP17` PLE gather + Shared KV) & Gemma-4B Dense VLM + `PD_CORE1` power-gated decode.
11. `gemma_1p5b`: `1x64x16K` `W4-g32` online weight dequantization & `32 GB/s` LPDDR bandwidth-bound decode baseline (`PD_CORE1` OFF).
12. `concurrent_preemption`: Hard-real-time 30 FPS Camera ISP frame-sync hardware trigger (`Priority 0`) preempting background Gemma 4 VLM decode (`Priority 2`) cleanly at token boundaries.

## Boundaries

- **In Scope**:
  - The exact 12 canonical case directories (`case_spec.json`, `eval_case.py`, `__init__.py`, and optional generated `reports/`).
- **Out of Scope**:
  - Shared harness drivers (`model_eval/harness/`). Adding extra subdirectories or digit-prefixed directories (`01_*`) inside `model_eval/cases/` is strictly forbidden.

## Key Contracts & Invariants

- **Fixed 12 Non-Numbered Case Cardinality**: `model_eval/cases/` must contain exactly the 12 canonical directories listed in `CANONICAL_CASE_ORDER`, with zero `^\d+_` prefixes and zero CJK characters in any `.py`, `.json`, or `.md` file (`tests/release/test_pr_architecture_guard.py`).
- **Uniform `evaluate_case` Contract**: Every `eval_case.py` must expose `evaluate_case(spec: dict, tier: str = "all") -> dict` returning `tier0_arch_audit`, `tier1_rtl_slices`, `tier2_quant_and_ppa`, and `overall_passed: True`.

## Verification & Guardrails

- Verified by `tests/unit/test_model_eval_suite.py`, `tests/release/test_pr_architecture_guard.py`, and `make eval`.
