---
id: rrnpu-model-eval-harness
type: module-design
title: RR-NPU Three-Tier Evaluation Runner, Wire-ABI Slice Driver, Quantizer & PPA Extrapolator
status: active
parent: rrnpu-model-eval-architecture
depends-on: [rrnpu-python-rrnpu, rrnpu-opennpu-verifier, rrnpu-rtl-sim]
implements: [rrnpu-model-eval-architecture]
covers: [model_eval/harness/**]
tags: [model-eval, harness, rtl-slices, ppa-extrapolator, quant-metrics]
---

# RR-NPU Three-Tier Evaluation Runner, Wire-ABI Slice Driver, Quantizer & PPA Extrapolator

## Responsibility

Implements the shared **Three-Tier Model Evaluation Engine** under `model_eval/harness/` driving all 12 canonical target model & preemption cases:

- `eval_runner.py`: Unified CLI entry point (`python -m model_eval.harness.eval_runner --case <name|all> --tier <0|1|2|all> [--write-reports]`) discovering and executing cases in `CANONICAL_CASE_ORDER`.
- `rtl_slice_driver.py`: Constructs real 64-byte OpenNPU Wire-ABI (`0x4E315047`) Program v2 bottleneck slices (`OP2`, `OP17`, `OP18`, `OP19` with `Wrap-X`, `OP20/21`, `OP22` Panoramic Projection + `NV12` DDR writeback), runs formal `symmem` non-circular verification on every slice, and executes cycle measurement via Verilator (`opennpu_sim` / `opennpu_asic_sim`) with deterministic fallback to a cycle-calibrated RTL pipeline model when local simulator binaries are absent.
- `quant_metrics.py`: Hardware-aligned `INT8`, `W8A16`, `W4-g32`, and `BF16` quantizers plus domain fidelity metrics (Cosine Similarity, SQNR dB, Optical Flow EPE, Monocular Depth AbsRel, Panoramic Phase-Aligned `RGB8` vs. naive `NV12` PSNR gain, `Wrap-X` seam equivariance, `DoubleSphere` `16x16` Coarse Control-Mesh pixel error, and VLM KL Divergence).
- `ppa_extrapolator.py`: Combines Tier-1 bottleneck slice cycles with full-network layer topologies and `32 GB/s` LPDDR bandwidth models to project TSMC N12 (`700 MHz`) and TSMC N6 (`1.0 GHz`) end-to-end latency, FPS / `tok/s`, and active power.
- `report_builder.py`: Emits standardized English Markdown evaluation reports (`reports/eval_report.md`) and machine-readable `reports/metrics.json` containing Tier-0, Tier-1, and Tier-2 pass/fail verdicts.

## Boundaries

- **In Scope**:
  - Shared case discovery, Wire-ABI slice assembly + `symmem` proof + Verilator/model cycle timing, quantization metrics, N12/N6 PPA extrapolation, and Markdown/JSON report serialization.
- **Out of Scope**:
  - Per-model architectural parameters and threshold specs (owned by `model_eval/cases/*/`).

## Key Contracts & Invariants

- **Mandatory Formal `symmem` Proof on Every Tier-1 Slice**: `rtl_slice_driver.py` must pass `symmem` verification on every generated 64-byte Wire-ABI bottleneck slice before recording Tier-1 pass status.
- **100% English-Only Source & Generated Reports**: All code and generated `eval_report.md` / `metrics.json` artifacts must remain strictly ASCII/English with zero CJK characters (`tests/release/test_pr_architecture_guard.py`).

## Verification & Guardrails

- Verified by `make eval`, `tests/unit/test_model_eval_suite.py`, and `tests/release/test_pr_architecture_guard.py`.
