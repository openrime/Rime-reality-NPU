---
id: rrnpu-model-eval-architecture
type: architecture-design
title: RR-NPU 12-Case Three-Tier Model Simulation, Quantization & PPA Evaluation Lab
status: active
parent: rrnpu-root
depends-on: [rrnpu-compiler-sdk-architecture, rrnpu-rtl-architecture, rrnpu-runtime-architecture]
references: [rrnpu-benchmarks, rrnpu-system-architecture]
implements: [rrnpu-root]
covers: [model_eval/README.md, model_eval/__init__.py]
tags: [model-eval, simulation, ppa, quantization, three-tier]
---

# RR-NPU 12-Case Three-Tier Model Simulation, Quantization & PPA Evaluation Lab

## Responsibility

Defines the architecture and invariants of the **Case-by-Case Model Simulation, Quantization & PPA Evaluation Laboratory** (`model_eval/`). Decomposes all **11 target perception, panoramic spherical, and multimodal VLM model families plus 1 hard-real-time Camera ISP-over-VLM concurrent preemption scenario (12 canonical cases)** across a standardized **3-Tier Evaluation Ladder**:

- **Tier-0 (`arch_static_audit`)**: Invokes the compiler and `graph_plan` exporter (`graph_plan.bin` + 64B SQE) to audit 1 MB Private L1 / 4 MB Shared L2 zero-spill residency, `OP22` unified `NV12` dual-branch contracts, native BF16 budget caps (`<= 10%` on VGGT-Mobile), and zero-syscall scheduling speedups.
- **Tier-1 (`rtl_bottleneck_slices`)**: Emits real 64-byte OpenNPU Wire-ABI (`0x4E315047`) Program v2 binary slices for performance-defining kernels (`OP2`, `OP17`, `OP18`, `OP19` with `Wrap-X`, `OP20/21`, `OP22` Panoramic Projection), proves formal memory safety via `symmem`, and measures cycles via Verilator (`opennpu_sim` / `opennpu_asic_sim`) or the cycle-calibrated RTL pipeline model.
- **Tier-2 (`quant_and_fw_loop`)**: Evaluates mixed-precision quantization and spherical resampling fidelity (phase-aligned `RGB8` vs. naive `NV12` PSNR, `Wrap-X` seam equivariance, `DoubleSphere` `16x16` Coarse Control-Mesh error, Cosine Similarity, SQNR, Flow EPE, Depth AbsRel, VLM KL Divergence) and extrapolates TSMC N12 (`700 MHz`) and TSMC N6 (`1.0 GHz`) FPS / `tok/s` and active power.

## Boundaries

- **In Scope**:
  - Shared 3-tier evaluation engine (`model_eval/harness/`) and the 12 self-contained case packages (`model_eval/cases/*/`).
- **Out of Scope**:
  - End-user minimal quickstart tutorials (owned by `examples/`) and immutable benchmark submission receipts (owned by `benchmarks/`).
  - Untracked local calibration datasets (`model_eval/datasets_cache/`) and temporary simulation waveforms (`model_eval/work/`), both gitignored.

## Key Contracts & Invariants

- **100% English-Only Policy**: Every `.md`, `.py`, and `.json` file anywhere under `model_eval/**` must contain zero CJK characters (`[\u4e00-\u9fff]`), and every `.py` file must parse cleanly via `ast.parse` (`tests/release/test_pr_architecture_guard.py`).
- **12 Non-Numbered Canonical Case Directories**: `model_eval/cases/` must contain exactly 12 case directories, none of which may use numeric prefixes (`^\d+_`), ordered canonically in `eval_runner.CANONICAL_CASE_ORDER`.
- **All-Tier Green Gate**: Every one of the 12 cases must return `overall_passed == True` across Tier-0, Tier-1, and Tier-2 (`tests/unit/test_model_eval_suite.py` and `make eval`).

## Verification & Guardrails

- `make eval`: Runs `--case all --tier all --write-reports` across all 12 cases.
- `tests/unit/test_model_eval_suite.py` & `tests/release/test_pr_architecture_guard.py`: Enforce 12-case discovery, non-numbered naming, 100% English prose, and 3-tier pass verdicts.
