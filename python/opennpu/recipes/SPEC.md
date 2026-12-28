---
id: rrnpu-opennpu-recipes
type: submodule-design
title: OpenNPU Target Model Zoo Recipe Catalog, Static Planners & Deterministic Tiny Builders
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-frontend, rrnpu-opennpu-lowering, rrnpu-opennpu-scheduler]
covers: [python/opennpu/recipes/**]
tags: [recipes, model-zoo, perception, panoramic, vlm]
---

# OpenNPU Target Model Zoo Recipe Catalog, Static Planners & Deterministic Tiny Builders

## Responsibility

Maintains the **Registered Target Model Zoo Catalog (`catalog.json`), Zero-Network Static Dry-Run Planners, Deterministic `--tiny` Architectural Fragment Builders, and Whole-Network Compilation Pipelines** under `python/opennpu/recipes/`:

- `catalog.json`, `registry.py`, `launch.py`: Register `>= 25` model recipes spanning RR-NPU's priority perception, panoramic spherical, and multimodal VLM workloads (`resnet50`, `raft_small`, `raft_large`, `mobileclip_s1`, `mobileclip_s2`, `zipdepth`, `dinov3_vits16`, `dinov3_vitb16`, `vggt_mobile`, `jepa360_vits16_erp`, `vggt_pano_6view`, `gemma4_e2b_w4`, `gemma_4b_w4`, `gemma_1p5b_w4`) alongside inherited OpenNPU vision, audio, LLM/SSM, and diffusion baselines.
- `tiny.py` & `whole.py`: Deterministic zero-download synthetic weight/fragment builders (`--tiny`) and multi-module whole-network bundle assemblers.
- `vision_audio*.py`, `llm_vlm_ssm*.py`, `visage*.py`: Family-specific model graph builders and whole-network stage wrappers.

## Boundaries

- **In Scope**:
  - Recipe metadata catalog, `--dry-run` architectural schedule/memory/PPA plan dictionaries, `--tiny` deterministic builders, and HuggingFace/local weight binding into `opennpu.frontend`.
- **Out of Scope**:
  - Core ISA encoding (`python/opennpu/isa/`) and 3-tier benchmark report generation (`model_eval/`).

## Key Contracts & Invariants

- **Zero-Network `--dry-run` & `--tiny` Execution**: `rrnpu list-recipes`, `rrnpu compile --recipe <id> --hw-profile <prof> --dry-run`, and `--tiny` compilations must execute offline in sub-second / deterministic time without importing external checkpoint downloaders or touching the network.
- **Profile-Enriched Dry-Run Plans**: When targeting any ASIC profile (`is_asic_profile(hw_profile)`), `compile_model(..., dry_run=True)` attaches exact `target_asic_profile` capacity/TOPS metadata (`total_macs`, `total_vpu_lanes`, `total_sram_bytes`, `peak_*_tops`).

## Verification & Guardrails

- Verified by CLI smoke checks in `.github/workflows/ci.yml`, `tests/release/test_pr_architecture_guard.py`, and `tests/unit/test_asic_perception_vlm.py`.
