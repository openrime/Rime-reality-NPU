---
id: rrnpu-opennpu-board
type: submodule-design
title: OpenNPU Board Deployment Contract, Resident Workers & Prebuilt Pack Orchestration
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-runtime-runner, rrnpu-runtime-hal]
references: [rrnpu-release-provenance]
covers: [python/opennpu/board/**]
tags: [board, deployment, resident-worker, chain-sources]
---

# OpenNPU Board Deployment Contract, Resident Workers & Prebuilt Pack Orchestration

## Responsibility

Implements the **Target Board & SoC Deployment Orchestrator, Runtime Source Contract (`CHAIN_SOURCES`), Resident Worker Client, Prebuilt Pack Runner, and Modality I/O Codecs** under `python/opennpu/board/`:

- `contract.py`: Declares `CHAIN_SOURCES` (the canonical tuple of C11 firmware, HAL, and runner source files required to build target execution binaries) and enforces runtime source manifest parity.
- `runtime.py`, `runners.py`, `resident_worker.py`, `repro_zcu102.py`: Manage stage output byte unpacking (`unpack_output_bytes`), persistent resident worker subprocess communication, DMA cache-sync orchestration, and board reproduction workflows.
- `prebuilt.py`, `starter_pack.py`, `portable_models.py`: Fetch, SHA-256 verify, and execute prebuilt release packs (`starter` pack) across mock or physical targets.
- `io.py`, `io_decode.py`, `present.py`, `token_text.py`, `vision_audio.py`, `llm_vlm_ssm.py`, `visage.py`, `labels.json`: Deterministic pre/post-processing and human-readable result formatting across vision, audio, LLM/VLM/SSM, and diffusion workloads.

## Boundaries

- **In Scope**:
  - Host/board bundle execution orchestration, `CHAIN_SOURCES` declaration, prebuilt pack verification, and modality input/output codecs.
- **Out of Scope**:
  - Underlying C11 HAL/runner implementations (`runtime/`) and detached Ed25519 release signing (`release/provenance.py`).

## Key Contracts & Invariants

- **Strict `SOURCE_MANIFEST.json` Pinning**: Every `.py` module in `python/opennpu/board/` (except `contract.py` which defines `CHAIN_SOURCES` itself) is SHA-256 pinned in `release/SOURCE_MANIFEST.json`. Any edit to `python/opennpu/board/*.py` or `CHAIN_SOURCES` must update `release/SOURCE_MANIFEST.json` in lockstep (`tests/release/test_pr_architecture_guard.py`).

## Verification & Guardrails

- Verified by `tests/release/test_pr_architecture_guard.py` (`test_runtime_source_manifest_sha256_binding`) and `tests/unit/test_board_and_resident.py`.
