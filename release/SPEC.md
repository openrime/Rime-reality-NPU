---
id: rrnpu-release-provenance
type: module-design
title: RR-NPU Runtime Source Manifest Binding, Ed25519 Provenance & Cleanroom Export
status: active
parent: rrnpu-root
depends-on: [rrnpu-runtime-architecture, rrnpu-opennpu-board]
covers: [release/**]
tags: [release, provenance, sha256, ed25519, source-manifest]
---

# RR-NPU Runtime Source Manifest Binding, Ed25519 Provenance & Cleanroom Export

## Responsibility

Owns cryptographic source-tree provenance (`release/SOURCE_MANIFEST.json`), detached Ed25519 release signature generation/verification (`release/provenance.py`), and cleanroom GitHub / HuggingFace artifact staging scripts (`release/export_github.sh`, `release/export_huggingface.py`).

## Boundaries

- **In Scope**:
  - SHA-256 pinning of all `>= 35` critical board deployment Python modules (`python/opennpu/board/*.py`) and C11 firmware/HAL/runner sources (`runtime/**`) inside `release/SOURCE_MANIFEST.json` (`schema: "opennpu.source_manifest.v1"`).
  - Binary-safe DER Ed25519 public-key fingerprinting and `SHA256SUMS` / `SHA256SUMS.sig` verification for external release assets.
- **Out of Scope**:
  - Storing release-asset `SHA256SUMS`, `PROVENANCE_MANIFEST.json`, or binary archives in the repository root (explicitly prohibited by `tests/release/test_cleanroom_hygiene.py`).

## Key Contracts & Invariants

- **Strict SHA-256 Binding Against `CHAIN_SOURCES`**: Every entry in `release/SOURCE_MANIFEST.json` must exist on disk with an exact byte-for-byte SHA-256 match, and every `runtime/<file>` declared in `CHAIN_SOURCES` (`python/opennpu/board/contract.py`) must be present in `release/SOURCE_MANIFEST.json` (`tests/release/test_pr_architecture_guard.py`).
- **Root Cleanroom Separation**: Detached `SHA256SUMS` and `PROVENANCE_MANIFEST*` belong strictly to out-of-tree release staging directories, never committed to the repository root.

## Verification & Guardrails

- Verified on every PR and `make test` run by `tests/release/test_pr_architecture_guard.py` (`test_runtime_source_manifest_sha256_binding`) and `tests/release/test_cleanroom_hygiene.py`.
