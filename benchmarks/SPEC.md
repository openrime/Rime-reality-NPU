---
id: rrnpu-benchmarks
type: module-design
title: RR-NPU TSMC N12/N6 PPA Ledger & Anti-Spoofing Benchmark Submission Verifier
status: active
parent: rrnpu-root
depends-on: [rrnpu-asic-physical, rrnpu-model-eval-architecture]
implements: [rrnpu-root]
covers: [benchmarks/**]
tags: [benchmarks, ppa, receipts, leaderboard]
---

# RR-NPU TSMC N12/N6 PPA Ledger & Anti-Spoofing Benchmark Submission Verifier

## Responsibility

Maintains the authoritative TSMC N12 (`700 MHz`) and TSMC N6 (`1.0 GHz`) PPA & target model throughput ledger (`benchmarks/receipts/asic_n12_n6_ppa_baseline.json`), benchmark submission JSON schema (`benchmarks/schema/submission.schema.json`), anti-spoofing cryptographic receipt verifier (`benchmarks/verify_submission.py`), and Pareto leaderboard generator (`benchmarks/build_leaderboard.py`, `benchmarks/LEADERBOARD.md`).

## Boundaries

- **In Scope**:
  - Read-only silicon/signoff PPA baseline ledgers, submission schema definitions (`opennpu.benchmark.v1`), SHA-256 receipt binding & metric recomputation verification, and Markdown leaderboard rendering.
- **Out of Scope**:
  - Active simulation execution or quantization sweeping (performed by `model_eval/` and `rtl/sim/`).

## Key Contracts & Invariants

- **Dual-Node PPA Monotonicity & Anchors**: In `asic_n12_n6_ppa_baseline.json`, `TSMC_N12_700MHz` (`2.867` INT8 TOPS) and `TSMC_N6_1GHz` (`4.096` INT8 TOPS) must maintain strict area and active-power superiority on N6 (`n6.area < n12.area`, `n6.power < n12.power`) and cover all `>= 12` priority perception, panoramic, and VLM models (`tests/unit/test_benchmarks.py`).
- **Anti-Spoofing Receipt Verification**: Tier-1 and Tier-2 submissions validated by `verify_submission.py` must reference a relative `receipt_path` strictly inside `benchmarks/receipts/` with a matching 64-hex `receipt_sha256` and deterministic `receipt_recompute` binding.
- **Cleanroom Sanitization**: No file under `benchmarks/receipts/` may contain internal pre-release codenames or host user-home directory paths (`tests/release/test_cleanroom_hygiene.py`).

## Verification & Guardrails

- Verified by `tests/unit/test_benchmarks.py` and `tests/release/test_cleanroom_hygiene.py` in CI (`arch-hygiene-and-docs`).
