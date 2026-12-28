---
id: rrnpu-asic-signoff
type: module-design
title: RR-NPU SpyGlass Lint/CDC/RDC/LP Signoff, 256-PE 0-ULP LEC & Golden Fixtures
status: active
parent: rrnpu-asic-physical
depends-on: [rrnpu-rtl-top, rrnpu-rtl-pe, rrnpu-asic-upf]
implements: [rrnpu-asic-physical]
covers: [asic/signoff/**]
tags: [asic, signoff, spyglass, lec, cdc, rdc]
---

# RR-NPU SpyGlass Lint/CDC/RDC/LP Signoff, 256-PE 0-ULP LEC & Golden Fixtures

## Responsibility

Owns static structural/power signoff scripts, formal Logical Equivalence Checking (LEC) scripts, and sealed 0-ULP golden binary smoke fixtures under `asic/signoff/`:

- `spyglass_lint_cdc_rdc.prj`: Synopsys SpyGlass project verifying zero-waiver ASIC Lint, unified single-clock CDC cleanliness, ARSR reset-domain crossing (RDC) safety, and IEEE 1801 UPF structural isolation rules.
- `lec_256pe_golden.do`: Synopsys Formality / Cadence Conformal formal equivalence script proving 0-ULP combinational/sequential equivalence of the ASIC standard-cell 256-PE cluster (`opennpu_pe_array` + standard-cell VPU SFU ROMs) against the OpenNPU v1.1.0 golden Wire-ABI baseline.
- `fixtures/smoke_ro_guard/` & `fixtures/smoke_high_ddr_stitch/`: Sealed Wire-ABI v2 binary test vectors (`image.bin`, `task.json`, `expected_output.bin`, `fp32_ref.npy`) validating Segment MMU Read-Only write-fault protection and 40-bit high-DDR segment boundary stitching.

## Boundaries

- **In Scope**:
  - SpyGlass Lint/CDC/RDC/LP project configuration, 256-PE Formality/Conformal LEC script, and sealed `smoke_*` binary regression fixtures.
- **Out of Scope**:
  - Verilator simulation runner invoking the `smoke_*` fixtures (`rtl/sim/opennpu_smoke.py`).

## Key Contracts & Invariants

- **Immutability of Sealed Signoff Fixtures**: Binary payloads inside `asic/signoff/fixtures/smoke_ro_guard/` and `asic/signoff/fixtures/smoke_high_ddr_stitch/` are cryptographic/bit-exact golden references consumed by `make -C rtl/sim smoke` and must not be altered or polluted with extraneous files.
- **Zero-Waiver Structural Signoff**: Both `spyglass_lint_cdc_rdc.prj` and `lec_256pe_golden.do` must exist and remain non-empty (`> 100` bytes), enforced by `tests/release/test_docs_site.py`.

## Verification & Guardrails

- Verified by `make docs` (`tests/release/test_docs_site.py`) and `make -C rtl/sim lint sim smoke`.
