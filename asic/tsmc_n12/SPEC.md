---
id: rrnpu-asic-tsmc-n12
type: module-design
title: RR-NPU TSMC N12 (12FFC+ @ 700/800 MHz) Synthesis, SDC & Zero-TDP 6 MB SRAM Flow
status: active
parent: rrnpu-asic-physical
depends-on: [rrnpu-rtl-top, rrnpu-rtl-memory]
implements: [rrnpu-asic-physical]
covers: [asic/tsmc_n12/**]
tags: [asic, tsmc-n12, synthesis, sdc, sram-macros]
---

# RR-NPU TSMC N12 (12FFC+ @ 700/800 MHz) Synthesis, SDC & Zero-TDP 6 MB SRAM Flow

## Responsibility

Defines the turnkey **TSMC N12 (`12FFC+`)** physical synthesis, multi-corner multi-mode (MCMM) timing constraints, and Zero-TDP foundry SRAM macro allocation under `asic/tsmc_n12/` for the sweet-spot robotics/drones/automotive RR-NPU configuration (`rrnpu_n12_700m` / `asic_n12_700m`):

- `synth_dc_n12.tcl`: Synopsys Design Compiler Topographical synthesis flow targeting `rrnpu_subsystem_top` / `opennpu_subsystem_top` with hierarchical `CKLNQD` clock gating and UPF load.
- `opennpu_n12_700m.sdc`: MCMM SDC timing constraints for `700 MHz` nominal (`1.428 ns` @ `0.75 V`) and `800 MHz` boost (`1.250 ns` @ `0.80 V`) single-clock operation.
- `sram_macros_n12.json`: Foundry N12 Zero-TDP SRAM macro inventory (`32 x 4096x128b` Simple-2P `1R1W` for `2 x 1 MB` Private L1 + `16 x 8192x256b` High-Density Single-Port `1RW` for `4 MB` Shared L2 = `6291456` bytes, plus auxiliary 32 KB RV32 TCM and 16 KB `OP22` Pano Tile Cache notes and optional 3 MB L2 die-cap variant).

## Boundaries

- **In Scope**:
  - TSMC N12 synthesis Tcl, `700/800 MHz` SDC constraints, and N12 SRAM macro area/leakage/instance JSON manifest.
- **Out of Scope**:
  - TSMC N6 `1.0 GHz` EUV flow (`asic/tsmc_n6/`) and node-independent UPF/DFT/signoff definitions (`asic/{upf,dft,signoff}/`).

## Key Contracts & Invariants

- **Mandatory Manifest Invariants**: `sram_macros_n12.json` must remain valid UTF-8 JSON with `"zero_tdp_policy": true` and `"total_sram_bytes": 6291456`, matching the `~9.1 mm²` (`8.4-9.9 mm²`) and `~0.62 W` (`2.867 INT8 TOPS`) N12 PPA baseline.

## Verification & Guardrails

- Verified by `make docs` (`tests/release/test_docs_site.py`) and `tests/unit/test_benchmarks.py`.
