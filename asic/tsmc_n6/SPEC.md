---
id: rrnpu-asic-tsmc-n6
type: module-design
title: RR-NPU TSMC N6 (1.0 GHz / 0.65V DVFS) Synthesis, SDC & Zero-TDP 6 MB SRAM Flow
status: active
parent: rrnpu-asic-physical
depends-on: [rrnpu-rtl-top, rrnpu-rtl-memory]
implements: [rrnpu-asic-physical]
covers: [asic/tsmc_n6/**]
tags: [asic, tsmc-n6, synthesis, sdc, dvfs, sram-macros]
---

# RR-NPU TSMC N6 (1.0 GHz / 0.65V DVFS) Synthesis, SDC & Zero-TDP 6 MB SRAM Flow

## Responsibility

Defines the turnkey **TSMC N6** physical synthesis, 1.0 GHz + 0.65V DVFS MCMM timing constraints, and Zero-TDP foundry SRAM macro allocation under `asic/tsmc_n6/` for the wearable / AR smart-glasses / high-volume flagship RR-NPU configuration (`rrnpu_n6_1ghz` / `asic_n6_1ghz`):

- `synth_dc_n6.tcl`: Synopsys Design Compiler / Fusion Compiler physical-aware synthesis script enforcing a strict `< 15%` ULvt cell leakage cap, `4 x 256` sub-cluster placement bounds, and `CKLNQD` hierarchical clock gating.
- `opennpu_n6_1ghz.sdc`: MCMM SDC constraints covering `1.0 GHz` nominal (`1.000 ns` @ `0.75 V`) and `650 MHz` ultra-low-power DVFS (`1.538 ns` @ `0.65 V`).
- `sram_macros_n6.json`: Foundry N6 Zero-TDP SRAM macro inventory (`32 x 4096x128b` Simple-2P `1R1W` L1 + `16 x 8192x256b` HD Single-Port `1RW` L2 = `6291456` bytes) and symmetric Left (Core 0) - Center (4 MB L2 + DMA Spine) - Right (Core 1 `PD_CORE1`) floorplan placement guide.

## Boundaries

- **In Scope**:
  - TSMC N6 synthesis Tcl, `1.0 GHz / 650 MHz` DVFS SDC constraints, and N6 SRAM macro & floorplan JSON manifest.
- **Out of Scope**:
  - TSMC N12 `700 MHz` flow (`asic/tsmc_n12/`) and shared UPF/DFT/signoff scripts (`asic/{upf,dft,signoff}/`).

## Key Contracts & Invariants

- **Mandatory Manifest Invariants**: `sram_macros_n6.json` must remain valid UTF-8 JSON with `"zero_tdp_policy": true` and `"total_sram_bytes": 6291456`, matching the `~4.2 mm²` (`3.9-4.6 mm²`) and `~0.49 W` (`~0.38 W` @ `0.65 V` DVFS, `4.096 INT8 TOPS`) N6 PPA baseline.

## Verification & Guardrails

- Verified by `make docs` (`tests/release/test_docs_site.py`) and `tests/unit/test_benchmarks.py`.
