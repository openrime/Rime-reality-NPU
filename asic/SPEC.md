---
id: rrnpu-asic-physical
type: architecture-design
title: RR-NPU TSMC N12 & N6 Physical Implementation, UPF, DFT & Signoff Architecture
status: active
parent: rrnpu-root
depends-on: [rrnpu-rtl-architecture]
references: [rrnpu-system-architecture]
implements: [rrnpu-root]
covers: [asic/README.md]
tags: [asic, tsmc-n12, tsmc-n6, upf, dft, signoff]
---

# RR-NPU TSMC N12 & N6 Physical Implementation, UPF, DFT & Signoff Architecture

## Responsibility

Governs the commercial foundry physical implementation, timing constraints, multi-domain power intent, DFT/MBIST insertion, and formal/structural signoff flows under `asic/` for taping out `opennpu_subsystem_top` / `rrnpu_subsystem_top` ($2 \times 1024$ MAC, 64-lane VPU, 6 MB Zero-TDP SRAM) on **TSMC N12 (`12FFC+`)** and **TSMC N6**.

## Boundaries

- **In Scope**:
  - Node-specific synthesis scripts, MCMM SDC constraints, and foundry SRAM macro allocation ledgers (`asic/tsmc_n12/`, `asic/tsmc_n6/`).
  - IEEE 1801 UPF 2.1 multi-domain power intent (`asic/upf/`), scan/MBIST/eFuse DFT specifications (`asic/dft/`), and SpyGlass Lint/CDC/RDC/LP + Formality 0-ULP LEC signoff suites (`asic/signoff/`).
- **Out of Scope**:
  - Functional RTL microarchitecture implementation (owned by `rtl/`).
  - Proprietary foundry PDK `.db`/`.lef`/`.lib` binary deliverables (external to repository cleanroom).

## Key Contracts & Invariants

- **Zero-TDP 6 MB Compute SRAM Envelope**: Both `asic/tsmc_n12/sram_macros_n12.json` and `asic/tsmc_n6/sram_macros_n6.json` must declare `"zero_tdp_policy": true` and `"total_sram_bytes": 6291456` (`2 x 1 MB` Simple-2P `1R1W` Private L1 + `4 MB` High-Density Single-Port `1RW` Shared L2), enforced by `tests/release/test_docs_site.py`.
- **Symmetric Left-Center-Right Floorplan**: Physical floorplanning places Core 0 on the left (`PD_TOP` always-on), the 16 Shared L2 SP macros + 1-to-2 Multicast Crossbar + 256-bit AXI4 Perception/Pano DMA spine in the center, and Core 1 on the right (`PD_CORE1` header-switched power-gated domain).
- **Dual-Node PPA Targets (85C Typical, 50% Utilization)**:
  - **TSMC N12 (`700 MHz` nominal / `800 MHz` boost)**: `2.867 INT8 TOPS`, `~9.1 mm²` median area, `~0.62 W` active power (`~2.3 eTOPS/W`), `60%-70%` NRE reduction vs. N6.
  - **TSMC N6 (`1.0 GHz` @ `0.75V` / `650 MHz` @ `0.65V` DVFS)**: `4.096 INT8 TOPS`, `~4.2 mm²` median area, `~0.49 W` active power (`~4.2-5.3 eTOPS/W`), `< 15%` ULvt cell cap.

## Verification & Guardrails

- `make docs` (`tests/release/test_docs_site.py`): Verifies existence, non-empty size, `zero_tdp_policy`, and `6291456`-byte SRAM invariants across all 10 required ASIC signoff artifacts.
- `tests/unit/test_benchmarks.py`: Cross-checks TSMC N12 and N6 PPA invariants against `benchmarks/receipts/asic_n12_n6_ppa_baseline.json`.
