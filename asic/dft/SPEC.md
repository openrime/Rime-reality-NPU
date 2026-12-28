---
id: rrnpu-asic-dft
type: module-design
title: RR-NPU Domain-Isolated Scan Compression, ICG Hookup & 6 MB MBIST/eFuse Repair
status: active
parent: rrnpu-asic-physical
depends-on: [rrnpu-rtl-top, rrnpu-rtl-memory, rrnpu-asic-upf]
implements: [rrnpu-asic-physical]
covers: [asic/dft/**]
tags: [asic, dft, scan, mbist, efuse-repair]
---

# RR-NPU Domain-Isolated Scan Compression, ICG Hookup & 6 MB MBIST/eFuse Repair

## Responsibility

Specifies the **Design-for-Test (DFT), Scan Compression, On-Chip Clock Controller (OCC), and Full-Speed SRAM MBIST + eFuse Redundancy Repair** architecture (`asic/dft/mbist_dft_spec.tcl`) for TSMC N12 and TSMC N6 manufacturing test.

## Boundaries

- **In Scope**:
  - Power-domain-isolated scan chain compression (`32 -> 128` chains across `PD_TOP` and `PD_CORE1`), `opennpu_icg` `TE` scan-enable hookup, asynchronous reset DFT bypass (`dft_scan_mode`, `dft_scan_rst_n`), and at-speed BIST + row/column redundancy repair (`mbist_*`, `repair_fuse_cfg[7:0]`) across all 6 MB L1/L2, 32 KB RV32 TCM, and 16 KB Pano Tile Cache foundry SRAMs.
- **Out of Scope**:
  - RTL functional wrappers exposing the `dft_*`, `mbist_*`, and `repair_fuse_cfg` ports (`rtl/top/rrnpu_subsystem_top.sv` and `rtl/memory/opennpu_sram_wrappers.sv`).

## Key Contracts & Invariants

- **Domain-Aware Scan Isolation**: Scan chains inside `PD_CORE1` must remain cleanly isolated or bypassed when testing `PD_TOP` in Core-1-collapsed power modes.
- **100% Foundry Macro BIST Coverage**: Every Simple-2P (`1R1W`) and Single-Port (`1RW`) SRAM wrapper instance must connect to the top-level MBIST collar and `repair_fuse_cfg[7:0]` bus without ungrouped inferred memories.

## Verification & Guardrails

- Verified by `make docs` (`tests/release/test_docs_site.py`) and port-level lint in `make asic-lint`.
