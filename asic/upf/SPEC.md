---
id: rrnpu-asic-upf
type: module-design
title: RR-NPU IEEE 1801 UPF 2.1 Multi-Domain Power Intent (PD_TOP & PD_CORE1)
status: active
parent: rrnpu-asic-physical
depends-on: [rrnpu-rtl-top, rrnpu-rtl-memory]
implements: [rrnpu-asic-physical]
covers: [asic/upf/**]
tags: [asic, upf, ieee-1801, power-gating, pd-core1]
---

# RR-NPU IEEE 1801 UPF 2.1 Multi-Domain Power Intent (PD_TOP & PD_CORE1)

## Responsibility

Defines the **IEEE 1801 UPF 2.1 Multi-Domain Power Intent** (`asic/upf/opennpu_subsystem.upf`) for `opennpu_subsystem_top` / `rrnpu_subsystem_top`. Partitioning the subsystem into an always-on domain (`PD_TOP`: Doorbell, RV32IMC scheduler, CmdQueue, Core 0, 4 MB Shared L2, Multicast Crossbar, Unified AXI4 Perception/Pano DMA) and a header-switched power-gated domain (`PD_CORE1`: Core 1 1024-MAC PE array, 32-lane VPU, and 1 MB Private L1 SRAM) enables zero-leakage Core 1 collapse during LPDDR-bandwidth-bound Batch=1 VLM/LLM autoregressive decode.

## Boundaries

- **In Scope**:
  - UPF supply nets/ports, power domains (`PD_TOP`, `PD_CORE1`), coarse-grain header power switch (`SW_CORE1_HDR`), clamp-0 output isolation strategy (`ISO_CORE1_TO_TOP`), and power-state tables (PST).
- **Out of Scope**:
  - Hardware power-switch finite-state-machine sequencing (`rtl/top/opennpu_reset_icg.sv` `opennpu_core_pg_ctrl`) and compiler emission of `SET_CORE1_PG (0x25)` (`python/opennpu/lowering/perception_vlm_asic.py`).

## Key Contracts & Invariants

- **Pin-Accurate RTL Binding**: UPF control signals (`core1_pwr_switch_on`, `core1_pwr_switch_ack`, `core1_iso_clamp_en`) and Core 1 instance paths (`u_npu_core1_pg`) must align 1:1 with `rtl/top/opennpu_subsystem_top.sv` and `rtl/memory/opennpu_mcast_xbar.sv`.
- **Zero Crowbar / Floating-Input Hazard**: All signals crossing `PD_CORE1 -> PD_TOP` must clamp deterministically to `0` whenever `core1_iso_clamp_en` is asserted prior to `SW_CORE1_HDR` shutoff.

## Verification & Guardrails

- Checked structurally by `make docs` (`tests/release/test_docs_site.py`), `asic/signoff/spyglass_lint_cdc_rdc.prj` (SpyGlass LP), and dynamically in `tb_opennpu_asic_subsystem.sv` (`make asic-sim`).
