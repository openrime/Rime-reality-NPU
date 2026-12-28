---
id: rrnpu-rtl-top
type: module-design
title: RR-NPU SoC Delivery Top Wrapper, Single-Clock Reset/ICG & Core1 Power-Gating
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-control, rrnpu-rtl-dma, rrnpu-rtl-memory, rrnpu-rtl-pe, rrnpu-rtl-vpu]
references: [rrnpu-asic-upf]
implements: [rrnpu-rtl-architecture]
covers: [rtl/top/**]
tags: [rtl, soc-top, icg, arsr, power-gating]
---

# RR-NPU SoC Delivery Top Wrapper, Single-Clock Reset/ICG & Core1 Power-Gating

## Responsibility

Owns the top-level SoC integration wrappers, architectural parameter package, single-clock reset/clock-gating primitives, and Core 1 power-gating sequencer under `rtl/top/`:

- `rrnpu_subsystem_top.sv`: Canonical SoC IP delivery wrapper (`RRNPU_DESIGN_TOP=rrnpu_subsystem_top`) exposing parameterized `NUM_CORES`, `CLUSTERS_PER_CORE`, `VPU_SLICES`, `L1_BYTES_PER_CORE`, `L2_SHARED_BYTES`, `AXI_DATA_W`, and `PA_W` ports.
- `opennpu_subsystem_top.sv`: Dual-core (`2x1024` MAC baseline) autonomous ASIC subsystem top integrating Core 0 (`PD_TOP` always-on), Core 1 (`PD_CORE1` header-switched), 4 MB Shared L2 + 1-to-2 Multicast Crossbar, Unified 128/256-bit AXI4 Perception/Pano DMA, Hardware Command Queue, the `UC_*` hardware autonomous graph sequencer (`u_rv32imc_sched_uc`, with `fw_boot_wr_en` and `rv32_fw_mode_en` tied to `1'b0`), and the dual-priority direct streaming `umq_sqe_*` / `umq_cqe_*` + `isp_frame_trig` queue (`u_doorbell_sqcq`, with `db_wr_valid` tied to `1'b0` and `db_rd_status`/`cqe_mem_wr_pa` left unconnected pending external SoC ring-DMA bridge integration).
- `opennpu_asic_core_1024.sv`, `opennpu_core.sv`, `opennpu_shell.sv`: Per-core 1024-MAC (`4x256`) and single-cluster 256-MAC Wire-ABI core hierarchies.
- `opennpu_asic_pkg.sv`: Authoritative SystemVerilog package defining Wire-ABI constants (`0x4E315047`), opcodes (`OP2`, `OP4`, `OP5`, `OP17`..`OP22`, `OP32`..`OP35`), PE geometry/precision enums, `OP22` target/lens/format enums, SFU opcodes, and crossbar routing modes.
- `opennpu_reset_icg.sv` & `opennpu_clocks.v`: SpyGlass-clean asynchronous-assert / synchronous-deassert reset synchronizer (ARSR), foundry `CKLNQD` Integrated Clock Gating wrapper (`opennpu_icg` with DFT `TE` scan bypass), and `opennpu_core_pg_ctrl` UPF power-switch / clamp-0 isolation handshake sequencer.

## Boundaries

- **In Scope**:
  - Top-level port definitions, subsystem interconnect wiring, global RTL enums/constants, single-clock reset/ICG cells, and `PD_CORE1` power-switch sequencing.
- **Out of Scope**:
  - Internal engine datapaths (`rtl/pe/`, `rtl/vpu/`, `rtl/dma/`, `rtl/memory/`, `rtl/control/`) and foundry Tcl/SDC/UPF constraint scripts (`asic/`).

## Key Contracts & Invariants

- **Strict 1:1 SoC Port Parity**: `rrnpu_subsystem_top.sv` must maintain an exact 1:1 ordered port list (`>= 70` ports) with `opennpu_subsystem_top.sv` and zero added latency (`tests/release/test_pr_architecture_guard.py`).
- **Single-Clock Domain Discipline**: All subsystem sequential logic runs on a single unified `clk` input; legacy FPGA `MMCME4` PLLs and `BUFGCE_DIV` clock dividers are prohibited.
- **Safe `PD_CORE1` Isolation Sequencing**: `core1_iso_clamp_en` must assert before `core1_pwr_switch_on` deasserts during Core 1 power collapse and remain asserted until `core1_pwr_switch_ack` confirms rail restoration.

## Verification & Guardrails

- Verified by `tests/release/test_pr_architecture_guard.py` (`test_soc_top_wrapper_1to1_port_parity`, `test_asic_rtl_synthesizability_and_zero_fpga_primitives`), `make asic-lint`, `make asic-sim`, and `asic/signoff/spyglass_lint_cdc_rdc.prj`.
