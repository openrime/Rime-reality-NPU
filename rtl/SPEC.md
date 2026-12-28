---
id: rrnpu-rtl-architecture
type: architecture-design
title: RR-NPU Parameterized Single-Clock SystemVerilog ASIC RTL Architecture
status: active
parent: rrnpu-root
references: [rrnpu-system-architecture, rrnpu-asic-physical]
implements: [rrnpu-root]
covers: [rtl/README.md]
tags: [rtl, systemverilog, single-clock, zero-tdp, multi-precision]
---

# RR-NPU Parameterized Single-Clock SystemVerilog ASIC RTL Architecture

## Responsibility

Defines the top-level hardware architecture for all SystemVerilog/Verilog RTL modules under `rtl/`, implementing the parameterized, unified single-clock, multi-precision **Rime-reality-NPU** (**RR-NPU**) ASIC subsystem (`1x256` golden cluster up to `2x1024` baseline and `4x1024` scale-out). Coordinates the six hardware domains (`rtl/top`, `rtl/control`, `rtl/dma`, `rtl/memory`, `rtl/pe` + `rtl/arith`, `rtl/vpu`) and dual-scope Verilator verification harnesses (`rtl/sim`).

## Boundaries

- **In Scope**:
  - Synthesizable SystemVerilog/Verilog hardware design across `rtl/top/`, `rtl/control/`, `rtl/dma/`, `rtl/memory/`, `rtl/pe/`, `rtl/arith/`, and `rtl/vpu/`.
  - Cycle-accurate Verilator simulation testbenches and smoke runners under `rtl/sim/`.
- **Out of Scope**:
  - Process-specific foundry Tcl synthesis scripts, SDC timing files, UPF power-intent files, and SpyGlass/Formality project scripts (owned by `asic/`).
  - C11 RV32IMC firmware source and host user-mode HAL (owned by `runtime/`).

## Key Contracts & Invariants

- **Pure ASIC Synthesizability (Zero FPGA Primitives)**: No file in `rtl/` outside `rtl/sim/` may reference Xilinx/FPGA primitives or attributes (`MMCME4`, `MMCME4_ADV`, `BUFGCE_DIV`, `use_dsp`, `ram_style`, `rom_style`, `X_INTERFACE_INFO`) or simulation-only `$readmemh`. Every RTL source file must have balanced `module`/`endmodule` or `package`/`endpackage` declarations (`tests/release/test_pr_architecture_guard.py`).
- **Unified Single-Clock Synchronous Topology**: Eliminates legacy 1:2 `shell_clk`/`matrix_clk` asynchronous boundaries in favor of a single `clk` domain (`700/800 MHz` @ TSMC N12, `1.0 GHz` @ TSMC N6) with SpyGlass-clean ARSR reset synchronization and hierarchical foundry `CKLNQD` Integrated Clock Gating (`opennpu_icg`).
- **Zero True-Dual-Port (Zero-TDP) Memory Policy**: All on-chip SRAM wrappers instantiate strictly Single-Port (`1RW` for 4 MB Shared L2, 32 KB RV32 TCM, 16 KB `OP22` Pano Tile Cache) or Simple-2P (`1R1W` for `2 x 1 MB` Private L1) foundry macros with MBIST and eFuse repair pins; all VPU LUTs use 0-ULP combinational/registered standard-cell `case` ROMs.
- **Scheme-A SoC Top Parity**: `rtl/top/rrnpu_subsystem_top.sv` wraps `rtl/top/opennpu_subsystem_top.sv` with strict 1:1 port parity (`>= 70` ports) and zero gate/latency overhead.

## Verification & Guardrails

- `tests/release/test_pr_architecture_guard.py`: Statically audits all `>= 60` synthesizable `.sv`/`.v` files for forbidden FPGA tokens, `$readmemh`, module balance, and `rrnpu_subsystem_top` 1:1 port parity.
- `make sim` & `make -C rtl/sim lint smoke`: Verilator `--timing` lint and 0-ULP 256-PE Wire-ABI golden regression.
- `make asic-lint asic-sim`: Verilator strict lint and full `2x1024` autonomous subsystem smoke test.
