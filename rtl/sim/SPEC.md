---
id: rrnpu-rtl-sim
type: module-design
title: RR-NPU Dual-Scope Verilator Testbenches (256-PE Golden & 2x1024 Subsystem)
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-top, rrnpu-rtl-pe, rrnpu-rtl-vpu, rrnpu-rtl-dma, rrnpu-rtl-control]
references: [rrnpu-opennpu-verifier, rrnpu-asic-signoff]
covers: [rtl/sim/**]
tags: [rtl, verilator, simulation, testbench, smoke]
---

# RR-NPU Dual-Scope Verilator Testbenches (256-PE Golden & 2x1024 Subsystem)

## Responsibility

Provides the dual-scope cycle-accurate Verilator verification harnesses, build rules, and smoke runners under `rtl/sim/`:

- `tb_opennpu_top.sv` (`opennpu_sim`): Single-cluster 256-PE 0-ULP OpenNPU Wire-ABI (`0x4E315047`) golden core testbench supporting full binary stage capture (`opennpu verify --rtl`), Segment MMU RO-fault guard tests (`smoke_ro_guard`), and high-DDR stitch tests (`smoke_high_ddr_stitch`).
- `tb_opennpu_asic_subsystem.sv` (`opennpu_asic_sim`): Full `2x1024` MAC (`rrnpu_subsystem_top` / `opennpu_subsystem_top`) autonomous ASIC subsystem testbench exercising 6 MB Zero-TDP SRAM, 1-to-2 Multicast Crossbar, `TP=2` L2 atomic All-Reduce, `OP18` 2D GridSample, `OP19` 3x3 Unfold, `OP22` Panoramic Projection (`NV12` -> phase-aligned `RGB8` -> L2 + `NV12` DDR + CRC-32), the `UC_*` hardware autonomous sequencer (`opennpu_rv32imc_sched_uc`), direct streaming `umq_sqe_*`/`umq_cqe_*` + `isp_frame_trig` dual-priority submission, and `PD_CORE1` power-gating handshakes.
- `opennpu_smoke.py` & `rtl/sim/Makefile`: Automated Verilator (`>= 5.026` `--timing`) lint, parallel C++ build (`JOBS`), and golden fixture smoke execution.

## Boundaries

- **In Scope**:
  - Simulation-only SystemVerilog testbenches, DPI/AXI memory responder models, `rtl/sim/Makefile`, and `opennpu_smoke.py`.
- **Out of Scope**:
  - Synthesizable ASIC RTL (strictly confined to `rtl/{top,control,dma,memory,pe,arith,vpu}/`).

## Key Contracts & Invariants

- **Verilator `>= 5.026` `--timing` Compatibility**: Both `lint` and `asic-lint` targets must pass Verilator strict lint with zero warnings/errors on Verilator 5.026+ (validated on 5.054 in CI).
- **0-ULP Bit-Exactness on Golden Fixtures**: `make -C rtl/sim smoke` must match `expected_output.bin` byte-for-byte on `asic/signoff/fixtures/smoke_ro_guard` and `smoke_high_ddr_stitch`.

## Verification & Guardrails

- Executed in `.github/workflows/ci.yml` job `rtl-verilator-dual-scope` (`make -C rtl/sim lint sim smoke` and `make asic-lint asic-sim`).
