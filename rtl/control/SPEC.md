---
id: rrnpu-rtl-control
type: module-design
title: RR-NPU Direct SQE/CQE Queue, UC_* Hardware Sequencer & Command Queue
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-memory]
references: [rrnpu-runtime-firmware, rrnpu-runtime-hal]
implements: [rrnpu-rtl-architecture]
covers: [rtl/control/**]
tags: [rtl, rv32imc, doorbell, sqcq, cmd-queue, preemption]
---

# RR-NPU Direct SQE/CQE Queue, UC_* Hardware Sequencer & Command Queue

## Responsibility

Implements the two-tier control plane of **RR-NPU** under `rtl/control/`:

1. **Subsystem Autonomous Hardware Sequencer & Direct SQE/CQE Stream Queue (with Unwired Doorbell/RV32 Firmware Integration Targets)**:
   - `opennpu_doorbell_sqcq.sv`: Implements dual-priority on-chip SQE queues (`hi_q` for `Priority 0/1` ISP/Vision strictly ahead of `lo_q` for `Priority >= 2` VLM), direct 512-bit streaming SQE ingestion (`sqe_in_valid/ready/data`, exposed at top level as `umq_sqe_*`), direct Camera ISP hardware frame-sync trigger (`isp_frame_trig_pulse` + `isp_preset_sqe` -> 0 CPU wakeups), direct 256-bit CQE completion streaming (`cqe_mem_wr_valid/ready/data`, exposed as `umq_cqe_*`), and `msi_irq_pulse` coalescing. **Current RTL Integration Boundary**: `db_wr_*` registers only latch `sq_base_pa`, `cq_base_pa`, `ring_mask`, `sq_tail_db`, `cq_head_ack`, and `irq_coalesce_thresh` and compute `cqe_mem_wr_pa` without internal AXI DMA logic to fetch SQEs from shared memory or write CQEs back to DDR; furthermore, `rtl/top/opennpu_subsystem_top.sv` hard-ties `db_wr_valid = 1'b0` and leaves `db_rd_status` and `cqe_mem_wr_pa` unconnected. Shared-memory MMIO doorbell triggering (`0x14`), AXI SQ ring fetch, and AXI CQ ring writeback are **unwired SoC integration targets**; active RTL integration uses the direct `umq_sqe_*` / `umq_cqe_*` streaming ports (or `isp_frame_trig`).
   - `opennpu_rv32imc_sched_uc.sv`: Instantiates `16 KB ITCM + 16 KB DTCM` Zero-TDP Single-Port SRAMs (`WFI` clock-gated) alongside a **built-in hardened `UC_*` SystemVerilog state machine** (`UC_WFI_IDLE` through `UC_POST_CQE`) and dedicated combinational `cur_ple_pa` address generator that execute all active on-chip scheduling (multi-stage Vision chaining, RAFT loops, Gemma 4 PLE address generation, `OP22` panoramic dispatch, `PD_CORE1` power-gating commands, and clean VLM token-boundary preemption yields `OPENNPU_CQE_STATUS_PREEMPTED_YIELD`). **Current RTL Integration Boundary**: `rtl/top/opennpu_subsystem_top.sv` hard-ties `fw_boot_wr_en = 1'b0` and `rv32_fw_mode_en = 1'b0`, and the optional `rv32_fw_mode_en` datapath decodes only a non-branching `pc_q + 4` integer ALU/MUL subset (`LUI`, `AUIPC`, basic `OP-IMM`, `OP`/`MUL` until `WFI`) without load/store, branch/jump, compressed `RV32C` decoding, or Command Queue/CQE control bridges. Executing compiled C firmware from ITCM is a **pending future capability**, not an active RTL path.
   - `opennpu_cmd_queue.sv`: 128-bit descriptor Hardware Command Queue executing autonomous `LOOP_BEGIN`/`LOOP_END` iterations (RAFT 6-12 ConvGRU loops), dual-core + async `OP17` PLE barriers (`HW_BARRIER`), `OP22` panoramic warp-to-vision chaining, and `SET_CORE1_PG (0x25)` power-gating commands.
2. **Per-Core 64-Byte Wire-ABI Instruction Fetch, Validation & 3-Engine Dispatch**:
   - `opennpu_axil_control.sv`, `opennpu_control.sv`, `opennpu_task_control.sv`, `opennpu_task_table.sv`, `opennpu_page_control.sv`, `opennpu_fetch.sv`, `opennpu_record_check.sv`, `opennpu_engine_dispatch.sv`, `opennpu_engine_grant.sv`: Decode 4 KB Program v2 pages (`MAGIC = 0x4E315047`), enforce hardware record legality and sticky `FIRST_ERR_DIAG (0x098)` quarantine on malformed descriptors, and issue dependency-tracked commands across `Engine.PE (0)`, `Engine.COMP (1)`, and `Engine.DMA (2)`.

## Boundaries

- **In Scope**:
  - Per-core AXI4-Lite CSR slave decoding, direct `umq_sqe_*`/`umq_cqe_*` + `isp_frame_trig` dual-priority SQE/CQE queues, `UC_*` autonomous hardware graph sequencer (plus TCM wrappers and placeholder CSR/ALU stubs for future doorbell/RV32IMC expansion), Hardware Command Queue sequencing, Wire-ABI page fetch/check, and 3-engine token grant/barrier synchronization.
- **Out of Scope**:
  - AXI shared-memory SQ ring fetchers, AXI CQ memory writeback masters, top-level AXI-Lite routing to `u_doorbell_sqcq.db_wr_*` or `u_rv32imc_sched_uc.fw_boot_*`, and full RV32IMC load/store/branch/compressed ISA execution of compiled C firmware (all pending future SoC/RTL integration).
  - Host C11 behavioral scheduling model (`runtime/firmware/opennpu_rv32_fw.c`) and host user-space ring library (`runtime/hal/opennpu_umq.c`).

## Key Contracts & Invariants

- **Binary SQE/CQE Packet Alignment with Host Model & HAL**: The 512-bit SQE (`opennpu_umq_sqe_t`) and 256-bit CQE (`opennpu_umq_cqe_t`) bitfields consumed/emitted by `opennpu_doorbell_sqcq.sv` and `opennpu_rv32imc_sched_uc.sv` (`UC_*` FSM) — as well as the target Doorbell MMIO offset constants (`0x00..0x20`) reserved for future SoC ring-bridge wiring — must match `runtime/firmware/opennpu_fw_abi.h` bit-for-bit.
- **Non-Destructive Token-Boundary Preemption**: High-priority `PRIO_ISP_HARD_RT (0)` or `PRIO_VISION_RT (1)` arrivals on `isp_frame_trig` or `umq_sqe_*` must never corrupt in-flight VLM KV cache state; preemption occurs cleanly at stage/token boundaries in `UC_PLE_DECODE_LYR`.
- **Fail-Closed Record Validation**: Illegal opcodes, misaligned SRAM/DDR addresses, or invalid flag combinations must raise core status `REJECTED`/`FATAL` and latch `FIRST_ERR_DIAG` without issuing corrupting writes.

## Verification & Guardrails

- Verified via `make -C rtl/sim lint smoke`, `make asic-lint asic-sim` (driving the direct `umq_sqe_*`/`umq_cqe_*`/`isp_frame_trig` ports and `UC_*` hardware FSM in `tb_opennpu_asic_subsystem.sv`), `runtime/hal/test_opennpu_asic_cmdq.c`, and host behavioral parity tests in `runtime/hal/test_opennpu_umq.c` and `model_eval/cases/concurrent_preemption/`.
