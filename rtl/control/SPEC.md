---
id: rrnpu-rtl-control
type: module-design
title: RR-NPU Lock-Free SQ/CQ Doorbell, RV32IMC Scheduler uC & Hardware Command Queue
status: active
parent: rrnpu-rtl-architecture
depends-on: [rrnpu-rtl-memory]
references: [rrnpu-runtime-firmware, rrnpu-runtime-hal]
implements: [rrnpu-rtl-architecture]
covers: [rtl/control/**]
tags: [rtl, rv32imc, doorbell, sqcq, cmd-queue, preemption]
---

# RR-NPU Lock-Free SQ/CQ Doorbell, RV32IMC Scheduler uC & Hardware Command Queue

## Responsibility

Implements the two-tier control plane of **RR-NPU** under `rtl/control/`:

1. **Subsystem Autonomous Scheduling & Zero-Syscall Doorbell**:
   - `opennpu_doorbell_sqcq.sv`: Lock-free user-mode 64-byte SQE / 32-byte CQE shared-memory ring interface (`0x00..0x20` MMIO window), dual-priority queue arbitration (`Priority 0/1` ISP/Vision strictly ahead of `Priority >= 2` VLM), coalesced MSI/IRQ generation, and direct Camera ISP hardware frame-sync trigger (`isp_frame_trig` + `isp_preset_sqe` -> 0 CPU wakeups).
   - `opennpu_rv32imc_sched_uc.sv`: Single-clock on-chip RV32IMC autonomous scheduler micro-controller (`~45K` gates, `16 KB ITCM + 16 KB DTCM` Zero-TDP Single-Port SRAM, `WFI` clock gating) executing multi-stage Vision graphs, dynamic 40-bit Gemma 4 PLE physical address generation, and clean VLM token-boundary preemption yields (`OPENNPU_CQE_STATUS_PREEMPTED_YIELD`).
   - `opennpu_cmd_queue.sv`: 128-bit descriptor Hardware Command Queue executing autonomous `LOOP_BEGIN`/`LOOP_END` iterations (RAFT 6-12 ConvGRU loops), dual-core + async `OP17` PLE barriers (`HW_BARRIER`), `OP22` panoramic warp-to-vision chaining, and `SET_CORE1_PG (0x25)` power-gating commands.
2. **Per-Core 64-Byte Wire-ABI Instruction Fetch, Validation & 3-Engine Dispatch**:
   - `opennpu_axil_control.sv`, `opennpu_control.sv`, `opennpu_task_control.sv`, `opennpu_task_table.sv`, `opennpu_page_control.sv`, `opennpu_fetch.sv`, `opennpu_record_check.sv`, `opennpu_engine_dispatch.sv`, `opennpu_engine_grant.sv`: Decode 4 KB Program v2 pages (`MAGIC = 0x4E315047`), enforce hardware record legality and sticky `FIRST_ERR_DIAG (0x098)` quarantine on malformed descriptors, and issue dependency-tracked commands across `Engine.PE (0)`, `Engine.COMP (1)`, and `Engine.DMA (2)`.

## Boundaries

- **In Scope**:
  - AXI4-Lite CSR slave decoding, user-mode SQ/CQ doorbell rings, on-chip RV32IMC control island, Hardware Command Queue sequencing, Wire-ABI page fetch/check, and 3-engine token grant/barrier synchronization.
- **Out of Scope**:
  - C11 RV32IMC firmware source code (`runtime/firmware/opennpu_rv32_fw.c`) and host user-space ring drivers (`runtime/hal/opennpu_umq.c`).

## Key Contracts & Invariants

- **Binary ABI Alignment with Firmware & HAL**: Doorbell MMIO offsets (`0x00..0x20`), 512-bit SQE (`opennpu_umq_sqe_t`), 256-bit CQE (`opennpu_umq_cqe_t`), and RV32 local memory map (`ITCM @ 0x00000000`, `DTCM @ 0x10000000`, `CSR @ 0x40000000`) must match `runtime/firmware/opennpu_fw_abi.h` bit-for-bit.
- **Non-Destructive Token-Boundary Preemption**: High-priority `PRIO_ISP_HARD_RT (0)` or `PRIO_VISION_RT (1)` arrivals must never corrupt in-flight VLM KV cache state; preemption occurs cleanly at stage/token boundaries.
- **Fail-Closed Record Validation**: Illegal opcodes, misaligned SRAM/DDR addresses, or invalid flag combinations must raise core status `REJECTED`/`FATAL` and latch `FIRST_ERR_DIAG` without issuing corrupting writes.

## Verification & Guardrails

- Verified via `make -C rtl/sim lint smoke`, `make asic-lint asic-sim`, `runtime/hal/test_opennpu_umq.c`, `runtime/hal/test_opennpu_asic_cmdq.c`, and `model_eval/cases/concurrent_preemption/`.
