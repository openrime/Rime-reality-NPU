---
id: rrnpu-runtime-firmware
type: module-design
title: RR-NPU Shared Scheduler/Doorbell Wire-ABI & Host C11 Scheduling Reference Model
status: active
parent: rrnpu-runtime-architecture
depends-on: [rrnpu-rtl-control, rrnpu-rtl-dma]
references: [rrnpu-opennpu-isa]
implements: [rrnpu-runtime-architecture]
covers: [runtime/firmware/**]
tags: [runtime, firmware, rv32imc, fw-abi, graph-plan]
---

# RR-NPU Shared Scheduler/Doorbell Wire-ABI & Host C11 Scheduling Reference Model

## Responsibility

Owns the shared C11 scheduler/doorbell binary wire contract (`runtime/firmware/opennpu_fw_abi.h`), the **Host C11 Behavioral Scheduling Reference Model** (`runtime/firmware/opennpu_rv32_fw.c`), and an **optional freestanding RISC-V object compile stub** (`runtime/firmware/Makefile`), distinct from the active on-chip hardware state machine:

- `opennpu_fw_abi.h`: Single cleanroom `Apache-2.0` binary ABI shared across the host C11 reference model, `rtl/control/{opennpu_rv32imc_sched_uc,opennpu_doorbell_sqcq}.sv`, `runtime/hal/opennpu_umq.h`, and `python/opennpu/isa/graph_plan.py`. Defines `OPENNPU_GRAPH_PLAN_MAGIC = 0x47525048 ("GRPH")`, 64-byte `opennpu_umq_sqe_t`, 32-byte `opennpu_umq_cqe_t`, 64-byte `opennpu_graph_plan_hdr_t`, 32-byte `opennpu_graph_stage_desc_t`, job classes (`STATIC_VISION = 1`, `RAFT_FLOW = 2`, `GEMMA_PLE_DECODE = 3`, `PANO_VISION = 4`), 16-bit `OP22` configuration packing (`OPENNPU_PANO_PACK_CFG16`), priority classes (`PRIO_ISP_HARD_RT = 0`, `PRIO_VISION_RT = 1`, `PRIO_VLM_BG = 2`), CQE status codes, and target Doorbell MMIO (`0x00..0x20`) / RV32 local memory (`ITCM 0x00000000`, `DTCM 0x10000000`, `CSR 0x40000000`) address constants.
- `opennpu_rv32_fw.c` (**Host C11 Behavioral Reference Model**): Implements `opennpu_rv32_fw_process_sqe` over an abstract callback table (`opennpu_fw_hw_ops_t`) and links natively into host `libopennpu_hal.a` to mirror the RTL `UC_*` state machine (`rtl/control/opennpu_rv32imc_sched_uc.sv`) for `runtime/hal/opennpu_umq.c` (`mock_mode = 1`) — modeling multi-stage Vision chains, RAFT `OP18`/`OP19` loops, 40-bit Gemma 4 E2B PLE address generation, `OP22` panoramic `NV12` dispatch, `PD_CORE1` power-gating descriptors, and VLM token-boundary preemption.
- `runtime/firmware/Makefile` (**Optional Cross-Compile Object Check Only**): Compiles `opennpu_rv32_fw.c` with `-march=rv32imc -DOPENNPU_RV32_BAREMETAL` (where `opennpu_rv32_fw_boot_loop` is an infinite `wfi` placeholder) into an unlinked relocatable object `build/opennpu_rv32_fw.o`, without a linker script, startup CRT, concrete MMIO `opennpu_fw_hw_ops_t` backend, or bootable ITCM binary image.

## Boundaries

- **In Scope**:
  - SQE/CQE/GraphPlan C11 ABI definitions (`opennpu_fw_abi.h`), the host-linked C11 behavioral scheduling model (`opennpu_rv32_fw_process_sqe`), and optional `rv32imc` freestanding syntax/object compilation (`build/opennpu_rv32_fw.o`).
- **Out of Scope / Pending Future Capabilities (Not Deployed on RTL)**:
  - **On-chip execution of compiled C firmware**: In `rtl/top/opennpu_subsystem_top.sv`, `fw_boot_wr_en` and `rv32_fw_mode_en` are hard-tied to `1'b0`, so actual RTL scheduling runs exclusively on the hardcoded `UC_*` state machine in `opennpu_rv32imc_sched_uc.sv` (whose optional `rv32_fw_mode_en` path implements only a `pc + 4` integer ALU/MUL stub lacking load/store, branch/jump, compressed `RV32C` support, and Command Queue/CQE MMIO bridges). Modifying and cross-compiling `opennpu_rv32_fw.c` **will not alter RTL chip scheduling behavior**; full ITCM firmware boot, complete RV32IMC instruction/MMIO execution, and linked ITCM image generation remain unimplemented future capabilities.
  - Host user-space ring wrappers (`runtime/hal/opennpu_umq.c`) and Python `graph_plan.bin` serialization (`python/opennpu/isa/graph_plan.py`).

## Key Contracts & Invariants

- **Compile-Time Struct Size Assertions**: C11 `_Static_assert` enforces `sizeof(opennpu_umq_sqe_t) == 64`, `sizeof(opennpu_umq_cqe_t) == 32`, `sizeof(opennpu_graph_plan_hdr_t) == 64`, and `sizeof(opennpu_graph_stage_desc_t) == 32`.
- **Behavioral Parity with RTL `UC_*` FSM & Fail-Closed Validation**: `opennpu_rv32_fw_process_sqe` must stay behaviorally aligned with `opennpu_rv32imc_sched_uc.sv` (`UC_*` states), returning `OPENNPU_CQE_STATUS_ERR_BAD_PLAN (2)` without dispatching DMA writes on unknown job types, non-`NV12` (`> BT.709`) external `OP22` inputs, or unlowered `PANO_LENS_EXT_SLOT (2)` configurations.
- **Manifest Pinning**: Both `opennpu_fw_abi.h` and `opennpu_rv32_fw.c` are SHA-256 pinned in `release/SOURCE_MANIFEST.json` and `CHAIN_SOURCES`.

## Verification & Guardrails

- Verified on the **host C11 behavioral model and ABI structs** by `make build`, `make -C runtime test` (`test_opennpu_umq` in `mock_mode = 1`), GCC/Clang `-std=c11 -Wall -Wextra -Werror -pedantic`, and `tests/release/test_pr_architecture_guard.py`. *(Note: these host tests verify the C behavioral reference model only and do not establish bare-metal C firmware execution on RTL.)*
