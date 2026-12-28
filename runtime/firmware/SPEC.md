---
id: rrnpu-runtime-firmware
type: module-design
title: RR-NPU Shared Firmware/Doorbell Wire-ABI & On-Chip RV32IMC Autonomous Scheduler Firmware
status: active
parent: rrnpu-runtime-architecture
depends-on: [rrnpu-rtl-control, rrnpu-rtl-dma]
references: [rrnpu-opennpu-isa]
implements: [rrnpu-runtime-architecture]
covers: [runtime/firmware/**]
tags: [runtime, firmware, rv32imc, fw-abi, graph-plan]
---

# RR-NPU Shared Firmware/Doorbell Wire-ABI & On-Chip RV32IMC Autonomous Scheduler Firmware

## Responsibility

Owns the shared C11 firmware/doorbell binary wire contract (`runtime/firmware/opennpu_fw_abi.h`) and the on-chip **RV32IMC Autonomous Scheduler Micro-Controller Firmware** (`runtime/firmware/opennpu_rv32_fw.c`, `runtime/firmware/Makefile`).

- `opennpu_fw_abi.h`: Single cleanroom `Apache-2.0` binary ABI shared across RV32IMC firmware, `rtl/control/{opennpu_rv32imc_sched_uc,opennpu_doorbell_sqcq}.sv`, `runtime/hal/opennpu_umq.h`, and `python/opennpu/isa/graph_plan.py`. Defines `OPENNPU_GRAPH_PLAN_MAGIC = 0x47525048 ("GRPH")`, 64-byte `opennpu_umq_sqe_t`, 32-byte `opennpu_umq_cqe_t`, 64-byte `opennpu_graph_plan_hdr_t`, 32-byte `opennpu_graph_stage_desc_t`, job classes (`STATIC_VISION = 1`, `RAFT_FLOW = 2`, `GEMMA_PLE_DECODE = 3`, `PANO_VISION = 4`), 16-bit `OP22` configuration packing (`OPENNPU_PANO_PACK_CFG16`), priority classes (`PRIO_ISP_HARD_RT = 0`, `PRIO_VISION_RT = 1`, `PRIO_VLM_BG = 2`), CQE status codes, Doorbell MMIO register offsets (`0x00..0x20`), and RV32 tightly-coupled memory addresses (`ITCM 0x00000000`, `DTCM 0x10000000`, `CSR 0x40000000`).
- `opennpu_rv32_fw.c`: Autonomous scheduling loop executing multi-stage Vision chains, RAFT `OP18`/`OP19` Hardware Command Queue loops, dynamic 40-bit Gemma 4 E2B PLE physical address calculation (`base + layer*stride + token_id*row_bytes`), `OP22` panoramic `NV12` warp + optional vision chaining (or `num_stages = 0` standalone display/bring-up), `PD_CORE1` power-gating control, and clean token-boundary preemption when high-priority ISP/Vision jobs arrive. Compiles both for bare-metal `rv32imc` ITCM/DTCM (`16 KB + 16 KB`) and as an in-process deterministic host mock engine linked into `libopennpu_hal.a`.

## Boundaries

- **In Scope**:
  - Firmware/Doorbell/GraphPlan C11 ABI definitions and on-chip RV32IMC autonomous scheduling logic.
- **Out of Scope**:
  - Host user-space ring memory management and MMIO doorbell wrappers (`runtime/hal/opennpu_umq.c`) and Python `graph_plan.bin` serialization (`python/opennpu/isa/graph_plan.py`).

## Key Contracts & Invariants

- **Compile-Time Struct Size Assertions**: C11 `_Static_assert` enforces `sizeof(opennpu_umq_sqe_t) == 64`, `sizeof(opennpu_umq_cqe_t) == 32`, `sizeof(opennpu_graph_plan_hdr_t) == 64`, and `sizeof(opennpu_graph_stage_desc_t) == 32`.
- **Fail-Closed `OP22` & Plan Validation**: Malformed `graph_plan.bin` headers, non-`NV12` (`> BT.709`) external `OP22` source formats, or unlowered `PANO_LENS_EXT_SLOT (2)` configurations must return `OPENNPU_CQE_STATUS_ERR_BAD_PLAN (2)` without dispatching DMA writes.
- **Manifest Pinning**: Both `opennpu_fw_abi.h` and `opennpu_rv32_fw.c` are SHA-256 pinned in `release/SOURCE_MANIFEST.json` and `CHAIN_SOURCES`.

## Verification & Guardrails

- Verified by `make build`, `make -C runtime test` (`test_opennpu_umq`), GCC/Clang `-std=c11 -Wall -Wextra -Werror -pedantic`, and `tests/release/test_pr_architecture_guard.py`.
