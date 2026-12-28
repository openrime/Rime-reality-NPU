---
id: rrnpu-runtime-hal
type: module-design
title: RR-NPU User-Mode SQ/CQ Ring HAL, Pluggable Allocator & Core/MMU Driver
status: active
parent: rrnpu-runtime-architecture
depends-on: [rrnpu-runtime-firmware, rrnpu-rtl-control, rrnpu-rtl-memory]
implements: [rrnpu-runtime-architecture]
covers: [runtime/hal/**]
tags: [runtime, hal, umq, allocator, seg-mmu, zero-syscall]
---

# RR-NPU User-Mode SQ/CQ Ring HAL, Pluggable Allocator & Core/MMU Driver

## Responsibility

Implements the **100% Apache-2.0 Hardware Abstraction Layer (HAL), User-Mode SQ/CQ Ring Helpers (`UMQ`), Hardware Command Queue Builder, and Pluggable Physical Segment Allocator** under `runtime/hal/`:

- `opennpu_umq.h`, `opennpu_umq.c`, & branded `rrnpu_umq.h`: User-mode shared-memory `SQ/CQ` ring data structures, 64-byte SQE builders for `STATIC_VISION`, `RAFT_FLOW`, `GEMMA_PLE_DECODE`, and `PANO_VISION` (`OP22`, including calibration/coarse-mesh PA attachment, signed `Q2.14` `UnifiedSphere` `xi_t`, and bit-exact mock LPDDR `NV12` projection + IEEE 802.3 CRC-32), Camera ISP trigger preset builders (`opennpu_umq_bind_isp_trigger`), and in-process `mock_mode = 1` execution (`mock_drain_doorbell` -> `opennpu_rv32_fw_process_sqe`). **Hardware Integration Boundary (`mock_mode = 0`)**: The non-mock path writes SQEs to shared memory and pokes MMIO offset `0x14` (`OPENNPU_DB_REG_SQ_TAIL_DOORBELL`), targeting an external SoC AXI-Lite doorbell + AXI SQ-fetch / CQ-writeback bridge that is **not yet wired in current RTL** (`opennpu_subsystem_top.sv` ties `db_wr_valid = 1'b0` and `opennpu_doorbell_sqcq.sv` has no shared-memory DMA reader, exposing only direct `umq_sqe_*` / `umq_cqe_*` streams). Driving current RTL without that external SoC bridge will not trigger tasks or populate shared-memory CQ entries via `0x14` MMIO stores.
- `opennpu_allocator.c` & `opennpu_mem_abi.h`: Pure `Apache-2.0` user-space physical 16 MiB segment allocator supporting RTOS/bare-metal `CARVEOUT`, ACE-Lite/SLC `IO_COHERENT`, and mainline Linux/Android `/dev/dma_heap` (eliminating all `GPL-2.0` custom kernel driver dependencies).
- `opennpu_asic_cmdq.h` & `opennpu_asic_cmdq.c`: 128-bit Hardware Command Queue descriptor encoders (`LOOP_BEGIN`, `LOOP_END`, `HW_BARRIER`, `SET_CORE1_PG`, async DMA dispatch).
- `opennpu_hal.h`, `opennpu_hal.c`, `opennpu_lifecycle.h`: Core CSR (`0x000..0x0FF`) and 4-context 40-bit Segment MMU (`0x100..0x7FF`) driver, strict sticky `FIRST_ERR_DIAG (0x098)` quarantine and single-task poison recovery discipline, and deterministic register-level mock state (`opennpu_hal_mock_state_t`).
- `opennpu_power.h`, `opennpu_power.c`, `opennpu_receipt.h`: Board rail power telemetry (`hwmon`) and cryptographic execution receipt schemas.
- `test_opennpu_{allocator,asic_cmdq,hal,power,umq}.c`: Comprehensive C11 self-test suites.

## Boundaries

- **In Scope**:
  - User-space SQE/CQE ring helpers (`mock_mode = 1` active in-process loopback; `mock_mode = 0` shared-memory/MMIO client surface), Core/Seg-MMU MMIO register drivers, physical segment allocation, sticky-fault quarantine discipline, and HAL unit tests.
- **Out of Scope**:
  - RTL shared-memory SQ ring fetchers, CQ memory writeback engines, and top-level AXI-Lite routing to Doorbell CSRs (unwired in `opennpu_subsystem_top.sv` / `opennpu_doorbell_sqcq.sv`, which currently expose only direct `umq_sqe_*` / `umq_cqe_*` streams).
  - Multi-stage bundle manifest parsing and inter-stage tensor patching (`runtime/runner/`) and GGML tensor graph dispatch (`runtime/llama_backend/`).

## Key Contracts & Invariants

- **Quarantine-on-Loss-of-Lease / Fault**: Once `opennpu_hal_t.quarantined` is set due to an unexpected MMU fault, timeout failure, or DMA lease loss, the HAL refuses further dispatches and never silently auto-recovers.
- **Strict C11 Header Cleanliness**: `rrnpu_umq.h` and `opennpu_umq.h` must pass standalone `-std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` checks under GCC and Clang (`ci.yml`).
- **Source Manifest SHA-256 Binding**: All production `.c`/`.h` files in `runtime/hal/` (excluding `rrnpu_umq.h` brand alias and `test_*.c`) are SHA-256 pinned in `release/SOURCE_MANIFEST.json`.

## Verification & Guardrails

- Verified by `make -C runtime test` (GCC + Clang) and `.github/workflows/ci.yml` (`runtime-c11-gcc-clang`).
