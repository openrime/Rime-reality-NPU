---
id: rrnpu-rtl-memory
type: module-design
title: RR-NPU Zero-TDP 6 MB Foundry SRAM, 1-to-2 Multicast Crossbar, TP=2 L2 & 40-Bit Seg-MMU
status: active
parent: rrnpu-rtl-architecture
references: [rrnpu-asic-tsmc-n12, rrnpu-asic-tsmc-n6, rrnpu-asic-dft]
implements: [rrnpu-rtl-architecture]
covers: [rtl/memory/**]
tags: [rtl, sram, zero-tdp, l1, l2, multicast, seg-mmu]
---

# RR-NPU Zero-TDP 6 MB Foundry SRAM, 1-to-2 Multicast Crossbar, TP=2 L2 & 40-Bit Seg-MMU

## Responsibility

Implements the on-chip Zero-TDP SRAM hierarchy, central multicast/reduction interconnect, credit-managed bank arbitration, and 40-bit Segment MMU under `rtl/memory/`:

- `opennpu_sram_wrappers.sv`: Foundry-portable behavioral/macro wrappers for High-Speed Simple-2P (`1R1W`) and High-Density Single-Port (`1RW`) SRAMs with integrated MBIST (`mbist_en`, `mbist_we`, `mbist_addr`, `mbist_wdata`), eFuse redundancy repair (`repair_fuse_cfg`), `CKLNQD` bank-level clock gating, and `PD_CORE1` deep-sleep/shutdown (`SD`) pins.
- `opennpu_scratchpad.sv`, `opennpu_compute_read.sv`, `opennpu_read_credit_queue.sv`, `opennpu_read_lease.sv`, `opennpu_tensor_ports.sv`, `opennpu_record_ports.sv`: Per-core **1 MB Private L1 Scratchpad** (`16 x 4096x128b` Simple-2P `1R1W` banks per core; Wire-ABI `W0/W1` 512 KiB and `X0/X1` 640 KiB logical views) with lease-protected concurrent PE/VPU/DMA access.
- `opennpu_l2_shared.sv`: Central **4 MB Shared L2 SRAM** (`16 x 8192x256b` Single-Port `1RW` HD macros; parameterizable `3 MB / 4 MB / 8 MB`) supporting RAFT tiled 4D correlation residency, VGGT-Mobile multi-view KV caching, and hardware atomic `INT32`/`FP32` `TP=2` All-Reduce partial-sum accumulation.
- `opennpu_mcast_xbar.sv`: **1-to-2 Hardware Multicast Crossbar** routing single L2/DMA reads synchronously to Core 0 only (`XBAR_UNICAST_C0`), Core 1 only (`XBAR_UNICAST_C1`), both cores simultaneously (`XBAR_BCAST_BOTH`), or `TP=2` L2 atomic reduction (`XBAR_TP2_ALLRED`), with UPF clamp-0 isolation on Core 1 ports when `PD_CORE1` is collapsed.
- `opennpu_seg_mmu.sv`: **40-bit 4-Context Hardware Segment MMU** (`ID = 0x4E324D55` `"N2MU"`, 256 x 16 MiB slots per context = 4 GiB active VA window mapped across 1 TiB / 16 GiB physical LPDDR, per-slot RO/RW permissions, and fault-VA capture).

## Boundaries

- **In Scope**:
  - Foundry SRAM macro wrappers, L1/L2 banking & atomic reduction logic, 1-to-2 multicast crossbar, lease/credit port arbiters, and 40-bit Segment MMU translation/protection.
- **Out of Scope**:
  - Foundry node physical macro area/power JSON ledgers (`asic/tsmc_n12/sram_macros_n12.json`, `asic/tsmc_n6/sram_macros_n6.json`) and host physical memory allocation (`runtime/hal/opennpu_allocator.c`).

## Key Contracts & Invariants

- **Strict Zero-TDP Policy**: Zero True-Dual-Port (`2RW`) SRAM macros may be instantiated anywhere in the memory subsystem; multi-requester access is resolved via Simple-2P (`1R1W`), banked Single-Port (`1RW`) arbitration, and credit/lease queues.
- **Read-Only Slot Write Isolation**: Any DMA store (`OP5` / `OP22` DDR writeback) targeting a Segment MMU slot marked Read-Only must fault immediately, suppress the external AXI4 write burst, and latch `MMU_REG_FAULT_VA (0x110)` (`asic/signoff/fixtures/smoke_ro_guard`).

## Verification & Guardrails

- Verified by `make -C rtl/sim lint smoke` (including `smoke_ro_guard` and `smoke_high_ddr_stitch`), `make asic-lint asic-sim`, and `tests/release/test_docs_site.py`.
