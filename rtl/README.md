# Rime-reality-NPU (RR-NPU) Parameterized ASIC RTL (`rtl/`)

`rtl/` implements **Rime-reality-NPU** (**RR-NPU**), the unified single-clock, multi-precision, scalable **12nm / 6nm Perception & Multimodal ASIC NPU** derived from OpenNPU `v1.1.0` (`rtl_160m/`).

## Key ASIC Microarchitectural Upgrades

| Subsystem | Files | ASIC Upgrade vs. OpenNPU FPGA Baseline |
|---|---|---|
| **Global Package & Signoff Primitives** | `top/opennpu_asic_pkg.sv`, `top/opennpu_reset_icg.sv`, `top/opennpu_clocks.v` | Eliminates Xilinx `MMCME4_ADV`/`BUFGCE_DIV`; unifies single clock domain (`700 MHz` @ N12 / `1.0 GHz` @ N6), SpyGlass-clean ARSR reset synchronizer, TSMC N12/N6 `CKLNQD` ICG wrapper, and IEEE 1801 UPF Core 1 Power-Gating sequencer (`PD_CORE1`). |
| **Foundry 6 MB SRAM & 1-to-2 Multicast** | `memory/opennpu_sram_wrappers.sv`, `memory/opennpu_scratchpad.sv`, `memory/opennpu_l2_shared.sv`, `memory/opennpu_mcast_xbar.sv` | Zero True-Dual-Port (TDP) macros; wraps `2 x 1 MB` Private L1 (`2P` 1R1W) and `4 MB` Shared L2 (`SP` 1RW, configurable `3 MB / 4 MB / 8 MB`) with MBIST/Repair hooks, 1-to-2 broadcast Crossbar, and hardware atomic TP=2 All-Reduce. |
| **Clustered $2 \times 1024$ MAC PE Array** | `pe/opennpu_pe_core_1024.sv`, `pe/opennpu_pe_array.sv`, `pe/opennpu_pe_dsp_slice.sv` | Strips Xilinx `use_dsp` packing; aggregates `4 x 256` golden sub-clusters per Core with 0-cycle switching (`32x32`, `16x64`, `1x64x16K W4-g32`) and multi-precision ratios (`1.0x` INT8/W4A8, `0.5x` W8A16, `0.25x` native BF16). |
| **64-Lane SIMD VPU & Zero-TDP SFU** | `vpu/opennpu_vpu_32lane.sv`, `vpu/opennpu_vpu_sfu8_bram.sv`, `vpu/opennpu_simd_act8_fast.sv` | Scales to `32 lanes/core` (`64 lanes` total), replaces FPGA TDP BRAM `initial` blocks with 0-ULP ASIC standard-cell ROMs, and adds zero-area-overhead `sigmoid` & `tanh` SFU pipelines for RAFT ConvGRU. |
| **Unified AXI4 DMA, 2D GridSample & CmdQueue** | `dma/opennpu_gridsample_2d.sv`, `dma/opennpu_axi4_unified_dma.sv`, `control/opennpu_cmd_queue.sv`, `top/opennpu_subsystem_top.sv`, `top/rrnpu_subsystem_top.sv` | Converges 6 FPGA `HP/HPC` ports into a clean `128/256-bit` AXI4 Master; integrates 4-way line-cached **2D GridSample + 3x3 Unfold** (`OP18`/`OP19`), Gemma 4 E2B async PLE gather (`OP17`), on-chip Hardware Command Queue, and SoC delivery IP wrapper **`rrnpu_subsystem_top`**. |
| **On-Chip RV32IMC Scheduler & Zero-Syscall SQ/CQ Doorbell** | `control/opennpu_rv32imc_sched_uc.sv`, `control/opennpu_doorbell_sqcq.sv` | Replaces Linux kernel per-stage `ioctl`/`UIO` direct-drive with a single-clock **RV32IMC Micro-Controller** (`16 KB ITCM + 16 KB DTCM`, WFI clock gating) and **Lock-Free User-Mode Shared-Memory SQ/CQ Doorbell + Direct Camera ISP Hardware Trigger**, enabling zero-syscall whole-graph Vision chaining, dynamic RAFT loops, Gemma 4 PLE physical address calculation, and sub-ms Vision-over-VLM preemption. |

## Local Verilator Verification

```sh
# 1) Single-Cluster 256-PE 0-ULP Wire-ABI Golden Regression
make -C rtl/sim lint sim smoke JOBS=4

# 2) Full 2x1024 MAC + 6 MB SRAM + GridSample + Power-Gated Dual-Core ASIC Subsystem
make -C rtl/sim asic-lint asic-sim JOBS=4
```
