---
id: rrnpu-root
type: goal-and-requirements
title: Rime-reality-NPU (RR-NPU) Product Goals, Requirements & Governance
status: active
covers: [README.md, Makefile, pyproject.toml, requirements-host.txt, LICENSE, NOTICE, .github/**]
tags: [rrnpu, npu, asic, vision-perception, vlm, apache-2.0, wire-abi]
---

# Rime-reality-NPU (RR-NPU) Product Goals, Requirements & Governance

## Responsibility

Defines the product mission, top-level system requirements, licensing governance, target foundry PPA envelopes, and repository-wide architectural invariants for **Rime-reality-NPU** (**RR-NPU**). RR-NPU evolves the `openasic-org/OpenNPU` (`v1.1.0`) single-core FPGA neural accelerator into a commercial-grade, tape-out-ready **12nm / 6nm Scalable Vision-Perception & Multimodal VLM ASIC NPU** targeting embodied robotics, autonomous drones, 360-degree panoramic cameras, AR/spatial glasses, and edge vision SoCs.

This root specification governs the repository build entry points (`Makefile`, `pyproject.toml`, `requirements-host.txt`), CI branch-protection gates (`.github/workflows/ci.yml`), top-level documentation (`README.md`), and five foundational engineering pillars:

1. **Scalable Clustered Multi-Precision Compute (`1x256` to `4x1024` MAC; `2x1024` Flagship Baseline)**: Physical `4 x 256` golden sub-clustering per 1024-MAC core with 0-cycle three-geometry morphing (`32x32`, `16x64`, `1x64x16K W4-g32`) and in-array multi-precision (`1.0x` INT8/W4A8, `0.5x` W8A16, `0.25x` native IEEE BF16 -> FP32).
2. **Spatial, Optical-Flow & Panoramic Spherical Hardware Acceleration**: Unified 128/256-bit AXI4 DMA integrating 4-way line-cached 2D GridSample (`OP18`), circular `Wrap-X` 3x3 Unfold (`OP19`), Panoramic Projection Transformer (`OP22`, strict `NV12` input -> 2D chroma-phase-aligned `RGB8` `Q0.16` resampling -> dual-branch on-chip L2/L1 + LPDDR `NV12` writeback with CRC-32), 64-lane SIMD VPU with Zero-TDP standard-cell SFU ROMs, and 6 MB Zero-TDP foundry SRAM (`2 x 1 MB` 2P L1 + `4 MB` SP Shared L2 with 1-to-2 multicast & `TP=2` atomic All-Reduce).
3. **Autonomous On-Chip Whole-Graph Scheduling & Direct `SQE/CQE` Streaming (with Shared-Memory Doorbell & ITCM Firmware Integration Targets)**: Eliminates per-stage host scheduling round-trips via 64B SQE / 32B CQE packets, direct Camera ISP frame-sync hardware trigger (`isp_frame_trig` -> `0` CPU wakeups), and dual-priority preemption (`Priority 0/1` ISP/Vision preempts `Priority >= 2` VLM cleanly at token boundaries). In current RTL (`opennpu_subsystem_top.sv`), SQEs/CQEs enter and exit through direct `umq_sqe_*` / `umq_cqe_*` streaming ports and are scheduled by the hardened `UC_*` hardware state machine (`opennpu_rv32imc_sched_uc.sv`, which instantiates `16 KB ITCM + 16 KB DTCM` Zero-TDP SRAMs); MMIO-poked (`0x14`) shared-memory SQ ring fetch / CQ memory writeback and bare-metal C firmware execution inside ITCM (`db_wr_valid`, `fw_boot_wr_en`, and `rv32_fw_mode_en` are tied to `0` at top level) remain unwired SoC/RTL integration targets modeled on the host by `opennpu_umq` (`mock_mode = 1`) and `opennpu_rv32_fw.c`.
4. **Energy-Proportional Multimodal VLM Decode (`Gemma 4 E2B`, `Gemma-4B`, `Gemma-1.5B`)**: Combines `W4-g32` weight-only online dequantization, autonomous 40-bit Per-Layer Embedding (`OP17` PLE) async gather, tail-layer Shared KV Cache aliasing, and IEEE 1801 UPF Core 1 power gating (`PD_CORE1`).
5. **Dual-Node Commercial Foundry Readiness & 100% Pure `Apache-2.0` Cleanroom Stack**: Turnkey TSMC N12 (`12FFC+` @ 700/800 MHz, `~9.1 mm²`, `~0.62 W`) and TSMC N6 (`1.0 GHz` / `0.65V` DVFS, `~4.2 mm²`, `~0.49 W`) flows with zero FPGA primitives and zero `GPL`/`AGPL` dependencies.

## Boundaries

- **In Scope**:
  - Parameterized single-clock SystemVerilog RTL (`rtl/`), TSMC N12/N6 physical implementation & signoff scripts (`asic/`), C11/C++17 scheduler ABI & host behavioral reference model, user-mode SQ/CQ ring helpers (`mock_mode = 1` active; non-mock MMIO doorbell targeting an unwired SoC bridge), pluggable physical allocator, stage runners & GGML backend (`runtime/`), Scheme-A dual-track `rrnpu` / `opennpu` Python compiler & formal `symmem` verifier (`python/`), 12-case 3-tier evaluation lab (`model_eval/`), PPA ledger (`benchmarks/`), reference workflows (`examples/`), cryptographic source manifest (`release/`), and CI guardrails (`tests/`).
- **Out of Scope / Explicit Non-Goals**:
  - **High-resolution pixel-restoration / 4K deblurring networks (e.g., NAFNet)**: Explicitly excluded to preserve the compact 6 MB SRAM, 64-lane VPU, and 1/4-rate BF16 silicon area/power sweet spot.
  - **Linux kernel-mode GPL drivers (`*.ko`, `/dev/opennpu` custom GPL ioctl stacks)**: Strictly forbidden; physical memory allocation uses pure Apache-2.0 user-space backends (`CARVEOUT`, `IO_COHERENT`, or mainline `/dev/dma_heap`).
  - **Vendor FPGA hard macros in production RTL**: Xilinx `MMCME4`, `BUFGCE_DIV`, `use_dsp`, `ram_style`, `rom_style`, and `$readmemh` are banned from synthesizable `rtl/` modules.

## Key Contracts & Invariants

- **100% 64-Byte Wire-ABI Compatibility**: Every core instruction record adheres to OpenNPU Wire-ABI v2 (`MAGIC = 0x4E315047` `"N1PG"`, 8B control header + 56B payload). Legacy `opennpu_v1` / `zcu102` profiles remain fail-closed against ASIC-only opcodes (`OP18`, `OP19`, `OP22`) and `OP2 flags[16:14]`.
- **Scheme-A Dual-Track Parity**: `rrnpu` (`import rrnpu`, `rrnpu_*` profiles, `rrnpu_subsystem_top.sv`) is the primary brand surface while maintaining 100% drop-in compatibility and 1:1 port/API parity with `opennpu` (`import opennpu`, `asic_*` / `opennpu_v1` profiles, `opennpu_subsystem_top.sv`).
- **Cleanroom & Manifest Hygiene**: Zero host home paths, zero stray build binaries or `__pycache__` in tracked sources, 100% English documentation in `README.md` and `model_eval/**`, and exact SHA-256 synchronization between `release/SOURCE_MANIFEST.json`, `CHAIN_SOURCES`, and `python/opennpu/board/*.py`.

## Verification & Guardrails

- `make build`: Compiles the C11/C++17 HAL, RV32IMC firmware execution model, stage runners, and GGML backend cleanly under GCC and Clang (`-Wall -Wextra -Werror`).
- `make test`: Executes all C11 runtime tests and Python unit, formal `symmem`, integration, and release guardrail tests (`tests/`).
- `make eval`: Runs all 12 canonical target model & preemption cases across Tier-0, Tier-1, and Tier-2 (`model_eval/`).
- `make docs`: Verifies architectural documentation and TSMC N12/N6 Zero-TDP 6 MB SRAM manifests (`tests/release/test_docs_site.py`).
- `make sim` / `make asic-lint asic-sim`: Runs Verilator lint and cycle-accurate regression on both the 256-PE 0-ULP golden cluster and the full `2x1024` `rrnpu_subsystem_top` subsystem.
