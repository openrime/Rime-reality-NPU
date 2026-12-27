<div align="center">

<img src="docs/images/rime-reality-npu-icon.png" alt="Rime-reality-NPU (RR-NPU) Icon" width="140" />

# Rime-reality-NPU (RR-NPU)

**12nm / 6nm Scalable Vision-Perception & Multimodal VLM ASIC NPU**

[![CI: RR-NPU PR Guard](https://github.com/openrime/Rime-reality-NPU/actions/workflows/ci.yml/badge.svg)](https://github.com/openrime/Rime-reality-NPU/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Nodes: TSMC N12 & N6](https://img.shields.io/badge/Foundry-TSMC_N12_%7C_N6-00897B.svg)](docs/asic_implementation.md)
[![ISA: OpenNPU Wire-ABI v1.0](https://img.shields.io/badge/Toolchain-OpenNPU_Wire--ABI_0x4E315047-6A1B9A.svg)](docs/compiler.md)

[Architecture Specification](docs/architecture.md) · [Compiler & ISA Extensions](docs/compiler.md) · [Target Model Zoo](docs/model_zoo.md) · [Model Evaluation Lab (`model_eval/`)](model_eval/README.md) · [TSMC 12nm/6nm Signoff Guide](docs/asic_implementation.md) · [Simulation Guide](docs/simulation.md)

</div>

> **Project**: **Rime-reality-NPU** (Short Name: **`RR-NPU`**) · **Repository**: [`https://github.com/openrime/Rime-reality-NPU.git`](https://github.com/openrime/Rime-reality-NPU.git)  
> **Upstream Foundation**: Evolved from [`openasic-org/OpenNPU`](https://github.com/openasic-org/OpenNPU) (`v1.1.0`) with **100% 64-Byte Wire-ABI (`0x4E315047`) Toolchain Compatibility** and a **100% Pure `Apache-2.0`** hardware-software stack (zero `GPL` dependencies).

---

## Overview

**Rime-reality-NPU** (abbreviated **RR-NPU**) transforms OpenNPU from a single-core FPGA general-purpose neural accelerator into a commercial-grade, tape-out-ready **12nm / 6nm Vision-Perception & On-Device Multimodal VLM ASIC NPU**. Designed for embodied robotics, autonomous drones, spatial computing / AR glasses, and edge vision SoCs, **RR-NPU** preserves OpenNPU's repository structure, zero-specialization PyTorch/ONNX compiler (`opennpu compile`), and non-circular symbolic memory verifier (`opennpu verify`) while introducing five foundational ASIC upgrades:

1. **Scalable Clustered Multi-Precision Compute (`1×256` up to `2×1024` / `4×1024` MAC)**
   - **Flagship Baseline (`2 × 1024` MAC = `2048` MACs)**: Dual-core architecture where each core integrates **`4 × 256` physical golden sub-clusters** (`rtl/pe/opennpu_pe_core_1024.sv`) to eliminate 1 GHz global crossbar routing congestion while reusing 0-ULP single-cluster verification.
   - **0-Cycle Three-Geometry Morphing**: Dynamically switches per instruction between `32×32` (dense Conv2D / ViT GEMM / VLM Prefill), `16×64` (narrow-channel depth & mobile backbones), and `1×64×16K` (zero-extra-multiplier `W4-g32` autoregressive Decode).
   - **In-Array Multi-Precision**: Executes `1.0×` **INT8 / W4A8** (`2048 MAC/cyc`), `0.5×` **W8A16** (`1024 MAC/cyc`, preserving high dynamic range for ViT outliers, continuous depth decoders, and iterative optical-flow GRU states), and `0.25×` **Native BF16** (`512 MAC/cyc` with FP32 accumulation for 3D geometric regression heads).

2. **Dedicated Optical Flow, Panoramic Spherical Projection & Spatial Perception Acceleration**
   - **Hardware 2D GridSample (`OP18`), $3 \times 3$ Unfold (`OP19`, incl. Periodic `Wrap-X`) & Panoramic Projection Transformer (`OP22`)**: Embedded inside the unified `128/256-bit` AXI4 DMA (`rtl/dma/opennpu_gridsample_2d.sv`, `rtl/dma/opennpu_pano_proj_2d.sv`). `OP22` strictly consumes **`NV12 (YUV420)`** (`BT.601`/`BT.709`) from LPDDR into a Zero-TDP 16 KB 2D Tile Cache, reconstructs co-sited `RGB8` at all 4 bilinear corners via **2D (horizontal odd-column + vertical `[3, 1]/4`) `NV12` chroma phase alignment** and `YUV2RGB` to execute **phase-aligned `RGB8` `Q0.16` 4-tap resampling** and true two-eye equatorial `smoothstep` seam blending (supporting per-eye calibrated `ERP`, `1..8`-view horizon-stabilized `Pinhole`, `UnifiedSphere` `dewarp..little_planet`, `Equidistant`, `Mei`, `PinholeRadTan`, `13-param OmniRadtanPro`, and `2048 B` `16×16` `CoarseMesh` extensibility for `DoubleSphere`), and simultaneously streams `RGB8` / ImageNet-normalized `INT8` / 3-channel `Q8.8` tensors into Shared L2 / Core L1 / Wire-ABI `W0..X1` scratchpads while writing 4-sample `2×2` box-averaged **`RGB2YUV` Dual-Plane `NV12`** (+ cross-stack `16×16` macro-tile `RGB8` IEEE 802.3 CRC-32 signature) back to LPDDR for Display Engine / VENC feed and post-silicon bring-up.
   - **64-Lane SIMD VPU with Zero-TDP Standard-Cell SFU**: Scales to `32 lanes/core` (`64 lanes` chip-wide), replaces all FPGA Block-RAM `initial` LUTs with 0-ULP synthesizable standard-cell `case` ROMs, and reuses the pipelined `exp2/rcp` datapath for zero-area-overhead `sigmoid` and `tanh` (**RAFT** ConvGRU gates) alongside Online Softmax, RMSNorm/LayerNorm, and 1D/2D/Proportional RoPE.
   - **6 MB Zero-TDP Foundry SRAM & 1-to-2 Hardware Multicast**: Combines `2 × 1 MB` Simple-2P (`1R1W`) Private L1 scratchpads with a `4 MB` Single-Port (`1RW`) Shared L2 (`configurable 3 MB / 4 MB / 8 MB`) and hardware atomic `TP=2` All-Reduce, keeping **DINOv3** FlashAttention-2 in L1, **RAFT** tiled 4D Correlation Volumes in L2, and **VGGT-Mobile** multi-view KV states on-chip.

3. **On-Chip `RV32IMC` Autonomous Scheduling & Zero-Syscall User-Mode `SQ/CQ` Doorbell**
   - Replaces Linux per-stage `ioctl` / `UIO` direct-drive (`15–50 µs` kernel wakeup penalty per stage) with an on-chip single-clock **RV32IMC Scheduler Micro-Controller** (`~45K` gates + `16 KB ITCM + 16 KB DTCM`, `WFI` clock-gated, `~0.04 mm²` @ N6) paired with a **Lock-Free User-Mode Shared-Memory `SQ/CQ` Doorbell & Direct Camera ISP Frame-Sync Hardware Trigger** (`< 200 ns` submission cost, `0` syscalls).
   - Supports **Dual-Priority Hardware Preemption**: real-time Camera ISP / Vision tasks (`Priority 0/1`) automatically preempt background VLM token generation (`Priority 2+`) cleanly at token boundaries.

4. **Energy-Proportional Multimodal VLM Decode (`Gemma 4 E2B`, `Gemma-4B`, `Gemma-1.5B`)**
   - Combines `W4-g32` weight-only online dequantization, **Autonomous On-Chip 40-bit Per-Layer Embedding (PLE) Address Generation & `OP17` Async DMA Prefetch**, tail-layer **Shared KV Cache**, and **IEEE 1801 UPF Core 1 Power Gating (`PD_CORE1`)** to turn off Core 1 leakage and clock power during LPDDR-bandwidth-bound Batch=1 Decode.

5. **Dual-Node Commercial Foundry Readiness (TSMC N12 `12FFC+` & TSMC N6) & 100% `Apache-2.0` Licensing**
   - Unified single-clock domain (`700/800 MHz` @ N12, `1.0 GHz` @ N6), zero vendor FPGA primitives, SpyGlass-clean ARSR reset synchronizers, foundry `CKLNQD` hierarchical clock gating, and full-speed MBIST + eFuse redundancy repair interfaces.
   - **Zero `GPL-2.0` / `AGPL` code**: ships a pure `Apache-2.0` pluggable physical segment allocator (`CARVEOUT` for RTOS/bare-metal, `IO_COHERENT` for ACE-Lite/SLC, and mainline `/dev/dma_heap` for Linux/Android).

---

## Subsystem Architecture

```text
+---------------------------------+                         +---------------------------------+
|   Host App (Linux / Android /   |                         |        Camera ISP / VIO         |
|  QNX / FreeRTOS / Bare-Metal)   |                         |       Hardware Frame-Sync       |
|    100% Apache-2.0 User-Mode    |                         |          Trigger Pulse          |
|       Shared-Memory SQ/CQ       |                         |      (0 Host CPU Wakeups)       |
+----------------+----------------+                         +----------------+----------------+
                 |                                                           |
+================|===========================================================|================+
|                |            Rime-reality-NPU / RR-NPU Subsystem            |                |
|                | (2x1024 MAC | 64-Lane VPU | 6 MB Zero-TDP SRAM | 1-Clock) |                |
|                v                                                           v                |
| +--------------+-----------------------------------------------------------+--------------+ |
| |               User-Mode Lock-Free SQ/CQ Doorbell (opennpu_doorbell_sqcq)                | |
| |  0-Syscall MMIO Poke (<200 ns) | Dual-Priority (ISP/Vision > VLM) | Coalesced MSI/IRQ   | |
| +--------------------------------------------+--------------------------------------------+ |
|                                              ^                                              |
|                                              v                                              |
| +--------------------------------------------+--------------------------------------------+ |
| |           On-Chip RV32IMC Autonomous Scheduler uC (opennpu_rv32imc_sched_uc)            | |
| |   16 KB ITCM + 16 KB DTCM | WFI Clock Gating | Dynamic PLE PA Gen | Token Preemption    | |
| +--------------------------------------------+--------------------------------------------+ |
|                                              |                                              |
|                                              v                                              |
| +--------------------------------------------+--------------------------------------------+ |
| |             Hardware Command Queue & Dual-Core Barrier (opennpu_cmd_queue)              | |
| |      Autonomous RAFT 6-12 Iter Loop | Gemma 4 Async PLE Sync | Core 1 Power-Gating      | |
| +------------+-------------------------------+-------------------------------+------------+ |
|              |                               ^                               |              |
|              v                               v                               v              |
| +------------+------------+   +--------------+--------------+   +------------+------------+ |
| |       NPU Core 0        |   |   Central Shared Memory &   |   |  NPU Core 1 (PD_CORE1)  | |
| |   (PD_TOP Always-On)    |   |    Perception DMA Spine     |   |  (Header Power-Gated)   | |
| |-------------------------|   +-----------------------------+   |-------------------------| |
| | 1024-MAC Clustered PE   |   | 4 MB Shared L2 SRAM         |   | 1024-MAC Clustered PE   | |
| | (4 x 256 Sub-Clusters)  |   | (16x Single-Port HD 1RW)    |   | (4 x 256 Sub-Clusters)  | |
| | 32x32 | 16x64           |   | TP=2 Atomic All-Reduce      |   | 32x32 | 16x64           | |
| | 1x64x16K (W4-g32)       |   | RAFT Tiled 4D Corr          |   | 1x64x16K (W4-g32)       | |
| | 1.0x INT8/W4            |   | VGGT Multi-View KV          |   | 1.0x INT8/W4            | |
| | 0.5x W8A16              |   +--------------+--------------+   | 0.5x W8A16              | |
| | 0.25x Native BF16       |   :              ^              :   | 0.25x Native BF16       | |
| |-------------------------|   :              v              :   |-------------------------| |
| | 32-Lane SIMD VPU + SFU  |   +--------------+--------------+   | 32-Lane SIMD VPU + SFU  | |
| | Zero-TDP exp2/rcp/rsqrt |   | 1-to-2 Hardware Multicast   |   | Zero-TDP exp2/rcp/rsqrt | |
| | /log2 + sigmoid/tanh    |<->| Crossbar: Single Read ->    |<->| /log2 + sigmoid/tanh    | |
| | + 1D/2D RoPE            |   | Dual Broadcast + UPF Clamp  |   | + 1D/2D RoPE            | |
| |-------------------------|   +--------------+--------------+   |-------------------------| |
| | 1 MB Private L1 SRAM    |   :              ^              :   | 1 MB Private L1 SRAM    | |
| | (16x Simple-2P 1R1W)    |   :              v              :   | (16x Simple-2P 1R1W)    | |
| | FlashAttention-2        |   +--------------+--------------+   | Shutdown SD Pin         | |
| | Residency, MBIST/Repair |   | Unified 128/256-bit AXI4    |   | + UPF Clamp-0 Isolation | |
| +-------------------------+   | Master DMA + 40-bit Seg-MMU |   +-------------------------+ |
|                               | 4-Way Cached 2D GridSample  |                               |
|                               | (OP18) & 3x3 Unfold (OP19)  |                               |
|                               | + Pano Proj NV12/RGB (OP22) |                               |
|                               | + PLE Gather (OP17)         |                               |
|                               +--------------+--------------+                               |
+==============================================|==============================================+
                                               ^
                                               |
                                               v
   +-------------------------------------------+-------------------------------------------+
   |   SoC Interconnect / 256-bit AXI4 Master <-> External LPDDR4X / LPDDR5 (>= 32 GB/s)   |
   +---------------------------------------------------------------------------------------+
```

---

## Panoramic Image & Video Projection Transformer (`OP22`)

Embedded directly inside the Central Perception DMA Spine (`rtl/dma/opennpu_pano_proj_2d.sv`), `OP_DMA_PANO_PROJECT` (`OP22`) eliminates CPU/GPU/DSP intervention between fisheye/360° camera `NV12` video streams, on-chip neural perception, and SoC Display Engine / VENC output:

```text
External LPDDR NV12 (YUV420, BT.601 / BT.709; static RGB8 pre-converted via rgb8_to_nv12)
  |
  +--> 16 KB Zero-TDP 2D Tile Cache (512 x 256b SP SRAM) + 64B/128B Per-Eye Calibration
  |      or 2048B 16x16 Q16.8 Coarse Control-Mesh (16B/32B aligned, 128b & 256b AXI4)
  |
  +--> 64-Bit Overflow-Free Ray & Calibrated Lens Engine + SO(3) Q2.14 IMU Stabilization
  |      Targets: ERP (0) | 1..8-View Pinhole (1) | UnifiedSphere xi=0..1.35 (2) | Mesh (3)
  |      Lenses : ERP (0) | 4-Term Equidistant (1) | Mei (3) | PinholeRadTan (4)
  |               13-Param OmniRadtanPro (6) | ExtSlot (2, DoubleSphere -> 16x16 Mesh)
  |
  +--> 2D Chroma Phase Alignment (Horiz 0.5-px + Vert [3,1]/4) -> YUV2RGB at 4 Corners
  |      -> Phase-Aligned RGB8 Q0.16 4-Tap Bilinear + True 2-Eye Smoothstep Seam Blend
  |
  +====> Branch 1 (On-Chip NN Compute): 32B-Aligned Raster Stream -> Shared L2 / Core L1
  |        or Leased Wire-ABI W0/W1/X0/X1 (`RGB8` 4B/px | `NORM_INT8` 4B/px | `NORM_Q88` 8B/px)
  |
  +====> Branch 2 (Display / VENC / Bring-Up): RGB2YUV + 4-Sample 2x2 UV Box Average
           -> Byte-Exact Dual-Plane NV12 LPDDR Writeback + 16x16 Macro-Tile RGB8 CRC-32
```

| Stage / Capability | Hardware & Compiler Contract |
| :--- | :--- |
| **Unified External Input** | Strictly **`NV12 (YUV420)`** (`BT.601 = 0`, `BT.709 = 1`); non-NV12 external formats fail closed across `symmem`, RV32 firmware, and RTL (`status = ERR_BAD_PLAN`). |
| **Internal Grid Resampling** | Reconstructs co-sited `RGB8` prior to bilinear weighting to eliminate `NV12` subsampled chroma phase fringing (`> 3 dB` PSNR gain on high-frequency color edges). |
| **Calibration & Extensibility** | Per-eye 13-parameter DDR calibration (`fx, fy, cx, cy, xi, k1..k4, p1..p2, s1..s2, eye_src_off, fov, sphere_dist`); `register_custom_lens_model` lowers `DoubleSphere` / custom optics to a `2048 B` `16×16` `Q16.8` control mesh without RTL respin. |
| **Dual Dispatch & Bring-Up** | Dispatched via 64B User-Mode `JOB_PANO_VISION` SQE (`num_stages = 0` standalone display/bring-up or `1..N` fused vision stages) or 64B Wire-ABI `OP22` records; emits bit-exact `CQE.w[6]` IEEE 802.3 CRC-32 across RTL, C11 HAL, and Python reference. |

---

## TSMC N12 vs. TSMC N6 PPA Summary ($2 \times 1024$ MAC · 6 MB SRAM)

| Metric (`85°C` Typical, 50% Effective Utilization) | TSMC N12 (`12FFC+` @ 700 MHz)<br>*Cost-Performance Sweet Spot* | TSMC N6 (`N6` @ 1.0 GHz)<br>*Wearable / High-Efficiency Flagship* |
| :--- | :---: | :---: |
| **Peak Throughput (`INT8` / `W8A16` / `BF16`)** | `2.867 / 1.434 / 0.717 TOPS` | `4.096 / 2.048 / 1.024 TOPS` |
| **Nominal Voltage & Operating Modes** | `0.75 V` *(800 MHz Boost @ 0.80 V)* | `0.75 V` *(650 MHz DVFS @ 0.65 V)* |
| **Total Subsystem Silicon Area** | **`~9.1 mm²`** *(`8.4 – 9.9 mm²`)* | **`~4.2 mm²`** *(`3.9 – 4.6 mm²`)* |
| **Active Core Power (@ 50% Utilization)** | **`~0.62 W`** *(`0.52 – 0.72 W`)* | **`~0.49 W`** *(`~0.38 W` @ 0.65 V DVFS)* |
| **Effective Energy Efficiency** | `~2.3 eTOPS/W` | **`~4.2 eTOPS/W`** *(`~5.3 eTOPS/W` @ 0.65 V)* |
| **Relative Mask + IP + Signoff NRE** | **`0.30 – 0.40×` (60%–70% NRE Savings)** | `1.00×` (EUV multi-layer baseline) |

> Parameterized hardware profiles (`python/rrnpu/` / `python/opennpu/isa/asic_profiles.py` & `rtl/top/rrnpu_subsystem_top.sv`) seamlessly scale across **`rrnpu_1x256`** (`0.36 TOPS`), **`rrnpu_1x1024`** (`1.43 TOPS`), **`rrnpu_n12_700m`** (`2.87 TOPS`), **`rrnpu_n6_1ghz`** (`4.10 TOPS`), and **`rrnpu_4x1024`** (`8.19 TOPS`), while preserving 100% backward compatibility with `asic_*` and `opennpu_v1` profile identifiers.

---

## Target Model Zoo & End-to-End Performance

| Priority | Model Family | Recipe ID(s) | Precision & Hardware Acceleration | TSMC N12 (`700 MHz`) | TSMC N6 (`1.0 GHz`) |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **High (Base)** | **ResNet-50** (`224×224`) | `resnet50` | 100% `INT8` · `32×32` GEMM + 1-to-2 Broadcast | **200–240 FPS** *(4.2–4.9 ms)* | **285–340 FPS** |
| **High (New)** | **RAFT Optical Flow** (`384×512`) | `raft_small`, `raft_large` | `INT8` L2 Tiled Corr + `W8A16` ConvGRU + `OP18` GridSample + On-Chip Loop | **22–30 FPS** *(Small, 8-iter)*<br>**3.8–5.2 FPS** *(Large, 12-iter)* | **31–43 FPS** *(Small)*<br>**5.4–7.4 FPS** *(Large)* |
| **High** | **MobileCLIP** (`S1 / S2`, `256×256`) | `mobileclip_s1`, `mobileclip_s2` | Export Reparameterization Fold + `INT8` + Local `W8A16` | **165–205 / 115–145 FPS** | **235–295 / 165–205 FPS** |
| **High** | **ZipDepth** (`384×384`, `6.1M`) | `zipdepth` | 70% `INT8` Encoder + 30% `W8A16` Continuous Depth Decoder | **145–200 FPS** *(5.0–6.8 ms)* | **205–285 FPS** |
| **High** | **DINOv3 ViT-S/16** (`224p / 512p`) | `dinov3_vits16` | 80% `INT8` + 20% `W8A16` + 1 MB L1 FlashAttention-2 + 2D RoPE | **140–180 / 25–34 FPS** | **200–255 / 36–49 FPS** |
| **High** | **DINOv3 ViT-B/16** (`224p / 512p`) | `dinov3_vitb16` | 80% `INT8` + 20% `W8A16` + Dual-Core `TP=2` Atomic All-Reduce | **37–47 / 7–9 FPS** | **53–67 / 10–13 FPS** |
| **Core Hard** | **VGGT-Mobile** (`384p`, `1 / 4-view`) | `vggt_mobile` | 70% `INT8` + 20% `W8A16` + $\le 10\%$ Native `BF16` 3D DPT Heads | **12–18 FPS** *(1-view)*<br>**3.0–4.2 grp/s** *(4-view)* | **17–26 FPS** *(1-view)*<br>**4.3–6.0 grp/s** *(4-view)* |
| **High (Pano)** | **Rime-360-JEPA** (`2560×1280` NV12 $\rightarrow$ `512×256` ERP) | `jepa360_vits16_erp` | `OP22` NV12 $\rightarrow$ Phase-Aligned `RGB8` Dual-Eye ERP + `Wrap-X` ViT-S/16 + `NV12` Display Out | **115–145 FPS** | **165–205 FPS** |
| **Core (Pano)** | **VGGT-Pano-6View** (`3840×1920` NV12 $\rightarrow$ `6×384²`) | `vggt_pano_6view` | `OP22` NV12 $\rightarrow$ 6-View Horizon-Stabilized Pinhole + 4 MB L2 KV + $\le 10\%$ `BF16` 3D | **4.2–5.4 grp/s** | **6.0–7.7 grp/s** |
| **Low (New)** | **Gemma-4B** *(E2B PLE & 4B Dense VLM)* | `gemma4_e2b_w4`, `gemma_4b_w4` | `W4-g32` + Autonomous PLE Gather (`OP17`) + Shared KV + Core 1 PG | **E2B: 17–22 tok/s** *(Prefill 380–460)*<br>**4B: 11–14 tok/s** *(Prefill 240–300)* | **E2B: 17–22 tok/s** *(Prefill 540–660)*<br>**4B: 11–14 tok/s** *(Prefill 340–430)* |
| **Low** | **Gemma-1.5B** | `gemma_1p5b_w4` | `W4-g32` Online Dequantization + Core 1 Power-Gated Decode | **25–31 tok/s** *(Prefill 550–680)* | **25–31 tok/s** *(Prefill 780–970)* |

---

## Repository Structure

`Rime-reality-NPU` (`RR-NPU`) maintains full structural parity with OpenNPU while promoting `asic/` and on-chip autonomous firmware scheduling to first-class citizens:

```text
Rime-reality-NPU/
├── rtl/                 # Parameterized single-clock SystemVerilog ASIC RTL (1x256 golden up to 2x1024 / 4x1024)
│   ├── control/         # RV32IMC scheduler uC, zero-syscall SQ/CQ Doorbell + ISP trigger, HW Command Queue
│   ├── dma/             # Unified 128/256b AXI4 DMA, 40-bit Seg-MMU, 2D GridSample/Unfold & OP22 Pano Projector
│   ├── memory/          # Zero-TDP Foundry SP/2P SRAM wrappers, 1 MB L1, 4 MB Shared L2, 1-to-2 Multicast XBAR
│   ├── pe/              # 4x256 clustered 1024-MAC core with INT8 / W4-g32 / W8A16 / Native BF16 support
│   ├── vpu/             # 32-lane/core SIMD VPU & 0-ULP standard-cell SFU ROMs (incl. zero-area sigmoid/tanh)
│   ├── top/             # SoC delivery top (`rrnpu_subsystem_top`), single-clock ARSR/ICG & UPF PG controller
│   └── sim/             # Verilator testbenches for 256-PE Wire-ABI golden core & 2x1024 autonomous subsystem
├── asic/                # TSMC N12 (700 MHz) & N6 (1.0 GHz) DC/FC Tcl, SDC, SRAM JSONs, UPF, DFT/MBIST, SpyGlass/LEC
├── runtime/             # 100% Apache-2.0 C11/C++17 runtime stack (zero GPL dependencies)
│   ├── firmware/        # On-chip RV32IMC autonomous graph/pano/RAFT/PLE scheduler firmware & shared Wire-ABI
│   ├── hal/             # Lock-free user-mode SQ/CQ Doorbell HAL (`rrnpu_umq.h`), pluggable allocator, CmdQueue API
│   ├── runner/          # Multi-stage resident/chain runners & cryptographic receipt emitters
│   └── llama_backend/   # W4-g32 ggml / VLM execution backend
├── python/              # Dual-track Python SDK & CLI (`rrnpu` primary brand + 100% `opennpu` toolchain compatibility)
├── model_eval/          # Case-by-case 3-tier simulation & PPA evaluation lab across 12 target model cases
├── examples/            # quickstart, offline_demo, custom_op, perception_raft_flow, perception_pano_projection, vlm_gemma4_ple
├── benchmarks/          # TSMC N12 / N6 PPA & 11-family perception/panoramic/VLM benchmark receipts and schemas
├── docs/                # Microarchitecture, compiler/ISA, model zoo, TSMC 12nm/6nm signoff, and simulation guides
├── tests/               # Full-stack compiler, formal symmem verifier, C11 runtime, and zero-GPL hygiene tests
└── release/             # Cryptographic runtime source manifest (`SOURCE_MANIFEST.json`)
```

---

## Quickstart

### 1. Clone & Install the Compiler Toolchain

```bash
git clone https://github.com/openrime/Rime-reality-NPU.git
cd Rime-reality-NPU

python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[host]"
```

### 2. Explore Scalable ASIC Profiles & Compile Target Models

```bash
# List scalable 12nm/6nm RR-NPU profiles (rrnpu_1x256 .. rrnpu_4x1024) and 25 registered model recipes
# (`rrnpu` is the primary CLI; `opennpu` remains 100% supported as a compatible alias)
rrnpu list-profiles
rrnpu list-recipes

# Inspect dry-run compilation & memory/precision schedules for priority models
rrnpu compile --recipe raft_small --hw-profile rrnpu_n12_700m --dry-run
rrnpu compile --recipe jepa360_vits16_erp --hw-profile rrnpu_n12_700m --dry-run
rrnpu compile --recipe vggt_pano_6view --hw-profile rrnpu_n6_1ghz --dry-run
rrnpu compile --recipe vggt_mobile --hw-profile rrnpu_n6_1ghz --dry-run
rrnpu compile --recipe gemma4_e2b_w4 --hw-profile rrnpu_n12_700m --dry-run
rrnpu compile --recipe gemma_4b_w4 --hw-profile rrnpu_n6_1ghz --dry-run

# Verify offline bundles & export whole-graph autonomous schedule binaries (`graph_plan.bin` + 64B SQE)
rrnpu verify examples/offline_demo --strict
python3 examples/perception_raft_flow/run_raft_asic_plan.py
python3 examples/perception_pano_projection/run_pano_asic_plan.py
python3 examples/vlm_gemma4_ple/run_gemma4_asic_plan.py

# Run all 12 Case-by-Case 3-Tier model simulation & PPA evaluations (`model_eval/cases/*`)
make eval
```

### 3. Run Cycle-Accurate Verilator RTL Simulation

```bash
# 1) Single-cluster 256-PE 0-ULP OpenNPU Wire-ABI golden regression
make sim JOBS=4 && make -C rtl/sim lint smoke JOBS=4

# 2) Full 2x1024 MAC + 6 MB SRAM + 2D GridSample + OP22 Pano Projector + RV32IMC + SQ/CQ Doorbell subsystem
make asic-lint asic-sim JOBS=4
```

### 4. Build the Pure `Apache-2.0` C11 Runtime & Run Full Regression Suite

```bash
# Builds libopennpu_hal.a (incl. lock-free SQ/CQ Doorbell, RV32 FW model, pluggable allocator) & runs all tests
make build
make test
make docs
```

---

## License & Attribution

- **100% Pure [Apache License 2.0](LICENSE)** across the entire `Rime-reality-NPU` (`RR-NPU`) repository — covering all SystemVerilog RTL (`rtl/`), TSMC 12nm/6nm physical implementation scripts (`asic/`), on-chip RV32IMC firmware (`runtime/firmware/`), lock-free user-mode SQ/CQ HAL and physical memory allocator (`runtime/hal/`), Python compiler & formal verifier (`python/opennpu/`), benchmarks, and documentation. **Zero `GPL-2.0` or `AGPL` code is included.**
- Built upon [`openasic-org/OpenNPU`](https://github.com/openasic-org/OpenNPU) (`v1.1.0`), originally developed by VIPLAB (Fudan University) and StarSilicon. External model checkpoints remain subject to their upstream weights licenses (see [`docs/third_party_licenses.md`](docs/third_party_licenses.md)).
