# Rime-reality-NPU (RR-NPU) Microarchitecture & Scalable ASIC Specification

**Rime-reality-NPU** (**RR-NPU**) extends [`openasic-org/OpenNPU`](https://github.com/openasic-org/OpenNPU) (`v1.1.0`, `rtl_160m/` pipeline baseline) from a single-core FPGA general-purpose NPU into a commercial-grade, scalable **12nm / 6nm Vision-Perception & Multimodal VLM ASIC NPU** while preserving **100% 64-byte Wire-ABI (`0x4E315047`) compatibility** with the OpenNPU compiler and formal verification stack.

---

## 1. Subsystem Topology ($2 \times 1024$ MAC Baseline)

The flagship baseline adopts a **"Logical Dual-Core, Physical $4 \times 256$ Clustered, Symmetric Shared L2, Unified Single-Clock"** topology (`rtl/top/opennpu_subsystem_top.sv`):

```mermaid
flowchart TB
    subgraph SUB["Rime-reality-NPU / RR-NPU ASIC Subsystem (2048 MAC · 64-Lane VPU · 6 MB Zero-TDP SRAM · Single Clock)"]
        DB["User-Mode Lock-Free SQ/CQ Doorbell & ISP Frame-Sync Trigger (opennpu_doorbell_sqcq)<br/>0-Syscall MMIO Poke (<200 ns) · Dual-Priority Queue (ISP/Vision > VLM) · Coalesced MSI/IRQ"]
        RV32["On-Chip RV32IMC Autonomous Scheduler uC (opennpu_rv32imc_sched_uc)<br/>~45K Gates + 16 KB ITCM + 16 KB DTCM · WFI Clock Gating · Dynamic PLE PA Gen · Token Preemption"]
        CMDQ["Hardware Command Queue & Dual-Core Barrier (opennpu_cmd_queue)<br/>Autonomous RAFT 6-12 Iter Loop · Gemma 4 Async PLE Sync · Core 1 Power-Gating"]

        subgraph C0["NPU Core 0 (PD_TOP Always-On)"]
            PE0["1024-MAC Clustered Array (4 x 256 Golden Sub-Clusters)<br/>0-Cycle Geometries: 32x32 | 16x64 | 1x64x16K (W4-g32)<br/>Multi-Precision: 1.0x INT8/W4 | 0.5x W8A16 | 0.25x Native BF16"]
            VPU0["32-Lane SIMD VPU (4 x 8-Lane Lockstep Slices)<br/>Single-Cycle SFU: exp2/rcp/rsqrt/log2 + Zero-Area sigmoid/tanh + 1D/2D RoPE"]
            L10["1 MB Private L1 SRAM (16x 4096x128b Simple-2P Macros)<br/>Double-Buffer + FlashAttention-2 Residency + MBIST/Repair"]
        end

        subgraph SPINE["Central Shared Memory & Perception DMA Spine"]
            L2["4 MB Shared L2 SRAM (16x 8192x256b Single-Port HD Macros)<br/>Hardware TP=2 Atomic All-Reduce · RAFT Tiled 4D Correlation · VGGT Multi-View KV"]
            XBAR["1-to-2 Hardware Multicast Crossbar (opennpu_mcast_xbar)<br/>Single L2/DDR Read -> Dual-Core Synchronous Broadcast + UPF Clamp"]
            DMA["Unified 128/256-bit AXI4 Master DMA + 40-bit Seg-MMU<br/>+ 4-Way Line-Cached 2D GridSample (OP18) & 3x3 Unfold (OP19, Wrap-X)<br/>+ Panoramic Projection Engine (OP22: NV12 -> Phase-Aligned RGB8 -> L2 + NV12 DDR) + PLE Gather (OP17)"]
        end

        subgraph C1["NPU Core 1 (PD_CORE1 Header-Switched Power-Gated Domain)"]
            PE1["1024-MAC Clustered Array (4 x 256 Golden Sub-Clusters)<br/>0-Cycle Geometries: 32x32 | 16x64 | 1x64x16K (W4-g32)<br/>Multi-Precision: 1.0x INT8/W4 | 0.5x W8A16 | 0.25x Native BF16"]
            VPU1["32-Lane SIMD VPU (4 x 8-Lane Lockstep Slices)<br/>Single-Cycle SFU: exp2/rcp/rsqrt/log2 + Zero-Area sigmoid/tanh + 1D/2D RoPE"]
            L11["1 MB Private L1 SRAM (16x 4096x128b Simple-2P Macros)<br/>Shutdown SD Pin + UPF Clamp-0 Isolation + MBIST/Repair"]
        end
    end

    HOST["Host Application (Linux / Android / QNX / FreeRTOS / Bare-Metal) · 100% Apache-2.0 Shared-Memory SQ/CQ"]
    ISP["Camera ISP / VIO Hardware Frame-Sync Pulse (0 Host CPU Wakeups)"]
    AXI["SoC NoC / Unified 256-bit AXI4 Master <-> External LPDDR4X / LPDDR5 (>= 32 GB/s, >= 6-8 GB)"]
    HOST --> DB
    ISP --> DB
    DB <--> RV32
    RV32 --> CMDQ
    CMDQ --> C0
    CMDQ <--> SPINE
    CMDQ --> C1
    C0 <--> XBAR
    C1 <--> XBAR
    L2 <--> XBAR
    XBAR <--> DMA
    DMA <--> AXI
```

---

## 2. Scalable Hardware Configurations (`1x256` to `4x1024`)

All structural dimensions are parameterized in RTL (`NUM_CORES`, `CLUSTERS_PER_CORE`, `VPU_SLICES`, `L1_BYTES_PER_CORE`, `L2_SHARED_BYTES`, `AXI_DATA_W`) and mirrored 1:1 in `python/opennpu/isa/asic_profiles.py`:

| Hardware Profile | Cores × Clusters | Total MACs | Total VPU | On-Chip SRAM | Target Node & Clock | Peak INT8 / W8A16 / BF16 | Target Market |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `asic_1x256` | `1 × (1×256)` | 256 | 8-lane | 1 MB | N12 @ 700 MHz | 0.36 / 0.18 / 0.09 TOPS | Phase-1 0-ULP Wire-ABI Golden Core / Ultra-tiny IoT |
| `asic_1x1024` | `1 × (4×256)` | 1024 | 32-lane | 3 MB | N12 @ 700 MHz | 1.43 / 0.72 / 0.36 TOPS | Smart IPC / Single-Camera Monocular Depth & CLIP |
| **`asic_n12_700m`** | **`2 × (4×256)`** | **2048** | **64-lane** | **6 MB** | **N12 @ 700 MHz** | **2.87 / 1.43 / 0.72 TOPS** | **Recommended Robotics / Drones / Automotive (<5M vol)** |
| **`asic_n6_1ghz`** | **`2 × (4×256)`** | **2048** | **64-lane** | **6 MB** | **N6 @ 1.0 GHz** | **4.10 / 2.05 / 1.02 TOPS** | **AR/AI Glasses (<0.5 W Envelope) & High-Volume SoCs** |
| `asic_4x1024` | `4 × (4×256)` | 4096 | 128-lane | 12 MB | N6 @ 1.0 GHz | 8.19 / 4.10 / 2.05 TOPS | Multi-Sensor Autonomous Driving / Embodied Humanoids |

---

## 3. Key Microarchitectural Subsystems

### 3.1 Clustered Multi-Precision PE Engine (`rtl/pe/opennpu_pe_core_1024.sv`)
- **Physical $4 \times 256$ Sub-Clustering**: Rather than building a monolithic $64 \times 64$ crossbar whose 0-cycle muxes and adder trees fail 1 GHz timing closure, each 1024-MAC core instantiates four timing-closed 256-MAC sub-clusters (`opennpu_pe_array.sv`) with cluster-level Integrated Clock Gating (`opennpu_icg`) and operand isolation.
- **0-Cycle Three-Geometry Morphing**:
  - `32×32` (`PE_GEOM_32X32`): 2×2 spatial quadrant aggregation for dense Conv2D (`ResNet-50`), ViT projections (`DINOv3`, `VGGT-Mobile`), `RAFT` correlation matmuls, and `Gemma` prefill.
  - `16×64` (`PE_GEOM_16X64`): Wide-channel fine-grained mode eliminating padding waste on narrow layers in `MobileCLIP-S1/S2`, `ZipDepth`, and `RAFT` ConvGRU.
  - `1×64×16K` (`PE_GEOM_1X64X16K`): Zero-extra-multiplier `W4-g32` online dequantization + cross-cluster FP32 K-reduction tree for `Gemma-1.5B`, `Gemma 4 E2B`, and `Gemma-4B` autoregressive decode.
- **In-Array Multi-Precision Ratios**:
  - `1.00×` **INT8 / W4A8** (`2048 MAC/cyc` chip-wide)
  - `0.50×` **W8A16** (`1024 MAC/cyc` chip-wide: two-phase hi/lo byte composition with exact 32-bit/FP32 accumulation for `DINOv3` activation outliers, `ZipDepth` continuous depth decoder, and `RAFT` ConvGRU iterative flow accumulation)
  - `0.25×` **Native BF16** (`512 MAC/cyc` chip-wide: exact IEEE BF16 $\times$ BF16 $\rightarrow$ FP32 accumulation for `VGGT-Mobile` 3D pointmap/pose DPT heads)

### 3.2 64-Lane SIMD VPU & Zero-TDP Standard-Cell SFU (`rtl/vpu/opennpu_vpu_32lane.sv`)
- Scales OpenNPU's 8-lane programmable microcode VPU to **32 lanes per Core (64 lanes total)** via 4 row-striped 8-lane slices, maintaining a balanced `32:1` MAC:VPU ratio and 100% binary compatibility with `OP20` / `OP21` 64-bit VPU microprograms.
- **Zero-TDP Standard-Cell ROMs**: Replaces all FPGA `initial` Block-RAM tables with pure combinational/registered standard-cell `case` ROMs (`opennpu_vpu_sfu8_bram.sv`, `opennpu_simd_act8_rom_fn.svh`), achieving 0-ULP equivalence with zero foundry ROM/TDP macro dependencies.
- **Zero-Area `sigmoid` & `tanh` Reuse**: Extends the single-cycle pipelined `exp2` + `rcp` PWL datapath (`SFU_OP_SIGMOID = 5`, `SFU_OP_TANH = 6`) to directly accelerate `RAFT` ConvGRU gates alongside Online Softmax, LayerNorm/RMSNorm, SwiGLU/GeGLU, and 1D/2D/Proportional RoPE.

### 3.3 2D GridSample (`OP18`), $3 \times 3$ Unfold (`OP19`) & Panoramic Projection Transformer (`OP22`) (`rtl/dma/`)
- **2D GridSample & Circular $3 \times 3$ Unfold (`opennpu_gridsample_2d.sv`)**: Eliminates CPU fallback on `RAFT` dynamic optical-flow correlation lookups (`OP_DMA_GRIDSAMPLE = 18`), learned Convex $8\times$ upsampling (`OP_DMA_UNFOLD3X3 = 19`), and periodic horizontal longitude wrapping (`OP18_GS_FLAG_WRAP_X`) across $\pm 180^\circ$ panoramic `ERP` seams, backed by a **4-Way Associative 128-bit L1 Line Cache** (`> 3.2\times` read amplification inside `~0.08 mm²` @ N6 / `~0.15 mm²` @ N12).
- **Panoramic Projection Transformer (`opennpu_pano_proj_2d.sv`, `OP_DMA_PANO_PROJECT = 22`)**:
  - **Unified External `NV12 (YUV420)` Input**: Strictly consumes `NV12` (`BT.601` or `BT.709`, `1.5 B/px`) from 40-bit LPDDR into a **16 KB Zero-TDP Single-Port 2D Tile Cache** (`512 × 256b`). Upstream static `RGB8` panoramas are pre-converted to `NV12` (`rgb8_to_nv12`) prior to DMA submission.
  - **Phase-Aligned `RGB8` Internal Grid Resampling**: Eliminates `NV12` non-linear resampling chroma phase shift / color fringing by compensating MPEG-2/H.264 `NV12` chroma siting offsets at all 4 integer bilinear corners via fixed-point `YUV2RGB` before executing `Q0.16` 4-tap `RGB8` bilinear interpolation and dual-eye equatorial `smoothstep` seam blending.
  - **Hardened Parametric Suite + `16×16` Coarse Control-Mesh Extensibility**: Supports target cameras `{ERP, 1..8-View Horizon-Stabilized Pinhole, UnifiedSphere (Dewarp/Wide/UltraWide/LittlePlanet), 16×16 Coarse Control-Mesh}` with SO(3) IMU quaternion stabilization and source lenses `{ERP, Equidistant, Mei, Pinhole+RadTan, 13-Param OmniRadtanPro}` plus reserved extension slot `2` (`DoubleSphere` lowered via the 2048-byte `16×16` Coarse Control-Mesh or `ext_lens_*` co-processor hook).
  - **Dual-Branch Output**: Simultaneously streams phase-aligned `RGB8` or fused ImageNet-normalized `INT8` / `Q8.8` into Shared L2 / Core L1 (`write_onchip`) while converting resampled `RGB8` via `RGB2YUV` with tile-local `2×2` chroma subsampling into **Dual-Plane `NV12`** in LPDDR (`write_ddr_nv12`) with an IEEE 802.3 CRC-32 signature (`CQE.w[6]`) for Display Engine / VENC feed and standalone post-silicon bring-up (`num_vision_stages = 0`).

### 3.4 Zero-TDP 6 MB Foundry SRAM, RV32IMC Autonomous Scheduler & User-Mode SQ/CQ Doorbell (`rtl/memory/`, `rtl/control/`)
- **Zero True-Dual-Port Policy**: `2 × 1 MB` Private L1 uses `16 × 4096×128b` High-Speed Simple-2P (`1R1W`) macros per core; `4 MB` Central Shared L2 (`configurable 3 MB / 4 MB / 8 MB`) uses `16 × 8192×256b` High-Density Single-Port (`1RW`) macros with hardware atomic `INT32/FP32` `TP=2` All-Reduce.
- **Zero-Syscall User-Mode SQ/CQ Doorbell & ISP Trigger (`opennpu_doorbell_sqcq.sv`)**: Eliminates Linux kernel per-stage `ioctl`/`UIO` direct-drive latency (`15–50 us` per wakeup) and removes all `GPL-2.0-only` driver dependencies. Applications enqueue 64-byte SQEs into user-mapped shared memory (`CARVEOUT`, `IO_COHERENT`, or mainline `/dev/dma_heap`) and poke one MMIO doorbell (`< 200 ns`), or bind a preset perception SQE directly to `isp_frame_trig_pulse` (`0` Host CPU cycles). Dual hardware queues strictly prioritize `Priority 0/1` (`ISP/Vision`) over `Priority 2+` (`VLM`).
- **On-Chip RV32IMC Autonomous Micro-Controller (`opennpu_rv32imc_sched_uc.sv`)**: A single-clock RV32IMC core (`~45K` gates + `16 KB ITCM + 16 KB DTCM` Single-Port SRAM, `~0.04 mm²` @ N6 / `~0.09 mm²` @ N12, WFI clock-gated) pops SQEs, switches 40-bit Seg-MMU contexts, chains multi-stage Vision graphs, computes dynamic 40-bit `Gemma 4 E2B` PLE addresses (`base + layer*stride + token_id*row_bytes`) across multi-token decode batches while the Host CPU sleeps, and yields cleanly at VLM token boundaries whenever a high-priority Vision/ISP frame arrives.
- **Hardware Command Queue & Core 1 Power Gating (`opennpu_cmd_queue.sv`)**: Executes `RAFT`'s 6–12 ConvGRU iterations via hardware `LOOP_BEGIN/LOOP_END` descriptors, synchronizes `OP17` PLE prefetches, and collapses `PD_CORE1` via `opennpu_core_pg_ctrl` (`SET_CORE1_PG = 0x25`) during bandwidth-bound Batch=1 LLM/VLM Decode.
