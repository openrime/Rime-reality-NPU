# Rime-reality-NPU (RR-NPU) TSMC 12nm / 6nm Physical Implementation & PPA Signoff Guide

Complementing the microarchitecture specification [`docs/architecture.md`](architecture.md), this guide documents the physical implementation methodology, EDA scripts (`asic/`), and signoff gates taking **Rime-reality-NPU** (**RR-NPU**) from FPGA RTL to TSMC N12 (`12FFC+`) and TSMC N6 tape-out.

---

## 1. TSMC N12 vs. TSMC N6 PPA Summary ($2 \times 1024$ MAC · 6 MB SRAM)

| Metric (85°C Typical, 50% Effective Utilization) | TSMC N12 (`12FFC+` @ 700 MHz)<br>*Recommended Cost-Performance Sweet Spot* | TSMC N6 (`N6` @ 1.0 GHz)<br>*High-Efficiency / Wearable Flagship* |
| :--- | :---: | :---: |
| **Peak Throughput (`INT8` / `W8A16` / `BF16`)** | `2.867 / 1.434 / 0.717 TOPS` | `4.096 / 2.048 / 1.024 TOPS` |
| **Operating Voltage** | `0.72 – 0.75 V` *(800 MHz Boost @ 0.80 V)* | `0.75 V` *(650 MHz DVFS @ 0.65 V)* |
| **Standard-Cell Logic Area (~10.5M Gates incl. GridSample)** | `2.20 – 2.65 mm²` *(GridSample ~0.15 mm²)* | `0.90 – 1.15 mm²` *(GridSample ~0.08 mm²)* |
| **6 MB Zero-TDP Foundry SRAM Macro Area** | `5.40 – 6.20 mm²` *(3 MB L2 option: ~4.3 mm²)* | `2.65 – 2.95 mm²` |
| **Total NPU Subsystem Area (incl. Halo & Routing)** | **`8.4 – 9.9 mm²` (Median `9.1 mm²`)** | **`3.9 – 4.6 mm²` (Median `4.2 mm²`)** |
| **Active Core Power @ 50% Utilization** | **`0.52 – 0.72 W` (Median `0.62 W`)** | **`0.42 – 0.58 W` (Median `0.49 W`; `0.38 W` @ 0.65V)** |
| **Effective Energy Efficiency** | `2.0 – 2.7 eTOPS/W` (Median `2.3`) | **`3.5 – 4.9 eTOPS/W` (Median `4.2`; `~5.3` @ 0.65V)** |
| **Relative Mask + IP + Signoff NRE** | **`~0.30 – 0.40×` (Saves 60%–70% NRE)** | `1.00×` (EUV multi-layer baseline) |

---

## 2. Five Pillars of FPGA-to-ASIC RTL Transformation

1. **Zero-TDP Memory Compiler Mapping (`rtl/memory/opennpu_sram_wrappers.sv`)**:
   - All FPGA inferred Block RAMs and `initial`-initialized LUT tables have been replaced.
   - `2 × 1 MB` Private L1 maps to `32 × (4096×128b)` High-Speed Simple-2P (`1R1W`) macros (`asic/tsmc_n12/sram_macros_n12.json`).
   - `4 MB` Shared L2 maps to `16 × (8192×256b)` High-Density Single-Port (`1RW`) macros (`L2_SHARED_BYTES` parameterizable to `3 MB` if strict N12 die-size capping is chosen).
   - The on-chip `RV32IMC` Autonomous Scheduler Micro-Controller (`u_rv32imc_sched_uc`) adds only `2 × (4096×32b)` (`16 KB ITCM + 16 KB DTCM` = `32 KB` Single-Port `1RW` SRAM) and `~45K` gates (`~0.04 mm²` @ N6 / `~0.09 mm²` @ N12), clock-gated in `WFI` when idle while eliminating `0.4–2.5 ms` per-frame Linux direct-drive scheduling overhead.
   - The Panoramic Projection Transformer (`u_pano_proj_2d`, `OP22`) integrates a `512 × 256b` (`16 KB`) Single-Port `1RW` Zero-TDP 2D Tile Cache SRAM (`pano_tile_cache_sram_bytes = 16384`) + unrolled shift-add CORDIC & phase-aligned `RGB8` resampler (`~62K` gates, `~0.07 mm²` @ N6 / `~0.14 mm²` @ N12) while preserving the `6 MB` (`6291456 B`) primary compute SRAM macro envelope.
   - Constant VPU SFU and activation PWL tables map to 0-ULP standard-cell combinational `case` ROMs (`opennpu_vpu_sfu8_bram.sv`, `opennpu_simd_act8_rom_fn.svh`).
2. **Unified Single-Clock Domain & Hierarchical ICG (`rtl/top/opennpu_reset_icg.sv`)**:
   - Merges OpenNPU's FPGA 1:2 `shell_clk` / `matrix_clk` into a single synchronous clock tree (`sys_clk`), eliminating 5 async CDC FIFOs and simplifying CTS.
   - Inserts explicit foundry `CKLNQD` Integrated Clock Gating (`opennpu_icg`) at the SRAM bank, 256-PE sub-cluster, 8-lane VPU slice, 2D GridSample engine, and Core 1 domain levels.
3. **Symmetric "Left Core 0 — Center 4 MB L2 — Right Core 1" Floorplan**:
   - Places the 16 shared L2 SP macros, 1-to-2 Multicast Crossbar, 256-bit AXI4 DMA, and 2D GridSample unit in the central spine, minimizing wireflight to Core 0 (left) and Core 1 (right) while keeping each 256-PE sub-cluster locally routed.
4. **IEEE 1801 UPF Core 1 Power Gating (`asic/upf/opennpu_subsystem.upf`)**:
   - Wraps `u_npu_core1_pg` inside `PD_CORE1` with header switch `SW_CORE1_HDR` and clamp-0 isolation `ISO_CORE1_TO_TOP` sequenced in hardware by `opennpu_core_pg_ctrl` and Command Queue opcode `SET_CORE1_PG (0x25)`.
5. **DFT, MBIST & Formal Signoff (`asic/dft/`, `asic/signoff/`)**:
   - Domain-isolated scan compression (`32 -> 128` chains), ICG `TE` scan-enable hookup, full-speed MBIST + eFuse row/column redundancy repair (`repair_fuse_cfg[7:0]`), SpyGlass Lint/CDC/RDC/LP zero-waiver checks, and Phase-1 256-PE Formality LEC proof (`lec_256pe_golden.do`).
