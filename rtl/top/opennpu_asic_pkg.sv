`ifndef OPENNPU_ASIC_PKG_SV
`define OPENNPU_ASIC_PKG_SV
`timescale 1ns/1ps

// =============================================================================
// Rime-reality-NPU (RR-NPU) Architectural & Wire-ABI Parameter Package
// Targets: TSMC N12 (12FFC+ @ 700/800 MHz) & TSMC N6 (@ 1.0 GHz)
// Baseline: 2 x 1024 MAC (4x256 Clustered) + 64-lane VPU + 6 MB L1/L2 SRAM
// =============================================================================
package opennpu_asic_pkg;

    // -------------------------------------------------------------------------
    // 1. Wire-ABI & Hardware Identity Constants (100% OpenNPU v1.x Compatible)
    // -------------------------------------------------------------------------
    localparam logic [31:0] OPENNPU_WIRE_MAGIC      = 32'h4E315047; // "N1PG" 64B packet stream
    localparam logic [31:0] OPENNPU_LEGACY_CORE_ID  = 32'h4E315042; // Single-cluster v1 ID
    localparam logic [31:0] OPENNPU_ASIC_CORE_ID    = 32'h4E325041; // "N2PA" Dual-Core ASIC ID
    localparam logic [31:0] OPENNPU_MMU_ID          = 32'h4E324D55; // "N2MU" 40-bit Seg-MMU
    localparam logic [31:0] OPENNPU_ASIC_CAP_N12_N6 = 32'h22280201; // 2-core, 40b PA, GridSample+W8A16+BF16

    // -------------------------------------------------------------------------
    // 2. Default Subsystem Scalability Anchor (2 x 1024 MAC, 6 MB SRAM)
    // -------------------------------------------------------------------------
    localparam int DEFAULT_NUM_CORES          = 2;
    localparam int DEFAULT_CLUSTERS_PER_CORE  = 4;       // 4 x 256 MAC = 1024 MAC / Core
    localparam int MACS_PER_CLUSTER           = 256;
    localparam int DEFAULT_VPU_LANES_PER_CORE = 32;      // 32-lane / Core = 64-lane Total (32:1 ratio)
    localparam int DEFAULT_L1_BYTES_PER_CORE  = 1048576; // 1 MB private L1 per Core (2 MB Total)
    localparam int DEFAULT_L2_SHARED_BYTES    = 4194304; // 4 MB central shared L2 (configurable 3M/4M)
    localparam int DEFAULT_AXI_DATA_W         = 256;     // Unified 128/256-bit SoC AXI4 Master
    localparam int DEFAULT_PA_W               = 40;      // 16 GiB Seg-MMU Physical Address

    // -------------------------------------------------------------------------
    // 3. Reconfigurable Multi-Core PE Geometries (0-Cycle Switching)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        PE_GEOM_32X32     = 2'd0, // 4x(16x16) aggregated: ResNet-50, DINOv3, VGGT, RAFT Corr, Prefill
        PE_GEOM_16X64     = 2'd1, // Fine-grained narrow-channel: MobileCLIP, ZipDepth, RAFT ConvGRU
        PE_GEOM_1X64X16K  = 2'd2, // Long-K W4-g32 online dequant: Gemma-1.5B & Gemma-4B (E2B/4B) Decode
        PE_GEOM_M1_FOLD   = 2'd3  // Cluster-local M=1 W4-g32 vector fold
    } pe_geom_e;

    // -------------------------------------------------------------------------
    // 4. Multi-Precision Execution Modes (Same Physical Array)
    //    - INT8 / W4A8 : 1.00x peak (2048 MAC/cyc @ 2x1024)
    //    - W8A16       : 0.50x peak (1024 MAC/cyc @ 2x1024) -> INT8 W x INT16/BF16 A
    //    - BF16        : 0.25x peak ( 512 MAC/cyc @ 2x1024) -> IEEE BF16 x BF16 -> FP32
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        PE_PREC_INT8_W4   = 2'b00, // 1.0x throughput (INT8 or W4-g32 when is_w4=1)
        PE_PREC_W8A16     = 2'b01, // 0.5x throughput (DINOv3 outliers, ZipDepth dec, RAFT ConvGRU)
        PE_PREC_BF16      = 2'b10, // 0.25x throughput (VGGT-Mobile 3D geometry/pose regression head)
        PE_PREC_FP16_EXT  = 2'b11  // Reserved / FP16 compatibility alias
    } pe_prec_e;

    // OP2 Backward-Compatible Extended Flag Bits (bits [16:14] in 64B descriptor w[1])
    localparam int OP2_EXT_W8A16_BIT      = 14; // 1 = W8A16 half-rate mode
    localparam int OP2_EXT_NATIVE_BF16    = 15; // 1 = True 1/4-rate IEEE BF16 mode (vs legacy BFP)
    localparam int OP2_EXT_TP2_REDUCE_BIT = 16; // 1 = Dual-core L2 All-Reduce partial sum writeback

    // -------------------------------------------------------------------------
    // 5. Extended 64-Byte Wire-ABI Opcodes (Perception + VLM ASIC Extensions)
    // -------------------------------------------------------------------------
    localparam logic [7:0] OP_MORPH_PE_GEMM    = 8'd2;
    localparam logic [7:0] OP_DMA_LOAD         = 8'd4;
    localparam logic [7:0] OP_DMA_STORE        = 8'd5;
    localparam logic [7:0] OP_DMA_INDEXED_ROW  = 8'd17; // Indirect MoE / Gemma 4 PLE Table Gather
    localparam logic [7:0] OP_DMA_GRIDSAMPLE   = 8'd18; // NEW: 2D Bilinear GridSample (RAFT / ZipDepth)
    localparam logic [7:0] OP_DMA_UNFOLD3X3    = 8'd19; // NEW: 3x3 Spatial Unfold (RAFT Convex Upsample)
    localparam logic [7:0] OP_VPU_LOAD_IMEM    = 8'd20;
    localparam logic [7:0] OP_VPU_LAUNCH       = 8'd21;
    localparam logic [7:0] OP_DMA_PANO_PROJECT = 8'd22; // NEW: Panoramic Projection + NV12/YUV<->RGB + DDR Display/Bringup
    localparam logic [7:0] OP_MICROLOOP_1D     = 8'd32;
    localparam logic [7:0] OP_MICROLOOP_2D     = 8'd33;
    localparam logic [7:0] OP_CMDQ_LOOP_CTRL   = 8'd34; // NEW: On-chip HW loop (RAFT 6-12 ConvGRU iters)
    localparam logic [7:0] OP_CMDQ_BARRIER     = 8'd35; // NEW: Dual-core barrier & PLE async DMA sync

    // -------------------------------------------------------------------------
    // 5b. Panoramic Projection Transformer (OP22) Target, Lens & Format Enums
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        PANO_TGT_ERP            = 3'd0, // Canonical 2:1 Equirectangular
        PANO_TGT_PINHOLE        = 3'd1, // Multi-view virtual perspective pinhole slice (1..8 views)
        PANO_TGT_UNIFIED_SPHERE = 3'd2, // UnifiedSphereCamera (Wide / Ultra-Wide / Dewarp / Little Planet)
        PANO_TGT_COARSE_MESH    = 3'd3  // 16x16 Coarse Control-Mesh slot for post-silicon / custom models
    } pano_target_e;

    typedef enum logic [2:0] {
        PANO_LENS_ERP             = 3'd0, // Equirectangular source (periodic X-wrap + Y-clamp)
        PANO_LENS_EQUIDISTANT     = 3'd1, // Kannala-Brandt equidistant fisheye + RadTan
        PANO_LENS_EXT_SLOT        = 3'd2, // Reserved model extension slot (e.g. DoubleSphere via Mesh/Hook)
        PANO_LENS_MEI             = 3'd3, // Mei unified omnidirectional fisheye + RadTan
        PANO_LENS_PINHOLE_RADTAN  = 3'd4, // Standard perspective pinhole + Brown-Conrady RadTan
        PANO_LENS_OMNI_RADTAN_PRO = 3'd6  // 13-param Mei + higher-order RadTan + Prism (Insta360 v6)
    } pano_lens_e;

    // Projector input is unified strictly on NV12 (YUV420) (`RGB8` images pre-convert via `rgb2yuv` before OP22)
    typedef enum logic [2:0] {
        PANO_FMT_NV12_BT601 = 3'd0, // YUV420 semi-planar (Y + interleaved UV, BT.601 CSC)
        PANO_FMT_NV12_BT709 = 3'd1  // YUV420 semi-planar (Y + interleaved UV, HD/4K BT.709 CSC)
    } pano_src_fmt_e;

    // On-chip NN branch output format (after `YUV2RGB`); DDR writeback branch always writes dual-plane NV12!
    typedef enum logic [2:0] {
        PANO_ONCHIP_RGB8      = 3'd0, // Post-YUV2RGB 8-bit RGB8 -> L2/L1 (also dumpable via OP5 for CSC bring-up)
        PANO_ONCHIP_NORM_INT8 = 3'd1, // Post-YUV2RGB + ImageNet-normalized INT8 tensor -> L2 / Core L1
        PANO_ONCHIP_NORM_Q88  = 3'd2  // Post-YUV2RGB + ImageNet-normalized 16-bit Q8.8 / BF16 -> L2 / Core L1
    } pano_onchip_fmt_e;

    // -------------------------------------------------------------------------
    // 6. Hardware SFU Opcodes (Single-Cycle Pipelined, Zero-Area Sigmoid/Tanh)
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        SFU_OP_EXP     = 3'd0,
        SFU_OP_EXP2    = 3'd1,
        SFU_OP_RECIP   = 3'd2,
        SFU_OP_RSQRT   = 3'd3,
        SFU_OP_LOG2    = 3'd4,
        SFU_OP_SIGMOID = 3'd5, // Reuses exp2 + rcp pipeline for RAFT ConvGRU gates
        SFU_OP_TANH    = 3'd6  // Reuses exp2 + rcp pipeline for RAFT ConvGRU update
    } sfu_op_e;

    // -------------------------------------------------------------------------
    // 7. Central Crossbar Multicast & Routing Modes
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        XBAR_UNICAST_C0   = 2'b00, // Route L2/DMA -> Core 0 L1 only (e.g., Core 1 Power-Gated Decode)
        XBAR_UNICAST_C1   = 2'b01, // Route L2/DMA -> Core 1 L1 only
        XBAR_BCAST_BOTH   = 2'b10, // 1-to-2 Hardware Multicast: single L2/DDR read -> Core 0 & Core 1
        XBAR_TP2_ALLRED   = 2'b11  // Dual-Core Tensor-Parallel (TP=2) L2 atomic reduction
    } xbar_route_e;

endpackage
`endif
