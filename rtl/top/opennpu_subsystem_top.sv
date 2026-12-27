`ifndef OPENNPU_SUBSYSTEM_TOP_SV
`define OPENNPU_SUBSYSTEM_TOP_SV
`timescale 1ns/1ps

// =============================================================================
// Rime-reality-NPU (RR-NPU) 12nm / 6nm Perception & Multimodal NPU Top-Level
//   - Architecture Baseline:
//       * 2 x 1024 MACs (2048 MAC Total; 4 x 256 Physical Sub-Clusters / Core)
//       * Multi-Precision: 1.0x INT8/W4-g32 | 0.5x W8A16 | 0.25x Native BF16
//       * 64-Lane SIMD VPU (2 x 32-Lane) + Single-Cycle SFU (`sigmoid/tanh/RoPE`)
//       * 6 MB On-Chip Foundry SRAM (2 x 1 MB Private L1 + 4 MB Shared L2)
//       * 1-to-2 Hardware Multicast Crossbar ("Left Core 0 - Mid L2 - Right Core 1")
//       * Unified 128/256-bit AXI4 Master DMA + 40-bit Seg-MMU + 2D GridSample + 3x3 Unfold
//       * Hardware Command Queue (RAFT 6-12 Iter Loop + Barrier + Async PLE Prefetch)
//       * Unified Single-Clock Domain (N12 @ 700/800 MHz, N6 @ 1.0 GHz) + Core 1 Power Gating
// =============================================================================
module opennpu_subsystem_top #(
    parameter int NUM_CORES         = 2,
    parameter int CLUSTERS_PER_CORE = 4,       // 4 x 256 = 1024 MAC / Core
    parameter int VPU_SLICES        = 4,       // 4 x 8 = 32 VPU lanes / Core
    parameter int L1_BYTES_PER_CORE = 1048576, // 1 MB Private L1 / Core
    parameter int L2_SHARED_BYTES   = 4194304, // 4 MB Central Shared L2 (configurable 3M/4M/8M)
    parameter int AXI_DATA_W        = 256,     // Standard 128 or 256-bit SoC AXI4 Master
    parameter int PA_W              = 40       // 16 GiB Physical Address Space
) (
    // Unified Single Clock & Async Reset + DFT Hooks
    input  wire                    clk,
    input  wire                    async_rst_n,
    input  wire                    dft_scan_mode,
    input  wire                    dft_scan_en,
    input  wire                    dft_scan_rst_n,
    // UPF Power Switch Handshake for PD_CORE1 (Core 1 Power-Gating Domain)
    input  wire                    core1_pwr_switch_ack,
    output wire                    core1_pwr_switch_on,
    output wire                    core1_iso_clamp_en,
    // Host SoC AXI4-Lite Control Interface (4 KiB Window: Core0/1 CSRs + Seg-MMU + CmdQueue)
    input  wire [11:0]             s_axi_awaddr,
    input  wire [2:0]              s_axi_awprot,
    input  wire                    s_axi_awvalid,
    output wire                    s_axi_awready,
    input  wire [31:0]             s_axi_wdata,
    input  wire [3:0]              s_axi_wstrb,
    input  wire                    s_axi_wvalid,
    output wire                    s_axi_wready,
    output wire [1:0]              s_axi_bresp,
    output wire                    s_axi_bvalid,
    input  wire                    s_axi_bready,
    input  wire [11:0]             s_axi_araddr,
    input  wire [2:0]              s_axi_arprot,
    input  wire                    s_axi_arvalid,
    output wire                    s_axi_arready,
    output wire [31:0]             s_axi_rdata,
    output wire [1:0]              s_axi_rresp,
    output wire                    s_axi_rvalid,
    input  wire                    s_axi_rready,
    // Hardware Command Queue Fast Descriptor Push Port + Scheme-3 User-Mode SQ/CQ Doorbell & ISP Trigger
    input  wire                    cmdq_push_valid,
    output wire                    cmdq_push_ready,
    input  wire [127:0]            cmdq_push_desc,
    input  wire                    cmdq_enable,
    input  wire                    umq_sqe_valid       = 1'b0,
    output wire                    umq_sqe_ready,
    input  wire [511:0]            umq_sqe_data        = 512'd0,
    input  wire                    isp_frame_trig      = 1'b0,
    input  wire [511:0]            isp_preset_sqe      = 512'd0,
    output wire                    umq_cqe_valid,
    input  wire                    umq_cqe_ready       = 1'b1,
    output wire [255:0]            umq_cqe_data,
    // Runtime Precision & Geometry Policy Controls
    input  wire [1:0]              cfg_core_geom_mode,
    input  wire [1:0]              cfg_prec_mode,
    // Unified SoC 128/256-bit AXI4 Master Interface (LPDDR4X / LPDDR5 >= 32 GB/s)
    output wire [PA_W-1:0]         m_axi_araddr,
    output wire [7:0]              m_axi_arlen,
    output wire [2:0]              m_axi_arsize,
    output wire [1:0]              m_axi_arburst,
    output wire [3:0]              m_axi_arid,
    output wire                    m_axi_arvalid,
    input  wire                    m_axi_arready,
    input  wire [AXI_DATA_W-1:0]   m_axi_rdata,
    input  wire [1:0]              m_axi_rresp,
    input  wire                    m_axi_rlast,
    input  wire                    m_axi_rvalid,
    output wire                    m_axi_rready,
    output wire [PA_W-1:0]         m_axi_awaddr,
    output wire [7:0]              m_axi_awlen,
    output wire [2:0]              m_axi_awsize,
    output wire [1:0]              m_axi_awburst,
    output wire [3:0]              m_axi_awid,
    output wire                    m_axi_awvalid,
    input  wire                    m_axi_awready,
    output wire [AXI_DATA_W-1:0]   m_axi_wdata,
    output wire [AXI_DATA_W/8-1:0] m_axi_wstrb,
    output wire                    m_axi_wlast,
    output wire                    m_axi_wvalid,
    input  wire                    m_axi_wready,
    input  wire [1:0]              m_axi_bresp,
    input  wire                    m_axi_bvalid,
    output wire                    m_axi_bready,
    // MBIST & Redundancy Repair Interface (6 MB Total L1 + L2 Foundry SRAM)
    input  wire                    mbist_en,
    input  wire                    mbist_we,
    input  wire [21:0]             mbist_addr,
    input  wire [255:0]            mbist_wdata,
    input  wire [7:0]              repair_fuse_cfg,
    // Interrupt Output to Host SoC GIC / PLIC
    output wire                    npu_irq
);
    // 1. Unified Single-Clock Tree & ARSR Reset Synchronizer
    wire sys_clk, unused_mat_clk, sys_rst_n, unused_locked;
    opennpu_clocks #(.UNIFIED_SINGLE_CLK(1'b1)) u_clocks_arsr (
        .reference_clk  (clk),
        .resetn         (async_rst_n),
        .dft_scan_mode  (dft_scan_mode),
        .dft_scan_rst_n (dft_scan_rst_n),
        .shell_clk      (sys_clk),
        .matrix_clk     (unused_mat_clk),
        .sync_rst_n     (sys_rst_n),
        .locked         (unused_locked)
    );

    // 2. Core 1 Power-Gating Controller (IEEE 1801 UPF PD_CORE1)
    wire pg_sleep_req, pg_asleep;
    wire core1_idle, core1_clk_en, core1_ret_n, core1_local_rst_n, core1_gated_clk;

    opennpu_core_pg_ctrl u_core1_pg_ctrl (
        .clk               (sys_clk),
        .rst_n             (sys_rst_n),
        .pg_sleep_req      (pg_sleep_req),
        .core1_idle        (core1_idle),
        .pwr_switch_ack_in (core1_pwr_switch_ack),
        .core1_clk_en      (core1_clk_en),
        .core1_iso_en      (core1_iso_clamp_en),
        .core1_ret_n       (core1_ret_n),
        .core1_rst_n       (core1_local_rst_n),
        .core1_pwr_on      (core1_pwr_switch_on),
        .pg_asleep         (pg_asleep)
    );

    opennpu_icg u_core1_domain_icg (
        .clk_in      (sys_clk),
        .en          (core1_clk_en),
        .dft_scan_en (dft_scan_en),
        .clk_out     (core1_gated_clk)
    );

    // 3. Scheme-3 On-Chip Autonomous Scheduler:
    //    User-Mode SQ/CQ Doorbell + Priority Preemptor -> RV32IMC Micro-Core (32 KB TCM) -> HW Command Queue
    wire         uc_sqe_v, uc_sqe_r, uc_hi_pend;
    wire [511:0] uc_sqe_d;
    wire         uc_cqe_v, uc_cqe_r;
    wire [255:0] uc_cqe_d;
    wire [39:0]  unused_cqe_pa;
    wire         msi_irq_pulse;
    wire [31:0]  unused_db_status;

    opennpu_doorbell_sqcq #(.PA_W(PA_W)) u_doorbell_sqcq (
        .clk                  (sys_clk),
        .rst_n                (sys_rst_n),
        .dft_scan_en          (dft_scan_en),
        .db_wr_valid          (1'b0),
        .db_wr_addr           (8'd0),
        .db_wr_data           (32'd0),
        .db_rd_status         (unused_db_status),
        .sqe_in_valid         (umq_sqe_valid),
        .sqe_in_ready         (umq_sqe_ready),
        .sqe_in_data          (umq_sqe_data),
        .isp_frame_trig_pulse (isp_frame_trig),
        .isp_preset_sqe       (isp_preset_sqe),
        .uc_sqe_valid         (uc_sqe_v),
        .uc_sqe_ready         (uc_sqe_r),
        .uc_sqe_data          (uc_sqe_d),
        .uc_high_prio_pending (uc_hi_pend),
        .uc_cqe_valid         (uc_cqe_v),
        .uc_cqe_ready         (uc_cqe_r),
        .uc_cqe_data          (uc_cqe_d),
        .cqe_mem_wr_valid     (umq_cqe_valid),
        .cqe_mem_wr_ready     (umq_cqe_ready),
        .cqe_mem_wr_pa        (unused_cqe_pa),
        .cqe_mem_wr_data      (umq_cqe_data),
        .msi_irq_pulse        (msi_irq_pulse)
    );

    wire         uc_cmdq_v, hw_cmdq_r, cmdq_busy, cmdq_irq, cmdq_err_flag, uc_wfi_sleep;
    wire [127:0] uc_cmdq_desc;
    wire [1:0]   unused_uc_mmu_ctx;
    wire [39:0]  pano_dst_ddr_pa, pano_calib_ddr_pa;
    wire [15:0]  pano_src_h, pano_src_w, pano_sphere_dist_q14, dma_pano_cfg;
    wire [19:0]  pano_src_pitch, pano_dst_pitch;
    wire [3:0]   pano_num_views;
    wire [63:0]  pano_imu_quat_q14;
    wire [31:0]  pano_crc32_sig;
    wire         cq_pano_ext_v;
    wire [39:0]  cq_pano_dst_pa, cq_pano_calib_pa;
    wire [15:0]  cq_pano_src_w, cq_pano_src_h;
    wire [3:0]   cq_pano_views;

    opennpu_rv32imc_sched_uc u_rv32imc_sched_uc (
        .clk                  (sys_clk),
        .rst_n                (sys_rst_n),
        .dft_scan_en          (dft_scan_en),
        .fw_boot_wr_en        (1'b0),
        .fw_boot_addr         (12'd0),
        .fw_boot_wdata        (32'd0),
        .rv32_fw_mode_en      (1'b0),
        .sqe_valid            (uc_sqe_v),
        .sqe_ready            (uc_sqe_r),
        .sqe_data             (uc_sqe_d),
        .high_prio_pending    (uc_hi_pend),
        .cqe_valid            (uc_cqe_v),
        .cqe_ready            (uc_cqe_r),
        .cqe_data             (uc_cqe_d),
        .hw_cmdq_push_valid   (uc_cmdq_v),
        .hw_cmdq_push_ready   (hw_cmdq_r),
        .hw_cmdq_push_desc    (uc_cmdq_desc),
        .hw_cmdq_busy         (cmdq_busy),
        .hw_cmdq_stage_irq    (cmdq_irq),
        .hw_cmdq_err_flag     (cmdq_err_flag),
        .sched_mmu_ctx_sel    (unused_uc_mmu_ctx),
        .uc_wfi_sleeping      (uc_wfi_sleep),
        .pano_dst_ddr_pa      (pano_dst_ddr_pa),
        .pano_calib_ddr_pa    (pano_calib_ddr_pa),
        .pano_src_h           (pano_src_h),
        .pano_src_w           (pano_src_w),
        .pano_src_pitch       (pano_src_pitch),
        .pano_dst_pitch       (pano_dst_pitch),
        .pano_sphere_dist_q14 (pano_sphere_dist_q14),
        .pano_num_views       (pano_num_views),
        .pano_imu_quat_q14    (pano_imu_quat_q14),
        .pano_last_crc32      (pano_crc32_sig),
        .mbist_en             (mbist_en),
        .mbist_we             (mbist_we),
        .mbist_addr           (mbist_addr[11:0]),
        .mbist_wdata          (mbist_wdata[31:0]),
        .repair_fuse_cfg      (repair_fuse_cfg)
    );

    wire         mux_cmdq_v    = uc_cmdq_v ? 1'b1        : cmdq_push_valid;
    wire [127:0] mux_cmdq_desc = uc_cmdq_v ? uc_cmdq_desc: cmdq_push_desc;
    assign cmdq_push_ready     = hw_cmdq_r && !uc_cmdq_v;

    wire [31:0] unused_cmdq_cnt;
    wire        c0_tq_v, c0_tq_r, c0_dq_v, c0_dq_r;
    wire [31:0] c0_tq_addr;
    wire [15:0] c0_tq_pages, c0_tq_tag;
    wire        c1_tq_v, c1_tq_r, c1_dq_v, c1_dq_r;
    wire [31:0] c1_tq_addr;
    wire [15:0] c1_tq_pages, c1_tq_tag;

    wire        dma_cmd_v, dma_cmd_r, dma_done_v, dma_done_err, dma_done_r, ple_busy;
    wire [7:0]  dma_cmd_op;
    wire [1:0]  dma_cmd_route;
    wire [39:0] dma_cmd_ddr;
    wire [23:0] dma_cmd_onchip;
    wire [31:0] dma_cmd_len;

    opennpu_cmd_queue #(.QUEUE_DEPTH(128)) u_cmd_queue (
        .clk                  (sys_clk),
        .rst_n                (sys_rst_n),
        .dft_scan_en          (dft_scan_en),
        .host_push_valid      (mux_cmdq_v),
        .host_push_ready      (hw_cmdq_r),
        .host_push_desc       (mux_cmdq_desc),
        .cmdq_enable          (cmdq_enable),
        .cmdq_busy            (cmdq_busy),
        .cmdq_irq_done        (cmdq_irq),
        .cmdq_err_status      (cmdq_err_flag),
        .cmdq_completed_cnt   (unused_cmdq_cnt),
        .c0_task_valid        (c0_tq_v),
        .c0_task_ready        (c0_tq_r),
        .c0_task_table_addr   (c0_tq_addr),
        .c0_task_pages        (c0_tq_pages),
        .c0_task_tag          (c0_tq_tag),
        .c0_done_valid        (c0_dq_v),
        .c0_done_ready        (c0_dq_r),
        .c1_task_valid        (c1_tq_v),
        .c1_task_ready        ((NUM_CORES > 1) ? c1_tq_r : 1'b1),
        .c1_task_table_addr   (c1_tq_addr),
        .c1_task_pages        (c1_tq_pages),
        .c1_task_tag          (c1_tq_tag),
        .c1_done_valid        ((NUM_CORES > 1) ? c1_dq_v : 1'b1),
        .c1_done_ready        (c1_dq_r),
        .dma_kick_valid       (dma_cmd_v),
        .dma_kick_ready       (dma_cmd_r),
        .dma_kick_opcode      (dma_cmd_op),
        .dma_kick_route       (dma_cmd_route),
        .dma_kick_ddr_addr    (dma_cmd_ddr),
        .dma_kick_onchip_addr (dma_cmd_onchip),
        .dma_kick_len_or_cfg  (dma_cmd_len),
        .dma_kick_pano_cfg    (dma_pano_cfg),
        .cmdq_pano_ext_valid  (cq_pano_ext_v),
        .cmdq_pano_dst_pa     (cq_pano_dst_pa),
        .cmdq_pano_calib_pa   (cq_pano_calib_pa),
        .cmdq_pano_src_w      (cq_pano_src_w),
        .cmdq_pano_src_h      (cq_pano_src_h),
        .cmdq_pano_views      (cq_pano_views),
        .dma_done_valid       (dma_done_v),
        .dma_done_err         (dma_done_err),
        .dma_done_ready       (dma_done_r),
        .ple_prefetch_busy    (ple_busy),
        .pg_sleep_req         (pg_sleep_req),
        .pg_asleep            (pg_asleep)
    );

    // 4. Central 4 MB Shared L2 + 1-to-2 Multicast Crossbar + Unified AXI4 DMA & 2D GridSample
    wire         xbar_fill_v, xbar_fill_r;
    wire [1:0]   xbar_fill_route;
    wire [19:0]  xbar_fill_addr;
    wire [255:0] xbar_fill_data;

    wire         c0_fill_v, c0_fill_r, c1_fill_v, c1_fill_r;
    wire [19:0]  c0_fill_a, c1_fill_a;
    wire [255:0] c0_fill_d, c1_fill_d;

    wire         c0_l2_v, c0_l2_r, c0_l2_we, c0_l2_tp2, c0_l2_fp32, c0_l2_rsp_v;
    wire [21:0]  c0_l2_a;
    wire [255:0] c0_l2_wd, c0_l2_rd;
    wire [31:0]  c0_l2_ws;

    wire         c1_l2_v, c1_l2_r, c1_l2_we, c1_l2_tp2, c1_l2_fp32, c1_l2_rsp_v;
    wire [21:0]  c1_l2_a;
    wire [255:0] c1_l2_wd, c1_l2_rd;
    wire [31:0]  c1_l2_ws;

    wire         l2_xb_v, l2_xb_r, l2_xb_we, l2_xb_tp2, l2_xb_fp32, l2_xb_rsp_v;
    wire [21:0]  l2_xb_a;
    wire [255:0] l2_xb_wd, l2_xb_rd;
    wire [31:0]  l2_xb_ws;

    wire         l2_dma_v, l2_dma_r, l2_dma_we, l2_dma_rsp_v;
    wire [21:0]  l2_dma_a;
    wire [255:0] l2_dma_wd, l2_dma_rd;

    wire [3:0]   c0_fetch_arv, c0_fetch_arr, c0_fetch_rv, c0_fetch_rr, c0_fetch_rlast;
    wire [127:0] c0_fetch_ara;
    wire [31:0]  c0_fetch_arl;
    wire [511:0] c0_fetch_rd;
    wire [7:0]   c0_fetch_rresp;
    wire         c0_pano_cmd_v, c0_pano_cmd_r, c0_pano_done_v, c0_pano_done_err, c0_pano_done_r;
    wire [447:0] c0_pano_cmd_p;
    wire         c0_pano_wr_v, c0_pano_wr_r;
    wire [23:0]  c0_pano_wr_a;
    wire [255:0] c0_pano_wr_d;

    opennpu_axi4_unified_dma #(
        .AXI_DATA_W (AXI_DATA_W),
        .PA_W       (PA_W)
    ) u_unified_dma_gridsample (
        .clk                    (sys_clk),
        .rst_n                  (sys_rst_n),
        .dft_scan_en            (dft_scan_en),
        .dma_cmd_valid          (dma_cmd_v),
        .dma_cmd_ready          (dma_cmd_r),
        .dma_cmd_opcode         (dma_cmd_op),
        .dma_cmd_xbar_route     (dma_cmd_route),
        .dma_cmd_ddr_addr       (dma_cmd_ddr),
        .dma_cmd_onchip_addr    (dma_cmd_onchip),
        .dma_cmd_byte_len       (dma_cmd_len),
        .dma_cmd_img_h          (16'd48),  // Default RAFT 1/8 scale 384/8 = 48 (programmable via descriptor)
        .dma_cmd_img_w          (16'd64),  // Default RAFT 1/8 scale 512/8 = 64
        .dma_cmd_num_queries    ((dma_cmd_len[15:0] != 16'd0) ? dma_cmd_len[15:0] : dma_cmd_len[31:16]),
        .dma_cmd_row_pitch      (20'd1024),
        .dma_cmd_grid_addr      (dma_cmd_onchip),
        .dma_cmd_clamp_mode     (1'b0),
        .dma_cmd_pano_cfg       (dma_pano_cfg),
        .dma_cmd_pano_views     (cq_pano_ext_v ? cq_pano_views   : pano_num_views),
        .dma_cmd_pano_src_h     (cq_pano_ext_v ? cq_pano_src_h   : pano_src_h),
        .dma_cmd_pano_src_w     (cq_pano_ext_v ? cq_pano_src_w   : pano_src_w),
        .dma_cmd_pano_src_pitch (cq_pano_ext_v ? 20'd0           : pano_src_pitch),
        .dma_cmd_pano_dst_pitch (cq_pano_ext_v ? 20'd0           : pano_dst_pitch),
        .dma_cmd_dst_ddr_pa     (cq_pano_ext_v ? cq_pano_dst_pa  : pano_dst_ddr_pa),
        .dma_cmd_pano_calib_pa  (cq_pano_ext_v ? cq_pano_calib_pa: pano_calib_ddr_pa),
        .dma_cmd_pano_dist_q14  (cq_pano_ext_v ? 16'd8192        : pano_sphere_dist_q14),
        .dma_cmd_imu_quat_q14   (pano_imu_quat_q14),
        .core0_fetch_arvalid    (c0_fetch_arv),
        .core0_fetch_arready    (c0_fetch_arr),
        .core0_fetch_araddr     (c0_fetch_ara),
        .core0_fetch_arlen      (c0_fetch_arl),
        .core0_fetch_rvalid     (c0_fetch_rv),
        .core0_fetch_rready     (c0_fetch_rr),
        .core0_fetch_rdata      (c0_fetch_rd),
        .core0_fetch_rlast      (c0_fetch_rlast),
        .core0_fetch_rresp      (c0_fetch_rresp),
        .core0_pano_cmd_valid   (c0_pano_cmd_v),
        .core0_pano_cmd_ready   (c0_pano_cmd_r),
        .core0_pano_cmd_payload (c0_pano_cmd_p),
        .core0_pano_done_valid  (c0_pano_done_v),
        .core0_pano_done_error  (c0_pano_done_err),
        .core0_pano_done_ready  (c0_pano_done_r),
        .core0_pano_wr_valid    (c0_pano_wr_v),
        .core0_pano_wr_ready    (c0_pano_wr_r),
        .core0_pano_wr_addr     (c0_pano_wr_a),
        .core0_pano_wr_data     (c0_pano_wr_d),
        .dma_done_valid         (dma_done_v),
        .dma_done_ready         (dma_done_r),
        .dma_done_err           (dma_done_err),
        .ple_prefetch_busy      (ple_busy),
        .pano_crc32_sig         (pano_crc32_sig),
        .m_axi_araddr        (m_axi_araddr),
        .m_axi_arlen         (m_axi_arlen),
        .m_axi_arsize        (m_axi_arsize),
        .m_axi_arburst       (m_axi_arburst),
        .m_axi_arid          (m_axi_arid),
        .m_axi_arvalid       (m_axi_arvalid),
        .m_axi_arready       (m_axi_arready),
        .m_axi_rdata         (m_axi_rdata),
        .m_axi_rresp         (m_axi_rresp),
        .m_axi_rlast         (m_axi_rlast),
        .m_axi_rvalid        (m_axi_rvalid),
        .m_axi_rready        (m_axi_rready),
        .m_axi_awaddr        (m_axi_awaddr),
        .m_axi_awlen         (m_axi_awlen),
        .m_axi_awsize        (m_axi_awsize),
        .m_axi_awburst       (m_axi_awburst),
        .m_axi_awid          (m_axi_awid),
        .m_axi_awvalid       (m_axi_awvalid),
        .m_axi_awready       (m_axi_awready),
        .m_axi_wdata         (m_axi_wdata),
        .m_axi_wstrb         (m_axi_wstrb),
        .m_axi_wlast         (m_axi_wlast),
        .m_axi_wvalid        (m_axi_wvalid),
        .m_axi_wready        (m_axi_wready),
        .m_axi_bresp         (m_axi_bresp),
        .m_axi_bvalid        (m_axi_bvalid),
        .m_axi_bready        (m_axi_bready),
        .xbar_fill_valid     (xbar_fill_v),
        .xbar_fill_ready     (xbar_fill_r),
        .xbar_fill_route     (xbar_fill_route),
        .xbar_fill_l1_addr   (xbar_fill_addr),
        .xbar_fill_data      (xbar_fill_data),
        .l2_dma_valid        (l2_dma_v),
        .l2_dma_ready        (l2_dma_r),
        .l2_dma_we           (l2_dma_we),
        .l2_dma_addr         (l2_dma_a),
        .l2_dma_wdata        (l2_dma_wd),
        .l2_dma_rsp_valid    (l2_dma_rsp_v),
        .l2_dma_rsp_rdata    (l2_dma_rd),
        .mbist_en            (mbist_en),
        .mbist_we            (mbist_we),
        .mbist_addr          (mbist_addr[8:0]),
        .mbist_wdata         (mbist_wdata),
        .repair_fuse_cfg     (repair_fuse_cfg)
    );

    opennpu_mcast_xbar #(.DATA_W(256), .ADDR_W(22)) u_mcast_xbar (
        .clk                   (sys_clk),
        .rst_n                 (sys_rst_n),
        .core1_iso_en          (core1_iso_clamp_en),
        .fill_valid            (xbar_fill_v),
        .fill_ready            (xbar_fill_r),
        .fill_route            (xbar_fill_route),
        .fill_l1_addr          (xbar_fill_addr),
        .fill_data             (xbar_fill_data),
        .c0_fill_valid         (c0_fill_v),
        .c0_fill_ready         (c0_fill_r),
        .c0_fill_addr          (c0_fill_a),
        .c0_fill_data          (c0_fill_d),
        .c1_fill_valid         (c1_fill_v),
        .c1_fill_ready         (c1_fill_r),
        .c1_fill_addr          (c1_fill_a),
        .c1_fill_data          (c1_fill_d),
        .c0_l2_valid           (c0_l2_v),
        .c0_l2_ready           (c0_l2_r),
        .c0_l2_we              (c0_l2_we),
        .c0_l2_tp2_add         (c0_l2_tp2),
        .c0_l2_tp2_fp32        (c0_l2_fp32),
        .c0_l2_addr            (c0_l2_a),
        .c0_l2_wdata           (c0_l2_wd),
        .c0_l2_wstrb           (c0_l2_ws),
        .c0_l2_rsp_valid       (c0_l2_rsp_v),
        .c0_l2_rsp_rdata       (c0_l2_rd),
        .c1_l2_valid           (c1_l2_v),
        .c1_l2_ready           (c1_l2_r),
        .c1_l2_we              (c1_l2_we),
        .c1_l2_tp2_add         (c1_l2_tp2),
        .c1_l2_tp2_fp32        (c1_l2_fp32),
        .c1_l2_addr            (c1_l2_a),
        .c1_l2_wdata           (c1_l2_wd),
        .c1_l2_wstrb           (c1_l2_ws),
        .c1_l2_rsp_valid       (c1_l2_rsp_v),
        .c1_l2_rsp_rdata       (c1_l2_rd),
        .l2_req_valid          (l2_xb_v),
        .l2_req_ready          (l2_xb_r),
        .l2_req_we             (l2_xb_we),
        .l2_req_tp2_atomic_add (l2_xb_tp2),
        .l2_req_tp2_is_fp32    (l2_xb_fp32),
        .l2_req_addr           (l2_xb_a),
        .l2_req_wdata          (l2_xb_wd),
        .l2_req_wstrb          (l2_xb_ws),
        .l2_rsp_valid          (l2_xb_rsp_v),
        .l2_rsp_rdata          (l2_xb_rd)
    );

    opennpu_l2_shared #(
        .L2_BYTES  (L2_SHARED_BYTES),
        .NUM_BANKS (16),
        .DATA_W    (256)
    ) u_shared_l2_4mb (
        .clk                     (sys_clk),
        .rst_n                   (sys_rst_n),
        .dft_scan_en             (dft_scan_en),
        .xbar_req_valid          (l2_xb_v),
        .xbar_req_ready          (l2_xb_r),
        .xbar_req_we             (l2_xb_we),
        .xbar_req_tp2_atomic_add (l2_xb_tp2),
        .xbar_req_tp2_is_fp32    (l2_xb_fp32),
        .xbar_req_addr           (l2_xb_a),
        .xbar_req_wdata          (l2_xb_wd),
        .xbar_req_wstrb          (l2_xb_ws),
        .xbar_rsp_valid          (l2_xb_rsp_v),
        .xbar_rsp_rdata          (l2_xb_rd),
        .dma_req_valid           (l2_dma_v),
        .dma_req_ready           (l2_dma_r),
        .dma_req_we              (l2_dma_we),
        .dma_req_addr            (l2_dma_a),
        .dma_req_wdata           (l2_dma_wd),
        .dma_req_wstrb           (32'hFFFF_FFFF),
        .dma_rsp_valid           (l2_dma_rsp_v),
        .dma_rsp_rdata           (l2_dma_rd),
        .l2_slp_en               (1'b0),
        .mbist_en                (mbist_en),
        .mbist_ce                (mbist_en),
        .mbist_we                (mbist_we),
        .mbist_addr              (mbist_addr),
        .mbist_wdata             (mbist_wdata),
        .repair_fuse_cfg         (repair_fuse_cfg)
    );

    // 5. Left Core 0 (Always-On Domain PD_TOP: 1024 MAC + 32-lane VPU + 1 MB L1)
    wire c0_irq, c0_idle;
    opennpu_asic_core_1024 #(
        .CORE_ID           (0),
        .CLUSTERS_PER_CORE (CLUSTERS_PER_CORE),
        .VPU_SLICES        (VPU_SLICES),
        .L1_BYTES          (L1_BYTES_PER_CORE)
    ) u_npu_core0_aon (
        .clk                  (sys_clk),
        .rst_n                (sys_rst_n),
        .dft_scan_en          (dft_scan_en),
        .s_axi_awaddr         (s_axi_awaddr),
        .s_axi_araddr         (s_axi_araddr),
        .s_axi_awprot         (s_axi_awprot),
        .s_axi_arprot         (s_axi_arprot),
        .s_axi_awvalid        (s_axi_awvalid),
        .s_axi_wvalid         (s_axi_wvalid),
        .s_axi_bready         (s_axi_bready),
        .s_axi_arvalid        (s_axi_arvalid),
        .s_axi_rready         (s_axi_rready),
        .s_axi_wdata          (s_axi_wdata),
        .s_axi_wstrb          (s_axi_wstrb),
        .s_axi_awready        (s_axi_awready),
        .s_axi_wready         (s_axi_wready),
        .s_axi_arready        (s_axi_arready),
        .s_axi_bvalid         (s_axi_bvalid),
        .s_axi_rvalid         (s_axi_rvalid),
        .s_axi_bresp          (s_axi_bresp),
        .s_axi_rresp          (s_axi_rresp),
        .s_axi_rdata          (s_axi_rdata),
        .core_irq             (c0_irq),
        .core_idle            (c0_idle),
        .cmdq_task_valid      (c0_tq_v),
        .cmdq_task_ready      (c0_tq_r),
        .cmdq_task_table_addr (c0_tq_addr),
        .cmdq_task_pages      (c0_tq_pages),
        .cmdq_task_tag        (c0_tq_tag),
        .cmdq_done_valid      (c0_dq_v),
        .cmdq_done_ready      (c0_dq_r),
        .xbar_fill_valid      (c0_fill_v),
        .xbar_fill_ready      (c0_fill_r),
        .xbar_fill_addr       (c0_fill_a),
        .xbar_fill_data       (c0_fill_d),
        .l2_req_valid         (c0_l2_v),
        .l2_req_ready         (c0_l2_r),
        .l2_req_we            (c0_l2_we),
        .l2_req_tp2_add       (c0_l2_tp2),
        .l2_req_tp2_fp32      (c0_l2_fp32),
        .l2_req_addr          (c0_l2_a),
        .l2_req_wdata         (c0_l2_wd),
        .l2_req_wstrb         (c0_l2_ws),
        .l2_rsp_valid         (c0_l2_rsp_v),
        .l2_rsp_rdata         (c0_l2_rd),
        .cfg_core_geom_mode    (cfg_core_geom_mode),
        .cfg_prec_mode         (cfg_prec_mode),
        .cfg_cluster_en_mask   ({CLUSTERS_PER_CORE{1'b1}}),
        .core_fetch_arvalid    (c0_fetch_arv),
        .core_fetch_arready    (c0_fetch_arr),
        .core_fetch_araddr     (c0_fetch_ara),
        .core_fetch_arlen      (c0_fetch_arl),
        .core_fetch_rvalid     (c0_fetch_rv),
        .core_fetch_rready     (c0_fetch_rr),
        .core_fetch_rdata      (c0_fetch_rd),
        .core_fetch_rlast      (c0_fetch_rlast),
        .core_fetch_rresp      (c0_fetch_rresp),
        .core_pano_cmd_valid   (c0_pano_cmd_v),
        .core_pano_cmd_ready   (c0_pano_cmd_r),
        .core_pano_cmd_payload (c0_pano_cmd_p),
        .core_pano_done_valid  (c0_pano_done_v),
        .core_pano_done_error  (c0_pano_done_err),
        .core_pano_done_ready  (c0_pano_done_r),
        .core_pano_wr_valid    (c0_pano_wr_v),
        .core_pano_wr_ready    (c0_pano_wr_r),
        .core_pano_wr_addr     (c0_pano_wr_a),
        .core_pano_wr_data     (c0_pano_wr_d),
        .mbist_en              (mbist_en),
        .mbist_wr_en          (mbist_en & mbist_we),
        .mbist_rd_en          (mbist_en & ~mbist_we),
        .mbist_addr           (mbist_addr[14:0]),
        .mbist_wdata          (mbist_wdata)
    );

    // 6. Right Core 1 (Switchable Power-Gated Domain PD_CORE1: 1024 MAC + 32-lane VPU + 1 MB L1)
    wire c1_irq_raw;
    generate
        if (NUM_CORES > 1) begin : g_core1_pg_domain
            wire unused_c1_awr, unused_c1_wr, unused_c1_arr, unused_c1_bv, unused_c1_rv;
            wire [1:0]   unused_c1_br, unused_c1_rr;
            wire [31:0]  unused_c1_rd;
            wire [3:0]   unused_c1_farv, unused_c1_frr;
            wire [127:0] unused_c1_fara;
            wire [31:0]  unused_c1_farl;
            wire         unused_c1_pcv, unused_c1_pdr, unused_c1_pwrr;
            wire [447:0] unused_c1_pcp;

            opennpu_asic_core_1024 #(
                .CORE_ID           (1),
                .CLUSTERS_PER_CORE (CLUSTERS_PER_CORE),
                .VPU_SLICES        (VPU_SLICES),
                .L1_BYTES          (L1_BYTES_PER_CORE)
            ) u_npu_core1_pg (
                .clk                  (core1_gated_clk),
                .rst_n                (sys_rst_n & core1_local_rst_n),
                .dft_scan_en          (dft_scan_en),
                .s_axi_awaddr         (12'd0),
                .s_axi_araddr         (12'd0),
                .s_axi_awprot         (3'd0),
                .s_axi_arprot         (3'd0),
                .s_axi_awvalid        (1'b0),
                .s_axi_wvalid         (1'b0),
                .s_axi_bready         (1'b1),
                .s_axi_arvalid        (1'b0),
                .s_axi_rready         (1'b1),
                .s_axi_wdata          (32'd0),
                .s_axi_wstrb          (4'd0),
                .s_axi_awready        (unused_c1_awr),
                .s_axi_wready         (unused_c1_wr),
                .s_axi_arready        (unused_c1_arr),
                .s_axi_bvalid         (unused_c1_bv),
                .s_axi_rvalid         (unused_c1_rv),
                .s_axi_bresp          (unused_c1_br),
                .s_axi_rresp          (unused_c1_rr),
                .s_axi_rdata          (unused_c1_rd),
                .core_irq             (c1_irq_raw),
                .core_idle            (core1_idle),
                .cmdq_task_valid      (c1_tq_v),
                .cmdq_task_ready      (c1_tq_r),
                .cmdq_task_table_addr (c1_tq_addr),
                .cmdq_task_pages      (c1_tq_pages),
                .cmdq_task_tag        (c1_tq_tag),
                .cmdq_done_valid      (c1_dq_v),
                .cmdq_done_ready      (c1_dq_r),
                .xbar_fill_valid      (c1_fill_v),
                .xbar_fill_ready      (c1_fill_r),
                .xbar_fill_addr       (c1_fill_a),
                .xbar_fill_data       (c1_fill_d),
                .l2_req_valid         (c1_l2_v),
                .l2_req_ready         (c1_l2_r),
                .l2_req_we            (c1_l2_we),
                .l2_req_tp2_add       (c1_l2_tp2),
                .l2_req_tp2_fp32      (c1_l2_fp32),
                .l2_req_addr          (c1_l2_a),
                .l2_req_wdata         (c1_l2_wd),
                .l2_req_wstrb         (c1_l2_ws),
                .l2_rsp_valid         (c1_l2_rsp_v),
                .l2_rsp_rdata         (c1_l2_rd),
                .cfg_core_geom_mode    (cfg_core_geom_mode),
                .cfg_prec_mode         (cfg_prec_mode),
                .cfg_cluster_en_mask   ({CLUSTERS_PER_CORE{~core1_iso_clamp_en}}),
                .core_fetch_arvalid    (unused_c1_farv),
                .core_fetch_arready    (4'b0000),
                .core_fetch_araddr     (unused_c1_fara),
                .core_fetch_arlen      (unused_c1_farl),
                .core_fetch_rvalid     (4'b0000),
                .core_fetch_rready     (unused_c1_frr),
                .core_fetch_rdata      (512'd0),
                .core_fetch_rlast      (4'b0000),
                .core_fetch_rresp      (8'd0),
                .core_pano_cmd_valid   (unused_c1_pcv),
                .core_pano_cmd_ready   (1'b0),
                .core_pano_cmd_payload (unused_c1_pcp),
                .core_pano_done_valid  (1'b0),
                .core_pano_done_error  (1'b0),
                .core_pano_done_ready  (unused_c1_pdr),
                .core_pano_wr_valid    (1'b0),
                .core_pano_wr_ready    (unused_c1_pwrr),
                .core_pano_wr_addr     (24'd0),
                .core_pano_wr_data     (256'd0),
                .mbist_en              (mbist_en & ~core1_iso_clamp_en),
                .mbist_wr_en          (mbist_en & mbist_we),
                .mbist_rd_en          (mbist_en & ~mbist_we),
                .mbist_addr           (mbist_addr[14:0]),
                .mbist_wdata          (mbist_wdata)
            );
        end else begin : g_single_core
            assign c1_irq_raw = 1'b0;
            assign core1_idle = 1'b1;
            assign c1_tq_r    = 1'b1;
            assign c1_dq_v    = 1'b1;
            assign c1_fill_r  = 1'b1;
            assign c1_l2_v    = 1'b0;
            assign c1_l2_we   = 1'b0;
            assign c1_l2_tp2  = 1'b0;
            assign c1_l2_fp32 = 1'b0;
            assign c1_l2_a    = 22'd0;
            assign c1_l2_wd   = 256'd0;
            assign c1_l2_ws   = 32'd0;
        end
    endgenerate

    wire c1_irq_iso = core1_iso_clamp_en ? 1'b0 : c1_irq_raw;
    assign npu_irq  = c0_irq | c1_irq_iso | cmdq_irq | msi_irq_pulse;

endmodule
`endif
