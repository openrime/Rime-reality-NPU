`ifndef OPENNPU_AXI4_UNIFIED_DMA_SV
`define OPENNPU_AXI4_UNIFIED_DMA_SV
`timescale 1ns/1ps

// =============================================================================
// Unified SoC-Standard 128/256-bit AXI4 Master DMA + PLE Async Gather + GridSample
//   - Replaces ZCU102 FPGA 6-port (4xHP + 2xHPC) AXI wiring with a single clean
//     128-bit or 256-bit AXI4 Master (`AXI_DATA_W = 256` default: 25.6 GB/s @ 1.0G,
//     17.92 GB/s/port or dual-channel 35.8 GB/s @ 700 MHz matching >=32 GB/s LPDDR).
//   - Integrates:
//       1. Burst / Strided / 4D-Halo DMA Refill & Spill (LPDDR <-> Shared L2 / L1)
//       2. Hardware 2D GridSample + 3x3 Unfold Engine (`opennpu_gridsample_2d`)
//       3. Panoramic Projection Transformer (`opennpu_pano_proj_2d`, `OP22`):
//          Parametric spherical/fisheye warp + NV12(YUV420)<->RGB + NV12 DDR Display Writeback
//       4. Gemma 4 E2B Async Per-Layer Embedding (PLE) Prefetch Gather Queue
//          (streams ~hundreds of KB/tok directly from DDR into L1 without L2 eviction!)
// =============================================================================
module opennpu_axi4_unified_dma #(
    parameter int AXI_DATA_W = 256,
    parameter int AXI_STRB_W = AXI_DATA_W / 8,
    parameter int PA_W       = 40,
    parameter int AXI_ID_W   = 4
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  dft_scan_en,
    // Descriptor Command Interface (from Command Queue / Core Dispatcher)
    input  wire                  dma_cmd_valid,
    output wire                  dma_cmd_ready,
    input  wire [7:0]            dma_cmd_opcode,     // OP4=Load, OP5=Store, OP17=PLE Gather, OP18=GridSample, OP19=Unfold3x3
    input  wire [1:0]            dma_cmd_xbar_route, // 0=C0 L1, 1=C1 L1, 2=1-to-2 Broadcast, 3=Shared L2
    input  wire [PA_W-1:0]       dma_cmd_ddr_addr,
    input  wire [23:0]           dma_cmd_onchip_addr,
    input  wire [31:0]           dma_cmd_byte_len,
    input  wire [15:0]           dma_cmd_img_h,
    input  wire [15:0]           dma_cmd_img_w,
    input  wire [15:0]           dma_cmd_num_queries,
    input  wire [19:0]           dma_cmd_row_pitch,
    input  wire [23:0]           dma_cmd_grid_addr,
    input  wire                  dma_cmd_clamp_mode,
    input  wire [15:0]           dma_cmd_pano_cfg,
    input  wire [3:0]            dma_cmd_pano_views,
    input  wire [15:0]           dma_cmd_pano_src_h,
    input  wire [15:0]           dma_cmd_pano_src_w,
    input  wire [19:0]           dma_cmd_pano_src_pitch,
    input  wire [19:0]           dma_cmd_pano_dst_pitch,
    input  wire [PA_W-1:0]       dma_cmd_dst_ddr_pa,
    input  wire [PA_W-1:0]       dma_cmd_pano_calib_pa,
    input  wire [15:0]           dma_cmd_pano_dist_q14,
    input  wire [63:0]           dma_cmd_imu_quat_q14,
    // Core 0 Wire-ABI Instruction Fetch & 64-Byte `OP22` Forwarding Interface
    input  wire [3:0]            core0_fetch_arvalid = 4'b0000,
    output wire [3:0]            core0_fetch_arready,
    input  wire [127:0]          core0_fetch_araddr  = 128'd0,
    input  wire [31:0]           core0_fetch_arlen   = 32'd0,
    output wire [3:0]            core0_fetch_rvalid,
    input  wire [3:0]            core0_fetch_rready  = 4'b0000,
    output wire [511:0]          core0_fetch_rdata,
    output wire [3:0]            core0_fetch_rlast,
    output wire [7:0]            core0_fetch_rresp,
    input  wire                  core0_pano_cmd_valid   = 1'b0,
    output wire                  core0_pano_cmd_ready,
    input  wire [447:0]          core0_pano_cmd_payload = 448'd0,
    output wire                  core0_pano_done_valid,
    output wire                  core0_pano_done_error,
    input  wire                  core0_pano_done_ready  = 1'b1,
    output wire                  core0_pano_wr_valid,
    input  wire                  core0_pano_wr_ready    = 1'b1,
    output wire [23:0]           core0_pano_wr_addr,
    output wire [255:0]          core0_pano_wr_data,
    output wire                  dma_done_valid,
    input  wire                  dma_done_ready,
    output wire                  dma_done_err,
    output wire                  ple_prefetch_busy,
    output wire [31:0]           pano_crc32_sig,
    // Unified SoC AXI4 Master Interface (128-bit or 256-bit)
    output reg  [PA_W-1:0]       m_axi_araddr,
    output reg  [7:0]            m_axi_arlen,
    output wire [2:0]            m_axi_arsize,
    output wire [1:0]            m_axi_arburst,
    output wire [AXI_ID_W-1:0]   m_axi_arid,
    output reg                   m_axi_arvalid,
    input  wire                  m_axi_arready,
    input  wire [AXI_DATA_W-1:0] m_axi_rdata,
    input  wire [1:0]            m_axi_rresp,
    input  wire                  m_axi_rlast,
    input  wire                  m_axi_rvalid,
    output wire                  m_axi_rready,
    output reg  [PA_W-1:0]       m_axi_awaddr,
    output reg  [7:0]            m_axi_awlen,
    output wire [2:0]            m_axi_awsize,
    output wire [1:0]            m_axi_awburst,
    output wire [AXI_ID_W-1:0]   m_axi_awid,
    output reg                   m_axi_awvalid,
    input  wire                  m_axi_awready,
    output reg  [AXI_DATA_W-1:0] m_axi_wdata,
    output reg  [AXI_STRB_W-1:0] m_axi_wstrb,
    output reg                   m_axi_wlast,
    output reg                   m_axi_wvalid,
    input  wire                  m_axi_wready,
    input  wire [1:0]            m_axi_bresp,
    input  wire                  m_axi_bvalid,
    output wire                  m_axi_bready,
    // On-Chip Multicast Crossbar Fill Stream & Shared L2 Port
    output reg                   xbar_fill_valid,
    input  wire                  xbar_fill_ready,
    output reg  [1:0]            xbar_fill_route,
    output reg  [19:0]           xbar_fill_l1_addr,
    output reg  [255:0]          xbar_fill_data,
    output reg                   l2_dma_valid,
    input  wire                  l2_dma_ready,
    output reg                   l2_dma_we,
    output reg  [21:0]           l2_dma_addr,
    output reg  [255:0]          l2_dma_wdata,
    input  wire                  l2_dma_rsp_valid,
    input  wire [255:0]          l2_dma_rsp_rdata,
    // MBIST & Repair Hooks for 16 KB Panoramic 2D Tile Cache SRAM
    input  wire                  mbist_en,
    input  wire                  mbist_we,
    input  wire [8:0]            mbist_addr,
    input  wire [255:0]          mbist_wdata,
    input  wire [7:0]            repair_fuse_cfg
);
    localparam [2:0] AXI_SIZE_ENC = (AXI_DATA_W == 256) ? 3'd5 : 3'd4;
    assign m_axi_arsize  = AXI_SIZE_ENC;
    assign m_axi_arburst = 2'b01; // INCR
    assign m_axi_awsize  = AXI_SIZE_ENC;
    assign m_axi_awburst = 2'b01; // INCR
    assign m_axi_awid    = {AXI_ID_W{1'b0}};
    assign m_axi_bready  = 1'b1;

    wire is_gridsample = (dma_cmd_opcode == 8'd18) || (dma_cmd_opcode == 8'd19);
    wire is_pano_proj  = (dma_cmd_opcode == 8'd22);
    wire is_ple_gather = (dma_cmd_opcode == 8'd17);
    wire is_store      = (dma_cmd_opcode == 8'd5);

    // Tag PLE async prefetch on ARID=1 so SoC QoS can schedule PLE reads concurrently
    reg active_is_ple;
    assign m_axi_arid        = active_is_ple ? {{(AXI_ID_W-1){1'b0}}, 1'b1} : {AXI_ID_W{1'b0}};
    assign ple_prefetch_busy = active_is_ple;

    typedef enum logic [3:0] {
        UD_IDLE       = 4'd0,
        UD_RD_ADDR    = 4'd1,
        UD_RD_DATA    = 4'd2,
        UD_WR_ADDR    = 4'd3,
        UD_WR_DATA    = 4'd4,
        UD_GS_RUN     = 4'd5,
        UD_DONE       = 4'd6,
        UD_PANO_RUN   = 4'd7,
        UD_CORE_FETCH = 4'd8
    } ud_state_e;

    ud_state_e state;
    reg [1:0]  cur_route;
    reg [23:0] cur_onchip;
    reg [31:0] beats_rem;
    reg        active_from_core0;
    reg [1:0]  cf_port_q;
    reg [31:0] cf_addr_q;
    reg [7:0]  cf_rem_q;
    reg        cf_rsp_v_q;
    reg [127:0] cf_data128_q;
    reg [1:0]  cf_rresp_q;

    wire [1:0] cf_sel_port = core0_fetch_arvalid[0] ? 2'd0 :
                             core0_fetch_arvalid[1] ? 2'd1 :
                             core0_fetch_arvalid[2] ? 2'd2 : 2'd3;
    wire       cf_can_take = (state == UD_IDLE) && !dma_cmd_valid && !core0_pano_cmd_valid && (|core0_fetch_arvalid);
    assign core0_fetch_arready = cf_can_take ? (4'b0001 << cf_sel_port) : 4'b0000;
    assign core0_fetch_rvalid  = ((state == UD_CORE_FETCH) && cf_rsp_v_q) ? (4'b0001 << cf_port_q) : 4'b0000;
    assign core0_fetch_rlast   = ((state == UD_CORE_FETCH) && cf_rsp_v_q && (cf_rem_q == 8'd0)) ? (4'b0001 << cf_port_q) : 4'b0000;
    assign core0_fetch_rdata   = {4{cf_data128_q}};
    assign core0_fetch_rresp   = {4{cf_rresp_q}};

    // Unpack 64-Byte Wire-ABI `OP22` Payload (`core0_pano_cmd_payload[447:0]`)
    wire        launch_c0_pano = !dma_cmd_valid && core0_pano_cmd_valid;
    wire [31:0] c0_p_flags     = core0_pano_cmd_payload[32*1 +: 32];
    wire [31:0] c0_p_src_base  = core0_pano_cmd_payload[32*2 +: 32];
    wire [31:0] c0_p_dst_sram  = core0_pano_cmd_payload[32*3 +: 32];
    wire [31:0] c0_p_dst_ddr   = core0_pano_cmd_payload[32*4 +: 32];
    wire [31:0] c0_p_src_hw    = core0_pano_cmd_payload[32*5 +: 32];
    wire [31:0] c0_p_dst_hw    = core0_pano_cmd_payload[32*6 +: 32];
    wire [31:0] c0_p_pitch     = core0_pano_cmd_payload[32*7 +: 32];
    wire [31:0] c0_p_calib     = core0_pano_cmd_payload[32*8 +: 32];
    wire [31:0] c0_p_imu_lo    = core0_pano_cmd_payload[32*9 +: 32];
    wire [31:0] c0_p_imu_hi    = core0_pano_cmd_payload[32*10 +: 32];
    wire [31:0] c0_p_dist_w    = core0_pano_cmd_payload[32*11 +: 32];
    wire [15:0] eff_pano_cfg   = launch_c0_pano ? c0_p_flags[17:2] : dma_cmd_pano_cfg;
    wire [15:0] eff_pano_dist  = launch_c0_pano
                               ? (c0_p_dist_w[16] ? c0_p_dist_w[15:0] : 16'd8192)
                               : dma_cmd_pano_dist_q14;
    wire [63:0] eff_pano_quat  = launch_c0_pano ? {c0_p_imu_hi, c0_p_imu_lo} : dma_cmd_imu_quat_q14;
    wire        unused_c0_pano_bits = ^{core0_pano_cmd_payload[31:0], c0_p_flags[31:23], c0_p_flags[1:0],
                                        c0_p_dst_sram[31:24], c0_p_pitch[31:20], c0_p_dist_w[31:17],
                                        core0_pano_cmd_payload[447:384]};

    // Embedded 2D GridSample + 3x3 Unfold Engine (reads feature/grid from L2, writes L1 via XBAR!)
    wire        gs_ready, gs_done;
    wire        gs_grid_rv, gs_feat_rv, gs_out_wv;
    wire [23:0] gs_grid_addr, gs_feat_addr, gs_out_addr;
    wire [127:0] gs_out_data;
    wire [31:0] unused_gs_hits;
    reg         gs_serving_grid;

    opennpu_gridsample_2d u_gridsample_2d (
        .clk                (clk),
        .rst_n              (rst_n),
        .dft_scan_en        (dft_scan_en),
        .cmd_valid          (dma_cmd_valid && is_gridsample && (state == UD_IDLE)),
        .cmd_ready          (gs_ready),
        .cmd_is_unfold3x3   (dma_cmd_opcode == 8'd19),
        .cmd_padding_clamp  (dma_cmd_clamp_mode),
        .cmd_wrap_x         (dma_cmd_pano_cfg[15]),
        .cmd_dtype_int8     (1'b0),
        .cmd_in_h           (dma_cmd_img_h),
        .cmd_in_w           (dma_cmd_img_w),
        .cmd_num_queries    (dma_cmd_num_queries),
        .cmd_feat_base_byte (dma_cmd_ddr_addr[23:0]),
        .cmd_feat_row_pitch (dma_cmd_row_pitch),
        .cmd_grid_base_byte (dma_cmd_grid_addr),
        .cmd_dst_base_byte  (dma_cmd_onchip_addr),
        .done_valid         (gs_done),
        .done_ready         (dma_done_ready),
        .cache_hit_count    (unused_gs_hits),
        .grid_rd_valid      (gs_grid_rv),
        .grid_rd_ready      (l2_dma_ready),
        .grid_rd_addr       (gs_grid_addr),
        .grid_rsp_valid     (l2_dma_rsp_valid && gs_serving_grid),
        .grid_rsp_data      (l2_dma_rsp_rdata[63:0]),
        .feat_rd_valid      (gs_feat_rv),
        .feat_rd_ready      (l2_dma_ready && !gs_grid_rv),
        .feat_rd_addr       (gs_feat_addr),
        .feat_rsp_valid     (l2_dma_rsp_valid && !gs_serving_grid),
        .feat_rsp_data      (l2_dma_rsp_rdata[127:0]),
        .out_wr_valid       (gs_out_wv),
        .out_wr_ready       (xbar_fill_ready),
        .out_wr_addr        (gs_out_addr),
        .out_wr_data        (gs_out_data)
    );

    // Embedded Panoramic Projection Transformer (`OP22`):
    // Streams NV12/RGB8 from 40-bit DDR -> On-Chip L2/L1 Normalized Tensor + NV12 DDR Display/Bring-Up Writeback!
    wire                  pp_ready, pp_done;
    wire                  pp_ddr_rd_v, pp_ddr_wr_v, pp_onchip_wr_v;
    wire [PA_W-1:0]       pp_ddr_rd_addr, pp_ddr_wr_addr;
    wire [AXI_DATA_W-1:0] pp_ddr_wr_data;
    wire [AXI_STRB_W-1:0] pp_ddr_wr_strb;
    wire [23:0]           pp_onchip_wr_addr;
    wire [255:0]          pp_onchip_wr_data;
    wire [31:0]           unused_pp_hits;
    wire                  pp_ext_fault;
    wire signed [15:0]    unused_pp_rx, unused_pp_ry, unused_pp_rz;
    reg                   pano_rd_inflight;
    reg                   pano_aw_done, pano_w_done, pano_b_done, pano_wr_active;
    reg  [7:0]            wr_b_outstanding;
    reg                   dma_err_q;

    wire pp_ddr_rd_ready = (state == UD_PANO_RUN) && !pano_rd_inflight && !m_axi_arvalid;
    wire pp_ddr_wr_ready = (state == UD_PANO_RUN) && pano_aw_done && pano_w_done && pano_b_done;
    wire pp_onchip_ready = active_from_core0
                         ? core0_pano_wr_ready
                         : ((cur_route == 2'd3) ? l2_dma_ready : xbar_fill_ready);

    assign core0_pano_wr_valid = (state == UD_PANO_RUN) && active_from_core0 && pp_onchip_wr_v;
    assign core0_pano_wr_addr  = pp_onchip_wr_addr;
    assign core0_pano_wr_data  = pp_onchip_wr_data;

    opennpu_pano_proj_2d #(
        .PA_W       (PA_W),
        .AXI_DATA_W (AXI_DATA_W)
    ) u_pano_proj_2d (
        .clk                 (clk),
        .rst_n               (rst_n),
        .dft_scan_en         (dft_scan_en),
        .cmd_valid           (((dma_cmd_valid && is_pano_proj) || launch_c0_pano) && (state == UD_IDLE)),
        .cmd_ready           (pp_ready),
        .cmd_target_model    (eff_pano_cfg[2:0]),
        .cmd_lens_model      (eff_pano_cfg[5:3]),
        .cmd_src_fmt         (eff_pano_cfg[8:6]),
        .cmd_dst_fmt         (eff_pano_cfg[11:9]),
        .cmd_dual_eye        (eff_pano_cfg[12]),
        .cmd_write_onchip    (eff_pano_cfg[13]),
        .cmd_write_ddr       (eff_pano_cfg[14]),
        .cmd_wrap_x          (eff_pano_cfg[15]),
        .cmd_num_views       (launch_c0_pano ? c0_p_flags[21:18] : dma_cmd_pano_views),
        .cmd_src_h           (launch_c0_pano ? c0_p_src_hw[31:16] : dma_cmd_pano_src_h),
        .cmd_src_w           (launch_c0_pano ? c0_p_src_hw[15:0]  : dma_cmd_pano_src_w),
        .cmd_src_pitch       (launch_c0_pano ? c0_p_pitch[19:0]
                              : ((dma_cmd_pano_src_pitch != 20'd0)
                                 ? dma_cmd_pano_src_pitch
                                 : ((dma_cmd_pano_src_w != 16'd0) ? {4'd0, dma_cmd_pano_src_w} : dma_cmd_row_pitch))),
        .cmd_dst_h           (launch_c0_pano ? c0_p_dst_hw[31:16]
                              : ((dma_cmd_byte_len[31:16] != 16'd0) ? dma_cmd_byte_len[31:16] : 16'd8)),
        .cmd_dst_w           (launch_c0_pano ? c0_p_dst_hw[15:0]
                              : ((dma_cmd_byte_len[15:0]  != 16'd0) ? dma_cmd_byte_len[15:0]  : 16'd16)),
        .cmd_dst_pitch       (launch_c0_pano ? 20'd0 : dma_cmd_pano_dst_pitch),
        .cmd_src_base_pa     (launch_c0_pano ? {{(PA_W-32){1'b0}}, c0_p_src_base} : dma_cmd_ddr_addr),
        .cmd_dst_ddr_pa      (launch_c0_pano ? {{(PA_W-32){1'b0}}, c0_p_dst_ddr}  : dma_cmd_dst_ddr_pa),
        .cmd_calib_pa        (launch_c0_pano ? {{(PA_W-32){1'b0}}, c0_p_calib}    : dma_cmd_pano_calib_pa),
        .cmd_addr_limit_pa   (launch_c0_pano ? {{(PA_W+1-32){1'b0}}, 32'h8000_0000} : {1'b1, {PA_W{1'b0}}}),
        .cmd_dst_onchip_addr (launch_c0_pano ? c0_p_dst_sram[23:0] : dma_cmd_onchip_addr),
        .cmd_imu_qw_q14      ($signed(eff_pano_quat[15:0])),
        .cmd_imu_qx_q14      ($signed(eff_pano_quat[31:16])),
        .cmd_imu_qy_q14      ($signed(eff_pano_quat[47:32])),
        .cmd_imu_qz_q14      ($signed(eff_pano_quat[63:48])),
        .cmd_sphere_dist_q14 ($signed(eff_pano_dist)),
        .ext_lens_en         (1'b0),
        .ext_ray_x_q14       (unused_pp_rx),
        .ext_ray_y_q14       (unused_pp_ry),
        .ext_ray_z_q14       (unused_pp_rz),
        .ext_u_q16_8         (24'sd0),
        .ext_v_q16_8         (24'sd0),
        .ext_uv_valid        (1'b0),
        .done_valid          (pp_done),
        .done_ready          ((active_from_core0 ? core0_pano_done_ready : dma_done_ready) && (wr_b_outstanding == 8'd0)),
        .out_crc32_sig       (pano_crc32_sig),
        .tile_cache_hits     (unused_pp_hits),
        .ext_model_fault     (pp_ext_fault),
        .ddr_rd_req_valid    (pp_ddr_rd_v),
        .ddr_rd_req_ready    (pp_ddr_rd_ready),
        .ddr_rd_req_addr     (pp_ddr_rd_addr),
        .ddr_rd_rsp_valid    ((state == UD_PANO_RUN) && m_axi_rvalid),
        .ddr_rd_rsp_data     (m_axi_rdata),
        .ddr_wr_req_valid    (pp_ddr_wr_v),
        .ddr_wr_req_ready    (pp_ddr_wr_ready),
        .ddr_wr_req_addr     (pp_ddr_wr_addr),
        .ddr_wr_req_data     (pp_ddr_wr_data),
        .ddr_wr_req_strb     (pp_ddr_wr_strb),
        .onchip_wr_valid     (pp_onchip_wr_v),
        .onchip_wr_ready     (pp_onchip_ready),
        .onchip_wr_addr      (pp_onchip_wr_addr),
        .onchip_wr_data      (pp_onchip_wr_data),
        .mbist_en            (mbist_en),
        .mbist_we            (mbist_we),
        .mbist_addr          (mbist_addr),
        .mbist_wdata         (mbist_wdata),
        .repair_fuse_cfg     (repair_fuse_cfg)
    );

    wire unused_dma_sub_ready = &{1'b0, gs_ready, pp_ready, unused_c0_pano_bits};

    assign dma_cmd_ready         = (state == UD_IDLE);
    assign core0_pano_cmd_ready  = (state == UD_IDLE) && !dma_cmd_valid;
    assign m_axi_rready          = (state == UD_PANO_RUN)
                                 || ((state == UD_CORE_FETCH) && !cf_rsp_v_q)
                                 || ((state == UD_RD_DATA) && ((cur_route == 2'd3) ? l2_dma_ready : xbar_fill_ready));
    assign dma_done_valid        = ((state == UD_DONE) && (wr_b_outstanding == 8'd0))
                                 || ((state == UD_GS_RUN) && gs_done)
                                 || ((state == UD_PANO_RUN) && !active_from_core0 && pp_done && (wr_b_outstanding == 8'd0));
    assign dma_done_err          = dma_err_q || ((state == UD_PANO_RUN) && !active_from_core0 && pp_ext_fault);
    assign core0_pano_done_valid = (state == UD_PANO_RUN) && active_from_core0 && pp_done && (wr_b_outstanding == 8'd0);
    assign core0_pano_done_error = dma_err_q || pp_ext_fault;

    wire [31:0] total_beats = (dma_cmd_byte_len + AXI_STRB_W - 1) / AXI_STRB_W;
    wire [7:0]  cur_burst_len = (beats_rem > 32'd64) ? 8'd63 : 8'(beats_rem - 32'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= UD_IDLE;
            active_is_ple     <= 1'b0;
            cur_route         <= 2'd0;
            cur_onchip        <= 24'd0;
            beats_rem         <= 32'd0;
            m_axi_araddr      <= {PA_W{1'b0}};
            m_axi_arlen       <= 8'd0;
            m_axi_arvalid     <= 1'b0;
            m_axi_awaddr      <= {PA_W{1'b0}};
            m_axi_awlen       <= 8'd0;
            m_axi_awvalid     <= 1'b0;
            m_axi_wdata       <= {AXI_DATA_W{1'b0}};
            m_axi_wstrb       <= {AXI_STRB_W{1'b1}};
            m_axi_wlast       <= 1'b0;
            m_axi_wvalid      <= 1'b0;
            xbar_fill_valid   <= 1'b0;
            xbar_fill_route   <= 2'd0;
            xbar_fill_l1_addr <= 20'd0;
            xbar_fill_data    <= 256'd0;
            l2_dma_valid      <= 1'b0;
            l2_dma_we         <= 1'b0;
            l2_dma_addr       <= 22'd0;
            l2_dma_wdata      <= 256'd0;
            gs_serving_grid   <= 1'b0;
            pano_rd_inflight  <= 1'b0;
            pano_aw_done      <= 1'b0;
            pano_w_done       <= 1'b0;
            pano_b_done       <= 1'b0;
            pano_wr_active    <= 1'b0;
            wr_b_outstanding  <= 8'd0;
            dma_err_q         <= 1'b0;
            active_from_core0 <= 1'b0;
            cf_port_q         <= 2'd0;
            cf_addr_q         <= 32'd0;
            cf_rem_q          <= 8'd0;
            cf_rsp_v_q        <= 1'b0;
            cf_data128_q      <= 128'd0;
            cf_rresp_q        <= 2'b00;
        end else begin
            // Default single-cycle pulse deassertions on handshake
            if (xbar_fill_valid && xbar_fill_ready) xbar_fill_valid <= 1'b0;
            if (l2_dma_valid && l2_dma_ready)       l2_dma_valid    <= 1'b0;

            // Track AXI4 write response channel (`B`) completion & `RRESP`/`BRESP` errors
            case ({(m_axi_awvalid && m_axi_awready), (m_axi_bvalid && m_axi_bready && (wr_b_outstanding != 8'd0))})
                2'b10: wr_b_outstanding <= wr_b_outstanding + 8'd1;
                2'b01: wr_b_outstanding <= wr_b_outstanding - 8'd1;
                default: ;
            endcase
            if (m_axi_rvalid && m_axi_rready && (m_axi_rresp != 2'b00)) begin
                dma_err_q <= 1'b1;
            end
            if (m_axi_bvalid && m_axi_bready && (wr_b_outstanding != 8'd0) && (m_axi_bresp != 2'b00)) begin
                dma_err_q <= 1'b1;
            end

            case (state)
                UD_IDLE: begin
                    active_is_ple <= 1'b0;
                    if (dma_cmd_valid) begin
                        active_from_core0 <= 1'b0;
                        cur_route         <= dma_cmd_xbar_route;
                        cur_onchip        <= dma_cmd_onchip_addr;
                        dma_err_q         <= 1'b0;
                        if (is_gridsample) begin
                            state <= UD_GS_RUN;
                        end else if (is_pano_proj) begin
                            pano_rd_inflight <= 1'b0;
                            pano_aw_done     <= 1'b0;
                            pano_w_done      <= 1'b0;
                            pano_b_done      <= 1'b0;
                            pano_wr_active   <= 1'b0;
                            state            <= UD_PANO_RUN;
                        end else if (dma_cmd_byte_len == 32'd0) begin
                            state <= UD_DONE;
                        end else if (is_store) begin
                            beats_rem    <= total_beats;
                            m_axi_awaddr <= dma_cmd_ddr_addr;
                            m_axi_wstrb  <= {AXI_STRB_W{1'b1}};
                            state        <= UD_WR_ADDR;
                        end else begin
                            active_is_ple <= is_ple_gather;
                            beats_rem     <= total_beats;
                            m_axi_araddr  <= dma_cmd_ddr_addr;
                            state         <= UD_RD_ADDR;
                        end
                    end else if (core0_pano_cmd_valid) begin
                        active_from_core0 <= 1'b1;
                        cur_route         <= c0_p_flags[22] ? 2'd2 : 2'd0;
                        cur_onchip        <= c0_p_dst_sram[23:0];
                        dma_err_q         <= 1'b0;
                        pano_rd_inflight  <= 1'b0;
                        pano_aw_done      <= 1'b0;
                        pano_w_done       <= 1'b0;
                        pano_b_done       <= 1'b0;
                        pano_wr_active    <= 1'b0;
                        state             <= UD_PANO_RUN;
                    end else if (|core0_fetch_arvalid) begin : latch_c0_fetch
                        reg [31:0] sel_a;
                        sel_a         = core0_fetch_araddr[{3'd0, cf_sel_port} * 32 +: 32];
                        cf_port_q     <= cf_sel_port;
                        cf_addr_q     <= sel_a;
                        cf_rem_q      <= core0_fetch_arlen[{3'd0, cf_sel_port} * 8 +: 8];
                        cf_rsp_v_q    <= 1'b0;
                        m_axi_arvalid <= 1'b1;
                        m_axi_araddr  <= (AXI_DATA_W >= 256)
                                       ? {{(PA_W-32){1'b0}}, sel_a[31:5], 5'd0}
                                       : {{(PA_W-32){1'b0}}, sel_a[31:4], 4'd0};
                        m_axi_arlen   <= 8'd0;
                        state         <= UD_CORE_FETCH;
                    end
                end

                UD_CORE_FETCH: begin
                    if (m_axi_arvalid && m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                    end
                    if (!cf_rsp_v_q && m_axi_rvalid && m_axi_rready) begin
                        cf_data128_q <= ((AXI_DATA_W >= 256) && cf_addr_q[4])
                                      ? m_axi_rdata[AXI_DATA_W-1 -: 128]
                                      : m_axi_rdata[127:0];
                        cf_rresp_q   <= m_axi_rresp;
                        cf_rsp_v_q   <= 1'b1;
                    end else if (cf_rsp_v_q && core0_fetch_rready[cf_port_q]) begin : next_c0_fetch
                        reg [31:0] nxt_a;
                        nxt_a      = cf_addr_q + 32'd16;
                        cf_rsp_v_q <= 1'b0;
                        if (cf_rem_q == 8'd0) begin
                            state <= UD_IDLE;
                        end else begin
                            cf_rem_q      <= cf_rem_q - 8'd1;
                            cf_addr_q     <= nxt_a;
                            m_axi_arvalid <= 1'b1;
                            m_axi_araddr  <= (AXI_DATA_W >= 256)
                                           ? {{(PA_W-32){1'b0}}, nxt_a[31:5], 5'd0}
                                           : {{(PA_W-32){1'b0}}, nxt_a[31:4], 4'd0};
                            m_axi_arlen   <= 8'd0;
                        end
                    end
                end

                UD_RD_ADDR: begin
                    m_axi_arvalid <= 1'b1;
                    m_axi_arlen   <= cur_burst_len;
                    if (m_axi_arvalid && m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                        state         <= UD_RD_DATA;
                    end
                end

                UD_RD_DATA: begin
                    if (m_axi_rvalid && m_axi_rready) begin
                        if (cur_route == 2'd3) begin
                            l2_dma_valid <= 1'b1;
                            l2_dma_we    <= 1'b1;
                            l2_dma_addr  <= cur_onchip[21:0];
                            l2_dma_wdata <= 256'(m_axi_rdata);
                        end else begin
                            xbar_fill_valid   <= 1'b1;
                            xbar_fill_route   <= cur_route;
                            xbar_fill_l1_addr <= cur_onchip[19:0];
                            xbar_fill_data    <= 256'(m_axi_rdata);
                        end
                        cur_onchip   <= cur_onchip + 24'(AXI_STRB_W);
                        m_axi_araddr <= m_axi_araddr + PA_W'(AXI_STRB_W);
                        beats_rem    <= beats_rem - 32'd1;
                        if (m_axi_rlast) begin
                            if (beats_rem == 32'd1) state <= UD_DONE;
                            else                    state <= UD_RD_ADDR;
                        end
                    end
                end

                UD_WR_ADDR: begin
                    m_axi_awvalid <= 1'b1;
                    m_axi_awlen   <= cur_burst_len;
                    if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        l2_dma_valid  <= 1'b1;
                        l2_dma_we     <= 1'b0;
                        l2_dma_addr   <= cur_onchip[21:0];
                        state         <= UD_WR_DATA;
                    end
                end

                UD_WR_DATA: begin
                    if (l2_dma_rsp_valid) begin
                        m_axi_wvalid <= 1'b1;
                        m_axi_wdata  <= l2_dma_rsp_rdata[AXI_DATA_W-1:0];
                        m_axi_wlast  <= (beats_rem == 32'd1) || ((beats_rem[5:0]) == 6'd1);
                    end
                    if (m_axi_wvalid && m_axi_wready) begin
                        m_axi_wvalid <= 1'b0;
                        cur_onchip   <= cur_onchip + 24'(AXI_STRB_W);
                        m_axi_awaddr <= m_axi_awaddr + PA_W'(AXI_STRB_W);
                        beats_rem    <= beats_rem - 32'd1;
                        if (m_axi_wlast) begin
                            m_axi_wlast <= 1'b0;
                            if (beats_rem == 32'd1) state <= UD_DONE;
                            else                    state <= UD_WR_ADDR;
                        end else begin
                            l2_dma_valid <= 1'b1;
                            l2_dma_we    <= 1'b0;
                            l2_dma_addr  <= cur_onchip[21:0] + 22'(AXI_STRB_W);
                        end
                    end
                end

                UD_GS_RUN: begin
                    // Route GridSample L2 reads & XBAR L1 writes autonomously
                    if (gs_grid_rv) begin
                        l2_dma_valid    <= 1'b1;
                        l2_dma_we       <= 1'b0;
                        l2_dma_addr     <= gs_grid_addr[21:0];
                        gs_serving_grid <= 1'b1;
                    end else if (gs_feat_rv) begin
                        l2_dma_valid    <= 1'b1;
                        l2_dma_we       <= 1'b0;
                        l2_dma_addr     <= gs_feat_addr[21:0];
                        gs_serving_grid <= 1'b0;
                    end
                    if (gs_out_wv) begin
                        xbar_fill_valid   <= 1'b1;
                        xbar_fill_route   <= cur_route;
                        xbar_fill_l1_addr <= gs_out_addr[19:0];
                        xbar_fill_data    <= {128'd0, gs_out_data};
                    end
                    if (gs_done && dma_done_ready) begin
                        state <= UD_IDLE;
                    end
                end

                UD_PANO_RUN: begin
                    // 1) Single-beat 32B AXI4 Read Refills for Panoramic 2D Tile Cache
                    if (pp_ddr_rd_v && !pano_rd_inflight && !m_axi_arvalid) begin
                        m_axi_arvalid    <= 1'b1;
                        m_axi_araddr     <= pp_ddr_rd_addr;
                        m_axi_arlen      <= 8'd0;
                        pano_rd_inflight <= 1'b1;
                    end
                    if (m_axi_arvalid && m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                    end
                    if (m_axi_rvalid && m_axi_rready) begin
                        pano_rd_inflight <= 1'b0;
                    end

                    // 2) Single-beat AXI4 Writeback for Dual-Plane NV12 Display/Bring-Up (waits for AW + W + B!)
                    if (pp_ddr_wr_v && !pano_wr_active) begin
                        m_axi_awvalid  <= 1'b1;
                        m_axi_awaddr   <= pp_ddr_wr_addr;
                        m_axi_awlen    <= 8'd0;
                        m_axi_wvalid   <= 1'b1;
                        m_axi_wdata    <= pp_ddr_wr_data;
                        m_axi_wstrb    <= pp_ddr_wr_strb;
                        m_axi_wlast    <= 1'b1;
                        pano_wr_active <= 1'b1;
                        pano_aw_done   <= 1'b0;
                        pano_w_done    <= 1'b0;
                        pano_b_done    <= 1'b0;
                    end
                    if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        pano_aw_done  <= 1'b1;
                    end
                    if (m_axi_wvalid && m_axi_wready) begin
                        m_axi_wvalid <= 1'b0;
                        m_axi_wlast  <= 1'b0;
                        pano_w_done  <= 1'b1;
                    end
                    if (pano_wr_active && !pano_b_done && m_axi_bvalid && m_axi_bready &&
                        ((wr_b_outstanding != 8'd0) || (m_axi_awvalid && m_axi_awready))) begin
                        pano_b_done <= 1'b1;
                    end
                    if (pano_aw_done && pano_w_done && pano_b_done) begin
                        pano_aw_done   <= 1'b0;
                        pano_w_done    <= 1'b0;
                        pano_b_done    <= 1'b0;
                        pano_wr_active <= 1'b0;
                    end

                    // 3) On-Chip Shared L2 or Multicast XBAR L1 Tensor Fill (Wire-ABI Core 0 streams via `core0_pano_wr_*`!)
                    if (!active_from_core0 && pp_onchip_wr_v && pp_onchip_ready) begin
                        if (cur_route == 2'd3) begin
                            l2_dma_valid <= 1'b1;
                            l2_dma_we    <= 1'b1;
                            l2_dma_addr  <= pp_onchip_wr_addr[21:0];
                            l2_dma_wdata <= pp_onchip_wr_data;
                        end else begin
                            xbar_fill_valid   <= 1'b1;
                            xbar_fill_route   <= cur_route;
                            xbar_fill_l1_addr <= pp_onchip_wr_addr[19:0];
                            xbar_fill_data    <= pp_onchip_wr_data;
                        end
                    end

                    if (pp_done && (active_from_core0 ? core0_pano_done_ready : dma_done_ready) && (wr_b_outstanding == 8'd0)) begin
                        m_axi_wstrb       <= {AXI_STRB_W{1'b1}};
                        active_from_core0 <= 1'b0;
                        state             <= UD_IDLE;
                    end
                end

                UD_DONE: begin
                    active_is_ple <= 1'b0;
                    if (dma_done_ready && (wr_b_outstanding == 8'd0)) begin
                        state <= UD_IDLE;
                    end
                end

                default: state <= UD_IDLE;
            endcase
        end
    end
endmodule
`endif
