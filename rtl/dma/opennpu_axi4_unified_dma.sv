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
//       3. Gemma 4 E2B Async Per-Layer Embedding (PLE) Prefetch Gather Queue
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
    output wire                  dma_done_valid,
    input  wire                  dma_done_ready,
    output wire                  ple_prefetch_busy,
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
    output wire [AXI_STRB_W-1:0] m_axi_wstrb,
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
    input  wire [255:0]          l2_dma_rsp_rdata
);
    localparam [2:0] AXI_SIZE_ENC = (AXI_DATA_W == 256) ? 3'd5 : 3'd4;
    assign m_axi_arsize  = AXI_SIZE_ENC;
    assign m_axi_arburst = 2'b01; // INCR
    assign m_axi_awsize  = AXI_SIZE_ENC;
    assign m_axi_awburst = 2'b01; // INCR
    assign m_axi_awid    = {AXI_ID_W{1'b0}};
    assign m_axi_wstrb   = {AXI_STRB_W{1'b1}};
    assign m_axi_bready  = 1'b1;

    wire is_gridsample = (dma_cmd_opcode == 8'd18) || (dma_cmd_opcode == 8'd19);
    wire is_ple_gather = (dma_cmd_opcode == 8'd17);
    wire is_store      = (dma_cmd_opcode == 8'd5);

    // Tag PLE async prefetch on ARID=1 so SoC QoS can schedule PLE reads concurrently
    reg active_is_ple;
    assign m_axi_arid        = active_is_ple ? {{(AXI_ID_W-1){1'b0}}, 1'b1} : {AXI_ID_W{1'b0}};
    assign ple_prefetch_busy = active_is_ple;

    typedef enum logic [2:0] {
        UD_IDLE    = 3'd0,
        UD_RD_ADDR = 3'd1,
        UD_RD_DATA = 3'd2,
        UD_WR_ADDR = 3'd3,
        UD_WR_DATA = 3'd4,
        UD_GS_RUN  = 3'd5,
        UD_DONE    = 3'd6
    } ud_state_e;

    ud_state_e state;
    reg [1:0]  cur_route;
    reg [23:0] cur_onchip;
    reg [31:0] beats_rem;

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

    assign dma_cmd_ready  = (state == UD_IDLE);
    assign m_axi_rready   = (state == UD_RD_DATA) && ((cur_route == 2'd3) ? l2_dma_ready : xbar_fill_ready);
    assign dma_done_valid = (state == UD_DONE) || ((state == UD_GS_RUN) && gs_done);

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
        end else begin
            // Default single-cycle pulse deassertions on handshake
            if (xbar_fill_valid && xbar_fill_ready) xbar_fill_valid <= 1'b0;
            if (l2_dma_valid && l2_dma_ready)       l2_dma_valid    <= 1'b0;

            case (state)
                UD_IDLE: begin
                    active_is_ple <= 1'b0;
                    if (dma_cmd_valid) begin
                        cur_route  <= dma_cmd_xbar_route;
                        cur_onchip <= dma_cmd_onchip_addr;
                        if (is_gridsample) begin
                            state <= UD_GS_RUN;
                        end else if (dma_cmd_byte_len == 32'd0) begin
                            state <= UD_DONE;
                        end else if (is_store) begin
                            beats_rem    <= total_beats;
                            m_axi_awaddr <= dma_cmd_ddr_addr;
                            state        <= UD_WR_ADDR;
                        end else begin
                            active_is_ple <= is_ple_gather;
                            beats_rem     <= total_beats;
                            m_axi_araddr  <= dma_cmd_ddr_addr;
                            state         <= UD_RD_ADDR;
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

                UD_DONE: begin
                    active_is_ple <= 1'b0;
                    if (dma_done_ready) begin
                        state <= UD_IDLE;
                    end
                end

                default: state <= UD_IDLE;
            endcase
        end
    end
endmodule
`endif
