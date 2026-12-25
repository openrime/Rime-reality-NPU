`ifndef OPENNPU_L2_SHARED_SV
`define OPENNPU_L2_SHARED_SV
`timescale 1ns/1ps

// =============================================================================
// Central 4 MB Shared L2 Foundry SRAM Subsystem (Configurable 3 MB / 4 MB / 8 MB)
//   - Physical Organization: 16 Banked 256-bit Foundry Single-Port (1RW) Macros
//     (`opennpu_sram_sp_wrapper`, zero TDP macros, full MBIST & Repair hooks)
//   - Key Perception & Multimodal Accelerations:
//       1. RAFT Tiled 4D Correlation Volume On-Chip Residency (avoids 18 MB DDR thrashing)
//       2. VGGT-Mobile Multi-View Global Attention KV-Cache Residency
//       3. Dual-Core Tensor-Parallel (TP=2) Atomic INT32 / FP32 Partial-Sum Reduction
// =============================================================================
module opennpu_l2_shared #(
    parameter int L2_BYTES   = 4194304, // Default 4 MB (set 3145728 for 3 MB low-cost N12 option)
    parameter int NUM_BANKS  = 16,
    parameter int DATA_W     = 256,     // 32 Bytes / cycle / bank (up to 512 B/cyc aggregate)
    parameter int STRB_W     = DATA_W / 8,
    parameter int BANK_DEPTH = L2_BYTES / (NUM_BANKS * STRB_W),
    parameter int ADDR_W     = $clog2(L2_BYTES)
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              dft_scan_en,
    // Port 0: Crossbar / Dual-Core Compute Request (Supports TP=2 Atomic Add!)
    input  wire              xbar_req_valid,
    output wire              xbar_req_ready,
    input  wire              xbar_req_we,
    input  wire              xbar_req_tp2_atomic_add, // 1 = Read-Modify-Write INT32/FP32 accumulate
    input  wire              xbar_req_tp2_is_fp32,    // 0 = 8x INT32 add, 1 = 8x FP32 add
    input  wire [ADDR_W-1:0] xbar_req_addr,
    input  wire [DATA_W-1:0] xbar_req_wdata,
    input  wire [STRB_W-1:0] xbar_req_wstrb,
    output reg               xbar_rsp_valid,
    output reg  [DATA_W-1:0] xbar_rsp_rdata,
    // Port 1: Unified AXI4 DMA Refill / Spill Port (Lower priority on bank collision)
    input  wire              dma_req_valid,
    output wire              dma_req_ready,
    input  wire              dma_req_we,
    input  wire [ADDR_W-1:0] dma_req_addr,
    input  wire [DATA_W-1:0] dma_req_wdata,
    input  wire [STRB_W-1:0] dma_req_wstrb,
    output reg               dma_rsp_valid,
    output reg  [DATA_W-1:0] dma_rsp_rdata,
    // Low-power & DFT / MBIST interface
    input  wire              l2_slp_en,
    input  wire              mbist_en,
    input  wire              mbist_ce,
    input  wire              mbist_we,
    input  wire [ADDR_W-1:0] mbist_addr,
    input  wire [DATA_W-1:0] mbist_wdata,
    input  wire [7:0]        repair_fuse_cfg
);
    localparam int BANK_SEL_LO = $clog2(STRB_W); // 5 (32B line interleaving)
    localparam int BANK_BITS   = $clog2(NUM_BANKS);
    localparam int ROW_W       = $clog2(BANK_DEPTH);

    wire [BANK_BITS-1:0] xbar_bank = xbar_req_addr[BANK_SEL_LO +: BANK_BITS];
    wire [ROW_W-1:0]     xbar_row  = xbar_req_addr[BANK_SEL_LO + BANK_BITS +: ROW_W];
    wire [BANK_BITS-1:0] dma_bank  = dma_req_addr[BANK_SEL_LO +: BANK_BITS];
    wire [ROW_W-1:0]     dma_row   = dma_req_addr[BANK_SEL_LO + BANK_BITS +: ROW_W];

    // 2-stage Atomic RMW state for TP=2 All-Reduce
    reg                  rmw_busy;
    reg                  rmw_is_fp32;
    reg [BANK_BITS-1:0]  rmw_bank;
    reg [ROW_W-1:0]      rmw_row;
    reg [DATA_W-1:0]     rmw_addend;

    assign xbar_req_ready = !rmw_busy;
    wire same_bank_hazard = xbar_req_valid && dma_req_valid && (xbar_bank == dma_bank);
    assign dma_req_ready  = !rmw_busy && !same_bank_hazard;

    wire [DATA_W-1:0] bank_rdata [0:NUM_BANKS-1];

    // Simple 8-lane INT32 / IEEE-FP32 vector adder for TP=2 All-Reduce writeback
    function automatic [31:0] tp2_fp32_add(input [31:0] a, input [31:0] b);
        reg        sa, sb, sr;
        reg [7:0]  ea, eb, er, diff;
        reg [24:0] ma, mb, mr;
        begin
            sa = a[31]; ea = a[30:23]; ma = (ea == 8'd0) ? 25'd0 : {2'b01, a[22:0]};
            sb = b[31]; eb = b[30:23]; mb = (eb == 8'd0) ? 25'd0 : {2'b01, b[22:0]};
            if (ea == 8'd0)      tp2_fp32_add = b;
            else if (eb == 8'd0) tp2_fp32_add = a;
            else begin
                if (ea >= eb) begin diff = ea - eb; er = ea; mb = (diff > 8'd24) ? 25'd0 : (mb >> diff); end
                else          begin diff = eb - ea; er = eb; ma = (diff > 8'd24) ? 25'd0 : (ma >> diff); end
                if (sa == sb) begin
                    sr = sa; mr = ma + mb;
                    if (mr[24]) begin mr = mr >> 1; er = er + 8'd1; end
                end else if (ma >= mb) begin sr = sa; mr = ma - mb; end
                else                   begin sr = sb; mr = mb - ma; end
                if (mr == 25'd0) tp2_fp32_add = 32'd0;
                else begin
                    while (!mr[23] && er > 8'd1) begin mr = mr << 1; er = er - 8'd1; end
                    tp2_fp32_add = {sr, er, mr[22:0]};
                end
            end
        end
    endfunction

    reg [DATA_W-1:0] rmw_sum_data;
    integer lane_w;
    always @* begin
        for (lane_w = 0; lane_w < (DATA_W / 32); lane_w = lane_w + 1) begin
            if (rmw_is_fp32) begin
                rmw_sum_data[lane_w*32 +: 32] = tp2_fp32_add(
                    bank_rdata[rmw_bank][lane_w*32 +: 32],
                    rmw_addend[lane_w*32 +: 32]
                );
            end else begin
                rmw_sum_data[lane_w*32 +: 32] =
                    bank_rdata[rmw_bank][lane_w*32 +: 32] + rmw_addend[lane_w*32 +: 32];
            end
        end
    end

    genvar bk;
    generate
        for (bk = 0; bk < NUM_BANKS; bk = bk + 1) begin : g_l2_bank
            wire sel_rmw  = rmw_busy && (rmw_bank == bk[BANK_BITS-1:0]);
            wire sel_xbar = !rmw_busy && xbar_req_valid && (xbar_bank == bk[BANK_BITS-1:0]);
            wire sel_dma  = !rmw_busy && !sel_xbar && dma_req_valid && (dma_bank == bk[BANK_BITS-1:0]);

            wire              b_ce    = sel_rmw | sel_xbar | sel_dma;
            // On TP=2 atomic add, cycle 0 performs a read (`we=0`), cycle 1 (`sel_rmw`) writes `rmw_sum_data`!
            wire              b_we    = sel_rmw ? 1'b1 :
                                        sel_xbar ? (xbar_req_we & ~xbar_req_tp2_atomic_add) :
                                        (sel_dma & dma_req_we);
            wire [ROW_W-1:0]  b_addr  = sel_rmw ? rmw_row : (sel_xbar ? xbar_row : dma_row);
            wire [DATA_W-1:0] b_wdata = sel_rmw ? rmw_sum_data : (sel_xbar ? xbar_req_wdata : dma_req_wdata);
            wire [STRB_W-1:0] b_wstrb = sel_rmw ? {STRB_W{1'b1}} : (sel_xbar ? xbar_req_wstrb : dma_req_wstrb);

            opennpu_sram_sp_wrapper #(
                .DEPTH  (BANK_DEPTH),
                .DATA_W (DATA_W)
            ) u_l2_sp_macro (
                .clk             (clk),
                .rst_n           (rst_n),
                .ce              (b_ce),
                .we              (b_we),
                .addr            (b_addr),
                .wdata           (b_wdata),
                .wstrb           (b_wstrb),
                .rdata           (bank_rdata[bk]),
                .slp_en          (l2_slp_en),
                .sd_en           (1'b0),
                .dft_scan_en     (dft_scan_en),
                .mbist_en        (mbist_en),
                .mbist_ce        (mbist_ce),
                .mbist_we        (mbist_we),
                .mbist_addr      (mbist_addr[ROW_W-1:0]),
                .mbist_wdata     (mbist_wdata),
                .mbist_wstrb     ({STRB_W{1'b1}}),
                .repair_fuse_cfg (repair_fuse_cfg)
            );
        end
    endgenerate

    reg                 xbar_rd_q, dma_rd_q;
    reg [BANK_BITS-1:0] xbar_bank_q, dma_bank_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rmw_busy       <= 1'b0;
            rmw_is_fp32    <= 1'b0;
            rmw_bank       <= {BANK_BITS{1'b0}};
            rmw_row        <= {ROW_W{1'b0}};
            rmw_addend     <= {DATA_W{1'b0}};
            xbar_rd_q      <= 1'b0;
            dma_rd_q       <= 1'b0;
            xbar_bank_q    <= {BANK_BITS{1'b0}};
            dma_bank_q     <= {BANK_BITS{1'b0}};
            xbar_rsp_valid <= 1'b0;
            xbar_rsp_rdata <= {DATA_W{1'b0}};
            dma_rsp_valid  <= 1'b0;
            dma_rsp_rdata  <= {DATA_W{1'b0}};
        end else begin
            if (rmw_busy) begin
                rmw_busy <= 1'b0;
            end else if (xbar_req_valid && xbar_req_ready && xbar_req_we && xbar_req_tp2_atomic_add) begin
                rmw_busy    <= 1'b1;
                rmw_is_fp32 <= xbar_req_tp2_is_fp32;
                rmw_bank    <= xbar_bank;
                rmw_row     <= xbar_row;
                rmw_addend  <= xbar_req_wdata;
            end

            xbar_rd_q   <= xbar_req_valid && xbar_req_ready && !xbar_req_we;
            xbar_bank_q <= xbar_bank;
            dma_rd_q    <= dma_req_valid && dma_req_ready && !dma_req_we;
            dma_bank_q  <= dma_bank;

            xbar_rsp_valid <= xbar_rd_q;
            if (xbar_rd_q) xbar_rsp_rdata <= bank_rdata[xbar_bank_q];

            dma_rsp_valid  <= dma_rd_q;
            if (dma_rd_q)  dma_rsp_rdata  <= bank_rdata[dma_bank_q];
        end
    end
endmodule
`endif
