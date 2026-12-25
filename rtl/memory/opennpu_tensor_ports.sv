`timescale 1ns/1ps
module opennpu_tensor_ports #(
    parameter integer ROW_W          = 14,
    parameter integer WRITE_DEPTH    = 1 << ROW_W,
    parameter integer READ_DEPTH     = WRITE_DEPTH,
    parameter integer ENABLE_M1_FOLD = 1,
    localparam integer SROW_W        = ROW_W - 1
) (
    input  wire                  clk, rst_n,
    input  wire                  task_start = 1'b0,
    input  wire                  read_lease_valid,
    input  wire [1:0]            read_lease_engine,
    output wire                  read_lease_ready,
    output wire [1:0]            read_owner,
    input  wire [3:0]            pe_rd_valid, comp_rd_valid, dma_rd_valid,
    input  wire [3:0]            pe_rd_pair = 4'd0,
    output wire [3:0]            pe_rd_ready, comp_rd_ready, dma_rd_ready,
    input  wire [4*ROW_W-1:0]    pe_rd_row, comp_rd_row, dma_rd_row,
    output wire [3:0]            pe_rsp_valid, comp_rsp_valid, dma_rsp_valid,
    input  wire [3:0]            pe_rsp_ready, comp_rsp_ready, dma_rsp_ready,
    output wire [511:0]          pe_rsp_data, comp_rsp_data, dma_rsp_data,
    input  wire                  comp_pair_lock,
    input  wire [3:0]            comp_b_rd_valid, comp_b_rsp_ready,
    input  wire [4*ROW_W-1:0]    comp_b_rd_row,
    output wire [3:0]            comp_b_rd_ready, comp_b_rsp_valid,
    output wire [511:0]          comp_b_rsp_data,

    input  wire                  write_lease_valid,
    input  wire [1:0]            write_lease_engine,
    output wire                  write_lease_ready,
    output reg  [1:0]            write_owner,
    // PE & COMP write interfaces (unchanged 4-bank 512b)
    input  wire [3:0]            pe_wr_valid, comp_wr_valid,
    output wire [3:0]            pe_wr_ready, comp_wr_ready,
    input  wire [4*ROW_W-1:0]    pe_wr_row, comp_wr_row,
    input  wire [511:0]          pe_wr_data, comp_wr_data,
    input  wire [63:0]           pe_wr_strb, comp_wr_strb,
    // DMA write interface (widened to 8 sub-banks = 1024b = 128 B/cyc!)
    input  wire [7:0]            dma_wr_valid,
    output wire [7:0]            dma_wr_ready,
    input  wire [8*SROW_W-1:0]   dma_wr_srow,
    input  wire [1023:0]         dma_wr_data,
    input  wire [127:0]          dma_wr_strb,

    // Scratchpad read ports (unchanged 4-bank 512b + 4-bit PE-only bank_rd_pair)
    output wire [3:0]            bank_rd_valid,
    output wire [3:0]            bank_rd_pair,
    input  wire [3:0]            bank_rd_ready,
    input  wire [3:0]            bank_rd_ready_np,
    output wire [4*ROW_W-1:0]    bank_rd_row,
    input  wire [3:0]            bank_rsp_valid,
    output wire [3:0]            bank_rsp_ready,
    input  wire [511:0]          bank_rsp_data,
    // Scratchpad write ports (8 physical sub-banks = 1024b)
    output wire [7:0]            bank_wr_valid,
    input  wire [7:0]            bank_wr_ready,
    output reg  [8*SROW_W-1:0]   bank_wr_srow,
    output reg  [1023:0]         bank_wr_data,
    output reg  [127:0]          bank_wr_strb
);
    localparam [1:0] PE = 2'd0, COMP = 2'd1, DMA = 2'd2;
    localparam integer SUB_WRITE_DEPTH = WRITE_DEPTH >> 1;

    reg  [7:0] write_valid;
    wire       read_non_pe, lease_ready, take_read_lease;
    reg        read_dma;
    wire [3:0] non_pe_rd_ready, non_pe_rsp_valid, comp_merged_valid, comp_merged_rsp_ready;
    wire [4*ROW_W-1:0] comp_merged_row;
    wire       comp_request_pending;
    wire [511:0] non_pe_rsp_data;

    function automatic [3:0] read_allowed(input [4*ROW_W-1:0] row, input [3:0] pair_req);
        for (integer bank=0; bank<4; bank++)
            read_allowed[bank] = ((READ_DEPTH == (1 << ROW_W)) ||
                (row[bank*ROW_W+:ROW_W] < ROW_W'(READ_DEPTH))) &&
                !((ENABLE_M1_FOLD != 0) && pair_req[bank] && row[bank*ROW_W]);
    endfunction
    wire [3:0] pe_port_credit;
    wire [3:0] pe_ok   = read_allowed(pe_rd_row, (ENABLE_M1_FOLD != 0) ? pe_rd_pair : 4'd0);
    wire [3:0] dma_ok  = read_allowed(dma_rd_row, 4'd0);
    wire [3:0] comp_ok = read_allowed(comp_merged_row, 4'd0);
    assign pe_rd_ready = pe_port_credit & pe_ok;
    assign bank_rd_pair = ((ENABLE_M1_FOLD != 0) && rst_n && !read_non_pe) ? (pe_rd_pair & pe_ok) : 4'd0;
    assign read_lease_ready = lease_ready && read_lease_engine != 2'd3 &&
                              (read_owner != PE || !(|pe_rd_valid)) &&
                              (read_owner != DMA || !(|dma_rd_valid)) &&
                              (read_owner != COMP || !comp_request_pending);
    assign take_read_lease = read_lease_valid && read_lease_ready;
    assign read_owner = !read_non_pe ? PE : read_dma ? DMA : COMP;
    assign dma_rd_ready = read_dma ? (non_pe_rd_ready & dma_ok) : 4'b0;
    assign dma_rsp_valid = read_dma ? non_pe_rsp_valid : 4'b0;
    assign dma_rsp_data = non_pe_rsp_data;

    opennpu_compute_read #(.ROW_W(ROW_W)) comp_reads (
        .clk, .rst_n, .enable(read_owner == COMP), .pair_lock(comp_pair_lock),
        .request_pending(comp_request_pending),
        .a_valid(comp_rd_valid), .a_ready(comp_rd_ready), .a_row(comp_rd_row),
        .a_rsp_valid(comp_rsp_valid), .a_rsp_ready(comp_rsp_ready), .a_rsp_data(comp_rsp_data),
        .b_valid(comp_b_rd_valid), .b_ready(comp_b_rd_ready), .b_row(comp_b_rd_row),
        .b_rsp_valid(comp_b_rsp_valid), .b_rsp_ready(comp_b_rsp_ready), .b_rsp_data(comp_b_rsp_data),
        .bank_valid(comp_merged_valid), .bank_ready(read_dma ? 4'b0 : (non_pe_rd_ready & comp_ok)),
        .bank_row(comp_merged_row), .bank_rsp_valid(read_dma ? 4'b0 : non_pe_rsp_valid),
        .bank_rsp_ready(comp_merged_rsp_ready), .bank_rsp_data(non_pe_rsp_data)
    );

    opennpu_read_lease #(.ROW_W(ROW_W)) reads (
        .clk, .rst_n, .task_start, .lease_valid(take_read_lease), .lease_ep(read_lease_engine != PE),
        .lease_ready(lease_ready), .owner_ep(read_non_pe),
        .pe_rd_valid(pe_rd_valid & pe_ok),
        .ep_rd_valid(read_dma ? (dma_rd_valid & dma_ok) : (comp_merged_valid & comp_ok)),
        .pe_rd_ready(pe_port_credit), .ep_rd_ready(non_pe_rd_ready),
        .pe_rd_addr(pe_rd_row), .ep_rd_addr(read_dma ? dma_rd_row : comp_merged_row),
        .pe_rsp_valid, .ep_rsp_valid(non_pe_rsp_valid), .pe_rsp_ready,
        .ep_rsp_ready(read_dma ? dma_rsp_ready : comp_merged_rsp_ready),
        .pe_rsp_data, .ep_rsp_data(non_pe_rsp_data),
        .bank_rd_valid, .bank_rd_ready, .bank_rd_ready_np, .bank_rd_addr(bank_rd_row),
        .bank_rsp_valid, .bank_rsp_ready, .bank_rsp_data
    );

    // 8-sub-bank write routing: PE/COMP decode row[0] -> even(b) or odd(b+4); DMA drives all 8 directly!
    always @* begin
        write_valid  = 8'b0;
        bank_wr_srow = {(8*SROW_W){1'b0}};
        bank_wr_data = 1024'd0;
        bank_wr_strb = 128'd0;
        case (write_owner)
            PE: begin
                for (integer b = 0; b < 4; b++) begin
                    logic odd_b;
                    odd_b = pe_wr_row[b*ROW_W];
                    write_valid[b]     = pe_wr_valid[b] && !odd_b;
                    write_valid[b + 4] = pe_wr_valid[b] &&  odd_b;
                    bank_wr_srow[b*SROW_W +: SROW_W]       = pe_wr_row[b*ROW_W + 1 +: SROW_W];
                    bank_wr_srow[(b+4)*SROW_W +: SROW_W]   = pe_wr_row[b*ROW_W + 1 +: SROW_W];
                    bank_wr_data[b*128 +: 128]             = pe_wr_data[b*128 +: 128];
                    bank_wr_data[(b+4)*128 +: 128]         = pe_wr_data[b*128 +: 128];
                    bank_wr_strb[b*16 +: 16]               = pe_wr_strb[b*16 +: 16];
                    bank_wr_strb[(b+4)*16 +: 16]           = pe_wr_strb[b*16 +: 16];
                end
            end
            COMP: begin
                for (integer b = 0; b < 4; b++) begin
                    logic odd_b;
                    odd_b = comp_wr_row[b*ROW_W];
                    write_valid[b]     = comp_wr_valid[b] && !odd_b;
                    write_valid[b + 4] = comp_wr_valid[b] &&  odd_b;
                    bank_wr_srow[b*SROW_W +: SROW_W]       = comp_wr_row[b*ROW_W + 1 +: SROW_W];
                    bank_wr_srow[(b+4)*SROW_W +: SROW_W]   = comp_wr_row[b*ROW_W + 1 +: SROW_W];
                    bank_wr_data[b*128 +: 128]             = comp_wr_data[b*128 +: 128];
                    bank_wr_data[(b+4)*128 +: 128]         = comp_wr_data[b*128 +: 128];
                    bank_wr_strb[b*16 +: 16]               = comp_wr_strb[b*16 +: 16];
                    bank_wr_strb[(b+4)*16 +: 16]           = comp_wr_strb[b*16 +: 16];
                end
            end
            default: begin
                write_valid  = dma_wr_valid;
                bank_wr_srow = dma_wr_srow;
                bank_wr_data = dma_wr_data;
                bank_wr_strb = dma_wr_strb;
            end
        endcase
    end
    assign bank_wr_valid = rst_n ? write_valid : 8'b0;

    // Each producer checks its own row against depth & selected sub-bank credit.
    function automatic [3:0] write_credit4(
        input [4*ROW_W-1:0] row,
        input [7:0]         credit8,
        input logic         enabled
    );
        for (integer bank = 0; bank < 4; bank++) begin
            logic odd_b;
            odd_b = row[bank*ROW_W];
            write_credit4[bank] = enabled && (odd_b ? credit8[bank+4] : credit8[bank]) &&
                (WRITE_DEPTH == (1 << ROW_W) || row[bank*ROW_W+:ROW_W] < ROW_W'(WRITE_DEPTH));
        end
    endfunction

    function automatic [7:0] write_credit8(
        input [8*SROW_W-1:0] srow,
        input [7:0]          credit8,
        input logic          enabled
    );
        for (integer sb = 0; sb < 8; sb++) begin
            write_credit8[sb] = enabled && credit8[sb] &&
                (SUB_WRITE_DEPTH == (1 << SROW_W) || srow[sb*SROW_W+:SROW_W] < SROW_W'(SUB_WRITE_DEPTH));
        end
    endfunction

    assign pe_wr_ready   = write_credit4(pe_wr_row,   bank_wr_ready, rst_n && write_owner == PE);
    assign comp_wr_ready = write_credit4(comp_wr_row, bank_wr_ready, rst_n && write_owner == COMP);
    assign dma_wr_ready  = write_credit8(dma_wr_srow, bank_wr_ready, rst_n && write_owner == DMA);
    assign write_lease_ready = rst_n && write_lease_engine != 2'd3 && write_valid == 8'b0;

    always @(posedge clk) begin
        if (!rst_n || task_start) begin
            write_owner <= DMA;
            read_dma    <= 1'b0;
        end else begin
            if (write_lease_valid && write_lease_ready) write_owner <= write_lease_engine;
            if (take_read_lease) read_dma <= (read_lease_engine == DMA);
        end
    end
endmodule
