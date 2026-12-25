`timescale 1ns/1ps
module opennpu_store #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter logic [32:0] DDR_LIMIT = 33'h080000000
) (
    input  wire         clk, rst_n, cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_src_byte, cmd_dst_byte, cmd_bytes,
    input  wire         tensor_group,
    output wire [3:0]   rd_valid, rsp_ready,
    input  wire [3:0]   rd_ready, rsp_valid,
    output wire [55:0]  rd_row,
    input  wire [511:0] rsp_data,
    // 4-port AXI4 write interface (HP0 active; HP1..HP3 tied quiescent)
    output wire [127:0] awaddr,
    output wire [31:0]  awlen,
    output wire [3:0]   awvalid,
    input  wire [3:0]   awready,
    output wire [511:0] wdata,
    output wire [63:0]  wstrb,
    output wire [3:0]   wlast, wvalid,
    input  wire [3:0]   wready,
    input  wire [7:0]   bresp,
    input  wire [15:0]  bid,
    input  wire [3:0]   bvalid,
    output wire [3:0]   bready,
    output wire         done_valid, done_error,
    input  wire         done_ready
);
    localparam [1:0] IDLE = 2'd0, ISSUE = 2'd1, TRANSFER = 2'd2, REJECT = 2'd3;
    reg [1:0] state;

    wire [32:0] src_limit = tensor_group ? 33'd655360 : 33'd524288;
    wire invalid = (cmd_bytes == 32'd0) || (|(cmd_src_byte[3:0] | cmd_dst_byte[3:0] | cmd_bytes[3:0])) ||
                   ({1'b0, cmd_src_byte} + {1'b0, cmd_bytes} > src_limit) ||
                   ({1'b0, cmd_dst_byte} + {1'b0, cmd_bytes} > DDR_LIMIT);
    wire [31:0] total_words = cmd_bytes >> 4;

    reg [31:0] dst_addr_r, total_words_r, rd_rem_r;
    reg [15:0] rd_word_r;
    reg        has_rem_r;

    // Tiny 4-deep 2-bit read-order FIFO for sequential HP0 bank responses
    reg [1:0] ord_bank [0:3];
    reg [1:0] ord_head, ord_tail;
    reg [2:0] ord_cnt;

    wire        writer_ready, writer_done, s_ready;
    wire [3:0]  writer_status;
    wire [31:0] p0_awaddr;
    wire [7:0]  p0_awlen;
    wire        p0_awvalid, p0_wlast, p0_wvalid, p0_bready;
    wire [127:0] p0_wdata;
    wire [15:0]  p0_wstrb;

    assign cmd_ready  = rst_n && (state == IDLE) && writer_ready;
    wire plan         = cmd_valid && cmd_ready && !invalid;
    wire issue        = rst_n && (state == ISSUE) && writer_ready;
    wire all_rd_done  = !has_rem_r && (ord_cnt == 3'd0);
    assign done_valid = rst_n && ((state == REJECT) || ((state == TRANSFER) && all_rd_done && writer_done));
    assign done_error = (state == REJECT) || (|writer_status);
    wire finish       = done_valid && done_ready && (state == TRANSFER);

    wire       rd_req_en = rst_n && (state == TRANSFER) && has_rem_r && (ord_cnt < 3'd4);
    wire [1:0] rd_bank   = rd_word_r[1:0];
    assign rd_valid      = rd_req_en ? (4'b0001 << rd_bank) : 4'b0000;
    assign rd_row        = {4{rd_word_r[15:2]}};
    wire   rd_fire       = rd_req_en && rd_ready[rd_bank];

    wire [1:0]   head_b  = ord_bank[ord_head];
    wire         s_valid = rst_n && (state == TRANSFER) && (ord_cnt != 3'd0) && rsp_valid[head_b];
    wire [127:0] s_data  = rsp_data[128*head_b +: 128];
    assign rsp_ready     = (rst_n && (state == TRANSFER) && (ord_cnt != 3'd0) && s_ready)
                           ? (4'b0001 << head_b) : 4'b0000;
    wire   ord_pop       = s_valid && s_ready;

    opennpu_axi_write_stream #(.MAX_BURST_BEATS(MAX_BURST_BEATS)) writer_p0 (
        .clk, .rst_n,
        .cmd_valid(issue), .cmd_ready(writer_ready),
        .cmd_addr(dst_addr_r), .cmd_beat_count(total_words_r),
        .s_valid(s_valid), .s_ready(s_ready),
        .s_data(s_data), .s_strb(16'hffff),
        .m_axi_awaddr(p0_awaddr), .m_axi_awlen(p0_awlen),
        .m_axi_awsize(), .m_axi_awburst(), .m_axi_awid(),
        .m_axi_awlock(), .m_axi_awcache(), .m_axi_awprot(), .m_axi_awqos(),
        .m_axi_awvalid(p0_awvalid), .m_axi_awready(awready[0]),
        .m_axi_wdata(p0_wdata), .m_axi_wstrb(p0_wstrb),
        .m_axi_wlast(p0_wlast), .m_axi_wvalid(p0_wvalid), .m_axi_wready(wready[0]),
        .m_axi_bresp(bresp[1:0]), .m_axi_bid(bid[3:0]),
        .m_axi_bvalid(bvalid[0]), .m_axi_bready(p0_bready),
        .b_commit_ready(1'b1), .b_response_valid(), .aw_accepted(), .b_accepted(), .b_error_event(),
        .issue_done(), .all_data_sent(), .busy(),
        .done_valid(writer_done), .done_ready(finish), .done_status(writer_status)
    );

    assign awaddr  = {96'd0,  p0_awaddr};
    assign awlen   = {24'd0,  p0_awlen};
    assign awvalid = {3'd0,   p0_awvalid};
    assign wdata   = {384'd0, p0_wdata};
    assign wstrb   = {48'd0,  p0_wstrb};
    assign wlast   = {3'd0,   p0_wlast};
    assign wvalid  = {3'd0,   p0_wvalid};
    assign bready  = {3'd0,   p0_bready};

    always @(posedge clk) begin
        if (!rst_n) begin
            state         <= IDLE;
            dst_addr_r    <= 32'd0;
            total_words_r <= 32'd0;
            rd_rem_r      <= 32'd0;
            rd_word_r     <= 16'd0;
            has_rem_r     <= 1'b0;
            ord_head      <= 2'd0;
            ord_tail      <= 2'd0;
            ord_cnt       <= 3'd0;
            for (integer i = 0; i < 4; i = i + 1) ord_bank[i] <= 2'd0;
        end else begin
            if (plan) begin
                dst_addr_r    <= cmd_dst_byte;
                total_words_r <= total_words;
                rd_rem_r      <= total_words;
                rd_word_r     <= cmd_src_byte[19:4];
                has_rem_r     <= (total_words != 32'd0);
                ord_head      <= 2'd0;
                ord_tail      <= 2'd0;
                ord_cnt       <= 3'd0;
            end else if (state == TRANSFER) begin
                if (rd_fire) begin
                    ord_bank[ord_tail] <= rd_bank;
                    ord_tail           <= ord_tail + 2'd1;
                    rd_word_r          <= rd_word_r + 16'd1;
                    rd_rem_r           <= rd_rem_r - 32'd1;
                    has_rem_r          <= (rd_rem_r != 32'd1);
                end
                if (ord_pop) ord_head <= ord_head + 2'd1;
                case ({rd_fire, ord_pop})
                    2'b10: ord_cnt <= ord_cnt + 3'd1;
                    2'b01: ord_cnt <= ord_cnt - 3'd1;
                    default: ;
                endcase
            end
            case (state)
                IDLE:     if (cmd_valid && cmd_ready) state <= invalid ? REJECT : ISSUE;
                ISSUE:    if (issue)                  state <= TRANSFER;
                TRANSFER: if (finish)                 state <= IDLE;
                REJECT:   if (done_valid && done_ready) state <= IDLE;
                default:  state <= IDLE;
            endcase
        end
    end
endmodule
