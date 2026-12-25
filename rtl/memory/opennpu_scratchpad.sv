`timescale 1ns/1ps
module opennpu_scratchpad #(
    parameter integer ENABLE_M1_FOLD = 1,
    parameter bit CHECKED_PORTS = 0
) (
    input  wire            clk, rst_n,
    // 8 sub-banks x 4 groups = 32 write ports (group g uses [8*g +: 8], srow [12:0] = row[13:1])
    input  wire [31:0]     wr_valid,
    output wire [31:0]     wr_ready,
    output wire [31:0]     wr_port_ready,
    input  wire [32*13-1:0] wr_srow,
    input  wire [32*128-1:0] wr_data,
    input  wire [32*16-1:0]  wr_strb,
    // Preserved 4 banks x 4 groups = 16 read ports (row [13:0])
    input  wire [15:0]     rd_valid,
    output wire [15:0]     rd_ready,
    input  wire [16*14-1:0] rd_row,
    output wire [15:0]     rsp_valid,
    input  wire [15:0]     rsp_ready,
    output wire [16*128-1:0] rsp_data,
    output wire [15:0]     rd_port_ready,
    output wire [15:0]     rd_port_ready_np,
    input  wire [7:0]      w_rd_pair = 8'd0,       // [3:0]=W0, [7:4]=W1 (requires rd_row[0]==0!)
    output wire [511:0]    w_rsp_pair_data         // shared 4x128b odd-line response in lockstep with W0/W1 rsp
);
    // Internal W0/W1 pair-queue handshakes (unused/optimized out when ENABLE_M1_FOLD==0)
    wire [3:0]   w_pair_allow    [0:1];
    wire [3:0]   w_odd_hold      [0:1];
    wire [3:0]   w_pair_eligible [0:1];
    wire [3:0]   w_pair_fire     [0:1];
    wire [3:0]   w_pair_push     [0:1];
    wire [3:0]   w_rsp_is_pair   [0:1];
    wire [127:0] w_pair_odd_data [0:1][0:3];

    for (genvar group = 0; group < 4; group++) begin : bank_group
        localparam integer DEPTH      = (group < 2) ? 8192 : 10240;
        localparam integer SUB_DEPTH  = DEPTH >> 1; // 4096 (W0/W1) or 5120 (X0/X1)

        wire [3:0] read_allowed;
        wire [3:0] sram_rd_ready;
        wire [7:0] write_allowed;
        wire [7:0] sram_wr_ready;

        for (genvar sb = 0; sb < 8; sb++) begin : sb_chk
            localparam integer WIDX = 8*group + sb;
            wire [12:0] in_wsrow = wr_srow[WIDX*13 +: 13];
            assign write_allowed[sb] = (in_wsrow < 13'(SUB_DEPTH));
        end
        assign wr_ready[group*8 +: 8]      = sram_wr_ready & write_allowed;
        assign wr_port_ready[group*8 +: 8] = sram_wr_ready;

        for (genvar bank = 0; bank < 4; bank++) begin : bank_port
            localparam integer RIDX  = 4*group + bank;
            localparam integer E_IDX = 8*group + bank;
            localparam integer O_IDX = 8*group + 4 + bank;
            wire [13:0] in_rrow = rd_row[RIDX*14 +: 14];
            // tensor_group_ports has already checked each source row
            // before the owner mux. Keep standalone port range checks.
            wire qualified = rd_valid[RIDX] && (CHECKED_PORTS || read_allowed[bank]);
`ifndef SYNTHESIS
            always @(posedge clk) if (rst_n && CHECKED_PORTS && rd_valid[RIDX])
                assert (read_allowed[bank]) else $fatal(1,"Invalid prechecked SRAM row");
`endif
            if (group < 2) begin : weight
                wire in_rd_pair = (ENABLE_M1_FOLD != 0) && w_rd_pair[4*group + bank];
                assign read_allowed[bank] = (in_rrow < 14'(DEPTH)) && !(in_rd_pair && in_rrow[0]);
                opennpu_weight_bank_2sb #(.ENABLE_M1_FOLD(ENABLE_M1_FOLD)) u_wbank (
                    .clk, .rst_n,
                    .wr_e_valid(wr_valid[E_IDX] && write_allowed[bank]),
                    .wr_e_ready(sram_wr_ready[bank]),
                    .wr_e_srow(wr_srow[E_IDX*13 +: 12]),
                    .wr_e_data(wr_data[E_IDX*128 +: 128]),
                    .wr_e_strb(wr_strb[E_IDX*16 +: 16]),
                    .wr_o_valid(wr_valid[O_IDX] && write_allowed[bank + 4]),
                    .wr_o_ready(sram_wr_ready[bank + 4]),
                    .wr_o_srow(wr_srow[O_IDX*13 +: 12]),
                    .wr_o_data(wr_data[O_IDX*128 +: 128]),
                    .wr_o_strb(wr_strb[O_IDX*16 +: 16]),
                    .rd_valid(qualified),
                    .rd_pair(in_rd_pair),
                    .pair_allow(w_pair_allow[group][bank]),
                    .odd_hold(w_odd_hold[group][bank]),
                    .rd_ready(sram_rd_ready[bank]),
                    .rd_ready_np(rd_port_ready_np[RIDX]),
                    .rd_row(in_rrow[12:0]),
                    .rsp_valid(rsp_valid[RIDX]),
                    .rsp_ready(rsp_ready[RIDX]),
                    .rsp_data(rsp_data[RIDX*128 +: 128]),
                    .rsp_is_pair(w_rsp_is_pair[group][bank]),
                    .pair_eligible(w_pair_eligible[group][bank]),
                    .pair_fire(w_pair_fire[group][bank]),
                    .pair_push(w_pair_push[group][bank]),
                    .pair_odd_data(w_pair_odd_data[group][bank])
                );
            end else begin : tensor
                assign read_allowed[bank] = (in_rrow < 14'(DEPTH));
                assign rd_port_ready_np[RIDX] = sram_rd_ready[bank];
                opennpu_tensor_bank_2sb u_tbank (
                    .clk, .rst_n,
                    .wr_e_valid(wr_valid[E_IDX] && write_allowed[bank]),
                    .wr_e_ready(sram_wr_ready[bank]),
                    .wr_e_srow(wr_srow[E_IDX*13 +: 13]),
                    .wr_e_data(wr_data[E_IDX*128 +: 128]),
                    .wr_e_strb(wr_strb[E_IDX*16 +: 16]),
                    .wr_o_valid(wr_valid[O_IDX] && write_allowed[bank + 4]),
                    .wr_o_ready(sram_wr_ready[bank + 4]),
                    .wr_o_srow(wr_srow[O_IDX*13 +: 13]),
                    .wr_o_data(wr_data[O_IDX*128 +: 128]),
                    .wr_o_strb(wr_strb[O_IDX*16 +: 16]),
                    .rd_valid(qualified),
                    .rd_ready(sram_rd_ready[bank]),
                    .rd_row(in_rrow),
                    .rsp_valid(rsp_valid[RIDX]),
                    .rsp_ready(rsp_ready[RIDX]),
                    .rsp_data(rsp_data[RIDX*128 +: 128])
                );
            end
        end
        assign rd_ready[group*4 +: 4]      = sram_rd_ready & read_allowed;
        assign rd_port_ready[group*4 +: 4] = sram_rd_ready;
    end

    // Shared per-bank ZERO-LUTRAM 2-slot (`pair_head_reg` + BRAM `odd_data` hold) pair queue for W0 & W1!
    // 100% backpressure-safe for arbitrary per-bank rsp_ready=0 stalls and simultaneous W0/W1 contention.
    generate
        if (ENABLE_M1_FOLD != 0) begin : g_pair_queue
            for (genvar b = 0; b < 4; b = b + 1) begin : pq_bank
                reg [1:0]   pair_reserved; // 0..2 (slot 0 = pair_head_reg, slot 1 = BRAM odd_data reg!)
                reg         pair_head_v;   // 1 when pair_head_reg holds valid head odd line
                reg         pair_in_bram;  // 1 when odd_data[pair_owner][b] holds stalled 2nd odd line
                reg         pair_owner;    // 0=W0, 1=W1 while pair_reserved != 0
                reg         pair_rr;       // 0=prefer W0, 1=prefer W1 when pair_reserved==0 (fair, zero starvation!)
                reg [127:0] pair_head_reg;

                // and under simultaneous credited demand the active owner yields at pair_reserved==1 -> strict alternation!)
                wire w0_elig = w_pair_eligible[0][b];
                wire w1_elig = w_pair_eligible[1][b];
                wire w0_ok   = (pair_reserved == 2'd0) ? (!pair_rr || !w1_elig) :
                               (pair_reserved == 2'd1) ? (!pair_owner && !w1_elig) : 1'b0;
                wire w1_ok   = (pair_reserved == 2'd0) ? ( pair_rr || !w0_elig) :
                               (pair_reserved == 2'd1) ? ( pair_owner && !w0_elig) : 1'b0;
                assign w_pair_allow[0][b] = w0_ok;
                assign w_pair_allow[1][b] = w1_ok;

                // Purely registered hold preventing any new read from clobbering unconsumed odd_data in BRAM!
                wire odd_hold_any = pair_in_bram || (pair_head_v && (w_pair_push[0][b] || w_pair_push[1][b]));
                assign w_odd_hold[0][b] = odd_hold_any && !pair_owner;
                assign w_odd_hold[1][b] = odd_hold_any &&  pair_owner;

                wire p_issue = w_pair_fire[0][b] || w_pair_fire[1][b];
                wire p_push  = w_pair_push[0][b] || w_pair_push[1][b];
                wire w0_pop  = rsp_valid[b]     && rsp_ready[b]     && w_rsp_is_pair[0][b];
                wire w1_pop  = rsp_valid[4 + b] && rsp_ready[4 + b] && w_rsp_is_pair[1][b];
                wire p_pop   = w0_pop || w1_pop;

                wire [127:0] p_din       = pair_owner ? w_pair_odd_data[1][b] : w_pair_odd_data[0][b];
                wire         p_load_head = (p_push && (!pair_head_v || p_pop)) || (pair_in_bram && p_pop);

                assign w_rsp_pair_data[b*128 +: 128] = pair_head_reg;

                always @(posedge clk) begin
                    if (!rst_n) begin
                        pair_reserved <= 2'd0;
                        pair_head_v   <= 1'b0;
                        pair_in_bram  <= 1'b0;
                        pair_owner    <= 1'b0;
                        pair_rr       <= 1'b0;
                        pair_head_reg <= 128'd0;
                    end else begin
                        case ({p_issue, p_pop})
                            2'b10: pair_reserved <= pair_reserved + 2'd1;
                            2'b01: pair_reserved <= pair_reserved - 2'd1;
                            default: ;
                        endcase
                        if (p_issue) begin
                            pair_owner <= w_pair_fire[1][b];
                            pair_rr    <= w_pair_fire[0][b]; // Flip preference toward opposite group on every grant
                        end
                        if (p_load_head) pair_head_reg <= p_din;

                        // Next state of (pair_head_v, pair_in_bram)
                        if (p_push && pair_head_v && !p_pop) begin
                            pair_in_bram <= 1'b1;
                            pair_head_v  <= 1'b1;
                        end else if (pair_in_bram && p_pop) begin
                            pair_in_bram <= 1'b0;
                            pair_head_v  <= 1'b1;
                        end else if (p_push) begin
                            pair_head_v  <= 1'b1;
                        end else if (p_pop) begin
                            pair_head_v  <= 1'b0;
                        end
                    end
                end
`ifndef SYNTHESIS
                always @(posedge clk) if (rst_n) begin
                    assert (!(w_pair_fire[0][b] && w_pair_fire[1][b]))
                        else $fatal(1, "FOLD_SPAD_PQ: simultaneous W0/W1 pair_fire on bank %0d", b);
                    assert (!(w_pair_push[0][b] && w_pair_push[1][b]))
                        else $fatal(1, "FOLD_SPAD_PQ: simultaneous W0/W1 pair_push on bank %0d", b);
                    assert (!(w0_pop && w1_pop))
                        else $fatal(1, "FOLD_SPAD_PQ: simultaneous W0/W1 pair_pop on bank %0d", b);
                    assert (!(p_pop && !pair_head_v))
                        else $fatal(1, "FOLD_SPAD_PQ: pair_queue underflow on bank %0d", b);
                    assert (!(p_push && pair_in_bram))
                        else $fatal(1, "FOLD_SPAD_PQ: pair_push collided with pair_in_bram on bank %0d", b);
                    assert (!(pair_in_bram && !pair_head_v))
                        else $fatal(1, "FOLD_SPAD_PQ: pair_in_bram set without pair_head_v on bank %0d", b);
                end
`endif
            end
        end else begin : g_no_pair_queue
            assign w_pair_allow[0] = 4'b1111;
            assign w_pair_allow[1] = 4'b1111;
            assign w_odd_hold[0]   = 4'd0;
            assign w_odd_hold[1]   = 4'd0;
            assign w_rsp_pair_data = 512'd0;
        end
    endgenerate
endmodule

// Weight bank split into 2 physical 4096x128b sub-banks (16 + 16 = 32 RAMB36, +0 BRAM36!).
// Accepts 2 simultaneous 128-bit writes/cycle + 1 single read OR 1 even-aligned dual-line pair read/cycle!
module opennpu_weight_bank_2sb #(
    parameter integer ENABLE_M1_FOLD = 1
) (
    input  wire         clk, rst_n,
    input  wire         wr_e_valid, output wire wr_e_ready,
    input  wire [11:0]  wr_e_srow,  input  wire [127:0] wr_e_data, input wire [15:0] wr_e_strb,
    input  wire         wr_o_valid, output wire wr_o_ready,
    input  wire [11:0]  wr_o_srow,  input  wire [127:0] wr_o_data, input wire [15:0] wr_o_strb,
    input  wire         rd_valid,   input  wire rd_pair,   input wire pair_allow, input wire odd_hold,
    output wire         rd_ready,
    output wire         rd_ready_np,
    input  wire [12:0]  rd_row,
    output wire         rsp_valid,  input  wire rsp_ready, output wire [127:0] rsp_data,
    output wire         rsp_is_pair,
    output wire         pair_eligible,
    output wire         pair_fire,
    output wire         pair_push,
    output wire [127:0] pair_odd_data
);
    wire [127:0] even_data, odd_data;
    reg         pipe_valid, pipe_odd, pipe_pair;
    wire        credit;
    wire        pair_req       = (ENABLE_M1_FOLD != 0) && rd_pair && !rd_row[0];
    wire        pair_wr_hazard = (ENABLE_M1_FOLD != 0) && pair_req && (wr_e_valid || wr_o_valid);
    wire        read_fire      = rd_valid && rd_ready;
    assign wr_e_ready    = rst_n;
    assign wr_o_ready    = rst_n;
    assign pair_eligible = (ENABLE_M1_FOLD != 0) && rd_valid && pair_req && rst_n && credit && !pair_wr_hazard && !odd_hold;
    assign rd_ready_np   = rst_n && credit && !((ENABLE_M1_FOLD != 0) && odd_hold && rd_row[0]);
    assign rd_ready      = rst_n && credit && !pair_wr_hazard &&
                           !((ENABLE_M1_FOLD != 0) && odd_hold && (rd_row[0] || pair_req)) &&
                           (!pair_req || pair_allow);
    assign pair_fire     = (ENABLE_M1_FOLD != 0) && read_fire && pair_req;
    assign pair_push     = (ENABLE_M1_FOLD != 0) && pipe_valid && pipe_pair;
    assign pair_odd_data = odd_data;

    // Foundry Simple-2P (1R1W) 4096x128b SRAM Macro Wrappers (Zero TDP!)
    opennpu_sram_2p_wrapper #(.DEPTH(4096), .DATA_W(128)) u_even_sram_2p (
        .clk     (clk),
        .rst_n   (rst_n),
        .wr_en   (wr_e_valid && wr_e_ready),
        .wr_addr (wr_e_srow),
        .wr_data (wr_e_data),
        .wr_strb (wr_e_strb),
        .rd_en   (read_fire && !rd_row[0]),
        .rd_addr (rd_row[12:1]),
        .rd_data (even_data)
    );

    opennpu_sram_2p_wrapper #(.DEPTH(4096), .DATA_W(128)) u_odd_sram_2p (
        .clk     (clk),
        .rst_n   (rst_n),
        .wr_en   (wr_o_valid && wr_o_ready),
        .wr_addr (wr_o_srow),
        .wr_data (wr_o_data),
        .wr_strb (wr_o_strb),
        .rd_en   (read_fire && (rd_row[0] || pair_req)),
        .rd_addr (rd_row[12:1]),
        .rd_data (odd_data)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pipe_odd   <= 1'b0;
            pipe_pair  <= 1'b0;
            pipe_valid <= 1'b0;
        end else begin
            if (read_fire) begin
                pipe_odd  <= rd_row[0];
                pipe_pair <= pair_req;
            end
            pipe_valid <= read_fire;
        end
    end

`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        if (wr_e_valid && wr_e_ready && read_fire && !rd_row[0] && (wr_e_srow == rd_row[12:1]))
            $fatal(1, "opennpu_weight_bank_2sb: physical even_rows R/W collision srow=%0d!", wr_e_srow);
        if (wr_o_valid && wr_o_ready && read_fire && (rd_row[0] || pair_req) && (wr_o_srow == rd_row[12:1]))
            $fatal(1, "opennpu_weight_bank_2sb: physical odd_rows R/W collision srow=%0d (pair=%0d)!", wr_o_srow, pair_req);
    end
`endif

    // Keep response_queue strictly 128b (identical LUT packing to FOLD=0!) + 3-FF sideband pair tag!
    opennpu_read_credit_queue #(.DATA_W(128)) response_queue (
        .clk, .rst_n, .issue(read_fire), .credit, .push(pipe_valid),
        .payload(pipe_odd ? odd_data : even_data),
        .valid(rsp_valid), .ready(rsp_ready), .data(rsp_data)
    );

    generate
        if (ENABLE_M1_FOLD != 0) begin : g_pair_tag
            reg [2:0] tag_sr;
            reg [1:0] tag_cnt;
            wire tag_pop = rsp_valid && rsp_ready;
            assign rsp_is_pair = (tag_cnt == 2'd3) ? tag_sr[2] :
                                 (tag_cnt == 2'd2) ? tag_sr[1] : tag_sr[0];
            always @(posedge clk) begin
                if (!rst_n) begin
                    tag_sr  <= 3'd0;
                    tag_cnt <= 2'd0;
                end else begin
                    if (pipe_valid) tag_sr <= {tag_sr[1:0], pipe_pair};
                    case ({pipe_valid, tag_pop})
                        2'b10: tag_cnt <= tag_cnt + 2'd1;
                        2'b01: tag_cnt <= tag_cnt - 2'd1;
                        default: ;
                    endcase
                end
            end
        end else begin : g_no_pair_tag
            assign rsp_is_pair = 1'b0;
        end
    endgenerate
endmodule

// Tensor bank split into 2 physical (4096+1024)x128b sub-banks (16+4+16+4 = 40 RAMB36, +0 BRAM36!).
module opennpu_tensor_bank_2sb (
    input  wire         clk, rst_n,
    input  wire         wr_e_valid, output wire wr_e_ready,
    input  wire [12:0]  wr_e_srow,  input  wire [127:0] wr_e_data, input wire [15:0] wr_e_strb,
    input  wire         wr_o_valid, output wire wr_o_ready,
    input  wire [12:0]  wr_o_srow,  input  wire [127:0] wr_o_data, input wire [15:0] wr_o_strb,
    input  wire         rd_valid,   output wire rd_ready,
    input  wire [13:0]  rd_row,
    output wire         rsp_valid,  input  wire rsp_ready, output wire [127:0] rsp_data
);
    wire [127:0] main_e_d, tail_e_d, main_o_d, tail_o_d;
    reg         pipe_valid, pipe_tail, pipe_odd;
    wire        credit;
    wire        read_fire = rd_valid && rd_ready;
    assign wr_e_ready = rst_n;
    assign wr_o_ready = rst_n;
    assign rd_ready   = rst_n && credit;

    // Foundry Simple-2P (1R1W) SRAM Macro Wrappers (4096x128b main + 1024x128b tail)
    opennpu_sram_2p_wrapper #(.DEPTH(4096), .DATA_W(128)) u_main_e_2p (
        .clk(clk), .rst_n(rst_n),
        .wr_en(wr_e_valid && wr_e_ready && !wr_e_srow[12]), .wr_addr(wr_e_srow[11:0]), .wr_data(wr_e_data), .wr_strb(wr_e_strb),
        .rd_en(read_fire && !rd_row[0] && !rd_row[13]),     .rd_addr(rd_row[12:1]),    .rd_data(main_e_d)
    );
    opennpu_sram_2p_wrapper #(.DEPTH(1024), .DATA_W(128)) u_tail_e_2p (
        .clk(clk), .rst_n(rst_n),
        .wr_en(wr_e_valid && wr_e_ready &&  wr_e_srow[12]), .wr_addr(wr_e_srow[9:0]),  .wr_data(wr_e_data), .wr_strb(wr_e_strb),
        .rd_en(read_fire && !rd_row[0] &&  rd_row[13]),     .rd_addr(rd_row[10:1]),    .rd_data(tail_e_d)
    );
    opennpu_sram_2p_wrapper #(.DEPTH(4096), .DATA_W(128)) u_main_o_2p (
        .clk(clk), .rst_n(rst_n),
        .wr_en(wr_o_valid && wr_o_ready && !wr_o_srow[12]), .wr_addr(wr_o_srow[11:0]), .wr_data(wr_o_data), .wr_strb(wr_o_strb),
        .rd_en(read_fire &&  rd_row[0] && !rd_row[13]),     .rd_addr(rd_row[12:1]),    .rd_data(main_o_d)
    );
    opennpu_sram_2p_wrapper #(.DEPTH(1024), .DATA_W(128)) u_tail_o_2p (
        .clk(clk), .rst_n(rst_n),
        .wr_en(wr_o_valid && wr_o_ready &&  wr_o_srow[12]), .wr_addr(wr_o_srow[9:0]),  .wr_data(wr_o_data), .wr_strb(wr_o_strb),
        .rd_en(read_fire &&  rd_row[0] &&  rd_row[13]),     .rd_addr(rd_row[10:1]),    .rd_data(tail_o_d)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pipe_tail  <= 1'b0;
            pipe_odd   <= 1'b0;
            pipe_valid <= 1'b0;
        end else begin
            if (read_fire) begin
                pipe_tail <= rd_row[13];
                pipe_odd  <= rd_row[0];
            end
            pipe_valid <= read_fire;
        end
    end

`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        if (wr_e_valid && wr_e_ready && read_fire && !rd_row[0]) begin
            if (!wr_e_srow[12] && !rd_row[13] && (wr_e_srow[11:0] == rd_row[12:1]))
                $fatal(1, "opennpu_tensor_bank_2sb: physical main_e R/W collision srow=%0d!", wr_e_srow[11:0]);
            if ( wr_e_srow[12] &&  rd_row[13] && (wr_e_srow[9:0]  == rd_row[10:1]))
                $fatal(1, "opennpu_tensor_bank_2sb: physical tail_e R/W collision srow=%0d!", wr_e_srow[9:0]);
        end
        if (wr_o_valid && wr_o_ready && read_fire &&  rd_row[0]) begin
            if (!wr_o_srow[12] && !rd_row[13] && (wr_o_srow[11:0] == rd_row[12:1]))
                $fatal(1, "opennpu_tensor_bank_2sb: physical main_o R/W collision srow=%0d!", wr_o_srow[11:0]);
            if ( wr_o_srow[12] &&  rd_row[13] && (wr_o_srow[9:0]  == rd_row[10:1]))
                $fatal(1, "opennpu_tensor_bank_2sb: physical tail_o R/W collision srow=%0d!", wr_o_srow[9:0]);
        end
    end
`endif

    wire [127:0] sel_data = pipe_odd ? (pipe_tail ? tail_o_d : main_o_d)
                                     : (pipe_tail ? tail_e_d : main_e_d);

    opennpu_read_credit_queue #(.DATA_W(128)) response_queue (
        .clk, .rst_n, .issue(read_fire), .credit, .push(pipe_valid),
        .payload(sel_data),
        .valid(rsp_valid), .ready(rsp_ready), .data(rsp_data)
    );
endmodule
