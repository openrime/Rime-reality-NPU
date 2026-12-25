`timescale 1ns/1ps
module opennpu_micro_loop_sequencer (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clear,
    input  wire         enable,
    input  wire [511:0] win_beats,
    input  wire [2:0]   avail_beats,
    input  wire         stream_end,
    output reg  [2:0]   consume_beats,
    output wire         cmd_valid,
    input  wire         cmd_ready,
    output wire [511:0] cmd,
    output wire         pending,
    output reg          error,
    output wire         partial_literal
);
    reg [511:0] previous;
    reg [511:0] row_base;
    reg         loop_is_2d;
    reg [8:0]   loops_left;     // 1D: remaining count; 2D: inner_rem (0..255)
    reg [7:0]   inner_cfg_m1;   // 2D: inner_count - 1 (0..255)
    reg [7:0]   outer_rem;      // 2D: remaining outer rows (0..255)
    reg         have_template, full;
    reg [31:0]  in_str  [0:2];
    reg [31:0]  out_str [0:2];
    reg         pingpong_en;

    wire [127:0] b0 = win_beats[127:0];
    wire [127:0] b1 = win_beats[255:128];
    wire [127:0] b2 = win_beats[383:256];
    wire [127:0] b3 = win_beats[511:384];

    // Next-state flags track the two counters only on accepted expansion.
    // Each word selects its own outer-row source without a counter compare.
    (* keep = "true" *) reg [15:0] inner_live;
    (* keep = "true" *) reg [15:0] outer_live;
    wire active_loop = inner_live[0] || outer_live[0];
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && !clear)
            assert (inner_live == {16{loops_left != 9'd0}} &&
                    outer_live == {16{loop_is_2d && (outer_rem != 8'd0)}})
                else $fatal(1, "micro-loop predecode lost count");
    end
`endif
    wire pop         = cmd_valid && cmd_ready;
    wire slot_free   = (!full || cmd_ready);

    wire lit_pkt    = (b0[63:60] == 4'd0);
    wire [2:0] lit_need = {1'b0, b0[59:58]} + 3'd1;
    wire loop1d_pkt = (b0[63:58] == 6'd32);
    wire loop2d_pkt = (b0[63:58] == 6'd33);

    wire malformed_1d = !have_template || (|b0[57:56]) || (|b0[47:46]) ||
                        ((b0[45:44] >= 2'd2) && (b0[35:32] == b0[39:36])) ||
                        ((b0[45:44] == 2'd3) && (b0[35:32] == b0[43:40] || b0[39:36] == b0[43:40]));

    wire malformed_2d_b0 = !have_template || (|b0[57:56]) ||
                           ((b0[55:48] == 8'd0) && (b0[47:40] == 8'd0));

    wire [1:0] d2_in_edits  = b0[39:38];
    wire [1:0] d2_out_edits = b0[37:36];
    wire [3:0] d2_in0       = b0[35:32];
    wire [3:0] d2_in1       = b1[3:0];
    wire [3:0] d2_in2       = b1[7:4];
    wire [3:0] d2_out0      = b1[11:8];
    wire [3:0] d2_out1      = b1[15:12];
    wire [3:0] d2_out2      = b1[19:16];
    wire dup_in_2d  = ((d2_in_edits >= 2'd2) && (d2_in0 == d2_in1)) ||
                      ((d2_in_edits == 2'd3) && (d2_in0 == d2_in2 || d2_in1 == d2_in2));
    wire dup_out_2d = ((d2_out_edits >= 2'd2) && (d2_out0 == d2_out1)) ||
                      ((d2_out_edits == 2'd3) && (d2_out0 == d2_out2 || d2_out1 == d2_out2));
    wire malformed_2d_b1 = (|b1[31:21]) || dup_in_2d || dup_out_2d;

    wire can_take = enable && !error && !active_loop && slot_free && (avail_beats != 3'd0);

    always @* begin
        consume_beats = 3'd0;
        if (enable && error) begin
            consume_beats = avail_beats;
        end else if (can_take) begin
            if (lit_pkt) begin
                if (avail_beats >= lit_need) consume_beats = lit_need;
            end else if (loop1d_pkt) begin
                consume_beats = 3'd1;
            end else if (loop2d_pkt) begin
                if (malformed_2d_b0)        consume_beats = 3'd1;
                else if (avail_beats >= 3'd2) consume_beats = 3'd2;
            end else begin
                consume_beats = 3'd1;
            end
        end
    end

    wire [2:0] need_beats = lit_pkt ? lit_need :
                            (loop2d_pkt && !malformed_2d_b0) ? 3'd2 : 3'd1;
    assign cmd             = previous;
    assign cmd_valid       = enable && full && !error;
    assign pending         = enable && !error && (full || active_loop);
    assign partial_literal = enable && !error && !active_loop && stream_end &&
                             (avail_beats != 3'd0) && (avail_beats < need_beats);

    function automatic [3:0] swap_pair(input [3:0] g);
        swap_pair = {g[1:0], g[3:2]};
    endfunction

    // Predecode the three edit targets once on header acceptance.
    // Each word uses its own loop selectors. The addend is local to
    // that word: no indexed 16:1 data mux before a shared carry chain
    // and no scatter of that chain's result back to all sixteen words.
    wire first_outer = loop2d_pkt && (b0[55:48] == 8'd0);
    wire [1:0] first_in_count = loop1d_pkt ? b0[45:44] : d2_in_edits;
    wire [511:0] step_rec;
    function automatic [2:0] target_mask(
        input [3:0] word_idx, input [1:0] edits,
        input [3:0] i0, i1, i2);
        target_mask = {edits == 3 && word_idx == i2,
                       edits >= 2 && word_idx == i1,
                       edits != 0 && word_idx == i0};
    endfunction
    wire take_header = can_take && ((loop1d_pkt && !malformed_1d) ||
                       (loop2d_pkt && !malformed_2d_b0 && avail_beats >= 3'd2 && !malformed_2d_b1));
    wire [31:0] first_stride [0:2];
    assign first_stride[0] = first_outer ? b1[63:32] : b0[31:0];
    assign first_stride[1] = first_outer ? b1[95:64] : b0[95:64];
    assign first_stride[2] = first_outer ? b1[127:96] : b0[127:96];

    // A single mux per stride bit fans out to sixteen word adders.
    // Only the mask and base selects need word-local control.
    wire [31:0] stride [0:2];
    for (genvar k = 0; k < 3; k++) begin : select_stride
        assign stride[k] = inner_live[k+1] ? in_str[k] :
                           outer_live[k+1] ? out_str[k] : first_stride[k];
    end
    for (genvar w = 0; w < 16; w++) begin : local_step
        wire [2:0] first_in = target_mask(4'(w), first_in_count, d2_in0,
            loop1d_pkt ? b0[39:36] : d2_in1, loop1d_pkt ? b0[43:40] : d2_in2);
        wire [2:0] first_out = target_mask(4'(w), d2_out_edits, d2_out0, d2_out1, d2_out2);
        reg [2:0] in_mask, out_mask;
        always @(posedge clk) if (rst_n && !clear && take_header) begin
            in_mask  <= first_in;
            out_mask <= first_out;
        end
        wire use_outer = outer_live[w] && !inner_live[w];
        wire use_loop  = inner_live[w] || outer_live[w];
        wire [2:0] edit = use_loop ? (use_outer ? out_mask : in_mask) :
                                    (first_outer ? first_out : first_in);
        // Valid headers have unique targets within each dimension.
        wire [31:0] delta = ({32{edit[0]}} & stride[0]) |
                            ({32{edit[1]}} & stride[1]) |
                            ({32{edit[2]}} & stride[2]);
        wire [31:0] origin = use_outer ? row_base[32*w+:32] : previous[32*w+:32];
        wire [31:0] sum;
        assign sum = origin + delta;
        if (w == 1) begin : pingpong
            wire swap_en = use_loop ? pingpong_en : (loop2d_pkt && b1[20]);
            assign step_rec[32*w+:32] = {sum[31:24],
                swap_en ? {swap_pair(previous[55:52]),swap_pair(previous[51:48])} : sum[23:16],
                sum[15:0]};
        end else begin : direct
            assign step_rec[32*w+:32] = sum;
        end
    end

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            have_template <= 1'b0;
            loop_is_2d    <= 1'b0;
            inner_live <= {16{1'b0}};
            loops_left    <= 9'd0;
            inner_cfg_m1  <= 8'd0;
            outer_live <= {16{1'b0}};
            outer_rem     <= 8'd0;
            full          <= 1'b0;
            error         <= 1'b0;
            pingpong_en   <= 1'b0;
            row_base      <= 512'd0;
            previous      <= 512'd0;
            for (integer i = 0; i < 3; i = i + 1) begin
                in_str[i]  <= 32'd0;
                out_str[i] <= 32'd0;
            end
        end else if (enable) begin
            if (pop) full <= 1'b0;
            if (!error && active_loop && slot_free) begin
                if (inner_live[0]) begin
                    previous   <= step_rec;
                    inner_live <= {16{loops_left != 9'd1}};
                    loops_left <= loops_left - 9'd1;
                    full       <= 1'b1;
                end else begin
                    row_base   <= step_rec;
                    previous   <= step_rec;
                    outer_live <= {16{outer_rem != 8'd1}};
                    outer_rem  <= outer_rem - 8'd1;
                    inner_live <= {16{|inner_cfg_m1}};
                    loops_left <= {1'b0, inner_cfg_m1};
                    full       <= 1'b1;
                end
            end else if (can_take) begin
                if (lit_pkt) begin
                    if (avail_beats >= lit_need) begin
                        previous <= {
                            (lit_need >= 3'd4) ? b3 : 128'd0,
                            (lit_need >= 3'd3) ? b2 : 128'd0,
                            (lit_need >= 3'd2) ? b1 : 128'd0,
                            b0[127:64], 6'b0, b0[57:0]
                        };
                        full          <= 1'b1;
                        have_template <= 1'b1;
                    end
                end else if (loop1d_pkt) begin
                    if (malformed_1d) begin
                        error <= 1'b1;
                    end else begin
                        loop_is_2d  <= 1'b0;
                        pingpong_en <= 1'b0;
                        inner_live <= {16{|b0[55:48]}};
                        loops_left  <= {1'b0, b0[55:48]}; // 1st iteration emitted now!
                        outer_live <= {16{1'b0}};
                        outer_rem   <= 8'd0;
                        in_str[0]   <= b0[31:0];
                        in_str[1]   <= b0[95:64];
                        in_str[2]   <= b0[127:96];
                        previous    <= step_rec;
                        full        <= 1'b1;
                    end
                end else if (loop2d_pkt) begin
                    if (malformed_2d_b0) begin
                        error <= 1'b1;
                    end else if (avail_beats >= 3'd2) begin
                        if (malformed_2d_b1) begin
                            error <= 1'b1;
                        end else begin
                            loop_is_2d   <= 1'b1;
                            inner_cfg_m1 <= b0[55:48];
                            in_str[0]    <= b0[31:0];
                            in_str[1]    <= b0[95:64];
                            in_str[2]    <= b0[127:96];
                            out_str[0]   <= b1[63:32];
                            out_str[1]   <= b1[95:64];
                            out_str[2]   <= b1[127:96];
                            pingpong_en  <= b1[20];
                            previous     <= step_rec;
                            full         <= 1'b1;
                            if (b0[55:48] != 8'd0) begin
                                row_base   <= previous;
                                inner_live <= {16{b0[55:48] != 8'd1}};
                                loops_left <= {1'b0, b0[55:48]} - 9'd1;
                                outer_live <= {16{|b0[47:40]}};
                                outer_rem  <= b0[47:40];
                            end else begin
                                row_base   <= step_rec;
                                inner_live <= {16{1'b0}};
                                loops_left <= 9'd0;
                                outer_live <= {16{b0[47:40] != 8'd1}};
                                outer_rem  <= b0[47:40] - 8'd1;
                            end
                        end
                    end
                end else begin
                    error <= 1'b1;
                end
            end
        end
    end
endmodule
