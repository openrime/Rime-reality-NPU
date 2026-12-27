`timescale 1ns/1ps
module opennpu_fetch #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter logic [32:0] DDR_LIMIT  = 33'h080000000,
    parameter integer STRIP_LEGACY    = 1,
    parameter integer IMEM_DEPTH      = 256,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_addr,
    input  wire [47:0]  cmd_counts,
    input  wire [10:0]  cmd_physical_beats,
    output wire         page_valid,
    input  wire         page_ready,
    output wire [47:0]  page_count,
    output wire         record_valid,
    input  wire         record_ready,
    output wire [511:0] record_data,
    output wire         seal_valid,
    output wire         seal_error,
    input  wire         seal_ready,
    output wire         owns_port,
    output wire [2:0]   fetch_beats_inc,
    output wire         fatal,
    output wire [127:0] araddr,
    output wire [31:0]  arlen,
    output wire [3:0]   arvalid,
    input  wire [3:0]   arready,
    input  wire [511:0] rdata,
    input  wire [7:0]   rresp,
    input  wire [15:0]  rid,
    input  wire [3:0]   rlast,
    input  wire [3:0]   rvalid,
    output wire [3:0]   rready
);
    localparam [1:0] IDLE = 0, TRANSFER = 1, REJECT = 2;
    reg [1:0] state;

    wire [17:0] count = {2'd0, cmd_counts[15:0]} + {2'd0, cmd_counts[31:16]} +
                        {2'd0, cmd_counts[47:32]};
    wire [31:0] transfer_beats = (cmd_physical_beats != 11'd0) ? {21'b0, cmd_physical_beats} : {12'b0, count, 2'b0};
    wire [32:0] extent = {1'b0, cmd_addr} + ({1'b0, transfer_beats} << 4);
    wire bad = (count == 18'd0) || (count > 18'd256) || (|cmd_addr[3:0]) || (extent > DDR_LIMIT);

    wire compact_in = (cmd_physical_beats != 11'd0);
    wire use_hp4_in = compact_in ? (cmd_physical_beats >= 11'd17) : (count >= 18'd4);
    reg  compact_mode, hp4_mode;

    // HP0 single-port reader (used for tiny pages)
    wire         hp0_ready, hp0_valid, hp0_done, hp0_fatal;
    wire [2:0]   hp0_status;
    wire [127:0] hp0_data;
    wire [31:0]  hp0_araddr;
    wire [7:0]   hp0_arlen;
    wire         hp0_arvalid, hp0_rready;

    // HP4 4-port striped reader wires
    wire [127:0] hp4_araddr;
    wire [31:0]  hp4_arlen;
    wire [3:0]   hp4_arvalid, hp4_rready;
    wire [3:0]   hp4_port_done, hp4_port_err, hp4_port_fault;
    wire [3:0]   hp4_fifo_valid;
    wire [511:0] hp4_fifo_data [0:3];
    reg  [1:0]   drain_port, drain_in_stripe;
    reg  [8:0]   drain_rem;
    reg  [10:0]  drain_beats_rem;
    wire [3:0]   hp4_fifo_pop;

    // 12-beat compact alignment shift window (pushes 4 beats/cycle from HP4 or 1 beat/cycle from HP0)
    reg  [127:0] cbuf [0:11];
    reg  [3:0]   cb_cnt;

    wire start_ready = rst_n && (state == IDLE) && hp0_ready;
    assign page_valid = cmd_valid && start_ready;
    assign page_count = cmd_counts;
    assign cmd_ready  = start_ready && page_ready;
    wire start        = cmd_valid && cmd_ready;

    reg [1:0]   part;
    reg         assembled, record_error;
    reg [511:0] assembly_data;

    wire         check_ready, check_valid, check_ok, check_empty;
    wire [511:0] expanded;
    wire         expand_valid, expand_pending, expand_error, partial_literal;
    wire [2:0]   consume_beats;

    wire [511:0] exp_win_beats   = {cbuf[3], cbuf[2], cbuf[1], cbuf[0]};
    wire [2:0]   exp_avail_beats = (cb_cnt >= 4'd4) ? 3'd4 : cb_cnt[2:0];
    wire         compact_stream_drained = hp4_mode ? ((&hp4_port_done) && (drain_beats_rem == 11'd0)) : hp0_done;

    opennpu_micro_loop_sequencer expander (
        .clk, .rst_n, .clear(start), .enable(compact_mode && owns_port),
        .win_beats(exp_win_beats), .avail_beats(exp_avail_beats),
        .stream_end(compact_mode && owns_port && compact_stream_drained),
        .consume_beats(consume_beats),
        .cmd_valid(expand_valid), .cmd_ready(check_ready && !fatal), .cmd(expanded),
        .pending(expand_pending), .error(expand_error), .partial_literal(partial_literal)
    );

    wire         hp4_compact_push = compact_mode && hp4_mode && owns_port &&
                                    (drain_beats_rem != 11'd0) && hp4_fifo_valid[drain_port] &&
                                    (cb_cnt <= 4'd8);
    wire         hp0_compact_push = compact_mode && !hp4_mode && owns_port &&
                                    hp0_valid && (cb_cnt < 4'd12);
    wire [2:0]   cb_push_n        = hp4_compact_push ? ((drain_beats_rem >= 11'd4) ? 3'd4 : drain_beats_rem[2:0]) :
                                    hp0_compact_push ? 3'd1 : 3'd0;
    wire [511:0] cb_push_word     = hp4_mode ? hp4_fifo_data[drain_port] : {384'd0, hp0_data};
    wire [2:0]   cb_cons_n        = (compact_mode && owns_port) ? consume_beats : 3'd0;
    wire [3:0]   cb_rem_after     = cb_cnt - {1'b0, cb_cons_n};

    wire hp4_rec_valid = hp4_mode && !compact_mode && owns_port && (drain_rem != 9'd0) && hp4_fifo_valid[drain_port];
    wire [511:0] check_in_data = compact_mode ? expanded :
                                 hp4_mode ? hp4_fifo_data[drain_port] : assembly_data;
    wire dispatch_check  = owns_port && (compact_mode ? expand_valid : (hp4_mode ? hp4_rec_valid : assembled)) && !fatal;
    wire assembled_taken = dispatch_check && check_ready;

    for (genvar p = 0; p < 4; p = p + 1) begin : pop_dec
        assign hp4_fifo_pop[p] = hp4_mode && (compact_mode ? hp4_compact_push : assembled_taken) && (drain_port == p[1:0]);
    end

    opennpu_record_check #(
        .DDR_LIMIT       (DDR_LIMIT),
        .STRIP_LEGACY    (STRIP_LEGACY),
        .IMEM_DEPTH      (IMEM_DEPTH),
        .ENABLE_ASIC_EXT (ENABLE_ASIC_EXT)
    ) record_check (
        .clk, .rst_n, .in_valid(dispatch_check), .in_ready(check_ready), .in_data(check_in_data),
        .out_valid(check_valid), .out_ready(record_ready && !fatal), .out_data(record_data),
        .out_ok(check_ok), .empty(check_empty)
    );

    wire pop        = record_valid && record_ready;
    wire hp0_dready = compact_mode ? (cb_cnt < 4'd12) : (!assembled || assembled_taken);

    assign owns_port    = rst_n && (state == TRANSFER);
    assign record_valid = owns_port && check_valid && !fatal;
    assign fatal        = hp0_fatal || (|hp4_port_fault);

    wire compact_done = compact_stream_drained && !expand_pending &&
                        ((cb_cnt == 4'd0) || expand_error || partial_literal);
    wire noncompact_done = hp4_mode ? ((&hp4_port_done) && (drain_rem == 9'd0)) : (hp0_done && !assembled);
    assign seal_valid = rst_n && (
        (state == REJECT) ||
        (owns_port && check_empty && (compact_mode ? compact_done : noncompact_done))
    );
    assign seal_error = (state == REJECT) || record_error ||
                        (compact_mode && (expand_error || partial_literal)) ||
                        (hp4_mode ? (|hp4_port_err) : (|hp0_status));
    wire finish = seal_valid && seal_ready;

    assign araddr  = hp4_mode ? hp4_araddr  : {96'd0, hp0_araddr};
    assign arlen   = hp4_mode ? hp4_arlen   : {24'd0, hp0_arlen};
    assign arvalid = hp4_mode ? hp4_arvalid : {3'b0, hp0_arvalid};
    assign rready  = hp4_mode ? hp4_rready  : {3'b0, hp0_rready};

    wire [3:0] fb = {4{owns_port}} & rvalid & rready;
    assign fetch_beats_inc = {2'b0, fb[0]} + {2'b0, fb[1]} + {2'b0, fb[2]} + {2'b0, fb[3]};

    // Legacy / Tiny HP0 reader
    opennpu_axi_read_stream #(.MAX_BURST_BEATS(MAX_BURST_BEATS)) reader (
        .clk, .rst_n, .cmd_valid(start && !bad && !use_hp4_in), .cmd_ready(hp0_ready),
        .cmd_addr, .cmd_beat_count(transfer_beats),
        .d_valid(hp0_valid), .d_ready(hp0_dready), .d_data(hp0_data), .d_resp(), .d_last(),
        .m_axi_araddr(hp0_araddr), .m_axi_arlen(hp0_arlen), .m_axi_arsize(), .m_axi_arburst(), .m_axi_arid(),
        .m_axi_arlock(), .m_axi_arcache(), .m_axi_arprot(), .m_axi_arqos(), .m_axi_arvalid(hp0_arvalid),
        .m_axi_arready(arready[0] && !hp4_mode), .m_axi_rdata(rdata[127:0]), .m_axi_rresp(rresp[1:0]),
        .m_axi_rid(rid[3:0]), .m_axi_rlast(rlast[0]), .m_axi_rvalid(rvalid[0] && !hp4_mode), .m_axi_rready(hp0_rready),
        .r_commit_ready(1'b1), .r_response_valid(), .ar_accepted(), .r_terminal_accepted(), .r_response_error(),
        .issue_done(), .all_data_consumed(), .internal_empty(), .busy(), .done_valid(hp0_done),
        .done_ready(finish && !hp4_mode), .done_status(hp0_status), .protocol_fault(hp0_fatal), .fault_status()
    );

    // 4-Port 16-Beat-Striped Burst Reader (HP0..HP3) for BOTH unmodified & compact pages
    localparam [8:0] FETCH_MAX_BURST = (MAX_BURST_BEATS > 16) ? 9'd16 : 9'(MAX_BURST_BEATS);
    function automatic [8:0] choose_fetch_burst(input [31:0] addr, input [4:0] beats);
        reg [8:0]  chosen;
        reg [12:0] bytes_to_4k;
        begin
            bytes_to_4k = 13'd4096 - {1'b0, addr[11:0]};
            chosen = {4'd0, beats};
            if (chosen > FETCH_MAX_BURST) chosen = FETCH_MAX_BURST;
            if ({4'd0, chosen} > {4'd0, bytes_to_4k[12:4]}) chosen = bytes_to_4k[12:4];
            choose_fetch_burst = chosen;
        end
    endfunction
`ifndef SYNTHESIS
    initial begin
        if (choose_fetch_burst(32'd0, 5'd16) == 9'd0)
            $fatal(1, "choose_fetch_burst truncated MAX_BURST_BEATS=%0d to 0!", MAX_BURST_BEATS);
    end
`endif

    wire [10:0] eff_beats   = compact_in ? cmd_physical_beats : {count[8:0], 2'b00};
    wire [7:0]  num_stripes = 8'(({1'b0, eff_beats} + 12'd15) >> 4); // 1..128
    wire [1:0]  last_s_port = 2'((num_stripes - 8'd1) & 8'd3);
    wire [4:0]  tail_s_beats = (eff_beats[3:0] == 4'd0) ? 5'd16 : {1'b0, eff_beats[3:0]};

    for (genvar p = 0; p < 4; p = p + 1) begin : fport
        wire        p_has      = (num_stripes > 8'(p));
        wire [7:0]  p_stripes  = p_has ? (((num_stripes - 8'd1 - 8'(p)) >> 2) + 8'd1) : 8'd0;
        wire [4:0]  p_last_b   = (last_s_port == p[1:0]) ? tail_s_beats : 5'd16;
        wire [4:0]  p_first_b  = (p_stripes == 8'd1) ? p_last_b : 5'd16;
        wire [10:0] p_total_b  = p_has ? (({3'd0, p_stripes - 8'd1} << 4) + {6'd0, p_last_b}) : 11'd0;
        wire [31:0] p_start_a  = cmd_addr + {22'd0, p[1:0], 8'd0};

        reg        active_p, ar_done_p, err_p, fault_p, fault_ar_p;
        reg [7:0]  stripes_rem;
        reg [4:0]  last_beats_cfg;
        reg [31:0] stripe_base, cur_addr;
        reg [4:0]  cur_rem;
        reg [8:0]  cur_beats;
        reg [10:0] rx_beats_rem;

        // 4-deep AR metadata queue per fetch port
        reg [8:0]  fq_beats [0:3];
        reg [1:0]  fq_wr, fq_rd;
        reg [2:0]  fq_out;
        reg [8:0]  r_cnt;

        // 4-beat assembler -> 8-entry x 512b distributed-RAM FIFO (0 BRAM36!)
        reg [1:0]   asm_part;
        reg [511:0] asm_buf;
        reg [511:0] rec_fifo [0:7];
        reg [2:0]   f_head, f_tail;
        reg [3:0]   f_cnt;

        assign hp4_araddr[32*p+:32] = cur_addr;
        assign hp4_arlen[8*p+:8]    = cur_beats[7:0] - 8'd1;
        assign hp4_arvalid[p]       = rst_n && hp4_mode && owns_port &&
                                      ((!fault_p && active_p && !ar_done_p && (fq_out < 3'd4)) ||
                                       (fault_p && fault_ar_p));
        wire ar_fire_p = hp4_arvalid[p] && arready[p];

        wire receiving_p     = rst_n && hp4_mode && owns_port && !fault_p && (fq_out != 3'd0);
        wire expected_last_p = (r_cnt == (fq_beats[fq_rd] - 9'd1));
        wire malformed_p     = (rid[4*p+:4] != 4'd0) || (rlast[p] != expected_last_p);
        wire tail_flush_p    = compact_mode && (rx_beats_rem == 11'd1) && (asm_part != 2'd3);
        wire will_push_p     = (asm_part == 2'd3) || tail_flush_p;
        wire fifo_can_push   = !will_push_p || (f_cnt < 4'd8);
        assign hp4_rready[p] = receiving_p && fifo_can_push;
        wire r_fire_p        = rvalid[p] && hp4_rready[p];
        wire r_good_p        = r_fire_p && !malformed_p;
        wire r_term_p        = r_good_p && expected_last_p;
        wire rec_push_p      = r_good_p && will_push_p;

        reg [511:0] next_asm_word;
        always @* begin
            next_asm_word = asm_buf;
            next_asm_word[128*asm_part+:128] = rdata[128*p+:128];
        end

        assign hp4_fifo_valid[p] = (f_cnt != 4'd0);
        assign hp4_fifo_data[p]  = rec_fifo[f_head];
        assign hp4_port_done[p]  = !active_p || (ar_done_p && (fq_out == 3'd0));
        assign hp4_port_err[p]   = err_p;
        assign hp4_port_fault[p] = fault_p;

        wire [4:0]  rem_after  = cur_rem - cur_beats[4:0];
        wire [31:0] addr_after = cur_addr + ({23'd0, cur_beats} << 4);
        wire [31:0] next_sbase = stripe_base + 32'd1024;
        wire [4:0]  next_sb    = (stripes_rem == 8'd2) ? last_beats_cfg : 5'd16;

        // A start cannot coincide with a received beat. Only the addressed
        // non-final quarter needs storage; the push bypasses the current beat.
        for (genvar j = 0; j < 4; j = j + 1) begin : asm_quarter
            always @(posedge clk) begin
                if (!rst_n)
                    asm_buf[128*j+:128] <= 128'd0;
                else if (r_good_p && !(finish && hp4_mode) && !will_push_p && (asm_part == 2'(j)))
                    asm_buf[128*j+:128] <= rdata[128*p+:128];
            end
        end

        always @(posedge clk) begin
            if (!rst_n) begin
                active_p <= 1'b0; ar_done_p <= 1'b1; err_p <= 1'b0; fault_p <= 1'b0; fault_ar_p <= 1'b0;
                stripes_rem <= 8'd0; last_beats_cfg <= 5'd0;
                stripe_base <= 32'd0; cur_addr <= 32'd0; cur_rem <= 5'd0; cur_beats <= 9'd0; rx_beats_rem <= 11'd0;
                fq_wr <= 2'd0; fq_rd <= 2'd0; fq_out <= 3'd0; r_cnt <= 9'd0;
                asm_part <= 2'd0;
                f_head <= 3'd0; f_tail <= 3'd0; f_cnt <= 4'd0;
                for (integer k = 0; k < 4; k = k + 1) fq_beats[k] <= 9'd0;
            end else if (start && !bad && use_hp4_in) begin
                active_p       <= p_has;
                ar_done_p      <= !p_has;
                err_p          <= 1'b0;
                stripes_rem    <= p_stripes;
                last_beats_cfg <= p_last_b;
                stripe_base    <= p_start_a;
                cur_addr       <= p_start_a;
                cur_rem        <= p_first_b;
                cur_beats      <= p_has ? choose_fetch_burst(p_start_a, p_first_b) : 9'd0;
                rx_beats_rem   <= p_total_b;
                fq_wr          <= 2'd0; fq_rd <= 2'd0; fq_out <= 3'd0; r_cnt <= 9'd0;
                asm_part       <= 2'd0;
                f_head         <= 3'd0; f_tail <= 3'd0; f_cnt <= 4'd0;
            end else if (finish && hp4_mode) begin
                active_p <= 1'b0;
                ar_done_p <= 1'b1;
                f_head <= 3'd0; f_tail <= 3'd0; f_cnt <= 4'd0;
            end else if (hp4_mode && owns_port) begin
                case ({ar_fire_p, r_term_p})
                    2'b10: fq_out <= fq_out + 3'd1;
                    2'b01: fq_out <= fq_out - 3'd1;
                    default: ;
                endcase

                if (fault_p) begin
                    if (ar_fire_p) fault_ar_p <= 1'b0;
                end else if (ar_fire_p) begin
                    fq_beats[fq_wr] <= cur_beats;
                    fq_wr           <= fq_wr + 2'd1;
                    if (rem_after != 5'd0) begin
                        cur_addr  <= addr_after;
                        cur_rem   <= rem_after;
                        cur_beats <= choose_fetch_burst(addr_after, rem_after);
                    end else if (stripes_rem == 8'd1) begin
                        ar_done_p <= 1'b1;
                    end else begin
                        stripes_rem <= stripes_rem - 8'd1;
                        stripe_base <= next_sbase;
                        cur_addr    <= next_sbase;
                        cur_rem     <= next_sb;
                        cur_beats   <= choose_fetch_burst(next_sbase, next_sb);
                    end
                end

                if (r_fire_p && malformed_p) begin
                    fault_p    <= 1'b1;
                    fault_ar_p <= hp4_arvalid[p] && !arready[p];
                end else begin
                    if (r_good_p) begin
                        rx_beats_rem <= rx_beats_rem - 11'd1;
                        if (rresp[2*p+:2] != 2'b00) err_p <= 1'b1;
                        if (expected_last_p) begin
                            r_cnt <= 9'd0;
                            fq_rd <= fq_rd + 2'd1;
                        end else begin
                            r_cnt <= r_cnt + 9'd1;
                        end
                        if (will_push_p) begin
                            rec_fifo[f_tail] <= next_asm_word;
                            f_tail           <= f_tail + 3'd1;
                            asm_part         <= 2'd0;
                        end else begin
                            asm_part <= asm_part + 2'd1;
                        end
                    end
                    if (hp4_fifo_pop[p]) f_head <= f_head + 3'd1;
                    case ({rec_push_p, hp4_fifo_pop[p]})
                        2'b10: f_cnt <= f_cnt + 4'd1;
                        2'b01: f_cnt <= f_cnt - 4'd1;
                        default: ;
                    endcase
                end
            end
        end
    end

    // Shift-down + append combinational next state for 12-beat compact window
    reg [127:0] cbuf_next [0:11];
    always @* begin
        for (integer i = 0; i < 12; i = i + 1) begin
            if (i < int'(cb_rem_after)) begin
                case (cb_cons_n)
                    3'd0: cbuf_next[i] = cbuf[i];
                    3'd1: cbuf_next[i] = (i + 1 < 12) ? cbuf[i + 1] : 128'd0;
                    3'd2: cbuf_next[i] = (i + 2 < 12) ? cbuf[i + 2] : 128'd0;
                    3'd3: cbuf_next[i] = (i + 3 < 12) ? cbuf[i + 3] : 128'd0;
                    default: cbuf_next[i] = (i + 4 < 12) ? cbuf[i + 4] : 128'd0;
                endcase
            end else if ((cb_push_n != 3'd0) && (i >= int'(cb_rem_after)) && (i < int'(cb_rem_after) + int'(cb_push_n))) begin
                cbuf_next[i] = cb_push_word[128*(i - int'(cb_rem_after)) +: 128];
            end else begin
                cbuf_next[i] = cbuf[i];
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state           <= IDLE;
            compact_mode    <= 1'b0;
            hp4_mode        <= 1'b0;
            part            <= 2'd0;
            assembled       <= 1'b0;
            record_error    <= 1'b0;
            drain_port      <= 2'd0;
            drain_in_stripe <= 2'd0;
            drain_rem       <= 9'd0;
            drain_beats_rem <= 11'd0;
            cb_cnt          <= 4'd0;
            for (integer i = 0; i < 12; i = i + 1) cbuf[i] <= 128'd0;
        end else if (start) begin
            state           <= bad ? REJECT : TRANSFER;
            compact_mode    <= compact_in;
            hp4_mode        <= !bad && use_hp4_in;
            part            <= 2'd0;
            assembled       <= 1'b0;
            record_error    <= 1'b0;
            drain_port      <= 2'd0;
            drain_in_stripe <= 2'd0;
            drain_rem       <= count[8:0];
            drain_beats_rem <= cmd_physical_beats;
            cb_cnt          <= 4'd0;
        end else if (finish) begin
            state    <= IDLE;
            hp4_mode <= 1'b0;
            cb_cnt   <= 4'd0;
        end else if (owns_port) begin
            if (assembled_taken) begin
                assembled <= 1'b0;
                if (hp4_mode && !compact_mode) begin
                    drain_rem <= drain_rem - 9'd1;
                    if (drain_in_stripe == 2'd3) begin
                        drain_in_stripe <= 2'd0;
                        drain_port      <= drain_port + 2'd1;
                    end else begin
                        drain_in_stripe <= drain_in_stripe + 2'd1;
                    end
                end
            end
            if (compact_mode && ((cb_cons_n != 3'd0) || (cb_push_n != 3'd0))) begin
                cb_cnt <= cb_rem_after + {1'b0, cb_push_n};
                for (integer i = 0; i < 12; i = i + 1) cbuf[i] <= cbuf_next[i];
            end
            if (hp4_compact_push) begin
                drain_beats_rem <= drain_beats_rem - {8'd0, cb_push_n};
                if (drain_in_stripe == 2'd3) begin
                    drain_in_stripe <= 2'd0;
                    drain_port      <= drain_port + 2'd1;
                end else begin
                    drain_in_stripe <= drain_in_stripe + 2'd1;
                end
            end
            if (pop && !check_ok) record_error <= 1'b1;
            if (!hp4_mode && !compact_mode && hp0_valid && hp0_dready) begin
                assembly_data[128*part+:128] <= hp0_data;
                part <= part + 2'd1;
                if (part == 2'd3) assembled <= 1'b1;
            end
        end
    end
endmodule
