`timescale 1ns/1ps
module opennpu_page_control #(parameter integer COMMANDS = 256) (
    input wire clk, rst_n,
    input wire page_valid, output wire page_ready, input wire [47:0] page_count,
    input wire record_valid, output wire record_ready, input wire [511:0] record_data,
    input wire seal_valid, output wire seal_ready, input wire seal_error,
    output wire start_valid, input wire start_ready, output reg [47:0] start_count,
    output wire [2:0] head_valid, input wire [2:0] head_ready,
    output wire [143:0] head_wait, output wire [1343:0] head_payload,
    output wire [11:0] head_read_groups, head_write_groups,
    output wire [66:0] head_dma_meta,
    input wire batch_done_valid, output wire batch_done_ready, input wire batch_done_error,
    output wire done_valid, input wire done_ready, output reg done_error
);
    localparam integer ADDR_W = COMMANDS > 1 ? $clog2(COMMANDS) : 1;
    localparam [2:0] IDLE=0, LOAD=1, START=2, EXEC=3, DONE=4;
    reg [2:0] state;
    reg [15:0] seen [0:2];
    reg [ADDR_W-1:0] wr_ptr [0:2], rd_ptr [0:2];
    reg [15:0] unread [0:2];
    wire [17:0] total = {2'd0,page_count[15:0]} + {2'd0,page_count[31:16]}
                      + {2'd0,page_count[47:32]};
    wire [1:0] lane = record_data[57:56];
    wire [2:0] valid_dep, lane_full;
    wire record_ok = lane < 3 && record_data[63:58] == 0 && (&valid_dep)
                     && !lane_full[lane];

    assign page_ready = rst_n && state == IDLE;
    assign record_ready = rst_n && state == LOAD;
    assign seal_ready = record_ready && !record_valid;
    assign start_valid = rst_n && state == START;
    assign batch_done_ready = rst_n && state == EXEC;
    assign done_valid = rst_n && state == DONE;

    reg [1:0] rr_prio, returned_lane;
    reg returning;
    reg [2:0] full, shadow_full;

    // A shadow requires a full head. A return already reserves one of the
    // two slots, so a pop always leaves room for one more request.
    wire [2:0] want_fetch;
    for (genvar e=0; e<3; e=e+1) begin : need_chk
        wire inflight = returning && (returned_lane == 2'(e));
        assign want_fetch[e] = (unread[e] != 16'd0) &&
            (!full[e] || (!shadow_full[e] && !inflight) || head_ready[e]);
    end

    // Take the first cyclic winner among empty heads, then shadow refills.
    wire [2:0] empty_want = want_fetch & ~full;
    wire [2:0] eligible = (|empty_want) ? empty_want : want_fetch;
    wire [2:0] from0 = {eligible[2] && !eligible[1] && !eligible[0],
                        eligible[1] && !eligible[0], eligible[0]};
    wire [2:0] from1 = {eligible[2] && !eligible[1], eligible[1],
                        eligible[0] && !eligible[2] && !eligible[1]};
    wire [2:0] from2 = {eligible[2], eligible[1] && !eligible[0] && !eligible[2],
                        eligible[0] && !eligible[2]};
    wire [2:0] pick = ({3{rr_prio == 2'd0}} & from0) |
                      ({3{rr_prio == 2'd1}} & from1) |
                      ({3{rr_prio == 2'd2}} & from2);
    wire [1:0] pick_lane = {pick[2], pick[1]};
    wire [ADDR_W-1:0] fetch_addr = ({ADDR_W{pick[0]}} & rd_ptr[0]) |
                                   ({ADDR_W{pick[1]}} & rd_ptr[1]) |
                                   ({ADDR_W{pick[2]}} & rd_ptr[2]);
    wire fetch = rst_n && state == EXEC && !batch_done_valid && (|want_fetch);
    wire store = record_valid && record_ready && !done_error && record_ok;
    reg [511:0] records [0:COMMANDS-1];
    reg [511:0] ram_q;
    always @(posedge clk) begin
        if (store) records[wr_ptr[lane]] <= record_data;
        if (fetch) ram_q <= records[fetch_addr];
    end

    // S1: compute the static DMA interval during LOAD. The final store can
    // be followed immediately by seal (E1), START (E2) and first fetch (E3).
    wire [31:0] op = record_data[64 + 32*0 +: 32];
    wire [31:0] flags = record_data[64 + 32*1 +: 32];
    wire [31:0] ddr = record_data[64 + 32*2 +: 32];
    wire [31:0] sram = record_data[64 + 32*3 +: 32];
    wire [31:0] dma_bytes = record_data[64 + 32*4 +: 32];
    wire [15:0] rows = record_data[64 + 32*5 +: 16];
    wire [19:0] dp = record_data[64 + 32*6 +: 20];
    wire [19:0] sp = record_data[64 + 32*7 +: 20];
    wire [19:0] pitch = op[0] ? dp : sp;
    wire reads_group = (record_data[51:48] != 4'd0);
    wire writes_group = (record_data[55:52] != 4'd0);
    wire pipe_ok = (flags[3:2] == 2'b00) && (dma_bytes != 32'd0) &&
                   (dma_bytes[3:0] == 4'd0) &&
                   ((rows <= 16'd1) || ({12'd0, pitch} >= dma_bytes));
    wire load_ok = pipe_ok && (op == 32'd4) && !flags[7] && !reads_group && writes_group;
    wire store_ok = pipe_ok && (op == 32'd5) && reads_group && !writes_group;

    // Exact rows-1 for 1..5, zero for 0, then round up to a power of
    // two. Rows above 8193 use the same capped span but cannot pipeline.
    wire [13:0] power_sel;
    assign power_sel[0] = (rows == 16'd2);
    assign power_sel[1] = (rows == 16'd3);
    assign power_sel[2] = (rows == 16'd5);
    for (genvar n=3; n<=12; n=n+1) begin : round_span
        localparam [15:0] LOWER = (16'd1 << (n-1)) + 16'd1;
        localparam [15:0] UPPER = (16'd1 << n) + 16'd1;
        assign power_sel[n] = (rows > LOWER) && (rows <= UPPER);
    end
    assign power_sel[13] = (rows > 16'd4097);

    wire dma_store = store && (lane == 2'd2);
    wire flush_meta = !rst_n || (page_valid && page_ready);
    reg v0, v1;
    reg [ADDR_W-1:0] addr0, addr1;
    reg [31:0] lo0, lo1, bytes0;
    reg [19:0] pitch0;
    reg [13:0] power0;
    reg [1:0] kind0, kind1;
    reg triple0, safe0, safe1;
    reg [32:0] base_bytes1, span1;

    // One-hot constant shifts and an independent 3x add, no multiplier.
    wire [32:0] terms [0:15];
    for (genvar n=0; n<14; n=n+1) begin : pitch_shift
        assign terms[n] = {33{power0[n]}} & ({13'd0, pitch0} << n);
    end
    assign terms[14] = {33{triple0}} & ({12'd0, pitch0, 1'b0} + {13'd0, pitch0});
    assign terms[15] = 33'd0;
    wire [32:0] partial_span [0:3];
    for (genvar k=0; k<4; k=k+1) begin : span_or
        assign partial_span[k] = (terms[4*k] | terms[4*k+1]) |
                                 (terms[4*k+2] | terms[4*k+3]);
    end
    always @(posedge clk) begin
        v0 <= !flush_meta && dma_store;
        v1 <= !flush_meta && v0;
        if (dma_store) begin
            addr0 <= wr_ptr[2];
            lo0 <= op[0] ? ddr : sram;
            pitch0 <= pitch;
            bytes0 <= dma_bytes;
            power0 <= power_sel;
            triple0 <= (rows == 16'd4);
            kind0 <= {store_ok, load_ok};
            safe0 <= (rows <= 16'd8193);
        end
        addr1 <= addr0;
        lo1 <= lo0;
        kind1 <= kind0;
        safe1 <= safe0;
        base_bytes1 <= {1'b0, lo0} + {1'b0, bytes0};
        span1 <= (partial_span[0] | partial_span[1]) |
                 (partial_span[2] | partial_span[3]);
    end

    // All addends are nonnegative and their sum fits 34 bits. Bit 33
    // covers both the old intermediate span overflow and final overflow.
    wire [33:0] hi = {1'b0, base_bytes1} + {1'b0, span1};
    wire [1:0] pipe_kind = (safe1 && !hi[33]) ? kind1 : 2'd0;
    reg [66:0] dma_meta [0:COMMANDS-1];
    reg [66:0] dma_meta_q;
    always @(posedge clk) begin
        if (v1 && !flush_meta) dma_meta[addr1] <= {lo1, hi[32:0], pipe_kind};
        if (fetch) dma_meta_q <= dma_meta[fetch_addr];
    end

    for (genvar e=0; e<3; e=e+1) begin : engine
        wire [15:0] wait_for_lane = record_data[16*e+:16];
        assign valid_dep[e] = lane == e ? wait_for_lane == 0 : wait_for_lane <= seen[e];
        assign lane_full[e] = seen[e] == start_count[16*e+:16];
        wire [ADDR_W-1:0] base = e == 0 ? 0 : e == 1 ? ADDR_W'(page_count[15:0])
                                     : ADDR_W'(page_count[15:0] + page_count[31:16]);
        // Carry the interval through every lane-2 head/shadow case with its
        // record, including simultaneous pops and synchronous returns.
        localparam integer SLOT_W = (e == 2) ? 579 : 512;
        reg [SLOT_W-1:0] head, shadow;
        wire [SLOT_W-1:0] refill;
        if (e == 2) begin : dma_slot
            assign refill = {dma_meta_q, ram_q};
            assign head_dma_meta = head[578:512];
        end else begin : plain_slot
            assign refill = ram_q;
        end
        assign head_valid[e] = rst_n && state == EXEC && full[e];
        assign head_wait[48*e+:48] = head[47:0];
        assign head_read_groups[4*e+:4] = head[51:48];
        assign head_write_groups[4*e+:4] = head[55:52];
        assign head_payload[448*e+:448] = head[511:64];

        wire ret_here = returning && (returned_lane == 2'(e));
        wire pop_here = full[e] && head_ready[e];

        always @(posedge clk) begin
            if (page_valid && page_ready) begin
                seen[e] <= 0;
                unread[e] <= page_count[16*e+:16];
                wr_ptr[e] <= base;
                rd_ptr[e] <= base;
            end else begin
                if (store && lane == e) begin
                    seen[e] <= seen[e] + 1'b1;
                    wr_ptr[e] <= wr_ptr[e] + 1'b1;
                end
                if (fetch && pick_lane == 2'(e)) begin
                    unread[e] <= unread[e] - 1'b1;
                    rd_ptr[e] <= rd_ptr[e] + 1'b1;
                end
            end
            if (!rst_n || state != EXEC || batch_done_valid) begin
                full[e] <= 1'b0;
                shadow_full[e] <= 1'b0;
            end else begin
                case ({full[e], shadow_full[e], pop_here, ret_here})
                    // head empty: returning word goes straight to head
                    4'b0001: begin head <= refill; full[e] <= 1'b1; end
                    // head full, shadow empty, no pop, ret: goes to shadow
                    4'b1001: begin shadow <= refill; shadow_full[e] <= 1'b1; end
                    // head full, shadow empty, pop, no ret: head empties
                    4'b1010: begin full[e] <= 1'b0; end
                    // head full, shadow empty, pop + ret: bypass straight into head!
                    4'b1011: begin head <= refill; full[e] <= 1'b1; end
                    // both full, pop, no ret: instant 0-cycle shadow -> head promotion!
                    4'b1110: begin head <= shadow; shadow_full[e] <= 1'b0; end
                    // both full, pop + ret: shadow -> head AND ret -> shadow!
                    4'b1111: begin head <= shadow; shadow <= refill; end
                    default: ;
                endcase
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n || state != EXEC) begin
            returning <= 0;
            rr_prio <= 0;
        end else begin
            returning <= fetch;
            returned_lane <= pick_lane;
            if (fetch) rr_prio <= (pick_lane == 2'd2) ? 2'd0 : (pick_lane + 2'd1);
        end
        if (!rst_n) begin
            state <= IDLE;
            done_error <= 0;
            start_count <= 0;
        end else case (state)
            IDLE: if (page_valid) begin
                start_count <= page_count;
                done_error <= total == 0 || {14'd0, total} > COMMANDS;
                state <= LOAD;
            end
            LOAD: if (record_valid) begin
                if (!record_ok) done_error <= 1;
            end else if (seal_valid) begin
                if (seal_error || done_error || !(&lane_full)) begin
                    done_error <= 1;
                    state <= DONE;
                end else state <= START;
            end
            START: if (start_ready) state <= EXEC;
            EXEC: if (batch_done_valid) begin
                done_error <= batch_done_error;
                state <= DONE;
            end
            DONE: if (done_ready) state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
