`timescale 1ns/1ps
module opennpu_engine_dispatch #(
    parameter integer PAYLOAD_W       = 512,
    parameter integer SEQ_W           = 16,
    parameter integer STRIP_LEGACY    = 1,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input wire clk, rst_n,
    input wire start_valid,
    output wire start_ready,
    input wire [3*SEQ_W-1:0] start_count,
    input wire [2:0] head_valid,
    output wire [2:0] head_ready,
    input wire [3*3*SEQ_W-1:0] head_wait,
    input wire [3*PAYLOAD_W-1:0] head_payload,
    input wire [11:0] head_read_groups, head_write_groups,
    input wire [66:0] head_dma_meta,
    input wire [1:0] pf_reserve_x,
    output wire pf_head_valid, pf_admit, pf_invalidate,
    output wire [PAYLOAD_W-1:0] pf_head_payload,
    output wire [SEQ_W-1:0] pf_head_seq, pf_launch_seq, pf_epoch,
    output wire [2:0] launch_valid,
    input wire [2:0] launch_ready,
    output wire [2:0] launch_cancel,
    output wire [3*PAYLOAD_W-1:0] launch_payload,
    output reg  [7:0] launch_dma_flags,
    output wire [11:0] launch_read_groups, launch_write_groups,
    input wire [2:0] complete_valid, complete_error, engine_fatal,
    output wire [2:0] complete_ready,
    output wire done_valid,
    input wire done_ready,
    output reg done_error,
    output wire [2:0] fatal_halt,
    output wire [2:0] diag_bad_wait
);
    reg active;
    reg [SEQ_W-1:0] page_epoch;
    always @(posedge clk) begin
        if (!rst_n) page_epoch <= 0;
        else if (start_valid && start_ready) page_epoch <= page_epoch + 1'b1;
    end
    reg [2:0] halted;
    reg [2:0] offered, running;
    reg [2:0] dma_inflight;
    reg [1:0] dma_pipe_mode; // 0=none, 1=raw OP4 load, 2=disjoint OP5 store
    reg [3:0] dma_pipe_group;
    reg [3:0] store_slot_valid;
    reg [31:0] store_ddr_lo [0:3];
    reg [32:0] store_ddr_hi [0:3];
    reg [1:0]  store_slot_wr, store_slot_rd;
    reg [SEQ_W-1:0] count [0:2];
    reg [SEQ_W-1:0] retired [0:2];
    reg [PAYLOAD_W-1:0] payload [0:2];
    wire [2:0] bad_wait, remaining, next_remaining, take_head;
    reg [3:0] read_groups [0:2], write_groups [0:2];
    wire [2:0] finish = complete_valid & complete_ready;
    wire [2:0] lane_fault = (finish & complete_error) | bad_wait;
    wire fault = |lane_fault;
    assign diag_bad_wait = bad_wait;

    // In particular, finish[1] no longer enters a carry chain before bad_wait
    // -> fault -> launch_cancel. Maintain the successor modulo SEQ_W.
    reg [SEQ_W-1:0] retired_inc [0:2];
    for (genvar p = 0; p < 3; p++) begin : fwd_retire
        always @(posedge clk) begin
            if (!rst_n || (start_valid && start_ready)) retired_inc[p] <= SEQ_W'(1);
            else if (finish[p]) retired_inc[p] <= retired_inc[p] + 1'b1;
        end
        assign remaining[p] = retired[p] != count[p];
        assign next_remaining[p] = finish[p] ? (retired_inc[p] != count[p]) : remaining[p];
`ifndef SYNTHESIS
        always @(posedge clk) if (rst_n)
            assert (retired_inc[p] == retired[p] + SEQ_W'(1));
`endif
    end

    // Lane 2 carries its static write interval and eligible pipe kind with the head.
    // The overlap comparisons below still discount a live slot retiring this cycle.
    wire [31:0] hd_waw_lo = head_dma_meta[66:35];
    wire [32:0] hd_store_hi = head_dma_meta[34:2];
    wire [1:0] dma_head_pipe_kind = head_dma_meta[1:0];
    wire dma_head_load_pipe_ok = (dma_head_pipe_kind == 2'd1);
    wire dma_head_store_pipe_ok = (dma_head_pipe_kind == 2'd2);

    // Launch flags have separate eligibility rules, including the fast-row paths.
    wire [31:0] dma_hd_op    = head_payload[2*PAYLOAD_W + 0*32 +: 32];
    wire [31:0] dma_hd_flags = head_payload[2*PAYLOAD_W + 1*32 +: 32];
    wire [31:0] dma_hd_bytes = head_payload[2*PAYLOAD_W + 4*32 +: 32];
    wire [15:0] dma_hd_rows  = head_payload[2*PAYLOAD_W + 5*32 +: 16];
    wire [19:0] dma_hd_dp    = head_payload[2*PAYLOAD_W + 6*32 +: 20];
    wire [19:0] dma_hd_sp    = head_payload[2*PAYLOAD_W + 7*32 +: 20];
    wire hd_dma_op20      = (dma_hd_op == 32'd20);
    wire hd_dma_op22      = (ENABLE_ASIC_EXT != 0) && (dma_hd_op == 32'd22);
    wire hd_dma_store     = (dma_hd_op == 32'd5);
    wire hd_dma_indexed   = (dma_hd_op == 32'd17);
    wire hd_dma_dpb1      = (STRIP_LEGACY == 0) && !hd_dma_indexed && !hd_dma_op20 && !hd_dma_op22 && dma_hd_flags[2];
    wire hd_op4_win_en    = !hd_dma_store && !hd_dma_indexed && !hd_dma_op20 && !hd_dma_op22 && !hd_dma_dpb1 && dma_hd_flags[7];
    wire hd_op4_fast_rows = !hd_dma_store && !hd_dma_indexed && !hd_dma_op20 && !hd_dma_op22 && !hd_dma_dpb1 && !dma_hd_flags[3] &&
                            (hd_op4_win_en || (dma_hd_rows <= 16'd1) || ({12'd0, dma_hd_sp} >= dma_hd_bytes));
    wire hd_op5_fast_rows = hd_dma_store && !hd_dma_indexed && !hd_dma_op20 && !hd_dma_op22 &&
                            (dma_hd_bytes != 32'd0) && (dma_hd_bytes[3:0] == 4'd0) &&
                            ((dma_hd_rows <= 16'd1) || ({12'd0, dma_hd_dp} >= dma_hd_bytes));
    reg  [3:0]  hd_store_ovl;
    always @* begin
        for (integer k = 0; k < 4; k = k + 1) begin
            // Ignore slot being retired in this cycle if finish[2] fires
            logic slot_live;
            slot_live = store_slot_valid[k] && !(finish[2] && (store_slot_rd == k[1:0]));
            hd_store_ovl[k] = slot_live &&
                              ({1'b0, hd_waw_lo} < store_ddr_hi[k]) &&
                              ({1'b0, store_ddr_lo[k]} < hd_store_hi);
        end
    end
    wire dma_head_store_disjoint = !(|hd_store_ovl);

    wire [2:0] dma_inflight_after_fin = dma_inflight - (finish[2] ? 3'd1 : 3'd0);
    wire       dma_running_after_fin  = (dma_inflight_after_fin != 3'd0);
    wire       dma_has_more_to_issue  = ({1'b0, retired[2]} + {14'd0, dma_inflight}) < {1'b0, count[2]};

    assign fatal_halt = rst_n ? halted | engine_fatal : 3'd0;
    assign start_ready = rst_n && !active && !(|fatal_halt);
    wire [3:0] pf_target = head_payload[32] ? 4'b1000 : 4'b0100;
    wire [3:0] pf_reserved = {pf_reserve_x, 2'b00};
    wire [1:0] pf_peer_busy;
    for (genvar peer=1; peer<3; peer++) begin : prefetch_peer
        wire peer_run_after = (peer == 2) ? dma_running_after_fin : (running[peer] && !finish[peer]);
        assign pf_peer_busy[peer-1] =
            ((offered[peer] || peer_run_after) &&
             (|(pf_target & (read_groups[peer] | write_groups[peer])))) ||
            (take_head[peer] &&
             (|(pf_target & (head_read_groups[4*peer+:4] | head_write_groups[4*peer+:4]))));
    end
    assign pf_admit = running[0] && !finish[0] && !offered[0] && !(|pf_peer_busy) && !(|pf_reserve_x) &&
                      (payload[0][45:40] == 6'd0);
    assign pf_head_payload = head_payload[0+:PAYLOAD_W];
    assign pf_head_seq = retired[0] + SEQ_W'(running[0]) + 1'b1;
    assign pf_launch_seq = retired[0] + 1'b1;
    assign pf_epoch = page_epoch;
    assign pf_invalidate = !active || done_error || fault || (|fatal_halt);
    assign launch_valid = {3{rst_n}} & offered;
    // A standard lane with an outstanding offer cannot be running or test
    // bad_wait. Its own completion need not feed back to its launch CE.
    // DMA, in contrast, can offer while older operations are retiring.
    wire abort_all = done_error || (|fatal_halt);
    assign launch_cancel[0] = launch_valid[0] && (abort_all || lane_fault[1] || lane_fault[2]);
    assign launch_cancel[1] = launch_valid[1] && (abort_all || lane_fault[0] || lane_fault[2]);
    assign launch_cancel[2] = launch_valid[2] && (abort_all || fault);
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        assert (!(|(offered[1:0] & running[1:0])));
        assert (launch_cancel == (launch_valid & {3{abort_all || fault}}));
    end
`endif
    assign complete_ready = {3{rst_n}} & running;
    assign done_valid = rst_n && active && !(|fatal_halt) && !(|(offered | running)) &&
                        !(|pf_reserve_x) && (done_error || !(|remaining));

    always @(posedge clk) begin
        if (!rst_n) begin
            active <= 0;
            done_error <= 0;
            halted <= 0;
        end else if (start_valid && start_ready) begin
            active <= 1;
            done_error <= 0;
        end else if (done_valid && done_ready) begin
            active <= 0;
        end else if (active && fault) begin
            done_error <= 1;
        end
        if (rst_n) halted <= halted | engine_fatal;
    end

    for (genvar engine=0; engine<3; engine++) begin : lane
        wire engine_free_normal = (engine == 2) ? !dma_running_after_fin : (!running[engine] || finish[engine]);
        wire engine_pipe_extra  = (engine == 2) && dma_running_after_fin && (dma_inflight_after_fin < 3'd4) &&
                                  dma_head_store_disjoint &&
                                  (((dma_pipe_mode == 2'd1) && dma_head_load_pipe_ok && (head_write_groups[11:8] == dma_pipe_group)) ||
                                   ((dma_pipe_mode == 2'd2) && dma_head_store_pipe_ok && (head_read_groups[11:8] == dma_pipe_group)));
        wire engine_has_more    = (engine == 2) ? dma_has_more_to_issue : next_remaining[engine];
        wire available = active && !done_error && !offered[engine] &&
                         (engine_free_normal || engine_pipe_extra) && engine_has_more;

        wire [2:0] ready_credit, valid_wait, free_groups;
        for (genvar producer=0; producer<3; producer++) begin : dependency
            wire [SEQ_W-1:0] need = head_wait[(engine*3+producer)*SEQ_W +: SEQ_W];
            assign ready_credit[producer] = finish[producer] ? (need <= retired_inc[producer]) :
                                                               (need <= retired[producer]);
            assign valid_wait[producer] = producer == engine ? need == 0 : need <= count[producer];
            if (producer == engine) begin : self
                assign free_groups[producer] = 1'b1;
            end else begin : other
                wire [3:0] need_read = head_read_groups[4*engine +: 4];
                wire [3:0] need_write = head_write_groups[4*engine +: 4];
                wire conflict = (|(need_read & read_groups[producer])) ||
                                (|(need_write & write_groups[producer]));
                wire prod_run_after = (producer == 2) ? dma_running_after_fin : (running[producer] && !finish[producer]);
                wire simultaneous_conflict;
                if (producer < engine) begin : priority_first
                    assign simultaneous_conflict = take_head[producer] &&
                        ((|(need_read & head_read_groups[4*producer +: 4])) ||
                         (|(need_write & head_write_groups[4*producer +: 4])));
                end else begin : priority_later
                    assign simultaneous_conflict = 1'b0;
                end
                assign free_groups[producer] = !simultaneous_conflict &&
                       !(conflict && (offered[producer] || prod_run_after));
            end
        end
        wire head_can_fault = (engine == 2) ? dma_has_more_to_issue : (engine_free_normal && next_remaining[engine]);
        assign bad_wait[engine] = active && !done_error && !offered[engine] && head_can_fault && head_valid[engine] && !(&valid_wait);
        assign head_ready[engine] = rst_n && available && !(|fatal_halt) && !fault &&
                                    (&ready_credit) && (&free_groups) &&
                                    (engine == 0 ? !(|pf_reserve_x) :
                                     !(|(pf_reserved & (head_read_groups[4*engine+:4] |
                                                        head_write_groups[4*engine+:4]))));
        if (engine == 0) begin : prefetch_head
            assign pf_head_valid = !offered[0] && remaining[0] && head_valid[0] &&
                                   (&ready_credit) && (&valid_wait) && !pf_invalidate &&
                                   (head_payload[45:40] == 6'd0);
        end
        assign take_head[engine] = head_valid[engine] && head_ready[engine];
        assign launch_payload[engine*PAYLOAD_W +: PAYLOAD_W] = payload[engine];
        assign launch_read_groups[4*engine +: 4] = read_groups[engine];
        assign launch_write_groups[4*engine +: 4] = write_groups[engine];

        if (engine != 2) begin : std_lane_state
            always @(posedge clk) begin
                if (!rst_n) begin
                    offered[engine] <= 0;
                    running[engine] <= 0;
                    count[engine] <= 0;
                    retired[engine] <= 0;
                end else if (start_valid && start_ready) begin
                    count[engine] <= start_count[engine*SEQ_W +: SEQ_W];
                    retired[engine] <= 0;
                end else begin
                    if (take_head[engine]) begin
                        payload[engine] <= head_payload[engine*PAYLOAD_W +: PAYLOAD_W];
                        read_groups[engine] <= head_read_groups[4*engine +: 4];
                        write_groups[engine] <= head_write_groups[4*engine +: 4];
                        offered[engine] <= 1;
                    end
                    if (launch_valid[engine] && launch_ready[engine]) begin
                        offered[engine] <= 0;
                        running[engine] <= !launch_cancel[engine];
                    end
                    if (finish[engine]) begin
                        running[engine] <= 0;
                        retired[engine] <= retired_inc[engine];
                    end
                end
            end
        end else begin : dma_lane_state
            wire dma_launch_ok = launch_valid[2] && launch_ready[2] && !launch_cancel[2];
            reg  [1:0]  offered_dma_pipe_kind;
            reg  [31:0] offered_store_lo;
            reg  [32:0] offered_store_hi;
            wire [2:0] next_dma_inflight = dma_inflight + (dma_launch_ok ? 3'd1 : 3'd0) - (finish[2] ? 3'd1 : 3'd0);
            always @(posedge clk) begin
                if (!rst_n) begin
                    offered[2]            <= 1'b0;
                    running[2]            <= 1'b0;
                    launch_dma_flags      <= 8'd0;
                    dma_inflight          <= 3'd0;
                    dma_pipe_mode         <= 2'd0;
                    dma_pipe_group        <= 4'd0;
                    offered_dma_pipe_kind <= 2'd0;
                    offered_store_lo      <= 32'd0;
                    offered_store_hi      <= 33'd0;
                    store_slot_valid      <= 4'd0;
                    store_slot_wr         <= 2'd0;
                    store_slot_rd         <= 2'd0;
                    for (integer k = 0; k < 4; k = k + 1) begin
                        store_ddr_lo[k] <= 32'd0;
                        store_ddr_hi[k] <= 33'd0;
                    end
                    count[2]              <= 0;
                    retired[2]            <= 0;
                end else if (start_valid && start_ready) begin
                    count[2]         <= start_count[2*SEQ_W +: SEQ_W];
                    retired[2]       <= 0;
                    launch_dma_flags <= 8'd0;
                    dma_inflight     <= 3'd0;
                    dma_pipe_mode    <= 2'd0;
                    dma_pipe_group   <= 4'd0;
                    store_slot_valid <= 4'd0;
                    store_slot_wr    <= 2'd0;
                    store_slot_rd    <= 2'd0;
                end else begin
                    if (take_head[2]) begin
                        payload[2]            <= head_payload[2*PAYLOAD_W +: PAYLOAD_W];
                        launch_dma_flags      <= {hd_dma_op22, hd_op5_fast_rows, hd_op4_fast_rows, hd_op4_win_en,
                                                  hd_dma_dpb1, hd_dma_indexed, hd_dma_store, hd_dma_op20};
                        read_groups[2]        <= head_read_groups[11:8];
                        write_groups[2]       <= head_write_groups[11:8];
                        offered[2]            <= 1'b1;
                        offered_dma_pipe_kind <= dma_head_pipe_kind;
                        offered_store_lo      <= hd_waw_lo;
                        offered_store_hi      <= hd_store_hi;
                    end
                    if (launch_valid[2] && launch_ready[2]) begin
                        offered[2] <= 1'b0;
                    end
                    if (finish[2]) begin
                        retired[2] <= retired_inc[2];
                        if (dma_pipe_mode != 2'd0) begin
                            store_slot_valid[store_slot_rd] <= 1'b0;
                            store_slot_rd <= store_slot_rd + 2'd1;
                        end
                    end
                    dma_inflight <= next_dma_inflight;
                    running[2]   <= (next_dma_inflight != 3'd0);
                    // Only the validity bit commits. Refresh the unallocated tail
                    // on every offered cycle, even if the last retire resets
                    // both ring pointers while we wait for a grant.
                    if (offered[2] && offered_dma_pipe_kind != 0) begin
                        store_ddr_lo[store_slot_wr] <= offered_store_lo;
                        store_ddr_hi[store_slot_wr] <= offered_store_hi;
`ifndef SYNTHESIS
                        assert (!store_slot_valid[store_slot_wr])
                            else $fatal(1,"DMA offer attempted to overwrite live store interval");
`endif
                    end
                    if (dma_launch_ok) begin
                        dma_pipe_mode  <= offered_dma_pipe_kind;
                        dma_pipe_group <= (offered_dma_pipe_kind == 2'd2) ? read_groups[2] : write_groups[2];
                        if (offered_dma_pipe_kind != 2'd0) begin
                            store_slot_valid[store_slot_wr] <= 1'b1;
                            store_slot_wr                   <= store_slot_wr + 2'd1;
                        end
                    end else if (next_dma_inflight == 3'd0) begin
                        dma_pipe_mode    <= 2'd0;
                        dma_pipe_group   <= 4'd0;
                        store_slot_valid <= 4'd0;
                        store_slot_wr    <= 2'd0;
                        store_slot_rd    <= 2'd0;
                    end
                end
            end
        end
    end
endmodule
