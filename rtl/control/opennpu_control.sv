`timescale 1ns/1ps
module opennpu_control #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter logic [32:0] DDR_LIMIT  = 33'h080000000,
    parameter integer STRIP_LEGACY    = 1,
    parameter integer IMEM_DEPTH      = 256,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input  wire         clk, rst_n,
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_addr,
    input  wire [47:0]  cmd_counts,
    input  wire [10:0]  cmd_physical_beats,
    output wire         owns_port,
    output wire [2:0]   fetch_beats,
    output wire         program_write,
    output wire [127:0] araddr,
    output wire [31:0]  arlen,
    output wire [3:0]   arvalid,
    input  wire [3:0]   arready,
    input  wire [511:0] rdata,
    input  wire [7:0]   rresp,
    input  wire [15:0]  rid,
    input  wire [3:0]   rlast, rvalid,
    output wire [3:0]   rready,
    input  wire [7:0]   read_owner, write_owner,
    output wire [3:0]   read_lease_valid, write_lease_valid,
    output wire [7:0]   read_lease_engine, write_lease_engine,
    input  wire [1:0]   pf_reserve_x,
    output wire         pf_head_valid, pf_admit, pf_invalidate,
    output wire [447:0] pf_head_payload,
    output wire [15:0]  pf_head_seq, pf_launch_seq, pf_epoch,
    output wire [2:0]   launch_valid,
    input  wire [2:0]   launch_ready,
    output wire [1343:0] launch_payload,
    output reg  [4:0]   launch_softmax_check,
    (* DONT_TOUCH = "TRUE" *) output reg [10:0] launch_comp_op,
    output wire [7:0]   launch_dma_flags,
    output wire [11:0]  launch_read_groups, launch_write_groups,
    input  wire [2:0]   complete_valid, complete_error, engine_fatal,
    output wire [2:0]   complete_ready,
    output wire         done_valid, done_error,
    input  wire         done_ready,
    output wire         fatal,
    output wire [2:0]   diag_bad_wait
);
    wire page_valid, page_ready, record_valid, record_ready, seal_valid, seal_ready, seal_error;
    wire [47:0] page_count, start_count;
    wire [511:0] record_data;
    wire start_valid, start_ready;
    wire [2:0] head_valid, head_ready;
    wire [143:0] head_wait;
    wire [1343:0] head_payload;
    wire [11:0] head_read_groups, head_write_groups;
    wire [66:0] head_dma_meta;
    wire batch_done_valid, batch_done_ready, batch_done_error;
    wire fetch_fatal;
    wire [2:0] dispatch_valid, dispatch_ready, launch_cancel, fatal_halt;
    assign fatal = fetch_fatal || (|fatal_halt);
    assign program_write = record_valid && record_ready;
    assign dispatch_ready = launch_cancel | (launch_valid & launch_ready);

    wire [31:0] comp_head_arg[0:11];
    for (genvar word=0; word<12; word=word+1) begin : comp_head_words
        assign comp_head_arg[word] = head_payload[448+32*word+:32];
    end
    wire [4:0] softmax_check;
    generate
        if (STRIP_LEGACY == 0) begin : gen_legacy_sm_precheck
            opennpu_softmax_command_check #(.BANKS(4), .DEPTH(10240)) softmax_precheck (
                .cmd_rows(comp_head_arg[2][15:0]), .cmd_length(comp_head_arg[3][10:0]),
                .cmd_x_base(comp_head_arg[4]), .cmd_mask_base(comp_head_arg[5]), .cmd_y_base(comp_head_arg[6]),
                .cmd_x_stride(comp_head_arg[7]), .cmd_mask_stride(comp_head_arg[8]), .cmd_y_stride(comp_head_arg[9]),
                .cmd_mask_enabled(comp_head_arg[1][2]), .cmd_bf16_output(comp_head_arg[1][1]),
                .cmd_shift(comp_head_arg[1][5:3]), .cmd_ordered_sum(1'b0),
                .cmd_raw_weights(comp_head_arg[1][7]), .cmd_prior_max(comp_head_arg[10]),
                .cmd_resident(comp_head_arg[1][8]), .cmd_init_state(comp_head_arg[11][0]),
                .cmd_accumulate(comp_head_arg[11][1]), .cmd_finalize(comp_head_arg[11][2]),
                .eligible(softmax_check[4]), .check_status(softmax_check[3:0]));
        end else begin : gen_stripped_sm_precheck
            assign softmax_check = 5'd0;
        end
    endgenerate
    always @(posedge clk) begin
        if (!rst_n) launch_softmax_check <= 5'd0;
        else if (head_valid[1] && head_ready[1]) launch_softmax_check <= softmax_check;
    end

    always @(posedge clk) begin
        if (!rst_n) launch_comp_op <= 11'd0;
        else if (head_valid[1] && head_ready[1]) begin
            launch_comp_op <= {comp_head_arg[0] == 32'd21,
                               comp_head_arg[0] == 32'd19,
                               comp_head_arg[0] == 32'd18,
                               comp_head_arg[0] == 32'd16,
                               comp_head_arg[0] == 32'd15,
                               comp_head_arg[0] == 32'd14,
                               comp_head_arg[0] == 32'd13,
                               comp_head_arg[0] == 32'd12,
                               comp_head_arg[0] == 32'd11,
                               comp_head_arg[0] == 32'd6,
                               comp_head_arg[0] == 32'd3};
        end
    end

    opennpu_fetch #(
        .MAX_BURST_BEATS(MAX_BURST_BEATS),
        .DDR_LIMIT(DDR_LIMIT),
        .STRIP_LEGACY(STRIP_LEGACY),
        .IMEM_DEPTH(IMEM_DEPTH),
        .ENABLE_ASIC_EXT(ENABLE_ASIC_EXT)
    ) fetch(
        .clk, .rst_n, .cmd_valid, .cmd_ready, .cmd_addr, .cmd_counts, .cmd_physical_beats,
        .page_valid, .page_ready, .page_count, .record_valid, .record_ready, .record_data,
        .seal_valid, .seal_error, .seal_ready, .owns_port, .fetch_beats_inc(fetch_beats), .fatal(fetch_fatal),
        .araddr, .arlen, .arvalid, .arready, .rdata, .rresp, .rid, .rlast, .rvalid, .rready);
    opennpu_page_control page(
        .clk, .rst_n, .page_valid, .page_ready, .page_count, .record_valid, .record_ready, .record_data,
        .seal_valid, .seal_ready, .seal_error, .start_valid, .start_ready, .start_count,
        .head_valid, .head_ready, .head_wait, .head_payload, .head_read_groups, .head_write_groups, .head_dma_meta,
        .batch_done_valid, .batch_done_ready, .batch_done_error, .done_valid, .done_ready, .done_error);
    opennpu_engine_dispatch #(
        .SEQ_W(16),
        .PAYLOAD_W(448),
        .STRIP_LEGACY(STRIP_LEGACY),
        .ENABLE_ASIC_EXT(ENABLE_ASIC_EXT)
    ) issue (
        .clk, .rst_n, .start_valid, .start_ready, .start_count, .head_valid, .head_ready, .head_wait,
        .head_payload, .head_read_groups, .head_write_groups, .head_dma_meta,
        .pf_reserve_x, .pf_head_valid, .pf_admit, .pf_invalidate,
        .pf_head_payload, .pf_head_seq, .pf_launch_seq, .pf_epoch,
        .launch_valid(dispatch_valid), .launch_ready(dispatch_ready), .launch_cancel,
        .launch_payload, .launch_dma_flags, .launch_read_groups, .launch_write_groups, .complete_valid, .complete_error,
        .engine_fatal, .complete_ready, .done_valid(batch_done_valid), .done_ready(batch_done_ready),
        .done_error(batch_done_error), .fatal_halt, .diag_bad_wait);
    opennpu_engine_grant leases(
        .launch_valid(dispatch_valid & ~launch_cancel), .launch_read_groups, .launch_write_groups,
        .read_owner, .write_owner, .read_lease_valid, .read_lease_engine,
        .write_lease_valid, .write_lease_engine, .launch_granted(launch_valid));
endmodule
