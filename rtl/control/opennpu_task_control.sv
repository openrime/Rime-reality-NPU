`timescale 1ns/1ps
module opennpu_task_control #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter logic [32:0] DDR_LIMIT  = 33'h080000000,
    parameter integer STRIP_LEGACY    = 1,
    parameter integer IMEM_DEPTH      = 256,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input  wire         clk, rst_n, task_valid,
    output wire         task_ready,
    input  wire [31:0]  task_table_address, task_page_count,
    input  wire [15:0]  task_tag,
    output wire         busy, done_valid,
    input  wire         done_ready,
    output wire [15:0]  done_tag, done_status,
    output wire         fatal,
    output wire [31:0]  pages_completed, page_index, program_writes,
    output wire [63:0]  task_cycles, fetch_bytes,
    output wire         owns_port,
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
    output wire [4:0]   launch_softmax_check,
    output wire [10:0]  launch_comp_op,
    output wire [7:0]   launch_dma_flags,
    output wire [11:0]  launch_read_groups, launch_write_groups,
    input  wire [2:0]   complete_valid, complete_error, engine_fatal,
    output wire [2:0]   complete_ready,
    output wire [2:0]   diag_bad_wait
);
    wire child_cmd_valid, child_cmd_ready, child_done_valid, child_done_error, child_done_ready;
    wire child_fatal, child_program_write;
    wire [2:0] child_fetch_beats;
    wire read_owner_child, child_owns_port;
    wire [31:0]  child_cmd_addr, table_araddr;
    wire [127:0] child_araddr;
    wire [47:0]  child_cmd_counts;
    wire [10:0]  child_physical_beats;
    wire [7:0]   table_arlen;
    wire [31:0]  child_arlen;
    wire         table_arvalid, table_rready;
    wire [3:0]   child_arvalid, child_rready;

    assign owns_port = (busy && !read_owner_child) || child_owns_port;
    assign araddr    = read_owner_child ? child_araddr  : {96'd0, table_araddr};
    assign arlen     = read_owner_child ? child_arlen   : {24'd0, table_arlen};
    assign arvalid   = read_owner_child ? child_arvalid : {3'b0, table_arvalid};
    assign rready    = read_owner_child ? child_rready  : {3'b0, table_rready};

    opennpu_task_table #(.MAX_BURST_BEATS(MAX_BURST_BEATS), .DDR_LIMIT(DDR_LIMIT)) task_table (
        .clk, .rst_n, .task_valid, .task_ready, .task_table_address, .task_page_count, .task_tag,
        .busy, .done_valid, .done_ready, .done_tag, .done_status, .fatal,
        .read_owner_child, .pages_completed, .page_index, .program_writes, .task_cycles, .fetch_bytes,
        .child_cmd_valid, .child_cmd_ready, .child_cmd_addr, .child_cmd_counts, .child_physical_beats,
        .child_done_valid, .child_done_ready, .child_done_error, .child_fatal,
        .child_fetch_beats, .child_program_write,
        .araddr(table_araddr), .arlen(table_arlen), .arvalid(table_arvalid),
        .arready(arready[0] && !read_owner_child), .rdata(rdata[127:0]), .rresp(rresp[1:0]),
        .rid(rid[3:0]), .rlast(rlast[0]), .rvalid(rvalid[0] && !read_owner_child), .rready(table_rready));

    opennpu_control #(
        .MAX_BURST_BEATS(MAX_BURST_BEATS),
        .DDR_LIMIT(DDR_LIMIT),
        .STRIP_LEGACY(STRIP_LEGACY),
        .IMEM_DEPTH(IMEM_DEPTH),
        .ENABLE_ASIC_EXT(ENABLE_ASIC_EXT)
    ) control (
        .clk, .rst_n, .cmd_valid(child_cmd_valid), .cmd_ready(child_cmd_ready),
        .cmd_addr(child_cmd_addr), .cmd_counts(child_cmd_counts), .cmd_physical_beats(child_physical_beats),
        .owns_port(child_owns_port), .fetch_beats(child_fetch_beats), .program_write(child_program_write),
        .araddr(child_araddr), .arlen(child_arlen), .arvalid(child_arvalid),
        .arready(arready & {4{read_owner_child}}), .rdata, .rresp, .rid, .rlast,
        .rvalid(rvalid & {4{read_owner_child}}), .rready(child_rready),
        .read_owner, .write_owner, .read_lease_valid, .write_lease_valid,
        .pf_reserve_x, .pf_head_valid, .pf_admit, .pf_invalidate,
        .pf_head_payload, .pf_head_seq, .pf_launch_seq, .pf_epoch,
        .read_lease_engine, .write_lease_engine, .launch_valid, .launch_ready,
        .launch_payload, .launch_softmax_check, .launch_comp_op, .launch_dma_flags, .launch_read_groups, .launch_write_groups,
        .complete_valid, .complete_error, .engine_fatal, .complete_ready,
        .done_valid(child_done_valid), .done_error(child_done_error), .done_ready(child_done_ready),
        .fatal(child_fatal), .diag_bad_wait);
endmodule
