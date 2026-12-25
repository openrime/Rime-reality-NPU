`timescale 1ns/1ps
module opennpu_vpu_sram_bridge #(
    parameter integer DEPTH      = 10240,
    parameter integer IMEM_DEPTH = 256
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         task_start          = 1'b0, // accepted top-level task_start pulse
    // OP21 Command Interface (Engine.COMP slot)
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_flags,          // w[1]: OP21 flags[23:0] ([23]=allow_nonfinite)
    input  wire [7:0]   cmd_start_pc,       // w[2][7:0]
    input  wire [8:0]   cmd_num_words = 9'(IMEM_DEPTH), // w[2][24:16] H3: PC segment length bound
    input  wire         cmd_imem_hash_ok,
    input  wire [15:0]  cmd_rows,           // w[4][31:16]
    input  wire [15:0]  cmd_cols,           // w[4][15:0]
    input  wire [31:0]  cmd_agu0_byte,      // w[5]
    input  wire [31:0]  cmd_agu1_byte,      // w[6]
    input  wire [31:0]  cmd_agu2_byte,      // w[7]
    input  wire [31:0]  cmd_out_byte,       // w[8]
    input  wire [15:0]  cmd_in_stride_b,    // w[9][31:16]
    input  wire [15:0]  cmd_out_stride_b,   // w[9][15:0]
    input  wire [31:0]  cmd_scalar0,        // w[10]
    input  wire [31:0]  cmd_scalar1,        // w[11]
    output wire         done_valid,
    input  wire         done_ready,
    output wire [3:0]   done_status,
    // Private IMEM write port (from OP20 loader)
    input  wire         imem_wr_en,
    input  wire [7:0]   imem_wr_addr,
    input  wire [63:0]  imem_wr_data,
    // Performance / overlap observability
    output wire         vpu_busy,
    output wire         vpu_math_fire,
    output wire [31:0]  vpu_cycle_count,
    output wire [31:0]  vpu_inst_count,
    output wire [31:0]  vpu_dual_issue_count,
    output wire [31:0]  vpu_lvt_dual_wb_count,
    // 4-Bank 128-bit X0/X1 COMP-A Read Port
    output wire [3:0]   rd_valid,
    input  wire [3:0]   rd_ready,
    output wire [55:0]  rd_addr,
    input  wire [3:0]   rsp_valid,
    output reg  [3:0]   rsp_ready,
    input  wire [511:0] rsp_data,
    // 4-Bank 128-bit X0/X1 COMP-B Read Port (VSTREAM 2-VLD II=1!)
    output wire [3:0]   rd1_valid,
    input  wire [3:0]   rd1_ready,
    output wire [55:0]  rd1_addr,
    input  wire [3:0]   rsp1_valid,
    output reg  [3:0]   rsp1_ready,
    input  wire [511:0] rsp1_data,
    // 4-Bank 128-bit X0/X1 COMP Write Port
    output wire [3:0]   wr_valid,
    input  wire [3:0]   wr_ready,
    output wire [55:0]  wr_addr,
    output wire [511:0] wr_data,
    output wire [63:0]  wr_strb
);
    // Internal VPU <-> Bridge wires (Port A, Port B, Write)
    wire        vpu_rd_valid, vpu_rd_ready, vpu_rd_bf16, vpu_rd_single;
    wire [15:0] vpu_rd_addr;
    wire        vpu_rsp_valid;
    wire [255:0] vpu_rsp_data;

    wire        vpu_rd1_valid, vpu_rd1_ready, vpu_rd1_single;
    wire [15:0] vpu_rd1_addr;
    wire        vpu_rsp1_valid;
    wire [255:0] vpu_rsp1_data;

    wire        vpu_wr_valid, vpu_wr_ready;
    wire [15:0] vpu_wr_addr;
    wire [255:0] vpu_wr_data;
    wire [31:0] vpu_wr_strb;

    localparam [16:0] WORDS      = 17'(4 * DEPTH);
    localparam [31:0] SRAM_BYTES = 32'(64 * DEPTH);
    reg         hash_err_pending;
    reg         base_oob_pending;
    reg         oob_err_r;
    wire        vpu_start_ready, vpu_done_valid, vpu_fault_error, vpu_nan_inf_error;
    wire        cmd_err_pending = hash_err_pending || base_oob_pending;
    wire        cmd_base_oob    = cmd_flags[5] && (
                                  (cmd_agu0_byte >= SRAM_BYTES) || (cmd_agu1_byte >= SRAM_BYTES) ||
                                  (cmd_agu2_byte >= SRAM_BYTES) || (cmd_out_byte  >= SRAM_BYTES));
    wire        vpu_cmd_accept  = cmd_valid && vpu_start_ready && !cmd_err_pending && !task_start;
    assign cmd_ready   = vpu_start_ready && !cmd_err_pending && !task_start;
    assign done_status = hash_err_pending                ? 4'hE :
                         (base_oob_pending || oob_err_r) ? 4'hD :
                         vpu_fault_error                 ? 4'hF :
                         vpu_nan_inf_error               ? 4'hC : 4'd0;

    // -------------------------------------------------------------------------
    // Port A (COMP-A): 8-entry in-order read tracker FIFO (with runtime OOB guard!)
    // -------------------------------------------------------------------------
    reg  [3:0] rd_q_cnt;
    // occupancy (including skid and return stages) qualifies completion.
    reg rd_issued, rd1_issued, rd_idle, rd1_idle;
    reg  [2:0] rd_q_head, rd_q_tail;
    reg        rd_q_single [0:7];
    reg        rd_q_oob    [0:7];
    reg  [1:0] rd_q_b0     [0:7];
    reg  [1:0] rd_q_b1     [0:7];

    // DEPTH is the per-bank row count. Compare the last legal start
    // instead of checking a wrapped 16-bit end address.
    function automatic bad_word(input [15:0] addr, input single_word);
        bad_word = single_word ? ({1'b0,addr} >= WORDS) :
                                 ({1'b0,addr} >= WORDS - 17'd1);
    endfunction
    function automatic [3:0] bank_mask(input [1:0] bank, input single_word, input oob);
        reg [3:0] first;
        begin
            first = 4'b0001 << bank;
            bank_mask = oob ? 4'b0 : (first | (single_word ? 4'b0 : {first[2:0],first[3]}));
        end
    endfunction
    function automatic [55:0] bank_rows(input [15:0] addr);
        reg [13:0] row;
        begin
            row = addr[15:2];
            bank_rows = {{3{row}}, row + {13'd0, &addr[1:0]}};
        end
    endfunction

    // Reserve tracker credit at upstream acceptance, not SRAM grant.
    // Admitted = skid occupancy + issued but unreturned, bounded by eight.
    wire r_oob_d = bad_word(vpu_rd_addr, vpu_rd_single);
    wire [3:0] r_mask = bank_mask(vpu_rd_addr[1:0], vpu_rd_single, r_oob_d);
    wire rd_fire, rd_push, rd_empty;
    reg [3:0] rd_flight;
    opennpu_request_skid #(.WIDTH(56)) rd_req_skid (
        .clk, .rst_n, .credit(!rd_flight[3]),
        .i_valid(vpu_rd_valid), .i_ready(vpu_rd_ready), .i_mask(r_mask),
        .i_payload(bank_rows(vpu_rd_addr)),
        .o_valid(rd_valid), .o_ready(rd_ready),
        .o_payload(rd_addr),
        .push(rd_push), .pop(rd_fire), .empty(rd_empty)
    );

    wire       h_single = rd_q_single[rd_q_head];
    wire       h_oob    = rd_q_oob[rd_q_head];
    wire [1:0] h_b0     = rd_q_b0[rd_q_head];
    wire [1:0] h_b1     = rd_q_b1[rd_q_head];
    wire       rsp_have = rd_issued && (h_oob ? 1'b1 : (h_single ? rsp_valid[h_b0] : (rsp_valid[h_b0] && rsp_valid[h_b1])));

    // S3-B Cut B1a: 1-cycle registered SRAM response boundary (u_vpu consumes unconditionally; 0 comb path from rsp_valid/rsp_data!)
    wire [255:0] rsp_mux_data = h_oob    ? 256'd0 :
                                h_single ? {128'd0, rsp_data[128*h_b0+:128]}
                                         : {rsp_data[128*h_b1+:128], rsp_data[128*h_b0+:128]};
    reg          rsp_pipe_v;
    reg  [255:0] rsp_pipe_d;
    assign vpu_rsp_valid = rsp_pipe_v;
    assign vpu_rsp_data  = rsp_pipe_d;

    always @* begin
        rsp_ready = 4'd0;
        if (rsp_have && !h_oob) begin
            rsp_ready[h_b0] = 1'b1;
            if (!h_single) rsp_ready[h_b1] = 1'b1;
        end
    end

    // -------------------------------------------------------------------------
    // Port B (COMP-B): 8-entry in-order read tracker FIFO (with runtime OOB guard!)
    // -------------------------------------------------------------------------
    reg  [3:0] rd1_q_cnt;
    reg  [2:0] rd1_q_head, rd1_q_tail;
    reg        rd1_q_single [0:7];
    reg        rd1_q_oob    [0:7];
    reg  [1:0] rd1_q_b0     [0:7];
    reg  [1:0] rd1_q_b1     [0:7];

    // Reserve tracker credit at upstream acceptance, not SRAM grant.
    // Admitted = skid occupancy + issued but unreturned, bounded by eight.
    wire r1_oob_d = bad_word(vpu_rd1_addr, vpu_rd1_single);
    wire [3:0] r1_mask = bank_mask(vpu_rd1_addr[1:0], vpu_rd1_single, r1_oob_d);
    wire rd1_fire, rd1_push, rd1_empty;
    reg [3:0] rd1_flight;
    opennpu_request_skid #(.WIDTH(56)) rd1_req_skid (
        .clk, .rst_n, .credit(!rd1_flight[3]),
        .i_valid(vpu_rd1_valid), .i_ready(vpu_rd1_ready), .i_mask(r1_mask),
        .i_payload(bank_rows(vpu_rd1_addr)),
        .o_valid(rd1_valid), .o_ready(rd1_ready),
        .o_payload(rd1_addr),
        .push(rd1_push), .pop(rd1_fire), .empty(rd1_empty)
    );

    wire       h1_single = rd1_q_single[rd1_q_head];
    wire       h1_oob    = rd1_q_oob[rd1_q_head];
    wire [1:0] h1_b0     = rd1_q_b0[rd1_q_head];
    wire [1:0] h1_b1     = rd1_q_b1[rd1_q_head];
    wire       rsp1_have = rd1_issued && (h1_oob ? 1'b1 : (h1_single ? rsp1_valid[h1_b0] : (rsp1_valid[h1_b0] && rsp1_valid[h1_b1])));

    // S3-B Cut B1a (Port B): 1-cycle registered SRAM response boundary
    wire [255:0] rsp1_mux_data = h1_oob    ? 256'd0 :
                                 h1_single ? {128'd0, rsp1_data[128*h1_b0+:128]}
                                           : {rsp1_data[128*h1_b1+:128], rsp1_data[128*h1_b0+:128]};
    reg          rsp1_pipe_v;
    reg  [255:0] rsp1_pipe_d;
    assign vpu_rsp1_valid = rsp1_pipe_v;
    assign vpu_rsp1_data  = rsp1_pipe_d;

    always @* begin
        rsp1_ready = 4'd0;
        if (rsp1_have && !h1_oob) begin
            rsp1_ready[h1_b0] = 1'b1;
            if (!h1_single) rsp1_ready[h1_b1] = 1'b1;
        end
    end

    // One/two-bank write. Only the parity bit is required to rotate
    // the two registered halves. Disabled lanes have zero byte strobes.
    wire wr_is_single = !(|vpu_wr_strb[31:16]);
    wire w_oob_d = bad_word(vpu_wr_addr, wr_is_single);
    wire [3:0] w_mask = bank_mask(vpu_wr_addr[1:0], wr_is_single, w_oob_d);
    wire w_odd, wr_empty, wr_push, wr_fire;
    wire [255:0] w_data;
    wire [31:0] w_strb;
    opennpu_request_skid #(.WIDTH(345)) wr_req_skid (
        .clk, .rst_n, .credit(1'b1),
        .i_valid(vpu_wr_valid), .i_ready(vpu_wr_ready), .i_mask(w_mask),
        .i_payload({vpu_wr_addr[0],bank_rows(vpu_wr_addr),vpu_wr_data,vpu_wr_strb}),
        .o_valid(wr_valid), .o_ready(wr_ready),
        .o_payload({w_odd,wr_addr,w_data,w_strb}),
        .push(wr_push), .pop(wr_fire), .empty(wr_empty)
    );
    for (genvar b=0; b<4; b++) begin : steer_write
        wire use_hi = w_odd ^ b[0];
        assign wr_data[b*128+:128] = use_hi ? w_data[255:128] : w_data[127:0];
        assign wr_strb[b*16+:16] = wr_valid[b] ? (use_hi ? w_strb[31:16] : w_strb[15:0]) : 16'd0;
    end

    // Registered 1-bit perf-counter output (cuts 13-level sm_exp -> vpu_math_fire data_out path -> 0 levels!)
    wire vpu_math_fire_raw;
    reg  vpu_math_fire_q;
    assign vpu_math_fire = vpu_math_fire_q;

    always @(posedge clk) begin
        if (!rst_n) begin
            rd_flight <= 0;
            rd1_flight <= 0;
            rd_idle <= 1'b1;
            rd1_idle <= 1'b1;
            rd_issued <= 1'b0;
            rd1_issued <= 1'b0;
            rsp_pipe_v <= 1'b0;
            rsp1_pipe_v <= 1'b0;
            vpu_math_fire_q <= 1'b0;
        end else begin
            rd_flight <= rd_flight + 4'(rd_push) - 4'(rsp_pipe_v);
            rd1_flight <= rd1_flight + 4'(rd1_push) - 4'(rsp1_pipe_v);
            // Return consumes one existing token. A simultaneous new
            // reservation always keeps flight nonempty. Bit 3 is full.
            rd_idle  <= !rd_push  && (rd_flight  == 4'(rsp_pipe_v));
            rd1_idle <= !rd1_push && (rd1_flight == 4'(rsp1_pipe_v));
            rd_issued  <= rd_fire  || (|rd_q_cnt[3:1])  || (rd_q_cnt[0]  && !rsp_have);
            rd1_issued <= rd1_fire || (|rd1_q_cnt[3:1]) || (rd1_q_cnt[0] && !rsp1_have);
            rsp_pipe_v <= rsp_have;
            rsp1_pipe_v <= rsp1_have;
            vpu_math_fire_q <= vpu_math_fire_raw;
        end
    end

    // Reset-free, CE-free 256-bit data pipeline flops (qualified by rsp_pipe_v / rsp1_pipe_v):
    // decouples rsp_valid[3:0] from 512 data-flop /R & /CE pins for 0-CW >=175 MHz OOC closure!
    always @(posedge clk) begin
        rsp_pipe_d  <= rsp_mux_data;
        rsp1_pipe_d <= rsp1_mux_data;
    end

    // Do not ACK the core or clear error-pending before all skids, trackers & response pipes are empty.
    wire rd_all_empty = rd_idle && rd1_idle && wr_empty;

    always @(posedge clk) begin
        if (!rst_n) begin
            hash_err_pending <= 1'b0;
            base_oob_pending <= 1'b0;
            oob_err_r        <= 1'b0;
            rd_q_cnt  <= 4'd0; rd_q_head  <= 3'd0; rd_q_tail  <= 3'd0;
            rd1_q_cnt <= 4'd0; rd1_q_head <= 3'd0; rd1_q_tail <= 3'd0;
            for (integer i = 0; i < 8; i = i + 1) begin
                rd_q_single[i]  <= 1'b0; rd_q_oob[i]  <= 1'b0; rd_q_b0[i]  <= 2'd0; rd_q_b1[i]  <= 2'd0;
                rd1_q_single[i] <= 1'b0; rd1_q_oob[i] <= 1'b0; rd1_q_b0[i] <= 2'd0; rd1_q_b1[i] <= 2'd0;
            end
        end else begin
            if (vpu_cmd_accept && !cmd_imem_hash_ok)
                hash_err_pending <= 1'b1;
            else if (hash_err_pending && done_ready && rd_all_empty)
                hash_err_pending <= 1'b0;

            if (vpu_cmd_accept && cmd_imem_hash_ok && cmd_base_oob)
                base_oob_pending <= 1'b1;
            else if (base_oob_pending && done_ready && rd_all_empty)
                base_oob_pending <= 1'b0;

            if (vpu_cmd_accept && cmd_imem_hash_ok && !cmd_base_oob)
                oob_err_r <= 1'b0;
            else if ((rd_push && r_oob_d) || (rd1_push && r1_oob_d) || (wr_push && w_oob_d))
                oob_err_r <= 1'b1;

            // Port A tracker
            // Prewrite metadata on reservation. Only grants increment
            // q_cnt, so a queued OOB token cannot respond ahead of time.
            if (rd_push) begin
                rd_q_single[rd_q_tail] <= vpu_rd_single;
                rd_q_oob[rd_q_tail]    <= r_oob_d;
                rd_q_b0[rd_q_tail]     <= vpu_rd_addr[1:0];
                rd_q_b1[rd_q_tail]     <= vpu_rd_addr[1:0] + 2'd1;
                rd_q_tail              <= rd_q_tail + 3'd1;
            end
            if (rsp_have) rd_q_head <= rd_q_head + 3'd1;
            case ({rd_fire, rsp_have})
                2'b10: rd_q_cnt <= rd_q_cnt + 4'd1;
                2'b01: rd_q_cnt <= rd_q_cnt - 4'd1;
                default: ;
            endcase

            // Port B tracker
            // Prewrite metadata on reservation. Only grants increment
            // q_cnt, so a queued OOB token cannot respond ahead of time.
            if (rd1_push) begin
                rd1_q_single[rd1_q_tail] <= vpu_rd1_single;
                rd1_q_oob[rd1_q_tail]    <= r1_oob_d;
                rd1_q_b0[rd1_q_tail]     <= vpu_rd1_addr[1:0];
                rd1_q_b1[rd1_q_tail]     <= vpu_rd1_addr[1:0] + 2'd1;
                rd1_q_tail               <= rd1_q_tail + 3'd1;
            end
            if (rsp1_have) rd1_q_head <= rd1_q_head + 3'd1;
            case ({rd1_fire, rsp1_have})
                2'b10: rd1_q_cnt <= rd1_q_cnt + 4'd1;
                2'b01: rd1_q_cnt <= rd1_q_cnt - 4'd1;
                default: ;
            endcase
        end
    end

    assign done_valid = (cmd_err_pending || vpu_done_valid) && rd_all_empty;
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        assert (rd_flight <= 8 && rd1_flight <= 8);
        assert (rd_issued == (rd_q_cnt != 0) && rd1_issued == (rd1_q_cnt != 0));
        assert (rd_idle == (rd_empty && (rd_q_cnt == 0) && !rsp_pipe_v));
        assert (rd1_idle == (rd1_empty && (rd1_q_cnt == 0) && !rsp1_pipe_v));
        assert (rd_flight == rd_q_cnt + 4'(rd_req_skid.has) + 4'(rd_req_skid.full) + 4'(rsp_pipe_v));
        assert (rd1_flight == rd1_q_cnt + 4'(rd1_req_skid.has) + 4'(rd1_req_skid.full) + 4'(rsp1_pipe_v));
        assert (!(rd_fire && rd_q_cnt[3]) && !(rd1_fire && rd1_q_cnt[3]));
        assert (!wr_fire || !wr_empty);
        if (done_valid || vpu_cmd_accept)
            assert (rd_all_empty && !rd_push && !rd1_push && !wr_push);
    end
`endif

    wire [31:0] core_cycle_count, core_inst_count, core_dual_issue_count, core_lvt_dual_wb_count;
    assign vpu_cycle_count       = cmd_err_pending ? 32'd0 : core_cycle_count;
    assign vpu_inst_count        = cmd_err_pending ? 32'd0 : core_inst_count;
    assign vpu_dual_issue_count  = cmd_err_pending ? 32'd0 : core_dual_issue_count;
    assign vpu_lvt_dual_wb_count = cmd_err_pending ? 32'd0 : core_lvt_dual_wb_count;

    // Core v10 8-Lane Programmable SIMD VPU (2-Wide MEM||ALU + VSTREAM II=1 Chaining + VI2F/VF2I/VST.i8)
    opennpu_vpu_8lane #(.ADDR_W(16), .IMEM_DEPTH(IMEM_DEPTH), .ROWBUF_DEPTH(512)) u_vpu (
        .clk, .rst_n, .task_start,
        .imem_wr_en, .imem_wr_addr, .imem_wr_data,
        .start_valid(vpu_cmd_accept && cmd_imem_hash_ok && !cmd_base_oob), .start_ready(vpu_start_ready), .start_pc(cmd_start_pc),
        .cfg_override_dims(cmd_flags[4]),
        .cfg_override_agu(cmd_flags[5]),
        .cfg_override_scalars(cmd_flags[6]),
        .cfg_bf16_in(cmd_flags[2]),
        .cfg_bf16_out(cmd_flags[3]),
        .cfg_in1_bcast_row(cmd_flags[15]),
        .cfg_in2_bcast_row(cmd_flags[16]),
        .cfg_use_inst_dtype(cmd_flags[17]),
        .cfg_in1_use_out_stride(cmd_flags[18]),
        .cfg_in2_use_out_stride(cmd_flags[19]),
        .cfg_in1_u8_mask(cmd_flags[20]),
        .cfg_i8_in(cmd_flags[21]),
        .cfg_i8_out(cmd_flags[22]),
        .cfg_allow_nonfinite(cmd_flags[23]),
        .cfg_seg_words(cmd_num_words),
        .cfg_rows(cmd_rows),
        .cfg_cols(cmd_cols),
        .cfg_agu0_base(cmd_agu0_byte[19:4]),
        .cfg_agu1_base(cmd_agu1_byte[19:4]),
        .cfg_agu2_base(cmd_agu2_byte[19:4]),
        .cfg_agu3_base(cmd_out_byte[19:4]),
        .cfg_in_stride_w({4'd0, cmd_in_stride_b[15:4]}),
        .cfg_out_stride_w({4'd0, cmd_out_stride_b[15:4]}),
        .cfg_srf0(cmd_scalar0),
        .cfg_srf1(cmd_scalar1),
        .busy(vpu_busy),
        .done_valid(vpu_done_valid),
        .done_ready(!cmd_err_pending && done_ready && rd_all_empty),
        .fault_error(vpu_fault_error),
        .nan_inf_sticky(vpu_nan_inf_error),
        .cycle_count(core_cycle_count),
        .inst_count(core_inst_count),
        .dual_issue_count(core_dual_issue_count),
        .lvt_dual_wb_count(core_lvt_dual_wb_count),
        .math_fire(vpu_math_fire_raw),
        .mem_rd_valid(vpu_rd_valid),
        .mem_rd_ready(vpu_rd_ready),
        .mem_rd_bf16(vpu_rd_bf16),
        .mem_rd_single_bank(vpu_rd_single),
        .mem_rd_addr(vpu_rd_addr),
        .mem_rsp_valid(vpu_rsp_valid),
        .mem_rsp_data(vpu_rsp_data),
        .mem_rd1_valid(vpu_rd1_valid),
        .mem_rd1_ready(vpu_rd1_ready),
        .mem_rd1_single_bank(vpu_rd1_single),
        .mem_rd1_addr(vpu_rd1_addr),
        .mem_rsp1_valid(vpu_rsp1_valid),
        .mem_rsp1_data(vpu_rsp1_data),
        .mem_wr_valid(vpu_wr_valid),
        .mem_wr_ready(vpu_wr_ready),
        .mem_wr_drained(wr_empty),
        .mem_wr_addr(vpu_wr_addr),
        .mem_wr_data(vpu_wr_data),
        .mem_wr_strb(vpu_wr_strb)
    );
endmodule

// Two-entry, registered-output elastic queue. The spare slot absorbs
// the beat already accepted on the first cycle of downstream stall.
// A zero mask is a local OOB token. Never emit a bank transaction for it.
module opennpu_request_skid #(
    parameter integer WIDTH = 60
) (
    input wire clk, rst_n, credit,
    input wire i_valid,
    output wire i_ready,
    input wire [3:0] i_mask,
    input wire [WIDTH-1:0] i_payload,
    output reg [3:0] o_valid,
    input wire [3:0] o_ready,
    output reg [WIDTH-1:0] o_payload,
    output wire push, pop, empty
);
    reg has, full;
    reg [3:0] spare_mask;
    reg [WIDTH-1:0] spare;
    wire [3:0] pending = o_valid & ~o_ready;
    assign empty = !has;
    assign i_ready = rst_n && !full && credit;
    assign push = i_valid && i_ready;
    assign pop = has && !(|pending);

    always @(posedge clk) begin
        if (!rst_n) begin
            has <= 1'b0;
            full <= 1'b0;
            o_valid <= 4'b0;
        end else if (!has || pop) begin
            has <= full || push;
            full <= 1'b0;
            o_valid <= full ? spare_mask : (push ? i_mask : 4'b0);
            if (full || push)
                o_payload <= full ? spare : i_payload;
        end else begin
            // COMP normally grants complete vectors. If a bank accepts
            // early, keep only unserved lanes asserted until the last grant.
            o_valid <= pending;
            if (push) begin
                full <= 1'b1;
                spare_mask <= i_mask;
                spare <= i_payload;
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        assert (!full || has);
        assert (has || !(|o_valid));
    end
`endif
endmodule
