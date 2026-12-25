`timescale 1ns/1ps
module opennpu_burst_load #(
    parameter integer N_PORTS             = 6,
    parameter integer SUBBANKS            = 8,
    parameter integer DEPTH               = 10240,
    parameter integer MAX_BURST_BEATS     = 128,
    parameter logic [32:0] DDR_LIMIT      = 33'h080000000,
    parameter bit ENABLE_DPB1             = 0,
    parameter bit ENABLE_HP0              = 0,
    parameter bit TRUST_WRAPPER_BOUNDS    = 0,
    localparam integer ROW_W              = $clog2(DEPTH),
    localparam integer SROW_W             = ROW_W - 1
) (
    input  wire                        clk, rst_n,
    input  wire                        task_start,
    input  wire                        start_valid,
    output wire                        start_ready,
    input  wire [31:0]                 src_byte, dst_byte, byte_count,
    input  wire [15:0]                 cmd_rows,
    input  wire [19:0]                 ddr_pitch, sram_pitch,
    output wire                        done_valid,
    input  wire                        done_ready,
    output wire                        done_error,
    output wire                        fatal,
    output wire [N_PORTS*32-1:0]       araddr,
    output wire [N_PORTS*8-1:0]        arlen,
    output wire [N_PORTS*3-1:0]        arsize,
    output wire [N_PORTS*2-1:0]        arburst,
    output wire [N_PORTS*4-1:0]        arid,
    output wire [N_PORTS-1:0]          arlock,
    output wire [N_PORTS*4-1:0]        arcache,
    output wire [N_PORTS*3-1:0]        arprot,
    output wire [N_PORTS*4-1:0]        arqos,
    output wire [N_PORTS-1:0]          arvalid,
    input  wire [N_PORTS-1:0]          arready,
    input  wire [N_PORTS*128-1:0]      rdata,
    input  wire [N_PORTS*2-1:0]        rresp,
    input  wire [N_PORTS*4-1:0]        rid,
    input  wire [N_PORTS-1:0]          rlast, rvalid,
    output wire [N_PORTS-1:0]          rready,
    output wire [SUBBANKS-1:0]         wr_valid,
    input  wire [SUBBANKS-1:0]         wr_ready,
    output wire [SUBBANKS*SROW_W-1:0]  wr_addr,
    output wire [SUBBANKS*128-1:0]     wr_data,
    input  wire                        dpb1, single_port,
    input  wire [31:0]                 wire_bytes, left_bytes,
    input  wire [15:0]                 left_packets,
    input  wire                        dpb1_4way,
    input  wire [127:0]                dpb1_q_bytes,
    input  wire [63:0]                 dpb1_q_packets,
    // v8 Pillar B: 4D Sliding-Window / Conv2D Zero-Pad / Coalesced Patch-Embedding DMA
    input  wire                        win_en,
    input  wire                        win_coalesce,
    input  wire                        win_pad_en,
    input  wire [15:0]                 win_out_w,
    input  wire [19:0]                 win_ox_ddr, win_ox_sram,
    input  wire [15:0]                 win_out_h, win_in_h,
    input  wire [19:0]                 win_oy_ddr, win_oy_sram,
    input  wire [7:0]                  win_stride_h,
    input  wire [3:0]                  win_pad_top,
    input  wire [31:0]                 win_pad_cfg
);
    generate
        if (ENABLE_DPB1 != 0) begin : g_unsupported_dpb1
            UNSUPPORTED_ENABLE_DPB1_ON_opennpu_6PORT_DMA u_err_dpb1();
        end
    endgenerate

    localparam [1:0] S_IDLE = 2'd0, S_ERR_DONE = 2'd1, S_SEQ_ISSUE = 2'd2, S_SEQ_WAIT = 2'd3;
    localparam logic [32:0] SRAM_BYTES = 33'(4) * 33'(DEPTH) * 16;

    reg [1:0]   state;
    reg         seq_err_r, seq_single_r;
    reg [31:0]  seq_src_r, seq_dst_r, seq_bytes_r;
    reg [15:0]  seq_rows_rem_r;
    reg [19:0]  seq_ddr_pitch_r, seq_sram_pitch_r;
    reg         seq_done_r;

    wire [15:0] eff_rows_in = (cmd_rows == 16'd0) ? 16'd1 : cmd_rows;
    wire [15:0] eff_rows_m1 = (eff_rows_in > 16'd1) ? (eff_rows_in - 16'd1) : 16'd0;

    wire bad_command;
    generate
        if (TRUST_WRAPPER_BOUNDS && !ENABLE_DPB1) begin : g_trust_bounds
            assign bad_command = 1'b0;
        end else begin : g_check_bounds
            wire [35:0] row_ddr_span  = eff_rows_m1 * ddr_pitch;
            wire [35:0] row_sram_span = eff_rows_m1 * sram_pitch;
            wire [36:0] source_end = {5'b0, src_byte} + {1'b0, row_ddr_span} + {5'b0, byte_count};
            wire [36:0] dest_end   = {5'b0, dst_byte} + {1'b0, row_sram_span} + {5'b0, byte_count};
            wire bad_pitch_align   = (eff_rows_in > 16'd1) && (|(ddr_pitch[3:0] | sram_pitch[3:0]));
            assign bad_command = !win_en && (byte_count == 32'd0 || (|(src_byte[3:0] | dst_byte[3:0] | byte_count[3:0])) ||
                                 bad_pitch_align || source_end > {4'b0, DDR_LIMIT} ||
                                 dest_end > {4'b0, SRAM_BYTES});
        end
    endgenerate

    wire compressed_cmd   = 1'b0;
    wire reject_cmd       = dpb1 || (!win_en && bad_command);
    wire use_win_path     = win_en && !dpb1;
    wire use_single_port  = ENABLE_HP0 && single_port;
    wire need_seq_rows    = !use_win_path && !reject_cmd && (eff_rows_in > 16'd1) &&
                            (use_single_port || ({12'd0, sram_pitch} < byte_count));
    wire use_fast_direct  = !use_win_path && !reject_cmd && !need_seq_rows;

    wire        win_ready, win_done, win_error, win_busy;
    wire        uop_valid, uop_ready, uop_coalesce, uop_zero_fill;
    wire [31:0] uop_src_byte, uop_dst_byte, uop_byte_count;
    wire [15:0] uop_rows;
    wire [19:0] uop_ddr_pitch, uop_sram_pitch;
    wire [11:0] uop_patch_words;
    wire [ROW_W+1:0] uop_patch_sram_step;
    wire        uop_done_ready;

    wire        fast_ready, fast_done, fast_error, fast_busy, fast_fatal;
    wire        aux_busy = (state != S_IDLE) || seq_done_r;
    wire        seq_active = (state == S_SEQ_ISSUE) || (state == S_SEQ_WAIT) || seq_done_r;

    // Expose aggregate busy for shell quiescence assertions
    wire busy = fast_busy || win_busy || aux_busy;

    wire win_cmd_valid_int = start_valid && !task_start && use_win_path && !aux_busy && !fast_busy;
    opennpu_window_ctrl #(.ROW_W(ROW_W)) win_ctrl (
        .clk, .rst_n,
        .win_valid(win_cmd_valid_int),
        .win_ready(win_ready),
        .win_coalesce, .win_pad_en,
        .win_src_byte(src_byte), .win_dst_byte(dst_byte), .win_strip_bytes(byte_count),
        .win_kh(cmd_rows), .win_out_w,
        .win_ky_ddr(ddr_pitch), .win_ky_sram(sram_pitch),
        .win_ox_ddr, .win_ox_sram,
        .win_out_h, .win_in_h,
        .win_oy_ddr, .win_stride_h, .win_pad_top, .win_oy_sram,
        .win_pad_cfg,
        .win_done_valid(win_done), .win_done_ready(done_ready && !aux_busy),
        .win_done_error(win_error), .win_busy(win_busy),
        .uop_valid, .uop_ready(fast_ready),
        .uop_src_byte, .uop_dst_byte, .uop_byte_count, .uop_rows,
        .uop_ddr_pitch, .uop_sram_pitch,
        .uop_coalesce, .uop_patch_words, .uop_patch_sram_step, .uop_zero_fill,
        .uop_done_valid(win_busy && fast_done), .uop_done_ready(uop_done_ready),
        .uop_done_error(fast_error)
    );

    wire        fp_cmd_valid  = win_busy ? uop_valid :
                                (state == S_SEQ_ISSUE) ? 1'b1 :
                                (start_valid && !task_start && !aux_busy && use_fast_direct);
    wire [31:0] fp_src_byte   = win_busy ? uop_src_byte :
                                (state == S_SEQ_ISSUE) ? seq_src_r : src_byte;
    wire [31:0] fp_dst_byte   = win_busy ? uop_dst_byte :
                                (state == S_SEQ_ISSUE) ? seq_dst_r : dst_byte;
    wire [31:0] fp_byte_count = win_busy ? uop_byte_count :
                                (state == S_SEQ_ISSUE) ? seq_bytes_r : byte_count;
    wire [15:0] fp_cmd_rows   = win_busy ? uop_rows :
                                (state == S_SEQ_ISSUE) ? 16'd1 : cmd_rows;
    wire [19:0] fp_ddr_pitch  = win_busy ? uop_ddr_pitch :
                                (state == S_SEQ_ISSUE) ? 20'd0 : ddr_pitch;
    wire [19:0] fp_sram_pitch = win_busy ? uop_sram_pitch :
                                (state == S_SEQ_ISSUE) ? 20'd0 : sram_pitch;
    wire        fp_single_p   = win_busy ? 1'b0 :
                                (state == S_SEQ_ISSUE) ? seq_single_r : use_single_port;
    wire        fp_done_ready = win_busy ? uop_done_ready :
                                (state == S_SEQ_WAIT) ? 1'b1 :
                                (done_ready && !aux_busy);

    // Direct-wired 6-port fast_pipe -> ZERO redundant leg_p0_reader & ZERO 1024-bit output mux!
    opennpu_strided_load #(
        .N_PORTS(N_PORTS), .SUBBANKS(SUBBANKS), .DEPTH(DEPTH),
        .MAX_BURST_BEATS(MAX_BURST_BEATS), .MAX_OUTSTANDING(8)
    ) fast_pipe (
        .clk, .rst_n, .task_start,
        .cmd_valid(fp_cmd_valid),
        .cmd_ready(fast_ready),
        .src_byte(fp_src_byte),
        .dst_byte(fp_dst_byte),
        .byte_count(fp_byte_count),
        .cmd_rows(fp_cmd_rows),
        .ddr_pitch(fp_ddr_pitch),
        .sram_pitch(fp_sram_pitch),
        .cmd_single_port(fp_single_p),
        .cmd_coalesce(win_busy ? uop_coalesce : 1'b0),
        .cmd_patch_words(win_busy ? uop_patch_words : 12'd0),
        .cmd_patch_sram_step(win_busy ? uop_patch_sram_step : {(ROW_W+2){1'b0}}),
        .cmd_zero_fill(win_busy ? uop_zero_fill : 1'b0),
        .done_valid(fast_done),
        .done_ready(fp_done_ready),
        .done_error(fast_error),
        .busy(fast_busy), .fatal(fast_fatal),
        .araddr, .arlen, .arsize, .arburst,
        .arid, .arlock, .arcache, .arprot, .arqos,
        .arvalid, .arready,
        .rdata, .rresp, .rid, .rlast, .rvalid, .rready,
        .wr_valid, .wr_ready, .wr_addr, .wr_data
    );

    wire aux_start_ready = rst_n && !task_start && !aux_busy && !fast_busy && !win_busy && !fast_fatal;
    assign start_ready   = use_win_path    ? (!task_start && !aux_busy && !fast_busy && win_ready) :
                           use_fast_direct ? (!task_start && !aux_busy && !win_busy && fast_ready) :
                           aux_start_ready;
    assign done_valid    = (state == S_ERR_DONE) ? rst_n :
                           seq_done_r            ? rst_n :
                           win_busy              ? win_done :
                           (!seq_active && fast_done);
    assign done_error    = (state == S_ERR_DONE) ? 1'b1 :
                           seq_done_r            ? seq_err_r :
                           win_busy              ? win_error : fast_error;
    assign fatal         = fast_fatal;

    wire aux_accept = start_valid && aux_start_ready && !use_win_path && !use_fast_direct;

    always @(posedge clk) begin
        if (!rst_n || task_start) begin
            state            <= S_IDLE;
            seq_done_r       <= 1'b0;
            seq_err_r        <= 1'b0;
            seq_single_r     <= 1'b0;
            seq_src_r        <= 32'd0;
            seq_dst_r        <= 32'd0;
            seq_bytes_r      <= 32'd0;
            seq_rows_rem_r   <= 16'd0;
            seq_ddr_pitch_r  <= 20'd0;
            seq_sram_pitch_r <= 20'd0;
        end else begin
            if (seq_done_r) begin
                if (done_ready) seq_done_r <= 1'b0;
            end else case (state)
                S_IDLE: if (aux_accept) begin
                    if (reject_cmd) begin
                        state <= S_ERR_DONE;
                    end else begin
                        seq_err_r        <= 1'b0;
                        seq_single_r     <= use_single_port;
                        seq_src_r        <= src_byte;
                        seq_dst_r        <= dst_byte;
                        seq_bytes_r      <= byte_count;
                        seq_rows_rem_r   <= eff_rows_in;
                        seq_ddr_pitch_r  <= ddr_pitch;
                        seq_sram_pitch_r <= sram_pitch;
                        state            <= S_SEQ_ISSUE;
                    end
                end
                S_ERR_DONE: if (done_ready) state <= S_IDLE;
                S_SEQ_ISSUE: if (fast_ready) state <= S_SEQ_WAIT;
                S_SEQ_WAIT: if (fast_done) begin
                    if (fast_error || (seq_rows_rem_r <= 16'd1)) begin
                        seq_err_r  <= seq_err_r || fast_error;
                        seq_done_r <= 1'b1;
                        state      <= S_IDLE;
                    end else begin
                        seq_rows_rem_r <= seq_rows_rem_r - 16'd1;
                        seq_src_r      <= seq_src_r + {12'd0, seq_ddr_pitch_r};
                        seq_dst_r      <= seq_dst_r + {12'd0, seq_sram_pitch_r};
                        state          <= S_SEQ_ISSUE;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && task_start) begin
        assert (!start_ready && !win_cmd_valid_int && !fp_cmd_valid && !aux_accept)
            else $fatal(1, "opennpu_burst_load: internal or external admission active during task_start!");
    end
`endif
endmodule
