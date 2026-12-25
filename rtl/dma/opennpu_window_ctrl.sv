`timescale 1ns/1ps
module opennpu_window_ctrl #(
    parameter integer ROW_W = 14
) (
    input  wire             clk,
    input  wire             rst_n,
    // Incoming 4D window command (OP4 flags[7]=1)
    input  wire             win_valid,
    output wire             win_ready,
    input  wire             win_coalesce,    // flags[8]
    input  wire             win_pad_en,      // flags[9]
    input  wire [31:0]      win_src_byte,    // arg2: DDR base of input [in_h, in_w, C]
    input  wire [31:0]      win_dst_byte,    // arg3: SRAM base of im2col / patch matrix
    input  wire [31:0]      win_strip_bytes, // arg4: kernel/patch strip width in bytes (16B aligned)
    input  wire [15:0]      win_kh,          // arg5[15:0]: kernel/patch height
    input  wire [15:0]      win_out_w,       // arg5[31:16]: horizontal windows per row-band
    input  wire [19:0]      win_ky_ddr,      // arg6[19:0]: DDR stride ky -> ky+1
    input  wire [19:0]      win_ky_sram,     // arg7[19:0]: SRAM stride ky -> ky+1
    input  wire [19:0]      win_ox_ddr,      // arg8[19:0]: DDR stride ox -> ox+1
    input  wire [19:0]      win_ox_sram,     // arg9[19:0]: SRAM stride ox -> ox+1
    input  wire [15:0]      win_out_h,       // arg10[15:0]: vertical windows (0->1)
    input  wire [15:0]      win_in_h,        // arg10[31:16]: input height (for zero-pad)
    input  wire [19:0]      win_oy_ddr,      // arg11[19:0]: DDR stride oy -> oy+1
    input  wire [7:0]       win_stride_h,    // arg11[27:20]: vertical stride in rows (0->1)
    input  wire [3:0]       win_pad_top,     // arg11[31:28]: top zero-pad rows
    input  wire [19:0]      win_oy_sram,     // arg12[19:0]: SRAM stride oy -> oy+1
    input  wire [31:0]      win_pad_cfg,     // arg13: {pad_r_w[5:0], pad_l_w[5:0], stride_w_w[7:0], in_w_w[11:0]}
    output wire             win_done_valid,
    input  wire             win_done_ready,
    output wire             win_done_error,
    output wire             win_busy,
    output reg              uop_valid,
    input  wire             uop_ready,
    output reg  [31:0]      uop_src_byte,
    output reg  [31:0]      uop_dst_byte,
    output reg  [31:0]      uop_byte_count,
    output reg  [15:0]      uop_rows,
    output reg  [19:0]      uop_ddr_pitch,
    output reg  [19:0]      uop_sram_pitch,
    output reg              uop_coalesce,
    output reg  [11:0]      uop_patch_words,
    output reg  [ROW_W+1:0] uop_patch_sram_step,
    output reg              uop_zero_fill,
    input  wire             uop_done_valid,
    output wire             uop_done_ready,
    input  wire             uop_done_error
);
    localparam [3:0]
        S_IDLE      = 4'd0,
        S_COAL      = 4'd1,
        S_STRIDE    = 4'd2,
        S_PAD_LINE  = 4'd3,
        S_PAD_LEFT  = 4'd4,
        S_PAD_LVLD  = 4'd5,
        S_PAD_INT   = 4'd6,
        S_PAD_RVLD  = 4'd7,
        S_PAD_RIGHT = 4'd8,
        S_WAIT_DONE = 4'd9,
        S_DONE      = 4'd10,
        S_PAD_IPREP = 4'd11,
        S_PAD_INIT  = 4'd12;

    reg [3:0]  state;
    reg        coalesce_r, pad_en_r, err_r;
    reg [31:0] src_r, dst_r, strip_b_r, coal_line_b_r;
    reg [15:0] kh_r, out_w_r, out_h_r, in_h_r;
    reg [19:0] ky_ddr_r, ky_sram_r, ox_ddr_r, ox_sram_r, oy_ddr_r, oy_sram_r;
    reg [7:0]  stride_h_r;
    reg [3:0]  pad_top_r;
    reg [11:0] in_w_w_r, strip_w_r;
    reg [7:0]  stride_w_w_r;
    reg [5:0]  pad_l_w_r, pad_r_cols_r;

    // Outer loop cursors (24-bit oy_y_base prevents 16-bit wrap on OH*stride_h >= 65536)
    reg [15:0] oy, ky;
    reg [23:0] oy_y_base;
    reg [31:0] oy_ddr_cur, oy_sram_cur, ky_ddr_cur, ky_sram_cur;
    reg [31:0] pad_ddr_line_r;

    // Horizontal padding cursors (24-bit ox_x_w prevents 16-bit wrap on OW*stride_w >= 65536)
    reg [15:0] ox_cur, int_run_r;
    reg [23:0] ox_x_w;        // ox * stride_w_w (word coordinate in padded row)
    reg [31:0] ox_sram_cur;
    reg [11:0] cur_l_zero, cur_valid_w, cur_r_zero;

    // Outstanding micro-op retirement tracker
    reg [3:0]  uop_inflight;

    assign win_ready      = rst_n && (state == S_IDLE);
    assign win_busy       = (state != S_IDLE);
    assign win_done_valid = rst_n && (state == S_DONE);
    assign win_done_error = err_r;
    assign uop_done_ready = rst_n && (state != S_IDLE);

    wire uop_fire = uop_valid && uop_ready;
    wire uop_ret  = uop_done_valid && uop_done_ready;

    // Signed wide input row coordinate iy = oy_y_base + ky - pad_top (checked before 16-bit indexing)
    wire signed [25:0] cur_iy = $signed({2'b0, oy_y_base}) + $signed({10'd0, ky}) - $signed({22'd0, pad_top_r});
    wire iy_oob = (cur_iy < 26'sd0) || (cur_iy >= $signed({10'd0, in_h_r}));
    wire [31:0] iy_ddr_addr = src_r + ({16'd0, cur_iy[15:0]} * {12'd0, ky_ddr_r});

    // Horizontal pad helper wires for current ox_x_w (24-bit non-wrapping; clamp left <= strip_w_r)
    wire [23:0] padded_right_lim = {18'd0, pad_l_w_r} + {12'd0, in_w_w_r};
    wire        ox_needs_lpad    = (ox_x_w < {18'd0, pad_l_w_r});
    wire        ox_needs_rpad    = (ox_x_w + {12'd0, strip_w_r}) > padded_right_lim;
    wire [23:0] l_zero_raw       = ox_needs_lpad ? ({18'd0, pad_l_w_r} - ox_x_w) : 24'd0;
    wire [23:0] l_zero_calc      = (l_zero_raw <= {12'd0, strip_w_r}) ? l_zero_raw : {12'd0, strip_w_r};
    wire [23:0] x_start_in       = ox_needs_lpad ? 24'd0 : (ox_x_w - {18'd0, pad_l_w_r});
    wire [23:0] rem_after_l      = {12'd0, strip_w_r} - l_zero_calc;
    wire [23:0] avail_in_w       = (x_start_in < {12'd0, in_w_w_r}) ? ({12'd0, in_w_w_r} - x_start_in) : 24'd0;
    wire [23:0] valid_w_calc     = (rem_after_l <= avail_in_w) ? rem_after_l : avail_in_w;
    wire [23:0] r_zero_calc      = rem_after_l - valid_w_calc;
    wire [23:0] next_ox_x_w      = ox_x_w + {16'd0, stride_w_w_r};
    wire [23:0] next_l_zero_raw  = (next_ox_x_w < {18'd0, pad_l_w_r}) ? ({18'd0, pad_l_w_r} - next_ox_x_w) : 24'd0;
    wire [11:0] next_l_zero_clmp = (next_l_zero_raw <= {12'd0, strip_w_r}) ? next_l_zero_raw[11:0] : strip_w_r;
    wire [11:0] init_l_zero_clmp = ({6'd0, pad_l_w_r} <= strip_w_r) ? {6'd0, pad_l_w_r} : strip_w_r;

    // For an interior start X = ox_cur * stride, the right-hint check
    // X + (out_w - ox_cur - pad_r - 1) * stride <= right - strip
    // is independent of ox_cur. Cache the last legal index once per
    // descriptor. If the hinted run is exhausted, retain the old one-
    // column behavior even when stride is a supported power of two.
    reg [16:0] hint_last_r;
    reg [23:0] hint_span_r;
    reg [12:0] limit_r;
    reg [15:0] out_last_r, int_last_r;
    wire hint_enable = (pad_r_cols_r != 0);
    wire hint_past = hint_last_r[16];
    wire hint_ok = hint_enable && (hint_past || (hint_span_r <= {11'd0, limit_r}));
    wire [12:0] auto_last =
        (stride_w_w_r == 8'd1)  ? limit_r :
        (stride_w_w_r == 8'd2)  ? (limit_r >> 1) :
        (stride_w_w_r == 8'd4)  ? (limit_r >> 2) :
        (stride_w_w_r == 8'd8)  ? (limit_r >> 3) :
        (stride_w_w_r == 8'd16) ? (limit_r >> 4) :
        (stride_w_w_r == 8'd32) ? (limit_r >> 5) : 13'd0;
    wire [15:0] fallback_last = ({3'd0, auto_last} < out_last_r)
                                ? {3'd0, auto_last} : out_last_r;
    wire [15:0] int_run_cnt = (int_last_r > ox_cur)
                              ? (int_last_r - ox_cur + 16'd1) : 16'd1;

    // Unconditional product register, with no reset or gating on the DSP.
    // Its output is consumed in S_PAD_LINE after S_PAD_INIT, never earlier.
    always @(posedge clk)
        hint_span_r <= hint_last_r[15:0] * stride_w_w_r;

    // Combinational micro-op output mux
    always @* begin
        uop_valid           = 1'b0;
        uop_src_byte        = 32'd0;
        uop_dst_byte        = 32'd0;
        uop_byte_count      = strip_b_r;
        uop_rows            = 16'd1;
        uop_ddr_pitch       = 20'd0;
        uop_sram_pitch      = 20'd0;
        uop_coalesce        = 1'b0;
        uop_patch_words     = strip_w_r;
        uop_patch_sram_step = ox_sram_r[ROW_W+5:4];
        uop_zero_fill       = 1'b0;

        case (state)
            S_COAL: begin
                uop_valid      = 1'b1;
                uop_src_byte   = oy_ddr_cur;
                uop_dst_byte   = oy_sram_cur;
                uop_byte_count = coal_line_b_r;
                uop_rows       = kh_r;
                uop_ddr_pitch  = ky_ddr_r;
                uop_sram_pitch = ky_sram_r;
                uop_coalesce   = 1'b1;
            end
            S_STRIDE: begin
                uop_valid      = 1'b1;
                uop_src_byte   = ky_ddr_cur;
                uop_dst_byte   = ky_sram_cur;
                uop_byte_count = strip_b_r;
                uop_rows       = out_w_r;
                uop_ddr_pitch  = ox_ddr_r;
                uop_sram_pitch = ox_sram_r;
            end
            S_PAD_LINE: begin
                // Only an out-of-bounds line emits this whole-row zero fill.
                // Keep iy/ky on valid, off the accepted command data path.
                uop_valid      = iy_oob;
                uop_dst_byte   = ky_sram_cur;
                uop_byte_count = strip_b_r;
                uop_rows       = out_w_r;
                uop_sram_pitch = ox_sram_r;
                uop_zero_fill  = 1'b1;
            end
            S_PAD_LEFT: begin
                if ((ox_cur < out_w_r) && ox_needs_lpad && (cur_l_zero != 12'd0)) begin
                    uop_valid      = 1'b1;
                    uop_dst_byte   = ox_sram_cur;
                    uop_byte_count = {16'd0, cur_l_zero, 4'd0};
                    uop_rows       = 16'd1;
                    uop_zero_fill  = 1'b1;
                end
            end
            S_PAD_LVLD: begin
                if ((ox_cur < out_w_r) && (cur_valid_w != 12'd0)) begin
                    uop_valid      = 1'b1;
                    uop_src_byte   = pad_ddr_line_r;
                    uop_dst_byte   = ox_sram_cur + {16'd0, cur_l_zero, 4'd0};
                    uop_byte_count = {16'd0, cur_valid_w, 4'd0};
                    uop_rows       = 16'd1;
                end
            end
            S_PAD_INT: begin
                // Likewise, select the registered run count by state alone.
                uop_valid      = (ox_cur < out_w_r);
                uop_src_byte   = pad_ddr_line_r + {4'd0, x_start_in, 4'd0};
                uop_dst_byte   = ox_sram_cur;
                uop_byte_count = strip_b_r;
                uop_rows       = int_run_r;
                uop_ddr_pitch  = ox_ddr_r;
                uop_sram_pitch = ox_sram_r;
            end
            S_PAD_RVLD: begin
                if ((ox_cur < out_w_r) && (cur_valid_w != 12'd0)) begin
                    uop_valid      = 1'b1;
                    uop_src_byte   = pad_ddr_line_r + {4'd0, x_start_in, 4'd0};
                    uop_dst_byte   = ox_sram_cur;
                    uop_byte_count = {16'd0, cur_valid_w, 4'd0};
                    uop_rows       = 16'd1;
                end
            end
            S_PAD_RIGHT: begin
                if ((ox_cur < out_w_r) && (cur_r_zero != 12'd0)) begin
                    uop_valid      = 1'b1;
                    uop_dst_byte   = ox_sram_cur + {16'd0, cur_l_zero + cur_valid_w, 4'd0};
                    uop_byte_count = {16'd0, cur_r_zero, 4'd0};
                    uop_rows       = 16'd1;
                    uop_zero_fill  = 1'b1;
                end
            end
            default: ;
        endcase
    end

    // Helper task/logic to advance (oy, ky) after a (oy, ky) line finishes
    wire last_ky = (ky + 16'd1 >= kh_r);
    wire last_oy = (oy + 16'd1 >= out_h_r);

    always @(posedge clk) begin
        if (!rst_n) begin
            hint_last_r <= 0; limit_r <= 0; out_last_r <= 0; int_last_r <= 0;
            state <= S_IDLE; err_r <= 1'b0; uop_inflight <= 4'd0;
            coalesce_r <= 1'b0; pad_en_r <= 1'b0;
            src_r <= 32'd0; dst_r <= 32'd0; strip_b_r <= 32'd0; coal_line_b_r <= 32'd0;
            kh_r <= 16'd0; out_w_r <= 16'd0; out_h_r <= 16'd0; in_h_r <= 16'd0;
            ky_ddr_r <= 20'd0; ky_sram_r <= 20'd0; ox_ddr_r <= 20'd0; ox_sram_r <= 20'd0;
            oy_ddr_r <= 20'd0; oy_sram_r <= 20'd0; stride_h_r <= 8'd1; pad_top_r <= 4'd0;
            in_w_w_r <= 12'd0; strip_w_r <= 12'd0; stride_w_w_r <= 8'd1; pad_l_w_r <= 6'd0; pad_r_cols_r <= 6'd0;
            oy <= 16'd0; ky <= 16'd0; oy_y_base <= 24'd0;
            oy_ddr_cur <= 32'd0; oy_sram_cur <= 32'd0; ky_ddr_cur <= 32'd0; ky_sram_cur <= 32'd0;
            pad_ddr_line_r <= 32'd0; ox_cur <= 16'd0; int_run_r <= 16'd1; ox_x_w <= 24'd0; ox_sram_cur <= 32'd0;
            cur_l_zero <= 12'd0; cur_valid_w <= 12'd0; cur_r_zero <= 12'd0;
        end else begin
            case ({uop_fire, uop_ret})
                2'b10: uop_inflight <= uop_inflight + 4'd1;
                2'b01: uop_inflight <= uop_inflight - 4'd1;
                default: ;
            endcase
            if (uop_ret && uop_done_error) err_r <= 1'b1;

            case (state)
                S_IDLE: if (win_valid) begin
                    coalesce_r    <= win_coalesce;
                    pad_en_r      <= win_pad_en;
                    err_r         <= 1'b0;
                    src_r         <= win_src_byte;
                    dst_r         <= win_dst_byte;
                    strip_b_r     <= win_strip_bytes;
                    strip_w_r     <= win_strip_bytes[15:4];
                    coal_line_b_r <= ({16'd0, win_out_w} * win_strip_bytes);
                    kh_r          <= (win_kh == 16'd0) ? 16'd1 : win_kh;
                    out_w_r       <= (win_out_w == 16'd0) ? 16'd1 : win_out_w;
                    out_h_r       <= (win_out_h == 16'd0) ? 16'd1 : win_out_h;
                    in_h_r        <= win_in_h;
                    ky_ddr_r      <= win_ky_ddr;
                    ky_sram_r     <= win_ky_sram;
                    ox_ddr_r      <= win_ox_ddr;
                    ox_sram_r     <= win_ox_sram;
                    oy_ddr_r      <= win_oy_ddr;
                    oy_sram_r     <= win_oy_sram;
                    stride_h_r    <= (win_stride_h == 8'd0) ? 8'd1 : win_stride_h;
                    pad_top_r     <= win_pad_top;
                    in_w_w_r      <= win_pad_cfg[11:0];
                    stride_w_w_r  <= (win_pad_cfg[19:12] == 8'd0) ? 8'd1 : win_pad_cfg[19:12];
                    pad_l_w_r     <= win_pad_cfg[25:20];
                    pad_r_cols_r  <= win_pad_cfg[31:26];
                    // A zero-width descriptor normalizes to one output,
                    // whose only legal start already forces run length one.
                    hint_last_r   <= {1'b0, win_out_w} - {11'd0, win_pad_cfg[31:26]} - 17'd1;
                    oy            <= 16'd0;
                    ky            <= 16'd0;
                    oy_y_base     <= 24'd0;
                    oy_ddr_cur    <= win_src_byte;
                    oy_sram_cur   <= win_dst_byte;
                    ky_ddr_cur    <= win_src_byte;
                    ky_sram_cur   <= win_dst_byte;
                    uop_inflight  <= 4'd0;
                    if (win_coalesce)      state <= S_COAL;
                    else if (!win_pad_en)  state <= S_STRIDE;
                    else                   state <= S_PAD_INIT;
                end

                S_COAL: if (uop_fire) begin
                    if (last_oy) begin
                        state <= S_WAIT_DONE;
                    end else begin
                        oy          <= oy + 16'd1;
                        oy_ddr_cur  <= oy_ddr_cur + {12'd0, oy_ddr_r};
                        oy_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                    end
                end

                S_STRIDE: if (uop_fire) begin
                    if (last_ky) begin
                        if (last_oy) begin
                            state <= S_WAIT_DONE;
                        end else begin
                            oy          <= oy + 16'd1;
                            ky          <= 16'd0;
                            oy_ddr_cur  <= oy_ddr_cur + {12'd0, oy_ddr_r};
                            oy_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                            ky_ddr_cur  <= oy_ddr_cur + {12'd0, oy_ddr_r};
                            ky_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                        end
                    end else begin
                        ky          <= ky + 16'd1;
                        ky_ddr_cur  <= ky_ddr_cur + {12'd0, ky_ddr_r};
                        ky_sram_cur <= ky_sram_cur + {12'd0, ky_sram_r};
                    end
                end

                S_PAD_INIT: begin
                    // Right edge is at most 4095 + 63. If strip exceeds
                    // it no interior state can consume this value.
                    limit_r <= padded_right_lim[12:0] - {1'b0, strip_w_r};
                    out_last_r <= out_w_r - 16'd1;
                    state <= S_PAD_LINE;
                end

                S_PAD_LINE: begin
                    int_last_r <= hint_ok ? (hint_past ? 16'd0 : hint_last_r[15:0])
                                          : fallback_last;
                    if (iy_oob) begin
                        if (uop_fire) begin
                            if (last_ky) begin
                                if (last_oy) state <= S_WAIT_DONE;
                                else begin
                                    oy          <= oy + 16'd1;
                                    oy_y_base   <= oy_y_base + {16'd0, stride_h_r};
                                    ky          <= 16'd0;
                                    oy_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                    ky_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                end
                            end else begin
                                ky          <= ky + 16'd1;
                                ky_sram_cur <= ky_sram_cur + {12'd0, ky_sram_r};
                            end
                        end
                    end else begin
                        // Valid input row iy: prepare horizontal scan ox = 0..out_w-1
                        pad_ddr_line_r <= iy_ddr_addr;
                        ox_cur         <= 16'd0;
                        ox_x_w         <= 24'd0;
                        ox_sram_cur    <= ky_sram_cur;
                        cur_l_zero     <= init_l_zero_clmp;
                        cur_valid_w    <= ({4'd0, strip_w_r} > {10'd0, pad_l_w_r}) ?
                                          (({4'd0, strip_w_r} - {10'd0, pad_l_w_r}) <= {4'd0, in_w_w_r} ?
                                           (strip_w_r - {6'd0, pad_l_w_r}) : in_w_w_r) : 12'd0;
                        cur_r_zero     <= 12'd0; // recomputed on entry to S_PAD_LEFT/RVLD
                        if (pad_l_w_r != 6'd0) state <= S_PAD_LEFT;
                        else                   state <= S_PAD_IPREP;
                    end
                end

                S_PAD_LEFT: begin
                    if (ox_cur >= out_w_r) begin
                        // Line finished
                        if (last_ky) begin
                            if (last_oy) state <= S_WAIT_DONE;
                            else begin
                                oy <= oy + 16'd1; oy_y_base <= oy_y_base + {16'd0, stride_h_r};
                                ky <= 16'd0; oy_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                ky_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                state <= S_PAD_LINE;
                            end
                        end else begin
                            ky <= ky + 16'd1; ky_sram_cur <= ky_sram_cur + {12'd0, ky_sram_r};
                            state <= S_PAD_LINE;
                        end
                    end else if (!ox_needs_lpad) begin
                        if (!ox_needs_rpad) begin
                            int_run_r <= int_run_cnt;
                            state     <= S_PAD_INT;
                        end else begin
                            cur_l_zero  <= 12'd0;
                            cur_valid_w <= valid_w_calc[11:0];
                            cur_r_zero  <= r_zero_calc[11:0];
                            state       <= S_PAD_RVLD;
                        end
                    end else if (cur_l_zero == 12'd0 || uop_fire) begin
                        cur_l_zero  <= l_zero_calc[11:0];
                        cur_valid_w <= valid_w_calc[11:0];
                        cur_r_zero  <= r_zero_calc[11:0];
                        state       <= S_PAD_LVLD;
                    end
                end

                S_PAD_LVLD: begin
                    if (cur_valid_w == 12'd0 || uop_fire) begin
                        if (cur_r_zero != 12'd0) state <= S_PAD_RIGHT;
                        else begin
                            ox_cur      <= ox_cur + 16'd1;
                            ox_x_w      <= next_ox_x_w;
                            ox_sram_cur <= ox_sram_cur + {12'd0, ox_sram_r};
                            cur_l_zero  <= next_l_zero_clmp;
                            state       <= S_PAD_LEFT;
                        end
                    end
                end

                S_PAD_IPREP: begin
                    if (ox_cur >= out_w_r) begin
                        if (last_ky) begin
                            if (last_oy) state <= S_WAIT_DONE;
                            else begin
                                oy <= oy + 16'd1; oy_y_base <= oy_y_base + {16'd0, stride_h_r};
                                ky <= 16'd0; oy_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                ky_sram_cur <= oy_sram_cur + {12'd0, oy_sram_r};
                                state <= S_PAD_LINE;
                            end
                        end else begin
                            ky <= ky + 16'd1; ky_sram_cur <= ky_sram_cur + {12'd0, ky_sram_r};
                            state <= S_PAD_LINE;
                        end
                    end else if (ox_needs_rpad) begin
                        cur_l_zero  <= 12'd0;
                        cur_valid_w <= valid_w_calc[11:0];
                        cur_r_zero  <= r_zero_calc[11:0];
                        state       <= S_PAD_RVLD;
                    end else begin
                        int_run_r <= int_run_cnt;
                        state     <= S_PAD_INT;
                    end
                end

                S_PAD_INT: begin
                    if (uop_fire) begin
                        ox_cur      <= ox_cur + int_run_r;
                        ox_x_w      <= ox_x_w + ({8'd0, int_run_r} * {16'd0, stride_w_w_r});
                        ox_sram_cur <= ox_sram_cur + ({16'd0, int_run_r} * {12'd0, ox_sram_r});
                        state       <= S_PAD_IPREP;
                    end
                end

                S_PAD_RVLD: begin
                    if (cur_valid_w == 12'd0 || uop_fire) begin
                        if (cur_r_zero != 12'd0) state <= S_PAD_RIGHT;
                        else begin
                            ox_cur      <= ox_cur + 16'd1;
                            ox_x_w      <= ox_x_w + {16'd0, stride_w_w_r};
                            ox_sram_cur <= ox_sram_cur + {12'd0, ox_sram_r};
                            state       <= S_PAD_IPREP;
                        end
                    end
                end

                S_PAD_RIGHT: begin
                    if (cur_r_zero == 12'd0 || uop_fire) begin
                        ox_cur      <= ox_cur + 16'd1;
                        ox_x_w      <= next_ox_x_w;
                        ox_sram_cur <= ox_sram_cur + {12'd0, ox_sram_r};
                        cur_l_zero  <= next_l_zero_clmp;
                        state       <= (next_ox_x_w < {18'd0, pad_l_w_r}) ? S_PAD_LEFT : S_PAD_IPREP;
                    end
                end

                S_WAIT_DONE: begin
                    if (uop_inflight == 4'd0) state <= S_DONE;
                end

                S_DONE: begin
                    if (win_done_ready) state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
