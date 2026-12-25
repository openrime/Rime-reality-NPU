`timescale 1ns/1ps
module opennpu_bfp_group_aligner #(
    parameter integer ENABLE_M1_FOLD = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               is_int8,
    input  wire               is_w4,
    input  wire [15:0]        in_raw16,     // BF16, or {w1_i8, w0_i8} in INT8, or {odd_w4_s8, 4'd0, w4_s4} in W4
    input  wire [15:0]        w4_scale_bf16,// BF16 group scale for W4-g32 mode (ignored when !is_w4)
    input  wire [13:0]        pin_align,    // {kill, high shift, partially shifted significand}
    output reg  signed [15:0] out_s16,      // aligned Q2.14 (BFP/W4) or w0_i8 in [7:0] (INT8)
    output reg  signed [7:0]  out_b1_s8,    // w1_i8 (INT8) or raw odd w4_s8 (W4 fold; 0 in legacy W4/BF16)
    output reg                nan_inf_seen
);
    // BF16 -> Q2.14 alignment (rounded shift right)
    wire        bf_sgn  = in_raw16[15];
    wire [7:0]  bf_exp  = in_raw16[14:7];
    wire        kill_q = pin_align[13];
    wire [1:0]  hi_q   = pin_align[12:11];
    wire [10:0] pre_q  = pin_align[10:0];
    wire [15:0] z = kill_q ? 16'd0 : ({pre_q, 5'd0} >> {hi_q, 2'b00});
    wire [15:0] q = {1'b0, z[15:1]};
    // Signed half-up rounding in one adder: +q+r or ~q+(1-r).
    wire signed [15:0] bfp_q14 =
        $signed((q ^ {16{bf_sgn}}) + {15'd0, (bf_sgn ^ z[0])});

    // Exact zero-DSP W4-g32 dequantization into Q2.14 (max |w4|=8, max mant=255 => 8*255*16 = 32,640 <= 32,767)
    wire signed [3:0]  w4_s4     = $signed(in_raw16[3:0]);
    wire               sc_zero   = (w4_scale_bf16[14:7] == 8'd0);
    wire               sc_neg    = w4_scale_bf16[15];
    wire signed [4:0]  w4_signed = sc_neg ? -$signed({w4_s4[3], w4_s4}) : $signed({w4_s4[3], w4_s4});
    wire signed [8:0]  sc_mant   = $signed({1'b0, 1'b1, w4_scale_bf16[6:0]}); // +128..+255
    wire signed [13:0] w4_prod = sc_zero ? 14'sd0 : (w4_signed * sc_mant);
    // Shift left 4 -> exact Q2.14 aligned to exp_eff = sc_exp + 3!
    // Clamp +8*255*16=+32640 and -8*255*16=-32640 (never overflows signed 16-bit [-32768..+32767]!)
    wire signed [15:0] w4_q14    = {w4_prod[11:0], 4'b0000};

    wire        bf_nan_inf = !is_int8 && !is_w4 && (bf_exp == 8'hff);
    wire        w4_nan_inf = !is_int8 &&  is_w4 && (w4_scale_bf16[14:7] == 8'hff);

    always @(posedge clk) begin
        // The aligned operands are sampled only with k_valid_r0.
        // Preserve the reset behavior of the independently observed flag.
        nan_inf_seen <= rst_n && (w4_nan_inf || bf_nan_inf);
        if (is_int8) begin
            out_s16      <= {{8{in_raw16[7]}}, in_raw16[7:0]};
            out_b1_s8    <= $signed(in_raw16[15:8]);
        end else if (is_w4) begin
            out_s16      <= w4_q14;
            out_b1_s8    <= (ENABLE_M1_FOLD != 0) ? $signed(in_raw16[15:8]) : 8'sd0;
        end else begin
            out_s16      <= bfp_q14;
            // When ENABLE_M1_FOLD!=0, top-level b1_tile_r/b1_r1_tile_r SR-clear out_b1_s8 when unused -> 0 LUTs here!
            out_b1_s8    <= (ENABLE_M1_FOLD != 0) ? $signed(in_raw16[15:8]) : 8'sd0;
        end
    end
endmodule

// Capture alongside the existing physical data pins, before any broadcast.
// The low shift consumes at most three of the eight trailing zeros.
module opennpu_bfp_pin_pre (
    input  wire        clk,
    input  wire [15:0] raw_in,
    input  wire [7:0]  exp_in,
    output reg  [13:0] pin_align
);
    wire [8:0] d = {1'b0, exp_in} - {1'b0, raw_in[14:7]};
    wire [15:0] partial = {1'b1, raw_in[6:0], 8'd0} >> d[1:0];
    always @(posedge clk) begin
        pin_align[13]    <= (raw_in[14:7] == 8'd0) || d[8] || (d[7:0] >= 8'd15);
        pin_align[12:11] <= d[3:2];
        pin_align[10:0]  <= partial[15:5];
    end
endmodule
