`timescale 1ns/1ps
module opennpu_fp32_add_fast6 #(
    parameter bit PARALLEL_EXP = 1'b0
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [31:0] in_a,
    input  wire [31:0] in_b,
    output wire        out_valid,
    input  wire        out_ready,
    output wire [31:0] out_data
);
    reg  [5:0] valid;
    wire [5:0] ready;
    assign ready[5] = !valid[5] || out_ready;
    assign ready[4] = !valid[4] || ready[5];
    assign ready[3] = !valid[3] || ready[4];
    assign ready[2] = !valid[2] || ready[3];
    assign ready[1] = !valid[1] || ready[2];
    assign ready[0] = !valid[0] || ready[1];
    assign in_ready  = rst_n && ready[0];
    assign out_valid = rst_n && valid[5];

    reg [31:0] result;
    assign out_data = result;

    // -------------------------------------------------------------------------
    // Stage 0: Decode, Swap, Exponent Distance
    // -------------------------------------------------------------------------
    wire        swap            = in_a[30:0] < in_b[30:0];
    wire [31:0] larger_operand  = swap ? in_b : in_a;
    wire [30:0] smaller_operand = swap ? in_a[30:0] : in_b[30:0];
    wire [7:0] large_exp, distance;
    wire large_hidden, small_hidden;
    if (PARALLEL_EXP) begin : independent_exponents
        // W3.1-F1 M2. The mantissa tie-break cannot affect either
        // exponent. Clamp subnormals before taking the absolute distance.
        wire a_normal = |in_a[30:23];
        wire b_normal = |in_b[30:23];
        wire [7:0] ea = a_normal ? in_a[30:23] : 8'd1;
        wire [7:0] eb = b_normal ? in_b[30:23] : 8'd1;
        wire b_higher = in_a[30:23] < in_b[30:23];
        wire [7:0] dab = ea - eb;
        wire [7:0] dba = eb - ea;
        assign distance = b_higher ? dba : dab;
        assign large_exp = b_higher ? eb : ea;
        assign large_hidden = a_normal || b_normal;
        assign small_hidden = a_normal && b_normal;
    end else begin : ordered_exponents
        wire [7:0] small_exp = (smaller_operand[30:23] == 8'd0) ? 8'd1 : smaller_operand[30:23];
        assign large_exp = (larger_operand[30:23] == 8'd0) ? 8'd1 : larger_operand[30:23];
        assign distance = large_exp - small_exp;
        assign large_hidden = larger_operand[30:23] != 8'd0;
        assign small_hidden = smaller_operand[30:23] != 8'd0;
    end
    wire        nan_a           = (in_a[30:23] == 8'd255) && (in_a[22:0] != 23'd0);
    wire        nan_b           = (in_b[30:23] == 8'd255) && (in_b[22:0] != 23'd0);
    wire        inf_a           = (in_a[30:0]  == 31'h7f800000);
    wire        inf_b           = (in_b[30:0]  == 31'h7f800000);
    wire        special         = nan_a || nan_b || inf_a || inf_b;
    wire        invalid         = nan_a || nan_b || (inf_a && inf_b && (in_a[31] != in_b[31]));
    wire [31:0] special_value   = invalid ? 32'h7fc00000 : (inf_a ? in_a : in_b);

    reg        s0_sign, s0_sub, s0_special;
    reg [31:0] s0_special_value;
    reg [7:0]  s0_exp, s0_distance;
    reg [26:0] s0_large, s0_small;

    // -------------------------------------------------------------------------
    // Stage 1: Fast LUT6 Barrel Right-Shift + Sticky (<= 2.0 ns)
    // -------------------------------------------------------------------------
    wire [26:0] rsh16 = s0_distance[4] ? {16'd0, s0_small[26:16]} : s0_small;
    wire        stk16 = s0_distance[4] && (|s0_small[15:0]);
    wire [26:0] rsh8  = s0_distance[3] ? {8'd0,  rsh16[26:8]}     : rsh16;
    wire        stk8  = stk16 || (s0_distance[3] && (|rsh16[7:0]));
    wire [26:0] rsh4  = s0_distance[2] ? {4'd0,  rsh8[26:4]}      : rsh8;
    wire        stk4  = stk8  || (s0_distance[2] && (|rsh8[3:0]));
    wire [26:0] rsh2  = s0_distance[1] ? {2'd0,  rsh4[26:2]}      : rsh4;
    wire        stk2  = stk4  || (s0_distance[1] && (|rsh4[1:0]));
    wire [26:0] rsh1  = s0_distance[0] ? {1'b0,  rsh2[26:1]}      : rsh2;
    wire        stk1  = stk2  || (s0_distance[0] && rsh2[0]);
    wire [26:0] aligned = (|s0_distance[7:5]) ? {26'd0, (|s0_small)} : (rsh1 | {26'd0, stk1});

    reg        s1_sign, s1_sub, s1_special;
    reg [31:0] s1_special_value;
    reg [7:0]  s1_exp;
    reg [26:0] s1_large, s1_small;

    // -------------------------------------------------------------------------
    // Stage 2: 28-bit Add/Sub
    // -------------------------------------------------------------------------
    reg        s2_sign, s2_special;
    reg [31:0] s2_special_value;
    reg [7:0]  s2_exp;
    reg [27:0] s2_magnitude;
    reg [4:0]  s2_exp_lim5;

    // -------------------------------------------------------------------------
    // Stage 3a: seven parallel 4-bit priority encoders, grouped 3 + 3 + 1.
    // -------------------------------------------------------------------------
    function automatic [4:0] leading_zeros27(input [26:0] value);
        reg [27:0] padded;
        reg [6:0]  nz;
        reg [1:0]  pos [0:6];
        reg [3:0]  nib;
        reg [4:0]  hi, mid, lo;
        integer i;
        begin
            padded = {value, 1'b0};
            for (i = 0; i < 7; i = i + 1) begin
                nib = padded[i*4 +: 4];
                nz[i] = |nib;
                pos[i][1] = ~(|nib[3:2]);
                pos[i][0] = !nib[3] && (nib[2] || !nib[1]);
            end
            // Each bit of a 3-way selection fits a single LUT6.
            hi  = nz[6] ? {3'd0, pos[6]} : nz[5] ? {3'd1, pos[5]} : {3'd2, pos[4]};
            mid = nz[3] ? {3'd3, pos[3]} : nz[2] ? {3'd4, pos[2]} : {3'd5, pos[1]};
            lo  = nz[0] ? {3'd6, pos[0]} : 5'd31;  // Preserve the zero sentinel.
            leading_zeros27 = (|nz[6:4]) ? hi : (|nz[3:1]) ? mid : lo;
        end
    endfunction

    wire [4:0] lz_2 = leading_zeros27(s2_magnitude[26:0]);
    // Parallel 3-bit and 2-bit comparisons keep carry propagation off this path.
    wire upper_gt = lz_2[4:2] >  s2_exp_lim5[4:2];
    wire upper_eq = lz_2[4:2] == s2_exp_lim5[4:2];
    wire lower_gt = lz_2[1:0] >  s2_exp_lim5[1:0];
    wire [4:0] left_shift_2 = (upper_gt || (upper_eq && lower_gt)) ? s2_exp_lim5 : lz_2;

    reg        s3a_sign, s3a_special, s3a_zero;
    reg [31:0] s3a_special_value;
    reg [7:0]  s3a_exp;
    reg [27:0] s3a_mag;
    reg [4:0]  s3a_lsh;

    // -------------------------------------------------------------------------
    // Stage 3b: Fast 27-bit LUT6 Barrel Left-Shift + Exp Adjust (<= 1.4 ns)
    // -------------------------------------------------------------------------
    wire [26:0] lsh16 = s3a_lsh[4] ? {s3a_mag[10:0], 16'd0} : s3a_mag[26:0];
    wire [26:0] lsh8  = s3a_lsh[3] ? {lsh16[18:0], 8'd0}    : lsh16;
    wire [26:0] lsh4  = s3a_lsh[2] ? {lsh8[22:0], 4'd0}     : lsh8;
    wire [26:0] lsh2  = s3a_lsh[1] ? {lsh4[24:0], 2'd0}     : lsh4;
    wire [26:0] lsh1  = s3a_lsh[0] ? {lsh2[25:0], 1'b0}     : lsh2;

    reg [26:0] normalized;
    reg [8:0]  normalized_exp;
    always @* begin
        if (s3a_mag[27]) begin
            normalized     = {s3a_mag[27:2], (s3a_mag[1] | s3a_mag[0])};
            normalized_exp = {1'b0, s3a_exp} + 9'd1;
        end else if (!s3a_zero) begin
            normalized     = lsh1;
            normalized_exp = {1'b0, s3a_exp} - {4'd0, s3a_lsh};
        end else begin
            normalized     = 27'd0;
            normalized_exp = {1'b0, s3a_exp};
        end
    end

    reg        stage4_sign, stage4_special;
    reg [31:0] stage4_special_value;
    reg [8:0]  stage4_exp;
    reg [26:0] stage4_significand;

    // -------------------------------------------------------------------------
    // Stage 4: IEEE-754 RNE Round & Pack
    // -------------------------------------------------------------------------
    wire        round_up            = stage4_significand[2] && ((|stage4_significand[1:0]) || stage4_significand[3]);
    // zero. Compute its exponent correction in parallel with the 23-bit
    // fraction increment. Neither a carry nor an exact zero requires a
    // second test on the rounded fraction. Exponent 254 rounds to 255
    // directly on a carry; 255 and 256 saturate before the increment.
    wire [22:0] fraction = stage4_significand[25:3] + {22'd0, round_up};
    wire frac_carry = round_up && (&stage4_significand[25:3]);
    wire exp_carry = frac_carry && stage4_significand[26];
    wire hidden = stage4_significand[26] || frac_carry;
    wire is_zero = !round_up && !(|stage4_significand[26:3]);
    wire overflow = stage4_exp[8] || (&stage4_exp[7:0]);
    wire subnormal = (stage4_exp == 9'd1) && !hidden;
    wire [7:0] packed_exp = (is_zero || subnormal) ? 8'd0 :
                            overflow ? 8'hff : stage4_exp[7:0] + {7'd0,exp_carry};
    wire [31:0] packed_finite = {stage4_sign, packed_exp, overflow ? 23'd0 : fraction};

    // Only the valid chain controls visibility. Keep the externally visible
    // result reset/hold behavior even for clients sampling invalid cycles.
    always @(posedge clk) begin
        if (!rst_n) begin
            valid <= 6'd0;
            result <= 32'd0;
        end else begin
            if (ready[0]) valid[0] <= in_valid;
            for (integer i = 1; i < 6; i = i + 1)
                if (ready[i]) valid[i] <= valid[i-1];
            if (ready[5] && valid[4])
                result <= stage4_special ? stage4_special_value : packed_finite;
        end
    end

    // A held stage holds every field. After any reset a stage can become
    // valid only by overwriting all fields from a valid predecessor.
    always @(posedge clk) begin
        if (ready[0] && in_valid) begin
            s0_sign          <= larger_operand[31];
            s0_sub           <= in_a[31] ^ in_b[31];
            s0_special       <= special;
            s0_special_value <= special_value;
            s0_exp           <= large_exp;
            s0_distance      <= distance;
            s0_large         <= {large_hidden, larger_operand[22:0],  3'b000};
            s0_small         <= {small_hidden, smaller_operand[22:0], 3'b000};
        end
        if (ready[1] && valid[0]) begin
            s1_sign          <= s0_sign;
            s1_sub           <= s0_sub;
            s1_special       <= s0_special;
            s1_special_value <= s0_special_value;
            s1_exp           <= s0_exp;
            s1_large         <= s0_large;
            s1_small         <= aligned;
        end
        if (ready[2] && valid[1]) begin
            s2_sign          <= (s1_sub && (s1_large == s1_small)) ? 1'b0 : s1_sign;
            s2_special       <= s1_special;
            s2_special_value <= s1_special_value;
            s2_exp           <= s1_exp;
            s2_exp_lim5      <= (|s1_exp[7:5]) ? 5'd31 : (s1_exp[4:0] - 5'd1);
            s2_magnitude     <= s1_sub ? ({1'b0, s1_large} - {1'b0, s1_small}) :
                                         ({1'b0, s1_large} + {1'b0, s1_small});
        end
        if (ready[3] && valid[2]) begin
            s3a_sign          <= s2_sign;
            s3a_special       <= s2_special;
            s3a_zero          <= (s2_magnitude == 28'd0);
            s3a_special_value <= s2_special_value;
            s3a_exp           <= s2_exp;
            s3a_mag           <= s2_magnitude;
            s3a_lsh           <= left_shift_2;
        end
        if (ready[4] && valid[3]) begin
            stage4_sign          <= s3a_sign;
            stage4_special       <= s3a_special;
            stage4_special_value <= s3a_special_value;
            stage4_exp           <= normalized_exp;
            stage4_significand   <= normalized;
        end
    end
endmodule
