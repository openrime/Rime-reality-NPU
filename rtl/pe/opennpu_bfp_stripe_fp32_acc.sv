`timescale 1ns/1ps
module opennpu_bfp_stripe_fp32_acc (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               in_valid,
    input  wire [3:0]         in_idx,       // {row[1:0], col_sub[1:0]} = 0..15
    input  wire               in_first,     // first K-stripe of tile (overwrite acc instead of add)
    input  wire               in_tlast,     // final K-stripe of tile (propagated to out_tlast)
    input  wire signed [37:0] in_sum_s38,
    input  wire [9:0]         in_exp_sum,   // ea_blk + eb_blk (+3 for W4-g32, range 0..513)
    output wire               out_valid,    // pulses as each cell finishes update
    output wire [3:0]         out_idx,
    output wire               out_tlast,
    output wire               out_nan_inf,  // H1: final tile FP32 output is Inf or NaN
    input  wire [1:0]         rd_row,       // row 0..3 to read out (4 cols x 32b)
    output wire [31:0]        rd_c0,
    output wire [31:0]        rd_c1,
    output wire [31:0]        rd_c2,
    output wire [31:0]        rd_c3
);
    // Four-bit parallel priority cells. Group 0 is the MS nibble.
    // A zero value returns 63, exactly as in the original 64-bit scan.
    function automatic [1:0] enc4(input [3:0] x);
        enc4 = {~(|x[3:2]), !x[3] && (x[2] || !x[1])};
    endfunction
    function automatic [3:0] enc16(input [15:0] x);
        reg a,b,c;
        reg [1:0] z0,z1,z2,z3;
        begin
            a = |x[15:12]; b = |x[11:8]; c = |x[7:4];
            z0 = enc4(x[15:12]); z1 = enc4(x[11:8]);
            z2 = enc4(x[7:4]);   z3 = enc4(x[3:0]);
            enc16 = {!(a || b), !a && (b || !c),
                     a || b ? (a ? z0 : z1) : (c ? z2 : z3)};
        end
    endfunction
    function automatic [5:0] clz38(input [37:0] v);
        reg [3:0] top,mid;
        reg [2:0] bottom;
        begin
            top = enc16(v[37:22]);
            mid = enc16(v[21:6]);
            bottom = (|v[5:2]) ? {1'b0,enc4(v[5:2])}
                                 : {1'b1,enc4({v[1:0],2'b0})};
            clz38 = (|v[37:22]) ? {2'd0,top}
                  : (|v[21:6])  ? {2'd1,mid}
                  : (|v[5:0])   ? {3'd4,bottom} : 6'd63;
        end
    endfunction

    // Stage 0: Abs + register
    reg        v0, first0, tlast0, sgn0;
    reg [3:0]  idx0;
    reg [37:0] mag0;
    reg [9:0]  esum0;

    // Stage 0b isolates the encoder from the barrel shifter and exponent carry.
    reg v0b, first0b, tlast0b, sgn0b, zero0b;
    reg [3:0] idx0b;
    reg [37:0] mag0b;
    reg [5:0] lz1;
    reg signed [10:0] biased0b;

    // Stage 1: coarse shift (32/16/8/4) and pre-decoded exponent bounds (S3-B Cut B3a, 0-cycle drift!)
    reg        v1, tlast1, sgn1, zero1;
    (* keep = "true" *) reg first1;
    (* keep = "true" *) reg [3:0] idx1;
    reg [37:0] coarse1;
    reg [1:0]  fine_sh1;
    reg [7:0]  bexp1_lo, bexp1_p1;
    reg        bexp1_ge255, bexp1_eq254, bexp1_le0, bexp1_eq0;

    // Stage 2: Fine shift (2/1) + RNE round + FP32 pack (0 CARRY8s in /R cone!)
    reg        v2, tlast2;
    reg [3:0]  idx2;
    reg [31:0] fp32_s2;

    // Stage 1 combinational
    wire [37:0] sh32_1 = lz1[5] ? {mag0b[5:0], 32'd0}   : mag0b;
    wire [37:0] sh16_1 = lz1[4] ? {sh32_1[21:0], 16'd0} : sh32_1;
    wire [37:0] sh8_1  = lz1[3] ? {sh16_1[29:0], 8'd0}  : sh16_1;
    wire [37:0] sh4_1  = lz1[2] ? {sh8_1[33:0], 4'd0}   : sh8_1;
    wire signed [10:0] bexp_calc1 = biased0b - $signed({5'b0, lz1});

    // Stage 2 combinational (2-stage fine shift + carry-free overflow detect + pre-decoded exp bounds!)
    wire [37:0] sh2_2     = fine_sh1[1] ? {coarse1[35:0], 2'd0} : coarse1;
    wire [37:0] norm2     = fine_sh1[0] ? {sh2_2[36:0], 1'b0}   : sh2_2;
    wire        rnd_up2   = norm2[13] && (norm2[14] || (|norm2[12:0]));
    wire        mant_ovf2 = (&norm2[37:14]) && rnd_up2;
    wire [22:0] mant_inc2 = norm2[36:14] + {22'd0, rnd_up2};
    wire [22:0] mant_f2   = mant_ovf2 ? 23'd0 : mant_inc2;
    wire        exp_ovf2  = bexp1_ge255 || (bexp1_eq254 && mant_ovf2);
    wire        exp_udf2  = bexp1_le0 && !(bexp1_eq0 && mant_ovf2);
    wire [7:0]  exp_out2  = mant_ovf2 ? bexp1_p1 : bexp1_lo;
    reg  [31:0] packed2;
    always @* begin
        if (zero1)          packed2 = 32'd0;
        else if (exp_ovf2)  packed2 = {sgn1, 8'hff, 23'd0};
        else if (exp_udf2)  packed2 = {sgn1, 31'd0};
        else                packed2 = {sgn1, exp_out2, mant_f2};
    end

    // Shared 6-stage high-Fmax FP32 adder folding stripe FP32 into acc_r[0..15]
    reg [31:0] acc_r [0:15];
    wire        add_iv = v2;
    reg  [31:0] add_ia;
    wire [31:0] add_ib = fp32_s2;
    wire        add_ir, add_ov;
    wire [31:0] add_od;

    opennpu_fp32_add_fast6 u_acc_add (
        .clk, .rst_n,
        .in_valid(add_iv), .in_ready(add_ir),
        .in_a(add_ia), .in_b(add_ib),
        .out_valid(add_ov), .out_ready(1'b1), .out_data(add_od)
    );

    // 6-stage index + tlast shift chain aligned with opennpu_fp32_add_fast6 (always ready!)
    reg [3:0] idx_pipe   [0:5];
    reg [5:0] tlast_pipe;

    assign out_valid   = add_ov;
    assign out_idx     = idx_pipe[5];
    assign out_tlast   = tlast_pipe[5];
    assign out_nan_inf = add_ov && tlast_pipe[5] && (&add_od[30:23]);

    assign rd_c0 = acc_r[{rd_row, 2'd0}];
    assign rd_c1 = acc_r[{rd_row, 2'd1}];
    assign rd_c2 = acc_r[{rd_row, 2'd2}];
    assign rd_c3 = acc_r[{rd_row, 2'd3}];

    // A negative input flips only the bits above its least significant one.
    // Share six-bit group reductions instead of propagating a 38-bit carry.
    wire [37:0] x = in_sum_s38;
    (* keep = "true" *) wire [5:0] any6;
    (* keep = "true" *) wire [6:0] lower_groups;
    wire [37:0] mag;
    assign lower_groups[0] = 1'b0;
    for (genvar g = 0; g < 6; g = g + 1) begin : prefix6
        assign any6[g] = |x[g*6+:6];
        assign lower_groups[g+1] = |any6[g:0];
    end
    assign mag[0] = x[0];
    for (genvar i = 1; i < 38; i = i + 1) begin : abs_bit
        wire local_any;
        if ((i % 6) == 0) begin : first_bit
            assign local_any = 1'b0;
        end else begin : other_bit
            assign local_any = |x[i-1:(i/6)*6];
        end
        assign mag[i] = x[i] ^ (x[37] && (lower_groups[i/6] || local_any));
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            v0 <= 1'b0; first0 <= 1'b0; tlast0 <= 1'b0; sgn0 <= 1'b0; idx0 <= 4'd0; mag0 <= 38'd0; esum0 <= 10'd0;
            v1 <= 1'b0; first1 <= 1'b0; tlast1 <= 1'b0; sgn1 <= 1'b0; zero1 <= 1'b1; idx1 <= 4'd0; coarse1 <= 38'd0; fine_sh1 <= 2'd0;
            bexp1_lo <= 8'd0; bexp1_p1 <= 8'd0; bexp1_ge255 <= 1'b0; bexp1_eq254 <= 1'b0; bexp1_le0 <= 1'b1; bexp1_eq0 <= 1'b1;
            v0b <= 1'b0; first0b <= 1'b0; tlast0b <= 1'b0; sgn0b <= 1'b0; zero0b <= 1'b1;
            idx0b <= 0; mag0b <= 0; lz1 <= 0; biased0b <= 0; add_ia <= 0;
            v2 <= 1'b0; tlast2 <= 1'b0; idx2 <= 4'd0; fp32_s2 <= 32'd0;
            tlast_pipe <= 6'd0;
            for (integer i = 0; i < 16; i = i + 1) acc_r[i] <= 32'd0;
            for (integer i = 0; i < 6;  i = i + 1) idx_pipe[i] <= 4'd0;
        end else begin
            // Stage 0
            v0     <= in_valid;
            first0 <= in_first;
            tlast0 <= in_tlast;
            idx0   <= in_idx;
            sgn0   <= in_sum_s38[37];
            mag0   <= mag;
            esum0  <= in_exp_sum;

            // Stage 0b
            v0b      <= v0;
            first0b  <= first0;
            tlast0b  <= tlast0;
            idx0b    <= idx0;
            sgn0b    <= sgn0;
            // abs(x) is zero iff x is zero, including signed MIN.
            zero0b   <= (mag0 == 38'd0);
            mag0b    <= mag0;
            lz1      <= clz38(mag0);
            biased0b <= $signed({1'b0,esum0}) - 11'sd118;

            // Stage 1
            v1          <= v0b;
            first1      <= first0b;
            tlast1      <= tlast0b;
            idx1        <= idx0b;
            sgn1        <= sgn0b;
            zero1       <= zero0b;
            coarse1     <= sh4_1;
            fine_sh1    <= lz1[1:0];
            bexp1_lo    <= bexp_calc1[7:0];
            bexp1_p1    <= bexp_calc1[7:0] + 8'd1;
            bexp1_ge255 <= (bexp_calc1 >= 11'sd255);
            bexp1_eq254 <= (bexp_calc1 == 11'sd254);
            bexp1_le0   <= (bexp_calc1 <= 11'sd0);
            bexp1_eq0   <= (bexp_calc1 == 11'sd0);

            // Stage 2
            v2      <= v1;
            // Keep the 16:1 feedback select out of fast6's unpack/compare cone.
            add_ia  <= first1 ? 32'd0 : acc_r[idx1];
            tlast2  <= tlast1;
            idx2    <= idx1;
            fp32_s2 <= packed2;

            // Index & tlast pipe aligned to opennpu_fp32_add_fast6 (6 stages)
            idx_pipe[0] <= idx2;
            for (integer i = 1; i < 6; i = i + 1) idx_pipe[i] <= idx_pipe[i-1];
            tlast_pipe  <= {tlast_pipe[4:0], tlast2};

            // Writeback into acc_r[idx]
            if (add_ov) acc_r[idx_pipe[5]] <= add_od;
        end
    end
endmodule
