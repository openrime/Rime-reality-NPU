`timescale 1ns/1ps
module opennpu_vpu_reduce8 (
    input  wire        clk,
    input  wire        rst_n,
    // Control
    input  wire        sum_clear,
    input  wire        max_clear,
    input  wire        max_valid,
    input  wire [255:0] max_vec,
    input  wire        sum_flush_req,
    output wire        sum_flush_valid,
    output wire [31:0] sum_result,
    output wire        sum_busy,
    // Vector input stream
    input  wire        in_valid,
    input  wire        in_is_max,     // 0: SUM tree+acc, 1: MAX+ARGMAX tree+acc
    input  wire        in_sq_mode = 1'b0, // 1: square each finite lane x -> x^2 before SUM (RMSNorm co-stream)
    input  wire [255:0] in_vec,
    input  wire [15:0] in_base_idx,   // element base index of lane 0 for ARGMAX
    output wire        in_ready,
    // Running MAX/ARGMAX outputs
    output reg  [31:0] max_result,
    output reg  [15:0] argmax_result,
    output wire        max_busy
);
    // -------------------------------------------------------------------------
    // 1. 3-Stage Pipelined 8-Lane FP32 MAX + ARGMAX Tree (II=1, LAT=3)
    // -------------------------------------------------------------------------
    function automatic [31:0] fp32_okey(input [31:0] b);
        fp32_okey = {~b[31], b[30:0] ^ {31{b[31]}}};
    endfunction

    function automatic fp32_gt(input [31:0] a, input [31:0] b);
        reg a_nan, b_nan;
        begin
            a_nan = (&a[30:23]) && (|a[22:0]);
            b_nan = (&b[30:23]) && (|b[22:0]);
            if (a_nan)      fp32_gt = 1'b0;
            else if (b_nan) fp32_gt = 1'b1;
            else            fp32_gt = (fp32_okey(a) > fp32_okey(b));
        end
    endfunction

    reg        mv0, mv1, mv2;
    reg [31:0] m0_v [0:3];
    reg [15:0] m0_i [0:3];
    reg [31:0] m1_v [0:1];
    reg [15:0] m1_i [0:1];
    reg [31:0] m2_v;
    reg [15:0] m2_i;

    assign max_busy = mv0 || mv1 || mv2;

    always @(posedge clk) begin
        if (!rst_n) begin
            mv0 <= 1'b0; mv1 <= 1'b0; mv2 <= 1'b0;
            max_result <= 32'hff800000;
            argmax_result <= 16'd0;
            m2_v <= 32'hff800000; m2_i <= 16'd0;
            for (integer k = 0; k < 4; k = k + 1) begin m0_v[k] <= 32'd0; m0_i[k] <= 16'd0; end
            for (integer k = 0; k < 2; k = k + 1) begin m1_v[k] <= 32'd0; m1_i[k] <= 16'd0; end
        end else begin
            if (max_clear) begin
                max_result    <= 32'hff800000;
                argmax_result <= 16'd0;
                mv0 <= 1'b0; mv1 <= 1'b0; mv2 <= 1'b0;
            end else begin
                mv0 <= max_valid;
                if (max_valid) begin
                    for (integer k = 0; k < 4; k = k + 1) begin
                        if (fp32_gt(max_vec[(2*k+1)*32+:32], max_vec[(2*k)*32+:32])) begin
                            m0_v[k] <= max_vec[(2*k+1)*32+:32];
                            m0_i[k] <= in_base_idx + 16'(2*k + 1);
                        end else begin
                            m0_v[k] <= max_vec[(2*k)*32+:32];
                            m0_i[k] <= in_base_idx + 16'(2*k);
                        end
                    end
                end
                mv1 <= mv0;
                if (mv0) begin
                    for (integer k = 0; k < 2; k = k + 1) begin
                        if (fp32_gt(m0_v[2*k+1], m0_v[2*k])) begin
                            m1_v[k] <= m0_v[2*k+1]; m1_i[k] <= m0_i[2*k+1];
                        end else begin
                            m1_v[k] <= m0_v[2*k];   m1_i[k] <= m0_i[2*k];
                        end
                    end
                end
                mv2 <= mv1;
                if (mv1) begin
                    if (fp32_gt(m1_v[1], m1_v[0])) begin
                        m2_v <= m1_v[1]; m2_i <= m1_i[1];
                    end else begin
                        m2_v <= m1_v[0]; m2_i <= m1_i[0];
                    end
                end
                if (mv2) begin
                    if (fp32_gt(m2_v, max_result)) begin
                        max_result    <= m2_v;
                        argmax_result <= m2_i;
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Shared-Exponent 60-Bit Q38 2-Band Ping-Pong FP32 SUM Accumulator (II=1)
    //    Exact representation: val * 2^(exp - 164)  (24b mant + 14 guard = Q38 + 22b headroom)
    // -------------------------------------------------------------------------
    function automatic [5:0] clz60(input [59:0] v);
        reg        h32, h16, h8, h4, h2;
        reg [31:0] v32;
        reg [15:0] v16;
        reg [7:0]  v8;
        reg [3:0]  v4;
        reg [1:0]  v2;
        begin
            h32 = |v[59:28];
            v32 = h32 ? v[59:28] : {v[27:0], 4'd0};
            h16 = |v32[31:16];
            v16 = h16 ? v32[31:16] : v32[15:0];
            h8  = |v16[15:8];
            v8  = h8  ? v16[15:8]  : v16[7:0];
            h4  = |v8[7:4];
            v4  = h4  ? v8[7:4]    : v8[3:0];
            h2  = |v4[3:2];
            v2  = h2  ? v4[3:2]    : v4[1:0];
            clz60 = {~h32, ~h16, ~h8, ~h4, ~h2, ~v2[1]};
        end
    endfunction

    localparam [2:0] F_IDLE  = 3'd0,
                     F_DRAIN = 3'd1,
                     F_FOLD0 = 3'd2,
                     F_FOLD1 = 3'd3,
                     F_PACK0 = 3'd4,
                     F_PACK1 = 3'd5,
                     F_DONE  = 3'd6;

    reg [2:0] fstate;
    wire      sum_accept = in_valid && !in_is_max && in_ready;

    // Stage 0 combinational: Unpack 8 lanes + 8x 17x17 unsigned DSP48E2 squarer (1 DSP/lane -> PREG!)
    reg [7:0]  u_sgn, u_sub;
    reg [7:0]  u_exp  [0:7];
    reg [23:0] u_mant [0:7];
    reg [7:0]  u_nan, u_pinf, u_ninf;
    wire [33:0] sq_prod_c [0:7];

    for (genvar gl = 0; gl < 8; gl = gl + 1) begin : g_sq
        wire [16:0] sq_m17 = {1'b1, in_vec[32*gl+7 +: 16]};
        wire [33:0] sq_p = sq_m17 * sq_m17;
        assign sq_prod_c[gl] = sq_p;
    end

    always @* begin
        for (integer l = 0; l < 8; l = l + 1) begin : unp_l
            reg [31:0] v;
            reg [7:0]  e;
            reg [22:0] f;
            reg        is_sp, is_z;
            v        = in_vec[32*l+:32];
            e        = v[30:23];
            f        = v[22:0];
            is_sp    = (e == 8'hff);
            is_z     = (e == 8'd0) && (f == 23'd0);
            u_sgn[l] = v[31];
            u_sub[l] = (e == 8'd0);
            u_nan[l] = is_sp && (f != 23'd0);
            u_pinf[l]= is_sp && (f == 23'd0) && !v[31];
            u_ninf[l]= is_sp && (f == 23'd0) &&  v[31];
            if (is_sp || is_z) begin
                u_exp[l]  = 8'd0;
                u_mant[l] = 24'd0;
            end else if (e == 8'd0) begin
                u_exp[l]  = 8'd1;
                u_mant[l] = {1'b0, f};
            end else begin
                u_exp[l]  = e;
                u_mant[l] = {1'b1, f};
            end
        end
    end

    // Stage 0 -> 0b regs (s0_sq_prod packs cleanly into DSP48E2 PREG!)
    reg        sv0, s0_sq_mode;
    reg [7:0]  s0_raw_sgn, s0_raw_sub, s0_raw_nan, s0_raw_pinf, s0_raw_ninf;
    reg [7:0]  s0_raw_exp  [0:7];
    reg [23:0] s0_raw_mant [0:7];
    reg [33:0] s0_sq_prod  [0:7];

    // Stage 0b combinational: Select raw vs x^2 + compute primary beat_max_e & secondary beat_sec_e!
    reg [7:0]  eff_sgn, eff_nan, eff_pinf, eff_ninf;
    reg [7:0]  eff_exp  [0:7];
    reg [23:0] eff_mant [0:7];
    always @* begin
        for (integer l = 0; l < 8; l = l + 1) begin : sq_sel_l
            reg signed [9:0] sq_e_raw;
            sq_e_raw = $signed({1'b0, s0_raw_exp[l], 1'b0}) - 10'sd127 + (s0_sq_prod[l][33] ? 10'sd1 : 10'sd0);
            if (!s0_sq_mode) begin
                eff_sgn[l]  = s0_raw_sgn[l];
                eff_exp[l]  = s0_raw_exp[l];
                eff_mant[l] = s0_raw_mant[l];
                eff_nan[l]  = s0_raw_nan[l];
                eff_pinf[l] = s0_raw_pinf[l];
                eff_ninf[l] = s0_raw_ninf[l];
            end else begin
                eff_sgn[l]  = 1'b0;
                eff_nan[l]  = s0_raw_nan[l];
                eff_ninf[l] = 1'b0;
                if (s0_raw_nan[l]) begin
                    eff_pinf[l] = 1'b0;
                    eff_exp[l]  = 8'd0;
                    eff_mant[l] = 24'd0;
                end else if (s0_raw_pinf[l] || s0_raw_ninf[l]) begin
                    eff_pinf[l] = 1'b1;
                    eff_exp[l]  = 8'd0;
                    eff_mant[l] = 24'd0;
                end else if (s0_raw_sub[l] || (s0_raw_exp[l] == 8'd0) || (sq_e_raw <= 10'sd0)) begin
                    eff_pinf[l] = 1'b0;
                    eff_exp[l]  = 8'd0;
                    eff_mant[l] = 24'd0;
                end else if (sq_e_raw >= 10'sd255) begin
                    eff_pinf[l] = 1'b1;
                    eff_exp[l]  = 8'd0;
                    eff_mant[l] = 24'd0;
                end else begin
                    eff_pinf[l] = 1'b0;
                    eff_exp[l]  = sq_e_raw[7:0];
                    eff_mant[l] = s0_sq_prod[l][33] ? s0_sq_prod[l][33:10] : s0_sq_prod[l][32:9];
                end
            end
        end
    end

    wire [7:0] em0 = (eff_exp[0] >= eff_exp[1]) ? eff_exp[0] : eff_exp[1];
    wire [7:0] em1 = (eff_exp[2] >= eff_exp[3]) ? eff_exp[2] : eff_exp[3];
    wire [7:0] em2 = (eff_exp[4] >= eff_exp[5]) ? eff_exp[4] : eff_exp[5];
    wire [7:0] em3 = (eff_exp[6] >= eff_exp[7]) ? eff_exp[6] : eff_exp[7];
    wire [7:0] em4 = (em0 >= em1) ? em0 : em1;
    wire [7:0] em5 = (em2 >= em3) ? em2 : em3;
    wire [7:0] beat_max_e_c = (em4 >= em5) ? em4 : em5;

    // Stage 0a regs (splits DSP PREG + 1st MAX tree from 2nd Band-L MAX tree -> >250 MHz routed!)
    reg        sv0a;
    reg [7:0]  s0a_sgn;
    reg [7:0]  s0a_exp  [0:7];
    reg [23:0] s0a_mant [0:7];
    reg [7:0]  s0a_max_e;
    reg        s0a_nan, s0a_pinf, s0a_ninf;

    // Stage 0b combinational: Band-L secondary max exponent from registered s0a_max_e & s0a_exp
    wire [7:0] diff_hi_c0b [0:7];
    wire [7:0] in_lo_c0b;
    wire [7:0] lo_e [0:7];
    for (genvar gl = 0; gl < 8; gl = gl + 1) begin : g_loe
        assign diff_hi_c0b[gl] = s0a_max_e - s0a_exp[gl];
        assign in_lo_c0b[gl]   = (s0a_exp[gl] != 8'd0) && (diff_hi_c0b[gl] >= 8'd38);
        assign lo_e[gl]        = in_lo_c0b[gl] ? s0a_exp[gl] : 8'd0;
    end
    wire [7:0] sm0 = (lo_e[0] >= lo_e[1]) ? lo_e[0] : lo_e[1];
    wire [7:0] sm1 = (lo_e[2] >= lo_e[3]) ? lo_e[2] : lo_e[3];
    wire [7:0] sm2 = (lo_e[4] >= lo_e[5]) ? lo_e[4] : lo_e[5];
    wire [7:0] sm3 = (lo_e[6] >= lo_e[7]) ? lo_e[6] : lo_e[7];
    wire [7:0] sm4 = (sm0 >= sm1) ? sm0 : sm1;
    wire [7:0] sm5 = (sm2 >= sm3) ? sm2 : sm3;
    wire [7:0] beat_sec_e_c = (sm4 >= sm5) ? sm4 : sm5;

    // Stage 0b -> 1 regs
    reg        sv0b;
    reg [7:0]  s0b_sgn, s0b_in_lo;
    reg [7:0]  s0b_exp     [0:7];
    reg [7:0]  s0b_diff_hi [0:7];
    reg [23:0] s0b_mant    [0:7];
    reg [7:0]  s0b_max_e, s0b_sec_e;
    reg        s0b_nan, s0b_pinf, s0b_ninf;

    // Stage 1 combinational: Single Q38 barrel shifter per lane (aligns Band H to max_e OR Band L to sec_e!)
    reg signed [38:0] aln_c1 [0:7];
    always @* begin
        for (integer l = 0; l < 8; l = l + 1) begin : aln_l
            reg [7:0]  sh_amt;
            reg [37:0] mag_sh;
            sh_amt = s0b_in_lo[l] ? (s0b_sec_e - s0b_exp[l]) : s0b_diff_hi[l];
            if ((s0b_exp[l] == 8'd0) || (sh_amt >= 8'd38))
                mag_sh = 38'd0;
            else
                mag_sh = ({s0b_mant[l], 14'd0}) >> sh_amt[5:0];
            aln_c1[l] = s0b_sgn[l] ? -$signed({1'b0, mag_sh}) : $signed({1'b0, mag_sh});
        end
    end

    // Stage 1 -> 2 regs
    reg               sv1;
    reg signed [38:0] s1_aln [0:7];
    reg [7:0]         s1_is_lo;
    reg [7:0]         s1_max_e, s1_sec_e;
    reg               s1_nan, s1_pinf, s1_ninf;

    // Stage 2 combinational: Dual 8-to-1 balanced signed integer adder trees (Band H & Band L -> 42-bit signed)
    wire signed [38:0] hi_l [0:7];
    wire signed [38:0] lo_l [0:7];
    for (genvar gl = 0; gl < 8; gl = gl + 1) begin : g_split
        assign hi_l[gl] = s1_is_lo[gl] ? 39'sd0 : s1_aln[gl];
        assign lo_l[gl] = s1_is_lo[gl] ? s1_aln[gl] : 39'sd0;
    end
    wire signed [39:0] th0_0 = {hi_l[0][38], hi_l[0]} + {hi_l[1][38], hi_l[1]};
    wire signed [39:0] th0_1 = {hi_l[2][38], hi_l[2]} + {hi_l[3][38], hi_l[3]};
    wire signed [39:0] th0_2 = {hi_l[4][38], hi_l[4]} + {hi_l[5][38], hi_l[5]};
    wire signed [39:0] th0_3 = {hi_l[6][38], hi_l[6]} + {hi_l[7][38], hi_l[7]};
    wire signed [40:0] th1_0 = {th0_0[39], th0_0} + {th0_1[39], th0_1};
    wire signed [40:0] th1_1 = {th0_2[39], th0_2} + {th0_3[39], th0_3};
    wire signed [41:0] beat_sum_hi_c2 = {th1_0[40], th1_0} + {th1_1[40], th1_1};

    wire signed [39:0] tl0_0 = {lo_l[0][38], lo_l[0]} + {lo_l[1][38], lo_l[1]};
    wire signed [39:0] tl0_1 = {lo_l[2][38], lo_l[2]} + {lo_l[3][38], lo_l[3]};
    wire signed [39:0] tl0_2 = {lo_l[4][38], lo_l[4]} + {lo_l[5][38], lo_l[5]};
    wire signed [39:0] tl0_3 = {lo_l[6][38], lo_l[6]} + {lo_l[7][38], lo_l[7]};
    wire signed [40:0] tl1_0 = {tl0_0[39], tl0_0} + {tl0_1[39], tl0_1};
    wire signed [40:0] tl1_1 = {tl0_2[39], tl0_2} + {tl0_3[39], tl0_3};
    wire signed [41:0] beat_sum_lo_c2 = {tl1_0[40], tl1_0} + {tl1_1[40], tl1_1};

    // Exact cancellation fallback: if Band H cancels completely to 0, promote Band L (sec_e) with 0 loss!
    wire               use_lo_c2 = (beat_sum_hi_c2 == 42'sd0) && (beat_sum_lo_c2 != 42'sd0);
    wire signed [41:0] beat_sum_c2 = use_lo_c2 ? beat_sum_lo_c2 : beat_sum_hi_c2;
    wire [7:0]         beat_exp_c2 = use_lo_c2 ? s1_sec_e : s1_max_e;
    wire               beat_nz_c2  = (beat_sum_hi_c2 != 42'sd0) || (beat_sum_lo_c2 != 42'sd0);

    // Stage 2 -> 3a regs
    reg               sv2;
    reg signed [41:0] s2_sum;
    reg [7:0]         s2_max_e;
    reg               s2_nz;
    reg               s2_nan, s2_pinf, s2_ninf;

    // 2-Slot Ping-Pong 60-bit Q38 Shared-Exponent Accumulator + Special Flags
    reg signed [59:0] slot_val [0:1];
    reg [7:0]         slot_exp [0:1];
    reg [1:0]         slot_nz;
    reg               acc_tog;
    reg               acc_nan, acc_pinf, acc_ninf;

    // Stage 3a combinational: Shared single 60-bit aligner (normal accumulate OR final fold!)
    wire               is_fold0 = (fstate == F_FOLD0);
    wire signed [59:0] al_lhs_v = is_fold0 ? slot_val[0] : slot_val[acc_tog];
    wire [7:0]         al_lhs_e = is_fold0 ? slot_exp[0] : slot_exp[acc_tog];
    wire               al_lhs_nz= is_fold0 ? slot_nz[0]  : slot_nz[acc_tog];
    wire signed [59:0] al_rhs_v = is_fold0 ? slot_val[1] : {{18{s2_sum[41]}}, s2_sum};
    wire [7:0]         al_rhs_e = is_fold0 ? slot_exp[1] : s2_max_e;
    wire               al_rhs_nz= is_fold0 ? slot_nz[1]  : s2_nz;

    // Compute both directed unsigned differences on unselected operands.
    // The borrow decides the winner. No carry input can depend on that decision.
    (* keep = "true" *) wire [8:0] red_rl;
    (* keep = "true" *) wire [7:0] red_lr;
    assign red_rl = {1'b0,al_rhs_e} - {1'b0,al_lhs_e};
    assign red_lr = al_lhs_e - al_rhs_e;
    wire               rhs_ge_lhs = !al_lhs_nz || (al_rhs_nz && !red_rl[8]);
    wire signed [59:0] big_v      = rhs_ge_lhs ? al_rhs_v  : al_lhs_v;
    wire signed [59:0] sml_v      = rhs_ge_lhs ? al_lhs_v  : al_rhs_v;
    wire [7:0]         big_e      = rhs_ge_lhs ? al_rhs_e  : al_lhs_e;
    wire               sml_nz     = rhs_ge_lhs ? al_lhs_nz : al_rhs_nz;
    wire [7:0]         sh_diff    = rhs_ge_lhs ? red_rl[7:0] : red_lr;
    wire signed [59:0] sml_sh     = (!sml_nz || (sh_diff >= 8'd60)) ? 60'sd0 : (sml_v >>> sh_diff[5:0]);
    wire               both_zero  = !al_lhs_nz && !al_rhs_nz;
    wire signed [59:0] al_a_c     = both_zero ? 60'sd0 : big_v;
    wire signed [59:0] al_b_c     = both_zero ? 60'sd0 : sml_sh;
    wire [7:0]         al_e_c     = both_zero ? 8'd0   : big_e;

    // Stage 3a -> 3b regs
    reg               sv3a;
    reg               s3a_slot;
    reg signed [59:0] s3a_a, s3a_b;
    reg [7:0]         s3a_exp;

    wire signed [59:0] s3b_sum = s3a_a + s3a_b;

    // Fold & Pack pipeline regs
    reg signed [59:0] final_val_r;
    reg [7:0]         final_exp_r;
    reg               p0_sign, p0_zero;
    reg [2:0]         p0_lz_lo;
    reg [59:0]        p0_norm_c;
    reg signed [10:0] p0_biased_e;
    reg [31:0]        final_sum_r;

    // Pack Stage P0 combinational (Q38: 1.0*2^(e-127) sits at bit 37 -> biased_e = final_exp_r + lead - 37)
    wire              p0_sgn_c  = final_val_r[59];
    wire [59:0]       p0_abs_c  = p0_sgn_c ? (60'd0 - final_val_r) : final_val_r;
    wire [5:0]        p0_lz_c   = clz60(p0_abs_c);
    wire [5:0]        p0_lead_c = 6'd59 - p0_lz_c;
    reg  [59:0]       p0_csh_c;
    always @* begin
        case (p0_lz_c[5:3])
            3'd0: p0_csh_c = p0_abs_c;
            3'd1: p0_csh_c = {p0_abs_c[51:0], 8'd0};
            3'd2: p0_csh_c = {p0_abs_c[43:0], 16'd0};
            3'd3: p0_csh_c = {p0_abs_c[35:0], 24'd0};
            3'd4: p0_csh_c = {p0_abs_c[27:0], 32'd0};
            3'd5: p0_csh_c = {p0_abs_c[19:0], 40'd0};
            3'd6: p0_csh_c = {p0_abs_c[11:0], 48'd0};
            default: p0_csh_c = {p0_abs_c[3:0], 56'd0};
        endcase
    end
    wire signed [10:0] p0_be_c = $signed({3'd0, final_exp_r}) + $signed({5'd0, p0_lead_c}) - 11'sd37;

    // Pack Stage P1 combinational: Fine shift + RNE rounding + IEEE-754 special cases
    wire [59:0] norm_p1   = p0_norm_c << p0_lz_lo;
    wire [23:0] mant_p1   = norm_p1[59:36];
    wire        grd_p1    = norm_p1[35];
    wire        stk_p1    = |norm_p1[34:0];
    wire        rup_p1    = grd_p1 && (stk_p1 || mant_p1[0]);
    wire [24:0] mrnd_p1   = {1'b0, mant_p1} + {24'd0, rup_p1};
    wire [7:0]  ernd_p1   = p0_biased_e[7:0] + {7'd0, mrnd_p1[24]};

    reg  [31:0] packed_p1;
    always @* begin : pack_p1_blk
        reg signed [10:0] sub_sh;
        reg [4:0]         sh5;
        reg [25:0]        sub_raw, sub_shv;
        reg [25:0]        sub_lost_mask;
        reg               sub_stk, sub_grd, sub_rup;
        reg [23:0]        sub_rnd;
        // Only the subnormal path consumes these combinational temporaries.
        sub_sh = '0;
        sh5 = '0;
        sub_raw = '0;
        sub_shv = '0;
        sub_lost_mask = '0;
        sub_stk = 1'b0;
        sub_grd = 1'b0;
        sub_rup = 1'b0;
        sub_rnd = '0;
        if (acc_nan || (acc_pinf && acc_ninf)) begin
            packed_p1 = 32'h7fc00000;
        end else if (acc_pinf) begin
            packed_p1 = 32'h7f800000;
        end else if (acc_ninf) begin
            packed_p1 = 32'hff800000;
        end else if (p0_zero) begin
            packed_p1 = 32'h00000000;
        end else if (p0_biased_e >= 11'sd255) begin
            packed_p1 = {p0_sign, 8'hff, 23'd0};
        end else if (p0_biased_e <= 11'sd0) begin
            sub_sh = 11'sd1 - p0_biased_e;
            if (sub_sh >= 11'sd25) begin
                packed_p1 = {p0_sign, 31'd0};
            end else begin
                sh5           = sub_sh[4:0];
                sub_raw       = {norm_p1[59:35], |norm_p1[34:0]};
                sub_shv       = sub_raw >> sh5;
                sub_lost_mask = (26'd1 << sh5) - 26'd1;
                sub_stk       = sub_shv[0] || (|(sub_raw & sub_lost_mask));
                sub_grd       = sub_shv[1];
                sub_rup       = sub_grd && (sub_stk || sub_shv[2]);
                sub_rnd       = {1'b0, sub_shv[24:2]} + {23'd0, sub_rup};
                if (sub_rnd[23]) packed_p1 = {p0_sign, 8'd1, 23'd0};
                else             packed_p1 = {p0_sign, 8'd0, sub_rnd[22:0]};
            end
        end else if ((p0_biased_e == 11'sd254) && mrnd_p1[24]) begin
            packed_p1 = {p0_sign, 8'hff, 23'd0};
        end else begin
            packed_p1 = {p0_sign, ernd_p1, mrnd_p1[22:0]};
        end
    end

    assign in_ready        = rst_n && (fstate == F_IDLE);
    assign sum_busy        = sv0 || sv0a || sv0b || sv1 || sv2 || sv3a || (fstate != F_IDLE);
    assign sum_flush_valid = (fstate == F_DONE);
    assign sum_result      = final_sum_r;

    always @(posedge clk) begin
        if (!rst_n) begin
            fstate <= F_IDLE;
            sv0 <= 1'b0; sv0a <= 1'b0; sv0b <= 1'b0; sv1 <= 1'b0; sv2 <= 1'b0; sv3a <= 1'b0;
            s0_sq_mode <= 1'b0;
            s0_raw_sgn <= 8'd0; s0_raw_sub <= 8'd0; s0_raw_nan <= 8'd0; s0_raw_pinf <= 8'd0; s0_raw_ninf <= 8'd0;
            s0a_sgn <= 8'd0; s0a_max_e <= 8'd0; s0a_nan <= 1'b0; s0a_pinf <= 1'b0; s0a_ninf <= 1'b0;
            s0b_sgn <= 8'd0; s0b_in_lo <= 8'd0; s0b_max_e <= 8'd0; s0b_sec_e <= 8'd0;
            s0b_nan <= 1'b0; s0b_pinf <= 1'b0; s0b_ninf <= 1'b0;
            for (integer i = 0; i < 8; i = i + 1) begin
                s0_raw_exp[i] <= 8'd0; s0_raw_mant[i] <= 24'd0; s0_sq_prod[i] <= 34'd0;
                s0a_exp[i] <= 8'd0; s0a_mant[i] <= 24'd0;
                s0b_exp[i] <= 8'd0; s0b_diff_hi[i] <= 8'd0; s0b_mant[i] <= 24'd0; s1_aln[i] <= 39'sd0;
            end
            s1_is_lo <= 8'd0; s1_max_e <= 8'd0; s1_sec_e <= 8'd0;
            s1_nan <= 1'b0; s1_pinf <= 1'b0; s1_ninf <= 1'b0;
            s2_sum <= 42'sd0; s2_max_e <= 8'd0; s2_nz <= 1'b0;
            s2_nan <= 1'b0; s2_pinf <= 1'b0; s2_ninf <= 1'b0;
            slot_val[0] <= 60'sd0; slot_val[1] <= 60'sd0;
            slot_exp[0] <= 8'd0;   slot_exp[1] <= 8'd0;
            slot_nz <= 2'b00; acc_tog <= 1'b0;
            acc_nan <= 1'b0; acc_pinf <= 1'b0; acc_ninf <= 1'b0;
            s3a_slot <= 1'b0; s3a_a <= 60'sd0; s3a_b <= 60'sd0; s3a_exp <= 8'd0;
            final_val_r <= 60'sd0; final_exp_r <= 8'd0;
            p0_sign <= 1'b0; p0_zero <= 1'b1; p0_lz_lo <= 3'd0; p0_norm_c <= 60'd0; p0_biased_e <= 11'sd0;
            final_sum_r <= 32'd0;
        end else if (sum_clear) begin
            fstate <= F_IDLE;
            sv0 <= 1'b0; sv0a <= 1'b0; sv0b <= 1'b0; sv1 <= 1'b0; sv2 <= 1'b0; sv3a <= 1'b0;
            slot_val[0] <= 60'sd0; slot_val[1] <= 60'sd0;
            slot_exp[0] <= 8'd0;   slot_exp[1] <= 8'd0;
            slot_nz <= 2'b00; acc_tog <= 1'b0;
            acc_nan <= 1'b0; acc_pinf <= 1'b0; acc_ninf <= 1'b0;
            final_sum_r <= 32'd0;
        end else begin
            // Stage 0: Unpack + DSP48E2 17x17 squarer -> PREG
            sv0 <= sum_accept;
            if (sum_accept) begin
                s0_sq_mode  <= in_sq_mode;
                s0_raw_sgn  <= u_sgn;
                s0_raw_sub  <= u_sub;
                s0_raw_nan  <= u_nan;
                s0_raw_pinf <= u_pinf;
                s0_raw_ninf <= u_ninf;
                for (integer i = 0; i < 8; i = i + 1) begin
                    s0_raw_exp[i]  <= u_exp[i];
                    s0_raw_mant[i] <= u_mant[i];
                    s0_sq_prod[i]  <= sq_prod_c[i];
                end
            end

            // Stage 0a: Select raw vs x^2 + find primary beat_max_e
            sv0a <= sv0;
            if (sv0) begin
                s0a_sgn   <= eff_sgn;
                s0a_max_e <= beat_max_e_c;
                s0a_nan   <= (|eff_nan) || ((|eff_pinf) && (|eff_ninf));
                s0a_pinf  <= |eff_pinf;
                s0a_ninf  <= |eff_ninf;
                for (integer i = 0; i < 8; i = i + 1) begin
                    s0a_exp[i]  <= eff_exp[i];
                    s0a_mant[i] <= eff_mant[i];
                end
            end

            // Stage 0b: Band-L diff_hi, in_lo, & secondary beat_sec_e
            sv0b <= sv0a;
            if (sv0a) begin
                s0b_sgn   <= s0a_sgn;
                s0b_in_lo <= in_lo_c0b;
                s0b_max_e <= s0a_max_e;
                s0b_sec_e <= beat_sec_e_c;
                s0b_nan   <= s0a_nan;
                s0b_pinf  <= s0a_pinf;
                s0b_ninf  <= s0a_ninf;
                for (integer i = 0; i < 8; i = i + 1) begin
                    s0b_exp[i]     <= s0a_exp[i];
                    s0b_diff_hi[i] <= diff_hi_c0b[i];
                    s0b_mant[i]    <= s0a_mant[i];
                end
            end

            // Stage 1: Single Q38 aligner per lane (Band H or Band L)
            sv1 <= sv0b;
            if (sv0b) begin
                s1_is_lo <= s0b_in_lo;
                s1_max_e <= s0b_max_e;
                s1_sec_e <= s0b_sec_e;
                s1_nan   <= s0b_nan;
                s1_pinf  <= s0b_pinf;
                s1_ninf  <= s0b_ninf;
                for (integer i = 0; i < 8; i = i + 1)
                    s1_aln[i] <= aln_c1[i];
            end

            // Stage 2: Dual Band H / Band L adder trees + exact cancellation fallback
            sv2 <= sv1;
            if (sv1) begin
                s2_sum   <= beat_sum_c2;
                s2_max_e <= beat_exp_c2;
                s2_nz    <= beat_nz_c2;
                s2_nan   <= s1_nan;
                s2_pinf  <= s1_pinf;
                s2_ninf  <= s1_ninf;
            end

            // Stage 3a (normal accumulate OR F_FOLD0)
            sv3a <= sv2;
            if (sv2) begin
                s3a_slot <= acc_tog;
                s3a_a    <= al_a_c;
                s3a_b    <= al_b_c;
                s3a_exp  <= al_e_c;
                acc_tog  <= ~acc_tog;
                acc_nan  <= acc_nan  || s2_nan || (acc_pinf && s2_ninf) || (acc_ninf && s2_pinf);
                acc_pinf <= acc_pinf || s2_pinf;
                acc_ninf <= acc_ninf || s2_ninf;
            end else if (fstate == F_FOLD0) begin
                s3a_a   <= al_a_c;
                s3a_b   <= al_b_c;
                s3a_exp <= al_e_c;
            end

            // Stage 3b (normal slot writeback)
            if (sv3a) begin
                slot_val[s3a_slot] <= s3b_sum;
                slot_exp[s3a_slot] <= s3a_exp;
                slot_nz[s3a_slot]  <= (s3b_sum != 60'sd0);
            end

            // Flush / Fold / Pack FSM
            case (fstate)
                F_IDLE: begin
                    if (sum_flush_req) begin
                        if (!sum_accept && !sv0 && !sv0a && !sv0b && !sv1 && !sv2)
                            fstate <= F_FOLD0;
                        else
                            fstate <= F_DRAIN;
                    end
                end
                F_DRAIN: begin
                    if (!sv0 && !sv0a && !sv0b && !sv1 && !sv2)
                        fstate <= F_FOLD0;
                end
                F_FOLD0: begin
                    fstate <= F_FOLD1;
                end
                F_FOLD1: begin
                    final_val_r <= s3b_sum;
                    final_exp_r <= s3a_exp;
                    fstate      <= F_PACK0;
                end
                F_PACK0: begin
                    p0_sign     <= p0_sgn_c;
                    p0_zero     <= (final_val_r == 60'sd0);
                    p0_lz_lo    <= p0_lz_c[2:0];
                    p0_norm_c   <= p0_csh_c;
                    p0_biased_e <= p0_be_c;
                    fstate      <= F_PACK1;
                end
                F_PACK1: begin
                    final_sum_r <= packed_p1;
                    fstate      <= F_DONE;
                end
                F_DONE: begin
                    fstate <= F_IDLE;
                end
                default: fstate <= F_IDLE;
            endcase
        end
    end
endmodule
