`ifndef OPENNPU_MORPH_PE_DSP_SLICE_SV
`define OPENNPU_MORPH_PE_DSP_SLICE_SV
`timescale 1ns/1ps
module opennpu_pe_dsp_slice #(
    parameter integer FOLD_ROLE      = 0, // 0=normal, 1=odd-fold(RSTA+hi3), 2=fold-mul-add(CREG+INMODE)
    parameter integer ENABLE_M1_FOLD = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               is_int8,
    input  wire               k_valid,
    input  wire               k_first,      // clears stripe acc on cycle 0 of K-stripe (or tile in INT8)
    input  wire               k_last,       // captures finished stripe sum into bfp_hold / triggers int8_out_valid
    input  wire signed [15:0] a_s16,        // BFP Q2.14 act, sign-ext INT8 act, or (sc_mant<<4) on FOLD_ROLE==2 scan
    input  wire signed [15:0] b0_s16,       // BFP Q2.14 weight, or sign-extended INT8 weight #0 from aligner
    input  wire signed [7:0]  b1_s8,        // WP486 INT8 weight #1, or raw odd w4_s8 in fold mode (0 otherwise via top SR)
    input  wire               fold_en,      // 1 during mode==3 compute (RSTA on role 1; masks v_p on role 2)
    input  wire               fold_mul_v,   // FOLD_ROLE==2: 1 during 4-cycle scan
    input  wire signed [22:0] fold_raw1_s23,// FOLD_ROLE==2: 23-bit signed raw odd-K sum from r=1 (0 when !fold_mul_v or sc_zero)
    input  wire signed [33:0] fold_even_s34,// FOLD_ROLE==2: 34-bit upper bits [37:4] of even-K sum (4 LSBs always 0!)
    output wire               bfp_hold_valid_d,
    output reg                bfp_hold_valid,
    output reg  signed [37:0] bfp_hold_sum, // exact 38-bit stripe sum captured on k_last (or fold result on role 2)
    output reg  [2:0]         bfp_hold_hi3, // FOLD_ROLE==1: p_r3[40:38] (0 on other roles)
    output wire               fold_out_valid,// FOLD_ROLE==2: 1 when bfp_hold_sum holds combined 38-bit fold sum
    output reg                int8_out_valid,
    output wire signed [31:0] int8_acc0,    // exact 0-ULP INT32 output col_even
    output wire signed [31:0] int8_acc1     // exact 0-ULP INT32 output col_odd
);
    localparam integer EFF_ROLE = (ENABLE_M1_FOLD != 0) ? FOLD_ROLE : 0;

    // Pipeline control lockstep with DSP48E2 A/D(s0) -> AD(s1) -> M(s2) -> P(s3)
    reg [3:0] v_p, first_p, last_p, i8_p;
    assign bfp_hold_valid_d = v_p[3] && !i8_p[3] && last_p[3];

    // Stage 0: Input regs (DSP A1, D, B1)
    reg signed [25:0] d_r0;
    reg signed [25:0] a_r0;
    reg signed [17:0] b_r0;

    // Stage 1: Pre-adder reg (DSP ADREG, B2)
    reg signed [26:0] ad_r1;
    reg signed [17:0] b_r1;

    // Stage 2: Multiply reg (DSP MREG) — ONLY m_r2 carries use_dsp="yes" so p_r3 (+ c_r2) absorbs into ONE DSP!
    reg signed [44:0] m_r2;

    // Stage 3: Accumulate / Output reg (DSP PREG — absorbed into same DSP48E2 as m_r2!)
    reg signed [47:0] p_r3;
    wire signed [47:0] m_ext_s2 = {{3{m_r2[44]}}, m_r2};

    // Stage 4: Single-CARRY8 WP486 dual-INT8 unpack + accumulate (p_r3[17] fused as CIN of i8_run1!)
    reg signed [28:0] i8_run0;
    reg signed [28:0] i8_run1;

    // Replace both data resets with one bit. Even an unmarked first
    // update after reset sees the same zero base as the original pair.
    (* max_fanout = 64 *) reg i8_seed;
    wire signed [28:0] i8_base0 = (first_p[3] || i8_seed) ? 29'sd0 : i8_run0;
    wire signed [28:0] i8_base1 = (first_p[3] || i8_seed) ? 29'sd0 : i8_run1;
    // Place DSP PREG p_r3 on LHS (CARRY8.DI) so first_p[3] gating folds into CARRY8.S LUT3 cleanly (58 LUTs/slice!)
    wire signed [28:0] i8_next0 = {{11{p_r3[17]}}, p_r3[17:0]} + i8_base0;
    wire signed [28:0] i8_next1 = {{11{p_r3[35]}}, p_r3[35:18]} + i8_base1 + {28'd0, p_r3[17]};

    assign int8_acc0 = {{3{i8_run0[28]}}, i8_run0};
    assign int8_acc1 = {{3{i8_run1[28]}}, i8_run1};

    // FOLD_ROLE == 2 dedicated CREG delay pipe & control shift chain (16 slices total)
    reg [4:0]         fm_p;
    reg signed [33:0] c_s0, c_s1;
    reg signed [47:0] c_r2;

    assign fold_out_valid = (EFF_ROLE == 2) ? fm_p[4] : 1'b0;

    wire v_in_eff = (EFF_ROLE == 2) ? (k_valid && !fold_en) : k_valid;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_p <= 4'd0; first_p <= 4'd0; last_p <= 4'd0; i8_p <= 4'd0;
            fm_p <= 5'd0;
            c_s0 <= 34'sd0; c_s1 <= 34'sd0; c_r2 <= 48'sd0;
            d_r0 <= 26'sd0; a_r0 <= 26'sd0; b_r0 <= 18'sd0;
            ad_r1 <= 27'sd0; b_r1 <= 18'sd0;
            m_r2 <= 45'sd0; p_r3 <= 48'sd0;
            bfp_hold_valid <= 1'b0;
            i8_seed <= 1'b1;
            int8_out_valid <= 1'b0;
        end else begin
            // Control shift chain
            v_p     <= {v_p[2:0],     v_in_eff};
            first_p <= {first_p[2:0], k_first};
            last_p  <= {last_p[2:0],  k_last};
            i8_p    <= {i8_p[2:0],    is_int8};

            // Stage 0 -> DSP A1/D/B1 (0 extra LUTs on all 176 Role-0 slices; top SR-clears b1 & f_s0_raw1!)
            if (EFF_ROLE == 2) begin
                // Role 2 (16 slices: r=2, c%4==0): b1_s8 & fold_raw1_s23 are mutually exclusive (SR-cleared when idle!)
                // -> d_r0[17:0] is a direct wire (0 LUTs) and d_r0[25:18] is 8 LUT2s (4 LUT6s/slice!),
                //    while a_r0 uses DSP hardened RSTA (0 LUTs)!
                d_r0[17:0]  <= fold_raw1_s23[17:0];
                d_r0[25:18] <= b1_s8 | {{3{fold_raw1_s23[22]}}, fold_raw1_s23[22:18]};
                if (fold_mul_v) a_r0 <= 26'sd0;
                else            a_r0 <= {{10{b0_s16[15]}}, b0_s16};
            end else begin
                d_r0 <= {b1_s8, 18'd0};
                if (EFF_ROLE == 1) begin
                    // Role 1 (64 r=1 slices): DSP hardened RSTA clears a_r0 when fold_en
                    if (fold_en) a_r0 <= 26'sd0;
                    else         a_r0 <= {{10{b0_s16[15]}}, b0_s16};
                end else begin
                    a_r0 <= {{10{b0_s16[15]}}, b0_s16};
                end
            end

            // b_r0 is 100% unchanged across all roles (Role 2 receives sc_mant<<4 via a_tile_q_r[cg][2])
            b_r0 <= {{2{a_s16[15]}}, a_s16};

            // Stage 1 -> DSP ADREG/B2 + hardened CREG (RSTC clears c_r2 when !fm_p[1] -> 0 fabric LUTs!)
            ad_r1 <= $signed({d_r0[25], d_r0}) + $signed({a_r0[25], a_r0});
            b_r1  <= b_r0;
            if (EFF_ROLE == 2) begin
                fm_p <= {fm_p[3:0], fold_mul_v};
                c_s0 <= fold_even_s34;
                c_s1 <= c_s0;
                if (!fm_p[1]) c_r2 <= 48'sd0;
                else          c_r2 <= {{10{c_s1[33]}}, c_s1, 4'd0};
            end

            // Stage 2 -> DSP MREG
            m_r2 <= ad_r1 * b_r1;

            // Stage 3 -> DSP PREG (exact single-DSP `((C) or P) + M` pattern -> 1 DSP48E2/slice, 0 extra DSPs!)
            if (EFF_ROLE == 2) begin
                if (fm_p[2] || v_p[2]) begin
                    if (fm_p[2] || i8_p[2] || first_p[2])
                        p_r3 <= m_ext_s2 + c_r2;
                    else
                        p_r3 <= p_r3 + m_ext_s2;
                end
            end else if (v_p[2]) begin
                if (i8_p[2] || first_p[2])
                    p_r3 <= m_ext_s2;
                else
                    p_r3 <= p_r3 + m_ext_s2;
            end

            // Stage 4 -> Stripe capture (BFP / Role 2 fold result) or dual-INT32 accumulation
            bfp_hold_valid <= bfp_hold_valid_d;
            int8_out_valid <= v_p[3] && i8_p[3] && last_p[3];
            if (v_p[3] && i8_p[3]) i8_seed <= 1'b0;
        end
    end

    // Reset flushes both valid pipelines and the scanner. All live
    // captures overwrite the entire word, including the role-1 high bits.
    always @(posedge clk) begin
        if ((EFF_ROLE == 2 && fm_p[3]) || bfp_hold_valid_d)
            bfp_hold_sum <= p_r3[37:0];
        if (EFF_ROLE != 1) bfp_hold_hi3 <= 3'd0;
        else if (bfp_hold_valid_d) bfp_hold_hi3 <= p_r3[40:38];
        if (v_p[3] && i8_p[3]) begin
            i8_run0 <= i8_next0;
            i8_run1 <= i8_next1;
        end
    end

`ifndef SYNTHESIS
    generate
        if (EFF_ROLE == 2) begin : g_role2_assert
            always @(posedge clk) if (rst_n) begin
                assert (!(fold_mul_v && k_valid && !fold_en))
                    else $fatal(1, "FOLD_DSP_ROLE2: fold_mul_v collided with non-fold k_valid!");
                assert (!(fold_mul_v && (b1_s8 != 8'sd0)))
                    else $fatal(1, "FOLD_DSP_ROLE2: fold_mul_v overlapped nonzero b1_s8=%h!", b1_s8);
                assert (!(!fold_mul_v && (fold_raw1_s23 != 23'sd0)))
                    else $fatal(1, "FOLD_DSP_ROLE2: nonzero fold_raw1_s23=%h when fold_mul_v==0!", fold_raw1_s23);
                assert (!(fm_p[2] && v_p[2]))
                    else $fatal(1, "FOLD_DSP_ROLE2: fm_p[2] collided with v_p[2]!");
                assert (!(v_p[2] && (c_r2 != 48'sd0)))
                    else $fatal(1, "FOLD_DSP_ROLE2: c_r2 nonzero during normal v_p[2]: %h", c_r2);
                assert (!(fm_p[3] && v_p[3] && !i8_p[3] && last_p[3]))
                    else $fatal(1, "FOLD_DSP_ROLE2: fm_p[3] collided with bfp_hold capture!");
            end
        end
    endgenerate
`endif
endmodule
`endif
