`timescale 1ns/1ps
module opennpu_record_check #(
    parameter logic [32:0] DDR_LIMIT  = 33'h080000000,
    parameter integer STRIP_LEGACY    = 1,
    parameter integer IMEM_DEPTH      = 256,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input wire clk, rst_n,
    input wire in_valid,
    output wire in_ready,
    input wire [511:0] in_data,
    output wire out_valid,
    input wire out_ready,
    output reg [511:0] out_data,
    output reg out_ok,
    output wire empty
);
    localparam [32:0] X_BYTES=33'd655360, W_BYTES=33'd524288;

    // 5-stage elastic pipeline handshake (II=1.000, clean stall/bubble-collapse, exact empty)
    reg s1_valid, s2_valid, stage3_valid, stage4_valid, stage5_valid;
    reg [511:0] s1_data, s2_data, stage3_data, stage4_data;
    wire stage5_ready = !stage5_valid || out_ready;
    wire stage4_ready = !stage4_valid || stage5_ready;
    wire stage3_ready = !stage3_valid || stage4_ready;
    wire s2_ready = !s2_valid || stage3_ready;
    assign in_ready  = !s1_valid || s2_ready;
    assign out_valid = stage5_valid;
    assign empty     = !s1_valid && !s2_valid && !stage3_valid && !stage4_valid && !stage5_valid;

    // -------------------------------------------------------------------------
    // Stage 1: Operand muxes & ports_ok pre-decode (0 DSPs; feeds DSP AREG/BREG)
    // -------------------------------------------------------------------------
    wire s1_ports_ok;
    opennpu_record_ports #(
        .STRIP_LEGACY    (STRIP_LEGACY),
        .ENABLE_ASIC_EXT (ENABLE_ASIC_EXT)
    ) ports(
        .record_data(s1_data), .valid(s1_ports_ok)
    );

    wire [1:0]  s1_lane = s1_data[57:56];
    wire [31:0] s1_op   = s1_data[95:64];
    wire [31:0] s1_flags = s1_data[127:96];
    wire [31:0] s1_arg2 = s1_data[159:128], s1_arg3 = s1_data[191:160], s1_arg4 = s1_data[223:192];
    wire [31:0] s1_arg5 = s1_data[255:224], s1_arg6 = s1_data[287:256], s1_arg7 = s1_data[319:288];
    wire [31:0] s1_arg8 = s1_data[351:320], s1_arg9 = s1_data[383:352];
    wire [31:0] s1_arg10 = s1_data[415:384], s1_arg11 = s1_data[447:416], s1_arg12 = s1_data[479:448];
    wire s1_pe         = s1_lane == 2'd0;
    wire s1_is_softmax = s1_op == 32'd15;
    wire s1_is_rms     = s1_lane == 2'd1 && s1_op == 32'd3;
    wire s1_is_rope    = s1_lane == 2'd1 && s1_op == 32'd11;
    wire s1_is_pack    = s1_lane == 2'd1 && s1_op == 32'd18;
    wire s1_is_norm    = s1_lane == 2'd1 && s1_op == 32'd16;
    wire s1_is_act     = s1_lane == 2'd1 && s1_op == 32'd14;
    wire [15:0] s1_rows = s1_arg2[15:0], s1_cols = s1_pe ? s1_arg2[31:16] : s1_arg3[15:0];
    wire [15:0] s1_prior_rows = s1_rows - 16'd1;
    wire s1_dma_dpb1   = s1_lane == 2'd2 && s1_flags[2];
    wire s1_indexed    = s1_lane == 2'd2 && s1_op == 32'd17;
    wire s1_dma_rows   = s1_lane == 2'd2 && !s1_indexed && !s1_dma_dpb1 && (s1_arg5 != 32'd0);
    wire [15:0] s1_dma_prior = s1_arg5[15:0] - 16'd1;
    wire [15:0] s1_prior_active_rows = s1_rows - s1_arg8[15:0] - 16'd1;
    wire [19:0] s1_a_step = s1_pe ? (s1_flags[10] ? {6'd0, s1_arg3[13:0]} : {5'd0, s1_arg3[13:0], 1'b0})
                                  : s1_is_rope ? s1_arg9[19:0] : s1_arg7[19:0];
    wire [19:0] s1_c_step = s1_pe ? s1_arg7[19:0] : s1_is_rope ? s1_arg10[19:0] : s1_is_softmax ? s1_arg9[19:0] : s1_arg8[19:0];
    wire [19:0] s1_b_step = s1_pe ? s1_a_step : s1_is_rope ? s1_arg11[19:0] : s1_is_softmax ? s1_arg8[19:0] :
                            (s1_is_norm || s1_is_rms) ? 20'd0 : s1_arg9[19:0];
    wire s1_pe_w4 = s1_pe && s1_flags[4];
    wire [19:0] s1_w4_panel_bytes = {2'd0, s1_arg3[13:5], 9'd0} + {5'd0, s1_arg3[13:5], 6'd0};

    // H2-B: Stage-1 VPU AGU extent stride inputs
    wire        s1_is_vpu        = (s1_lane == 2'd1) && (s1_op == 32'd21);
    wire        s1_is_win        = (s1_lane == 2'd2) && (s1_op == 32'd4) && s1_flags[7];
    wire [15:0] s1_vpu_rows      = s1_data[223:208]; // arg4[31:16]
    wire [15:0] s1_vpu_cols      = s1_data[207:192]; // arg4[15:0]
    wire [15:0] s1_vpu_prior     = (s1_vpu_rows != 16'd0) ? (s1_vpu_rows - 16'd1) : 16'd0;
    wire [19:0] s1_vpu_u8m_rb    = ({4'd0, s1_vpu_cols} + 20'd15) & 20'hffff0;
    wire [19:0] s1_vpu_bf16_rb   = ({3'd0, s1_vpu_cols, 1'b0} + 20'd15) & 20'hffff0;
    wire [19:0] s1_vpu_fp32_rb   = ({2'd0, s1_vpu_cols, 2'd0} + 20'd15) & 20'hffff0;
    wire [19:0] s1_vpu_in_rb     = s1_flags[21] ? s1_vpu_u8m_rb : (s1_flags[2] ? s1_vpu_bf16_rb : s1_vpu_fp32_rb);
    wire [19:0] s1_vpu_out_rb    = s1_flags[22] ? s1_vpu_u8m_rb : (s1_flags[3] ? s1_vpu_bf16_rb : s1_vpu_fp32_rb);
    wire [19:0] s1_vpu_in_st     = (s1_arg9[31:16] != 16'd0) ? {4'd0, s1_arg9[31:16]} : s1_vpu_in_rb;
    wire [19:0] s1_vpu_out_st    = (s1_arg9[15:0]  != 16'd0) ? {4'd0, s1_arg9[15:0]}  : s1_vpu_out_rb;
    wire [19:0] s1_vpu_u8m_st    = (s1_arg11[15:0] != 16'd0) ? {4'd0, s1_arg11[15:0]} : s1_vpu_u8m_rb;

    // H2-A: Stage-1 OP4 4D Window exact wide non-wrapping inputs
    wire [15:0] s1_win_kh_m1     = (s1_arg5[15:0]  != 16'd0) ? (s1_arg5[15:0]  - 16'd1) : 16'd0;
    wire [15:0] s1_win_ow_m1     = (s1_arg5[31:16] != 16'd0) ? (s1_arg5[31:16] - 16'd1) : 16'd0;
    wire [15:0] s1_win_eff_oh    = (s1_arg10[15:0] == 16'd0) ? 16'd1 : s1_arg10[15:0];
    wire [15:0] s1_win_oh_m1     = s1_win_eff_oh - 16'd1;
    wire [7:0]  s1_win_eff_sh    = (s1_arg11[27:20] == 8'd0) ? 8'd1 : s1_arg11[27:20];
    wire [15:0] s1_win_in_h      = s1_arg10[31:16];
    wire [3:0]  s1_win_pad_top   = s1_arg11[31:28];
    wire [15:0] s1_win_in_hm1    = (s1_win_in_h != 16'd0) ? (s1_win_in_h - 16'd1) : 16'd0;

    wire [15:0] s1_m0_a = s1_is_vpu ? s1_vpu_prior : s1_is_win ? s1_win_oh_m1 : s1_prior_rows;
    wire [19:0] s1_m0_b = s1_is_vpu ? s1_vpu_in_st : s1_is_win ? s1_arg12[19:0] : s1_arg11[19:0];

    wire [15:0] s1_m1_a = s1_is_vpu ? s1_vpu_prior :
                          s1_is_win ? s1_win_kh_m1 :
                          (s1_indexed || s1_dma_rows) ? s1_dma_prior :
                          s1_pe ? s1_rows : s1_prior_rows;
    wire [23:0] s1_m1_b = s1_is_vpu ? {4'd0, s1_vpu_out_st} :
                          s1_is_win ? {4'd0, s1_arg7[19:0]} :
                          s1_indexed ? s1_arg6[23:0] :
                          {4'd0, (s1_dma_rows ? s1_arg6[19:0] : s1_a_step)};

    wire [15:0] s1_m2_a = s1_is_vpu ? s1_vpu_prior :
                          s1_is_win ? s1_win_ow_m1 :
                          s1_pe_w4  ? {5'd0, s1_cols[15:5]} :
                          s1_dma_rows ? s1_dma_prior :
                          s1_is_pack  ? s1_arg3[31:16] :
                          s1_pe       ? s1_cols :
                          s1_is_act   ? s1_rows :
                          s1_is_rope  ? s1_prior_active_rows : s1_prior_rows;
    wire [19:0] s1_m2_b = s1_is_vpu ? s1_vpu_u8m_st :
                          s1_is_win ? s1_arg9[19:0] :
                          s1_pe_w4  ? s1_w4_panel_bytes :
                          s1_dma_rows ? s1_arg7[19:0] :
                          s1_is_pack  ? {3'd0, s1_cols, 1'b0} :
                          s1_is_act   ? {4'd0, s1_cols} : s1_b_step;

    wire [15:0] s1_m3_a = s1_is_win ? (s1_flags[8] ? s1_arg5[31:16] : s1_win_ow_m1) : s1_prior_rows;
    wire [19:0] s1_m3_b = s1_is_win ? (s1_flags[8] ? {4'd0, s1_arg4[15:0]} : s1_arg8[19:0]) : s1_c_step;

    wire [15:0] s1_m4_a = s1_win_oh_m1;
    wire [19:0] s1_m4_b = s1_flags[9] ? {12'd0, s1_win_eff_sh} : s1_arg11[19:0];

    wire [15:0] s1_m5_a = s1_win_kh_m1;
    wire [19:0] s1_m5_b = s1_arg6[19:0];

    // -------------------------------------------------------------------------
    // Stage 2: 6 pure registered-input/registered-output DSP48E2 multiplies (AREG=1, BREG=1, PREG=1)
    // -------------------------------------------------------------------------
    reg         s2_ports_ok;
    reg [15:0]  s2_m0_a, s2_m1_a, s2_m2_a, s2_m3_a, s2_m4_a, s2_m5_a;
    reg [19:0]  s2_m0_b, s2_m2_b, s2_m3_b, s2_m4_b, s2_m5_b;
    reg [23:0]  s2_m1_b;
    reg [15:0]  s2_win_kh_m1, s2_win_in_h, s2_win_in_hm1;
    reg [3:0]   s2_win_pad_top;

    wire [35:0] s2_m0_p = {20'd0, s2_m0_a} * {16'd0, s2_m0_b};
    wire [39:0] s2_m1_p = {24'd0, s2_m1_a} * {16'd0, s2_m1_b};
    wire [35:0] s2_m2_p = {20'd0, s2_m2_a} * {16'd0, s2_m2_b};
    wire [35:0] s2_m3_p = {20'd0, s2_m3_a} * {16'd0, s2_m3_b};
    wire [35:0] s2_m4_p = {20'd0, s2_m4_a} * {16'd0, s2_m4_b};
    wire [35:0] s2_m5_p = {20'd0, s2_m5_a} * {16'd0, s2_m5_b};

    // -------------------------------------------------------------------------
    // Stage 3: Span sums, win_iy_max clamp, and win_pad_base pre-addition (0 DSPs)
    // -------------------------------------------------------------------------
    reg         stage3_ports_ok;
    reg [35:0]  stage3_m0_p, stage3_m2_p, stage3_m3_p, stage3_m4_p, stage3_m5_p;
    reg [39:0]  stage3_m1_p;
    reg [15:0]  stage3_win_kh_m1, stage3_win_in_h, stage3_win_in_hm1;
    reg [3:0]   stage3_win_pad_top;

    wire        stage3_flag8         = stage3_data[104];
    wire [31:0] stage3_arg2          = stage3_data[159:128];
    wire [19:0] stage3_arg6_lo       = stage3_data[275:256];
    wire [11:0] stage3_arg13_lo      = stage3_data[491:480];
    wire [24:0] stage3_win_iy_reach  = stage3_m4_p[24:0] + {9'd0, stage3_win_kh_m1};
    wire        stage3_win_pad_noddr = (stage3_win_in_h == 16'd0) || (stage3_win_iy_reach < {21'd0, stage3_win_pad_top});
    wire [24:0] stage3_win_iy_cand   = stage3_win_pad_noddr ? 25'd0 : (stage3_win_iy_reach - {21'd0, stage3_win_pad_top});
    wire [15:0] stage3_win_iy_max    = (stage3_win_iy_cand < {9'd0, stage3_win_in_hm1}) ? stage3_win_iy_cand[15:0] : stage3_win_in_hm1;
    wire [39:0] stage3_win_sram_span = {4'd0, stage3_m0_p} + {4'd0, stage3_m1_p[35:0]} + {4'd0, stage3_m2_p};
    wire [39:0] stage3_win_ddr_span  = {4'd0, stage3_m4_p} + {4'd0, stage3_m5_p} + (stage3_flag8 ? 40'd0 : {4'd0, stage3_m3_p});
    wire [32:0] stage3_win_pad_base  = {1'b0, stage3_arg2} + {17'd0, stage3_arg13_lo, 4'd0};

    // -------------------------------------------------------------------------
    // Stage 4: Final bounds, alias checks & single AREG*BREG+CREG DSP -> Stage 5 out_ok FF
    // -------------------------------------------------------------------------
    reg         stage4_ports_ok;
    reg [35:0]  accumulator_offset;
    reg [39:0]  a_offset;
    reg [35:0]  b_offset, c_offset;
    reg [39:0]  win_sram_span, win_ddr_span;
    reg [15:0]  win_iy_max_r;
    reg [19:0]  win_arg6_r;
    reg [32:0]  win_pad_base_r;
    reg         win_pad_noddr;

    wire [1:0]  lane  = stage4_data[57:56];
    wire [31:0] flags = stage4_data[127:96];
    wire [31:0] arg2  = stage4_data[159:128], arg3  = stage4_data[191:160], arg4  = stage4_data[223:192];
    wire [31:0] arg5  = stage4_data[255:224], arg6  = stage4_data[287:256], arg7  = stage4_data[319:288], arg8 = stage4_data[351:320];
    wire [31:0] arg9  = stage4_data[383:352];
    wire [31:0] arg10 = stage4_data[415:384];
    wire [31:0] arg11 = stage4_data[447:416], arg12 = stage4_data[479:448], arg13 = stage4_data[511:480];
    wire pe            = lane == 2'd0;
    wire is_softmax    = stage4_data[95:64] == 32'd15;
    wire is_swiglu     = lane == 2'd1 && stage4_data[95:64] == 32'd6;
    wire is_binary     = lane == 2'd1 && (stage4_data[95:64] == 32'd13 || is_swiglu);
    wire is_rms        = lane == 2'd1 && stage4_data[95:64] == 32'd3;
    wire is_rope       = lane == 2'd1 && stage4_data[95:64] == 32'd11;
    wire is_pack       = lane == 2'd1 && stage4_data[95:64] == 32'd18;
    wire is_norm       = lane == 2'd1 && stage4_data[95:64] == 32'd16;
    wire is_activation = lane == 2'd1 && stage4_data[95:64] == 32'd14;
    wire [15:0] rows = arg2[15:0], columns = pe ? arg2[31:16] : arg3[15:0];
    wire dma_dpb1    = lane == 2'd2 && flags[2];
    wire indexed_dma = lane == 2'd2 && stage4_data[95:64] == 32'd17;
    wire dma_win     = lane == 2'd2 && stage4_data[95:64] == 32'd4 && flags[7];
    wire dma_op20    = lane == 2'd2 && stage4_data[95:64] == 32'd20;
    wire dma_op22    = (ENABLE_ASIC_EXT != 0) && (lane == 2'd2) && (stage4_data[95:64] == 32'd22);
    wire dma_rows    = lane == 2'd2 && !indexed_dma && !dma_dpb1 && !dma_win && !dma_op20 && !dma_op22 && arg5 != 32'd0;
    wire [15:0] prior_active_rows = rows - arg8[15:0] - 16'd1;
    wire [19:0] a_step = pe ? (flags[10] ? {6'd0, arg3[13:0]} : {5'd0, arg3[13:0], 1'b0}) : is_rope ? arg9[19:0] : arg7[19:0];
    wire [19:0] c_step = pe ? arg7[19:0] : is_rope ? arg10[19:0] : is_softmax ? arg9[19:0] : arg8[19:0];
    wire [19:0] b_step = pe ? a_step : is_rope ? arg11[19:0] : is_softmax ? arg8[19:0] :
                         (is_norm || is_rms) ? 20'd0 : arg9[19:0];
    wire is_mac   = is_binary && !is_swiglu && flags[8];
    wire pe_w4    = pe && flags[4];
    wire pe_morph = pe && (flags[13:8] != 6'd0);
    wire pe_int8  = pe && flags[10];
    wire [35:0] vpu_in_span  = accumulator_offset;
    wire [35:0] vpu_out_span = a_offset[35:0];
    wire [35:0] vpu_u8m_span = b_offset;

    wire [19:0] wide_row   = {2'd0, columns, 2'd0};
    wire [19:0] result_row = (pe ? flags[3] : flags[1] || is_rms) ? {3'd0, columns, 1'b0} : wide_row;
    wire [19:0] narrow_row = {3'd0, columns, 1'b0};
    wire compact_activation = is_activation && flags[4:2] == 3'd3;
    wire narrow_input = (is_binary && flags[3]) || is_rms || compact_activation || (is_activation && flags[5]);
    wire [19:0] a_row = ((narrow_input ? narrow_row : wide_row) + 20'd15) & 20'hffff0;
    wire b_is_scalar = is_binary && !is_swiglu && flags[5];
    wire [19:0] b_row = b_is_scalar ? 20'd16 : (((is_binary && flags[4]) || is_rms ? narrow_row : wide_row) + 20'd15) & 20'hffff0;
    wire [19:0] c_row = (result_row + 20'd15) & 20'hffff0;
    wire [36:0] a_end = {5'd0, arg4} + {1'b0, a_offset[35:0]} + (pe ? 37'd0 : {17'd0, a_row});
    wire [19:0] mask_row = ({4'd0, columns} + 20'd15) & 20'hffff0;
    wire [36:0] b_end = {5'd0, arg5} + {1'b0, b_offset} + (pe ? 37'd0 : is_softmax ? {17'd0, mask_row} : {17'd0, b_row});
    wire [36:0] c_end = {5'd0, arg6} + {1'b0, c_offset} + {17'd0, c_row};
    wire ac_alias = {5'd0, arg4} < c_end && {5'd0, arg6} < a_end;
    wire bc_alias = {5'd0, arg5} < c_end && {5'd0, arg6} < b_end;
    wire aligned = !(|(arg4[3:0] | arg5[3:0] | arg6[3:0] | arg7[3:0]));
    wire pe_legacy_ok = rows != 0 && (pe_w4 ? (rows <= 4 || rows[1:0] == 0) : rows[2:0] == 0) &&
               columns != 0 && (pe_w4 ? columns[4:0] == 0 : columns[3:0] == 0) &&
               (pe_w4 ? arg3 >= 32 : arg3 != 0) && arg3 <= 12288 && arg3[4:0] == 0 && arg7[31:20] == 0 && arg7 >= {12'd0, result_row} &&
               aligned && !(|(arg4[5:4] | arg5[5:4])) &&
               a_end <= {4'd0, X_BYTES} && b_end <= {4'd0, W_BYTES} && c_end <= {4'd0, X_BYTES} &&
               (flags[0] != flags[2] || !ac_alias);
    wire pe_morph_ok = rows != 0 && columns != 0 &&
               ((pe_w4 || pe_int8) ? columns[4:0] == 0 : columns[3:0] == 0) &&
               ((pe_w4 || pe_int8) ? (arg3 >= 32 && arg3[4:0] == 0) : (arg3 >= 16 && arg3[3:0] == 0)) &&
               arg3 <= 12288 && arg7[31:20] == 0 && arg7 >= {12'd0, result_row} &&
               aligned && !(|(arg4[5:4] | arg5[5:4])) &&
               a_end <= {4'd0, X_BYTES} && b_end <= {4'd0, W_BYTES} && c_end <= {4'd0, X_BYTES} &&
               (flags[0] != flags[2] || !ac_alias);
    wire pe_ok = pe_morph ? pe_morph_ok : pe_legacy_ok;
    wire ab_alias = {5'd0, arg4} < b_end && {5'd0, arg5} < a_end;
    wire mask_ok = flags[2] ? arg8 >= {12'd0, mask_row} && !ab_alias && !bc_alias : arg5 == 0 && arg8 == 0;
    wire [19:0] acc_row = flags[9] ? ((narrow_row + 20'd15) & 20'hffff0) : wide_row;
    wire [36:0] accumulator_end = {5'd0, arg10} + ((flags[9] && arg11 == 32'd0) ? 37'd0 : {1'b0, accumulator_offset}) + {17'd0, acc_row};
    wire mac_ok = !is_mac || ((flags[9] || rows > 1) && columns <= 512 && columns[2:0] == 0 && arg9 == 0 &&
                arg10[3:0] == 0 && arg11[3:0] == 0 && arg11[31:20] == 0 &&
                ((flags[9] && (rows == 1 || arg11 == 32'd0)) || arg11 >= {12'd0, acc_row}) &&
                accumulator_end <= {4'd0, X_BYTES} &&
                !({5'd0, arg6} < accumulator_end && {5'd0, arg10} < c_end));
    wire comp_ok = mac_ok && rows != 0 && columns != 0 && arg2[31:16] == 0 && arg3[31:16] == 0 &&
                 aligned && arg8[3:0] == 0 && arg9[3:0] == 0 && arg7[31:20] == 0 &&
                 arg8[31:20] == 0 && arg9[31:20] == 0 && arg7 >= {12'd0, a_row} && c_step >= c_row &&
                 a_end <= {4'd0, X_BYTES} && b_end <= {4'd0, X_BYTES} && c_end <= {4'd0, X_BYTES} && !ac_alias &&
                 (is_softmax ? columns <= 1152 && mask_ok && (!flags[7] ||
                  (rows == 1 && columns <= 128 && flags[6:3] == 0 && flags[1] &&
                   (flags[8] ? ((!arg11[2] || arg11[1]) && arg10[3:0] == 0 && {5'd0, arg10} + (arg11[2] ? 37'd32 : 37'd16) <= {4'd0, X_BYTES} &&
                    !({5'd0, arg10} < a_end && {5'd0, arg4} < {5'd0, arg10} + (arg11[2] ? 37'd32 : 37'd16)) &&
                    !({5'd0, arg10} < c_end && {5'd0, arg6} < {5'd0, arg10} + (arg11[2] ? 37'd32 : 37'd16)) &&
                    (!flags[2] || !({5'd0, arg10} < b_end && {5'd0, arg5} < {5'd0, arg10} + (arg11[2] ? 37'd32 : 37'd16)))) :
                    (arg10 == 32'hff800000 || arg10[30:23] != 8'hff)))) :
                  ((!is_swiglu && !b_is_scalar && arg9 == 0) || arg9 >= {12'd0, b_row}) && !bc_alias &&
                   (!b_is_scalar || (!flags[4] && columns <= 512)));
    wire [36:0] dma_ddr_end  = {5'd0, arg2} + {5'd0, arg4} + (dma_rows ? {1'b0, a_offset[35:0]} : 37'd0);
    wire [36:0] dma_sram_end = {5'd0, arg3} + {5'd0, arg4} + (dma_rows ? {1'b0, b_offset} : 37'd0);
    wire dma_linear_ok = arg4 != 0 && !(|(arg2[3:0] | arg3[3:0] | arg4[3:0])) &&
                (!dma_rows || (arg5 >= 2 && arg5[31:16] == 0 && !(|(arg6[3:0] | arg7[3:0])) &&
                              arg6[31:20] == 0 && arg7[31:20] == 0 && arg6 >= arg4 && arg7 >= arg4)) &&
                dma_ddr_end <= {4'd0, DDR_LIMIT} &&
                dma_sram_end <= {4'd0, (flags[1] ? X_BYTES : W_BYTES)};
    wire [31:0] dpb1_packets       = arg4 >> 8;
    wire [31:0] dpb1_right_packets = dpb1_packets - arg7;
    wire [31:0] dpb1_right_bytes   = arg5 - arg6;
    function automatic [32:0] packet_min(input [31:0] packets);
        packet_min = ({1'b0, packets} << 7) + ({1'b0, packets} << 6) + ({1'b0, packets} << 4);
    endfunction
    wire [32:0] dpb1_left_min  = packet_min(arg7);
    wire [32:0] dpb1_right_min = packet_min(dpb1_right_packets);
    wire opennpu_quarters_legal = arg7 >= 2 && dpb1_right_packets >= 2 &&
                              arg8 != 0 && arg8 < arg6 && arg9 != 0 && arg9 < dpb1_right_bytes &&
                              (arg8[3:0] | arg9[3:0]) == 0;
    wire dpb1_ok = (!flags[4] || opennpu_quarters_legal) && arg3[5:0] == 0 && arg4[7:0] == 0 && !(|(arg2[3:0] | arg5[3:0] | arg6[3:0])) &&
                 arg7 != 0 && arg7 <= 4096 && arg7 < dpb1_packets && dpb1_right_packets <= 4096 &&
                 arg6 < arg5 && arg5 < arg4 &&
                 {1'b0, arg6} >= dpb1_left_min && {1'b0, arg6} <= ({1'b0, arg7} << 8) + ({1'b0, arg7} << 4) &&
                 {1'b0, dpb1_right_bytes} >= dpb1_right_min &&
                 {1'b0, dpb1_right_bytes} <= ({1'b0, dpb1_right_packets} << 8) + ({1'b0, dpb1_right_packets} << 4) &&
                 {1'b0, arg2} + {1'b0, arg5} <= DDR_LIMIT && {1'b0, arg3} + {1'b0, arg4} <= W_BYTES;
    wire [40:0] indexed_ddr_end   = {9'd0, arg2} + {1'b0, a_offset} + {9'd0, arg4};
    wire [32:0] indexed_sram_end  = {1'b0, arg3} + {1'b0, arg4};
    wire [31:0] indexed_word_base = {arg7[31:4], 4'd0};
    wire indexed_ok = arg4 != 0 && arg5 != 0 && arg5[31:16] == 0 && arg6 >= arg4 &&
                    arg6[31:24] == 0 && !(|(arg2[3:0] | arg3[3:0] | arg4[3:0] | arg6[3:0] | {2'd0, arg7[1:0]})) &&
                    indexed_ddr_end <= {8'd0, DDR_LIMIT} && indexed_sram_end <= (flags[1] ? X_BYTES : W_BYTES) &&
                    arg7 <= X_BYTES[31:0] - 4 &&
                    (!flags[1] || flags[2] != flags[0] || indexed_sram_end <= {1'b0, indexed_word_base} || indexed_word_base + 32'd16 <= arg3);

    // H2-A: Exact 40-bit non-wrapping OP4 4D window DDR & SRAM end-address validation
    // Single DSP48E2: AREG=win_iy_max_r (16b) * BREG=win_arg6_r (20b) + CREG=win_pad_base_r (33b)
    wire [7:0]  win_eff_sw     = (arg13[19:12] == 8'd0) ? 8'd1 : arg13[19:12];
    wire [19:0] win_pad_ox_exp = {8'd0, win_eff_sw, 4'd0};
    wire [35:0] win_ddr_pad_p  = {20'd0, win_iy_max_r} * {16'd0, win_arg6_r};
    wire [40:0] win_sram_end   = {9'd0, arg3} + {1'b0, win_sram_span} + {9'd0, arg4};
    wire [40:0] win_ddr_end_c  = {9'd0, arg2} + {1'b0, win_ddr_span} + {9'd0, c_offset[31:0]};
    wire [40:0] win_ddr_end_s  = {9'd0, arg2} + {1'b0, win_ddr_span} + {9'd0, arg4};
    wire [40:0] win_ddr_end_p  = win_pad_noddr ? {9'd0, arg2}
                                               : ({8'd0, win_pad_base_r} + {5'd0, win_ddr_pad_p});
    wire        win_ddr_ok     = flags[8] ? (win_ddr_end_c <= {8'd0, DDR_LIMIT}) :
                                 flags[9] ? (win_ddr_end_p <= {8'd0, DDR_LIMIT}) :
                                            (win_ddr_end_s <= {8'd0, DDR_LIMIT});
    wire        win_mode_ok    = !(flags[8] && flags[9]) &&
                                 (!(flags[8] || flags[9]) || (arg4[31:16] == 16'd0)) &&
                                 (!flags[9] || (arg5[31:16] <= 16'd1) || (arg8[19:0] == win_pad_ox_exp));
    wire        win_hi_zero_ok = (arg6[31:20] == 12'd0) && (arg7[31:20] == 12'd0) &&
                                 (arg8[31:20] == 12'd0) && (arg9[31:20] == 12'd0) &&
                                 (arg12[31:20] == 12'd0);
    wire dma_win_ok = arg4 != 0 && arg5[15:0] != 0 && arg5[31:16] != 0 &&
                    !(|(arg2[3:0] | arg3[3:0] | arg4[3:0] | arg6[3:0] | arg7[3:0] |
                        arg8[3:0] | arg9[3:0] | arg11[3:0] | arg12[3:0])) &&
                    win_hi_zero_ok && win_mode_ok && win_ddr_ok &&
                    (win_sram_end <= {8'd0, (flags[1] ? X_BYTES : W_BYTES)});
    wire [32:0] op20_ddr_bytes = (({1'b0, arg4} << 3) + 33'd15) & ~33'd15;
    wire dma_op20_ok = (arg2[3:0] == 0) && (arg3 < 32'(IMEM_DEPTH)) && (arg4 >= 32'd1) && (arg4 <= 32'(IMEM_DEPTH)) &&
                     (arg5 != 32'd0) &&
                     (({1'b0, arg3} + {1'b0, arg4}) <= 33'(IMEM_DEPTH)) &&
                     (({1'b0, arg2} + op20_ddr_bytes) <= DDR_LIMIT);
    wire [16:0] op22_src_rows    = {1'b0, arg5[31:16]} + {2'b0, arg5[31:17]};
    wire [63:0] op22_src_end     = {32'd0, arg2}
                                 + ({47'd0, op22_src_rows} - 64'd1) * {32'd0, arg7}
                                 + (({48'd0, arg5[15:0]} + 64'd15) & ~64'd15);
    wire [63:0] op22_cal_bytes   = (flags[4:2] == 3'd3) ? 64'd2048 : (flags[14] ? 64'd128 : 64'd64);
    wire [63:0] op22_cal_end     = {32'd0, arg8} + op22_cal_bytes;
    wire [63:0] op22_oc_pitch    = (({48'd0, arg6[15:0]} << ((flags[13:11] == 3'd2) ? 3 : 2)) + 64'd31) & ~64'd31;
    wire [63:0] op22_sram_end    = {32'd0, arg3} + ({60'd0, flags[21:18]} * {48'd0, arg6[31:16]} * op22_oc_pitch);
    wire [63:0] op22_nv12_exact  = ({60'd0, flags[21:18]} * {48'd0, arg6[31:16]} * {48'd0, arg6[15:0]} * 64'd3) >> 1;
    wire [63:0] op22_ddr_end     = {32'd0, arg4} + op22_nv12_exact;
    wire        dma_op22_geom_ok = (arg5[15:0] >= 16'd2) && !arg5[0] && (arg5[31:16] >= 16'd2) && !arg5[16] &&
                                   (arg6[15:0] >= 16'd2) && !arg6[0] && (arg6[31:16] >= 16'd2) && !arg6[16] &&
                                   (arg7 >= {16'd0, arg5[15:0]}) &&
                                   !(|(arg2[3:0] | arg3[3:0] | arg4[3:0] | arg7[3:0] | arg8[3:0])) &&
                                   (flags[15] || (arg3 == 32'd0)) &&
                                   (flags[16] || (arg4 == 32'd0)) &&
                                   ((flags[4:2] != 3'd3) || (arg8 != 32'd0));
    wire        dma_op22_ok      = dma_op22_geom_ok &&
                                   (op22_src_end <= {31'd0, DDR_LIMIT}) &&
                                   ((arg8 == 32'd0) || (op22_cal_end <= {31'd0, DDR_LIMIT})) &&
                                   (!flags[15] || (op22_sram_end <= {31'd0, (flags[1] ? X_BYTES : W_BYTES)})) &&
                                   (!flags[16] || ((op22_ddr_end <= {31'd0, DDR_LIMIT}) &&
                                                   !(({32'd0, arg4} < op22_src_end) && ({32'd0, arg2} < op22_ddr_end)) &&
                                                   ((arg8 == 32'd0) || !(({32'd0, arg4} < op22_cal_end) && ({32'd0, arg8} < op22_ddr_end)))));
    wire dma_ok = dma_op22 ? dma_op22_ok : dma_op20 ? dma_op20_ok : indexed_dma ? indexed_ok : dma_dpb1 ? dpb1_ok : dma_win ? dma_win_ok : dma_linear_ok;

    wire [19:0] pack_row = {3'd0, columns, 1'b0};
    wire pack_ok = (!flags[3] || flags[2]) &&
                 arg2[31:16] == 0 && rows != 0 && rows <= arg3[31:16] && arg3[31:16] <= 4096 &&
                 arg3[19:16] == 0 && columns != 0 && columns <= 4096 && columns[3:0] == 0 &&
                 arg4[4:0] == 0 && arg5 == 0 && arg6[5:0] == 0 && arg7[4:0] == 0 &&
                 arg7[31:20] == 0 && arg7 >= {12'd0, pack_row} &&
                 {5'd0, arg4} + {1'b0, a_offset[35:0]} + {17'd0, pack_row} <= {4'd0, X_BYTES} &&
                 {5'd0, arg6} + {1'b0, b_offset} <= {4'd0, W_BYTES};
    wire [36:0] beta_end = {5'd0, arg9} + {17'd0, a_row};
    wire beta_alias = {5'd0, arg9} < c_end && {5'd0, arg6} < beta_end;
    wire norm_ok = aligned && arg2[31:16] == 0 && arg3[31:16] == 0 && rows != 0 &&
                 columns != 0 && columns <= (flags[2] ? 16'd4096 : 16'd1152) && (!flags[2] || arg9 == 0) && (!flags[1] || columns[2:0] == 0) &&
                 arg8[3:0] == 0 && arg9[3:0] == 0 && arg7[31:20] == 0 && arg8[31:20] == 0 &&
                 arg7 >= {12'd0, a_row} && c_step >= c_row && a_end <= {4'd0, X_BYTES} && b_end <= {4'd0, X_BYTES} &&
                 c_end <= {4'd0, X_BYTES} && !ac_alias && !bc_alias && (flags[2] || (beta_end <= {4'd0, X_BYTES} && !beta_alias)) &&
                 arg10 != 0 && arg10 < 32'h7f800000;
    wire activation_ok = aligned && arg2[31:16] == 0 && arg3[31:16] == 0 && rows != 0 && columns != 0 &&
                       arg5 == 0 && arg8[3:0] == 0 && arg7[31:20] == 0 && arg8[31:20] == 0 &&
                       arg7 >= {12'd0, a_row} && c_step >= c_row && a_end <= {4'd0, X_BYTES} && c_end <= {4'd0, X_BYTES} && !ac_alias &&
                       b_offset <= 36'd12288 && (!compact_activation || flags[1]);
    wire rms_ok = aligned && arg2[31:16] == 0 && arg3[31:16] == 0 && rows != 0 &&
                columns != 0 && columns <= 4096 && (!flags[2] || (!flags[1] && columns[2:0] == 3'd0)) && arg8[3:0] == 0 &&
                arg7[31:20] == 0 && arg8[31:20] == 0 && arg7 >= {12'd0, a_row} && c_step >= c_row &&
                a_end <= {4'd0, X_BYTES} && b_end <= {4'd0, X_BYTES} && c_end <= {4'd0, X_BYTES} && !ac_alias && !bc_alias &&
                arg9 != 0 && arg9 < 32'h7f800000;
    wire [36:0] rope_y_end   = {5'd0, arg5} + {1'b0, c_offset} + {17'd0, a_row};
    wire [36:0] rope_cos_end = {5'd0, arg6} + {1'b0, b_offset} + {17'd0, a_row};
    wire [36:0] rope_sin_end = {5'd0, arg7} + {1'b0, b_offset} + {17'd0, a_row};
    wire rope_x_alias = {5'd0, arg4} < rope_y_end && {5'd0, arg5} < a_end;
    wire rope_table_alias = ({5'd0, arg6} < rope_y_end && {5'd0, arg5} < rope_cos_end) ||
                          ({5'd0, arg7} < rope_y_end && {5'd0, arg5} < rope_sin_end);
    wire rope_ok = aligned && rows != 0 && columns != 0 && columns <= 512 &&
                 arg2[31:16] == 0 && arg3[31:16] == 0 && arg8 <= {16'd0, rows} &&
                 !(|(arg9[3:0] | arg10[3:0] | arg11[3:0])) &&
                 arg9[31:20] == 0 && arg10[31:20] == 0 && arg11[31:20] == 0 && arg11 == arg12 &&
                 (rows == 1 || (a_step >= a_row && c_step >= a_row)) &&
                 a_end <= {4'd0, X_BYTES} && rope_y_end <= {4'd0, X_BYTES} && !rope_x_alias &&
                 (arg8 == {16'd0, rows} ? arg6 <= X_BYTES[31:0] && arg7 <= X_BYTES[31:0] :
                  (prior_active_rows == 0 || b_step == 0 || b_step >= a_row) &&
                  rope_cos_end <= {4'd0, X_BYTES} && rope_sin_end <= {4'd0, X_BYTES} && !rope_table_alias);
    wire is_top1 = lane == 2'd1 && stage4_data[95:64] == 32'd12;
    wire [34:0] top1_bytes   = ((({3'b0, arg2} << (flags[1] ? 2 : 1)) + 35'd15) & ~35'd15);
    wire [34:0] top1_in_end  = {3'b0, arg3} + top1_bytes;
    wire [34:0] top1_out_end = {3'b0, arg4} + 35'd16;
    wire top1_ok = arg2 != 0 && !(|(arg3[3:0] | arg4[3:0])) &&
                 top1_in_end <= {2'd0, X_BYTES} && top1_out_end <= {2'd0, X_BYTES} &&
                 (top1_in_end <= {3'b0, arg4} || top1_out_end <= {3'b0, arg3});

    wire [19:0] gn_x_bytes     = ({2'd0, arg8[17:0]} << 2) + 20'd15;
    wire [11:0] gn_param_bytes = ({5'd0, arg2[6:0]} << 2) + 12'd15;
    wire [32:0] gn_x_end       = {1'b0, arg4} + {13'd0, gn_x_bytes[19:4], 4'b0};
    wire [32:0] gn_y_end       = {1'b0, arg6} + {13'd0, gn_x_bytes[19:4], 4'b0};
    wire [32:0] gn_gamma_end   = {1'b0, arg5} + {21'd0, gn_param_bytes[11:4], 4'b0};
    wire [32:0] gn_beta_end    = {1'b0, arg7} + {21'd0, gn_param_bytes[11:4], 4'b0};
    wire gn_x_alias     = {1'b0, arg4} < gn_y_end && {1'b0, arg6} < gn_x_end;
    wire gn_gamma_alias = {1'b0, arg5} < gn_y_end && {1'b0, arg6} < gn_gamma_end;
    wire gn_beta_alias  = {1'b0, arg7} < gn_y_end && {1'b0, arg6} < gn_beta_end;
    wire gn_ok = arg2 != 0 && arg2 <= 64 && arg3 != 0 && arg3 <= 131072 &&
                 arg8 != 0 && arg8 <= 131072 && arg9 != 0 && arg9 < 32'h7f800000 &&
                 arg10 != 0 && arg10 < 32'h7f800000 &&
                 !(|(arg4[3:0] | arg5[3:0] | arg6[3:0] | arg7[3:0])) &&
                 gn_x_end <= X_BYTES && gn_y_end <= X_BYTES &&
                 gn_gamma_end <= X_BYTES && gn_beta_end <= X_BYTES &&
                 (!gn_x_alias || arg4 == arg6) && !gn_gamma_alias && !gn_beta_alias;

    wire is_vpu = lane == 2'd1 && stage4_data[95:64] == 32'd21;
    wire [4:0]  vpu_kind     = flags[14:10];
    wire [15:0] vpu_rows     = arg4[31:16];
    wire [15:0] vpu_cols     = arg4[15:0];
    wire        vpu_is_sm    = (vpu_kind == 5'd4);
    wire        vpu_is_argm  = (vpu_kind == 5'd11);
    wire        vpu_uses_rb  = (vpu_kind == 5'd1) || (vpu_kind == 5'd2) || (vpu_kind == 5'd4) ||
                               (vpu_kind == 5'd9) || (vpu_kind == 5'd10) || (vpu_kind == 5'd12);
    wire        vpu_rb_ok    = !vpu_uses_rb || (vpu_is_sm ? (vpu_cols <= 16'd2048) : (vpu_cols <= 16'd4096));
    wire [19:0] vpu_u8m_rb   = ({4'd0, vpu_cols} + 20'd15) & 20'hffff0;
    wire [19:0] vpu_bf16_rb  = ({3'd0, vpu_cols, 1'b0} + 20'd15) & 20'hffff0;
    wire [19:0] vpu_fp32_rb  = ({2'd0, vpu_cols, 2'd0} + 20'd15) & 20'hffff0;
    wire [19:0] vpu_in_rb    = flags[21] ? vpu_u8m_rb : (flags[2] ? vpu_bf16_rb : vpu_fp32_rb);
    wire [19:0] vpu_out_rb   = vpu_is_argm ? 20'd16 :
                               (flags[22] ? vpu_u8m_rb : (flags[3] ? vpu_bf16_rb : vpu_fp32_rb));
    wire [19:0] vpu_a1_rb    = flags[20] ? vpu_u8m_rb : (flags[18] ? vpu_out_rb : vpu_in_rb);
    wire [19:0] vpu_a2_rb    = flags[19] ? vpu_out_rb : vpu_in_rb;
    wire [19:0] vpu_a0_chk_rb  = flags[17] ? vpu_fp32_rb : vpu_in_rb;
    wire [19:0] vpu_a1_chk_rb  = (flags[15] && vpu_kind == 5'd7) ? 20'd16 :
                                 flags[20] ? vpu_u8m_rb : (flags[17] ? vpu_fp32_rb : vpu_a1_rb);
    wire [19:0] vpu_a2_chk_rb  = (flags[16] && vpu_kind == 5'd7) ? 20'd16 :
                                 (flags[17] ? vpu_fp32_rb : vpu_a2_rb);
    wire [19:0] vpu_out_chk_rb = vpu_is_argm ? 20'd16 : (flags[17] ? vpu_fp32_rb : vpu_out_rb);
    wire [35:0] vpu_a1_span  = flags[15] ? 36'd0 : (flags[20] ? vpu_u8m_span : (flags[18] ? vpu_out_span : vpu_in_span));
    wire [35:0] vpu_a2_span  = flags[16] ? 36'd0 : (flags[19] ? vpu_out_span : vpu_in_span);
    wire [36:0] vpu_a0_end   = {5'd0, arg5} + {1'b0, vpu_in_span} + {17'd0, vpu_a0_chk_rb};
    wire [36:0] vpu_a1_end   = {5'd0, arg6} + {1'b0, vpu_a1_span} + {17'd0, vpu_a1_chk_rb};
    wire [36:0] vpu_a2_end   = {5'd0, arg7} + {1'b0, vpu_a2_span} + {17'd0, vpu_a2_chk_rb};
    wire [36:0] vpu_out_end  = {5'd0, arg8} + (vpu_is_argm ? 37'd0 : {1'b0, vpu_out_span}) + {17'd0, vpu_out_chk_rb};
    wire        vpu_in_st_ok  = (vpu_rows <= 16'd1) || (arg9[31:16] == 16'd0) || ({4'd0, arg9[31:16]} >= vpu_in_rb);
    wire        vpu_out_st_ok = (vpu_rows <= 16'd1) || vpu_is_argm || (arg9[15:0] == 16'd0) || ({4'd0, arg9[15:0]} >= vpu_out_rb);
    wire        vpu_u8m_st_ok = !flags[20] || ((arg11[3:0] == 4'd0) &&
                                ((vpu_rows <= 16'd1) || flags[15] || (arg11[15:0] == 16'd0) || ({4'd0, arg11[15:0]} >= vpu_u8m_rb)));
    wire vpu_ok = (arg2[15:8] == 8'd0) && (arg2[31:25] == 7'd0) &&
                  (arg2[24:16] >= 9'd1) && (arg2[24:16] <= 9'(IMEM_DEPTH)) &&
                  (({2'd0, arg2[7:0]} + {1'b0, arg2[24:16]}) <= 10'(IMEM_DEPTH)) &&
                  (arg3 != 32'd0) &&
                  (vpu_rows != 16'd0) && (vpu_cols != 16'd0) && vpu_rb_ok &&
                  vpu_in_st_ok && vpu_out_st_ok && vpu_u8m_st_ok &&
                  (arg5[3:0] == 4'd0) && (vpu_a0_end <= {4'd0, X_BYTES}) &&
                  ((flags[9:7] < 3'd2) ? (arg6 == 32'd0) : (arg6[3:0] == 4'd0 && vpu_a1_end <= {4'd0, X_BYTES})) &&
                  ((flags[9:7] < 3'd3) ? (arg7 == 32'd0) : (arg7[3:0] == 4'd0 && vpu_a2_end <= {4'd0, X_BYTES})) &&
                  (arg8[3:0] == 4'd0) && (vpu_out_end <= {4'd0, X_BYTES}) &&
                  (arg9[3:0] == 4'd0) && (arg9[19:16] == 4'd0);

    wire selected_comp_ok = is_vpu ? vpu_ok : is_pack ? pack_ok :
                            (STRIP_LEGACY != 0) ? 1'b0 :
                            (stage4_data[95:64] == 32'd19 ? gn_ok : is_top1 ? top1_ok : is_norm ? norm_ok : is_rope ? rope_ok :
                             is_activation ? activation_ok : is_rms ? rms_ok : comp_ok);
    wire stage4_out_ok = stage4_ports_ok && (pe ? pe_ok : lane == 2'd1 ? selected_comp_ok : dma_ok);

    // -------------------------------------------------------------------------
    // Pipeline Registers (Stages 1..5; data & DSP operand/product regs reset-free for DSP48E2 absorption!)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s2_valid <= 1'b0;
            stage3_valid <= 1'b0;
            stage4_valid <= 1'b0;
            stage5_valid <= 1'b0;
            out_ok   <= 1'b0;
        end else begin
            // Stage 4 -> Stage 5 (Registered output stage)
            if (stage5_ready) begin
                stage5_valid <= stage4_valid;
                if (stage4_valid) begin
                    out_data <= stage4_data;
                    out_ok   <= stage4_out_ok;
                end
            end
            // Stage 3 -> Stage 4
            if (stage4_ready) begin
                stage4_valid <= stage3_valid;
                if (stage3_valid) begin
                    stage4_data            <= stage3_data;
                    stage4_ports_ok        <= stage3_ports_ok;
                    accumulator_offset <= stage3_m0_p;
                    a_offset           <= stage3_m1_p;
                    b_offset           <= stage3_m2_p;
                    c_offset           <= stage3_m3_p;
                    win_sram_span      <= stage3_win_sram_span;
                    win_ddr_span       <= stage3_win_ddr_span;
                    win_iy_max_r       <= stage3_win_iy_max;
                    win_arg6_r         <= stage3_arg6_lo;
                    win_pad_base_r     <= stage3_win_pad_base;
                    win_pad_noddr      <= stage3_win_pad_noddr;
                end
            end
            // Stage 2 -> Stage 3 (DSP PREG=1 absorption!)
            if (stage3_ready) begin
                stage3_valid <= s2_valid;
                if (s2_valid) begin
                    stage3_data        <= s2_data;
                    stage3_ports_ok    <= s2_ports_ok;
                    stage3_m0_p        <= s2_m0_p;
                    stage3_m1_p        <= s2_m1_p;
                    stage3_m2_p        <= s2_m2_p;
                    stage3_m3_p        <= s2_m3_p;
                    stage3_m4_p        <= s2_m4_p;
                    stage3_m5_p        <= s2_m5_p;
                    stage3_win_kh_m1   <= s2_win_kh_m1;
                    stage3_win_in_h    <= s2_win_in_h;
                    stage3_win_in_hm1  <= s2_win_in_hm1;
                    stage3_win_pad_top <= s2_win_pad_top;
                end
            end
            // Stage 1 -> Stage 2 (DSP AREG=1, BREG=1 absorption!)
            if (s2_ready) begin
                s2_valid <= s1_valid;
                if (s1_valid) begin
                    s2_data        <= s1_data;
                    s2_ports_ok    <= s1_ports_ok;
                    s2_m0_a        <= s1_m0_a;
                    s2_m0_b        <= s1_m0_b;
                    s2_m1_a        <= s1_m1_a;
                    s2_m1_b        <= s1_m1_b;
                    s2_m2_a        <= s1_m2_a;
                    s2_m2_b        <= s1_m2_b;
                    s2_m3_a        <= s1_m3_a;
                    s2_m3_b        <= s1_m3_b;
                    s2_m4_a        <= s1_m4_a;
                    s2_m4_b        <= s1_m4_b;
                    s2_m5_a        <= s1_m5_a;
                    s2_m5_b        <= s1_m5_b;
                    s2_win_kh_m1   <= s1_win_kh_m1;
                    s2_win_in_h    <= s1_win_in_h;
                    s2_win_in_hm1  <= s1_win_in_hm1;
                    s2_win_pad_top <= s1_win_pad_top;
                end
            end
            // Input -> Stage 1 (Registered input stage)
            if (in_ready) begin
                s1_valid <= in_valid;
                if (in_valid) s1_data <= in_data;
            end
        end
    end
endmodule
