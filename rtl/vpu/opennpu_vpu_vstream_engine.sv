`timescale 1ns/1ps
module opennpu_vpu_vstream_engine #(
    parameter integer ADDR_W = 16
) (
    input  wire              clk,
    input  wire              rst_n,
    // Config latch (`OP_VCHAIN_CFG`)
    input  wire              cfg_wr_en,
    input  wire [3:0]        cfg_in_stage_a,
    input  wire [3:0]        cfg_in_stage_b,
    input  wire [3:0]        cfg_in_stage_c,
    input  wire [1:0]        cfg_in_sink_vst,
    input  wire [1:0]        cfg_in_tap_red,
    input  wire [2:0]        cfg_in_sfu_act_subop,
    input  wire [1:0]        cfg_in_tap_rb,
    input  wire [2:0]        cfg_in_cvt_subop,
    input  wire [2:0]        cfg_in_s0_src,
    input  wire [2:0]        cfg_in_s1_src,
    input  wire [2:0]        cfg_in_s2_src,
    input  wire              cfg_in_use_cfg_in_dt,
    input  wire              cfg_in_use_cfg_out_dt,
    input  wire              cfg_in_s1_neg,
    input  wire              cfg_in_s2_neg,
    input  wire              cfg_in_rb_reset_after,
    input  wire [1:0]        cfg_in_bg_pf_mode,    // 0=off, 1=RB+RED_SUM, 2=RB+RED_SUM_SQ, 3=RB+RED_MAX
    input  wire              cfg_in_bg_pf_bf16,
    input  wire              cfg_in_tap_red_a_sq,  // tap Stage-A output into u_red8 SUM_SQ (2-pass real-gamma/beta LN!)
    // Reset config on new OP21 launch
    input  wire              op21_start_clear,
    // Run trigger (`OP_VCHAIN_RUN`)
    input  wire              run_start,
    input  wire [2:0]        run_agu_dst,
    input  wire [3:0]        run_src0_idx,
    input  wire [3:0]        run_src1_idx,
    input  wire [3:0]        run_src2_idx,
    input  wire              run_no_reset_agu,
    input  wire              run_use_imm_cnt,
    input  wire              run_rb_pingpong,      // alu_flags[2]: XOR bit 8 of rb_base with loop0_idx0
    input  wire              run_bg_pf_guard_last, // alu_flags[3]: disable bg_pf on last outer loop row
    input  wire              loop0_idx0,
    input  wire              loop0_not_last,
    input  wire [15:0]       run_imm_vec_cnt,
    input  wire [8:0]        run_rb_base_off,
    input  wire [31:0]       run_srf_s1,
    input  wire [31:0]       run_srf_s2,
    input  wire [31:0]       run_srf_saux,
    // Optional terminal row recurrence for compact BF16 X / broadcast gamma / BF16 Y.
    input  wire              run_rms, rms_sum_ok,
    input  wire [15:0]       run_rows,
    input  wire [31:0]       rms_recip, rms_eps, rms_sum,
    output wire              rms_flush, rms_clear,
    input  wire [255:0]      run_vrf_s0,
    input  wire [255:0]      run_vrf_s1,
    input  wire [255:0]      run_vrf_s2,
    input  wire              init_s0_vrf_int,
    input  wire              init_s0_vrf_i8,
    input  wire              init_s1_vrf_int,
    input  wire              init_s2_vrf_int,
    // OP21 latched overrides & dynamic flags[17] stride check
    input  wire              r_cfg_override_dims,
    input  wire              r_cfg_override_agu,
    input  wire              r_cfg_bf16_in,
    input  wire              r_cfg_bf16_out,
    input  wire              r_cfg_use_inst_dtype,
    input  wire [15:0]       r_cfg_cols,
    input  wire              chk_stride_en,
    input  wire [15:0]       r_fp32_row_w,
    input  wire [15:0]       r_bf16_row_w,
    input  wire [3:0]        agu_ost_bad_bf16,
    input  wire [3:0]        agu_ost_bad_fp32,
    input  wire              init_s0_clean,
    input  wire              init_s1_clean,
    input  wire              init_s2_clean,
    input  wire              init_dst_clean,
    // Starting AGU snapshots for the 4 run channels (indexed by run_src0/1/2/dst[2:0] in parent)
    input  wire [ADDR_W-1:0] init_s0_outer, init_s0_cur, init_s0_colw,
    input  wire              init_s0_half8,
    input  wire [15:0]       init_s0_istride, init_s0_ostride,
    input  wire [ADDR_W-1:0] init_s1_outer, init_s1_cur, init_s1_colw,
    input  wire              init_s1_half8,
    input  wire [15:0]       init_s1_istride, init_s1_ostride,
    input  wire [ADDR_W-1:0] init_s2_outer, init_s2_cur, init_s2_colw,
    input  wire              init_s2_half8,
    input  wire [15:0]       init_s2_istride, init_s2_ostride,
    input  wire [ADDR_W-1:0] init_dst_outer, init_dst_cur, init_dst_colw,
    input  wire              init_dst_half8,
    input  wire [15:0]       init_dst_istride, init_dst_ostride,
    // Status & AGU writeback on completion
    output wire              active,
    output wire              done_pulse,
    output wire              run_stride_fault,
    output wire              sm_cfg_ok,
    output wire              math_fire,
    output wire              vec_retire_pulse,
    output wire              wb_reset_agu,
    output wire              wb_s0_en, wb_s1_en, wb_s2_en, wb_dst_en,
    output wire [2:0]        wb_s0_agu, wb_s1_agu, wb_s2_agu, wb_dst_agu,
    output wire [ADDR_W-1:0] wb_s0_cur, wb_s0_colw,
    output wire              wb_s0_half8,
    output wire [ADDR_W-1:0] wb_s1_cur, wb_s1_colw,
    output wire              wb_s1_half8,
    output wire [ADDR_W-1:0] wb_s2_cur, wb_s2_colw,
    output wire              wb_s2_half8,
    output wire [ADDR_W-1:0] wb_dst_cur, wb_dst_colw,
    output wire              wb_dst_half8,
    // Dual-Port X-SRAM Read Interface (Port A + Port B)
    output wire              rd0_valid,
    input  wire              rd0_ready,
    output wire              rd0_bf16,
    output wire              rd0_single_bank,
    output wire [ADDR_W-1:0] rd0_addr,
    input  wire              rsp0_valid,
    input  wire [255:0]      rsp0_unp_data,  // Shared Port-A unpacker+masker in parent!
    output wire              rsp0_meta_bf16,
    output wire              rsp0_meta_i8,
    output wire              rsp0_meta_hi8,
    output wire [7:0]        rsp0_meta_mask,
    output wire              rd1_valid,
    input  wire              rd1_ready,
    output wire              rd1_single_bank,
    output wire [ADDR_W-1:0] rd1_addr,
    input  wire              rsp1_valid,
    input  wire [255:0]      rsp1_data,
    // SRAM Write Skid Interface (parent holds 2-entry st_* shift-skid + shared FP32->BF16 RNE packer)
    output wire              st_push,
    input  wire              st_skid_ready,
    input  wire              st_skid_valid,
    output wire              st_is_bf16,
    output wire              st_is_int,
    output wire [ADDR_W-1:0] st_addr_d,
    output wire [255:0]      st_data_d,
    output wire [31:0]       st_strb_d,
    // Private Row Buffer Interface (parent applies single shared mask_vec_fp32)
    output wire              rb_rd_en,
    output wire [8:0]        rb_rd_addr,
    input  wire [255:0]      rb_rd_q,
    output wire              rb_wr_en,
    output wire [8:0]        rb_wr_addr,
    output wire [255:0]      rb_wr_data,
    output wire [7:0]        rb_wr_mask,
    // Reduction Sink Interface (parent applies single shared mask_vec_fp32)
    output wire              red_push,
    output wire              red_is_max,
    output wire              red_is_sq,
    output wire [255:0]      red_vec,
    output wire [7:0]        red_mask,
    input  wire              red_s0_ready,
    input  wire              red_s0_valid,
    // Shared 8-Lane FP32 MAX/MIN Comparator (muxed in parent with fast_comb)
    output wire [255:0]      mm_a,
    output wire [255:0]      mm_b,
    output wire              mm_is_min,
    input  wire [255:0]      mm_out,
    // Shared Execution Unit Interfaces (muxed in parent when active==1)
    input  wire [255:0]      norm_op0_vec,   // Folded into 4:1 LUT6 muxes for sfu/act/cvt/mul0_a!
    input  wire [255:0]      norm_fast_data, // Folded into Stage-A 6:1 ALU output mux -> saves ~1.2K LUT!
    input  wire [2:0]        norm_alu_wb_sel,
    output wire [255:0]      shared_alu_od,
    // MUL0 (u_mul8)
    output wire              mul0_iv,
    input  wire              mul0_ir,
    output wire [255:0]      mul0_a,
    output wire [255:0]      mul0_b,
    input  wire              mul0_ov,
    output wire              mul0_orr,
    input  wire [255:0]      mul0_od,
    // ADD (u_add8 = 8x opennpu_fp32_add_fast6)
    output wire              add_iv,
    input  wire              add_ir,
    output wire [255:0]      add_a,
    output wire [255:0]      add_b,
    input  wire              add_ov,
    output wire              add_orr,
    input  wire [255:0]      add_od,
    // SFU (u_sfu8)
    output wire              sfu_iv,
    input  wire              sfu_ir,
    output wire [2:0]        sfu_op,
    output wire [255:0]      sfu_in,
    input  wire              sfu_ov,
    output wire              sfu_orr,
    input  wire [255:0]      sfu_od,
    // ACT (u_act8)
    output wire              act_iv,
    input  wire              act_ir,
    output wire [2:0]        act_mode,
    output wire [255:0]      act_in,
    input  wire              act_ov,
    output wire              act_orr,
    input  wire [255:0]      act_od,
    // CVT (u_cvt8)
    output wire              cvt_iv,
    input  wire              cvt_ir,
    output wire              cvt_is_f2i,
    output wire [2:0]        cvt_subop,
    output wire [255:0]      cvt_in,
    input  wire              cvt_ov,
    output wire              cvt_orr,
    input  wire [255:0]      cvt_od
);
    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    function automatic [255:0] flip_sign8(input [255:0] v, input en);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                flip_sign8[32*l+:32] = {v[32*l+31] ^ en, v[32*l+:31]};
        end
    endfunction

    function automatic [255:0] unpack_bf16_to_fp32(input [127:0] raw);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                unpack_bf16_to_fp32[32*l+:32] = {raw[16*l+:16], 16'd0};
        end
    endfunction

    function automatic [255:0] unpack_u8mask_to_fp32(input [63:0] b8);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                unpack_u8mask_to_fp32[32*l+:32] = (b8[8*l+:8] == 8'd0) ? 32'hff800000 : 32'h00000000;
        end
    endfunction

    function automatic [255:0] mask_i8_packed(input [63:0] b8, input [7:0] m);
        integer l;
        begin
            mask_i8_packed = 256'd0;
            for (l = 0; l < 8; l = l + 1)
                mask_i8_packed[8*l+:8] = m[l] ? b8[8*l+:8] : 8'd0;
        end
    endfunction

    function automatic [255:0] mask_vec_fp32(input [255:0] v, input [7:0] m, input [31:0] fill);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                mask_vec_fp32[32*l+:32] = m[l] ? v[32*l+:32] : fill;
        end
    endfunction

    function automatic [ADDR_W-1:0] agu_add_sat(input [ADDR_W-1:0] a, input [ADDR_W-1:0] b);
        reg [ADDR_W:0] sum;
        begin
            sum = {1'b0, a} + {1'b0, b};
            agu_add_sat = ((a == {ADDR_W{1'b1}}) || sum[ADDR_W]) ? {ADDR_W{1'b1}} : sum[ADDR_W-1:0];
        end
    endfunction

    // (FP32 = 4*col_w handles BOTH even & odd word offsets; BF16 = 8*col_w; I8 = 16*col_w + 8*half8; saturates >=65536 -> 16'hFFFF!)
    function automatic [15:0] tail_ebase_sat(
        input [15:0] col_w, input is_8b, input is_bf16, input half8
    );
        reg [19:0] full_ebase;
        begin
            if (is_8b)        full_ebase = {col_w, half8, 3'b000};
            else if (is_bf16) full_ebase = {1'b0, col_w, 3'b000};
            else              full_ebase = {2'b00, col_w, 2'b00};
            tail_ebase_sat = (|full_ebase[19:16]) ? 16'hFFFF : full_ebase[15:0];
        end
    endfunction

    function automatic [15:0] ebase_add8_sat(input [15:0] e);
        reg [16:0] s;
        begin
            s = {1'b0, e} + 17'd8;
            ebase_add8_sat = ((e == 16'hFFFF) || s[16]) ? 16'hFFFF : s[15:0];
        end
    endfunction

    // Single-subtractor tail mask (replaces 8x 16-bit add+cmp with 1x sub + 3-LUT ROM!)
    function automatic [7:0] calc_rem_mask(input [15:0] ebase, input [15:0] cols, input en);
        reg [16:0] diff;
        begin
            diff = {1'b0, cols} - {1'b0, ebase};
            if (!en)              calc_rem_mask = 8'hff;
            else if (diff[16])    calc_rem_mask = 8'h00;
            else if (|diff[15:3]) calc_rem_mask = 8'hff;
            else case (diff[2:0])
                3'd0: calc_rem_mask = 8'h00;
                3'd1: calc_rem_mask = 8'h01;
                3'd2: calc_rem_mask = 8'h03;
                3'd3: calc_rem_mask = 8'h07;
                3'd4: calc_rem_mask = 8'h0f;
                3'd5: calc_rem_mask = 8'h1f;
                3'd6: calc_rem_mask = 8'h3f;
                3'd7: calc_rem_mask = 8'h7f;
            endcase
        end
    endfunction

    function automatic [255:0] swap_neg8(input [255:0] v);
        integer l;
        reg [31:0] lo, hi;
        begin
            for (l = 0; l < 4; l = l + 1) begin
                lo = v[(2*l)*32+:32];
                hi = v[(2*l+1)*32+:32];
                swap_neg8[(2*l)*32+:32]   = {~hi[31], hi[30:0]};
                swap_neg8[(2*l+1)*32+:32] = lo;
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Latched VSTREAM Configuration (`OP_VCHAIN_CFG`)
    // -------------------------------------------------------------------------
    reg [3:0] cfg_stage_a, cfg_stage_b, cfg_stage_c;
    reg [1:0] cfg_sink_vst, cfg_tap_red, cfg_tap_rb;
    reg [2:0] cfg_sfu_act_subop, cfg_cvt_subop;
    reg [2:0] cfg_s0_src, cfg_s1_src, cfg_s2_src;
    reg       cfg_use_cfg_in_dt, cfg_use_cfg_out_dt;
    reg       cfg_s1_neg, cfg_s2_neg;
    reg [1:0] cfg_bg_pf_mode;
    reg       cfg_bg_pf_bf16;
    reg       red_at_a_sq;
    reg       bad_red_a_sq;
    reg       bad_vchain_cfg;
    reg       sm_cfg_ok_r;
    assign sm_cfg_ok = sm_cfg_ok_r;

    // Pre-decoded & REGISTERED static config flags (computed ONCE at OP_VCHAIN_CFG -> cuts 5+ LUT levels!)
    reg       a_is_rope, a_uses_mul, a_uses_add, a_uses_s1, a_uses_s2;
    reg       b_uses_mul, b_uses_add, b_uses_s1, b_launch_s2, b_uses_s2, b_use_mul1, b_owns_mul1, b_bypass;
    reg       c_uses_mul, c_uses_add, c_uses_s2, c_bypass;
    reg       s0_is_vld, s0_is_rb, s0_uses_f;
    reg       s1_is_vld, s1_is_rb, s1_uses_f;
    reg       s2_is_vld, s2_uses_f;
    reg       port_b_is_s2, port_b_en, port_a_has_s0, port_a_has_s2;
    reg       b_s2_from_fwd, c_s2_from_fwd, r_add_s2_fwd;
    reg [1:0] r_mul0_b_sel, r_mul1_a_sel, r_mul1_b_sel, r_add_b_sel;
    reg [1:0] r_sfu_in_sel, r_act_in_sel, r_cvt_in_sel;
    reg [2:0] r_add_a_sel;
    reg [2:0] r_a_od_sel, r_b_od_sel, r_c_od_sel;
    reg       r_add_b_neg;

    // Combinational next-config decode (only active on OP_VCHAIN_CFG write!)
    // 11 stays bit-identical. 12 is standalone adjacent-pair RoPE:
    // S0 BF16, S1 = four interleaved (cos,sin) pairs, S2 not addressed.
    wire d_packed_cs = (cfg_in_stage_a == 4'd12);
    wire d_a_is_rope = (cfg_in_stage_a == 4'd11) || d_packed_cs;
    wire d_a_uses_mul  = (cfg_in_stage_a == 4'd3) || (cfg_in_stage_a == 4'd4) || (cfg_in_stage_a == 4'd8) || (cfg_in_stage_a == 4'd9) || d_a_is_rope;
    wire d_a_uses_add  = (cfg_in_stage_a == 4'd1) || (cfg_in_stage_a == 4'd2) || (cfg_in_stage_a == 4'd4) || (cfg_in_stage_a == 4'd10) || d_a_is_rope;
    wire d_a_uses_s1   = (cfg_in_stage_a == 4'd1) || (cfg_in_stage_a == 4'd2) || (cfg_in_stage_a == 4'd3) || (cfg_in_stage_a == 4'd4) || d_a_is_rope;
    wire d_a_uses_s2   = (cfg_in_stage_a == 4'd4) || d_a_is_rope;
    wire d_b_bypass    = (cfg_in_stage_b == 4'd0);
    wire d_b_uses_mul  = (cfg_in_stage_b == 4'd3) || (cfg_in_stage_b == 4'd4) || (cfg_in_stage_b == 4'd5) || (cfg_in_stage_b == 4'd8);
    wire d_b_uses_add  = (cfg_in_stage_b == 4'd1) || (cfg_in_stage_b == 4'd2) || (cfg_in_stage_b == 4'd5);
    wire d_b_uses_s1   = (cfg_in_stage_b == 4'd3) || (cfg_in_stage_b == 4'd5);
    wire d_b_launch_s2 = (cfg_in_stage_b == 4'd1) || (cfg_in_stage_b == 4'd2) || (cfg_in_stage_b == 4'd4);
    wire d_b_uses_s2   = d_b_launch_s2 || (cfg_in_stage_b == 4'd5);
    wire d_b_use_mul1  = d_a_uses_mul;
    wire d_b_owns_mul1 = !d_a_is_rope && d_b_uses_mul && d_b_use_mul1;
    wire d_c_bypass    = (cfg_in_stage_c == 4'd0);
    wire d_c_uses_mul  = (cfg_in_stage_c == 4'd2);
    wire d_c_uses_add  = (cfg_in_stage_c == 4'd1);
    wire d_c_uses_s2   = (cfg_in_stage_c == 4'd1) || (cfg_in_stage_c == 4'd2) || (cfg_in_stage_c == 4'd4) || (cfg_in_stage_c == 4'd5);
    wire d_s1_needed   = d_a_uses_s1 || d_b_uses_s1;
    wire d_s2_needed   = d_a_uses_s2 || d_b_uses_s2 || d_c_uses_s2;
    wire d_s0_is_vld   = (cfg_in_s0_src == 3'd0) || (cfg_in_s0_src == 3'd1) || (cfg_in_s0_src == 3'd2);
    wire d_s0_is_rb    = (cfg_in_s0_src == 3'd3);
    wire d_s0_uses_f   = d_s0_is_vld || d_s0_is_rb;
    wire d_s1_is_vld   = d_s1_needed && ((cfg_in_s1_src == 3'd1) || (cfg_in_s1_src == 3'd2) || (cfg_in_s1_src == 3'd3));
    wire d_s1_is_rb    = d_s1_needed && (cfg_in_s1_src == 3'd4);
    wire d_s1_uses_f   = d_s1_is_vld || d_s1_is_rb;
    wire d_s2_is_vld   = d_s2_needed && ((cfg_in_s2_src == 3'd1) || (cfg_in_s2_src == 3'd2));
    wire d_s2_uses_f   = d_s2_is_vld || d_packed_cs;
    wire d_port_b_s2   = !d_s1_is_vld && d_s2_is_vld;
    wire d_b_s2_fwd    = d_a_uses_s2 && d_s2_uses_f;
    wire d_c_s2_fwd    = (d_a_uses_s2 || d_b_uses_s2) && d_s2_uses_f;
    wire d_add_s2_fwd  = (d_b_uses_add && d_b_s2_fwd) || (d_c_uses_add && d_c_s2_fwd);

    wire d_a_sfu        = (cfg_in_stage_a == 4'd7);
    wire d_b_sfu        = (cfg_in_stage_b == 4'd6);
    wire d_c_sfu        = (cfg_in_stage_c == 4'd7);
    wire d_a_act        = (cfg_in_stage_a == 4'd6);
    wire d_b_act        = (cfg_in_stage_b == 4'd7);
    wire d_c_act        = (cfg_in_stage_c == 4'd6);
    wire d_a_cvt        = (cfg_in_stage_a == 4'd5);
    wire d_b_cvt        = (cfg_in_stage_b == 4'd9);
    wire d_c_cvt        = (cfg_in_stage_c == 4'd3);
    wire d_bad_op       = (cfg_in_stage_a > 4'd12) || (cfg_in_stage_b > 4'd9) || (cfg_in_stage_c > 4'd7) ||
                          (cfg_in_s0_src > 3'd4) || (cfg_in_s1_src > 3'd6) || (cfg_in_s2_src > 3'd4);
    wire d_add_coll     = (d_a_uses_add && (d_b_uses_add || d_c_uses_add)) || (d_b_uses_add && d_c_uses_add);
    wire d_mul_coll     = (d_a_is_rope && (d_b_uses_mul || d_c_uses_mul)) || (d_b_owns_mul1 && d_c_uses_mul);
    wire d_sfu_coll     = (d_a_sfu && (d_b_sfu || d_c_sfu)) || (d_b_sfu && d_c_sfu);
    wire d_act_coll     = (d_a_act && (d_b_act || d_c_act)) || (d_b_act && d_c_act);
    wire d_cvt_coll     = (d_a_cvt && (d_b_cvt || d_c_cvt)) || (d_b_cvt && d_c_cvt);
    wire d_bad_s1_reuse = d_s1_uses_f && d_a_uses_s1 && d_b_uses_s1;
    wire d_bad_s2_reuse = d_s2_uses_f && d_a_uses_s2 && d_b_uses_s2 && d_c_uses_s2;
    wire d_bad_s01_rb   = d_s0_is_rb && d_s1_is_rb;
    wire d_bad_subop    = ((d_a_sfu || d_b_sfu || d_c_sfu) && (cfg_in_sfu_act_subop > 3'd4)) ||
                          ((d_a_act || d_b_act || d_c_act) && (cfg_in_sfu_act_subop > 3'd6)) ||
                          (d_a_cvt && (cfg_in_cvt_subop > 3'd2)) ||
                          ((d_b_cvt || d_c_cvt) && (cfg_in_cvt_subop > 3'd3));
    wire d_out_is_int   = (d_b_cvt && d_c_bypass) || d_c_cvt;
    wire d_bad_type     = ((cfg_in_s0_src == 3'd2) && (!d_a_cvt || (cfg_in_cvt_subop != 3'd2))) ||
                          (d_a_cvt && ((cfg_in_s0_src == 3'd1) || (cfg_in_s0_src == 3'd3) ||
                                       (cfg_in_tap_rb == 2'd1) ||
                                       ((cfg_in_cvt_subop == 3'd2) && (cfg_in_s0_src != 3'd2) && (cfg_in_s0_src != 3'd4)))) ||
                          (d_b_cvt && !d_c_bypass) ||
                          ((d_b_cvt || d_c_cvt) && (((cfg_in_tap_red != 2'd0) && !cfg_in_tap_red_a_sq) ||
                                                    (cfg_in_tap_rb == 2'd3) || (cfg_in_sink_vst == 2'd2))) ||
                          ((cfg_in_sink_vst == 2'd3) && (!d_out_is_int || (cfg_in_cvt_subop != 3'd1))) ||
                          (d_out_is_int && (cfg_in_cvt_subop == 3'd1) && (cfg_in_sink_vst == 2'd1));
    wire d_bad_vchain_cfg = d_bad_op || d_bad_subop || d_bad_type ||
                            d_add_coll || d_mul_coll || d_sfu_coll || d_act_coll || d_cvt_coll ||
                            d_bad_s1_reuse || d_bad_s2_reuse || d_bad_s01_rb;

    reg packed_cs, bad_cs_cfg, s1_wrap, s2_wrap, rb_wrap, cs_swizzle;
    // Optional exact FP32 coefficient layout. Four 256b records per
    // aligned 128-byte block, in physical order [2,0,3,1]. The X words
    // use banks 0,1,2,3 while each CS read takes 23,23,01,01.
    reg [12:0] row_vec_last;
    wire d_bad_cs = d_packed_cs && ((cfg_in_cvt_subop > 1) ||
       (cfg_in_cvt_subop[0] && (cfg_in_s1_src != 1)) ||
       (cfg_in_s0_src != 3'd1) ||
       ((cfg_in_s1_src != 3'd1) && (cfg_in_s1_src != 3'd2)) ||
       (cfg_in_s2_src != 0) || (cfg_in_stage_b != 0) || (cfg_in_stage_c != 0) ||
       (cfg_in_tap_red != 0) || (cfg_in_tap_rb != 0) || (cfg_in_sink_vst != 2) ||
       cfg_in_use_cfg_in_dt || cfg_in_use_cfg_out_dt || cfg_in_s1_neg || cfg_in_s2_neg ||
       (cfg_in_bg_pf_mode != 0) || cfg_in_tap_red_a_sq);
    wire d_red_at_a_sq = cfg_in_tap_red_a_sq && (cfg_in_tap_red == 2'd1) &&
                         (cfg_in_stage_b != 4'd0) && (cfg_in_bg_pf_mode == 2'd0) &&
                         !d_packed_cs && !d_bad_vchain_cfg;
    wire d_bad_red_a_sq = cfg_in_tap_red_a_sq && !d_red_at_a_sq;
    wire d_sm_cfg_ok = (cfg_in_stage_a == 4'd2) && (cfg_in_stage_b == 4'd6) && (cfg_in_stage_c == 4'd0) &&
                       (cfg_in_sink_vst == 2'd0) && (cfg_in_tap_red == 2'd0) && (cfg_in_tap_rb == 2'd0) &&
                       (cfg_in_sfu_act_subop == 3'd0) && (cfg_in_s0_src == 3'd3) && (cfg_in_s1_src == 3'd5) &&
                       (cfg_in_s2_src == 3'd0) && !cfg_in_s1_neg && !cfg_in_s2_neg &&
                       (cfg_in_bg_pf_mode == 2'd3) && !cfg_in_bg_pf_bf16 && !cfg_in_use_cfg_in_dt &&
                       !cfg_in_tap_red_a_sq && !d_bad_vchain_cfg;
    wire st_s1_wrap = run_use_imm_cnt && r_cfg_override_dims && r_cfg_override_agu &&
                      s1_is_vld && (init_s1_ostride == 16'd0);
    wire st_s2_wrap = run_use_imm_cnt && r_cfg_override_dims && r_cfg_override_agu &&
                      s2_is_vld && (init_s2_ostride == 16'd0);
    wire st_rb_wrap = run_use_imm_cnt && r_cfg_override_dims && r_cfg_override_agu &&
                      s1_is_rb;
    always @(posedge clk) begin
        if (!rst_n || op21_start_clear) begin
            packed_cs <= 1'b0; cs_swizzle <= 1'b0; bad_cs_cfg <= 1'b0;
            s1_wrap <= 1'b0; s2_wrap <= 1'b0; rb_wrap <= 1'b0; row_vec_last <= 13'd0;
            red_at_a_sq <= 1'b0; bad_red_a_sq <= 1'b0; bad_vchain_cfg <= 1'b0; sm_cfg_ok_r <= 1'b0;
        end else begin
            if (cfg_wr_en) begin
                packed_cs <= d_packed_cs;
                cs_swizzle <= d_packed_cs && cfg_in_cvt_subop[0];
                bad_cs_cfg <= d_bad_cs;
                red_at_a_sq <= d_red_at_a_sq;
                bad_red_a_sq <= d_bad_red_a_sq;
                bad_vchain_cfg <= d_bad_vchain_cfg;
                sm_cfg_ok_r <= d_sm_cfg_ok;
            end
            // Immediate count is only for dense, full vectors. A zero
            // outer stride (or preloaded RowBuf broadcast S1) wraps cleanly
            // every cols/8 vectors without per-row VS_DRAIN.
            if (run_start) begin
                s1_wrap <= st_s1_wrap;
                s2_wrap <= st_s2_wrap;
                rb_wrap <= st_rb_wrap;
                row_vec_last <= r_cfg_cols[15:3] - 13'd1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Run State & Latched Run Operands
    // -------------------------------------------------------------------------
    localparam [1:0] VS_IDLE = 2'd0, VS_RUN = 2'd1, VS_DRAIN = 2'd2;
    reg [1:0]   vs_state;
    reg         r_no_reset_agu;
    reg         r_use_tail_mask;
    reg [15:0]  r_vec_count, r_vec_last;
    reg [7:0]   r_last_mask;
    reg [8:0]   r_rb_base;
    reg [2:0]   r_s0_agu, r_s1_agu, r_s2_agu, r_dst_agu;
    reg [31:0]  r_saux_s32;
    wire [255:0] r_saux_const = {8{r_saux_s32}};
    reg         r_bg_pf_en, fg_done;
    reg [15:0]  pf_rcvd;

    // Local per-channel AGU cursors (4 independent channels -> zero write conflict!)
    reg [ADDR_W-1:0] ch_s0_outer, ch_s0_cur, ch_s0_colw, ch_s0_step;
    reg [15:0]       ch_s0_ebase, ch_s0_issued;
    reg              ch_s0_half8, ch_s0_bf16, ch_s0_i8, ch_s0_stream, ch_s0_oob, ch_s0_le4;
    reg [7:0]        ch_s0_mask;

    reg [ADDR_W-1:0] ch_s1_outer, ch_s1_cur, ch_s1_colw, ch_s1_step;
    reg [15:0]       ch_s1_ebase, ch_s1_issued;
    reg              ch_s1_half8, ch_s1_bf16, ch_s1_u8m, ch_s1_stream, ch_s1_oob, ch_s1_le4;
    reg [7:0]        ch_s1_mask;

    reg [ADDR_W-1:0] ch_s2_outer, ch_s2_cur, ch_s2_colw, ch_s2_step;
    reg [15:0]       ch_s2_ebase, ch_s2_issued;
    reg              ch_s2_bf16, ch_s2_stream, ch_s2_oob, ch_s2_le4;
    reg [7:0]        ch_s2_mask;

    reg [ADDR_W-1:0] ch_dst_outer, ch_dst_cur, ch_dst_colw, ch_dst_step;
    reg [15:0]       ch_dst_ebase;
    reg              ch_dst_half8, ch_dst_bf16, ch_dst_i8;
    reg [7:0]        ch_dst_mask;

    // RB reader cursor & credit
    reg [15:0] rb_rd_issued;
    reg [8:0]  rb_rd_off;
    reg [4:0]  rb_rd_credit;
    reg        rb_rd_q_v;

    // Counters for Stage A launch, Stage A out, Retirement
    reg [15:0] a_launched;
    reg [15:0] a_out_idx;
    reg [15:0] retire_cnt;

    // Credits for 16-deep input FIFOs (prevent bridge response overflow!)
    reg [4:0]  cred_s0, cred_s1, cred_s2;
    reg        pa_rr;

    // 8-deep metadata queues for Port A and Port B responses
    reg [3:0]  pa_q_cnt, pb_q_cnt;
    reg [2:0]  pa_q_head, pa_q_tail, pb_q_head, pb_q_tail;
    reg        pa_q_is_s2 [0:7];
    reg        pa_q_bf16  [0:7];
    reg        pa_q_i8    [0:7];
    reg        pa_q_hi8   [0:7];
    reg [7:0]  pa_q_mask  [0:7];

    reg        pb_q_is_s2 [0:7];
    reg        pb_q_bf16  [0:7];
    reg        pb_q_u8m   [0:7];
    reg        pb_q_hi8   [0:7];
    reg [7:0]  pb_q_mask  [0:7];

    wire is_running = (vs_state == VS_RUN);
    // Foreground normalizes row i, while RED computes row i+1, then starts
    // filling already read locations of row i with row i+2. At most one
    // pending reciprocal and one pending flush. Scalar math borrows lane 0.
    reg rms, rms_ahead, rms_flush_wait, rms_mul_wait, rms_mul_tag, rms_aux_v;
    reg [15:0] rms_left;
    reg [31:0] rms_hold, rms_aux;
    reg [2:0] rms_want_tag, rms_completed;
    wire rms_scalar_out = rms_mul_tag && (rms_completed == rms_want_tag);
    wire rms_scalar_pop = rms_scalar_out && mul0_ov && mul0_orr;
    assign rms_flush = rms_flush_wait && !rms_ahead;
    assign rms_clear = rms && rms_sum_ok;
    // On the reused half, no word can be overwritten until its RB read has issued.
    // Prime the next compact BF16 row's issue metadata during RED flush.
    // The prior row is completely returned. Permit its successor into the
    // registered bridge on clear, never before, and only behind the RB reader.
    reg rms_armed;
    wire rms_prime = rms_flush && (rms_left > 2);
    always @(posedge clk) begin
        if (!rst_n || !is_running || rms_clear) rms_armed <= 1'b0;
        else if (rms_prime) rms_armed <= 1'b1;
    end
    wire rms_safe_read = (!rms_ahead && !rms_armed) ||
                         ((!rms_armed || rms_sum_ok) &&
                          (ch_s0_issued[8:0] < rb_rd_issued[8:0]));
    assign active   = (vs_state != VS_IDLE);

    // -------------------------------------------------------------------------
    // Dedicated Net `+0 DSP` 2nd 8-Lane FP32 Multiplier (`u_mul8_b`, 16 DSP)
    // -------------------------------------------------------------------------
    wire [7:0]   mul1_ir_v, mul1_ov_v;
    wire [255:0] mul1_od;
    wire         mul1_iv, mul1_orr;
    wire [255:0] mul1_a, mul1_b;
    wire         mul1_ir = mul1_ir_v[0];
    wire         mul1_ov = mul1_ov_v[0];

    for (genvar l = 0; l < 8; l = l + 1) begin : u_mul8_b
        opennpu_fp32_mul_pipe4 u_mb (
            .clk, .rst_n,
            .in_valid(mul1_iv), .in_ready(mul1_ir_v[l]),
            .in_a(mul1_a[32*l+:32]), .in_b(mul1_b[32*l+:32]),
            .out_valid(mul1_ov_v[l]), .out_ready(mul1_orr), .out_data(mul1_od[32*l+:32])
        );
    end

    // -------------------------------------------------------------------------
    // Constant scalar/VRF operands load directly into `out_q` FF on VS_IDLE->VS_RUN
    // (-768 FFs, -3x 256b output muxes -> -3.5K LUT & -1 LUT level on VSTREAM fanout!)
    // -------------------------------------------------------------------------
    // Empty FIFO heads track constants while idle. Only the launch edge
    // is observable, and a streamed operand still requires a valid push.
    wire         fifo_clr = !active;
    wire         s0_cload = fifo_clr && !s0_uses_f;
    wire         s1_cload = fifo_clr && !s1_uses_f;
    wire         s2_cload = fifo_clr && !s2_uses_f;
    wire [255:0] s1_cdata = flip_sign8((cfg_s1_src == 3'd5) ? {8{run_srf_s1}} : run_vrf_s1, cfg_s1_neg);
    wire [255:0] s2_cdata = flip_sign8((cfg_s2_src == 3'd3) ? {8{run_srf_s2}} : run_vrf_s2, cfg_s2_neg);

    wire         f_s0_push, f_s0_pop, f_s0_v;
    wire [255:0] f_s0_din, f_s0_d;
    wire [4:0]   f_s0_cnt;
    opennpu_vpu_vec_fifo16 #(.DATA_W(256)) u_fifo_s0 (
        .clk, .rst_n, .clear(fifo_clr),
        .const_load(s0_cload), .const_data(run_vrf_s0),
        .push(f_s0_push), .din(f_s0_din), .pop(f_s0_pop),
        .out_valid(f_s0_v), .out_data(f_s0_d), .count(f_s0_cnt)
    );

    wire         f_s1_push, f_s1_pop, f_s1_v;
    wire [255:0] f_s1_din, f_s1_d;
    wire [4:0]   f_s1_cnt;
    opennpu_vpu_vec_fifo16 #(.DATA_W(256)) u_fifo_s1 (
        .clk, .rst_n, .clear(fifo_clr),
        .const_load(s1_cload), .const_data(s1_cdata),
        .push(f_s1_push), .din(f_s1_din), .pop(f_s1_pop),
        .out_valid(f_s1_v), .out_data(f_s1_d), .count(f_s1_cnt)
    );

    wire         f_s2_push, f_s2_pop, f_s2_v;
    wire [255:0] f_s2_din, f_s2_d;
    wire [4:0]   f_s2_cnt;
    opennpu_vpu_vec_fifo16 #(.DATA_W(256)) u_fifo_s2 (
        .clk, .rst_n, .clear(fifo_clr),
        .const_load(s2_cload), .const_data(s2_cdata),
        .push(f_s2_push), .din(f_s2_din), .pop(f_s2_pop),
        .out_valid(f_s2_v), .out_data(f_s2_d), .count(f_s2_cnt)
    );

    wire         f_s2f_push, f_s2f_pop, f_s2f_v;
    wire [255:0] f_s2f_din, f_s2f_d;
    wire [4:0]   f_s2f_cnt;
    opennpu_vpu_vec_fifo16 #(.DATA_W(256), .USE_CONST_LOAD(0)) u_fifo_s2_fwd (
        .clk, .rst_n, .clear(fifo_clr),
        .push(f_s2f_push), .din(f_s2f_din), .pop(f_s2f_pop),
        .out_valid(f_s2f_v), .out_data(f_s2f_d), .count(f_s2f_cnt)
    );

    // -------------------------------------------------------------------------
    // Dual-Port X-SRAM Request Issue (AXI valid-before-ready!) + RB Reader + C-02 Port-A Co-Stream
    // 100% invariant while rd0_valid && !rd0_ready across S2 credit returns and bg_pf_mode states!
    // -------------------------------------------------------------------------
    reg  pa_hold;
    reg  pa_hold_s2;
    wire pa_s0_want = is_running && (port_a_has_s0
                      ? ((ch_s0_issued < r_vec_count) && (cred_s0 != 5'd0))
                      : (r_bg_pf_en && rms_safe_read && (ch_s0_issued < r_vec_count)));
    wire pa_s2_want = is_running && port_a_has_s2 && (ch_s2_issued < r_vec_count) && (cred_s2 != 5'd0);
    wire pa_pick_live = pa_s2_want && (!pa_s0_want || pa_rr);
    wire pa_pick_s2   = pa_hold ? pa_hold_s2 : pa_pick_live;
    wire pa_q_ok      = (pa_q_cnt < 4'd8);

    assign rd0_valid       = pa_hold || ((pa_s0_want || pa_s2_want) && pa_q_ok);
    assign rd0_bf16        = pa_pick_s2 ? ch_s2_bf16 : (ch_s0_i8 || ch_s0_bf16);
    assign rd0_single_bank = pa_pick_s2 ? (ch_s2_bf16 || ch_s2_oob || ch_s2_le4)
                                        : (ch_s0_i8 || ch_s0_bf16 || ch_s0_oob || ch_s0_le4);
    assign rd0_addr        = pa_pick_s2 ? (ch_s2_oob ? ch_s2_outer : ch_s2_cur)
                                        : (ch_s0_oob ? ch_s0_outer : ch_s0_cur);
    wire rd0_fire    = rd0_valid && rd0_ready;
    wire rd0_fire_s0 = rd0_fire && !pa_pick_s2;
    wire rd0_fire_s2 = rd0_fire &&  pa_pick_s2;

    always @(posedge clk) begin
        if (!rst_n || !is_running) begin
            pa_hold    <= 1'b0;
            pa_hold_s2 <= 1'b0;
        end else begin
            pa_hold <= rd0_valid && !rd0_ready;
            if (!pa_hold && rd0_valid && !rd0_ready)
                pa_hold_s2 <= pa_pick_live;
        end
    end

    // A new RMS foreground row can start on the very bank where the
    // background reader is running. Skew only the *first* gamma request
    // by one clock on this collision. Never withdraw an offered request.
    reg rms_row_head;
    // Keep the bank phase running across A's inter-row gap as well:
    // for short vectors B can still be active when A resumes. The phase
    // is only a hint; either grant order is legal under backpressure.
    reg [1:0] rms_phase;
    always @(posedge clk) begin
        if (!rst_n || !rms) rms_phase <= 0;
        else if (rms_clear) rms_phase <= ch_s0_cur[1:0] + 2'd1;
        else rms_phase <= rms_phase + 2'd1;
    end
    wire [1:0] gamma_peer = pa_s0_want ? ch_s0_cur[1:0] : rms_phase;
    wire gamma_conflict = rms_row_head && r_bg_pf_en && (gamma_peer == ch_s1_cur[1:0]);
    wire pb_want = is_running && port_b_en && !gamma_conflict && (pb_q_cnt < 4'd8) &&
                   (port_b_is_s2 ? ((ch_s2_issued < r_vec_count) && (cred_s2 != 5'd0))
                                 : ((ch_s1_issued < r_vec_count) && (cred_s1 != 5'd0)));
    assign rd1_valid       = pb_want;
    assign rd1_single_bank = port_b_is_s2 ? (ch_s2_bf16 || ch_s2_oob || ch_s2_le4)
                                          : (ch_s1_u8m || ch_s1_bf16 || ch_s1_oob || ch_s1_le4);
    wire [ADDR_W-1:0] cs_addr = {ch_s1_cur[ADDR_W-1:3],
        cs_swizzle ? {ch_s1_cur[1],~ch_s1_cur[2]} : ch_s1_cur[2:1],ch_s1_cur[0]};
    assign rd1_addr        = port_b_is_s2 ? (ch_s2_oob ? ch_s2_outer : ch_s2_cur)
                                          : (ch_s1_oob ? ch_s1_outer : cs_addr);
    wire rd1_fire    = rd1_valid && rd1_ready;
    wire rd1_fire_s1 = rd1_fire && !port_b_is_s2;
    wire rd1_fire_s2 = rd1_fire &&  port_b_is_s2;

    // RowBuffer II=1 stream reader
    wire rb_rd_needed = s0_is_rb || s1_is_rb;
    assign rb_rd_en   = is_running && rb_rd_needed && (rb_rd_issued < r_vec_count) && (rb_rd_credit != 5'd0);
    assign rb_rd_addr = r_rb_base + rb_rd_off;

    // Response unpacking & FIFO pushes (Port A unpacker shared in parent!)
    wire       pa_h_is_s2   = pa_q_is_s2[pa_q_head];
    assign rsp0_meta_bf16   = pa_q_bf16[pa_q_head];
    assign rsp0_meta_i8     = pa_q_i8[pa_q_head];
    assign rsp0_meta_hi8    = pa_q_hi8[pa_q_head];
    assign rsp0_meta_mask   = pa_q_mask[pa_q_head];
    wire [255:0] pa_unp_raw = rsp0_unp_data;
    wire pa_rsp_fire = active && (pa_q_cnt != 4'd0) && rsp0_valid;

    wire       pb_h_is_s2 = pb_q_is_s2[pb_q_head];
    wire       pb_h_bf16  = pb_q_bf16[pb_q_head];
    wire       pb_h_u8m   = pb_q_u8m[pb_q_head];
    wire       pb_h_hi8   = pb_q_hi8[pb_q_head];
    wire [7:0] pb_h_mask  = pb_q_mask[pb_q_head];
    wire [255:0] pb_unp_vec = pb_h_u8m
        ? unpack_u8mask_to_fp32(pb_h_hi8 ? rsp1_data[127:64] : rsp1_data[63:0])
        : (pb_h_bf16 ? unpack_bf16_to_fp32(rsp1_data[127:0]) : rsp1_data);
    wire [255:0] pb_unp_raw = mask_vec_fp32(pb_unp_vec, pb_h_mask, 32'd0);
    wire pb_rsp_fire = active && (pb_q_cnt != 4'd0) && rsp1_valid;

    assign f_s0_push = s0_is_rb ? rb_rd_q_v : (pa_rsp_fire && !pa_h_is_s2);
    assign f_s0_din  = s0_is_rb ? rb_rd_q   : pa_unp_raw;

    assign f_s1_push = s1_is_rb ? rb_rd_q_v : (pb_rsp_fire && !pb_h_is_s2);
    // Split before the existing registered FIFO outputs. Each pair's
    // two coefficients are broadcast BEFORE applying its destination mask.
    // In particular odd tails still need the sine of the last pair.
    wire [255:0] pb_cos, pb_sin;
    for (genvar p = 0; p < 4; p = p+1) begin : cs_pair
        assign pb_cos[64*p+:32] = pb_unp_raw[64*p+:32];
        assign pb_sin[64*p+32+:32] = pb_unp_raw[64*p+32+:32];
        assign pb_cos[64*p+32+:32] = packed_cs ?
            (pb_h_mask[2*p+1] ? pb_unp_vec[64*p+:32] : 32'd0) : pb_unp_raw[64*p+32+:32];
        assign pb_sin[64*p+:32] = packed_cs ?
            (pb_h_mask[2*p] ? pb_unp_vec[64*p+32+:32] : 32'd0) : pb_unp_raw[64*p+:32];
    end
    assign f_s1_din  = flip_sign8(s1_is_rb ? rb_rd_q : pb_cos, cfg_s1_neg);

    assign f_s2_push = packed_cs ? pb_rsp_fire : port_b_is_s2 ? (pb_rsp_fire && pb_h_is_s2) : (pa_rsp_fire && pa_h_is_s2);
    assign f_s2_din  = flip_sign8((packed_cs || port_b_is_s2) ? pb_sin : pa_unp_raw, cfg_s2_neg);

    // -------------------------------------------------------------------------
    // Stage A: Launch -> Execution Unit -> 2-Entry Circular Registered-Ready Skid
    //          (0 write shift-muxes, PURE FF ready -> ZERO combinational loops!)
    // -------------------------------------------------------------------------
    reg  [1:0]   a_sk_cnt;
    reg          a_sk_rd, a_sk_wr;
    reg  [255:0] a_sk_d [0:1];
    wire         a_out_v      = (a_sk_cnt != 2'd0);
    wire [255:0] a_out_d      = a_sk_d[a_sk_rd];
    wire         a_out_accept = (a_sk_cnt < 2'd2); // PURE FF OUTPUT -> breaks all loops!
    wire         a_out_rdy;

    wire a_s0_ok   = s0_uses_f ? f_s0_v : 1'b1;
    wire a_s1_ok   = (!a_uses_s1 || !s1_uses_f) ? 1'b1 : f_s1_v;
    wire a_s2_ok   = (!a_is_rope || !s2_uses_f) ? 1'b1 : f_s2_v;
    wire a_s2f_ok  = !(a_is_rope && (b_uses_s2 || c_uses_s2) && s2_uses_f) || (f_s2f_cnt < 5'd16);
    wire a_in_v    = is_running && !rms_mul_wait && (a_launched < r_vec_count) && a_s0_ok && a_s1_ok && a_s2_ok && a_s2f_ok;
    wire [255:0] a_s0_d   = f_s0_d;
    wire [255:0] s1_val_d = f_s1_d;
    wire [255:0] s2_val_d = f_s2_d;

    reg  a_in_rdy;
    always @* begin
        case (cfg_stage_a)
            4'd0:             a_in_rdy = a_out_accept;
            4'd1, 4'd2, 4'd10: a_in_rdy = add_ir;
            4'd3, 4'd4, 4'd8, 4'd9: a_in_rdy = mul0_ir;
            4'd5:             a_in_rdy = cvt_ir;
            4'd6:             a_in_rdy = act_ir;
            4'd7:             a_in_rdy = sfu_ir;
            4'd11:            a_in_rdy = mul0_ir && mul1_ir;
            default:          a_in_rdy = a_out_accept;
        endcase
    end
    wire a_fire = a_in_v && a_in_rdy;

    // A-FMA / A-ROPE internal links -> u_add8
    wire a_fma_s2_v  = s2_uses_f ? f_s2_v : 1'b1;
    wire a_fma_s2f_ok = !((b_uses_s2 || c_uses_s2) && s2_uses_f) || (f_s2f_cnt < 5'd16);
    wire a_fma_add_iv = (cfg_stage_a == 4'd4) && mul0_ov && a_fma_s2_v && a_fma_s2f_ok;
    wire a_fma_fire   = a_fma_add_iv && add_ir;
    wire a_rope_add_iv = a_is_rope && mul0_ov && mul1_ov;

    reg         a_unit_ov;
    always @* begin
        case (r_a_od_sel)
            3'd0:    a_unit_ov = a_in_v;
            3'd1:    a_unit_ov = add_ov;
            3'd2:    a_unit_ov = mul0_ov && !rms_scalar_out;
            3'd3:    a_unit_ov = cvt_ov;
            3'd4:    a_unit_ov = act_ov;
            3'd5:    a_unit_ov = sfu_ov;
            default: a_unit_ov = a_in_v;
        endcase
    end
    // Shared 6:1 ALU output mux serves BOTH Stage-A (active=1) AND normal VRF ALU writeback (active=0)!
    wire [2:0]   a_od_mux_sel = active ? r_a_od_sel : norm_alu_wb_sel;
    wire [255:0] a_od_slot0   = active ? a_s0_d     : norm_fast_data;
    reg  [255:0] a_unit_od;
    always @* begin
        case (a_od_mux_sel)
            3'd0:    a_unit_od = a_od_slot0;
            3'd1:    a_unit_od = add_od;
            3'd2:    a_unit_od = mul0_od;
            3'd3:    a_unit_od = cvt_od;
            3'd4:    a_unit_od = act_od;
            default: a_unit_od = sfu_od;
        endcase
    end
    assign shared_alu_od = a_unit_od;
    wire a_sk_push = a_unit_ov && a_out_accept;
    wire a_sk_pop  = a_out_v   && a_out_rdy;

    // -------------------------------------------------------------------------
    // Stage B: Launch -> Execution Unit -> 2-Entry Circular Registered-Ready Skid
    //          (ZERO extra cycle when `cfg_stage_b == 4'd0` BYPASS!)
    // -------------------------------------------------------------------------
    reg  [1:0]   b_sk_cnt;
    reg          b_sk_rd, b_sk_wr;
    reg  [255:0] b_sk_d [0:1];
    wire         b_out_r_v    = (b_sk_cnt != 2'd0);
    wire [255:0] b_out_r_d    = b_sk_d[b_sk_rd];
    wire         b_out_accept = (b_sk_cnt < 2'd2); // PURE FF OUTPUT!
    wire         b_out_rdy;

    wire b_s1_ok        = !b_uses_s1 ? 1'b1 : (s1_uses_f ? f_s1_v : 1'b1);
    wire b_s2_ok        = !b_launch_s2 ? 1'b1 : (b_s2_from_fwd ? f_s2f_v : (s2_uses_f ? f_s2_v : 1'b1));
    wire b_s2f_ok       = !(b_launch_s2 && c_uses_s2 && s2_uses_f && !b_s2_from_fwd) || (f_s2f_cnt < 5'd16);
    wire b_red_ok       = !red_at_a_sq || red_s0_ready;

    wire b_in_v         = !b_bypass && a_out_v && b_s1_ok && b_s2_ok && b_s2f_ok && b_red_ok;
    wire mul_b_ir       = b_use_mul1 ? mul1_ir : mul0_ir;
    wire mul_b_ov       = b_use_mul1 ? mul1_ov : mul0_ov;
    wire [255:0] mul_b_od = b_use_mul1 ? mul1_od : mul0_od;

    reg  b_in_rdy;
    always @* begin
        case (cfg_stage_b)
            4'd1, 4'd2:             b_in_rdy = add_ir;
            4'd3, 4'd4, 4'd5, 4'd8: b_in_rdy = mul_b_ir;
            4'd6:                   b_in_rdy = sfu_ir;
            4'd7:                   b_in_rdy = act_ir;
            4'd9:                   b_in_rdy = cvt_ir;
            default:                b_in_rdy = 1'b1;
        endcase
    end
    assign a_out_rdy = b_bypass ? b_out_rdy : (b_s1_ok && b_s2_ok && b_s2f_ok && b_red_ok && b_in_rdy);
    wire   b_fire    = !b_bypass && a_out_v && a_out_rdy;

    // B-FMA internal link (`mul_b_od + S2 -> u_add8`)
    wire b_fma_s2_v   = s2_uses_f ? f_s2_v : 1'b1;
    wire b_fma_s2f_ok = !(c_uses_s2 && s2_uses_f) || (f_s2f_cnt < 5'd16);
    wire b_fma_add_iv = (cfg_stage_b == 4'd5) && mul_b_ov && b_fma_s2_v && b_fma_s2f_ok;
    wire b_fma_fire   = b_fma_add_iv && add_ir;

    reg         b_unit_ov;
    reg [255:0] b_unit_od;
    always @* begin
        case (r_b_od_sel)
            3'd1:    begin b_unit_ov = add_ov;   b_unit_od = add_od;   end
            3'd2:    begin b_unit_ov = mul_b_ov; b_unit_od = mul_b_od; end
            3'd3:    begin b_unit_ov = sfu_ov;   b_unit_od = sfu_od;   end
            3'd4:    begin b_unit_ov = act_ov;   b_unit_od = act_od;   end
            3'd5:    begin b_unit_ov = cvt_ov;   b_unit_od = cvt_od;   end
            default: begin b_unit_ov = 1'b0;     b_unit_od = 256'd0;   end
        endcase
    end
    wire b_sk_push = !b_bypass && b_unit_ov && b_out_accept;
    wire b_sk_pop  = !b_bypass && b_out_r_v && b_out_rdy;

    wire         b_out_v = b_bypass ? a_out_v : b_out_r_v;
    wire [255:0] b_out_d = b_bypass ? a_out_d : b_out_r_d;

    // -------------------------------------------------------------------------
    // occupancy and downstream VST/RED readiness only. A retiring
    // result may be replaced immediately, including after a stall.
    reg          c_out_r_v;
    reg  [255:0] c_out_r_d;
    wire         c_out_rdy;
    wire         c_out_accept = !c_out_r_v || c_out_rdy;

    wire c_s2_ok        = !c_uses_s2 ? 1'b1 : (c_s2_from_fwd ? f_s2f_v : (s2_uses_f ? f_s2_v : 1'b1));
    wire [255:0] c_s2_d = c_s2_from_fwd ? f_s2f_d : s2_val_d;
    wire c_in_v         = !c_bypass && b_out_v && c_s2_ok;

    reg  c_in_rdy;
    always @* begin
        case (cfg_stage_c)
            4'd1:       c_in_rdy = add_ir;
            4'd2:       c_in_rdy = mul1_ir;
            4'd3:       c_in_rdy = cvt_ir;
            4'd4, 4'd5: c_in_rdy = c_out_accept;
            4'd6:       c_in_rdy = act_ir;
            4'd7:       c_in_rdy = sfu_ir;
            default:    c_in_rdy = 1'b1;
        endcase
    end
    assign b_out_rdy = c_bypass ? c_out_rdy : (c_s2_ok && c_in_rdy);
    wire   c_fire    = !c_bypass && b_out_v && b_out_rdy;

    assign mm_a      = b_out_d;
    assign mm_b      = c_s2_d;
    assign mm_is_min = (cfg_stage_c == 4'd5);

    reg         c_unit_ov;
    reg [255:0] c_unit_od;
    always @* begin
        case (r_c_od_sel)
            3'd1:    begin c_unit_ov = add_ov;  c_unit_od = add_od;  end
            3'd2:    begin c_unit_ov = mul1_ov; c_unit_od = mul1_od; end
            3'd3:    begin c_unit_ov = cvt_ov;  c_unit_od = cvt_od;  end
            3'd4:    begin c_unit_ov = c_in_v;  c_unit_od = mm_out;  end
            3'd5:    begin c_unit_ov = act_ov;  c_unit_od = act_od;  end
            3'd6:    begin c_unit_ov = sfu_ov;  c_unit_od = sfu_od;  end
            default: begin c_unit_ov = 1'b0;    c_unit_od = 256'd0;  end
        endcase
    end

    wire c_sk_push = !c_bypass && c_unit_ov && c_out_accept;
    wire c_sk_pop  = !c_bypass && c_out_r_v && c_out_rdy;

    wire         c_out_v = c_bypass ? b_out_v : c_out_r_v;
    wire [255:0] c_out_d = c_bypass ? b_out_d : c_out_r_d;

    // -------------------------------------------------------------------------
    // FIFO Pop & Forward Push Wiring
    // -------------------------------------------------------------------------
    assign f_s0_pop   = a_fire && s0_uses_f;
    assign f_s1_pop   = s1_uses_f && ((a_uses_s1 && a_fire) || (!a_uses_s1 && b_uses_s1 && b_fire));

    // the owner is B or C, bypass is false and fire = in_v && unit_ready.
    // This keeps the shared ready signals out of the three stage case muxes.
    wire d_s2_b = d_s2_uses_f && !d_a_uses_s2;
    wire d_s2_c = d_s2_b && !d_b_uses_s2;
    reg s2_rope, s2_afma, s2_bfma, s2_badd, s2_bmul0, s2_bmul1;
    reg s2_cadd, s2_cmul1, s2_cmm, s2_forward;
    always @(posedge clk) begin
        if (!rst_n || op21_start_clear) begin
            s2_rope <= 1'b0; s2_afma <= 1'b0; s2_bfma <= 1'b0;
            s2_badd <= 1'b0; s2_bmul0 <= 1'b0; s2_bmul1 <= 1'b0;
            s2_cadd <= 1'b0; s2_cmul1 <= 1'b0; s2_cmm <= 1'b0;
            s2_forward <= 1'b0;
        end else if (cfg_wr_en) begin
            s2_rope  <= d_s2_uses_f && d_a_is_rope;
            s2_afma  <= d_s2_uses_f && (cfg_in_stage_a == 4'd4);
            s2_bfma  <= d_s2_b && (cfg_in_stage_b == 4'd5);
            s2_badd  <= d_s2_b && (cfg_in_stage_b == 4'd1 || cfg_in_stage_b == 4'd2);
            s2_bmul0 <= d_s2_b && (cfg_in_stage_b == 4'd4) && !d_b_use_mul1;
            s2_bmul1 <= d_s2_b && (cfg_in_stage_b == 4'd4) &&  d_b_use_mul1;
            s2_cadd  <= d_s2_c && (cfg_in_stage_c == 4'd1);
            s2_cmul1 <= d_s2_c && (cfg_in_stage_c == 4'd2);
            s2_cmm   <= d_s2_c && (cfg_in_stage_c == 4'd4 || cfg_in_stage_c == 4'd5);
            s2_forward <= (d_a_uses_s2 && (d_b_uses_s2 || d_c_uses_s2)) ||
                          (d_b_uses_s2 && d_c_uses_s2);
        end
    end
    assign f_s2_pop = (s2_rope && a_in_v && mul0_ir && mul1_ir) ||
                      (s2_afma && a_fma_fire) || (s2_bfma && b_fma_fire) ||
                      (add_ir && ((s2_badd && b_in_v) || (s2_cadd && c_in_v))) ||
                      (s2_bmul0 && b_in_v && mul0_ir) ||
                      (mul1_ir && ((s2_bmul1 && b_in_v) || (s2_cmul1 && c_in_v))) ||
                      (s2_cmm && c_in_v && c_out_accept);
    assign f_s2f_push = f_s2_pop && s2_forward;
`ifndef SYNTHESIS
    wire pop_a_ref = a_fma_fire || (a_is_rope && a_fire);
    wire pop_b_ref = !a_uses_s2 && ((b_launch_s2 && b_fire) || b_fma_fire);
    wire pop_c_ref = !a_uses_s2 && !b_uses_s2 && c_uses_s2 && c_fire;
    always @(posedge clk) if (rst_n) begin
        assert (f_s2_pop == (s2_uses_f && (pop_a_ref || pop_b_ref || pop_c_ref)));
        assert (f_s2f_push == (s2_uses_f && ((pop_a_ref && (b_uses_s2 || c_uses_s2)) ||
                                             (pop_b_ref && c_uses_s2))));
    end
`endif
    assign f_s2f_din   = f_s2_d;
    assign f_s2f_pop   = s2_uses_f && (
        (b_s2_from_fwd && b_launch_s2 && b_fire) ||
        (c_s2_from_fwd && c_uses_s2 && c_fire)
    );

    // -------------------------------------------------------------------------
    // Shared Execution Unit Port Drivers (ALL 4:1 1-LUT6 selects, NO self-ref cascades!)
    // -------------------------------------------------------------------------
    assign mul0_iv  = rms_mul_wait || (is_running && (a_uses_mul ? a_in_v : (b_uses_mul ? b_in_v : 1'b0)));
    wire [255:0] normal_mul_a = !active ? norm_op0_vec : (a_uses_mul ? a_s0_d : a_out_d);
    assign mul0_a   = {normal_mul_a[255:32], rms_mul_wait ? rms_hold : normal_mul_a[31:0]};
    reg [255:0] mul0_b_m;
    always @* begin
        case (r_mul0_b_sel)
            2'd0:    mul0_b_m = a_uses_mul ? a_s0_d : a_out_d;
            2'd1:    mul0_b_m = r_saux_const;
            2'd2:    mul0_b_m = s1_val_d;
            default: mul0_b_m = s2_val_d;
        endcase
    end
    assign mul0_b   = {mul0_b_m[255:32], rms_mul_wait ? rms_recip : mul0_b_m[31:0]};
    assign mul0_orr = a_uses_mul
                      ? (a_is_rope ? add_ir :
                         (cfg_stage_a == 4'd4) ? (add_ir && a_fma_s2_v && a_fma_s2f_ok) : a_out_accept)
                      : ((cfg_stage_b == 4'd5) ? (add_ir && b_fma_s2_v && b_fma_s2f_ok) : b_out_accept);

    // MUL1 (`u_mul8_b`): PURE 3:1 mul1_a + PURE 4:1 mul1_b (1 LUT6 level -> cuts ~2.8K LUT!)
    assign mul1_iv   = is_running && (a_is_rope ? a_in_v : b_owns_mul1 ? b_in_v : (c_uses_mul ? c_in_v : 1'b0));
    reg [255:0] mul1_a_m;
    always @* begin
        case (r_mul1_a_sel)
            2'd0:    mul1_a_m = swap_neg8(a_s0_d);
            2'd1:    mul1_a_m = a_out_d;
            default: mul1_a_m = b_out_r_d;
        endcase
    end
    assign mul1_a    = mul1_a_m;
    reg [255:0] mul1_b_m;
    always @* begin
        case (r_mul1_b_sel)
            2'd0:    mul1_b_m = a_out_d;
            2'd1:    mul1_b_m = s1_val_d;
            2'd2:    mul1_b_m = s2_val_d;
            default: mul1_b_m = f_s2f_d;
        endcase
    end
    assign mul1_b    = mul1_b_m;
    assign mul1_orr  = a_is_rope ? add_ir :
                       b_owns_mul1
                       ? ((cfg_stage_b == 4'd5) ? (add_ir && b_fma_s2_v && b_fma_s2f_ok) : b_out_accept)
                       : c_out_accept;

    // ADD (`u_add8`): compact 5:1 add_a + 4:1 add_b!
    assign add_iv = rms ? rms_scalar_pop : is_running && (
        a_uses_add ? (a_is_rope ? a_rope_add_iv : (cfg_stage_a == 4'd4) ? a_fma_add_iv : a_in_v) :
        b_uses_add ? ((cfg_stage_b == 4'd5) ? b_fma_add_iv : b_in_v) :
        c_uses_add ? c_in_v : 1'b0
    );
    reg [255:0] add_a_m;
    always @* begin
        case (r_add_a_sel)
            3'd0:    add_a_m = a_s0_d;
            3'd1:    add_a_m = a_out_d;
            3'd2:    add_a_m = b_out_r_d;
            3'd3:    add_a_m = mul0_od;
            default: add_a_m = mul1_od;
        endcase
    end
    assign add_a = {add_a_m[255:32], rms ? mul0_od[31:0] : add_a_m[31:0]};
    wire [255:0] s2_add_src = r_add_s2_fwd ? f_s2f_d : s2_val_d;
    reg [255:0] add_b_m;
    always @* begin
        case (r_add_b_sel)
            2'd0:    add_b_m = s1_val_d;
            2'd1:    add_b_m = s2_add_src;
            2'd2:    add_b_m = r_saux_const;
            default: add_b_m = mul1_od;
        endcase
    end
    wire [255:0] normal_add_b = flip_sign8(add_b_m, r_add_b_neg);
    assign add_b   = {normal_add_b[255:32], rms ? rms_eps : normal_add_b[31:0]};
    assign add_orr = a_uses_add ? a_out_accept :
                     b_uses_add ? b_out_accept : c_out_accept;

    // SFU / ACT / CVT: Folded 4:1 1-LUT6 input muxes (includes norm_op0_vec when !active!)
    wire a_owns_sfu = (cfg_stage_a == 4'd7);
    wire b_owns_sfu = (cfg_stage_b == 4'd6);
    wire c_owns_sfu = (cfg_stage_c == 4'd7);
    assign sfu_iv   = rms ? add_ov : is_running && (a_owns_sfu ? a_in_v : b_owns_sfu ? b_in_v : c_owns_sfu ? c_in_v : 1'b0);
    assign sfu_op   = rms ? 3'd3 : cfg_sfu_act_subop;
    wire [255:0] normal_sfu_in = !active ? norm_op0_vec :
                      (r_sfu_in_sel == 2'd0) ? a_s0_d : (r_sfu_in_sel == 2'd1) ? a_out_d : b_out_r_d;
    assign sfu_in   = {normal_sfu_in[255:32], rms ? add_od[31:0] : normal_sfu_in[31:0]};
    assign sfu_orr  = a_owns_sfu ? a_out_accept : b_owns_sfu ? b_out_accept : c_out_accept;

    wire a_owns_act = (cfg_stage_a == 4'd6);
    wire b_owns_act = (cfg_stage_b == 4'd7);
    wire c_owns_act = (cfg_stage_c == 4'd6);
    assign act_iv   = is_running && (a_owns_act ? a_in_v : b_owns_act ? b_in_v : c_owns_act ? c_in_v : 1'b0);
    assign act_mode = cfg_sfu_act_subop;
    assign act_in   = !active ? norm_op0_vec :
                      (r_act_in_sel == 2'd0) ? a_s0_d : (r_act_in_sel == 2'd1) ? a_out_d : b_out_r_d;
    assign act_orr  = a_owns_act ? a_out_accept : b_owns_act ? b_out_accept : c_out_accept;

    wire a_owns_cvt  = (cfg_stage_a == 4'd5);
    wire b_owns_cvt  = (cfg_stage_b == 4'd9);
    wire c_owns_cvt  = (cfg_stage_c == 4'd3);
    assign cvt_iv     = is_running && (a_owns_cvt ? a_in_v : b_owns_cvt ? b_in_v : c_owns_cvt ? c_in_v : 1'b0);
    assign cvt_is_f2i = !a_owns_cvt;
    assign cvt_subop  = cfg_cvt_subop;
    assign cvt_in     = !active ? norm_op0_vec :
                        (r_cvt_in_sel == 2'd0) ? a_s0_d : (r_cvt_in_sel == 2'd1) ? a_out_d : b_out_r_d;
    assign cvt_orr    = a_owns_cvt ? a_out_accept : b_owns_cvt ? b_out_accept : c_out_accept;

    // -------------------------------------------------------------------------
    // Final Sinks: VST + RED + RB Taps
    // -------------------------------------------------------------------------
    wire need_vst  = (cfg_sink_vst != 2'd0);
    wire need_red  = (cfg_tap_red  != 2'd0) && !red_at_a_sq;
    assign c_out_rdy = is_running &&
                       (!need_vst || st_skid_ready) &&
                       (!need_red || red_s0_ready);
    wire vec_retire  = c_out_v && c_out_rdy;
    assign vec_retire_pulse = vec_retire;
    assign math_fire = is_running && (a_fire || b_fire || c_fire || vec_retire);

    reg [31:0] dst_tail_strb;
    always @* begin
        dst_tail_strb = 32'd0;
        for (integer l = 0; l < 8; l = l + 1) begin
            if (ch_dst_bf16) dst_tail_strb[2*l+:2] = {2{ch_dst_mask[l]}};
            else             dst_tail_strb[4*l+:4] = {4{ch_dst_mask[l]}};
        end
    end
    assign st_push    = vec_retire && need_vst && (|ch_dst_mask);
    assign st_is_bf16 = ch_dst_bf16 && !ch_dst_i8;
    assign st_is_int  = ch_dst_i8 || (cfg_stage_c == 4'd3) || (c_bypass && (cfg_stage_b == 4'd9));
    assign st_addr_d  = ch_dst_cur;
    assign st_data_d  = ch_dst_i8
                        ? (ch_dst_half8 ? {128'd0, c_out_d[63:0], 64'd0} : {192'd0, c_out_d[63:0]})
                        : c_out_d;
    assign st_strb_d  = ch_dst_i8
                        ? (ch_dst_half8 ? {16'd0, ch_dst_mask, 8'd0} : {24'd0, ch_dst_mask})
                        : dst_tail_strb;

    // C-02 Background Port-A Co-Stream response pulse (writes RB[rb_base^256] + reduces Row r+1 simultaneously!)
    wire bg_pf_rsp = is_running && r_bg_pf_en && pa_rsp_fire && !pa_h_is_s2;

    // RED sink formatting (parent applies single shared mask_vec_fp32!)
    wire [7:0] retire_mask   = (retire_cnt == r_vec_last) ? r_last_mask : 8'hff;
    wire [7:0] a_launch_mask = (a_launched == r_vec_last) ? r_last_mask : 8'hff;
    wire [7:0] a_out_mask    = (a_out_idx  == r_vec_last) ? r_last_mask : 8'hff;
    assign red_push   = r_bg_pf_en  ? bg_pf_rsp
                      : red_at_a_sq ? a_sk_pop
                      : (vec_retire && need_red);
    assign red_is_max = r_bg_pf_en  ? (cfg_bg_pf_mode == 2'd3)
                      : red_at_a_sq ? 1'b0
                      : (cfg_tap_red >= 2'd2);
    assign red_is_sq  = r_bg_pf_en  ? (cfg_bg_pf_mode == 2'd2) : red_at_a_sq;
    assign red_vec    = r_bg_pf_en  ? pa_unp_raw
                      : red_at_a_sq ? a_out_d
                      : c_out_d;
    assign red_mask   = r_bg_pf_en  ? pa_q_mask[pa_q_head]
                      : red_at_a_sq ? a_out_mask
                      : retire_mask;

    // RB write tap (parent applies single shared mask_vec_fp32!)
    wire rb_wr_s0 = (cfg_tap_rb == 2'd1) && a_fire;
    wire rb_wr_a  = (cfg_tap_rb == 2'd2) && a_out_v && a_out_rdy;
    wire rb_wr_c  = (cfg_tap_rb == 2'd3) && vec_retire;
    // The configured tap is exclusive. Handshake gates WE only, so
    // downstream backpressure cannot steer the BRAM address or data.
    wire tap_s0 = cfg_tap_rb == 2'd1;
    wire tap_a  = cfg_tap_rb == 2'd2;
    wire [255:0] rb_wr_raw = tap_s0 ? a_s0_d        : tap_a ? a_out_d    : c_out_d;
    wire [7:0]   rb_wr_msk = tap_s0 ? a_launch_mask : tap_a ? a_out_mask : retire_mask;
    assign rb_wr_en   = is_running && (r_bg_pf_en ? bg_pf_rsp : (rb_wr_s0 || rb_wr_a || rb_wr_c));
    assign rb_wr_addr = r_bg_pf_en ? ((r_rb_base ^ {~rms_ahead,8'd0}) + pf_rcvd[8:0])
                                   : (r_rb_base + (tap_s0 ? a_launched[8:0] : tap_a ? a_out_idx[8:0] : retire_cnt[8:0]));
    assign rb_wr_data = r_bg_pf_en ? pa_unp_raw : rb_wr_raw;
    assign rb_wr_mask = r_bg_pf_en ? 8'hff      : rb_wr_msk;

    // Auto-drain & completion handshake
    wire drain_clear = (vs_state == VS_DRAIN) && !st_skid_valid && !red_s0_valid &&
                       (pa_q_cnt == 4'd0) && (pb_q_cnt == 4'd0) && !rb_rd_q_v;
    assign done_pulse   = drain_clear;
    assign wb_reset_agu = !r_no_reset_agu;
    assign wb_s0_en     = s0_is_vld;
    assign wb_s1_en     = s1_is_vld;
    assign wb_s2_en     = s2_is_vld;
    assign wb_dst_en    = need_vst;
    assign wb_s0_agu    = r_s0_agu;
    assign wb_s1_agu    = r_s1_agu;
    assign wb_s2_agu    = r_s2_agu;
    assign wb_dst_agu   = r_dst_agu;
    assign wb_s0_cur    = ch_s0_cur;  assign wb_s0_colw  = ch_s0_colw;  assign wb_s0_half8  = ch_s0_half8;
    assign wb_s1_cur    = ch_s1_cur;  assign wb_s1_colw  = ch_s1_colw;  assign wb_s1_half8  = ch_s1_half8;
    assign wb_s2_cur    = ch_s2_cur;  assign wb_s2_colw  = ch_s2_colw;  assign wb_s2_half8  = 1'b0;
    assign wb_dst_cur   = ch_dst_cur; assign wb_dst_colw = ch_dst_colw; assign wb_dst_half8 = ch_dst_half8;

    // -------------------------------------------------------------------------
    // Main Sequential Control
    // -------------------------------------------------------------------------
    wire [16:0] ov_vsum   = {1'b0, r_cfg_cols} + 17'd7;
    wire [15:0] ov_vcnt   = (ov_vsum[16:3] == 14'd0) ? 16'd1 : {2'd0, ov_vsum[16:3]};
    wire [15:0] start_cnt = run_use_imm_cnt ? run_imm_vec_cnt :
                            (r_cfg_override_dims ? ov_vcnt : run_imm_vec_cnt);
    wire        start_tmask = !run_use_imm_cnt && r_cfg_override_dims;

    // Effective dtypes on run_start
    wire st_s0_i8   = (cfg_s0_src == 3'd2);
    wire st_s0_bf16 = (cfg_s0_src == 3'd1) ||
                      ((cfg_s0_src == 3'd0) && (cfg_use_cfg_in_dt ? r_cfg_bf16_in :
                       ((r_cfg_override_agu && !r_cfg_use_inst_dtype && (run_src0_idx[2:0] < 3'd4)) ? r_cfg_bf16_in : 1'b0)));
    wire st_s1_u8m  = (cfg_s1_src == 3'd3);
    wire st_s1_bf16 = (cfg_s1_src == 3'd2) ||
                      ((cfg_s1_src == 3'd1) && (cfg_use_cfg_in_dt ? r_cfg_bf16_in :
                       ((r_cfg_override_agu && !r_cfg_use_inst_dtype && (run_src1_idx[2:0] < 3'd4)) ? r_cfg_bf16_in : 1'b0)));
    wire st_s2_bf16 = (cfg_s2_src == 3'd2) ||
                      ((cfg_s2_src == 3'd1) && (cfg_use_cfg_in_dt ? r_cfg_bf16_in :
                       ((r_cfg_override_agu && !r_cfg_use_inst_dtype && (run_src2_idx[2:0] < 3'd4)) ? r_cfg_bf16_in : 1'b0)));
    wire st_dst_i8   = (cfg_sink_vst == 2'd3);
    wire st_dst_bf16 = (cfg_sink_vst == 2'd2) ||
                       ((cfg_sink_vst == 2'd1) && (cfg_use_cfg_out_dt ? r_cfg_bf16_out :
                        ((r_cfg_override_agu && !r_cfg_use_inst_dtype && (run_agu_dst < 3'd4)) ? r_cfg_bf16_out : 1'b0)));

    // C-02 Background Port-A Co-Stream start decode
    wire       start_bg_pf   = (cfg_bg_pf_mode != 2'd0) && s0_is_rb &&
                               (cfg_tap_red == 2'd0) && (cfg_tap_rb == 2'd0) &&
                               (!run_bg_pf_guard_last || loop0_not_last);
    wire       st_pf_bf16    = cfg_use_cfg_in_dt ? r_cfg_bf16_in : cfg_bg_pf_bf16;
    wire [8:0] start_rb_base = {run_rb_base_off[8] ^ (run_rb_pingpong ? loop0_idx0 : 1'b0), run_rb_base_off[7:0]};

    // P1 #1: Pre-registered flags[17] runtime width-vs-outer-stride overlap check on OP_VCHAIN_RUN (0 CARRY8s!)
    wire st_s0_bad  = s0_is_vld && !st_s0_i8 && (run_src0_idx[2:0] < 3'd4) &&
                      (st_s0_bf16 ? agu_ost_bad_bf16[run_src0_idx[1:0]] : agu_ost_bad_fp32[run_src0_idx[1:0]]);
    wire st_pf_bad  = start_bg_pf && (run_src0_idx[2:0] < 3'd4) &&
                      (st_pf_bf16 ? agu_ost_bad_bf16[run_src0_idx[1:0]] : agu_ost_bad_fp32[run_src0_idx[1:0]]);
    wire st_s1_bad  = s1_is_vld && !st_s1_u8m && (run_src1_idx[2:0] < 3'd4) &&
                      (st_s1_bf16 ? agu_ost_bad_bf16[run_src1_idx[1:0]] : agu_ost_bad_fp32[run_src1_idx[1:0]]);
    wire st_s2_bad  = s2_is_vld && (run_src2_idx[2:0] < 3'd4) &&
                      (st_s2_bf16 ? agu_ost_bad_bf16[run_src2_idx[1:0]] : agu_ost_bad_fp32[run_src2_idx[1:0]]);
    wire st_dst_bad = need_vst && !st_dst_i8 && (run_agu_dst < 3'd4) &&
                      (st_dst_bf16 ? agu_ost_bad_bf16[run_agu_dst[1:0]] : agu_ost_bad_fp32[run_agu_dst[1:0]]);
    wire rms_layout_ok = r_cfg_override_agu && r_cfg_override_dims && r_cfg_use_inst_dtype &&
                          !run_use_imm_cnt && !run_bg_pf_guard_last && !run_rb_pingpong &&
                          !run_no_reset_agu &&
                          init_s1_clean && init_dst_clean && (r_cfg_cols != 16'd0) &&
                          (start_rb_base == 0) && (start_cnt >= 1) && (start_cnt <= 256) &&
                          (run_rows != 0) && start_bg_pf && (cfg_bg_pf_mode == 2) && st_pf_bf16 &&
                          (cfg_stage_a == 9) && (cfg_stage_b == 3) && (cfg_stage_c == 0) &&
                          (cfg_s1_src == 2) && (cfg_sink_vst == 2) &&
                          (init_s0_ostride == start_cnt) && (init_s1_ostride == 0) &&
                          (init_dst_ostride == start_cnt);
    wire [ADDR_W-1:0] st_s0_step  = st_s0_bf16  ? 16'd1 : ((r_cfg_override_agu && (run_src0_idx[2:0] < 3'd4)) ? 16'd2 : init_s0_istride[ADDR_W-1:0]);
    wire [ADDR_W-1:0] st_s1_step  = st_s1_bf16  ? 16'd1 : ((r_cfg_override_agu && (run_src1_idx[2:0] < 3'd4)) ? 16'd2 : init_s1_istride[ADDR_W-1:0]);
    wire [ADDR_W-1:0] st_s2_step  = st_s2_bf16  ? 16'd1 : ((r_cfg_override_agu && (run_src2_idx[2:0] < 3'd4)) ? 16'd2 : init_s2_istride[ADDR_W-1:0]);
    wire [ADDR_W-1:0] st_dst_step = st_dst_bf16 ? 16'd1 : ((r_cfg_override_agu && (run_agu_dst < 3'd4))       ? 16'd2 : init_dst_istride[ADDR_W-1:0]);

    wire [15:0] st_s0_row_w  = st_s0_i8  ? {1'b0, r_bf16_row_w[15:1]} : (st_s0_bf16  ? r_bf16_row_w : r_fp32_row_w);
    wire [15:0] st_s1_row_w  = st_s1_bf16 ? r_bf16_row_w : r_fp32_row_w;
    wire [15:0] st_s2_row_w  = st_s2_bf16 ? r_bf16_row_w : r_fp32_row_w;
    wire [15:0] st_dst_row_w = st_dst_i8 ? {1'b0, r_bf16_row_w[15:1]} : (st_dst_bf16 ? r_bf16_row_w : r_fp32_row_w);
    wire any_wrap_start = st_s1_wrap || st_s2_wrap || st_rb_wrap;
    wire [13:0] rb_row_end   = {5'd0, start_rb_base} + {1'b0, r_cfg_cols[15:3]};
    wire        wrap_rb_oob  = st_rb_wrap && (rb_row_end > 14'd512);
    wire        rb_lin_use   = s0_is_rb || (s1_is_rb && !st_rb_wrap) || (cfg_tap_rb != 2'd0) || start_bg_pf;
    wire        rb_half_mode = run_rb_pingpong || start_bg_pf;
    wire [16:0] rb_lin_end   = (rb_half_mode ? {9'd0, start_rb_base[7:0]} : 17'd0) + {1'b0, start_cnt};
    wire        rb_lin_oob   = rb_lin_use && (rb_lin_end > (rb_half_mode ? 17'd256 : 17'd512));
    wire        wrap_agu_bad =
        (s0_is_vld && (!init_s0_clean ||
                       (st_s0_i8 && init_s0_half8) ||
                       (!st_s0_i8 && (st_s0_step != (st_s0_bf16 ? ADDR_W'(1) : ADDR_W'(2)))))) ||
        (s1_is_vld && (!init_s1_clean ||
                       (st_s1_u8m && init_s1_half8) ||
                       (!st_s1_u8m && (st_s1_step != (st_s1_bf16 ? ADDR_W'(1) : ADDR_W'(2)))))) ||
        (s2_is_vld && (!init_s2_clean ||
                       (st_s2_step != (st_s2_bf16 ? ADDR_W'(1) : ADDR_W'(2))))) ||
        (need_vst  && (!init_dst_clean ||
                       (st_dst_i8 && init_dst_half8) ||
                       (!st_dst_i8 && (st_dst_step != (st_dst_bf16 ? ADDR_W'(1) : ADDR_W'(2))))));
    wire cs_run_bad = packed_cs && (
         (cs_swizzle && (r_cfg_cols[4:0] != 0 || init_s1_cur[2:0] != 0 ||
          init_s0_cur[1:0] != 0 || init_s1_ostride[2:0] != 0)) ||
         !r_cfg_use_inst_dtype || !r_cfg_override_dims ||
         !r_cfg_override_agu || (run_src0_idx != 0) || (run_src1_idx != 1) ||
         (run_agu_dst != 3) || (r_cfg_cols == 0) || run_no_reset_agu ||
         run_rb_pingpong || wrap_agu_bad ||
         (run_use_imm_cnt && ((r_cfg_cols[2:0] != 0) || (run_imm_vec_cnt == 0) ||
         (init_s0_ostride != r_bf16_row_w) || (init_dst_ostride != r_bf16_row_w) ||
         ((init_s1_ostride != 0) &&
          (init_s1_ostride != (st_s1_bf16 ? r_bf16_row_w : r_fp32_row_w))))));
    wire        red_a_shape_bad = red_at_a_sq && (
        !r_cfg_override_dims || (r_cfg_cols == 16'd0) || run_rms || wrap_agu_bad ||
        (run_use_imm_cnt && ((r_cfg_cols[2:0] != 3'd0) || (run_imm_vec_cnt == 16'd0) ||
                             ({3'd0, r_cfg_cols[15:3]} != run_imm_vec_cnt)))
    );
    //   1) Reject BF16 unpack into VI2F or BF16 pack after VF2I.
    //   2) Reject VRF-backed integer/packed-i8 sources into FP32 stages, or mismatched VRF tag into VI2F!
    wire        s0_vrf_dt_bad = (cfg_s0_src == 3'd4) && (
        (cfg_stage_a == 4'd5) ? ((cfg_cvt_subop == 3'd2) ? !init_s0_vrf_i8 : !(init_s0_vrf_int && !init_s0_vrf_i8))
                              : init_s0_vrf_int
    );
    wire        s1_vrf_dt_bad = (a_uses_s1 || b_uses_s1) && !s1_uses_f && (cfg_s1_src != 3'd5) && init_s1_vrf_int;
    wire        s2_vrf_dt_bad = (a_uses_s2 || b_uses_s2 || c_uses_s2) && !s2_uses_f && (cfg_s2_src != 3'd3) && init_s2_vrf_int;
    wire        run_dt_bad = ((cfg_stage_a == 4'd5) && st_s0_bf16) ||
                             (((cfg_stage_c == 4'd3) || (c_bypass && (cfg_stage_b == 4'd9))) &&
                              need_vst && !st_dst_i8 && st_dst_bf16) ||
                             s0_vrf_dt_bad || s1_vrf_dt_bad || s2_vrf_dt_bad;
    wire wrap_run_bad   = !packed_cs && any_wrap_start && (
        (r_cfg_cols == 16'd0) || (r_cfg_cols[2:0] != 3'd0) || (run_imm_vec_cnt == 16'd0) ||
        run_no_reset_agu || run_rms || run_rb_pingpong || (cfg_bg_pf_mode != 2'd0) || (cfg_tap_rb != 2'd0) ||
        wrap_rb_oob || wrap_agu_bad ||
        ((st_s0_i8 || st_dst_i8) && (r_cfg_cols[3:0] != 4'd0)) ||
        (s0_is_vld && (init_s0_ostride != st_s0_row_w)) ||
        (need_vst  && (init_dst_ostride != st_dst_row_w)) ||
        (s1_is_vld && !st_s1_wrap && (st_s1_u8m || (init_s1_ostride != st_s1_row_w))) ||
        (s2_is_vld && !st_s2_wrap && (init_s2_ostride != st_s2_row_w))
    );
    // on every active FP32 channel so ch_*_ebase stays strictly lockstep with tail_ebase_sat(ch_*_colw, ...)!
    wire tmask_stride_bad = start_tmask && (
        (s0_is_vld && !st_s0_i8  && !st_s0_bf16  && (st_s0_step  != ADDR_W'(2))) ||
        (s1_is_vld && !st_s1_u8m && !st_s1_bf16  && (st_s1_step  != ADDR_W'(2))) ||
        (s2_is_vld &&               !st_s2_bf16  && (st_s2_step  != ADDR_W'(2))) ||
        (need_vst  && !st_dst_i8 && !st_dst_bf16 && (st_dst_step != ADDR_W'(2)))
    );
    assign run_stride_fault = (run_rms && !rms_layout_ok) || bad_cs_cfg || cs_run_bad ||
        bad_vchain_cfg || bad_red_a_sq || red_a_shape_bad || run_dt_bad || wrap_run_bad || rb_lin_oob ||
        tmask_stride_bad ||
        (chk_stride_en && (st_s0_bad || st_pf_bad || st_s1_bad || st_s2_bad || st_dst_bad));

    wire fg_done_now = fg_done || (vec_retire && ((retire_cnt + 16'd1) == r_vec_count));
    wire rms_next = rms && (rms_left > 1) && rms_aux_v && fg_done_now;
    always @(posedge clk) rms_row_head <= rst_n && is_running && rms_next;
    wire bg_done_now = !r_bg_pf_en || (pf_rcvd == r_vec_count) ||
                       (bg_pf_rsp && ((pf_rcvd + 16'd1) == r_vec_count));

    wire st_s0_stream = st_s0_i8  || (st_s0_step != {ADDR_W{1'b0}}) || r_cfg_use_inst_dtype;
    wire st_s1_stream = st_s1_u8m || (st_s1_step != {ADDR_W{1'b0}}) || r_cfg_use_inst_dtype;
    wire st_s2_stream = (st_s2_step != {ADDR_W{1'b0}}) || r_cfg_use_inst_dtype;

    wire [15:0] st_s0_eb  = tail_ebase_sat(init_s0_colw,  st_s0_i8,  st_s0_bf16,  init_s0_half8);
    wire [15:0] st_s1_eb  = tail_ebase_sat(init_s1_colw,  st_s1_u8m, st_s1_bf16,  init_s1_half8);
    wire [15:0] st_s2_eb  = tail_ebase_sat(init_s2_colw,  1'b0,      st_s2_bf16,  1'b0);
    wire [15:0] st_dst_eb = tail_ebase_sat(init_dst_colw, st_dst_i8, st_dst_bf16, init_dst_half8);

    // Consume the tagged scalar before the A->B skid. The tag is the low
    // three bits of the A-vector launch count. At insertion there can be
    // no more than four older vectors in the elastic multiplier.
    always @(posedge clk) begin
        if (!rst_n || !is_running) begin
            rms <= rst_n && run_start && run_rms;
            rms_left <= run_rows;
            rms_ahead <= 1'b0; rms_flush_wait <= 1'b0;
            rms_mul_wait <= 1'b0; rms_mul_tag <= 1'b0; rms_aux_v <= 1'b0;
            rms_completed <= 3'd0;
        end else if (rms) begin
            if (bg_pf_rsp && pf_rcvd == r_vec_last) rms_flush_wait <= 1'b1;
            if (rms_flush) rms_flush_wait <= 1'b0;
            if (rms_clear) begin
                rms_hold <= rms_sum;
                rms_mul_wait <= 1'b1;
                if (rms_left > 2) rms_ahead <= 1'b1;
            end
            if (rms_mul_wait && mul0_ir) begin
                rms_mul_wait <= 1'b0;
                rms_mul_tag <= 1'b1;
                rms_want_tag <= a_launched[2:0];
            end
            if (a_sk_push) rms_completed <= rms_completed + 3'd1;
            if (rms_scalar_pop) rms_mul_tag <= 1'b0;
            if (sfu_ov) begin
                rms_aux <= sfu_od[31:0]; rms_aux_v <= 1'b1;
            end
            if (rms_next) begin
                rms_left <= rms_left - 16'd1;
                rms_ahead <= 1'b0;
                rms_aux_v <= 1'b0;
                rms_completed <= 3'd0;
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            vs_state <= VS_IDLE;
            cfg_stage_a <= 4'd0; cfg_stage_b <= 4'd0; cfg_stage_c <= 4'd0;
            cfg_sink_vst <= 2'd0; cfg_tap_red <= 2'd0; cfg_tap_rb <= 2'd0;
            cfg_sfu_act_subop <= 3'd0; cfg_cvt_subop <= 3'd0;
            cfg_s0_src <= 3'd0; cfg_s1_src <= 3'd0; cfg_s2_src <= 3'd0;
            cfg_use_cfg_in_dt <= 1'b0; cfg_use_cfg_out_dt <= 1'b0;
            cfg_s1_neg <= 1'b0; cfg_s2_neg <= 1'b0;
            cfg_bg_pf_mode <= 2'd0; cfg_bg_pf_bf16 <= 1'b0;
            a_is_rope <= 1'b0; a_uses_mul <= 1'b0; a_uses_add <= 1'b0; a_uses_s1 <= 1'b0; a_uses_s2 <= 1'b0;
            b_uses_mul <= 1'b0; b_uses_add <= 1'b0; b_uses_s1 <= 1'b0; b_launch_s2 <= 1'b0; b_uses_s2 <= 1'b0;
            b_use_mul1 <= 1'b0; b_owns_mul1 <= 1'b0; b_bypass <= 1'b1;
            c_uses_mul <= 1'b0; c_uses_add <= 1'b0; c_uses_s2 <= 1'b0; c_bypass <= 1'b1;
            s0_is_vld <= 1'b1; s0_is_rb <= 1'b0; s0_uses_f <= 1'b1;
            s1_is_vld <= 1'b0; s1_is_rb <= 1'b0; s1_uses_f <= 1'b0;
            s2_is_vld <= 1'b0; s2_uses_f <= 1'b0;
            port_b_is_s2 <= 1'b0; port_b_en <= 1'b0; port_a_has_s0 <= 1'b1; port_a_has_s2 <= 1'b0;
            b_s2_from_fwd <= 1'b0; c_s2_from_fwd <= 1'b0; r_add_s2_fwd <= 1'b0;
            r_mul0_b_sel <= 2'd2; r_mul1_a_sel <= 2'd1; r_mul1_b_sel <= 2'd1; r_add_b_sel <= 2'd0;
            r_sfu_in_sel <= 2'd0; r_act_in_sel <= 2'd0; r_cvt_in_sel <= 2'd0;
            r_add_a_sel <= 3'd0; r_a_od_sel <= 3'd0; r_b_od_sel <= 3'd0; r_c_od_sel <= 3'd0; r_add_b_neg <= 1'b0;
            r_no_reset_agu <= 1'b0; r_use_tail_mask <= 1'b0;
            r_vec_count <= 16'd0; r_vec_last <= 16'd0; r_last_mask <= 8'hff; r_rb_base <= 9'd0;
            r_s0_agu <= 3'd0; r_s1_agu <= 3'd0; r_s2_agu <= 3'd0; r_dst_agu <= 3'd0;
            r_saux_s32 <= 32'd0; r_bg_pf_en <= 1'b0; fg_done <= 1'b0; pf_rcvd <= 16'd0;
            ch_s0_outer <= {ADDR_W{1'b0}}; ch_s0_cur <= {ADDR_W{1'b0}}; ch_s0_colw <= {ADDR_W{1'b0}}; ch_s0_step <= {ADDR_W{1'b0}}; ch_s0_ebase <= 16'd0; ch_s0_issued <= 16'd0;
            ch_s0_half8 <= 1'b0; ch_s0_bf16 <= 1'b0; ch_s0_i8 <= 1'b0; ch_s0_stream <= 1'b0; ch_s0_oob <= 1'b0; ch_s0_le4 <= 1'b0; ch_s0_mask <= 8'hff;
            ch_s1_outer <= {ADDR_W{1'b0}}; ch_s1_cur <= {ADDR_W{1'b0}}; ch_s1_colw <= {ADDR_W{1'b0}}; ch_s1_step <= {ADDR_W{1'b0}}; ch_s1_ebase <= 16'd0; ch_s1_issued <= 16'd0;
            ch_s1_half8 <= 1'b0; ch_s1_bf16 <= 1'b0; ch_s1_u8m <= 1'b0; ch_s1_stream <= 1'b0; ch_s1_oob <= 1'b0; ch_s1_le4 <= 1'b0; ch_s1_mask <= 8'hff;
            ch_s2_outer <= {ADDR_W{1'b0}}; ch_s2_cur <= {ADDR_W{1'b0}}; ch_s2_colw <= {ADDR_W{1'b0}}; ch_s2_step <= {ADDR_W{1'b0}}; ch_s2_ebase <= 16'd0; ch_s2_issued <= 16'd0;
            ch_s2_bf16 <= 1'b0; ch_s2_stream <= 1'b0; ch_s2_oob <= 1'b0; ch_s2_le4 <= 1'b0; ch_s2_mask <= 8'hff;
            ch_dst_outer <= {ADDR_W{1'b0}}; ch_dst_cur <= {ADDR_W{1'b0}}; ch_dst_colw <= {ADDR_W{1'b0}}; ch_dst_step <= {ADDR_W{1'b0}}; ch_dst_ebase <= 16'd0;
            ch_dst_half8 <= 1'b0; ch_dst_bf16 <= 1'b0; ch_dst_i8 <= 1'b0; ch_dst_mask <= 8'hff;
            rb_rd_issued <= 16'd0; rb_rd_off <= 9'd0; rb_rd_credit <= 5'd16; rb_rd_q_v <= 1'b0;
            a_launched <= 16'd0; a_out_idx <= 16'd0; retire_cnt <= 16'd0;
            cred_s0 <= 5'd16; cred_s1 <= 5'd16; cred_s2 <= 5'd16; pa_rr <= 1'b0;
            pa_q_cnt <= 4'd0; pa_q_head <= 3'd0; pa_q_tail <= 3'd0;
            pb_q_cnt <= 4'd0; pb_q_head <= 3'd0; pb_q_tail <= 3'd0;
            for (integer i = 0; i < 8; i = i + 1) begin
                pa_q_is_s2[i] <= 1'b0; pa_q_bf16[i] <= 1'b0; pa_q_i8[i] <= 1'b0; pa_q_hi8[i] <= 1'b0; pa_q_mask[i] <= 8'hff;
                pb_q_is_s2[i] <= 1'b0; pb_q_bf16[i] <= 1'b0; pb_q_u8m[i] <= 1'b0; pb_q_hi8[i] <= 1'b0; pb_q_mask[i] <= 8'hff;
            end
            a_sk_cnt <= 2'd0; a_sk_rd <= 1'b0; a_sk_wr <= 1'b0;
            b_sk_cnt <= 2'd0; b_sk_rd <= 1'b0; b_sk_wr <= 1'b0;
            c_out_r_v <= 1'b0;
        end else begin
            // OP21 start clears config to safe defaults
            if (op21_start_clear) begin
                cfg_stage_a <= 4'd0; cfg_stage_b <= 4'd0; cfg_stage_c <= 4'd0;
                cfg_sink_vst <= 2'd0; cfg_tap_red <= 2'd0; cfg_tap_rb <= 2'd0;
                cfg_sfu_act_subop <= 3'd0; cfg_cvt_subop <= 3'd0;
                cfg_s0_src <= 3'd0; cfg_s1_src <= 3'd0; cfg_s2_src <= 3'd0;
                cfg_use_cfg_in_dt <= 1'b0; cfg_use_cfg_out_dt <= 1'b0;
                cfg_s1_neg <= 1'b0; cfg_s2_neg <= 1'b0;
                cfg_bg_pf_mode <= 2'd0; cfg_bg_pf_bf16 <= 1'b0;
                a_is_rope <= 1'b0; a_uses_mul <= 1'b0; a_uses_add <= 1'b0; a_uses_s1 <= 1'b0; a_uses_s2 <= 1'b0;
                b_uses_mul <= 1'b0; b_uses_add <= 1'b0; b_uses_s1 <= 1'b0; b_launch_s2 <= 1'b0; b_uses_s2 <= 1'b0;
                b_use_mul1 <= 1'b0; b_owns_mul1 <= 1'b0; b_bypass <= 1'b1;
                c_uses_mul <= 1'b0; c_uses_add <= 1'b0; c_uses_s2 <= 1'b0; c_bypass <= 1'b1;
                s0_is_vld <= 1'b1; s0_is_rb <= 1'b0; s0_uses_f <= 1'b1;
                s1_is_vld <= 1'b0; s1_is_rb <= 1'b0; s1_uses_f <= 1'b0;
                s2_is_vld <= 1'b0; s2_uses_f <= 1'b0;
                port_b_is_s2 <= 1'b0; port_b_en <= 1'b0; port_a_has_s0 <= 1'b1; port_a_has_s2 <= 1'b0;
                b_s2_from_fwd <= 1'b0; c_s2_from_fwd <= 1'b0; r_add_s2_fwd <= 1'b0;
                r_mul0_b_sel <= 2'd2; r_mul1_a_sel <= 2'd1; r_mul1_b_sel <= 2'd1; r_add_b_sel <= 2'd0;
                r_sfu_in_sel <= 2'd0; r_act_in_sel <= 2'd0; r_cvt_in_sel <= 2'd0;
                r_add_a_sel <= 3'd0; r_a_od_sel <= 3'd0; r_b_od_sel <= 3'd0; r_c_od_sel <= 3'd0; r_add_b_neg <= 1'b0;
            end else if (cfg_wr_en) begin
                cfg_stage_a        <= d_packed_cs ? 4'd11 : cfg_in_stage_a;
                cfg_stage_b        <= cfg_in_stage_b;
                cfg_stage_c        <= cfg_in_stage_c;
                cfg_sink_vst       <= cfg_in_sink_vst;
                cfg_tap_red        <= cfg_in_tap_red;
                cfg_sfu_act_subop  <= cfg_in_sfu_act_subop;
                cfg_tap_rb         <= cfg_in_tap_rb;
                cfg_cvt_subop      <= cfg_in_cvt_subop;
                cfg_s0_src         <= cfg_in_s0_src;
                cfg_s1_src         <= cfg_in_s1_src;
                cfg_s2_src         <= cfg_in_s2_src;
                cfg_use_cfg_in_dt  <= cfg_in_use_cfg_in_dt;
                cfg_use_cfg_out_dt <= cfg_in_use_cfg_out_dt;
                cfg_s1_neg         <= cfg_in_s1_neg;
                cfg_s2_neg         <= cfg_in_s2_neg;
                cfg_bg_pf_mode     <= cfg_in_bg_pf_mode;
                cfg_bg_pf_bf16     <= cfg_in_bg_pf_bf16;
                // Latch all pre-decoded flags & flat 4:1 datapath mux selects once at CFG time!
                a_is_rope     <= d_a_is_rope;
                a_uses_mul    <= d_a_uses_mul;
                a_uses_add    <= d_a_uses_add;
                a_uses_s1     <= d_a_uses_s1;
                a_uses_s2     <= d_a_uses_s2;
                b_uses_mul    <= d_b_uses_mul;
                b_uses_add    <= d_b_uses_add;
                b_uses_s1     <= d_b_uses_s1;
                b_launch_s2   <= d_b_launch_s2;
                b_uses_s2     <= d_b_uses_s2;
                b_use_mul1    <= d_b_use_mul1;
                b_owns_mul1   <= d_b_owns_mul1;
                b_bypass      <= d_b_bypass;
                c_uses_mul    <= d_c_uses_mul;
                c_uses_add    <= d_c_uses_add;
                c_uses_s2     <= d_c_uses_s2;
                c_bypass      <= d_c_bypass;
                s0_is_vld     <= d_s0_is_vld;
                s0_is_rb      <= d_s0_is_rb;
                s0_uses_f     <= d_s0_uses_f;
                s1_is_vld     <= d_s1_is_vld;
                s1_is_rb      <= d_s1_is_rb;
                s1_uses_f     <= d_s1_uses_f;
                s2_is_vld     <= d_s2_is_vld;
                s2_uses_f     <= d_s2_uses_f;
                port_b_is_s2  <= d_port_b_s2;
                port_b_en     <= d_s1_is_vld || d_port_b_s2;
                port_a_has_s0 <= d_s0_is_vld;
                port_a_has_s2 <= d_s2_is_vld && !d_port_b_s2;
                b_s2_from_fwd <= d_b_s2_fwd;
                c_s2_from_fwd <= d_c_s2_fwd;
                r_add_s2_fwd  <= d_add_s2_fwd;
                r_mul0_b_sel  <= d_a_uses_mul
                                 ? ((cfg_in_stage_a == 4'd8) ? 2'd0 :
                                    (cfg_in_stage_a == 4'd9) ? 2'd1 : 2'd2)
                                 : ((cfg_in_stage_b == 4'd8) ? 2'd0 :
                                    (cfg_in_stage_b == 4'd4) ? 2'd3 : 2'd2);
                r_mul1_a_sel  <= d_a_is_rope   ? 2'd0 :
                                 d_b_owns_mul1 ? 2'd1 :
                                 d_b_bypass    ? 2'd1 : 2'd2;
                r_mul1_b_sel  <= d_a_is_rope
                                 ? 2'd2
                                 : d_b_owns_mul1
                                   ? ((cfg_in_stage_b == 4'd8) ? 2'd0 :
                                      (cfg_in_stage_b == 4'd4) ? (d_b_s2_fwd ? 2'd3 : 2'd2) : 2'd1)
                                   : (d_c_s2_fwd ? 2'd3 : 2'd2);
                r_add_a_sel   <= d_a_uses_add
                                 ? ((cfg_in_stage_a == 4'd4 || d_a_is_rope) ? 3'd3 : 3'd0)
                                 : d_b_uses_add
                                   ? ((cfg_in_stage_b == 4'd5) ? (d_b_use_mul1 ? 3'd4 : 3'd3) : 3'd1)
                                   : (d_b_bypass ? 3'd1 : 3'd2);
                r_add_b_sel   <= d_a_uses_add
                                 ? (d_a_is_rope               ? 2'd3 :
                                    (cfg_in_stage_a == 4'd4)  ? 2'd1 :
                                    (cfg_in_stage_a == 4'd10) ? 2'd2 : 2'd0)
                                 : 2'd1;
                r_add_b_neg   <= d_a_uses_add ? ((cfg_in_stage_a == 4'd2) || (cfg_in_stage_a == 4'd10)) :
                                 d_b_uses_add ? (cfg_in_stage_b == 4'd2) : 1'b0;
                r_sfu_in_sel  <= (cfg_in_stage_a == 4'd7) ? 2'd0 : ((cfg_in_stage_b == 4'd6) || d_b_bypass) ? 2'd1 : 2'd2;
                r_act_in_sel  <= (cfg_in_stage_a == 4'd6) ? 2'd0 : ((cfg_in_stage_b == 4'd7) || d_b_bypass) ? 2'd1 : 2'd2;
                r_cvt_in_sel  <= (cfg_in_stage_a == 4'd5) ? 2'd0 : ((cfg_in_stage_b == 4'd9) || d_b_bypass) ? 2'd1 : 2'd2;
                r_a_od_sel    <= d_a_uses_add ? 3'd1 :
                                 (cfg_in_stage_a == 4'd3 || cfg_in_stage_a == 4'd8 || cfg_in_stage_a == 4'd9) ? 3'd2 :
                                 (cfg_in_stage_a == 4'd5) ? 3'd3 :
                                 (cfg_in_stage_a == 4'd6) ? 3'd4 :
                                 (cfg_in_stage_a == 4'd7) ? 3'd5 : 3'd0;
                r_b_od_sel    <= d_b_uses_add ? 3'd1 :
                                 (cfg_in_stage_b == 4'd3 || cfg_in_stage_b == 4'd4 || cfg_in_stage_b == 4'd8) ? 3'd2 :
                                 (cfg_in_stage_b == 4'd6) ? 3'd3 :
                                 (cfg_in_stage_b == 4'd7) ? 3'd4 :
                                 (cfg_in_stage_b == 4'd9) ? 3'd5 : 3'd0;
                r_c_od_sel    <= (cfg_in_stage_c == 4'd1) ? 3'd1 :
                                 (cfg_in_stage_c == 4'd2) ? 3'd2 :
                                 (cfg_in_stage_c == 4'd3) ? 3'd3 :
                                 (cfg_in_stage_c == 4'd4 || cfg_in_stage_c == 4'd5) ? 3'd4 :
                                 (cfg_in_stage_c == 4'd6) ? 3'd5 :
                                 (cfg_in_stage_c == 4'd7) ? 3'd6 : 3'd0;
            end

            case (vs_state)
                VS_IDLE: begin
                    rb_rd_q_v <= 1'b0;
                    a_sk_cnt  <= 2'd0; a_sk_rd <= 1'b0; a_sk_wr <= 1'b0;
                    b_sk_cnt  <= 2'd0; b_sk_rd <= 1'b0; b_sk_wr <= 1'b0;
                    c_out_r_v <= 1'b0;
                    r_bg_pf_en <= 1'b0; fg_done <= 1'b0; pf_rcvd <= 16'd0;
                    if (run_start) begin
                        vs_state        <= (start_cnt == 16'd0) ? VS_DRAIN : VS_RUN;
                        r_no_reset_agu  <= run_no_reset_agu;
                        r_use_tail_mask <= start_tmask;
                        r_vec_count     <= start_cnt;
                        r_vec_last      <= start_cnt - 16'd1;
                        r_last_mask     <= !start_tmask              ? 8'hff :
                                           (r_cfg_cols == 16'd0)     ? 8'h00 :
                                           (r_cfg_cols[2:0] == 3'd0) ? 8'hff : ((8'h01 << r_cfg_cols[2:0]) - 8'h01);
                        r_rb_base       <= start_rb_base;
                        r_bg_pf_en      <= start_bg_pf && (!run_rms || run_rows > 1);
                        fg_done         <= (start_cnt == 16'd0);
                        pf_rcvd         <= 16'd0;
                        r_s0_agu        <= run_src0_idx[2:0];
                        r_s1_agu        <= run_src1_idx[2:0];
                        r_s2_agu        <= run_src2_idx[2:0];
                        r_dst_agu       <= run_agu_dst;
                        r_saux_s32      <= run_srf_saux;

                        if (start_bg_pf) begin
                            ch_s0_outer  <= agu_add_sat(init_s0_outer, init_s0_ostride[ADDR_W-1:0]);
                            ch_s0_cur    <= agu_add_sat(init_s0_outer, init_s0_ostride[ADDR_W-1:0]);
                            ch_s0_colw   <= {ADDR_W{1'b0}};
                            ch_s0_half8  <= 1'b0; ch_s0_bf16 <= st_pf_bf16; ch_s0_i8 <= 1'b0;
                            ch_s0_step   <= st_pf_bf16 ? 16'd1 : 16'd2; ch_s0_stream <= 1'b1;
                            ch_s0_ebase  <= 16'd0; ch_s0_issued <= 16'd0;
                            ch_s0_oob    <= start_tmask && (16'd0 >= r_cfg_cols);
                            ch_s0_le4    <= start_tmask && (16'd4 >= r_cfg_cols);
                            ch_s0_mask   <= calc_rem_mask(16'd0, r_cfg_cols, start_tmask);
                        end else begin
                            ch_s0_outer  <= init_s0_outer; ch_s0_cur <= init_s0_cur; ch_s0_colw <= init_s0_colw;
                            ch_s0_half8  <= init_s0_half8; ch_s0_bf16 <= st_s0_bf16; ch_s0_i8 <= st_s0_i8;
                            ch_s0_step   <= st_s0_step; ch_s0_stream <= st_s0_stream;
                            ch_s0_ebase  <= st_s0_eb; ch_s0_issued <= 16'd0;
                            ch_s0_oob    <= start_tmask && st_s0_stream && (st_s0_eb >= r_cfg_cols);
                            ch_s0_le4    <= start_tmask && st_s0_stream && (({1'b0, st_s0_eb} + 17'd4) >= {1'b0, r_cfg_cols});
                            ch_s0_mask   <= calc_rem_mask(st_s0_eb, r_cfg_cols, start_tmask && st_s0_stream);
                        end

                        ch_s1_outer  <= init_s1_outer; ch_s1_cur <= init_s1_cur; ch_s1_colw <= init_s1_colw;
                        ch_s1_half8  <= init_s1_half8; ch_s1_bf16 <= st_s1_bf16; ch_s1_u8m <= st_s1_u8m;
                        ch_s1_step   <= st_s1_step; ch_s1_stream <= st_s1_stream;
                        ch_s1_ebase  <= st_s1_eb; ch_s1_issued <= 16'd0;
                        ch_s1_oob    <= start_tmask && st_s1_stream && (st_s1_eb >= r_cfg_cols);
                        ch_s1_le4    <= start_tmask && st_s1_stream && (({1'b0, st_s1_eb} + 17'd4) >= {1'b0, r_cfg_cols});
                        ch_s1_mask   <= calc_rem_mask(st_s1_eb, r_cfg_cols, start_tmask && st_s1_stream);

                        ch_s2_outer  <= init_s2_outer; ch_s2_cur <= init_s2_cur; ch_s2_colw <= init_s2_colw;
                        ch_s2_bf16   <= st_s2_bf16; ch_s2_step <= st_s2_step; ch_s2_stream <= st_s2_stream;
                        ch_s2_ebase  <= st_s2_eb; ch_s2_issued <= 16'd0;
                        ch_s2_oob    <= start_tmask && st_s2_stream && (st_s2_eb >= r_cfg_cols);
                        ch_s2_le4    <= start_tmask && st_s2_stream && (({1'b0, st_s2_eb} + 17'd4) >= {1'b0, r_cfg_cols});
                        ch_s2_mask   <= calc_rem_mask(st_s2_eb, r_cfg_cols, start_tmask && st_s2_stream);

                        ch_dst_outer <= init_dst_outer; ch_dst_cur <= init_dst_cur; ch_dst_colw <= init_dst_colw;
                        ch_dst_half8 <= init_dst_half8; ch_dst_bf16 <= st_dst_bf16; ch_dst_i8 <= st_dst_i8;
                        ch_dst_step  <= st_dst_step; ch_dst_ebase <= st_dst_eb;
                        ch_dst_mask  <= calc_rem_mask(st_dst_eb, r_cfg_cols, start_tmask);

                        rb_rd_issued <= 16'd0; rb_rd_off <= 9'd0; rb_rd_credit <= 5'd16; rb_rd_q_v <= 1'b0;
                        a_launched   <= 16'd0; a_out_idx <= 16'd0; retire_cnt <= 16'd0;
                        cred_s0      <= 5'd16; cred_s1 <= 5'd16; cred_s2 <= 5'd16;
                        pa_rr        <= 1'b0;
                        pa_q_cnt     <= 4'd0; pa_q_head <= 3'd0; pa_q_tail <= 3'd0;
                        pb_q_cnt     <= 4'd0; pb_q_head <= 3'd0; pb_q_tail <= 3'd0;
                    end
                end

                VS_RUN: begin
                    // Port A & Port B metadata trackers
                    pa_q_cnt <= pa_q_cnt + (rd0_fire ? 4'd1 : 4'd0) - (pa_rsp_fire ? 4'd1 : 4'd0);
                    if (pa_rsp_fire) pa_q_head <= pa_q_head + 3'd1;
                    if (rd0_fire) begin
                        pa_q_is_s2[pa_q_tail] <= pa_pick_s2;
                        pa_q_bf16[pa_q_tail]  <= pa_pick_s2 ? ch_s2_bf16 : ch_s0_bf16;
                        pa_q_i8[pa_q_tail]    <= pa_pick_s2 ? 1'b0       : ch_s0_i8;
                        pa_q_hi8[pa_q_tail]   <= pa_pick_s2 ? 1'b0       : ch_s0_half8;
                        pa_q_mask[pa_q_tail]  <= pa_pick_s2 ? ch_s2_mask : ch_s0_mask;
                        pa_q_tail             <= pa_q_tail + 3'd1;
                        if ((port_a_has_s0 || r_bg_pf_en) && port_a_has_s2) pa_rr <= !pa_pick_s2;
                    end

                    pb_q_cnt <= pb_q_cnt + (rd1_fire ? 4'd1 : 4'd0) - (pb_rsp_fire ? 4'd1 : 4'd0);
                    if (pb_rsp_fire) pb_q_head <= pb_q_head + 3'd1;
                    if (rd1_fire) begin
                        pb_q_is_s2[pb_q_tail] <= port_b_is_s2;
                        pb_q_bf16[pb_q_tail]  <= port_b_is_s2 ? ch_s2_bf16 : ch_s1_bf16;
                        pb_q_u8m[pb_q_tail]   <= port_b_is_s2 ? 1'b0       : ch_s1_u8m;
                        pb_q_hi8[pb_q_tail]   <= port_b_is_s2 ? 1'b0       : ch_s1_half8;
                        pb_q_mask[pb_q_tail]  <= port_b_is_s2 ? ch_s2_mask : ch_s1_mask;
                        pb_q_tail             <= pb_q_tail + 3'd1;
                    end

                    cred_s0 <= cred_s0 - ((rd0_fire_s0 && s0_is_vld) ? 5'd1 : 5'd0) + ((f_s0_pop && s0_is_vld) ? 5'd1 : 5'd0);
                    if (rd0_fire_s0) begin : s0_step_blk
                        reg [ADDR_W-1:0] stp0;
                        reg [15:0]       neb0;
                        stp0 = ch_s0_i8 ? (ch_s0_half8 ? 16'd1 : 16'd0) : ch_s0_step;
                        neb0 = ch_s0_stream ? ebase_add8_sat(ch_s0_ebase) : ch_s0_ebase;
                        ch_s0_cur    <= agu_add_sat(ch_s0_cur, stp0);
                        ch_s0_colw   <= agu_add_sat(ch_s0_colw, stp0);
                        if (ch_s0_i8) ch_s0_half8 <= ~ch_s0_half8;
                        ch_s0_ebase  <= neb0;
                        ch_s0_issued <= ch_s0_issued + 16'd1;
                        ch_s0_oob    <= r_use_tail_mask && ch_s0_stream && (neb0 >= r_cfg_cols);
                        ch_s0_le4    <= r_use_tail_mask && ch_s0_stream && (({1'b0, neb0} + 17'd4) >= {1'b0, r_cfg_cols});
                        ch_s0_mask   <= calc_rem_mask(neb0, r_cfg_cols, r_use_tail_mask && ch_s0_stream);
                    end

                    // Channel S1 AGU step & credit
                    cred_s1 <= cred_s1 - (rd1_fire_s1 ? 5'd1 : 5'd0) + ((f_s1_pop && s1_is_vld) ? 5'd1 : 5'd0);
                    if (rd1_fire_s1) begin : s1_step_blk
                        reg [ADDR_W-1:0] stp1;
                        reg [15:0]       neb1;
                        stp1 = ch_s1_u8m ? (ch_s1_half8 ? 16'd1 : 16'd0) : ch_s1_step;
                        neb1 = ch_s1_stream ? ebase_add8_sat(ch_s1_ebase) : ch_s1_ebase;
                        ch_s1_cur    <= agu_add_sat(ch_s1_cur, stp1);
                        ch_s1_colw   <= agu_add_sat(ch_s1_colw, stp1);
                        if (ch_s1_u8m) ch_s1_half8 <= ~ch_s1_half8;
                        ch_s1_ebase  <= neb1;
                        ch_s1_issued <= ch_s1_issued + 16'd1;
                        ch_s1_oob    <= r_use_tail_mask && ch_s1_stream && (neb1 >= r_cfg_cols);
                        ch_s1_le4    <= r_use_tail_mask && ch_s1_stream && (({1'b0, neb1} + 17'd4) >= {1'b0, r_cfg_cols});
                        ch_s1_mask   <= calc_rem_mask(neb1, r_cfg_cols, r_use_tail_mask && ch_s1_stream);
                    end

                    if (rd1_fire_s1 && s1_wrap && (ch_s1_ebase[15:3] == row_vec_last)) begin
                        ch_s1_cur   <= ch_s1_outer;
                        ch_s1_colw  <= {ADDR_W{1'b0}};
                        ch_s1_ebase <= 16'd0;
                        ch_s1_half8 <= 1'b0;
                    end

                    // Channel S2 AGU step & credit (Port A OR Port B)
                    cred_s2 <= cred_s2 - ((rd0_fire_s2 || rd1_fire_s2) ? 5'd1 : 5'd0) + ((f_s2_pop && s2_is_vld) ? 5'd1 : 5'd0);
                    if (rd0_fire_s2 || rd1_fire_s2) begin : s2_step_blk
                        reg [15:0] neb2;
                        neb2 = ch_s2_stream ? ebase_add8_sat(ch_s2_ebase) : ch_s2_ebase;
                        ch_s2_cur    <= agu_add_sat(ch_s2_cur, ch_s2_step);
                        ch_s2_colw   <= agu_add_sat(ch_s2_colw, ch_s2_step);
                        ch_s2_ebase  <= neb2;
                        ch_s2_issued <= ch_s2_issued + 16'd1;
                        ch_s2_oob    <= r_use_tail_mask && ch_s2_stream && (neb2 >= r_cfg_cols);
                        ch_s2_le4    <= r_use_tail_mask && ch_s2_stream && (({1'b0, neb2} + 17'd4) >= {1'b0, r_cfg_cols});
                        ch_s2_mask   <= calc_rem_mask(neb2, r_cfg_cols, r_use_tail_mask && ch_s2_stream);
                    end

                    if ((rd0_fire_s2 || rd1_fire_s2) && s2_wrap && (ch_s2_ebase[15:3] == row_vec_last)) begin
                        ch_s2_cur   <= ch_s2_outer;
                        ch_s2_colw  <= {ADDR_W{1'b0}};
                        ch_s2_ebase <= 16'd0;
                    end

                    // RowBuf stream reader
                    rb_rd_q_v <= rb_rd_en;
                    if (rb_rd_en) begin
                        rb_rd_issued <= rb_rd_issued + 16'd1;
                        rb_rd_off    <= (rb_wrap && (rb_rd_off == row_vec_last[8:0])) ? 9'd0 : (rb_rd_off + 9'd1);
                    end
                    rb_rd_credit <= rb_rd_credit - (rb_rd_en ? 5'd1 : 5'd0) +
                                    (((s0_is_rb && f_s0_pop) || (s1_is_rb && f_s1_pop)) ? 5'd1 : 5'd0);

                    // Stage A/B Circular Registered-Ready Skids + Stage C 1-Entry Pipe Reg
                    if (a_fire) a_launched <= a_launched + 16'd1;
                    if (a_sk_push) begin
                        a_sk_d[a_sk_wr] <= a_unit_od;
                        a_sk_wr         <= ~a_sk_wr;
                    end
                    if (a_sk_pop) begin
                        a_sk_rd   <= ~a_sk_rd;
                        a_out_idx <= a_out_idx + 16'd1;
                    end
                    a_sk_cnt <= a_sk_cnt + (a_sk_push ? 2'd1 : 2'd0) - (a_sk_pop ? 2'd1 : 2'd0);

                    if (b_sk_push) begin
                        b_sk_d[b_sk_wr] <= b_unit_od;
                        b_sk_wr         <= ~b_sk_wr;
                    end
                    if (b_sk_pop) b_sk_rd <= ~b_sk_rd;
                    b_sk_cnt <= b_sk_cnt + (b_sk_push ? 2'd1 : 2'd0) - (b_sk_pop ? 2'd1 : 2'd0);

                    if (c_sk_push) c_out_r_d <= c_unit_od;
                    if (c_sk_push || c_sk_pop) c_out_r_v <= c_sk_push;

                    // C-02 Background Port-A Co-Stream retire counter
                    if (bg_pf_rsp) pf_rcvd <= pf_rcvd + 16'd1;

                    // Retirement & DST AGU step
                    if (vec_retire) begin : dst_step_blk
                        reg [ADDR_W-1:0] stpd;
                        reg [15:0]       nebd;
                        retire_cnt <= retire_cnt + 16'd1;
                        if (need_vst) begin
                            stpd = ch_dst_i8 ? (ch_dst_half8 ? 16'd1 : 16'd0) : ch_dst_step;
                            nebd = ebase_add8_sat(ch_dst_ebase);
                            ch_dst_cur   <= agu_add_sat(ch_dst_cur, stpd);
                            ch_dst_colw  <= agu_add_sat(ch_dst_colw, stpd);
                            if (ch_dst_i8) ch_dst_half8 <= ~ch_dst_half8;
                            ch_dst_ebase <= nebd;
                            ch_dst_mask  <= calc_rem_mask(nebd, r_cfg_cols, r_use_tail_mask);
                        end
                        if ((retire_cnt + 16'd1) == r_vec_count) begin
                            fg_done <= 1'b1;
                        end
                    end
                    if (rms_clear && (rms_left > 2)) pf_rcvd <= 0;
                    if (rms_prime) begin
                        // Compact A rows. The streaming pointer already advanced.
                        ch_s0_issued <= 0; ch_s0_ebase <= 0;
                        ch_s0_oob <= 0; ch_s0_le4 <= (r_cfg_cols <= 4);
                        ch_s0_mask <= calc_rem_mask(0,r_cfg_cols,1'b1);
                    end
                    if (rms_next) begin
                        // Old FG fully retired. Reuse the same gamma row, advance
                        // packed output in place and flip to the newly filled RB.
                        r_saux_s32 <= rms_aux;
                        r_rb_base[8] <= !r_rb_base[8];
                        r_bg_pf_en <= (rms_left > 2);
                        fg_done <= 0; retire_cnt <= 0;
                        a_launched <= 0; a_out_idx <= 0; rb_rd_issued <= 0; rb_rd_off <= 9'd0;
                        ch_s1_issued <= 0; ch_s1_cur <= ch_s1_outer; ch_s1_colw <= {ADDR_W{1'b0}};
                        ch_s1_ebase <= 0; ch_s1_oob <= 0; ch_s1_le4 <= (r_cfg_cols <= 4);
                        ch_s1_mask <= calc_rem_mask(0,r_cfg_cols,1'b1);
                        ch_dst_ebase <= 0; ch_dst_mask <= calc_rem_mask(0,r_cfg_cols,1'b1);
                    end
                    if (fg_done_now && bg_done_now && (!rms || (rms_left == 1))) begin
                        vs_state <= VS_DRAIN;
                    end
                end

                VS_DRAIN: begin
                    rb_rd_q_v <= 1'b0;
                    a_sk_cnt  <= 2'd0; a_sk_rd <= 1'b0; a_sk_wr <= 1'b0;
                    b_sk_cnt  <= 2'd0; b_sk_rd <= 1'b0; b_sk_wr <= 1'b0;
                    c_out_r_v <= 1'b0;
                    if (pa_rsp_fire) begin
                        pa_q_head <= pa_q_head + 3'd1;
                        pa_q_cnt  <= pa_q_cnt - 4'd1;
                    end
                    if (pb_rsp_fire) begin
                        pb_q_head <= pb_q_head + 3'd1;
                        pb_q_cnt  <= pb_q_cnt - 4'd1;
                    end
                    if (drain_clear) vs_state <= VS_IDLE;
                end

                default: vs_state <= VS_IDLE;
            endcase
`ifndef SYNTHESIS
            if (rms && is_running) begin
                if (rms_scalar_pop) assert(add_ir) else $fatal(1,"RMS add blocked");
                if (add_ov) assert(sfu_ir && add_orr) else $fatal(1,"RMS SFU blocked");
                if (sfu_ov) assert(sfu_orr && !rms_aux_v) else $fatal(1,"RMS inverse collision");
                if (rms_clear) assert(!rms_mul_wait && !rms_mul_tag && !rms_aux_v && !rms_ahead)
                    else $fatal(1,"RMS pending recurrence");
                if (rms_prime) assert(pa_q_cnt == 0 && !rd0_fire && pf_rcvd == r_vec_count)
                    else $fatal(1,"RMS prime before last prefetch reply");
                if (rms_armed && rd0_fire) assert(rms_clear && (rb_rd_issued != 0))
                    else $fatal(1,"RMS early issue without reader credit");
                if (rms_ahead && bg_pf_rsp) assert(pf_rcvd < rb_rd_issued)
                    else $fatal(1,"RMS old RB clobber");
                if (rms_next) assert(!rb_rd_q_v && (a_sk_cnt == 0) && (pb_q_cnt == 0))
                    else $fatal(1,"RMS transition with reads");
            end
            if (vs_state == VS_DRAIN && drain_clear) begin
                assert (f_s0_cnt == 5'd0 && f_s1_cnt == 5'd0 && f_s2_cnt == 5'd0 && f_s2f_cnt == 5'd0)
                    else $fatal(1, "VSTREAM retired with non-empty FIFOs s0=%0d s1=%0d s2=%0d s2f=%0d!",
                                f_s0_cnt, f_s1_cnt, f_s2_cnt, f_s2f_cnt);
            end
            if (is_running && red_at_a_sq) begin
                assert (red_push == b_fire) else $fatal(1, "r6c LN bug: red_push != b_fire!");
                if (!red_s0_ready)
                    assert (!a_sk_pop) else $fatal(1, "r6c LN bug: a_sk_pop while !red_s0_ready!");
            end
            assert (!(rd0_fire_s2 && rd1_fire_s2)) else $fatal(1, "r6c H1-Lite bug: dual-port S2 fire!");
            if (rb_rd_en && rb_wrap)
                assert (({1'b0, r_rb_base} + {1'b0, rb_rd_off}) < 10'd512) else $fatal(1, "r6c P0-02 bug: rb_wrap addr overflow!");
            assert (cred_s0 <= 5'd16 && cred_s1 <= 5'd16 && cred_s2 <= 5'd16 && rb_rd_credit <= 5'd16)
                else $fatal(1, "R8-P1-01 fail: credit out of [0..16] range (s0=%0d s1=%0d s2=%0d rb=%0d)!",
                            cred_s0, cred_s1, cred_s2, rb_rd_credit);
`endif
        end
    end
`ifndef SYNTHESIS
    reg              dbg_rd0_stall_q, dbg_rd0_pick_s2_q, dbg_rd0_bf16_q, dbg_rd0_single_q;
    reg [ADDR_W-1:0] dbg_rd0_addr_q;
    reg              dbg_rd1_stall_q, dbg_rd1_single_q;
    reg [ADDR_W-1:0] dbg_rd1_addr_q;
    always @(posedge clk) begin
        if (!rst_n) begin
            dbg_rd0_stall_q   <= 1'b0;
            dbg_rd0_pick_s2_q <= 1'b0;
            dbg_rd0_bf16_q    <= 1'b0;
            dbg_rd0_single_q  <= 1'b0;
            dbg_rd0_addr_q    <= {ADDR_W{1'b0}};
            dbg_rd1_stall_q   <= 1'b0;
            dbg_rd1_single_q  <= 1'b0;
            dbg_rd1_addr_q    <= {ADDR_W{1'b0}};
        end else begin
            if (dbg_rd0_stall_q) begin
                assert (rd0_valid && (pa_pick_s2 == dbg_rd0_pick_s2_q) &&
                        (rd0_addr == dbg_rd0_addr_q) && (rd0_bf16 == dbg_rd0_bf16_q) &&
                        (rd0_single_bank == dbg_rd0_single_q))
                    else $fatal(1, "R7-P1-01 fail: Port A rd0 offer changed while stalled (v=%0d pick=%0d->%0d addr=0x%04x->0x%04x bf16=%0d->%0d sb=%0d->%0d)!",
                                rd0_valid, dbg_rd0_pick_s2_q, pa_pick_s2, dbg_rd0_addr_q, rd0_addr,
                                dbg_rd0_bf16_q, rd0_bf16, dbg_rd0_single_q, rd0_single_bank);
            end
            if (dbg_rd1_stall_q) begin
                assert (rd1_valid && (rd1_addr == dbg_rd1_addr_q) && (rd1_single_bank == dbg_rd1_single_q))
                    else $fatal(1, "R7-P1-01 fail: Port B rd1 offer changed while stalled (v=%0d addr=0x%04x->0x%04x sb=%0d->%0d)!",
                                rd1_valid, dbg_rd1_addr_q, rd1_addr, dbg_rd1_single_q, rd1_single_bank);
            end
            dbg_rd0_stall_q   <= rd0_valid && !rd0_ready;
            dbg_rd0_pick_s2_q <= pa_pick_s2;
            dbg_rd0_bf16_q    <= rd0_bf16;
            dbg_rd0_single_q  <= rd0_single_bank;
            dbg_rd0_addr_q    <= rd0_addr;
            dbg_rd1_stall_q   <= rd1_valid && !rd1_ready;
            dbg_rd1_single_q  <= rd1_single_bank;
            dbg_rd1_addr_q    <= rd1_addr;
        end
    end
    reg [ADDR_W-1:0] dbg_s0_cw, dbg_s1_cw, dbg_s2_cw, dbg_dst_cw;
    always @(posedge clk) begin
        if (!rst_n) begin
            dbg_s0_cw <= {ADDR_W{1'b0}}; dbg_s1_cw <= {ADDR_W{1'b0}};
            dbg_s2_cw <= {ADDR_W{1'b0}}; dbg_dst_cw <= {ADDR_W{1'b0}};
        end else begin
            if (vs_state == VS_RUN || vs_state == VS_DRAIN) begin
                assert (ch_s0_colw == dbg_s0_cw && ch_s1_colw == dbg_s1_cw &&
                        ch_s2_colw == dbg_s2_cw && ch_dst_colw == dbg_dst_cw)
                    else $fatal(1, "R9-P2-01 VSTREAM fail: colw mismatch s0=%04x/%04x s1=%04x/%04x s2=%04x/%04x dst=%04x/%04x!",
                                ch_s0_colw, dbg_s0_cw, ch_s1_colw, dbg_s1_cw, ch_s2_colw, dbg_s2_cw, ch_dst_colw, dbg_dst_cw);
            end
            if (vs_state == VS_IDLE && run_start) begin
                dbg_s0_cw  <= start_bg_pf ? {ADDR_W{1'b0}} : init_s0_colw;
                dbg_s1_cw  <= init_s1_colw;
                dbg_s2_cw  <= init_s2_colw;
                dbg_dst_cw <= init_dst_colw;
            end else if (vs_state == VS_RUN) begin
                if (rd0_fire_s0)
                    dbg_s0_cw <= agu_add_sat(dbg_s0_cw, ch_s0_i8 ? (ch_s0_half8 ? 16'd1 : 16'd0) : ch_s0_step);
                if (rd1_fire_s1) begin
                    if (s1_wrap && (ch_s1_ebase[15:3] == row_vec_last))
                        dbg_s1_cw <= {ADDR_W{1'b0}};
                    else
                        dbg_s1_cw <= agu_add_sat(dbg_s1_cw, ch_s1_u8m ? (ch_s1_half8 ? 16'd1 : 16'd0) : ch_s1_step);
                end
                if (rd0_fire_s2 || rd1_fire_s2) begin
                    if (s2_wrap && (ch_s2_ebase[15:3] == row_vec_last))
                        dbg_s2_cw <= {ADDR_W{1'b0}};
                    else
                        dbg_s2_cw <= agu_add_sat(dbg_s2_cw, ch_s2_step);
                end
                if (vec_retire && need_vst)
                    dbg_dst_cw <= agu_add_sat(dbg_dst_cw, ch_dst_i8 ? (ch_dst_half8 ? 16'd1 : 16'd0) : ch_dst_step);
                if (rms_next)
                    dbg_s1_cw <= {ADDR_W{1'b0}};
            end
        end
    end
`endif
endmodule
