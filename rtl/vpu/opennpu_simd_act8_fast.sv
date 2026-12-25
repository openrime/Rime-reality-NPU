`timescale 1ns/1ps
module opennpu_simd_act8_fast #(
    parameter integer TAG_W = 16
) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             in_valid,
    output wire             in_ready,
    input  wire [255:0]     in_fp32,     // 8 x FP32 lanes (BF16 zero-extended into [31:16])
    input  wire [2:0]       in_mode,
    input  wire [TAG_W-1:0] in_tag,
    output wire             out_valid,
    input  wire             out_ready,
    output wire [255:0]     out_fp32,    // 8 x FP32 outputs
    output wire [127:0]     out_bf16,    // 8 x RNE BF16 outputs
    output wire [TAG_W-1:0] out_tag,
    output wire             busy,
    // Mode 6 Programmable 64-Entry PWL LUT Write & Metadata Ports (default 0 for legacy callers)
    input  wire             pwl_wr_en     = 1'b0,
    input  wire [5:0]       pwl_wr_addr   = 6'd0,
    input  wire [33:0]      pwl_wr_data   = 34'd0,
    input  wire [7:0]       pwl_dom_exp   = 8'd130, // D = 8.0
    input  wire [3:0]       pwl_out_sh    = 4'd4,   // Q14 (2^-14)
    input  wire [1:0]       pwl_lo_mode   = 2'd0,   // 0=const, 1=x, 2=-x, 3=0
    input  wire [1:0]       pwl_hi_mode   = 2'd1,   // 0=const, 1=x, 2=-x, 3=0
    input  wire [31:0]      pwl_lo_val    = 32'd0,
    input  wire [31:0]      pwl_hi_val    = 32'd0
);
    // 6-stage fully pipelined datapath (global stall on !out_ready when valid[5])
    reg  [5:0]       valid;
    (* max_fanout = 64 *) wire adv = !valid[5] || out_ready;
    reg  [TAG_W-1:0] tag    [0:5];
    reg  [2:0]       mode_p [0:4];

    assign in_ready  = rst_n && adv;
    assign out_valid = rst_n && valid[5];
    assign out_tag   = tag[5];
    assign busy      = |valid;

`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && in_valid && in_ready && pwl_wr_en)
            $fatal(1, "opennpu_simd_act8_fast: simultaneous in_valid and pwl_wr_en violates contract");
    end
`endif

    function automatic [15:0] fp32_to_bf16_rne(input [31:0] v);
        reg [31:0] r;
        begin
            if (v[30:23] == 8'hff && v[22:0] != 23'd0) fp32_to_bf16_rne = 16'h7fc0;
            else begin
                r = v + 32'h00007fff + {31'd0, v[16]};
                fp32_to_bf16_rne = r[31:16];
            end
        end
    endfunction

    // ASIC Standard-Cell Constant ROM Mux (0-ULP identical to opennpu_simd_act8_lut_init.svh, zero TDP BRAM!)
`include "opennpu_simd_act8_rom_fn.svh"

    wire [10:0] lane_addr      [0:7];
    reg  [33:0] lane_fixed_q   [0:7];

    for (genvar p = 0; p < 8; p = p + 1) begin : rom_asic_act
        always @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                lane_fixed_q[p] <= 34'd0;
            end else if (adv) begin
                lane_fixed_q[p] <= opennpu_act8_lut_fn(lane_addr[p]);
            end
        end
    end

    // Mode 6 Programmable 64-Entry Signed PWL LUT: Foundry 64x34 Simple-2P (1R1W) RF Macro Wrapper
    wire [5:0]  lane_pwl_addr  [0:7];
    wire [33:0] lane_pwl_q     [0:7];
    wire [33:0] lane_rom_q     [0:7];

    for (genvar p = 0; p < 8; p = p + 1) begin : pwl_sdp
        wire [39:0] pwl_rd_padded;
        opennpu_sram_2p_wrapper #(.DEPTH(64), .DATA_W(40)) u_pwl_rf_2p (
            .clk     (clk),
            .rst_n   (rst_n),
            .wr_en   (pwl_wr_en),
            .wr_addr (pwl_wr_addr),
            .wr_data ({6'd0, pwl_wr_data}),
            .wr_strb (5'b11111),
            .rd_en   (adv),
            .rd_addr (lane_pwl_addr[p]),
            .rd_data (pwl_rd_padded)
        );
        assign lane_pwl_q[p] = pwl_rd_padded[33:0];
        assign lane_rom_q[p] = (mode_p[1] == 3'd6) ? lane_pwl_q[p] : lane_fixed_q[p];
    end

    for (genvar l = 0; l < 8; l = l + 1) begin : lane
        // Stage 0: Pure FF input capture (zero comb logic before FF -> kills FIFO-to-ACT path!)
        reg [31:0] x_r0;

        // Stage 1 combinational (from pure FF x_r0 & mode_p[0]): barrel shift + BRAM address
        wire [7:0]  e_s0     = x_r0[30:23];
        wire        is_pwl0  = (mode_p[0] == 3'd6);
        wire        wide_dom = (mode_p[0] == 3'd0 || mode_p[0] == 3'd5);
        wire        is_nan0  = (e_s0 == 8'hff) && (x_r0[22:0] != 23'd0);
        wire        is_inf0  = (e_s0 == 8'hff) && (x_r0[22:0] == 23'd0);
        wire [7:0]  dom_exp  = is_pwl0 ? pwl_dom_exp : (wide_dom ? 8'd131 : 8'd130);
        wire [7:0]  min_exp  = (dom_exp >= 8'd19) ? (dom_exp - 8'd19) : 8'd0;
        wire [7:0]  sh_base  = dom_exp + 8'd5;
        // Exact [-D, +D) half-open interval for Mode 6 PWL64: include x == -D at seg=0, frac=0!
        wire        is_neg_d0 = x_r0[31] && (e_s0 == dom_exp) && (x_r0[22:0] == 23'd0);
        wire        in_rng0   = !is_nan0 && !is_inf0 && ((e_s0 < dom_exp) || (is_pwl0 && is_neg_d0));
        wire [23:0] mant0     = {1'b1, x_r0[22:0]};
        wire [4:0]  rsh0      = (e_s0 >= min_exp && e_s0 < dom_exp) ? 5'(sh_base - e_s0) : 5'd0;
        wire [17:0] uscl0     = (!in_rng0 || e_s0 < min_exp || is_neg_d0) ? 18'd0 : 18'(mant0 >> rsh0);
        wire [21:0] uq18_0    = wide_dom ? {uscl0, 4'd0} : {1'b0, uscl0, 3'd0};

        // Mode 6 signed 64-segment index & 10-bit fractional position over [-D, +D)
        wire [15:0] pwl_pos0  = is_neg_d0 ? 16'd0 :
                                x_r0[31]  ? (16'd32768 - {1'b0, uscl0[17:3]})
                                          : (16'd32768 + {1'b0, uscl0[17:3]});
        wire [5:0]  pwl_seg0  = pwl_pos0[15:10];
        wire [9:0]  pwl_frac0 = pwl_pos0[9:0];

        assign lane_addr[l]     = {mode_p[0], uscl0[17:10]};
        assign lane_pwl_addr[l] = pwl_seg0;

        // Stage 1 -> 2 regs (aligned with BRAM output lane_rom_q[l])
        reg [31:0] x1;
        reg [21:0] uq18_s1;
        reg [9:0]  frac1;
        reg        neg1, rng1, nan1, inf1;

        // Stage 2 -> 3 regs (captures BRAM mux output into DSP48E2 AREG/BREG -> breaks BRAM->DSP!)
        reg [18:0]        c0_r2;
        reg signed [14:0] c1_r2;
        reg [9:0]         frac2;
        reg [31:0]        x2;
        reg [21:0]        uq18_s2;
        reg               neg2, rng2, nan2, inf2;

        // Stage 3: Pure DSP48E2 PWL interpolation c0 + ((c1_s * frac2) >>> 10) -> pwl3 (PREG)
        wire               is_pwl2  = (mode_p[2] == 3'd6);
        wire signed [25:0] prod2 = c1_r2 * $signed({1'b0, frac2});
        wire signed [25:0] prod2_sh = prod2 >>> 10;
        wire signed [20:0] c0_ext2  = is_pwl2 ? $signed({{2{c0_r2[18]}}, c0_r2}) : $signed({2'b0, c0_r2});
        wire signed [20:0] t_raw2   = c0_ext2 + prod2_sh[20:0];
        wire signed [20:0] pwl_res2 = is_pwl2 ? t_raw2
                                              : ((!rng2 || t_raw2 <= 21'sd0) ? 21'sd0 : {2'b0, t_raw2[18:0]});

        reg [31:0]        x3;
        reg [21:0]        uq18_s3;
        reg signed [20:0] pwl3;
        reg               neg3, rng3, nan3, inf3;

        // Stage 4: Unified tail/PWL recombination + special-case/asymptote bypass
        reg        bypass4, rsign4;
        reg [31:0] bval4;
        reg [21:0] rmag4;

        wire [2:0]  m3          = mode_p[3];
        wire [18:0] tail3       = pwl3[18:0];
        wire [21:0] pwl3_abs    = pwl3[20] ? (22'd0 - {1'b1, pwl3}) : {1'b0, pwl3};
        wire [21:0] one_m_tail3 = (22'd262144 > {3'd0, tail3}) ? (22'd262144 - {3'd0, tail3}) : 22'd0;
        wire [21:0] u_m_tail3   = (uq18_s3 > {3'd0, tail3}) ? (uq18_s3 - {3'd0, tail3}) : 22'd0;

        reg        c_bypass, c_sign;
        reg [31:0] c_bval;
        reg [21:0] c_mag;
        reg [1:0]  asym_mode;
        reg [31:0] asym_val;
        always @* begin
            c_bypass = 1'b0; c_bval = 32'd0; c_sign = 1'b0; c_mag = 22'd0;
            asym_mode = neg3 ? pwl_lo_mode : pwl_hi_mode;
            asym_val  = neg3 ? pwl_lo_val  : pwl_hi_val;
            if (nan3) begin
                c_bypass = 1'b1; c_bval = 32'h7fc00000;
            end else if (m3 == 3'd6) begin
                if (inf3 || !rng3) begin
                    c_bypass = 1'b1;
                    case (asym_mode)
                        2'd0:    c_bval = asym_val;
                        2'd1:    c_bval = x3;
                        2'd2:    c_bval = {~x3[31], x3[30:0]};
                        default: c_bval = 32'd0;
                    endcase
                end else begin
                    c_sign = pwl3[20];
                    c_mag  = pwl3_abs;
                end
            end else if (inf3) begin
                c_bypass = 1'b1;
                if (m3 == 3'd5)      c_bval = neg3 ? 32'd0 : 32'h3f800000;
                else if (m3 == 3'd3) c_bval = neg3 ? 32'hbf800000 : 32'h3f800000;
                else                 c_bval = neg3 ? 32'd0 : 32'h7f800000;
            end else if (m3 == 3'd5) begin
                // Sigmoid
                c_sign = 1'b0;
                c_mag  = neg3 ? {3'd0, tail3} : one_m_tail3;
            end else if (m3 == 3'd3) begin
                // Tanh
                c_sign = neg3;
                c_mag  = one_m_tail3;
            end else begin
                // SiLU / QuickGELU / GELU-tanh / GELU-erf
                if (!rng3 && !neg3) begin
                    c_bypass = 1'b1; c_bval = x3; // Exact y = x asymptote!
                end else if (neg3) begin
                    c_sign = (tail3 != 19'd0);
                    c_mag  = {3'd0, tail3};
                end else begin
                    c_sign = 1'b0;
                    c_mag  = u_m_tail3;
                end
            end
        end

        // Stage 5: Fast 22-bit CLZ & IEEE-754 FP32 + RNE BF16 pack
        function automatic [31:0] q_to_fp32(input sign_b, input [21:0] mag, input [7:0] exp_base);
            integer k, lead;
            reg [7:0]  exp_o;
            reg [22:0] mant_o;
            reg [23:0] norm_m;
            begin
                if (mag == 22'd0) begin
                    q_to_fp32 = 32'd0;
                end else begin
                    lead = 0;
                    for (k = 0; k < 22; k = k + 1) if (mag[k]) lead = k;
                    exp_o  = exp_base + 8'(lead);
                    norm_m = {2'b0, mag} << (23 - lead);
                    mant_o = norm_m[22:0];
                    q_to_fp32 = {sign_b, exp_o, mant_o};
                end
            end
        endfunction

        wire [7:0]  exp_base4  = (mode_p[4] == 3'd6) ? (8'd109 + {4'd0, pwl_out_sh}) : 8'd109;
        wire [31:0] fp32_pack4 = bypass4 ? bval4 : q_to_fp32(rsign4, rmag4, exp_base4);
        reg  [31:0] fp32_out5;
        reg  [15:0] bf16_out5;

        assign out_fp32[32*l+:32] = fp32_out5;
        assign out_bf16[16*l+:16] = bf16_out5;

        always @(posedge clk) begin
            if (!rst_n) begin
                x_r0 <= 32'd0;
                x1 <= 32'd0; uq18_s1 <= 22'd0; frac1 <= 10'd0; neg1 <= 1'b0; rng1 <= 1'b0; nan1 <= 1'b0; inf1 <= 1'b0;
                c0_r2 <= 19'd0; c1_r2 <= 15'sd0; frac2 <= 10'd0;
                x2 <= 32'd0; uq18_s2 <= 22'd0; neg2 <= 1'b0; rng2 <= 1'b0; nan2 <= 1'b0; inf2 <= 1'b0;
                x3 <= 32'd0; uq18_s3 <= 22'd0; pwl3 <= 21'sd0; neg3 <= 1'b0; rng3 <= 1'b0; nan3 <= 1'b0; inf3 <= 1'b0;
                bypass4 <= 1'b0; bval4 <= 32'd0; rsign4 <= 1'b0; rmag4 <= 22'd0;
                fp32_out5 <= 32'd0; bf16_out5 <= 16'd0;
            end else if (adv) begin
                // Stage 0: Pure FF input capture
                x_r0 <= in_fp32[32*l+:32];
                // Stage 1: Aligned with BRAM read
                x1      <= x_r0;
                uq18_s1 <= uq18_0;
                frac1   <= is_pwl0 ? pwl_frac0 : uscl0[9:0];
                neg1    <= x_r0[31];
                rng1    <= in_rng0;
                nan1    <= is_nan0;
                inf1    <= is_inf0;
                // Stage 2: Register BRAM mux output -> DSP AREG/BREG
                c0_r2   <= lane_rom_q[l][33:15];
                c1_r2   <= $signed(lane_rom_q[l][14:0]);
                frac2   <= frac1;
                x2      <= x1;
                uq18_s2 <= uq18_s1;
                neg2    <= neg1;
                rng2    <= rng1;
                nan2    <= nan1;
                inf2    <= inf1;
                // Stage 3: DSP PWL -> PREG
                x3      <= x2;
                uq18_s3 <= uq18_s2;
                pwl3    <= pwl_res2;
                neg3    <= neg2;
                rng3    <= rng2;
                nan3    <= nan2;
                inf3    <= inf2;
                // Stage 4: Recombine
                bypass4 <= c_bypass;
                bval4   <= c_bval;
                rsign4  <= c_sign;
                rmag4   <= c_mag;
                // Stage 5: Pack FP32 + RNE BF16
                fp32_out5 <= fp32_pack4;
                bf16_out5 <= fp32_to_bf16_rne(fp32_pack4);
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid <= 6'd0;
            for (integer i = 0; i < 6; i = i + 1) tag[i] <= {TAG_W{1'b0}};
            for (integer i = 0; i < 5; i = i + 1) mode_p[i] <= 3'd0;
        end else if (adv) begin
            valid[0]  <= in_valid;
            tag[0]    <= in_tag;
            mode_p[0] <= in_mode;
            for (integer i = 1; i < 6; i = i + 1) begin
                valid[i] <= valid[i-1];
                tag[i]   <= tag[i-1];
            end
            for (integer i = 1; i < 5; i = i + 1) mode_p[i] <= mode_p[i-1];
        end
    end
endmodule
