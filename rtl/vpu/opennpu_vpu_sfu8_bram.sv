`timescale 1ns/1ps
module opennpu_vpu_sfu8_bram #(
    parameter integer TAG_W = 5
) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             in_valid,
    output wire             in_ready,
    input  wire [2:0]       in_op,
    input  wire [255:0]     in_data,
    input  wire [TAG_W-1:0] in_tag,
    output wire             out_valid,
    input  wire             out_ready,
    output wire [255:0]     out_data,
    output wire [TAG_W-1:0] out_tag,
    output wire             busy
);
    localparam [2:0] OP_EXP     = 3'd0,
                     OP_EXP2    = 3'd1,
                     OP_RECIP   = 3'd2,
                     OP_RSQRT   = 3'd3,
                     OP_LOG2    = 3'd4,
                     OP_SIGMOID = 3'd5, // Zero-area reuse of exp(-x) + rcp PWL for RAFT ConvGRU
                     OP_TANH    = 3'd6; // Zero-area reuse of exp(-2x) + rcp PWL for RAFT ConvGRU
    localparam [1:0] FINITE = 2'd0, ZERO = 2'd1, INF = 2'd2, NAN = 2'd3;

    // Global pipeline advance (7 stages: Stage 0 pure-FF input capture breaks FIFO->SFU path!)
    reg  [6:0]       valid;
    (* max_fanout = 64 *) wire adv = !valid[6] || out_ready;
    reg  [2:0]       op_p  [0:6];
    reg  [TAG_W-1:0] tag_p [0:6];

    assign in_ready  = rst_n && adv;
    assign out_valid = rst_n && valid[6];
    assign out_tag   = tag_p[6];
    assign busy      = |valid;

    function automatic [40:0] exp_lut_fn(input [6:0] index);
        begin
            case (index)
`include "opennpu_fast_exp_lut.svh"
                default: exp_lut_fn = 41'd0;
            endcase
        end
    endfunction

    function automatic [40:0] recip_lut_fn(input [7:0] index);
        begin
            case (index)
`include "opennpu_fast_recip_lut.svh"
                default: recip_lut_fn = 41'd0;
            endcase
        end
    endfunction

    function automatic [40:0] rsqrt_lut_fn(input [7:0] index);
        begin
            case (index)
`include "opennpu_fast_rsqrt_lut.svh"
                default: rsqrt_lut_fn = 41'd0;
            endcase
        end
    endfunction

    function automatic [39:0] log2_lut_fn(input [6:0] index);
        begin
            case (index)
`include "opennpu_fast_log2_lut.svh"
                default: log2_lut_fn = 40'd0;
            endcase
        end
    endfunction

    function automatic [23:0] fp32_to_q17(input [30:0] bits);
        reg [7:0]  e;
        reg [23:0] m;
        begin
            e = bits[30:23];
            m = {1'b1, bits[22:0]};
            if (e < 8'd109)       fp32_to_q17 = 24'd0;
            else if (e <= 8'd133) fp32_to_q17 = m >> (8'd133 - e);
            else                  fp32_to_q17 = 24'hffffff;
        end
    endfunction

    function automatic [32:0] norm_pos_fp32(input [31:0] val);
        integer i, lead;
        reg signed [9:0] p;
        reg [22:0] m;
        begin
            if (val[30:23] != 8'd0) begin
                p = $signed({2'b0, val[30:23]}) - 10'sd127;
                m = val[22:0];
            end else begin
                lead = 0;
                for (i = 0; i < 23; i = i + 1) if (val[i]) lead = i;
                p = 10'(lead) - 10'sd149;
                m = (val[22:0] << (23 - lead));
            end
            norm_pos_fp32 = {p, m};
        end
    endfunction

    function automatic [4:0] clz32(input [31:0] v);
        reg [31:0] s0, s16, s8, s4, s2;
        reg [4:0]  c;
        begin
            s0   = v;
            c[4] = ~(|s0[31:16]);  s16 = c[4] ? {s0[15:0], 16'd0}  : s0;
            c[3] = ~(|s16[31:24]); s8  = c[3] ? {s16[23:0], 8'd0}  : s16;
            c[2] = ~(|s8[31:28]);  s4  = c[2] ? {s8[27:0], 4'd0}   : s8;
            c[1] = ~(|s4[31:30]);  s2  = c[1] ? {s4[29:0], 2'd0}   : s4;
            c[0] = ~s2[31];
            clz32 = c;
        end
    endfunction

    // 4 True-Dual-Port 1024x41b BRAMs (each serving 2 lanes: 2*p and 2*p+1)
    // Address map:
    //   [0..127]   ({3'b000, idx[6:0]}) : EXP/EXP2
    //   [128..255] ({3'b001, idx[6:0]}) : LOG2 (zero-padded MSB)
    //   [256..511] ({2'b01,  idx[7:0]}) : RECIP
    //   [512..767] ({2'b10,  idx[7:0]}) : RSQRT
    // ASIC Standard-Cell Constant ROM Mux (Eliminates FPGA TDP BRAM & `initial` hazard, 0-ULP identical!)
    function automatic [40:0] sfu_lut_mux_fn(input [9:0] addr);
        begin
            casez (addr)
                10'b000_???????: sfu_lut_mux_fn = exp_lut_fn(addr[6:0]);
                10'b001_???????: sfu_lut_mux_fn = {1'b0, log2_lut_fn(addr[6:0])};
                10'b01_????????: sfu_lut_mux_fn = recip_lut_fn(addr[7:0]);
                10'b10_????????: sfu_lut_mux_fn = rsqrt_lut_fn(addr[7:0]);
                default:         sfu_lut_mux_fn = 41'd0;
            endcase
        end
    endfunction

    wire [9:0]  lane_lut_addr [0:7];
    reg  [40:0] lane_rom_q2   [0:7];

    for (genvar p = 0; p < 8; p = p + 1) begin : rom_asic_lane
        always @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                lane_rom_q2[p] <= 41'd0;
            end else if (adv) begin
                lane_rom_q2[p] <= sfu_lut_mux_fn(lane_lut_addr[p]);
            end
        end
    end

    for (genvar l = 0; l < 8; l = l + 1) begin : lane
        // Stage 0: Pure FF input capture (isolates norm_pos_fp32 / fp32_to_q17 from u_fifo_s0!)
        reg [31:0] x_r0;

        // For OP_SIGMOID: compute exp(-|x|) then 1/(1+e^-|x|); for OP_TANH: 2*sigmoid(2x)-1
        wire [2:0]  op_s0           = op_p[0];
        wire [7:0]  raw_exp         = x_r0[30:23];
        wire        is_sig_or_tanh0 = (op_s0 == OP_SIGMOID) || (op_s0 == OP_TANH);
        wire [7:0]  sig_scaled_exp  = (op_s0 == OP_TANH && raw_exp != 8'd0 && raw_exp < 8'd254) ? (raw_exp + 8'd1) : raw_exp;
        wire [31:0] x_in            = is_sig_or_tanh0 ? {1'b1, sig_scaled_exp, x_r0[22:0]} : x_r0;
        wire        orig_sign_s0    = x_r0[31];
        wire        in_sign         = x_in[31];
        wire [30:0] in_mag          = x_in[30:0];
        wire [7:0]  in_exp          = x_in[30:23];
        wire        in_nan  = (in_mag > 31'h7f800000);
        wire        in_inf  = (in_mag == 31'h7f800000);
        wire        in_zero = (in_mag == 31'd0);

        reg [1:0] in_kind;
        always @* begin
            case (op_s0)
                OP_EXP, OP_SIGMOID, OP_TANH: begin
                    if (in_nan)                                    in_kind = NAN;
                    else if (in_inf)                               in_kind = in_sign ? ZERO : INF;
                    else if (in_sign && in_mag >= 31'h42aeac50)    in_kind = ZERO;
                    else if (!in_sign && in_mag >= 31'h42b17218)   in_kind = INF;
                    else                                           in_kind = FINITE;
                end
                OP_EXP2: begin
                    if (in_nan)                                    in_kind = NAN;
                    else if (in_inf)                               in_kind = in_sign ? ZERO : INF;
                    else if (in_sign && in_mag >= 31'h42fc0000)    in_kind = ZERO;
                    else if (!in_sign && in_mag >= 31'h43000000)   in_kind = INF;
                    else                                           in_kind = FINITE;
                end
                OP_RECIP: begin
                    if (in_nan)       in_kind = NAN;
                    else if (in_zero) in_kind = INF;
                    else if (in_inf)  in_kind = ZERO;
                    else if (in_exp == 8'd0 || in_exp >= 8'd253) in_kind = (in_exp == 8'd0) ? INF : ZERO;
                    else              in_kind = FINITE;
                end
                OP_RSQRT: begin
                    if (in_nan || (in_sign && !in_zero)) in_kind = NAN;
                    else if (in_zero)                    in_kind = INF;
                    else if (in_inf)                     in_kind = ZERO;
                    else                                 in_kind = FINITE;
                end
                default: begin // OP_LOG2
                    if (in_nan || (in_sign && !in_zero)) in_kind = NAN;
                    else if (in_zero)                    in_kind = INF;
                    else if (in_inf)                     in_kind = INF;
                    else if (in_exp == 8'd0)             in_kind = INF;
                    else                                 in_kind = FINITE;
                end
            endcase
        end

        wire [32:0]       nrm0      = norm_pos_fp32(x_in);
        wire signed [9:0] p_nrm0    = $signed(nrm0[32:23]);
        wire [22:0]       m_nrm0    = nrm0[22:0];
        wire              par0      = p_nrm0[0];
        wire signed [9:0] half_e_f0 = (p_nrm0 - $signed({9'd0, par0})) >>> 1;

        // Stage 0 -> 1 regs
        reg [1:0]         kind0;
        reg               sign0, in_zero0, par_r0;
        reg [23:0]        mag_q17_0;
        reg [22:0]        mant0;
        reg [7:0]         exp_raw0;
        reg signed [9:0]  exp_aux0;

        // Stage 1: DSP #1 (EXP range reduction -> MREG/PREG)
        wire [41:0] reduce_prod1 = mag_q17_0 * 18'd189097;

        reg [1:0]         kind1;
        reg               sign1, in_zero1, par_r1;
        reg [41:0]        reduce_prod_r1;
        reg [23:0]        mag_q17_1;
        reg [22:0]        mant1;
        reg [7:0]         exp_raw1;
        reg signed [9:0]  exp_aux1;

        // Stage 3: EXP signed rounding + BRAM address formation (aligned with op_p[2])
        wire [24:0]        y_exp_mag2   = reduce_prod_r1[41:17] + {24'd0, reduce_prod_r1[16]};
        wire [24:0]        y_sel_mag2   = (op_p[2] == OP_EXP2) ? {1'b0, mag_q17_1} : y_exp_mag2;
        wire signed [26:0] y_signed_q17 = sign1 ? -$signed({2'b0, y_sel_mag2}) : $signed({2'b0, y_sel_mag2});

        reg [9:0]         addr_c2;
        reg [15:0]        d_c2;
        reg               sub_c2;
        reg signed [9:0]  k_c2;

        always @* begin
            case (op_p[2])
                OP_EXP, OP_EXP2, OP_SIGMOID, OP_TANH: begin
                    addr_c2 = {3'b000, y_signed_q17[16:10]};
                    d_c2    = {6'd0, y_signed_q17[9:0]};
                    sub_c2  = 1'b0;
                    k_c2    = y_signed_q17[26:17];
                end
                OP_RECIP: begin
                    addr_c2 = {2'b01, mant1[22:15]};
                    d_c2    = {4'd0, mant1[14:3]};
                    sub_c2  = 1'b1;
                    k_c2    = {2'b0, exp_raw1};
                end
                OP_RSQRT: begin
                    addr_c2 = {2'b10, par_r1, mant1[22:16]};
                    d_c2    = {4'd0, mant1[15:4]};
                    sub_c2  = 1'b1;
                    k_c2    = exp_aux1;
                end
                default: begin // OP_LOG2
                    addr_c2 = {3'b001, mant1[22:16]};
                    d_c2    = mant1[15:0];
                    sub_c2  = 1'b0;
                    k_c2    = exp_aux1;
                end
            endcase
        end
        assign lane_lut_addr[l] = addr_c2;

        // Stage 2 -> 3 regs (aligned with BRAM output lane_rom_q2[l])
        reg [1:0]         kind2;
        reg               sign2, in_zero2, sub_slope2;
        reg signed [9:0]  k2;
        reg [15:0]        d2;

        // Stage 4: Unpack BRAM output into DSP #2 input regs (aligned with op_p[3])
        reg [24:0]        c0_u3;
        reg [16:0]        c1_u3;
        always @* begin
            case (op_p[3])
                OP_EXP, OP_EXP2, OP_SIGMOID, OP_TANH: begin
                    c0_u3 = {1'b0, lane_rom_q2[l][40:17]};
                    c1_u3 = lane_rom_q2[l][16:0];
                end
                OP_RECIP, OP_RSQRT: begin
                    c0_u3 = lane_rom_q2[l][40:16];
                    c1_u3 = {1'b0, lane_rom_q2[l][15:0]};
                end
                default: begin // OP_LOG2
                    c0_u3 = {2'b0, lane_rom_q2[l][39:17]};
                    c1_u3 = lane_rom_q2[l][16:0];
                end
            endcase
        end

        reg [1:0]         kind3;
        reg               sign3, in_zero3, sub_slope3;
        reg signed [9:0]  k3;
        reg [24:0]        c0_3;
        reg [16:0]        c1_3;
        reg [15:0]        d3;

        // Stage 5: DSP #2 PWL Slope Interpolation (aligned with op_p[4])
        wire [32:0] slope_prod4 = c1_3 * d3;
        reg [24:0] slope_term4;
        always @* begin
            case (op_p[4])
                OP_EXP, OP_EXP2, OP_SIGMOID, OP_TANH: slope_term4 = {2'd0, slope_prod4[32:10]};
                OP_LOG2:         slope_term4 = {8'd0, slope_prod4[32:16]};
                default:         slope_term4 = {4'd0, slope_prod4[32:12]};
            endcase
        end
        wire [24:0]        pwl_val4   = sub_slope3 ? (c0_3 - slope_term4) : (c0_3 + slope_term4);
        wire signed [32:0] log2_q23_4 = $signed({k3, 23'd0}) + $signed({10'd0, pwl_val4[22:0]});

        reg [1:0]         kind4;
        reg               sign4, in_zero4;
        reg signed [9:0]  k4;
        reg [24:0]        m4;
        reg signed [32:0] log2_q23_r4;

        // Stage 5: IEEE-754 FP32 Pack
        wire               log2_neg5 = log2_q23_r4[32];
        wire [31:0]        log2_abs5 = log2_neg5 ? 32'(-log2_q23_r4) : log2_q23_r4[31:0];
        wire [4:0]         log2_lz5  = clz32(log2_abs5);
        wire [31:0]        log2_sh5  = log2_abs5 << log2_lz5;
        wire [7:0]         log2_exp5 = 8'd135 - {3'd0, log2_lz5};
        wire [31:0]        log2_fp32 = (log2_abs5 == 32'd0) ? 32'd0 : {log2_neg5, log2_exp5, log2_sh5[30:8]};

        wire               m_carry5  = m4[24];
        wire signed [10:0] exp_bexp5 = $signed({k4[9], k4}) + 11'sd127 + (m_carry5 ? 11'sd1 : 11'sd0);
        wire [7:0]         rec_bexp5 = (m_carry5 ? 8'd254 : 8'd253) - k4[7:0];
        wire signed [9:0]  rsq_bexp5 = (m_carry5 ? 10'sd127 : 10'sd126) - k4;
        wire [22:0]        mant5     = m_carry5 ? m4[23:1] : m4[22:0];

        reg [5:0] orig_sign_pipe;
        // Fast post-exp rational combiner for Sigmoid/Tanh reusing RECIP lut on (1 + exp(-|z|))
        // Let u = exp(-|z|) in [0, 1]. Write 1 + u = 1.m_u * 2^0 (or 2.0 when u==1):
        function automatic [31:0] post_sig_tanh_from_exp(
            input [31:0] exp_neg_abs,
            input        orig_neg,
            input        is_tanh
        );
            reg [7:0]  eu;
            reg [23:0] u_q23;      // u in Q1.23 ([0 .. 2^23])
            reg [23:0] one_plus_u; // (1 + u) mantissa in Q1.23 ([2^23 .. 2^24])
            reg [40:0] rcp_entry;
            reg [24:0] rcp_c0;
            reg [15:0] rcp_c1;
            reg [31:0] rcp_prod;
            reg [24:0] inv_q23;    // 1/(1+u) in Q1.23 ([0.5 .. 1.0])
            reg [24:0] sig_q23;    // sigmoid(z) in Q1.23
            reg [24:0] tanh_abs_q23;
            reg [4:0]  lz;
            reg [31:0] sh;
            begin
                if (exp_neg_abs[30:23] == 8'hff && exp_neg_abs[22:0] != 23'd0) begin
                    post_sig_tanh_from_exp = 32'h7fc00000;
                end else begin
                    eu = exp_neg_abs[30:23];
                    if (eu == 8'd0 || eu < 8'd103) u_q23 = 24'd0;
                    else if (eu >= 8'd127)         u_q23 = 24'h800000;
                    else                           u_q23 = ({1'b1, exp_neg_abs[22:0]}) >> (8'd127 - eu);

                    if (u_q23 >= 24'h800000) begin
                        inv_q23 = 25'h400000; // 0.5 in Q1.23
                    end else begin
                        one_plus_u = 24'h800000 + u_q23; // 1.xxxxx in Q1.23
                        rcp_entry  = recip_lut_fn(one_plus_u[22:15]);
                        rcp_c0     = rcp_entry[40:16];
                        rcp_c1     = rcp_entry[15:0];
                        rcp_prod   = rcp_c1 * {4'd0, one_plus_u[14:3]};
                        inv_q23    = (rcp_c0 - {4'd0, rcp_prod[31:12]}) >> 1; // [0.5, 1.0) in Q1.23
                    end

                    if (!is_tanh) begin
                        sig_q23 = orig_neg ? (25'h800000 - inv_q23) : inv_q23;
                        if (sig_q23 == 25'd0) post_sig_tanh_from_exp = 32'd0;
                        else if (sig_q23 >= 25'h800000) post_sig_tanh_from_exp = 32'h3f800000;
                        else begin
                            lz = clz32({sig_q23[23:0], 8'd0});
                            sh = ({sig_q23[23:0], 8'd0}) << lz;
                            post_sig_tanh_from_exp = {1'b0, 8'd127 - {3'd0, lz}, sh[30:8]};
                        end
                    end else begin
                        // |tanh(x)| = 2 * inv_q23 - 1
                        tanh_abs_q23 = (inv_q23 << 1) - 25'h800000;
                        if (tanh_abs_q23 == 25'd0) post_sig_tanh_from_exp = {orig_neg, 31'd0};
                        else if (tanh_abs_q23 >= 25'h800000) post_sig_tanh_from_exp = {orig_neg, 31'h3f800000};
                        else begin
                            lz = clz32({tanh_abs_q23[23:0], 8'd0});
                            sh = ({tanh_abs_q23[23:0], 8'd0}) << lz;
                            post_sig_tanh_from_exp = {orig_neg, 8'd127 - {3'd0, lz}, sh[30:8]};
                        end
                    end
                end
            end
        endfunction

        reg [31:0] exp_raw_packed5;
        reg [31:0] packed5;
        always @* begin
            if (kind4 == NAN)               exp_raw_packed5 = 32'h7fc00000;
            else if (kind4 == INF)          exp_raw_packed5 = 32'h7f800000;
            else if (kind4 == ZERO)         exp_raw_packed5 = 32'd0;
            else if (exp_bexp5 >= 11'sd255) exp_raw_packed5 = 32'h7f800000;
            else if (exp_bexp5 <= 11'sd0)   exp_raw_packed5 = 32'd0;
            else                            exp_raw_packed5 = {1'b0, exp_bexp5[7:0], mant5};

            case (op_p[5])
                OP_EXP, OP_EXP2: packed5 = exp_raw_packed5;
                OP_SIGMOID:      packed5 = post_sig_tanh_from_exp(exp_raw_packed5, orig_sign_pipe[4], 1'b0);
                OP_TANH:         packed5 = post_sig_tanh_from_exp(exp_raw_packed5, orig_sign_pipe[4], 1'b1);
                OP_RECIP: begin
                    if (kind4 == NAN)       packed5 = 32'h7fc00000;
                    else if (kind4 == INF)  packed5 = {sign4, 31'h7f800000};
                    else if (kind4 == ZERO) packed5 = {sign4, 31'd0};
                    else                    packed5 = {sign4, rec_bexp5, mant5};
                end
                OP_RSQRT: begin
                    if (kind4 == NAN)       packed5 = 32'h7fc00000;
                    else if (kind4 == INF)  packed5 = {sign4, 31'h7f800000};
                    else if (kind4 == ZERO) packed5 = 32'd0;
                    else                    packed5 = {1'b0, rsq_bexp5[7:0], mant5};
                end
                default: begin // OP_LOG2
                    if (kind4 == NAN)      packed5 = 32'h7fc00000;
                    else if (kind4 == INF) packed5 = in_zero4 ? 32'hff800000 : 32'h7f800000;
                    else                   packed5 = log2_fp32;
                end
            endcase
        end

        reg [31:0] result5;
        assign out_data[32*l+:32] = result5;

        always @(posedge clk) begin
            if (adv) begin
                // Stage 0: Pure FF input capture
                x_r0      <= in_data[32*l+:32];
                orig_sign_pipe <= {orig_sign_pipe[4:0], orig_sign_s0};
                // Stage 1: Decode / norm / q17 from x_r0 & op_p[0]
                kind0     <= in_kind;
                sign0     <= in_sign;
                in_zero0  <= in_zero || (in_exp == 8'd0);
                mag_q17_0 <= (in_kind == FINITE && (op_s0 == OP_EXP || op_s0 == OP_EXP2 || is_sig_or_tanh0)) ? fp32_to_q17(in_mag) : 24'd0;
                mant0     <= (op_s0 == OP_RSQRT) ? m_nrm0 : x_in[22:0];
                exp_raw0  <= in_exp;
                exp_aux0  <= (op_s0 == OP_RSQRT) ? half_e_f0 : ($signed({2'b0, in_exp}) - 10'sd127);
                par_r0    <= par0;
                // Stage 1
                kind1          <= kind0;
                sign1          <= sign0;
                in_zero1       <= in_zero0;
                reduce_prod_r1 <= reduce_prod1;
                mag_q17_1      <= mag_q17_0;
                mant1          <= mant0;
                exp_raw1       <= exp_raw0;
                exp_aux1       <= exp_aux0;
                par_r1         <= par_r0;
                // Stage 2 (aligned with BRAM output lane_rom_q2[l])
                kind2      <= kind1;
                sign2      <= sign1;
                in_zero2   <= in_zero1;
                k2         <= k_c2;
                d2         <= d_c2;
                sub_slope2 <= sub_c2;
                // Stage 3
                kind3      <= kind2;
                sign3      <= sign2;
                in_zero3   <= in_zero2;
                k3         <= k2;
                c0_3       <= c0_u3;
                c1_3       <= c1_u3;
                d3         <= d2;
                sub_slope3 <= sub_slope2;
                // Stage 4
                kind4       <= kind3;
                sign4       <= sign3;
                in_zero4    <= in_zero3;
                k4          <= k3;
                m4          <= pwl_val4;
                log2_q23_r4 <= log2_q23_4;
                // Stage 5
                result5     <= packed5;
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid <= 7'd0;
            for (integer i = 0; i < 7; i = i + 1) begin
                op_p[i]  <= 3'd0;
                tag_p[i] <= {TAG_W{1'b0}};
            end
        end else if (adv) begin
            valid[0] <= in_valid;
            op_p[0]  <= in_op;
            tag_p[0] <= in_tag;
            for (integer i = 1; i < 7; i = i + 1) begin
                valid[i] <= valid[i-1];
                op_p[i]  <= op_p[i-1];
                tag_p[i] <= tag_p[i-1];
            end
        end
    end
endmodule
