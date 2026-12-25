`timescale 1ns/1ps
module opennpu_vpu_cvt8 #(
    parameter integer TAG_W = 4
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire              in_is_f2i,
    input  wire [2:0]        in_subop,
    input  wire [TAG_W-1:0]  in_tag,
    input  wire [255:0]      in_vec,
    output reg               out_valid,
    input  wire              out_ready,
    output reg  [TAG_W-1:0]  out_tag,
    output reg  [255:0]      out_data,
    output wire              busy
);
    function automatic [4:0] clz32(input [31:0] x);
        reg [15:0] v16;
        reg [7:0]  v8;
        reg [3:0]  v4;
        reg [1:0]  v2;
        reg        b4, b3, b2, b1, b0;
        begin
            b4  = (x[31:16] == 16'd0);
            v16 = b4 ? x[15:0] : x[31:16];
            b3  = (v16[15:8] == 8'd0);
            v8  = b3 ? v16[7:0] : v16[15:8];
            b2  = (v8[7:4] == 4'd0);
            v4  = b2 ? v8[3:0] : v8[7:4];
            b1  = (v4[3:2] == 2'd0);
            v2  = b1 ? v4[1:0] : v4[3:2];
            b0  = !v2[1];
            clz32 = {b4, b3, b2, b1, b0};
        end
    endfunction

    // Stage 0 pure-FF input registers (isolates u_cvt8 from u_fifo_s0 fanout & shifter duplication)
    reg              s0_v;
    reg              s0_is_f2i;
    reg  [2:0]       s0_subop;
    reg  [TAG_W-1:0] s0_tag;
    reg  [255:0]     s0_vec;

    // Stage 1 registers
    reg              s1_v;
    reg              s1_is_f2i;
    reg  [2:0]       s1_subop;
    reg  [TAG_W-1:0] s1_tag;
    reg  [7:0]       s1_sign;
    reg  [7:0]       s1_zero;
    reg  [7:0]       s1_nan;
    reg  [7:0]       s1_ovf;
    reg  [7:0]       s1_ge150;
    reg  [7:0]       s1_stk;
    reg  [31:0]      s1_mag [0:7];
    reg  [4:0]       s1_sh  [0:7];

    wire adv2 = !out_valid || out_ready;
    wire adv1 = !s1_v || adv2;
    wire adv0 = !s0_v || adv1;
    assign in_ready = adv0;
    assign busy     = s0_v || s1_v || out_valid;

    // Stage 1 combinational pre-extraction + coarse byte-level shift (0/8/16/24) from pure FF s0_vec
    reg  [7:0]  c1_sign, c1_zero, c1_nan, c1_ovf, c1_ge150, c1_stk;
    reg  [31:0] c1_mag [0:7];
    reg  [4:0]  c1_sh  [0:7];

    always @* begin
        for (integer l = 0; l < 8; l = l + 1) begin : s1_lane
            reg [31:0] v, i2f_raw, i2f_mag;
            reg [7:0]  e, rsh_raw, lsh_raw;
            reg [22:0] f;
            reg [23:0] sig24;
            reg [4:0]  sh5;
            reg        sgn;
            // Local defaults for the conversion direction not taken.
            i2f_raw = '0;
            i2f_mag = '0;
            sh5 = '0;
            sgn = 1'b0;
            e = '0;
            f = '0;
            sig24 = '0;
            rsh_raw = '0;
            lsh_raw = '0;
            v = s0_vec[32*l+:32];
            if (!s0_is_f2i) begin
                i2f_raw = (s0_subop == 3'd2) ? {{24{s0_vec[8*l+7]}}, s0_vec[8*l+:8]} : v;
                sgn     = (s0_subop != 3'd1) && i2f_raw[31];
                i2f_mag = sgn ? (~i2f_raw + 32'd1) : i2f_raw;
                sh5     = clz32(i2f_mag);
                c1_sign[l]  = sgn;
                c1_zero[l]  = (i2f_mag == 32'd0);
                c1_nan[l]   = 1'b0;
                c1_ovf[l]   = 1'b0;
                c1_ge150[l] = 1'b0;
                c1_stk[l]   = 1'b0;
                c1_sh[l]    = sh5;
                case (sh5[4:3])
                    2'd0: c1_mag[l] = i2f_mag;
                    2'd1: c1_mag[l] = {i2f_mag[23:0], 8'd0};
                    2'd2: c1_mag[l] = {i2f_mag[15:0], 16'd0};
                    2'd3: c1_mag[l] = {i2f_mag[7:0],  24'd0};
                endcase
            end else begin
                e       = v[30:23];
                f       = v[22:0];
                sig24   = {1'b1, f};
                rsh_raw = 8'd150 - e;
                lsh_raw = e - 8'd150;
                c1_sign[l]  = v[31];
                c1_zero[l]  = (e < 8'd126);
                c1_nan[l]   = (&e) && (|f);
                c1_ovf[l]   = (e >= 8'd158);
                c1_ge150[l] = (e >= 8'd150);
                c1_sh[l]    = (e >= 8'd150) ? {2'd0, lsh_raw[2:0]} : rsh_raw[4:0];
                if (e >= 8'd150) begin
                    c1_mag[l] = {8'd0, sig24};
                    c1_stk[l] = 1'b0;
                end else begin
                    case (rsh_raw[4:3])
                        2'd0: begin c1_mag[l] = {sig24, 8'd0};            c1_stk[l] = 1'b0; end
                        2'd1: begin c1_mag[l] = {8'd0, sig24};            c1_stk[l] = 1'b0; end
                        2'd2: begin c1_mag[l] = {16'd0, sig24[23:8]};     c1_stk[l] = |sig24[7:0]; end
                        2'd3: begin c1_mag[l] = {24'd0, sig24[23:16]};    c1_stk[l] = |sig24[15:0]; end
                    endcase
                end
            end
        end
    end

    // Stage 2: ONLY 3-bit (0..7) fine shifters (1 shared left + 1 right) + exact IEEE-754 RNE + clamp
    reg [255:0] c2_out;
    always @* begin
        c2_out = 256'd0;
        for (integer l = 0; l < 8; l = l + 1) begin : s2_lane
            reg [31:0] lsh32;
            reg [38:0] rsh39;
            reg [23:0] int_p;
            reg [22:0] mant23;
            reg        g_b, r_b, s_b, rup;
            reg [23:0] mant_inc;
            reg [24:0] rsh_inc;
            reg [7:0]  exp_out, i8_v, u8_v;
            reg [31:0] mag_rsh, mag_rne, i32_v;

            rsh39 = '0;
            int_p = '0;
            mant23 = '0;
            mant_inc = '0;
            exp_out = '0;
            rsh_inc = '0;
            mag_rsh = '0;
            mag_rne = '0;
            i8_v = '0;
            i32_v = '0;
            u8_v = '0;

            // Shared 3-bit (0..7) left shifter for BOTH VI2F and VF2I (ge150)!
            lsh32 = s1_mag[l] << s1_sh[l][2:0];

            if (!s1_is_f2i) begin
                mant23   = lsh32[30:8];
                g_b      = lsh32[7];
                r_b      = lsh32[6];
                s_b      = |lsh32[5:0];
                rup      = g_b && (r_b || s_b || mant23[0]);
                mant_inc = {1'b0, mant23} + {23'd0, rup};
                exp_out  = (8'd158 - {3'd0, s1_sh[l]}) + {7'd0, mant_inc[23]};
                c2_out[32*l+:32] = s1_zero[l] ? 32'd0 : {s1_sign[l], exp_out, mant_inc[22:0]};
            end else begin
                rsh39   = {s1_mag[l], 7'd0} >> s1_sh[l][2:0];
                int_p   = rsh39[38:15];
                g_b     = rsh39[14];
                r_b     = rsh39[13];
                s_b     = (|rsh39[12:0]) || s1_stk[l];
                rup     = g_b && (r_b || s_b || int_p[0]);
                rsh_inc = {1'b0, int_p} + {24'd0, rup};
                mag_rsh = {7'd0, rsh_inc};
                mag_rne = s1_zero[l] ? 32'd0 : (s1_ge150[l] ? lsh32 : mag_rsh);

                // Signed INT8 [-128, +127]
                if (s1_nan[l])
                    i8_v = 8'd0;
                else if (!s1_sign[l])
                    i8_v = (s1_ovf[l] || (mag_rne >= 32'd127)) ? 8'd127 : mag_rne[7:0];
                else
                    i8_v = (s1_ovf[l] || (mag_rne >= 32'd128)) ? 8'h80 : (~mag_rne[7:0] + 8'd1);

                // Signed INT32 [-2^31, +2^31-1]
                if (s1_nan[l])
                    i32_v = 32'd0;
                else if (!s1_sign[l])
                    i32_v = s1_ovf[l] ? 32'h7fff_ffff : mag_rne;
                else
                    i32_v = s1_ovf[l] ? 32'h8000_0000 : (~mag_rne + 32'd1);

                // Unsigned UINT8 [0, 255]
                if (s1_nan[l] || s1_sign[l])
                    u8_v = 8'd0;
                else
                    u8_v = (s1_ovf[l] || (mag_rne >= 32'd255)) ? 8'd255 : mag_rne[7:0];

                case (s1_subop[1:0])
                    2'd0: c2_out[32*l+:32] = {{24{i8_v[7]}}, i8_v};
                    2'd1: c2_out[8*l+:8]   = i8_v;
                    2'd2: c2_out[32*l+:32] = i32_v;
                    2'd3: c2_out[32*l+:32] = {24'd0, u8_v};
                endcase
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            s0_v <= 1'b0; s0_is_f2i <= 1'b0; s0_subop <= 3'd0; s0_tag <= {TAG_W{1'b0}}; s0_vec <= 256'd0;
            s1_v <= 1'b0; s1_is_f2i <= 1'b0; s1_subop <= 3'd0; s1_tag <= {TAG_W{1'b0}};
            s1_sign <= 8'd0; s1_zero <= 8'd0; s1_nan <= 8'd0; s1_ovf <= 8'd0;
            s1_ge150 <= 8'd0; s1_stk <= 8'd0;
            for (integer l = 0; l < 8; l = l + 1) begin
                s1_mag[l] <= 32'd0; s1_sh[l] <= 5'd0;
            end
            out_valid <= 1'b0; out_tag <= {TAG_W{1'b0}}; out_data <= 256'd0;
        end else begin
            if (adv2) begin
                out_valid <= s1_v;
                if (s1_v) begin
                    out_tag  <= s1_tag;
                    out_data <= c2_out;
                end
            end
            if (adv1) begin
                s1_v <= s0_v;
                if (s0_v) begin
                    s1_is_f2i <= s0_is_f2i;
                    s1_subop  <= s0_subop;
                    s1_tag    <= s0_tag;
                    s1_sign   <= c1_sign;
                    s1_zero   <= c1_zero;
                    s1_nan    <= c1_nan;
                    s1_ovf    <= c1_ovf;
                    s1_ge150  <= c1_ge150;
                    s1_stk    <= c1_stk;
                    for (integer l = 0; l < 8; l = l + 1) begin
                        s1_mag[l] <= c1_mag[l];
                        s1_sh[l]  <= c1_sh[l];
                    end
                end
            end
            if (adv0) begin
                s0_v <= in_valid;
                if (in_valid) begin
                    s0_is_f2i <= in_is_f2i;
                    s0_subop  <= in_subop;
                    s0_tag    <= in_tag;
                    s0_vec    <= in_vec;
                end
            end
        end
    end
endmodule
