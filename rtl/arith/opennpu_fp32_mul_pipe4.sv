`timescale 1ns/1ps
module opennpu_fp32_mul_pipe4 (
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
    localparam [1:0] FINITE = 2'd0, ZERO = 2'd1, INF = 2'd2, NAN = 2'd3;

    // Stage 0 registers (input unpack -> maps into DSP48E2 AREG/BREG)
    reg               v0;
    reg               sign0;
    reg [1:0]         kind0;
    reg [23:0]        ma0, mb0;
    reg signed [9:0]  power0;

    // Stage 1 registers (24x24 multiply -> maps into DSP48E2 PREG)
    reg               v1;
    reg               sign1;
    reg [1:0]         kind1;
    reg [47:0]        product1;
    reg signed [9:0]  power1;

    // Stage 2 registers (LOD + exponent + coarse shift)
    reg               v2;
    reg               sign2;
    reg [1:0]         kind2;
    reg               prod_zero2;
    reg signed [9:0]  exp2;
    reg [4:0]         d_low2;
    reg [56:0]        coarse2;

    // Stage 3 registers (fine shift + RNE round + pack)
    reg               v3;
    reg [31:0]        result3;

    wire ready3 = !v3 || out_ready;
    wire ready2 = !v2 || ready3;
    wire ready1 = !v1 || ready2;
    wire ready0 = !v0 || ready1;

    assign in_ready  = rst_n && ready0;
    assign out_valid = rst_n && v3;
    assign out_data  = result3;

    // Stage 0 combinational: IEEE-754 decode
    wire [7:0]  ea = in_a[30:23], eb = in_b[30:23];
    wire        za = (in_a[30:0] == 31'd0), zb = (in_b[30:0] == 31'd0);
    wire        ia = (ea == 8'd255) && (in_a[22:0] == 23'd0);
    wire        ib = (eb == 8'd255) && (in_b[22:0] == 23'd0);
    wire        na = (ea == 8'd255) && (in_a[22:0] != 23'd0);
    wire        nb = (eb == 8'd255) && (in_b[22:0] != 23'd0);
    wire [23:0] ma = {ea != 8'd0, in_a[22:0]};
    wire [23:0] mb = {eb != 8'd0, in_b[22:0]};
    wire signed [9:0] pa = (ea == 8'd0) ? -10'sd149 : ($signed({2'b0, ea}) - 10'sd150);
    wire signed [9:0] pb = (eb == 8'd0) ? -10'sd149 : ($signed({2'b0, eb}) - 10'sd150);
    wire [1:0]  kind = (na || nb || (ia && zb) || (ib && za)) ? NAN :
                       (ia || ib) ? INF :
                       (za || zb) ? ZERO : FINITE;

    // Stage 1 combinational: DSP48E2 24x24 multiply
    wire [47:0] prod1_w = ma0 * mb0;

    // Stage 2 combinational: Fast binary-tree CLZ48 + decoupled coarse shift (bit-exact, breaks product1->coarse2!)
    // Mathematical identity: s2_d = min(73, max(s2_msb, s2_denorm_pos)), with s2_msb in [0..47].
    //   - s2_d[6] (s2_d >= 64)  <=>  s2_denorm_pos >= 64  (0 dependence on product1!)
    //   - s2_d[5] (32<=d<64)    <=>  !s2_d6 && ((s2_denorm_pos >= 32) || (|product1[47:32]))  (2 LUT levels!)
    function automatic [5:0] clz48(input [47:0] v);
        reg        h32, h16, h8, h4, h2;
        reg [31:0] v32;
        reg [15:0] v16;
        reg [7:0]  v8;
        reg [3:0]  v4;
        reg [1:0]  v2;
        begin
            h32 = |v[47:16];
            v32 = h32 ? v[47:16] : {v[15:0], 16'd0};
            h16 = |v32[31:16];
            v16 = h16 ? v32[31:16] : v32[15:0];
            h8  = |v16[15:8];
            v8  = h8  ? v16[15:8]  : v16[7:0];
            h4  = |v8[7:4];
            v4  = h4  ? v8[7:4]    : v8[3:0];
            h2  = |v4[3:2];
            v2  = h2  ? v4[3:2]    : v4[1:0];
            clz48 = {~h32, ~h16, ~h8, ~h4, ~h2, ~v2[1]};
        end
    endfunction

    wire [5:0]        s2_lz         = clz48(product1);
    wire [5:0]        s2_msb        = 6'd47 - s2_lz;
    wire signed [9:0] s2_exponent   = power1 + $signed({4'b0, s2_msb});
    wire signed [9:0] s2_denorm_pos = -10'sd126 - power1;
    wire [6:0]        s2_d          = (s2_exponent >= -10'sd126) ? {1'b0, s2_msb} :
                                      (s2_denorm_pos >= 10'sd73) ? 7'd73 : s2_denorm_pos[6:0];
    wire              s2_d6         = (s2_denorm_pos >= 10'sd64);
    wire              s2_d5         = !s2_d6 && ((s2_denorm_pos >= 10'sd32) || (|product1[47:32]));
    wire [72:0]       s2_padded     = {product1, 25'b0};
    wire [56:0]       s2_coarse     = s2_d6 ? {48'd0, s2_padded[72:65], |s2_padded[64:0]} :
                                      s2_d5 ? {16'd0, s2_padded[72:33], |s2_padded[32:0]} :
                                              s2_padded[56:0];

    // Stage 3 combinational: middle/fine shift + RNE rounding + pack
    reg [32:0] stage3_middle;
    reg [25:0] stage3_grs;
    reg [24:0] stage3_rounded;
    reg [7:0]  stage3_biased;
    reg [31:0] stage3_pack;

    always @* begin
        case (d_low2[4:3])
            2'd3:    stage3_middle = {coarse2[56:25], |coarse2[24:0]};
            2'd2:    stage3_middle = {coarse2[48:17], |coarse2[16:0]};
            2'd1:    stage3_middle = {coarse2[40:9],  |coarse2[8:0]};
            default: stage3_middle = coarse2[32:0];
        endcase
        if (d_low2[2]) stage3_middle = {4'b0, stage3_middle[32:5], |stage3_middle[4:0]};
        if (d_low2[1]) stage3_middle = {2'b0, stage3_middle[32:3], |stage3_middle[2:0]};
        if (d_low2[0]) stage3_grs    = {stage3_middle[26:2], |stage3_middle[1:0]};
        else           stage3_grs    = stage3_middle[25:0];
        stage3_rounded = {1'b0, stage3_grs[25:2]} + {24'b0, stage3_grs[1] && (stage3_grs[0] || stage3_grs[2])};
        stage3_biased  = 8'(exp2 + 10'sd127) + {7'b0, stage3_rounded[24]};
        if (kind2 == NAN)
            stage3_pack = 32'h7fc00000;
        else if (kind2 == INF)
            stage3_pack = {sign2, 8'hff, 23'd0};
        else if (kind2 == ZERO || prod_zero2)
            stage3_pack = {sign2, 31'b0};
        else if (exp2 < -10'sd126)
            stage3_pack = {sign2, 7'd0, stage3_rounded[23:0]};
        else if (exp2 > 10'sd127 || (exp2 == 10'sd127 && stage3_rounded[24]))
            stage3_pack = {sign2, 8'hff, 23'd0};
        else
            stage3_pack = {sign2, stage3_biased, stage3_rounded[22:0]};
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            v0 <= 1'b0; sign0 <= 1'b0; kind0 <= ZERO; ma0 <= 24'd0; mb0 <= 24'd0; power0 <= 10'sd0;
            v1 <= 1'b0; sign1 <= 1'b0; kind1 <= ZERO; product1 <= 48'd0; power1 <= 10'sd0;
            v2 <= 1'b0; sign2 <= 1'b0; kind2 <= ZERO; prod_zero2 <= 1'b1;
            exp2 <= 10'sd0; d_low2 <= 5'd0; coarse2 <= 57'd0;
            v3 <= 1'b0; result3 <= 32'd0;
        end else begin
            if (ready3) begin
                v3 <= v2;
                if (v2) result3 <= stage3_pack;
            end
            if (ready2) begin
                v2 <= v1;
                if (v1) begin
                    sign2      <= sign1;
                    kind2      <= kind1;
                    prod_zero2 <= (product1 == 48'd0);
                    exp2       <= s2_exponent;
                    d_low2     <= s2_d[4:0];
                    coarse2    <= s2_coarse;
                end
            end
            if (ready1) begin
                v1 <= v0;
                if (v0) begin
                    sign1    <= sign0;
                    kind1    <= kind0;
                    product1 <= prod1_w;
                    power1   <= power0;
                end
            end
            if (ready0) begin
                v0 <= in_valid;
                if (in_valid) begin
                    sign0  <= in_a[31] ^ in_b[31];
                    kind0  <= kind;
                    ma0    <= ma;
                    mb0    <= mb;
                    power0 <= pa + pb;
                end
            end
        end
    end
endmodule
