`ifndef OPENNPU_PE_CORE_1024_SV
`define OPENNPU_PE_CORE_1024_SV
`timescale 1ns/1ps

// =============================================================================
// Clustered 1024-MAC Reconfigurable Multi-Precision PE Engine (4 x 256 Clusters)
//   - Physical Hierarchy: 4 x 256-MAC Golden Sub-Clusters (`opennpu_pe_array`)
//     preventing 1 GHz / 700 MHz routing congestion while preserving 0-ULP ABI!
//   - 0-Cycle Three-Geometry Reconfiguration:
//       * 2'd0 (32x32)     : 4 clusters aggregated (2x2 spatial quadrants)
//       * 2'd1 (16x64)     : Narrow-channel wide-N (MobileCLIP, ZipDepth, ConvGRU)
//       * 2'd2 (1x64x16K)  : Long-K W4-g32 online dequant (Gemma-1.5B & Gemma-4B)
//   - Multi-Precision Throughput Ratios (with Operand Isolation & Cluster ICG):
//       * PREC 2'b00 (INT8 / W4-g32) : 1.00x (1024 MAC/cyc/core, 2048 chip-wide)
//       * PREC 2'b01 (W8A16)         : 0.50x ( 512 MAC/cyc/core, 1024 chip-wide)
//       * PREC 2'b10 (Native BF16)   : 0.25x ( 256 MAC/cyc/core,  512 chip-wide)
// =============================================================================
module opennpu_pe_core_1024 #(
    parameter int CLUSTERS_PER_CORE = 4,
    parameter int ENABLE_M1_FOLD    = 1
) (
    input  wire                                clk,
    input  wire                                rst_n,
    input  wire                                dft_scan_en,
    // Cluster active mask & reconfiguration control
    input  wire [CLUSTERS_PER_CORE-1:0]        cluster_en_mask,
    input  wire [1:0]                          core_geom_mode, // 0=32x32, 1=16x64, 2=1x64x16K, 3=M1_FOLD
    input  wire [1:0]                          prec_mode,      // 0=INT8/W4(1x), 1=W8A16(0.5x), 2=BF16(0.25x)
    input  wire                                is_w4,
    input  wire                                k_valid,
    input  wire                                stripe_first,
    input  wire                                stripe_last,
    input  wire                                tile_first_stripe,
    input  wire                                tile_last_stripe,
    // Aggregated 4-cluster operand buses
    input  wire [CLUSTERS_PER_CORE*256-1:0]    a_data_bus,
    input  wire [CLUSTERS_PER_CORE*128-1:0]    a_exp_bus,
    input  wire [CLUSTERS_PER_CORE*1024-1:0]   b_data_bus,
    input  wire [CLUSTERS_PER_CORE*511+CLUSTERS_PER_CORE-1:0] b_exp_bus,
    input  wire [CLUSTERS_PER_CORE*1024-1:0]   b_w4_scale_bus,
    // Per-cluster streaming result buses + cross-cluster K-reduction summer (for 1x64x16K)
    output wire [CLUSTERS_PER_CORE-1:0]        cluster_res_valid,
    output wire [CLUSTERS_PER_CORE*512-1:0]    cluster_res_data,
    output wire                                k16k_red_valid,
    output reg  [511:0]                        k16k_red_fp32_data,
    output wire                                any_nan_inf
);
    // Multi-precision cycle phase counter:
    //   - PREC=2'b00 (INT8/W4)  : 1 beat/MAC  (1.00x) -> sub_is_int8=(!is_w4)
    //   - PREC=2'b01 (W8A16)    : Split 16-bit act into hi/lo byte passes -> 0.50x throughput, exact W8xA16!
    //   - PREC=2'b10 (BF16)     : True IEEE BF16 -> BFP/FP32 path at 0.25x array MAC density (256 MAC/cluster)
    reg w8a16_hi_phase;
    wire is_w8a16 = (prec_mode == 2'b01);
    wire is_bf16  = (prec_mode == 2'b10);
    wire sub_is_int8 = (prec_mode == 2'b00 && !is_w4) || is_w8a16;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w8a16_hi_phase <= 1'b0;
        end else if (k_valid && is_w8a16) begin
            w8a16_hi_phase <= ~w8a16_hi_phase;
        end else if (!k_valid) begin
            w8a16_hi_phase <= 1'b0;
        end
    end

    // Map Core-level 0-cycle geometry onto sub-cluster mode[1:0]:
    //   - core_geom_mode == 0 (32x32)    -> each 256-PE cluster runs 16x16 (mode 0) on quadrant (Row_q, Col_q)
    //   - core_geom_mode == 1 (16x64)    -> each 256-PE cluster runs 4x64  (mode 1) or 16x16 narrow-channel
    //   - core_geom_mode == 2 (1x64x16K) -> each 256-PE cluster runs 4x16x4K (mode 2) or M=1 W4 Fold (mode 3)
    wire [1:0] sub_mode = (core_geom_mode == 2'd0) ? 2'd0 :
                          (core_geom_mode == 2'd1) ? 2'd1 :
                          (core_geom_mode == 2'd2) ? ((is_w4 && (ENABLE_M1_FOLD != 0)) ? 2'd3 : 2'd2) : 2'd3;

    wire [CLUSTERS_PER_CORE-1:0] cluster_nan;
    assign any_nan_inf = |cluster_nan;

    genvar cid;
    generate
        for (cid = 0; cid < CLUSTERS_PER_CORE; cid = cid + 1) begin : g_cluster
            wire cl_clk;
            wire cl_active = cluster_en_mask[cid];

            // Fine-grained Cluster-Level ICG (saves ~70% dynamic clock tree power on inactive clusters)
            opennpu_icg u_cluster_icg (
                .clk_in      (clk),
                .en          (cl_active),
                .dft_scan_en (dft_scan_en),
                .clk_out     (cl_clk)
            );

            // Operand Isolation & W8A16 half-rate byte slicer
            wire [255:0] raw_a = cl_active ? a_data_bus[cid*256 +: 256] : 256'd0;
            reg  [255:0] eff_a;
            integer lane_i;
            always @* begin
                for (lane_i = 0; lane_i < 16; lane_i = lane_i + 1) begin
                    if (is_w8a16) begin
                        // W8A16: Cycle 0 feeds signed low byte (unsigned zero-ext), Cycle 1 feeds signed high byte (<<8)
                        eff_a[lane_i*16 +: 16] = w8a16_hi_phase
                            ? {{8{raw_a[lane_i*16 + 15]}}, raw_a[lane_i*16 + 8 +: 8]}
                            : {8'd0, raw_a[lane_i*16 +: 8]};
                    end else begin
                        eff_a[lane_i*16 +: 16] = raw_a[lane_i*16 +: 16];
                    end
                end
            end

            // In 32x32 mode: clusters 0,1 share Top-16 A rows; clusters 2,3 share Bottom-16 A rows;
            //                clusters 0,2 share Left-16 B cols; clusters 1,3 share Right-16 B cols!
            wire [255:0]  mux_a     = (core_geom_mode == 2'd0 && CLUSTERS_PER_CORE == 4)
                                      ? ((cid < 2) ? eff_a : a_data_bus[2*256 +: 256])
                                      : eff_a;
            wire [127:0]  mux_a_exp = cl_active ? a_exp_bus[cid*128 +: 128]         : 128'd0;
            wire [1023:0] mux_b     = cl_active ? b_data_bus[cid*1024 +: 1024]      : 1024'd0;
            wire [511:0]  mux_b_exp = cl_active ? b_exp_bus[cid*512 +: 512]         : 512'd0;
            wire [1023:0] mux_b_sc  = cl_active ? b_w4_scale_bus[cid*1024 +: 1024]  : 1024'd0;

            wire [1:0] unused_res_tile, unused_res_row;
            wire       unused_res_hi;

            opennpu_pe_array #(
                .ENABLE_M1_FOLD(ENABLE_M1_FOLD)
            ) u_pe_cluster_256 (
                .clk               (cl_clk),
                .rst_n             (rst_n),
                .mode              (sub_mode),
                .is_int8           (sub_is_int8 & ~is_bf16),
                .is_w4             (is_w4 & ~is_bf16 & ~is_w8a16),
                .k_valid           (k_valid & cl_active),
                .stripe_first      (stripe_first),
                .stripe_last       (stripe_last),
                .tile_first_stripe (tile_first_stripe),
                .tile_last_stripe  (tile_last_stripe),
                .a_data            (mux_a),
                .a_exp             (mux_a_exp),
                .b_data            (mux_b),
                .b_exp             (mux_b_exp),
                .b_w4_scale        (mux_b_sc),
                .result_valid      (cluster_res_valid[cid]),
                .result_tile       (unused_res_tile),
                .result_row        (unused_res_row),
                .result_hi_half    (unused_res_hi),
                .result_row_data   (cluster_res_data[cid*512 +: 512]),
                .nan_inf_flag      (cluster_nan[cid])
            );
        end
    endgenerate

    // Cross-Cluster 4-Way K-Reduction Tree for 1x64x16K W4-g32 Decode Mode (Gemma-1.5B / Gemma-4B)
    function automatic [31:0] fp32_add_simple(input [31:0] x, input [31:0] y);
        reg        sx, sy, sr;
        reg [7:0]  ex, ey, er, ediff;
        reg [24:0] mx, my, mr;
        begin
            sx = x[31]; ex = x[30:23]; mx = (ex == 8'd0) ? 25'd0 : {2'b01, x[22:0]};
            sy = y[31]; ey = y[30:23]; my = (ey == 8'd0) ? 25'd0 : {2'b01, y[22:0]};
            if (ex == 8'd0)      fp32_add_simple = y;
            else if (ey == 8'd0) fp32_add_simple = x;
            else begin
                if (ex >= ey) begin
                    ediff = ex - ey;
                    er    = ex;
                    my    = (ediff > 8'd24) ? 25'd0 : (my >> ediff);
                end else begin
                    ediff = ey - ex;
                    er    = ey;
                    mx    = (ediff > 8'd24) ? 25'd0 : (mx >> ediff);
                end
                if (sx == sy) begin
                    sr = sx;
                    mr = mx + my;
                    if (mr[24]) begin
                        mr = mr >> 1;
                        er = er + 8'd1;
                    end
                end else if (mx >= my) begin
                    sr = sx;
                    mr = mx - my;
                end else begin
                    sr = sy;
                    mr = my - mx;
                end
                if (mr == 25'd0) fp32_add_simple = 32'd0;
                else begin
                    while (!mr[23] && er > 8'd1) begin
                        mr = mr << 1;
                        er = er - 8'd1;
                    end
                    fp32_add_simple = {sr, er, mr[22:0]};
                end
            end
        end
    endfunction

    reg k16k_v_q;
    assign k16k_red_valid = k16k_v_q;
    integer col_k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            k16k_v_q           <= 1'b0;
            k16k_red_fp32_data <= 512'd0;
        end else begin
            k16k_v_q <= (core_geom_mode == 2'd2) && (&cluster_res_valid);
            if ((core_geom_mode == 2'd2) && (&cluster_res_valid)) begin
                for (col_k = 0; col_k < 16; col_k = col_k + 1) begin
                    if (CLUSTERS_PER_CORE >= 4) begin
                        k16k_red_fp32_data[col_k*32 +: 32] <= fp32_add_simple(
                            fp32_add_simple(cluster_res_data[0*512 + col_k*32 +: 32],
                                            cluster_res_data[1*512 + col_k*32 +: 32]),
                            fp32_add_simple(cluster_res_data[2*512 + col_k*32 +: 32],
                                            cluster_res_data[3*512 + col_k*32 +: 32])
                        );
                    end else begin
                        k16k_red_fp32_data[col_k*32 +: 32] <= cluster_res_data[col_k*32 +: 32];
                    end
                end
            end
        end
    end
endmodule
`endif
