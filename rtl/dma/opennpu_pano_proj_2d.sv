`ifndef OPENNPU_PANO_PROJ_2D_SV
`define OPENNPU_PANO_PROJ_2D_SV
`timescale 1ns/1ps

// =============================================================================
// Panoramic Projection Transformer (`OP_DMA_PANO_PROJECT = 22`)
//   - Embedded inside the Central Perception DMA Spine (`opennpu_axi4_unified_dma`).
//   - Supports both `AXI_DATA_W = 256` (N12/N6 2x1024) and `AXI_DATA_W = 128` (`asic_1x256`).
//   - Phase-Aligned RGB8 Internal Resampling Microarchitecture:
//       1. Unified External Input (`NV12 / YUV420` Only):
//            * Strictly accepts `NV12` (`BT.601` or `BT.709`) from 40-bit LPDDR into a
//              Zero-TDP 16 KB 2D Tile Cache (`512 x 256b` SP SRAM, 1-cycle registered read
//              tracked via `tc_rd_valid_q`).
//       2. Chroma Phase Compensation + Phase-Aligned `RGB8` 4-Tap Bilinear Resampling:
//            * Reconstructs co-sited `RGB8` at all 4 bilinear corners (compensating
//              MPEG-2/H.264 `NV12` odd-column 0.5-phase chroma offset across cache lines),
//              executes `Q0.16` 4-tap `RGB8` bilinear interpolation, and performs true
//              two-eye (`eye_pass = 0, 1`) equatorial `smoothstep` seam blending.
//       3. Calibrated Parametric Lens Suite + `16x16` Coarse Control-Mesh Extensibility:
//            * 64-bit overflow-free signed coordinate arithmetic up to 16K resolution.
//            * Optional 64B/128B per-eye DDR calibration block (`fx, fy, cx, cy, xi,
//              k1..k4, p1..p2, s1..s2, eye_src_off, tan_half_fov, sphere_dist`).
//            * `PANO_TGT_COARSE_MESH (3)` loads a 2048-byte `16x16` `Q16.8` control mesh
//              into `u_pano_tile_cache_16kb[256..319]` for custom / `DoubleSphere` lenses.
//       4. Raster-Ordered Dual-Branch Output:
//            * Branch 1 (On-Chip L2 / Core L1): Raster-addressed `(view, y, x)` stream in
//              `RGB8` (`4 B/px`), ImageNet `NORM_INT8` (`4 B/px`), or 3-ch `NORM_Q88` (`8 B/px`).
//            * Branch 2 (40-bit LPDDR Writeback): True 4-sample `2x2` box-averaged Dual-Plane
//              `NV12` (`Y` + interleaved `UV`) with full byte-offset barrel shifting/splitting.
// =============================================================================
module opennpu_pano_proj_2d #(
    parameter int PA_W       = 40,
    parameter int AXI_DATA_W = 256,
    parameter int AXI_STRB_W = AXI_DATA_W / 8
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  dft_scan_en,
    // Command Interface (from Unified AXI4 DMA / Command Queue)
    input  wire                  cmd_valid,
    output wire                  cmd_ready,
    input  wire [2:0]            cmd_target_model,
    input  wire [2:0]            cmd_lens_model,
    input  wire [2:0]            cmd_src_fmt,        // 0 = NV12_BT601, 1 = NV12_BT709 (strictly NV12 only)
    input  wire [2:0]            cmd_dst_fmt,        // On-chip NN format: 0 = RGB8(4B), 1 = NORM_INT8(4B), 2 = NORM_Q88(8B)
    input  wire                  cmd_dual_eye,
    input  wire                  cmd_wrap_x,
    input  wire                  cmd_write_onchip,
    input  wire                  cmd_write_ddr,
    input  wire [3:0]            cmd_num_views,
    input  wire [15:0]           cmd_src_h,
    input  wire [15:0]           cmd_src_w,
    input  wire [19:0]           cmd_src_pitch,
    input  wire [15:0]           cmd_dst_h,
    input  wire [15:0]           cmd_dst_w,
    input  wire [19:0]           cmd_dst_pitch,      // 0 = tightly packed `cmd_dst_w`
    input  wire [PA_W-1:0]       cmd_src_base_pa,
    input  wire [PA_W-1:0]       cmd_dst_ddr_pa,
    input  wire [PA_W-1:0]       cmd_calib_pa,       // Optional 64B/128B calib block or 2048B 16x16 Q16.8 mesh PA
    input  wire [PA_W:0]         cmd_addr_limit_pa = {1'b1, {PA_W{1'b0}}},
    input  wire [23:0]           cmd_dst_onchip_addr,
    // Per-Frame IMU Attitude Quaternion in signed Q2.14 (default identity = {16384, 0, 0, 0})
    input  wire signed [15:0]    cmd_imu_qw_q14,
    input  wire signed [15:0]    cmd_imu_qx_q14,
    input  wire signed [15:0]    cmd_imu_qy_q14,
    input  wire signed [15:0]    cmd_imu_qz_q14,
    input  wire signed [15:0]    cmd_sphere_dist_q14,
    // Pluggable External Lens Extension Hook
    input  wire                  ext_lens_en,
    output wire signed [15:0]    ext_ray_x_q14,
    output wire signed [15:0]    ext_ray_y_q14,
    output wire signed [15:0]    ext_ray_z_q14,
    input  wire signed [23:0]    ext_u_q16_8,
    input  wire signed [23:0]    ext_v_q16_8,
    input  wire                  ext_uv_valid,
    // Completion & Post-Silicon Bring-Up Telemetry
    output reg                   done_valid,
    input  wire                  done_ready,
    output reg  [31:0]           out_crc32_sig,
    output reg  [31:0]           tile_cache_hits,
    output reg                   ext_model_fault,
    // External 40-bit LPDDR NV12 Read / NV12 Display Writeback Ports
    output reg                   ddr_rd_req_valid,
    input  wire                  ddr_rd_req_ready,
    output reg  [PA_W-1:0]       ddr_rd_req_addr,
    input  wire                  ddr_rd_rsp_valid,
    input  wire [AXI_DATA_W-1:0] ddr_rd_rsp_data,
    output reg                   ddr_wr_req_valid,
    input  wire                  ddr_wr_req_ready,
    output reg  [PA_W-1:0]       ddr_wr_req_addr,
    output reg  [AXI_DATA_W-1:0] ddr_wr_req_data,
    output reg  [AXI_STRB_W-1:0] ddr_wr_req_strb,
    // On-Chip L1/L2 Phase-Aligned RGB8 / Normalized NN Tensor Output Stream (256-bit beat)
    output reg                   onchip_wr_valid,
    input  wire                  onchip_wr_ready,
    output reg  [23:0]           onchip_wr_addr,
    output reg  [255:0]          onchip_wr_data,
    // MBIST & Repair Hooks for 16 KB Zero-TDP Tile Cache SRAM
    input  wire                  mbist_en,
    input  wire                  mbist_we,
    input  wire [8:0]            mbist_addr,
    input  wire [255:0]          mbist_wdata,
    input  wire [7:0]            repair_fuse_cfg
);
    localparam bit IS_AXI128 = (AXI_DATA_W == 128);
    localparam int BEAT_LSB  = IS_AXI128 ? 4 : 5;

    wire g_clk;
    reg  busy_q;
    opennpu_icg u_pano_icg (
        .clk_in      (clk),
        .en          (cmd_valid | busy_q | done_valid | mbist_en),
        .dft_scan_en (dft_scan_en),
        .clk_out     (g_clk)
    );

    // -------------------------------------------------------------------------
    // 1. 16 KB Zero-TDP Single-Port 2D NV12 Tile Cache + Mesh LUT (`512 x 256b`)
    //    - Lines [0..63]   : 64-line NV12 2D Tile Cache
    //    - Lines [256..319]: 2048-byte `16x16` Q16.8 Coarse Control-Mesh LUT
    // -------------------------------------------------------------------------
    reg          tc_ce, tc_we;
    reg          tc_rd_valid_q;
    reg  [8:0]   tc_idx;
    reg  [255:0] tc_wdata;
    wire [255:0] tc_rdata;

    opennpu_sram_sp_wrapper #(
        .DEPTH  (512),
        .DATA_W (256)
    ) u_pano_tile_cache_16kb (
        .clk             (g_clk),
        .rst_n           (rst_n),
        .ce              (tc_ce),
        .we              (tc_we),
        .addr            (tc_idx),
        .wdata           (tc_wdata),
        .wstrb           (32'hFFFF_FFFF),
        .rdata           (tc_rdata),
        .slp_en          (!busy_q && !cmd_valid),
        .sd_en           (1'b0),
        .dft_scan_en     (dft_scan_en),
        .mbist_en        (mbist_en),
        .mbist_ce        (mbist_en),
        .mbist_we        (mbist_we),
        .mbist_addr      (mbist_addr),
        .mbist_wdata     (mbist_wdata),
        .mbist_wstrb     (32'hFFFF_FFFF),
        .repair_fuse_cfg (repair_fuse_cfg)
    );

    reg [63:0]     tag_valid_bmp;
    reg [PA_W-1:5] cache_tags [0:63];

    // Parameterized 32B line assembler supporting both 256-bit (1 beat) and 128-bit (2 beats) AXI
    reg [127:0]  rd_lo128_q;
    reg          rd_sub_q;
    wire [255:0] assembled_rd_line256;
    generate
        if (AXI_DATA_W >= 256) begin : g_axi256_rd
            assign assembled_rd_line256 = ddr_rd_rsp_data[255:0];
        end else begin : g_axi128_rd
            assign assembled_rd_line256 = {ddr_rd_rsp_data[127:0], rd_lo128_q};
        end
    endgenerate
    wire rd_line256_done = ddr_rd_rsp_valid && (!IS_AXI128 || rd_sub_q);

    // -------------------------------------------------------------------------
    // 2. Multiplier-Free Shift-Add CORDIC, Phase-Aligned YUV2RGB & RGB2YUV
    // -------------------------------------------------------------------------
    function automatic signed [15:0] cordic_atan_lut(input [3:0] stg);
        begin
            case (stg)
                4'd0:  cordic_atan_lut = 16'sd12868;
                4'd1:  cordic_atan_lut = 16'sd7596;
                4'd2:  cordic_atan_lut = 16'sd4014;
                4'd3:  cordic_atan_lut = 16'sd2037;
                4'd4:  cordic_atan_lut = 16'sd1023;
                4'd5:  cordic_atan_lut = 16'sd512;
                4'd6:  cordic_atan_lut = 16'sd256;
                4'd7:  cordic_atan_lut = 16'sd128;
                4'd8:  cordic_atan_lut = 16'sd64;
                4'd9:  cordic_atan_lut = 16'sd32;
                4'd10: cordic_atan_lut = 16'sd16;
                default: cordic_atan_lut = 16'sd8;
            endcase
        end
    endfunction

    function automatic [31:0] cordic_sincos_q14(input signed [17:0] ang_q14);
        reg signed [19:0] x, y, xn, yn;
        reg signed [17:0] z;
        integer k;
        begin
            if (ang_q14 > 18'sd25736) begin
                x = -20'sd9949;
                y = 20'sd0;
                z = ang_q14 - 18'sd51472;
            end else if (ang_q14 < -18'sd25736) begin
                x = -20'sd9949;
                y = 20'sd0;
                z = ang_q14 + 18'sd51472;
            end else begin
                x = 20'sd9949;
                y = 20'sd0;
                z = ang_q14;
            end
            for (k = 0; k < 11; k = k + 1) begin
                if (z >= 18'sd0) begin
                    xn = x - (y >>> k);
                    yn = y + (x >>> k);
                    z  = z - {{2{cordic_atan_lut(4'(k))[15]}}, cordic_atan_lut(4'(k))};
                end else begin
                    xn = x + (y >>> k);
                    yn = y - (x >>> k);
                    z  = z + {{2{cordic_atan_lut(4'(k))[15]}}, cordic_atan_lut(4'(k))};
                end
                x = xn;
                y = yn;
            end
            cordic_sincos_q14 = {16'(x), 16'(y)};
        end
    endfunction

    function automatic [33:0] cordic_atan2_hypot_q14(
        input signed [17:0] yin,
        input signed [17:0] xin
    );
        reg signed [20:0] x, y, xn, yn;
        reg signed [17:0] z;
        reg signed [31:0] hyp_scaled;
        integer k;
        begin
            if (xin == 18'sd0 && yin == 18'sd0) begin
                cordic_atan2_hypot_q14 = 34'd0;
            end else begin
                if (xin < 18'sd0) begin
                    x = -{{3{xin[17]}}, xin};
                    y = -{{3{yin[17]}}, yin};
                    z = (yin >= 18'sd0) ? 18'sd51472 : -18'sd51472;
                end else begin
                    x = {{3{xin[17]}}, xin};
                    y = {{3{yin[17]}}, yin};
                    z = 18'sd0;
                end
                for (k = 0; k < 11; k = k + 1) begin
                    if (y < 21'sd0) begin
                        xn = x - (y >>> k);
                        yn = y + (x >>> k);
                        z  = z - {{2{cordic_atan_lut(4'(k))[15]}}, cordic_atan_lut(4'(k))};
                    end else begin
                        xn = x + (y >>> k);
                        yn = y - (x >>> k);
                        z  = z + {{2{cordic_atan_lut(4'(k))[15]}}, cordic_atan_lut(4'(k))};
                    end
                    x = xn;
                    y = yn;
                end
                hyp_scaled = (32'(x) * 32'sd9949) >>> 14;
                cordic_atan2_hypot_q14 = {16'(hyp_scaled), z};
            end
        end
    endfunction

    function automatic signed [23:0] sat_q16_8(input signed [63:0] val);
        begin
            if (val > 64'sd8388607)       sat_q16_8 = 24'sd8388607;
            else if (val < -64'sd8388608) sat_q16_8 = -24'sd8388608;
            else                          sat_q16_8 = 24'(val);
        end
    endfunction

    function automatic signed [7:0] sat_i8(input signed [31:0] val);
        begin
            if (val > 32'sd127)       sat_i8 = 8'sd127;
            else if (val < -32'sd128) sat_i8 = -8'sd128;
            else                      sat_i8 = 8'(val);
        end
    endfunction

    function automatic [31:0] isqrt_u64(input [63:0] val);
        reg [63:0] rem, res, bit_m;
        integer b;
        begin
            rem   = val;
            res   = 64'd0;
            bit_m = 64'h4000_0000_0000_0000;
            for (b = 0; b < 32; b = b + 1) begin
                if (rem >= (res + bit_m)) begin
                    rem = rem - (res + bit_m);
                    res = (res >> 1) + bit_m;
                end else begin
                    res = res >> 1;
                end
                bit_m = bit_m >> 2;
            end
            isqrt_u64 = res[31:0];
        end
    endfunction

    function automatic [31:0] crc32_step_triple(
        input [31:0] crc_in,
        input [7:0]  b0,
        input [7:0]  b1,
        input [7:0]  b2
    );
        reg [31:0] c;
        reg [23:0] payload;
        integer bi, bit_i;
        begin
            c = crc_in;
            payload = {b2, b1, b0};
            for (bi = 0; bi < 3; bi = bi + 1) begin
                c = c ^ {24'd0, payload[bi*8 +: 8]};
                for (bit_i = 0; bit_i < 8; bit_i = bit_i + 1) begin
                    c = c[0] ? ((c >> 1) ^ 32'hEDB8_8320) : (c >> 1);
                end
            end
            crc32_step_triple = c;
        end
    endfunction

    function automatic [23:0] yuv_to_rgb888(
        input [7:0] y_u8,
        input [7:0] u_u8,
        input [7:0] v_u8,
        input       is_bt709
    );
        reg signed [19:0] c_y, d_u, e_v, r_s, g_s, b_s;
        reg [7:0] r_o, g_o, b_o;
        begin
            c_y = ($signed({12'd0, y_u8}) > 20'sd16) ? (($signed({12'd0, y_u8}) - 20'sd16) * 20'sd298) : 20'sd0;
            d_u = $signed({12'd0, u_u8}) - 20'sd128;
            e_v = $signed({12'd0, v_u8}) - 20'sd128;
            if (is_bt709) begin
                r_s = (c_y + 20'sd459 * e_v + 20'sd128) >>> 8;
                g_s = (c_y - 20'sd55  * d_u - 20'sd136 * e_v + 20'sd128) >>> 8;
                b_s = (c_y + 20'sd541 * d_u + 20'sd128) >>> 8;
            end else begin
                r_s = (c_y + 20'sd409 * e_v + 20'sd128) >>> 8;
                g_s = (c_y - 20'sd100 * d_u - 20'sd208 * e_v + 20'sd128) >>> 8;
                b_s = (c_y + 20'sd516 * d_u + 20'sd128) >>> 8;
            end
            r_o = (r_s < 20'sd0) ? 8'd0 : ((r_s > 20'sd255) ? 8'd255 : 8'(r_s));
            g_o = (g_s < 20'sd0) ? 8'd0 : ((g_s > 20'sd255) ? 8'd255 : 8'(g_s));
            b_o = (b_s < 20'sd0) ? 8'd0 : ((b_s > 20'sd255) ? 8'd255 : 8'(b_s));
            yuv_to_rgb888 = {b_o, g_o, r_o};
        end
    endfunction

    function automatic [23:0] rgb_to_yuv888(
        input [7:0] r_u8,
        input [7:0] g_u8,
        input [7:0] b_u8,
        input       is_bt709
    );
        reg signed [19:0] r_i, g_i, b_i, y_s, u_s, v_s;
        begin
            r_i = $signed({12'd0, r_u8});
            g_i = $signed({12'd0, g_u8});
            b_i = $signed({12'd0, b_u8});
            if (is_bt709) begin
                y_s = ((20'sd47  * r_i + 20'sd157 * g_i + 20'sd16  * b_i + 20'sd128) >>> 8) + 20'sd16;
                u_s = ((-20'sd26 * r_i - 20'sd87  * g_i + 20'sd112 * b_i + 20'sd128) >>> 8) + 20'sd128;
                v_s = ((20'sd112 * r_i - 20'sd102 * g_i - 20'sd10  * b_i + 20'sd128) >>> 8) + 20'sd128;
            end else begin
                y_s = ((20'sd66  * r_i + 20'sd129 * g_i + 20'sd25  * b_i + 20'sd128) >>> 8) + 20'sd16;
                u_s = ((-20'sd38 * r_i - 20'sd74  * g_i + 20'sd112 * b_i + 20'sd128) >>> 8) + 20'sd128;
                v_s = ((20'sd112 * r_i - 20'sd94  * g_i - 20'sd18  * b_i + 20'sd128) >>> 8) + 20'sd128;
            end
            rgb_to_yuv888 = {8'(v_s), 8'(u_s), 8'(y_s)};
        end
    endfunction

    // -------------------------------------------------------------------------
    // 3. FSM & Latched Panoramic / Per-Eye Calibration Registers
    // -------------------------------------------------------------------------
    typedef enum logic [4:0] {
        PP_IDLE              = 5'd0,
        PP_LOAD_CALIB        = 5'd1,
        PP_LOAD_MESH         = 5'd2,
        PP_RAY_SETUP         = 5'd3,
        PP_MESH_REQ          = 5'd4,
        PP_MESH_WAIT         = 5'd5,
        PP_EYE_PROJECT       = 5'd6,
        PP_FETCH_LUMA        = 5'd7,
        PP_WAIT_LUMA         = 5'd8,
        PP_FETCH_CHROMA      = 5'd9,
        PP_WAIT_CHROMA       = 5'd10,
        PP_FETCH_CHROMA_NEXT = 5'd11,
        PP_WAIT_CHROMA_NEXT  = 5'd12,
        PP_CORNER_RGB        = 5'd13,
        PP_EYE_DONE          = 5'd14,
        PP_INTERP_PACK       = 5'd15,
        PP_FLUSH_ONCHIP      = 5'd16,
        PP_FLUSH_DDR_Y       = 5'd17,
        PP_FLUSH_DDR_Y_SPILL = 5'd18,
        PP_FLUSH_DDR_UV      = 5'd19,
        PP_FLUSH_DDR_UV_SPILL= 5'd20,
        PP_NEXT_PIXEL        = 5'd21,
        PP_DONE              = 5'd22
    } pp_state_e;

    pp_state_e state;
    assign cmd_ready = (state == PP_IDLE);

    reg [2:0]      cfg_tgt, cfg_lens, cfg_sfmt, cfg_dfmt;
    reg            cfg_dual_eye, cfg_wrap_x, cfg_wr_onchip, cfg_wr_ddr;
    reg [3:0]      cfg_views, view_idx;
    reg [15:0]     cfg_sh, cfg_sw, cfg_dh, cfg_dw;
    reg [19:0]     cfg_spitch, cfg_dpitch;
    reg [PA_W-1:0] cfg_src_pa, cfg_dst_ddr_pa, cfg_calib_pa;
    reg [PA_W:0]   cfg_addr_limit_pa;
    reg [23:0]     cfg_dst_onchip;
    reg [6:0]      load_line_idx;
    reg            calib_unaligned_primed;
    reg [127:0]    calib_hi128_q;
    wire [255:0]   eff_calib_line256 = cfg_calib_pa[4]
                                     ? {assembled_rd_line256[127:0], calib_hi128_q}
                                     : assembled_rd_line256;

    reg signed [15:0] r00, r01, r02, r10, r11, r12, r20, r21, r22;
    reg signed [15:0] cfg_dist_e_q14;

    // 13-Parameter Per-Eye Calibration Register File (Eye 0 = Front, Eye 1 = Rear)
    reg signed [31:0] cal_fx_q8   [0:1];
    reg signed [31:0] cal_fy_q8   [0:1];
    reg signed [31:0] cal_cx_q8   [0:1];
    reg signed [31:0] cal_cy_q8   [0:1];
    reg signed [31:0] cal_xi_q14  [0:1];
    reg signed [31:0] cal_k1_q14  [0:1];
    reg signed [31:0] cal_k2_q14  [0:1];
    reg signed [31:0] cal_k3_q14  [0:1];
    reg signed [31:0] cal_k4_q14  [0:1];
    reg signed [31:0] cal_p1_q14  [0:1];
    reg signed [31:0] cal_p2_q14  [0:1];
    reg signed [31:0] cal_s1_q14  [0:1];
    reg signed [31:0] cal_s2_q14  [0:1];
    reg        [31:0] cal_src_off [0:1];
    reg signed [31:0] cal_tan_fov_q14;

    // 16x16 Macro-Tile Traversal Counters
    reg [15:0] tile_y0, tile_x0;
    reg [4:0]  loc_y, loc_x;
    wire [15:0] cur_dst_x = tile_x0 + {11'd0, loc_x};
    wire [15:0] cur_dst_y = tile_y0 + {11'd0, loc_y};

    // Per-Pixel Ray, Dual-Eye State & Mesh Interpolation Registers
    reg signed [15:0] ray_wx_q14, ray_wy_q14, ray_wz_q14;
    reg [8:0]         front_alpha_q8; // 0..256: 256 = 100% Eye 0, 0 = 100% Eye 1, 1..255 = overlap blend
    reg               eye_pass;       // 0 = Eye 0 (front), 1 = Eye 1 (rear)
    reg               need_both_eyes;
    reg [23:0]        front_eye_rgb8;
    reg               front_eye_valid;

    // 16x16 Coarse Control-Mesh Bilinear Evaluation Registers
    reg [3:0]         mesh_mx0, mesh_my0;
    reg [11:0]        mesh_fx_q12, mesh_fy_q12;
    reg [1:0]         mesh_c_idx;
    reg signed [31:0] mesh_u_c [0:3];
    reg signed [31:0] mesh_v_c [0:3];

    reg signed [16:0] base_x0, base_y0;
    reg [7:0]         wx_q8, wy_q8;
    reg [1:0]         corner_idx;
    reg [23:0]        corner_rgb8 [0:3];
    reg               sample_valid;
    reg [255:0]       luma_line_buf, chroma_line_buf, chroma_next_line_buf;
    reg               use_next_chroma_buf;
    reg               chroma_vert_pass;
    reg [7:0]         u_h_cur_q, v_h_cur_q;

    assign ext_ray_x_q14 = eye_pass ? -ray_wx_q14 : ray_wx_q14;
    assign ext_ray_y_q14 = ray_wy_q14;
    assign ext_ray_z_q14 = eye_pass ? -ray_wz_q14 : ray_wz_q14;

    // Branch 1 (On-Chip Raster-Addressed RGB8 / NORM_INT8 / NORM_Q88) 256-bit Beat Coalescer
    reg [255:0] onchip_beat_buf;
    reg [2:0]   onchip_px_cnt;
    reg [15:0]  onchip_beat_x0;

    // Branch 2 (True 4-Sample 2x2 Box-Averaged Dual-Plane NV12 DDR Writeback)
    reg [127:0] tile_y_row16;
    reg [15:0]  tile_y_valid16;
    reg [7:0]   even_col_u_q, even_col_v_q;
    reg [17:0]  tile_uv_hsum_row [0:7]; // {hsum_v[8:0], hsum_u[8:0]} from even row
    reg [127:0] tile_uv_avg_row;
    reg [15:0]  tile_uv_valid16;
    reg         pend_ddr_y_row, pend_ddr_uv_row;

    // Unaligned Byte-Offset DDR Barrel Shifter Spill Registers
    reg [PA_W-1:0]       wr_spill_addr_q;
    reg [AXI_DATA_W-1:0] wr_spill_data_q;
    reg [AXI_STRB_W-1:0] wr_spill_strb_q;
    reg                  wr_has_spill_q;

    // Eye-aware source horizontal clamping / wrapping bounds
    wire side_by_side_dual = cfg_dual_eye && (cal_src_off[1] == 32'd0);
    wire [15:0] half_sw    = cfg_sw >> 1;
    wire [15:0] eye_xmin   = (side_by_side_dual && eye_pass) ? half_sw : 16'd0;
    wire [15:0] eye_xmax   = side_by_side_dual
                           ? (eye_pass ? (cfg_sw - 16'd1) : (half_sw - 16'd1))
                           : (cfg_sw - 16'd1);
    wire eff_wrap_x        = cfg_wrap_x && !cfg_dual_eye;

    wire signed [16:0] cur_cx = base_x0 + (corner_idx[0] ? 17'sd1 : 17'sd0);
    wire signed [16:0] cur_cy = base_y0 + (corner_idx[1] ? 17'sd1 : 17'sd0);
    wire signed [16:0] s_xmin = $signed({1'b0, eye_xmin});
    wire signed [16:0] s_xmax = $signed({1'b0, eye_xmax});
    wire signed [16:0] s_sw   = $signed({1'b0, cfg_sw});
    wire sy_lt0 = (cur_cy < 17'sd0);
    wire sy_geH = (cur_cy >= $signed({1'b0, cfg_sh}));
    wire signed [16:0] wrap_sx = (cur_cx < 17'sd0) ? (cur_cx + s_sw)
                               : ((cur_cx >= s_sw) ? (cur_cx - s_sw) : cur_cx);
    wire [15:0] eff_sx = eff_wrap_x
                       ? ((wrap_sx < 17'sd0) ? 16'd0
                          : ((wrap_sx >= s_sw) ? (cfg_sw - 16'd1) : 16'(wrap_sx)))
                       : ((cur_cx < s_xmin) ? eye_xmin : ((cur_cx > s_xmax) ? eye_xmax : 16'(cur_cx)));
    wire [15:0] eff_sy = sy_lt0 ? 16'd0 : (sy_geH ? (cfg_sh - 16'd1) : 16'(cur_cy));

    // Next horizontal chroma sample index `eff_cx1` for MPEG-2/H.264 odd-luma-column phase alignment
    wire [15:0] eff_cx0   = eff_sx >> 1;
    wire [16:0] eff_sx_p1 = {1'b0, eff_sx} + 17'd1;
    wire [15:0] eff_cx1   = (eff_sx_p1 <= {1'b0, eye_xmax})
                          ? eff_sx_p1[16:1]
                          : (eff_wrap_x ? 16'd0 : eff_cx0);

    // Unified NV12 Source Addressing (supports separate per-eye buffer offset `cal_src_off[eye_pass]`
    // and 2D Horizontal + Vertical `[3, 1]/4` MPEG-2/H.264 chroma siting phase compensation)
    wire [15:0]     chroma_h         = cfg_sh >> 1;
    wire [15:0]     cy_cur           = eff_sy >> 1;
    wire [15:0]     cy_adj           = !eff_sy[0]
                                     ? ((cy_cur == 16'd0) ? 16'd0 : (cy_cur - 16'd1))
                                     : ((({1'b0, cy_cur} + 17'd1) < {1'b0, chroma_h}) ? (cy_cur + 16'd1) : cy_cur);
    wire            need_vert_chroma = (cy_adj != cy_cur);
    wire [15:0]     active_cy        = chroma_vert_pass ? cy_adj : cy_cur;

    wire [PA_W-1:0] active_src_pa   = cfg_src_pa + PA_W'(cal_src_off[eye_pass]);
    wire [PA_W-1:0] luma_byte_pa    = active_src_pa + (PA_W'(eff_sy) * PA_W'(cfg_spitch)) + PA_W'(eff_sx);
    wire [PA_W-1:0] uv_plane_base   = active_src_pa + (PA_W'(cfg_sh) * PA_W'(cfg_spitch));
    wire [PA_W-1:0] chroma_byte_pa  = uv_plane_base
                                    + (PA_W'(active_cy) * PA_W'(cfg_spitch))
                                    + PA_W'({eff_cx0[14:0], 1'b0});
    wire [PA_W-1:0] chroma_next_pa  = uv_plane_base
                                    + (PA_W'(active_cy) * PA_W'(cfg_spitch))
                                    + PA_W'({eff_cx1[14:0], 1'b0});
    wire need_cross_line_chroma     = eff_sx[0] && (chroma_next_pa[PA_W-1:5] != chroma_byte_pa[PA_W-1:5]);

    wire [PA_W-1:0] luma_line_pa        = {luma_byte_pa[PA_W-1:5], 5'd0};
    wire [PA_W-1:0] chroma_line_pa      = {chroma_byte_pa[PA_W-1:5], 5'd0};
    wire [PA_W-1:0] chroma_next_line_pa = {chroma_next_pa[PA_W-1:5], 5'd0};
    wire [5:0]      luma_set_idx        = luma_line_pa[10:5];
    wire [5:0]      chroma_set_idx      = chroma_line_pa[10:5];
    wire [5:0]      chroma_next_set_idx = chroma_next_line_pa[10:5];
    wire            luma_tag_hit        = tag_valid_bmp[luma_set_idx] && (cache_tags[luma_set_idx] == luma_line_pa[PA_W-1:5]);
    wire            chroma_tag_hit      = tag_valid_bmp[chroma_set_idx] && (cache_tags[chroma_set_idx] == chroma_line_pa[PA_W-1:5]);
    wire            chroma_next_tag_hit = tag_valid_bmp[chroma_next_set_idx] && (cache_tags[chroma_next_set_idx] == chroma_next_line_pa[PA_W-1:5]);

    // Coarse Mesh vertex SRAM indexing (`256` vertices x `8` bytes = `64` lines at `9'd256..9'd319`)
    wire [3:0] cur_mesh_x   = mesh_mx0 + {3'd0, mesh_c_idx[0]};
    wire [3:0] cur_mesh_y   = mesh_my0 + {3'd0, mesh_c_idx[1]};
    wire [7:0] cur_mesh_vtx = {cur_mesh_y, cur_mesh_x};
    wire [8:0] cur_mesh_idx = 9'd256 + {3'd0, cur_mesh_vtx[7:2]};

    // Raster-Ordered Destination Addressing (On-Chip L1/L2 & External LPDDR NV12)
    wire is_q88_dfmt                = (cfg_dfmt == 3'd2);
    wire [23:0] onchip_raw_row_b    = is_q88_dfmt ? ({5'd0, cfg_dw, 3'd0}) : ({6'd0, cfg_dw, 2'd0});
    wire [23:0] onchip_row_pitch    = (onchip_raw_row_b + 24'd31) & ~24'd31;
    wire [23:0] onchip_view_bytes   = 24'(cfg_dh) * onchip_row_pitch;
    wire [23:0] onchip_px_byte_off  = is_q88_dfmt ? ({5'd0, onchip_beat_x0, 3'd0}) : ({6'd0, onchip_beat_x0, 2'd0});
    wire [23:0] cur_onchip_wr_addr  = cfg_dst_onchip
                                    + (24'(view_idx) * onchip_view_bytes)
                                    + (24'(cur_dst_y) * onchip_row_pitch)
                                    + onchip_px_byte_off;

    wire [39:0] view_luma_bytes        = 40'({24'd0, cfg_dh}) * 40'({20'd0, cfg_dpitch});
    wire [39:0] view_nv12_bytes        = view_luma_bytes + (view_luma_bytes >> 1);
    wire [PA_W-1:0] cur_view_ddr_base  = cfg_dst_ddr_pa + (PA_W'(view_idx) * PA_W'(view_nv12_bytes));
    wire [PA_W-1:0] dst_nv12_y_row_pa  = cur_view_ddr_base
                                       + (PA_W'(cur_dst_y) * PA_W'(cfg_dpitch))
                                       + PA_W'(tile_x0);
    wire [PA_W-1:0] dst_nv12_uv_row_pa = cur_view_ddr_base
                                       + PA_W'(view_luma_bytes)
                                       + (PA_W'(cur_dst_y >> 1) * PA_W'(cfg_dpitch))
                                       + PA_W'(tile_x0);

    // -------------------------------------------------------------------------
    // 4. Pure Combinational 64-Bit Overflow-Free Ray Generator & Calibrated Lens Projector
    // -------------------------------------------------------------------------
    function automatic [56:0] eval_ray_and_seam(
        input [15:0]        dst_x_in,
        input [15:0]        dst_y_in,
        input [15:0]        dw_in,
        input [15:0]        dh_in,
        input [2:0]         tgt_in,
        input [3:0]         views_in,
        input [3:0]         v_idx_in,
        input               dual_eye_in,
        input signed [15:0] dist_e_q14_in,
        input signed [31:0] tan_fov_q14_in,
        input signed [15:0] m_r00,
        input signed [15:0] m_r01,
        input signed [15:0] m_r02,
        input signed [15:0] m_r10,
        input signed [15:0] m_r11,
        input signed [15:0] m_r12,
        input signed [15:0] m_r20,
        input signed [15:0] m_r21,
        input signed [15:0] m_r22
    );
        reg signed [63:0] nx_q14, ny_q14, mx_q14, my_q14, r2_q14, disc_q14, eta_q14;
        reg signed [63:0] p_rx, p_ry, p_rz;
        reg signed [15:0] lx_q14, ly_q14, lz_q14, out_wx, out_wy, out_wz;
        reg signed [17:0] lon_q14, lat_q14, view_yaw_q14;
        reg [31:0]        sc_lon, sc_lat, sc_vyaw, sq_res, p_norm;
        reg signed [15:0] cos_lon, sin_lon, cos_lat, sin_lat, cvy, svy;
        reg signed [31:0] vx_rot, vz_rot;
        reg signed [63:0] rot_x, rot_y, rot_z, t_q8, alpha_tmp;
        reg [8:0]         out_alpha_q8;
        begin
            nx_q14 = 64'sd0; ny_q14 = 64'sd0; mx_q14 = 64'sd0; my_q14 = 64'sd0;
            r2_q14 = 64'sd0; disc_q14 = 64'sd0; eta_q14 = 64'sd0;
            p_rx = 64'sd0; p_ry = 64'sd0; p_rz = 64'sd16384;
            lx_q14 = 16'sd0; ly_q14 = 16'sd0; lz_q14 = 16'sd16384;
            lon_q14 = 18'sd0; lat_q14 = 18'sd0; view_yaw_q14 = 18'sd0;
            sc_lon = 32'd0; sc_lat = 32'd0; sc_vyaw = 32'd0;
            sq_res = 32'd0; p_norm = 32'd16384;
            cos_lon = 16'sd0; sin_lon = 16'sd0; cos_lat = 16'sd0; sin_lat = 16'sd0;
            cvy = 16'sd0; svy = 16'sd0; vx_rot = 32'sd0; vz_rot = 32'sd0;
            rot_x = 64'sd0; rot_y = 64'sd0; rot_z = 64'sd0;
            t_q8 = 64'sd0; alpha_tmp = 64'sd0;
            out_alpha_q8 = 9'd256;

            // Exact pixel-center normalized coordinates in [-16384, +16384] (`y` positive UP)
            nx_q14 = (((64'($signed({1'b0, dst_x_in})) * 64'sd2 + 64'sd1) * 64'sd16384) /
                      64'($signed({1'b0, dw_in}))) - 64'sd16384;
            ny_q14 = 64'sd16384 - (((64'($signed({1'b0, dst_y_in})) * 64'sd2 + 64'sd1) * 64'sd16384) /
                      64'($signed({1'b0, dh_in})));

            mx_q14 = (nx_q14 * 64'(tan_fov_q14_in) * 64'($signed({1'b0, dw_in}))) /
                     (64'sd16384 * 64'($signed({1'b0, dh_in})));
            my_q14 = (ny_q14 * 64'(tan_fov_q14_in)) >>> 14;

            if (tgt_in == 3'd0) begin
                lon_q14 = 18'((nx_q14 * 64'sd51472) >>> 14);
                lat_q14 = 18'((ny_q14 * 64'sd25736) >>> 14);
                sc_lon  = cordic_sincos_q14(lon_q14);
                sc_lat  = cordic_sincos_q14(lat_q14);
                cos_lon = $signed(sc_lon[31:16]);
                sin_lon = $signed(sc_lon[15:0]);
                cos_lat = $signed(sc_lat[31:16]);
                sin_lat = $signed(sc_lat[15:0]);
                lx_q14  = 16'((32'(sin_lon) * 32'(cos_lat)) >>> 14);
                ly_q14  = sin_lat;
                lz_q14  = 16'((32'(cos_lon) * 32'(cos_lat)) >>> 14);
            end else if (tgt_in == 3'd2) begin
                // Exact 64-bit UnifiedSphere inverse camera ray: eta = (xi + sqrt(1 + (1 - xi^2)*r^2)) / (1 + r^2)
                r2_q14   = (mx_q14 * mx_q14 + my_q14 * my_q14) >>> 14;
                disc_q14 = 64'sd16384 + (((64'sd16384 - ((64'(dist_e_q14_in) * 64'(dist_e_q14_in)) >>> 14)) * r2_q14) >>> 14);
                sq_res   = (disc_q14 <= 64'sd0) ? 32'd0 : isqrt_u64($unsigned(disc_q14) << 14);
                eta_q14  = ((64'(dist_e_q14_in) + $signed({32'd0, sq_res})) <<< 14) / (64'sd16384 + r2_q14);
                p_rx     = (eta_q14 * mx_q14) >>> 14;
                p_ry     = (eta_q14 * my_q14) >>> 14;
                p_rz     = eta_q14 - 64'(dist_e_q14_in);
                p_norm   = isqrt_u64($unsigned(p_rx * p_rx + p_ry * p_ry + p_rz * p_rz));
                if (p_norm > 32'd0) begin
                    lx_q14 = 16'((p_rx <<< 14) / $signed({32'd0, p_norm}));
                    ly_q14 = 16'((p_ry <<< 14) / $signed({32'd0, p_norm}));
                    lz_q14 = 16'((p_rz <<< 14) / $signed({32'd0, p_norm}));
                end
            end else begin
                // Unit-normalize 64-bit perspective vector `(mx_q14, my_q14, 16384)` before narrowing to Q2.14!
                // Supports arbitrary non-square aspect ratios (e.g. 384x128) and wide FOVs (e.g. 150+ deg).
                p_norm = isqrt_u64(64'd268435456 + $unsigned(mx_q14 * mx_q14) + $unsigned(my_q14 * my_q14));
                lx_q14 = 16'((mx_q14 <<< 14) / $signed({32'd0, p_norm}));
                ly_q14 = 16'((my_q14 <<< 14) / $signed({32'd0, p_norm}));
                lz_q14 = 16'(64'sd268435456 / $signed({32'd0, p_norm}));
            end

            if (views_in > 4'd1) begin
                view_yaw_q14 = 18'((64'({60'd0, v_idx_in}) * 64'sd102944) / 64'({60'd0, views_in}));
                if (view_yaw_q14 > 18'sd51472) view_yaw_q14 = view_yaw_q14 - 18'sd102944;
                sc_vyaw = cordic_sincos_q14(view_yaw_q14);
                cvy     = $signed(sc_vyaw[31:16]);
                svy     = $signed(sc_vyaw[15:0]);
                vx_rot  = (32'(lx_q14) * 32'(cvy) + 32'(lz_q14) * 32'(svy)) >>> 14;
                vz_rot  = (-32'(lx_q14) * 32'(svy) + 32'(lz_q14) * 32'(cvy)) >>> 14;
                lx_q14  = 16'(vx_rot);
                lz_q14  = 16'(vz_rot);
            end

            rot_x  = (64'(m_r00) * 64'(lx_q14) + 64'(m_r01) * 64'(ly_q14) + 64'(m_r02) * 64'(lz_q14)) >>> 14;
            rot_y  = (64'(m_r10) * 64'(lx_q14) + 64'(m_r11) * 64'(ly_q14) + 64'(m_r12) * 64'(lz_q14)) >>> 14;
            rot_z  = (64'(m_r20) * 64'(lx_q14) + 64'(m_r21) * 64'(ly_q14) + 64'(m_r22) * 64'(lz_q14)) >>> 14;
            out_wx = 16'(rot_x);
            out_wy = 16'(rot_y);
            out_wz = 16'(rot_z);

            // Smoothstep equatorial dual-eye weight in [0..256] across |z| <= 0.12 (1966 in Q2.14)
            if (!dual_eye_in) begin
                out_alpha_q8 = 9'd256;
            end else if (out_wz >= 16'sd1966) begin
                out_alpha_q8 = 9'd256;
            end else if (out_wz <= -16'sd1966) begin
                out_alpha_q8 = 9'd0;
            end else begin
                t_q8         = ((64'(out_wz) + 64'sd1966) * 64'sd256) / 64'sd3932;
                alpha_tmp    = (t_q8 * t_q8 * (64'sd768 - 64'sd2 * t_q8) + 64'sd32768) >>> 16;
                out_alpha_q8 = 9'(alpha_tmp);
            end
            eval_ray_and_seam = {out_alpha_q8, out_wz, out_wy, out_wx};
        end
    endfunction

    wire [56:0] ray_and_seam_pack = eval_ray_and_seam(
        cur_dst_x, cur_dst_y, cfg_dw, cfg_dh, cfg_tgt, cfg_views, view_idx,
        cfg_dual_eye, cfg_dist_e_q14, cal_tan_fov_q14,
        r00, r01, r02, r10, r11, r12, r20, r21, r22
    );
    wire signed [15:0] comb_wx_q14         = $signed(ray_and_seam_pack[15:0]);
    wire signed [15:0] comb_wy_q14         = $signed(ray_and_seam_pack[31:16]);
    wire signed [15:0] comb_wz_q14         = $signed(ray_and_seam_pack[47:32]);
    wire [8:0]         comb_front_alpha_q8 = ray_and_seam_pack[56:48];

    // Active eye (`eye_pass`) 64-bit calibrated lens projection
    function automatic [48:0] eval_calibrated_eye_lens(
        input [2:0]         lens_in,
        input               eye_sel,
        input [15:0]        sw_in,
        input [15:0]        sh_in,
        input signed [15:0] r_wx_in,
        input signed [15:0] r_wy_in,
        input signed [15:0] r_wz_in,
        input               ext_en_in,
        input signed [23:0] ext_u_in,
        input signed [23:0] ext_v_in,
        input               ext_val_in,
        input signed [31:0] fx_q8_in,
        input signed [31:0] fy_q8_in,
        input signed [31:0] cx_q8_in,
        input signed [31:0] cy_q8_in,
        input signed [31:0] xi_q14_in,
        input signed [31:0] k1_q14_in,
        input signed [31:0] k2_q14_in,
        input signed [31:0] k3_q14_in,
        input signed [31:0] k4_q14_in,
        input signed [31:0] p1_q14_in,
        input signed [31:0] p2_q14_in,
        input signed [31:0] s1_q14_in,
        input signed [31:0] s2_q14_in
    );
        reg signed [15:0] ex_q14, ey_q14, ez_q14;
        reg [33:0]        vec_a, vec_b;
        reg [15:0]        rho_xz_q14, rho_xy_q14, ray_norm_q14;
        reg signed [17:0] az_q14, el_q14, theta_q14;
        reg signed [63:0] t2_q14, t4_q14, t6_q14, t8_q14, theta_poly_q14, theta_d_q14;
        reg signed [63:0] xn_q14, yn_q14, denom_q14;
        reg signed [63:0] r2_q14, r4_q14, r6_q14, r8_q14, rad_q14;
        reg signed [63:0] xd_q14, yd_q14, u_num, v_num;
        reg signed [23:0] out_u_q16_8, out_v_q16_8;
        reg               out_valid, unused_lens_bits;
        begin
            vec_a = 34'd0; vec_b = 34'd0;
            rho_xz_q14 = 16'd0; rho_xy_q14 = 16'd0; ray_norm_q14 = 16'd0;
            az_q14 = 18'sd0; el_q14 = 18'sd0; theta_q14 = 18'sd0;
            t2_q14 = 64'sd0; t4_q14 = 64'sd0; t6_q14 = 64'sd0; t8_q14 = 64'sd0;
            theta_poly_q14 = 64'sd0; theta_d_q14 = 64'sd0;
            xn_q14 = 64'sd0; yn_q14 = 64'sd0; denom_q14 = 64'sd0;
            r2_q14 = 64'sd0; r4_q14 = 64'sd0; r6_q14 = 64'sd0; r8_q14 = 64'sd0; rad_q14 = 64'sd0;
            xd_q14 = 64'sd0; yd_q14 = 64'sd0; u_num = 64'sd0; v_num = 64'sd0;
            unused_lens_bits = 1'b0;

            // Eye 0 looks forward (+Z); Eye 1 looks backward (-X, +Y, -Z)
            ex_q14 = eye_sel ? -r_wx_in : r_wx_in;
            ey_q14 = r_wy_in;
            ez_q14 = eye_sel ? -r_wz_in : r_wz_in;

            out_valid   = 1'b1;
            out_u_q16_8 = 24'sd0;
            out_v_q16_8 = 24'sd0;

            if (lens_in == 3'd2) begin
                if (ext_en_in) begin
                    out_u_q16_8 = ext_u_in;
                    out_v_q16_8 = ext_v_in;
                    out_valid   = ext_val_in;
                end else begin
                    out_valid = 1'b0;
                end
            end else if (lens_in == 3'd0) begin
                // ERP source lens (`64-bit` overflow-free up to 16K source width!)
                vec_a            = cordic_atan2_hypot_q14({{2{ex_q14[15]}}, ex_q14}, {{2{ez_q14[15]}}, ez_q14});
                az_q14           = $signed(vec_a[17:0]);
                rho_xz_q14       = vec_a[33:18];
                vec_b            = cordic_atan2_hypot_q14({{2{ey_q14[15]}}, ey_q14}, $signed({2'b00, rho_xz_q14}));
                unused_lens_bits = ^vec_b[33:18];
                el_q14           = $signed(vec_b[17:0]);
                u_num            = (((64'(az_q14) + 64'sd51472) * 64'($signed({1'b0, sw_in}))) <<< 8) / 64'sd102944 - 64'sd128;
                v_num            = (((64'sd25736 - 64'(el_q14)) * 64'($signed({1'b0, sh_in}))) <<< 8) / 64'sd51472 - 64'sd128;
                out_u_q16_8      = sat_q16_8(u_num);
                out_v_q16_8      = sat_q16_8(v_num);
            end else if (lens_in == 3'd1) begin
                // Kannala-Brandt 4-term Equidistant Fisheye: theta_d = theta*(1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8)
                vec_a            = cordic_atan2_hypot_q14({{2{ey_q14[15]}}, ey_q14}, {{2{ex_q14[15]}}, ex_q14});
                rho_xy_q14       = vec_a[33:18];
                vec_b            = cordic_atan2_hypot_q14($signed({2'b00, rho_xy_q14}), {{2{ez_q14[15]}}, ez_q14});
                unused_lens_bits = (^vec_a[17:0]) ^ (^vec_b[33:18]);
                theta_q14        = $signed(vec_b[17:0]);
                t2_q14           = (64'(theta_q14) * 64'(theta_q14)) >>> 14;
                t4_q14           = (t2_q14 * t2_q14) >>> 14;
                t6_q14           = (t4_q14 * t2_q14) >>> 14;
                t8_q14           = (t4_q14 * t4_q14) >>> 14;
                theta_poly_q14   = 64'sd16384
                                 + ((64'(k1_q14_in) * t2_q14) >>> 14)
                                 + ((64'(k2_q14_in) * t4_q14) >>> 14)
                                 + ((64'(k3_q14_in) * t6_q14) >>> 14)
                                 + ((64'(k4_q14_in) * t8_q14) >>> 14);
                theta_d_q14      = (64'(theta_q14) * theta_poly_q14) >>> 14;
                if (rho_xy_q14 > 16'd2) begin
                    xd_q14 = (64'(ex_q14) * theta_d_q14) / 64'($signed({1'b0, rho_xy_q14}));
                    yd_q14 = (-64'(ey_q14) * theta_d_q14) / 64'($signed({1'b0, rho_xy_q14}));
                end else begin
                    xd_q14 = 64'sd0;
                    yd_q14 = 64'sd0;
                end
                u_num       = ((64'(fx_q8_in) * xd_q14) >>> 14) + 64'(cx_q8_in);
                v_num       = ((64'(fy_q8_in) * yd_q14) >>> 14) + 64'(cy_q8_in);
                out_u_q16_8 = sat_q16_8(u_num);
                out_v_q16_8 = sat_q16_8(v_num);
            end else begin
                // Calibrated Pinhole+RadTan (4), Mei (3), and 13-Param OmniRadtanPro (6)
                vec_a            = cordic_atan2_hypot_q14({{2{ey_q14[15]}}, ey_q14}, {{2{ex_q14[15]}}, ex_q14});
                rho_xy_q14       = vec_a[33:18];
                vec_b            = cordic_atan2_hypot_q14($signed({2'b00, rho_xy_q14}), {{2{ez_q14[15]}}, ez_q14});
                unused_lens_bits = (^vec_a[17:0]) ^ (^vec_b[17:0]);
                ray_norm_q14     = vec_b[33:18];
                denom_q14        = (lens_in == 3'd4)
                                 ? 64'(ez_q14)
                                 : (64'(ez_q14) + ((64'(xi_q14_in) * 64'($signed({1'b0, ray_norm_q14}))) >>> 14));
                if (denom_q14 <= 64'sd64) begin
                    out_valid = 1'b0;
                end else begin
                    xn_q14  = (64'(ex_q14) <<< 14) / denom_q14;
                    yn_q14  = (-64'(ey_q14) <<< 14) / denom_q14;
                    r2_q14  = (xn_q14 * xn_q14 + yn_q14 * yn_q14) >>> 14;
                    r4_q14  = (r2_q14 * r2_q14) >>> 14;
                    r6_q14  = (r4_q14 * r2_q14) >>> 14;
                    r8_q14  = (r4_q14 * r4_q14) >>> 14;
                    rad_q14 = 64'sd16384
                            + ((64'(k1_q14_in) * r2_q14) >>> 14)
                            + ((64'(k2_q14_in) * r4_q14) >>> 14)
                            + (((lens_in == 3'd3) ? 64'sd0 : (64'(k3_q14_in) * r6_q14)) >>> 14)
                            + (((lens_in == 3'd6) ? (64'(k4_q14_in) * r8_q14) : 64'sd0) >>> 14);
                    xd_q14  = ((xn_q14 * rad_q14) >>> 14)
                            + ((64'sd2 * 64'(p1_q14_in) * ((xn_q14 * yn_q14) >>> 14)) >>> 14)
                            + ((64'(p2_q14_in) * (r2_q14 + 64'sd2 * ((xn_q14 * xn_q14) >>> 14))) >>> 14)
                            + (((lens_in == 3'd6) ? (64'(s1_q14_in) * r2_q14) : 64'sd0) >>> 14);
                    yd_q14  = ((yn_q14 * rad_q14) >>> 14)
                            + ((64'(p1_q14_in) * (r2_q14 + 64'sd2 * ((yn_q14 * yn_q14) >>> 14))) >>> 14)
                            + ((64'sd2 * 64'(p2_q14_in) * ((xn_q14 * yn_q14) >>> 14)) >>> 14)
                            + (((lens_in == 3'd6) ? (64'(s2_q14_in) * r2_q14) : 64'sd0) >>> 14);
                    u_num       = ((64'(fx_q8_in) * xd_q14) >>> 14) + 64'(cx_q8_in);
                    v_num       = ((64'(fy_q8_in) * yd_q14) >>> 14) + 64'(cy_q8_in);
                    out_u_q16_8 = sat_q16_8(u_num);
                    out_v_q16_8 = sat_q16_8(v_num);
                end
            end
            if (unused_lens_bits) begin end
            eval_calibrated_eye_lens = {out_valid, out_v_q16_8, out_u_q16_8};
        end
    endfunction

    wire [48:0] eye_lens_pack = eval_calibrated_eye_lens(
        cfg_lens, eye_pass, cfg_sw, cfg_sh,
        ray_wx_q14, ray_wy_q14, ray_wz_q14,
        ext_lens_en, ext_u_q16_8, ext_v_q16_8, ext_uv_valid,
        cal_fx_q8[eye_pass], cal_fy_q8[eye_pass], cal_cx_q8[eye_pass], cal_cy_q8[eye_pass],
        cal_xi_q14[eye_pass], cal_k1_q14[eye_pass], cal_k2_q14[eye_pass],
        cal_k3_q14[eye_pass], cal_k4_q14[eye_pass], cal_p1_q14[eye_pass],
        cal_p2_q14[eye_pass], cal_s1_q14[eye_pass], cal_s2_q14[eye_pass]
    );
    wire signed [23:0] comb_eye_u_q16_8 = $signed(eye_lens_pack[23:0]);
    wire signed [23:0] comb_eye_v_q16_8 = $signed(eye_lens_pack[47:24]);
    wire               comb_eye_valid   = eye_lens_pack[48];

    // -------------------------------------------------------------------------
    // 5. NV12 Chroma Phase Alignment -> Corner RGB8 -> 4-Tap RGB8 Bilinear + Seam Blend
    // -------------------------------------------------------------------------
    wire [4:0] luma_off        = luma_byte_pa[4:0];
    wire [4:0] chroma_off      = {chroma_byte_pa[4:1], 1'b0};
    wire [4:0] chroma_next_off = {chroma_next_pa[4:1], 1'b0};
    wire [7:0] y_corn          = luma_line_buf[{3'd0, luma_off} * 8 +: 8];
    wire [7:0] u_corn0         = chroma_line_buf[{3'd0, chroma_off} * 8 +: 8];
    wire [7:0] v_corn0         = chroma_line_buf[({3'd0, chroma_off} + 8'd1) * 8 +: 8];
    wire [7:0] u_corn1         = use_next_chroma_buf
                               ? chroma_next_line_buf[{3'd0, chroma_next_off} * 8 +: 8]
                               : chroma_line_buf[{3'd0, chroma_next_off} * 8 +: 8];
    wire [7:0] v_corn1         = use_next_chroma_buf
                               ? chroma_next_line_buf[({3'd0, chroma_next_off} + 8'd1) * 8 +: 8]
                               : chroma_line_buf[({3'd0, chroma_next_off} + 8'd1) * 8 +: 8];

    wire [7:0] u_horiz_cur     = eff_sx[0] ? 8'(({1'b0, u_corn0} + {1'b0, u_corn1} + 9'd1) >> 1) : u_corn0;
    wire [7:0] v_horiz_cur     = eff_sx[0] ? 8'(({1'b0, v_corn0} + {1'b0, v_corn1} + 9'd1) >> 1) : v_corn0;
    wire [7:0] u_phase_aligned = need_vert_chroma
                               ? 8'((({2'd0, u_h_cur_q} * 10'd3) + {2'd0, u_horiz_cur} + 10'd2) >> 2)
                               : u_horiz_cur;
    wire [7:0] v_phase_aligned = need_vert_chroma
                               ? 8'((({2'd0, v_h_cur_q} * 10'd3) + {2'd0, v_horiz_cur} + 10'd2) >> 2)
                               : v_horiz_cur;
    wire [23:0] cur_corner_rgb = yuv_to_rgb888(y_corn, u_phase_aligned, v_phase_aligned, cfg_sfmt[0]);

    wire [8:0]  one_m_wx = 9'd256 - {1'b0, wx_q8};
    wire [8:0]  one_m_wy = 9'd256 - {1'b0, wy_q8};
    wire [16:0] w00_q16  = one_m_wx * one_m_wy;
    wire [16:0] w01_q16  = {1'b0, wx_q8} * one_m_wy;
    wire [16:0] w10_q16  = one_m_wx * {1'b0, wy_q8};
    wire [16:0] w11_q16  = {1'b0, wx_q8} * {1'b0, wy_q8};

    wire [25:0] bilin_acc_r = ({18'd0, corner_rgb8[0][7:0]}   * {9'd0, w00_q16})
                            + ({18'd0, corner_rgb8[1][7:0]}   * {9'd0, w01_q16})
                            + ({18'd0, corner_rgb8[2][7:0]}   * {9'd0, w10_q16})
                            + ({18'd0, corner_rgb8[3][7:0]}   * {9'd0, w11_q16}) + 26'd32768;
    wire [25:0] bilin_acc_g = ({18'd0, corner_rgb8[0][15:8]}  * {9'd0, w00_q16})
                            + ({18'd0, corner_rgb8[1][15:8]}  * {9'd0, w01_q16})
                            + ({18'd0, corner_rgb8[2][15:8]}  * {9'd0, w10_q16})
                            + ({18'd0, corner_rgb8[3][15:8]}  * {9'd0, w11_q16}) + 26'd32768;
    wire [25:0] bilin_acc_b = ({18'd0, corner_rgb8[0][23:16]} * {9'd0, w00_q16})
                            + ({18'd0, corner_rgb8[1][23:16]} * {9'd0, w01_q16})
                            + ({18'd0, corner_rgb8[2][23:16]} * {9'd0, w10_q16})
                            + ({18'd0, corner_rgb8[3][23:16]} * {9'd0, w11_q16}) + 26'd32768;
    wire [7:0]  bilin_r     = sample_valid ? bilin_acc_r[23:16] : 8'd0;
    wire [7:0]  bilin_g     = sample_valid ? bilin_acc_g[23:16] : 8'd0;
    wire [7:0]  bilin_b     = sample_valid ? bilin_acc_b[23:16] : 8'd0;

    // Complementary Dual-Eye Blend:
    //   - Single eye / pure front (`!need_both_eyes && !eye_pass`) -> current `bilin_*`
    //   - Pure rear (`!need_both_eyes && eye_pass`)                -> current `bilin_*`
    //   - Equatorial overlap (`need_both_eyes`, `eye_pass == 1`)   -> `alpha * front + (256 - alpha) * rear`
    wire [8:0] rear_alpha_q8 = 9'd256 - front_alpha_q8;
    wire [7:0] res_r = need_both_eyes
                     ? 8'((({9'd0, front_eye_rgb8[7:0]}   * {8'd0, front_alpha_q8}) +
                           ({9'd0, bilin_r}               * {8'd0, rear_alpha_q8})  + 17'd128) >> 8)
                     : bilin_r;
    wire [7:0] res_g = need_both_eyes
                     ? 8'((({9'd0, front_eye_rgb8[15:8]}  * {8'd0, front_alpha_q8}) +
                           ({9'd0, bilin_g}               * {8'd0, rear_alpha_q8})  + 17'd128) >> 8)
                     : bilin_g;
    wire [7:0] res_b = need_both_eyes
                     ? 8'((({9'd0, front_eye_rgb8[23:16]} * {8'd0, front_alpha_q8}) +
                           ({9'd0, bilin_b}               * {8'd0, rear_alpha_q8})  + 17'd128) >> 8)
                     : bilin_b;
    wire       final_px_valid = need_both_eyes ? (front_eye_valid || sample_valid) : sample_valid;

    // Branch 1: Full 3-Channel ImageNet Mean & Std-Dev Normalization in signed Q8.8 (`1.0 = 256`) & INT8 (`scale = 32.0`)
    wire signed [31:0] norm_r_q88 = ((($signed({23'd0, res_r, 1'b0}) - 32'sd247) * 32'sd561) + 32'sd128) >>> 8;
    wire signed [31:0] norm_g_q88 = ((($signed({23'd0, res_g, 1'b0}) - 32'sd233) * 32'sd574) + 32'sd128) >>> 8;
    wire signed [31:0] norm_b_q88 = ((($signed({23'd0, res_b, 1'b0}) - 32'sd207) * 32'sd571) + 32'sd128) >>> 8;
    wire signed [7:0]  norm_r_i8  = sat_i8((norm_r_q88 + 32'sd4) >>> 3);
    wire signed [7:0]  norm_g_i8  = sat_i8((norm_g_q88 + 32'sd4) >>> 3);
    wire signed [7:0]  norm_b_i8  = sat_i8((norm_b_q88 + 32'sd4) >>> 3);

    wire [31:0] onchip_word32 = (cfg_dfmt == 3'd0)
                              ? {8'd0, res_b, res_g, res_r}
                              : {8'd0, norm_b_i8, norm_g_i8, norm_r_i8};
    wire [63:0] onchip_word64 = {16'd0, 16'(norm_b_q88), 16'(norm_g_q88), 16'(norm_r_q88)};

    // Branch 2: Post-Resample RGB2YUV for Dual-Plane NV12 DDR Display/Bring-Up Writeback
    wire [23:0] post_warp_yuv = final_px_valid ? rgb_to_yuv888(res_r, res_g, res_b, cfg_sfmt[0]) : {8'd128, 8'd128, 8'd16};
    wire [7:0]  out_y_u8      = post_warp_yuv[7:0];
    wire [7:0]  out_u_u8      = post_warp_yuv[15:8];
    wire [7:0]  out_v_u8      = post_warp_yuv[23:16];

    // Arbitrary Byte-Offset DDR Barrel Shifter Helper (supports 18x2 tightly packed NV12 & 128b/256b AXI)
    function automatic [2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 0] pack_unaligned_ddr_write(
        input [PA_W-1:0]  byte_pa,
        input [127:0]     payload16,
        input [15:0]      valid16
    );
        reg [BEAT_LSB-1:0]       b_off;
        reg [2*AXI_DATA_W-1:0]   d_pair;
        reg [2*AXI_STRB_W-1:0]   s_pair;
        begin
            b_off  = byte_pa[BEAT_LSB-1:0];
            d_pair = ({{(2*AXI_DATA_W-128){1'b0}}, payload16}) << ({4'd0, b_off} * 8);
            s_pair = ({{(2*AXI_STRB_W-16){1'b0}},  valid16})   << b_off;
            pack_unaligned_ddr_write = {s_pair, d_pair};
        end
    endfunction

    wire invalid_cmd_cfg = (cmd_src_fmt > 3'd1)
                        || (cmd_dst_fmt > 3'd2)
                        || (cmd_target_model > 3'd3)
                        || (cmd_lens_model == 3'd5)
                        || (cmd_lens_model == 3'd7)
                        || ((cmd_lens_model == 3'd2) && !ext_lens_en && (cmd_target_model != 3'd3))
                        || ((cmd_target_model == 3'd3) && (cmd_calib_pa == {PA_W{1'b0}}));

    wire _unused_pano_lint_guard = &{1'b0, chroma_byte_pa[0], chroma_next_pa[0],
                                     luma_line_pa[4:0], chroma_line_pa[4:0], chroma_next_line_pa[4:0],
                                     cfg_sfmt[2:1], rd_lo128_q[0]};

    integer ti;
    always @(posedge g_clk or negedge rst_n) begin
        if (!rst_n) begin
            state                <= PP_IDLE;
            busy_q               <= 1'b0;
            done_valid           <= 1'b0;
            out_crc32_sig        <= 32'hFFFF_FFFF;
            tile_cache_hits      <= 32'd0;
            ext_model_fault      <= 1'b0;
            ddr_rd_req_valid     <= 1'b0;
            ddr_rd_req_addr      <= {PA_W{1'b0}};
            ddr_wr_req_valid     <= 1'b0;
            ddr_wr_req_addr      <= {PA_W{1'b0}};
            ddr_wr_req_data      <= {AXI_DATA_W{1'b0}};
            ddr_wr_req_strb      <= {AXI_STRB_W{1'b0}};
            onchip_wr_valid      <= 1'b0;
            onchip_wr_addr       <= 24'd0;
            onchip_wr_data       <= 256'd0;
            tc_ce                <= 1'b0;
            tc_we                <= 1'b0;
            tc_rd_valid_q        <= 1'b0;
            tc_idx               <= 9'd0;
            tc_wdata             <= 256'd0;
            tag_valid_bmp        <= 64'd0;
            rd_lo128_q           <= 128'd0;
            rd_sub_q             <= 1'b0;
            cfg_tgt <= 3'd0; cfg_lens <= 3'd0; cfg_sfmt <= 3'd0; cfg_dfmt <= 3'd0;
            cfg_dual_eye <= 1'b0; cfg_wrap_x <= 1'b0; cfg_wr_onchip <= 1'b1; cfg_wr_ddr <= 1'b0;
            cfg_views <= 4'd1; view_idx <= 4'd0;
            cfg_sh <= 16'd0; cfg_sw <= 16'd0; cfg_dh <= 16'd0; cfg_dw <= 16'd0;
            cfg_spitch <= 20'd0; cfg_dpitch <= 20'd0;
            cfg_src_pa <= {PA_W{1'b0}}; cfg_dst_ddr_pa <= {PA_W{1'b0}}; cfg_calib_pa <= {PA_W{1'b0}};
            cfg_addr_limit_pa <= {1'b1, {PA_W{1'b0}}};
            cfg_dst_onchip <= 24'd0;
            load_line_idx <= 7'd0;
            calib_unaligned_primed <= 1'b0;
            calib_hi128_q <= 128'd0;
            r00 <= 16'sd16384; r01 <= 16'sd0; r02 <= 16'sd0;
            r10 <= 16'sd0; r11 <= 16'sd16384; r12 <= 16'sd0;
            r20 <= 16'sd0; r21 <= 16'sd0; r22 <= 16'sd16384;
            cfg_dist_e_q14 <= 16'sd8192;
            cal_tan_fov_q14 <= 32'sd16384;
            for (ti = 0; ti < 2; ti = ti + 1) begin
                cal_fx_q8[ti] <= 32'sd8192; cal_fy_q8[ti] <= 32'sd8192;
                cal_cx_q8[ti] <= 32'sd8064; cal_cy_q8[ti] <= 32'sd3968;
                cal_xi_q14[ti] <= 32'sd0;
                cal_k1_q14[ti] <= 32'sd0; cal_k2_q14[ti] <= 32'sd0;
                cal_k3_q14[ti] <= 32'sd0; cal_k4_q14[ti] <= 32'sd0;
                cal_p1_q14[ti] <= 32'sd0; cal_p2_q14[ti] <= 32'sd0;
                cal_s1_q14[ti] <= 32'sd0; cal_s2_q14[ti] <= 32'sd0;
                cal_src_off[ti] <= 32'd0;
            end
            tile_y0 <= 16'd0; tile_x0 <= 16'd0; loc_y <= 5'd0; loc_x <= 5'd0;
            ray_wx_q14 <= 16'sd0; ray_wy_q14 <= 16'sd0; ray_wz_q14 <= 16'sd16384;
            front_alpha_q8 <= 9'd256; eye_pass <= 1'b0; need_both_eyes <= 1'b0;
            front_eye_rgb8 <= 24'd0; front_eye_valid <= 1'b0;
            mesh_mx0 <= 4'd0; mesh_my0 <= 4'd0; mesh_fx_q12 <= 12'd0; mesh_fy_q12 <= 12'd0;
            mesh_c_idx <= 2'd0;
            for (ti = 0; ti < 4; ti = ti + 1) begin
                mesh_u_c[ti]    <= 32'sd0;
                mesh_v_c[ti]    <= 32'sd0;
                corner_rgb8[ti] <= 24'd0;
            end
            base_x0 <= 17'sd0; base_y0 <= 17'sd0; wx_q8 <= 8'd0; wy_q8 <= 8'd0;
            corner_idx <= 2'd0; sample_valid <= 1'b0;
            luma_line_buf <= 256'd0; chroma_line_buf <= 256'd0; chroma_next_line_buf <= 256'd0;
            use_next_chroma_buf <= 1'b0;
            chroma_vert_pass <= 1'b0;
            u_h_cur_q <= 8'd128;
            v_h_cur_q <= 8'd128;
            onchip_beat_buf <= 256'd0; onchip_px_cnt <= 3'd0; onchip_beat_x0 <= 16'd0;
            tile_y_row16 <= 128'd0; tile_y_valid16 <= 16'd0;
            even_col_u_q <= 8'd128; even_col_v_q <= 8'd128;
            for (ti = 0; ti < 8; ti = ti + 1) tile_uv_hsum_row[ti] <= 18'd0;
            tile_uv_avg_row <= 128'd0; tile_uv_valid16 <= 16'd0;
            pend_ddr_y_row <= 1'b0; pend_ddr_uv_row <= 1'b0;
            wr_spill_addr_q <= {PA_W{1'b0}};
            wr_spill_data_q <= {AXI_DATA_W{1'b0}};
            wr_spill_strb_q <= {AXI_STRB_W{1'b0}};
            wr_has_spill_q  <= 1'b0;
            for (ti = 0; ti < 64; ti = ti + 1) cache_tags[ti] <= {(PA_W-5){1'b0}};
        end else begin
            tc_ce         <= 1'b0;
            tc_we         <= 1'b0;
            tc_rd_valid_q <= (tc_ce && !tc_we);

            if (ddr_rd_req_valid && ddr_rd_req_ready) begin
                ddr_rd_req_valid <= 1'b0;
            end
            if (IS_AXI128 && ddr_rd_rsp_valid && !rd_sub_q) begin
                rd_lo128_q       <= ddr_rd_rsp_data[127:0];
                rd_sub_q         <= 1'b1;
                ddr_rd_req_valid <= 1'b1;
                ddr_rd_req_addr  <= ddr_rd_req_addr + PA_W'(16);
            end else if (rd_line256_done) begin
                rd_sub_q <= 1'b0;
            end

            case (state)
                PP_IDLE: begin
                    done_valid <= 1'b0;
                    if (cmd_valid) begin : latch_cmd
                        reg signed [31:0] qxx, qyy, qzz, qxy, qxz, qyz, qwx, qwy, qwz;
                        reg signed [15:0] qw, qx, qy, qz;
                        reg [15:0]        eff_sh_init, eff_sw_init, eye_w_init;

                        eff_sh_init = (cmd_src_h == 16'd0) ? 16'd32 : cmd_src_h;
                        eff_sw_init = (cmd_src_w == 16'd0) ? 16'd64 : cmd_src_w;
                        eye_w_init  = cmd_dual_eye ? (eff_sw_init >> 1) : eff_sw_init;

                        busy_q           <= 1'b1;
                        cfg_tgt          <= cmd_target_model;
                        cfg_lens         <= cmd_lens_model;
                        cfg_sfmt         <= cmd_src_fmt;
                        cfg_dfmt         <= cmd_dst_fmt;
                        cfg_dual_eye     <= cmd_dual_eye;
                        cfg_wrap_x       <= cmd_wrap_x;
                        cfg_wr_onchip    <= cmd_write_onchip;
                        cfg_wr_ddr       <= cmd_write_ddr;
                        cfg_views        <= (cmd_num_views == 4'd0) ? 4'd1 : cmd_num_views;
                        cfg_sh           <= eff_sh_init;
                        cfg_sw           <= eff_sw_init;
                        cfg_spitch       <= (cmd_src_pitch == 20'd0) ? {4'd0, eff_sw_init} : cmd_src_pitch;
                        cfg_dh           <= cmd_dst_h;
                        cfg_dw           <= cmd_dst_w;
                        cfg_dpitch       <= (cmd_dst_pitch == 20'd0) ? {4'd0, cmd_dst_w} : cmd_dst_pitch;
                        cfg_src_pa       <= cmd_src_base_pa;
                        cfg_dst_ddr_pa   <= cmd_dst_ddr_pa;
                        cfg_calib_pa     <= cmd_calib_pa;
                        cfg_addr_limit_pa<= cmd_addr_limit_pa;
                        cfg_dst_onchip   <= cmd_dst_onchip_addr;
                        cfg_dist_e_q14   <= cmd_sphere_dist_q14;
                        cal_tan_fov_q14  <= 32'sd16384;

                        // Exact zero-distortion per-eye defaults (overridden by PP_LOAD_CALIB if cmd_calib_pa != 0)
                        cal_fx_q8[0]   <= $signed({9'd0, eye_w_init, 7'd0});
                        cal_fy_q8[0]   <= $signed({9'd0, eff_sh_init, 7'd0});
                        cal_cx_q8[0]   <= $signed(({8'd0, eye_w_init, 8'd0} - 32'd256) >> 1);
                        cal_cy_q8[0]   <= $signed(({8'd0, eff_sh_init, 8'd0} - 32'd256) >> 1);
                        cal_fx_q8[1]   <= $signed({9'd0, eye_w_init, 7'd0});
                        cal_fy_q8[1]   <= $signed({9'd0, eff_sh_init, 7'd0});
                        cal_cx_q8[1]   <= $signed({8'd0, eye_w_init, 8'd0}) + $signed(({8'd0, eye_w_init, 8'd0} - 32'd256) >> 1);
                        cal_cy_q8[1]   <= $signed(({8'd0, eff_sh_init, 8'd0} - 32'd256) >> 1);
                        for (ti = 0; ti < 2; ti = ti + 1) begin
                            cal_xi_q14[ti]  <= ((cmd_lens_model == 3'd3) || (cmd_lens_model == 3'd6)) ? 32'sd12288 : 32'sd0;
                            cal_k1_q14[ti]  <= 32'sd0; cal_k2_q14[ti] <= 32'sd0;
                            cal_k3_q14[ti]  <= 32'sd0; cal_k4_q14[ti] <= 32'sd0;
                            cal_p1_q14[ti]  <= 32'sd0; cal_p2_q14[ti] <= 32'sd0;
                            cal_s1_q14[ti]  <= 32'sd0; cal_s2_q14[ti] <= 32'sd0;
                            cal_src_off[ti] <= 32'd0;
                        end

                        view_idx         <= 4'd0;
                        tile_y0          <= 16'd0;
                        tile_x0          <= 16'd0;
                        loc_y            <= 5'd0;
                        loc_x            <= 5'd0;
                        corner_idx       <= 2'd0;
                        onchip_px_cnt    <= 3'd0;
                        onchip_beat_x0   <= 16'd0;
                        onchip_beat_buf  <= 256'd0;
                        tile_y_row16     <= 128'd0;
                        tile_y_valid16   <= 16'd0;
                        tile_uv_avg_row  <= 128'd0;
                        tile_uv_valid16  <= 16'd0;
                        pend_ddr_y_row   <= 1'b0;
                        pend_ddr_uv_row  <= 1'b0;
                        wr_has_spill_q         <= 1'b0;
                        rd_sub_q               <= 1'b0;
                        load_line_idx          <= 7'd0;
                        calib_unaligned_primed <= 1'b0;
                        calib_hi128_q          <= 128'd0;
                        chroma_vert_pass       <= 1'b0;
                        out_crc32_sig          <= 32'hFFFF_FFFF;
                        tag_valid_bmp    <= 64'd0;
                        ext_model_fault  <= invalid_cmd_cfg;

                        qw = (cmd_imu_qw_q14 == 16'sd0 && cmd_imu_qx_q14 == 16'sd0 &&
                              cmd_imu_qy_q14 == 16'sd0 && cmd_imu_qz_q14 == 16'sd0) ? 16'sd16384 : cmd_imu_qw_q14;
                        qx = cmd_imu_qx_q14;
                        qy = cmd_imu_qy_q14;
                        qz = cmd_imu_qz_q14;
                        qxx = (32'(qx) * 32'(qx)) >>> 13;
                        qyy = (32'(qy) * 32'(qy)) >>> 13;
                        qzz = (32'(qz) * 32'(qz)) >>> 13;
                        qxy = (32'(qx) * 32'(qy)) >>> 13;
                        qxz = (32'(qx) * 32'(qz)) >>> 13;
                        qyz = (32'(qy) * 32'(qz)) >>> 13;
                        qwx = (32'(qw) * 32'(qx)) >>> 13;
                        qwy = (32'(qw) * 32'(qy)) >>> 13;
                        qwz = (32'(qw) * 32'(qz)) >>> 13;
                        r00 <= 16'(32'sd16384 - qyy - qzz);
                        r01 <= 16'(qxy - qwz);
                        r02 <= 16'(qxz + qwy);
                        r10 <= 16'(qxy + qwz);
                        r11 <= 16'(32'sd16384 - qxx - qzz);
                        r12 <= 16'(qyz - qwx);
                        r20 <= 16'(qxz - qwy);
                        r21 <= 16'(qyz + qwx);
                        r22 <= 16'(32'sd16384 - qxx - qyy);

                        if (cmd_dst_h == 16'd0 || cmd_dst_w == 16'd0 || invalid_cmd_cfg) begin
                            state <= PP_DONE;
                        end else if (cmd_target_model == 3'd3) begin
                            ddr_rd_req_valid <= 1'b1;
                            ddr_rd_req_addr  <= {cmd_calib_pa[PA_W-1:5], 5'd0};
                            state            <= PP_LOAD_MESH;
                        end else if (cmd_calib_pa != {PA_W{1'b0}}) begin
                            ddr_rd_req_valid <= 1'b1;
                            ddr_rd_req_addr  <= {cmd_calib_pa[PA_W-1:5], 5'd0};
                            state            <= PP_LOAD_CALIB;
                        end else begin
                            state <= PP_RAY_SETUP;
                        end
                    end
                end

                // Load 64B (1-eye) or 128B (dual-eye) 13-param calibration block from 16B/32B-aligned `cfg_calib_pa`
                PP_LOAD_CALIB: begin
                    if (rd_line256_done) begin : unpack_calib_line
                        reg        e_sel, cal_off_fault;
                        reg [63:0] src_rows64, src_span64, eye_base64, eye_end64, dst_span64, dst_end64;
                        cal_off_fault = 1'b0;
                        src_rows64    = 64'd0;
                        src_span64    = 64'd0;
                        eye_base64    = 64'd0;
                        eye_end64     = 64'd0;
                        dst_span64    = 64'd0;
                        dst_end64     = 64'd0;
                        calib_hi128_q <= assembled_rd_line256[255:128];
                        if (cfg_calib_pa[4] && !calib_unaligned_primed) begin
                            calib_unaligned_primed <= 1'b1;
                            ddr_rd_req_valid       <= 1'b1;
                            ddr_rd_req_addr        <= {cfg_calib_pa[PA_W-1:5], 5'd0} + PA_W'(32);
                        end else begin
                            e_sel = load_line_idx[1];
                            if (!load_line_idx[0]) begin
                                cal_fx_q8[e_sel]  <= $signed(eff_calib_line256[31:0]);
                                cal_fy_q8[e_sel]  <= $signed(eff_calib_line256[63:32]);
                                cal_cx_q8[e_sel]  <= $signed(eff_calib_line256[95:64]);
                                cal_cy_q8[e_sel]  <= $signed(eff_calib_line256[127:96]);
                                cal_xi_q14[e_sel] <= $signed(eff_calib_line256[159:128]);
                                cal_k1_q14[e_sel] <= $signed(eff_calib_line256[191:160]);
                                cal_k2_q14[e_sel] <= $signed(eff_calib_line256[223:192]);
                                cal_k3_q14[e_sel] <= $signed(eff_calib_line256[255:224]);
                            end else begin
                                cal_k4_q14[e_sel]  <= $signed(eff_calib_line256[31:0]);
                                cal_p1_q14[e_sel]  <= $signed(eff_calib_line256[63:32]);
                                cal_p2_q14[e_sel]  <= $signed(eff_calib_line256[95:64]);
                                cal_s1_q14[e_sel]  <= $signed(eff_calib_line256[127:96]);
                                cal_s2_q14[e_sel]  <= $signed(eff_calib_line256[159:128]);
                                cal_src_off[e_sel] <= eff_calib_line256[191:160];
                                if (!e_sel && (eff_calib_line256[223:192] != 32'd0)) begin
                                    cal_tan_fov_q14 <= $signed(eff_calib_line256[223:192]);
                                end
                                // Explicit presence bit `w15[16]` (`bit[240]`) allows overriding `xi_t = 0.0` (`dewarp`)!
                                if (!e_sel && eff_calib_line256[240]) begin
                                    cfg_dist_e_q14 <= $signed(eff_calib_line256[239:224]);
                                end
                                // Fail-closed dynamic DDR bounds & writeback non-alias check on per-eye `cal_src_off`
                                src_rows64 = {48'd0, cfg_sh} + {49'd0, cfg_sh[15:1]};
                                src_span64 = (src_rows64 - 64'd1) * {44'd0, cfg_spitch}
                                           + (({48'd0, cfg_sw} + 64'd15) & ~64'd15);
                                eye_base64 = {{(64-PA_W){1'b0}}, cfg_src_pa} + {32'd0, eff_calib_line256[191:160]};
                                eye_end64  = eye_base64 + src_span64;
                                dst_span64 = ({60'd0, cfg_views} - 64'd1) * (({48'd0, cfg_dh} * {44'd0, cfg_dpitch} * 64'd3) >> 1)
                                           + (({48'd0, cfg_dh} + {49'd0, cfg_dh[15:1]} - 64'd1) * {44'd0, cfg_dpitch})
                                           + {48'd0, cfg_dw};
                                dst_end64  = {{(64-PA_W){1'b0}}, cfg_dst_ddr_pa} + dst_span64;
                                cal_off_fault = eff_calib_line256[160]
                                             || (eye_end64 > {{(64-PA_W-1){1'b0}}, cfg_addr_limit_pa})
                                             || (cfg_wr_ddr && ({{(64-PA_W){1'b0}}, cfg_dst_ddr_pa} < eye_end64) && (eye_base64 < dst_end64));
                            end
                            if (cal_off_fault) begin
                                ext_model_fault <= 1'b1;
                                state           <= PP_DONE;
                            end else if (load_line_idx == (cfg_dual_eye ? 7'd3 : 7'd1)) begin
                                state <= PP_RAY_SETUP;
                            end else begin
                                load_line_idx    <= load_line_idx + 7'd1;
                                ddr_rd_req_valid <= 1'b1;
                                ddr_rd_req_addr  <= {cfg_calib_pa[PA_W-1:5], 5'd0}
                                                  + {{(PA_W-13){1'b0}}, ({1'b0, load_line_idx} + (cfg_calib_pa[4] ? 8'd2 : 8'd1)), 5'd0};
                            end
                        end
                    end
                end

                // Load 2048-byte (`64 x 32B`) 16x16 Q16.8 Coarse Control-Mesh from 16B/32B-aligned `cfg_calib_pa` into SRAM[256..319]
                PP_LOAD_MESH: begin
                    if (rd_line256_done) begin
                        calib_hi128_q <= assembled_rd_line256[255:128];
                        if (cfg_calib_pa[4] && !calib_unaligned_primed) begin
                            calib_unaligned_primed <= 1'b1;
                            ddr_rd_req_valid       <= 1'b1;
                            ddr_rd_req_addr        <= {cfg_calib_pa[PA_W-1:5], 5'd0} + PA_W'(32);
                        end else begin
                            tc_ce    <= 1'b1;
                            tc_we    <= 1'b1;
                            tc_idx   <= 9'd256 + {2'd0, load_line_idx};
                            tc_wdata <= eff_calib_line256;
                            if (load_line_idx == 7'd63) begin
                                state <= PP_RAY_SETUP;
                            end else begin
                                load_line_idx    <= load_line_idx + 7'd1;
                                ddr_rd_req_valid <= 1'b1;
                                ddr_rd_req_addr  <= {cfg_calib_pa[PA_W-1:5], 5'd0}
                                                  + {{(PA_W-13){1'b0}}, ({1'b0, load_line_idx} + (cfg_calib_pa[4] ? 8'd2 : 8'd1)), 5'd0};
                            end
                        end
                    end
                end

                PP_RAY_SETUP: begin
                    ray_wx_q14      <= comb_wx_q14;
                    ray_wy_q14      <= comb_wy_q14;
                    ray_wz_q14      <= comb_wz_q14;
                    front_alpha_q8  <= comb_front_alpha_q8;
                    front_eye_rgb8  <= 24'd0;
                    front_eye_valid <= 1'b0;

                    if (cfg_tgt == 3'd3) begin : mesh_coord_init
                        reg [63:0] gx_q12, gy_q12;
                        reg [3:0]  mx_i, my_i;
                        gx_q12 = (((64'({48'd0, cur_dst_x}) * 64'd2 + 64'd1) * 64'd15) << 11) / 64'({48'd0, cfg_dw});
                        gy_q12 = (((64'({48'd0, cur_dst_y}) * 64'd2 + 64'd1) * 64'd15) << 11) / 64'({48'd0, cfg_dh});
                        if (gx_q12 > 64'd61440) gx_q12 = 64'd61440;
                        if (gy_q12 > 64'd61440) gy_q12 = 64'd61440;
                        mx_i = (gx_q12[15:12] > 4'd14) ? 4'd14 : gx_q12[15:12];
                        my_i = (gy_q12[15:12] > 4'd14) ? 4'd14 : gy_q12[15:12];
                        mesh_mx0       <= mx_i;
                        mesh_my0       <= my_i;
                        mesh_fx_q12    <= 12'(gx_q12 - ({48'd0, mx_i, 12'd0}));
                        mesh_fy_q12    <= 12'(gy_q12 - ({48'd0, my_i, 12'd0}));
                        mesh_c_idx     <= 2'd0;
                        eye_pass       <= 1'b0;
                        need_both_eyes <= 1'b0;
                        state          <= PP_MESH_REQ;
                    end else begin
                        need_both_eyes <= cfg_dual_eye && (comb_front_alpha_q8 != 9'd0) && (comb_front_alpha_q8 != 9'd256);
                        eye_pass       <= (cfg_dual_eye && (comb_front_alpha_q8 == 9'd0)) ? 1'b1 : 1'b0;
                        state          <= PP_EYE_PROJECT;
                    end
                end

                PP_MESH_REQ: begin
                    tc_ce  <= 1'b1;
                    tc_we  <= 1'b0;
                    tc_idx <= cur_mesh_idx;
                    state  <= PP_MESH_WAIT;
                end

                PP_MESH_WAIT: begin
                    if (tc_rd_valid_q) begin : capture_mesh_vtx
                        reg [1:0]         slot;
                        reg signed [31:0] u_vtx, v_vtx;
                        reg signed [63:0] w00, w10, w01, w11, u_acc, v_acc;
                        reg signed [23:0] u_q168, v_q168;
                        slot  = cur_mesh_vtx[1:0];
                        u_vtx = $signed(tc_rdata[{6'd0, slot} * 64 +: 32]);
                        v_vtx = $signed(tc_rdata[({6'd0, slot} * 64 + 32) +: 32]);
                        mesh_u_c[mesh_c_idx] <= u_vtx;
                        mesh_v_c[mesh_c_idx] <= v_vtx;
                        if (mesh_c_idx == 2'd3) begin
                            w00   = 64'($signed({1'b0, 13'd4096 - {1'b0, mesh_fx_q12}})) * 64'($signed({1'b0, 13'd4096 - {1'b0, mesh_fy_q12}}));
                            w10   = 64'($signed({1'b0, mesh_fx_q12})) * 64'($signed({1'b0, 13'd4096 - {1'b0, mesh_fy_q12}}));
                            w01   = 64'($signed({1'b0, 13'd4096 - {1'b0, mesh_fx_q12}})) * 64'($signed({1'b0, mesh_fy_q12}));
                            w11   = 64'($signed({1'b0, mesh_fx_q12})) * 64'($signed({1'b0, mesh_fy_q12}));
                            u_acc = (64'(mesh_u_c[0]) * w00 + 64'(mesh_u_c[1]) * w10 + 64'(mesh_u_c[2]) * w01 + 64'(u_vtx) * w11 + 64'sd8388608) >>> 24;
                            v_acc = (64'(mesh_v_c[0]) * w00 + 64'(mesh_v_c[1]) * w10 + 64'(mesh_v_c[2]) * w01 + 64'(v_vtx) * w11 + 64'sd8388608) >>> 24;
                            u_q168 = sat_q16_8(u_acc);
                            v_q168 = sat_q16_8(v_acc);
                            base_x0      <= $signed({u_q168[23], u_q168[23:8]});
                            base_y0      <= $signed({v_q168[23], v_q168[23:8]});
                            wx_q8        <= u_q168[7:0];
                            wy_q8        <= v_q168[7:0];
                            corner_idx   <= 2'd0;
                            sample_valid <= 1'b1;
                            state        <= PP_FETCH_LUMA;
                        end else begin
                            mesh_c_idx <= mesh_c_idx + 2'd1;
                            state      <= PP_MESH_REQ;
                        end
                    end
                end

                PP_EYE_PROJECT: begin
                    base_x0      <= $signed({comb_eye_u_q16_8[23], comb_eye_u_q16_8[23:8]});
                    base_y0      <= $signed({comb_eye_v_q16_8[23], comb_eye_v_q16_8[23:8]});
                    wx_q8        <= comb_eye_u_q16_8[7:0];
                    wy_q8        <= comb_eye_v_q16_8[7:0];
                    corner_idx   <= 2'd0;
                    sample_valid <= comb_eye_valid;
                    if (!comb_eye_valid) begin
                        state <= PP_EYE_DONE;
                    end else begin
                        state <= PP_FETCH_LUMA;
                    end
                end

                PP_FETCH_LUMA: begin
                    if (luma_tag_hit) begin
                        tc_ce           <= 1'b1;
                        tc_we           <= 1'b0;
                        tc_idx          <= {3'd0, luma_set_idx};
                        tile_cache_hits <= tile_cache_hits + 32'd1;
                        state           <= PP_WAIT_LUMA;
                    end else begin
                        rd_sub_q         <= 1'b0;
                        ddr_rd_req_valid <= 1'b1;
                        ddr_rd_req_addr  <= luma_line_pa;
                        state            <= PP_WAIT_LUMA;
                    end
                end

                PP_WAIT_LUMA: begin
                    if (tc_rd_valid_q) begin
                        luma_line_buf    <= tc_rdata;
                        chroma_vert_pass <= 1'b0;
                        state            <= PP_FETCH_CHROMA;
                    end else if (rd_line256_done) begin
                        luma_line_buf               <= assembled_rd_line256;
                        tc_ce                       <= 1'b1;
                        tc_we                       <= 1'b1;
                        tc_idx                      <= {3'd0, luma_set_idx};
                        tc_wdata                    <= assembled_rd_line256;
                        cache_tags[luma_set_idx]    <= luma_line_pa[PA_W-1:5];
                        tag_valid_bmp[luma_set_idx] <= 1'b1;
                        chroma_vert_pass            <= 1'b0;
                        state                       <= PP_FETCH_CHROMA;
                    end
                end

                PP_FETCH_CHROMA: begin
                    use_next_chroma_buf <= 1'b0;
                    if (chroma_tag_hit) begin
                        tc_ce           <= 1'b1;
                        tc_we           <= 1'b0;
                        tc_idx          <= {3'd0, chroma_set_idx};
                        tile_cache_hits <= tile_cache_hits + 32'd1;
                        state           <= PP_WAIT_CHROMA;
                    end else begin
                        rd_sub_q         <= 1'b0;
                        ddr_rd_req_valid <= 1'b1;
                        ddr_rd_req_addr  <= chroma_line_pa;
                        state            <= PP_WAIT_CHROMA;
                    end
                end

                PP_WAIT_CHROMA: begin
                    if (tc_rd_valid_q) begin
                        chroma_line_buf <= tc_rdata;
                        state           <= need_cross_line_chroma ? PP_FETCH_CHROMA_NEXT : PP_CORNER_RGB;
                    end else if (rd_line256_done) begin
                        chroma_line_buf               <= assembled_rd_line256;
                        tc_ce                         <= 1'b1;
                        tc_we                         <= 1'b1;
                        tc_idx                        <= {3'd0, chroma_set_idx};
                        tc_wdata                      <= assembled_rd_line256;
                        cache_tags[chroma_set_idx]    <= chroma_line_pa[PA_W-1:5];
                        tag_valid_bmp[chroma_set_idx] <= 1'b1;
                        state                         <= need_cross_line_chroma ? PP_FETCH_CHROMA_NEXT : PP_CORNER_RGB;
                    end
                end

                PP_FETCH_CHROMA_NEXT: begin
                    use_next_chroma_buf <= 1'b1;
                    if (chroma_next_tag_hit) begin
                        tc_ce           <= 1'b1;
                        tc_we           <= 1'b0;
                        tc_idx          <= {3'd0, chroma_next_set_idx};
                        tile_cache_hits <= tile_cache_hits + 32'd1;
                        state           <= PP_WAIT_CHROMA_NEXT;
                    end else begin
                        rd_sub_q         <= 1'b0;
                        ddr_rd_req_valid <= 1'b1;
                        ddr_rd_req_addr  <= chroma_next_line_pa;
                        state            <= PP_WAIT_CHROMA_NEXT;
                    end
                end

                PP_WAIT_CHROMA_NEXT: begin
                    if (tc_rd_valid_q) begin
                        chroma_next_line_buf <= tc_rdata;
                        state                <= PP_CORNER_RGB;
                    end else if (rd_line256_done) begin
                        chroma_next_line_buf               <= assembled_rd_line256;
                        tc_ce                              <= 1'b1;
                        tc_we                              <= 1'b1;
                        tc_idx                             <= {3'd0, chroma_next_set_idx};
                        tc_wdata                           <= assembled_rd_line256;
                        cache_tags[chroma_next_set_idx]    <= chroma_next_line_pa[PA_W-1:5];
                        tag_valid_bmp[chroma_next_set_idx] <= 1'b1;
                        state                              <= PP_CORNER_RGB;
                    end
                end

                PP_CORNER_RGB: begin
                    if (need_vert_chroma && !chroma_vert_pass) begin
                        u_h_cur_q        <= u_horiz_cur;
                        v_h_cur_q        <= v_horiz_cur;
                        chroma_vert_pass <= 1'b1;
                        state            <= PP_FETCH_CHROMA;
                    end else begin
                        chroma_vert_pass        <= 1'b0;
                        corner_rgb8[corner_idx] <= cur_corner_rgb;
                        if (corner_idx == 2'd3) begin
                            state <= PP_EYE_DONE;
                        end else begin
                            corner_idx <= corner_idx + 2'd1;
                            state      <= PP_FETCH_LUMA;
                        end
                    end
                end

                // If in equatorial dual-eye overlap band and Eye 0 just completed, run Eye 1 next!
                PP_EYE_DONE: begin
                    if (need_both_eyes && !eye_pass) begin
                        front_eye_rgb8  <= {bilin_b, bilin_g, bilin_r};
                        front_eye_valid <= sample_valid;
                        eye_pass        <= 1'b1;
                        state           <= PP_EYE_PROJECT;
                    end else begin
                        state <= PP_INTERP_PACK;
                    end
                end

                PP_INTERP_PACK: begin : pack_step
                    reg [255:0] next_onchip_beat;
                    reg [127:0] next_y_row16;
                    reg [15:0]  next_y_valid16;
                    reg [127:0] next_uv_avg_row;
                    reg [15:0]  next_uv_valid16;
                    reg [8:0]   hsum_u9, hsum_v9, prev_u9, prev_v9;
                    reg [7:0]   box_u8, box_v8;
                    reg         end_of_tile_row, beat_full, flush_onchip_now;
                    reg [2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 0] packed_y;

                    end_of_tile_row = (loc_x == 5'd15) || (({1'b0, cur_dst_x} + 17'd1) >= {1'b0, cfg_dw});

                    out_crc32_sig <= crc32_step_triple(out_crc32_sig, res_r, res_g, res_b);

                    // Branch 1: Raster-Ordered On-Chip L2/L1 Beat Coalescing (flushes on full beat OR end of tile row)
                    if (onchip_px_cnt == 3'd0) begin
                        onchip_beat_x0 <= cur_dst_x;
                    end
                    next_onchip_beat = (onchip_px_cnt == 3'd0) ? 256'd0 : onchip_beat_buf;
                    if (is_q88_dfmt) begin
                        next_onchip_beat[{6'd0, onchip_px_cnt[1:0]} * 64 +: 64] = onchip_word64;
                        beat_full = (onchip_px_cnt[1:0] == 2'd3);
                    end else begin
                        next_onchip_beat[{5'd0, onchip_px_cnt} * 32 +: 32] = onchip_word32;
                        beat_full = (onchip_px_cnt == 3'd7);
                    end
                    onchip_beat_buf  <= next_onchip_beat;
                    flush_onchip_now = cfg_wr_onchip && (beat_full || end_of_tile_row);

                    // Branch 2: True 4-Sample 2x2 Box-Averaged Dual-Plane NV12 DDR Writeback
                    next_y_row16   = tile_y_row16;
                    next_y_valid16 = tile_y_valid16;
                    next_y_row16[{3'd0, loc_x[3:0]} * 8 +: 8] = out_y_u8;
                    next_y_valid16[loc_x[3:0]]                = 1'b1;
                    tile_y_row16   <= next_y_row16;
                    tile_y_valid16 <= next_y_valid16;

                    next_uv_avg_row = tile_uv_avg_row;
                    next_uv_valid16 = tile_uv_valid16;
                    if (!loc_x[0]) begin
                        even_col_u_q <= out_u_u8;
                        even_col_v_q <= out_v_u8;
                        // Provisional edge fallback if row ends on an even column
                        if (end_of_tile_row) begin
                            hsum_u9 = {out_u_u8, 1'b0};
                            hsum_v9 = {out_v_u8, 1'b0};
                            if (!loc_y[0]) begin
                                tile_uv_hsum_row[loc_x[3:1]]                   <= {hsum_v9, hsum_u9};
                                next_uv_avg_row[{4'd0, loc_x[3:1]} * 16 +: 16] = {out_v_u8, out_u_u8};
                                next_uv_valid16[{1'b0, loc_x[3:1]} * 2 +: 2]   = 2'b11;
                            end else begin
                                prev_u9 = tile_uv_hsum_row[loc_x[3:1]][8:0];
                                prev_v9 = tile_uv_hsum_row[loc_x[3:1]][17:9];
                                box_u8  = 8'(({1'b0, prev_u9} + {1'b0, hsum_u9} + 10'd2) >> 2);
                                box_v8  = 8'(({1'b0, prev_v9} + {1'b0, hsum_v9} + 10'd2) >> 2);
                                next_uv_avg_row[{4'd0, loc_x[3:1]} * 16 +: 16] = {box_v8, box_u8};
                                next_uv_valid16[{1'b0, loc_x[3:1]} * 2 +: 2]   = 2'b11;
                            end
                        end
                    end else begin
                        // Accumulate BOTH horizontal columns (`even_col + odd_col`)
                        hsum_u9 = {1'b0, even_col_u_q} + {1'b0, out_u_u8};
                        hsum_v9 = {1'b0, even_col_v_q} + {1'b0, out_v_u8};
                        if (!loc_y[0]) begin
                            tile_uv_hsum_row[loc_x[3:1]]                   <= {hsum_v9, hsum_u9};
                            next_uv_avg_row[{4'd0, loc_x[3:1]} * 16 +: 16] = {8'((hsum_v9 + 9'd1) >> 1),
                                                                              8'((hsum_u9 + 9'd1) >> 1)};
                            next_uv_valid16[{1'b0, loc_x[3:1]} * 2 +: 2]   = 2'b11;
                        end else begin
                            prev_u9 = tile_uv_hsum_row[loc_x[3:1]][8:0];
                            prev_v9 = tile_uv_hsum_row[loc_x[3:1]][17:9];
                            box_u8  = 8'(({1'b0, prev_u9} + {1'b0, hsum_u9} + 10'd2) >> 2);
                            box_v8  = 8'(({1'b0, prev_v9} + {1'b0, hsum_v9} + 10'd2) >> 2);
                            next_uv_avg_row[{4'd0, loc_x[3:1]} * 16 +: 16] = {box_v8, box_u8};
                            next_uv_valid16[{1'b0, loc_x[3:1]} * 2 +: 2]   = 2'b11;
                        end
                    end
                    tile_uv_avg_row <= next_uv_avg_row;
                    tile_uv_valid16 <= next_uv_valid16;

                    pend_ddr_y_row  <= cfg_wr_ddr && end_of_tile_row;
                    pend_ddr_uv_row <= cfg_wr_ddr && end_of_tile_row && (loc_y[0] || (({1'b0, cur_dst_y} + 17'd1) >= {1'b0, cfg_dh}));

                    if (flush_onchip_now) begin
                        onchip_px_cnt   <= 3'd0;
                        onchip_wr_valid <= 1'b1;
                        onchip_wr_addr  <= (onchip_px_cnt == 3'd0)
                                         ? (cfg_dst_onchip + (24'(view_idx) * onchip_view_bytes)
                                            + (24'(cur_dst_y) * onchip_row_pitch)
                                            + (is_q88_dfmt ? {5'd0, cur_dst_x, 3'd0} : {6'd0, cur_dst_x, 2'd0}))
                                         : cur_onchip_wr_addr;
                        onchip_wr_data  <= next_onchip_beat;
                        state           <= PP_FLUSH_ONCHIP;
                    end else begin
                        if (cfg_wr_onchip) onchip_px_cnt <= onchip_px_cnt + 3'd1;
                        if (cfg_wr_ddr && end_of_tile_row) begin
                            packed_y         = pack_unaligned_ddr_write(dst_nv12_y_row_pa, next_y_row16, next_y_valid16);
                            ddr_wr_req_valid <= 1'b1;
                            ddr_wr_req_addr  <= {dst_nv12_y_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}};
                            ddr_wr_req_data  <= packed_y[AXI_DATA_W-1:0];
                            ddr_wr_req_strb  <= packed_y[2*AXI_DATA_W + AXI_STRB_W - 1 : 2*AXI_DATA_W];
                            wr_spill_addr_q  <= {dst_nv12_y_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}} + PA_W'(AXI_STRB_W);
                            wr_spill_data_q  <= packed_y[2*AXI_DATA_W-1 : AXI_DATA_W];
                            wr_spill_strb_q  <= packed_y[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            wr_has_spill_q   <= |packed_y[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            state            <= PP_FLUSH_DDR_Y;
                        end else begin
                            state <= PP_NEXT_PIXEL;
                        end
                    end
                end

                PP_FLUSH_ONCHIP: begin
                    if (onchip_wr_valid && onchip_wr_ready) begin : onchip_flushed
                        reg [2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 0] packed_y2;
                        onchip_wr_valid <= 1'b0;
                        onchip_beat_buf <= 256'd0;
                        if (pend_ddr_y_row) begin
                            packed_y2        = pack_unaligned_ddr_write(dst_nv12_y_row_pa, tile_y_row16, tile_y_valid16);
                            ddr_wr_req_valid <= 1'b1;
                            ddr_wr_req_addr  <= {dst_nv12_y_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}};
                            ddr_wr_req_data  <= packed_y2[AXI_DATA_W-1:0];
                            ddr_wr_req_strb  <= packed_y2[2*AXI_DATA_W + AXI_STRB_W - 1 : 2*AXI_DATA_W];
                            wr_spill_addr_q  <= {dst_nv12_y_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}} + PA_W'(AXI_STRB_W);
                            wr_spill_data_q  <= packed_y2[2*AXI_DATA_W-1 : AXI_DATA_W];
                            wr_spill_strb_q  <= packed_y2[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            wr_has_spill_q   <= |packed_y2[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            state            <= PP_FLUSH_DDR_Y;
                        end else begin
                            state <= PP_NEXT_PIXEL;
                        end
                    end
                end

                PP_FLUSH_DDR_Y: begin
                    if (ddr_wr_req_valid && ddr_wr_req_ready) begin : y_beat0_done
                        reg [2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 0] packed_uv;
                        ddr_wr_req_valid <= 1'b0;
                        if (wr_has_spill_q) begin
                            ddr_wr_req_valid <= 1'b1;
                            ddr_wr_req_addr  <= wr_spill_addr_q;
                            ddr_wr_req_data  <= wr_spill_data_q;
                            ddr_wr_req_strb  <= wr_spill_strb_q;
                            wr_has_spill_q   <= 1'b0;
                            state            <= PP_FLUSH_DDR_Y_SPILL;
                        end else begin
                            pend_ddr_y_row <= 1'b0;
                            tile_y_row16   <= 128'd0;
                            tile_y_valid16 <= 16'd0;
                            if (pend_ddr_uv_row) begin
                                packed_uv        = pack_unaligned_ddr_write(dst_nv12_uv_row_pa, tile_uv_avg_row, tile_uv_valid16);
                                ddr_wr_req_valid <= 1'b1;
                                ddr_wr_req_addr  <= {dst_nv12_uv_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}};
                                ddr_wr_req_data  <= packed_uv[AXI_DATA_W-1:0];
                                ddr_wr_req_strb  <= packed_uv[2*AXI_DATA_W + AXI_STRB_W - 1 : 2*AXI_DATA_W];
                                wr_spill_addr_q  <= {dst_nv12_uv_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}} + PA_W'(AXI_STRB_W);
                                wr_spill_data_q  <= packed_uv[2*AXI_DATA_W-1 : AXI_DATA_W];
                                wr_spill_strb_q  <= packed_uv[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                                wr_has_spill_q   <= |packed_uv[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                                state            <= PP_FLUSH_DDR_UV;
                            end else begin
                                state <= PP_NEXT_PIXEL;
                            end
                        end
                    end
                end

                PP_FLUSH_DDR_Y_SPILL: begin
                    if (ddr_wr_req_valid && ddr_wr_req_ready) begin : y_spill_done
                        reg [2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 0] packed_uv2;
                        ddr_wr_req_valid <= 1'b0;
                        pend_ddr_y_row   <= 1'b0;
                        tile_y_row16     <= 128'd0;
                        tile_y_valid16   <= 16'd0;
                        if (pend_ddr_uv_row) begin
                            packed_uv2       = pack_unaligned_ddr_write(dst_nv12_uv_row_pa, tile_uv_avg_row, tile_uv_valid16);
                            ddr_wr_req_valid <= 1'b1;
                            ddr_wr_req_addr  <= {dst_nv12_uv_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}};
                            ddr_wr_req_data  <= packed_uv2[AXI_DATA_W-1:0];
                            ddr_wr_req_strb  <= packed_uv2[2*AXI_DATA_W + AXI_STRB_W - 1 : 2*AXI_DATA_W];
                            wr_spill_addr_q  <= {dst_nv12_uv_row_pa[PA_W-1:BEAT_LSB], {BEAT_LSB{1'b0}}} + PA_W'(AXI_STRB_W);
                            wr_spill_data_q  <= packed_uv2[2*AXI_DATA_W-1 : AXI_DATA_W];
                            wr_spill_strb_q  <= packed_uv2[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            wr_has_spill_q   <= |packed_uv2[2*AXI_DATA_W + 2*AXI_STRB_W - 1 : 2*AXI_DATA_W + AXI_STRB_W];
                            state            <= PP_FLUSH_DDR_UV;
                        end else begin
                            state <= PP_NEXT_PIXEL;
                        end
                    end
                end

                PP_FLUSH_DDR_UV: begin
                    if (ddr_wr_req_valid && ddr_wr_req_ready) begin
                        ddr_wr_req_valid <= 1'b0;
                        if (wr_has_spill_q) begin
                            ddr_wr_req_valid <= 1'b1;
                            ddr_wr_req_addr  <= wr_spill_addr_q;
                            ddr_wr_req_data  <= wr_spill_data_q;
                            ddr_wr_req_strb  <= wr_spill_strb_q;
                            wr_has_spill_q   <= 1'b0;
                            state            <= PP_FLUSH_DDR_UV_SPILL;
                        end else begin
                            pend_ddr_uv_row <= 1'b0;
                            tile_uv_avg_row <= 128'd0;
                            tile_uv_valid16 <= 16'd0;
                            state           <= PP_NEXT_PIXEL;
                        end
                    end
                end

                PP_FLUSH_DDR_UV_SPILL: begin
                    if (ddr_wr_req_valid && ddr_wr_req_ready) begin
                        ddr_wr_req_valid <= 1'b0;
                        pend_ddr_uv_row  <= 1'b0;
                        tile_uv_avg_row  <= 128'd0;
                        tile_uv_valid16  <= 16'd0;
                        state            <= PP_NEXT_PIXEL;
                    end
                end

                PP_NEXT_PIXEL: begin
                    if ((loc_x < 5'd15) && (({1'b0, cur_dst_x} + 17'd1) < {1'b0, cfg_dw})) begin
                        loc_x <= loc_x + 5'd1;
                        state <= PP_RAY_SETUP;
                    end else begin
                        loc_x <= 5'd0;
                        if ((loc_y < 5'd15) && (({1'b0, cur_dst_y} + 17'd1) < {1'b0, cfg_dh})) begin
                            loc_y <= loc_y + 5'd1;
                            state <= PP_RAY_SETUP;
                        end else begin
                            loc_y <= 5'd0;
                            if (({1'b0, tile_x0} + 17'd16) < {1'b0, cfg_dw}) begin
                                tile_x0 <= tile_x0 + 16'd16;
                                state   <= PP_RAY_SETUP;
                            end else begin
                                tile_x0 <= 16'd0;
                                if (({1'b0, tile_y0} + 17'd16) < {1'b0, cfg_dh}) begin
                                    tile_y0 <= tile_y0 + 16'd16;
                                    state   <= PP_RAY_SETUP;
                                end else begin
                                    tile_y0 <= 16'd0;
                                    if (view_idx + 4'd1 < cfg_views) begin
                                        view_idx <= view_idx + 4'd1;
                                        state    <= PP_RAY_SETUP;
                                    end else begin
                                        out_crc32_sig <= ~out_crc32_sig;
                                        state         <= PP_DONE;
                                    end
                                end
                            end
                        end
                    end
                end

                PP_DONE: begin
                    busy_q     <= 1'b0;
                    done_valid <= 1'b1;
                    if (done_valid && done_ready) begin
                        done_valid <= 1'b0;
                        state      <= PP_IDLE;
                    end
                end

                default: state <= PP_IDLE;
            endcase
        end
    end
endmodule
`endif
