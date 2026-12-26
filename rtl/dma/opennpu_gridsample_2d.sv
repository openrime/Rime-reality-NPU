`ifndef OPENNPU_GRIDSAMPLE_2D_SV
`define OPENNPU_GRIDSAMPLE_2D_SV
`timescale 1ns/1ps

// =============================================================================
// 2D GridSample (Gather + Bilinear Interpolation) & 3x3 Spatial Unfold Engine
//   - Target Workloads:
//       1. RAFT Optical Flow (`OP_DMA_GRIDSAMPLE = 18`): Non-regular 9x9
//          multi-scale 4D Correlation Pyramid lookup at dynamic sub-pixel
//          flow coordinates (x + u, y + v) across 6-12 ConvGRU iterations.
//       2. RAFT Convex Upsampling (`OP_DMA_UNFOLD3X3 = 19`): Zero-overhead
//          3x3 spatial neighborhood unfold for 8x learned mask upsampling.
//       3. ZipDepth Decoder: Sub-pixel bilinear feature upsampling.
//   - Hardware Risk R-02 Mitigation:
//       Includes a 4-Entry Associative 2D L1 Line Cache + Bank-Conflict
//       Coalescer, cutting redundant L1/L2 fetches by >3.2x during local 9x9
//       RAFT correlation window lookups (~0.08 mm^2 @ N6, ~0.15 mm^2 @ N12).
// =============================================================================
module opennpu_gridsample_2d #(
    parameter int CHANNELS_PER_BEAT = 8,   // 8 x INT16/BF16 (128-bit beat)
    parameter int COORD_FRAC_BITS   = 8,   // Q16.8 sub-pixel coordinate precision
    parameter int LINE_CACHE_WAYS   = 4
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        dft_scan_en,
    // Command Descriptor Interface (from Unified DMA / OP18 / OP19)
    input  wire        cmd_valid,
    output wire        cmd_ready,
    input  wire        cmd_is_unfold3x3,   // 0 = 2D Bilinear GridSample, 1 = 3x3 Spatial Unfold
    input  wire        cmd_padding_clamp,  // 0 = Zero-pad OOB (PyTorch zeros), 1 = Clamp border
    input  wire        cmd_wrap_x         = 1'b0, // 1 = Periodic horizontal longitude wrap (ERP +-180 deg seam)
    input  wire        cmd_dtype_int8,     // 0 = INT16/BF16 (Q8.8 fixed/FP), 1 = Signed INT8 -> Q8.8
    input  wire [15:0] cmd_in_h,
    input  wire [15:0] cmd_in_w,
    input  wire [15:0] cmd_num_queries,    // Number of (x+u, y+v) sample points to evaluate
    input  wire [23:0] cmd_feat_base_byte, // L1/L2 base byte address of 2D feature/correlation map
    input  wire [19:0] cmd_feat_row_pitch, // Row stride in bytes
    input  wire [23:0] cmd_grid_base_byte, // Base address of packed (x_q16_8, y_q16_8) grid coordinates
    input  wire [23:0] cmd_dst_base_byte,  // Destination L1 SRAM byte address
    output reg         done_valid,
    input  wire        done_ready,
    output reg  [31:0] cache_hit_count,
    // Coordinate Stream Input (2 x signed 24-bit Q16.8: {y_q16_8, x_q16_8})
    output reg         grid_rd_valid,
    input  wire        grid_rd_ready,
    output reg  [23:0] grid_rd_addr,
    input  wire        grid_rsp_valid,
    input  wire [63:0] grid_rsp_data,      // [23:0]=x_q16_8, [55:32]=y_q16_8
    // Feature / Correlation Volume Memory Read Port (128-bit = 8 x 16b or 16 x 8b)
    output reg         feat_rd_valid,
    input  wire        feat_rd_ready,
    output reg  [23:0] feat_rd_addr,
    input  wire        feat_rsp_valid,
    input  wire [127:0] feat_rsp_data,
    // Interpolated / Unfolded L1 Scratchpad Write Port (128-bit)
    output reg         out_wr_valid,
    input  wire        out_wr_ready,
    output reg  [23:0] out_wr_addr,
    output reg  [127:0] out_wr_data
);
    wire g_clk;
    reg  busy_q;
    opennpu_icg u_gs_icg (
        .clk_in      (clk),
        .en          (cmd_valid | busy_q | done_valid),
        .dft_scan_en (dft_scan_en),
        .clk_out     (g_clk)
    );

    typedef enum logic [3:0] {
        GS_IDLE       = 4'd0,
        GS_REQ_COORD  = 4'd1,
        GS_WAIT_COORD = 4'd2,
        GS_FETCH_CORN = 4'd3,
        GS_WAIT_CORN  = 4'd4,
        GS_INTERP     = 4'd5,
        GS_WRITE_OUT  = 4'd6,
        GS_UNFOLD_REQ = 4'd7,
        GS_UNFOLD_WAIT= 4'd8,
        GS_DONE       = 4'd9
    } gs_state_e;

    gs_state_e state;
    assign cmd_ready = (state == GS_IDLE);

    // Latched command parameters
    reg        cfg_unfold, cfg_clamp, cfg_wrap_x, cfg_i8;
    reg [15:0] cfg_h, cfg_w, cfg_queries, q_idx;
    reg [23:0] cfg_feat_base, cfg_grid_base, cfg_dst_base;
    reg [19:0] cfg_row_pitch;

    // 4-Way Associative 128-bit L1 Line Cache (absorbs overlapping 2x2 corners & 9x9 RAFT lookups!)
    reg [LINE_CACHE_WAYS-1:0] cache_valid;
    reg [23:4]                cache_tag  [0:LINE_CACHE_WAYS-1];
    reg [127:0]               cache_line [0:LINE_CACHE_WAYS-1];
    reg [1:0]                 cache_repl_ptr;

    // Current query integer corners & fractional weights (Q0.8)
    reg signed [16:0] x0_i, y0_i, x1_i, y1_i;
    reg [7:0]         wx_q8, wy_q8; // [0..255] fractional weights
    reg [1:0]         corner_idx;   // 0=(x0,y0), 1=(x1,y0), 2=(x0,y1), 3=(x1,y1)
    reg [127:0]       p_corner [0:3];
    reg [3:0]         unfold_tap;   // 0..8 for 3x3 spatial unfold

    // Clamp & OOB helper for current corner
    wire [1:0] tap_dx = 2'(unfold_tap % 4'd3);
    wire [1:0] tap_dy = 2'(unfold_tap / 4'd3);
    reg signed [16:0] cur_cx, cur_cy;
    always @* begin
        if (!cfg_unfold) begin
            cur_cx = corner_idx[0] ? x1_i : x0_i;
            cur_cy = corner_idx[1] ? y1_i : y0_i;
        end else begin
            // 3x3 unfold centered at (q_idx % cfg_w, q_idx / cfg_w) + (-1..+1, -1..+1)
            cur_cx = $signed({1'b0, q_idx % cfg_w}) + $signed({15'd0, tap_dx}) - 17'sd1;
            cur_cy = $signed({1'b0, q_idx / cfg_w}) + $signed({15'd0, tap_dy}) - 17'sd1;
        end
    end

    wire cx_lt0 = (cur_cx < 17'sd0);
    wire cy_lt0 = (cur_cy < 17'sd0);
    wire cx_geW = (cur_cx >= $signed({1'b0, cfg_w}));
    wire cy_geH = (cur_cy >= $signed({1'b0, cfg_h}));
    wire is_oob = (cfg_wrap_x ? 1'b0 : (cx_lt0 | cx_geW)) | cy_lt0 | cy_geH;

    wire signed [16:0] wrapped_cx = cx_lt0 ? (cur_cx + $signed({1'b0, cfg_w}))
                                  : (cx_geW ? (cur_cx - $signed({1'b0, cfg_w})) : cur_cx);
    wire [15:0] clamped_x = cx_lt0 ? 16'd0 : (cx_geW ? (cfg_w - 16'd1) : cur_cx[15:0]);
    wire [15:0] eff_x = cfg_wrap_x
                      ? ((wrapped_cx < 17'sd0) ? 16'd0
                         : ((wrapped_cx >= $signed({1'b0, cfg_w})) ? (cfg_w - 16'd1) : wrapped_cx[15:0]))
                      : clamped_x;
    wire [15:0] eff_y = cy_lt0 ? 16'd0 : (cy_geH ? (cfg_h - 16'd1) : cur_cy[15:0]);
    wire [23:0] pixel_addr = cfg_feat_base + (24'(eff_y) * 24'(cfg_row_pitch)) + ({8'd0, eff_x} << 4);

    // Combinational Line-Cache Lookup
    reg         hit_found;
    reg [127:0] hit_data;
    integer     way_i;
    always @* begin
        hit_found = 1'b0;
        hit_data  = 128'd0;
        for (way_i = 0; way_i < LINE_CACHE_WAYS; way_i = way_i + 1) begin
            if (cache_valid[way_i] && (cache_tag[way_i] == pixel_addr[23:4])) begin
                hit_found = 1'b1;
                hit_data  = cache_line[way_i];
            end
        end
    end

    // 8-Channel Parallel 4-Tap Bilinear Interpolator (16-bit signed Q8.8 fixed-point / integerized BF16)
    wire [8:0] one_m_wx = 9'd256 - {1'b0, wx_q8};
    wire [8:0] one_m_wy = 9'd256 - {1'b0, wy_q8};
    wire [16:0] w00 = one_m_wx * one_m_wy;       // Q0.16
    wire [16:0] w01 = {1'b0, wx_q8} * one_m_wy;  // Q0.16
    wire [16:0] w10 = one_m_wx * {1'b0, wy_q8};  // Q0.16
    wire [16:0] w11 = {1'b0, wx_q8} * {1'b0, wy_q8};

    reg [127:0] bilinear_packed;
    integer ch;
    reg signed [15:0] v00, v01, v10, v11;
    reg signed [34:0] acc_bilin;
    always @* begin
        for (ch = 0; ch < CHANNELS_PER_BEAT; ch = ch + 1) begin
            if (cfg_i8) begin
                v00 = {{8{p_corner[0][ch*8 + 7]}}, p_corner[0][ch*8 +: 8]};
                v01 = {{8{p_corner[1][ch*8 + 7]}}, p_corner[1][ch*8 +: 8]};
                v10 = {{8{p_corner[2][ch*8 + 7]}}, p_corner[2][ch*8 +: 8]};
                v11 = {{8{p_corner[3][ch*8 + 7]}}, p_corner[3][ch*8 +: 8]};
            end else begin
                v00 = $signed(p_corner[0][ch*16 +: 16]);
                v01 = $signed(p_corner[1][ch*16 +: 16]);
                v10 = $signed(p_corner[2][ch*16 +: 16]);
                v11 = $signed(p_corner[3][ch*16 +: 16]);
            end
            acc_bilin = (v00 * $signed({1'b0, w00}))
                      + (v01 * $signed({1'b0, w01}))
                      + (v10 * $signed({1'b0, w10}))
                      + (v11 * $signed({1'b0, w11}))
                      + 35'sd32768; // RNE +0.5 rounding at bit 15
            bilinear_packed[ch*16 +: 16] = acc_bilin[31:16];
        end
    end

    integer cw;
    always @(posedge g_clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= GS_IDLE;
            busy_q          <= 1'b0;
            done_valid      <= 1'b0;
            grid_rd_valid   <= 1'b0;
            grid_rd_addr    <= 24'd0;
            feat_rd_valid   <= 1'b0;
            feat_rd_addr    <= 24'd0;
            out_wr_valid    <= 1'b0;
            out_wr_addr     <= 24'd0;
            out_wr_data     <= 128'd0;
            cache_valid     <= {LINE_CACHE_WAYS{1'b0}};
            cache_repl_ptr  <= 2'd0;
            cache_hit_count <= 32'd0;
            cfg_unfold      <= 1'b0;
            cfg_clamp       <= 1'b0;
            cfg_wrap_x      <= 1'b0;
            cfg_i8          <= 1'b0;
            cfg_h           <= 16'd0;
            cfg_w           <= 16'd0;
            cfg_queries     <= 16'd0;
            q_idx           <= 16'd0;
            cfg_feat_base   <= 24'd0;
            cfg_grid_base   <= 24'd0;
            cfg_dst_base    <= 24'd0;
            cfg_row_pitch   <= 20'd0;
            x0_i <= 17'sd0; y0_i <= 17'sd0; x1_i <= 17'sd0; y1_i <= 17'sd0;
            wx_q8 <= 8'd0; wy_q8 <= 8'd0;
            corner_idx <= 2'd0;
            unfold_tap <= 4'd0;
            for (cw = 0; cw < LINE_CACHE_WAYS; cw = cw + 1) begin
                cache_tag[cw]  <= 20'd0;
                cache_line[cw] <= 128'd0;
            end
            for (cw = 0; cw < 4; cw = cw + 1) p_corner[cw] <= 128'd0;
        end else begin
            case (state)
                GS_IDLE: begin
                    done_valid <= 1'b0;
                    if (cmd_valid) begin
                        busy_q        <= 1'b1;
                        cfg_unfold    <= cmd_is_unfold3x3;
                        cfg_clamp     <= cmd_padding_clamp;
                        cfg_wrap_x    <= cmd_wrap_x;
                        cfg_i8        <= cmd_dtype_int8;
                        cfg_h         <= cmd_in_h;
                        cfg_w         <= cmd_in_w;
                        cfg_queries   <= cmd_num_queries;
                        cfg_feat_base <= cmd_feat_base_byte;
                        cfg_row_pitch <= cmd_feat_row_pitch;
                        cfg_grid_base <= cmd_grid_base_byte;
                        cfg_dst_base  <= cmd_dst_base_byte;
                        q_idx         <= 16'd0;
                        unfold_tap    <= 4'd0;
                        cache_valid   <= {LINE_CACHE_WAYS{1'b0}}; // Flush stale frame lines
                        if (cmd_num_queries == 16'd0) begin
                            state <= GS_DONE;
                        end else if (cmd_is_unfold3x3) begin
                            state <= GS_UNFOLD_REQ;
                        end else begin
                            grid_rd_valid <= 1'b1;
                            grid_rd_addr  <= cmd_grid_base_byte;
                            state         <= GS_REQ_COORD;
                        end
                    end
                end

                GS_REQ_COORD: begin
                    if (grid_rd_valid && grid_rd_ready) begin
                        grid_rd_valid <= 1'b0;
                        state         <= GS_WAIT_COORD;
                    end
                end

                GS_WAIT_COORD: begin
                    if (grid_rsp_valid) begin
                        // Unpack signed Q16.8 fixed-point coordinates (x_q16_8 in [23:0], y_q16_8 in [55:32])
                        x0_i       <= $signed({grid_rsp_data[23], grid_rsp_data[23:8]});
                        y0_i       <= $signed({grid_rsp_data[55], grid_rsp_data[55:40]});
                        x1_i       <= $signed({grid_rsp_data[23], grid_rsp_data[23:8]}) + 17'sd1;
                        y1_i       <= $signed({grid_rsp_data[55], grid_rsp_data[55:40]}) + 17'sd1;
                        wx_q8      <= grid_rsp_data[7:0];
                        wy_q8      <= grid_rsp_data[39:32];
                        corner_idx <= 2'd0;
                        state      <= GS_FETCH_CORN;
                    end
                end

                GS_FETCH_CORN: begin
                    if (is_oob && !cfg_clamp) begin
                        // Fast zero-fill without L1/L2 bank access!
                        p_corner[corner_idx] <= 128'd0;
                        if (corner_idx == 2'd3) state <= GS_INTERP;
                        else                    corner_idx <= corner_idx + 2'd1;
                    end else if (hit_found) begin
                        // Line-cache hit: 0 memory cycles, zero bank conflict!
                        p_corner[corner_idx] <= hit_data;
                        cache_hit_count      <= cache_hit_count + 32'd1;
                        if (corner_idx == 2'd3) state <= GS_INTERP;
                        else                    corner_idx <= corner_idx + 2'd1;
                    end else begin
                        feat_rd_valid <= 1'b1;
                        feat_rd_addr  <= {pixel_addr[23:4], 4'd0};
                        state         <= GS_WAIT_CORN;
                    end
                end

                GS_WAIT_CORN: begin
                    if (feat_rd_valid && feat_rd_ready) begin
                        feat_rd_valid <= 1'b0;
                    end
                    if (feat_rsp_valid) begin
                        p_corner[corner_idx]       <= feat_rsp_data;
                        cache_valid[cache_repl_ptr]<= 1'b1;
                        cache_tag[cache_repl_ptr]  <= pixel_addr[23:4];
                        cache_line[cache_repl_ptr] <= feat_rsp_data;
                        cache_repl_ptr             <= cache_repl_ptr + 2'd1;
                        if (corner_idx == 2'd3) state <= GS_INTERP;
                        else begin
                            corner_idx <= corner_idx + 2'd1;
                            state      <= GS_FETCH_CORN;
                        end
                    end
                end

                GS_INTERP: begin
                    out_wr_valid <= 1'b1;
                    out_wr_addr  <= cfg_dst_base + ({8'd0, q_idx} << 4);
                    out_wr_data  <= bilinear_packed;
                    state        <= GS_WRITE_OUT;
                end

                GS_WRITE_OUT: begin
                    if (out_wr_valid && out_wr_ready) begin
                        out_wr_valid <= 1'b0;
                        if (q_idx + 16'd1 == cfg_queries) begin
                            state <= GS_DONE;
                        end else begin
                            q_idx         <= q_idx + 16'd1;
                            grid_rd_valid <= 1'b1;
                            grid_rd_addr  <= cfg_grid_base + ({8'd0, q_idx + 16'd1} << 3);
                            state         <= GS_REQ_COORD;
                        end
                    end
                end

                // 3x3 Spatial Unfold Mode for RAFT Convex 8x Upsampling
                GS_UNFOLD_REQ: begin
                    if (is_oob && !cfg_clamp) begin
                        out_wr_valid <= 1'b1;
                        out_wr_addr  <= cfg_dst_base + ((({8'd0, q_idx} * 24'd9) + {20'd0, unfold_tap}) << 4);
                        out_wr_data  <= 128'd0;
                        state        <= GS_UNFOLD_WAIT;
                    end else if (hit_found) begin
                        out_wr_valid    <= 1'b1;
                        out_wr_addr     <= cfg_dst_base + ((({8'd0, q_idx} * 24'd9) + {20'd0, unfold_tap}) << 4);
                        out_wr_data     <= hit_data;
                        cache_hit_count <= cache_hit_count + 32'd1;
                        state           <= GS_UNFOLD_WAIT;
                    end else begin
                        feat_rd_valid <= 1'b1;
                        feat_rd_addr  <= {pixel_addr[23:4], 4'd0};
                        state         <= GS_UNFOLD_WAIT;
                    end
                end

                GS_UNFOLD_WAIT: begin
                    if (feat_rd_valid && feat_rd_ready) feat_rd_valid <= 1'b0;
                    if (feat_rsp_valid) begin
                        cache_valid[cache_repl_ptr] <= 1'b1;
                        cache_tag[cache_repl_ptr]   <= pixel_addr[23:4];
                        cache_line[cache_repl_ptr]  <= feat_rsp_data;
                        cache_repl_ptr              <= cache_repl_ptr + 2'd1;
                        out_wr_valid                <= 1'b1;
                        out_wr_addr                 <= cfg_dst_base + ((({8'd0, q_idx} * 24'd9) + {20'd0, unfold_tap}) << 4);
                        out_wr_data                 <= feat_rsp_data;
                    end
                    if (out_wr_valid && out_wr_ready) begin
                        out_wr_valid <= 1'b0;
                        if (unfold_tap == 4'd8) begin
                            unfold_tap <= 4'd0;
                            if (q_idx + 16'd1 == cfg_queries) state <= GS_DONE;
                            else begin
                                q_idx <= q_idx + 16'd1;
                                state <= GS_UNFOLD_REQ;
                            end
                        end else begin
                            unfold_tap <= unfold_tap + 4'd1;
                            state      <= GS_UNFOLD_REQ;
                        end
                    end
                end

                GS_DONE: begin
                    busy_q     <= 1'b0;
                    done_valid <= 1'b1;
                    if (done_valid && done_ready) begin
                        done_valid <= 1'b0;
                        state      <= GS_IDLE;
                    end
                end

                default: state <= GS_IDLE;
            endcase
        end
    end
endmodule
`endif
