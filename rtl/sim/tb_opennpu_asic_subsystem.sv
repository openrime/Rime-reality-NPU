`timescale 1ns/1ps

// =============================================================================
// Comprehensive Subsystem & Panoramic Projection (`OP22`) Verification Testbench
//   Verifies:
//     1. Scheme-3 RV32IMC + Lock-Free SQ/CQ Doorbell RAFT-Small autonomous loop
//     2. Exact 128-bit `OP22` descriptor decode (including non-4-aligned `18x2` NV12),
//        synchronous SRAM cache-hit timing on distinct alternating cache lines,
//        unaligned `[4:0]` byte-offset tightly-packed Dual-Plane NV12 DDR writeback,
//        and 3-cycle delayed AXI4 `B` write-response completion gating
//     3. True 4-sample `2x2` UV chroma box average (including odd columns!)
//     4. True Dual-Eye (`eye_pass = 0, 1`) stitching & complementary overlap blend
//     5. Calibrated 13-parameter `OmniRadtanPro` block + 64-bit `4096x2048` high-res
//        coordinate scaling without 32-bit numerator overflow
//     6. `16x16` Coarse Control-Mesh (`DoubleSphere` extensibility) + 4-tap `0.25`
//        sub-pixel bilinear interpolation + multi-tile `32x4` linear raster On-Chip
//        Shared L2 3-channel `NORM_Q88` output
//     7. Fail-closed CQE error reporting (`status = 2`) on unlowered extension lens
//        and AXI4 `BRESP = SLVERR`
//     8. 128-bit AXI (`AXI_DATA_W = 128`, `asic_1x256`) multi-beat refill & writeback
// =============================================================================
module tb_opennpu_asic_subsystem;
    reg clk;
    reg async_rst_n;

    initial begin
        clk = 1'b0;
        forever #0.5 clk = ~clk;
    end

    wire         core1_pwr_on, core1_iso_en;
    reg          cmdq_push_v, cmdq_en;
    wire         cmdq_push_r;
    reg  [127:0] cmdq_desc;
    reg          umq_sqe_v;
    wire         umq_sqe_r, umq_cqe_v;
    reg  [511:0] umq_sqe_d;
    wire [255:0] umq_cqe_d;

    wire [39:0]  m_araddr, m_awaddr;
    wire [7:0]   m_arlen, m_awlen;
    wire [2:0]   m_arsize, m_awsize;
    wire [1:0]   m_arburst, m_awburst;
    wire [3:0]   m_arid, m_awid;
    wire         m_arvalid, m_rready, m_awvalid, m_wlast, m_wvalid, m_bready;
    wire [255:0] m_wdata;
    wire [31:0]  m_wstrb;
    wire         npu_irq;

    wire         s_awready, s_wready, s_bvalid, s_arready, s_rvalid;
    wire [1:0]   s_bresp, s_rresp;
    wire [31:0]  s_rdata;
    reg  [11:0]  s_araddr;
    reg          s_arvalid;

    // -------------------------------------------------------------------------
    // Byte-Addressable Simulated 256 KB DDR Window + 3-Cycle Delayed AXI `B`
    //   Split into `sim_ddr_stim` (initial stimulus) and `sim_ddr_wr` (AXI writes)
    //   so every array has a single driver block (0% Verilator MULTIDRIVEN).
    // -------------------------------------------------------------------------
    reg  [7:0]   sim_ddr_stim [0:262143];
    reg  [7:0]   sim_ddr_wr   [0:262143];
    reg          sim_ddr_wr_v [0:262143];
    reg          sim_rvalid;
    reg  [39:0]  sim_rd_addr;
    reg  [7:0]   sim_rd_rem;
    reg  [255:0] sim_rdata;

    reg          sim_aw_seen;
    reg  [39:0]  sim_aw_addr;
    reg  [2:0]   sim_b_delay;
    reg          sim_bvalid;
    reg  [1:0]   sim_bresp;
    reg          inject_bresp_slverr;

    function automatic [7:0] read_sim_ddr(input [17:0] a);
        begin
            read_sim_ddr = sim_ddr_wr_v[a] ? sim_ddr_wr[a] : sim_ddr_stim[a];
        end
    endfunction

    always @(posedge clk or negedge async_rst_n) begin
        if (!async_rst_n) begin
            sim_rvalid  <= 1'b0;
            sim_rd_addr <= 40'd0;
            sim_rd_rem  <= 8'd0;
            sim_rdata   <= 256'd0;
            sim_aw_seen <= 1'b0;
            sim_aw_addr <= 40'd0;
            sim_b_delay <= 3'd0;
            sim_bvalid  <= 1'b0;
            sim_bresp   <= 2'b00;
            for (integer k = 0; k < 262144; k = k + 1) begin
                sim_ddr_wr[k]   <= 8'd0;
                sim_ddr_wr_v[k] <= 1'b0;
            end
        end else begin
            // Registered AXI4 Read Channel
            if (!sim_rvalid && m_arvalid) begin
                sim_rvalid  <= 1'b1;
                sim_rd_addr <= m_araddr;
                sim_rd_rem  <= m_arlen;
                for (integer k = 0; k < 32; k = k + 1) begin
                    sim_rdata[k*8 +: 8] <= read_sim_ddr((m_araddr[17:0] + 18'(k)) & 18'h3FFFF);
                end
            end else if (sim_rvalid && m_rready) begin
                if (sim_rd_rem == 8'd0) begin
                    sim_rvalid <= 1'b0;
                end else begin
                    sim_rd_addr <= sim_rd_addr + 40'd32;
                    sim_rd_rem  <= sim_rd_rem - 8'd1;
                    for (integer k = 0; k < 32; k = k + 1) begin
                        sim_rdata[k*8 +: 8] <= read_sim_ddr((sim_rd_addr[17:0] + 18'd32 + 18'(k)) & 18'h3FFFF);
                    end
                end
            end

            // Registered AXI4 Write Channel with deliberate 3-cycle delayed `B` response!
            if (m_awvalid && !sim_aw_seen && (sim_b_delay == 3'd0) && !sim_bvalid) begin
                sim_aw_addr <= m_awaddr;
                if (m_wvalid) begin
                    for (integer k = 0; k < 32; k = k + 1) begin
                        if (m_wstrb[k]) begin
                            sim_ddr_wr[(m_awaddr[17:0] + 18'(k)) & 18'h3FFFF]   <= m_wdata[k*8 +: 8];
                            sim_ddr_wr_v[(m_awaddr[17:0] + 18'(k)) & 18'h3FFFF] <= 1'b1;
                        end
                    end
                    sim_b_delay <= 3'd3;
                end else begin
                    sim_aw_seen <= 1'b1;
                end
            end else if (sim_aw_seen && m_wvalid) begin
                for (integer k = 0; k < 32; k = k + 1) begin
                    if (m_wstrb[k]) begin
                        sim_ddr_wr[(sim_aw_addr[17:0] + 18'(k)) & 18'h3FFFF]   <= m_wdata[k*8 +: 8];
                        sim_ddr_wr_v[(sim_aw_addr[17:0] + 18'(k)) & 18'h3FFFF] <= 1'b1;
                    end
                end
                sim_aw_seen <= 1'b0;
                sim_b_delay <= 3'd3;
            end

            if (sim_b_delay != 3'd0) begin
                sim_b_delay <= sim_b_delay - 3'd1;
                if (sim_b_delay == 3'd1) begin
                    sim_bvalid <= 1'b1;
                    sim_bresp  <= inject_bresp_slverr ? 2'b10 : 2'b00;
                end
            end else if (sim_bvalid && m_bready) begin
                sim_bvalid <= 1'b0;
                sim_bresp  <= 2'b00;
            end
        end
    end

    wire sim_arready = !sim_rvalid;
    wire sim_awready = !sim_aw_seen && (sim_b_delay == 3'd0) && !sim_bvalid;
    wire sim_wready  = (m_awvalid && sim_awready) || sim_aw_seen;

    rrnpu_subsystem_top #(
        .NUM_CORES         (2),
        .CLUSTERS_PER_CORE (4),
        .VPU_SLICES        (4),
        .L1_BYTES_PER_CORE (1048576),
        .L2_SHARED_BYTES   (4194304),
        .AXI_DATA_W        (256),
        .PA_W              (40)
    ) dut (
        .clk                  (clk),
        .async_rst_n          (async_rst_n),
        .dft_scan_mode        (1'b0),
        .dft_scan_en          (1'b0),
        .dft_scan_rst_n       (1'b1),
        .core1_pwr_switch_ack (core1_pwr_on),
        .core1_pwr_switch_on  (core1_pwr_on),
        .core1_iso_clamp_en   (core1_iso_en),
        .s_axi_awaddr         (12'd0),
        .s_axi_awprot         (3'd0),
        .s_axi_awvalid        (1'b0),
        .s_axi_awready        (s_awready),
        .s_axi_wdata          (32'd0),
        .s_axi_wstrb          (4'd0),
        .s_axi_wvalid         (1'b0),
        .s_axi_wready         (s_wready),
        .s_axi_bresp          (s_bresp),
        .s_axi_bvalid         (s_bvalid),
        .s_axi_bready         (1'b1),
        .s_axi_araddr         (s_araddr),
        .s_axi_arprot         (3'd0),
        .s_axi_arvalid        (s_arvalid),
        .s_axi_arready        (s_arready),
        .s_axi_rdata          (s_rdata),
        .s_axi_rresp          (s_rresp),
        .s_axi_rvalid         (s_rvalid),
        .s_axi_rready         (1'b1),
        .cmdq_push_valid      (cmdq_push_v),
        .cmdq_push_ready      (cmdq_push_r),
        .cmdq_push_desc       (cmdq_desc),
        .cmdq_enable          (cmdq_en),
        .umq_sqe_valid        (umq_sqe_v),
        .umq_sqe_ready        (umq_sqe_r),
        .umq_sqe_data         (umq_sqe_d),
        .isp_frame_trig       (1'b0),
        .isp_preset_sqe       (512'd0),
        .umq_cqe_valid        (umq_cqe_v),
        .umq_cqe_ready        (1'b1),
        .umq_cqe_data         (umq_cqe_d),
        .cfg_core_geom_mode   (2'd0),
        .cfg_prec_mode        (2'd0),
        .m_axi_araddr         (m_araddr),
        .m_axi_arlen          (m_arlen),
        .m_axi_arsize         (m_arsize),
        .m_axi_arburst        (m_arburst),
        .m_axi_arid           (m_arid),
        .m_axi_arvalid        (m_arvalid),
        .m_axi_arready        (sim_arready),
        .m_axi_rdata          (sim_rdata),
        .m_axi_rresp          (2'b00),
        .m_axi_rlast          (sim_rd_rem == 8'd0),
        .m_axi_rvalid         (sim_rvalid),
        .m_axi_rready         (m_rready),
        .m_axi_awaddr         (m_awaddr),
        .m_axi_awlen          (m_awlen),
        .m_axi_awsize         (m_awsize),
        .m_axi_awburst        (m_awburst),
        .m_axi_awid           (m_awid),
        .m_axi_awvalid        (m_awvalid),
        .m_axi_awready        (sim_awready),
        .m_axi_wdata          (m_wdata),
        .m_axi_wstrb          (m_wstrb),
        .m_axi_wlast          (m_wlast),
        .m_axi_wvalid         (m_wvalid),
        .m_axi_wready         (sim_wready),
        .m_axi_bresp          (sim_bresp),
        .m_axi_bvalid         (sim_bvalid),
        .m_axi_bready         (m_bready),
        .mbist_en             (1'b0),
        .mbist_we             (1'b0),
        .mbist_addr           (22'd0),
        .mbist_wdata          (256'd0),
        .repair_fuse_cfg      (8'd0),
        .npu_irq              (npu_irq)
    );

    // Passive On-Chip Shared L2 Write Spy (single clocked writer, reset on `!async_rst_n`)
    reg [7:0] spy_l2 [0:16383];
    always @(posedge clk or negedge async_rst_n) begin
        if (!async_rst_n) begin
            for (integer k = 0; k < 16384; k = k + 1) begin
                spy_l2[k] <= 8'd0;
            end
        end else if (dut.u_opennpu_subsystem_core.l2_dma_v &&
                     dut.u_opennpu_subsystem_core.l2_dma_r &&
                     dut.u_opennpu_subsystem_core.l2_dma_we) begin
            for (integer k = 0; k < 32; k = k + 1) begin
                spy_l2[(dut.u_opennpu_subsystem_core.l2_dma_a[13:0] + 14'(k)) & 14'h3FFF] <=
                    dut.u_opennpu_subsystem_core.l2_dma_wd[k*8 +: 8];
            end
        end
    end

    // -------------------------------------------------------------------------
    // Companion 128-Bit AXI (`AXI_DATA_W = 128`, `asic_1x256` profile) Unit Instance
    // -------------------------------------------------------------------------
    reg          p128_cmd_v;
    wire         p128_cmd_r, p128_done_v, p128_fault;
    wire [31:0]  p128_crc, p128_hits;
    wire         p128_rd_v, p128_wr_v, p128_oc_v;
    wire [39:0]  p128_rd_a, p128_wr_a;
    wire [127:0] p128_wr_d;
    wire [15:0]  p128_wr_s;
    wire [23:0]  p128_oc_a;
    wire [255:0] p128_oc_d;
    wire signed [15:0] p128_rx, p128_ry, p128_rz;
    reg  [7:0]   sim_ddr128_stim [0:4095];
    reg  [7:0]   sim_ddr128_wr   [0:4095];
    reg          sim_ddr128_wr_v [0:4095];
    reg          p128_rsp_v;
    reg  [127:0] p128_rsp_d;

    function automatic [7:0] read_sim_ddr128(input [11:0] a);
        begin
            read_sim_ddr128 = sim_ddr128_wr_v[a] ? sim_ddr128_wr[a] : sim_ddr128_stim[a];
        end
    endfunction

    always @(posedge clk or negedge async_rst_n) begin
        if (!async_rst_n) begin
            p128_rsp_v <= 1'b0;
            p128_rsp_d <= 128'd0;
            for (integer k = 0; k < 4096; k = k + 1) begin
                sim_ddr128_wr[k]   <= 8'd0;
                sim_ddr128_wr_v[k] <= 1'b0;
            end
        end else begin
            p128_rsp_v <= p128_rd_v;
            if (p128_rd_v) begin
                for (integer k = 0; k < 16; k = k + 1) begin
                    p128_rsp_d[k*8 +: 8] <= read_sim_ddr128((p128_rd_a[11:0] + 12'(k)) & 12'hFFF);
                end
            end
            if (p128_wr_v) begin
                for (integer k = 0; k < 16; k = k + 1) begin
                    if (p128_wr_s[k]) begin
                        sim_ddr128_wr[(p128_wr_a[11:0] + 12'(k)) & 12'hFFF]   <= p128_wr_d[k*8 +: 8];
                        sim_ddr128_wr_v[(p128_wr_a[11:0] + 12'(k)) & 12'hFFF] <= 1'b1;
                    end
                end
            end
        end
    end

    opennpu_pano_proj_2d #(
        .PA_W       (40),
        .AXI_DATA_W (128)
    ) u_pano_axi128_dut (
        .clk                 (clk),
        .rst_n               (async_rst_n),
        .dft_scan_en         (1'b0),
        .cmd_valid           (p128_cmd_v),
        .cmd_ready           (p128_cmd_r),
        .cmd_target_model    (3'd0),
        .cmd_lens_model      (3'd0),
        .cmd_src_fmt         (3'd0),
        .cmd_dst_fmt         (3'd0),
        .cmd_dual_eye        (1'b0),
        .cmd_wrap_x          (1'b1),
        .cmd_write_onchip    (1'b0),
        .cmd_write_ddr       (1'b1),
        .cmd_num_views       (4'd1),
        .cmd_src_h           (16'd4),
        .cmd_src_w           (16'd36),
        .cmd_src_pitch       (20'd36),
        .cmd_dst_h           (16'd2),
        .cmd_dst_w           (16'd18),
        .cmd_dst_pitch       (20'd0),
        .cmd_src_base_pa     (40'h00_0000_0100),
        .cmd_dst_ddr_pa      (40'h00_0000_0800),
        .cmd_calib_pa        (40'd0),
        .cmd_dst_onchip_addr (24'd0),
        .cmd_imu_qw_q14      (16'sd16384),
        .cmd_imu_qx_q14      (16'sd0),
        .cmd_imu_qy_q14      (16'sd0),
        .cmd_imu_qz_q14      (16'sd0),
        .cmd_sphere_dist_q14 (16'sd8192),
        .ext_lens_en         (1'b0),
        .ext_ray_x_q14       (p128_rx),
        .ext_ray_y_q14       (p128_ry),
        .ext_ray_z_q14       (p128_rz),
        .ext_u_q16_8         (24'sd0),
        .ext_v_q16_8         (24'sd0),
        .ext_uv_valid        (1'b0),
        .done_valid          (p128_done_v),
        .done_ready          (1'b1),
        .out_crc32_sig       (p128_crc),
        .tile_cache_hits     (p128_hits),
        .ext_model_fault     (p128_fault),
        .ddr_rd_req_valid    (p128_rd_v),
        .ddr_rd_req_ready    (1'b1),
        .ddr_rd_req_addr     (p128_rd_a),
        .ddr_rd_rsp_valid    (p128_rsp_v),
        .ddr_rd_rsp_data     (p128_rsp_d),
        .ddr_wr_req_valid    (p128_wr_v),
        .ddr_wr_req_ready    (1'b1),
        .ddr_wr_req_addr     (p128_wr_a),
        .ddr_wr_req_data     (p128_wr_d),
        .ddr_wr_req_strb     (p128_wr_s),
        .onchip_wr_valid     (p128_oc_v),
        .onchip_wr_ready     (1'b1),
        .onchip_wr_addr      (p128_oc_a),
        .onchip_wr_data      (p128_oc_d),
        .mbist_en            (1'b0),
        .mbist_we            (1'b0),
        .mbist_addr          (9'd0),
        .mbist_wdata         (256'd0),
        .repair_fuse_cfg     (8'd0)
    );

    task automatic submit_sqe_and_wait_cqe(
        input  [511:0] sqe_in,
        input  [15:0]  exp_tag,
        input  [7:0]   exp_status,
        output [255:0] cqe_out
    );
        integer wc;
        begin
            @(posedge clk);
            umq_sqe_v <= 1'b1;
            umq_sqe_d <= sqe_in;
            while (!umq_sqe_r) @(posedge clk);
            @(posedge clk);
            umq_sqe_v <= 1'b0;

            wc = 0;
            while ((umq_cqe_v !== 1'b1) && (wc < 400000)) begin
                @(posedge clk);
                wc = wc + 1;
            end
            if (umq_cqe_v !== 1'b1) begin
                $fatal(1, "[FAIL] Timeout waiting for CQE tag=0x%04x!", exp_tag);
            end
            // Verify ALL delayed AXI4 `B` responses drained BEFORE CQE fired!
            if ((sim_b_delay != 3'd0) || sim_bvalid ||
                (dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.wr_b_outstanding != 8'd0)) begin
                $fatal(1, "[FAIL] CQE fired while AXI4 B write response was still in-flight!");
            end
            cqe_out = umq_cqe_d;
            if (cqe_out[15:0] !== exp_tag) begin
                $fatal(1, "[FAIL] CQE tag=0x%04x != expected 0x%04x!", cqe_out[15:0], exp_tag);
            end
            if (cqe_out[23:16] !== exp_status) begin
                $fatal(1, "[FAIL] CQE status=%0d != expected %0d (tag=0x%04x)!",
                       cqe_out[23:16], exp_status, exp_tag);
            end
            @(posedge clk);
        end
    endtask

    task automatic write_i32_sim_ddr(input [17:0] off, input integer val);
        begin
            sim_ddr_stim[off + 18'd0] = val[7:0];
            sim_ddr_stim[off + 18'd1] = val[15:8];
            sim_ddr_stim[off + 18'd2] = val[23:16];
            sim_ddr_stim[off + 18'd3] = val[31:24];
        end
    endtask

    integer idx, r_i, c_i;
    reg [255:0] cqe_got;

    initial begin
        async_rst_n         = 1'b0;
        cmdq_push_v         = 1'b0;
        cmdq_en             = 1'b1;
        cmdq_desc           = 128'd0;
        umq_sqe_v           = 1'b0;
        umq_sqe_d           = 512'd0;
        s_araddr            = 12'h014;
        s_arvalid           = 1'b0;
        inject_bresp_slverr = 1'b0;
        p128_cmd_v          = 1'b0;

        for (idx = 0; idx < 262144; idx = idx + 1) sim_ddr_stim[idx]    = 8'd0;
        for (idx = 0; idx < 4096;   idx = idx + 1) sim_ddr128_stim[idx] = 8'd0;

        repeat (8) @(posedge clk);
        async_rst_n = 1'b1;
        repeat (8) @(posedge clk);

        // =====================================================================
        // Test 1: RAFT-Small Autonomous RV32IMC + Lock-Free SQ/CQ Doorbell
        // =====================================================================
        submit_sqe_and_wait_cqe(
            {224'd0, 32'd0, 16'd0, 16'd1, 32'd2, 24'h004000, 8'd0, 32'h0010_0000,
             32'd0, 32'd0, 16'd4, 8'd1, 8'd0, 16'hBEEF, 8'd1, 8'd2},
            16'hBEEF, 8'd0, cqe_got
        );
        $display("[PASS] Test 1: Scheme-3 Autonomous RV32IMC + SQ/CQ Doorbell RAFT CQE tag=0xBEEF OK");

        // =====================================================================
        // Test 2: Exact 128-Bit OP22 Decode (`18x2` Tightly-Packed NV12!),
        //         Synchronous SRAM Cache-Hit Timing on Distinct Alternating Lines,
        //         and Delayed AXI4 `B` Write-Response Verification
        // =====================================================================
        // Source 64x8 NV12 at 0x01_0001_0000 (`off = 0x10000`):
        // Distinct luma ramp across two 32B cache lines (`x=0..31` line 0, `x=32..63` line 1)
        for (r_i = 0; r_i < 8; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 64; c_i = c_i + 1) begin
                sim_ddr_stim[18'h10000 + 18'(r_i * 64 + c_i)] = 8'(40 + c_i * 2 + r_i * 4);
            end
        end
        for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 32; c_i = c_i + 1) begin
                sim_ddr_stim[18'h10000 + 18'(8 * 64 + r_i * 64 + c_i * 2)]     = (c_i < 16) ? 8'd90  : 8'd170;
                sim_ddr_stim[18'h10000 + 18'(8 * 64 + r_i * 64 + c_i * 2 + 1)] = (c_i < 16) ? 8'd180 : 8'd100;
            end
        end
        // Pre-fill destination `18x2` NV12 region at 0x01_0002_0000 (`off = 0x20000`) with sentinel 0xA5
        for (idx = 0; idx < 128; idx = idx + 1) sim_ddr_stim[18'h20000 + 18'(idx)] = 8'hA5;

        // pano_cfg16: tgt=0(ERP), lens=0(ERP), sfmt=0(NV12_BT601), dfmt=1(NORM_INT8),
        //             dual_eye=0, wr_onchip=1, wr_ddr=1, wrap_x=1 => 16'hE200
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0},
             {16'd0,    16'd0},
             {16'd16384, 16'd8},
             {8'd0, 16'd64, 8'h01},
             32'h0002_0000,
             {12'd0, 4'd1, 16'd1},
             {16'd2, 16'd18},           // dst_h = 2, dst_w = 18 (non-multiple-of-4 tightly packed NV12!)
             {24'h001000, 8'h01},
             32'h0001_0000,
             32'd0, 32'd0,
             {16'hE200, 8'd0, 8'd0},
             {16'hCA02, 8'd0, 8'd4}},
            16'hCA02, 8'd0, cqe_got
        );

        if (dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cfg_dw !== 16'd18 ||
            dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cfg_dh !== 16'd2 ||
            dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cfg_src_pa !== 40'h01_0001_0000 ||
            dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cfg_dst_ddr_pa !== 40'h01_0002_0000) begin
            $fatal(1, "[FAIL] Test 2: Decoded OP22 geometry/addresses mismatch requested 18x2 SQE!");
        end
        if (dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.tile_cache_hits == 32'd0) begin
            $fatal(1, "[FAIL] Test 2: Expected non-zero tile_cache_hits!");
        end
        // Verify all 54 bytes of tightly-packed 18x2 NV12 (36B Y + 18B UV) were written, and byte [54] untouched!
        for (idx = 0; idx < 54; idx = idx + 1) begin
            if (!sim_ddr_wr_v[18'h20000 + 18'(idx)]) begin
                $fatal(1, "[FAIL] Test 2: 18x2 NV12 byte [%0d] was never written!", idx);
            end
        end
        if (sim_ddr_wr_v[18'h20000 + 18'd54] || (read_sim_ddr(18'h20000 + 18'd54) !== 8'hA5)) begin
            $fatal(1, "[FAIL] Test 2: 18x2 NV12 overrun at byte 54 (got 0x%02x)!", read_sim_ddr(18'h20000 + 18'd54));
        end
        // Verify distinct left vs right ERP ramp values (confirms synchronous SRAM cache hits read correct line!)
        if (read_sim_ddr(18'h20000 + 18'd1) >= read_sim_ddr(18'h20000 + 18'd16)) begin
            $fatal(1, "[FAIL] Test 2: 18x2 luma monotonic ramp corrupted (%0d >= %0d)!",
                   read_sim_ddr(18'h20000 + 18'd1), read_sim_ddr(18'h20000 + 18'd16));
        end
        $display("[PASS] Test 2: 128-bit OP22 Decode + 18x2 Unaligned Tightly-Packed NV12 (54B exact) + Delayed B-Resp OK");

        // =====================================================================
        // Test 3: True Dual-Eye Stitching & Complementary Seam Blend (`dual_eye=1`)
        // =====================================================================
        // Side-by-side 64x32 NV12 at 0x01_0001_2000 (`off = 0x12000`):
        // Front eye (cols 0..31): Y = 210, U = 128, V = 128
        // Rear  eye (cols 32..63): Y = 100, U = 128, V = 128
        for (r_i = 0; r_i < 32; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 64; c_i = c_i + 1) begin
                sim_ddr_stim[18'h12000 + 18'(r_i * 64 + c_i)] = (c_i < 32) ? 8'd210 : 8'd100;
            end
        end
        for (idx = 0; idx < 16 * 64; idx = idx + 1) begin
            sim_ddr_stim[18'h12000 + 18'(32 * 64 + idx)] = 8'd128;
        end
        // tgt=0(ERP), lens=1(Equidistant), sfmt=0, dfmt=0, dual_eye=1, wr_onchip=0, wr_ddr=1, wrap_x=1 => 16'hD008
        // Use dst_w=34, dst_h=8 so col x=8 lands exactly on lon=-90 deg (`(2*8+1)/34 = 0.5 -> z = 0` seam center!)
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0},
             {16'd0,    16'd0},
             {16'd16384, 16'd32},
             {8'd0, 16'd64, 8'h01},
             32'h0002_2000,
             {12'd0, 4'd1, 16'd1},
             {16'd8, 16'd34},
             {24'd0, 8'h01},
             32'h0001_2000,
             32'd0, 32'd0,
             {16'hD008, 8'd0, 8'd0},
             {16'hCA03, 8'd0, 8'd4}},
            16'hCA03, 8'd0, cqe_got
        );
        // Equator row y=4: col 17 (+Z front) ~ 210, col 0 (-Z rear) ~ 100 (NOT blacked out!), col 8 (-X seam z=0) ~ 155
        if (read_sim_ddr(18'h22000 + 18'(4 * 34 + 17)) < 8'd195) begin
            $fatal(1, "[FAIL] Test 3: Front hemisphere luma=%0d expected ~210!", read_sim_ddr(18'h22000 + 18'(4 * 34 + 17)));
        end
        if (read_sim_ddr(18'h22000 + 18'(4 * 34 + 0)) < 8'd85 || read_sim_ddr(18'h22000 + 18'(4 * 34 + 0)) > 8'd120) begin
            $fatal(1, "[FAIL] Test 3: Rear hemisphere luma=%0d expected ~100 from Eye 1!", read_sim_ddr(18'h22000 + 18'(4 * 34 + 0)));
        end
        if (read_sim_ddr(18'h22000 + 18'(4 * 34 + 8)) < 8'd130 || read_sim_ddr(18'h22000 + 18'(4 * 34 + 8)) > 8'd180) begin
            $fatal(1, "[FAIL] Test 3: Equatorial dual-eye seam luma=%0d expected blended ~155!", read_sim_ddr(18'h22000 + 18'(4 * 34 + 8)));
        end
        $display("[PASS] Test 3: Dual-Eye Two-Camera Stitching & Complementary Equatorial Seam Blend OK");

        // =====================================================================
        // Test 4: 13-Param `OmniRadtanPro` Calibration Block + 64-Bit `4096x2048` High-Res
        // =====================================================================
        // Write 64B Eye-0 calibration block at 0x01_0000_8000 (`off = 0x08000`)
        write_i32_sim_ddr(18'h08000, 16 * 256);   // fx = 16.0 (Q23.8)
        write_i32_sim_ddr(18'h08004, 16 * 256);   // fy = 16.0
        write_i32_sim_ddr(18'h08008, 3968);       // cx = 15.5
        write_i32_sim_ddr(18'h0800C, 3968);       // cy = 15.5
        write_i32_sim_ddr(18'h08010, 13926);      // xi = 0.85 (Q17.14)
        write_i32_sim_ddr(18'h08014, -819);       // k1 = -0.05
        write_i32_sim_ddr(18'h08018, 164);        // k2 = +0.01
        write_i32_sim_ddr(18'h0801C, -32);        // k3 = -0.002
        write_i32_sim_ddr(18'h08020, 16);         // k4 = +0.001
        write_i32_sim_ddr(18'h08024, 82);         // p1 = +0.005
        write_i32_sim_ddr(18'h08028, -82);        // p2 = -0.005
        write_i32_sim_ddr(18'h0802C, 64);         // s1 = +0.004
        write_i32_sim_ddr(18'h08030, -64);        // s2 = -0.004
        write_i32_sim_ddr(18'h08034, 0);          // eye_src_off = 0
        write_i32_sim_ddr(18'h08038, 16384);      // tan(fov/2) = 1.0
        write_i32_sim_ddr(18'h0803C, 8192);       // sphere_dist = 0.5

        // tgt=1(Pinhole), lens=6(OmniRadtanPro), sfmt=0, dfmt=0, wr_ddr=1 => 16'h4031
        submit_sqe_and_wait_cqe(
            {32'd0,
             {8'd0, 16'd0, 8'h01},      // w[14]: calib_pa[39:32] = 0x01
             32'h0000_8000,             // w[13]: calib_pa[31:0]  = 0x0000_8000
             {16'd8192, 16'd0},
             {16'd0,    16'd0},
             {16'd16384, 16'd32},
             {8'd0, 16'd32, 8'h01},
             32'h0002_3000,
             {12'd0, 4'd1, 16'd1},
             {16'd4, 16'd8},
             {24'd0, 8'h01},
             32'h0001_2000,
             32'd0, 32'd0,
             {16'h4031, 8'd0, 8'd0},
             {16'hCA04, 8'd0, 8'd4}},
            16'hCA04, 8'd0, cqe_got
        );
        if (dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cal_fx_q8[0] !== 32'sd4096 ||
            dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.cal_s1_q14[0] !== 32'sd64) begin
            $fatal(1, "[FAIL] Test 4: 13-param OmniRadtanPro calibration block was not loaded!");
        end

        // High-resolution 4096x2048 ERP source coordinate test (verifies 64-bit overflow-free numerator!)
        sim_ddr_stim[(18'h00000 + 18'(1024 * 4096 + 2047)) & 18'h3FFFF] = 8'd188;
        sim_ddr_stim[(18'h00000 + 18'(1024 * 4096 + 2048)) & 18'h3FFFF] = 8'd188;
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0},
             {16'd0,    16'd0},
             {16'd16384, 16'd2048},     // src_h = 2048
             {8'd0, 16'd4096, 8'h01},   // src_w = 4096
             32'h0002_3800,
             {12'd0, 4'd1, 16'd1},
             {16'd2, 16'd4},
             {24'd0, 8'h01},
             32'h0000_0000,
             32'd0, 32'd0,
             {16'hC000, 8'd0, 8'd0},
             {16'hCA05, 8'd0, 8'd4}},
            16'hCA05, 8'd0, cqe_got
        );
        if (dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.base_x0 < 17'sd3000) begin
            $fatal(1, "[FAIL] Test 4: High-res 4096x2048 last pixel base_x0=%0d overflowed (expected ~3583)!",
                   dut.u_opennpu_subsystem_core.u_unified_dma_gridsample.u_pano_proj_2d.base_x0);
        end
        $display("[PASS] Test 4: 13-Param OmniRadtanPro Calibration + 64-Bit 4096x2048 Overflow-Free Coordinates OK");

        // =====================================================================
        // Test 5: `16x16` Coarse Control-Mesh (`DoubleSphere` Extensibility) +
        //         4-Tap `0.25` Sub-Pixel Bilinear + True 4-Sample `2x2` UV Box Average +
        //         Multi-Tile `32x2` Raster On-Chip `NORM_Q88` 3-Channel Verification
        // =====================================================================
        // Source 16x4 NV12 at 0x01_0001_6000 (`off = 0x16000`):
        //   - Luma at x=0 is Y=36, x=1 is Y=196 (so u=0.25 -> 0.75*36 + 0.25*196 = 76!)
        //   - Luma at x=4 is Y=140 with U=50,V=128 (pair 2); x=6 is Y=140 with U=210,V=128 (pair 3)
        for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 16; c_i = c_i + 1) begin
                sim_ddr_stim[18'h16000 + 18'(r_i * 16 + c_i)] =
                    (c_i == 0) ? 8'd36 : ((c_i == 1) ? 8'd196 : 8'd140);
            end
        end
        for (r_i = 0; r_i < 2; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 8; c_i = c_i + 1) begin
                sim_ddr_stim[18'h16000 + 18'(64 + r_i * 16 + c_i * 2)]     = (c_i == 2) ? 8'd60 : ((c_i == 3) ? 8'd200 : 8'd128);
                sim_ddr_stim[18'h16000 + 18'(64 + r_i * 16 + c_i * 2 + 1)] = 8'd128;
            end
        end
        // Build 2048B 16x16 Q16.8 mesh at 0x01_0000_9000 (`off = 0x09000`):
        // Left half of mesh (`mx < 8`) -> u = 0.25 (`64` in Q16.8, tests 1/4 bilinear luma!)
        // Right half (`mx >= 8`): alternating even/odd mesh columns map to x=4 (`U=60`) and x=6 (`U=200`)
        for (r_i = 0; r_i < 16; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 16; c_i = c_i + 1) begin
                write_i32_sim_ddr(18'h09000 + 18'((r_i * 16 + c_i) * 8),
                                  (c_i < 8) ? 64 : ((c_i[0] == 1'b0) ? (4 * 256) : (6 * 256)));
                write_i32_sim_ddr(18'h09000 + 18'((r_i * 16 + c_i) * 8 + 4), 0);
            end
        end

        // tgt=3(COARSE_MESH), lens=2(EXT_SLOT/DoubleSphere), sfmt=0, dfmt=2(NORM_Q88 3-ch),
        // wr_onchip=1, wr_ddr=1 => 16'h6413; dst = 32x2 (2 horizontal 16x16 macro-tiles!)
        submit_sqe_and_wait_cqe(
            {32'd0,
             {8'd0, 16'd0, 8'h01},      // w[14]: calib_pa[39:32] = 0x01
             32'h0000_9000,             // w[13]: calib_pa[31:0]  = 0x0000_9000
             {16'd8192, 16'd0},
             {16'd0,    16'd0},
             {16'd16384, 16'd4},
             {8'd0, 16'd16, 8'h01},
             32'h0002_5000,
             {12'd0, 4'd1, 16'd1},
             {16'd2, 16'd32},           // dst_h = 2, dst_w = 32 (2 horizontal macro-tiles!)
             {24'h000200, 8'h01},       // L2 dst = 0x000200
             32'h0001_6000,
             32'd0, 32'd0,
             {16'h6413, 8'd0, 8'd0},
             {16'hCA06, 8'd0, 8'd4}},
            16'hCA06, 8'd0, cqe_got
        );

        // 1) Check 4-tap `0.25` bilinear interpolation at pixel (0,0): expected ~76 (NOT 36 or 196!)
        if (read_sim_ddr(18'h25000) < 8'd65 || read_sim_ddr(18'h25000) > 8'd88) begin
            $fatal(1, "[FAIL] Test 5: 0.25 bilinear luma=%0d expected ~76 (neither 36 nor 196)!", read_sim_ddr(18'h25000));
        end
        // 2) Check multi-tile linear raster L2 addressing & 3-channel NORM_Q88 (`8 B/px`):
        //    Row 0 has 32 pixels * 8 B/px = 256 bytes (`0x200..0x2FF`), Row 1 starts at `0x300`.
        //    Pixel (x=0, y=0) at `0x200`: R_q88 (`[1:0]`), G_q88 (`[3:2]`), B_q88 (`[5:4]`) must ALL be negative (~-1.2 in Q8.8)!
        if ($signed({spy_l2[14'h0205], spy_l2[14'h0204]}) >= 16'sd0) begin
            $fatal(1, "[FAIL] Test 5: NORM_Q88 Blue channel at 0x204=%0d was dropped or unnormalized!",
                   $signed({spy_l2[14'h0205], spy_l2[14'h0204]}));
        end
        //    Second horizontal macro-tile (`tile_x0 = 16`, `y = 0`) must land at `0x200 + 16*8 = 0x280` (brighter ~140 -> positive Q8.8!)
        if ($signed({spy_l2[14'h0281], spy_l2[14'h0280]}) <= $signed({spy_l2[14'h0201], spy_l2[14'h0200]})) begin
            $fatal(1, "[FAIL] Test 5: Multi-tile raster L2 address scrambled (tile1@0x280=%0d <= tile0@0x200=%0d)!",
                   $signed({spy_l2[14'h0281], spy_l2[14'h0280]}),
                   $signed({spy_l2[14'h0201], spy_l2[14'h0200]}));
        end
        // 3) Dedicated 4x horizontal downscale (`128x4 -> 32x2` ERP->ERP) proving 4-sample `2x2` UV box average!
        //    - Even dst col `x=16` maps to `u=65.5` (chroma pairs 32..33 -> U=48, V=128)
        //    - Odd  dst col `x=17` maps to `u=69.5` (chroma pairs 34..35 -> U=208, V=128)
        //    Even-only subsampling would emit U=48; true 4-sample 2x2 box average emits (48+208)/2 = 128!
        for (idx = 0; idx < 128 * 4; idx = idx + 1) begin
            sim_ddr_stim[18'h17000 + 18'(idx)] = 8'd128;
        end
        for (r_i = 0; r_i < 2; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 64; c_i = c_i + 1) begin
                sim_ddr_stim[18'h17000 + 18'(512 + r_i * 128 + c_i * 2)]     = (c_i <= 33) ? 8'd48 : 8'd208;
                sim_ddr_stim[18'h17000 + 18'(512 + r_i * 128 + c_i * 2 + 1)] = 8'd128;
            end
        end
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0}, {16'd0, 16'd0}, {16'd16384, 16'd4},
             {8'd0, 16'd128, 8'h01}, 32'h0002_5800, {12'd0, 4'd1, 16'd1},
             {16'd2, 16'd32}, {24'd0, 8'h01}, 32'h0001_7000, 32'd0, 32'd0,
             {16'hC000, 8'd0, 8'd0},
             {16'hCA6B, 8'd0, 8'd4}},
            16'hCA6B, 8'd0, cqe_got
        );
        // UV plane starts at 0x25800 + 32*2 = 0x25840; pair 8 (`x=16..17`) U byte is at +16 (`0x25850`)
        if (read_sim_ddr(18'h25840 + 18'd16) < 8'd110 || read_sim_ddr(18'h25840 + 18'd16) > 8'd146) begin
            $fatal(1, "[FAIL] Test 5: 2x2 UV box average U=%0d (expected ~128 from averaging 48 and 208)!",
                   read_sim_ddr(18'h25840 + 18'd16));
        end
        $display("[PASS] Test 5: 16x16 Coarse Mesh + 4-Tap 0.25 Bilinear + 2x2 UV Box Avg + Multi-Tile 3-Ch NORM_Q88 OK");

        // =====================================================================
        // Test 6: Fail-Closed Error Propagation (Unlowered Ext Lens & AXI SLVERR)
        // =====================================================================
        // 6a) Unlowered DoubleSphere (`lens=2`, `target=0 != COARSE_MESH`) -> status = 2!
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0}, {16'd0, 16'd0}, {16'd16384, 16'd16},
             {8'd0, 16'd16, 8'h01}, 32'h0002_6000, {12'd0, 4'd1, 16'd1},
             {16'd4, 16'd8}, {24'd0, 8'h01}, 32'h0001_0000, 32'd0, 32'd0,
             {16'h4010, 8'd0, 8'd0},
             {16'hCA07, 8'd0, 8'd4}},
            16'hCA07, 8'd2, cqe_got
        );

        // 6b) AXI4 `BRESP = SLVERR` injection -> status = 2!
        inject_bresp_slverr = 1'b1;
        submit_sqe_and_wait_cqe(
            {32'd0, 32'd0, 32'd0,
             {16'd8192, 16'd0}, {16'd0, 16'd0}, {16'd16384, 16'd8},
             {8'd0, 16'd64, 8'h01}, 32'h0002_6800, {12'd0, 4'd1, 16'd1},
             {16'd2, 16'd8}, {24'd0, 8'h01}, 32'h0001_0000, 32'd0, 32'd0,
             {16'h4000, 8'd0, 8'd0},
             {16'hCA08, 8'd0, 8'd4}},
            16'hCA08, 8'd2, cqe_got
        );
        inject_bresp_slverr = 1'b0;
        $display("[PASS] Test 6: Unlowered Extension Lens & AXI4 BRESP=SLVERR Fail-Closed CQE Status=2 OK");

        // =====================================================================
        // Test 7: 128-Bit AXI (`AXI_DATA_W = 128`, `asic_1x256`) `18x2` NV12 Check
        // =====================================================================
        // Source 36x4 NV12 at 0x100: monotonic luma ramp across both 16B halves of 32B cache line + neutral UV=128
        for (r_i = 0; r_i < 4; r_i = r_i + 1) begin
            for (c_i = 0; c_i < 36; c_i = c_i + 1) begin
                sim_ddr128_stim[12'h100 + 12'(r_i * 36 + c_i)] = 8'(32 + c_i * 4 + r_i * 2);
            end
        end
        for (idx = 0; idx < 72; idx = idx + 1) sim_ddr128_stim[12'h100 + 12'(144 + idx)] = 8'd128;
        for (idx = 0; idx < 80; idx = idx + 1) sim_ddr128_stim[12'h800 + 12'(idx)] = 8'h5A;
        @(posedge clk);
        p128_cmd_v <= 1'b1;
        while (!p128_cmd_r) @(posedge clk);
        @(posedge clk);
        p128_cmd_v <= 1'b0;

        begin : wait_p128
            integer w128;
            w128 = 0;
            while (!p128_done_v && (w128 < 50000)) begin
                @(posedge clk);
                w128 = w128 + 1;
            end
            if (!p128_done_v || p128_fault) begin
                $fatal(1, "[FAIL] Test 7: 128-bit AXI OP22 timeout or fault!");
            end
        end
        for (idx = 0; idx < 54; idx = idx + 1) begin
            if (!sim_ddr128_wr_v[12'h800 + 12'(idx)]) begin
                $fatal(1, "[FAIL] Test 7: 128-bit AXI 18x2 NV12 byte [%0d] unwritten!", idx);
            end
        end
        if (sim_ddr128_wr_v[12'h800 + 12'd54] || (read_sim_ddr128(12'h800 + 12'd54) !== 8'h5A)) begin
            $fatal(1, "[FAIL] Test 7: 128-bit AXI 18x2 NV12 overrun at byte 54!");
        end
        if (read_sim_ddr128(12'h800 + 12'd1) >= read_sim_ddr128(12'h800 + 12'd16)) begin
            $fatal(1, "[FAIL] Test 7: 128-bit AXI 2-beat cache line assembly ramp corrupted (%0d >= %0d)!",
                   read_sim_ddr128(12'h800 + 12'd1), read_sim_ddr128(12'h800 + 12'd16));
        end
        $display("[PASS] Test 7: 128-Bit AXI (asic_1x256) 2-Beat Cache Refill & 18x2 NV12 Writeback OK");

        $finish;
    end
endmodule
