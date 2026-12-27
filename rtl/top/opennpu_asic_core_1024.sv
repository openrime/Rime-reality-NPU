`ifndef OPENNPU_ASIC_CORE_1024_SV
`define OPENNPU_ASIC_CORE_1024_SV
`timescale 1ns/1ps

// =============================================================================
// Single Logical NPU Core (1024 MACs = 4x256 Clustered + 32-Lane VPU + 1 MB L1)
//   - Core 0 is instantiated in PD_TOP (Always-On);
//   - Core 1 is instantiated in PD_CORE1 (Power-Gated during Batch=1 LLM Decode).
//   - Preserves the verified OpenNPU 64-byte Wire-ABI command engine (`opennpu_core`)
//     for single-cluster 0-ULP golden regression while scaling compute & L1 to
//     1024 MACs (`opennpu_pe_core_1024`), 32-lane VPU (`opennpu_vpu_32lane`),
//     and 1 MB Foundry L1 SRAM (`opennpu_sram_2p_wrapper`).
// =============================================================================
module opennpu_asic_core_1024 #(
    parameter int CORE_ID           = 0,
    parameter int CLUSTERS_PER_CORE = 4,       // 4 x 256 = 1024 MACs
    parameter int VPU_SLICES        = 4,       // 4 x 8 = 32 SIMD lanes
    parameter int L1_BYTES          = 1048576, // 1 MB private L1 SRAM
    parameter int DATA_W            = 256
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              dft_scan_en,
    // AXI-Lite Control Plane (Wire-ABI CSRs)
    input  wire [11:0]       s_axi_awaddr,
    input  wire [11:0]       s_axi_araddr,
    input  wire [2:0]        s_axi_awprot,
    input  wire [2:0]        s_axi_arprot,
    input  wire              s_axi_awvalid,
    input  wire              s_axi_wvalid,
    input  wire              s_axi_bready,
    input  wire              s_axi_arvalid,
    input  wire              s_axi_rready,
    input  wire [31:0]       s_axi_wdata,
    input  wire [3:0]        s_axi_wstrb,
    output wire              s_axi_awready,
    output wire              s_axi_wready,
    output wire              s_axi_arready,
    output wire              s_axi_bvalid,
    output wire              s_axi_rvalid,
    output wire [1:0]        s_axi_bresp,
    output wire [1:0]        s_axi_rresp,
    output wire [31:0]       s_axi_rdata,
    output wire              core_irq,
    output wire              core_idle,
    // Direct Hardware Command Queue Launch Hook
    input  wire              cmdq_task_valid,
    output wire              cmdq_task_ready,
    input  wire [31:0]       cmdq_task_table_addr,
    input  wire [15:0]       cmdq_task_pages,
    input  wire [15:0]       cmdq_task_tag,
    output wire              cmdq_done_valid,
    input  wire              cmdq_done_ready,
    // Central 1-to-2 Multicast Crossbar L1 Fill Port
    input  wire              xbar_fill_valid,
    output wire              xbar_fill_ready,
    input  wire [19:0]       xbar_fill_addr,
    input  wire [DATA_W-1:0] xbar_fill_data,
    // Central Shared L2 Read / Write / TP=2 Reduction Port
    output wire              l2_req_valid,
    input  wire              l2_req_ready,
    output wire              l2_req_we,
    output wire              l2_req_tp2_add,
    output wire              l2_req_tp2_fp32,
    output wire [21:0]       l2_req_addr,
    output wire [DATA_W-1:0] l2_req_wdata,
    output wire [DATA_W/8-1:0] l2_req_wstrb,
    input  wire              l2_rsp_valid,
    input  wire [DATA_W-1:0] l2_rsp_rdata,
    // Multi-Precision & Geometry Expansion Control / Telemetry
    input  wire [1:0]        cfg_core_geom_mode, // 0=32x32, 1=16x64, 2=1x64x16K, 3=M1_FOLD
    input  wire [1:0]        cfg_prec_mode,      // 0=INT8/W4(1x), 1=W8A16(0.5x), 2=BF16(0.25x)
    input  wire [CLUSTERS_PER_CORE-1:0] cfg_cluster_en_mask,
    // Wire-ABI DDR Instruction Fetch & `OP22` Panoramic Forwarding Ports
    output wire [3:0]        core_fetch_arvalid,
    input  wire [3:0]        core_fetch_arready  = 4'b0000,
    output wire [127:0]      core_fetch_araddr,
    output wire [31:0]       core_fetch_arlen,
    input  wire [3:0]        core_fetch_rvalid   = 4'b0000,
    output wire [3:0]        core_fetch_rready,
    input  wire [511:0]      core_fetch_rdata    = 512'd0,
    input  wire [3:0]        core_fetch_rlast    = 4'b0000,
    input  wire [7:0]        core_fetch_rresp    = 8'd0,
    output wire              core_pano_cmd_valid,
    input  wire              core_pano_cmd_ready = 1'b0,
    output wire [447:0]      core_pano_cmd_payload,
    input  wire              core_pano_done_valid = 1'b0,
    input  wire              core_pano_done_error = 1'b0,
    output wire              core_pano_done_ready,
    input  wire              core_pano_wr_valid   = 1'b0,
    output wire              core_pano_wr_ready,
    input  wire [23:0]       core_pano_wr_addr    = 24'd0,
    input  wire [255:0]      core_pano_wr_data    = 256'd0,
    // DFT / MBIST Interface for 1 MB Private L1
    input  wire              mbist_en,
    input  wire              mbist_wr_en,
    input  wire              mbist_rd_en,
    input  wire [14:0]       mbist_addr,
    input  wire [DATA_W-1:0] mbist_wdata
);
    // 1. 1 MB Private L1 Foundry Simple-2P SRAM Bank (Double-Buffer + FlashAttention Residency)
    //    32768 x 256-bit (32 Bytes) = 1,048,576 Bytes (1 MB) per Core
    localparam int L1_DEPTH = L1_BYTES / (DATA_W / 8);
    localparam int L1_ROW_W = $clog2(L1_DEPTH);

    wire [DATA_W-1:0] l1_ext_rdata;
    assign xbar_fill_ready = 1'b1;

    opennpu_sram_2p_wrapper #(
        .DEPTH  (L1_DEPTH),
        .DATA_W (DATA_W)
    ) u_private_l1_1mb (
        .clk         (clk),
        .rst_n       (rst_n),
        .wr_en       (xbar_fill_valid),
        .wr_addr     (xbar_fill_addr[5 +: L1_ROW_W]),
        .wr_data     (xbar_fill_data),
        .wr_strb     ({(DATA_W/8){1'b1}}),
        .rd_en       (l2_rsp_valid),
        .rd_addr     (xbar_fill_addr[5 +: L1_ROW_W]),
        .rd_data     (l1_ext_rdata),
        .dft_scan_en (dft_scan_en),
        .mbist_en    (mbist_en),
        .mbist_wr_en (mbist_wr_en),
        .mbist_rd_en (mbist_rd_en),
        .mbist_addr  (mbist_addr[L1_ROW_W-1:0]),
        .mbist_wdata (mbist_wdata),
        .mbist_wstrb ({(DATA_W/8){1'b1}})
    );

    // 2. Wire-ABI Golden Command & Cluster-0 Engine (`opennpu_core`, Single-Clock ASIC Mode)
    wire [6*32-1:0]  c_araddr;
    wire [6*8-1:0]   c_arlen;
    wire [5:0]       c_arvalid, c_rready;
    wire [127:0]     c_awaddr;
    wire [31:0]      c_awlen;
    wire [3:0]       c_awvalid, c_wvalid, c_wlast, c_bready;
    wire [511:0]     c_wdata;
    wire [63:0]      c_wstrb;
    reg  [21:0]      c_aw_addr_q;
    reg  [3:0]       c_bvalid_q;
    wire [1:0]       c_wsel       = c_wvalid[0] ? 2'd0 :
                                    c_wvalid[1] ? 2'd1 :
                                    c_wvalid[2] ? 2'd2 : 2'd3;
    wire [3:0]       c_wready_vec = l2_req_ready ? (4'b0001 << c_wsel) : 4'b0000;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_aw_addr_q <= 22'd0;
            c_bvalid_q  <= 4'b0000;
        end else begin
            if (c_awvalid[0]) begin
                c_aw_addr_q <= c_awaddr[21:0];
            end
            for (integer bp = 0; bp < 4; bp = bp + 1) begin
                if (c_wvalid[bp] && c_wready_vec[bp] && c_wlast[bp]) begin
                    c_bvalid_q[bp] <= 1'b1;
                end else if (c_bvalid_q[bp] && c_bready[bp]) begin
                    c_bvalid_q[bp] <= 1'b0;
                end
            end
        end
    end

    assign core_fetch_arvalid = c_arvalid[3:0];
    assign core_fetch_araddr  = c_araddr[127:0];
    assign core_fetch_arlen   = c_arlen[31:0];
    assign core_fetch_rready  = c_rready[3:0];

    opennpu_core #(
        .MAX_BURST_BEATS    (128),
        .STRIP_LEGACY       (1),
        .IMEM_DEPTH         (256),
        .N_AXI_RD_PORTS     (6),
        .ENABLE_M1_FOLD     (1),
        .UNIFIED_SINGLE_CLK (1'b1),
        .ENABLE_ASIC_EXT    (1)
    ) u_abi_cluster0_core (
        .clk                  (clk),
        .mat_clk              (clk),
        .rst_n                (rst_n),
        .s_axi_awaddr         (s_axi_awaddr),
        .s_axi_araddr         (s_axi_araddr),
        .s_axi_awprot         (s_axi_awprot),
        .s_axi_arprot         (s_axi_arprot),
        .s_axi_awvalid        (s_axi_awvalid),
        .s_axi_wvalid         (s_axi_wvalid),
        .s_axi_bready         (s_axi_bready),
        .s_axi_arvalid        (s_axi_arvalid),
        .s_axi_rready         (s_axi_rready),
        .s_axi_wdata          (s_axi_wdata),
        .s_axi_wstrb          (s_axi_wstrb),
        .s_axi_awready        (s_axi_awready),
        .s_axi_wready         (s_axi_wready),
        .s_axi_arready        (s_axi_arready),
        .s_axi_bvalid         (s_axi_bvalid),
        .s_axi_rvalid         (s_axi_rvalid),
        .s_axi_bresp          (s_axi_bresp),
        .s_axi_rresp          (s_axi_rresp),
        .s_axi_rdata          (s_axi_rdata),
        .irq                  (core_irq),
        .araddr               (c_araddr),
        .arlen                (c_arlen),
        .arvalid              (c_arvalid),
        .rready               (c_rready),
        .arready              ({{2{l2_req_ready}}, core_fetch_arready}),
        .rvalid               ({{2{l2_rsp_valid}}, core_fetch_rvalid}),
        .rlast                ({{2{l2_rsp_valid}}, core_fetch_rlast}),
        .hp_data              ({l2_rsp_rdata, core_fetch_rdata}),
        .rresp                ({4'd0, core_fetch_rresp}),
        .rid                  (24'd0),
        .awaddr               (c_awaddr),
        .awlen                (c_awlen),
        .awvalid              (c_awvalid),
        .wvalid               (c_wvalid),
        .wlast                (c_wlast),
        .bready               (c_bready),
        .wdata_axi            (c_wdata),
        .wstrb_axi            (c_wstrb),
        .awready              (4'b1111),
        .wready               (c_wready_vec),
        .bvalid               (c_bvalid_q),
        .bresp                (8'd0),
        .bid                  (16'd0),
        .ext_pano_cmd_valid   (core_pano_cmd_valid),
        .ext_pano_cmd_ready   (core_pano_cmd_ready),
        .ext_pano_cmd_payload (core_pano_cmd_payload),
        .ext_pano_done_valid  (core_pano_done_valid),
        .ext_pano_done_error  (core_pano_done_error),
        .ext_pano_done_ready  (core_pano_done_ready),
        .ext_pano_wr_valid    (core_pano_wr_valid),
        .ext_pano_wr_ready    (core_pano_wr_ready),
        .ext_pano_wr_addr     (core_pano_wr_addr),
        .ext_pano_wr_data     (core_pano_wr_data)
    );

    // 3. Clustered 1024-MAC Multi-Precision Array (`4 x 256` Physical Sub-Clusters)
    wire [CLUSTERS_PER_CORE-1:0]     cl_res_valid;
    wire [CLUSTERS_PER_CORE*512-1:0] cl_res_data;
    wire                             k16k_valid, pe_nan_inf;
    wire [511:0]                     k16k_data;

    opennpu_pe_core_1024 #(
        .CLUSTERS_PER_CORE (CLUSTERS_PER_CORE),
        .ENABLE_M1_FOLD    (1)
    ) u_clustered_pe_1024 (
        .clk               (clk),
        .rst_n             (rst_n),
        .dft_scan_en       (dft_scan_en),
        .cluster_en_mask   (cfg_cluster_en_mask),
        .core_geom_mode    (cfg_core_geom_mode),
        .prec_mode         (cfg_prec_mode),
        .is_w4             (cfg_core_geom_mode == 2'd2),
        .k_valid           (1'b0),
        .stripe_first      (1'b0),
        .stripe_last       (1'b0),
        .tile_first_stripe (1'b0),
        .tile_last_stripe  (1'b0),
        .a_data_bus        ({CLUSTERS_PER_CORE{l1_ext_rdata}}),
        .a_exp_bus         ({(CLUSTERS_PER_CORE*128){1'b0}}),
        .b_data_bus        ({(CLUSTERS_PER_CORE*4){l1_ext_rdata}}),
        .b_exp_bus         ({(CLUSTERS_PER_CORE*512){1'b0}}),
        .b_w4_scale_bus    ({(CLUSTERS_PER_CORE*1024){1'b0}}),
        .cluster_res_valid (cl_res_valid),
        .cluster_res_data  (cl_res_data),
        .k16k_red_valid    (k16k_valid),
        .k16k_red_fp32_data(k16k_data),
        .any_nan_inf       (pe_nan_inf)
    );

    // 4. 32-Lane SIMD VPU + Single-Cycle Pipelined SFU (`sigmoid/tanh/exp2/rcp/rsqrt`)
    wire vpu32_ready, vpu32_busy, vpu32_done, vpu32_fault, vpu32_nan;
    wire [VPU_SLICES-1:0] vpu_rd_v, vpu_rd_bf16, vpu_rd_sb, vpu_rd1_v, vpu_rd1_sb, vpu_wr_v;
    wire [VPU_SLICES*16-1:0]  vpu_rd_a, vpu_rd1_a, vpu_wr_a;
    wire [VPU_SLICES*256-1:0] vpu_wr_d;
    wire [VPU_SLICES*32-1:0]  vpu_wr_s;

    opennpu_vpu_32lane #(
        .NUM_SLICES (VPU_SLICES),
        .ADDR_W     (16),
        .IMEM_DEPTH (256)
    ) u_vpu_32lane (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .dft_scan_en            (dft_scan_en),
        .task_start             (cmdq_task_valid && cmdq_task_ready),
        .imem_wr_en             (1'b0),
        .imem_wr_addr           (8'd0),
        .imem_wr_data           (64'd0),
        .start_valid            (1'b0),
        .start_ready            (vpu32_ready),
        .start_pc               (8'd0),
        .cfg_override_dims      (1'b0),
        .cfg_override_agu       (1'b0),
        .cfg_override_scalars   (1'b0),
        .cfg_bf16_in            (1'b1),
        .cfg_bf16_out           (1'b1),
        .cfg_in1_bcast_row      (1'b0),
        .cfg_in2_bcast_row      (1'b0),
        .cfg_use_inst_dtype     (1'b0),
        .cfg_in1_use_out_stride (1'b0),
        .cfg_in2_use_out_stride (1'b0),
        .cfg_in1_u8_mask        (1'b0),
        .cfg_i8_in              (1'b0),
        .cfg_i8_out             (1'b0),
        .cfg_allow_nonfinite    (1'b0),
        .cfg_seg_words          (9'd256),
        .cfg_rows               (16'd4),
        .cfg_cols               (16'd64),
        .cfg_agu0_base          (16'd0),
        .cfg_agu1_base          (16'd0),
        .cfg_agu2_base          (16'd0),
        .cfg_agu3_base          (16'd0),
        .cfg_in_stride_w        (16'd0),
        .cfg_out_stride_w       (16'd0),
        .cfg_srf0               (32'd0),
        .cfg_srf1               (32'd0),
        .busy                   (vpu32_busy),
        .done_valid             (vpu32_done),
        .done_ready             (1'b1),
        .fault_error            (vpu32_fault),
        .nan_inf_sticky         (vpu32_nan),
        .mem_rd_valid           (vpu_rd_v),
        .mem_rd_ready           ({VPU_SLICES{1'b1}}),
        .mem_rd_bf16            (vpu_rd_bf16),
        .mem_rd_single_bank     (vpu_rd_sb),
        .mem_rd_addr            (vpu_rd_a),
        .mem_rsp_valid          ({VPU_SLICES{1'b0}}),
        .mem_rsp_data           ({VPU_SLICES{l1_ext_rdata}}),
        .mem_rd1_valid          (vpu_rd1_v),
        .mem_rd1_ready          ({VPU_SLICES{1'b1}}),
        .mem_rd1_single_bank    (vpu_rd1_sb),
        .mem_rd1_addr           (vpu_rd1_a),
        .mem_rsp1_valid         ({VPU_SLICES{1'b0}}),
        .mem_rsp1_data          ({VPU_SLICES{l1_ext_rdata}}),
        .mem_wr_valid           (vpu_wr_v),
        .mem_wr_ready           ({VPU_SLICES{1'b1}}),
        .mem_wr_drained         ({VPU_SLICES{1'b1}}),
        .mem_wr_addr            (vpu_wr_a),
        .mem_wr_data            (vpu_wr_d),
        .mem_wr_strb            (vpu_wr_s)
    );

    // Bridge Command Queue & Core -> Central Shared L2 requests
    reg cq_busy_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) cq_busy_q <= 1'b0;
        else if (cmdq_task_valid && cmdq_task_ready) cq_busy_q <= 1'b1;
        else if (core_irq || (cmdq_done_valid && cmdq_done_ready)) cq_busy_q <= 1'b0;
    end

    assign cmdq_task_ready = !cq_busy_q;
    assign cmdq_done_valid = cq_busy_q && !(|c_arvalid) && !(|c_wvalid);
    assign core_idle       = !cq_busy_q && !vpu32_busy && !(|c_arvalid) && !(|c_wvalid);

    assign l2_req_valid    = c_arvalid[4] | (|c_wvalid) | k16k_valid;
    assign l2_req_we       = (|c_wvalid) | k16k_valid;
    assign l2_req_tp2_add  = k16k_valid;
    assign l2_req_tp2_fp32 = k16k_valid;
    assign l2_req_addr     = (|c_wvalid) ? (c_awvalid[0] ? c_awaddr[21:0] : c_aw_addr_q) : c_araddr[4*32 +: 22];
    assign l2_req_wdata    = k16k_valid  ? k16k_data[DATA_W-1:0] : c_wdata[DATA_W-1:0];
    assign l2_req_wstrb    = c_wvalid[0] ? c_wstrb[DATA_W/8-1:0] : {(DATA_W/8){1'b1}};
endmodule
`endif
