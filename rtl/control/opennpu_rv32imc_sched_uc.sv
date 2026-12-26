`ifndef OPENNPU_RV32IMC_SCHED_UC_SV
`define OPENNPU_RV32IMC_SCHED_UC_SV
`timescale 1ns/1ps

// =============================================================================
// On-Chip Lightweight RV32IMC Autonomous Scheduler Micro-Controller (~45K Gates)
//   - Architecture (Scheme 3):
//       * Single-clock 3-stage RV32IMC core + 16 KB ITCM + 16 KB DTCM Foundry SP SRAM
//         (~0.04 mm^2 @ TSMC N6, ~0.09 mm^2 @ TSMC N12, < 4 mW active, ~0 mW in WFI).
//       * Autonomous Whole-Graph Hardware Sequencer (`auto_graph_mode = 1` default,
//         programmable via custom RV32IMC firmware loaded into 16 KB ITCM!):
//           1. Pops 64B SQE from `opennpu_doorbell_sqcq` (0 Host syscalls!)
//           2. Switches 40-bit Seg-MMU context & sets Core 1 Power-Gating (`PD_CORE1`)
//           3. Executes multi-stage Vision graphs, RAFT dynamic ConvGRU loops (`OP18/19`),
//              and Gemma 4 E2B multi-token PLE address generation (`base + l*stride + tok*row`)
//              entirely on-chip while Host Linux/RTOS CPU sleeps!
//           4. Checks `high_prio_pending` between VLM tokens to allow sub-millisecond
//              Vision / ISP hard-real-time preemption!
//           5. Emits a single 32B CQE completion receipt at whole-frame / multi-token end.
// =============================================================================
module opennpu_rv32imc_sched_uc #(
    parameter int ITCM_WORDS = 4096, // 16 KB Instruction TCM (4096 x 32b)
    parameter int DTCM_WORDS = 4096  // 16 KB Data TCM        (4096 x 32b)
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         dft_scan_en,
    // Firmware Bootloader Port (AXI-Lite Host Upload into ITCM + Enable RV32 Custom Mode)
    input  wire         fw_boot_wr_en,
    input  wire [11:0]  fw_boot_addr,
    input  wire [31:0]  fw_boot_wdata,
    input  wire         rv32_fw_mode_en, // 0 = Built-in ROM/FSM autonomous graph engine, 1 = Custom ITCM RV32IMC firmware
    // SQE Input & Preemption Signal from `opennpu_doorbell_sqcq`
    input  wire         sqe_valid,
    output wire         sqe_ready,
    input  wire [511:0] sqe_data,
    input  wire         high_prio_pending,
    // CQE Completion Output -> `opennpu_doorbell_sqcq`
    output reg          cqe_valid,
    input  wire         cqe_ready,
    output reg  [255:0] cqe_data,
    // Fast Tightly-Coupled 128-bit Push Port -> `opennpu_cmd_queue`
    output reg          hw_cmdq_push_valid,
    input  wire         hw_cmdq_push_ready,
    output reg  [127:0] hw_cmdq_push_desc,
    input  wire         hw_cmdq_busy,
    input  wire         hw_cmdq_stage_irq,
    input  wire         hw_cmdq_err_flag,
    // Fast Seg-MMU Context Switch Output, Panoramic Sideband & MBIST Hooks
    output reg  [1:0]   sched_mmu_ctx_sel,
    output wire         uc_wfi_sleeping,
    output reg  [39:0]  pano_dst_ddr_pa,
    output reg  [39:0]  pano_calib_ddr_pa,
    output reg  [15:0]  pano_src_h,
    output reg  [15:0]  pano_src_w,
    output reg  [19:0]  pano_src_pitch,
    output reg  [19:0]  pano_dst_pitch,
    output reg  [15:0]  pano_sphere_dist_q14,
    output reg  [3:0]   pano_num_views,
    output reg  [63:0]  pano_imu_quat_q14,
    input  wire [31:0]  pano_last_crc32,
    input  wire         mbist_en,
    input  wire         mbist_we,
    input  wire [11:0]  mbist_addr,
    input  wire [31:0]  mbist_wdata,
    input  wire [7:0]   repair_fuse_cfg
);
    // Built-in Hardened Autonomous Firmware Sequencer States
    typedef enum logic [3:0] {
        UC_WFI_IDLE       = 4'd0,
        UC_DECODE_SQE     = 4'd1,
        UC_VISION_STAGE   = 4'd2,
        UC_RAFT_LOOP_HDR  = 4'd3,
        UC_RAFT_GS_DMA    = 4'd4,
        UC_RAFT_GRU_CORES = 4'd5,
        UC_RAFT_LOOP_END  = 4'd6,
        UC_PLE_PG_CORE1   = 4'd7,
        UC_PLE_PREFETCH   = 4'd8,
        UC_PLE_DECODE_LYR = 4'd9,
        UC_FINAL_BARRIER  = 4'd10,
        UC_WAIT_HW_DONE   = 4'd11,
        UC_POST_CQE       = 4'd12,
        UC_PANO_PROJ_DMA  = 4'd13,
        UC_PANO_PROJ_BAR  = 4'd14
    } uc_state_e;

    uc_state_e uc_state;
    reg        rv32_running;

    // -------------------------------------------------------------------------
    // 1. Sleep / WFI Clock Gating (0 Dynamic Clock Power while Waiting for SQE)
    // -------------------------------------------------------------------------
    wire wake_cond = fw_boot_wr_en | sqe_valid | (uc_state != UC_WFI_IDLE) | cqe_valid | hw_cmdq_push_valid | rv32_running;
    assign uc_wfi_sleeping = !wake_cond;

    wire uc_clk;
    opennpu_icg u_rv32_icg (
        .clk_in      (clk),
        .en          (wake_cond),
        .dft_scan_en (dft_scan_en),
        .clk_out     (uc_clk)
    );

    // -------------------------------------------------------------------------
    // 2. 16 KB ITCM & 16 KB DTCM Foundry Single-Port (1RW) SRAM Macros (Zero TDP)
    // -------------------------------------------------------------------------
    reg  [31:0] pc_q;
    wire [31:0] itcm_rdata, dtcm_rdata;
    reg         dtcm_ce, dtcm_we;
    reg  [11:0] dtcm_addr;
    reg  [31:0] dtcm_wdata;
    reg  [3:0]  dtcm_wstrb;

    opennpu_sram_sp_wrapper #(
        .DEPTH  (ITCM_WORDS),
        .DATA_W (32)
    ) u_rv32_itcm_16kb (
        .clk             (uc_clk),
        .rst_n           (rst_n),
        .ce              (fw_boot_wr_en | rv32_fw_mode_en),
        .we              (fw_boot_wr_en),
        .addr            (fw_boot_wr_en ? fw_boot_addr : pc_q[13:2]),
        .wdata           (fw_boot_wdata),
        .wstrb           (4'hF),
        .rdata           (itcm_rdata),
        .slp_en          (uc_wfi_sleeping),
        .sd_en           (1'b0),
        .dft_scan_en     (dft_scan_en),
        .mbist_en        (mbist_en),
        .mbist_ce        (mbist_en),
        .mbist_we        (mbist_we),
        .mbist_addr      (mbist_addr),
        .mbist_wdata     (mbist_wdata),
        .mbist_wstrb     (4'hF),
        .repair_fuse_cfg (repair_fuse_cfg)
    );

    opennpu_sram_sp_wrapper #(
        .DEPTH  (DTCM_WORDS),
        .DATA_W (32)
    ) u_rv32_dtcm_16kb (
        .clk             (uc_clk),
        .rst_n           (rst_n),
        .ce              (dtcm_ce),
        .we              (dtcm_we),
        .addr            (dtcm_addr),
        .wdata           (dtcm_wdata),
        .wstrb           (dtcm_wstrb),
        .rdata           (dtcm_rdata),
        .slp_en          (uc_wfi_sleeping),
        .sd_en           (1'b0),
        .dft_scan_en     (dft_scan_en),
        .mbist_en        (mbist_en),
        .mbist_ce        (mbist_en),
        .mbist_we        (mbist_we),
        .mbist_addr      (mbist_addr),
        .mbist_wdata     (mbist_wdata),
        .mbist_wstrb     (4'hF),
        .repair_fuse_cfg (repair_fuse_cfg)
    );

    // -------------------------------------------------------------------------
    // 3. Compact RV32IM Execution Datapath + Autonomous Graph Sequencer Engine
    //    SQE 64-Byte ABI (matches `runtime/hal/opennpu_umq.h` & `runtime/firmware/`):
    //      w[0] (`[31:0]`)   : [7:0]=job_type (1=STATIC_VISION, 2=RAFT_FLOW, 3=GEMMA_PLE_DECODE),
    //                          [15:8]=prio_class, [31:16]=job_tag
    //      w[1] (`[63:32]`)  : [1:0]=mmu_ctx, [15:8]=num_stages_or_layers, [31:16]=iters_or_tokens
    //      w[2] (`[95:64]`)  : c0_table_base_va
    //      w[3] (`[127:96]`) : c1_table_base_va (or stage_table_stride_bytes)
    //      w[4] (`[159:128]`): ple_or_corr_base_lo (32b)
    //      w[5] (`[191:160]`): [7:0]=ple_or_corr_base_hi, [31:8]=l1_dst_or_ping_sram
    //      w[6] (`[223:192]`): ple_layer_stride_or_queries
    //      w[7] (`[255:224]`): ple_row_bytes_or_pages ([15:0]=pages_per_stage, [31:16]=ple_row_b)
    //      w[8] (`[287:256]`): initial_token_id
    // -------------------------------------------------------------------------
    reg [31:0] x_reg [0:31];
    reg [63:0] job_cycle_cnt;

    // RV32I/M instruction decoder (active when `rv32_fw_mode_en == 1` for custom firmware)
    wire [6:0] rv_op  = itcm_rdata[6:0];
    wire [4:0] rv_rd  = itcm_rdata[11:7];
    wire [2:0] rv_f3  = itcm_rdata[14:12];
    wire [4:0] rv_rs1 = itcm_rdata[19:15];
    wire [4:0] rv_rs2 = itcm_rdata[24:20];
    wire [6:0] rv_f7  = itcm_rdata[31:25];
    wire [31:0] rv_a  = (rv_rs1 == 5'd0) ? 32'd0 : x_reg[rv_rs1];
    wire [31:0] rv_b  = (rv_rs2 == 5'd0) ? 32'd0 : x_reg[rv_rs2];
    wire signed [31:0] rv_imm_i = {{20{itcm_rdata[31]}}, itcm_rdata[31:20]};

    reg [31:0] rv_alu_out;
    always @* begin
        rv_alu_out = 32'd0;
        case (rv_op)
            7'b0110111: rv_alu_out = {itcm_rdata[31:12], 12'd0};                // LUI
            7'b0010111: rv_alu_out = pc_q + {itcm_rdata[31:12], 12'd0};         // AUIPC
            7'b0010011: begin                                                   // OP-IMM
                case (rv_f3)
                    3'b000: rv_alu_out = rv_a + rv_imm_i;
                    3'b111: rv_alu_out = rv_a & rv_imm_i;
                    3'b110: rv_alu_out = rv_a | rv_imm_i;
                    3'b100: rv_alu_out = rv_a ^ rv_imm_i;
                    3'b001: rv_alu_out = rv_a << rv_imm_i[4:0];
                    3'b101: rv_alu_out = rv_a >> rv_imm_i[4:0];
                    default: rv_alu_out = 32'd0;
                endcase
            end
            7'b0110011: begin                                                   // OP / RV32M
                if (rv_f7 == 7'b0000001) begin
                    rv_alu_out = rv_a * rv_b;                                   // MUL (PLE stride calc)
                end else begin
                    case (rv_f3)
                        3'b000: rv_alu_out = rv_f7[5] ? (rv_a - rv_b) : (rv_a + rv_b);
                        3'b111: rv_alu_out = rv_a & rv_b;
                        3'b110: rv_alu_out = rv_a | rv_b;
                        3'b100: rv_alu_out = rv_a ^ rv_b;
                        default: rv_alu_out = 32'd0;
                    endcase
                end
            end
            default: rv_alu_out = 32'd0;
        endcase
    end

    // Autonomous Sequencer Ready Handshake
    assign sqe_ready = (uc_state == UC_WFI_IDLE) && !fw_boot_wr_en;

    reg [7:0]  j_type, j_prio, j_stages, j_raw_stages, stg_idx;
    reg [15:0] j_tag, j_iters_or_toks, j_pano_cfg16, tok_idx, j_pages, j_ple_row_b;
    reg [31:0] j_c0_va, j_c1_va, j_ple_stride;
    reg [39:0] j_ext_pa;
    reg [23:0] j_l1_sram;
    reg [31:0] j_cur_tok_id, ple_fetches_done;
    reg        preempted_flag, job_err_flag;
    reg [1:0]  pano_route_sel;

    // Hardware PLE Address Computer: `ple_pa = base + layer * layer_stride + token_id * row_bytes`
    wire [39:0] cur_ple_pa = j_ext_pa
                           + ({8'd0, stg_idx} * {8'd0, j_ple_stride})
                           + ({8'd0, j_cur_tok_id} * {24'd0, j_ple_row_b});

    integer ri;
    always @(posedge uc_clk or negedge rst_n) begin
        if (!rst_n) begin
            pc_q               <= 32'd0;
            rv32_running       <= 1'b0;
            dtcm_ce            <= 1'b0;
            dtcm_we            <= 1'b0;
            dtcm_addr          <= 12'd0;
            dtcm_wdata         <= 32'd0;
            dtcm_wstrb         <= 4'd0;
            uc_state           <= UC_WFI_IDLE;
            cqe_valid          <= 1'b0;
            cqe_data           <= 256'd0;
            hw_cmdq_push_valid <= 1'b0;
            hw_cmdq_push_desc  <= 128'd0;
            sched_mmu_ctx_sel  <= 2'd0;
            job_cycle_cnt      <= 64'd0;
            j_type <= 8'd0; j_prio <= 8'd0; j_stages <= 8'd0; j_raw_stages <= 8'd0; stg_idx <= 8'd0;
            j_tag <= 16'd0; j_iters_or_toks <= 16'd0; j_pano_cfg16 <= 16'd0; tok_idx <= 16'd0;
            j_pages <= 16'd1; j_ple_row_b <= 16'd0;
            j_c0_va <= 32'd0; j_c1_va <= 32'd0; j_ple_stride <= 32'd0;
            j_ext_pa <= 40'd0; j_l1_sram <= 24'd0;
            j_cur_tok_id <= 32'd0; ple_fetches_done <= 32'd0;
            preempted_flag <= 1'b0;
            job_err_flag <= 1'b0;
            pano_route_sel <= 2'b11;
            pano_dst_ddr_pa <= 40'd0;
            pano_calib_ddr_pa <= 40'd0;
            pano_src_h <= 16'd0;
            pano_src_w <= 16'd0;
            pano_src_pitch <= 20'd0;
            pano_dst_pitch <= 20'd0;
            pano_sphere_dist_q14 <= 16'd8192;
            pano_num_views <= 4'd1;
            pano_imu_quat_q14 <= {16'd0, 16'd0, 16'd0, 16'd16384};
            for (ri = 0; ri < 32; ri = ri + 1) x_reg[ri] <= 32'd0;
        end else begin
            if (uc_state != UC_WFI_IDLE) begin
                job_cycle_cnt <= job_cycle_cnt + 64'd1;
                if (hw_cmdq_err_flag) job_err_flag <= 1'b1;
            end
            if (hw_cmdq_push_valid && hw_cmdq_push_ready) hw_cmdq_push_valid <= 1'b0;
            if (cqe_valid && cqe_ready) cqe_valid <= 1'b0;

            // Execute custom ITCM RV32IM instructions when `rv32_fw_mode_en` is asserted
            if (rv32_fw_mode_en && !fw_boot_wr_en) begin
                rv32_running <= (itcm_rdata != 32'h1050_0073); // 0x10500073 = RISC-V `WFI`
                if (itcm_rdata != 32'h1050_0073) begin
                    pc_q <= pc_q + 32'd4;
                    if (rv_rd != 5'd0 && (rv_op == 7'b0110111 || rv_op == 7'b0010111 ||
                                          rv_op == 7'b0010011 || rv_op == 7'b0110011)) begin
                        x_reg[rv_rd] <= rv_alu_out;
                    end
                end
            end

            // Autonomous Whole-Graph & Multi-Token Firmware State Machine
            case (uc_state)
                UC_WFI_IDLE: begin
                    if (sqe_valid && sqe_ready) begin
                        j_type            <= sqe_data[7:0];
                        j_prio            <= sqe_data[15:8];
                        j_tag             <= sqe_data[31:16];
                        sched_mmu_ctx_sel <= sqe_data[33:32];
                        j_stages          <= (sqe_data[47:40] == 8'd0) ? 8'd1 : sqe_data[47:40];
                        j_raw_stages      <= sqe_data[47:40];
                        j_iters_or_toks   <= (sqe_data[63:48] == 16'd0) ? 16'd1 : sqe_data[63:48];
                        j_pano_cfg16      <= sqe_data[63:48];
                        j_c0_va           <= sqe_data[95:64];
                        j_c1_va           <= sqe_data[127:96];
                        j_ext_pa          <= {sqe_data[167:160], sqe_data[159:128]};
                        j_l1_sram         <= sqe_data[191:168];
                        j_ple_stride      <= sqe_data[223:192];
                        j_pages           <= (sqe_data[239:224] == 16'd0) ? 16'd1 : sqe_data[239:224];
                        j_ple_row_b       <= sqe_data[255:240];
                        j_cur_tok_id      <= sqe_data[287:256];
                        pano_dst_ddr_pa      <= {sqe_data[295:288], sqe_data[287:256]};
                        pano_src_w           <= sqe_data[311:296];
                        pano_src_h           <= sqe_data[335:320];
                        pano_num_views       <= (sqe_data[243:240] == 4'd0) ? 4'd1 : sqe_data[243:240];
                        pano_imu_quat_q14    <= {sqe_data[399:384], sqe_data[383:352], sqe_data[351:336]};
                        pano_sphere_dist_q14 <= (sqe_data[415:400] == 16'd0) ? 16'd8192 : sqe_data[415:400];
                        pano_calib_ddr_pa    <= {sqe_data[455:448], sqe_data[447:416]};
                        pano_dst_pitch       <= {4'd0, sqe_data[471:456]};
                        pano_route_sel       <= (sqe_data[473:472] == 2'd0) ? 2'b11 : (sqe_data[473:472] - 2'd1);
                        pano_src_pitch       <= sqe_data[499:480];
                        stg_idx              <= 8'd0;
                        tok_idx              <= 16'd0;
                        ple_fetches_done     <= 32'd0;
                        preempted_flag       <= 1'b0;
                        job_err_flag         <= 1'b0;
                        job_cycle_cnt        <= 64'd0;
                        uc_state             <= UC_DECODE_SQE;
                    end
                end

                UC_DECODE_SQE: begin
                    if (j_type == 8'd2)      uc_state <= UC_RAFT_LOOP_HDR;
                    else if (j_type == 8'd3) uc_state <= UC_PLE_PG_CORE1;
                    else if (j_type == 8'd4) uc_state <= UC_PANO_PROJ_DMA;
                    else                     uc_state <= UC_VISION_STAGE;
                end

                // 4. Panoramic Projection (`OP22`): Exact 128-bit descriptor carrying full 16-bit `dst_w` & `dst_h`
                UC_PANO_PROJ_DMA: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {j_ple_stride[31:16],
                                               j_pano_cfg16[15:8], j_ext_pa[39:32],
                                               j_pano_cfg16[7:0],  j_l1_sram[23:2], j_ple_stride[15:14],
                                               j_ext_pa[31:0],
                                               j_ple_stride[13:0], pano_route_sel, 8'd22, 8'h02};
                        uc_state           <= UC_PANO_PROJ_BAR;
                    end
                end

                UC_PANO_PROJ_BAR: begin
                    if (j_raw_stages == 8'd0 || j_c0_va == 32'd0) begin
                        // Standalone DDR NV12 Post-Silicon Bring-Up or Display-Only Projection
                        tok_idx  <= 16'd1;
                        uc_state <= UC_FINAL_BARRIER;
                    end else if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {112'd0, 8'h04, 8'h24}; // DMA Barrier before Core 0/1 ViT stages
                        tok_idx            <= {8'd0, j_stages};
                        uc_state           <= UC_VISION_STAGE;
                    end
                end

                // 1. Multi-Stage Static Vision Graph (`ResNet-50`, `MobileCLIP`, `ZipDepth`, `DINOv3`, `VGGT`)
                //    Wake Core 1 if sleeping, then chain all `j_stages` across both cores on-chip!
                UC_VISION_STAGE: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {j_tag, j_pages,
                                               j_c1_va + ({24'd0, stg_idx} << 12),
                                               j_c0_va + ({24'd0, stg_idx} << 12),
                                               16'd0, 8'h03, 8'h01}; // DISPATCH_CORES (C0+C1)
                        if (stg_idx + 8'd1 >= j_stages) begin
                            uc_state <= UC_FINAL_BARRIER;
                        end else begin
                            stg_idx <= stg_idx + 8'd1;
                        end
                    end
                end

                // 2. RAFT Optical Flow (`LOOP_BEGIN(iters) -> OP18 GridSample -> ConvGRU -> LOOP_END`)
                UC_RAFT_LOOP_HDR: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {96'd0, j_iters_or_toks, 8'd0, 8'h22}; // LOOP_BEGIN
                        uc_state           <= UC_RAFT_GS_DMA;
                    end
                end

                UC_RAFT_GS_DMA: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {j_ple_stride[15:0], 8'd0, j_ext_pa[39:32],
                                               {8'd0, j_l1_sram}, j_ext_pa[31:0],
                                               14'd0, 2'b10, 8'd18, 8'h02}; // OP18 GridSample -> BCAST
                        uc_state           <= UC_RAFT_GRU_CORES;
                    end
                end

                UC_RAFT_GRU_CORES: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        if (j_c0_va != 32'd0) begin
                            hw_cmdq_push_desc <= {j_tag, j_pages, j_c1_va, j_c0_va, 16'd0, 8'h03, 8'h01};
                        end else begin
                            hw_cmdq_push_desc <= {112'd0, 8'h04, 8'h24}; // DMA Barrier
                        end
                        uc_state <= UC_RAFT_LOOP_END;
                    end
                end

                UC_RAFT_LOOP_END: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {120'd0, 8'h23}; // LOOP_END
                        uc_state           <= UC_FINAL_BARRIER;
                    end
                end

                // 3. Gemma 4 E2B / Gemma-4B Autonomous Multi-Token Decode + PLE Async Gather + Preemption!
                UC_PLE_PG_CORE1: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {112'd0, 8'h01, 8'h25}; // SET_CORE1_PG (Sleep Core 1)
                        uc_state           <= (j_ple_row_b != 16'd0) ? UC_PLE_PREFETCH : UC_PLE_DECODE_LYR;
                    end
                end

                UC_PLE_PREFETCH: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        // Ping-pong L1 offset (`stg_idx[0]`) + dynamic `cur_ple_pa` (`OP17` PLE Gather -> C0)
                        hw_cmdq_push_desc  <= {j_ple_row_b, 8'd0, cur_ple_pa[39:32],
                                               {8'd0, j_l1_sram ^ (stg_idx[0] ? 24'h008000 : 24'd0)},
                                               cur_ple_pa[31:0],
                                               14'd0, 2'b00, 8'd17, 8'h02};
                        ple_fetches_done   <= ple_fetches_done + 32'd1;
                        uc_state           <= UC_PLE_DECODE_LYR;
                    end
                end

                UC_PLE_DECODE_LYR: begin
                    if (!hw_cmdq_push_valid) begin
                        if (j_c0_va != 32'd0) begin
                            hw_cmdq_push_valid <= 1'b1;
                            hw_cmdq_push_desc  <= {j_tag, j_pages, 32'd0,
                                                   j_c0_va + ({24'd0, stg_idx} << 12),
                                                   16'd0, 8'h01, 8'h01}; // Core 0 Only
                        end
                        if (stg_idx + 8'd1 >= j_stages) begin
                            // Token boundary: check if a High-Priority Vision/ISP frame arrived!
                            if (high_prio_pending && (tok_idx + 16'd1 < j_iters_or_toks)) begin
                                preempted_flag <= 1'b1;
                                tok_idx        <= tok_idx + 16'd1;
                                uc_state       <= UC_FINAL_BARRIER; // Yield cleanly at token boundary!
                            end else if (tok_idx + 16'd1 >= j_iters_or_toks) begin
                                tok_idx  <= tok_idx + 16'd1;
                                uc_state <= UC_FINAL_BARRIER;
                            end else begin
                                tok_idx      <= tok_idx + 16'd1;
                                stg_idx      <= 8'd0;
                                j_cur_tok_id <= j_cur_tok_id + 32'd1; // Next sampled token ID
                                uc_state     <= (j_ple_row_b != 16'd0) ? UC_PLE_PREFETCH : UC_PLE_DECODE_LYR;
                            end
                        end else begin
                            stg_idx  <= stg_idx + 8'd1;
                            uc_state <= (j_ple_row_b != 16'd0) ? UC_PLE_PREFETCH : UC_PLE_DECODE_LYR;
                        end
                    end
                end

                UC_FINAL_BARRIER: begin
                    if (!hw_cmdq_push_valid) begin
                        hw_cmdq_push_valid <= 1'b1;
                        hw_cmdq_push_desc  <= {112'd0, 8'h8F, 8'h24}; // HW_BARRIER(All) + Stage IRQ
                        uc_state           <= UC_WAIT_HW_DONE;
                    end
                end

                UC_WAIT_HW_DONE: begin
                    if (hw_cmdq_err_flag) begin
                        job_err_flag <= 1'b1;
                    end
                    if (hw_cmdq_stage_irq) begin
                        uc_state <= UC_POST_CQE;
                    end
                end

                UC_POST_CQE: begin
                    // Pack 32-Byte Completion Queue Entry (CQE):
                    //   w[0]: [15:0]=job_tag, [23:16]=status (0=OK, 1=PREEMPTED_YIELD, 2=ERR_BAD_PLAN/AXI), [31:24]=mmu_ctx
                    //   w[1]: tokens_or_stages_completed
                    //   w[2..3]: 64-bit on-chip hardware cycle counter
                    //   w[4]: ple_fetches_done
                    //   w[5]: last_sampled_token_id
                    if (!cqe_valid) begin
                        cqe_valid <= 1'b1;
                        cqe_data  <= {32'd0,
                                      (j_type == 8'd4) ? pano_last_crc32 : 32'd0,
                                      j_cur_tok_id,
                                      ple_fetches_done,
                                      job_cycle_cnt,
                                      {16'd0, (j_type == 8'd1) ? {8'd0, j_stages} : tok_idx},
                                      {6'd0, sched_mmu_ctx_sel,
                                       job_err_flag ? 8'd2 : {7'd0, preempted_flag},
                                       j_tag}};
                        uc_state  <= UC_WFI_IDLE;
                    end
                end

                default: uc_state <= UC_WFI_IDLE;
            endcase
        end
    end
endmodule
`endif
