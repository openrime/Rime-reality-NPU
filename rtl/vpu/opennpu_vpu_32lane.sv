`ifndef OPENNPU_VPU_32LANE_SV
`define OPENNPU_VPU_32LANE_SV
`timescale 1ns/1ps

// =============================================================================
// Scalable 32-Lane SIMD Vector Processing Unit (VPU) per Core (64-Lane Total)
//   - Maintains balanced 32:1 MAC-to-VPU throughput ratio (1024 MAC : 32 VPU)
//   - Composed of 4 x 8-lane lockstep/row-striped SIMD sub-slices (`opennpu_vpu_8lane`)
//     preserving 100% binary compatibility with OpenNPU 64-bit VPU microcode!
//   - Supports BF16 / FP32 / INT16 / INT8 + single-cycle pipelined SFU:
//     `exp`, `exp2`, `rcp`, `rsqrt`, `log2`, and zero-area `sigmoid` / `tanh`
//     for Online Softmax, LayerNorm/RMSNorm, SwiGLU/GeGLU, 1D/2D/Proportional RoPE,
//     and RAFT ConvGRU gating.
// =============================================================================
module opennpu_vpu_32lane #(
    parameter int NUM_SLICES   = 4, // 4 x 8-lane = 32 lanes per Core
    parameter int ADDR_W       = 16,
    parameter int IMEM_DEPTH   = 256,
    parameter int ROWBUF_DEPTH = 512
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        dft_scan_en,
    input  wire                        task_start,
    // Broadcast Micro-program IMEM write port (replicates kernel across all 4 slices)
    input  wire                        imem_wr_en,
    input  wire [7:0]                  imem_wr_addr,
    input  wire [63:0]                 imem_wr_data,
    // Control / Launch Descriptor (auto-partitions `cfg_rows` across active slices!)
    input  wire                        start_valid,
    output wire                        start_ready,
    input  wire [7:0]                  start_pc,
    input  wire                        cfg_override_dims,
    input  wire                        cfg_override_agu,
    input  wire                        cfg_override_scalars,
    input  wire                        cfg_bf16_in,
    input  wire                        cfg_bf16_out,
    input  wire                        cfg_in1_bcast_row,
    input  wire                        cfg_in2_bcast_row,
    input  wire                        cfg_use_inst_dtype,
    input  wire                        cfg_in1_use_out_stride,
    input  wire                        cfg_in2_use_out_stride,
    input  wire                        cfg_in1_u8_mask,
    input  wire                        cfg_i8_in,
    input  wire                        cfg_i8_out,
    input  wire                        cfg_allow_nonfinite,
    input  wire [8:0]                  cfg_seg_words,
    input  wire [15:0]                 cfg_rows,
    input  wire [15:0]                 cfg_cols,
    input  wire [ADDR_W-1:0]           cfg_agu0_base,
    input  wire [ADDR_W-1:0]           cfg_agu1_base,
    input  wire [ADDR_W-1:0]           cfg_agu2_base,
    input  wire [ADDR_W-1:0]           cfg_agu3_base,
    input  wire [15:0]                 cfg_in_stride_w,
    input  wire [15:0]                 cfg_out_stride_w,
    input  wire [31:0]                 cfg_srf0,
    input  wire [31:0]                 cfg_srf1,
    output wire                        busy,
    output wire                        done_valid,
    input  wire                        done_ready,
    output wire                        fault_error,
    output wire                        nan_inf_sticky,
    // 4 x Dual-Read / Single-Write 256-bit L1 Vector Ports (1024-bit aggregate VPU BW/core!)
    output wire [NUM_SLICES-1:0]       mem_rd_valid,
    input  wire [NUM_SLICES-1:0]       mem_rd_ready,
    output wire [NUM_SLICES-1:0]       mem_rd_bf16,
    output wire [NUM_SLICES-1:0]       mem_rd_single_bank,
    output wire [NUM_SLICES*ADDR_W-1:0] mem_rd_addr,
    input  wire [NUM_SLICES-1:0]       mem_rsp_valid,
    input  wire [NUM_SLICES*256-1:0]   mem_rsp_data,
    output wire [NUM_SLICES-1:0]       mem_rd1_valid,
    input  wire [NUM_SLICES-1:0]       mem_rd1_ready,
    output wire [NUM_SLICES-1:0]       mem_rd1_single_bank,
    output wire [NUM_SLICES*ADDR_W-1:0] mem_rd1_addr,
    input  wire [NUM_SLICES-1:0]       mem_rsp1_valid,
    input  wire [NUM_SLICES*256-1:0]   mem_rsp1_data,
    output wire [NUM_SLICES-1:0]       mem_wr_valid,
    input  wire [NUM_SLICES-1:0]       mem_wr_ready,
    input  wire [NUM_SLICES-1:0]       mem_wr_drained,
    output wire [NUM_SLICES*ADDR_W-1:0] mem_wr_addr,
    output wire [NUM_SLICES*256-1:0]   mem_wr_data,
    output wire [NUM_SLICES*32-1:0]    mem_wr_strb
);
    wire [NUM_SLICES-1:0] sl_ready, sl_busy, sl_done, sl_fault, sl_nan;
    wire [NUM_SLICES-1:0] sl_active;
    reg  [NUM_SLICES-1:0] sl_done_latched;

    // Row-striped workload partitioning across 4 x 8-lane SIMD slices:
    //   - If cfg_rows >= 4, divide rows evenly across all 4 slices (32 lanes active!)
    //   - If cfg_rows <  4, activate only the required leading slices and clock-gate idle slices!
    wire [15:0] base_q = cfg_rows >> 2;
    wire [1:0]  rem_r  = cfg_rows[1:0];

    assign start_ready    = &sl_ready;
    assign busy           = |sl_busy;
    assign fault_error    = |sl_fault;
    assign nan_inf_sticky = |sl_nan;

    wire all_active_done = &((~sl_active) | sl_done | sl_done_latched);
    assign done_valid    = all_active_done && (|(sl_done | sl_done_latched));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sl_done_latched <= {NUM_SLICES{1'b0}};
        end else if (done_valid && done_ready) begin
            sl_done_latched <= {NUM_SLICES{1'b0}};
        end else begin
            sl_done_latched <= sl_done_latched | (sl_done & sl_active);
        end
    end

    genvar s;
    generate
        for (s = 0; s < NUM_SLICES; s = s + 1) begin : g_vpu_slice
            wire rem_hit;
            if (s < 3) begin : g_rem_chk
                assign rem_hit = (2'(s) < rem_r);
            end else begin : g_no_rem
                assign rem_hit = 1'b0;
            end
            wire [15:0] sl_rows  = base_q + (rem_hit ? 16'd1 : 16'd0);
            wire [15:0] row_off  = 16'(16'(s) * base_q) + (rem_hit ? 16'(s) : {14'd0, rem_r});
            assign sl_active[s]  = (sl_rows != 16'd0);

            wire [ADDR_W-1:0] sl_in_off  = ADDR_W'(row_off * cfg_in_stride_w);
            wire [ADDR_W-1:0] sl_out_off = ADDR_W'(row_off * cfg_out_stride_w);

            wire sl_clk;
            opennpu_icg u_vpu_slice_icg (
                .clk_in      (clk),
                .en          (imem_wr_en | sl_busy[s] | (start_valid & sl_active[s])),
                .dft_scan_en (dft_scan_en),
                .clk_out     (sl_clk)
            );

            wire [31:0] unused_cyc, unused_inst, unused_dual, unused_lvt;
            wire        unused_math;

            opennpu_vpu_8lane #(
                .ADDR_W       (ADDR_W),
                .IMEM_DEPTH   (IMEM_DEPTH),
                .ROWBUF_DEPTH (ROWBUF_DEPTH)
            ) u_slice8 (
                .clk                    (sl_clk),
                .rst_n                  (rst_n),
                .task_start             (task_start),
                .imem_wr_en             (imem_wr_en),
                .imem_wr_addr           (imem_wr_addr),
                .imem_wr_data           (imem_wr_data),
                .start_valid            (start_valid && start_ready && sl_active[s]),
                .start_ready            (sl_ready[s]),
                .start_pc               (start_pc),
                .cfg_override_dims      (cfg_override_dims),
                .cfg_override_agu       (cfg_override_agu),
                .cfg_override_scalars   (cfg_override_scalars),
                .cfg_bf16_in            (cfg_bf16_in),
                .cfg_bf16_out           (cfg_bf16_out),
                .cfg_in1_bcast_row      (cfg_in1_bcast_row),
                .cfg_in2_bcast_row      (cfg_in2_bcast_row),
                .cfg_use_inst_dtype     (cfg_use_inst_dtype),
                .cfg_in1_use_out_stride (cfg_in1_use_out_stride),
                .cfg_in2_use_out_stride (cfg_in2_use_out_stride),
                .cfg_in1_u8_mask        (cfg_in1_u8_mask),
                .cfg_i8_in              (cfg_i8_in),
                .cfg_i8_out             (cfg_i8_out),
                .cfg_allow_nonfinite    (cfg_allow_nonfinite),
                .cfg_seg_words          (cfg_seg_words),
                .cfg_rows               (sl_rows),
                .cfg_cols               (cfg_cols),
                .cfg_agu0_base          (cfg_agu0_base + sl_in_off),
                .cfg_agu1_base          (cfg_in1_bcast_row ? cfg_agu1_base : (cfg_agu1_base + (cfg_in1_use_out_stride ? sl_out_off : sl_in_off))),
                .cfg_agu2_base          (cfg_in2_bcast_row ? cfg_agu2_base : (cfg_agu2_base + (cfg_in2_use_out_stride ? sl_out_off : sl_in_off))),
                .cfg_agu3_base          (cfg_agu3_base + sl_out_off),
                .cfg_in_stride_w        (cfg_in_stride_w),
                .cfg_out_stride_w       (cfg_out_stride_w),
                .cfg_srf0               (cfg_srf0),
                .cfg_srf1               (cfg_srf1),
                .busy                   (sl_busy[s]),
                .done_valid             (sl_done[s]),
                .done_ready             (done_valid && done_ready),
                .fault_error            (sl_fault[s]),
                .nan_inf_sticky         (sl_nan[s]),
                .cycle_count            (unused_cyc),
                .inst_count             (unused_inst),
                .dual_issue_count       (unused_dual),
                .lvt_dual_wb_count      (unused_lvt),
                .math_fire              (unused_math),
                .mem_rd_valid           (mem_rd_valid[s]),
                .mem_rd_ready           (mem_rd_ready[s]),
                .mem_rd_bf16            (mem_rd_bf16[s]),
                .mem_rd_single_bank     (mem_rd_single_bank[s]),
                .mem_rd_addr            (mem_rd_addr[s*ADDR_W +: ADDR_W]),
                .mem_rsp_valid          (mem_rsp_valid[s]),
                .mem_rsp_data           (mem_rsp_data[s*256 +: 256]),
                .mem_rd1_valid          (mem_rd1_valid[s]),
                .mem_rd1_ready          (mem_rd1_ready[s]),
                .mem_rd1_single_bank    (mem_rd1_single_bank[s]),
                .mem_rd1_addr           (mem_rd1_addr[s*ADDR_W +: ADDR_W]),
                .mem_rsp1_valid         (mem_rsp1_valid[s]),
                .mem_rsp1_data          (mem_rsp1_data[s*256 +: 256]),
                .mem_wr_valid           (mem_wr_valid[s]),
                .mem_wr_ready           (mem_wr_ready[s]),
                .mem_wr_drained         (mem_wr_drained[s]),
                .mem_wr_addr            (mem_wr_addr[s*ADDR_W +: ADDR_W]),
                .mem_wr_data            (mem_wr_data[s*256 +: 256]),
                .mem_wr_strb            (mem_wr_strb[s*32 +: 32])
            );
        end
    endgenerate
endmodule
`endif
