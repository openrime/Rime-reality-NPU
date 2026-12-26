`ifndef OPENNPU_CMD_QUEUE_SV
`define OPENNPU_CMD_QUEUE_SV
`timescale 1ns/1ps

// =============================================================================
// Top-Level Hardware Command Queue & Dual-Core Hardware Barrier (~50K Gates)
//   - Eliminates Host-to-NPU per-stage software tail latency (Risk R-05).
//   - Autonomous Hardware Loop Engine (`CMD_OP_LOOP_BEGIN/END`): executes RAFT's
//     6-12 ConvGRU iterative refinement steps completely on-chip!
//   - Dual-Core Hardware Barrier (`CMD_OP_BARRIER`): synchronizes Core 0, Core 1,
//     Central DMA / 2D GridSample, and Gemma 4 E2B Async PLE Prefetch!
//   - Core 1 Power-Gating Directive (`CMD_OP_SET_PWR`): dynamically collapses or
//     wakes Core 1 when switching between Vision/Prefill and Batch=1 Decode.
// =============================================================================
module opennpu_cmd_queue #(
    parameter int QUEUE_DEPTH = 128,
    parameter int PTR_W       = $clog2(QUEUE_DEPTH)
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        dft_scan_en,
    // Host CSR Push Interface (128-bit Compact Stage/Loop/Barrier Descriptor)
    input  wire        host_push_valid,
    output wire        host_push_ready,
    input  wire [127:0] host_push_desc,
    input  wire        cmdq_enable,
    output wire        cmdq_busy,
    output reg         cmdq_irq_done,
    output reg         cmdq_err_status,
    output reg  [31:0] cmdq_completed_cnt,
    // Dual-Core Task Dispatch Interface (Core 0 & Core 1)
    output reg         c0_task_valid,
    input  wire        c0_task_ready,
    output reg  [31:0] c0_task_table_addr,
    output reg  [15:0] c0_task_pages,
    output reg  [15:0] c0_task_tag,
    input  wire        c0_done_valid,
    output wire        c0_done_ready,

    output reg         c1_task_valid,
    input  wire        c1_task_ready,
    output reg  [31:0] c1_task_table_addr,
    output reg  [15:0] c1_task_pages,
    output reg  [15:0] c1_task_tag,
    input  wire        c1_done_valid,
    output wire        c1_done_ready,
    // Central DMA / GridSample / PLE Prefetch Dispatch & Status
    output reg         dma_kick_valid,
    input  wire        dma_kick_ready,
    output reg  [7:0]  dma_kick_opcode,
    output reg  [1:0]  dma_kick_route,
    output reg  [39:0] dma_kick_ddr_addr,
    output reg  [23:0] dma_kick_onchip_addr,
    output reg  [31:0] dma_kick_len_or_cfg,
    output reg  [15:0] dma_kick_pano_cfg,
    output reg         cmdq_pano_ext_valid,
    output reg  [39:0] cmdq_pano_dst_pa,
    output reg  [39:0] cmdq_pano_calib_pa,
    output reg  [15:0] cmdq_pano_src_w,
    output reg  [15:0] cmdq_pano_src_h,
    output reg  [3:0]  cmdq_pano_views,
    input  wire        dma_done_valid,
    input  wire        dma_done_err,
    output wire        dma_done_ready,
    input  wire        ple_prefetch_busy,
    // Core 1 Power-Gating Handshake
    output reg         pg_sleep_req,
    input  wire        pg_asleep
);
    // Descriptor Format (128-bit):
    //   [7:0]    : cmd_type
    //                8'h01 = DISPATCH_CORES (mask in [9:8]: bit0=C0, bit1=C1)
    //                8'h02 = DISPATCH_DMA   (opcode in [15:8], route in [17:16])
    //                8'h22 = LOOP_BEGIN     (iter_count in [31:16], e.g. 8 or 12 for RAFT ConvGRU)
    //                8'h23 = LOOP_END       (branches back to LOOP_BEGIN PC if loop_rem > 1)
    //                8'h24 = HW_BARRIER     (mask in [11:8]: bit0=C0, bit1=C1, bit2=DMA, bit3=PLE, bit15=IRQ)
    //                8'h25 = SET_CORE1_PG   (bit[8]: 1=sleep Core 1 for Decode, 0=wake Core 1)
    //   [63:32]  : addr0 (Core 0 task_table_addr or DMA low DDR addr)
    //   [95:64]  : addr1 (Core 1 task_table_addr or DMA onchip_addr)
    //   [111:96] : pages / upper DDR addr
    //   [127:112]: tag / len_hi

    wire [127:0] q_rdata;
    reg  [PTR_W-1:0] wr_ptr, rd_ptr, loop_start_ptr;
    reg  [PTR_W:0]   occ_cnt;
    reg  [15:0]      loop_rem;

    assign host_push_ready = (occ_cnt < QUEUE_DEPTH[PTR_W:0]);

    // Foundry Simple-2P 128x128b SRAM/RF Wrapper for Command Ring Buffer
    opennpu_sram_2p_wrapper #(
        .DEPTH  (QUEUE_DEPTH),
        .DATA_W (128)
    ) u_cmdq_rf (
        .clk         (clk),
        .rst_n       (rst_n),
        .wr_en       (host_push_valid && host_push_ready),
        .wr_addr     (wr_ptr),
        .wr_data     (host_push_desc),
        .wr_strb     (16'hFFFF),
        .rd_en       (cmdq_enable && (occ_cnt != 0)),
        .rd_addr     (rd_ptr),
        .rd_data     (q_rdata),
        .dft_scan_en (dft_scan_en)
    );

    // Track in-flight engines for Hardware Barrier synchronization
    reg c0_inflight, c1_inflight, dma_inflight;
    assign c0_done_ready  = 1'b1;
    assign c1_done_ready  = 1'b1;
    assign dma_done_ready = 1'b1;

    typedef enum logic [2:0] {
        CQ_IDLE    = 3'd0,
        CQ_FETCH   = 3'd1,
        CQ_ISSUE   = 3'd2,
        CQ_BARRIER = 3'd3,
        CQ_PG_WAIT = 3'd4
    } cq_state_e;

    cq_state_e state;
    reg [127:0] cur_desc;
    wire [7:0]  cur_op = cur_desc[7:0];

    assign cmdq_busy = (state != CQ_IDLE) || (occ_cnt != 0) || c0_inflight || c1_inflight || dma_inflight;

    wire bar_wait_c0  = cur_desc[8]  && c0_inflight;
    wire bar_wait_c1  = cur_desc[9]  && c1_inflight;
    wire bar_wait_dma = cur_desc[10] && dma_inflight;
    wire bar_wait_ple = cur_desc[11] && ple_prefetch_busy;
    wire barrier_clear = !(bar_wait_c0 || bar_wait_c1 || bar_wait_dma || bar_wait_ple);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr               <= {PTR_W{1'b0}};
            rd_ptr               <= {PTR_W{1'b0}};
            loop_start_ptr       <= {PTR_W{1'b0}};
            occ_cnt              <= {(PTR_W+1){1'b0}};
            loop_rem             <= 16'd0;
            state                <= CQ_IDLE;
            cur_desc             <= 128'd0;
            cmdq_irq_done        <= 1'b0;
            cmdq_err_status      <= 1'b0;
            cmdq_completed_cnt   <= 32'd0;
            c0_task_valid        <= 1'b0;
            c0_task_table_addr   <= 32'd0;
            c0_task_pages        <= 16'd0;
            c0_task_tag          <= 16'd0;
            c1_task_valid        <= 1'b0;
            c1_task_table_addr   <= 32'd0;
            c1_task_pages        <= 16'd0;
            c1_task_tag          <= 16'd0;
            dma_kick_valid       <= 1'b0;
            dma_kick_opcode      <= 8'd0;
            dma_kick_route       <= 2'd0;
            dma_kick_ddr_addr    <= 40'd0;
            dma_kick_onchip_addr <= 24'd0;
            dma_kick_len_or_cfg  <= 32'd0;
            dma_kick_pano_cfg    <= 16'd0;
            cmdq_pano_ext_valid  <= 1'b0;
            cmdq_pano_dst_pa     <= 40'd0;
            cmdq_pano_calib_pa   <= 40'd0;
            cmdq_pano_src_w      <= 16'd0;
            cmdq_pano_src_h      <= 16'd0;
            cmdq_pano_views      <= 4'd1;
            c0_inflight          <= 1'b0;
            c1_inflight          <= 1'b0;
            dma_inflight         <= 1'b0;
            pg_sleep_req         <= 1'b0;
        end else begin
            if (cmdq_irq_done) cmdq_err_status <= 1'b0;
            cmdq_irq_done <= 1'b0;

            if (c0_done_valid)  c0_inflight  <= 1'b0;
            if (c1_done_valid)  c1_inflight  <= 1'b0;
            if (dma_done_valid) begin
                dma_inflight <= 1'b0;
                if (dma_done_err) cmdq_err_status <= 1'b1;
            end

            if (c0_task_valid && c0_task_ready)   c0_task_valid  <= 1'b0;
            if (c1_task_valid && c1_task_ready)   c1_task_valid  <= 1'b0;
            if (dma_kick_valid && dma_kick_ready) dma_kick_valid <= 1'b0;

            // Push pointer tracking (Note: during on-chip RAFT loops we keep loop descriptors resident until LOOP_END exits!)
            if (host_push_valid && host_push_ready) begin
                wr_ptr  <= wr_ptr + 1'b1;
                occ_cnt <= occ_cnt + 1'b1;
            end

            case (state)
                CQ_IDLE: begin
                    if (cmdq_enable && (occ_cnt != 0)) begin
                        state <= CQ_FETCH;
                    end
                end

                CQ_FETCH: begin
                    cur_desc <= q_rdata;
                    state    <= CQ_ISSUE;
                end

                CQ_ISSUE: begin
                    case (cur_op)
                        8'h01: begin // DISPATCH_CORES
                            if ((!cur_desc[8] || !c0_inflight) && (!cur_desc[9] || (!c1_inflight && !pg_asleep))) begin
                                if (cur_desc[8]) begin
                                    c0_task_valid      <= 1'b1;
                                    c0_task_table_addr <= cur_desc[63:32];
                                    c0_task_pages      <= cur_desc[111:96];
                                    c0_task_tag        <= cur_desc[127:112];
                                    c0_inflight        <= 1'b1;
                                end
                                if (cur_desc[9]) begin
                                    c1_task_valid      <= 1'b1;
                                    c1_task_table_addr <= cur_desc[95:64];
                                    c1_task_pages      <= cur_desc[111:96];
                                    c1_task_tag        <= cur_desc[127:112];
                                    c1_inflight        <= 1'b1;
                                end
                                rd_ptr             <= rd_ptr + 1'b1;
                                if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                                cmdq_completed_cnt <= cmdq_completed_cnt + 32'd1;
                                state              <= CQ_IDLE;
                            end
                        end

                        8'h02: begin // DISPATCH_DMA / GRIDSAMPLE / PLE_PREFETCH / PANO_PROJECT
                            if (!dma_inflight) begin
                                dma_kick_valid       <= 1'b1;
                                dma_kick_opcode      <= cur_desc[15:8];
                                dma_kick_route       <= cur_desc[17:16];
                                dma_kick_ddr_addr    <= {cur_desc[103:96], cur_desc[63:32]};
                                dma_kick_onchip_addr <= (cur_desc[15:8] == 8'd22)
                                                      ? {cur_desc[87:66], 2'b00}
                                                      : cur_desc[87:64];
                                dma_kick_len_or_cfg  <= {cur_desc[127:112],
                                                         (cur_desc[15:8] == 8'd22)
                                                         ? {cur_desc[65:64], cur_desc[31:18]}
                                                         : cur_desc[31:16]};
                                dma_kick_pano_cfg    <= {cur_desc[111:104], cur_desc[95:88]};
                                dma_inflight         <= 1'b1;
                                rd_ptr               <= rd_ptr + 1'b1;
                                if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                                cmdq_completed_cnt   <= cmdq_completed_cnt + 32'd1;
                                state                <= CQ_IDLE;
                            end
                        end

                        8'h26: begin // SET_PANO_EXT (direct CmdQueue panoramic sideband config without RV32 SQE)
                            cmdq_pano_ext_valid <= cur_desc[8];
                            cmdq_pano_views     <= (cur_desc[15:12] == 4'd0) ? 4'd1 : cur_desc[15:12];
                            cmdq_pano_src_w     <= cur_desc[31:16];
                            cmdq_pano_dst_pa    <= {cur_desc[119:112], cur_desc[63:32]};
                            cmdq_pano_calib_pa  <= {cur_desc[127:120], cur_desc[95:64]};
                            cmdq_pano_src_h     <= cur_desc[111:96];
                            rd_ptr              <= rd_ptr + 1'b1;
                            if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                            cmdq_completed_cnt  <= cmdq_completed_cnt + 32'd1;
                            state               <= CQ_IDLE;
                        end

                        8'h22: begin // LOOP_BEGIN (e.g., RAFT 8 or 12 ConvGRU iterations)
                            loop_start_ptr     <= rd_ptr + 1'b1;
                            loop_rem           <= (cur_desc[31:16] == 16'd0) ? 16'd1 : cur_desc[31:16];
                            rd_ptr             <= rd_ptr + 1'b1;
                            if (!(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                            cmdq_completed_cnt <= cmdq_completed_cnt + 32'd1;
                            state              <= CQ_IDLE;
                        end

                        8'h23: begin // LOOP_END
                            if (loop_rem > 16'd1) begin
                                loop_rem <= loop_rem - 16'd1;
                                rd_ptr   <= loop_start_ptr;
                            end else begin
                                loop_rem <= 16'd0;
                                rd_ptr   <= rd_ptr + 1'b1;
                                // Reclaim loop body entries (LOOP_BEGIN already decremented occ_cnt on entry)
                                if (!(host_push_valid && host_push_ready)) begin
                                    occ_cnt <= occ_cnt - (PTR_W+1)'(PTR_W'(rd_ptr - loop_start_ptr) + {{(PTR_W-1){1'b0}}, 1'b1});
                                end else begin
                                    occ_cnt <= occ_cnt + {{PTR_W{1'b0}}, 1'b1} - (PTR_W+1)'(PTR_W'(rd_ptr - loop_start_ptr) + {{(PTR_W-1){1'b0}}, 1'b1});
                                end
                            end
                            cmdq_completed_cnt <= cmdq_completed_cnt + 32'd1;
                            state              <= CQ_IDLE;
                        end

                        8'h24: begin // HW_BARRIER
                            state <= CQ_BARRIER;
                        end

                        8'h25: begin // SET_CORE1_PG
                            pg_sleep_req <= cur_desc[8];
                            state        <= CQ_PG_WAIT;
                        end

                        default: begin
                            rd_ptr <= rd_ptr + 1'b1;
                            if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                            state  <= CQ_IDLE;
                        end
                    endcase
                end

                CQ_BARRIER: begin
                    if (barrier_clear) begin
                        if (cur_desc[15]) cmdq_irq_done <= 1'b1;
                        rd_ptr             <= rd_ptr + 1'b1;
                        if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                        cmdq_completed_cnt <= cmdq_completed_cnt + 32'd1;
                        state              <= CQ_IDLE;
                    end
                end

                CQ_PG_WAIT: begin
                    if (!c1_inflight && (pg_sleep_req == pg_asleep)) begin
                        rd_ptr             <= rd_ptr + 1'b1;
                        if (loop_rem == 16'd0 && !(host_push_valid && host_push_ready)) occ_cnt <= occ_cnt - 1'b1;
                        cmdq_completed_cnt <= cmdq_completed_cnt + 32'd1;
                        state              <= CQ_IDLE;
                    end
                end

                default: state <= CQ_IDLE;
            endcase
        end
    end
endmodule
`endif
