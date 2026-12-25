`ifndef OPENNPU_DOORBELL_SQCQ_SV
`define OPENNPU_DOORBELL_SQCQ_SV
`timescale 1ns/1ps

// =============================================================================
// Lock-Free User-Mode Shared-Memory SQ/CQ Doorbell & ISP Hardware Trigger Engine
//   - Eliminates Linux kernel `ioctl` / `UIO` per-stage direct-drive overhead!
//   - Host Application (Linux / Android / QNX / FreeRTOS / Bare-Metal) writes a
//     64-byte Submission Queue Entry (SQE) into shared memory and rings ONE
//     MMIO Doorbell register (`< 200 ns` total Host CPU overhead, 0 syscalls!).
//   - Dual-Priority Arbitration:
//       * Priority 0/1 (Camera ISP Hard-RT / Vision ResNet/RAFT/DINOv3/VGGT)
//         preempts Priority 2 (Low-Priority Gemma VLM Decode) at stage boundaries!
//   - Direct Camera ISP Frame-Sync Hardware Trigger (`isp_frame_trig_pulse`):
//     enqueues a pre-configured perception SQE with 0 Host CPU wakeups!
// =============================================================================
module opennpu_doorbell_sqcq #(
    parameter int FIFO_DEPTH = 16,
    parameter int PA_W       = 40
) (
    input  wire            clk,
    input  wire            rst_n,
    input  wire            dft_scan_en,
    // Host Zero-Syscall User-Mode Doorbell MMIO Port (or Direct Fast SQE Push)
    input  wire            db_wr_valid,
    input  wire [7:0]      db_wr_addr,    // 0x00=SQ_BASE_LO, 0x04=SQ_BASE_HI, 0x08=CQ_BASE_LO,
                                          // 0x0C=CQ_BASE_HI, 0x10=RING_MASK, 0x14=SQ_TAIL_DOORBELL,
                                          // 0x18=CQ_HEAD_ACK, 0x1C=IRQ_COALESCE_THRESH
    input  wire [31:0]     db_wr_data,
    output reg  [31:0]     db_rd_status,  // [15:0]=sq_head, [31:16]=cq_tail
    // Fast In-Band 512-bit (64B) SQE Push Port (from AXI Fetcher / Sim / ISP Direct Trigger)
    input  wire            sqe_in_valid,
    output wire            sqe_in_ready,
    input  wire [511:0]    sqe_in_data,
    // Camera ISP / VIO Frame-Ready Direct Hardware Trigger (0 Host CPU cycles!)
    input  wire            isp_frame_trig_pulse,
    input  wire [511:0]    isp_preset_sqe,
    // Prioritized SQE Pop Interface -> On-Chip RV32IMC Firmware Micro-Controller
    output wire            uc_sqe_valid,
    input  wire            uc_sqe_ready,
    output wire [511:0]    uc_sqe_data,
    output wire            uc_high_prio_pending, // Signals RV32 uC to preempt VLM token loop!
    // Completion Queue Entry (256-bit = 32B CQE) From On-Chip RV32IMC Micro-Controller
    input  wire            uc_cqe_valid,
    output wire            uc_cqe_ready,
    input  wire [255:0]    uc_cqe_data,
    // Shared-Memory CQ Writeback Stream & Coalesced Interrupt
    output reg             cqe_mem_wr_valid,
    input  wire            cqe_mem_wr_ready,
    output reg  [PA_W-1:0] cqe_mem_wr_pa,
    output reg  [255:0]    cqe_mem_wr_data,
    output reg             msi_irq_pulse
);
    // Ring CSRs
    reg [PA_W-1:0] sq_base_pa, cq_base_pa;
    reg [15:0]     ring_mask;
    reg [15:0]     sq_head, sq_tail_db;
    reg [15:0]     cq_head_ack, cq_tail;
    reg [7:0]      irq_coalesce_thresh;
    reg [7:0]      pending_cqe_cnt;

    // Dual-Priority On-Chip SQE Queues:
    //   - `hi_q`: Priority 0 (ISP Hard-RT) & Priority 1 (Vision Perception: ResNet/RAFT/DINOv3/VGGT)
    //   - `lo_q`: Priority 2+ (Background VLM/LLM Decode: Gemma 4 E2B / Gemma-4B / Gemma-1.5B)
    // SQE format: w[0][7:0]=job_kind, w[0][15:8]=prio_class (0/1=High, >=2=Low), w[0][31:16]=job_tag
    localparam int Q_DEPTH = 8;
    localparam int Q_PTR_W = $clog2(Q_DEPTH);

    reg [511:0] hi_q [0:Q_DEPTH-1];
    reg [511:0] lo_q [0:Q_DEPTH-1];
    reg [Q_PTR_W-1:0] hi_wr, hi_rd, lo_wr, lo_rd;
    reg [Q_PTR_W:0]   hi_cnt, lo_cnt;

    wire g_clk;
    wire active_work = db_wr_valid | sqe_in_valid | isp_frame_trig_pulse | uc_cqe_valid | cqe_mem_wr_valid
                     | (hi_cnt != 0) | (lo_cnt != 0);
    opennpu_icg u_db_icg (
        .clk_in      (clk),
        .en          (active_work),
        .dft_scan_en (dft_scan_en),
        .clk_out     (g_clk)
    );

    wire incoming_valid = isp_frame_trig_pulse || sqe_in_valid;
    wire [511:0] incoming_sqe = isp_frame_trig_pulse ? isp_preset_sqe : sqe_in_data;
    wire incoming_is_hi = isp_frame_trig_pulse || (incoming_sqe[15:8] <= 8'd1);

    assign sqe_in_ready = !isp_frame_trig_pulse && (incoming_is_hi ? (hi_cnt < Q_DEPTH[Q_PTR_W:0])
                                                                   : (lo_cnt < Q_DEPTH[Q_PTR_W:0]));

    // Strict priority dispatch: High-Priority Vision/ISP always pops ahead of Low-Priority VLM!
    wire pop_hi = (hi_cnt != 0);
    assign uc_high_prio_pending = pop_hi;
    assign uc_sqe_valid = pop_hi || (lo_cnt != 0);
    assign uc_sqe_data  = pop_hi ? hi_q[hi_rd] : lo_q[lo_rd];

    assign uc_cqe_ready = !cqe_mem_wr_valid || cqe_mem_wr_ready;

    integer qi;
    always @(posedge g_clk or negedge rst_n) begin
        if (!rst_n) begin
            sq_base_pa          <= {PA_W{1'b0}};
            cq_base_pa          <= {PA_W{1'b0}};
            ring_mask           <= 16'h00FF;
            sq_head             <= 16'd0;
            sq_tail_db          <= 16'd0;
            cq_head_ack         <= 16'd0;
            cq_tail             <= 16'd0;
            irq_coalesce_thresh <= 8'd1;
            pending_cqe_cnt     <= 8'd0;
            db_rd_status        <= 32'd0;
            hi_wr <= {Q_PTR_W{1'b0}}; hi_rd <= {Q_PTR_W{1'b0}}; hi_cnt <= {(Q_PTR_W+1){1'b0}};
            lo_wr <= {Q_PTR_W{1'b0}}; lo_rd <= {Q_PTR_W{1'b0}}; lo_cnt <= {(Q_PTR_W+1){1'b0}};
            cqe_mem_wr_valid    <= 1'b0;
            cqe_mem_wr_pa       <= {PA_W{1'b0}};
            cqe_mem_wr_data     <= 256'd0;
            msi_irq_pulse       <= 1'b0;
            for (qi = 0; qi < Q_DEPTH; qi = qi + 1) begin
                hi_q[qi] <= 512'd0;
                lo_q[qi] <= 512'd0;
            end
        end else begin
            msi_irq_pulse <= 1'b0;
            if (cqe_mem_wr_valid && cqe_mem_wr_ready) begin
                cqe_mem_wr_valid <= 1'b0;
            end

            // 1. User-Mode MMIO Doorbell & Ring Configuration Writes (0 syscalls!)
            if (db_wr_valid) begin
                case (db_wr_addr)
                    8'h00: sq_base_pa[31:0]  <= db_wr_data;
                    8'h04: sq_base_pa[39:32] <= db_wr_data[7:0];
                    8'h08: cq_base_pa[31:0]  <= db_wr_data;
                    8'h0C: cq_base_pa[39:32] <= db_wr_data[7:0];
                    8'h10: ring_mask         <= db_wr_data[15:0];
                    8'h14: sq_tail_db        <= db_wr_data[15:0];
                    8'h18: begin
                        cq_head_ack     <= db_wr_data[15:0];
                        pending_cqe_cnt <= 8'd0;
                    end
                    8'h1C: irq_coalesce_thresh <= (db_wr_data[7:0] == 8'd0) ? 8'd1 : db_wr_data[7:0];
                    default: ;
                endcase
            end

            // 2. Enqueue SQE into High-Priority (ISP/Vision) or Low-Priority (VLM) queue
            if (incoming_valid) begin
                if (incoming_is_hi && (hi_cnt < Q_DEPTH[Q_PTR_W:0])) begin
                    hi_q[hi_wr] <= incoming_sqe;
                    hi_wr       <= hi_wr + 1'b1;
                    if (!(uc_sqe_valid && uc_sqe_ready && pop_hi)) hi_cnt <= hi_cnt + 1'b1;
                end else if (!incoming_is_hi && (lo_cnt < Q_DEPTH[Q_PTR_W:0])) begin
                    lo_q[lo_wr] <= incoming_sqe;
                    lo_wr       <= lo_wr + 1'b1;
                    if (!(uc_sqe_valid && uc_sqe_ready && !pop_hi)) lo_cnt <= lo_cnt + 1'b1;
                end
            end

            // 3. Pop SQE into On-Chip RV32IMC Scheduler Micro-Controller
            if (uc_sqe_valid && uc_sqe_ready) begin
                sq_head <= (sq_head + 16'd1) & ring_mask;
                if (pop_hi) begin
                    hi_rd <= hi_rd + 1'b1;
                    if (!(incoming_valid && incoming_is_hi && (hi_cnt < Q_DEPTH[Q_PTR_W:0])))
                        hi_cnt <= hi_cnt - 1'b1;
                end else begin
                    lo_rd <= lo_rd + 1'b1;
                    if (!(incoming_valid && !incoming_is_hi && (lo_cnt < Q_DEPTH[Q_PTR_W:0])))
                        lo_cnt <= lo_cnt - 1'b1;
                end
            end

            // 4. Write 32B CQE to Shared-Memory Completion Ring & Coalesce Host Interrupt
            if (uc_cqe_valid && uc_cqe_ready) begin
                cqe_mem_wr_valid <= 1'b1;
                cqe_mem_wr_pa    <= cq_base_pa + ({24'd0, cq_tail & ring_mask} << 5);
                cqe_mem_wr_data  <= uc_cqe_data;
                cq_tail          <= (cq_tail + 16'd1) & ring_mask;
                if (pending_cqe_cnt + 8'd1 >= irq_coalesce_thresh) begin
                    msi_irq_pulse   <= 1'b1;
                    pending_cqe_cnt <= 8'd0;
                end else begin
                    pending_cqe_cnt <= pending_cqe_cnt + 8'd1;
                end
            end

            db_rd_status <= {cq_tail, sq_head};
        end
    end
endmodule
`endif
