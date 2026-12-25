`ifndef OPENNPU_RESET_ICG_SV
`define OPENNPU_RESET_ICG_SV
`timescale 1ns/1ps

// =============================================================================
// ASIC Signoff Primitives:
//   1. opennpu_arsr_sync    : Async-Reset Sync-Release (ARSR) with DFT bypass
//   2. opennpu_icg          : Foundry Integrated Clock Gating (TSMC N12/N6 CKLNQD)
//   3. opennpu_core_pg_ctrl : Core 1 Power-Gating & UPF Isolation Controller
// =============================================================================

module opennpu_arsr_sync #(
    parameter int STAGES = 3
) (
    input  wire clk,
    input  wire async_rst_n,
    input  wire dft_scan_mode,
    input  wire dft_scan_rst_n,
    output wire sync_rst_n
);
    reg [STAGES-1:0] sync_q;
    wire eff_async_rst_n = dft_scan_mode ? dft_scan_rst_n : async_rst_n;

    always @(posedge clk or negedge eff_async_rst_n) begin
        if (!eff_async_rst_n) begin
            sync_q <= {STAGES{1'b0}};
        end else begin
            sync_q <= {sync_q[STAGES-2:0], 1'b1};
        end
    end

    assign sync_rst_n = dft_scan_mode ? dft_scan_rst_n : sync_q[STAGES-1];
endmodule


module opennpu_icg (
    input  wire clk_in,
    input  wire en,
    input  wire dft_scan_en,
    output wire clk_out
);
`ifdef TECH_TSMC_N6
    // TSMC N6 Standard Cell Integrated Clock Gating cell (latch + AND)
    CKLNQD4BWP240H8P57CPDLVT u_tsmc_n6_icg (
        .CP (clk_in),
        .E  (en),
        .TE (dft_scan_en),
        .Q  (clk_out)
    );
`elsif TECH_TSMC_N12
    // TSMC 12FFC+ Standard Cell Integrated Clock Gating cell
    CKLNQD4BWP35P140LVT u_tsmc_n12_icg (
        .CP (clk_in),
        .E  (en),
        .TE (dft_scan_en),
        .Q  (clk_out)
    );
`else
    // Glitch-free negative-level latch behavioral model for Verilator / VCS / DC inference
    logic en_latched;
    always_latch begin
        if (!clk_in) begin
            en_latched <= en | dft_scan_en;
        end
    end
    assign clk_out = clk_in & en_latched;
`endif
endmodule


// Core 1 Power-Gating Sequencer (IEEE 1801 UPF PD_CORE1)
// Shuts down Core 1 during bandwidth-bound Batch=1 LLM/VLM Decode (Gemma-1.5B / Gemma-4B)
module opennpu_core_pg_ctrl (
    input  wire clk,
    input  wire rst_n,
    input  wire pg_sleep_req,      // 1 = Request Core 1 power collapse (Decode single-core mode)
    input  wire core1_idle,        // 1 = Core 1 pipelines & L1 writebuffers drained
    input  wire pwr_switch_ack_in, // Acknowledge from Foundry header switch daisy-chain
    output reg  core1_clk_en,      // Gate clock prior to isolation
    output reg  core1_iso_en,      // UPF isolation clamp enable (1 = clamp outputs to 0)
    output reg  core1_ret_n,       // Optional retention control (active-low)
    output reg  core1_rst_n,       // Domain-local reset asserted across collapse
    output reg  core1_pwr_on,      // UPF power switch enable (1 = VDD_CORE1 ON, 0 = OFF)
    output wire pg_asleep          // 1 = Core 1 safely powered down
);
    typedef enum logic [2:0] {
        PG_ACTIVE    = 3'd0,
        PG_WAIT_IDLE = 3'd1,
        PG_ISOLATE   = 3'd2,
        PG_SHUTDOWN  = 3'd3,
        PG_WAKE_PWR  = 3'd4,
        PG_WAKE_RST  = 3'd5,
        PG_WAKE_ISO  = 3'd6
    } pg_state_e;

    pg_state_e state;
    reg [3:0]  timer_q;

    assign pg_asleep = (state == PG_SHUTDOWN);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= PG_ACTIVE;
            timer_q      <= 4'd0;
            core1_clk_en <= 1'b1;
            core1_iso_en <= 1'b0;
            core1_ret_n  <= 1'b1;
            core1_rst_n  <= 1'b0;
            core1_pwr_on <= 1'b1;
        end else begin
            case (state)
                PG_ACTIVE: begin
                    core1_rst_n  <= 1'b1;
                    core1_clk_en <= 1'b1;
                    core1_iso_en <= 1'b0;
                    core1_pwr_on <= 1'b1;
                    if (pg_sleep_req) begin
                        state <= PG_WAIT_IDLE;
                    end
                end
                PG_WAIT_IDLE: begin
                    if (!pg_sleep_req) begin
                        state <= PG_ACTIVE;
                    end else if (core1_idle) begin
                        core1_clk_en <= 1'b0;
                        state        <= PG_ISOLATE;
                    end
                end
                PG_ISOLATE: begin
                    core1_iso_en <= 1'b1;
                    core1_ret_n  <= 1'b0;
                    core1_rst_n  <= 1'b0;
                    state        <= PG_SHUTDOWN;
                end
                PG_SHUTDOWN: begin
                    core1_pwr_on <= 1'b0;
                    if (!pg_sleep_req) begin
                        core1_pwr_on <= 1'b1;
                        timer_q      <= 4'd8;
                        state        <= PG_WAKE_PWR;
                    end
                end
                PG_WAKE_PWR: begin
                    if (pwr_switch_ack_in) begin
                        if (timer_q == 4'd0) begin
                            core1_clk_en <= 1'b1;
                            timer_q      <= 4'd4;
                            state        <= PG_WAKE_RST;
                        end else begin
                            timer_q <= timer_q - 4'd1;
                        end
                    end
                end
                PG_WAKE_RST: begin
                    core1_ret_n <= 1'b1;
                    if (timer_q == 4'd0) begin
                        core1_rst_n <= 1'b1;
                        state       <= PG_WAKE_ISO;
                    end else begin
                        timer_q <= timer_q - 4'd1;
                    end
                end
                PG_WAKE_ISO: begin
                    core1_iso_en <= 1'b0;
                    state        <= PG_ACTIVE;
                end
                default: state <= PG_ACTIVE;
            endcase
        end
    end
endmodule
`endif
