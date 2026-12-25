`ifndef OPENNPU_MCAST_XBAR_SV
`define OPENNPU_MCAST_XBAR_SV
`timescale 1ns/1ps

// =============================================================================
// Symmetric "Left Core 0 - Central L2 - Right Core 1" 1-to-2 Multicast Crossbar
//   - Single L2 / DMA read -> Synchronous 1-to-2 Hardware Broadcast to both
//     Core 0 and Core 1 L1 scratchpads simultaneously!
//   - Supports UPF Isolation Clamping (`core1_iso_en`) when Core 1 is Power-Gated
//     during Gemma-1.5B / Gemma-4B (E2B / 4B) W4-g32 Decode.
//   - Arbitrates Core 0 & Core 1 writebacks / TP=2 atomic reductions into L2.
// =============================================================================
module opennpu_mcast_xbar #(
    parameter int DATA_W = 256,
    parameter int STRB_W = DATA_W / 8,
    parameter int ADDR_W = 22
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              core1_iso_en, // 1 = Clamp Core 1 inputs/outputs to safe 0
    // Broadcast / Unicast Fill Command from Central DMA / L2 Fetcher
    input  wire              fill_valid,
    output wire              fill_ready,
    input  wire [1:0]        fill_route,   // 2'b00=C0, 2'b01=C1, 2'b10=1-to-2 Multicast Both!
    input  wire [19:0]       fill_l1_addr,
    input  wire [DATA_W-1:0] fill_data,
    // Core 0 L1 Fill Stream (Always-On Domain)
    output wire              c0_fill_valid,
    input  wire              c0_fill_ready,
    output wire [19:0]       c0_fill_addr,
    output wire [DATA_W-1:0] c0_fill_data,
    // Core 1 L1 Fill Stream (Power-Gated Domain PD_CORE1)
    output wire              c1_fill_valid,
    input  wire              c1_fill_ready,
    output wire [19:0]       c1_fill_addr,
    output wire [DATA_W-1:0] c1_fill_data,
    // Core 0 -> Central L2 Request Port
    input  wire              c0_l2_valid,
    output wire              c0_l2_ready,
    input  wire              c0_l2_we,
    input  wire              c0_l2_tp2_add,
    input  wire              c0_l2_tp2_fp32,
    input  wire [ADDR_W-1:0] c0_l2_addr,
    input  wire [DATA_W-1:0] c0_l2_wdata,
    input  wire [STRB_W-1:0] c0_l2_wstrb,
    output wire              c0_l2_rsp_valid,
    output wire [DATA_W-1:0] c0_l2_rsp_rdata,
    // Core 1 -> Central L2 Request Port (UPF Isolation Clamped when core1_iso_en=1)
    input  wire              c1_l2_valid,
    output wire              c1_l2_ready,
    input  wire              c1_l2_we,
    input  wire              c1_l2_tp2_add,
    input  wire              c1_l2_tp2_fp32,
    input  wire [ADDR_W-1:0] c1_l2_addr,
    input  wire [DATA_W-1:0] c1_l2_wdata,
    input  wire [STRB_W-1:0] c1_l2_wstrb,
    output wire              c1_l2_rsp_valid,
    output wire [DATA_W-1:0] c1_l2_rsp_rdata,
    // Master Port into Central 4 MB Shared L2
    output wire              l2_req_valid,
    input  wire              l2_req_ready,
    output wire              l2_req_we,
    output wire              l2_req_tp2_atomic_add,
    output wire              l2_req_tp2_is_fp32,
    output wire [ADDR_W-1:0] l2_req_addr,
    output wire [DATA_W-1:0] l2_req_wdata,
    output wire [STRB_W-1:0] l2_req_wstrb,
    input  wire              l2_rsp_valid,
    input  wire [DATA_W-1:0] l2_rsp_rdata
);
    // 1. 1-to-2 Synchronous Multicast Fork (Zero duplicate L2/DDR read!)
    wire to_c0 = (fill_route == 2'b00) || (fill_route == 2'b10);
    wire to_c1 = ((fill_route == 2'b01) || (fill_route == 2'b10)) && !core1_iso_en;

    wire eff_c1_ready = core1_iso_en ? 1'b1 : c1_fill_ready;
    assign fill_ready = (!to_c0 || c0_fill_ready) && (!to_c1 || eff_c1_ready);

    assign c0_fill_valid = fill_valid && to_c0 && (!to_c1 || eff_c1_ready);
    assign c0_fill_addr  = fill_l1_addr;
    assign c0_fill_data  = fill_data;

    assign c1_fill_valid = !core1_iso_en && fill_valid && to_c1 && (!to_c0 || c0_fill_ready);
    assign c1_fill_addr  = core1_iso_en ? 20'd0 : fill_l1_addr;
    assign c1_fill_data  = core1_iso_en ? {DATA_W{1'b0}} : fill_data;

    // 2. Fair Round-Robin Core 0 / Core 1 -> Shared L2 Arbiter (with UPF Isolation Clamp on Core 1!)
    wire c1_v_iso = !core1_iso_en && c1_l2_valid;
    reg  rr_prefer_c1;
    reg  [1:0] rsp_owner_pipe; // Tracks read response destination (0=C0, 1=C1)

    wire grant_c1 = c1_v_iso && (!c0_l2_valid || rr_prefer_c1);
    wire grant_c0 = c0_l2_valid && !grant_c1;

    assign l2_req_valid          = grant_c0 || grant_c1;
    assign l2_req_we             = grant_c1 ? c1_l2_we       : c0_l2_we;
    assign l2_req_tp2_atomic_add = grant_c1 ? c1_l2_tp2_add  : c0_l2_tp2_add;
    assign l2_req_tp2_is_fp32    = grant_c1 ? c1_l2_tp2_fp32 : c0_l2_tp2_fp32;
    assign l2_req_addr           = grant_c1 ? c1_l2_addr     : c0_l2_addr;
    assign l2_req_wdata          = grant_c1 ? c1_l2_wdata    : c0_l2_wdata;
    assign l2_req_wstrb          = grant_c1 ? c1_l2_wstrb    : c0_l2_wstrb;

    assign c0_l2_ready = grant_c0 && l2_req_ready;
    assign c1_l2_ready = !core1_iso_en && grant_c1 && l2_req_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_prefer_c1   <= 1'b0;
            rsp_owner_pipe <= 2'd0;
        end else begin
            if (l2_req_valid && l2_req_ready) begin
                rr_prefer_c1 <= grant_c0;
                if (!l2_req_we) begin
                    rsp_owner_pipe <= {rsp_owner_pipe[0], grant_c1};
                end
            end else begin
                rsp_owner_pipe <= {rsp_owner_pipe[0], rsp_owner_pipe[0]};
            end
        end
    end

    assign c0_l2_rsp_valid = l2_rsp_valid && !rsp_owner_pipe[0];
    assign c0_l2_rsp_rdata = l2_rsp_rdata;
    assign c1_l2_rsp_valid = !core1_iso_en && l2_rsp_valid && rsp_owner_pipe[0];
    assign c1_l2_rsp_rdata = core1_iso_en ? {DATA_W{1'b0}} : l2_rsp_rdata;
endmodule
`endif
