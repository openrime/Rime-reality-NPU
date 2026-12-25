`timescale 1ns/1ps
module opennpu_read_lease #(
    parameter integer ROW_W = 15,
    // Used by the matched OOC control to retain the board's original arbiter.
    parameter integer LEGACY_MUX = 0
) (
    input wire clk, rst_n,
    input wire task_start,
    input wire lease_valid, lease_ep,
    output wire lease_ready,
    output reg owner_ep,
    input wire [3:0] pe_rd_valid, ep_rd_valid,
    output wire [3:0] pe_rd_ready, ep_rd_ready,
    input wire [4*ROW_W-1:0] pe_rd_addr, ep_rd_addr,
    output wire [3:0] pe_rsp_valid, ep_rsp_valid,
    input wire [3:0] pe_rsp_ready, ep_rsp_ready,
    output wire [511:0] pe_rsp_data, ep_rsp_data,
    output wire [3:0] bank_rd_valid,
    input wire [3:0] bank_rd_ready,
    input wire [3:0] bank_rd_ready_np,
    output wire [4*ROW_W-1:0] bank_rd_addr,
    input wire [3:0] bank_rsp_valid,
    output wire [3:0] bank_rsp_ready,
    input wire [511:0] bank_rsp_data
);
    wire [3:0] credit, empty;
    wire [3:0] pe_allow = {4{rst_n && !owner_ep}} & credit;
    wire [3:0] ep_allow = {4{rst_n && owner_ep}} & credit;
    wire [3:0] pe_offer = pe_rd_valid & pe_allow;
    wire [3:0] ep_offer = ep_rd_valid & ep_allow;
    wire [3:0] pe_accepting, ep_accepting;
    assign pe_rd_ready = pe_allow & pe_accepting;
    assign ep_rd_ready = ep_allow & ep_accepting;
    assign lease_ready = rst_n && (&empty) && !(|(owner_ep ? ep_rd_valid : pe_rd_valid));
    always @(posedge clk) begin
        if (!rst_n || task_start) owner_ep <= 0;
        else if (lease_valid && lease_ready) owner_ep <= lease_ep;
    end

    for (genvar bank=0; bank<4; bank++) begin : reservations
        // Counts at the *client* boundary, including any locally accepted
        // request or queued reply in the legacy control. Seven is larger
        // than either physical bank's current three outstanding credits.
        reg [2:0] outstanding;
        wire issue = (pe_rd_valid[bank] && pe_rd_ready[bank]) ||
                     (ep_rd_valid[bank] && ep_rd_ready[bank]);
        wire retire = (pe_rsp_valid[bank] && pe_rsp_ready[bank]) ||
                      (ep_rsp_valid[bank] && ep_rsp_ready[bank]);
        assign credit[bank] = outstanding != 7;
        assign empty[bank] = outstanding == 0;
        always @(posedge clk) begin
            if (!rst_n) outstanding <= 0;
            else case ({issue,retire})
                2'b10: outstanding <= outstanding + 1'b1;
                2'b01: outstanding <= outstanding - 1'b1;
                default: ;
            endcase
        end
    end

    if (LEGACY_MUX != 0) begin : reference_cut
        opennpu_compute_epilogue_read_mux #(.ROW_W(ROW_W)) mux(
            .clk, .rst_n, .enable(rst_n),
            .pe_rd_valid(pe_offer), .ep_rd_valid(ep_offer),
            .pe_rd_ready(pe_accepting), .ep_rd_ready(ep_accepting), .pe_rd_addr, .ep_rd_addr,
            .pe_rsp_valid, .ep_rsp_valid, .pe_rsp_ready, .ep_rsp_ready, .pe_rsp_data, .ep_rsp_data,
            .bank_rd_valid, .bank_rd_ready, .bank_rd_addr, .bank_rsp_valid, .bank_rsp_ready, .bank_rsp_data
        );
    end else begin : group_cut
        assign bank_rd_valid = pe_offer | ep_offer;
        assign bank_rd_addr = owner_ep ? ep_rd_addr : pe_rd_addr;
        assign pe_accepting = bank_rd_ready;
        assign ep_accepting = bank_rd_ready_np;
`ifndef SYNTHESIS
        // The EP owner forces pair requests low, even with odd data held.
        always @(posedge clk) begin
            if (rst_n && owner_ep)
                assert (bank_rd_ready_np == bank_rd_ready)
                    else $fatal(1, "EP credit disagrees with scratchpad ready");
        end
`endif
        // An outstanding response belongs to the same owner for its lifetime.
        assign pe_rsp_valid = bank_rsp_valid & {4{rst_n && !owner_ep}};
        assign ep_rsp_valid = bank_rsp_valid & {4{rst_n && owner_ep}};
        assign bank_rsp_ready = {4{rst_n}} & (owner_ep ? ep_rsp_ready : pe_rsp_ready);
        assign pe_rsp_data = bank_rsp_data;
        assign ep_rsp_data = bank_rsp_data;
    end
endmodule
