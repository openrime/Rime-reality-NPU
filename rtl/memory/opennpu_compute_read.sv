`timescale 1ns/1ps
module opennpu_compute_read #(
    parameter integer ROW_W = 14,
    parameter integer MAX_SLIP = 3
) (
    input wire clk, rst_n,
    input wire enable, pair_lock,
    output wire request_pending,
    input wire [3:0] a_valid, b_valid,
    output wire [3:0] a_ready, b_ready,
    input wire [4*ROW_W-1:0] a_row, b_row,
    output wire [3:0] a_rsp_valid, b_rsp_valid,
    input wire [3:0] a_rsp_ready, b_rsp_ready,
    output wire [511:0] a_rsp_data, b_rsp_data,
    output wire [3:0] bank_valid,
    input wire [3:0] bank_ready,
    output wire [4*ROW_W-1:0] bank_row,
    input wire [3:0] bank_rsp_valid,
    output wire [3:0] bank_rsp_ready,
    input wire [511:0] bank_rsp_data
);
    assign a_rsp_data = bank_rsp_data;
    assign b_rsp_data = bank_rsp_data;

    wire [3:0] available, bank_busy;
    reg prefer_b;
    reg signed [3:0] a_ahead;

    assign request_pending = |(a_valid | b_valid | bank_valid | bank_busy);

    wire can_a = (!pair_lock || (a_ahead < 4'sd3)) && (|a_valid) && ((a_valid & ~available) == 0);
    wire can_b = (!pair_lock || (a_ahead > -4'sd3)) && (|b_valid) && ((b_valid & ~available) == 0);
    wire conflict = |(a_valid & b_valid);

    // On bank conflict: let the trailing stream catch up when slipped; at a_ahead==0,
    // allow one stream to slip ahead by 1 vector so next cycle hits disjoint bank pairs!
    wire pick_b_on_conflict = (a_ahead > 0) ? 1'b1 : (a_ahead < 0) ? 1'b0 : prefer_b;
    wire grant_a = rst_n && enable && can_a && (!can_b || !conflict || !pick_b_on_conflict);
    wire grant_b = rst_n && enable && can_b && (!can_a || !conflict ||  pick_b_on_conflict);
    assign a_ready = grant_a ? a_valid : 4'b0;
    assign b_ready = grant_b ? b_valid : 4'b0;

    always @(posedge clk) begin
        if (!rst_n) begin
            prefer_b <= 1'b0;
            a_ahead  <= 4'sd0;
        end else begin
            if (enable && can_a && can_b && conflict && a_ahead == 0)
                prefer_b <= !prefer_b;
            if (!pair_lock) begin
                a_ahead <= 4'sd0;
            end else begin
                case ({grant_a, grant_b})
                    2'b10: a_ahead <= a_ahead + 4'sd1;
                    2'b01: a_ahead <= a_ahead - 4'sd1;
                    default: ;
                endcase
            end
        end
    end

    for (genvar bank = 0; bank < 4; bank++) begin : port
        reg [3:0] owners;
        reg [2:0] count;
        reg request_valid;
        reg [ROW_W-1:0] request_row;
        wire reply = rst_n && count != 0 && bank_rsp_valid[bank];
        wire owner = owners[0];
        wire pop = reply && (owner ? b_rsp_ready[bank] : a_rsp_ready[bank]);
        wire choose_b = b_ready[bank];
        wire push = a_ready[bank] || b_ready[bank];
        wire [2:0] remaining = count - {2'b0, pop};

        assign bank_busy[bank] = (count != 0);
        assign available[bank] = count != 4 && (!request_valid || bank_ready[bank]);
        assign bank_valid[bank] = rst_n && request_valid;
        assign bank_row[bank*ROW_W +: ROW_W] = request_row;
        assign a_rsp_valid[bank] = reply && !owner;
        assign b_rsp_valid[bank] = reply && owner;
        assign bank_rsp_ready[bank] =
            rst_n && count != 0 && (owner ? b_rsp_ready[bank] : a_rsp_ready[bank]);

        always @(posedge clk) begin
            if (!rst_n) begin
                count <= 0;
                request_valid <= 0;
            end else begin
                count <= remaining + {2'b0, push};
                if (push) begin
                    request_valid <= 1;
                    request_row <= choose_b ? b_row[bank*ROW_W +: ROW_W] :
                                              a_row[bank*ROW_W +: ROW_W];
                end else if (bank_ready[bank]) request_valid <= 0;
                if (pop) owners <= {1'b0, owners[3:1]};
                if (push) owners[remaining[1:0]] <= choose_b;
            end
        end
    end
endmodule
