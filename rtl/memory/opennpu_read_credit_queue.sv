`timescale 1ns/1ps
module opennpu_read_credit_queue #(parameter integer DATA_W=128) (
    input wire clk, rst_n, issue,
    output wire credit,
    input wire push,
    input wire [DATA_W-1:0] payload,
    output wire valid,
    input wire ready,
    output wire [DATA_W-1:0] data
);
    // Reserved includes both the BRAM pipeline and the entries already queued.
    // A response always has a slot when it comes out of the BRAM.
    reg [1:0] reserved, occupancy, head, tail;
    reg [DATA_W-1:0] entries [0:2];
    wire pop = valid && ready;
    wire [1:0] remaining = occupancy - {1'b0,pop};

    assign valid = rst_n && occupancy != 0;
    assign credit = reserved != 3;
    assign data = entries[head];

    always @(posedge clk) begin
        if (!rst_n) begin
            reserved <= 0;
            occupancy <= 0;
        end else begin
            case ({issue,pop})
                2'b10: reserved <= reserved + 2'd1;
                2'b01: reserved <= reserved - 2'd1;
                default: ;
            endcase
            occupancy <= remaining + {1'b0,push};
        end
    end

    // Do not drive 128-bit shifts from downstream ready. Only the
    // registered return pulse and tail steer entry writes. Pop moves
    // a local pointer, even when a new response arrives on this edge.
    always @(posedge clk) begin
        if (!rst_n) begin
            head <= 2'd0;
            tail <= 2'd0;
        end else begin
            if (pop) head <= (head == 2'd2) ? 2'd0 : head + 2'd1;
            if (push) tail <= (tail == 2'd2) ? 2'd0 : tail + 2'd1;
        end
    end
    for (genvar i=0; i<3; i++) begin: slot
        always @(posedge clk)
            if (push && tail == i) entries[i] <= payload;
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        assert (head < 3 && tail < 3 && occupancy <= reserved);
        assert (!push || occupancy != 3 || pop);
    end
`endif
endmodule
