`timescale 1ns/1ps
module opennpu_dma_rows (
    input wire clk, rst_n,
    input wire cmd_valid,
    output wire cmd_ready,
    input wire [15:0] cmd_rows,
    input wire [31:0] cmd_ddr, cmd_sram,
    input wire [19:0] ddr_pitch, sram_pitch,
    output wire row_valid,
    input wire row_ready,
    output wire [31:0] row_ddr, row_sram,
    input wire row_done, row_error,
    output wire row_done_ready,
    output wire done_valid, done_error,
    input wire done_ready
);
    localparam [1:0] IDLE=0, WAIT_ROW=1, ISSUE_ROW=2;
    reg [1:0] state;
    reg [15:0] remaining;
    reg [31:0] ddr_cursor, sram_cursor;
    wire final_row = remaining==1 || row_error;

    assign cmd_ready = state==IDLE && row_ready;
    assign row_valid = state==IDLE ? cmd_valid : state==ISSUE_ROW;
    assign row_ddr = state==IDLE ? cmd_ddr : ddr_cursor;
    assign row_sram = state==IDLE ? cmd_sram : sram_cursor;
    assign row_done_ready = state==IDLE ? done_ready : state==WAIT_ROW && (!final_row || done_ready);
    assign done_valid = row_done && (state==IDLE || (state==WAIT_ROW && final_row));
    assign done_error = row_error;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            remaining <= 0;
            ddr_cursor <= 0;
            sram_cursor <= 0;
        end else case (state)
            IDLE: if (cmd_valid && cmd_ready && cmd_rows!=0) begin
                state <= WAIT_ROW;
                remaining <= cmd_rows;
                ddr_cursor <= cmd_ddr;
                sram_cursor <= cmd_sram;
            end
            WAIT_ROW: if (row_done && row_done_ready) begin
                if (final_row) state <= IDLE;
                else begin
                    state <= ISSUE_ROW;
                    remaining <= remaining-1'b1;
                    ddr_cursor <= ddr_cursor+{12'd0,ddr_pitch};
                    sram_cursor <= sram_cursor+{12'd0,sram_pitch};
                end
            end
            ISSUE_ROW: if (row_ready) state <= WAIT_ROW;
            default: state <= IDLE;
        endcase
    end
endmodule
