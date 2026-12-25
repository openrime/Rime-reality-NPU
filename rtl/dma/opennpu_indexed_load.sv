`timescale 1ns/1ps
module opennpu_indexed_load #(
    parameter logic [32:0] DDR_LIMIT = 33'h080000000
) (
    input wire clk, rst_n,
    input wire cmd_valid,
    output wire cmd_ready,
    input wire [31:0] table_base,
    input wire [15:0] table_rows,
    input wire [23:0] row_stride,
    input wire [19:0] index_byte,
    input wire [31:0] row_bytes,
    output wire [3:0] rd_valid,
    input wire [3:0] rd_ready,
    output wire [55:0] rd_row,
    input wire [3:0] rsp_valid,
    output wire [3:0] rsp_ready,
    input wire [511:0] rsp_data,
    output wire load_valid,
    input wire load_ready,
    output reg [31:0] load_address,
    input wire load_done, load_error,
    output wire load_done_ready,
    output wire done_valid, done_error,
    input wire done_ready
);
    localparam [2:0] IDLE=0, READ=1, WAIT_INDEX=2, OFFSET=3, BOUNDS=4,
                     LOAD=5, WAIT_LOAD=6, REJECT=7;
    reg [2:0] state;
    reg [15:0] index;
    reg [39:0] offset;
    wire [1:0] bank = index_byte[5:4];
    wire [1:0] lane = index_byte[3:2];
    wire [3:0] wanted = 4'b0001 << bank;
    wire [127:0] bank_word = rsp_data[128*bank +: 128];
    wire [31:0] token = bank_word[32*lane +: 32];
    wire [40:0] begin_address = {9'd0, table_base} + {1'b0, offset};
    wire [40:0] end_address = begin_address + {9'd0, row_bytes};
    assign rd_row = {4{index_byte[19:6]}};
    assign cmd_ready = rst_n && state==IDLE;
    assign rd_valid = state==READ ? wanted : 0;
    assign rsp_ready = state==WAIT_INDEX ? wanted : 0;
    assign load_valid = state==LOAD;
    assign load_done_ready = state==WAIT_LOAD && done_ready;
    assign done_valid = state==REJECT || (state==WAIT_LOAD && load_done);
    assign done_error = state==REJECT || (state==WAIT_LOAD && load_error);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            index <= 0;
            offset <= 0;
            load_address <= 0;
        end else case (state)
            IDLE: if (cmd_valid) state <= READ;
            READ: if (|(rd_ready & wanted)) state <= WAIT_INDEX;
            WAIT_INDEX: if (|(rsp_valid & wanted)) begin
                index <= token[15:0];
                state <= token < {16'd0, table_rows} ? OFFSET : REJECT;
            end
            OFFSET: begin
                offset <= index * row_stride;
                state <= BOUNDS;
            end
            BOUNDS: begin
                load_address <= begin_address[31:0];
                state <= end_address <= {8'd0, DDR_LIMIT} ? LOAD : REJECT;
            end
            LOAD: if (load_ready) state <= WAIT_LOAD;
            WAIT_LOAD: if (load_done && done_ready) state <= IDLE;
            REJECT: if (done_ready) state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
