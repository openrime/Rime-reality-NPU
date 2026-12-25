`timescale 1ns/1ps
module opennpu_async_fifo #(
    parameter integer WIDTH = 768,
    parameter integer LOG_DEPTH = 3   // at least 2
) (
    input wire write_resetn, read_resetn,
    input wire write_clk, input wire in_valid, output wire in_ready,
    input wire [WIDTH-1:0] in_data,
    input wire read_clk, output reg out_valid, input wire out_ready,
    output reg [WIDTH-1:0] out_data
);
    localparam integer PTR_W = LOG_DEPTH+1;
    localparam [PTR_W-1:0] FULL_MASK = {2'b11,{(LOG_DEPTH-1){1'b0}}};
    reg [WIDTH-1:0] memory[0:(1<<LOG_DEPTH)-1];
    reg [PTR_W-1:0] write_ptr, write_gray, read_ptr, read_gray;
    (* ASYNC_REG="TRUE" *) reg [PTR_W-1:0] write_sync1, write_sync2;
    (* ASYNC_REG="TRUE" *) reg [PTR_W-1:0] read_sync1, read_sync2;
    (* ASYNC_REG="TRUE" *) reg [1:0] write_reset_pipe, read_reset_pipe;

    always @(posedge write_clk or negedge write_resetn)
        if (!write_resetn) write_reset_pipe <= 0;
        else write_reset_pipe <= {write_reset_pipe[0],1'b1};
    always @(posedge read_clk or negedge read_resetn)
        if (!read_resetn) read_reset_pipe <= 0;
        else read_reset_pipe <= {read_reset_pipe[0],1'b1};

    wire write_run = write_reset_pipe[1];
    wire read_run = read_reset_pipe[1];
    wire memory_full = write_gray == (read_sync2 ^ FULL_MASK);
    wire memory_empty = read_gray == write_sync2;
    assign in_ready = write_run && !memory_full;
    wire push = in_valid && in_ready;
    // Returning this slot to the writer is safe once the word is captured in
    // out_data. The output register provides one elastic slot beyond the RAM.
    wire fetch = read_run && !memory_empty && (!out_valid || out_ready);
    wire [PTR_W-1:0] write_next = write_ptr + 1'b1;
    wire [PTR_W-1:0] read_next = read_ptr + 1'b1;

    always @(posedge write_clk) if (push)
        memory[write_ptr[LOG_DEPTH-1:0]] <= in_data;
    always @(posedge read_clk) if (fetch)
        out_data <= memory[read_ptr[LOG_DEPTH-1:0]];

    always @(posedge write_clk or negedge write_run) begin
        if (!write_run) begin
            write_ptr <= 0; write_gray <= 0;
            read_sync1 <= 0; read_sync2 <= 0;
        end else begin
            read_sync1 <= read_gray;
            read_sync2 <= read_sync1;
            if (push) begin
                write_ptr <= write_next;
                write_gray <= write_next ^ (write_next >> 1);
            end
        end
    end
    always @(posedge read_clk or negedge read_run) begin
        if (!read_run) begin
            read_ptr <= 0; read_gray <= 0;
            write_sync1 <= 0; write_sync2 <= 0;
            out_valid <= 0;
        end else begin
            write_sync1 <= write_gray;
            write_sync2 <= write_sync1;
            if (!out_valid || out_ready) out_valid <= fetch;
            if (fetch) begin
                read_ptr <= read_next;
                read_gray <= read_next ^ (read_next >> 1);
            end
        end
    end
endmodule
