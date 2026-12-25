`timescale 1ns/1ps
module opennpu_vpu_vec_fifo16 #(
    parameter integer DATA_W = 256,
    parameter bit     USE_CONST_LOAD = 1
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              clear,
    input  wire              const_load = 1'b0,
    input  wire [DATA_W-1:0] const_data = {DATA_W{1'b0}},
    input  wire              push,
    input  wire [DATA_W-1:0] din,
    input  wire              pop,
    output wire              out_valid,
    output wire [DATA_W-1:0] out_data,
    output wire [4:0]        count
);
    reg [DATA_W-1:0] mem [0:15];
    reg [DATA_W-1:0] out_q;
    reg [3:0] head, tail;
    reg [4:0] cnt;

    assign out_valid = (cnt != 5'd0);
    assign out_data  = out_q;
    assign count     = cnt;

    wire              do_push   = push && (cnt < 5'd16);
    wire              do_pop    = pop  && (cnt != 5'd0);
    wire [3:0]        head_next = head + 4'd1;
    wire              ld_const  = USE_CONST_LOAD && clear && const_load;
    // non-constant source. A late pop can enable the load but cannot steer
    // any data bit. A push at full is rejected even on a simultaneous pop.
    wire              use_mem   = |cnt[4:1];
    wire              out_q_en  = clear ? (USE_CONST_LOAD && const_load) :
                                  use_mem ? pop : (push && (!cnt[0] || pop));
    wire [DATA_W-1:0] out_q_nxt = ld_const ? const_data : (use_mem ? mem[head_next] : din);

    always @(posedge clk) begin
        if (!rst_n) begin
            head <= 4'd0;
            tail <= 4'd0;
            cnt  <= 5'd0;
        end else begin
            if (out_q_en) out_q <= out_q_nxt;
            if (clear) begin
                head <= 4'd0;
                tail <= 4'd0;
                cnt  <= 5'd0;
            end else begin
                if (do_push) begin
                    mem[tail] <= din;
                    tail      <= tail + 4'd1;
                end
                if (do_pop) head <= head_next;
                cnt <= cnt + (do_push ? 5'd1 : 5'd0) - (do_pop ? 5'd1 : 5'd0);
            end
        end
    end
endmodule
