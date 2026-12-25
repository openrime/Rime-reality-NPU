`timescale 1ns/1ps
module opennpu_axi_write_stream #(
    parameter integer ADDR_W = 32,
    parameter integer MAX_BURST_BEATS = 16
) (
    input  wire clk,
    input  wire rst_n,
    input  wire cmd_valid,
    output wire cmd_ready,
    input  wire [ADDR_W-1:0] cmd_addr,
    input  wire [31:0] cmd_beat_count,
    input  wire s_valid,
    output wire s_ready,
    input  wire [127:0] s_data,
    input  wire [15:0] s_strb,
    output wire [ADDR_W-1:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire [3:0] m_axi_awid,
    output wire m_axi_awlock,
    output wire [3:0] m_axi_awcache,
    output wire [2:0] m_axi_awprot,
    output wire [3:0] m_axi_awqos,
    output wire m_axi_awvalid,
    input  wire m_axi_awready,
    output wire [127:0] m_axi_wdata,
    output wire [15:0] m_axi_wstrb,
    output wire m_axi_wlast,
    output wire m_axi_wvalid,
    input  wire m_axi_wready,
    input  wire [1:0] m_axi_bresp,
    input  wire [3:0] m_axi_bid,
    input  wire m_axi_bvalid,
    output wire m_axi_bready,
    input  wire b_commit_ready,
    output wire b_response_valid,
    output wire aw_accepted,
    output wire b_accepted,
    output wire b_error_event,
    output reg issue_done,
    output reg all_data_sent,
    output wire busy,
    output wire done_valid,
    input  wire done_ready,
    output reg [3:0] done_status
);
    localparam [1:0] IDLE=0, ACTIVE=1, COMPLETE=2;
    reg [1:0] state;

    // AW channel generator
    reg [ADDR_W-1:0] aw_addr_q;
    reg [31:0] aw_rem;
    reg [8:0] aw_beats;
    reg [2:0] b_outstanding; // accepted AWs awaiting B (0..4)

    // 4-deep burst length queue from AW to W channel
    reg [8:0] wq_beats [0:3];
    reg [1:0] wq_head, wq_tail;
    reg [2:0] wq_count;
    reg [8:0] w_sent;
    reg [31:0] w_rem;

    // 2-entry elastic W data buffer
    reg [127:0] wbuf_data [0:1];
    reg [15:0]  wbuf_strb [0:1];
    reg wbuf_head, wbuf_tail;
    reg [1:0] wbuf_count;

    wire [ADDR_W+32:0] last_address = {{33{1'b0}}, cmd_addr} +
        ({{(ADDR_W+1){1'b0}}, cmd_beat_count} << 4) - 1'b1;
    wire bad_alignment = |cmd_addr[3:0];
    wire bad_range = |last_address[ADDR_W+32:ADDR_W];

    function automatic [8:0] choose_burst;
        input [ADDR_W-1:0] addr;
        input [31:0] count;
        reg [31:0] chosen;
        reg [12:0] bytes_to_boundary;
        begin
            bytes_to_boundary = 13'd4096 - {1'b0, addr[11:0]};
            chosen = count;
            if (chosen > MAX_BURST_BEATS) chosen = MAX_BURST_BEATS;
            if (chosen > ({23'd0, bytes_to_boundary[12:4]})) chosen = {23'd0, bytes_to_boundary[12:4]};
            choose_burst = chosen[8:0];
        end
    endfunction

    wire [31:0] aw_beats_u32 = {23'b0, aw_beats};
    wire [31:0] next_aw_rem = aw_rem - aw_beats_u32;
    wire [ADDR_W-1:0] next_aw_addr = aw_addr_q + ({{(ADDR_W-9){1'b0}}, aw_beats} << 4);

    assign cmd_ready = state == IDLE;
    assign busy = state != IDLE;
    assign done_valid = state == COMPLETE;

    assign m_axi_awaddr = aw_addr_q;
    assign m_axi_awlen = aw_beats[7:0] - 8'd1;
    assign m_axi_awsize = 3'd4;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awid = 4'b0000;
    assign m_axi_awlock = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot = 3'b000;
    assign m_axi_awqos = 4'b0000;
    assign m_axi_awvalid = (state == ACTIVE) && !issue_done && (b_outstanding < 3'd4) && (wq_count < 3'd4);
    assign aw_accepted = m_axi_awvalid && m_axi_awready;

    assign s_ready = (state == ACTIVE) && !all_data_sent && (wbuf_count < 2'd2) && (w_rem > {30'b0, wbuf_count});
    wire source_fire = s_valid && s_ready;

    assign m_axi_wvalid = (state == ACTIVE) && (wq_count != 0) && (wbuf_count != 0);
    assign m_axi_wdata = wbuf_data[wbuf_head];
    assign m_axi_wstrb = wbuf_strb[wbuf_head];
    assign m_axi_wlast = m_axi_wvalid && (w_sent == wq_beats[wq_head] - 9'd1);
    wire write_fire = m_axi_wvalid && m_axi_wready;
    wire w_burst_done = write_fire && m_axi_wlast;

    assign b_response_valid = (state == ACTIVE) && (b_outstanding != 0) && m_axi_bvalid;
    assign m_axi_bready = (state == ACTIVE) && (b_outstanding != 0) && b_commit_ready;
    assign b_accepted = m_axi_bvalid && m_axi_bready;
    assign b_error_event = b_accepted && ((m_axi_bresp != 0) || (m_axi_bid != 0));

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            aw_addr_q <= 0; aw_rem <= 0; aw_beats <= 0;
            b_outstanding <= 0;
            wq_beats[0] <= 0; wq_beats[1] <= 0; wq_beats[2] <= 0; wq_beats[3] <= 0;
            wq_head <= 0; wq_tail <= 0; wq_count <= 0;
            w_sent <= 0; w_rem <= 0;
            wbuf_head <= 0; wbuf_tail <= 0; wbuf_count <= 0;
            issue_done <= 0; all_data_sent <= 0; done_status <= 0;
        end else begin
            case (state)
                IDLE: if (cmd_valid) begin
                    issue_done <= 0; all_data_sent <= 0; done_status <= 0;
                    b_outstanding <= 0; wq_head <= 0; wq_tail <= 0; wq_count <= 0;
                    w_sent <= 0; wbuf_head <= 0; wbuf_tail <= 0; wbuf_count <= 0;
                    aw_addr_q <= cmd_addr; aw_rem <= cmd_beat_count; w_rem <= cmd_beat_count;
                    if (cmd_beat_count == 0) begin
                        issue_done <= 1; all_data_sent <= 1; state <= COMPLETE;
                    end else if (bad_alignment || bad_range) begin
                        done_status <= {2'b00, bad_range, bad_alignment};
                        issue_done <= 1; all_data_sent <= 1; state <= COMPLETE;
                    end else begin
                        aw_beats <= choose_burst(cmd_addr, cmd_beat_count);
                        state <= ACTIVE;
                    end
                end
                ACTIVE: begin
                    // AW issue
                    if (aw_accepted) begin
                        wq_beats[wq_tail] <= aw_beats;
                        wq_tail <= wq_tail + 2'd1;
                        if (next_aw_rem == 0) begin
                            issue_done <= 1;
                            aw_rem <= 0;
                        end else begin
                            aw_addr_q <= next_aw_addr;
                            aw_rem <= next_aw_rem;
                            aw_beats <= choose_burst(next_aw_addr, next_aw_rem);
                        end
                    end
                    case ({aw_accepted, w_burst_done})
                        2'b10: wq_count <= wq_count + 3'd1;
                        2'b01: wq_count <= wq_count - 3'd1;
                        default: ;
                    endcase
                    case ({aw_accepted, b_accepted})
                        2'b10: b_outstanding <= b_outstanding + 3'd1;
                        2'b01: b_outstanding <= b_outstanding - 3'd1;
                        default: ;
                    endcase

                    // W buffer
                    if (source_fire) begin
                        wbuf_data[wbuf_tail] <= s_data;
                        wbuf_strb[wbuf_tail] <= s_strb;
                        wbuf_tail <= !wbuf_tail;
                    end
                    if (write_fire) begin
                        wbuf_head <= !wbuf_head;
                        w_rem <= w_rem - 32'd1;
                        if (w_rem == 32'd1) all_data_sent <= 1;
                        if (m_axi_wlast) begin
                            w_sent <= 0;
                            wq_head <= wq_head + 2'd1;
                        end else begin
                            w_sent <= w_sent + 9'd1;
                        end
                    end
                    case ({source_fire, write_fire})
                        2'b10: wbuf_count <= wbuf_count + 2'd1;
                        2'b01: wbuf_count <= wbuf_count - 2'd1;
                        default: ;
                    endcase

                    // B response
                    if (b_accepted) begin
                        done_status[2] <= done_status[2] || (m_axi_bresp != 0);
                        done_status[3] <= done_status[3] || (m_axi_bid != 0);
                    end

                    // Done once all AW issued, all W sent, and final B received
                    if (issue_done && all_data_sent &&
                        ((b_outstanding == 0) || (b_outstanding == 3'd1 && b_accepted && !aw_accepted))) begin
                        state <= COMPLETE;
                    end
                end
                COMPLETE: if (done_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
