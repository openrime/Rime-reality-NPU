`timescale 1ns/1ps
module opennpu_axi_read_stream #(
    parameter integer ADDR_W = 32,
    parameter integer MAX_BURST_BEATS = 16
) (
    input wire clk,
    input wire rst_n,
    input wire cmd_valid,
    output wire cmd_ready,
    input wire [ADDR_W-1:0] cmd_addr,
    input wire [31:0] cmd_beat_count,
    output wire d_valid,
    input wire d_ready,
    output wire [127:0] d_data,
    output wire [1:0] d_resp,
    output wire d_last,
    output wire [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire [3:0] m_axi_arid,
    output wire m_axi_arlock,
    output wire [3:0] m_axi_arcache,
    output wire [2:0] m_axi_arprot,
    output wire [3:0] m_axi_arqos,
    output wire m_axi_arvalid,
    input wire m_axi_arready,
    input wire [127:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire [3:0] m_axi_rid,
    input wire m_axi_rlast,
    input wire m_axi_rvalid,
    output wire m_axi_rready,
    input wire r_commit_ready,
    output wire r_response_valid,
    output wire ar_accepted,
    output wire r_terminal_accepted,
    output wire r_response_error,
    output reg issue_done,
    output reg all_data_consumed,
    output wire internal_empty,
    output wire busy,
    output wire done_valid,
    input wire done_ready,
    output reg [2:0] done_status,
    output wire protocol_fault,
    output reg [2:0] fault_status
);
    // A dedicated state bit drives fetch_fatal and the top task interlock.
    // Keep fault detection on its original edge, including a coincident
    // final output handshake. No status or request is delayed.
    localparam [2:0] IDLE=0, ACTIVE=1, COMPLETE=2, FAULT=4;
    (* fsm_encoding = "none" *) reg [2:0] state;

    reg [ADDR_W-1:0] issue_address;
    reg [31:0] issue_remaining;
    reg [8:0] issue_beats;
    reg fault_ar_pending;

    // 4-deep outstanding AR metadata queue
    reg [8:0] queued_beats [0:3];
    reg [3:0] queued_tail;
    reg [1:0] read_index, write_index;
    reg [2:0] outstanding;
    reg [8:0] received;
    reg burst_error;

    // 8-beat elastic data skid buffer
    reg [3:0] data_count;
    wire data_full = data_count != 0;
    reg [130:0] returned_word [0:7];
    reg [2:0] word_head, word_tail;
    wire [130:0] presented = returned_word[word_head];
    wire [ADDR_W+32:0] last_address = {{33{1'b0}},cmd_addr} +
        ({{(ADDR_W+1){1'b0}},cmd_beat_count} << 4) - 1'b1;
    wire bad_alignment = |cmd_addr[3:0];
    wire bad_range = |last_address[ADDR_W+32:ADDR_W];

    function automatic [8:0] choose_burst;
        input [ADDR_W-1:0] addr;
        input [31:0] count;
        reg [31:0] chosen;
        reg [12:0] bytes_to_boundary;
        begin
            bytes_to_boundary = 13'd4096 - {1'b0,addr[11:0]};
            chosen = count;
            if (chosen > MAX_BURST_BEATS) chosen = MAX_BURST_BEATS;
            if (chosen > ({23'd0, bytes_to_boundary[12:4]})) chosen = {23'd0, bytes_to_boundary[12:4]};
            choose_burst = chosen[8:0];
        end
    endfunction

    wire [31:0] issue_beats_u32 = {23'b0,issue_beats};
    wire [31:0] following_remaining = issue_remaining - issue_beats_u32;
    wire final_ar = following_remaining == 0;
    wire [ADDR_W-1:0] following_address = issue_address +
        ({{(ADDR_W-9){1'b0}},issue_beats} << 4);
    assign cmd_ready = state == IDLE;
    assign busy = state != IDLE;
    assign done_valid = state == COMPLETE;
    assign protocol_fault = state[2];
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) assert (protocol_fault == (state == FAULT));
`endif
    assign internal_empty = !data_full;
    assign m_axi_araddr = issue_address;
    assign m_axi_arlen = issue_beats[7:0] - 8'd1;
    assign m_axi_arsize = 3'd4;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arid = 0;
    assign m_axi_arlock = 0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot = 0;
    assign m_axi_arqos = 0;
    assign m_axi_arvalid = ((state == ACTIVE) && !issue_done && (outstanding < 3'd4)) ||
                           ((state == FAULT) && fault_ar_pending);
    assign ar_accepted = m_axi_arvalid && m_axi_arready;

    assign d_valid = data_full;
    assign d_data = presented[130:3];
    assign d_resp = presented[2:1];
    assign d_last = presented[0];
    wire output_fire = d_valid && d_ready;
    wire data_ready = data_count != 4'd8;
    wire receiving = (state == ACTIVE) && (outstanding != 0);
    wire expected_last = received == queued_beats[read_index]-1'b1;
    wire malformed = (m_axi_rid != 0) || (m_axi_rlast != expected_last);
    assign m_axi_rready = receiving && data_ready && (!expected_last || r_commit_ready);
    wire read_fire = m_axi_rvalid && m_axi_rready;
    assign r_response_valid = receiving && data_ready && m_axi_rvalid && expected_last && !malformed;
    assign r_terminal_accepted = r_response_valid && r_commit_ready;
    assign r_response_error = burst_error || (m_axi_rresp != 0);
    wire buffer_push = read_fire && !malformed;
    wire [130:0] incoming_data = {m_axi_rdata, m_axi_rresp, expected_last && queued_tail[read_index]};

    always @(posedge clk) begin
        if (!rst_n || (state==IDLE && cmd_valid) || (read_fire && malformed)) begin
            word_head <= 0;
            word_tail <= 0;
        end else begin
            if (output_fire) word_head <= word_head + 3'd1;
            if (buffer_push) word_tail <= word_tail + 3'd1;
        end
        if (buffer_push) returned_word[word_tail] <= incoming_data;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            issue_address <= 0; issue_remaining <= 0; issue_beats <= 0;
            fault_ar_pending <= 0;
            queued_beats[0] <= 0; queued_beats[1] <= 0; queued_beats[2] <= 0; queued_beats[3] <= 0;
            queued_tail <= 0;
            read_index <= 0; write_index <= 0;
            outstanding <= 0; received <= 0; burst_error <= 0;
            data_count <= 0; issue_done <= 0; all_data_consumed <= 0;
            done_status <= 0; fault_status <= 0;
        end else begin
            case ({buffer_push, output_fire})
                2'b10: data_count <= data_count + 4'd1;
                2'b01: data_count <= data_count - 4'd1;
                default: ;
            endcase

            case ({ar_accepted, r_terminal_accepted})
                2'b10: outstanding <= outstanding + 3'd1;
                2'b01: outstanding <= outstanding - 3'd1;
                default: ;
            endcase

            if (ar_accepted) begin
                queued_beats[write_index] <= issue_beats;
                queued_tail[write_index] <= final_ar;
                write_index <= write_index + 2'd1;
                if (final_ar) issue_done <= 1;
                if (state == ACTIVE && !final_ar) begin
                    issue_address <= following_address;
                    issue_remaining <= following_remaining;
                    issue_beats <= choose_burst(following_address, following_remaining);
                end
            end

            case (state)
                IDLE: if (cmd_valid) begin
                    issue_address <= cmd_addr;
                    issue_remaining <= cmd_beat_count;
                    issue_beats <= choose_burst(cmd_addr, cmd_beat_count);
                    read_index <= 0; write_index <= 0;
                    outstanding <= 0; received <= 0; burst_error <= 0;
                    data_count <= 0; issue_done <= 0; all_data_consumed <= 0;
                    done_status <= 0; fault_status <= 0;
                    if (cmd_beat_count == 0) begin
                        issue_done <= 1; all_data_consumed <= 1; state <= COMPLETE;
                    end else if (bad_alignment || bad_range) begin
                        issue_done <= 1; all_data_consumed <= 1;
                        done_status <= {1'b0, bad_range, bad_alignment};
                        state <= COMPLETE;
                    end else begin
                        state <= ACTIVE;
                    end
                end
                ACTIVE: begin
                    if (read_fire) begin
                        if (malformed) begin
                            fault_status <= {(expected_last && !m_axi_rlast),
                                (!expected_last && m_axi_rlast), (m_axi_rid != 0)};
                            fault_ar_pending <= m_axi_arvalid && !m_axi_arready;
                            data_count <= 0;
                            state <= FAULT;
                        end else begin
                            done_status[2] <= done_status[2] || (m_axi_rresp != 0);
                            if (expected_last) begin
                                received <= 0;
                                burst_error <= 0;
                                read_index <= read_index + 2'd1;
                            end else begin
                                received <= received + 9'd1;
                                burst_error <= burst_error || (m_axi_rresp != 0);
                            end
                        end
                    end
                    if (output_fire && d_last) begin
                        all_data_consumed <= 1;
                        state <= COMPLETE;
                    end
                end
                COMPLETE: if (done_ready) state <= IDLE;
                FAULT: if (ar_accepted) fault_ar_pending <= 0;
                default: state <= FAULT;
            endcase
        end
    end
endmodule
