`timescale 1ns/1ps
module opennpu_vpu_imem_loader #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter integer IMEM_DEPTH      = 256,
    parameter integer TAG_SLOTS       = 16
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         task_start = 1'b0,// accepted top-level task_valid && task_ready clear
    input  wire         vpu_busy,
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire         cmd_invalidate_tag,// w[1][1]: OP20_FLAG_INVALIDATE_TAG
    input  wire [31:0]  cmd_ddr_byte,     // w[2]: 16B-aligned DDR source address
    input  wire [7:0]   cmd_imem_dst,     // w[3][7:0]: destination IMEM word (0..IMEM_DEPTH-1)
    input  wire [8:0]   cmd_num_words,    // w[4][8:0]: 1..IMEM_DEPTH instructions
    input  wire [31:0]  cmd_hash32,       // w[5]: kernel_hash32
    output wire         done_valid,
    input  wire         done_ready,
    output reg          done_error,
    output reg  [31:0]  resident_hash32,
    // Active ownership indicator (muxes HP0 read port during OP20)
    output wire         busy,
    input  wire [7:0]   chk_start_pc,
    input  wire [8:0]   chk_num_words,
    input  wire [31:0]  chk_hash32,
    output reg          chk_hash_ok,
    // AXI HP0 Read Master
    output wire [31:0]  araddr,
    output wire [7:0]   arlen,
    output wire         arvalid,
    input  wire         arready,
    input  wire [127:0] rdata,
    input  wire [1:0]   rresp,
    input  wire         rlast,
    input  wire         rvalid,
    output wire         rready,
    // VPU Private IMEM Write Port
    output reg          imem_wr_en,
    output reg  [7:0]   imem_wr_addr,
    output reg  [63:0]  imem_wr_data
);
    localparam [1:0] S_IDLE = 2'd0, S_AR = 2'd1, S_DATA = 2'd2, S_DONE = 2'd3;
    reg [1:0]  state;
    reg [31:0] cur_addr;
    reg [7:0]  cur_imem;
    reg [7:0]  req_imem_base;
    reg [8:0]  req_num_words;
    reg [31:0] req_hash32;
    reg        req_inval;
    reg [8:0]  words_left;
    reg [7:0]  beats_left;
    reg [7:0]  burst_beats_left;
    reg        hi_pending;
    reg [63:0] hi_word;

    // 16-slot IMEM segment tag table
    reg        tag_valid [0:TAG_SLOTS-1];
    reg [7:0]  tag_base  [0:TAG_SLOTS-1];
    reg [8:0]  tag_len   [0:TAG_SLOTS-1];
    reg [31:0] tag_hash  [0:TAG_SLOTS-1];
    reg [3:0]  tag_rr_ptr;

    wire [9:0] chk_end = {2'd0, chk_start_pc} + {1'b0, chk_num_words};
    always @* begin
        chk_hash_ok = 1'b0;
        if (!task_start && !busy && (chk_hash32 != 32'd0) && (chk_num_words != 9'd0)) begin
            for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin : tag_lk
                if (tag_valid[s] &&
                    (tag_hash[s] == chk_hash32) &&
                    (tag_base[s] <= chk_start_pc) &&
                    (chk_end <= ({2'd0, tag_base[s]} + {1'b0, tag_len[s]}))) begin
                    chk_hash_ok = 1'b1;
                end
            end
        end
    end

    wire [8:0] beats_to_4k = 9'd256 - {1'b0, cur_addr[11:4]};
    wire [8:0] cap_max     = (MAX_BURST_BEATS > 256) ? 9'd256 : 9'(MAX_BURST_BEATS);
    wire [8:0] b_rem_ext   = {1'b0, beats_left};
    wire [8:0] min1        = (b_rem_ext < beats_to_4k) ? b_rem_ext : beats_to_4k;
    wire [8:0] burst_len   = (min1 < cap_max) ? min1 : cap_max;

    assign cmd_ready  = rst_n && !task_start && (state == S_IDLE) && !vpu_busy;
    wire   op20_fire  = cmd_valid && cmd_ready;
    assign busy       = (state != S_IDLE);
    assign arvalid    = rst_n && (state == S_AR);
    assign araddr     = cur_addr;
    assign arlen      = burst_len[7:0] - 8'd1;
    assign rready     = rst_n && (state == S_DATA) && !hi_pending;
    assign done_valid = rst_n && (state == S_DONE);

    wire [9:0] new_base10 = {2'd0, req_imem_base};
    wire [9:0] new_end10  = {2'd0, req_imem_base} + {1'b0, req_num_words};

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            cur_addr         <= 32'd0;
            cur_imem         <= 8'd0;
            req_imem_base    <= 8'd0;
            req_num_words    <= 9'd0;
            req_hash32       <= 32'd0;
            req_inval        <= 1'b0;
            words_left       <= 9'd0;
            beats_left       <= 8'd0;
            burst_beats_left <= 8'd0;
            hi_pending       <= 1'b0;
            hi_word          <= 64'd0;
            imem_wr_en       <= 1'b0;
            imem_wr_addr     <= 8'd0;
            imem_wr_data     <= 64'd0;
            done_error       <= 1'b0;
            resident_hash32  <= 32'd0;
            tag_rr_ptr       <= 4'd0;
            for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin
                tag_valid[s] <= 1'b0;
                tag_base[s]  <= 8'd0;
                tag_len[s]   <= 9'd0;
                tag_hash[s]  <= 32'd0;
            end
        end else if (task_start) begin
            state            <= S_IDLE;
            hi_pending       <= 1'b0;
            imem_wr_en       <= 1'b0;
            done_error       <= 1'b0;
            resident_hash32  <= 32'd0;
            tag_rr_ptr       <= 4'd0;
            for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin
                tag_valid[s] <= 1'b0;
                tag_base[s]  <= 8'd0;
                tag_len[s]   <= 9'd0;
                tag_hash[s]  <= 32'd0;
            end
        end else begin
            imem_wr_en <= 1'b0;
            case (state)
                S_IDLE: begin
                    hi_pending <= 1'b0;
                    if (op20_fire) begin
                        cur_addr      <= cmd_ddr_byte;
                        cur_imem      <= cmd_imem_dst;
                        req_imem_base <= cmd_imem_dst;
                        req_num_words <= cmd_num_words;
                        req_hash32    <= cmd_hash32;
                        req_inval     <= cmd_invalidate_tag;
                        words_left    <= cmd_num_words;
                        beats_left    <= cmd_num_words[8:1] + {7'd0, cmd_num_words[0]};
                        done_error    <= 1'b0;
                        if (cmd_invalidate_tag) begin
                            // on any accepted invalidate request (even if cmd_num_words == 0), matching anchored contract!
                            tag_rr_ptr      <= 4'd0;
                            resident_hash32 <= 32'd0;
                            for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin
                                tag_valid[s] <= 1'b0;
                            end
                        end
                        if ((cmd_num_words == 9'd0) || (({2'd0, cmd_imem_dst} + {1'b0, cmd_num_words}) > 10'(IMEM_DEPTH))) begin
                            // Ordinary (!cmd_invalidate_tag) illegal/zero-length descriptor preserves existing valid tags!
                            done_error <= 1'b1;
                            state      <= S_DONE;
                        end else begin
                            // Immediately invalidate overlapping entries before overwriting IMEM!
                            if (!cmd_invalidate_tag) begin
                                for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin : inv_blk
                                    reg [9:0] s_base10, s_end10, c_base10, c_end10;
                                    s_base10 = {2'd0, tag_base[s]};
                                    s_end10  = {2'd0, tag_base[s]} + {1'b0, tag_len[s]};
                                    c_base10 = {2'd0, cmd_imem_dst};
                                    c_end10  = {2'd0, cmd_imem_dst} + {1'b0, cmd_num_words};
                                    if (tag_valid[s] && (s_base10 < c_end10) && (c_base10 < s_end10)) begin
                                        tag_valid[s] <= 1'b0;
                                    end
                                end
                            end
                            state <= S_AR;
                        end
                    end
                end
                S_AR: begin
                    if (arready) begin
                        burst_beats_left <= burst_len[7:0];
                        cur_addr         <= cur_addr + {20'd0, burst_len[7:0], 4'd0};
                        state            <= S_DATA;
                    end
                end
                S_DATA: begin
                    if (hi_pending) begin
                        imem_wr_en   <= 1'b1;
                        imem_wr_addr <= cur_imem;
                        imem_wr_data <= hi_word;
                        cur_imem     <= cur_imem + 8'd1;
                        words_left   <= words_left - 9'd1;
                        hi_pending   <= 1'b0;
                        if (burst_beats_left == 8'd0) begin
                            if (beats_left == 8'd0) state <= S_DONE;
                            else                    state <= S_AR;
                        end
                    end else if (rvalid) begin
                        // H3: Verify BOTH RRESP==OKAY and exact RLAST on every AXI burst beat!
                        if ((rresp != 2'b00) || (rlast != (burst_beats_left == 8'd1))) done_error <= 1'b1;
                        imem_wr_en       <= 1'b1;
                        imem_wr_addr     <= cur_imem;
                        imem_wr_data     <= rdata[63:0];
                        cur_imem         <= cur_imem + 8'd1;
                        words_left       <= words_left - 9'd1;
                        beats_left       <= beats_left - 8'd1;
                        burst_beats_left <= burst_beats_left - 8'd1;
                        if (words_left > 9'd1) begin
                            hi_pending <= 1'b1;
                            hi_word    <= rdata[127:64];
                        end else begin
                            if (burst_beats_left == 8'd1) begin
                                if (beats_left == 8'd1) state <= S_DONE;
                                else                    state <= S_AR;
                            end
                        end
                    end
                end
                S_DONE: begin
                    if (done_ready) begin
                        if (!done_error && (req_hash32 != 32'd0)) begin
                            reg        found_free;
                            reg [3:0]  pick_slot;
                            found_free = 1'b0;
                            pick_slot  = tag_rr_ptr;
                            for (integer s = 0; s < TAG_SLOTS; s = s + 1) begin
                                if (!found_free && !tag_valid[s]) begin
                                    found_free = 1'b1;
                                    pick_slot  = s[3:0];
                                end
                            end
                            tag_valid[pick_slot] <= 1'b1;
                            tag_base[pick_slot]  <= req_imem_base;
                            tag_len[pick_slot]   <= req_num_words;
                            tag_hash[pick_slot]  <= req_hash32;
                            resident_hash32      <= req_hash32;
                            if (!found_free) tag_rr_ptr <= tag_rr_ptr + 4'd1;
                        end
                        state <= S_IDLE;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && task_start) begin
        assert ((state == S_IDLE) && !vpu_busy)
            else $fatal(1, "opennpu_vpu_imem_loader: task_start asserted while loader/VPU busy");
    end
`endif
endmodule
