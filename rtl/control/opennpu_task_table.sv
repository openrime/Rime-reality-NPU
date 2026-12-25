`timescale 1ns/1ps
module opennpu_task_table #(
    parameter integer MAX_BURST_BEATS = 128,
    parameter logic [32:0] DDR_LIMIT  = 33'h080000000
) (
    input  wire        clk, rst_n, task_valid,
    output wire        task_ready,
    input  wire [31:0] task_table_address, task_page_count,
    input  wire [15:0] task_tag,
    output wire        busy, done_valid,
    input  wire        done_ready,
    output reg  [15:0] done_tag, done_status,
    output wire        fatal,
    output reg         read_owner_child,
    output reg  [31:0] pages_completed, page_index, program_writes,
    output reg  [63:0] task_cycles, fetch_bytes,
    output wire        child_cmd_valid,
    input  wire        child_cmd_ready,
    output reg  [31:0] child_cmd_addr,
    output reg  [47:0] child_cmd_counts,
    output reg  [10:0] child_physical_beats,
    input  wire        child_done_valid, child_done_error,
    output wire        child_done_ready,
    input  wire        child_fatal,
    input  wire [2:0]  child_fetch_beats,
    input  wire        child_program_write,
    output wire [31:0] araddr,
    output wire [7:0]  arlen,
    output wire        arvalid,
    input  wire        arready,
    input  wire [127:0] rdata,
    input  wire [1:0]  rresp,
    input  wire [3:0]  rid,
    input  wire        rlast, rvalid,
    output wire        rready
);
    localparam [2:0] IDLE = 0, ISSUE = 1, READ_HEADER = 2, CHECK = 3, START = 4, EXEC = 5, DONE = 6, HALT = 7;
    reg [2:0] state;
    reg [31:0] header_address, page_count, record_count;
    reg [3:0]  beat_count;
    reg        invalid_header;

    // 16-entry prefetched page-header cache
    reg [31:0] hdr_addr_q  [0:15];
    reg [31:0] hdr_rec_q   [0:15];
    reg [47:0] hdr_cnt_q   [0:15];
    reg [10:0] hdr_pbeat_q [0:15];
    reg [15:0] hdr_inv_q;
    reg [3:0]  cache_wr;
    reg [4:0]  cache_rd;
    reg [4:0]  cache_cnt, batch_pages;

    wire [31:0] rem_pages = page_count - page_index;
    wire [4:0]  next_batch = (rem_pages >= 32'd16) ? 5'd16 : rem_pages[4:0];

    wire [39:0] table_end = {8'd0, task_table_address} + {1'd0, task_page_count, 7'd0};
    wire invalid_task = task_table_address[5:0] != 0 || task_page_count == 0 || table_end > {7'd0, DDR_LIMIT};
    wire [17:0] total = {2'b0, child_cmd_counts[15:0]} + {2'b0, child_cmd_counts[31:16]}
                      + {2'b0, child_cmd_counts[47:32]};
    wire [32:0] program_end = {1'b0, child_cmd_addr} + {9'd0, total, 6'd0};
    wire compact_flag = record_count[31];
    wire [32:0] packed_end = {1'b0, child_cmd_addr} + ({22'd0, child_physical_beats} << 4);
    wire compact_legal = compact_flag && child_physical_beats > 0 &&
                         {7'd0, child_physical_beats} < (total << 2) && packed_end <= DDR_LIMIT;
    wire invalid_extent = total == 0 || total > 256 || record_count[30:0] != {13'd0, total}
                       || (compact_flag ? !compact_legal : child_physical_beats != 0)
                       || child_cmd_addr[3:0] != 0 || (!compact_flag && program_end > DDR_LIMIT);

    wire reader_ready, data_valid, reader_done, reader_empty, reader_fault;
    wire [127:0] data;
    wire [2:0] reader_status;
    wire header_data_ready = rst_n && (state == READ_HEADER);
    wire header_beat = data_valid && header_data_ready;

    assign task_ready       = rst_n && state == IDLE && !fatal;
    assign busy             = state != IDLE;
    assign done_valid       = rst_n && state == DONE && !fatal;
    assign fatal            = rst_n && (state == HALT || reader_fault || child_fatal);
    assign child_cmd_valid  = rst_n && state == START && !fatal;
    assign child_done_ready = rst_n && state == EXEC && !fatal;

    opennpu_axi_read_stream #(.MAX_BURST_BEATS(MAX_BURST_BEATS)) table_reader (
        .clk, .rst_n,
        .cmd_valid(rst_n && state == ISSUE && !fatal), .cmd_ready(reader_ready),
        .cmd_addr(header_address), .cmd_beat_count({24'd0, next_batch, 3'b000}),
        .d_valid(data_valid), .d_ready(header_data_ready), .d_data(data), .d_resp(), .d_last(),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(), .m_axi_arburst(),
        .m_axi_arid(), .m_axi_arlock(), .m_axi_arcache(), .m_axi_arprot(), .m_axi_arqos(),
        .m_axi_arvalid(arvalid), .m_axi_arready(arready), .m_axi_rdata(rdata), .m_axi_rresp(rresp),
        .m_axi_rid(rid), .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready),
        .r_commit_ready(1'b1), .r_response_valid(), .ar_accepted(), .r_terminal_accepted(),
        .r_response_error(), .issue_done(), .all_data_consumed(), .internal_empty(reader_empty),
        .busy(), .done_valid(reader_done), .done_ready(header_data_ready),
        .done_status(reader_status), .protocol_fault(reader_fault), .fault_status()
    );

    wire [63:0] fbytes_inc = (header_beat ? 64'd16 : 64'd0) +
                             (read_owner_child ? {57'd0, child_fetch_beats, 4'b0000} : 64'd0);

    always @(posedge clk) begin
        if (!rst_n) begin
            state                <= IDLE;
            read_owner_child     <= 1'b0;
            done_tag             <= 16'd0;
            done_status          <= 16'd0;
            pages_completed      <= 32'd0;
            page_index           <= 32'd0;
            program_writes       <= 32'd0;
            task_cycles          <= 64'd0;
            fetch_bytes          <= 64'd0;
            cache_wr             <= 4'd0;
            cache_rd             <= 5'd0;
            cache_cnt            <= 5'd0;
            batch_pages          <= 5'd0;
            hdr_inv_q            <= 16'd0;
            beat_count           <= 4'd0;
            invalid_header       <= 1'b0;
            child_cmd_addr       <= 32'd0;
            child_cmd_counts     <= 48'd0;
            child_physical_beats <= 11'd0;
            record_count         <= 32'd0;
        end else begin
            if (state != IDLE && state != DONE && state != HALT) task_cycles <= task_cycles + 64'd1;
            if (fbytes_inc != 64'd0) fetch_bytes <= fetch_bytes + fbytes_inc;
            if (read_owner_child && child_program_write) program_writes <= program_writes + 32'd1;

            if (fatal) state <= HALT;
            else case (state)
                IDLE: if (task_valid && task_ready) begin
                    header_address  <= task_table_address;
                    page_count      <= task_page_count;
                    page_index      <= 32'd0;
                    pages_completed <= 32'd0;
                    program_writes  <= 32'd0;
                    fetch_bytes     <= 64'd0;
                    task_cycles     <= 64'd1;
                    done_tag        <= task_tag;
                    done_status     <= invalid_task ? 16'h0001 : 16'd0;
                    cache_wr        <= 4'd0;
                    cache_rd        <= 5'd0;
                    cache_cnt       <= 5'd0;
                    state           <= invalid_task ? DONE : ISSUE;
                end
                ISSUE: if (reader_ready) begin
                    beat_count  <= 4'd0;
                    cache_wr    <= 4'd0;
                    cache_rd    <= 5'd0;
                    cache_cnt   <= 5'd0;
                    batch_pages <= next_batch;
                    hdr_inv_q   <= 16'd0;
                    state       <= READ_HEADER;
                end
                READ_HEADER: begin
                    if (header_beat) begin
                        case (beat_count[2:0])
                            3'd0: begin
                                /* OpenNPU v1.0 Wire-ABI hardware constant */ // OPENNPU_WIRE_MAGIC
                                hdr_inv_q[cache_wr] <= (data[31:0] != 32'h4e315047) || (data[63:32] != 32'd2);
                                hdr_addr_q[cache_wr] <= data[95:64];
                                hdr_rec_q[cache_wr]  <= data[127:96];
                            end
                            3'd1: begin
                                hdr_cnt_q[cache_wr]   <= data[47:0];
                                hdr_pbeat_q[cache_wr] <= data[58:48];
                                if (|data[127:59]) hdr_inv_q[cache_wr] <= 1'b1;
                            end
                            default: if (|data) hdr_inv_q[cache_wr] <= 1'b1;
                        endcase
                        if (beat_count[2:0] == 3'd7) begin
                            beat_count <= 4'd0;
                            cache_wr   <= cache_wr + 4'd1;
                            cache_cnt  <= cache_cnt + 5'd1;
                        end else begin
                            beat_count <= beat_count + 4'd1;
                        end
                    end
                    if (reader_done) begin
                        if (reader_status != 0 || !reader_empty) begin
                            done_status <= 16'h0008;
                            state <= DONE;
                        end else begin
                            // Pop first header of batch into CHECK registers
                            child_cmd_addr       <= hdr_addr_q[0];
                            record_count         <= hdr_rec_q[0];
                            child_cmd_counts     <= hdr_cnt_q[0];
                            child_physical_beats <= hdr_pbeat_q[0];
                            invalid_header       <= hdr_inv_q[0] || (cache_cnt != batch_pages) || (beat_count != 4'd0);
                            cache_rd             <= 5'd1;
                            header_address       <= header_address + {20'd0, batch_pages, 7'd0};
                            state                <= CHECK;
                        end
                    end
                end
                CHECK: if (invalid_header || invalid_extent) begin
                    done_status <= 16'h0002;
                    state <= DONE;
                end else begin
                    read_owner_child <= 1'b1;
                    state <= START;
                end
                START: if (child_cmd_ready) state <= EXEC;
                EXEC: if (child_done_valid) begin
                    read_owner_child <= 1'b0;
                    if (child_done_error) begin
                        done_status <= 16'h1001;
                        state <= DONE;
                    end else begin
                        pages_completed <= pages_completed + 32'd1;
                        if (page_index + 32'd1 == page_count) begin
                            state <= DONE;
                        end else begin
                            page_index <= page_index + 32'd1;
                            if (cache_rd < cache_cnt) begin
                                // Instant 1-cycle hit from prefetched header cache!
                                child_cmd_addr       <= hdr_addr_q[cache_rd[3:0]];
                                record_count         <= hdr_rec_q[cache_rd[3:0]];
                                child_cmd_counts     <= hdr_cnt_q[cache_rd[3:0]];
                                child_physical_beats <= hdr_pbeat_q[cache_rd[3:0]];
                                invalid_header       <= hdr_inv_q[cache_rd[3:0]];
                                cache_rd             <= cache_rd + 5'd1;
                                state                <= CHECK;
                            end else begin
                                state <= ISSUE;
                            end
                        end
                    end
                end
                DONE: if (done_ready) state <= IDLE;
                default: state <= HALT;
            endcase
        end
    end
endmodule
