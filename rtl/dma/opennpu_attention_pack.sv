`timescale 1ns/1ps
module opennpu_attention_pack (
    input wire clk, rst_n, cmd_valid,
    output wire cmd_ready,
    input wire cmd_transpose, cmd_dense,
    input wire [12:0] cmd_tokens, cmd_padded_tokens, cmd_channels,
    input wire [15:0] cmd_src_word, cmd_stride_words,
    input wire [13:0] cmd_dst_row,
    output wire done_valid,
    input wire done_ready,
    output wire [3:0] rd_valid,
    input wire [3:0] rd_ready,
    output wire [55:0] rd_row,
    input wire [3:0] rsp_valid,
    output wire [3:0] rsp_ready,
    input wire [511:0] rsp_data,
    output wire [3:0] wr_valid,
    input wire [3:0] wr_ready,
    output wire [55:0] wr_row,
    output wire [511:0] wr_data
);
    localparam [2:0] IDLE=0, SETUP=1, READ=2, WRITE=3, DONE=4;
    reg [2:0] state;
    reg transpose, dense, odd_feature;
    reg [12:0] tokens, padded_tokens, channels;
    reg [12:0] token_tile, channel_tile;
    reg [15:0] stride_words, source_token_word, request_word;
    reg [13:0] destination_token_row, destination_channel_offset, output_row;
    reg [3:0] read_pending, write_pending;
    reg [4:0] sent, received, live_rows;
    reg [2:0] pair_index;
    reg receive_phase;
    reg [255:0] tile [0:15];

    wire [15:0] source_tile_word = source_token_word + {6'd0,channel_tile[12:3]};
    wire [13:0] token_tiles = {5'd0,padded_tokens[12:4]};
    wire [13:0] channel_tiles = {5'd0,channels[12:4]};
    wire [13:0] output_stride = transpose ? token_tiles : channel_tiles;
    // Dense addresses use 32-byte units and select only the matching bank pair.
    reg [14:0] dense_word;
    wire [3:0] write_banks = dense ? (dense_word[0] ? 4'b1100 : 4'b0011) : 4'b1111;
    wire [12:0] rows_left = tokens > token_tile ? tokens - token_tile : 13'd0;
    wire [3:0] request_pair = request_word[1] ? 4'b1100 : 4'b0011;
    wire [3:0] response_pair = receive_phase ? 4'b1100 : 4'b0011;
    assign cmd_ready = state==IDLE;
    assign done_valid = state==DONE;
    assign rd_valid = state==READ && sent<live_rows ? request_pair & read_pending : 4'd0;
    assign rd_row = {4{request_word[15:2]}};
    wire read_issued = rd_valid!=0 && (rd_valid & ~rd_ready)==0;
    wire receive = state==READ && received<live_rows && (rsp_valid & response_pair)==response_pair;
    assign rsp_ready = receive ? response_pair : 4'd0;
    assign wr_valid = state==WRITE ? write_pending & write_banks : 4'd0;
    assign wr_row = {4{dense ? dense_word[14:1] : output_row}};
    wire write_finished = state==WRITE && (wr_valid & ~wr_ready)==0;
    wire [3:0] even_token = {pair_index,1'b0};
    wire [3:0] odd_token = {pair_index,1'b1};
    wire [255:0] v_even = {1'b0,even_token}<live_rows ? tile[even_token] : 256'd0;
    wire [255:0] v_odd = {1'b0,odd_token}<live_rows ? tile[odd_token] : 256'd0;
    for (genvar token=0; token<16; token++) begin : pack_output
        wire [31:0] features = token<live_rows ? tile[token][32*pair_index+:32] : 32'd0;
        wire [15:0] transposed = odd_feature ? features[31:16] : features[15:0];
        assign wr_data[16*token+:16] = dense ? transposed :
                                      transpose ? features[15:0] : v_even[16*token+:16];
        assign wr_data[256+16*token+:16] = dense ? transposed :
                                          transpose ? features[31:16] : v_odd[16*token+:16];
    end

    always @(posedge clk) begin
        if (!rst_n) state <= IDLE;
        else case (state)
            IDLE: if (cmd_valid) begin
                transpose <= cmd_transpose;
                dense <= cmd_dense;
                tokens <= cmd_tokens;
                padded_tokens <= cmd_padded_tokens;
                channels <= cmd_channels;
                stride_words <= cmd_stride_words;
                token_tile <= 0;
                channel_tile <= 0;
                source_token_word <= cmd_src_word;
                destination_token_row <= cmd_dst_row;
                destination_channel_offset <= 0;
                state <= SETUP;
            end
            SETUP: begin
                sent <= 0;
                received <= 0;
                live_rows <= rows_left>=16 ? 5'd16 : rows_left[4:0];
                request_word <= source_tile_word;
                receive_phase <= source_tile_word[1];
                read_pending <= 4'b1111;
                write_pending <= 4'b1111;
                output_row <= destination_token_row + destination_channel_offset;
                dense_word <= {14'(destination_token_row + destination_channel_offset),token_tile[4]};
                pair_index <= 0;
                odd_feature <= 0;
                state <= rows_left!=0 ? READ : WRITE;
            end
            READ: begin
                read_pending <= read_pending & ~(rd_valid & rd_ready);
                if (read_issued) begin
                    sent <= sent+1'b1;
                    request_word <= request_word + stride_words;
                    read_pending <= 4'b1111;
                end
                if (receive) begin
                    tile[received[3:0]] <= receive_phase ? rsp_data[511:256] : rsp_data[255:0];
                    received <= received+1'b1;
                    receive_phase <= receive_phase ^ stride_words[1];
                    if (received+5'd1==live_rows) state <= WRITE;
                end
            end
            WRITE: begin
                write_pending <= write_pending & ~wr_ready;
                if (write_finished) begin
                    write_pending <= 4'b1111;
                    if (dense) dense_word <= dense_word + {1'b0,token_tiles};
                    if (dense && !odd_feature) begin
                        odd_feature <= 1;
                    end else if (pair_index!=7) begin
                        odd_feature <= 0;
                        pair_index <= pair_index+1'b1;
                        output_row <= output_row+output_stride;
                    end else if (channel_tile+13'd16<channels) begin
                        channel_tile <= channel_tile+13'd16;
                        destination_channel_offset <= destination_channel_offset +
                                                      (transpose ? token_tiles<<3 : 14'd1);
                        state <= SETUP;
                    end else if (token_tile+13'd16<padded_tokens) begin
                        token_tile <= token_tile+13'd16;
                        channel_tile <= 0;
                        source_token_word <= source_token_word + (stride_words<<4);
                        destination_channel_offset <= 0;
                        destination_token_row <= destination_token_row +
                                                 (dense ? {13'd0,token_tile[4]} : transpose ? 14'd1 : channel_tiles<<3);
                        state <= SETUP;
                    end else state <= DONE;
                end
            end
            DONE: if (done_ready) state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
