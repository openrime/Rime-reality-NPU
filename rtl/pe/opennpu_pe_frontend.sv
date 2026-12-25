`timescale 1ns/1ps
module opennpu_pe_frontend #(
    parameter integer ADDR_W         = 14,
    parameter integer ENABLE_M1_FOLD = 1
) (
    input  wire                  clk,
    input  wire                  mat_clk,
    input  wire                  rst_n,
    // OP2 Morph-PE Command Interface (Engine.PE slot when flags[13:8] != 0)
    input  wire                  cmd_valid,
    output wire                  cmd_ready,
    input  wire [15:0]           cmd_m,
    input  wire [15:0]           cmd_n,
    input  wire [15:0]           cmd_k,
    input  wire                  cmd_a_x,
    input  wire                  cmd_b_w,
    input  wire                  cmd_c_x,
    input  wire                  cmd_c_bf16,
    input  wire                  cmd_w4,
    input  wire                  cmd_fold = 1'b0,
    input  wire [1:0]            cmd_morph_mode,   // 0=16x16, 1=4x64, 2=4x16x4K
    input  wire                  cmd_int8,         // 1=WP486 512 INT8 MAC/mat_clk -> INT32 out
    input  wire [1:0]            cmd_k_group_enc,  // 0=16, 1=32, 2=64
    input  wire [ADDR_W-1:0]     cmd_a_row,        // w[4][19:6] (64B line)
    input  wire [ADDR_W-1:0]     cmd_b_row,        // w[5][19:6] (64B line)
    input  wire [ADDR_W+1:0]     cmd_c_word,       // w[6][19:4] (16B word)
    input  wire [ADDR_W+1:0]     cmd_c_stride_words,// w[7][19:4] (16B words)
    output wire                  done_valid,
    input  wire                  done_ready,
    output reg  [1:0]            done_status,
    output wire                  morph_pe_fire,
    output wire                  pe_mat_rst_n,
    // 16-Bank Unified Scratchpad Ports (W0=[3:0], W1=[7:4], X0=[11:8], X1=[15:12]) — `clk` domain
    output wire [15:0]           group_rd_valid,
    input  wire [15:0]           group_rd_ready,
    output wire [16*ADDR_W-1:0]  group_rd_row,
    input  wire [15:0]           group_rsp_valid,
    output wire [15:0]           group_rsp_ready,
    input  wire [2047:0]         group_rsp_data,
    output wire [7:0]            group_w_rd_pair,
    input  wire [511:0]          group_w_rsp_pair_data = 512'd0,
    output wire [15:0]           group_wr_valid,
    input  wire [15:0]           group_wr_ready,
    output wire [4*ADDR_W-1:0]   group_wr_row,
    output wire [511:0]          group_wr_data,
    output wire [63:0]           group_wr_strb,
    output wire [1:0]            pe_mode,
    output wire                  pe_is_int8,
    output wire                  pe_is_w4,
    output reg                   pe_k_valid,
    output reg                   pe_stripe_first,
    output reg                   pe_stripe_last,
    output reg                   pe_tile_first_stripe,
    output reg                   pe_tile_last_stripe,
    output reg  [255:0]          pe_a_data,
    output reg  [127:0]          pe_a_exp,
    output reg  [1023:0]         pe_b_data,
    output reg  [511:0]          pe_b_exp,
    output reg  [1023:0]         pe_b_w4_scale,
    input  wire                  pe_result_valid,
    input  wire [1:0]            pe_result_tile,
    input  wire [1:0]            pe_result_row,
    input  wire                  pe_result_hi_half,
    input  wire [511:0]          pe_result_row_data,
    input  wire                  pe_nan_inf_flag
);
    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------
    function automatic [7:0] max2_u8(input [7:0] a, input [7:0] b);
        max2_u8 = (a >= b) ? a : b;
    endfunction

    function automatic [7:0] max4_u8(input [7:0] a, input [7:0] b, input [7:0] c, input [7:0] d);
        max4_u8 = max2_u8(max2_u8(a, b), max2_u8(c, d));
    endfunction

    function automatic [15:0] fp32_to_bf16_rne(input [31:0] v);
        reg [15:0] upper;
        begin
            upper = v[31:16] + 16'(v[15] && ((|v[14:0]) || v[16]));
            fp32_to_bf16_rne = (v[30:23] == 8'hff && v[22:0] != 23'd0) ? 16'h7fc0 : upper;
        end
    endfunction

    function automatic [255:0] unpack_16x4_to_16x16(input [63:0] nibs);
        integer i;
        begin
            for (i = 0; i < 16; i = i + 1)
                unpack_16x4_to_16x16[16*i+:16] = {12'd0, nibs[4*i+:4]};
        end
    endfunction

    function automatic [255:0] unpack_16x4_pair(input [63:0] ev, input [63:0] od);
        integer i;
        begin
            for (i = 0; i < 16; i = i + 1)
                unpack_16x4_pair[16*i+:16] = {{4{od[4*i+3]}}, od[4*i+:4], 4'd0, ev[4*i+:4]};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Matrix-Clock Reset Bridge (0-waiver CDC-11-clean: dedicated 1-flop core_clk
    // launch root with fanout=1 into single 2-FF ASYNC_REG mat_clk synchronizer;
    // intra-clock mat_rst_n then drives morph_fe, morph_array & all 5 FIFO mat_clk resets!)
    // -------------------------------------------------------------------------
    (* KEEP = "TRUE", DONT_TOUCH = "TRUE" *) reg mat_rst_src_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) mat_rst_src_q <= 1'b0;
        else        mat_rst_src_q <= 1'b1;
    end
    (* ASYNC_REG = "TRUE" *) reg [1:0] mat_rst_pipe;
    always @(posedge mat_clk or negedge mat_rst_src_q) begin
        if (!mat_rst_src_q) mat_rst_pipe <= 2'b00;
        else                mat_rst_pipe <= {mat_rst_pipe[0], 1'b1};
    end
    wire mat_rst_n = mat_rst_pipe[1];
    assign pe_mat_rst_n = mat_rst_n;

    // =========================================================================
    // DOMAIN A (`clk` = `core_clk`): Command, Stripe Loaders, Output Writer
    // =========================================================================
    localparam [2:0] C_IDLE = 3'd0, C_CHK = 3'd1, C_RUN = 3'd2, C_DRAIN = 3'd3, C_DONE = 3'd4;
    reg [2:0]        cstate;
    reg [1:0]        chk_step;
    reg [15:0]       r_m, r_n, r_k;
    reg              r_a_x, r_b_w, r_c_x, r_c_bf16, r_w4, r_int8, r_fold;
    reg [1:0]        r_mode, r_kg_enc;
    reg [ADDR_W-1:0] r_a_row, r_b_row;
    reg [ADDR_W+1:0] r_c_word, r_c_stride;
    reg [ADDR_W-1:0] r_b_col_tiles;     // N/16 (BF16) or N/32 (INT8)
    reg [ADDR_W-1:0] r_w4_panel_lines;  // (K/32) * 9
    reg [15:0]       r_a_row_stride_h;  // 32B half-lines per A row
    reg              sticky_nan_inf;

    wire [15:0] tile_m_step = (r_mode == 2'd0) ? 16'd16 : 16'd4;
    wire [15:0] tile_n_step = r_mode[0]        ? (r_int8 ? 16'd128 : 16'd64)
                                               : (r_int8 ? 16'd32  : 16'd16);

    assign cmd_ready     = rst_n && (cstate == C_IDLE);
    assign done_valid    = rst_n && (cstate == C_DONE);
    assign morph_pe_fire = pe_k_valid;

    // Stripe Scheduler Cursors & Active Load-Slot Metadata (single copy in `clk`)
    reg [15:0]       cur_row_base, cur_col_base, cur_k_base;
    reg [ADDR_W:0]   cur_a_tile_h;      // 32B half-line start of current row_base
    reg [ADDR_W-1:0] cur_b_pair_row;    // r_b_row + (cur_k_base/2) * r_b_col_tiles
    reg [ADDR_W-1:0] cur_w4_panel_row;  // r_b_row + (cur_col_base/32) * r_w4_panel_lines
    reg [ADDR_W-1:0] cur_w4_grp_off;    // (cur_k_base/32) * 9
    reg [ADDR_W+1:0] cur_c_row_word;    // r_c_word + cur_row_base * r_c_stride
    reg              all_stripes_started;
    reg              load_slot;
    reg [1:0]        slot_full;         // 1 when slot published to mat_clk and awaiting credit return
    reg              slot_pub_pending;  // 1 after A+B load finish, waiting for slot_cmd_fifo push

    reg [6:0]        load_steps;
    reg              load_tfirst, load_tlast, load_col_half;
    reg [15:0]       load_row_base, load_col_base;
    reg [ADDR_W+1:0] load_c_row_word;
    reg [4:0]        load_act_rows;     // 1..16
    reg [6:0]        stripe_a_wr_cnt;   // exact A writes pushed to u_a_wr_fifo for this stripe
    reg [7:0]        stripe_b_wr_cnt;   // exact B writes pushed to u_b_wr_fifo for this stripe
    reg [7:0]        load_a_exp [0:3][0:3];
    reg [7:0]        load_b_exp [0:3][0:15];
    reg [511:0]      load_w4_sc [0:1];

    // decision needs only the registered "second row exists" predicate.
    reg [15:0] k_rem, m_rem;
    reg row_has_second;
    reg  [6:0]  next_stripe_k;
    always @* begin
        if (r_w4) begin
            next_stripe_k = 7'd32;
        end else begin
            case (r_kg_enc)
                2'd0: next_stripe_k = 7'd16;
                2'd2: next_stripe_k = (k_rem >= 16'd64 && !(r_int8 && r_k[5])) ? 7'd64 :
                                      (k_rem >= 16'd32) ? 7'd32 : 7'd16;
                default: next_stripe_k = (k_rem >= 16'd32) ? 7'd32 : 7'd16;
            endcase
        end
    end

    wire [4:0]  next_act_m  = (m_rem >= tile_m_step) ? tile_m_step[4:0] : m_rem[4:0];
    wire [6:0]  next_steps  = (r_mode == 2'd2) ? {2'd0, next_stripe_k[6:2]} :
                              ((ENABLE_M1_FOLD != 0) && (r_mode == 2'd3)) ? {1'b0, next_stripe_k[6:1]} :
                              next_stripe_k;

    // -------------------------------------------------------------------------
    // Engine 1A (`clk`): Concurrent A-Stripe SRAM Reader & 16-elem/cyc Unpacker
    // -------------------------------------------------------------------------
    reg         a_load_busy;
    reg [4:0]   a_req_row, a_rec_row;
    reg [1:0]   a_req_ln, a_rec_ln;
    reg [1:0]   a_lines_per_row;
    reg [1:0]   a_steps_per_ln;    // 32-elem/cyc A-unpacker: 1 (BF16 K16/32/64, INT8 K16/32) or 2 (INT8 K64)
    reg         a_pair_mode;       // 1 when unpacking 2x16=32 elems/cycle (even+odd chunk simultaneously!)
    reg [1:0]   a_start_q;
    reg [ADDR_W:0] a_req_row_h;
    reg [3:0]   a_bank_sent;
    reg [2:0]   a_inflight;
    reg         a_hold_valid;
    reg [511:0] a_hold_data;
    reg [3:0]   a_hold_row;
    reg [1:0]   a_hold_ln;         // 0..2 (supports odd 32B-aligned BF16 straddling 2..3 64B lines!)
    reg         a_hold_odd;        // 1 when !r_int8 and this row starts at odd 32B half-line
    reg         a_rec_row_odd;     // parity of current a_rec_row half-line start (!r_int8)
    reg         a_hold_sub;        // 0 or 1 (INT8 K=64 2nd pair, or odd BF16 K=64 ln==1 2nd chunk)
    reg [1:0]   a_hold_q0;
    reg [4:0]   a_load_act_rows;
    reg         a_exp_p1_v;
    reg [3:0]   a_exp_p1_row;
    reg [7:0]   a_exp_p1_t0, a_exp_p1_t1, a_exp_p1_t2, a_exp_p1_t3;

    wire        a_wr_in_ready;
    wire        b2_wr_want;
    wire [519:0] b2_wr_data;
    wire        a_real_fifo_push = a_hold_valid && a_wr_in_ready;
    wire        a_wr_in_valid    = a_hold_valid || ((ENABLE_M1_FOLD != 0) && b2_wr_want);
    wire        a_wr_fifo_push   = a_wr_in_valid && a_wr_in_ready;

    wire [3:0]  a_rd_ready_g  = r_a_x ? group_rd_ready[15:12] : group_rd_ready[11:8];
    wire [3:0]  a_rsp_valid_g = r_a_x ? group_rsp_valid[15:12] : group_rsp_valid[11:8];
    wire [511:0] a_rsp_data_g = r_a_x ? group_rsp_data[2047:1536] : group_rsp_data[1535:1024];

    wire [1:0]  a_req_lines_cur  = a_lines_per_row + ((!r_int8 && a_req_row_h[0] && a_pair_mode) ? 2'd1 : 2'd0);
    wire [1:0]  a_rec_lines_cur  = a_lines_per_row + ((!r_int8 && a_rec_row_odd  && a_pair_mode) ? 2'd1 : 2'd0);
    wire [1:0]  a_hold_steps_cur = (!r_int8 && a_hold_odd && (a_lines_per_row == 2'd2) && (a_hold_ln == 2'd1))
                                   ? 2'd2 : a_steps_per_ln;

    wire        a_more_req  = a_load_busy && (a_req_row < a_load_act_rows) && (a_inflight < 3'd4);
    // and accept prefetched line 0 on stripe_load_can_start so both A & B sustain exact 33.0 core_clk/stripe!
    reg [1:0] pf_lines;
    reg [3:0] pf_sent;
    wire stripe_load_can_start;
    wire [ADDR_W:0] next_a_row0_h = cur_a_tile_h +
        (r_int8 ? {{(ADDR_W-10){1'b0}}, cur_k_base[15:5]}
                : {{(ADDR_W-11){1'b0}}, cur_k_base[15:4]});
    wire [ADDR_W:0] pf_row1_h = next_a_row0_h + r_a_row_stride_h[ADDR_W:0];
    wire next_a_2ln = !r_int8 && (next_stripe_k == 7'd64);
    // so cap A prefetch to 1 line (row 0) and let normal startup issue both lines of row 1!
    wire pf_row0_odd = r_int8 ? cur_k_base[5] : cur_k_base[4];
    wire pf_row1_odd = pf_row0_odd ^ r_a_row_stride_h[0];
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && a_load_busy)
        assert ({pf_row1_odd,pf_row0_odd} == {pf_row1_h[0],next_a_row0_h[0]});
`endif
    wire pf_row1_straddles = !r_int8 && !next_a_2ln && (next_stripe_k == 7'd32) && pf_row1_odd;
    wire [1:0] pf_max = next_a_2ln ? 2'd2 :
                        (row_has_second && !pf_row1_straddles) ? 2'd2 : 2'd1;
    wire pf_elig = !all_stripes_started && !r_w4 && (r_mode == 2'd0) &&
                   !pf_row0_odd && (next_stripe_k >= 7'd32) && !(r_int8 && cur_k_base[4]);
    wire pf_req = a_load_busy && (a_req_row == a_load_act_rows) && !stripe_load_can_start &&
                  pf_elig && (pf_lines < pf_max);
    wire [ADDR_W-1:0] pf_line = next_a_2ln
        ? (next_a_row0_h[ADDR_W:1] + {{(ADDR_W-1){1'b0}}, pf_lines[0]})
        : (pf_lines[0] ? pf_row1_h[ADDR_W:1] : next_a_row0_h[ADDR_W:1]);
    wire [3:0] pf_next = pf_sent | a_rd_ready_g;
    // Issue row 1 line 0 on stripe_load_can_start (BF16 K64) so A-loader NEVER starves at T=2!
    wire a_start_req = stripe_load_can_start && next_a_2ln && (pf_lines == 2'd2) &&
                       (pf_sent == 4'd0) && row_has_second;
    wire a_start_req_fire = a_start_req && (&a_rd_ready_g);
    wire [3:0]  a_rd_valid  = a_more_req ? ~a_bank_sent : (pf_req ? ~pf_sent : (a_start_req ? 4'b1111 : 4'd0));
    wire [ADDR_W-1:0] a_req_line_addr = a_req_row_h[ADDR_W:1] + {{(ADDR_W-2){1'b0}}, a_req_ln};
    wire [4*ADDR_W-1:0] a_rd_row_vec  = {4{a_start_req ? pf_row1_h[ADDR_W:1] : (pf_req ? pf_line : a_req_line_addr)}};
    wire [3:0]  a_bank_done_next = a_bank_sent | (a_rd_valid & a_rd_ready_g);
    wire        a_req_fire  = a_more_req && (&a_bank_done_next);

    wire        a_last_sub   = a_real_fifo_push && (({1'b0, a_hold_sub} + 2'd1) == a_hold_steps_cur);
    wire        a_can_take   = a_load_busy && (a_rec_row < a_load_act_rows) && (&a_rsp_valid_g) &&
                               (!a_hold_valid || a_last_sub);
    wire        a_start_take = stripe_load_can_start && (pf_lines != 2'd0) && (&a_rsp_valid_g);
    wire [3:0]  a_rsp_ready  = {4{a_can_take || a_start_take}};
    wire        a_load_done  = !a_load_busy || ((a_rec_row == a_load_act_rows) && !a_hold_valid);
    // Final a_exp_p1_v folds combinatorially into load_a_exp_next for zero-bubble direct publish!

    wire [1:0]   a_eff_q0 = a_hold_q0 + {a_hold_sub, 1'b0};
    wire [1:0]   a_eff_q1 = a_eff_q0 + 2'd1;
    reg  [255:0] a_unpack_lo, a_unpack_hi;
    reg          a_we_even, a_we_odd, a_chunk_hi_sel;
    always @* begin
        a_unpack_lo    = a_hold_data[255:0];
        a_unpack_hi    = a_hold_data[511:256];
        a_we_even      = 1'b1;
        a_we_odd       = a_pair_mode;
        a_chunk_hi_sel = a_hold_ln[0] | a_hold_sub;
        if (r_int8) begin
            reg [127:0] q128_0, q128_1;
            case (a_eff_q0)
                2'd0: q128_0 = a_hold_data[127:0];
                2'd1: q128_0 = a_hold_data[255:128];
                2'd2: q128_0 = a_hold_data[383:256];
                default: q128_0 = a_hold_data[511:384];
            endcase
            case (a_eff_q1)
                2'd0: q128_1 = a_hold_data[127:0];
                2'd1: q128_1 = a_hold_data[255:128];
                2'd2: q128_1 = a_hold_data[383:256];
                default: q128_1 = a_hold_data[511:384];
            endcase
            for (integer i = 0; i < 16; i = i + 1) begin
                a_unpack_lo[16*i+:16] = {8'd0, q128_0[8*i+:8]};
                a_unpack_hi[16*i+:16] = {8'd0, q128_1[8*i+:8]};
            end
        end else if (a_hold_odd) begin
            // Unaligned 32B-offset BF16: split single chunks cleanly into even/odd A-buf banks!
            if (a_hold_ln == 2'd0) begin
                a_we_even      = 1'b1; a_we_odd = 1'b0; a_chunk_hi_sel = 1'b0;
                a_unpack_lo    = a_hold_data[511:256];
            end else if ((a_hold_ln == 2'd1) && !a_hold_sub) begin
                a_we_even      = 1'b0; a_we_odd = 1'b1; a_chunk_hi_sel = 1'b0;
                a_unpack_hi    = a_hold_data[255:0];
            end else if (a_hold_ln == 2'd1) begin
                a_we_even      = 1'b1; a_we_odd = 1'b0; a_chunk_hi_sel = 1'b1;
                a_unpack_lo    = a_hold_data[511:256];
            end else begin
                a_we_even      = 1'b0; a_we_odd = 1'b1; a_chunk_hi_sel = 1'b1;
                a_unpack_hi    = a_hold_data[255:0];
            end
        end else begin
            a_unpack_lo = a_hold_data[255:0];
            a_unpack_hi = a_hold_data[511:256];
        end
    end

    wire [1:0]   a_buf_waddr2  = {load_slot, a_chunk_hi_sel}; // {slot, chunk[1]}
    wire [519:0] a_real_in_data = {a_we_even, a_we_odd, a_hold_row, a_buf_waddr2, a_unpack_lo, a_unpack_hi};
    wire [519:0] a_wr_in_data   = (ENABLE_M1_FOLD != 0)
                                  ? (a_hold_valid ? a_real_in_data : b2_wr_data)
                                  : a_real_in_data;

    wire [7:0] a_ml_t0 = max4_u8(a_unpack_lo[16*0+7+:8], a_unpack_lo[16*4+7+:8], a_unpack_lo[16*8+7+:8],  a_unpack_lo[16*12+7+:8]);
    wire [7:0] a_ml_t1 = max4_u8(a_unpack_lo[16*1+7+:8], a_unpack_lo[16*5+7+:8], a_unpack_lo[16*9+7+:8],  a_unpack_lo[16*13+7+:8]);
    wire [7:0] a_ml_t2 = max4_u8(a_unpack_lo[16*2+7+:8], a_unpack_lo[16*6+7+:8], a_unpack_lo[16*10+7+:8], a_unpack_lo[16*14+7+:8]);
    wire [7:0] a_ml_t3 = max4_u8(a_unpack_lo[16*3+7+:8], a_unpack_lo[16*7+7+:8], a_unpack_lo[16*11+7+:8], a_unpack_lo[16*15+7+:8]);
    wire [7:0] a_mh_t0 = max4_u8(a_unpack_hi[16*0+7+:8], a_unpack_hi[16*4+7+:8], a_unpack_hi[16*8+7+:8],  a_unpack_hi[16*12+7+:8]);
    wire [7:0] a_mh_t1 = max4_u8(a_unpack_hi[16*1+7+:8], a_unpack_hi[16*5+7+:8], a_unpack_hi[16*9+7+:8],  a_unpack_hi[16*13+7+:8]);
    wire [7:0] a_mh_t2 = max4_u8(a_unpack_hi[16*2+7+:8], a_unpack_hi[16*6+7+:8], a_unpack_hi[16*10+7+:8], a_unpack_hi[16*14+7+:8]);
    wire [7:0] a_mh_t3 = max4_u8(a_unpack_hi[16*3+7+:8], a_unpack_hi[16*7+7+:8], a_unpack_hi[16*11+7+:8], a_unpack_hi[16*15+7+:8]);
    wire [7:0] a_m_t0  = (a_we_even && a_we_odd) ? max2_u8(a_ml_t0, a_mh_t0) : (a_we_even ? a_ml_t0 : a_mh_t0);
    wire [7:0] a_m_t1  = (a_we_even && a_we_odd) ? max2_u8(a_ml_t1, a_mh_t1) : (a_we_even ? a_ml_t1 : a_mh_t1);
    wire [7:0] a_m_t2  = (a_we_even && a_we_odd) ? max2_u8(a_ml_t2, a_mh_t2) : (a_we_even ? a_ml_t2 : a_mh_t2);
    wire [7:0] a_m_t3  = (a_we_even && a_we_odd) ? max2_u8(a_ml_t3, a_mh_t3) : (a_we_even ? a_ml_t3 : a_mh_t3);
    wire [7:0] a_p1_all = max4_u8(a_exp_p1_t0, a_exp_p1_t1, a_exp_p1_t2, a_exp_p1_t3);

    // -------------------------------------------------------------------------
    // Engine 1B (`clk`): Concurrent B-Stripe SRAM Reader (1 line/cyc into u_b_wr_fifo)
    // -------------------------------------------------------------------------
    reg         b_load_busy;
    reg [7:0]   b_req_cnt, b_rec_cnt, b_total_lines;
    reg [4:0]   b_req_p;
    reg [1:0]   b_req_tg;
    reg [ADDR_W-1:0] b_req_pair_base;
    reg [ADDR_W-1:0] b_req_cb_base;
    reg [3:0]   b_bank_sent;
    reg [1:0]   b_meta_head, b_meta_tail;
    reg [8:0]   b_meta_waddr [0:3];
    reg         b_meta_hi    [0:3];
    reg         b_meta_is_sc [0:3];
    reg         b_meta_zero  [0:3];
    reg [1:0]   b_meta_tg    [0:3];
    reg         b_meta_podd  [0:3];
    reg         b_meta_pair  [0:3];
    reg [2:0]   b_meta_w2nib [0:3];
    reg [2:0]   b_meta_cnt;

    wire [3:0]  b_rd_ready_g  = r_b_w ? group_rd_ready[7:4] : group_rd_ready[3:0];
    wire [3:0]  b_rsp_valid_g = r_b_w ? group_rsp_valid[7:4] : group_rsp_valid[3:0];
    wire [511:0] b_rsp_data_g = r_b_w ? group_rsp_data[1023:512] : group_rsp_data[511:0];

    // The OOB predicate is constant per tile group for the life of
    // this stripe. Capture all four on start, off the bank grant path.
    reg [3:0] b_oob_by_group;
    wire b_cur_oob = b_oob_by_group[b_req_tg];
    wire        b_more_req = b_load_busy && (b_req_cnt < b_total_lines) && (b_meta_cnt < 3'd4);
    reg [1:0] bpf_lines;
    reg [3:0] bpf_sent;
    wire bpf_elig = !all_stripes_started && !r_w4 && (r_mode == 2'd0);
    wire [ADDR_W-1:0] next_b_cb_base = r_int8 ? {{(ADDR_W-11){1'b0}}, cur_col_base[15:5]}
                                              : {{(ADDR_W-12){1'b0}}, cur_col_base[15:4]};
    for (genvar g = 0; g < 4; g++) begin : group_bounds
        always @(posedge clk) begin
            if (stripe_load_can_start)
                b_oob_by_group[g] <= r_w4
                    ? (r_mode[0] && g[0] && ((cur_col_base + 16'd32) >= r_n))
                    : (r_mode == 2'd1 && ((next_b_cb_base + ADDR_W'(g)) >= r_b_col_tiles));
        end
    end
`ifndef SYNTHESIS
    wire        ref_b_cur_oob = r_w4
                            ? (r_mode[0] && b_req_tg[0] && ((load_col_base + 16'd32) >= r_n))
                            : (r_mode == 2'd1 && ((b_req_cb_base + {{(ADDR_W-2){1'b0}}, b_req_tg}) >= r_b_col_tiles));
    always @(posedge clk) if (rst_n && b_more_req)
        assert (b_cur_oob == ref_b_cur_oob) else $fatal(1, "B group bounds changed within stripe");
`endif
    wire [ADDR_W-1:0] bpf_line = cur_b_pair_row + next_b_cb_base +
                                 (bpf_lines[0] ? r_b_col_tiles : {ADDR_W{1'b0}});
    wire bpf_req = b_load_busy && (b_req_cnt == b_total_lines) && !stripe_load_can_start &&
                   bpf_elig && (bpf_lines < 2'd2);
    wire [3:0] bpf_next = bpf_sent | b_rd_ready_g;
    wire [3:0]  b_rd_valid = (b_more_req && !b_cur_oob) ? ~b_bank_sent : bpf_req ? ~bpf_sent : 4'd0;
    wire [ADDR_W-1:0] b_req_line_addr = r_w4
                            ? (b_req_pair_base + (b_req_tg[0] ? r_w4_panel_lines : {ADDR_W{1'b0}}) + {{(ADDR_W-5){1'b0}}, b_req_p})
                            : (b_req_pair_base + b_req_cb_base + {{(ADDR_W-2){1'b0}}, b_req_tg});
    wire        b_req_pair_step = (ENABLE_M1_FOLD != 0) && r_fold && (b_req_p < 5'd8) &&
                                  (b_cur_oob || !b_req_line_addr[0]);
    wire [3:0]  b_rd_pair_v     = (b_more_req && !b_cur_oob && b_req_pair_step) ? ~b_bank_sent : 4'd0;
    assign group_w_rd_pair      = (ENABLE_M1_FOLD != 0)
                                  ? (r_b_w ? {b_rd_pair_v, 4'd0} : {4'd0, b_rd_pair_v})
                                  : 8'd0;
    wire [4*ADDR_W-1:0] b_rd_row_vec  = {4{bpf_req ? bpf_line : b_req_line_addr}};
    wire [3:0]  b_bank_done_next = b_bank_sent | (b_rd_valid & b_rd_ready_g);
    wire        b_req_fire = b_more_req && (b_cur_oob || (&b_bank_done_next));

    wire [2:0]  w4_nib_idx = b_req_p[2:0] - 3'd1;
    reg [8:0]   b_req_waddr_c;
    reg         b_req_hi_c;
    reg         b_req_is_sc_c;
    always @* begin
        b_req_is_sc_c = r_w4 && (b_req_p == 5'd0);
        if (r_w4) begin
            b_req_hi_c    = b_req_tg[0];
            b_req_waddr_c = {load_slot, 5'd0, w4_nib_idx};
        end else if (r_mode == 2'd1) begin
            b_req_hi_c    = b_req_tg[0];
            b_req_waddr_c = {load_slot, 2'd0, b_req_tg[1], b_req_p[4:0]};
        end else if (r_mode == 2'd2) begin
            b_req_hi_c    = b_req_p[0];
            b_req_waddr_c = {load_slot, 4'd0, b_req_p[4:1]};
        end else begin
            b_req_hi_c    = 1'b0;
            b_req_waddr_c = {load_slot, 3'd0, b_req_p[4:0]};
        end
    end

    wire        b_wr_in_ready;
    wire        b_head_zero    = b_meta_zero[b_meta_head];
    wire        b_head_is_sc   = b_meta_is_sc[b_meta_head];
    wire        b_head_pair    = (ENABLE_M1_FOLD != 0) && b_meta_pair[b_meta_head];
    wire        b_can_take_nwr = (b_meta_cnt != 3'd0) && (b_head_zero || (&b_rsp_valid_g));
    // Zero-loop atomic dual-FIFO valid/ready: in_ready on async FIFOs is purely registered!
    wire        b_afifo_ready  = !b_head_pair || (!a_hold_valid && a_wr_in_ready);
    wire        b_bfifo_ready  = b_head_is_sc || b_wr_in_ready;
    wire        b_wr_in_valid  = b_can_take_nwr && !b_head_is_sc && b_afifo_ready;
    assign      b2_wr_want     = b_can_take_nwr && b_head_pair && !a_hold_valid && b_bfifo_ready;
    wire        b_wr_fifo_push = b_wr_in_valid && b_wr_in_ready;
    wire        b_can_take     = b_can_take_nwr && b_bfifo_ready && b_afifo_ready;
    wire [3:0]  b_rsp_ready    = {4{b_can_take && !b_head_zero}};
    wire [511:0] b_take_data   = b_head_zero ? 512'd0 : b_rsp_data_g;
    wire [511:0] b2_take_data  = b_head_zero ? 512'd0 : group_w_rsp_pair_data;
    // Escape tag [519:518]=2'b00 encodes piggybacked B2 nibble line in existing 520b u_a_wr_fifo!
    // Bit 513 preserves exact load_slot position so mat_clk `m_a_wslot` collision guard works unchanged!
    assign      b2_wr_data     = {2'b00, b_meta_hi[b_meta_head], b_meta_w2nib[b_meta_head],
                                  b_meta_waddr[b_meta_head][8], 1'b0, b2_take_data};
    wire        b_load_done    = !b_load_busy || ((b_rec_cnt == b_total_lines) && (b_meta_cnt == 3'd0));
    wire [521:0] b_wr_in_data  = {b_meta_hi[b_meta_head], b_meta_waddr[b_meta_head], b_take_data};

    for (genvar g = 0; g < 4; g = g + 1) begin : grp_rd_mux
        if (g < 2) begin
            assign group_rd_valid[4*g+:4]             = (r_b_w == g[0]) ? b_rd_valid  : 4'd0;
            assign group_rsp_ready[4*g+:4]            = (r_b_w == g[0]) ? b_rsp_ready : 4'd0;
            assign group_rd_row[4*ADDR_W*g+:4*ADDR_W] = b_rd_row_vec;
        end else begin
            assign group_rd_valid[4*g+:4]             = (r_a_x == g[0]) ? a_rd_valid  : 4'd0;
            assign group_rsp_ready[4*g+:4]            = (r_a_x == g[0]) ? a_rsp_ready : 4'd0;
            assign group_rd_row[4*ADDR_W*g+:4*ADDR_W] = a_rd_row_vec;
        end
    end

    // Shared combinational A-exponent update (drives BOTH load_a_exp FF AND direct slot_cmd_in_data!)
    reg [7:0] load_a_exp_next [0:3][0:3];
    always @* begin
        for (integer t = 0; t < 4; t = t + 1)
            for (integer r = 0; r < 4; r = r + 1)
                load_a_exp_next[t][r] = load_a_exp[t][r];
        if (a_exp_p1_v) begin
            if (r_mode == 2'd2) begin
                load_a_exp_next[0][a_exp_p1_row[1:0]] = max2_u8(load_a_exp[0][a_exp_p1_row[1:0]], a_exp_p1_t0);
                load_a_exp_next[1][a_exp_p1_row[1:0]] = max2_u8(load_a_exp[1][a_exp_p1_row[1:0]], a_exp_p1_t1);
                load_a_exp_next[2][a_exp_p1_row[1:0]] = max2_u8(load_a_exp[2][a_exp_p1_row[1:0]], a_exp_p1_t2);
                load_a_exp_next[3][a_exp_p1_row[1:0]] = max2_u8(load_a_exp[3][a_exp_p1_row[1:0]], a_exp_p1_t3);
            end else begin
                load_a_exp_next[a_exp_p1_row[3:2]][a_exp_p1_row[1:0]] =
                    max2_u8(load_a_exp[a_exp_p1_row[3:2]][a_exp_p1_row[1:0]], a_p1_all);
            end
        end
    end

    // Flatten stripe exponents / W4 scales for u_slot_cmd_fifo
    reg [127:0]  load_a_exp_flat;
    reg [511:0]  load_b_exp_flat;
    always @* begin
        for (integer t = 0; t < 4; t = t + 1) begin
            for (integer r = 0; r < 4; r = r + 1)
                load_a_exp_flat[t*32 + r*8+:8] = load_a_exp_next[t][r];
            for (integer c = 0; c < 16; c = c + 1)
                load_b_exp_flat[t*128 + c*8+:8] = load_b_exp[t][c];
        end
        if ((ENABLE_M1_FOLD != 0) && r_fold)
            load_a_exp_flat[15:8] = load_a_exp_next[0][0];
    end
    wire [1023:0] load_b_payload = r_w4 ? {load_w4_sc[1], load_w4_sc[0]} : {512'd0, load_b_exp_flat};

    // 2-entry `clk`-domain Output Tile Coordinate Queue (max 2 tiles in flight => u_res_fifo NEVER overflows!)
    reg [2:0]        out_tile_q_cnt;
    reg [15:0]       out_tile_q_row [0:1];
    reg [15:0]       out_tile_q_col [0:1];
    reg [1:0] q_rotate [0:1][0:3];
    wire [1:0] pub_rotate [0:3];
    // At most two published output descriptors. Slot 0 is always the head.
    reg [ADDR_W+1:0] q_row_word [0:1][0:15];
    reg [ADDR_W+1:0] row_delta [0:15];
    wire [ADDR_W+1:0] pub_word [0:15];
    for (genvar rr = 0; rr < 16; rr = rr+1) begin : row_base
        // Decode constant stride multiples ahead of descriptor publication.
        // Arithmetic wraps at the original SRAM word address width.
        always @(posedge clk)
            row_delta[rr] <= (rr[0] ? r_c_stride      : '0) +
                             (rr[1] ? r_c_stride << 1 : '0) +
                             (rr[2] ? r_c_stride << 2 : '0) +
                             (rr[3] ? r_c_stride << 3 : '0);
        assign pub_word[rr] = load_c_row_word + row_delta[rr];
    end

    wire             stripe_load_finishing = (a_load_busy || b_load_busy) && a_load_done && b_load_done;
    wire             slot_want_pub         = slot_pub_pending || stripe_load_finishing;
    wire             slot_cmd_in_ready;
    wire             slot_cmd_in_valid = slot_want_pub && (!load_tfirst || (out_tile_q_cnt < 3'd2));
    wire             slot_cmd_push     = slot_cmd_in_valid && slot_cmd_in_ready;
    wire             next_load_slot    = load_slot ^ slot_cmd_push;
    wire [1186:0]    slot_cmd_in_data  = {
        load_slot, r_mode, r_int8, r_w4, load_steps, load_tfirst, load_tlast, load_col_half,
        load_act_rows, stripe_a_wr_cnt, stripe_b_wr_cnt, load_a_exp_flat, load_b_payload
    };

    // =========================================================================
    // 5 PROVEN ZERO-BRAM ASYNC GRAY CDC FIFOs (`clk` <-> `mat_clk`, 0 CritCDC!)
    // =========================================================================
    wire m_a_wr_offer, m_b_wr_offer, m_a_wr_take, m_b_wr_take;
    wire         m_a_wr_valid;
    wire [519:0] m_a_wr_data;
    opennpu_async_fifo #(.WIDTH(520), .LOG_DEPTH(3)) u_a_wr_fifo (
        .write_resetn(rst_n), .read_resetn(mat_rst_n),
        .write_clk(clk), .in_valid(a_wr_in_valid), .in_ready(a_wr_in_ready), .in_data(a_wr_in_data),
        .read_clk(mat_clk), .out_valid(m_a_wr_offer), .out_ready(m_a_wr_take), .out_data(m_a_wr_data)
    );

    wire         m_b_wr_valid;
    wire [521:0] m_b_wr_data;
    opennpu_async_fifo #(.WIDTH(522), .LOG_DEPTH(3)) u_b_wr_fifo (
        .write_resetn(rst_n), .read_resetn(mat_rst_n),
        .write_clk(clk), .in_valid(b_wr_in_valid), .in_ready(b_wr_in_ready), .in_data(b_wr_in_data),
        .read_clk(mat_clk), .out_valid(m_b_wr_offer), .out_ready(m_b_wr_take), .out_data(m_b_wr_data)
    );

    wire          m_cmd_valid, m_cmd_ready;
    wire [1186:0] m_cmd_data;
    opennpu_async_fifo #(.WIDTH(1187), .LOG_DEPTH(2)) u_slot_cmd_fifo (
        .write_resetn(rst_n), .read_resetn(mat_rst_n),
        .write_clk(clk), .in_valid(slot_cmd_in_valid), .in_ready(slot_cmd_in_ready), .in_data(slot_cmd_in_data),
        .read_clk(mat_clk), .out_valid(m_cmd_valid), .out_ready(m_cmd_ready), .out_data(m_cmd_data)
    );

    wire         m_slot_done_valid, m_slot_done_ready;
    wire         m_slot_done_id;
    wire         c_slot_done_valid, c_slot_done_id;
    opennpu_async_fifo #(.WIDTH(1), .LOG_DEPTH(2)) u_slot_done_fifo (
        .write_resetn(mat_rst_n), .read_resetn(rst_n),
        .write_clk(mat_clk), .in_valid(m_slot_done_valid), .in_ready(m_slot_done_ready), .in_data(m_slot_done_id),
        .read_clk(clk), .out_valid(c_slot_done_valid), .out_ready(1'b1), .out_data(c_slot_done_id)
    );

    wire         res_fifo_in_ready;
    wire         pe_last_res_beat;
    wire [518:0] res_fifo_in_data = {
        pe_nan_inf_flag, pe_last_res_beat, pe_result_hi_half, pe_result_tile, pe_result_row, pe_result_row_data
    };
    wire         of_valid, out_fifo_pop;
    wire [518:0] of_word;
    opennpu_async_fifo #(.WIDTH(519), .LOG_DEPTH(6)) u_res_fifo (
        .write_resetn(mat_rst_n), .read_resetn(rst_n),
        .write_clk(mat_clk), .in_valid(pe_result_valid), .in_ready(res_fifo_in_ready), .in_data(res_fifo_in_data),
        .read_clk(clk), .out_valid(of_valid), .out_ready(out_fifo_pop), .out_data(of_word)
    );

    // =========================================================================
    // DOMAIN B (`mat_clk` = 2x `core_clk`): Local Buffers + II=1 Compute Streamer
    // =========================================================================
    wire         m_a_we_even = m_a_wr_data[519];
    wire         m_a_we_odd  = m_a_wr_data[518];
    wire         m_a_is_b2   = (ENABLE_M1_FOLD != 0) && !m_a_we_even && !m_a_we_odd;
    wire         m_a_b2_hi   = m_a_wr_data[517];
    wire [3:0]   m_a_wrow    = m_a_wr_data[517:514];
    wire [1:0]   m_a_waddr2  = m_a_wr_data[513:512]; // {slot, chunk[1]}
    wire [255:0] m_a_wdata_e = m_a_wr_data[511:256];
    wire [255:0] m_a_wdata_o = m_a_wr_data[255:0];
    wire         m_a_wslot   = m_a_waddr2[1];
    wire [8:0]   m_a_b2_waddr = {m_a_wslot, 5'd0, m_a_wr_data[516:514]};

    wire         m_b_whi   = m_b_wr_data[521];
    wire [8:0]   m_b_waddr = m_b_wr_data[520:512];
    wire [511:0] m_b_wdata = m_b_wr_data[511:0];
    wire         m_b_wslot = m_b_waddr[8];
    wire         m_a_b2_wr = m_a_wr_valid && m_a_is_b2;
    wire         m_b_lo_we = (m_b_wr_valid && !m_b_whi) || (m_a_b2_wr && !m_a_b2_hi);
    wire         m_b_hi_we = (m_b_wr_valid &&  m_b_whi) || (m_a_b2_wr &&  m_a_b2_hi);
    wire [8:0]   b_ram_waddr = ((ENABLE_M1_FOLD != 0) && m_a_b2_wr) ? m_a_b2_waddr : m_b_waddr;
    wire [511:0] b_ram_wdata = ((ENABLE_M1_FOLD != 0) && m_a_b2_wr) ? m_a_wr_data[511:0] : m_b_wdata;

    // 1. A Stripe Buffer (pure `mat_clk` Even/Odd Chunk LUTRAM: 32-elem/cyc write, 0 extra LUTRAM!)
    wire [2:0]  a_buf_raddr;
    wire [1:0]  a_buf_rsb;
    wire [63:0] a_buf_rdata [0:15];
    for (genvar gr = 0; gr < 16; gr = gr + 1) begin : a_buf_row
        wire [63:0] sb_q [0:3];
        for (genvar gsb = 0; gsb < 4; gsb = gsb + 1) begin : a_buf_sb
            reg [63:0] mem_e [0:3];
            reg [63:0] mem_o [0:3];
            always @(posedge mat_clk) begin
                if (m_a_wr_valid && (m_a_wrow == gr[3:0])) begin
                    if (m_a_we_even) mem_e[m_a_waddr2] <= m_a_wdata_e[64*gsb+:64];
                    if (m_a_we_odd)  mem_o[m_a_waddr2] <= m_a_wdata_o[64*gsb+:64];
                end
            end
            assign sb_q[gsb] = a_buf_raddr[0] ? mem_o[{a_buf_raddr[2], a_buf_raddr[1]}]
                                              : mem_e[{a_buf_raddr[2], a_buf_raddr[1]}];
        end
        assign a_buf_rdata[gr] = sb_q[a_buf_rsb];
    end

    // 2. B Stripe Buffers (pure `mat_clk` 16 SDP RAMB36E2, 0 LUTs, 0 cross-clock arcs!)
    wire [8:0]   b_raddr;
    reg  [511:0] b_lo_q, b_hi_q;
    for (genvar gs = 0; gs < 8; gs = gs + 1) begin : b_bram_slice
        reg [63:0] mem_lo [0:511];
        reg [63:0] mem_hi [0:511];
        always @(posedge mat_clk) begin
            if (m_b_lo_we) mem_lo[b_ram_waddr] <= b_ram_wdata[64*gs+:64];
            if (m_b_hi_we) mem_hi[b_ram_waddr] <= b_ram_wdata[64*gs+:64];
            b_lo_q[64*gs+:64] <= mem_lo[b_raddr];
            b_hi_q[64*gs+:64] <= mem_hi[b_raddr];
        end
    end

    // Unpack next stripe command from u_slot_cmd_fifo
    wire          m_slot        = m_cmd_data[1186];
    wire [1:0]    m_mode        = m_cmd_data[1185:1184];
    wire          m_int8        = m_cmd_data[1183];
    wire          m_w4          = m_cmd_data[1182];
    wire [6:0]    m_steps       = m_cmd_data[1181:1175];
    wire          m_tfirst      = m_cmd_data[1174];
    wire          m_tlast       = m_cmd_data[1173];
    wire          m_col_half    = m_cmd_data[1172];
    wire [4:0]    m_act_rows    = m_cmd_data[1171:1167];
    wire [6:0]    m_a_wr_expect = m_cmd_data[1166:1160];
    wire [7:0]    m_b_wr_expect = m_cmd_data[1159:1152];
    wire [127:0]  m_a_exp_flat  = m_cmd_data[1151:1024];
    wire [1023:0] m_b_payload   = m_cmd_data[1023:0];

    localparam [1:0] S_IDLE = 2'd0, S_PRE0 = 2'd1, S_PRE1 = 2'd2, S_RUN = 2'd3;
    reg [1:0]    sstate;
    reg [6:0]    st_step;
    reg [4:0]    bfp_cooldown;
    reg          mat_tile_drain_active;
    reg          drain_in_progress;
    reg          i8_drain_safe;
    reg [6:0]    m_a_wr_seen [0:1];
    reg [7:0]    m_b_wr_seen [0:1];

    // Active stripe parameters latched in `mat_clk`
    reg          run_slot;
    reg [1:0]    run_mode;
    reg          run_int8, run_w4;
    reg [6:0]    run_steps;
    reg          run_tfirst, run_tlast, run_col_half;
    reg [15:0]   run_row_en;
    reg [127:0]  run_a_exp;
    reg [1023:0] run_b_payload;
    reg [511:0]  b_h0, b_h1;
    reg [255:0]  b_h2_k1, b_h3_k1;
    // A path: the storage read and the final lane permutation use
    // the same two stage boundaries as the previous A register + PE launch.
    (* max_fanout = 32 *) reg [3:0] a_read_idx;
    (* max_fanout = 32 *) reg [1:0] a_lane;
    (* max_fanout = 32 *) reg a_xpose;
    (* max_fanout = 32 *) reg a_fold;
    reg [63:0] a_rd_group [0:15];

    // All memory WE and per-slot counters already consume *_wr_valid.
    assign m_b_wr_take  = (sstate == S_IDLE) || (m_b_wslot != run_slot);
    assign m_b_wr_valid = m_b_wr_offer && m_b_wr_take;
    assign m_a_wr_take  = ((sstate == S_IDLE) || (m_a_wslot != run_slot)) && !(m_a_is_b2 && m_b_wr_valid);
    assign m_a_wr_valid = m_a_wr_offer && m_a_wr_take;

    assign pe_mode    = run_mode;
    assign pe_is_int8 = run_int8;
    assign pe_is_w4   = run_w4;

    assign pe_last_res_beat = pe_result_valid &&
                              ((run_mode == 2'd2) ? (pe_result_row == 2'd3) :
                               ((ENABLE_M1_FOLD != 0) && (run_mode == 2'd3)) ? (pe_result_tile == 2'd3 && pe_result_row == 2'd0) :
                                                                               (pe_result_tile == 2'd3 && pe_result_row == 2'd3)) &&
                              (!run_int8 || pe_result_hi_half);

    wire m_need_m1_2rd = (m_mode == 2'd1) && !m_w4;
    wire r_need_m1_2rd = (run_mode == 2'd1) && !run_w4;
    wire m_wr_ready_ok = (m_a_wr_seen[m_slot] == m_a_wr_expect) &&
                         (m_b_wr_seen[m_slot] == m_b_wr_expect);
    wire m_bfp_cd_ok   = m_int8 || (|m_steps[6:5]) || (bfp_cooldown <= m_steps[4:0]);
    // Keep the entire stripe length: 32 and 64 are not zero.
    // The 16-cycle scanner is reserved at the END of a stripe, not at its first step.
    wire exec_can_start = (sstate == S_IDLE) && m_cmd_valid && m_wr_ready_ok &&
                          m_bfp_cd_ok && (!m_tfirst || !mat_tile_drain_active ||
                            (!m_int8 && drain_in_progress && (m_mode == 2'd0) && (m_steps >= 7'd16)) ||
                            ( m_int8 && i8_drain_safe     && (m_mode == 2'd0) && (m_steps >= 7'd16)));
    // Capture on the original idle edge. Retire that stable offer on
    // PRE0/PRE1, where a second command can never start. Even the shortest
    // stripe has PRE1 and RUN before the next IDLE. Each command reserves
    // a ping-pong slot until RUN, so at most two of four FIFO words can be
    // pending. The delayed pop cannot withhold a producer credit.
    reg cmd_retire_q;
    always @(posedge mat_clk) cmd_retire_q <= mat_rst_n && exec_can_start;
    assign m_cmd_ready = cmd_retire_q;

    // Once drain has started at most 16 FP rows remain (or <=6 beats for INT8 tile 3).
    wire m_run_last_step = (sstate == S_RUN) && ((st_step + 7'd1) == run_steps);
    // so Gray CDC round-trip completes before loader finishes the opposite slot (m_a/b_wr_take block collisions!).
    wire m_early_m0   = !run_w4 && (run_mode == 2'd0) && (|run_steps[6:5]);
    wire m_early_fold = (ENABLE_M1_FOLD != 0) && (run_mode == 2'd3);
    wire m_early      = m_early_m0 || m_early_fold;
    wire [6:0] m_early_step = m_early_fold ? 7'd8 : (run_steps[6] ? 7'd47 : 7'd15);
    assign m_slot_done_valid = m_early ? ((sstate == S_RUN) && (st_step == m_early_step))
                                       : m_run_last_step;
    assign m_slot_done_id    = run_slot;

    wire [6:0] fetch_step = (sstate == S_PRE1) ? 7'd0 : (st_step + 7'd1);
    wire [4:0] fetch_p    = fetch_step[5:1];

    // Predecode one cycle ahead. PRE1 always consumes index zero.
    // RUN at step n reads n+1 and prepares the bank for n+2.
    assign a_buf_raddr = {run_slot, a_read_idx[3:2]};
    assign a_buf_rsb = a_read_idx[1:0];
    always @(posedge mat_clk) begin
        if (!mat_rst_n || sstate == S_IDLE || sstate == S_PRE0)
            a_read_idx <= 4'd0;
        else if (sstate == S_PRE1)
            a_read_idx <= (run_mode == 2'd2) ? 4'd1 : 4'd0;
        else
            a_read_idx <= (run_mode == 2'd2) ? (st_step[3:0] + 4'd2) :
                          ((ENABLE_M1_FOLD != 0) && (run_mode == 2'd3)) ? ({1'b0, st_step[3:1]} + 4'd1) :
                          (st_step[5:2] + {3'd0, st_step[1]});
        a_lane  <= fetch_step[1:0];
        a_xpose <= (run_mode == 2'd2);
        a_fold  <= (ENABLE_M1_FOLD != 0) && (run_mode == 2'd3);
        for (integer r = 0; r < 16; r = r+1)
            a_rd_group[r] <= a_buf_rdata[r];
    end

    reg [255:0] a_rd_next;
    always @* begin
        a_rd_next = 256'd0;
        if (a_fold) begin
            a_rd_next[15:0]  = a_lane[0] ? a_rd_group[0][47:32] : a_rd_group[0][15:0];
            a_rd_next[31:16] = a_lane[0] ? a_rd_group[0][63:48] : a_rd_group[0][31:16];
        end else if (a_xpose) begin
            for (integer t = 0; t < 4; t = t + 1) begin
                for (integer r = 0; r < 4; r = r + 1) begin
                    if (run_row_en[r])
                        a_rd_next[t*64 + r*16+:16] = a_rd_group[r][t*16+:16];
                end
            end
        end else begin
            for (integer r = 0; r < 16; r = r + 1) begin
                if (run_row_en[r])
                    a_rd_next[r*16+:16] = a_rd_group[r][a_lane*16+:16];
            end
        end
    end

    reg [8:0] b_raddr_c;
    always @* begin
        if (run_w4) begin
            b_raddr_c = (run_mode == 2'd2) ? {run_slot, 5'd0, fetch_step[2:0]} :
                        ((ENABLE_M1_FOLD != 0) && (run_mode == 2'd3)) ? {run_slot, 5'd0, fetch_step[3:1]} :
                                                                        {run_slot, 5'd0, fetch_step[4:2]};
        end else if (run_mode == 2'd1) begin
            if (sstate == S_PRE0)        b_raddr_c = {run_slot, 2'd0, 1'b0, 5'd0};
            else if (sstate == S_PRE1)   b_raddr_c = {run_slot, 2'd0, 1'b1, 5'd0};
            else if (!st_step[0])        b_raddr_c = {run_slot, 2'd0, 1'b0, (st_step[5:1] + 5'd1)};
            else                         b_raddr_c = {run_slot, 2'd0, 1'b1, (st_step[5:1] + 5'd1)};
        end else if (run_mode == 2'd2) begin
            b_raddr_c = {run_slot, 4'd0, fetch_step[3:0]};
        end else begin
            b_raddr_c = {run_slot, 3'd0, fetch_p};
        end
    end
    assign b_raddr = b_raddr_c;

    // alongside its existing BRAM read, never re-registering the data.
    // The three scale choices and the BF16/INT8 sources are one-hot.
    wire [1023:0] b_run_data, b_run_w4_sc;
    wire [511:0] b_run_exp = run_w4 ? 512'd0 : run_b_payload[511:0];
    wire fmt_fold = (ENABLE_M1_FOLD != 0) && run_mode == 2'd3;
    wire fmt_m0 = run_mode == 2'd0 || (run_mode == 2'd3 && !fmt_fold);
    wire m1_or_fold = run_mode == 2'd1 || fmt_fold;
    for (genvar g = 0; g < 16; g = g + 1) begin : b_select
        localparam integer T = g / 4;
        localparam integer H = g % 4;
        wire [511:0] source = (T < 2) ? b_lo_q : b_hi_q;
        wire [1023:0] even_m1 = {b_hi_q[255:0], b_lo_q[255:0], b_h1[255:0], b_h0[255:0]};
        wire [1023:0] odd_m1  = {b_h3_k1, b_h2_k1, b_h1[511:256], b_h0[511:256]};
        wire use_wide = (run_mode == 2'd2) || (T == 0 && fmt_m0);
        (* keep = "true" *) reg take_a, take_b, take_c, take_d;
        (* keep = "true" *) reg sc_full, sc_lo, sc_hi;
        (* keep = "true" *) reg [3:0] wt_m1;
        (* keep = "true" *) reg [1:0] wt_fold, wt_m2;
        (* keep = "true" *) reg [7:0] wt_m0;
        always @(posedge mat_clk) begin
            take_a <= !run_w4 && run_mode == 2'd1 && !fetch_step[0];
            take_b <= !run_w4 && run_mode == 2'd1 &&  fetch_step[0];
            take_c <= !run_w4 && ((run_mode == 2'd2) ||
                                  (T == 0 && run_mode != 2'd1 && !fetch_step[0]));
            take_d <= !run_w4 && T == 0 && run_mode != 2'd1 && run_mode != 2'd2 && fetch_step[0];
            sc_full <= run_w4 && m1_or_fold;
            sc_lo   <= run_w4 && use_wide && !run_col_half;
            sc_hi   <= run_w4 && use_wide &&  run_col_half;
            // Fold uses the even phase candidates 0 and 2 from M1.
            for (integer p = 0; p < 4; p = p + 1)
                wt_m1[p] <= run_w4 && ((run_mode == 2'd1 && fetch_step[1:0] == p[1:0]) ||
                                       (fmt_fold && {fetch_step[0],1'b0} == p[1:0]));
            for (integer p = 0; p < 2; p = p + 1) begin
                wt_fold[p] <= run_w4 && fmt_fold && fetch_step[0] == p[0];
                wt_m2[p] <= run_w4 && run_mode == 2'd2 && run_col_half == p[0];
            end
            for (integer p = 0; p < 8; p = p + 1)
                wt_m0[p] <= run_w4 && T == 0 && fmt_m0 && {fetch_step[1:0],run_col_half} == p[2:0];
        end
        reg [63:0] wt_even, wt_odd;
        always @* begin
            wt_even = 64'd0;
            wt_odd = 64'd0;
            for (integer p = 0; p < 4; p = p + 1)
                wt_even = wt_even | ({64{wt_m1[p]}} & source[128*p+(T%2)*64+:64]);
            for (integer p = 0; p < 2; p = p + 1) begin
                wt_odd  = wt_odd  | ({64{wt_fold[p]}} & source[256*p+(T%2)*64+128+:64]);
                wt_even = wt_even | ({64{wt_m2[p]}} & b_lo_q[128*T+p*64+:64]);
            end
            for (integer p = 0; p < 8; p = p + 1)
                wt_even = wt_even | ({64{wt_m0[p]}} & b_lo_q[64*p+:64]);
        end
        wire [255:0] w4_word = unpack_16x4_pair(wt_even,wt_odd);
        assign b_run_data[g*64+:64] =
            ({64{take_a}} & even_m1[g*64+:64]) |
            ({64{take_b}} & odd_m1[g*64+:64]) |
            ({64{take_c}} & source[(T%2)*256+H*64+:64]) |
            ({64{take_d}} & b_lo_q[256+H*64+:64]) |
            w4_word[H*64+:64];
        assign b_run_w4_sc[g*64+:64] =
            ({64{sc_full}} & run_b_payload[g*64+:64]) |
            ({64{sc_lo}} & run_b_payload[H*64+:64]) |
            ({64{sc_hi}} & run_b_payload[256+H*64+:64]);
    end
`ifndef SYNTHESIS
    // Compare every RUN beat including unused bits against the original mux.
    reg [1023:0] ref_b_word;
    reg [1023:0] ref_b_scale;
    // The four W4 unpack temporaries are assigned and consumed in the same branch.
    /* verilator lint_off LATCH */
    always @* begin
    /* verilator lint_on LATCH */
        ref_b_word  = 1024'd0;
        ref_b_scale = 1024'd0;
        if (run_w4) begin
            if ((ENABLE_M1_FOLD != 0) && (run_mode == 2'd3)) begin
                reg [127:0] f_lo_ev, f_lo_od, f_hi_ev, f_hi_od;
                f_lo_ev = st_step[0] ? b_lo_q[383:256] : b_lo_q[127:0];
                f_lo_od = st_step[0] ? b_lo_q[511:384] : b_lo_q[255:128];
                f_hi_ev = st_step[0] ? b_hi_q[383:256] : b_hi_q[127:0];
                f_hi_od = st_step[0] ? b_hi_q[511:384] : b_hi_q[255:128];
                ref_b_scale = run_b_payload;
                ref_b_word[0+:256]   = unpack_16x4_pair(f_lo_ev[63:0],   f_lo_od[63:0]);
                ref_b_word[256+:256] = unpack_16x4_pair(f_lo_ev[127:64], f_lo_od[127:64]);
                ref_b_word[512+:256] = unpack_16x4_pair(f_hi_ev[63:0],   f_hi_od[63:0]);
                ref_b_word[768+:256] = unpack_16x4_pair(f_hi_ev[127:64], f_hi_od[127:64]);
            end else if (run_mode == 2'd1) begin
                ref_b_scale = run_b_payload;
                ref_b_word[0+:256]   = unpack_16x4_to_16x16(b_lo_q[128*st_step[1:0]+:64]);
                ref_b_word[256+:256] = unpack_16x4_to_16x16(b_lo_q[128*st_step[1:0]+64+:64]);
                ref_b_word[512+:256] = unpack_16x4_to_16x16(b_hi_q[128*st_step[1:0]+:64]);
                ref_b_word[768+:256] = unpack_16x4_to_16x16(b_hi_q[128*st_step[1:0]+64+:64]);
            end else if (run_mode == 2'd2) begin
                for (integer t = 0; t < 4; t = t + 1) begin
                    ref_b_scale[t*256+:256] = run_col_half ? run_b_payload[511:256]
                                                           : run_b_payload[255:0];
                    ref_b_word[t*256+:256]  = unpack_16x4_to_16x16(b_lo_q[128*t + (run_col_half ? 64 : 0)+:64]);
                end
            end else begin
                ref_b_scale[0+:256] = run_col_half ? run_b_payload[511:256]
                                                   : run_b_payload[255:0];
                ref_b_word[0+:256]  = unpack_16x4_to_16x16(b_lo_q[128*st_step[1:0] + (run_col_half ? 64 : 0)+:64]);
            end
        end else if (run_mode == 2'd1) begin
            if (!st_step[0])
                ref_b_word = {b_hi_q[255:0], b_lo_q[255:0], b_h1[255:0], b_h0[255:0]};
            else
                ref_b_word = {b_h3_k1, b_h2_k1, b_h1[511:256], b_h0[511:256]};
        end else if (run_mode == 2'd2) begin
            ref_b_word = {b_hi_q[511:256], b_hi_q[255:0], b_lo_q[511:256], b_lo_q[255:0]};
        end else begin
            ref_b_word[0+:256] = st_step[0] ? b_lo_q[511:256] : b_lo_q[255:0];
        end
    end

    always @(posedge mat_clk) if (mat_rst_n && sstate == S_RUN)
        assert ({b_run_data,b_run_w4_sc} == {ref_b_word,ref_b_scale})
            else $fatal(1, "HF r3 B source selection mismatch");
`endif

    // IDLE is entered exactly on reset or the last RUN step and left on
    // acceptance. Register this predicate alongside sstate, one CE per
    // 64 payload bits. The preview becomes live only on acceptance.
    (* dont_touch = "true" *) reg [17:0] payload_idle;
    always @(posedge mat_clk) begin
        if (!mat_rst_n || m_run_last_step) payload_idle <= {18{1'b1}};
        else if (exec_can_start) payload_idle <= 18'd0;
    end
    always @(posedge mat_clk) begin
        for (integer i = 0; i < 2; i = i + 1)
            if (payload_idle[16+i]) run_a_exp[i*64+:64] <= m_a_exp_flat[i*64+:64];
        for (integer i = 0; i < 16; i = i + 1)
            if (payload_idle[i]) run_b_payload[i*64+:64] <= m_b_payload[i*64+:64];
    end

    // PRE1 primes the even half. Each RUN beat prepares the next half.
    // These data registers are unobservable until the corresponding valid.
    always @(posedge mat_clk) begin
        if (r_need_m1_2rd) begin
            if ((sstate == S_PRE1) || ((sstate == S_RUN) && st_step[0])) begin
                b_h0 <= b_lo_q;
                b_h1 <= b_hi_q;
            end
            if ((sstate == S_RUN) && !st_step[0]) begin
                b_h2_k1 <= b_lo_q[511:256];
                b_h3_k1 <= b_hi_q[511:256];
            end
        end
        if (sstate == S_RUN) begin
            pe_a_data     <= a_rd_next;
            pe_a_exp      <= run_a_exp;
            pe_b_data     <= b_run_data;
            pe_b_exp      <= b_run_exp;
            pe_b_w4_scale <= b_run_w4_sc;
        end
    end

    always @(posedge mat_clk) begin
        if (!mat_rst_n) begin
            sstate <= S_IDLE; st_step <= 7'd0; bfp_cooldown <= 5'd0;
            mat_tile_drain_active <= 1'b0;
            drain_in_progress <= 1'b0;
            i8_drain_safe <= 1'b0;
            m_a_wr_seen[0] <= 7'd0; m_a_wr_seen[1] <= 7'd0;
            m_b_wr_seen[0] <= 8'd0; m_b_wr_seen[1] <= 8'd0;
            run_slot <= 1'b0; run_mode <= 2'd0; run_int8 <= 1'b0; run_w4 <= 1'b0;
            run_steps <= 7'd0; run_tfirst <= 1'b0; run_tlast <= 1'b0; run_col_half <= 1'b0;
            run_row_en <= 16'd0;
            pe_k_valid <= 1'b0; pe_stripe_first <= 1'b0; pe_stripe_last <= 1'b0;
            pe_tile_first_stripe <= 1'b0; pe_tile_last_stripe <= 1'b0;
        end else begin
            pe_k_valid           <= 1'b0;
            pe_stripe_first      <= 1'b0;
            pe_stripe_last       <= 1'b0;
            pe_tile_first_stripe <= 1'b0;
            pe_tile_last_stripe  <= 1'b0;
            if (bfp_cooldown != 5'd0) bfp_cooldown <= bfp_cooldown - 5'd1;
            //   readout latency. First tile-3 beat appears at T=26 -> i8_drain_safe registers at T=27 ->
            //   earliest M0 exec_can_start at T=27 -> S_PRE1 at T=28 -> S_RUN(st_step=0) at T=29 ->
            //   pe_k_valid at T=30 -> pin_r0 at T=31 -> align_r1 at T=32 -> dsp v_p[0..3] at T=33..36 ->
            //   i8_run0/1 first overwritten at T=36, strictly +5 mat_clk AFTER D_I8_OUT finishes its
            //   final read of pe_i8_a1[3][3] at T=31! Old pe_last_res_beat clears mat_tile_drain_active
            //   at T=33, while m_steps>=16 guarantees new m_run_last_step cannot set it until >= T=44.
            drain_in_progress <= pe_result_valid && !pe_last_res_beat;
            i8_drain_safe     <= pe_result_valid && !pe_last_res_beat && (pe_result_tile == 2'd3);
            if (pe_last_res_beat)     mat_tile_drain_active <= 1'b0;

            // Track A/B FIFO writes landing in each ping-pong slot
            if (m_a_wr_valid) m_a_wr_seen[m_a_wslot] <= m_a_wr_seen[m_a_wslot] + 7'd1;
            if (m_b_wr_valid) m_b_wr_seen[m_b_wslot] <= m_b_wr_seen[m_b_wslot] + 8'd1;

            case (sstate)
                S_IDLE: begin
                    if (exec_can_start) begin
                        st_step       <= 7'd0;
                        run_slot      <= m_slot;
                        run_mode      <= m_mode;
                        run_int8      <= m_int8;
                        run_w4        <= m_w4;
                        run_steps     <= m_steps;
                        run_tfirst    <= m_tfirst;
                        run_tlast     <= m_tlast;
                        run_col_half  <= m_col_half;
                        for (integer r = 0; r < 16; r = r + 1)
                            run_row_en[r] <= ({1'b0, r[3:0]} < m_act_rows);
                        m_a_wr_seen[m_slot] <= 7'd0;
                        m_b_wr_seen[m_slot] <= 8'd0;
                        sstate <= m_need_m1_2rd ? S_PRE0 : S_PRE1;
                    end
                end
                S_PRE0: begin
                    sstate <= S_PRE1;
                end
                S_PRE1: begin
                    sstate <= S_RUN;
                end
                S_RUN: begin
                    pe_k_valid           <= 1'b1;
                    pe_stripe_first      <= run_int8 ? (run_tfirst && (st_step == 7'd0))
                                                     : (st_step == 7'd0);
                    pe_stripe_last       <= run_int8 ? (run_tlast && ((st_step + 7'd1) == run_steps))
                                                     : ((st_step + 7'd1) == run_steps);
                    pe_tile_first_stripe <= run_tfirst;
                    pe_tile_last_stripe  <= run_tlast;
                    if (m_run_last_step) begin
                        if (!run_int8) bfp_cooldown <= 5'd16;
                        if (run_tlast) mat_tile_drain_active <= 1'b1;
                        sstate <= S_IDLE;
                    end else begin
                        st_step <= st_step + 7'd1;
                    end
                end
                default: sstate <= S_IDLE;
            endcase
`ifndef SYNTHESIS
            assert (payload_idle == {18{sstate == S_IDLE}})
                else $fatal(1, "Stripe payload preview out of phase");
            if (cmd_retire_q)
                assert (m_cmd_valid && (sstate == S_PRE0 || sstate == S_PRE1))
                    else $fatal(1, "Stripe FIFO retire out of phase");
            if (pe_result_valid)
                assert (res_fifo_in_ready) else $fatal(1, "CDC bug: u_res_fifo overflow!");
            if (m_slot_done_valid)
                assert (m_slot_done_ready) else $fatal(1, "CDC bug: u_slot_done_fifo overflow!");
            if (exec_can_start && m_a_wr_valid)
                assert (m_a_wslot != m_slot) else $fatal(1, "CDC bug: A-write collision on exec_slot!");
            if (exec_can_start && m_b_wr_valid)
                assert (m_b_wslot != m_slot) else $fatal(1, "CDC bug: B-write collision on exec_slot!");
            if (exec_can_start && m_int8 && m_tfirst && mat_tile_drain_active)
                assert (m_steps >= 7'd16 && m_mode == 2'd0) else $fatal(1, "r6c P1-03 bug: illegal INT8 drain overlap!");
`endif
        end
    end

    // =========================================================================
    // Engine 3 (`clk`): Result FIFO Consumer & X0/X1 SRAM Writer
    // =========================================================================
    wire [511:0] of_data      = of_word[511:0];
    wire [1:0]   of_row       = of_word[513:512];
    wire [1:0]   of_tile      = of_word[515:514];
    wire         of_hi        = of_word[516];
    wire         of_last_beat = of_word[517];
    wire         of_nan_inf   = of_word[518];

    wire [15:0]       out_tile_row_base   = out_tile_q_row[0];
    wire [15:0]       out_tile_col_base   = out_tile_q_col[0];

    reg [511:0] i8_even_buf;
    reg         i8_phase2;
    reg         i8_phase2_last;
    reg [511:0] i8_hi16_buf;
    reg [3:0]   i8_hi16_r_local;
    reg [15:0]  i8_hi16_col;

    wire [3:0]  cur_out_r_local = (r_mode == 2'd0) ? {of_tile, of_row} : {2'd0, of_row};
    wire [15:0] cur_out_r       = out_tile_row_base + {12'd0, cur_out_r_local};
    wire [15:0] cur_out_c = r_mode[0]
                            ? (out_tile_col_base + (r_int8 ? {9'd0, of_tile, 5'd0} : {10'd0, of_tile, 4'd0}))
                            : out_tile_col_base;
    wire        cur_out_in_bounds = (cur_out_r < r_m) && (cur_out_c < r_n);

    reg [511:0] i8_lo16_vec, i8_hi16_vec;
    always @* begin
        for (integer i = 0; i < 8; i = i + 1) begin
            i8_lo16_vec[(2*i)*32+:32]   = i8_even_buf[i*32+:32];
            i8_lo16_vec[(2*i+1)*32+:32] = of_data[i*32+:32];
            i8_hi16_vec[(2*i)*32+:32]   = i8_even_buf[(i+8)*32+:32];
            i8_hi16_vec[(2*i+1)*32+:32] = of_data[(i+8)*32+:32];
        end
    end

    wire        wr_want_i8_p2 = i8_phase2;
    wire        wr_want_i8_p1 = !i8_phase2 && r_int8 && of_valid && of_hi && cur_out_in_bounds;
    wire        wr_want_bfp   = !i8_phase2 && !r_int8 && of_valid && cur_out_in_bounds;
    wire        wr_want       = wr_want_i8_p2 || wr_want_i8_p1 || wr_want_bfp;
    wire        wr_is_bf16    = !r_int8 && r_c_bf16;
    wire [3:0]  wr_r_local    = wr_want_i8_p2 ? i8_hi16_r_local : cur_out_r_local;
    wire [15:0] wr_c_idx      = wr_want_i8_p2 ? i8_hi16_col     : cur_out_c;
    wire [511:0] wr_raw_512   = wr_want_i8_p2 ? i8_hi16_buf     : (r_int8 ? i8_lo16_vec : of_data);

    wire [ADDR_W+1:0] wr_col_words = wr_is_bf16 ? {{(ADDR_W-11){1'b0}}, wr_c_idx[15:3]}
                                                : {{(ADDR_W-12){1'b0}}, wr_c_idx[15:2]};
    wire [ADDR_W+1:0] wr_word_addr = q_row_word[0][wr_r_local] + wr_col_words;

    // A four-word INT32/FP32 write is insensitive to the tile's
    // sixteen-column step. A BF16 tile advances two banks in mode 1.
    for (genvar ri = 0; ri < 4; ri=ri+1)
        assign pub_rotate[ri] = pub_word[ri][1:0] +
                                (wr_is_bf16 ? load_col_base[4:3] : load_col_base[3:2]);
    wire [1:0] wr_rot = q_rotate[0][wr_r_local[1:0]] ^
                        {wr_is_bf16 && r_mode[0] && of_tile[0], 1'b0};

    wire [3:0]  wr_banks = wr_is_bf16
                           ? ((4'b0001 << wr_rot) | (4'b0001 << (wr_rot + 2'd1)))
                           : 4'b1111;
    // Registered output and a spare beat. Input acceptance cannot see
    // any external group_wr_ready or current request address.
    reg wr_spare_full;
    wire wr_accept = !wr_spare_full;
    wire wr_push = wr_want && wr_accept;
    wire [15:0] wr_offer = r_c_x ? {wr_banks,12'd0} : {4'd0,wr_banks,8'd0};
    wire [4*ADDR_W-1:0] wr_rows_d;
    wire [511:0] wr_data_d;

    wire [255:0] wr_bf16_256;
    for (genvar ln = 0; ln < 16; ln = ln + 1) begin : rne_bf16
        assign wr_bf16_256[16*ln+:16] = fp32_to_bf16_rne(of_data[32*ln+:32]);
    end
    // H1: OR valid FP32/BF16 output Inf/NaN anomalies across EVERY popped beat (strictly excludes INT32!)
    reg of_lane_nan_inf;
    always @* begin
        of_lane_nan_inf = 1'b0;
        if (!r_int8 && cur_out_in_bounds) begin
            for (integer ln = 0; ln < 16; ln = ln + 1) begin
                if ((cur_out_c + 16'(ln)) < r_n) begin
                    if (&of_data[32*ln + 23 +: 8]) of_lane_nan_inf = 1'b1;
                    if (wr_is_bf16 && (&wr_bf16_256[16*ln + 7 +: 8])) of_lane_nan_inf = 1'b1;
                end
            end
        end
    end
    for (genvar bk = 0; bk < 4; bk = bk + 1) begin : c_wr_rot
        wire [1:0] src_w = bk[1:0] - wr_rot;
        if (bk == 3)
            assign wr_rows_d[bk*ADDR_W+:ADDR_W] = wr_word_addr[ADDR_W+1:2];
        else
            assign wr_rows_d[bk*ADDR_W+:ADDR_W] = wr_word_addr[ADDR_W+1:2] +
                                                 {{(ADDR_W-1){1'b0}}, (bk[1:0] < wr_rot)};
        assign wr_data_d[bk*128+:128]      = wr_is_bf16 ? wr_bf16_256[128*src_w[0]+:128]
                                                            : wr_raw_512[128*src_w+:128];
    end
    reg [15:0] wr_head_valid, wr_spare_valid;
    reg [4*ADDR_W-1:0] wr_head_rows, wr_spare_rows;
    reg [511:0] wr_head_data, wr_spare_data;
    wire [15:0] wr_pending = wr_head_valid & ~group_wr_ready;
    wire wr_empty = !(|wr_head_valid) && !wr_spare_full;
    assign group_wr_valid = wr_head_valid;
    assign group_wr_row = wr_head_rows;
    assign group_wr_data = wr_head_data;
    assign group_wr_strb = 64'hffff_ffff_ffff_ffff;
    always @(posedge clk) begin
        if (!rst_n) begin
            wr_head_valid <= 0;
            wr_spare_full <= 0;
        end else if (!(|wr_pending)) begin
            wr_head_valid <= wr_spare_full ? wr_spare_valid : (wr_push ? wr_offer : 16'd0);
            wr_spare_full <= 1'b0;
            if (wr_spare_full || wr_push) begin
                wr_head_rows <= wr_spare_full ? wr_spare_rows : wr_rows_d;
                wr_head_data <= wr_spare_full ? wr_spare_data : wr_data_d;
            end
        end else begin
            // Each bank commits exactly once, even under partial grants.
            wr_head_valid <= wr_pending;
            if (wr_push) begin
                wr_spare_valid <= wr_offer;
                wr_spare_rows <= wr_rows_d;
                wr_spare_data <= wr_data_d;
                wr_spare_full <= 1'b1;
            end
        end
    end

    assign out_fifo_pop = of_valid && !i8_phase2 && (
        !cur_out_in_bounds ? 1'b1 :
        r_int8 ? (!of_hi ? 1'b1 : wr_accept) :
                 wr_accept
    );

    wire tile_retire_now = (i8_phase2 && wr_accept && i8_phase2_last) ||
                           (out_fifo_pop && of_last_beat && (!r_int8 || !cur_out_in_bounds));
    wire tile_q_push     = slot_cmd_push && load_tfirst;

    // -------------------------------------------------------------------------
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        if (wr_push) assert(wr_rot == wr_word_addr[1:0]);
        assert(out_tile_q_cnt <= 2);
        assert(!tile_q_push || (out_tile_q_cnt < 2));
        assert(!tile_retire_now || (out_tile_q_cnt != 0));
        assert(!wr_spare_full || (|wr_head_valid));
        if (done_valid || cmd_ready) assert(wr_empty && !wr_push);
    end
`endif
    // Main Sequential Control (`clk` domain)
    // -------------------------------------------------------------------------
    assign stripe_load_can_start = (cstate == C_RUN) && !all_stripes_started &&
                                   ((!a_load_busy && !b_load_busy) || stripe_load_finishing) &&
                                   (!slot_want_pub || slot_cmd_push) &&
                                   !slot_full[next_load_slot];

    wire [1:0] slot_full_clr = c_slot_done_valid ? (2'b01 << c_slot_done_id) : 2'b00;
    wire [1:0] slot_full_set = slot_cmd_push     ? (2'b01 << load_slot)      : 2'b00;

    always @(posedge clk) begin
        if (!rst_n || (cstate == C_IDLE) || stripe_load_can_start) begin
            pf_lines  <= 2'd0;
            pf_sent   <= 4'd0;
            bpf_lines <= 2'd0;
            bpf_sent  <= 4'd0;
        end else begin
            if (pf_req) begin
                if (&pf_next) begin
                    pf_lines <= pf_lines + 2'd1;
                    pf_sent  <= 4'd0;
                end else begin
                    pf_sent  <= pf_next;
                end
            end
            if (bpf_req) begin
                if (&bpf_next) begin
                    bpf_lines <= bpf_lines + 2'd1;
                    bpf_sent  <= 4'd0;
                end else begin
                    bpf_sent  <= bpf_next;
                end
            end
        end
    end

    // 0-DSP 3-cycle registered C_CHK physical SRAM capacity validator (0 input-port multiplier cone!)
    localparam [16:0] MAX_PHYS_LINES = 17'd1 << ADDR_W;
    localparam [16:0] MAX_PHYS_HALF  = 17'd1 << (ADDR_W + 1);
    localparam [16:0] MAX_PHYS_WORDS = 17'd1 << (ADDR_W + 2);

    wire        cmd_align_bad = cmd_int8 ? ((cmd_k[4:0] != 5'd0) || (cmd_n[4:0] != 5'd0))
                              : cmd_w4   ? ((cmd_k[4:0] != 5'd0) || (cmd_n[3:0] != 4'd0))
                                         : ((cmd_k[3:0] != 4'd0) || (cmd_n[3:0] != 4'd0));
    // product (max (-128)*(-128)=16384) iff K <= 16352 (16352*16384 = 267,911,168 <= 268,435,455).
    wire        cmd_i8_k_ovf  = cmd_int8 && (cmd_k > 16'd16352);

    // (chk_step 0 = B lines, 1 = A half-lines, 2 = C 16B words) using purely registered r_* fields.
    wire [12:0] chk_w4_n16_p1 = {1'b0, r_n[15:4]} + 13'd1;
    wire [11:0] chk_b_f0      = r_w4   ? chk_w4_n16_p1[12:1]
                              : r_int8 ? {1'b0, r_n[15:5]}
                                       : r_n[15:4];
    wire [11:0] chk_b_f1      = r_w4   ? {1'b0, r_k[15:5]}
                                       : r_k[15:4];
    wire        chk_b_hi_ovf  = (|chk_b_f0[11:6]) && (|chk_b_f1[11:6]);
    wire [15:0] chk_b_big     = {4'd0, (|chk_b_f1[11:6]) ? chk_b_f1      : chk_b_f0};
    wire [7:0]  chk_b_sml     = {2'd0, (|chk_b_f1[11:6]) ? chk_b_f0[5:0] : chk_b_f1[5:0]};

    wire [11:0] chk_a_sh12    = r_int8 ? {1'b0, r_k[15:5]} : r_k[15:4];
    wire        chk_a_hi_ovf  = (|r_m[15:8]) && (|chk_a_sh12[11:8]);
    wire [15:0] chk_a_big     = (|chk_a_sh12[11:8]) ? {4'd0, chk_a_sh12} : r_m;
    wire [7:0]  chk_a_sml     = (|chk_a_sh12[11:8]) ? r_m[7:0]           : chk_a_sh12[7:0];

    wire [15:0] chk_c_m1      = r_m - 16'd1;
    wire [15:0] chk_c_st16    = r_c_stride;
    wire [13:0] chk_c_row_w   = (!r_int8 && r_c_bf16) ? {1'b0, r_n[15:3]} : r_n[15:2];
    wire        chk_c_hi_ovf  = (|chk_c_m1[15:8]) && (|chk_c_st16[15:8]);
    wire [15:0] chk_c_big     = (|chk_c_st16[15:8]) ? chk_c_st16    : chk_c_m1;
    wire [7:0]  chk_c_sml     = (|chk_c_st16[15:8]) ? chk_c_m1[7:0] : chk_c_st16[7:0];

    wire [15:0] chk_mul_big   = (chk_step == 2'd0) ? chk_b_big :
                                (chk_step == 2'd1) ? chk_a_big : chk_c_big;
    wire [7:0]  chk_mul_sml   = (chk_step == 2'd0) ? chk_b_sml :
                                (chk_step == 2'd1) ? chk_a_sml : chk_c_sml;
    wire [23:0] chk_mul_p = {8'd0, chk_mul_big} * {16'd0, chk_mul_sml};

    wire [21:0] chk_b_lines   = r_w4 ? ({1'b0, chk_mul_p[17:0], 3'b000} + {4'd0, chk_mul_p[17:0]})
                                     : {1'b0, chk_mul_p[17:0], 3'b000};
    wire [21:0] chk_b_end     = {{(22-ADDR_W){1'b0}}, r_b_row} + chk_b_lines;
    wire        chk_b_oob     = chk_b_hi_ovf || (chk_b_end > {5'd0, MAX_PHYS_LINES});

    wire [24:0] chk_a_end     = {{(24-ADDR_W){1'b0}}, r_a_row, 1'b0} + {1'b0, chk_mul_p};
    wire        chk_a_oob     = chk_a_hi_ovf || (chk_a_end > {8'd0, MAX_PHYS_HALF});

    wire [24:0] chk_c_end     = {9'd0, r_c_word} + {1'b0, chk_mul_p} + {11'd0, chk_c_row_w};
    wire        chk_c_oob     = chk_c_hi_ovf || (chk_c_end > {8'd0, MAX_PHYS_WORDS});

    wire        chk_step_oob  = (chk_step == 2'd0) ? chk_b_oob :
                                (chk_step == 2'd1) ? chk_a_oob : chk_c_oob;
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && cstate == C_RUN) begin
        assert (k_rem == r_k - cur_k_base && m_rem == r_m - cur_row_base)
            else $fatal(1, "incremental cursor residue mismatch");
        assert (row_has_second == (m_rem >= 16'd2))
            else $fatal(1, "row bound predecode mismatch");
    end
`endif
    wire [16:0] next_k_sum   = {1'b0, cur_k_base}   + {10'd0, next_stripe_k};
    wire [16:0] next_col_sum = {1'b0, cur_col_base} + {1'b0, tile_n_step};
    wire [16:0] next_row_sum = {1'b0, cur_row_base} + {1'b0, tile_m_step};

    always @(posedge clk) begin
        if (!rst_n) begin
            cstate <= C_IDLE; chk_step <= 2'd0; done_status <= 2'd0; sticky_nan_inf <= 1'b0;
            r_m <= 16'd0; r_n <= 16'd0; r_k <= 16'd0;
            k_rem <= 16'd0; m_rem <= 16'd0; row_has_second <= 1'b0;
            r_a_x <= 1'b0; r_b_w <= 1'b0; r_c_x <= 1'b0; r_c_bf16 <= 1'b0; r_w4 <= 1'b0; r_int8 <= 1'b0; r_fold <= 1'b0;
            r_mode <= 2'd0; r_kg_enc <= 2'd1;
            r_a_row <= {ADDR_W{1'b0}}; r_b_row <= {ADDR_W{1'b0}};
            r_c_word <= {(ADDR_W+2){1'b0}}; r_c_stride <= {(ADDR_W+2){1'b0}};
            r_b_col_tiles <= {ADDR_W{1'b0}}; r_w4_panel_lines <= {ADDR_W{1'b0}}; r_a_row_stride_h <= 16'd0;
            cur_row_base <= 16'd0; cur_col_base <= 16'd0; cur_k_base <= 16'd0;
            cur_a_tile_h <= {(ADDR_W+1){1'b0}};
            cur_b_pair_row <= {ADDR_W{1'b0}}; cur_w4_panel_row <= {ADDR_W{1'b0}};
            cur_w4_grp_off <= {ADDR_W{1'b0}}; cur_c_row_word <= {(ADDR_W+2){1'b0}};
            all_stripes_started <= 1'b0;
            load_slot <= 1'b0; slot_full <= 2'b00; slot_pub_pending <= 1'b0;
            load_steps <= 7'd0; load_tfirst <= 1'b0; load_tlast <= 1'b0; load_col_half <= 1'b0;
            load_row_base <= 16'd0; load_col_base <= 16'd0; load_c_row_word <= {(ADDR_W+2){1'b0}};
            load_act_rows <= 5'd0; stripe_a_wr_cnt <= 7'd0; stripe_b_wr_cnt <= 8'd0;
            load_w4_sc[0] <= 512'd0; load_w4_sc[1] <= 512'd0;
            for (integer t = 0; t < 4; t = t + 1) begin
                for (integer r = 0; r < 4; r = r + 1) load_a_exp[t][r] <= 8'd0;
                for (integer c = 0; c < 16; c = c + 1) load_b_exp[t][c] <= 8'd0;
            end
            a_load_busy <= 1'b0; a_req_row <= 5'd0; a_rec_row <= 5'd0; a_req_ln <= 2'd0; a_rec_ln <= 2'd0;
            a_lines_per_row <= 2'd1; a_steps_per_ln <= 2'd1; a_pair_mode <= 1'b0; a_start_q <= 2'd0;
            a_req_row_h <= {(ADDR_W+1){1'b0}}; a_bank_sent <= 4'd0; a_inflight <= 3'd0;
            a_hold_valid <= 1'b0; a_hold_data <= 512'd0; a_hold_row <= 4'd0;
            a_hold_ln <= 2'd0; a_hold_odd <= 1'b0; a_rec_row_odd <= 1'b0;
            a_hold_sub <= 1'b0; a_hold_q0 <= 2'd0; a_load_act_rows <= 5'd0;
            a_exp_p1_v <= 1'b0; a_exp_p1_row <= 4'd0;
            a_exp_p1_t0 <= 8'd0; a_exp_p1_t1 <= 8'd0; a_exp_p1_t2 <= 8'd0; a_exp_p1_t3 <= 8'd0;
            b_load_busy <= 1'b0; b_req_cnt <= 8'd0; b_rec_cnt <= 8'd0; b_total_lines <= 8'd0;
            b_req_p <= 5'd0; b_req_tg <= 2'd0; b_req_pair_base <= {ADDR_W{1'b0}}; b_req_cb_base <= {ADDR_W{1'b0}};
            b_bank_sent <= 4'd0;
            b_meta_head <= 2'd0; b_meta_tail <= 2'd0; b_meta_cnt <= 3'd0;
            for (integer i = 0; i < 4; i = i + 1) begin
                b_meta_waddr[i] <= 9'd0; b_meta_hi[i] <= 1'b0; b_meta_is_sc[i] <= 1'b0;
                b_meta_zero[i] <= 1'b0; b_meta_tg[i] <= 2'd0; b_meta_podd[i] <= 1'b0;
                b_meta_pair[i] <= 1'b0; b_meta_w2nib[i] <= 3'd0;
            end
            out_tile_q_cnt <= 3'd0;
            i8_even_buf <= 512'd0; i8_phase2 <= 1'b0; i8_phase2_last <= 1'b0;
            i8_hi16_buf <= 512'd0; i8_hi16_r_local <= 4'd0; i8_hi16_col <= 16'd0;
        end else begin
            // Ping-pong slot credit update (free from mat_clk + reserve on publish)
            slot_full <= (slot_full & ~slot_full_clr) | slot_full_set;

            // Tfirst publication allocates a descriptor. Its last result
            // may release the descriptor on admission to the elastic writer.
            // The command retains ownership until the writer drains.
            if (tile_retire_now && out_tile_q_cnt == 2) begin
                out_tile_q_row[0] <= out_tile_q_row[1];
                out_tile_q_col[0] <= out_tile_q_col[1];
                for (integer rr=0; rr<16; rr=rr+1) q_row_word[0][rr] <= q_row_word[1][rr];
                for (integer rr=0; rr<4; rr=rr+1) q_rotate[0][rr] <= q_rotate[1][rr];
            end else if (tile_q_push && ((out_tile_q_cnt == 0) || tile_retire_now)) begin
                out_tile_q_row[0] <= load_row_base;
                out_tile_q_col[0] <= load_col_base;
                for (integer rr=0; rr<16; rr=rr+1) q_row_word[0][rr] <= pub_word[rr];
                for (integer rr=0; rr<4; rr=rr+1) q_rotate[0][rr] <= pub_rotate[rr];
            end else if (tile_q_push) begin
                out_tile_q_row[1] <= load_row_base;
                out_tile_q_col[1] <= load_col_base;
                for (integer rr=0; rr<16; rr=rr+1) q_row_word[1][rr] <= pub_word[rr];
                for (integer rr=0; rr<4; rr=rr+1) q_rotate[1][rr] <= pub_rotate[rr];
            end
            case ({tile_q_push, tile_retire_now})
                2'b10: out_tile_q_cnt <= out_tile_q_cnt + 3'd1;
                2'b01: out_tile_q_cnt <= out_tile_q_cnt - 3'd1;
                default: ;
            endcase

            if (out_fifo_pop && !r_int8 && (of_nan_inf || of_lane_nan_inf))
                sticky_nan_inf <= 1'b1;

            if (i8_phase2) begin
                if (wr_accept) begin
                    i8_phase2      <= 1'b0;
                    i8_phase2_last <= 1'b0;
                end
            end else if (r_int8 && of_valid && cur_out_in_bounds) begin
                if (!of_hi) begin
                    i8_even_buf <= of_data;
                end else if (wr_accept) begin
                    i8_phase2       <= 1'b1;
                    i8_phase2_last  <= of_last_beat;
                    i8_hi16_buf     <= i8_hi16_vec;
                    i8_hi16_r_local <= cur_out_r_local;
                    i8_hi16_col     <= cur_out_c + 16'd16;
                end
            end

            // Command FSM
            case (cstate)
                C_IDLE: if (cmd_valid) begin
                    done_status    <= 2'd0;
                    sticky_nan_inf <= 1'b0;
                    if (cmd_m == 16'd0 || cmd_n == 16'd0 || cmd_k == 16'd0 ||
                        cmd_morph_mode == 2'd3 || cmd_k_group_enc == 2'd3 ||
                        (cmd_int8 && cmd_w4) || cmd_align_bad || cmd_i8_k_ovf ||
                        (cmd_fold && ((ENABLE_M1_FOLD == 0) || !cmd_w4 || cmd_int8 ||
                                      (cmd_morph_mode != 2'd1) || (cmd_k_group_enc != 2'd1)))) begin
                        done_status <= 2'd1;
                        cstate      <= C_DONE;
                    end else begin
                        r_m <= cmd_m; r_n <= cmd_n; r_k <= cmd_k;
                        k_rem <= cmd_k; m_rem <= cmd_m;
                        row_has_second <= (cmd_m >= 16'd2);
                        r_a_x <= cmd_a_x; r_b_w <= cmd_b_w; r_c_x <= cmd_c_x;
                        r_c_bf16 <= cmd_c_bf16; r_w4 <= cmd_w4; r_int8 <= cmd_int8;
                        r_fold <= (ENABLE_M1_FOLD != 0) && cmd_fold && (cmd_m == 16'd1) &&
                                  cmd_w4 && !cmd_int8 && (cmd_morph_mode == 2'd1);
                        r_mode <= ((ENABLE_M1_FOLD != 0) && cmd_fold && (cmd_m == 16'd1) &&
                                   cmd_w4 && !cmd_int8 && (cmd_morph_mode == 2'd1))
                                  ? 2'd3 : cmd_morph_mode;
                        r_kg_enc <= cmd_k_group_enc;
                        r_a_row <= cmd_a_row; r_b_row <= cmd_b_row;
                        r_c_word <= cmd_c_word; r_c_stride <= cmd_c_stride_words;
                        r_b_col_tiles    <= cmd_int8 ? {{(ADDR_W-11){1'b0}}, cmd_n[15:5]}
                                                     : {{(ADDR_W-12){1'b0}}, cmd_n[15:4]};
                        r_w4_panel_lines <= {cmd_k[ADDR_W+1:5], 3'b000} + {{3{1'b0}}, cmd_k[ADDR_W+1:5]};
                        r_a_row_stride_h <= cmd_int8 ? {5'd0, cmd_k[15:5]} : {4'd0, cmd_k[15:4]};
                        cur_row_base <= 16'd0; cur_col_base <= 16'd0; cur_k_base <= 16'd0;
                        cur_a_tile_h     <= {cmd_a_row, 1'b0};
                        cur_b_pair_row   <= cmd_b_row;
                        cur_w4_panel_row <= cmd_b_row;
                        cur_w4_grp_off   <= {ADDR_W{1'b0}};
                        cur_c_row_word   <= cmd_c_word;
                        all_stripes_started <= 1'b0;
                        load_slot <= 1'b0; slot_full <= 2'b00; slot_pub_pending <= 1'b0;
                        out_tile_q_cnt <= 3'd0;
                        chk_step <= 2'd0;
                        cstate   <= C_CHK;
                    end
                end
                C_CHK: begin
                    if (chk_step_oob) begin
                        done_status <= 2'd1;
                        cstate      <= C_DONE;
                    end else if (chk_step == 2'd2) begin
                        cstate      <= C_RUN;
                    end else begin
                        chk_step    <= chk_step + 2'd1;
                    end
                end
                C_RUN: begin
                    if (all_stripes_started && !a_load_busy && !b_load_busy &&
                        !slot_pub_pending && (slot_full == 2'b00))
                        cstate <= C_DRAIN;
                end
                C_DRAIN: begin
                    if ((out_tile_q_cnt == 3'd0) && !of_valid && !i8_phase2 && wr_empty) begin
                        if (sticky_nan_inf) done_status[1] <= 1'b1;
                        cstate <= C_DONE;
                    end
                end
                C_DONE: if (done_ready) cstate <= C_IDLE;
                default: cstate <= C_IDLE;
            endcase

            // Launch next stripe into load_slot (A + B concurrently!)
            if (stripe_load_can_start) begin
                load_steps      <= next_steps;
                load_tfirst     <= (cur_k_base == 16'd0);
                load_tlast      <= (next_k_sum >= {1'b0, r_k});
                load_col_half   <= cur_col_base[4];
                load_row_base   <= cur_row_base;
                load_col_base   <= cur_col_base;
                load_c_row_word <= cur_c_row_word;
                load_act_rows   <= next_act_m;
                stripe_a_wr_cnt <= 7'd0;
                stripe_b_wr_cnt <= 8'd0;
                for (integer t = 0; t < 4; t = t + 1) begin
                    for (integer r = 0; r < 4; r = r + 1) load_a_exp[t][r] <= 8'd0;
                    for (integer c = 0; c < 16; c = c + 1) load_b_exp[t][c] <= 8'd0;
                end

                // Start A-loader (consume prefetched line 0 on stripe_load_can_start when ready!)
                a_load_busy     <= 1'b1;
                a_load_act_rows <= next_act_m;
                a_exp_p1_v      <= 1'b0;
                if (a_start_req) begin
                    a_req_row   <= 5'd1;
                    a_req_ln    <= a_start_req_fire ? 2'd1 : 2'd0;
                    a_req_row_h <= pf_row1_h;
                    a_bank_sent <= a_start_req_fire ? 4'd0 : a_rd_ready_g;
                end else if (next_a_2ln) begin
                    a_req_row   <= {4'd0, pf_lines[1]};
                    a_req_ln    <= {1'b0, pf_lines[0]};
                    a_req_row_h <= pf_lines[1] ? pf_row1_h : next_a_row0_h;
                    a_bank_sent <= pf_sent;
                end else begin
                    a_req_row   <= {3'd0, pf_lines};
                    a_req_ln    <= 2'd0;
                    a_req_row_h <= (pf_lines == 2'd2) ? (pf_row1_h + r_a_row_stride_h[ADDR_W:0]) :
                                   (pf_lines == 2'd1) ? pf_row1_h : next_a_row0_h;
                    a_bank_sent <= pf_sent;
                end
                a_lines_per_row <= (!r_int8 && next_stripe_k == 7'd64) ? 2'd2 : 2'd1;
                a_steps_per_ln  <= (r_int8 && next_stripe_k == 7'd64) ? 2'd2 : 2'd1;
                a_pair_mode     <= (next_stripe_k >= 7'd32);
                a_start_q       <= r_int8 ? {cur_k_base[5], cur_k_base[4]} : {1'b0, cur_k_base[4]};
                if (a_start_take) begin
                    a_hold_valid  <= 1'b1;
                    a_hold_data   <= a_rsp_data_g;
                    a_hold_row    <= 4'd0;
                    a_hold_ln     <= 2'd0;
                    a_hold_odd    <= 1'b0;
                    a_hold_sub    <= 1'b0;
                    a_hold_q0     <= r_int8 ? {cur_k_base[5], cur_k_base[4]} : {1'b0, cur_k_base[4]};
                    a_rec_row     <= next_a_2ln ? 5'd0 : 5'd1;
                    a_rec_ln      <= next_a_2ln ? 2'd1 : 2'd0;
                    a_rec_row_odd <= (!r_int8 && !next_a_2ln) ? r_a_row_stride_h[0] : 1'b0;
                    a_inflight    <= {1'b0, pf_lines} + (a_start_req_fire ? 3'd0 : 3'd7); // +fire - 1
                end else begin
                    a_hold_valid  <= 1'b0;
                    a_rec_row     <= 5'd0;
                    a_rec_ln      <= 2'd0;
                    a_rec_row_odd <= !r_int8 && (cur_a_tile_h[0] ^ cur_k_base[4]);
                    a_inflight    <= {1'b0, pf_lines} + (a_start_req_fire ? 3'd1 : 3'd0);
                end

                // Start B-loader (inherit up to 2 prefetched lines for M0 non-W4!)
                b_load_busy     <= 1'b1;
                b_req_cnt       <= {6'd0, bpf_lines};
                b_rec_cnt       <= 8'd0;
                b_req_p         <= {3'd0, bpf_lines};
                b_req_tg        <= 2'd0;
                b_bank_sent     <= bpf_sent;
                b_meta_head     <= 2'd0;
                b_meta_tail     <= bpf_lines;
                b_meta_cnt      <= {1'b0, bpf_lines};
                b_meta_waddr[0] <= {next_load_slot, 3'd0, 5'd0};
                b_meta_hi[0]    <= 1'b0; b_meta_is_sc[0] <= 1'b0; b_meta_zero[0] <= 1'b0;
                b_meta_tg[0]    <= 2'd0; b_meta_podd[0]  <= 1'b0; b_meta_pair[0] <= 1'b0; b_meta_w2nib[0] <= 3'd0;
                b_meta_waddr[1] <= {next_load_slot, 3'd0, 5'd1};
                b_meta_hi[1]    <= 1'b0; b_meta_is_sc[1] <= 1'b0; b_meta_zero[1] <= 1'b0;
                b_meta_tg[1]    <= 2'd0; b_meta_podd[1]  <= 1'b1; b_meta_pair[1] <= 1'b0; b_meta_w2nib[1] <= 3'd0;
                b_req_cb_base   <= next_b_cb_base;
                if (r_w4) begin
                    b_total_lines   <= ((ENABLE_M1_FOLD != 0) && r_fold) ? 8'd10 :
                                       (r_mode == 2'd1)                  ? 8'd18 : 8'd9;
                    b_req_pair_base <= cur_w4_panel_row + cur_w4_grp_off;
                end else begin
                    b_total_lines   <= (r_mode == 2'd1) ? {next_stripe_k[6:1], 2'b00}
                                                        : {2'd0, next_stripe_k[6:1]};
                    b_req_pair_base <= cur_b_pair_row +
                        ((bpf_lines == 2'd2) ? {r_b_col_tiles[ADDR_W-2:0], 1'b0} :
                         (bpf_lines == 2'd1) ? r_b_col_tiles : {ADDR_W{1'b0}});
                end

                // Advance (k_base, col_base, row_base) cursor & incremental row pointers (0 DSP, 17-bit wrap-safe!)
                if (next_k_sum < {1'b0, r_k}) begin
                    cur_k_base     <= next_k_sum[15:0];
                    k_rem          <= k_rem - {9'd0,next_stripe_k};
                    cur_w4_grp_off <= cur_w4_grp_off + ADDR_W'(9);
                    cur_b_pair_row <= cur_b_pair_row +
                        ((next_stripe_k == 7'd64) ? {r_b_col_tiles[ADDR_W-6:0], 5'b00000} :
                         (next_stripe_k == 7'd32) ? {r_b_col_tiles[ADDR_W-5:0], 4'b0000}  :
                                                    {r_b_col_tiles[ADDR_W-4:0], 3'b000});
                end else begin
                    cur_k_base     <= 16'd0;
                    k_rem          <= r_k;
                    cur_w4_grp_off <= {ADDR_W{1'b0}};
                    cur_b_pair_row <= r_b_row;
                    if (next_col_sum < {1'b0, r_n}) begin
                        cur_col_base <= next_col_sum[15:0];
                        if (r_w4) begin
                            if (r_mode[0])
                                cur_w4_panel_row <= cur_w4_panel_row + {r_w4_panel_lines[ADDR_W-2:0], 1'b0};
                            else if (cur_col_base[4])
                                cur_w4_panel_row <= cur_w4_panel_row + r_w4_panel_lines;
                        end
                    end else begin
                        cur_col_base     <= 16'd0;
                        cur_w4_panel_row <= r_b_row;
                        if (next_row_sum < {1'b0, r_m}) begin
                            cur_row_base   <= next_row_sum[15:0];
                            m_rem          <= m_rem - tile_m_step;
                            row_has_second <= (r_mode == 2'd0) ? (m_rem >= 16'd18) : (m_rem >= 16'd6);
                            cur_a_tile_h   <= cur_a_tile_h + (r_mode == 2'd0 ? {r_a_row_stride_h[ADDR_W-4:0], 4'b0000}
                                                                             : {r_a_row_stride_h[ADDR_W-2:0], 2'b00});
                            cur_c_row_word <= cur_c_row_word + (r_mode == 2'd0 ? {r_c_stride[ADDR_W-3:0], 4'b0000}
                                                                               : {r_c_stride[ADDR_W-1:0], 2'b00});
                        end else begin
                            all_stripes_started <= 1'b1;
                        end
                    end
                end
            end

            // A-Loader progress (mutually exclusive with stripe_load_can_start reset!)
            if (a_load_busy && !stripe_load_can_start) begin
                if (a_req_fire) begin
                    a_bank_sent <= 4'd0;
                    if ((a_req_ln + 2'd1) == a_req_lines_cur) begin
                        a_req_ln    <= 2'd0;
                        a_req_row   <= a_req_row + 5'd1;
                        a_req_row_h <= a_req_row_h + r_a_row_stride_h[ADDR_W:0];
                    end else begin
                        a_req_ln <= a_req_ln + 2'd1;
                    end
                end else if (a_more_req) begin
                    a_bank_sent <= a_bank_done_next;
                end

                case ({a_req_fire, a_can_take})
                    2'b10: a_inflight <= a_inflight + 3'd1;
                    2'b01: a_inflight <= a_inflight - 3'd1;
                    default: ;
                endcase

                if (a_wr_fifo_push) stripe_a_wr_cnt <= stripe_a_wr_cnt + 7'd1;

                // Pipelined Stage-1 -> Stage-2 BFP A-exponent update (advances ONLY on real A pushes, never B2!)
                a_exp_p1_v <= a_real_fifo_push && !r_int8;
                if (a_real_fifo_push && !r_int8) begin
                    a_exp_p1_row <= a_hold_row;
                    a_exp_p1_t0  <= a_m_t0;
                    a_exp_p1_t1  <= a_m_t1;
                    a_exp_p1_t2  <= a_m_t2;
                    a_exp_p1_t3  <= a_m_t3;
                end
                if (a_exp_p1_v) begin
                    for (integer t = 0; t < 4; t = t + 1)
                        for (integer r = 0; r < 4; r = r + 1)
                            load_a_exp[t][r] <= load_a_exp_next[t][r];
                end
                if (a_real_fifo_push) begin
                    if (!a_last_sub) a_hold_sub <= 1'b1;
                    else if (!a_can_take) a_hold_valid <= 1'b0;
                end

                if (a_can_take) begin
                    a_hold_valid    <= 1'b1;
                    a_hold_data     <= a_rsp_data_g;
                    a_hold_row      <= a_rec_row[3:0];
                    a_hold_ln       <= a_rec_ln;
                    a_hold_odd      <= !r_int8 && a_rec_row_odd;
                    a_hold_sub      <= 1'b0;
                    a_hold_q0       <= r_int8 ? ((r_a_row_stride_h[0] && a_rec_row[0]) ? (a_start_q ^ 2'b10) : a_start_q)
                                              : a_start_q;
                    if ((a_rec_ln + 2'd1) == a_rec_lines_cur) begin
                        a_rec_ln      <= 2'd0;
                        a_rec_row     <= a_rec_row + 5'd1;
                        a_rec_row_odd <= a_rec_row_odd ^ r_a_row_stride_h[0];
                    end else begin
                        a_rec_ln <= a_rec_ln + 2'd1;
                    end
                end
            end

            // B-Loader progress (mutually exclusive with stripe_load_can_start reset!)
            if (b_load_busy && !stripe_load_can_start) begin
                if (b_req_fire) begin
                    b_bank_sent <= 4'd0;
                    b_req_cnt   <= b_req_cnt + 8'd1;
                    b_meta_waddr[b_meta_tail] <= b_req_waddr_c;
                    b_meta_hi[b_meta_tail]    <= b_req_hi_c;
                    b_meta_is_sc[b_meta_tail] <= b_req_is_sc_c;
                    b_meta_zero[b_meta_tail]  <= b_cur_oob;
                    b_meta_tg[b_meta_tail]    <= b_req_tg;
                    b_meta_podd[b_meta_tail]  <= b_req_p[0];
                    b_meta_pair[b_meta_tail]  <= b_req_pair_step;
                    b_meta_w2nib[b_meta_tail] <= b_req_p[2:0];
                    b_meta_tail               <= b_meta_tail + 2'd1;
                    if (r_w4) begin
                        if ((b_req_p == 5'd8) || (b_req_pair_step && (b_req_p == 5'd7))) begin
                            b_req_p  <= 5'd0;
                            b_req_tg <= b_req_tg + 2'd1;
                        end else if (b_req_pair_step) begin
                            b_req_p <= b_req_p + 5'd2;
                        end else begin
                            b_req_p <= b_req_p + 5'd1;
                        end
                    end else if (r_mode == 2'd1) begin
                        if (b_req_tg == 2'd3) begin
                            b_req_tg        <= 2'd0;
                            b_req_p         <= b_req_p + 5'd1;
                            b_req_pair_base <= b_req_pair_base + r_b_col_tiles;
                        end else begin
                            b_req_tg <= b_req_tg + 2'd1;
                        end
                    end else begin
                        b_req_p         <= b_req_p + 5'd1;
                        b_req_pair_base <= b_req_pair_base + r_b_col_tiles;
                    end
                end else if (b_more_req && !b_cur_oob) begin
                    b_bank_sent <= b_bank_done_next;
                end

                if (b_wr_fifo_push) stripe_b_wr_cnt <= stripe_b_wr_cnt + 8'd1;

                if (b_can_take) begin
                    b_rec_cnt   <= b_rec_cnt + 8'd1;
                    b_meta_head <= b_meta_head + 2'd1;
                    if (b_meta_is_sc[b_meta_head]) begin
                        load_w4_sc[b_meta_hi[b_meta_head]] <= b_take_data;
                    end else if (!r_w4 && !r_int8) begin
                        if (r_mode == 2'd2) begin
                            for (integer c = 0; c < 16; c = c + 1) begin
                                if (!b_meta_podd[b_meta_head]) begin
                                    load_b_exp[0][c] <= max2_u8(load_b_exp[0][c], b_take_data[16*c+7+:8]);
                                    load_b_exp[1][c] <= max2_u8(load_b_exp[1][c], b_take_data[256+16*c+7+:8]);
                                end else begin
                                    load_b_exp[2][c] <= max2_u8(load_b_exp[2][c], b_take_data[16*c+7+:8]);
                                    load_b_exp[3][c] <= max2_u8(load_b_exp[3][c], b_take_data[256+16*c+7+:8]);
                                end
                            end
                        end else begin
                            for (integer c = 0; c < 16; c = c + 1) begin
                                load_b_exp[b_meta_tg[b_meta_head]][c] <=
                                    max2_u8(load_b_exp[b_meta_tg[b_meta_head]][c],
                                            max2_u8(b_take_data[16*c+7+:8], b_take_data[256+16*c+7+:8]));
                            end
                        end
                    end
                end

                case ({b_req_fire, b_can_take})
                    2'b10: b_meta_cnt <= b_meta_cnt + 3'd1;
                    2'b01: b_meta_cnt <= b_meta_cnt - 3'd1;
                    default: ;
                endcase
            end

            // Complete stripe load -> direct publish (or latch slot_pub_pending if backpressured!)
            if (stripe_load_finishing && !stripe_load_can_start) begin
                a_load_busy <= 1'b0;
                b_load_busy <= 1'b0;
                if (!slot_cmd_push) slot_pub_pending <= 1'b1;
            end

            // Publish stripe descriptor to mat_clk and toggle load_slot
            if (slot_cmd_push) begin
                slot_pub_pending <= 1'b0;
                load_slot        <= ~load_slot;
            end
`ifndef SYNTHESIS
            if (a_can_take)
                assert (a_inflight != 3'd0) else $fatal(1, "r6c P0-01 bug: a_can_take with a_inflight==0!");
            if (a_real_fifo_push)
                assert (a_we_even || a_we_odd) else $fatal(1, "Fold assertion: real A push emitted 2'b00 escape tag!");
            if (slot_cmd_push)
                assert (a_load_done && b_load_done) else $fatal(1, "r6c bug: slot_cmd_push before loaders done!");
`endif
        end
    end
endmodule
