`timescale 1ns/1ps
module opennpu_core #(
    parameter integer MAX_BURST_BEATS    = 128,
    parameter integer STRIP_LEGACY       = 1,
    parameter integer IMEM_DEPTH         = 256,
    parameter integer N_AXI_RD_PORTS     = 6,
    parameter integer ENABLE_M1_FOLD     = 1,
    parameter bit     UNIFIED_SINGLE_CLK = 1'b1,
    parameter integer ENABLE_ASIC_EXT    = 0
) (
    input wire clk, mat_clk, rst_n,
    input wire [11:0] s_axi_awaddr, s_axi_araddr,
    input wire [2:0] s_axi_awprot, s_axi_arprot,
    input wire s_axi_awvalid, s_axi_wvalid, s_axi_bready, s_axi_arvalid, s_axi_rready,
    input wire [31:0] s_axi_wdata,
    input wire [3:0] s_axi_wstrb,
    output wire s_axi_awready, s_axi_wready, s_axi_arready, s_axi_bvalid, s_axi_rvalid,
    output wire [1:0] s_axi_bresp, s_axi_rresp,
    output wire [31:0] s_axi_rdata,
    output wire irq,
    // B3 6-port (HP0..3 + HPC0..1) 128-bit AXI4 Read Master (96 B/core-cyc!)
    output wire [N_AXI_RD_PORTS*32-1:0]  araddr,
    output wire [N_AXI_RD_PORTS*8-1:0]   arlen,
    output wire [N_AXI_RD_PORTS-1:0]     arvalid, rready,
    input  wire [N_AXI_RD_PORTS-1:0]     arready, rvalid, rlast,
    input  wire [N_AXI_RD_PORTS*128-1:0] hp_data,
    input  wire [N_AXI_RD_PORTS*2-1:0]   rresp,
    input  wire [N_AXI_RD_PORTS*4-1:0]   rid,
    // 4-port (HP0..3) 128-bit AXI4 Write Master (64 B/core-cyc)
    output wire [127:0] awaddr,
    output wire [31:0] awlen,
    output wire [3:0] awvalid, wvalid, wlast, bready,
    output wire [511:0] wdata_axi,
    output wire [63:0] wstrb_axi,
    input wire [3:0] awready, wready, bvalid,
    input wire [7:0] bresp,
    input wire [15:0] bid,
    // Optional ASIC Panoramic Projection (`OP22`) Wire-ABI Forwarding & Scratchpad Write Port
    output wire         ext_pano_cmd_valid,
    input  wire         ext_pano_cmd_ready  = 1'b0,
    output wire [447:0] ext_pano_cmd_payload,
    input  wire         ext_pano_done_valid = 1'b0,
    input  wire         ext_pano_done_error = 1'b0,
    output wire         ext_pano_done_ready,
    input  wire         ext_pano_wr_valid   = 1'b0,
    output wire         ext_pano_wr_ready,
    input  wire [23:0]  ext_pano_wr_addr    = 24'd0,
    input  wire [255:0] ext_pano_wr_data    = 256'd0
);
    wire task_valid, task_ready, busy, done_valid, done_ready, fatal;
    wire [31:0] task_table_address, task_page_count, pages_completed, page_index, program_writes;
    wire [15:0] task_tag, done_tag, done_status;
    wire [63:0] task_cycles, fetch_bytes;
    wire fetch_owner;
    wire [2:0] launch_valid, launch_ready, complete_valid, complete_ready;
    wire [2:0] complete_error, engine_fatal;
    wire [11:0] launch_read_groups, launch_write_groups;
    wire [1343:0] launch_payload;
    wire [4:0] launch_softmax_check;
    wire [10:0] launch_comp_op;
    wire [7:0] launch_dma_flags;
    wire [2:0] diag_bad_wait;
    wire task_start = task_valid && task_ready;
    reg  [31:0] first_err_diag;

    opennpu_axil_control #(.MAX_BURST_BEATS(MAX_BURST_BEATS), .TABLE_VERSION(2), .SRAM_BYTES(2359296)) registers (
        .clk, .rst_n, .s_axi_awaddr, .s_axi_araddr, .s_axi_awprot, .s_axi_arprot,
        .s_axi_awvalid, .s_axi_wvalid, .s_axi_bready, .s_axi_arvalid, .s_axi_rready,
        .s_axi_wdata, .s_axi_wstrb, .s_axi_awready, .s_axi_wready, .s_axi_arready,
        .s_axi_bvalid, .s_axi_rvalid, .s_axi_bresp, .s_axi_rresp, .s_axi_rdata,
        .task_valid, .task_ready, .task_table_address, .task_page_count, .task_tag,
        .busy, .done_valid, .fatal, .done_ready, .done_tag, .done_status,
        .pages_completed, .page_index, .program_writes, .task_cycles, .fetch_bytes,
        .first_err_diag(first_err_diag), .irq);

    wire [31:0] pe_arg[0:7], comp_arg[0:13], dma_arg[0:13];
    for (genvar word=0; word<14; word++) begin : payload_word
        if (word<8) assign pe_arg[word] = launch_payload[32*word+:32];
        assign comp_arg[word] = launch_payload[448+32*word+:32];
        assign dma_arg[word]  = launch_payload[896+32*word+:32];
    end

    wire [7:0] read_owner, write_owner, reader, writer, normal_reader;
    wire [3:0] normal_read_lease, read_lease_ready, read_lease;
    wire [1:0] pf_reserve_x, pf_lease_request;
    wire pf_head_valid, pf_admit, pf_invalidate;
    wire [447:0] pf_head_payload;
    wire [15:0] pf_head_seq, pf_launch_seq, pf_epoch;
    wire [1:0] pf_read_ready = read_lease_ready[3:2] & ~normal_read_lease[3:2];
    wire [1:0] pf_owner_pe = {read_owner[7:6] == 2'd0, read_owner[5:4] == 2'd0};
    for (genvar mux_group=0; mux_group<4; mux_group++) begin : prefetch_read_lease
        wire prefetch = (STRIP_LEGACY == 0) && (mux_group >= 2) ? pf_lease_request[mux_group % 2] : 1'b0;
        assign read_lease[mux_group] = normal_read_lease[mux_group] || prefetch;
        assign reader[2*mux_group+:2] =
            prefetch && !normal_read_lease[mux_group] ? 2'd0 : normal_reader[2*mux_group+:2];
    end

    wire [3:0] scheduled_write_lease, write_lease, write_lease_ready;
    wire [15:0] rv, rr, rd_port, rd_port_np, sv, sr;
    wire [31:0] wv, wr, wr_port;
    wire [223:0] rrow;
    wire [32*13-1:0] wsrow;
    wire [2047:0] rdata;
    wire [32*128-1:0] wdata;
    wire [32*16-1:0] strb;
    wire [7:0]   w_rd_pair;
    wire [511:0] w_rsp_pair_data;
    opennpu_scratchpad #(.ENABLE_M1_FOLD(ENABLE_M1_FOLD), .CHECKED_PORTS(1)) scratchpad(
        .clk, .rst_n, .rd_valid(rv), .rd_ready(rr), .rd_port_ready(rd_port),
        .rd_port_ready_np(rd_port_np), .rd_row(rrow),
        .rsp_valid(sv), .rsp_ready(sr), .rsp_data(rdata), .wr_valid(wv),
        .wr_ready(wr), .wr_port_ready(wr_port), .wr_srow(wsrow), .wr_data(wdata), .wr_strb(strb),
        .w_rd_pair(w_rd_pair), .w_rsp_pair_data(w_rsp_pair_data));

    // =========================================================================
    // ENGINE 0: PE (Morph-PE 256-DSP Array + Frontend; Legacy PE stripped when STRIP_LEGACY=1)
    // =========================================================================
    wire [15:0] pe_rv, pe_rr, pe_sv, pe_sr, pe_wv, pe_wr;
    wire [223:0] pe_rrw;
    wire [2047:0] pe_sd;
    wire [55:0] pe_wrow;
    wire [511:0] pe_wdata;
    wire [63:0] pe_wstrb;
    wire [15:0] leg_pe_rv, leg_pe_sr, leg_pe_wv, morph_pe_rv, morph_pe_sr, morph_pe_wv;
    wire [7:0]  morph_pe_w_rd_pair;
    wire [7:0]  pe_w_rd_pair = use_morph_pe ? morph_pe_w_rd_pair : 8'd0;
    wire [223:0] leg_pe_rrw, morph_pe_rrw;
    wire [55:0] leg_pe_wrow, morph_pe_wrow;
    wire [511:0] leg_pe_wdata, morph_pe_wdata;
    wire [63:0] leg_pe_wstrb, morph_pe_wstrb;
    wire pe_ready, leg_pe_done, morph_pe_ready, morph_pe_done, morph_pe_fire, legacy_pe_fire;
    wire [1:0] pe_status, morph_pe_status;
    wire use_morph_pe = (STRIP_LEGACY != 0) ? 1'b1 : (pe_arg[1][13:8] != 6'd0);

    assign pe_rv    = use_morph_pe ? morph_pe_rv    : leg_pe_rv;
    assign pe_rrw   = use_morph_pe ? morph_pe_rrw   : leg_pe_rrw;
    assign pe_sr    = use_morph_pe ? morph_pe_sr    : leg_pe_sr;
    assign pe_wv    = use_morph_pe ? morph_pe_wv    : leg_pe_wv;
    assign pe_wrow  = use_morph_pe ? morph_pe_wrow  : leg_pe_wrow;
    assign pe_wdata = use_morph_pe ? morph_pe_wdata : leg_pe_wdata;
    assign pe_wstrb = use_morph_pe ? morph_pe_wstrb : leg_pe_wstrb;
    assign launch_ready[0]   = use_morph_pe ? morph_pe_ready     : pe_ready;
    assign complete_valid[0] = use_morph_pe ? morph_pe_done      : leg_pe_done;
    assign complete_error[0] = use_morph_pe ? (|morph_pe_status) : (|pe_status);
    assign engine_fatal[1:0] = 2'd0;

    generate
        if (STRIP_LEGACY == 0) begin : gen_legacy_pe
`ifndef SYNTHESIS
            initial $fatal(1, "OpenNPU requires STRIP_LEGACY=1");
`endif
        end else begin : gen_stripped_pe
            assign legacy_pe_fire   = 1'b0;
            assign pf_reserve_x     = 2'd0;
            assign pf_lease_request = 2'd0;
            assign leg_pe_rv        = 16'd0;
            assign leg_pe_rrw       = 224'd0;
            assign leg_pe_sr        = 16'd0;
            assign leg_pe_wv        = 16'd0;
            assign leg_pe_wrow      = 56'd0;
            assign leg_pe_wdata     = 512'd0;
            assign leg_pe_wstrb     = 64'd0;
            assign pe_ready         = 1'b0;
            assign leg_pe_done      = 1'b0;
            assign pe_status        = 2'd0;
        end
    endgenerate

    wire [1:0]    mpe_mode, mpe_res_tile, mpe_res_row;
    wire          mpe_is_int8, mpe_is_w4, mpe_k_valid, mpe_sfirst, mpe_slast, mpe_tfirst, mpe_tlast;
    wire          mpe_res_valid, mpe_res_hi, mpe_nan_inf, mpe_mat_rst_n;
    wire [255:0]  mpe_a_data;
    wire [127:0]  mpe_a_exp;
    wire [1023:0] mpe_b_data, mpe_b_w4_scale;
    wire [511:0]  mpe_b_exp, mpe_res_data;
    wire eff_mat_clk = UNIFIED_SINGLE_CLK ? clk : mat_clk;
    opennpu_pe_frontend #(.ADDR_W(14), .ENABLE_M1_FOLD(ENABLE_M1_FOLD)) morph_fe (
        .clk, .mat_clk(eff_mat_clk), .rst_n,
        .cmd_valid(launch_valid[0] && use_morph_pe), .cmd_ready(morph_pe_ready),
        .cmd_m(pe_arg[2][15:0]), .cmd_n(pe_arg[2][31:16]), .cmd_k(pe_arg[3][15:0]),
        .cmd_a_x(pe_arg[1][0]), .cmd_b_w(pe_arg[1][1]), .cmd_c_x(pe_arg[1][2]),
        .cmd_c_bf16(pe_arg[1][3]), .cmd_w4(pe_arg[1][11]),
        .cmd_fold(pe_arg[1][7]),
        .cmd_morph_mode(pe_arg[1][9:8]), .cmd_int8(pe_arg[1][10]), .cmd_k_group_enc(pe_arg[1][13:12]),
        .cmd_a_row(pe_arg[4][19:6]), .cmd_b_row(pe_arg[5][19:6]),
        .cmd_c_word(pe_arg[6][19:4]), .cmd_c_stride_words(pe_arg[7][19:4]),
        .done_valid(morph_pe_done), .done_ready(complete_ready[0] && use_morph_pe),
        .done_status(morph_pe_status), .morph_pe_fire, .pe_mat_rst_n(mpe_mat_rst_n),
        .group_rd_valid(morph_pe_rv), .group_rd_ready(use_morph_pe ? pe_rr : 16'd0), .group_rd_row(morph_pe_rrw),
        .group_w_rd_pair(morph_pe_w_rd_pair), .group_w_rsp_pair_data(w_rsp_pair_data),
        .group_rsp_valid(use_morph_pe ? pe_sv : 16'd0), .group_rsp_ready(morph_pe_sr), .group_rsp_data(pe_sd),
        .group_wr_valid(morph_pe_wv), .group_wr_ready(use_morph_pe ? pe_wr : 16'd0),
        .group_wr_row(morph_pe_wrow), .group_wr_data(morph_pe_wdata), .group_wr_strb(morph_pe_wstrb),
        .pe_mode(mpe_mode), .pe_is_int8(mpe_is_int8), .pe_is_w4(mpe_is_w4),
        .pe_k_valid(mpe_k_valid), .pe_stripe_first(mpe_sfirst), .pe_stripe_last(mpe_slast),
        .pe_tile_first_stripe(mpe_tfirst), .pe_tile_last_stripe(mpe_tlast),
        .pe_a_data(mpe_a_data), .pe_a_exp(mpe_a_exp),
        .pe_b_data(mpe_b_data), .pe_b_exp(mpe_b_exp), .pe_b_w4_scale(mpe_b_w4_scale),
        .pe_result_valid(mpe_res_valid), .pe_result_tile(mpe_res_tile),
        .pe_result_row(mpe_res_row), .pe_result_hi_half(mpe_res_hi), .pe_result_row_data(mpe_res_data),
        .pe_nan_inf_flag(mpe_nan_inf)
    );
    // Replicated local mat_clk reset fanout root for 59k-FF morph_array (prevents opt_design BUFG insertion on mat_rst_pipe[1])
    (* max_fanout = 128 *) reg mpe_mat_rst_q;
    always @(posedge eff_mat_clk) begin
        mpe_mat_rst_q <= mpe_mat_rst_n;
    end
    opennpu_pe_array #(.ENABLE_M1_FOLD(ENABLE_M1_FOLD)) morph_array (
        .clk(eff_mat_clk), .rst_n(mpe_mat_rst_q),
        .mode(mpe_mode), .is_int8(mpe_is_int8), .is_w4(mpe_is_w4),
        .k_valid(mpe_k_valid), .stripe_first(mpe_sfirst), .stripe_last(mpe_slast),
        .tile_first_stripe(mpe_tfirst), .tile_last_stripe(mpe_tlast),
        .a_data(mpe_a_data), .a_exp(mpe_a_exp),
        .b_data(mpe_b_data), .b_exp(mpe_b_exp), .b_w4_scale(mpe_b_w4_scale),
        .result_valid(mpe_res_valid), .result_tile(mpe_res_tile),
        .result_row(mpe_res_row), .result_hi_half(mpe_res_hi), .result_row_data(mpe_res_data),
        .nan_inf_flag(mpe_nan_inf)
    );

    // =========================================================================
    // ENGINE 1: COMP (8-Lane Programmable VPU + Pure X->W OP18 Packer;
    //           ALL 9 Legacy Arithmetic COMP Chimneys stripped when STRIP_LEGACY=1!)
    // =========================================================================
    wire comp_x = comp_arg[1][0];
    wire lock_pair;
    wire [3:0] ca_rv, cb_rv, ca_sr, cb_sr, comp_wv;
    wire [55:0] ca_row, cb_row, comp_wrow;
    wire [511:0] comp_wdata;
    wire [63:0] comp_wstrb;
    wire [15:0] ca_rr, cb_rr, ca_sv, cb_sv, comp_wr;
    wire [2047:0] ca_data, cb_data;

    wire use_rms = (STRIP_LEGACY == 0) && launch_comp_op[0];
    wire use_swiglu = (STRIP_LEGACY == 0) && launch_comp_op[1];
    wire use_rope = (STRIP_LEGACY == 0) && launch_comp_op[2];
    wire use_top1 = (STRIP_LEGACY == 0) && launch_comp_op[3];
    wire use_binary = (STRIP_LEGACY == 0) && (launch_comp_op[4] || use_swiglu);
    wire use_activation = (STRIP_LEGACY == 0) && launch_comp_op[5];
    wire use_softmax = (STRIP_LEGACY == 0) && launch_comp_op[6];
    wire use_norm = (STRIP_LEGACY == 0) && launch_comp_op[7];
    wire use_pack = launch_comp_op[8];
    wire use_gn = (STRIP_LEGACY == 0) && launch_comp_op[9];
    wire use_vpu = launch_comp_op[10];

`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && launch_valid[1]) begin
        assert (launch_comp_op[8] == (comp_arg[0] == 32'd18))
            else $fatal(1, "COMP opcode class 18 differs from offered payload");
        assert (launch_comp_op[10] == (comp_arg[0] == 32'd21))
            else $fatal(1, "COMP opcode class 21 differs from offered payload");
        if (STRIP_LEGACY != 0) begin
            assert (use_vpu || use_pack)
                else $fatal(1, "STRIP_LEGACY=1 received legacy COMP opcode %0d", comp_arg[0]);
        end
    end
`endif

    // VPU + SRAM Bridge (`OP21`) + Pure X->W Layout Mover (`OP18 packer`)
    // OP20 is bursting into VPU IMEM (matches OP20's !vpu_busy gate with zero combinational loop!).
    wire        dma_op20 = launch_dma_flags[0];
    wire        op20_ready, op20_done, op20_error, op20_busy;
    wire        op20_blocks_vpu = op20_busy || (launch_valid[2] && dma_op20);
    wire        vpu_ready_raw, vpu_done, vpu_busy, vpu_math_fire;
    wire        vpu_ready = vpu_ready_raw && !op20_blocks_vpu;
    wire [3:0]  vpu_status, vpu_rv, vpu_sr, vpu_rv1, vpu_sr1, vpu_wv;
    wire [55:0] vpu_rrow, vpu_rrow1, vpu_wrow;
    wire [511:0] vpu_wdata;
    wire [63:0] vpu_wstrb;
    wire        vpu_imem_wr_en, vpu_imem_hash_ok;
    wire [7:0]  vpu_imem_wr_addr;
    wire [63:0] vpu_imem_wr_data;

    wire pack_w = comp_arg[1][1];
    wire pack_ready, pack_done;
    wire [3:0] pack_rv, pack_sr, pack_wv;
    wire [55:0] pack_rrow, pack_wrow;
    wire [511:0] pack_wdata;

    // COMP-A 2-deep response skid per bank
    wire [3:0] comp_a_ready, comp_a_valid;
    wire [511:0] comp_a_data;
    for (genvar b=0; b<4; b++) begin : comp_a_response
        reg [1:0] count;
        reg head, tail;
        reg [127:0] payload [0:1];
        wire push = ca_sv[8+4*comp_x+b] && ca_sr[b];
        wire pop = comp_a_valid[b] && comp_a_ready[b];

        assign ca_sr[b] = rst_n && count != 2'd2;
        assign comp_a_valid[b] = rst_n && count != 0;
        assign comp_a_data[128*b+:128] = payload[head];

        always @(posedge clk) begin
            if (!rst_n) begin
                count <= 0; head <= 0; tail <= 0;
            end else begin
                if (push) begin
                    payload[tail] <= ca_data[1024+512*comp_x+128*b+:128];
                    tail <= !tail;
                end
                if (pop) head <= !head;
                case ({push,pop})
                    2'b10: count <= count + 2'd1;
                    2'b01: count <= count - 2'd1;
                    default: ;
                endcase
`ifndef SYNTHESIS
                if (complete_valid[1] && complete_ready[1])
                    assert(count==0 && !push)
                        else $fatal(1,"COMP retired with an undrained A response");
`endif
            end
        end
    end

    // COMP-B 2-deep response skid per bank (hoisted in v10 for VPU VSTREAM dual-port X-SRAM read!)
    wire [3:0] comp_b_ready, comp_b_valid;
    wire [511:0] comp_b_data;
    for (genvar b=0; b<4; b++) begin : comp_b_response
        reg [1:0] count;
        reg head, tail;
        reg [127:0] payload [0:1];
        wire push = cb_sv[8+4*comp_x+b] && cb_sr[b];
        wire pop = comp_b_valid[b] && comp_b_ready[b];
        assign cb_sr[b] = rst_n && count != 2'd2;
        assign comp_b_valid[b] = rst_n && count != 0;
        assign comp_b_data[128*b+:128] = payload[head];
        always @(posedge clk) begin
            if (!rst_n) begin count <= 0; head <= 0; tail <= 0; end
            else begin
                if (push) begin payload[tail] <= cb_data[1024+512*comp_x+128*b+:128]; tail <= !tail; end
                if (pop) head <= !head;
                case ({push,pop}) 2'b10: count <= count + 2'd1; 2'b01: count <= count - 2'd1; default: ; endcase
`ifndef SYNTHESIS
                if (complete_valid[1] && complete_ready[1])
                    assert(count==0 && !push)
                        else $fatal(1,"COMP retired with an undrained B response");
`endif
            end
        end
    end

    wire [15:0] comp_port_credit;
    wire [3:0] comp_x_credit = comp_port_credit[8+4*comp_x+:4];
    wire [3:0] comp_w_credit = comp_port_credit[4*pack_w+:4];
    function automatic [3:0] comp_row_credit(input [55:0] rows,
                                              input [3:0] credits,
                                              input [13:0] depth);
        for (integer bank=0; bank<4; bank++)
            comp_row_credit[bank] = credits[bank] && rows[14*bank+:14] < depth;
    endfunction
    wire [3:0] vpu_write_credit  = comp_row_credit(vpu_wrow, comp_x_credit, 14'd10240);
    wire [3:0] pack_write_credit = comp_row_credit(pack_wrow, comp_w_credit, 14'd8192);

    // Core VPU Bridge (`OP21`) + Pure X->W Layout Packer (`OP18`)
    opennpu_vpu_sram_bridge #(.DEPTH(10240), .IMEM_DEPTH(IMEM_DEPTH)) vpu_bridge (
        .clk, .rst_n, .task_start(task_start),
        .cmd_valid(launch_valid[1] && use_vpu && !op20_blocks_vpu), .cmd_ready(vpu_ready_raw),
        .cmd_flags(comp_arg[1]), .cmd_start_pc(comp_arg[2][7:0]),
        .cmd_num_words(comp_arg[2][24:16]),
        .cmd_imem_hash_ok(vpu_imem_hash_ok),
        .cmd_rows(comp_arg[4][31:16]), .cmd_cols(comp_arg[4][15:0]),
        .cmd_agu0_byte(comp_arg[5]), .cmd_agu1_byte(comp_arg[6]),
        .cmd_agu2_byte(comp_arg[7]), .cmd_out_byte(comp_arg[8]),
        .cmd_in_stride_b(comp_arg[9][31:16]), .cmd_out_stride_b(comp_arg[9][15:0]),
        .cmd_scalar0(comp_arg[10]), .cmd_scalar1(comp_arg[11]),
        .done_valid(vpu_done), .done_ready(complete_ready[1] && use_vpu), .done_status(vpu_status),
        .imem_wr_en(vpu_imem_wr_en), .imem_wr_addr(vpu_imem_wr_addr), .imem_wr_data(vpu_imem_wr_data),
        .vpu_busy, .vpu_math_fire, .vpu_cycle_count(), .vpu_inst_count(),
        .vpu_dual_issue_count(), .vpu_lvt_dual_wb_count(),
        .rd_valid(vpu_rv), .rd_ready(ca_rr[8+4*comp_x+:4]), .rd_addr(vpu_rrow),
        .rsp_valid(comp_a_valid), .rsp_ready(vpu_sr), .rsp_data(comp_a_data),
        .rd1_valid(vpu_rv1), .rd1_ready(cb_rr[8+4*comp_x+:4]), .rd1_addr(vpu_rrow1),
        .rsp1_valid(comp_b_valid), .rsp1_ready(vpu_sr1), .rsp1_data(comp_b_data),
        .wr_valid(vpu_wv), .wr_ready(vpu_write_credit), .wr_addr(vpu_wrow),
        .wr_data(vpu_wdata), .wr_strb(vpu_wstrb)
    );
    opennpu_attention_pack packer(
        .clk, .rst_n, .cmd_valid(launch_valid[1] && use_pack), .cmd_ready(pack_ready),
        .cmd_transpose(comp_arg[1][2]), .cmd_dense(comp_arg[1][3]), .cmd_tokens(comp_arg[2][12:0]),
        .cmd_padded_tokens(comp_arg[3][28:16]), .cmd_channels(comp_arg[3][12:0]),
        .cmd_src_word(comp_arg[4][19:4]), .cmd_stride_words(comp_arg[7][19:4]),
        .cmd_dst_row(comp_arg[6][19:6]), .done_valid(pack_done), .done_ready(complete_ready[1] && use_pack),
        .rd_valid(pack_rv), .rd_ready(ca_rr[8+4*comp_x+:4]), .rd_row(pack_rrow),
        .rsp_valid(comp_a_valid), .rsp_ready(pack_sr), .rsp_data(comp_a_data),
        .wr_valid(pack_wv), .wr_ready(pack_write_credit), .wr_row(pack_wrow), .wr_data(pack_wdata));

    // Observability hooks (cleanly 0 when STRIP_LEGACY=1 so TB has zero dangling legacy hierarchy refs!)
    wire        obs_leg_comp_fire, obs_rec_take, obs_rsqrt_take, obs_erf_take;
    wire [3:0]  obs_exp_take;
    wire [3:0]  comp_selected_credit;

    generate
        if (STRIP_LEGACY == 0) begin : gen_legacy_comp
`ifndef SYNTHESIS
            initial $fatal(1, "OpenNPU requires STRIP_LEGACY=1");
`endif
        end else begin : gen_stripped_comp
            // STRIP_LEGACY=1: ZERO legacy arithmetic COMP chimneys — ONLY VPU (OP21) + pure X->W packer (OP18)!
            assign lock_pair            = 1'b0;
            assign cb_rv                = use_pack ? 4'd0  : vpu_rv1;
            assign cb_row               = vpu_rrow1;
            assign comp_b_ready         = use_pack ? 4'd0  : vpu_sr1;
            assign comp_selected_credit = use_pack ? pack_write_credit : vpu_write_credit;
            assign ca_rv                = use_pack ? pack_rv    : vpu_rv;
            assign ca_row               = use_pack ? pack_rrow  : vpu_rrow;
            assign comp_a_ready         = use_pack ? pack_sr    : vpu_sr;
            assign comp_wv              = use_pack ? pack_wv    : vpu_wv;
            assign comp_wrow            = use_pack ? pack_wrow  : vpu_wrow;
            assign comp_wdata           = use_pack ? pack_wdata : vpu_wdata;
            assign comp_wstrb           = use_pack ? {64{1'b1}} : vpu_wstrb;
            assign launch_ready[1]      = use_pack ? pack_ready : vpu_ready;
            assign complete_valid[1]    = use_pack ? pack_done  : vpu_done;
            assign complete_error[1]    = use_pack ? 1'b0       : (|vpu_status);
            assign obs_leg_comp_fire    = 1'b0;
            assign obs_exp_take         = 4'd0;
            assign obs_rec_take         = 1'b0;
            assign obs_rsqrt_take       = 1'b0;
            assign obs_erf_take         = 1'b0;
        end
    endgenerate

    // =========================================================================
    // ENGINE 2: DMA (4xHP0..3 4D-Window/Strided Load + Store + OP17 MoE + OP20 IMEM Loader)
    // =========================================================================
    wire dma_ready, load_done, load_error, store_ready, store_done, store_error;
    wire dma_store   = launch_dma_flags[1];
    wire dma_indexed = launch_dma_flags[2];
    wire dma_dpb1    = launch_dma_flags[3];
    wire dma_op22    = launch_dma_flags[7];
    reg         op22_busy, op22_wr_oc_q, op22_pend_lo, op22_pend_hi;
    reg  [1:0]  op22_group_q;
    reg  [2:0]  op22_sb0_q, op22_sb1_q;
    reg  [12:0] op22_srow0_q, op22_srow1_q;
    reg  [127:0] op22_d0_q, op22_d1_q;
    wire [1:0]  op22_cmd_group = dma_arg[1][1:0];
    wire        op22_cmd_wr_oc = dma_arg[1][15];
    wire        op22_lease_ok  = !op22_cmd_wr_oc || (
                                   launch_write_groups[{2'd2, op22_cmd_group}] &&
                                   (write_owner[{op22_cmd_group, 1'b0} +: 2] == 2'd2) &&
                                   !scheduled_write_lease[op22_cmd_group]);
    wire [3:0]  op22_lock_mask = (op22_busy && op22_wr_oc_q) ? (4'b0001 << op22_group_q) : 4'b0000;
    wire        op22_active    = dma_op22 || op22_busy;
    wire        unused_op22_wr_bits = &{1'b0, ext_pano_wr_addr[23:20], ext_pano_wr_addr[3:0]};
    assign ext_pano_cmd_valid   = launch_valid[2] && dma_op22 && !op22_busy && op22_lease_ok;
    assign ext_pano_cmd_payload = launch_payload[1343:896];
    assign ext_pano_wr_ready    = op22_busy && op22_wr_oc_q && !op22_pend_lo && !op22_pend_hi && !unused_op22_wr_bits;
    assign ext_pano_done_ready  = complete_ready[2] && op22_busy && !op22_pend_lo && !op22_pend_hi;
    wire [15:0] op22_in_w0 = ext_pano_wr_addr[19:4];
    wire [15:0] op22_in_w1 = op22_in_w0 + 16'd1;
    always @(posedge clk) begin
        if (!rst_n || task_start) begin
            op22_busy    <= 1'b0;
            op22_wr_oc_q <= 1'b0;
            op22_group_q <= 2'd0;
            op22_pend_lo <= 1'b0;
            op22_pend_hi <= 1'b0;
            op22_sb0_q   <= 3'd0;
            op22_sb1_q   <= 3'd0;
            op22_srow0_q <= 13'd0;
            op22_srow1_q <= 13'd0;
            op22_d0_q    <= 128'd0;
            op22_d1_q    <= 128'd0;
        end else begin
            if (ext_pano_cmd_valid && ext_pano_cmd_ready) begin
                op22_busy    <= 1'b1;
                op22_wr_oc_q <= op22_cmd_wr_oc;
                op22_group_q <= op22_cmd_group;
            end else if (ext_pano_done_valid && ext_pano_done_ready) begin
                op22_busy    <= 1'b0;
                op22_wr_oc_q <= 1'b0;
            end
            if (op22_pend_lo && dma_wr[{op22_group_q, op22_sb0_q}]) op22_pend_lo <= 1'b0;
            if (op22_pend_hi && dma_wr[{op22_group_q, op22_sb1_q}]) op22_pend_hi <= 1'b0;
            if (ext_pano_wr_valid && ext_pano_wr_ready) begin
                op22_sb0_q   <= {op22_in_w0[2], op22_in_w0[1:0]};
                op22_srow0_q <= op22_in_w0[15:3];
                op22_d0_q    <= ext_pano_wr_data[127:0];
                op22_sb1_q   <= {op22_in_w1[2], op22_in_w1[1:0]};
                op22_srow1_q <= op22_in_w1[15:3];
                op22_d1_q    <= ext_pano_wr_data[255:128];
                op22_pend_lo <= 1'b1;
                op22_pend_hi <= 1'b1;
            end
        end
    end
    wire [1:0] index_group = {1'b1,dma_arg[1][2]};
    wire indexed_ready, indexed_valid, indexed_done, indexed_error, indexed_done_ready;
    wire op20_active = dma_op20 || op20_busy;
    wire [31:0] op20_araddr;
    wire [7:0]  op20_arlen;
    wire        op20_arvalid, op20_rready;
    wire ordinary_ready, ordinary_done, ordinary_error;
    wire [31:0] indexed_address;
    wire [3:0] indexed_rd_valid, indexed_rsp_ready;
    wire [55:0] indexed_rd_row;
    assign launch_ready[2]   = dma_op22    ? (!op22_busy && op22_lease_ok && ext_pano_cmd_ready)
                             : dma_op20    ? op20_ready : dma_indexed ? indexed_ready : ordinary_ready;
    assign complete_valid[2] = op22_active ? (op22_busy && ext_pano_done_valid && !op22_pend_lo && !op22_pend_hi)
                             : op20_active ? op20_done  : dma_indexed ? indexed_done  : ordinary_done;
    assign complete_error[2] = op22_active ? ext_pano_done_error
                             : op20_active ? op20_error : dma_indexed ? indexed_error : ordinary_error;
    wire [1:0] store_group = dma_arg[1][1:0];
    wire [15:0] store_rd_ready, store_rsp_valid;
    wire [2047:0] store_rsp_data;
    wire [3:0] store_rd_valid, store_rsp_ready;
    wire [55:0] store_rd_row;
    wire [31:0] dma_wv, dma_wr, dma_load_wv;
    wire [8*13-1:0] dma_wsrow, dma_load_wsrow;
    wire [1023:0] dma_wdata, dma_load_wdata;
    wire [127:0] dma_wstrb, dma_load_wstrb;
    reg  [7:0]      op22_sb_v;
    reg  [8*13-1:0] op22_wsrow;
    reg  [1023:0]   op22_wdata;
    always @* begin
        op22_sb_v  = 8'd0;
        op22_wsrow = {(8*13){1'b0}};
        op22_wdata = 1024'd0;
        if (op22_pend_lo) begin
            op22_sb_v[op22_sb0_q]               = 1'b1;
            op22_wsrow[op22_sb0_q * 13 +: 13]   = op22_srow0_q;
            op22_wdata[op22_sb0_q * 128 +: 128] = op22_d0_q;
        end
        if (op22_pend_hi) begin
            op22_sb_v[op22_sb1_q]               = 1'b1;
            op22_wsrow[op22_sb1_q * 13 +: 13]   = op22_srow1_q;
            op22_wdata[op22_sb1_q * 128 +: 128] = op22_d1_q;
        end
    end
    wire use_op22_dma_wr = op22_busy && op22_wr_oc_q;
    for (genvar g_dm = 0; g_dm < 4; g_dm++) begin : mux_op22_dma_wv
        assign dma_wv[8*g_dm +: 8] = use_op22_dma_wr
                                   ? ((op22_group_q == 2'(g_dm)) ? op22_sb_v : 8'd0)
                                   : dma_load_wv[8*g_dm +: 8];
    end
    assign dma_wsrow = use_op22_dma_wr ? op22_wsrow : dma_load_wsrow;
    assign dma_wdata = use_op22_dma_wr ? op22_wdata : dma_load_wdata;
    assign dma_wstrb = use_op22_dma_wr ? {128{1'b1}} : dma_load_wstrb;
    wire [N_AXI_RD_PORTS*32-1:0] load_araddr;
    wire [N_AXI_RD_PORTS*8-1:0]  load_arlen;
    wire [N_AXI_RD_PORTS-1:0]    load_arvalid, load_rready;
    wire [127:0] fetch_araddr;
    wire [31:0]  fetch_arlen;
    wire [3:0]   fetch_arvalid, fetch_rready;
    assign araddr  = fetch_owner ? {{((N_AXI_RD_PORTS-4)*32){1'b0}}, fetch_araddr}
                   : op20_active ? {{((N_AXI_RD_PORTS-1)*32){1'b0}}, op20_araddr} : load_araddr;
    assign arlen   = fetch_owner ? {{((N_AXI_RD_PORTS-4)*8){1'b0}},  fetch_arlen}
                   : op20_active ? {{((N_AXI_RD_PORTS-1)*8){1'b0}},  op20_arlen}  : load_arlen;
    assign arvalid = fetch_owner ? {{(N_AXI_RD_PORTS-4){1'b0}},      fetch_arvalid}
                   : op20_active ? {{(N_AXI_RD_PORTS-1){1'b0}},      op20_arvalid} : load_arvalid;
    assign rready  = fetch_owner ? {{(N_AXI_RD_PORTS-4){1'b0}},      fetch_rready}
                   : op20_active ? {{(N_AXI_RD_PORTS-1){1'b0}},      op20_rready}  : load_rready;

    opennpu_vpu_imem_loader #(.MAX_BURST_BEATS(MAX_BURST_BEATS), .IMEM_DEPTH(IMEM_DEPTH)) op20_loader (
        .clk, .rst_n, .task_start(task_start),
        .vpu_busy(vpu_busy),
        .cmd_valid(launch_valid[2] && dma_op20), .cmd_ready(op20_ready),
        .cmd_invalidate_tag(dma_arg[1][1]),
        .cmd_ddr_byte(dma_arg[2]), .cmd_imem_dst(dma_arg[3][7:0]),
        .cmd_num_words(dma_arg[4][8:0]), .cmd_hash32(dma_arg[5]),
        .done_valid(op20_done), .done_ready(complete_ready[2] && op20_active),
        .done_error(op20_error), .resident_hash32(), .busy(op20_busy),
        .chk_start_pc(comp_arg[2][7:0]), .chk_num_words(comp_arg[2][24:16]),
        .chk_hash32(comp_arg[3]), .chk_hash_ok(vpu_imem_hash_ok),
        .araddr(op20_araddr), .arlen(op20_arlen), .arvalid(op20_arvalid),
        .arready(arready[0] && !fetch_owner && op20_active),
        .rdata(hp_data[127:0]), .rresp(rresp[1:0]), .rlast(rlast[0]),
        .rvalid(rvalid[0] && !fetch_owner && op20_active), .rready(op20_rready),
        .imem_wr_en(vpu_imem_wr_en), .imem_wr_addr(vpu_imem_wr_addr), .imem_wr_data(vpu_imem_wr_data)
    );

    opennpu_task_control #(
        .MAX_BURST_BEATS(MAX_BURST_BEATS),
        .STRIP_LEGACY(STRIP_LEGACY),
        .IMEM_DEPTH(IMEM_DEPTH),
        .ENABLE_ASIC_EXT(ENABLE_ASIC_EXT)
    ) task_runner(
        .clk, .rst_n, .task_valid, .task_ready, .task_table_address, .task_page_count, .task_tag,
        .busy, .done_valid, .done_ready, .done_tag, .done_status, .fatal,
        .pages_completed, .page_index, .program_writes, .task_cycles, .fetch_bytes,
        .owns_port(fetch_owner), .araddr(fetch_araddr), .arlen(fetch_arlen), .arvalid(fetch_arvalid),
        .arready(arready[3:0] & {4{fetch_owner}}), .rdata(hp_data[511:0]), .rid(rid[15:0]), .rresp(rresp[7:0]),
        .rlast(rlast[3:0]), .rvalid(rvalid[3:0] & {4{fetch_owner}}), .rready(fetch_rready),
        .pf_reserve_x, .pf_head_valid, .pf_admit, .pf_invalidate,
        .pf_head_payload, .pf_head_seq, .pf_launch_seq, .pf_epoch,
        .read_owner, .write_owner, .read_lease_valid(normal_read_lease), .write_lease_valid(scheduled_write_lease),
        .read_lease_engine(normal_reader), .write_lease_engine(writer),
        .launch_valid, .launch_ready, .launch_payload, .launch_softmax_check, .launch_comp_op, .launch_dma_flags, .launch_read_groups, .launch_write_groups,
        .complete_valid, .complete_error, .engine_fatal, .complete_ready, .diag_bad_wait);

    wire op4_win_en    = launch_dma_flags[4];
    wire op4_fast_rows = launch_dma_flags[5];
    wire op5_fast_rows = launch_dma_flags[6];
    wire dma_fast_bypass = op4_fast_rows || op5_fast_rows;
    wire dma_rows_ready, dma_rows_done, dma_rows_error;
    wire dma_row_valid, dma_row_done_ready;
    wire [31:0] dma_row_ddr, dma_row_sram;
    wire store_pipe_ready, store_pipe_done, store_pipe_error, store_pipe_busy;
    wire [3:0]   sp_rd_valid, sp_rsp_ready, leg_rd_valid, leg_rsp_ready;
    wire [55:0]  sp_rd_row, leg_rd_row;
    wire [127:0] sp_awaddr, leg_awaddr;
    wire [31:0]  sp_awlen,  leg_awlen;
    wire [3:0]   sp_awvalid, sp_wlast, sp_wvalid, sp_bready;
    wire [3:0]   leg_awvalid, leg_wlast, leg_wvalid, leg_bready;
    wire [511:0] sp_wdata, leg_wdata;
    wire [63:0]  sp_wstrb, leg_wstrb;

    assign ordinary_ready = op4_fast_rows ? dma_ready  : op5_fast_rows ? store_pipe_ready : dma_rows_ready;
    assign ordinary_done  = store_pipe_busy ? store_pipe_done  : op4_fast_rows ? load_done  : dma_rows_done;
    assign ordinary_error = store_pipe_busy ? store_pipe_error : op4_fast_rows ? load_error : dma_rows_error;

    // One independently replaceable request per SRAM bank. Accepting
    // into this stage reserves the existing BOQ slot. The SRAM still
    // returns only in order, and the store cannot retire before B.
    (* max_fanout = 32 *) reg [1:0] store_return_group;
    reg [3:0] staged_req;
    reg [55:0] staged_row;
    wire [3:0] sp_accept = {4{rst_n && store_pipe_busy}} &
                           (~staged_req | store_rd_ready[4*store_return_group+:4]);
    for (genvar b = 0; b < 4; b++) begin : stage_store_read
        always @(posedge clk) begin
            if (!rst_n || task_start) staged_req[b] <= 1'b0;
            else if (sp_accept[b]) staged_req[b] <= sp_rd_valid[b];
            if (sp_accept[b] && sp_rd_valid[b])
                staged_row[14*b+:14] <= sp_rd_row[14*b+:14];
`ifndef SYNTHESIS
            if (rst_n && staged_req[b]) assert (store_pipe_busy && !task_start && !dma_indexed);
`endif
        end
    end
    assign store_rd_valid  = store_pipe_busy ? staged_req : leg_rd_valid;
    assign store_rd_row    = store_pipe_busy ? staged_row   : leg_rd_row;
    assign store_rsp_ready = store_pipe_busy ? sp_rsp_ready : leg_rsp_ready;
    assign awaddr    = {sp_awaddr[127:32],  store_pipe_busy ? sp_awaddr[31:0]  : leg_awaddr[31:0]};
    assign awlen     = {sp_awlen[31:8],     store_pipe_busy ? sp_awlen[7:0]    : leg_awlen[7:0]};
    assign awvalid   = {sp_awvalid[3:1],    store_pipe_busy ? sp_awvalid[0]    : leg_awvalid[0]};
    assign wdata_axi = {sp_wdata[511:128],  store_pipe_busy ? sp_wdata[127:0]  : leg_wdata[127:0]};
    assign wstrb_axi = {sp_wstrb[63:16],    store_pipe_busy ? sp_wstrb[15:0]   : leg_wstrb[15:0]};
    assign wlast     = {sp_wlast[3:1],      store_pipe_busy ? sp_wlast[0]      : leg_wlast[0]};
    assign wvalid    = {sp_wvalid[3:1],     store_pipe_busy ? sp_wvalid[0]     : leg_wvalid[0]};
    assign bready    = {sp_bready[3:1],     store_pipe_busy ? sp_bready[0]     : leg_bready[0]};

    opennpu_dma_rows dma_rows (
        .clk, .rst_n, .cmd_valid(launch_valid[2] && !dma_op20 && !dma_op22 && !dma_indexed && !dma_fast_bypass), .cmd_ready(dma_rows_ready),
        .cmd_rows(dma_dpb1 ? 16'd0 : dma_arg[5][15:0]), .cmd_ddr(dma_arg[2]), .cmd_sram(dma_arg[3]),
        .ddr_pitch(dma_arg[6][19:0]), .sram_pitch(dma_arg[7][19:0]),
        .row_valid(dma_row_valid), .row_ready(dma_store ? store_ready : dma_ready),
        .row_ddr(dma_row_ddr), .row_sram(dma_row_sram),
        .row_done(dma_store ? store_done : load_done), .row_error(dma_store ? store_error : load_error),
        .row_done_ready(dma_row_done_ready), .done_valid(dma_rows_done),
        .done_error(dma_rows_error), .done_ready(complete_ready[2] && !op20_active && !op22_active && !dma_indexed && !dma_fast_bypass && !store_pipe_busy));
    opennpu_indexed_load indexed_loader (
        .clk, .rst_n, .cmd_valid(launch_valid[2] && dma_indexed), .cmd_ready(indexed_ready),
        .table_base(dma_arg[2]), .table_rows(dma_arg[5][15:0]),
        .row_stride(dma_arg[6][23:0]), .index_byte(dma_arg[7][19:0]), .row_bytes(dma_arg[4]),
        .rd_valid(indexed_rd_valid), .rd_ready(store_rd_ready[4*index_group+:4]), .rd_row(indexed_rd_row),
        .rsp_valid(store_rsp_valid[4*index_group+:4]), .rsp_ready(indexed_rsp_ready),
        .rsp_data(store_rsp_data[512*index_group+:512]),
        .load_valid(indexed_valid), .load_ready(dma_ready), .load_address(indexed_address),
        .load_done, .load_error, .load_done_ready(indexed_done_ready),
        .done_valid(indexed_done), .done_error(indexed_error), .done_ready(complete_ready[2] && dma_indexed));

    wire opennpu_dpb1_4way = dma_dpb1 && dma_arg[1][4];
    wire [15:0] opennpu_left_pkts = dma_arg[7][15:0];
    wire [15:0] opennpu_right_pkts = dma_arg[4][23:8] - opennpu_left_pkts;
    wire [31:0] opennpu_right_bytes = dma_arg[5] - dma_arg[6];
    wire [63:0] opennpu_q_packets = {opennpu_right_pkts - (opennpu_right_pkts >> 1), opennpu_right_pkts >> 1,
                                 opennpu_left_pkts - (opennpu_left_pkts >> 1), opennpu_left_pkts >> 1};
    wire [127:0] opennpu_q_bytes = {opennpu_right_bytes-dma_arg[9], dma_arg[9],
                               dma_arg[6]-dma_arg[8], dma_arg[8]};

    opennpu_dma #(
        .N_PORTS(N_AXI_RD_PORTS), .SUBBANKS(8),
        .MAX_BURST_BEATS(MAX_BURST_BEATS), .ENABLE_DPB1(0)
    ) dma(
        .arsize(), .arprot(), .arburst(), .arid(), .arcache(), .arqos(), .arlock(),
        .clk, .rst_n, .task_start(task_start),
        .cmd_valid(dma_indexed ? indexed_valid : op4_fast_rows ? launch_valid[2] : (dma_row_valid && !dma_store)),
        .cmd_ready(dma_ready),
        .cmd_group(dma_arg[1][1:0]),
        .cmd_src_byte(dma_indexed ? indexed_address : op4_fast_rows ? dma_arg[2] : dma_row_ddr),
        .cmd_dst_byte(dma_indexed ? dma_arg[3] : op4_fast_rows ? dma_arg[3] : dma_row_sram),
        .cmd_bytes(dma_arg[4]),
        .cmd_rows(op4_fast_rows ? dma_arg[5][15:0] : 16'd0),
        .cmd_ddr_pitch(op4_fast_rows ? dma_arg[6][19:0] : 20'd0),
        .cmd_sram_pitch(op4_fast_rows ? dma_arg[7][19:0] : 20'd0),
        .dst_reserved(launch_write_groups[8+:4]),
        .cmd_dpb1(dma_dpb1), .cmd_hp0((dma_indexed && !dma_arg[1][4]) || (!dma_indexed && dma_arg[1][3])), .cmd_wire_bytes(dma_arg[5]),
        .cmd_left_bytes(dma_arg[6]), .cmd_left_packets(dma_arg[7][15:0]),
        .cmd_dpb1_4way(opennpu_dpb1_4way), .cmd_q_bytes(opennpu_q_bytes), .cmd_q_packets(opennpu_q_packets),
        .cmd_win_en(op4_win_en),
        .cmd_win_coalesce(op4_win_en && dma_arg[1][8]),
        .cmd_win_pad_en(op4_win_en && dma_arg[1][9]),
        .cmd_win_out_w(op4_win_en ? dma_arg[5][31:16] : 16'd0),
        .cmd_win_ox_ddr(op4_win_en ? dma_arg[8][19:0] : 20'd0),
        .cmd_win_ox_sram(op4_win_en ? dma_arg[9][19:0] : 20'd0),
        .cmd_win_out_h(op4_win_en ? dma_arg[10][15:0] : 16'd0),
        .cmd_win_in_h(op4_win_en ? dma_arg[10][31:16] : 16'd0),
        .cmd_win_oy_ddr(op4_win_en ? dma_arg[11][19:0] : 20'd0),
        .cmd_win_stride_h(op4_win_en ? dma_arg[11][27:20] : 8'd0),
        .cmd_win_pad_top(op4_win_en ? dma_arg[11][31:28] : 4'd0),
        .cmd_win_oy_sram(op4_win_en ? dma_arg[12][19:0] : 20'd0),
        .cmd_win_pad_cfg(op4_win_en ? dma_arg[13] : 32'd0),
        .group_write_owner(write_owner), .lease_valid(scheduled_write_lease & ~op22_lock_mask), .lease_ready(),
        .group_lease_valid(write_lease), .group_lease_ready(write_lease_ready),
        .done_valid(load_done), .done_error(load_error),
        .done_ready(dma_indexed ? indexed_done_ready : op4_fast_rows ? complete_ready[2] : (dma_row_done_ready && !dma_store)),
        .fatal(engine_fatal[2]), .done_group(), .araddr(load_araddr), .arlen(load_arlen), .arvalid(load_arvalid),
        .arready(arready & {N_AXI_RD_PORTS{!fetch_owner && !op20_active}}),
        .rdata(hp_data), .rresp, .rid, .rlast, .rvalid(rvalid & {N_AXI_RD_PORTS{!fetch_owner && !op20_active}}), .rready(load_rready),
        .dma_wr_valid(dma_load_wv), .dma_wr_ready(dma_wr), .dma_wr_srow(dma_load_wsrow),
        .dma_wr_data(dma_load_wdata), .dma_wr_strb(dma_load_wstrb));
    // No response can precede the first accepted descriptor. All overlapping
    // OP5s hold the same lease. Local selectors keep the wide return mux
    // independent of the dispatcher's next offered payload.
    always @(posedge clk) begin
        if (!rst_n || task_start) store_return_group <= 2'd0;
        else if (launch_valid[2] && op5_fast_rows && store_pipe_ready)
            store_return_group <= store_group;
`ifndef SYNTHESIS
        if (rst_n && store_pipe_busy)
            assert (store_group == store_return_group)
                else $fatal(1, "OP5 changed group before store retirement");
`endif
    end
    opennpu_strided_store #(.MAX_BURST_BEATS(MAX_BURST_BEATS)) store_pipe(
        .clk, .rst_n, .task_start(task_start), .cmd_valid(launch_valid[2] && op5_fast_rows), .cmd_ready(store_pipe_ready),
        .src_byte(dma_arg[3]), .dst_byte(dma_arg[2]), .byte_count(dma_arg[4]),
        .cmd_rows(dma_arg[5][15:0]), .ddr_pitch(dma_arg[6][19:0]), .sram_pitch(dma_arg[7][19:0]),
        .done_valid(store_pipe_done), .done_ready(complete_ready[2] && store_pipe_busy),
        .done_error(store_pipe_error), .busy(store_pipe_busy),
        .rd_valid(sp_rd_valid), .rd_ready(sp_accept), .rd_row(sp_rd_row),
        .rsp_valid(store_rsp_valid[4*store_group+:4] & {4{store_pipe_busy}}), .rsp_ready(sp_rsp_ready),
        .rsp_data(store_rsp_data[512*store_return_group+:512]),
        .awaddr(sp_awaddr), .awlen(sp_awlen), .awvalid(sp_awvalid), .awready(awready & {4{store_pipe_busy}}),
        .wdata(sp_wdata), .wstrb(sp_wstrb), .wlast(sp_wlast), .wvalid(sp_wvalid), .wready(wready & {4{store_pipe_busy}}),
        .bresp, .bid, .bvalid(bvalid & {4{store_pipe_busy}}), .bready(sp_bready));
    opennpu_store #(.MAX_BURST_BEATS(MAX_BURST_BEATS)) store(
        .clk, .rst_n, .cmd_valid(dma_row_valid && dma_store && !store_pipe_busy), .cmd_ready(store_ready),
        .cmd_src_byte(dma_row_sram), .cmd_dst_byte(dma_row_ddr), .cmd_bytes(dma_arg[4]), .tensor_group(store_group[1]),
        .rd_valid(leg_rd_valid), .rd_ready(store_rd_ready[4*store_group+:4] & {4{!store_pipe_busy}}), .rd_row(leg_rd_row),
        .rsp_valid(store_rsp_valid[4*store_group+:4] & {4{!store_pipe_busy}}), .rsp_ready(leg_rsp_ready),
        .rsp_data(store_rsp_data[512*store_group+:512]),
        .awaddr(leg_awaddr), .awlen(leg_awlen), .awvalid(leg_awvalid), .awready(awready & {4{!store_pipe_busy}}),
        .wdata(leg_wdata), .wstrb(leg_wstrb), .wlast(leg_wlast), .wvalid(leg_wvalid), .wready(wready & {4{!store_pipe_busy}}),
        .bresp, .bid, .bvalid(bvalid & {4{!store_pipe_busy}}), .bready(leg_bready),
        .done_valid(store_done), .done_error(store_error),
        .done_ready(dma_row_done_ready && dma_store && !store_pipe_busy));

    for (genvar g=0; g<4; g++) begin : group_ports
        wire comp_read_here = g >= 2 && comp_x == 1'(g);
        wire comp_write_here = use_pack ? g < 2 && pack_w == 1'(g) : comp_read_here;
        assign comp_port_credit[4*g+:4] =
            rst_n && write_owner[2*g+:2] == 2'd1 ? (wr_port[8*g+:4] & wr_port[8*g+4+:4]) : 4'b0;
        wire [3:0] grp_bank_rd_pair;
        if (g < 2) assign w_rd_pair[4*g+:4] = grp_bank_rd_pair;
        opennpu_tensor_ports #(
            .WRITE_DEPTH(g < 2 ? 8192 : 10240),
            .READ_DEPTH(g < 2 ? 8192 : 10240),
            .ENABLE_M1_FOLD((g < 2) ? ENABLE_M1_FOLD : 0)
        ) ports(
            .clk, .rst_n, .task_start(task_start), .read_lease_valid(read_lease[g]), .read_lease_engine(reader[2*g+:2]),
            .read_lease_ready(read_lease_ready[g]), .read_owner(read_owner[2*g+:2]),
            .write_lease_valid(write_lease[g]), .write_lease_engine(writer[2*g+:2]),
            .write_lease_ready(write_lease_ready[g]), .write_owner(write_owner[2*g+:2]),
            .pe_rd_valid(pe_rv[4*g+:4]), .pe_rd_pair((g < 2) ? pe_w_rd_pair[4*(g & 1)+:4] : 4'd0),
            .pe_rd_ready(pe_rr[4*g+:4]), .pe_rd_row(pe_rrw[56*g+:56]),
            .pe_rsp_valid(pe_sv[4*g+:4]), .pe_rsp_ready(pe_sr[4*g+:4]), .pe_rsp_data(pe_sd[512*g+:512]),
            .pe_wr_valid(pe_wv[4*g+:4]), .pe_wr_ready(pe_wr[4*g+:4]), .pe_wr_row(pe_wrow),
            .pe_wr_data(pe_wdata), .pe_wr_strb(pe_wstrb),
            .comp_pair_lock(comp_read_here && use_binary && lock_pair),
            .comp_rd_valid(comp_read_here ? ca_rv : 4'd0),
            .comp_rd_ready(ca_rr[4*g+:4]), .comp_rd_row(ca_row), .comp_rsp_valid(ca_sv[4*g+:4]),
            .comp_rsp_ready(comp_read_here ? ca_sr : 4'd0), .comp_rsp_data(ca_data[512*g+:512]),
            .comp_b_rd_valid(comp_read_here && (use_binary || use_vpu) ? cb_rv : 4'd0),
            .comp_b_rd_ready(cb_rr[4*g+:4]), .comp_b_rd_row(cb_row),
            .comp_b_rsp_valid(cb_sv[4*g+:4]),
            .comp_b_rsp_ready(comp_read_here && (use_binary || use_vpu) ? cb_sr : 4'd0),
            .comp_b_rsp_data(cb_data[512*g+:512]),
            .comp_wr_valid(comp_write_here ? comp_wv : 4'd0), .comp_wr_ready(comp_wr[4*g+:4]),
            .comp_wr_row(comp_wrow), .comp_wr_data(comp_wdata), .comp_wr_strb(comp_wstrb),
            .dma_rd_valid(dma_indexed && index_group == 2'(g) ? indexed_rd_valid :
                          dma_store && store_group == 2'(g) ? store_rd_valid : 4'd0),
            .dma_rd_ready(store_rd_ready[4*g+:4]), .dma_rd_row(dma_indexed ? indexed_rd_row : store_rd_row),
            .dma_rsp_valid(store_rsp_valid[4*g+:4]),
            .dma_rsp_ready(dma_indexed && index_group == 2'(g) ? indexed_rsp_ready :
                            dma_store && store_group == 2'(g) ? store_rsp_ready : 4'd0),
            .dma_rsp_data(store_rsp_data[512*g+:512]),
            .dma_wr_valid(dma_wv[8*g+:8]), .dma_wr_ready(dma_wr[8*g+:8]),
            .dma_wr_srow(dma_wsrow),
            .dma_wr_data(dma_wdata), .dma_wr_strb(dma_wstrb),
            .bank_rd_valid(rv[4*g+:4]), .bank_rd_pair(grp_bank_rd_pair), .bank_rd_ready(rd_port[4*g+:4]),
            .bank_rd_ready_np(rd_port_np[4*g+:4]), .bank_rd_row(rrow[56*g+:56]),
            .bank_rsp_valid(sv[4*g+:4]), .bank_rsp_ready(sr[4*g+:4]), .bank_rsp_data(rdata[512*g+:512]),
            .bank_wr_valid(wv[8*g+:8]), .bank_wr_ready(wr_port[8*g+:8]), .bank_wr_srow(wsrow[104*g+:104]),
            .bank_wr_data(wdata[1024*g+:1024]), .bank_wr_strb(strb[128*g+:128]));
`ifndef SYNTHESIS
        always @(posedge clk) if (rst_n && comp_write_here)
            if (comp_selected_credit !== comp_wr[4*g+:4])
                $fatal(1,"COMP producer-local write credit differs from group credit");
        always @(posedge clk) if (rst_n) begin
            for (integer sb=0; sb<8; sb++) begin
                integer b;
                logic odd_sb, pe_hit, cp_hit, dm_hit;
                b = sb & 3;
                odd_sb = sb[2];
                pe_hit = pe_wv[4*g+b] && pe_wr[4*g+b] && (pe_wrow[b*14] == odd_sb);
                cp_hit = comp_write_here && comp_wv[b] && comp_wr[4*g+b] && (comp_wrow[b*14] == odd_sb);
                dm_hit = dma_wv[8*g+sb] && dma_wr[8*g+sb];
                if ((wv[8*g+sb] && wr[8*g+sb]) !== (pe_hit || cp_hit || dm_hit))
                    $fatal(1,"Grouped 8-sub-bank write credit differs from physical commit g=%0d sb=%0d", g, sb);
                if ((wv[8*g+sb] && wr[8*g+sb]) && (rv[4*g+b] && rr[4*g+b]) &&
                    ((rrow[14*(4*g+b)] == odd_sb) || (odd_sb && (g < 2) && grp_bank_rd_pair[b])) &&
                    (rrow[14*(4*g+b)+1 +: 13] == wsrow[13*(8*g+sb) +: 13]))
                    $fatal(1,"Same-cycle same-address R/W collision g=%0d sb=%0d srow=%0d!", g, sb, wsrow[13*(8*g+sb)+:13]);
            end
        end
`endif
    end

    // =========================================================================
    // Cleared on !rst_n or accepted task_start; latches ONCE on first error event.
    // =========================================================================
    wire [2:0] diag_finish_err = complete_valid & complete_ready & complete_error;
    reg        diag_axi_rerr;
    always @* begin
        diag_axi_rerr = 1'b0;
        for (integer p = 0; p < N_AXI_RD_PORTS; p = p + 1) begin
            if (rvalid[p] && rready[p] && ((rresp[2*p+:2] != 2'b00) || (rid[4*p+:4] != 4'd0)))
                diag_axi_rerr = 1'b1;
        end
    end
    wire       diag_axi_berr   = |{(bvalid[3] && bready[3] && ((bresp[7:6] != 2'b00) || (bid[15:12] != 4'd0))),
                                   (bvalid[2] && bready[2] && ((bresp[5:4] != 2'b00) || (bid[11:8]  != 4'd0))),
                                   (bvalid[1] && bready[1] && ((bresp[3:2] != 2'b00) || (bid[7:4]   != 4'd0))),
                                   (bvalid[0] && bready[0] && ((bresp[1:0] != 2'b00) || (bid[3:0]   != 4'd0)))};
    wire [7:0] diag_dma_flags  = {(op20_active && op20_done && op20_error) || (op22_active && ext_pano_done_valid && ext_pano_done_error),
                                  load_done && load_error,
                                  store_pipe_busy && store_pipe_done && store_pipe_error,
                                  store_done && store_error,
                                  indexed_done && indexed_error,
                                  diag_axi_rerr,
                                  diag_axi_berr,
                                  engine_fatal[2]};
    wire       diag_dma_err_any = |diag_dma_flags;
    // fatal halts, and task-level control errors (`done_valid && done_status!=0`) strictly while a task is
    // active/completing (`busy || done_valid`), with deterministic priority COMP(1) > PE(0) > DMA(2) > CTRL(3).
    wire       diag_task_err    = done_valid && (done_status != 16'd0);
    wire       diag_any_err     = (busy || done_valid) &&
                                  ((|diag_finish_err) || (|diag_bad_wait) || diag_dma_err_any || fatal || diag_task_err);
    wire [2:0] diag_engine_id   = diag_finish_err[1] ? 3'd1 :
                                  diag_finish_err[0] ? 3'd0 :
                                  (diag_finish_err[2] || diag_dma_err_any) ? 3'd2 : 3'd3;

    wire [3:0] diag_vpu_st      = (diag_finish_err[1] && use_vpu) ? vpu_status : 4'd0;
    wire [1:0] diag_pe_st       = (diag_finish_err[0] && use_morph_pe) ? morph_pe_status :
                                  diag_finish_err[0] ? pe_status : 2'd0;

    always @(posedge clk) begin
        if (!rst_n || task_start) begin
            first_err_diag <= 32'd0;
        end else if (!first_err_diag[31] && diag_any_err) begin
            first_err_diag <= {1'b1, diag_engine_id, diag_bad_wait, complete_error,
                               diag_vpu_st, diag_pe_st, diag_dma_flags, page_index[7:0]};
        end
    end
`ifndef SYNTHESIS
    wire op20_fire_dbg = launch_valid[2] && dma_op20 && op20_ready;
    wire op21_fire_dbg = launch_valid[1] && use_vpu && !op20_blocks_vpu && vpu_ready_raw;
    always @(posedge clk) if (rst_n) begin
        assert (!(op20_fire_dbg && op21_fire_dbg))
            else $fatal(1, "opennpu_core: simultaneous OP20 and OP21 admission!");
        if (task_start) begin
            assert (!busy && !done_valid && !op20_busy && !op22_busy && !op22_pend_lo && !op22_pend_hi &&
                    !vpu_busy && !store_pipe_busy && !fatal &&
                    (launch_valid == 3'b0) && (complete_valid == 3'b0) &&
                    (dma.state == 3'd0) && dma.wr_skid_all_empty && !dma.reader.busy &&
                    (dma.reader.fast_pipe.inflight_cmds == 3'd0) && !dma.reader.win_busy &&
                    (store.state == 2'd0) && !pf_head_valid &&
                    vpu_bridge.rd_all_empty && vpu_bridge.wr_empty &&
                    (sv == 16'd0) && (read_lease == 4'd0) && (write_lease == 4'd0) &&
                    (task_runner.control.issue.running == 3'b0))
                else $fatal(1, "opennpu_core: task_start asserted while non-quiescent!");
        end
    end
`endif

endmodule
