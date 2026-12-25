`timescale 1ns/1ps
module opennpu_vpu_8lane #(
    parameter integer ADDR_W       = 16,
    parameter integer IMEM_DEPTH   = 256,
    parameter integer ROWBUF_DEPTH = 512
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              task_start             = 1'b0, // clear PWL config & perf counters on accepted task_start
    // Micro-program IMEM write port
    input  wire              imem_wr_en,
    input  wire [7:0]        imem_wr_addr,
    input  wire [63:0]       imem_wr_data,
    // Control / status
    input  wire              start_valid,
    output wire              start_ready,
    input  wire [7:0]        start_pc,
    input  wire              cfg_override_dims      = 1'b0,
    input  wire              cfg_override_agu       = 1'b0,
    input  wire              cfg_override_scalars   = 1'b0,
    input  wire              cfg_bf16_in            = 1'b0,
    input  wire              cfg_bf16_out           = 1'b0,
    input  wire              cfg_in1_bcast_row      = 1'b0,
    input  wire              cfg_in2_bcast_row      = 1'b0,
    input  wire              cfg_use_inst_dtype     = 1'b0,
    input  wire              cfg_in1_use_out_stride = 1'b0,
    input  wire              cfg_in2_use_out_stride = 1'b0,
    input  wire              cfg_in1_u8_mask        = 1'b0,
    input  wire              cfg_i8_in              = 1'b0,
    input  wire              cfg_i8_out             = 1'b0,
    input  wire              cfg_allow_nonfinite    = 1'b0,
    input  wire [8:0]        cfg_seg_words          = 9'(IMEM_DEPTH),
    input  wire [15:0]       cfg_rows               = 16'd0,
    input  wire [15:0]       cfg_cols               = 16'd0,
    input  wire [ADDR_W-1:0] cfg_agu0_base          = {ADDR_W{1'b0}},
    input  wire [ADDR_W-1:0] cfg_agu1_base          = {ADDR_W{1'b0}},
    input  wire [ADDR_W-1:0] cfg_agu2_base          = {ADDR_W{1'b0}},
    input  wire [ADDR_W-1:0] cfg_agu3_base          = {ADDR_W{1'b0}},
    input  wire [15:0]       cfg_in_stride_w        = 16'd0,
    input  wire [15:0]       cfg_out_stride_w       = 16'd0,
    input  wire [31:0]       cfg_srf0               = 32'd0,
    input  wire [31:0]       cfg_srf1               = 32'd0,
    output wire              busy,
    output wire              done_valid,
    input  wire              done_ready,
    output reg               fault_error,
    // samples `nan_inf_sticky` into `done_status` when `done_valid == 1`. `ST_DRAIN` enforces `st_cnt == 0`
    // before transitioning to `ST_DONE`, guaranteeing every pushed store pops through `st_data_q[0]` and
    // latches `nan_inf_sticky` >= 1 cycle strictly prior to `done_valid` even under arbitrary write stalls.
    output reg               nan_inf_sticky,
    output reg  [31:0]       cycle_count,
    output reg  [31:0]       inst_count,
    output reg  [31:0]       dual_issue_count,
    output reg  [31:0]       lvt_dual_wb_count,
    output wire              math_fire,
    // External Dual-Read-Port 256-bit Main SRAM Vector Interface (Port A + Port B for VSTREAM II=1)
    output wire              mem_rd_valid,
    input  wire              mem_rd_ready,
    output wire              mem_rd_bf16,
    output wire              mem_rd_single_bank,
    output wire [ADDR_W-1:0] mem_rd_addr,
    input  wire              mem_rsp_valid,
    input  wire [255:0]      mem_rsp_data,
    output wire              mem_rd1_valid,
    input  wire              mem_rd1_ready,
    output wire              mem_rd1_single_bank,
    output wire [ADDR_W-1:0] mem_rd1_addr,
    input  wire              mem_rsp1_valid,
    input  wire [255:0]      mem_rsp1_data,
    output wire              mem_wr_valid,
    input  wire              mem_wr_ready,
    input  wire              mem_wr_drained,
    output wire [ADDR_W-1:0] mem_wr_addr,
    output wire [255:0]      mem_wr_data,
    output wire [31:0]       mem_wr_strb
);
    // -------------------------------------------------------------------------
    // Opcodes (6-bit)
    // -------------------------------------------------------------------------
    localparam [5:0]
        OP_NOP          = 6'd0,
        OP_HALT         = 6'd1,
        OP_LOOP_SET     = 6'd2,
        OP_LOOP_END     = 6'd3,
        OP_FENCE        = 6'd4,
        OP_ASET_BASE    = 6'd5,
        OP_ASET_STRIDE  = 6'd6,
        OP_VLD          = 6'd8,
        OP_VST          = 6'd9,
        OP_VRLD         = 6'd10,
        OP_VRST         = 6'd11,
        OP_VMUL         = 6'd16,
        OP_VADD         = 6'd17,
        OP_VFMA         = 6'd18,
        OP_VSFU         = 6'd20,
        OP_VACT         = 6'd21,
        OP_VPU_LOAD_PWL = 6'd22,
        OP_VMOV         = 6'd24,
        OP_VSWAP_NEG    = 6'd25,
        OP_VMAX_MIN     = 6'd26,
        OP_VMASK_CAUSAL = 6'd27,
        OP_VI2F         = 6'd28,
        OP_VF2I         = 6'd29,
        OP_VCHAIN_CFG   = 6'd30,
        OP_VCHAIN_RUN   = 6'd31,
        OP_VRED_CLR     = 6'd32,
        OP_VRED_SUM     = 6'd33,
        OP_VRED_MAX     = 6'd34,
        OP_VRED_GET_SUM = 6'd35,
        OP_VRED_GET_MAX = 6'd36,
        OP_SMOVI        = 6'd40,
        OP_SMUL         = 6'd41,
        OP_SADD         = 6'd42,
        OP_SSFU         = 6'd43,
        OP_SMAX         = 6'd44,
        OP_VEXT_S       = 6'd46;

    // -------------------------------------------------------------------------
    // Helpers (BF16 <-> FP32, FP32 compare, Dual-Issue Group Classifiers)
    // -------------------------------------------------------------------------
    function automatic is_mem_op(input [5:0] op);
        is_mem_op = (op == OP_VLD) || (op == OP_VST) || (op == OP_VRLD) || (op == OP_VRST);
    endfunction

    function automatic is_alu_op(input [5:0] op);
        is_alu_op = (op == OP_VMUL) || (op == OP_VADD) || (op == OP_VFMA) ||
                    (op == OP_VSFU) || (op == OP_VACT) ||
                    (op == OP_VMOV) || (op == OP_VSWAP_NEG) ||
                    (op == OP_VMAX_MIN) || (op == OP_VMASK_CAUSAL) ||
                    (op == OP_VI2F) || (op == OP_VF2I) ||
                    (op == OP_VRED_SUM) || (op == OP_VRED_MAX);
    endfunction

    function automatic [15:0] fp32_to_bf16_rne(input [31:0] v);
        reg rnd_up;
        begin
            if ((&v[30:23]) && (|v[22:0])) fp32_to_bf16_rne = 16'h7fc0;
            else begin
                // Bit-exact 16-bit RNE increment (replaces 32-bit ternary adder v + 7fff + v[16]!)
                rnd_up = v[15] && (v[16] || (|v[14:0]));
                fp32_to_bf16_rne = v[31:16] + {15'd0, rnd_up};
            end
        end
    endfunction

    function automatic [255:0] unpack_bf16_to_fp32(input [127:0] raw);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                unpack_bf16_to_fp32[32*l+:32] = {raw[16*l+:16], 16'd0};
        end
    endfunction

    function automatic [255:0] unpack_u8mask_to_fp32(input [63:0] b8);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                unpack_u8mask_to_fp32[32*l+:32] = (b8[8*l+:8] == 8'd0) ? 32'hff800000 : 32'h00000000;
        end
    endfunction

    function automatic [255:0] mask_i8_packed(input [63:0] b8, input [7:0] m);
        integer l;
        begin
            mask_i8_packed = 256'd0;
            for (l = 0; l < 8; l = l + 1)
                mask_i8_packed[8*l+:8] = m[l] ? b8[8*l+:8] : 8'd0;
        end
    endfunction

    function automatic [255:0] mask_vec_fp32(input [255:0] v, input [7:0] m, input [31:0] fill);
        integer l;
        begin
            for (l = 0; l < 8; l = l + 1)
                mask_vec_fp32[32*l+:32] = m[l] ? v[32*l+:32] : fill;
        end
    endfunction

    function automatic [255:0] pack_fp32_to_bf16_word(input [255:0] v);
        integer l;
        begin
            pack_fp32_to_bf16_word = 256'd0;
            for (l = 0; l < 8; l = l + 1)
                pack_fp32_to_bf16_word[16*l+:16] = fp32_to_bf16_rne(v[32*l+:32]);
        end
    endfunction

    function automatic [31:0] fp32_okey(input [31:0] b);
        fp32_okey = {~b[31], b[30:0] ^ {31{b[31]}}};
    endfunction

    function automatic [31:0] fp32_pick_mm(input [31:0] a, input [31:0] b, input is_min);
        reg a_nan, b_nan, a_gt;
        begin
            a_nan = (&a[30:23]) && (|a[22:0]);
            b_nan = (&b[30:23]) && (|b[22:0]);
            a_gt  = fp32_okey(a) > fp32_okey(b);
            if (a_nan)      fp32_pick_mm = b;
            else if (b_nan) fp32_pick_mm = a;
            else            fp32_pick_mm = (is_min ? !a_gt : a_gt) ? a : b;
        end
    endfunction

    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    localparam integer HALF_IMEM = IMEM_DEPTH / 2;
    localparam integer IMEM_AW   = $clog2(HALF_IMEM);
    localparam [7:0]   MAX_PC    = 8'(IMEM_DEPTH - 1);

    reg [63:0] imem_even [0:HALF_IMEM-1];
    reg [63:0] imem_odd  [0:HALF_IMEM-1];
    always @(posedge clk) begin
        if (imem_wr_en && !busy) begin
            if (!imem_wr_addr[0]) imem_even[imem_wr_addr[IMEM_AW:1]] <= imem_wr_data;
            else                  imem_odd[imem_wr_addr[IMEM_AW:1]]  <= imem_wr_data;
        end
`ifndef SYNTHESIS
        if (rst_n && imem_wr_en && busy)
            $fatal(1, "P1-2 violation: VPU IMEM write attempted while VPU busy!");
`endif
    end

    // -------------------------------------------------------------------------
    // Dual-Write-Port 4R2W LVT VRF (vrf_mem + vrf_alu + 16-bit vrf_lvt) & SRF
    //   - Port M (`vrf_mem_wr_*`): written ONLY by MEM writeback (VLD / VRLD)
    //   - Port A (`vrf_alu_wr_*`): written ONLY by ALU writeback (ADD / MUL / SFU / ACT / FAST)
    // -------------------------------------------------------------------------
    wire         vrf_mem_wr_en, vrf_alu_wr_en;
    wire [3:0]   vrf_mem_wr_addr, vrf_alu_wr_addr;
    wire [255:0] vrf_mem_wr_data, vrf_alu_wr_data;
    wire [3:0]   vrf_r0_addr, vrf_r1_addr, vrf_r2_addr, vrf_rm_addr;
    wire [255:0] vrf_mem_r0, vrf_mem_r1, vrf_mem_r2, vrf_mem_rm;
    wire [255:0] vrf_alu_r0, vrf_alu_r1, vrf_alu_r2, vrf_alu_rm;
    reg  [15:0]  vrf_written;
    reg  [15:0]  vrf_lvt; // 0 => newest in vrf_mem, 1 => newest in vrf_alu
    reg  [15:0]  vrf_is_int; // 1 => integer payload (VF2I/VLD.i8), excluded from FP NaN/Inf check
    reg  [15:0]  vrf_is_i8;  // 1 => packed 8xINT8 in low 64b (VLD.i8 / VF2I subop=1)

    // Flat 256-bit distributed RAMs (19x RAM32M16 = 152 LUTRAMs each vs 192 per 8x32b -> -320 LUTRAMs!)
    reg [255:0] vrf_mem_b0 [0:15];
    reg [255:0] vrf_mem_b1 [0:15];
    reg [255:0] vrf_mem_b2 [0:15];
    reg [255:0] vrf_mem_bm [0:15];
    reg [255:0] vrf_alu_b0 [0:15];
    reg [255:0] vrf_alu_b1 [0:15];
    reg [255:0] vrf_alu_b2 [0:15];
    reg [255:0] vrf_alu_bm [0:15];

    always @(posedge clk) begin
        if (vrf_mem_wr_en) begin
            vrf_mem_b0[vrf_mem_wr_addr] <= vrf_mem_wr_data;
            vrf_mem_b1[vrf_mem_wr_addr] <= vrf_mem_wr_data;
            vrf_mem_b2[vrf_mem_wr_addr] <= vrf_mem_wr_data;
            vrf_mem_bm[vrf_mem_wr_addr] <= vrf_mem_wr_data;
        end
        if (vrf_alu_wr_en) begin
            vrf_alu_b0[vrf_alu_wr_addr] <= vrf_alu_wr_data;
            vrf_alu_b1[vrf_alu_wr_addr] <= vrf_alu_wr_data;
            vrf_alu_b2[vrf_alu_wr_addr] <= vrf_alu_wr_data;
            vrf_alu_bm[vrf_alu_wr_addr] <= vrf_alu_wr_data;
        end
    end
    assign vrf_mem_r0 = vrf_mem_b0[vrf_r0_addr];
    assign vrf_mem_r1 = vrf_mem_b1[vrf_r1_addr];
    assign vrf_mem_r2 = vrf_mem_b2[vrf_r2_addr];
    assign vrf_mem_rm = vrf_mem_bm[vrf_rm_addr];

    assign vrf_alu_r0 = vrf_alu_b0[vrf_r0_addr];
    assign vrf_alu_r1 = vrf_alu_b1[vrf_r1_addr];
    assign vrf_alu_r2 = vrf_alu_b2[vrf_r2_addr];
    assign vrf_alu_rm = vrf_alu_bm[vrf_rm_addr];

    wire [255:0] vrf_r0_data = vrf_written[vrf_r0_addr] ? (vrf_lvt[vrf_r0_addr] ? vrf_alu_r0 : vrf_mem_r0) : 256'd0;
    wire [255:0] vrf_r1_data = vrf_written[vrf_r1_addr] ? (vrf_lvt[vrf_r1_addr] ? vrf_alu_r1 : vrf_mem_r1) : 256'd0;
    wire [255:0] vrf_r2_data = vrf_written[vrf_r2_addr] ? (vrf_lvt[vrf_r2_addr] ? vrf_alu_r2 : vrf_mem_r2) : 256'd0;
    wire [255:0] vrf_rm_data = vrf_written[vrf_rm_addr] ? (vrf_lvt[vrf_rm_addr] ? vrf_alu_rm : vrf_mem_rm) : 256'd0;

    reg [31:0] srf [0:15];

    // -------------------------------------------------------------------------
    // Private On-Chip Row Buffer (512 x 256-bit = 4 RAMB36 simple dual-port)
    // -------------------------------------------------------------------------
    wire         rb_wr_en;
    wire [8:0]   rb_wr_addr;
    wire [255:0] rb_wr_data;
    wire         rb_rd_en;
    wire [8:0]   rb_rd_addr;
    reg  [255:0] rb_rd_q;

    for (genvar b = 0; b < 4; b = b + 1) begin : rowbuf_bram
        reg [63:0] mem [0:ROWBUF_DEPTH-1];
        always @(posedge clk) begin
            if (rb_wr_en) mem[rb_wr_addr] <= rb_wr_data[64*b+:64];
            if (rb_rd_en) rb_rd_q[64*b+:64] <= mem[rb_rd_addr];
        end
    end

    // -------------------------------------------------------------------------
    // Sequencer State, 2-Wide Instruction Buffer, Loops, 8x AGUs, Scoreboard
    // -------------------------------------------------------------------------
    localparam [1:0] ST_IDLE = 2'd0, ST_RUN = 2'd1, ST_DRAIN = 2'd2, ST_DONE = 2'd3;
    reg  [1:0]  state;
    reg  [7:0]  pc;
    reg  [7:0]  r_seg_start;
    reg  [8:0]  r_seg_end;
    reg         ir0_valid, ir1_valid;
    reg  [63:0] ir0_word,  ir1_word;

    reg  [15:0] loop_cnt   [0:1];
    reg  [15:0] loop_idx   [0:1];
    reg  [7:0]  loop_start [0:1];
    reg  [1:0]  loop_not_last;
    reg  [1:0]  loop1_unroll_sh;
    reg  [12:0] red_sum_vec_idx;
    reg  [12:0] red_max_vec_idx;
    reg         red_sum_sat;
    reg         red_max_sat;
    reg  [7:0]  red_sum_mask_r;
    reg  [7:0]  red_max_mask_r;
    reg         red_s0_valid;
    reg         red_s0_is_max;
    reg         red_s0_is_sq;
    reg  [255:0] red_s0_vec;
    reg  [15:0] red_s0_base_idx;

    // 8 independent 2D strided AGUs + pre-registered col_w, OOB/tail flags, and INT8 half-word toggles
    reg  [ADDR_W-1:0] agu_outer    [0:7];
    reg  [ADDR_W-1:0] agu_cur      [0:7];
    reg  [ADDR_W-1:0] agu_col_w    [0:7];
    reg  [7:0]        agu_half8;
    reg  [7:0]        agu_oob_fp32;
    reg  [7:0]        agu_le4_fp32;
    reg  [7:0]        agu_oob_bf16;
    reg  [7:0]        agu_oob_u8lo;
    reg  [7:0]        agu_oob_u8hi;
    reg  [15:0]       agu_istride  [0:7];
    reg  [15:0]       agu_ostride  [0:7];
    reg  [3:0]        agu_ost_bad_bf16;
    reg  [3:0]        agu_ost_bad_fp32;
    wire [7:0]        agu_clean_w;
    for (genvar ga = 0; ga < 8; ga = ga + 1) begin : agu_clean_gen
        assign agu_clean_w[ga] = (agu_cur[ga] == agu_outer[ga]) && (agu_col_w[ga] == {ADDR_W{1'b0}});
    end

    // Single-subtractor tail mask (replaces 4x 8-lane 16-bit add+cmp loops -> ~-1,000 LUTs!)
    function automatic [ADDR_W-1:0] agu_add_sat(input [ADDR_W-1:0] a, input [ADDR_W-1:0] b);
        reg [ADDR_W:0] sum;
        begin
            sum = {1'b0, a} + {1'b0, b};
            agu_add_sat = ((a == {ADDR_W{1'b1}}) || sum[ADDR_W]) ? {ADDR_W{1'b1}} : sum[ADDR_W-1:0];
        end
    endfunction

    // (FP32 = 4*col_w handles BOTH even & odd word offsets; BF16 = 8*col_w; I8 = 16*col_w + 8*half8; saturates >=65536 -> 16'hFFFF!)
    function automatic [15:0] tail_ebase_sat(
        input [15:0] col_w, input is_8b, input is_bf16, input half8
    );
        reg [19:0] full_ebase;
        begin
            if (is_8b)        full_ebase = {col_w, half8, 3'b000};
            else if (is_bf16) full_ebase = {1'b0, col_w, 3'b000};
            else              full_ebase = {2'b00, col_w, 2'b00};
            tail_ebase_sat = (|full_ebase[19:16]) ? 16'hFFFF : full_ebase[15:0];
        end
    endfunction

    function automatic [7:0] calc_rem_mask(input [15:0] ebase, input [15:0] cols, input en);
        reg [16:0] diff;
        begin
            diff = {1'b0, cols} - {1'b0, ebase};
            if (!en)              calc_rem_mask = 8'hff;
            else if (diff[16])    calc_rem_mask = 8'h00;
            else if (|diff[15:3]) calc_rem_mask = 8'hff;
            else case (diff[2:0])
                3'd0: calc_rem_mask = 8'h00;
                3'd1: calc_rem_mask = 8'h01;
                3'd2: calc_rem_mask = 8'h03;
                3'd3: calc_rem_mask = 8'h07;
                3'd4: calc_rem_mask = 8'h0f;
                3'd5: calc_rem_mask = 8'h1f;
                3'd6: calc_rem_mask = 8'h3f;
                3'd7: calc_rem_mask = 8'h7f;
            endcase
        end
    endfunction

    function automatic [7:0] calc_red_mask(input [12:0] vidx, input [15:0] cols, input ov_dims);
        calc_red_mask = calc_rem_mask({vidx, 3'b000}, cols, ov_dims);
    endfunction

    // Latched OP21 parameter overrides
    reg               r_cfg_override_dims;
    reg               r_cfg_override_agu;
    reg               r_cfg_override_scalars;
    reg               r_cfg_bf16_in;
    reg               r_cfg_bf16_out;
    reg               r_cfg_in1_bcast;
    reg               r_cfg_in2_bcast;
    reg               r_cfg_use_inst_dtype;
    reg               r_cfg_in1_use_out_st;
    reg               r_cfg_in2_use_out_st;
    reg               r_cfg_in1_u8_mask;
    reg               r_cfg_allow_nonfinite;
    reg  [15:0]       r_cfg_rows;
    reg  [15:0]       r_cfg_cols;
    reg  [15:0]       r_fp32_row_w;
    reg  [15:0]       r_bf16_row_w;
    // The FP32 and BF16 row widths are already two of the five word thresholds.
    reg  [14:0]       r_le4_fp32_w, r_oob_u8lo_w, r_oob_u8hi_w;
    reg  [ADDR_W-1:0] r_cfg_agu_base [0:3];
    reg  [15:0]       r_cfg_in_ostride;
    reg  [15:0]       r_cfg_out_ostride;
    reg  [31:0]       r_cfg_srf0;
    reg  [31:0]       r_cfg_srf1;

    // H2: Fix 17-bit wrap on cols=65535 (slice [16:4]/[16:3]/[16:2], never drop bit 16!) + i8_in/i8_out auto-stride
    wire [16:0] packed_in_num    = cfg_i8_in   ? ({1'b0, cfg_cols} + 17'd15) :
                                   cfg_bf16_in ? ({1'b0, cfg_cols} + 17'd7)  : ({1'b0, cfg_cols} + 17'd3);
    wire [16:0] packed_out_num   = cfg_i8_out  ? ({1'b0, cfg_cols} + 17'd15) :
                                   cfg_bf16_out? ({1'b0, cfg_cols} + 17'd7)  : ({1'b0, cfg_cols} + 17'd3);
    wire [16:0] fp32_row_num     = {1'b0, cfg_cols} + 17'd3;
    wire [16:0] bf16_row_num     = {1'b0, cfg_cols} + 17'd7;
    wire [16:0] u8_row_num       = {1'b0, cfg_cols} + 17'd15;
    // max(ceil(C / 4) - 1, 0) = max(C - 1, 0) >> 2.
    wire [16:0] last_col         = (cfg_cols == 16'd0) ? 17'd0 : {1'b0, cfg_cols} - 17'd1;
    wire [15:0] fp32_row_w_init  = {1'b0, fp32_row_num[16:2]};
    wire [15:0] bf16_row_w_init  = {2'd0, bf16_row_num[16:3]};
    wire [15:0] packed_in_w      = cfg_i8_in   ? {3'd0, packed_in_num[16:4]}  :
                                   cfg_bf16_in ? {2'd0, packed_in_num[16:3]}  : {1'd0, packed_in_num[16:2]};
    wire [15:0] packed_out_w     = cfg_i8_out  ? {3'd0, packed_out_num[16:4]} :
                                   cfg_bf16_out? {2'd0, packed_out_num[16:3]} : {1'd0, packed_out_num[16:2]};
    wire [15:0] init_in_ostride  = (cfg_in_stride_w  != 16'd0) ? cfg_in_stride_w  : packed_in_w;
    wire [15:0] init_out_ostride = (cfg_out_stride_w != 16'd0) ? cfg_out_stride_w : packed_out_w;
    wire [15:0] init_u8m_ostride = {4'd0, cfg_srf1[15:4]};
    wire [15:0] init_ost0_w      = init_in_ostride;
    wire [15:0] init_ost1_w      = cfg_in1_bcast_row ? 16'd0 :
                                   cfg_in1_u8_mask ? init_u8m_ostride :
                                   cfg_in1_use_out_stride ? init_out_ostride : init_in_ostride;
    wire [15:0] init_ost2_w      = cfg_in2_bcast_row ? 16'd0 :
                                   cfg_in2_use_out_stride ? init_out_ostride : init_in_ostride;
    wire [15:0] init_ost3_w      = init_out_ostride;
    // Proven equivalent to (agu_ostride != 0) && (agu_ostride < row_w) for all 16-bit cols in [0, 65535]:
    //   ceil(C/16) < ceil(C/8) iff C > 8; ceil(C/16) < ceil(C/4) and ceil(C/8) < ceil(C/4) iff C > 4.
    wire        init_in_bad_bf16  = (cfg_in_stride_w  != 16'd0) ? (cfg_in_stride_w  < bf16_row_w_init) : (cfg_i8_in  && (cfg_cols > 16'd8));
    wire        init_out_bad_bf16 = (cfg_out_stride_w != 16'd0) ? (cfg_out_stride_w < bf16_row_w_init) : (cfg_i8_out && (cfg_cols > 16'd8));
    wire        init_u8m_bad_bf16 = (init_u8m_ostride != 16'd0) && (init_u8m_ostride < bf16_row_w_init);
    wire        init_in_bad_fp32  = (cfg_in_stride_w  != 16'd0) ? (cfg_in_stride_w  < fp32_row_w_init) : ((cfg_i8_in  || cfg_bf16_in)  && (cfg_cols > 16'd4));
    wire        init_out_bad_fp32 = (cfg_out_stride_w != 16'd0) ? (cfg_out_stride_w < fp32_row_w_init) : ((cfg_i8_out || cfg_bf16_out) && (cfg_cols > 16'd4));
    wire        init_u8m_bad_fp32 = (init_u8m_ostride != 16'd0) && (init_u8m_ostride < fp32_row_w_init);

    // Scoreboard & 8-deep VLD queue
    reg  [15:0] v_busy;
    reg  [15:0] s_busy;
    reg  [3:0]  mem_rd_cnt;
    reg  [2:0]  mem_rd_head, mem_rd_tail;
    reg  [3:0]  mem_rd_dst_q  [0:7];
    reg         mem_rd_bf16_q [0:7];
    reg         mem_rd_u8m_q  [0:7];
    reg         mem_rd_i8_q   [0:7];
    reg         mem_rd_u8hi_q [0:7];
    reg  [7:0]  mem_rd_mask_q [0:7];
    wire        mem_rd_pending  = (mem_rd_cnt != 4'd0);
    wire        mem_rd_full     = (mem_rd_cnt == 4'd8);
    wire [3:0]  mem_rd_dst      = mem_rd_dst_q[mem_rd_head];
    wire        mem_rd_rsp_bf16 = mem_rd_bf16_q[mem_rd_head];
    wire        mem_rd_rsp_u8m  = mem_rd_u8m_q[mem_rd_head];
    wire        mem_rd_rsp_i8   = mem_rd_i8_q[mem_rd_head];
    wire        mem_rd_rsp_u8hi = mem_rd_u8hi_q[mem_rd_head];
    wire [7:0]  mem_rd_rsp_mask = mem_rd_mask_q[mem_rd_head];
    reg         rb_rd_pending;
    reg  [3:0]  rb_rd_dst;
    reg         red_get_sum_pending;
    reg  [3:0]  red_get_sum_dst;
    reg         red_get_max_pending;
    reg  [3:0]  red_get_max_dst;
    reg  [3:0]  red_get_argmax_dst;
    reg         red_get_argmax_en;

    // Output store 2-entry shift-skid (PURE FF `st_accept` breaks 14-level `wr_ready` path!)
    reg  [1:0]        st_cnt;
    reg  [ADDR_W-1:0] st_addr_q [0:1];
    reg  [255:0]      st_data_q [0:1];
    reg  [31:0]       st_strb_q [0:1];
    reg  [1:0]        st_is_int_q, st_is_bf16_q, st_is_16b_q;
    wire              st_valid  = (st_cnt != 2'd0);
    wire              st_accept = (st_cnt < 2'd2);
    assign mem_wr_valid = rst_n && st_valid;
    assign mem_wr_addr  = st_addr_q[0];
    // Retain FP32 until the registered skid head. The format tag
    // travels with each entry, including simultaneous pop and push.
    assign mem_wr_data  = st_is_bf16_q[0] ? pack_fp32_to_bf16_word(st_data_q[0]) : st_data_q[0];
    assign mem_wr_strb  = st_strb_q[0];

    // -------------------------------------------------------------------------
    // 2-Wide Static Pipe Routing (ZERO dependence on can_issue or mem_rd_ready!)
    //   - If ir0 is MEM: mem_word = ir0_word, alu_word = ir1_word
    //   - Otherwise:     alu_word = ir0_word, mem_word = ir1_word
    // -------------------------------------------------------------------------
    wire [5:0] dec0_op = ir0_word[63:58];
    wire [5:0] dec1_op = ir1_word[63:58];
    // W3.1-S2. Move static slot routing and unit selects to the IR fill
    // edge. Dynamic scoreboard, AGU positions, and readiness stay live.
    typedef struct packed {
        logic [63:0] mw, aw;
        logic mem0, mem1, alu0, alu1, fold_pair;
        logic vld, vst, vrld, vrst;
        logic vmul, vadd, vfma, smul, sadd;
        logic [7:0] agu_oh;
        logic [9:0] step;
        logic [20:0] r1;
        logic [3:0] rm;
    } issue_decode_t;
    issue_decode_t id_q;
    wire is_mem0 = id_q.mem0;
    wire is_mem1 = id_q.mem1;
    wire is_alu0 = id_q.alu0;
    wire is_alu1 = id_q.alu1;
    wire [63:0] mem_word = id_q.mw;
    wire [63:0] alu_word = id_q.aw;

    // MEM Pipe decoded fields
    wire [5:0]  mem_op    = mem_word[63:58];
    wire [3:0]  mem_rd    = mem_word[57:54];
    wire [3:0]  mem_rs0   = mem_word[53:50];
    wire [3:0]  mem_rs1   = mem_word[49:46];
    wire [7:0]  mem_flags = mem_word[41:34];
    wire [31:0] mem_imm   = mem_word[31:0];
    wire        mem_bf16  = mem_flags[4];
    wire [2:0]  mem_subop = mem_flags[7:5];

    // ALU/CTRL/SCALAR Pipe decoded fields
    wire [5:0]  alu_op    = alu_word[63:58];
    wire [3:0]  alu_rd    = alu_word[57:54];
    wire [3:0]  alu_rs0   = alu_word[53:50];
    wire [3:0]  alu_rs1   = alu_word[49:46];
    wire [3:0]  alu_rs2   = alu_word[45:42];
    wire [7:0]  alu_flags = alu_word[41:34];
    wire [31:0] alu_imm   = alu_word[31:0];
    wire        alu_rs1_s = alu_flags[0];
    wire        alu_rs2_s = alu_flags[1];
    wire        alu_neg1  = alu_flags[2];
    wire        alu_neg2  = alu_flags[3];
    wire [2:0]  alu_subop = alu_flags[7:5];

    // S3-B Cut B1b (0-cycle drift): Pre-decoded & fanout-replicated VRF read port M address
    // computed on exact same load edge as ir0_word/ir1_word from incoming fetch_w0/fetch_w1!
    (* max_fanout = 64 *) wire [3:0] vrf_rm_addr_q = id_q.rm;
    // A scoreboard stall may still let an older scalar writeback arrive.
    wire [15:0] srf_r1_sel_q = id_q.r1[15:0];
    wire [3:0] vrf_r1_addr_q = id_q.r1[19:16];
    (* max_fanout = 64 *) wire op1_scalar_q = id_q.r1[20];
    // Keep the scalar data live across stalls. Each six-input LUT
    // can select three one-hot sources before the final six-way OR.
    wire [31:0] r1_term [0:15];
    wire [31:0] r1_part [0:4];
    for (genvar r = 0; r < 16; r++)
        assign r1_term[r] = {32{srf_r1_sel_q[r]}} & srf[r];
    for (genvar t = 0; t < 5; t++)
        assign r1_part[t] = r1_term[3*t] | r1_term[3*t+1] | r1_term[3*t+2];
    wire [31:0] srf_r1_data = r1_part[0] | r1_part[1] | r1_part[2] |
                              r1_part[3] | r1_part[4] | r1_term[15];

    assign vrf_r0_addr = alu_rs0;
    assign vrf_r1_addr = vrf_r1_addr_q;
    assign vrf_r2_addr = alu_rs2;
    assign vrf_rm_addr = vrf_rm_addr_q;

    // Operand assembly for ALU pipe (with scalar broadcast & sign flip)
    wire [255:0] op0_vec = vrf_r0_data;
    wire [255:0] op1_raw = op1_scalar_q ? {8{srf_r1_data}} : vrf_r1_data;
    wire [255:0] op2_raw = alu_rs2_s ? {8{srf[alu_rs2]}} : vrf_r2_data;
    reg  [255:0] op1_vec, op2_vec;
    always @* begin
        for (integer l = 0; l < 8; l = l + 1) begin
            op1_vec[32*l+:32] = {op1_raw[32*l+31] ^ alu_neg1, op1_raw[32*l+:31]};
            op2_vec[32*l+:32] = {op2_raw[32*l+31] ^ alu_neg2, op2_raw[32*l+:31]};
        end
    end
    wire [255:0] mem_st_vec = vrf_rm_data;

    // -------------------------------------------------------------------------
    // VSTREAM II=1 Chaining Engine Interconnect Wires
    // -------------------------------------------------------------------------
    reg sm_exp,sm_norm,sm_parity,sm_eqv,sm_ev,sm_written;
    reg [15:0] sm_rows_done;
    reg [255:0] sm_evec,sm_eq;
    reg [31:0] sm_inv;
    reg [ADDR_W-1:0] sm_dst,sm_wr_cur;
    reg [7:0] sm_tail;
    reg [8:0] sm_we,sm_rm,sm_wo;
    wire [8:0] sm_count = {r_cfg_cols[11:3]} + {8'd0,|r_cfg_cols[2:0]};
    wire vs_only_active;
    wire sm_busy = sm_exp || sm_norm;
    wire              vstream_active, vstream_done, vs_run_stride_fault, vstream_math_fire, vstream_vec_retire;
    wire              vs_wb_reset_agu, vs_wb_s0_en, vs_wb_s1_en, vs_wb_s2_en, vs_wb_dst_en;
    wire [2:0]        vs_wb_s0_agu, vs_wb_s1_agu, vs_wb_s2_agu, vs_wb_dst_agu;
    wire [ADDR_W-1:0] vs_wb_s0_cur, vs_wb_s0_colw, vs_wb_s1_cur, vs_wb_s1_colw;
    wire [ADDR_W-1:0] vs_wb_s2_cur, vs_wb_s2_colw, vs_wb_dst_cur, vs_wb_dst_colw;
    wire              vs_wb_s0_half8, vs_wb_s1_half8, vs_wb_s2_half8, vs_wb_dst_half8;
    wire              vs_rd0_valid, vs_rd0_bf16, vs_rd0_single;
    wire [ADDR_W-1:0] vs_rd0_addr;
    wire              vs_rsp0_meta_bf16, vs_rsp0_meta_i8, vs_rsp0_meta_hi8;
    wire [7:0]        vs_rsp0_meta_mask;
    wire              vs_rd1_valid, vs_rd1_single;
    wire [ADDR_W-1:0] vs_rd1_addr;
    wire              vs_st_push, vs_st_is_bf16, vs_st_is_int;
    wire [ADDR_W-1:0] vs_st_addr;
    wire [255:0]      vs_st_data;
    wire [31:0]       vs_st_strb;
    wire              vs_rb_rd_en, vs_rb_wr_en;
    wire [8:0]        vs_rb_rd_addr, vs_rb_wr_addr;
    wire [255:0]      vs_rb_wr_data;
    wire [7:0]        vs_rb_wr_mask;
    wire              vs_red_push, vs_red_is_max, vs_red_is_sq;
    wire [255:0]      vs_red_vec;
    wire [7:0]        vs_red_mask;
    wire [255:0]      vs_mm_a, vs_mm_b;
    wire              vs_mm_is_min;
    wire [255:0]      shared_mm_out;
    wire [255:0]      vs_shared_alu_od;
    wire              vs_mul0_iv, vs_mul0_orr;
    wire [255:0]      vs_mul0_a, vs_mul0_b;
    wire              vs_add_iv, vs_add_orr;
    wire [255:0]      vs_add_a, vs_add_b;
    wire              vs_sfu_iv, vs_sfu_orr;
    wire [2:0]        vs_sfu_op;
    wire [255:0]      vs_sfu_in;
    wire              vs_act_iv, vs_act_orr;
    wire [2:0]        vs_act_mode;
    wire [255:0]      vs_act_in;
    wire              vs_cvt_iv, vs_cvt_is_f2i, vs_cvt_orr;
    wire [2:0]        vs_cvt_subop;
    wire [255:0]      vs_cvt_in;

    // -------------------------------------------------------------------------
    // Execution Unit 0: Shared 8-Lane FP32 MUL (pipe4, 4c) -> ADD (fast6, 6c, 0 DSP!) / FMA (10c)
    // -------------------------------------------------------------------------
    wire [7:0]   mul_ir, mul_ov;
    wire [255:0] mul_od;
    reg          mul_sb_v   [0:3];
    reg          mul_sb_fma [0:3];
    reg          mul_sb_sc  [0:3];
    reg  [3:0]   mul_sb_rd  [0:3];
    reg  [255:0] mul_sb_op2 [0:3];

    wire         mul_out_is_fma = mul_sb_fma[3];
    wire         mul_out_is_sc  = mul_sb_sc[3];
    wire [3:0]   mul_out_rd     = mul_sb_rd[3];
    wire [255:0] mul_out_op2    = mul_sb_op2[3];

    wire [7:0]   add_ir, add_ov;
    wire [255:0] add_od;
    reg  [5:0]   add_sb_v;
    reg          add_sb_sc [0:5];
    reg  [3:0]   add_sb_rd [0:5];

    wire fma_to_add_valid = !vstream_active && mul_ov[0] && mul_out_is_fma;
    wire mul_wb_valid     = !vstream_active && mul_ov[0] && !mul_out_is_fma;
    wire mul_wb_ready;
    wire norm_mul_orr     = mul_out_is_fma ? add_ir[0] : mul_wb_ready;

    wire issue_mul_vec, issue_mul_sc, issue_fma_vec;
    wire norm_mul_iv  = issue_mul_vec || issue_mul_sc || issue_fma_vec;
    wire alu_is_smul  = (alu_op == OP_SMUL);
    wire [255:0] norm_mul_b = {op1_vec[255:32], alu_is_smul ? srf_r1_data : op1_vec[31:0]};

    // vs_mul0_a already folds op0_vec when !vstream_active (4:1 LUT6 in u_vstream); only lane 0 overrides for OP_SMUL!
    wire         mul_in_valid  = sm_busy ? sm_eqv : (vstream_active ? vs_mul0_iv  : norm_mul_iv);
    wire [255:0] mul_in_a      = sm_busy ? sm_eq : ({vs_mul0_a[255:32], (!vstream_active && alu_is_smul) ? srf[alu_rs0] : vs_mul0_a[31:0]});
    wire [255:0] mul_in_b      = sm_busy ? {8{sm_inv}} : (vstream_active ? vs_mul0_b   : norm_mul_b);
    wire         mul_out_ready = sm_busy ? st_accept : (vstream_active ? vs_mul0_orr : norm_mul_orr);

    for (genvar l = 0; l < 8; l = l + 1) begin : u_mul8
        opennpu_fp32_mul_pipe4 u_m (
            .clk, .rst_n,
            .in_valid(mul_in_valid), .in_ready(mul_ir[l]),
            .in_a(mul_in_a[32*l+:32]), .in_b(mul_in_b[32*l+:32]),
            .out_valid(mul_ov[l]), .out_ready(mul_out_ready), .out_data(mul_od[32*l+:32])
        );
    end

    wire mul_adv3 = !mul_sb_v[3] || norm_mul_orr;
    wire mul_adv2 = !mul_sb_v[2] || mul_adv3;
    wire mul_adv1 = !mul_sb_v[1] || mul_adv2;
    wire mul_adv0 = !mul_sb_v[0] || mul_adv1;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (integer i = 0; i < 4; i = i + 1) begin
                mul_sb_v[i] <= 1'b0; mul_sb_fma[i] <= 1'b0; mul_sb_sc[i] <= 1'b0;
                mul_sb_rd[i] <= 4'd0;
            end
        end else if (!vstream_active) begin
            if (mul_adv3) begin
                mul_sb_v[3] <= mul_sb_v[2];
                if (mul_sb_v[2]) begin
                    mul_sb_fma[3] <= mul_sb_fma[2]; mul_sb_sc[3] <= mul_sb_sc[2];
                    mul_sb_rd[3]  <= mul_sb_rd[2];  mul_sb_op2[3] <= mul_sb_op2[2];
                end
            end
            if (mul_adv2) begin
                mul_sb_v[2] <= mul_sb_v[1];
                if (mul_sb_v[1]) begin
                    mul_sb_fma[2] <= mul_sb_fma[1]; mul_sb_sc[2] <= mul_sb_sc[1];
                    mul_sb_rd[2]  <= mul_sb_rd[1];  mul_sb_op2[2] <= mul_sb_op2[1];
                end
            end
            if (mul_adv1) begin
                mul_sb_v[1] <= mul_sb_v[0];
                if (mul_sb_v[0]) begin
                    mul_sb_fma[1] <= mul_sb_fma[0]; mul_sb_sc[1] <= mul_sb_sc[0];
                    mul_sb_rd[1]  <= mul_sb_rd[0];  mul_sb_op2[1] <= mul_sb_op2[0];
                end
            end
            if (mul_adv0) begin
                mul_sb_v[0] <= norm_mul_iv && mul_ir[0];
                if (norm_mul_iv && mul_ir[0]) begin
                    mul_sb_fma[0] <= issue_fma_vec;
                    mul_sb_sc[0]  <= issue_mul_sc;
                    mul_sb_rd[0]  <= alu_rd;
                end
                // Payload is consumed only for a valid FMA. Stage 0
                // can refresh a bubble without issue_dual on 256 CEs.
                if (id_q.vfma) mul_sb_op2[0] <= op2_vec;
            end
        end
    end

    wire issue_add_vec, issue_add_sc;
    wire norm_add_iv  = fma_to_add_valid || issue_add_vec || issue_add_sc;
    wire alu_is_sadd  = (alu_op == OP_SADD);
    wire [255:0] norm_add_a = fma_to_add_valid ? mul_od :
                              alu_is_sadd      ? {224'd0, srf[alu_rs0]} : op0_vec;
    wire [255:0] norm_add_b = fma_to_add_valid ? mul_out_op2 :
                              alu_is_sadd      ? {224'd0, {srf_r1_data[31] ^ alu_neg1, srf_r1_data[30:0]}} : op1_vec;
    wire add_wb_ready;

    wire         add_in_valid  = vstream_active ? vs_add_iv  : norm_add_iv;
    wire [255:0] add_in_a      = vstream_active ? vs_add_a   : norm_add_a;
    wire [255:0] add_in_b      = vstream_active ? vs_add_b   : norm_add_b;
    // (reset and DRAIN both clear them). Thus vs_add_orr is already 1 in
    // normal mode. Avoid sending the stream FSM through ADD->MUL readiness.
    wire         add_out_ready = vs_add_orr;
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && !vstream_active)
        assert (vs_add_orr) else $fatal(1, "Nonempty stream skid in normal ADD mode");
`endif

    // Swap u_add8 to 0-DSP >=330 MHz opennpu_fp32_add_fast6 (frees 16 DSP -> reinvested in VSTREAM u_mul8_b!)
    for (genvar l = 0; l < 8; l = l + 1) begin : u_add8
        opennpu_fp32_add_fast6 u_a (
            .clk, .rst_n,
            .in_valid(add_in_valid), .in_ready(add_ir[l]),
            .in_a(add_in_a[32*l+:32]), .in_b(add_in_b[32*l+:32]),
            .out_valid(add_ov[l]), .out_ready(add_out_ready), .out_data(add_od[32*l+:32])
        );
    end

    wire [5:0] add_adv;
    assign add_adv[5] = !add_sb_v[5] || add_wb_ready;
    assign add_adv[4] = !add_sb_v[4] || add_adv[5];
    assign add_adv[3] = !add_sb_v[3] || add_adv[4];
    assign add_adv[2] = !add_sb_v[2] || add_adv[3];
    assign add_adv[1] = !add_sb_v[1] || add_adv[2];
    assign add_adv[0] = !add_sb_v[0] || add_adv[1];
    always @(posedge clk) begin
        if (!rst_n) begin
            for (integer i = 0; i < 6; i = i + 1) begin
                add_sb_v[i] <= 1'b0; add_sb_sc[i] <= 1'b0; add_sb_rd[i] <= 4'd0;
            end
        end else if (!vstream_active) begin
            for (integer i = 5; i >= 1; i = i - 1) begin
                if (add_adv[i]) begin
                    add_sb_v[i] <= add_sb_v[i-1];
                    if (add_sb_v[i-1]) begin
                        add_sb_sc[i] <= add_sb_sc[i-1];
                        add_sb_rd[i] <= add_sb_rd[i-1];
                    end
                end
            end
            if (add_adv[0]) begin
                add_sb_v[0] <= norm_add_iv && add_ir[0];
                if (norm_add_iv && add_ir[0]) begin
                    add_sb_sc[0] <= fma_to_add_valid ? 1'b0 : issue_add_sc;
                    add_sb_rd[0] <= fma_to_add_valid ? mul_out_rd : alu_rd;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Execution Unit 1: Shared 8-Lane BRAM SFU + ACT8 (+ 64-Entry PWL LUT) + CVT8
    // -------------------------------------------------------------------------
    wire         sfu_ir, sfu_ov, sfu_busy;
    wire [255:0] sfu_od;
    wire [4:0]   sfu_otag;
    wire         issue_sfu_vec, issue_sfu_sc;
    wire         sfu_wb_ready;
    wire         norm_sfu_iv  = issue_sfu_vec || issue_sfu_sc;
    wire         alu_is_ssfu  = (alu_op == OP_SSFU);
    wire [4:0]   sfu_in_tag   = {alu_is_ssfu, alu_rd};

    // vs_sfu_in already folds op0_vec when !vstream_active; only lane 0 overrides for OP_SSFU!
    wire         sfu_in_valid  = vstream_active ? vs_sfu_iv  : norm_sfu_iv;
    wire [2:0]   sfu_in_op     = vstream_active ? vs_sfu_op  : alu_subop;
    wire [255:0] sfu_in_data   = {vs_sfu_in[255:32], (!vstream_active && alu_is_ssfu) ? srf[alu_rs0] : vs_sfu_in[31:0]};
    wire         sfu_out_ready = vstream_active ? vs_sfu_orr : sfu_wb_ready;

    opennpu_vpu_sfu8_bram #(.TAG_W(5)) u_sfu8 (
        .clk, .rst_n,
        .in_valid(sfu_in_valid), .in_ready(sfu_ir),
        .in_op(sfu_in_op), .in_data(sfu_in_data), .in_tag(sfu_in_tag),
        .out_valid(sfu_ov), .out_ready(sfu_out_ready),
        .out_data(sfu_od), .out_tag(sfu_otag), .busy(sfu_busy)
    );

    // Mode 6 Programmable 64-Entry PWL LUT Config & 8-Cycle VRF Bulk Loader (`OP_VPU_LOAD_PWL = 6'd22`)
    // Registered PWL write port (`pwl_wr_*_q`) guarantees ZERO combinational loops and clean FF->BRAM timing!
    reg  [7:0]   r_pwl_dom_exp;
    reg  [3:0]   r_pwl_out_sh;
    reg  [1:0]   r_pwl_lo_mode, r_pwl_hi_mode;
    reg  [31:0]  r_pwl_lo_val, r_pwl_hi_val;
    reg          pwl_ld_active;
    reg  [2:0]   pwl_ld_cnt, pwl_ld_grp;
    reg  [255:0] pwl_ld_vec;
    reg          pwl_wr_en_q;
    reg  [5:0]   pwl_wr_addr_q;
    reg  [33:0]  pwl_wr_data_q;
    wire         pwl_busy      = pwl_ld_active || pwl_wr_en_q;
    wire         pwl_imm_fire;
    wire         pwl_wr_en_w   = pwl_ld_active || pwl_imm_fire;
    wire [5:0]   pwl_wr_addr_w = pwl_ld_active ? {pwl_ld_grp, pwl_ld_cnt} : {alu_rs0[1:0], alu_rd};
    wire [33:0]  pwl_wr_data_w = pwl_ld_active
                                 ? {{2{pwl_ld_vec[31]}}, pwl_ld_vec[31:15], pwl_ld_vec[14:0]}
                                 : {alu_rs1[1:0], alu_imm};

    wire         act_ir, act_ov, act_busy;
    wire [255:0] act_od;
    wire [3:0]   act_otag;
    wire         issue_act_vec;
    wire         act_wb_ready;
    opennpu_simd_act8_fast #(.TAG_W(4)) u_act8 (
        .clk, .rst_n,
        .in_valid(vstream_active ? vs_act_iv   : issue_act_vec), .in_ready(act_ir),
        .in_fp32(vs_act_in),
        .in_mode(vstream_active  ? vs_act_mode : alu_subop),
        .in_tag(alu_rd),
        .out_valid(act_ov), .out_ready(vstream_active ? vs_act_orr : act_wb_ready),
        .out_fp32(act_od), .out_bf16(), .out_tag(act_otag), .busy(act_busy),
        .pwl_wr_en(pwl_wr_en_q), .pwl_wr_addr(pwl_wr_addr_q), .pwl_wr_data(pwl_wr_data_q),
        .pwl_dom_exp(r_pwl_dom_exp), .pwl_out_sh(r_pwl_out_sh),
        .pwl_lo_mode(r_pwl_lo_mode), .pwl_hi_mode(r_pwl_hi_mode),
        .pwl_lo_val(r_pwl_lo_val), .pwl_hi_val(r_pwl_hi_val)
    );

    wire         cvt_ir, cvt_ov, cvt_busy;
    wire [255:0] cvt_od;
    wire [5:0]   cvt_otag;
    wire         issue_cvt_vec;
    wire         cvt_wb_ready;
    opennpu_vpu_cvt8 #(.TAG_W(6)) u_cvt8 (
        .clk, .rst_n,
        .in_valid(vstream_active ? vs_cvt_iv     : issue_cvt_vec), .in_ready(cvt_ir),
        .in_is_f2i(vstream_active ? vs_cvt_is_f2i : (alu_op == OP_VF2I)),
        .in_subop(vstream_active ? vs_cvt_subop  : alu_subop),
        .in_tag({(alu_op == OP_VF2I) && (alu_subop[1:0] == 2'd1), (alu_op == OP_VF2I), alu_rd}),
        .in_vec(vs_cvt_in),
        .out_valid(cvt_ov), .out_ready(vstream_active ? vs_cvt_orr : cvt_wb_ready),
        .out_tag(cvt_otag), .out_data(cvt_od),
        .busy(cvt_busy)
    );

    // -------------------------------------------------------------------------
    // Execution Unit 2: Shared 8-Lane Parallel Tree-Reduce (SUM + MAX/ARGMAX)
    // -------------------------------------------------------------------------
    wire        rms_flush, rms_clear;
    wire        red_sum_clr, red_max_clr, red_flush_req;
    wire        red_flush_valid, red_sum_busy, red_max_busy, red_ir;
    wire [31:0] red_sum_res, red_max_res;
    wire [15:0] red_argmax_res;
    wire        issue_red_sum, issue_red_max;

    wire        start_clear_red = (state == ST_IDLE) && start_valid;
    wire [15:0] red_max_ebase   = {red_max_vec_idx, 3'b000};
    wire        red_s0_accept   = red_s0_valid && (red_s0_is_max || red_ir);
    wire        red_s0_ready    = !red_s0_valid || red_s0_is_max || red_ir;
    wire        alu_is_red_max  = (alu_op == OP_VRED_MAX);
    // Single shared 8-lane tail mask for both normal VPU and VSTREAM reduction taps!
    wire         red_in_is_max_w = vs_red_push ? vs_red_is_max : alu_is_red_max;
    wire [255:0] red_in_raw_w    = vs_red_push ? vs_red_vec    : op0_vec;
    wire [7:0]   red_in_msk_w    = vs_red_push ? vs_red_mask   : (alu_is_red_max ? red_max_mask_r : red_sum_mask_r);
    wire [255:0] red_in_vec_d    = mask_vec_fp32(red_in_raw_w, red_in_msk_w,
                                                 red_in_is_max_w ? 32'hff800000 : 32'h00000000);

    opennpu_vpu_reduce8 u_red8 (
        .clk, .rst_n,
        // IDLE cannot issue a reduction. The final IDLE edge is the
        // accepted start, even for adjacent tasks. Keep cancellation off CE.
        .sum_clear(red_sum_clr || state == ST_IDLE), .max_clear(red_max_clr || state == ST_IDLE),
        .sum_flush_req(red_flush_req),
        .sum_flush_valid(red_flush_valid), .sum_result(red_sum_res), .sum_busy(red_sum_busy),
        .max_valid(red_s0_valid && red_s0_is_max), .max_vec(red_s0_vec),
        .in_valid(sm_busy ? sm_ev : red_s0_valid),
        .in_is_max(!sm_busy && red_s0_is_max),
        .in_sq_mode(sm_busy ? 1'b0 : red_s0_is_sq),
        .in_vec(sm_busy ? sm_evec : red_s0_vec),
        .in_base_idx(red_s0_base_idx),
        .in_ready(red_ir),
        .max_result(red_max_res), .argmax_result(red_argmax_res), .max_busy(red_max_busy)
    );

    // -------------------------------------------------------------------------
    // Execution Unit 3: 1-Cycle Fast Vector Lane ALU (VMOV/VSWAP_NEG/VMAX_MIN/VMASK_CAUSAL)
    // -------------------------------------------------------------------------
    reg          fast_v, fast_is_int, fast_is_i8;
    reg  [3:0]   fast_rd;
    reg  [255:0] fast_data;
    wire         fast_wb_ready;
    wire         issue_fast_vec;

    // Single shared 8-lane FP32 MAX/MIN comparator (serves OP_VMAX_MIN & VSTREAM Stage C!)
    wire [255:0] mm_in_a_w   = vstream_active ? vs_mm_a      : op0_vec;
    wire [255:0] mm_in_b_w   = vstream_active ? vs_mm_b      : op1_vec;
    wire         mm_in_min_w = vstream_active ? vs_mm_is_min : alu_subop[0];
    reg  [255:0] shared_mm_r;
    always @* begin
        for (integer l = 0; l < 8; l = l + 1)
            shared_mm_r[32*l+:32] = fp32_pick_mm(mm_in_a_w[32*l+:32], mm_in_b_w[32*l+:32], mm_in_min_w);
    end
    assign shared_mm_out = shared_mm_r;

    wire [15:0] causal_lim_col = loop_idx[0] + alu_imm[15:0];
    wire [15:0] causal_blk_sum = ({3'd0, loop_idx[1][12:0]} << alu_subop[1:0]) + {8'd0, alu_imm[23:16]};
    wire [12:0] causal_base_b  = causal_blk_sum[12:0];
    wire        causal_all_gt  = (causal_base_b > causal_lim_col[15:3]);
    wire        causal_blk_eq  = (causal_base_b == causal_lim_col[15:3]);

    reg  [255:0] fast_comb;
    always @* begin
        fast_comb = op0_vec;
        case (alu_op)
            OP_VMOV: fast_comb = (alu_subop == 3'd1) ? {192'd0, srf_r1_data, srf[alu_rs0]}
                                                     : (alu_rs1_s ? {8{srf[alu_rs0]}} : op0_vec);
            OP_VSWAP_NEG: begin
                for (integer k = 0; k < 4; k = k + 1) begin
                    fast_comb[(2*k)*32+:32]   = {~op0_vec[(2*k+1)*32+31], op0_vec[(2*k+1)*32+:31]};
                    fast_comb[(2*k+1)*32+:32] = op0_vec[(2*k)*32+:32];
                end
            end
            OP_VMAX_MIN: fast_comb = shared_mm_out;
            OP_VMASK_CAUSAL: begin
                for (integer l = 0; l < 8; l = l + 1) begin
                    if (causal_all_gt || (causal_blk_eq && (l[2:0] > causal_lim_col[2:0])))
                        fast_comb[32*l+:32] = 32'hff800000;
                    else
                        fast_comb[32*l+:32] = op0_vec[32*l+:32];
                end
            end
            default: fast_comb = op0_vec;
        endcase
    end

    wire fast_src_int_bad = ((alu_op == OP_VSWAP_NEG) || (alu_op == OP_VMASK_CAUSAL) || (alu_op == OP_VMAX_MIN)) &&
                            (vrf_is_int[alu_rs0] || ((alu_op == OP_VMAX_MIN) && !alu_rs1_s && vrf_is_int[alu_rs1]));
    wire fast_int_bad     = issue_fast_vec && fast_src_int_bad;

    always @(posedge clk) begin
        if (!rst_n) begin
            fast_v <= 1'b0; fast_is_int <= 1'b0; fast_is_i8 <= 1'b0; fast_rd <= 4'd0; fast_data <= 256'd0;
        end else if (!fast_v || fast_wb_ready) begin
            fast_v <= issue_fast_vec && !fast_int_bad;
            if (issue_fast_vec && !fast_int_bad) begin
                fast_is_int <= (alu_op == OP_VMOV) && (alu_subop != 3'd1) && !alu_rs1_s && vrf_is_int[alu_rs0];
                fast_is_i8  <= (alu_op == OP_VMOV) && (alu_subop != 3'd1) && !alu_rs1_s && vrf_is_i8[alu_rs0];
                fast_rd     <= alu_rd;
                fast_data   <= fast_comb;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Dual-Write-Port LVT VRF Arbiters (Port M = MEM/RB; Port A = ALU/SFU/ACT/CVT/FAST)
    // ZERO writeback conflict between VLD/VRLD and ALU/SFU/ACT/CVT/FAST!
    // -------------------------------------------------------------------------
    wire wb_mem  = !vstream_active && mem_rd_pending && mem_rsp_valid;
    wire wb_rb   = !vstream_active && !wb_mem && rb_rd_pending;

    wire wb_add  = !vstream_active && add_ov[0] && !add_sb_sc[5];
    wire wb_mul  = !vstream_active && !wb_add && mul_wb_valid && !mul_out_is_sc;
    wire wb_sfu  = !vstream_active && !wb_add && !wb_mul && sfu_ov && !sfu_otag[4];
    wire wb_act  = !vstream_active && !wb_add && !wb_mul && !wb_sfu && act_ov;
    wire wb_cvt  = !vstream_active && !wb_add && !wb_mul && !wb_sfu && !wb_act && cvt_ov;
    wire wb_fast = !vstream_active && !wb_add && !wb_mul && !wb_sfu && !wb_act && !wb_cvt && fast_v;

    wire sc_wb_add = !vstream_active && add_ov[0] && add_sb_sc[5];
    wire sc_wb_mul = !vstream_active && mul_wb_valid && mul_out_is_sc;
    wire sc_wb_sfu = !vstream_active && sfu_ov && sfu_otag[4];

    assign add_wb_ready  = sc_wb_add || wb_add;
    assign mul_wb_ready  = sc_wb_mul || wb_mul;
    assign sfu_wb_ready  = sc_wb_sfu || wb_sfu;
    assign act_wb_ready  = wb_act;
    assign cvt_wb_ready  = wb_cvt;
    assign fast_wb_ready = wb_fast;

    // Single shared Port-A response unpacker & masker (serves both normal OP_VLD and VSTREAM!)
    wire        pa_u8m  = !vstream_active && mem_rd_rsp_u8m;
    wire        pa_bf16 = vstream_active ? vs_rsp0_meta_bf16 : mem_rd_rsp_bf16;
    wire        pa_i8   = vstream_active ? vs_rsp0_meta_i8   : mem_rd_rsp_i8;
    wire        pa_hi8  = vstream_active ? vs_rsp0_meta_hi8  : mem_rd_rsp_u8hi;
    wire [7:0]  pa_mask = vstream_active ? vs_rsp0_meta_mask : mem_rd_rsp_mask;
    wire [63:0] pa_b8   = pa_hi8 ? mem_rsp_data[127:64] : mem_rsp_data[63:0];
    wire [255:0] mem_rsp_unpacked = pa_u8m
        ? unpack_u8mask_to_fp32(pa_b8)
        : (pa_bf16 ? unpack_bf16_to_fp32(mem_rsp_data[127:0]) : mem_rsp_data);
    wire [255:0] mem_rsp_masked = pa_i8
        ? mask_i8_packed(pa_b8, pa_mask)
        : mask_vec_fp32(mem_rsp_unpacked, pa_mask, 32'h00000000);

    assign vrf_mem_wr_en   = wb_mem || wb_rb;
    assign vrf_mem_wr_addr = wb_mem ? mem_rd_dst : rb_rd_dst;
    assign vrf_mem_wr_data = wb_mem ? mem_rsp_masked : rb_rd_q;

    assign vrf_alu_wr_en   = wb_add || wb_mul || wb_sfu || wb_act || wb_cvt || wb_fast;
    assign vrf_alu_wr_addr = wb_add ? add_sb_rd[5] :
                             wb_mul ? mul_out_rd :
                             wb_sfu ? sfu_otag[3:0] :
                             wb_act ? act_otag :
                             wb_cvt ? cvt_otag[3:0] : fast_rd;
    wire [2:0] norm_alu_wb_sel = wb_add ? 3'd1 :
                                 wb_mul ? 3'd2 :
                                 wb_cvt ? 3'd3 :
                                 wb_act ? 3'd4 :
                                 wb_sfu ? 3'd5 : 3'd0;
    assign vrf_alu_wr_data = vs_shared_alu_od;

    // -------------------------------------------------------------------------
    // Decoupled MEM-Pipe & ALU/CTRL-Pipe Hazard + 2-Wide Dual-Issue + L1 Fold Logic
    // -------------------------------------------------------------------------
    wire vchain_pre_inflight = (|v_busy) || (|s_busy) || mem_rd_pending || rb_rd_pending ||
                               st_valid || !mem_wr_drained || red_s0_valid ||
                               red_get_sum_pending || red_get_max_pending ||
                               fast_v || cvt_busy || mul_sb_v[0] || mul_sb_v[1] || mul_sb_v[2] || mul_sb_v[3] ||
                               (|add_sb_v) || sfu_busy || act_busy || pwl_busy || vstream_active;
    wire any_inflight = vchain_pre_inflight || red_sum_busy || red_max_busy;

    wire loop_sel       = alu_rd[0];
    wire loop_will_take = loop_not_last[loop_sel];

    // MEM Pipe hazard & readiness (decodes `mem_word`)
    reg mem_src_haz, mem_dst_haz, mem_u_rdy;
    always @* begin
        mem_src_haz = 1'b0;
        mem_dst_haz = 1'b0;
        mem_u_rdy   = 1'b0;
        case (mem_op)
            OP_VLD: begin
                mem_dst_haz = v_busy[mem_rd];
                mem_u_rdy   = (!mem_rd_full || wb_mem) && (mem_rd_ready || vld_stride_bad);
            end
            OP_VST: begin
                mem_src_haz = v_busy[mem_rs1];
                mem_u_rdy   = st_accept;
            end
            OP_VRLD: begin
                mem_dst_haz = v_busy[mem_rd];
                mem_u_rdy   = (!rb_rd_pending || wb_rb) && !wb_mem;
            end
            OP_VRST: begin
                mem_src_haz = v_busy[mem_rs0];
                mem_u_rdy   = 1'b1;
            end
            default: ;
        endcase
    end
    wire mem_pipe_ok = !mem_src_haz && !mem_dst_haz && mem_u_rdy;

    // ALU / SCALAR / CONTROL Pipe hazard & readiness (decodes `alu_word`)
    reg alu_src_haz, alu_dst_haz, alu_u_rdy;
    always @* begin
        alu_src_haz = 1'b0;
        alu_dst_haz = 1'b0;
        alu_u_rdy   = 1'b1;
        case (alu_op)
            OP_NOP, OP_LOOP_SET, OP_ASET_BASE, OP_ASET_STRIDE: ;
            OP_LOOP_END: begin
                alu_u_rdy = loop_will_take ? 1'b1 : (!mem_rd_pending && !rb_rd_pending && !st_valid && mem_wr_drained);
            end
            OP_FENCE, OP_HALT: begin
                alu_u_rdy = !any_inflight;
            end
            OP_VMUL: begin
                alu_src_haz = v_busy[alu_rs0] || (alu_rs1_s ? s_busy[alu_rs1] : v_busy[alu_rs1]);
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = mul_ir[0];
            end
            OP_VADD: begin
                alu_src_haz = v_busy[alu_rs0] || (alu_rs1_s ? s_busy[alu_rs1] : v_busy[alu_rs1]);
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = add_ir[0] && !fma_to_add_valid;
            end
            OP_VFMA: begin
                alu_src_haz = v_busy[alu_rs0] ||
                              (alu_rs1_s ? s_busy[alu_rs1] : v_busy[alu_rs1]) ||
                              (alu_rs2_s ? s_busy[alu_rs2] : v_busy[alu_rs2]);
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = mul_ir[0];
            end
            OP_VSFU: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = sfu_ir;
            end
            OP_VACT: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = act_ir && !pwl_busy;
            end
            OP_VPU_LOAD_PWL: begin
                alu_src_haz = (alu_subop == 3'd0) ? (s_busy[alu_rs0] || s_busy[alu_rs1]) :
                              (alu_subop == 3'd2) ? v_busy[alu_rs0] : 1'b0;
                alu_u_rdy   = !act_busy && !pwl_ld_active && !vstream_active;
            end
            OP_VMOV: begin
                alu_src_haz = (alu_subop == 3'd1) ? (s_busy[alu_rs0] || s_busy[alu_rs1])
                                                  : (alu_rs1_s ? s_busy[alu_rs0] : v_busy[alu_rs0]);
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = !fast_v || fast_wb_ready;
            end
            OP_VSWAP_NEG, OP_VMASK_CAUSAL: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = !fast_v || fast_wb_ready;
            end
            OP_VMAX_MIN: begin
                alu_src_haz = v_busy[alu_rs0] || (alu_rs1_s ? s_busy[alu_rs1] : v_busy[alu_rs1]);
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = !fast_v || fast_wb_ready;
            end
            OP_VI2F, OP_VF2I: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_dst_haz = v_busy[alu_rd];
                alu_u_rdy   = cvt_ir;
            end
            OP_VCHAIN_CFG: begin
                alu_u_rdy   = !vstream_active;
            end
            OP_VCHAIN_RUN: begin
                alu_u_rdy   = !vchain_pre_inflight;
            end
            OP_VRED_CLR: begin
                alu_u_rdy = !red_s0_valid && !red_sum_busy && !red_max_busy && !red_get_sum_pending && !red_get_max_pending;
            end
            OP_VRED_SUM: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_u_rdy   = red_s0_ready && !red_get_sum_pending;
            end
            OP_VRED_MAX: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_u_rdy   = red_s0_ready && !red_get_max_pending;
            end
            OP_VRED_GET_SUM: begin
                alu_dst_haz = s_busy[alu_rd];
                alu_u_rdy   = !red_s0_valid && !red_get_sum_pending;
            end
            OP_VRED_GET_MAX: begin
                alu_dst_haz = s_busy[alu_rd] || (alu_flags[0] && s_busy[alu_rs1]);
                alu_u_rdy   = !red_s0_valid && !red_get_max_pending;
            end
            OP_SMOVI: begin
                alu_dst_haz = s_busy[alu_rd];
            end
            OP_SMUL: begin
                alu_src_haz = s_busy[alu_rs0] || s_busy[alu_rs1];
                alu_dst_haz = s_busy[alu_rd];
                alu_u_rdy   = mul_ir[0];
            end
            OP_SADD: begin
                alu_src_haz = s_busy[alu_rs0] || s_busy[alu_rs1];
                alu_dst_haz = s_busy[alu_rd];
                alu_u_rdy   = add_ir[0] && !fma_to_add_valid;
            end
            OP_SSFU: begin
                alu_src_haz = s_busy[alu_rs0];
                alu_dst_haz = s_busy[alu_rd];
                alu_u_rdy   = sfu_ir;
            end
            OP_SMAX: begin
                alu_src_haz = s_busy[alu_rs0] || s_busy[alu_rs1];
                alu_dst_haz = s_busy[alu_rd];
            end
            OP_VEXT_S: begin
                alu_src_haz = v_busy[alu_rs0];
                alu_dst_haz = s_busy[alu_rd];
            end
            default: ;
        endcase
    end
    wire alu_pipe_ok = !alu_src_haz && !alu_dst_haz && alu_u_rdy;

    // Intra-pair RAW & WAW hazard checker (WAR is hardware-safe: both read before either writes!)
    wire       mem_wr_v    = id_q.vld || id_q.vrld;
    wire       mem_uses_v  = id_q.vst || id_q.vrst;
    wire [3:0] mem_vsrc    = vrf_rm_addr_q;

    wire       alu_wr_v    = is_alu_op(alu_op) && (alu_op != OP_VRED_SUM) && (alu_op != OP_VRED_MAX);
    wire       alu_uses_v0 = is_alu_op(alu_op) && !((alu_op == OP_VMOV) && (alu_subop == 3'd1 || alu_rs1_s));
    wire       alu_uses_v1 = (alu_op == OP_VMUL || alu_op == OP_VADD || alu_op == OP_VFMA || alu_op == OP_VMAX_MIN) && !alu_rs1_s;
    wire       alu_uses_v2 = (alu_op == OP_VFMA) && !alu_rs2_s;

    wire raw_m_to_a  = mem_wr_v && ((alu_uses_v0 && (alu_rs0 == mem_rd)) ||
                                    (alu_uses_v1 && (alu_rs1 == mem_rd)) ||
                                    (alu_uses_v2 && (alu_rs2 == mem_rd)));
    wire raw_a_to_m  = alu_wr_v && mem_uses_v && (mem_vsrc == alu_rd);
    wire waw_m_a     = mem_wr_v && alu_wr_v && (mem_rd == alu_rd);
    wire pair_hazard = waw_m_a || (is_mem0 ? raw_m_to_a : raw_a_to_m);

    wire ir0_fast_bad   = ir0_valid && !is_mem0 && fast_src_int_bad;
    wire can_issue_0    = (state == ST_RUN) && !vstream_active && ir0_valid && (is_mem0 ? mem_pipe_ok : alu_pipe_ok);
    wire dual_pair_type = ir0_valid && ir1_valid && ((is_mem0 && is_alu1) || (is_alu0 && is_mem1));
    wire issue_dual     = (state == ST_RUN) && !vstream_active && dual_pair_type && !pair_hazard && !fast_src_int_bad && mem_pipe_ok && alu_pipe_ok;
    wire fold_l1_loop   = (state == ST_RUN) && !vstream_active && ir0_valid && ir1_valid &&
                          (is_mem0 || is_alu0) && (is_mem0 ? mem_pipe_ok : alu_pipe_ok) &&
                          (dec1_op == OP_LOOP_END) && ir1_word[54] && loop_not_last[1];

    wire mem_fire  = (is_mem0 && can_issue_0) || issue_dual;
    wire ctrl_fire = !is_mem0 && can_issue_0;
    wire alu_fire  = ctrl_fire || issue_dual;

    // Execution unit issue pulses
    assign issue_mul_vec  = alu_fire && id_q.vmul;
    assign issue_mul_sc   = ctrl_fire && id_q.smul;
    assign issue_fma_vec  = alu_fire && id_q.vfma;
    assign issue_add_vec  = alu_fire && id_q.vadd;
    assign issue_add_sc   = ctrl_fire && id_q.sadd;
    assign issue_sfu_vec  = alu_fire && (alu_op == OP_VSFU);
    assign issue_sfu_sc   = ctrl_fire && (alu_op == OP_SSFU);
    assign issue_act_vec  = alu_fire && (alu_op == OP_VACT);
    assign issue_cvt_vec  = alu_fire && (alu_op == OP_VI2F || alu_op == OP_VF2I);
    assign issue_fast_vec = alu_fire && (alu_op == OP_VMOV || alu_op == OP_VSWAP_NEG ||
                                         alu_op == OP_VMAX_MIN || alu_op == OP_VMASK_CAUSAL);
    assign issue_red_sum  = alu_fire && (alu_op == OP_VRED_SUM);
    assign issue_red_max  = alu_fire && (alu_op == OP_VRED_MAX);
    assign red_sum_clr    = rms_clear || (ctrl_fire && (alu_op == OP_VRED_CLR) && alu_flags[0]);
    assign red_max_clr    = ctrl_fire && (alu_op == OP_VRED_CLR) && alu_flags[1];
    assign red_flush_req  = rms_flush || (ctrl_fire && (alu_op == OP_VRED_GET_SUM));

    wire vchain_cfg_fire  = ctrl_fire && (alu_op == OP_VCHAIN_CFG);
    wire vchain_run_fire  = ctrl_fire && (alu_op == OP_VCHAIN_RUN);
    wire pwl_op_fire      = ctrl_fire && (alu_op == OP_VPU_LOAD_PWL);
    assign pwl_imm_fire   = pwl_op_fire && (alu_subop == 3'd1);

    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    wire       chk_stride_en = r_cfg_use_inst_dtype && r_cfg_override_agu && r_cfg_override_dims && (r_cfg_rows > 16'd1);
    wire [2:0] vs_init_s0_a  = alu_rs0[2:0];
    wire [2:0] vs_init_s1_a  = alu_rs1[2:0];
    wire [2:0] vs_init_s2_a  = alu_rs2[2:0];
    wire [2:0] vs_init_dst_a = alu_rd[2:0];
    wire  vs_orig_st_push;
    assign vs_st_push = sm_busy ? sm_store : vs_orig_st_push;
    wire  vs_orig_st_is_int;
    assign vs_st_is_int = sm_busy ? 1'b0 : vs_orig_st_is_int;
    wire  vs_orig_st_is_bf16;
    assign vs_st_is_bf16 = sm_busy ? r_cfg_bf16_out : vs_orig_st_is_bf16;
    wire [255:0] vs_orig_st_data;
    assign vs_st_data = sm_busy ? mul_od : vs_orig_st_data;
    wire [ADDR_W-1:0] vs_orig_st_addr;
    assign vs_st_addr = sm_busy ? sm_wr_cur : vs_orig_st_addr;
    wire [31:0] vs_orig_st_strb;
    assign vs_st_strb = sm_busy ? sm_strobes : vs_orig_st_strb;
    assign vstream_active = vs_only_active || sm_busy;
    wire vs_sm_cfg_ok;
    wire sm_req = (alu_subop == 3'd7) && (alu_imm == 32'h20000001) && (alu_flags[4:0] == 5'd12);
    wire sm_flush = (alu_subop == 3'd6) && (alu_imm == 32'h20000001);
    wire sm_illegal = !vs_sm_cfg_ok || !r_cfg_override_dims || !r_cfg_override_agu || r_cfg_bf16_in ||
        r_cfg_cols == 0 || r_cfg_cols > 2048 || r_cfg_rows == 0 || r_cfg_srf0 != 32'h3f800000 ||
        r_cfg_in_ostride < {6'd0,sm_count,1'b0} ||
        r_cfg_out_ostride < (r_cfg_bf16_out ? {7'd0,sm_count} : {6'd0,sm_count,1'b0}) ||
        (sm_flush && !sm_written) || (sm_req && (sm_rows_done >= r_cfg_rows));
    wire sm_launch = vchain_run_fire && (sm_req || sm_flush) && !sm_illegal && !vs_run_stride_fault;
    wire sm_new_exp = sm_exp && vstream_vec_retire;
    wire sm_norm_rd = sm_norm && (sm_rm < sm_count) && (!sm_eqv || mul_ir[0]);
    wire sm_store = sm_norm && mul_ov[0] && st_accept;
    wire sm_last_e = sm_we + 9'd1 == sm_count;
    wire sm_last_y = sm_wo + 9'd1 == sm_count;
    wire [31:0] sm_strobes;
    for (genvar sl=0; sl<8; sl++) begin : soft_mask
        wire lane_v = !sm_last_y || sm_tail[sl];
        assign sm_strobes[sl*2+:2] = {2{r_cfg_bf16_out ? lane_v : (!sm_last_y || sm_tail[sl/2])}};
        assign sm_strobes[16+sl*2+:2] = {2{!r_cfg_bf16_out && (!sm_last_y || sm_tail[4+sl/2])}};
    end
    // The old VSTREAM store bus carries c_out_d on every retire.
    // Port A and the original row buffer still handle next-row MAX.
    for (genvar b=0;b<4;b++) begin : soft_e_buf
        reg [63:0] emem[0:511];
        always @(posedge clk) begin
            if (sm_new_exp) emem[{sm_parity,sm_we[7:0]}] <= vs_orig_st_data[b*64+:64];
            if (sm_norm_rd) sm_eq[b*64+:64] <= emem[{~sm_parity,sm_rm[7:0]}];
        end
    end
    always @(posedge clk) begin
        if (!rst_n || start_clear_red) begin
            sm_exp <= 0; sm_norm <= 0; sm_parity <= 1; sm_eqv <= 0; sm_ev <= 0;
            sm_written <= 0; sm_rows_done <= 16'd0; sm_dst <= cfg_agu3_base;
        end else if (sm_launch) begin
            sm_norm <= sm_written;
            sm_exp <= sm_req;
            sm_written <= 1'b0;
            if (sm_req) sm_rows_done <= sm_rows_done + 16'd1;
            sm_parity <= ~sm_parity; sm_eqv <= 0; sm_ev <= 0;
            sm_we <= 0; sm_rm <= 0; sm_wo <= 0;
            sm_wr_cur <= sm_dst;
            sm_tail <= (r_cfg_cols[2:0]==0) ? 8'hff : ((8'd1<<r_cfg_cols[2:0])-8'd1);
            // A zero sum from an all-masked row has inverse +Inf. Select 0.
            sm_inv <= (srf[6]==32'h7f800000) ? 32'd0 : srf[6];
        end else begin
            sm_ev <= sm_new_exp;
            if(sm_new_exp) begin
                sm_we <= sm_we + 9'd1;
                sm_evec <= mask_vec_fp32(vs_orig_st_data,sm_last_e ? sm_tail : 8'hff,32'd0);
            end
            if (sm_exp && vstream_done) begin sm_exp <= 0;sm_written <= 1;end
            if (!sm_eqv || mul_ir[0]) sm_eqv <= sm_norm_rd;
            if (sm_norm_rd) sm_rm <= sm_rm + 9'd1;
            if (sm_store) begin
                sm_wo <= sm_wo + 9'd1;
                sm_wr_cur <= agu_add_sat(sm_wr_cur, r_cfg_bf16_out ? ADDR_W'(1) : ADDR_W'(2));
                if (sm_last_y) begin
                    sm_norm <= 0;
                    sm_dst <= agu_add_sat(sm_dst, r_cfg_out_ostride[ADDR_W-1:0]);
                end
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && sm_busy) begin
        if (sm_ev && !red_ir) $fatal(1,"SM SUM backpressure");
        if (sm_new_exp && sm_we>=sm_count) $fatal(1,"SM exp overrun");
        if (sm_store && sm_wo>=sm_count) $fatal(1,"SM norm overrun");
        if (sm_exp && vstream_done && sm_we!=sm_count) $fatal(1,"SM incomplete row");
        if (sm_exp && vs_orig_st_push) $fatal(1,"SM store overlap");
    end
`endif
    opennpu_vpu_vstream_engine #(.ADDR_W(ADDR_W)) u_vstream (
        .clk, .rst_n,
        .cfg_wr_en(vchain_cfg_fire),
        .cfg_in_stage_a(alu_rd),
        .cfg_in_stage_b(alu_rs0),
        .cfg_in_stage_c(alu_rs1),
        .cfg_in_sink_vst(alu_rs2[3:2]),
        .cfg_in_tap_red(alu_rs2[1:0]),
        .cfg_in_sfu_act_subop(alu_subop),
        .cfg_in_tap_rb(alu_flags[4:3]),
        .cfg_in_cvt_subop(alu_flags[2:0]),
        .cfg_in_s0_src(alu_imm[2:0]),
        .cfg_in_s1_src(alu_imm[5:3]),
        .cfg_in_s2_src(alu_imm[8:6]),
        .cfg_in_use_cfg_in_dt(alu_imm[9]),
        .cfg_in_use_cfg_out_dt(alu_imm[10]),
        .cfg_in_s1_neg(alu_imm[11]),
        .cfg_in_s2_neg(alu_imm[12]),
        .cfg_in_rb_reset_after(alu_imm[13]),
        .cfg_in_bg_pf_mode(alu_imm[15:14]),
        .cfg_in_bg_pf_bf16(alu_imm[16]),
        .cfg_in_tap_red_a_sq(alu_imm[17]),
        .op21_start_clear(start_clear_red),
        .run_start(vchain_run_fire && !sm_flush && (!sm_req || !sm_illegal) && !vs_run_stride_fault),
        .run_agu_dst(alu_rd[2:0]),
        .run_src0_idx(alu_rs0),
        .run_src1_idx(alu_rs1),
        .run_src2_idx(alu_rs2),
        .run_no_reset_agu(alu_flags[0]),
        .run_use_imm_cnt(alu_flags[1]),
        .run_rb_pingpong(alu_flags[2]),
        .run_bg_pf_guard_last(alu_flags[3]),
        .loop0_idx0(loop_idx[0][0]),
        .loop0_not_last(loop_not_last[0]),
        .run_imm_vec_cnt(alu_imm[15:0]),
        .run_rb_base_off(alu_imm[24:16]),
        .run_srf_s1((sm_req && (srf_r1_data == 32'hff800000)) ? 32'd0 : srf_r1_data),
        .run_srf_s2(srf[alu_rs2]),
        .run_srf_saux(srf[alu_imm[28:25]]),
        .run_rms(alu_imm[31]), .run_rows(r_cfg_rows),
        .rms_recip(srf[1]), .rms_eps(srf[0]), .rms_sum(red_sum_res),
        .rms_sum_ok(red_flush_valid), .rms_flush(rms_flush), .rms_clear(rms_clear),
        .run_vrf_s0(vrf_r0_data),
        .run_vrf_s1(vrf_r1_data),
        .run_vrf_s2(vrf_r2_data),
        .init_s0_vrf_int(vrf_is_int[alu_rs0]), .init_s0_vrf_i8(vrf_is_i8[alu_rs0]),
        .init_s1_vrf_int(vrf_is_int[alu_rs1]), .init_s2_vrf_int(vrf_is_int[alu_rs2]),
        .r_cfg_override_dims, .r_cfg_override_agu,
        .r_cfg_bf16_in, .r_cfg_bf16_out, .r_cfg_use_inst_dtype, .r_cfg_cols,
        .chk_stride_en, .r_fp32_row_w, .r_bf16_row_w,
        .agu_ost_bad_bf16, .agu_ost_bad_fp32,
        .init_s0_clean(agu_clean_w[vs_init_s0_a]),
        .init_s1_clean(agu_clean_w[vs_init_s1_a]),
        .init_s2_clean(agu_clean_w[vs_init_s2_a]),
        .init_dst_clean(agu_clean_w[vs_init_dst_a]),
        .init_s0_outer(agu_outer[vs_init_s0_a]),   .init_s0_cur(agu_cur[vs_init_s0_a]),
        .init_s0_colw(agu_col_w[vs_init_s0_a]),    .init_s0_half8(agu_half8[vs_init_s0_a]),
        .init_s0_istride(agu_istride[vs_init_s0_a]), .init_s0_ostride(agu_ostride[vs_init_s0_a]),
        .init_s1_outer(agu_outer[vs_init_s1_a]),   .init_s1_cur(agu_cur[vs_init_s1_a]),
        .init_s1_colw(agu_col_w[vs_init_s1_a]),    .init_s1_half8(agu_half8[vs_init_s1_a]),
        .init_s1_istride(agu_istride[vs_init_s1_a]), .init_s1_ostride(agu_ostride[vs_init_s1_a]),
        .init_s2_outer(agu_outer[vs_init_s2_a]),   .init_s2_cur(agu_cur[vs_init_s2_a]),
        .init_s2_colw(agu_col_w[vs_init_s2_a]),    .init_s2_half8(agu_half8[vs_init_s2_a]),
        .init_s2_istride(agu_istride[vs_init_s2_a]), .init_s2_ostride(agu_ostride[vs_init_s2_a]),
        .init_dst_outer(agu_outer[vs_init_dst_a]), .init_dst_cur(agu_cur[vs_init_dst_a]),
        .init_dst_colw(agu_col_w[vs_init_dst_a]),  .init_dst_half8(agu_half8[vs_init_dst_a]),
        .init_dst_istride(agu_istride[vs_init_dst_a]), .init_dst_ostride(agu_ostride[vs_init_dst_a]),
        .active(vs_only_active), .done_pulse(vstream_done),
        .run_stride_fault(vs_run_stride_fault),
        .sm_cfg_ok(vs_sm_cfg_ok),
        .math_fire(vstream_math_fire), .vec_retire_pulse(vstream_vec_retire),
        .wb_reset_agu(vs_wb_reset_agu),
        .wb_s0_en(vs_wb_s0_en), .wb_s1_en(vs_wb_s1_en), .wb_s2_en(vs_wb_s2_en), .wb_dst_en(vs_wb_dst_en),
        .wb_s0_agu(vs_wb_s0_agu), .wb_s1_agu(vs_wb_s1_agu), .wb_s2_agu(vs_wb_s2_agu), .wb_dst_agu(vs_wb_dst_agu),
        .wb_s0_cur(vs_wb_s0_cur), .wb_s0_colw(vs_wb_s0_colw), .wb_s0_half8(vs_wb_s0_half8),
        .wb_s1_cur(vs_wb_s1_cur), .wb_s1_colw(vs_wb_s1_colw), .wb_s1_half8(vs_wb_s1_half8),
        .wb_s2_cur(vs_wb_s2_cur), .wb_s2_colw(vs_wb_s2_colw), .wb_s2_half8(vs_wb_s2_half8),
        .wb_dst_cur(vs_wb_dst_cur), .wb_dst_colw(vs_wb_dst_colw), .wb_dst_half8(vs_wb_dst_half8),
        .rd0_valid(vs_rd0_valid), .rd0_ready(mem_rd_ready), .rd0_bf16(vs_rd0_bf16),
        .rd0_single_bank(vs_rd0_single), .rd0_addr(vs_rd0_addr),
        .rsp0_valid(mem_rsp_valid), .rsp0_unp_data(mem_rsp_masked),
        .rsp0_meta_bf16(vs_rsp0_meta_bf16), .rsp0_meta_i8(vs_rsp0_meta_i8),
        .rsp0_meta_hi8(vs_rsp0_meta_hi8), .rsp0_meta_mask(vs_rsp0_meta_mask),
        .rd1_valid(vs_rd1_valid), .rd1_ready(mem_rd1_ready),
        .rd1_single_bank(vs_rd1_single), .rd1_addr(vs_rd1_addr),
        .rsp1_valid(mem_rsp1_valid), .rsp1_data(mem_rsp1_data),
        .st_push(vs_orig_st_push), .st_skid_ready(st_accept), .st_skid_valid(st_valid),
        .st_is_bf16(vs_orig_st_is_bf16), .st_is_int(vs_orig_st_is_int),
        .st_addr_d(vs_orig_st_addr), .st_data_d(vs_orig_st_data), .st_strb_d(vs_orig_st_strb),
        .rb_rd_en(vs_rb_rd_en), .rb_rd_addr(vs_rb_rd_addr), .rb_rd_q(rb_rd_q),
        .rb_wr_en(vs_rb_wr_en), .rb_wr_addr(vs_rb_wr_addr),
        .rb_wr_data(vs_rb_wr_data), .rb_wr_mask(vs_rb_wr_mask),
        .red_push(vs_red_push), .red_is_max(vs_red_is_max), .red_is_sq(vs_red_is_sq),
        .red_vec(vs_red_vec), .red_mask(vs_red_mask),
        .red_s0_ready(red_s0_ready), .red_s0_valid(red_s0_valid),
        .mm_a(vs_mm_a), .mm_b(vs_mm_b), .mm_is_min(vs_mm_is_min), .mm_out(shared_mm_out),
        .norm_op0_vec(op0_vec),
        .norm_fast_data(fast_data), .norm_alu_wb_sel(norm_alu_wb_sel), .shared_alu_od(vs_shared_alu_od),
        .mul0_iv(vs_mul0_iv), .mul0_ir(mul_ir[0]), .mul0_a(vs_mul0_a), .mul0_b(vs_mul0_b),
        .mul0_ov(mul_ov[0]), .mul0_orr(vs_mul0_orr), .mul0_od(mul_od),
        .add_iv(vs_add_iv), .add_ir(add_ir[0]), .add_a(vs_add_a), .add_b(vs_add_b),
        .add_ov(add_ov[0]), .add_orr(vs_add_orr), .add_od(add_od),
        .sfu_iv(vs_sfu_iv), .sfu_ir(sfu_ir), .sfu_op(vs_sfu_op), .sfu_in(vs_sfu_in),
        .sfu_ov(sfu_ov), .sfu_orr(vs_sfu_orr), .sfu_od(sfu_od),
        .act_iv(vs_act_iv), .act_ir(act_ir), .act_mode(vs_act_mode), .act_in(vs_act_in),
        .act_ov(act_ov), .act_orr(vs_act_orr), .act_od(act_od),
        .cvt_iv(vs_cvt_iv), .cvt_ir(cvt_ir), .cvt_is_f2i(vs_cvt_is_f2i),
        .cvt_subop(vs_cvt_subop), .cvt_in(vs_cvt_in),
        .cvt_ov(cvt_ov), .cvt_orr(vs_cvt_orr), .cvt_od(cvt_od)
    );

    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    wire [2:0] mem_agu_sel  = mem_rs0[2:0];
    wire       eff_vld_bf16 = (r_cfg_override_agu && !r_cfg_use_inst_dtype && (mem_agu_sel < 3'd4)) ? r_cfg_bf16_in  : mem_bf16;
    wire       eff_vst_bf16 = (r_cfg_override_agu && !r_cfg_use_inst_dtype && (mem_agu_sel < 3'd4)) ? r_cfg_bf16_out : mem_bf16;
    wire       vld_is_u8m   = id_q.step[5];
    wire       vld_is_i8    = id_q.step[4];
    wire       vld_is_8b    = vld_is_u8m || vld_is_i8;
    wire       vld_u8_hi    = (loop1_unroll_sh == 2'd0) ? (mem_imm[0] ^ loop_idx[1][0]) : mem_imm[0];
    wire       vld_cur_h8   = vld_is_i8 ? agu_half8[mem_agu_sel] : vld_u8_hi;
    wire       vst_is_16b   = id_q.step[3];
    wire       vst_is_i8    = id_q.step[2];
    wire       vst_cur_h8   = agu_half8[mem_agu_sel];

    wire [16:0] l1_step_e    = 17'd8 << alu_subop[1:0];
    wire [16:0] l1_ov_sum    = {1'b0, r_cfg_cols} + l1_step_e - 17'd1;
    wire [16:0] l1_ov_sh     = l1_ov_sum >> (4'd3 + {2'd0, alu_subop[1:0]});
    wire [15:0] l1_ov_raw    = l1_ov_sh[15:0];
    wire [15:0] l1_ov_cnt    = (l1_ov_raw == 16'd0) ? 16'd1 : l1_ov_raw;
    wire [15:0] eff_loop_cnt = r_cfg_override_dims ?
                               (alu_rd[0] ? l1_ov_cnt : ((r_cfg_rows == 16'd0) ? alu_imm[15:0] : r_cfg_rows))
                               : alu_imm[15:0];

    wire [ADDR_W-1:0] vld_agu_diff = agu_col_w[mem_agu_sel];
    wire [15:0]       vld_ebase    = tail_ebase_sat(vld_agu_diff, vld_is_8b, eff_vld_bf16, vld_cur_h8);
    // Select both possible read addresses directly from registered AGU
    // identity. Preserve the W2 store and scoreboard handshake.
    wire [7:0] agu_has_stride;
    for (genvar k = 0; k < 8; k = k + 1) begin : stride_nz
        assign agu_has_stride[k] = |agu_istride[k];
    end
    reg [ADDR_W-1:0] rd_cur, rd_outer;
    always @* begin
        rd_cur = '0;
        rd_outer = '0;
        for (integer k = 0; k < 8; k = k + 1) begin
            rd_cur   = rd_cur   | ({ADDR_W{id_q.agu_oh[k]}} & agu_cur[k]);
            rd_outer = rd_outer | ({ADDR_W{id_q.agu_oh[k]}} & agu_outer[k]);
        end
    end
    wire              vld_stream   = vld_is_8b || (|(agu_has_stride & id_q.agu_oh)) || r_cfg_use_inst_dtype;
    wire              vld_oob_vec  = r_cfg_override_dims && vld_stream &&
                                     (vld_is_8b ? (vld_cur_h8 ? agu_oob_u8hi[mem_agu_sel] : agu_oob_u8lo[mem_agu_sel])
                                                : (eff_vld_bf16 ? agu_oob_bf16[mem_agu_sel] : agu_oob_fp32[mem_agu_sel]));
    wire              vld_tail_le4 = r_cfg_override_dims && vld_stream && agu_le4_fp32[mem_agu_sel];
    wire [7:0]        vld_lane_mask = calc_rem_mask(vld_ebase, r_cfg_cols, r_cfg_override_dims && vld_stream);

    wire [ADDR_W-1:0] vst_agu_diff  = agu_col_w[mem_agu_sel];
    wire [15:0]       vst_ebase     = tail_ebase_sat(vst_agu_diff, vst_is_i8, eff_vst_bf16, vst_cur_h8);
    wire [7:0]        vst_lane_mask = calc_rem_mask(vst_ebase, r_cfg_cols, r_cfg_override_dims);
    reg  [31:0]       vst_tail_strb;
    always @* begin
        vst_tail_strb = 32'd0;
        for (integer l = 0; l < 8; l = l + 1) begin
            if (eff_vst_bf16) vst_tail_strb[2*l +: 2] = {2{vst_lane_mask[l]}};
            else              vst_tail_strb[4*l +: 4] = {4{vst_lane_mask[l]}};
        end
    end

    assign math_fire = (state == ST_RUN) && (sm_store || vstream_math_fire || issue_mul_vec || issue_mul_sc || issue_fma_vec ||
                                             issue_add_vec || issue_add_sc || issue_sfu_vec ||
                                             issue_sfu_sc || issue_act_vec || issue_cvt_vec || issue_fast_vec ||
                                             issue_red_sum || issue_red_max);

    // P1 #1: Pre-registered flags[17] runtime width-vs-outer-stride overlap check (0 CARRY8s on issue/math_fire!)
    wire vld_stride_bad = chk_stride_en && id_q.vld && !vld_is_8b && (mem_agu_sel < 3'd4) &&
                          (eff_vld_bf16 ? agu_ost_bad_bf16[mem_agu_sel[1:0]] : agu_ost_bad_fp32[mem_agu_sel[1:0]]);
    wire vst_stride_bad = chk_stride_en && id_q.vst && !vst_is_16b && !vst_is_i8 && (mem_agu_sel < 3'd4) &&
                          (eff_vst_bf16 ? agu_ost_bad_bf16[mem_agu_sel[1:0]] : agu_ost_bad_fp32[mem_agu_sel[1:0]]);
    wire vrst_int_bad   = (mem_op == OP_VRST) && vrf_is_int[mem_rs0];
    wire mem_stride_fault      = mem_fire && (vld_stride_bad || vst_stride_bad || vrst_int_bad);
    wire run_stride_fault_fire = vchain_run_fire && (vs_run_stride_fault || ((sm_req || sm_flush) && sm_illegal));

    // AXI valid-before-ready: mem_rd_valid NEVER depends on mem_rd_ready!
    wire mem_vld_as_ir0 = !vstream_active && is_mem0 && ir0_valid && (mem_op == OP_VLD) &&
                          !mem_dst_haz && (!mem_rd_full || wb_mem);
    wire mem_vld_as_ir1 = !vstream_active && is_alu0 && is_mem1 && ir0_valid && ir1_valid &&
                          alu_pipe_ok && !pair_hazard && !ir0_fast_bad &&
                          (mem_op == OP_VLD) && !mem_dst_haz && (!mem_rd_full || wb_mem);
    wire              norm_rd0_valid  = (state == ST_RUN) && (mem_vld_as_ir0 || mem_vld_as_ir1) && !vld_stride_bad;
    wire              norm_rd0_bf16   = vld_is_8b || eff_vld_bf16;
    wire              norm_rd0_single = vld_is_8b || eff_vld_bf16 || vld_oob_vec || vld_tail_le4;
    wire [ADDR_W-1:0] norm_rd0_addr   = vld_oob_vec ? rd_outer : rd_cur;

    assign mem_rd_valid        = vstream_active ? vs_rd0_valid  : norm_rd0_valid;
    assign mem_rd_bf16         = vstream_active ? vs_rd0_bf16   : norm_rd0_bf16;
    assign mem_rd_single_bank  = vstream_active ? vs_rd0_single : norm_rd0_single;
    assign mem_rd_addr         = vstream_active ? vs_rd0_addr   : norm_rd0_addr;
    assign mem_rd1_valid       = vstream_active ? vs_rd1_valid  : 1'b0;
    assign mem_rd1_single_bank = vs_rd1_single;
    assign mem_rd1_addr        = vs_rd1_addr;

    wire       norm_rb_rd_en   = mem_fire && (mem_op == OP_VRLD);
    wire [8:0] norm_rb_rd_addr = (loop_idx[1][8:0] << mem_subop[1:0]) + mem_imm[8:0];
    wire       norm_rb_wr_en   = mem_fire && (mem_op == OP_VRST) && !vrst_int_bad;
    wire [8:0] norm_rb_wr_addr = (loop_idx[1][8:0] << mem_subop[1:0]) + mem_imm[8:0];

    wire [15:0] rb_wr_ebase     = {4'd0, norm_rb_wr_addr, 3'b000};
    wire [7:0]  rb_wr_mask      = calc_rem_mask(rb_wr_ebase, r_cfg_cols, r_cfg_override_dims);

    assign rb_rd_en   = vstream_active ? vs_rb_rd_en   : norm_rb_rd_en;
    assign rb_rd_addr = vstream_active ? vs_rb_rd_addr : norm_rb_rd_addr;
    assign rb_wr_en   = vstream_active ? vs_rb_wr_en   : norm_rb_wr_en;
    assign rb_wr_addr = vstream_active ? vs_rb_wr_addr : norm_rb_wr_addr;
    assign rb_wr_data = mask_vec_fp32(vstream_active ? vs_rb_wr_data : mem_st_vec,
                                      vstream_active ? vs_rb_wr_mask : rb_wr_mask, 32'd0);

    // Single shared FP32->BF16 RNE packer + 2-entry store shift-skid feed + P1 #3 NaN/Inf output detector!
    wire         norm_st_push   = mem_fire && (mem_op == OP_VST) && (vst_is_16b || (|vst_lane_mask)) && !vst_stride_bad;
    wire         any_st_push    = vs_st_push || norm_st_push;
    wire         any_st_pop     = st_valid && mem_wr_ready;
    wire [ADDR_W-1:0] st_in_addr = vs_st_push ? vs_st_addr : agu_cur[mem_agu_sel];
    wire [255:0]      st_in_data = vs_st_push
        ? vs_st_data
        : (vst_is_16b ? {128'd0, mem_st_vec[127:0]} :
           vst_is_i8  ? (vst_cur_h8 ? {128'd0, mem_st_vec[63:0], 64'd0} : {192'd0, mem_st_vec[63:0]}) :
           mem_st_vec);
    wire [31:0]       st_in_strb = vs_st_push
        ? vs_st_strb
        : (vst_is_16b ? 32'h0000ffff :
           vst_is_i8  ? (vst_cur_h8 ? {16'd0, vst_lane_mask, 8'd0} : {24'd0, vst_lane_mask}) :
           vst_tail_strb);

    // P1 #3: Detect FP32 / post-RNE BF16 NaN or +/-Inf from registered store skid head (cuts 18-level rst_n/pack cone -> 3 LUTs!)
    wire st_chk_is_int  = vs_st_push ? vs_st_is_int  : (vst_is_i8 || vrf_is_int[mem_rs1]);
    wire st_chk_is_bf16 = vs_st_push ? vs_st_is_bf16 : (!vst_is_16b && !vst_is_i8 && eff_vst_bf16);
    wire st_chk_is_16b  = !vs_st_push && vst_is_16b;
    reg  st_nonfinite_beat;
    always @* begin
        st_nonfinite_beat = 1'b0;
        if (!st_is_int_q[0]) begin
            if (st_is_16b_q[0]) begin
                if (st_strb_q[0][0] && (&st_data_q[0][30:23])) st_nonfinite_beat = 1'b1;
            end else if (st_is_bf16_q[0]) begin
                for (integer l = 0; l < 8; l = l + 1)
                    if (st_strb_q[0][2*l] && (&mem_wr_data[16*l+7 +: 8])) st_nonfinite_beat = 1'b1;
            end else begin
                for (integer l = 0; l < 8; l = l + 1)
                    if (st_strb_q[0][4*l] && (&st_data_q[0][32*l+23 +: 8])) st_nonfinite_beat = 1'b1;
            end
        end
    end

    assign start_ready = rst_n && (state == ST_IDLE);
    assign busy        = (state != ST_IDLE);
    assign done_valid  = rst_n && (state == ST_DONE);

    wire [8:0] start_seg_len  = (cfg_seg_words == 9'd0) ? 9'(IMEM_DEPTH) : cfg_seg_words;
    wire [9:0] start_seg_sum  = {2'd0, start_pc} + {1'b0, start_seg_len};
    wire [8:0] start_seg_end  = (start_seg_sum > 10'(IMEM_DEPTH)) ? 9'(IMEM_DEPTH) : start_seg_sum[8:0];
    wire       start_pc_ok    = ({1'b0, start_pc} < 9'(IMEM_DEPTH)) && ({1'b0, start_pc} < start_seg_end);

    wire       loop_taken     = ctrl_fire && (alu_op == OP_LOOP_END) && loop_will_take;
    wire       loop_taken_raw = !is_mem0 && (alu_op == OP_LOOP_END) && loop_will_take;
    wire [8:0] next_pc9       = if_fold_hint   ? {1'b0, loop_start[1]} :
                                issue_dual     ? ({1'b0, pc} + 9'd2) :
                                loop_taken_raw ? {1'b0, loop_start[loop_sel]} : ({1'b0, pc} + 9'd1);
    wire       next_pc_l1_ok  = (loop_start[1] >= r_seg_start) && ({1'b0, loop_start[1]} < r_seg_end);
    wire       next_pc_ls_ok  = (loop_start[loop_sel] >= r_seg_start) && ({1'b0, loop_start[loop_sel]} < r_seg_end);
    wire       next_pc_p1_ok  = (({1'b0, pc} + 9'd1) >= {1'b0, r_seg_start}) && (({1'b0, pc} + 9'd1) < r_seg_end);
    wire       next_pc_p2_ok  = (({1'b0, pc} + 9'd2) >= {1'b0, r_seg_start}) && (({1'b0, pc} + 9'd2) < r_seg_end);
    wire       next_pc_ok     = if_fold_hint   ? next_pc_l1_ok :
                                issue_dual     ? next_pc_p2_ok :
                                loop_taken_raw ? next_pc_ls_ok : next_pc_p1_ok;
    wire [7:0] next_pc        = next_pc9[7:0];

    // Read pc+2 and pc+3 unless a loop redirect is known from the current IRs.
    // Branch speculation has no side-effect. Commit is unchanged below.
    wire if_fold_hint = ir0_valid && ir1_valid && id_q.fold_pair && loop_not_last[1];
    wire if_loop_hint = (dec0_op == OP_LOOP_END) && loop_not_last[ir0_word[54]];
    wire [7:0] if_pair = if_fold_hint ? loop_start[1] :
                         if_loop_hint ? loop_start[ir0_word[54]] : pc + 8'd2;
    wire [7:0]         fetch_pc0       = (state == ST_IDLE) ? start_pc : if_pair;
    wire [7:0]         fetch_pc1       = fetch_pc0 + 8'd1;
    wire [IMEM_AW-1:0] imem_even_raddr = fetch_pc0[0] ? fetch_pc1[IMEM_AW:1] : fetch_pc0[IMEM_AW:1];
    wire [IMEM_AW-1:0] imem_odd_raddr  = fetch_pc0[IMEM_AW:1];
    wire [63:0]        imem_even_q     = imem_even[imem_even_raddr];
    wire [63:0]        imem_odd_q      = imem_odd[imem_odd_raddr];

    wire [63:0] fetch_a = fetch_pc0[0] ? imem_odd_q : imem_even_q;
    wire [63:0] fetch_b = fetch_pc0[0] ? imem_even_q : imem_odd_q;
    wire if_shift = (state != ST_IDLE) && !issue_dual && !if_fold_hint && !if_loop_hint;
    // START forwards either IMEM write into the initial pair, including
    // IR1 that will become the head on the first single advance.
    wire start_wr_hit0 = (state == ST_IDLE) && imem_wr_en &&
                         (imem_wr_addr[IMEM_AW:0] == fetch_pc0[IMEM_AW:0]);
    wire start_wr_hit1 = (state == ST_IDLE) && imem_wr_en &&
                         (imem_wr_addr[IMEM_AW:0] == fetch_pc1[IMEM_AW:0]);
    wire [63:0] pair_w0 = start_wr_hit0 ? imem_wr_data : fetch_a;
    wire [63:0] pair_w1 = start_wr_hit1 ? imem_wr_data : fetch_b;
    wire [63:0] fetch_w0 = if_shift ? ir1_word : pair_w0;
    wire [63:0] fetch_w1 = if_shift ? fetch_a : pair_w1;
    wire       fetch_v1_st    = ({1'b0, start_pc} + 9'd1) < start_seg_end;
    wire       fetch_v1_l1    = ({1'b0, loop_start[1]} + 9'd1) < r_seg_end;
    wire       fetch_v1_ls    = ({1'b0, loop_start[loop_sel]} + 9'd1) < r_seg_end;
    wire       fetch_v1_p1    = ({1'b0, (pc + 8'd1)} + 9'd1) < r_seg_end;
    wire       fetch_v1_p2    = ({1'b0, (pc + 8'd2)} + 9'd1) < r_seg_end;
    wire       fetch_v1       = (state == ST_IDLE) ? fetch_v1_st :
                                if_fold_hint       ? fetch_v1_l1 :
                                issue_dual         ? fetch_v1_p2 :
                                loop_taken_raw     ? fetch_v1_ls : fetch_v1_p1;
    // Compute both predictions independently. issue_dual affects only
    // the final 2:1 mux, including on the VRF M-port address.
    function automatic issue_decode_t decode_issue(input [63:0] w0, input [63:0] w1);
        issue_decode_t d;
        reg [63:0] mw, aw;
        begin
            d.mem0 = is_mem_op(w0[63:58]);
            d.mem1 = is_mem_op(w1[63:58]);
            d.alu0 = is_alu_op(w0[63:58]);
            d.alu1 = is_alu_op(w1[63:58]);
            d.fold_pair = (d.mem0 || d.alu0) && w1[63:58] == OP_LOOP_END && w1[54];
            mw = d.mem0 ? w0 : w1;
            aw = d.mem0 ? w1 : w0;
            d.mw = mw;
            d.aw = aw;
            d.vld = mw[63:58] == OP_VLD;
            d.vst = mw[63:58] == OP_VST;
            d.vrld = mw[63:58] == OP_VRLD;
            d.vrst = mw[63:58] == OP_VRST;
            d.vmul = aw[63:58] == OP_VMUL;
            d.vadd = aw[63:58] == OP_VADD;
            d.vfma = aw[63:58] == OP_VFMA;
            d.smul = aw[63:58] == OP_SMUL;
            d.sadd = aw[63:58] == OP_SADD;
            d.agu_oh = 8'd1 << mw[52:50];
            d.step = {d.vld || d.vst, mw[52:50],
                      d.vld && (mw[41:39] == 3'd2), d.vld && (mw[41:39] == 3'd3),
                      d.vst && (mw[41:39] == 3'd1), d.vst && (mw[41:39] == 3'd2),
                      mw[38], mw[0]};
            d.r1 = {aw[34], aw[49:46], (16'h0001 << aw[49:46])};
            d.rm = d.vst ? mw[49:46] : mw[53:50];
            decode_issue = d;
        end
    endfunction
    wire [9:0] step_class_q = id_q.step;
    wire [2:0] step_sel;
    wire step_en, step_u8m, step_ld_i8, step_st16, step_st_i8, step_bf16, step_imm0;
    assign {step_en, step_sel, step_u8m, step_ld_i8, step_st16, step_st_i8, step_bf16, step_imm0} = step_class_q;
    wire step_i8 = step_ld_i8 || step_st_i8;
    wire step_hi = step_imm0 ^ ((loop1_unroll_sh == 2'd0) && loop_idx[1][0]);
    wire step_dtype = r_cfg_override_agu && r_cfg_use_inst_dtype && (step_sel < 3'd4);
    wire [ADDR_W-1:0] mem_step = step_st16 ? ADDR_W'(1) :
                                 step_i8   ? ADDR_W'(agu_half8[step_sel]) :
                                 step_u8m  ? ADDR_W'(step_hi) :
                                 step_dtype ? (step_bf16 ? ADDR_W'(1) : ADDR_W'(2)) :
                                              agu_istride[step_sel][ADDR_W-1:0];
    // With 16-bit addresses, any carry exceeds every possible word threshold.
    // Only the stored column must saturate before the next instruction.
    wire [16:0] step_sum = {1'b0, agu_col_w[step_sel]} + {1'b0, mem_step};
    wire [ADDR_W-1:0] step_col = step_sum[ADDR_W] ? {ADDR_W{1'b1}} : step_sum[ADDR_W-1:0];

    wire issue_decode_t pair_decode  = decode_issue(pair_w0, pair_w1);
    wire issue_decode_t shift_decode = decode_issue(ir1_word, fetch_a);
    always @(posedge clk) begin
        if (!rst_n) id_q <= '0;
        else if (state == ST_IDLE) id_q <= pair_decode;
        else if ((state == ST_RUN) && can_issue_0 &&
                 !(ctrl_fire && (alu_op == OP_HALT)) &&
                 !mem_stride_fault && !fast_int_bad && !run_stride_fault_fire && next_pc_ok)
            id_q <= if_shift ? shift_decode : pair_decode;
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && (state == ST_RUN) && ir0_valid) begin
        assert (if_fold_hint == (ir1_valid && (is_mem0 || is_alu0) &&
                dec1_op == OP_LOOP_END && ir1_word[54] && loop_not_last[1]));
        assert ({is_mem0, is_mem1, is_alu0, is_alu1} ==
                {is_mem_op(dec0_op), is_mem_op(dec1_op), is_alu_op(dec0_op), is_alu_op(dec1_op)} &&
                mem_word == (is_mem0 ? ir0_word : ir1_word) &&
                alu_word == (is_mem0 ? ir1_word : ir0_word))
            else $fatal(1, "Slot predecode lost alignment with IR");
        assert ({id_q.vld,id_q.vst,id_q.vrld,id_q.vrst,id_q.vmul,id_q.vadd,id_q.vfma,id_q.smul,id_q.sadd} ==
                {mem_op==OP_VLD, mem_op==OP_VST, mem_op==OP_VRLD, mem_op==OP_VRST,
                 alu_op==OP_VMUL, alu_op==OP_VADD, alu_op==OP_VFMA, alu_op==OP_SMUL, alu_op==OP_SADD})
            else $fatal(1, "Unit class predecode mismatch");
        assert (id_q.agu_oh == (8'd1 << mem_agu_sel) &&
                rd_cur == agu_cur[mem_agu_sel] && rd_outer == agu_outer[mem_agu_sel])
            else $fatal(1, "Read interlock mismatch");
        assert ({op1_scalar_q, vrf_r1_addr_q, srf_r1_sel_q} ==
                {alu_rs1_s, alu_rs1, (16'h0001 << alu_rs1)})
            else $fatal(1, "Operand 1 predecode disagrees with active ALU instruction");
        assert (step_class_q == {(mem_op == OP_VLD) || (mem_op == OP_VST), mem_agu_sel,
                                 mem_op==OP_VLD && mem_subop==3'd2, mem_op==OP_VLD && mem_subop==3'd3,
                                 mem_op==OP_VST && mem_subop==3'd1, mem_op==OP_VST && mem_subop==3'd2,
                                 mem_bf16, mem_imm[0]})
            else $fatal(1, "AGU step predecode disagrees with MEM instruction");
        assert (vrf_rm_addr_q == ((mem_op == OP_VST) ? mem_rs1 : mem_rs0))
            else $fatal(1, "B1b predecode mismatch: vrf_rm_addr_q=%0d != exp=%0d",
                        vrf_rm_addr_q, (mem_op == OP_VST) ? mem_rs1 : mem_rs0);
    end
`endif

    // Dual-Port VRF / SRF busy bit update masks
    wire [15:0] v_busy_clr = (vrf_mem_wr_en ? (16'd1 << vrf_mem_wr_addr) : 16'd0) |
                             (vrf_alu_wr_en ? (16'd1 << vrf_alu_wr_addr) : 16'd0);
    wire [15:0] v_busy_set = ((mem_fire && mem_wr_v && !vld_stride_bad) ? (16'd1 << mem_rd) : 16'd0) |
                             ((alu_fire && alu_wr_v && !fast_int_bad) ? (16'd1 << alu_rd) : 16'd0);

    wire s_set_en = ctrl_fire && (alu_op == OP_SMUL || alu_op == OP_SADD || alu_op == OP_SSFU ||
                                  alu_op == OP_VRED_GET_SUM || alu_op == OP_VRED_GET_MAX);
    wire red_max_retire = red_get_max_pending && !red_s0_valid && !red_max_busy;
    wire [15:0] s_busy_clr =
        (sc_wb_add ? (16'd1 << add_sb_rd[5]) : 16'd0) |
        (sc_wb_mul ? (16'd1 << mul_out_rd) : 16'd0) |
        (sc_wb_sfu ? (16'd1 << sfu_otag[3:0]) : 16'd0) |
        ((red_get_sum_pending && red_flush_valid) ? (16'd1 << red_get_sum_dst) : 16'd0) |
        (red_max_retire ? ((16'd1 << red_get_max_dst) | (red_get_argmax_en ? (16'd1 << red_get_argmax_dst) : 16'd0)) : 16'd0);
    wire [15:0] s_busy_set = s_set_en ? ((16'd1 << alu_rd) |
        ((alu_op == OP_VRED_GET_MAX && alu_flags[0]) ? (16'd1 << alu_rs1) : 16'd0)) : 16'd0;

    // -------------------------------------------------------------------------
    // Main Sequential Control
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= ST_IDLE; pc <= 8'd0;
            r_seg_start <= 8'd0; r_seg_end <= 9'(IMEM_DEPTH); fault_error <= 1'b0; nan_inf_sticky <= 1'b0;
            ir0_valid <= 1'b0; ir1_valid <= 1'b0; ir0_word <= 64'd0; ir1_word <= 64'd0;
            cycle_count <= 32'd0; inst_count <= 32'd0;
            dual_issue_count <= 32'd0; lvt_dual_wb_count <= 32'd0;
            v_busy <= 16'd0; s_busy <= 16'd0; vrf_written <= 16'd0; vrf_lvt <= 16'd0; vrf_is_int <= 16'd0; vrf_is_i8 <= 16'd0;
            mem_rd_cnt <= 4'd0; mem_rd_head <= 3'd0; mem_rd_tail <= 3'd0;
            agu_ost_bad_bf16 <= 4'd0; agu_ost_bad_fp32 <= 4'd0;
            for (integer i = 0; i < 8; i = i + 1) begin
                mem_rd_dst_q[i]  <= 4'd0;
                mem_rd_bf16_q[i] <= 1'b0;
                mem_rd_u8m_q[i]  <= 1'b0;
                mem_rd_i8_q[i]   <= 1'b0;
                mem_rd_u8hi_q[i] <= 1'b0;
                mem_rd_mask_q[i] <= 8'hff;
            end
            rb_rd_pending <= 1'b0; rb_rd_dst <= 4'd0;
            red_get_sum_pending <= 1'b0; red_get_sum_dst <= 4'd0;
            red_get_max_pending <= 1'b0; red_get_max_dst <= 4'd0;
            red_get_argmax_dst <= 4'd0; red_get_argmax_en <= 1'b0;
            red_sum_vec_idx <= 13'd0; red_max_vec_idx <= 13'd0;
            red_sum_sat     <= 1'b0;  red_max_sat     <= 1'b0;
            red_sum_mask_r <= 8'hff; red_max_mask_r <= 8'hff;
            red_s0_valid <= 1'b0; red_s0_is_max <= 1'b0; red_s0_is_sq <= 1'b0; red_s0_vec <= 256'd0; red_s0_base_idx <= 16'd0;
            st_cnt <= 2'd0;
            st_is_int_q <= 2'd0; st_is_bf16_q <= 2'd0; st_is_16b_q <= 2'd0;
            r_pwl_dom_exp <= 8'd130; r_pwl_out_sh <= 4'd4;
            r_pwl_lo_mode <= 2'd0; r_pwl_hi_mode <= 2'd1;
            r_pwl_lo_val <= 32'd0; r_pwl_hi_val <= 32'd0;
            pwl_ld_active <= 1'b0; pwl_ld_cnt <= 3'd0; pwl_ld_grp <= 3'd0; pwl_ld_vec <= 256'd0;
            pwl_wr_en_q <= 1'b0; pwl_wr_addr_q <= 6'd0; pwl_wr_data_q <= 34'd0;
            for (integer i = 0; i < 16; i = i + 1) srf[i] <= 32'd0;
            for (integer i = 0; i < 2; i = i + 1) begin
                loop_cnt[i] <= 16'd0; loop_idx[i] <= 16'd0; loop_start[i] <= 8'd0;
            end
            loop_not_last <= 2'd0; loop1_unroll_sh <= 2'd0;
            agu_half8 <= 8'd0;
            agu_oob_fp32 <= 8'd0; agu_le4_fp32 <= 8'd0; agu_oob_bf16 <= 8'd0;
            agu_oob_u8lo <= 8'd0; agu_oob_u8hi <= 8'd0;
            agu_ost_bad_bf16 <= 4'd0; agu_ost_bad_fp32 <= 4'd0;
            for (integer i = 0; i < 8; i = i + 1) begin
                agu_outer[i] <= {ADDR_W{1'b0}}; agu_cur[i] <= {ADDR_W{1'b0}}; agu_col_w[i] <= {ADDR_W{1'b0}};
                agu_istride[i] <= 16'd0; agu_ostride[i] <= 16'd0;
            end
            r_cfg_override_dims <= 1'b0; r_cfg_override_agu <= 1'b0; r_cfg_override_scalars <= 1'b0;
            r_cfg_bf16_in <= 1'b0; r_cfg_bf16_out <= 1'b0;
            r_cfg_in1_bcast <= 1'b0; r_cfg_in2_bcast <= 1'b0;
            r_cfg_use_inst_dtype <= 1'b0; r_cfg_in1_use_out_st <= 1'b0;
            r_cfg_in2_use_out_st <= 1'b0; r_cfg_in1_u8_mask <= 1'b0; r_cfg_allow_nonfinite <= 1'b0;
            r_cfg_rows <= 16'd0; r_cfg_cols <= 16'd0; r_fp32_row_w <= 16'd0; r_bf16_row_w <= 16'd0;
            r_le4_fp32_w <= 15'd0; r_oob_u8lo_w <= 15'd0; r_oob_u8hi_w <= 15'd0;
            r_cfg_in_ostride <= 16'd0; r_cfg_out_ostride <= 16'd0;
            r_cfg_srf0 <= 32'd0; r_cfg_srf1 <= 32'd0;
            for (integer i = 0; i < 4; i = i + 1) r_cfg_agu_base[i] <= {ADDR_W{1'b0}};
        end else begin
            // Scoreboard & Dual-Port LVT VRF updates
            v_busy <= (v_busy & ~v_busy_clr) | v_busy_set;
            s_busy <= (s_busy & ~s_busy_clr) | s_busy_set;
            if (vrf_mem_wr_en) begin
                vrf_lvt[vrf_mem_wr_addr]     <= 1'b0;
                vrf_written[vrf_mem_wr_addr] <= 1'b1;
                vrf_is_int[vrf_mem_wr_addr]  <= wb_mem && mem_rd_rsp_i8;
                vrf_is_i8[vrf_mem_wr_addr]   <= wb_mem && mem_rd_rsp_i8;
            end
            if (vrf_alu_wr_en) begin
                vrf_lvt[vrf_alu_wr_addr]     <= 1'b1;
                vrf_written[vrf_alu_wr_addr] <= 1'b1;
                vrf_is_int[vrf_alu_wr_addr]  <= (wb_cvt && cvt_otag[4]) || (wb_fast && fast_is_int);
                vrf_is_i8[vrf_alu_wr_addr]   <= (wb_cvt && cvt_otag[5]) || (wb_fast && fast_is_i8);
            end
            if (vrf_mem_wr_en && vrf_alu_wr_en)
                lvt_dual_wb_count <= lvt_dual_wb_count + 32'd1;

            // Reduction element-vector index trackers + pre-registered masks + 1-cycle input stage
            if (red_sum_clr) begin
                red_sum_vec_idx <= 13'd0;
                red_sum_sat     <= 1'b0;
                red_sum_mask_r  <= calc_red_mask(13'd0, r_cfg_cols, r_cfg_override_dims);
            end else if (issue_red_sum || (vs_red_push && !vs_red_is_max)) begin
                if (red_sum_sat || (red_sum_vec_idx == 13'h1fff)) begin
                    red_sum_vec_idx <= 13'h1fff;
                    red_sum_sat     <= 1'b1;
                    red_sum_mask_r  <= r_cfg_override_dims ? 8'h00 : 8'hff;
                end else begin
                    red_sum_vec_idx <= red_sum_vec_idx + 13'd1;
                    red_sum_mask_r  <= calc_red_mask(red_sum_vec_idx + 13'd1, r_cfg_cols, r_cfg_override_dims);
                end
            end
            if (red_max_clr) begin
                red_max_vec_idx <= 13'd0;
                red_max_sat     <= 1'b0;
                red_max_mask_r  <= calc_red_mask(13'd0, r_cfg_cols, r_cfg_override_dims);
            end else if (issue_red_max || (vs_red_push && vs_red_is_max)) begin
                if (red_max_sat || (red_max_vec_idx == 13'h1fff)) begin
                    red_max_vec_idx <= 13'h1fff;
                    red_max_sat     <= 1'b1;
                    red_max_mask_r  <= r_cfg_override_dims ? 8'h00 : 8'hff;
                end else begin
                    red_max_vec_idx <= red_max_vec_idx + 13'd1;
                    red_max_mask_r  <= calc_red_mask(red_max_vec_idx + 13'd1, r_cfg_cols, r_cfg_override_dims);
                end
            end
            if (start_clear_red) begin
                red_s0_valid <= 1'b0;
                red_s0_is_sq <= 1'b0;
            end else if (vs_red_push || issue_red_sum || issue_red_max) begin
                red_s0_valid    <= 1'b1;
                red_s0_is_max   <= red_in_is_max_w;
                red_s0_is_sq    <= vs_red_push ? vs_red_is_sq : 1'b0;
                red_s0_vec      <= red_in_vec_d;
                red_s0_base_idx <= red_max_ebase;
            end else if (red_s0_accept) begin
                red_s0_valid <= 1'b0;
            end

            // Mode 6 PWL 8-cycle VRF bulk loader + registered BRAM write stage (breaks comb loop!)
            pwl_wr_en_q <= pwl_wr_en_w;
            if (pwl_wr_en_w) begin
                pwl_wr_addr_q <= pwl_wr_addr_w;
                pwl_wr_data_q <= pwl_wr_data_w;
            end
            if (pwl_ld_active) begin
                if (pwl_ld_cnt == 3'd7) begin
                    pwl_ld_active <= 1'b0;
                    pwl_ld_cnt    <= 3'd0;
                end else begin
                    pwl_ld_cnt <= pwl_ld_cnt + 3'd1;
                    pwl_ld_vec <= {32'd0, pwl_ld_vec[255:32]};
                end
            end else if (pwl_op_fire && (alu_subop == 3'd2)) begin
                pwl_ld_active <= 1'b1;
                pwl_ld_cnt    <= 3'd0;
                pwl_ld_grp    <= alu_flags[0] ? loop_idx[1][2:0] : alu_imm[2:0];
                pwl_ld_vec    <= op0_vec;
            end

            // MEM Pipe: 8-deep VLD tracker, VRLD tracker, VST skid (incl. VSTREAM & VST.i8), AGU step
            mem_rd_cnt <= mem_rd_cnt + ((mem_fire && (mem_op == OP_VLD) && !vld_stride_bad) ? 4'd1 : 4'd0) - (wb_mem ? 4'd1 : 4'd0);
            if (wb_mem) mem_rd_head <= mem_rd_head + 3'd1;
            if (mem_fire && (mem_op == OP_VLD) && !vld_stride_bad) begin
                mem_rd_dst_q[mem_rd_tail]  <= mem_rd;
                mem_rd_bf16_q[mem_rd_tail] <= eff_vld_bf16;
                mem_rd_u8m_q[mem_rd_tail]  <= vld_is_u8m;
                mem_rd_i8_q[mem_rd_tail]   <= vld_is_i8;
                mem_rd_u8hi_q[mem_rd_tail] <= vld_cur_h8;
                mem_rd_mask_q[mem_rd_tail] <= vld_lane_mask;
                mem_rd_tail <= mem_rd_tail + 3'd1;
            end

            if (mem_fire && mem_op == OP_VRLD) begin
                rb_rd_pending <= 1'b1;
                rb_rd_dst     <= mem_rd;
            end else if (wb_rb) begin
                rb_rd_pending <= 1'b0;
            end

            // P1 #3: Latch sticky NaN/Inf flag from the emitted, rounded store on pop
            if (any_st_pop && !r_cfg_allow_nonfinite && st_nonfinite_beat)
                nan_inf_sticky <= 1'b1;

            // 2-entry Store Shift-Skid (serves both VSTREAM and OP_VST with pure FF ready!)
            case ({any_st_push, any_st_pop})
                2'b10: begin
                    if (st_cnt == 2'd0) begin
                        st_addr_q[0] <= st_in_addr; st_data_q[0] <= st_in_data; st_strb_q[0] <= st_in_strb;
                        st_is_int_q[0] <= st_chk_is_int; st_is_bf16_q[0] <= st_chk_is_bf16; st_is_16b_q[0] <= st_chk_is_16b;
                    end else begin
                        st_addr_q[1] <= st_in_addr; st_data_q[1] <= st_in_data; st_strb_q[1] <= st_in_strb;
                        st_is_int_q[1] <= st_chk_is_int; st_is_bf16_q[1] <= st_chk_is_bf16; st_is_16b_q[1] <= st_chk_is_16b;
                    end
                    st_cnt <= st_cnt + 2'd1;
                end
                2'b01: begin
                    st_addr_q[0] <= st_addr_q[1]; st_data_q[0] <= st_data_q[1]; st_strb_q[0] <= st_strb_q[1];
                    st_is_int_q[0] <= st_is_int_q[1]; st_is_bf16_q[0] <= st_is_bf16_q[1]; st_is_16b_q[0] <= st_is_16b_q[1];
                    st_cnt <= st_cnt - 2'd1;
                end
                2'b11: begin
                    if (st_cnt == 2'd1) begin
                        st_addr_q[0] <= st_in_addr; st_data_q[0] <= st_in_data; st_strb_q[0] <= st_in_strb;
                        st_is_int_q[0] <= st_chk_is_int; st_is_bf16_q[0] <= st_chk_is_bf16; st_is_16b_q[0] <= st_chk_is_16b;
                    end else begin
                        st_addr_q[0] <= st_addr_q[1]; st_data_q[0] <= st_data_q[1]; st_strb_q[0] <= st_strb_q[1];
                        st_is_int_q[0] <= st_is_int_q[1]; st_is_bf16_q[0] <= st_is_bf16_q[1]; st_is_16b_q[0] <= st_is_16b_q[1];
                        st_addr_q[1] <= st_in_addr;   st_data_q[1] <= st_in_data;   st_strb_q[1] <= st_in_strb;
                        st_is_int_q[1] <= st_chk_is_int; st_is_bf16_q[1] <= st_chk_is_bf16; st_is_16b_q[1] <= st_chk_is_16b;
                    end
                end
                default: ;
            endcase

            // MEM Pipe AGU increment & INT8 half-word toggle (plus VSTREAM completion AGU commit/reset)
            if (vstream_done) begin : vs_agu_commit
                if (vs_wb_reset_agu) begin
                    for (integer a = 0; a < 8; a = a + 1) begin
                        if ((vs_wb_s0_en  && (vs_wb_s0_agu  == a[2:0])) ||
                            (vs_wb_s1_en  && (vs_wb_s1_agu  == a[2:0])) ||
                            (vs_wb_s2_en  && (vs_wb_s2_agu  == a[2:0])) ||
                            (vs_wb_dst_en && (vs_wb_dst_agu == a[2:0]))) begin
                            agu_cur[a]      <= agu_outer[a];
                            agu_col_w[a]    <= {ADDR_W{1'b0}};
                            agu_half8[a]    <= 1'b0;
                            agu_oob_fp32[a] <= (16'd0 >= r_cfg_cols);
                            agu_le4_fp32[a] <= (16'd4 >= r_cfg_cols);
                            agu_oob_bf16[a] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8lo[a] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8hi[a] <= (16'd8 >= r_cfg_cols);
                        end
                    end
                end else begin
                    if (vs_wb_s0_en) begin
                        agu_cur[vs_wb_s0_agu]      <= vs_wb_s0_cur;
                        agu_col_w[vs_wb_s0_agu]    <= vs_wb_s0_colw;
                        agu_half8[vs_wb_s0_agu]    <= vs_wb_s0_half8;
                        agu_oob_fp32[vs_wb_s0_agu] <= (tail_ebase_sat(vs_wb_s0_colw, 1'b0, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_le4_fp32[vs_wb_s0_agu] <= (({1'b0, tail_ebase_sat(vs_wb_s0_colw, 1'b0, 1'b0, 1'b0)} + 17'd4) >= {1'b0, r_cfg_cols});
                        agu_oob_bf16[vs_wb_s0_agu] <= (tail_ebase_sat(vs_wb_s0_colw, 1'b0, 1'b1, 1'b0) >= r_cfg_cols);
                        agu_oob_u8lo[vs_wb_s0_agu] <= (tail_ebase_sat(vs_wb_s0_colw, 1'b1, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_oob_u8hi[vs_wb_s0_agu] <= (tail_ebase_sat(vs_wb_s0_colw, 1'b1, 1'b0, 1'b1) >= r_cfg_cols);
                    end
                    if (vs_wb_s1_en) begin
                        agu_cur[vs_wb_s1_agu]      <= vs_wb_s1_cur;
                        agu_col_w[vs_wb_s1_agu]    <= vs_wb_s1_colw;
                        agu_half8[vs_wb_s1_agu]    <= vs_wb_s1_half8;
                        agu_oob_fp32[vs_wb_s1_agu] <= (tail_ebase_sat(vs_wb_s1_colw, 1'b0, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_le4_fp32[vs_wb_s1_agu] <= (({1'b0, tail_ebase_sat(vs_wb_s1_colw, 1'b0, 1'b0, 1'b0)} + 17'd4) >= {1'b0, r_cfg_cols});
                        agu_oob_bf16[vs_wb_s1_agu] <= (tail_ebase_sat(vs_wb_s1_colw, 1'b0, 1'b1, 1'b0) >= r_cfg_cols);
                        agu_oob_u8lo[vs_wb_s1_agu] <= (tail_ebase_sat(vs_wb_s1_colw, 1'b1, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_oob_u8hi[vs_wb_s1_agu] <= (tail_ebase_sat(vs_wb_s1_colw, 1'b1, 1'b0, 1'b1) >= r_cfg_cols);
                    end
                    if (vs_wb_s2_en) begin
                        agu_cur[vs_wb_s2_agu]      <= vs_wb_s2_cur;
                        agu_col_w[vs_wb_s2_agu]    <= vs_wb_s2_colw;
                        agu_half8[vs_wb_s2_agu]    <= vs_wb_s2_half8;
                        agu_oob_fp32[vs_wb_s2_agu] <= (tail_ebase_sat(vs_wb_s2_colw, 1'b0, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_le4_fp32[vs_wb_s2_agu] <= (({1'b0, tail_ebase_sat(vs_wb_s2_colw, 1'b0, 1'b0, 1'b0)} + 17'd4) >= {1'b0, r_cfg_cols});
                        agu_oob_bf16[vs_wb_s2_agu] <= (tail_ebase_sat(vs_wb_s2_colw, 1'b0, 1'b1, 1'b0) >= r_cfg_cols);
                        agu_oob_u8lo[vs_wb_s2_agu] <= (tail_ebase_sat(vs_wb_s2_colw, 1'b1, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_oob_u8hi[vs_wb_s2_agu] <= (tail_ebase_sat(vs_wb_s2_colw, 1'b1, 1'b0, 1'b1) >= r_cfg_cols);
                    end
                    if (vs_wb_dst_en) begin
                        agu_cur[vs_wb_dst_agu]      <= vs_wb_dst_cur;
                        agu_col_w[vs_wb_dst_agu]    <= vs_wb_dst_colw;
                        agu_half8[vs_wb_dst_agu]    <= vs_wb_dst_half8;
                        agu_oob_fp32[vs_wb_dst_agu] <= (tail_ebase_sat(vs_wb_dst_colw, 1'b0, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_le4_fp32[vs_wb_dst_agu] <= (({1'b0, tail_ebase_sat(vs_wb_dst_colw, 1'b0, 1'b0, 1'b0)} + 17'd4) >= {1'b0, r_cfg_cols});
                        agu_oob_bf16[vs_wb_dst_agu] <= (tail_ebase_sat(vs_wb_dst_colw, 1'b0, 1'b1, 1'b0) >= r_cfg_cols);
                        agu_oob_u8lo[vs_wb_dst_agu] <= (tail_ebase_sat(vs_wb_dst_colw, 1'b1, 1'b0, 1'b0) >= r_cfg_cols);
                        agu_oob_u8hi[vs_wb_dst_agu] <= (tail_ebase_sat(vs_wb_dst_colw, 1'b1, 1'b0, 1'b1) >= r_cfg_cols);
                    end
                end
            end else if (mem_fire && step_en) begin
                if (step_i8) agu_half8[step_sel] <= ~agu_half8[step_sel];
                agu_cur[step_sel]      <= agu_add_sat(agu_cur[step_sel], mem_step);
                agu_col_w[step_sel]    <= step_col;
                agu_oob_fp32[step_sel] <= (step_sum >= {2'd0, r_fp32_row_w[14:0]});
                agu_le4_fp32[step_sel] <= (step_sum >= {2'd0, r_le4_fp32_w});
                agu_oob_bf16[step_sel] <= (step_sum >= {2'd0, r_bf16_row_w[14:0]});
                agu_oob_u8lo[step_sel] <= (step_sum >= {2'd0, r_oob_u8lo_w});
                agu_oob_u8hi[step_sel] <= (step_sum >= {2'd0, r_oob_u8hi_w});
            end

            // SRF writebacks
            if (sc_wb_add) srf[add_sb_rd[5]]      <= add_od[31:0];
            if (sc_wb_mul) srf[mul_out_rd]        <= mul_od[31:0];
            if (sc_wb_sfu) srf[sfu_otag[3:0]]     <= sfu_od[31:0];
            if (red_get_sum_pending && red_flush_valid) begin
                srf[red_get_sum_dst] <= red_sum_res;
                red_get_sum_pending  <= 1'b0;
            end
            if (red_max_retire) begin
                srf[red_get_max_dst] <= red_max_res;
                if (red_get_argmax_en) srf[red_get_argmax_dst] <= {16'd0, red_argmax_res};
                red_get_max_pending  <= 1'b0;
            end
            if (ctrl_fire && alu_op == OP_VRED_GET_SUM) begin
                red_get_sum_pending <= 1'b1;
                red_get_sum_dst     <= alu_rd;
            end
            if (ctrl_fire && alu_op == OP_VRED_GET_MAX) begin
                red_get_max_pending <= 1'b1;
                red_get_max_dst     <= alu_rd;
                red_get_argmax_dst  <= alu_rs1;
                red_get_argmax_en   <= alu_flags[0];
            end

            // Instruction & dual-issue counters + Zero-Bubble L1 Loop Fold update
            if (can_issue_0) begin
                inst_count <= inst_count + ((issue_dual || fold_l1_loop) ? 32'd2 : 32'd1);
                if (issue_dual) dual_issue_count <= dual_issue_count + 32'd1;
            end
            if (fold_l1_loop) begin
                loop_idx[1]      <= loop_idx[1] + 16'd1;
                loop_not_last[1] <= ((loop_idx[1] + 16'd2) < loop_cnt[1]);
            end

            // Control / Scalar / Loop / AGU-Setup ops (strictly single-issued via ctrl_fire!)
            if (ctrl_fire) begin
                case (alu_op)
                    OP_VPU_LOAD_PWL: begin
                        if (alu_subop == 3'd0) begin
                            r_pwl_dom_exp <= alu_imm[7:0];
                            r_pwl_out_sh  <= alu_imm[11:8];
                            r_pwl_lo_mode <= alu_imm[13:12];
                            r_pwl_hi_mode <= alu_imm[15:14];
                            r_pwl_lo_val  <= srf[alu_rs0];
                            r_pwl_hi_val  <= srf_r1_data;
                        end
                    end
                    OP_SMOVI: begin
                        if (r_cfg_override_scalars && alu_rd == 4'd0)      srf[0] <= r_cfg_srf0;
                        else if (r_cfg_override_scalars && alu_rd == 4'd1) srf[1] <= r_cfg_srf1;
                        else                                               srf[alu_rd] <= alu_imm;
                    end
                    OP_SMAX:   srf[alu_rd] <= fp32_pick_mm(srf[alu_rs0], srf_r1_data, alu_subop[0]);
                    OP_VEXT_S: srf[alu_rd] <= op0_vec[{(alu_flags[0] ? loop_idx[0][2:0] : alu_imm[2:0]), 5'b00000}+:32];
                    OP_ASET_BASE: begin
                        if (r_cfg_override_agu && (alu_rd[2:0] < 3'd4)) begin
                            agu_outer[{1'b0, alu_rd[1:0]}]    <= r_cfg_agu_base[alu_rd[1:0]];
                            agu_cur[{1'b0, alu_rd[1:0]}]      <= r_cfg_agu_base[alu_rd[1:0]];
                            agu_col_w[{1'b0, alu_rd[1:0]}]    <= {ADDR_W{1'b0}};
                            agu_half8[{1'b0, alu_rd[1:0]}]    <= 1'b0;
                            agu_oob_fp32[{1'b0, alu_rd[1:0]}] <= (16'd0 >= r_cfg_cols);
                            agu_le4_fp32[{1'b0, alu_rd[1:0]}] <= (16'd4 >= r_cfg_cols);
                            agu_oob_bf16[{1'b0, alu_rd[1:0]}] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8lo[{1'b0, alu_rd[1:0]}] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8hi[{1'b0, alu_rd[1:0]}] <= (16'd8 >= r_cfg_cols);
                        end else begin
                            agu_outer[alu_rd[2:0]]    <= alu_imm[ADDR_W-1:0];
                            agu_cur[alu_rd[2:0]]      <= alu_imm[ADDR_W-1:0];
                            agu_col_w[alu_rd[2:0]]    <= {ADDR_W{1'b0}};
                            agu_half8[alu_rd[2:0]]    <= 1'b0;
                            agu_oob_fp32[alu_rd[2:0]] <= (16'd0 >= r_cfg_cols);
                            agu_le4_fp32[alu_rd[2:0]] <= (16'd4 >= r_cfg_cols);
                            agu_oob_bf16[alu_rd[2:0]] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8lo[alu_rd[2:0]] <= (16'd0 >= r_cfg_cols);
                            agu_oob_u8hi[alu_rd[2:0]] <= (16'd8 >= r_cfg_cols);
                        end
                    end
                    OP_ASET_STRIDE: begin : aset_stride_upd
                        reg [15:0] next_ost_v;
                        if (r_cfg_override_agu && (alu_rd[2:0] < 3'd4)) begin
                            next_ost_v = (alu_imm[31:16] == 16'd0) ? 16'd0 :
                                         (alu_rd[1:0] == 2'd3) ? r_cfg_out_ostride :
                                         ((alu_rd[1:0] == 2'd1 && r_cfg_in1_bcast) ||
                                          (alu_rd[1:0] == 2'd2 && r_cfg_in2_bcast)) ? 16'd0 :
                                         (alu_rd[1:0] == 2'd1 && r_cfg_in1_u8_mask) ? {4'd0, r_cfg_srf1[15:4]} :
                                         ((alu_rd[1:0] == 2'd1 && r_cfg_in1_use_out_st) ||
                                          (alu_rd[1:0] == 2'd2 && r_cfg_in2_use_out_st)) ? r_cfg_out_ostride :
                                         r_cfg_in_ostride;
                            agu_istride[{1'b0, alu_rd[1:0]}] <= r_cfg_use_inst_dtype ? alu_imm[15:0] :
                                                        (alu_rd[1:0] == 2'd3) ? (r_cfg_bf16_out ? 16'd1 : 16'd2)
                                                                              : (r_cfg_bf16_in  ? 16'd1 : 16'd2);
                            agu_ostride[{1'b0, alu_rd[1:0]}] <= next_ost_v;
                            agu_ost_bad_bf16[alu_rd[1:0]] <= (next_ost_v != 16'd0) && (next_ost_v < r_bf16_row_w);
                            agu_ost_bad_fp32[alu_rd[1:0]] <= (next_ost_v != 16'd0) && (next_ost_v < r_fp32_row_w);
                        end else begin
                            next_ost_v = alu_imm[31:16];
                            agu_istride[alu_rd[2:0]] <= alu_imm[15:0];
                            agu_ostride[alu_rd[2:0]] <= next_ost_v;
                            if (alu_rd[2:0] < 3'd4) begin
                                agu_ost_bad_bf16[alu_rd[1:0]] <= (next_ost_v != 16'd0) && (next_ost_v < r_bf16_row_w);
                                agu_ost_bad_fp32[alu_rd[1:0]] <= (next_ost_v != 16'd0) && (next_ost_v < r_fp32_row_w);
                            end
                        end
                    end
                    OP_LOOP_SET: begin
                        loop_cnt[alu_rd[0]]      <= eff_loop_cnt;
                        loop_idx[alu_rd[0]]      <= 16'd0;
                        loop_start[alu_rd[0]]    <= alu_imm[23:16];
                        loop_not_last[alu_rd[0]] <= (eff_loop_cnt > 16'd1);
                        if (alu_rd[0]) loop1_unroll_sh <= alu_subop[1:0];
                    end
                    OP_LOOP_END: begin
                        if (loop_taken) begin
                            loop_idx[loop_sel]      <= loop_idx[loop_sel] + 16'd1;
                            loop_not_last[loop_sel] <= ((loop_idx[loop_sel] + 16'd2) < loop_cnt[loop_sel]);
                            if (loop_sel == 1'b0) begin
                                agu_half8 <= 8'd0;
                                for (integer a = 0; a < 8; a = a + 1) begin
                                    agu_outer[a]    <= agu_add_sat(agu_outer[a], agu_ostride[a][ADDR_W-1:0]);
                                    agu_cur[a]      <= agu_add_sat(agu_outer[a], agu_ostride[a][ADDR_W-1:0]);
                                    agu_col_w[a]    <= {ADDR_W{1'b0}};
                                    agu_oob_fp32[a] <= (16'd0 >= r_cfg_cols);
                                    agu_le4_fp32[a] <= (16'd4 >= r_cfg_cols);
                                    agu_oob_bf16[a] <= (16'd0 >= r_cfg_cols);
                                    agu_oob_u8lo[a] <= (16'd0 >= r_cfg_cols);
                                    agu_oob_u8hi[a] <= (16'd8 >= r_cfg_cols);
                                end
                            end
                        end else begin
                            loop_idx[loop_sel]      <= 16'd0;
                            loop_not_last[loop_sel] <= 1'b0;
                            if (loop_sel == 1'b1 && !alu_flags[5]) begin
                                agu_half8 <= 8'd0;
                                for (integer a = 0; a < 8; a = a + 1) begin
                                    agu_cur[a]      <= agu_outer[a];
                                    agu_col_w[a]    <= {ADDR_W{1'b0}};
                                    agu_oob_fp32[a] <= (16'd0 >= r_cfg_cols);
                                    agu_le4_fp32[a] <= (16'd4 >= r_cfg_cols);
                                    agu_oob_bf16[a] <= (16'd0 >= r_cfg_cols);
                                    agu_oob_u8lo[a] <= (16'd0 >= r_cfg_cols);
                                    agu_oob_u8hi[a] <= (16'd8 >= r_cfg_cols);
                                end
                            end
                        end
                    end
                    default: ;
                endcase
            end

            // Top-level FSM & 2-Wide IMEM Fetch
            case (state)
                ST_IDLE: begin
                    if (task_start) begin
                        r_pwl_dom_exp     <= 8'd130;
                        r_pwl_out_sh      <= 4'd4;
                        r_pwl_lo_mode     <= 2'd0;
                        r_pwl_hi_mode     <= 2'd1;
                        r_pwl_lo_val      <= 32'd0;
                        r_pwl_hi_val      <= 32'd0;
                        cycle_count       <= 32'd0;
                        inst_count        <= 32'd0;
                        dual_issue_count  <= 32'd0;
                        lvt_dual_wb_count <= 32'd0;
                    end else if (start_valid) begin
                        state       <= start_pc_ok ? ST_RUN : ST_DRAIN;
                        pc          <= start_pc;
                        r_seg_start <= start_pc;
                        r_seg_end   <= start_seg_end;
                        fault_error <= !start_pc_ok;
                        nan_inf_sticky <= 1'b0;
                        ir0_word    <= fetch_w0;
                        ir1_word    <= fetch_w1;
                        ir0_valid   <= start_pc_ok;
                        ir1_valid   <= start_pc_ok && fetch_v1;
                        cycle_count <= 32'd0;
                        inst_count  <= 32'd0;
                        dual_issue_count  <= 32'd0;
                        lvt_dual_wb_count <= 32'd0;
                        v_busy      <= 16'd0;
                        s_busy      <= 16'd0;
                        vrf_written <= 16'd0;
                        vrf_lvt     <= 16'd0;
                        vrf_is_int  <= 16'd0;
                        vrf_is_i8   <= 16'd0;
                        red_sum_vec_idx <= 13'd0;
                        red_max_vec_idx <= 13'd0;
                        red_sum_sat     <= 1'b0;
                        red_max_sat     <= 1'b0;
                        red_sum_mask_r  <= calc_red_mask(13'd0, cfg_cols, cfg_override_dims);
                        red_max_mask_r  <= calc_red_mask(13'd0, cfg_cols, cfg_override_dims);
                        for (integer i = 0; i < 2; i = i + 1) begin
                            loop_cnt[i]   <= 16'd0;
                            loop_idx[i]   <= 16'd0;
                            loop_start[i] <= 8'd0;
                        end
                        loop_not_last   <= 2'd0;
                        loop1_unroll_sh <= 2'd0;
                        agu_half8       <= 8'd0;
                        for (integer i = 2; i < 16; i = i + 1) srf[i] <= 32'd0;
                        agu_ost_bad_bf16 <= 4'd0; agu_ost_bad_fp32 <= 4'd0;
            for (integer i = 0; i < 8; i = i + 1) begin
                            agu_col_w[i]    <= {ADDR_W{1'b0}};
                            agu_oob_fp32[i] <= (16'd0 >= cfg_cols);
                            agu_le4_fp32[i] <= (16'd4 >= cfg_cols);
                            agu_oob_bf16[i] <= (16'd0 >= cfg_cols);
                            agu_oob_u8lo[i] <= (16'd0 >= cfg_cols);
                            agu_oob_u8hi[i] <= (16'd8 >= cfg_cols);
                        end
                        for (integer i = 4; i < 8; i = i + 1) begin
                            agu_outer[i] <= {ADDR_W{1'b0}}; agu_cur[i] <= {ADDR_W{1'b0}};
                            agu_istride[i] <= 16'd0; agu_ostride[i] <= 16'd0;
                        end
                        r_cfg_override_dims    <= cfg_override_dims;
                        r_cfg_override_agu     <= cfg_override_agu;
                        r_cfg_override_scalars <= cfg_override_scalars;
                        r_cfg_bf16_in          <= cfg_bf16_in;
                        r_cfg_bf16_out         <= cfg_bf16_out;
                        r_cfg_in1_bcast        <= cfg_in1_bcast_row;
                        r_cfg_in2_bcast        <= cfg_in2_bcast_row;
                        r_cfg_use_inst_dtype   <= cfg_use_inst_dtype;
                        r_cfg_in1_use_out_st   <= cfg_in1_use_out_stride;
                        r_cfg_in2_use_out_st   <= cfg_in2_use_out_stride;
                        r_cfg_in1_u8_mask      <= cfg_in1_u8_mask;
                        r_cfg_allow_nonfinite  <= cfg_allow_nonfinite;
                        r_cfg_rows             <= cfg_rows;
                        r_cfg_cols             <= cfg_cols;
                        r_fp32_row_w           <= fp32_row_w_init;
                        r_bf16_row_w           <= bf16_row_w_init;
                        r_le4_fp32_w           <= last_col[16:2];
                        r_oob_u8lo_w           <= {2'd0, u8_row_num[16:4]};
                        r_oob_u8hi_w           <= {2'd0, bf16_row_num[16:4]};
                        r_cfg_agu_base[0]      <= cfg_agu0_base;
                        r_cfg_agu_base[1]      <= cfg_agu1_base;
                        r_cfg_agu_base[2]      <= cfg_agu2_base;
                        r_cfg_agu_base[3]      <= cfg_agu3_base;
                        r_cfg_in_ostride       <= init_in_ostride;
                        r_cfg_out_ostride      <= init_out_ostride;
                        r_cfg_srf0             <= cfg_srf0;
                        r_cfg_srf1             <= cfg_srf1;
                        if (cfg_override_agu) begin
                            agu_outer[0]   <= cfg_agu0_base; agu_cur[0] <= cfg_agu0_base;
                            agu_outer[1]   <= cfg_agu1_base; agu_cur[1] <= cfg_agu1_base;
                            agu_outer[2]   <= cfg_agu2_base; agu_cur[2] <= cfg_agu2_base;
                            agu_outer[3]   <= cfg_agu3_base; agu_cur[3] <= cfg_agu3_base;
                            agu_istride[0] <= cfg_bf16_in  ? 16'd1 : 16'd2;
                            agu_istride[1] <= cfg_bf16_in  ? 16'd1 : 16'd2;
                            agu_istride[2] <= cfg_bf16_in  ? 16'd1 : 16'd2;
                            agu_istride[3] <= cfg_bf16_out ? 16'd1 : 16'd2;
                            agu_ostride[0] <= init_ost0_w;
                            agu_ostride[1] <= init_ost1_w;
                            agu_ostride[2] <= init_ost2_w;
                            agu_ostride[3] <= init_ost3_w;
                            agu_ost_bad_bf16[0] <= init_in_bad_bf16;
                            agu_ost_bad_bf16[1] <= cfg_in1_bcast_row ? 1'b0 :
                                                   cfg_in1_u8_mask ? init_u8m_bad_bf16 :
                                                   cfg_in1_use_out_stride ? init_out_bad_bf16 : init_in_bad_bf16;
                            agu_ost_bad_bf16[2] <= cfg_in2_bcast_row ? 1'b0 :
                                                   cfg_in2_use_out_stride ? init_out_bad_bf16 : init_in_bad_bf16;
                            agu_ost_bad_bf16[3] <= init_out_bad_bf16;
                            agu_ost_bad_fp32[0] <= init_in_bad_fp32;
                            agu_ost_bad_fp32[1] <= cfg_in1_bcast_row ? 1'b0 :
                                                   cfg_in1_u8_mask ? init_u8m_bad_fp32 :
                                                   cfg_in1_use_out_stride ? init_out_bad_fp32 : init_in_bad_fp32;
                            agu_ost_bad_fp32[2] <= cfg_in2_bcast_row ? 1'b0 :
                                                   cfg_in2_use_out_stride ? init_out_bad_fp32 : init_in_bad_fp32;
                            agu_ost_bad_fp32[3] <= init_out_bad_fp32;
                        end else begin
                            agu_ost_bad_bf16 <= 4'd0;
                            agu_ost_bad_fp32 <= 4'd0;
                            for (integer i = 0; i < 4; i = i + 1) begin
                                agu_outer[i]   <= {ADDR_W{1'b0}};
                                agu_cur[i]     <= {ADDR_W{1'b0}};
                                agu_istride[i] <= 16'd0;
                                agu_ostride[i] <= 16'd0;
                            end
                        end
                        if (cfg_override_scalars) begin
                            srf[0] <= cfg_srf0;
                            srf[1] <= cfg_srf1;
                        end else begin
                            srf[0] <= 32'd0;
                            srf[1] <= 32'd0;
                        end
                    end
                end
                ST_RUN: begin
                    cycle_count <= cycle_count + 32'd1;
                    if (can_issue_0) begin
                        if (ctrl_fire && (alu_op == OP_HALT)) begin
                            ir0_valid <= 1'b0;
                            ir1_valid <= 1'b0;
                            state     <= ST_DRAIN;
                        end else if (mem_stride_fault || fast_int_bad || run_stride_fault_fire || !next_pc_ok) begin
                            fault_error <= 1'b1;
                            ir0_valid   <= 1'b0;
                            ir1_valid   <= 1'b0;
                            state       <= ST_DRAIN;
                        end else begin
                            pc        <= next_pc;
                            ir0_word  <= fetch_w0;
                            ir1_word  <= fetch_w1;
                            ir0_valid <= 1'b1;
                            ir1_valid <= fetch_v1;
                        end
                    end
                end
                ST_DRAIN: begin
                    cycle_count <= cycle_count + 32'd1;
                    if (!any_inflight) state <= ST_DONE;
                end
                ST_DONE: begin
                    if (done_ready) state <= ST_IDLE;
                end
                default: state <= ST_IDLE;
            endcase
`ifndef SYNTHESIS
            if (vrf_mem_wr_en && vrf_alu_wr_en) begin
                assert (vrf_mem_wr_addr != vrf_alu_wr_addr)
                    else $fatal(1, "LVT invariant fail: simultaneous MEM & ALU write to v%0d!", vrf_mem_wr_addr);
            end
            if (issue_dual) begin
                assert (is_mem_op(dec0_op) ^ is_mem_op(dec1_op))
                    else $fatal(1, "dual-issue invariant fail: same-group pair (%0d, %0d)!", dec0_op, dec1_op);
                assert (is_alu_op(dec0_op) ^ is_alu_op(dec1_op))
                    else $fatal(1, "dual-issue invariant fail: non-ALU partner (%0d, %0d)!", dec0_op, dec1_op);
            end
            assert (!(issue_dual && fold_l1_loop))
                else $fatal(1, "VPU invariant fail: simultaneous issue_dual and fold_l1_loop!");
            if (state == ST_DONE) begin
                assert (!st_valid && mem_wr_drained)
                    else $fatal(1, "VPU invariant fail: ST_DONE entered with non-empty store skid or undrained bridge write!");
            end
            if (state == ST_RUN) begin
                for (integer a = 0; a < 8; a = a + 1) begin
                    assert (agu_cur[a] == agu_add_sat(agu_outer[a], agu_col_w[a]))
                        else $fatal(1, "VPU invariant fail: agu_cur[%0d]=0x%04x != agu_add_sat(outer=0x%04x, col_w=0x%04x)!",
                                    a, agu_cur[a], agu_outer[a], agu_col_w[a]);
                end
                for (integer a = 0; a < 4; a = a + 1) begin
                    assert (agu_ost_bad_bf16[a] == ((agu_ostride[a] != 16'd0) && (agu_ostride[a] < r_bf16_row_w)))
                        else $fatal(1, "VPU invariant fail: agu_ost_bad_bf16[%0d] mismatch", a);
                    assert (agu_ost_bad_fp32[a] == ((agu_ostride[a] != 16'd0) && (agu_ostride[a] < r_fp32_row_w)))
                        else $fatal(1, "VPU invariant fail: agu_ost_bad_fp32[%0d] mismatch", a);
                end
            end
            if (task_start) begin
                assert (state == ST_IDLE && !start_valid)
                    else $fatal(1, "opennpu_vpu_8lane: task_start asserted while VPU active or starting");
            end
`endif
        end
    end
`ifndef SYNTHESIS
    // reset, hold, VSTREAM commit priority, and ST_RUN -> ST_DRAIN/ST_DONE transitions!
    reg [ADDR_W-1:0] dbg_agu_col_w [0:7];
    always @(posedge clk) begin
        if (!rst_n) begin
            for (integer a = 0; a < 8; a = a + 1) dbg_agu_col_w[a] <= {ADDR_W{1'b0}};
        end else begin
            if (state == ST_RUN || state == ST_DRAIN || state == ST_DONE) begin
                for (integer a = 0; a < 8; a = a + 1) begin
                    assert (agu_col_w[a] == dbg_agu_col_w[a])
                        else $fatal(1, "R9-P2-01 fail: agu_col_w[%0d]=0x%04x != shadow dbg_agu_col_w=0x%04x!",
                                    a, agu_col_w[a], dbg_agu_col_w[a]);
                    assert (agu_cur[a] == agu_add_sat(agu_outer[a], agu_col_w[a]))
                        else $fatal(1, "VPU invariant fail: agu_cur[%0d]=0x%04x != agu_add_sat(outer=0x%04x, col_w=0x%04x)!",
                                    a, agu_cur[a], agu_outer[a], agu_col_w[a]);
                end
            end
            if (vstream_done) begin
                if (vs_wb_reset_agu) begin
                    for (integer a = 0; a < 8; a = a + 1) begin
                        if ((vs_wb_s0_en  && (vs_wb_s0_agu  == a[2:0])) ||
                            (vs_wb_s1_en  && (vs_wb_s1_agu  == a[2:0])) ||
                            (vs_wb_s2_en  && (vs_wb_s2_agu  == a[2:0])) ||
                            (vs_wb_dst_en && (vs_wb_dst_agu == a[2:0])))
                            dbg_agu_col_w[a] <= {ADDR_W{1'b0}};
                    end
                end else begin
                    if (vs_wb_s0_en)  dbg_agu_col_w[vs_wb_s0_agu]  <= vs_wb_s0_colw;
                    if (vs_wb_s1_en)  dbg_agu_col_w[vs_wb_s1_agu]  <= vs_wb_s1_colw;
                    if (vs_wb_s2_en)  dbg_agu_col_w[vs_wb_s2_agu]  <= vs_wb_s2_colw;
                    if (vs_wb_dst_en) dbg_agu_col_w[vs_wb_dst_agu] <= vs_wb_dst_colw;
                end
            end else if (mem_fire) begin
                if (mem_op == OP_VLD) begin : dbg_vld_st
                    reg [ADDR_W-1:0] d_stp;
                    if (vld_is_8b)
                        d_stp = vld_cur_h8 ? {{(ADDR_W-1){1'b0}}, 1'b1} : {ADDR_W{1'b0}};
                    else if (r_cfg_override_agu && r_cfg_use_inst_dtype && (mem_agu_sel < 3'd4))
                        d_stp = mem_bf16 ? {{(ADDR_W-1){1'b0}}, 1'b1} : {{(ADDR_W-2){1'b0}}, 2'd2};
                    else
                        d_stp = agu_istride[mem_agu_sel][ADDR_W-1:0];
                    dbg_agu_col_w[mem_agu_sel] <= agu_add_sat(dbg_agu_col_w[mem_agu_sel], d_stp);
                end else if (mem_op == OP_VST) begin : dbg_vst_st
                    reg [ADDR_W-1:0] d_stp;
                    if (vst_is_16b)
                        d_stp = {{(ADDR_W-1){1'b0}}, 1'b1};
                    else if (vst_is_i8)
                        d_stp = vst_cur_h8 ? {{(ADDR_W-1){1'b0}}, 1'b1} : {ADDR_W{1'b0}};
                    else if (r_cfg_override_agu && r_cfg_use_inst_dtype && (mem_agu_sel < 3'd4))
                        d_stp = mem_bf16 ? {{(ADDR_W-1){1'b0}}, 1'b1} : {{(ADDR_W-2){1'b0}}, 2'd2};
                    else
                        d_stp = agu_istride[mem_agu_sel][ADDR_W-1:0];
                    dbg_agu_col_w[mem_agu_sel] <= agu_add_sat(dbg_agu_col_w[mem_agu_sel], d_stp);
                end
            end
            if (ctrl_fire) begin
                if (alu_op == OP_ASET_BASE) begin
                    if (r_cfg_override_agu && (alu_rd[2:0] < 3'd4))
                        dbg_agu_col_w[{1'b0, alu_rd[1:0]}] <= {ADDR_W{1'b0}};
                    else
                        dbg_agu_col_w[alu_rd[2:0]] <= {ADDR_W{1'b0}};
                end else if (alu_op == OP_LOOP_END) begin
                    if ((loop_taken && (loop_sel == 1'b0)) || (!loop_taken && (loop_sel == 1'b1) && !alu_flags[5])) begin
                        for (integer a = 0; a < 8; a = a + 1) dbg_agu_col_w[a] <= {ADDR_W{1'b0}};
                    end
                end
            end
            if (state == ST_IDLE && start_valid) begin
                for (integer a = 0; a < 8; a = a + 1) dbg_agu_col_w[a] <= {ADDR_W{1'b0}};
            end
        end
    end

    reg              dbg_rd_hold;
    reg [ADDR_W-1:0] dbg_rd_addr;
    reg              dbg_rd_bf16, dbg_rd_single;
    always @(posedge clk) begin
        if (!rst_n) begin
            dbg_rd_hold <= 1'b0; dbg_rd_addr <= {ADDR_W{1'b0}};
            dbg_rd_bf16 <= 1'b0; dbg_rd_single <= 1'b0;
        end else begin
            if (dbg_rd_hold) begin
                assert (mem_rd_valid && (mem_rd_addr == dbg_rd_addr) &&
                        (mem_rd_bf16 == dbg_rd_bf16) && (mem_rd_single_bank == dbg_rd_single))
                    else $fatal(1, "v10 R4-P1-01 invariant fail: mem_rd_valid/payload withdrawn while !mem_rd_ready!");
            end
            if ((state == ST_RUN) && !vstream_active && ir0_valid && ir1_valid && is_mem0 && is_alu1 && fast_src_int_bad) begin
                assert (!issue_dual)
                    else $fatal(1, "v10 R5-P1-01 invariant fail: reverse-order faulting fast IR1 dual-issued with IR0 MEM!");
            end
            dbg_rd_hold   <= mem_rd_valid && !mem_rd_ready;
            dbg_rd_addr   <= mem_rd_addr;
            dbg_rd_bf16   <= mem_rd_bf16;
            dbg_rd_single <= mem_rd_single_bank;
        end
    end
`endif
endmodule
