`timescale 1ns/1ps
module opennpu_seg_mmu #(
  parameter integer PA_W            = 40,
  parameter integer N_PORTS         = 6,
  parameter integer N_CTX           = 4,
  parameter integer DATA_W          = 128,
  parameter integer ID_W            = 4,
  parameter integer MAX_OUTSTANDING = 16
) (
  input  wire clk,
  input  wire rst_n,
  input  wire core_busy,

  // External AXI4-Lite slave (from PS8 HPM0_FPD)
  input  wire [11:0] s_axi_awaddr,
  input  wire [2:0]  s_axi_awprot,
  input  wire        s_axi_awvalid,
  output wire        s_axi_awready,
  input  wire [31:0] s_axi_wdata,
  input  wire [3:0]  s_axi_wstrb,
  input  wire        s_axi_wvalid,
  output wire        s_axi_wready,
  output wire [1:0]  s_axi_bresp,
  output wire        s_axi_bvalid,
  input  wire        s_axi_bready,
  input  wire [11:0] s_axi_araddr,
  input  wire [2:0]  s_axi_arprot,
  input  wire        s_axi_arvalid,
  output wire        s_axi_arready,
  output wire [31:0] s_axi_rdata,
  output wire [1:0]  s_axi_rresp,
  output wire        s_axi_rvalid,
  input  wire        s_axi_rready,

  // Forwarded AXI4-Lite master (0x000..0x0FF -> frozen core)
  output wire [11:0] core_s_axi_awaddr,
  output wire [2:0]  core_s_axi_awprot,
  output wire        core_s_axi_awvalid,
  input  wire        core_s_axi_awready,
  output wire [31:0] core_s_axi_wdata,
  output wire [3:0]  core_s_axi_wstrb,
  output wire        core_s_axi_wvalid,
  input  wire        core_s_axi_wready,
  input  wire [1:0]  core_s_axi_bresp,
  input  wire        core_s_axi_bvalid,
  output wire        core_s_axi_bready,
  output wire [11:0] core_s_axi_araddr,
  output wire [2:0]  core_s_axi_arprot,
  output wire        core_s_axi_arvalid,
  input  wire        core_s_axi_arready,
  input  wire [31:0] core_s_axi_rdata,
  input  wire [1:0]  core_s_axi_rresp,
  input  wire        core_s_axi_rvalid,
  output wire        core_s_axi_rready,

  // Core-side 32-bit VA AXI4 ports (packed across N_PORTS)
  input  wire [N_PORTS*32-1:0]          s_araddr,
  input  wire [N_PORTS*8-1:0]           s_arlen,
  input  wire [N_PORTS-1:0]             s_arvalid,
  output wire [N_PORTS-1:0]             s_arready,
  output wire [N_PORTS*DATA_W-1:0]      s_rdata,
  output wire [N_PORTS*2-1:0]           s_rresp,
  output wire [N_PORTS*ID_W-1:0]        s_rid,
  output wire [N_PORTS-1:0]             s_rlast,
  output wire [N_PORTS-1:0]             s_rvalid,
  input  wire [N_PORTS-1:0]             s_rready,

  input  wire [N_PORTS*32-1:0]          s_awaddr,
  input  wire [N_PORTS*8-1:0]           s_awlen,
  input  wire [N_PORTS-1:0]             s_awvalid,
  output wire [N_PORTS-1:0]             s_awready,
  input  wire [N_PORTS*DATA_W-1:0]      s_wdata,
  input  wire [N_PORTS*(DATA_W/8)-1:0]  s_wstrb,
  input  wire [N_PORTS-1:0]             s_wlast,
  input  wire [N_PORTS-1:0]             s_wvalid,
  output wire [N_PORTS-1:0]             s_wready,
  output wire [N_PORTS*2-1:0]           s_bresp,
  output wire [N_PORTS*ID_W-1:0]        s_bid,
  output wire [N_PORTS-1:0]             s_bvalid,
  input  wire [N_PORTS-1:0]             s_bready,

  // External PA_W-bit PA AXI4 ports (to PS8 HP0..HP3, HPC0..HPC1)
  output wire [N_PORTS*PA_W-1:0]        m_araddr,
  output wire [N_PORTS*8-1:0]           m_arlen,
  output wire [N_PORTS-1:0]             m_arvalid,
  input  wire [N_PORTS-1:0]             m_arready,
  input  wire [N_PORTS*DATA_W-1:0]      m_rdata,
  input  wire [N_PORTS*2-1:0]           m_rresp,
  input  wire [N_PORTS*ID_W-1:0]        m_rid,
  input  wire [N_PORTS-1:0]             m_rlast,
  input  wire [N_PORTS-1:0]             m_rvalid,
  output wire [N_PORTS-1:0]             m_rready,

  output wire [N_PORTS*PA_W-1:0]        m_awaddr,
  output wire [N_PORTS*8-1:0]           m_awlen,
  output wire [N_PORTS-1:0]             m_awvalid,
  input  wire [N_PORTS-1:0]             m_awready,
  output wire [N_PORTS*DATA_W-1:0]      m_wdata,
  output wire [N_PORTS*(DATA_W/8)-1:0]  m_wstrb,
  output wire [N_PORTS-1:0]             m_wlast,
  output wire [N_PORTS-1:0]             m_wvalid,
  input  wire [N_PORTS-1:0]             m_wready,
  input  wire [N_PORTS*2-1:0]           m_bresp,
  input  wire [N_PORTS*ID_W-1:0]        m_bid,
  input  wire [N_PORTS-1:0]             m_bvalid,
  output wire [N_PORTS-1:0]             m_bready,

  output wire                           mmu_fault_irq
);

  localparam integer STRB_W   = DATA_W / 8;
  localparam integer PA_HI_W  = PA_W - 24;
  localparam integer TBL_BITS = 10; // 4 contexts * 256 slots = 1024 entries
  localparam integer TBL_SIZE = (1 << TBL_BITS);
  localparam integer ORD_AW   = $clog2(MAX_OUTSTANDING);
  localparam [1:0]   RESP_OKAY   = 2'b00;
  localparam [1:0]   RESP_SLVERR = 2'b10;

  generate
    if (PA_W < 32 || PA_W > 48 ||
        N_CTX != 4 ||
        N_PORTS < 1 || N_PORTS > 8 ||
        MAX_OUTSTANDING < 2 || ((MAX_OUTSTANDING & (MAX_OUTSTANDING - 1)) != 0)) begin : g_illegal_param
      illegal_opennpu_axi4_seg_mmu_parameter_combination u_param_guard();
    end
  endgenerate

  // =========================================================================
  // Control / Status Registers & Fault Latch
  // =========================================================================
  reg        seg_enable;
  reg [1:0]  active_ctx;
  reg [1:0]  tbl_wr_ctx;

  reg        fault_sticky;
  reg        fault_unmapped;
  reg        fault_is_ro;
  reg        fault_is_wr;
  reg [1:0]  fault_ctx;
  reg [2:0]  fault_port;
  reg [31:0] fault_va;

  wire [N_PORTS-1:0] port_inflight;
  wire               any_inflight = |port_inflight;
  wire               hw_busy      = core_busy || any_inflight;

  // Fault pulses from per-port translation engines
  wire [N_PORTS-1:0] port_r_fault_pulse;
  wire [31:0]        port_r_fault_va [0:N_PORTS-1];
  wire [1:0]         port_r_fault_ctx[0:N_PORTS-1];

  wire [N_PORTS-1:0] port_w_fault_pulse;
  wire [N_PORTS-1:0] port_w_fault_ro;
  wire [31:0]        port_w_fault_va [0:N_PORTS-1];
  wire [1:0]         port_w_fault_ctx[0:N_PORTS-1];

  assign mmu_fault_irq = fault_sticky;

  // CSR readback copy of segment table (BRAM-friendly, 1024 x 26b)
  reg [25:0] mem_csr [0:TBL_SIZE-1];
  reg        tbl_wr_en;
  reg [9:0]  tbl_wr_addr;
  reg [25:0] tbl_wr_data;
  reg [25:0] csr_tbl_rdata;
  reg        fault_clear_pulse;

  reg        init_active_q;
  reg [9:0]  init_idx_q;
  wire       init_done    = !init_active_q;
  wire       bram_wr_en   = init_active_q || tbl_wr_en;
  wire [9:0] bram_wr_addr = init_active_q ? init_idx_q : tbl_wr_addr;
  wire [25:0] bram_wr_data = init_active_q ? 26'd0     : tbl_wr_data;

  // =========================================================================
  // AXI4-Lite Write Path (0x000..0x0FF -> core, 0x100..0xFFF -> MMU)
  // =========================================================================
  localparam [1:0] WST_IDLE      = 2'd0;
  localparam [1:0] WST_CORE_SEND = 2'd1;
  localparam [1:0] WST_CORE_RESP = 2'd2;
  localparam [1:0] WST_LOCAL_B   = 2'd3;

  reg [1:0]  wst;
  reg        aw_hold;
  reg [11:0] aw_addr_q;
  reg [2:0]  aw_prot_q;
  reg        w_hold;
  reg [31:0] w_data_q;
  reg [3:0]  w_strb_q;
  reg        core_aw_sent;
  reg        core_w_sent;
  reg [1:0]  local_bresp_q;

  assign s_axi_awready = (wst == WST_IDLE) && !aw_hold;
  assign s_axi_wready  = (wst == WST_IDLE) && !w_hold;

  assign core_s_axi_awaddr  = aw_addr_q;
  assign core_s_axi_awprot  = aw_prot_q;
  assign core_s_axi_awvalid = (wst == WST_CORE_SEND) && !core_aw_sent;
  assign core_s_axi_wdata   = w_data_q;
  assign core_s_axi_wstrb   = w_strb_q;
  assign core_s_axi_wvalid  = (wst == WST_CORE_SEND) && !core_w_sent;
  assign core_s_axi_bready  = (wst == WST_CORE_RESP) && s_axi_bready;

  assign s_axi_bvalid = (wst == WST_CORE_RESP) ? core_s_axi_bvalid :
                        (wst == WST_LOCAL_B)   ? 1'b1 : 1'b0;
  assign s_axi_bresp  = (wst == WST_CORE_RESP) ? core_s_axi_bresp : local_bresp_q;

  // Helper to check out-of-PA_W high bits on table write
  function automatic logic pa_high_bits_nonzero(input logic [23:0] pa_field);
    integer b;
    begin
      pa_high_bits_nonzero = 1'b0;
      for (b = PA_HI_W; b < 24; b = b + 1) begin
        if (pa_field[b]) pa_high_bits_nonzero = 1'b1;
      end
    end
  endfunction

  wire aw_take = s_axi_awvalid && s_axi_awready;
  wire w_take  = s_axi_wvalid  && s_axi_wready;
  wire wr_both_ready = (aw_hold || aw_take) && (w_hold || w_take);
  wire [11:0] wr_addr_eff = aw_hold ? aw_addr_q : s_axi_awaddr;
  wire [31:0] wr_data_eff = w_hold  ? w_data_q  : s_axi_wdata;
  wire [3:0]  wr_strb_eff = w_hold  ? w_strb_q  : s_axi_wstrb;

  always @(posedge clk) begin
    if (!rst_n) begin
      wst               <= WST_IDLE;
      aw_hold           <= 1'b0;
      aw_addr_q         <= 12'd0;
      aw_prot_q         <= 3'd0;
      w_hold            <= 1'b0;
      w_data_q          <= 32'd0;
      w_strb_q          <= 4'd0;
      core_aw_sent      <= 1'b0;
      core_w_sent       <= 1'b0;
      local_bresp_q     <= RESP_OKAY;
      seg_enable        <= 1'b0;
      active_ctx        <= 2'd0;
      tbl_wr_ctx        <= 2'd0;
      tbl_wr_en         <= 1'b0;
      tbl_wr_addr       <= 10'd0;
      tbl_wr_data       <= 26'd0;
      fault_clear_pulse <= 1'b0;
      init_active_q     <= 1'b1;
      init_idx_q        <= 10'd0;
    end else begin
      tbl_wr_en         <= 1'b0;
      fault_clear_pulse <= 1'b0;

      if (init_active_q) begin
        if (init_idx_q == 10'd1023) begin
          init_active_q <= 1'b0;
        end else begin
          init_idx_q <= init_idx_q + 10'd1;
        end
      end

      case (wst)
        WST_IDLE: begin
          if (aw_take) begin
            aw_hold   <= 1'b1;
            aw_addr_q <= s_axi_awaddr;
            aw_prot_q <= s_axi_awprot;
          end
          if (w_take) begin
            w_hold   <= 1'b1;
            w_data_q <= s_axi_wdata;
            w_strb_q <= s_axi_wstrb;
          end
          if (wr_both_ready) begin
            aw_hold <= 1'b0;
            w_hold  <= 1'b0;
            if (wr_addr_eff[11:8] == 4'h0) begin
              // Forward 0x000..0x0FF to frozen core
              core_aw_sent <= 1'b0;
              core_w_sent  <= 1'b0;
              wst          <= WST_CORE_SEND;
            end else if (wr_addr_eff == 12'h108) begin
              // MMU_CTRL
              if (wr_strb_eff != 4'hF) begin
                local_bresp_q <= RESP_SLVERR;
              end else if (init_active_q && wr_data_eff[0]) begin
                // Block enabling translation until reset invalidation sweep completes
                local_bresp_q <= RESP_SLVERR;
              end else if (hw_busy && ((wr_data_eff[0] != seg_enable) || (wr_data_eff[2:1] != active_ctx))) begin
                local_bresp_q <= RESP_SLVERR;
              end else begin
                seg_enable        <= wr_data_eff[0];
                active_ctx        <= wr_data_eff[2:1];
                tbl_wr_ctx        <= wr_data_eff[5:4];
                fault_clear_pulse <= wr_data_eff[3];
                local_bresp_q     <= RESP_OKAY;
              end
              wst <= WST_LOCAL_B;
            end else if ((wr_addr_eff[11:10] == 2'b01) && (wr_addr_eff[1:0] == 2'b00)) begin
              // 0x400..0x7FF segment table window (256 x 32b)
              if (wr_strb_eff != 4'hF) begin
                local_bresp_q <= RESP_SLVERR;
              end else if (init_active_q) begin
                local_bresp_q <= RESP_SLVERR;
              end else if (seg_enable && hw_busy && (tbl_wr_ctx == active_ctx)) begin
                local_bresp_q <= RESP_SLVERR;
              end else if ((|wr_data_eff[29:24]) || pa_high_bits_nonzero(wr_data_eff[23:0])) begin
                local_bresp_q <= RESP_SLVERR;
              end else begin
                tbl_wr_en     <= 1'b1;
                tbl_wr_addr   <= {tbl_wr_ctx, wr_addr_eff[9:2]};
                tbl_wr_data   <= {wr_data_eff[31], wr_data_eff[30], wr_data_eff[23:0]};
                local_bresp_q <= RESP_OKAY;
              end
              wst <= WST_LOCAL_B;
            end else begin
              // RO or unmapped CSR
              local_bresp_q <= RESP_SLVERR;
              wst           <= WST_LOCAL_B;
            end
          end
        end

        WST_CORE_SEND: begin
          if (core_s_axi_awvalid && core_s_axi_awready) core_aw_sent <= 1'b1;
          if (core_s_axi_wvalid  && core_s_axi_wready)  core_w_sent  <= 1'b1;
          if ((core_aw_sent || (core_s_axi_awvalid && core_s_axi_awready)) &&
              (core_w_sent  || (core_s_axi_wvalid  && core_s_axi_wready))) begin
            wst <= WST_CORE_RESP;
          end
        end

        WST_CORE_RESP: begin
          if (core_s_axi_bvalid && s_axi_bready) begin
            wst <= WST_IDLE;
          end
        end

        WST_LOCAL_B: begin
          if (s_axi_bready) begin
            wst <= WST_IDLE;
          end
        end
      endcase
    end
  end

  // CSR table mirror write (broadcast reset invalidation or CSR table write)
  always @(posedge clk) begin
    if (bram_wr_en) begin
      mem_csr[bram_wr_addr] <= bram_wr_data;
    end
  end

  // =========================================================================
  // AXI4-Lite Read Path (0x000..0x0FF -> core, 0x100..0xFFF -> MMU)
  // =========================================================================
  localparam [1:0] RST_IDLE      = 2'd0;
  localparam [1:0] RST_CORE_AR   = 2'd1;
  localparam [1:0] RST_CORE_R    = 2'd2;
  localparam [1:0] RST_LOCAL_R   = 2'd3;

  reg [1:0]  rst_st;
  reg [11:0] ar_addr_q;
  reg [2:0]  ar_prot_q;
  reg        local_is_tbl_q;
  reg [31:0] local_rdata_q;
  reg [1:0]  local_rresp_q;

  assign s_axi_arready = (rst_st == RST_IDLE) && !tbl_wr_en;

  assign core_s_axi_araddr  = ar_addr_q;
  assign core_s_axi_arprot  = ar_prot_q;
  assign core_s_axi_arvalid = (rst_st == RST_CORE_AR);
  assign core_s_axi_rready  = (rst_st == RST_CORE_R) && s_axi_rready;

  assign s_axi_rvalid = (rst_st == RST_CORE_R)  ? core_s_axi_rvalid :
                        (rst_st == RST_LOCAL_R) ? 1'b1 : 1'b0;
  assign s_axi_rdata  = (rst_st == RST_CORE_R)  ? core_s_axi_rdata :
                        local_is_tbl_q          ? {csr_tbl_rdata[25], csr_tbl_rdata[24], 6'd0, csr_tbl_rdata[23:0]} :
                                                  local_rdata_q;
  assign s_axi_rresp  = (rst_st == RST_CORE_R)  ? core_s_axi_rresp : local_rresp_q;

  /* OpenNPU v1.0 Wire-ABI hardware constant */ // OPENNPU_HW_ID_MMU
  wire [31:0] mmu_id_val     = 32'h4E32_4D55;
  /* OpenNPU v1.0 Wire-ABI hardware constant */ // OPENNPU_CAP_6PORT_40BIT = 0x64280100
  wire [31:0] mmu_cap_val    = {N_PORTS[3:0], N_CTX[3:0], PA_W[7:0], 16'd256};
  wire [31:0] mmu_ctrl_val   = {26'd0, tbl_wr_ctx, 1'b0, active_ctx, seg_enable};
  wire [31:0] mmu_status_val = {20'd0, fault_port[2], init_done, fault_port[1:0], fault_ctx, fault_is_wr, fault_is_ro, fault_unmapped, any_inflight, core_busy, fault_sticky};

  // Synchronous read from CSR mirror (1-cycle latency aligns with RST_LOCAL_R)
  always @(posedge clk) begin
    if (rst_st == RST_IDLE && !tbl_wr_en && s_axi_arvalid && !init_active_q && (s_axi_araddr[11:10] == 2'b01)) begin
      csr_tbl_rdata <= mem_csr[{tbl_wr_ctx, s_axi_araddr[9:2]}];
    end
  end

  always @(posedge clk) begin
    if (!rst_n) begin
      rst_st         <= RST_IDLE;
      ar_addr_q      <= 12'd0;
      ar_prot_q      <= 3'd0;
      local_is_tbl_q <= 1'b0;
      local_rdata_q  <= 32'd0;
      local_rresp_q  <= RESP_OKAY;
    end else begin
      case (rst_st)
        RST_IDLE: begin
          if (s_axi_arvalid && !tbl_wr_en) begin
            ar_addr_q <= s_axi_araddr;
            ar_prot_q <= s_axi_arprot;
            if (s_axi_araddr[11:8] == 4'h0) begin
              rst_st <= RST_CORE_AR;
            end else if ((s_axi_araddr[11:10] == 2'b01) && (s_axi_araddr[1:0] == 2'b00)) begin
              if (init_active_q) begin
                local_is_tbl_q <= 1'b0;
                local_rdata_q  <= 32'd0;
                local_rresp_q  <= RESP_SLVERR;
              end else begin
                local_is_tbl_q <= 1'b1;
                local_rresp_q  <= RESP_OKAY;
              end
              rst_st <= RST_LOCAL_R;
            end else begin
              local_is_tbl_q <= 1'b0;
              case (s_axi_araddr)
                12'h100: begin local_rdata_q <= mmu_id_val;     local_rresp_q <= RESP_OKAY; end
                12'h104: begin local_rdata_q <= mmu_cap_val;    local_rresp_q <= RESP_OKAY; end
                12'h108: begin local_rdata_q <= mmu_ctrl_val;   local_rresp_q <= RESP_OKAY; end
                12'h10C: begin local_rdata_q <= mmu_status_val; local_rresp_q <= RESP_OKAY; end
                12'h110: begin local_rdata_q <= fault_va;       local_rresp_q <= RESP_OKAY; end
                default: begin local_rdata_q <= 32'd0;          local_rresp_q <= RESP_SLVERR; end
              endcase
              rst_st <= RST_LOCAL_R;
            end
          end
        end

        RST_CORE_AR: begin
          if (core_s_axi_arready) begin
            rst_st <= RST_CORE_R;
          end
        end

        RST_CORE_R: begin
          if (core_s_axi_rvalid && s_axi_rready) begin
            rst_st <= RST_IDLE;
          end
        end

        RST_LOCAL_R: begin
          if (s_axi_rready) begin
            rst_st <= RST_IDLE;
          end
        end
      endcase
    end
  end

  // =========================================================================
  // Sticky Fault Aggregator (latches first fault across all N_PORTS)
  // =========================================================================
  integer fp_i;
  reg        any_new_fault;
  reg        new_fault_wr;
  reg        new_fault_ro;
  reg [2:0]  new_fault_port;
  reg [1:0]  new_fault_ctx;
  reg [31:0] new_fault_va;

  always @* begin
    any_new_fault  = 1'b0;
    new_fault_wr   = 1'b0;
    new_fault_ro   = 1'b0;
    new_fault_port = 3'd0;
    new_fault_ctx  = 2'd0;
    new_fault_va   = 32'd0;
    for (fp_i = 0; fp_i < N_PORTS; fp_i = fp_i + 1) begin
      if (!any_new_fault && port_w_fault_pulse[fp_i]) begin
        any_new_fault  = 1'b1;
        new_fault_wr   = 1'b1;
        new_fault_ro   = port_w_fault_ro[fp_i];
        new_fault_port = fp_i[2:0];
        new_fault_ctx  = port_w_fault_ctx[fp_i];
        new_fault_va   = port_w_fault_va[fp_i];
      end else if (!any_new_fault && port_r_fault_pulse[fp_i]) begin
        any_new_fault  = 1'b1;
        new_fault_wr   = 1'b0;
        new_fault_ro   = 1'b0;
        new_fault_port = fp_i[2:0];
        new_fault_ctx  = port_r_fault_ctx[fp_i];
        new_fault_va   = port_r_fault_va[fp_i];
      end
    end
  end

  always @(posedge clk) begin
    if (!rst_n) begin
      fault_sticky   <= 1'b0;
      fault_unmapped <= 1'b0;
      fault_is_ro    <= 1'b0;
      fault_is_wr    <= 1'b0;
      fault_ctx      <= 2'd0;
      fault_port     <= 3'd0;
      fault_va       <= 32'd0;
    end else if (fault_clear_pulse && !any_new_fault) begin
      fault_sticky   <= 1'b0;
      fault_unmapped <= 1'b0;
      fault_is_ro    <= 1'b0;
      fault_is_wr    <= 1'b0;
      fault_ctx      <= 2'd0;
      fault_port     <= 3'd0;
      fault_va       <= 32'd0;
    end else if (any_new_fault && (!fault_sticky || fault_clear_pulse)) begin
      fault_sticky   <= 1'b1;
      fault_unmapped <= !new_fault_ro;
      fault_is_ro    <= new_fault_ro;
      fault_is_wr    <= new_fault_wr;
      fault_ctx      <= new_fault_ctx;
      fault_port     <= new_fault_port;
      fault_va       <= new_fault_va;
    end
  end

  // =========================================================================
  // Per-Port Independent Full-RW AXI4 Translation Engines
  // (II=1 steady state; (2*N_PORTS+1) x 1024x26b BRAM replicas: N_PORTS mem_r + N_PORTS mem_w + 1 mem_csr)
  // =========================================================================
  genvar p;
  generate
    for (p = 0; p < N_PORTS; p = p + 1) begin : g_port
      // Dedicated simple-dual-port BRAMs per channel (1024 x 26b each, broadcast-written
      // by bram_wr_en during reset invalidation or CSR table programming)
      reg [25:0] mem_r [0:TBL_SIZE-1];
      reg [25:0] mem_w [0:TBL_SIZE-1];

      // Slice external & core port signals
      wire [31:0]      p_s_araddr  = s_araddr[p*32 +: 32];
      wire [7:0]       p_s_arlen   = s_arlen[p*8 +: 8];
      wire             p_s_arvalid = s_arvalid[p];
      wire             p_s_rready  = s_rready[p];

      wire [31:0]      p_s_awaddr  = s_awaddr[p*32 +: 32];
      wire [7:0]       p_s_awlen   = s_awlen[p*8 +: 8];
      wire             p_s_awvalid = s_awvalid[p];
      wire [DATA_W-1:0] p_s_wdata  = s_wdata[p*DATA_W +: DATA_W];
      wire [STRB_W-1:0] p_s_wstrb  = s_wstrb[p*STRB_W +: STRB_W];
      wire             p_s_wlast   = s_wlast[p];
      wire             p_s_wvalid  = s_wvalid[p];
      wire             p_s_bready  = s_bready[p];

      wire             p_m_arready = m_arready[p];
      wire [DATA_W-1:0] p_m_rdata  = m_rdata[p*DATA_W +: DATA_W];
      wire [1:0]       p_m_rresp   = m_rresp[p*2 +: 2];
      wire [ID_W-1:0]  p_m_rid     = m_rid[p*ID_W +: ID_W];
      wire             p_m_rlast   = m_rlast[p];
      wire             p_m_rvalid  = m_rvalid[p];

      wire             p_m_awready = m_awready[p];
      wire             p_m_wready  = m_wready[p];
      wire [1:0]       p_m_bresp   = m_bresp[p*2 +: 2];
      wire [ID_W-1:0]  p_m_bid     = m_bid[p*ID_W +: ID_W];
      wire             p_m_bvalid  = m_bvalid[p];

      // ---------------------------------------------------------------------
      // Read Translation Pipeline (AR -> 1-cycle BRAM -> m_ar or fault -> R)
      // ---------------------------------------------------------------------
      // L is the synchronous RAM output plus one overflow slot. If Q
      // stalls on a refill, save the OLD L payload ahead of the new
      // lookup. Only Q decides translation faults and reserves order.
      reg        r_l_valid, r_skid_valid;
      reg [68:0] r_skid;
      reg [31:0] r_l_va;
      reg [7:0]  r_l_len;
      reg        r_l_seg_en;
      reg [1:0]  r_l_ctx;
      reg [25:0] r_l_entry;
      reg        r_s1_valid;
      reg [31:0] r_s1_va;
      reg [7:0]  r_s1_len;
      reg        r_s1_seg_en;
      reg [1:0]  r_s1_ctx;
      reg [25:0] r_s1_entry;

      // Read ordering FIFO: {is_fault[8], len[7:0]}
      reg [8:0]        r_ord_mem [0:MAX_OUTSTANDING-1];
      reg [ORD_AW:0]   r_ord_wr_ptr;
      reg [ORD_AW:0]   r_ord_rd_ptr;
      wire [ORD_AW:0]  r_ord_cnt   = r_ord_wr_ptr - r_ord_rd_ptr;
      wire             r_ord_empty = (r_ord_cnt == 0);
      wire             r_ord_full  = (r_ord_cnt == MAX_OUTSTANDING[ORD_AW:0]);
      wire [8:0]       r_ord_head  = r_ord_mem[r_ord_rd_ptr[ORD_AW-1:0]];
      wire             r_head_flt  = r_ord_head[8];
      wire [7:0]       r_head_len  = r_ord_head[7:0];

      wire r_s1_is_fault = r_s1_valid && r_s1_seg_en && !r_s1_entry[25];
      wire r_s1_is_real  = r_s1_valid && !r_s1_is_fault;

      wire p_m_arvalid_int = r_s1_is_real && !r_ord_full;
      wire r_s1_fire_real  = p_m_arvalid_int && p_m_arready;
      wire r_s1_fire_fault = r_s1_is_fault && !r_ord_full;
      wire r_s1_advance    = r_s1_fire_real || r_s1_fire_fault;

      wire r_q_space       = !r_s1_valid || r_s1_advance;
      wire r_l_space       = !r_skid_valid;
      wire p_s_arready_int = rst_n && init_done && !tbl_wr_en && r_l_space;
      wire r_s0_fire       = p_s_arvalid && p_s_arready_int;

      assign s_arready[p] = p_s_arready_int;
      assign m_arvalid[p] = p_m_arvalid_int;
      assign m_arlen[p*8 +: 8] = r_s1_len;
      assign m_araddr[p*PA_W +: PA_W] = r_s1_seg_en
          ? {r_s1_entry[PA_HI_W-1:0], r_s1_va[23:0]}
          : {{(PA_W-32){1'b0}}, r_s1_va};

      assign port_r_fault_pulse[p] = r_s1_fire_fault;
      assign port_r_fault_va[p]    = r_s1_va;
      assign port_r_fault_ctx[p]   = r_s1_ctx;

      // Read return mux (strict in-order)
      reg [7:0] r_syn_cnt;
      assign m_rready[p] = !r_ord_empty && !r_head_flt && p_s_rready;
      wire r_ret_real_fire  = !r_ord_empty && !r_head_flt && p_m_rvalid && p_s_rready;
      wire r_ret_fault_fire = !r_ord_empty &&  r_head_flt && p_s_rready;
      wire r_ret_fault_last = (r_syn_cnt == r_head_len);
      wire r_ord_pop        = (r_ret_real_fire && p_m_rlast) || (r_ret_fault_fire && r_ret_fault_last);

      assign s_rvalid[p]               = !r_ord_empty && (r_head_flt ? 1'b1 : p_m_rvalid);
      assign s_rdata[p*DATA_W +: DATA_W] = r_head_flt ? {DATA_W{1'b0}} : p_m_rdata;
      assign s_rresp[p*2 +: 2]         = r_head_flt ? RESP_SLVERR : p_m_rresp;
      assign s_rid[p*ID_W +: ID_W]     = r_head_flt ? {ID_W{1'b0}} : p_m_rid;
      assign s_rlast[p]                = r_head_flt ? r_ret_fault_last : p_m_rlast;

      always @(posedge clk) begin
        if (bram_wr_en) begin
          mem_r[bram_wr_addr] <= bram_wr_data;
        end
        if (r_s0_fire) begin
          r_l_entry <= mem_r[{active_ctx, p_s_araddr[31:24]}];
        end
      end

      always @(posedge clk) begin
        if (!rst_n) begin
          r_l_valid    <= 1'b0;
          r_skid_valid <= 1'b0;
          r_s1_valid   <= 1'b0;
          r_s1_va      <= 32'd0;
          r_s1_len     <= 8'd0;
          r_s1_seg_en  <= 1'b0;
          r_s1_ctx     <= 2'd0;
          r_ord_wr_ptr <= {(ORD_AW+1){1'b0}};
          r_ord_rd_ptr <= {(ORD_AW+1){1'b0}};
          r_syn_cnt    <= 8'd0;
        end else begin
          // Full implies L valid. On the first drain after full,
          // Q takes the skid and L keeps the younger RAM response.
          if (r_q_space) begin
            r_skid_valid <= 1'b0;
            r_l_valid <= r_skid_valid || r_s0_fire;
          end else if (r_s0_fire) begin
            r_l_valid <= 1'b1;
            r_skid_valid <= r_l_valid;
            r_skid <= {r_l_entry, r_l_va, r_l_len, r_l_seg_en, r_l_ctx};
          end
          if (r_s0_fire) begin
            r_l_va     <= p_s_araddr;
            r_l_len    <= p_s_arlen;
            r_l_seg_en <= seg_enable;
            r_l_ctx    <= active_ctx;
          end
          if (r_q_space) begin
            r_s1_valid  <= r_l_valid;
            {r_s1_entry, r_s1_va, r_s1_len, r_s1_seg_en, r_s1_ctx} <=
                r_skid_valid ? r_skid : {r_l_entry, r_l_va, r_l_len, r_l_seg_en, r_l_ctx};
          end

          if (r_s1_fire_real || r_s1_fire_fault) begin
            r_ord_mem[r_ord_wr_ptr[ORD_AW-1:0]] <= {r_s1_fire_fault, r_s1_len};
            r_ord_wr_ptr <= r_ord_wr_ptr + {{ORD_AW{1'b0}}, 1'b1};
          end

          if (r_ord_pop) begin
            r_ord_rd_ptr <= r_ord_rd_ptr + {{ORD_AW{1'b0}}, 1'b1};
            r_syn_cnt    <= 8'd0;
          end else if (r_ret_fault_fire) begin
            r_syn_cnt <= r_syn_cnt + 8'd1;
          end
        end
      end

      // ---------------------------------------------------------------------
      // Write Translation Pipeline (AW -> 1-cycle BRAM -> m_aw or fault -> W -> B)
      // ---------------------------------------------------------------------
      // L is the synchronous RAM output plus one overflow slot. If Q
      // stalls on a refill, save the OLD L payload ahead of the new
      // lookup. Only Q decides translation faults and reserves order.
      reg        w_l_valid, w_skid_valid;
      reg [68:0] w_skid;
      reg [31:0] w_l_va;
      reg [7:0]  w_l_len;
      reg        w_l_seg_en;
      reg [1:0]  w_l_ctx;
      reg [25:0] w_l_entry;
      reg        w_s1_valid;
      reg [31:0] w_s1_va;
      reg [7:0]  w_s1_len;
      reg        w_s1_seg_en;
      reg [1:0]  w_s1_ctx;
      reg [25:0] w_s1_entry;

      // W-channel ordering FIFO: {is_fault[8], len[7:0]}
      reg [8:0]        w_ord_mem [0:MAX_OUTSTANDING-1];
      reg [ORD_AW:0]   w_ord_wr_ptr;
      reg [ORD_AW:0]   w_ord_rd_ptr;
      wire [ORD_AW:0]  w_ord_cnt   = w_ord_wr_ptr - w_ord_rd_ptr;
      wire             w_ord_empty = (w_ord_cnt == 0);
      wire             w_ord_full  = (w_ord_cnt == MAX_OUTSTANDING[ORD_AW:0]);
      wire [8:0]       w_ord_head  = w_ord_mem[w_ord_rd_ptr[ORD_AW-1:0]];
      wire             w_head_flt  = w_ord_head[8];
      wire [7:0]       w_head_len  = w_ord_head[7:0];

      // B-channel ordering FIFO: {is_fault[0]}
      reg              b_ord_mem [0:MAX_OUTSTANDING-1];
      reg [ORD_AW:0]   b_ord_wr_ptr;
      reg [ORD_AW:0]   b_ord_rd_ptr;
      wire [ORD_AW:0]  b_ord_cnt   = b_ord_wr_ptr - b_ord_rd_ptr;
      wire             b_ord_empty = (b_ord_cnt == 0);
      wire             b_ord_full  = (b_ord_cnt == MAX_OUTSTANDING[ORD_AW:0]);
      wire             b_head_flt  = b_ord_mem[b_ord_rd_ptr[ORD_AW-1:0]];

      // Tracks completed faulted W bursts so synthetic B NEVER precedes WLAST
      reg [ORD_AW:0]   b_flt_w_done_cnt;

      wire w_s1_unmapped = w_s1_valid && w_s1_seg_en && !w_s1_entry[25];
      wire w_s1_ro_fault = w_s1_valid && w_s1_seg_en &&  w_s1_entry[25] && w_s1_entry[24];
      wire w_s1_is_fault = w_s1_unmapped || w_s1_ro_fault;
      wire w_s1_is_real  = w_s1_valid && !w_s1_is_fault;

      // so downstream m_wvalid can be presented BEFORE m_awready without deadlocking slaves
      // that wait for WVALID before asserting AWREADY.
      reg  w_s1_ord_pushed;
      wire wb_fifos_ok     = !w_ord_full && !b_ord_full;
      wire w_s1_push_real  = w_s1_is_real && !w_s1_ord_pushed && wb_fifos_ok;
      wire w_s1_ord_ready  = w_s1_ord_pushed || wb_fifos_ok;
      wire p_m_awvalid_int = w_s1_is_real && w_s1_ord_ready;
      wire w_s1_fire_real  = p_m_awvalid_int && p_m_awready;
      wire w_s1_fire_fault = w_s1_is_fault && wb_fifos_ok;
      wire w_s1_advance    = w_s1_fire_real || w_s1_fire_fault;

      wire w_q_space       = !w_s1_valid || w_s1_advance;
      wire w_l_space       = !w_skid_valid;
      wire p_s_awready_int = rst_n && init_done && !tbl_wr_en && w_l_space;
      wire w_s0_fire       = p_s_awvalid && p_s_awready_int;

      assign s_awready[p] = p_s_awready_int;
      assign m_awvalid[p] = p_m_awvalid_int;
      assign m_awlen[p*8 +: 8] = w_s1_len;
      assign m_awaddr[p*PA_W +: PA_W] = w_s1_seg_en
          ? {w_s1_entry[PA_HI_W-1:0], w_s1_va[23:0]}
          : {{(PA_W-32){1'b0}}, w_s1_va};

      assign port_w_fault_pulse[p] = w_s1_fire_fault;
      assign port_w_fault_ro[p]    = w_s1_ro_fault;
      assign port_w_fault_va[p]    = w_s1_va;
      assign port_w_fault_ctx[p]   = w_s1_ctx;

      // W-channel router (strict in-order; faulted writes sink internally, 0 DDR writes)
      reg [7:0] w_syn_cnt;
      wire tx_ready;
      wire tx_valid = !w_ord_empty && !w_head_flt && p_s_wvalid;
      wire w_real_fire  = tx_valid && tx_ready;
      wire w_fault_fire = !w_ord_empty && w_head_flt && p_s_wvalid;
      wire w_ord_pop    = (w_real_fire || w_fault_fire) && p_s_wlast;
      wire w_flt_done   = w_fault_fire && p_s_wlast;
      assign s_wready[p] = !w_ord_empty && (w_head_flt || tx_ready);
      assign tx_ready = p_m_wready;
      assign m_wvalid[p] = tx_valid;
      assign m_wdata[p*DATA_W +: DATA_W] = p_s_wdata;
      assign m_wstrb[p*STRB_W +: STRB_W] = p_s_wstrb;
      assign m_wlast[p] = p_s_wlast;
      wire b_flt_ready   = (b_flt_w_done_cnt != 0);
      wire b_real_fire   = !b_ord_empty && !b_head_flt && p_m_bvalid && p_s_bready;
      wire b_fault_fire  = !b_ord_empty &&  b_head_flt && b_flt_ready && p_s_bready;
      wire b_ord_pop     = b_real_fire || b_fault_fire;

      assign s_bvalid[p]           = !b_ord_empty && (b_head_flt ? b_flt_ready : p_m_bvalid);
      assign m_bready[p]           = !b_ord_empty && !b_head_flt && p_s_bready;
      assign s_bresp[p*2 +: 2]     = b_head_flt ? RESP_SLVERR : p_m_bresp;
      assign s_bid[p*ID_W +: ID_W] = b_head_flt ? {ID_W{1'b0}} : p_m_bid;

      assign port_inflight[p] = p_s_arvalid || p_s_awvalid || p_s_wvalid ||
                                r_l_valid || w_l_valid || r_skid_valid || w_skid_valid ||
                                r_s1_valid || !r_ord_empty ||
                                w_s1_valid || !w_ord_empty || !b_ord_empty;

      always @(posedge clk) begin
        if (bram_wr_en) begin
          mem_w[bram_wr_addr] <= bram_wr_data;
        end
        if (w_s0_fire) begin
          w_l_entry <= mem_w[{active_ctx, p_s_awaddr[31:24]}];
        end
      end

      always @(posedge clk) begin
        if (!rst_n) begin
          w_l_valid    <= 1'b0;
          w_skid_valid <= 1'b0;
          w_s1_valid       <= 1'b0;
          w_s1_ord_pushed  <= 1'b0;
          w_s1_va          <= 32'd0;
          w_s1_len         <= 8'd0;
          w_s1_seg_en      <= 1'b0;
          w_s1_ctx         <= 2'd0;
          w_ord_wr_ptr     <= {(ORD_AW+1){1'b0}};
          w_ord_rd_ptr     <= {(ORD_AW+1){1'b0}};
          b_ord_wr_ptr     <= {(ORD_AW+1){1'b0}};
          b_ord_rd_ptr     <= {(ORD_AW+1){1'b0}};
          w_syn_cnt        <= 8'd0;
          b_flt_w_done_cnt <= {(ORD_AW+1){1'b0}};
        end else begin
          // Full implies L valid. On the first drain after full,
          // Q takes the skid and L keeps the younger RAM response.
          if (w_q_space) begin
            w_skid_valid <= 1'b0;
            w_l_valid <= w_skid_valid || w_s0_fire;
          end else if (w_s0_fire) begin
            w_l_valid <= 1'b1;
            w_skid_valid <= w_l_valid;
            w_skid <= {w_l_entry, w_l_va, w_l_len, w_l_seg_en, w_l_ctx};
          end
          if (w_s0_fire) begin
            w_l_va     <= p_s_awaddr;
            w_l_len    <= p_s_awlen;
            w_l_seg_en <= seg_enable;
            w_l_ctx    <= active_ctx;
          end
          if (w_q_space) begin
            w_s1_valid  <= w_l_valid;
            {w_s1_entry, w_s1_va, w_s1_len, w_s1_seg_en, w_s1_ctx} <=
                w_skid_valid ? w_skid : {w_l_entry, w_l_va, w_l_len, w_l_seg_en, w_l_ctx};
            w_s1_ord_pushed <= 1'b0;
          end else if (w_s1_push_real) begin
            w_s1_ord_pushed <= 1'b1;
          end

          if (w_s1_push_real || w_s1_fire_fault) begin
            w_ord_mem[w_ord_wr_ptr[ORD_AW-1:0]] <= {w_s1_fire_fault, w_s1_len};
            w_ord_wr_ptr <= w_ord_wr_ptr + {{ORD_AW{1'b0}}, 1'b1};
            b_ord_mem[b_ord_wr_ptr[ORD_AW-1:0]] <= w_s1_fire_fault;
            b_ord_wr_ptr <= b_ord_wr_ptr + {{ORD_AW{1'b0}}, 1'b1};
          end

          if (w_ord_pop) begin
            w_ord_rd_ptr <= w_ord_rd_ptr + {{ORD_AW{1'b0}}, 1'b1};
            w_syn_cnt    <= 8'd0;
          end else if (w_fault_fire) begin
            w_syn_cnt <= w_syn_cnt + 8'd1;
          end

          if (b_ord_pop) begin
            b_ord_rd_ptr <= b_ord_rd_ptr + {{ORD_AW{1'b0}}, 1'b1};
          end

          case ({w_flt_done, b_fault_fire})
            2'b10:   b_flt_w_done_cnt <= b_flt_w_done_cnt + {{ORD_AW{1'b0}}, 1'b1};
            2'b01:   b_flt_w_done_cnt <= b_flt_w_done_cnt - {{ORD_AW{1'b0}}, 1'b1};
            default: b_flt_w_done_cnt <= b_flt_w_done_cnt;
          endcase
        end
      end

`ifndef SYNTHESIS
      // 16-byte board beats. A split happens upstream, before translation.
      function automatic legal_burst(input [11:0] offset, input [7:0] len);
        legal_burst = (offset[3:0] == 0) && !len[7] &&
                      (({1'b0,offset} + {1'b0,len,4'b0} + 13'd16) <= 13'd4096);
      endfunction
      reg [7:0] dbg_r_beat, dbg_w_beat;
      always @(posedge clk) begin
        if (!rst_n) begin
          dbg_r_beat <= 0;
          dbg_w_beat <= 0;
        end else begin
          assert (!r_skid_valid || (r_l_valid && !r_s0_fire)) else $fatal(1,"AR skid overflow");
          assert (!w_skid_valid || (w_l_valid && !w_s0_fire)) else $fatal(1,"AW skid overflow");
          if (DATA_W == 128) begin
            if (r_s0_fire) assert (legal_burst(p_s_araddr[11:0],p_s_arlen)) else $fatal(1,"illegal AR");
            if (w_s0_fire) assert (legal_burst(p_s_awaddr[11:0],p_s_awlen)) else $fatal(1,"illegal AW");
            if (r_s1_fire_real) assert (legal_burst(m_araddr[p*PA_W +: 12],r_s1_len)) else $fatal(1,"illegal PA AR");
            if (w_s1_fire_real) assert (legal_burst(m_awaddr[p*PA_W +: 12],w_s1_len)) else $fatal(1,"illegal PA AW");
          end
          if (r_ret_real_fire) begin
            assert (p_m_rlast == (dbg_r_beat == r_head_len)) else $fatal(1,"RLAST");
            dbg_r_beat <= p_m_rlast ? 0 : dbg_r_beat + 8'd1;
          end
          if (w_real_fire || w_fault_fire) begin
            assert (p_s_wlast == (dbg_w_beat == w_head_len)) else $fatal(1,"WLAST");
            dbg_w_beat <= p_s_wlast ? 0 : dbg_w_beat + 8'd1;
          end
          assert (!w_s1_ord_pushed || w_s1_is_real) else $fatal(1,"stale AW reservation");
          assert (b_flt_w_done_cnt <= b_ord_cnt) else $fatal(1,"early synthetic B");
        end
      end

      // Live AXI4 protocol invariant assertions (verified under Verilator --assert)
      reg             dbg_mar_hold, dbg_maw_hold;
      reg [PA_W-1:0]  dbg_mar_addr, dbg_maw_addr;
      reg [7:0]       dbg_mar_len,  dbg_maw_len;
      always @(posedge clk) begin
        if (!rst_n) begin
          dbg_mar_hold <= 1'b0;
          dbg_maw_hold <= 1'b0;
          dbg_mar_addr <= {PA_W{1'b0}};
          dbg_maw_addr <= {PA_W{1'b0}};
          dbg_mar_len  <= 8'd0;
          dbg_maw_len  <= 8'd0;
        end else begin
          if (dbg_mar_hold) begin
            assert (p_m_arvalid_int &&
                    (m_araddr[p*PA_W +: PA_W] == dbg_mar_addr) &&
                    (m_arlen[p*8 +: 8] == dbg_mar_len))
              else $error("opennpu_seg_mmu port %0d: m_ar payload changed during stall!", p);
          end
          if (dbg_maw_hold) begin
            assert (p_m_awvalid_int &&
                    (m_awaddr[p*PA_W +: PA_W] == dbg_maw_addr) &&
                    (m_awlen[p*8 +: 8] == dbg_maw_len))
              else $error("opennpu_seg_mmu port %0d: m_aw payload changed during stall!", p);
          end
          if (w_flt_done) begin
            assert (w_syn_cnt == w_head_len)
              else $error("opennpu_seg_mmu port %0d: faulted WLAST beat count (%0d) != AWLEN (%0d)!", p, w_syn_cnt, w_head_len);
          end
          dbg_mar_hold <= p_m_arvalid_int && !p_m_arready;
          dbg_mar_addr <= m_araddr[p*PA_W +: PA_W];
          dbg_mar_len  <= m_arlen[p*8 +: 8];
          dbg_maw_hold <= p_m_awvalid_int && !p_m_awready;
          dbg_maw_addr <= m_awaddr[p*PA_W +: PA_W];
          dbg_maw_len  <= m_awlen[p*8 +: 8];
        end
      end
`endif
    end
  endgenerate

endmodule
