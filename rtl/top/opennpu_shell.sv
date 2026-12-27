`timescale 1ns/1ps
module opennpu_shell #(
  parameter integer MAX_BURST_BEATS = 128,
  parameter integer PA_W            = 40
) (
  input wire mat_clk,
  input wire core_clk,
  input wire core_resetn,

  // S_AXI (AXI4-Lite Control, 19 ports)
  input wire [11:0] s_axi_awaddr,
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

  // M_AXI (Port 0: HP0, Full 128-bit RW AXI4, 40-bit PA, 37 ports)
  output wire [PA_W-1:0] m_axi_araddr,
  output wire [7:0]      m_axi_arlen,
  output wire [2:0]      m_axi_arsize,
  output wire [1:0]      m_axi_arburst,
  output wire [3:0]      m_axi_arid,
  output wire            m_axi_arlock,
  output wire [3:0]      m_axi_arcache,
  output wire [2:0]      m_axi_arprot,
  output wire [3:0]      m_axi_arqos,
  output wire            m_axi_arvalid,
  input  wire            m_axi_arready,
  input  wire [127:0]    m_axi_rdata,
  input  wire [1:0]      m_axi_rresp,
  input  wire [3:0]      m_axi_rid,
  input  wire            m_axi_rlast,
  input  wire            m_axi_rvalid,
  output wire            m_axi_rready,
  output wire [PA_W-1:0] m_axi_awaddr,
  output wire [7:0]      m_axi_awlen,
  output wire [2:0]      m_axi_awsize,
  output wire [1:0]      m_axi_awburst,
  output wire [3:0]      m_axi_awid,
  output wire            m_axi_awlock,
  output wire [3:0]      m_axi_awcache,
  output wire [2:0]      m_axi_awprot,
  output wire [3:0]      m_axi_awqos,
  output wire            m_axi_awvalid,
  input  wire            m_axi_awready,
  output wire [127:0]    m_axi_wdata,
  output wire [15:0]     m_axi_wstrb,
  output wire            m_axi_wlast,
  output wire            m_axi_wvalid,
  input  wire            m_axi_wready,
  input  wire [1:0]      m_axi_bresp,
  input  wire [3:0]      m_axi_bid,
  input  wire            m_axi_bvalid,
  output wire            m_axi_bready,

  // M_AXI_HP1 (Port 1: HP1, Full 128-bit RW AXI4, 40-bit PA, 37 ports)
  output wire [PA_W-1:0] hp1_araddr,
  output wire [7:0]      hp1_arlen,
  output wire [2:0]      hp1_arsize,
  output wire [1:0]      hp1_arburst,
  output wire [3:0]      hp1_arid,
  output wire            hp1_arlock,
  output wire [3:0]      hp1_arcache,
  output wire [2:0]      hp1_arprot,
  output wire [3:0]      hp1_arqos,
  output wire            hp1_arvalid,
  input  wire            hp1_arready,
  input  wire [127:0]    hp1_rdata,
  input  wire [1:0]      hp1_rresp,
  input  wire [3:0]      hp1_rid,
  input  wire            hp1_rlast,
  input  wire            hp1_rvalid,
  output wire            hp1_rready,
  output wire [PA_W-1:0] hp1_awaddr,
  output wire [7:0]      hp1_awlen,
  output wire [2:0]      hp1_awsize,
  output wire [1:0]      hp1_awburst,
  output wire [3:0]      hp1_awid,
  output wire            hp1_awlock,
  output wire [3:0]      hp1_awcache,
  output wire [2:0]      hp1_awprot,
  output wire [3:0]      hp1_awqos,
  output wire            hp1_awvalid,
  input  wire            hp1_awready,
  output wire [127:0]    hp1_wdata,
  output wire [15:0]     hp1_wstrb,
  output wire            hp1_wlast,
  output wire            hp1_wvalid,
  input  wire            hp1_wready,
  input  wire [1:0]      hp1_bresp,
  input  wire [3:0]      hp1_bid,
  input  wire            hp1_bvalid,
  output wire            hp1_bready,

  // M_AXI_HP2 (Port 2: HP2, Full 128-bit RW AXI4, 40-bit PA, 37 ports)
  output wire [PA_W-1:0] hp2_araddr,
  output wire [7:0]      hp2_arlen,
  output wire [2:0]      hp2_arsize,
  output wire [1:0]      hp2_arburst,
  output wire [3:0]      hp2_arid,
  output wire            hp2_arlock,
  output wire [3:0]      hp2_arcache,
  output wire [2:0]      hp2_arprot,
  output wire [3:0]      hp2_arqos,
  output wire            hp2_arvalid,
  input  wire            hp2_arready,
  input  wire [127:0]    hp2_rdata,
  input  wire [1:0]      hp2_rresp,
  input  wire [3:0]      hp2_rid,
  input  wire            hp2_rlast,
  input  wire            hp2_rvalid,
  output wire            hp2_rready,
  output wire [PA_W-1:0] hp2_awaddr,
  output wire [7:0]      hp2_awlen,
  output wire [2:0]      hp2_awsize,
  output wire [1:0]      hp2_awburst,
  output wire [3:0]      hp2_awid,
  output wire            hp2_awlock,
  output wire [3:0]      hp2_awcache,
  output wire [2:0]      hp2_awprot,
  output wire [3:0]      hp2_awqos,
  output wire            hp2_awvalid,
  input  wire            hp2_awready,
  output wire [127:0]    hp2_wdata,
  output wire [15:0]     hp2_wstrb,
  output wire            hp2_wlast,
  output wire            hp2_wvalid,
  input  wire            hp2_wready,
  input  wire [1:0]      hp2_bresp,
  input  wire [3:0]      hp2_bid,
  input  wire            hp2_bvalid,
  output wire            hp2_bready,

  // M_AXI_HP3 (Port 3: HP3, Full 128-bit RW AXI4, 40-bit PA, 37 ports)
  output wire [PA_W-1:0] hp3_araddr,
  output wire [7:0]      hp3_arlen,
  output wire [2:0]      hp3_arsize,
  output wire [1:0]      hp3_arburst,
  output wire [3:0]      hp3_arid,
  output wire            hp3_arlock,
  output wire [3:0]      hp3_arcache,
  output wire [2:0]      hp3_arprot,
  output wire [3:0]      hp3_arqos,
  output wire            hp3_arvalid,
  input  wire            hp3_arready,
  input  wire [127:0]    hp3_rdata,
  input  wire [1:0]      hp3_rresp,
  input  wire [3:0]      hp3_rid,
  input  wire            hp3_rlast,
  input  wire            hp3_rvalid,
  output wire            hp3_rready,
  output wire [PA_W-1:0] hp3_awaddr,
  output wire [7:0]      hp3_awlen,
  output wire [2:0]      hp3_awsize,
  output wire [1:0]      hp3_awburst,
  output wire [3:0]      hp3_awid,
  output wire            hp3_awlock,
  output wire [3:0]      hp3_awcache,
  output wire [2:0]      hp3_awprot,
  output wire [3:0]      hp3_awqos,
  output wire            hp3_awvalid,
  input  wire            hp3_awready,
  output wire [127:0]    hp3_wdata,
  output wire [15:0]     hp3_wstrb,
  output wire            hp3_wlast,
  output wire            hp3_wvalid,
  input  wire            hp3_wready,
  input  wire [1:0]      hp3_bresp,
  input  wire [3:0]      hp3_bid,
  input  wire            hp3_bvalid,
  output wire            hp3_bready,

  // M_AXI_HPC0 (Port 4: HPC0, Full 128-bit RW AXI4, 40-bit PA, non-snooping, 37 ports)
  output wire [PA_W-1:0] hpc0_araddr,
  output wire [7:0]      hpc0_arlen,
  output wire [2:0]      hpc0_arsize,
  output wire [1:0]      hpc0_arburst,
  output wire [3:0]      hpc0_arid,
  output wire            hpc0_arlock,
  output wire [3:0]      hpc0_arcache,
  output wire [2:0]      hpc0_arprot,
  output wire [3:0]      hpc0_arqos,
  output wire            hpc0_arvalid,
  input  wire            hpc0_arready,
  input  wire [127:0]    hpc0_rdata,
  input  wire [1:0]      hpc0_rresp,
  input  wire [3:0]      hpc0_rid,
  input  wire            hpc0_rlast,
  input  wire            hpc0_rvalid,
  output wire            hpc0_rready,
  output wire [PA_W-1:0] hpc0_awaddr,
  output wire [7:0]      hpc0_awlen,
  output wire [2:0]      hpc0_awsize,
  output wire [1:0]      hpc0_awburst,
  output wire [3:0]      hpc0_awid,
  output wire            hpc0_awlock,
  output wire [3:0]      hpc0_awcache,
  output wire [2:0]      hpc0_awprot,
  output wire [3:0]      hpc0_awqos,
  output wire            hpc0_awvalid,
  input  wire            hpc0_awready,
  output wire [127:0]    hpc0_wdata,
  output wire [15:0]     hpc0_wstrb,
  output wire            hpc0_wlast,
  output wire            hpc0_wvalid,
  input  wire            hpc0_wready,
  input  wire [1:0]      hpc0_bresp,
  input  wire [3:0]      hpc0_bid,
  input  wire            hpc0_bvalid,
  output wire            hpc0_bready,

  // M_AXI_HPC1 (Port 5: HPC1, Full 128-bit RW AXI4, 40-bit PA, non-snooping, 37 ports)
  output wire [PA_W-1:0] hpc1_araddr,
  output wire [7:0]      hpc1_arlen,
  output wire [2:0]      hpc1_arsize,
  output wire [1:0]      hpc1_arburst,
  output wire [3:0]      hpc1_arid,
  output wire            hpc1_arlock,
  output wire [3:0]      hpc1_arcache,
  output wire [2:0]      hpc1_arprot,
  output wire [3:0]      hpc1_arqos,
  output wire            hpc1_arvalid,
  input  wire            hpc1_arready,
  input  wire [127:0]    hpc1_rdata,
  input  wire [1:0]      hpc1_rresp,
  input  wire [3:0]      hpc1_rid,
  input  wire            hpc1_rlast,
  input  wire            hpc1_rvalid,
  output wire            hpc1_rready,
  output wire [PA_W-1:0] hpc1_awaddr,
  output wire [7:0]      hpc1_awlen,
  output wire [2:0]      hpc1_awsize,
  output wire [1:0]      hpc1_awburst,
  output wire [3:0]      hpc1_awid,
  output wire            hpc1_awlock,
  output wire [3:0]      hpc1_awcache,
  output wire [2:0]      hpc1_awprot,
  output wire [3:0]      hpc1_awqos,
  output wire            hpc1_awvalid,
  input  wire            hpc1_awready,
  output wire [127:0]    hpc1_wdata,
  output wire [15:0]     hpc1_wstrb,
  output wire            hpc1_wlast,
  output wire            hpc1_wvalid,
  input  wire            hpc1_wready,
  input  wire [1:0]      hpc1_bresp,
  input  wire [3:0]      hpc1_bid,
  input  wire            hpc1_bvalid,
  output wire            hpc1_bready,

  output wire irq
);

  // Static AXI4 attributes for all 6x 128-bit (16-byte = 2^4) INCR HP0..3 + non-snooping HPC0..1 masters (§3.3)
  assign m_axi_arsize  = 3'd4; assign m_axi_arburst = 2'b01; assign m_axi_arid    = 4'd0;
  assign m_axi_arlock  = 1'b0; assign m_axi_arcache = 4'b0011; assign m_axi_arprot = 3'b010; assign m_axi_arqos = 4'd0;
  assign m_axi_awsize  = 3'd4; assign m_axi_awburst = 2'b01; assign m_axi_awid    = 4'd0;
  assign m_axi_awlock  = 1'b0; assign m_axi_awcache = 4'b0011; assign m_axi_awprot = 3'b010; assign m_axi_awqos = 4'd0;

  assign hp1_arsize    = 3'd4; assign hp1_arburst   = 2'b01; assign hp1_arid      = 4'd0;
  assign hp1_arlock    = 1'b0; assign hp1_arcache   = 4'b0011; assign hp1_arprot   = 3'b010; assign hp1_arqos   = 4'd0;
  assign hp1_awsize    = 3'd4; assign hp1_awburst   = 2'b01; assign hp1_awid      = 4'd0;
  assign hp1_awlock    = 1'b0; assign hp1_awcache   = 4'b0011; assign hp1_awprot   = 3'b010; assign hp1_awqos   = 4'd0;

  assign hp2_arsize    = 3'd4; assign hp2_arburst   = 2'b01; assign hp2_arid      = 4'd0;
  assign hp2_arlock    = 1'b0; assign hp2_arcache   = 4'b0011; assign hp2_arprot   = 3'b010; assign hp2_arqos   = 4'd0;
  assign hp2_awsize    = 3'd4; assign hp2_awburst   = 2'b01; assign hp2_awid      = 4'd0;
  assign hp2_awlock    = 1'b0; assign hp2_awcache   = 4'b0011; assign hp2_awprot   = 3'b010; assign hp2_awqos   = 4'd0;

  assign hp3_arsize    = 3'd4; assign hp3_arburst   = 2'b01; assign hp3_arid      = 4'd0;
  assign hp3_arlock    = 1'b0; assign hp3_arcache   = 4'b0011; assign hp3_arprot   = 3'b010; assign hp3_arqos   = 4'd0;
  assign hp3_awsize    = 3'd4; assign hp3_awburst   = 2'b01; assign hp3_awid      = 4'd0;
  assign hp3_awlock    = 1'b0; assign hp3_awcache   = 4'b0011; assign hp3_awprot   = 3'b010; assign hp3_awqos   = 4'd0;

  assign hpc0_arsize   = 3'd4; assign hpc0_arburst  = 2'b01; assign hpc0_arid     = 4'd0;
  assign hpc0_arlock   = 1'b0; assign hpc0_arcache  = 4'b0011; assign hpc0_arprot  = 3'b010; assign hpc0_arqos  = 4'd0;
  assign hpc0_awsize   = 3'd4; assign hpc0_awburst  = 2'b01; assign hpc0_awid     = 4'd0;
  assign hpc0_awlock   = 1'b0; assign hpc0_awcache  = 4'b0011; assign hpc0_awprot  = 3'b010; assign hpc0_awqos  = 4'd0;

  assign hpc1_arsize   = 3'd4; assign hpc1_arburst  = 2'b01; assign hpc1_arid     = 4'd0;
  assign hpc1_arlock   = 1'b0; assign hpc1_arcache  = 4'b0011; assign hpc1_arprot  = 3'b010; assign hpc1_arqos  = 4'd0;
  assign hpc1_awsize   = 3'd4; assign hpc1_awburst  = 2'b01; assign hpc1_awid     = 4'd0;
  assign hpc1_awlock   = 1'b0; assign hpc1_awcache  = 4'b0011; assign hpc1_awprot  = 3'b010; assign hpc1_awqos  = 4'd0;

  // Internal Core <-> Segment MMU wires (32-bit VA & 0x000..0x0FF AXI-Lite)
  wire [11:0]  core_awaddr, core_araddr;
  wire [2:0]   core_awprot, core_arprot;
  wire         core_awvalid, core_awready, core_wvalid, core_wready;
  wire [31:0]  core_wdata, core_rdata;
  wire [3:0]   core_wstrb;
  wire [1:0]   core_bresp, core_rresp;
  wire         core_bvalid, core_bready, core_arvalid, core_arready, core_rvalid, core_rready;

  // 6-port Read channels (HP0..3 + HPC0..1 -> core N_AXI_RD_PORTS=6)
  wire [191:0] core_rd_araddr;
  wire [47:0]  core_rd_arlen;
  wire [5:0]   core_rd_arvalid, core_rd_arready, core_rd_rready, core_rd_rvalid, core_rd_rlast;
  wire [767:0] core_rd_rdata;
  wire [11:0]  core_rd_rresp;
  wire [23:0]  core_rd_rid;

  // 4-port Write channels (HP0..3 -> core write master; HPC0..1 write ports cleanly tied idle at MMU core-side)
  wire [127:0] core_wr_awaddr;
  wire [31:0]  core_wr_awlen;
  wire [3:0]   core_wr_awvalid, core_wr_awready, core_wr_wvalid, core_wr_wready, core_wr_wlast;
  wire [3:0]   core_wr_bvalid, core_wr_bready;
  wire [511:0] core_wr_wdata;
  wire [63:0]  core_wr_wstrb;
  wire [7:0]   core_wr_bresp;
  wire [15:0]  core_wr_bid;

  wire [1:0]   unused_hpc_awready, unused_hpc_wready, unused_hpc_bvalid;
  wire [3:0]   unused_hpc_bresp;
  wire [7:0]   unused_hpc_bid;

  wire         core_irq;
  wire         mmu_fault_irq;

  // Synthesis- and simulation-visible parameter guard: ZCU102 IP metadata declares ADDR_WIDTH 40
  generate
    if (PA_W != 40) begin : g_illegal_shell_paw
      illegal_zcu102_opennpu_paged_shell_pa_w_must_be_40 u_shell_param_guard();
    end
  endgenerate

  // - core_start_pulse asserts on the exact cycle core_bvalid rises with OKAY for START (0x000, ctrl==1),
  //   which is the exact same cycle start_pending/task_valid asserts in opennpu_axil_control.sv.
  // - core_busy_eff = core_busy_q || core_start_pulse eliminates any 1-cycle gap on E+1 (independent of BREADY).
  // - Clears on core_irq (strictly done_valid || fatal).
  wire [31:0]  core_wmask       = {{8{core_wstrb[3]}}, {8{core_wstrb[2]}},
                                   {8{core_wstrb[1]}}, {8{core_wstrb[0]}}};
  wire         core_wr_is_start = (core_awaddr == 12'h000) && ((core_wdata & core_wmask) == 32'd1);
  reg          core_bvalid_d1;
  reg          core_busy_q;
  wire         core_start_pulse = core_bvalid && !core_bvalid_d1 && (core_bresp == 2'b00) && core_wr_is_start && !core_irq;
  wire         core_busy_eff    = core_busy_q || core_start_pulse;
  always @(posedge core_clk) begin
    if (!core_resetn) begin
      core_bvalid_d1 <= 1'b0;
      core_busy_q    <= 1'b0;
    end else begin
      core_bvalid_d1 <= core_bvalid;
      if (core_irq) begin
        core_busy_q <= 1'b0;
      end else if (core_start_pulse) begin
        core_busy_q <= 1'b1;
      end
    end
  end

  assign irq = core_irq || mmu_fault_irq;

  opennpu_seg_mmu #(
    .PA_W(PA_W),
    .N_PORTS(6),
    .N_CTX(4),
    .DATA_W(128),
    .ID_W(4),
    .MAX_OUTSTANDING(16)
  ) u_seg_mmu (
    .clk                (core_clk),
    .rst_n              (core_resetn),
    .core_busy          (core_busy_eff),
    // External S_AXI
    .s_axi_awaddr       (s_axi_awaddr),
    .s_axi_awprot       (s_axi_awprot),
    .s_axi_awvalid      (s_axi_awvalid),
    .s_axi_awready      (s_axi_awready),
    .s_axi_wdata        (s_axi_wdata),
    .s_axi_wstrb        (s_axi_wstrb),
    .s_axi_wvalid       (s_axi_wvalid),
    .s_axi_wready       (s_axi_wready),
    .s_axi_bresp        (s_axi_bresp),
    .s_axi_bvalid       (s_axi_bvalid),
    .s_axi_bready       (s_axi_bready),
    .s_axi_araddr       (s_axi_araddr),
    .s_axi_arprot       (s_axi_arprot),
    .s_axi_arvalid      (s_axi_arvalid),
    .s_axi_arready      (s_axi_arready),
    .s_axi_rdata        (s_axi_rdata),
    .s_axi_rresp        (s_axi_rresp),
    .s_axi_rvalid       (s_axi_rvalid),
    .s_axi_rready       (s_axi_rready),
    // Forwarded Core S_AXI (0x000..0x0FF incl. 0x098 OPENNPU_REG_FIRST_ERR_DIAG)
    .core_s_axi_awaddr  (core_awaddr),
    .core_s_axi_awprot  (core_awprot),
    .core_s_axi_awvalid (core_awvalid),
    .core_s_axi_awready (core_awready),
    .core_s_axi_wdata   (core_wdata),
    .core_s_axi_wstrb   (core_wstrb),
    .core_s_axi_wvalid  (core_wvalid),
    .core_s_axi_wready  (core_wready),
    .core_s_axi_bresp   (core_bresp),
    .core_s_axi_bvalid  (core_bvalid),
    .core_s_axi_bready  (core_bready),
    .core_s_axi_araddr  (core_araddr),
    .core_s_axi_arprot  (core_arprot),
    .core_s_axi_arvalid (core_arvalid),
    .core_s_axi_arready (core_arready),
    .core_s_axi_rdata   (core_rdata),
    .core_s_axi_rresp   (core_rresp),
    .core_s_axi_rvalid  (core_rvalid),
    .core_s_axi_rready  (core_rready),
    // Core-side 32-bit VA Read (6 ports: 0..3 HP, 4..5 HPC)
    .s_araddr           (core_rd_araddr),
    .s_arlen            (core_rd_arlen),
    .s_arvalid          (core_rd_arvalid),
    .s_arready          (core_rd_arready),
    .s_rdata            (core_rd_rdata),
    .s_rresp            (core_rd_rresp),
    .s_rid              (core_rd_rid),
    .s_rlast            (core_rd_rlast),
    .s_rvalid           (core_rd_rvalid),
    .s_rready           (core_rd_rready),
    // Core-side 32-bit VA Write (ports 0..3 active HP; ports 4..5 tied idle)
    .s_awaddr           ({64'd0,  core_wr_awaddr}),
    .s_awlen            ({16'd0,  core_wr_awlen}),
    .s_awvalid          ({2'b00,  core_wr_awvalid}),
    .s_awready          ({unused_hpc_awready, core_wr_awready}),
    .s_wdata            ({256'd0, core_wr_wdata}),
    .s_wstrb            ({32'd0,  core_wr_wstrb}),
    .s_wlast            ({2'b00,  core_wr_wlast}),
    .s_wvalid           ({2'b00,  core_wr_wvalid}),
    .s_wready           ({unused_hpc_wready, core_wr_wready}),
    .s_bresp            ({unused_hpc_bresp,  core_wr_bresp}),
    .s_bid              ({unused_hpc_bid,    core_wr_bid}),
    .s_bvalid           ({unused_hpc_bvalid, core_wr_bvalid}),
    .s_bready           ({2'b11,  core_wr_bready}),
    // External 40-bit PA (MSB=Port 5 HPC1 .. Port 4 HPC0 .. Port 3 HP3 .. LSB=Port 0 HP0)
    .m_araddr           ({hpc1_araddr,  hpc0_araddr,  hp3_araddr,  hp2_araddr,  hp1_araddr,  m_axi_araddr}),
    .m_arlen            ({hpc1_arlen,   hpc0_arlen,   hp3_arlen,   hp2_arlen,   hp1_arlen,   m_axi_arlen}),
    .m_arvalid          ({hpc1_arvalid, hpc0_arvalid, hp3_arvalid, hp2_arvalid, hp1_arvalid, m_axi_arvalid}),
    .m_arready          ({hpc1_arready, hpc0_arready, hp3_arready, hp2_arready, hp1_arready, m_axi_arready}),
    .m_rdata            ({hpc1_rdata,   hpc0_rdata,   hp3_rdata,   hp2_rdata,   hp1_rdata,   m_axi_rdata}),
    .m_rresp            ({hpc1_rresp,   hpc0_rresp,   hp3_rresp,   hp2_rresp,   hp1_rresp,   m_axi_rresp}),
    .m_rid              ({hpc1_rid,     hpc0_rid,     hp3_rid,     hp2_rid,     hp1_rid,     m_axi_rid}),
    .m_rlast            ({hpc1_rlast,   hpc0_rlast,   hp3_rlast,   hp2_rlast,   hp1_rlast,   m_axi_rlast}),
    .m_rvalid           ({hpc1_rvalid,  hpc0_rvalid,  hp3_rvalid,  hp2_rvalid,  hp1_rvalid,  m_axi_rvalid}),
    .m_rready           ({hpc1_rready,  hpc0_rready,  hp3_rready,  hp2_rready,  hp1_rready,  m_axi_rready}),
    .m_awaddr           ({hpc1_awaddr,  hpc0_awaddr,  hp3_awaddr,  hp2_awaddr,  hp1_awaddr,  m_axi_awaddr}),
    .m_awlen            ({hpc1_awlen,   hpc0_awlen,   hp3_awlen,   hp2_awlen,   hp1_awlen,   m_axi_awlen}),
    .m_awvalid          ({hpc1_awvalid, hpc0_awvalid, hp3_awvalid, hp2_awvalid, hp1_awvalid, m_axi_awvalid}),
    .m_awready          ({hpc1_awready, hpc0_awready, hp3_awready, hp2_awready, hp1_awready, m_axi_awready}),
    .m_wdata            ({hpc1_wdata,   hpc0_wdata,   hp3_wdata,   hp2_wdata,   hp1_wdata,   m_axi_wdata}),
    .m_wstrb            ({hpc1_wstrb,   hpc0_wstrb,   hp3_wstrb,   hp2_wstrb,   hp1_wstrb,   m_axi_wstrb}),
    .m_wlast            ({hpc1_wlast,   hpc0_wlast,   hp3_wlast,   hp2_wlast,   hp1_wlast,   m_axi_wlast}),
    .m_wvalid           ({hpc1_wvalid,  hpc0_wvalid,  hp3_wvalid,  hp2_wvalid,  hp1_wvalid,  m_axi_wvalid}),
    .m_wready           ({hpc1_wready,  hpc0_wready,  hp3_wready,  hp2_wready,  hp1_wready,  m_axi_wready}),
    .m_bresp            ({hpc1_bresp,   hpc0_bresp,   hp3_bresp,   hp2_bresp,   hp1_bresp,   m_axi_bresp}),
    .m_bid              ({hpc1_bid,     hpc0_bid,     hp3_bid,     hp2_bid,     hp1_bid,     m_axi_bid}),
    .m_bvalid           ({hpc1_bvalid,  hpc0_bvalid,  hp3_bvalid,  hp2_bvalid,  hp1_bvalid,  m_axi_bvalid}),
    .m_bready           ({hpc1_bready,  hpc0_bready,  hp3_bready,  hp2_bready,  hp1_bready,  m_axi_bready}),
    .mmu_fault_irq      (mmu_fault_irq)
  );

  opennpu_core #(
    .MAX_BURST_BEATS(MAX_BURST_BEATS),
    .STRIP_LEGACY(1),
    .IMEM_DEPTH(256),
    .N_AXI_RD_PORTS(6)
  ) core (
    .clk           (core_clk),
    .mat_clk       (mat_clk),
    .rst_n         (core_resetn),
    .s_axi_awaddr  (core_awaddr),
    .s_axi_araddr  (core_araddr),
    .s_axi_awprot  (core_awprot),
    .s_axi_arprot  (core_arprot),
    .s_axi_awvalid (core_awvalid),
    .s_axi_wvalid  (core_wvalid),
    .s_axi_bready  (core_bready),
    .s_axi_arvalid (core_arvalid),
    .s_axi_rready  (core_rready),
    .s_axi_wdata   (core_wdata),
    .s_axi_wstrb   (core_wstrb),
    .s_axi_awready (core_awready),
    .s_axi_wready  (core_wready),
    .s_axi_arready (core_arready),
    .s_axi_bvalid  (core_bvalid),
    .s_axi_rvalid  (core_rvalid),
    .s_axi_bresp   (core_bresp),
    .s_axi_rresp   (core_rresp),
    .s_axi_rdata   (core_rdata),
    .irq           (core_irq),
    .araddr        (core_rd_araddr),
    .arlen         (core_rd_arlen),
    .arvalid       (core_rd_arvalid),
    .arready       (core_rd_arready),
    .rready        (core_rd_rready),
    .rvalid        (core_rd_rvalid),
    .rlast         (core_rd_rlast),
    .hp_data       (core_rd_rdata),
    .rresp         (core_rd_rresp),
    .rid           (core_rd_rid),
    .awaddr        (core_wr_awaddr),
    .awlen         (core_wr_awlen),
    .awvalid       (core_wr_awvalid),
    .wvalid        (core_wr_wvalid),
    .wlast         (core_wr_wlast),
    .bready        (core_wr_bready),
    .wdata_axi     (core_wr_wdata),
    .wstrb_axi     (core_wr_wstrb),
    .awready       (core_wr_awready),
    .wready        (core_wr_wready),
    .bvalid               (core_wr_bvalid),
    .bresp                (core_wr_bresp),
    .bid                  (core_wr_bid),
    .ext_pano_cmd_valid   (),
    .ext_pano_cmd_ready   (1'b0),
    .ext_pano_cmd_payload (),
    .ext_pano_done_valid  (1'b0),
    .ext_pano_done_error  (1'b0),
    .ext_pano_done_ready  (),
    .ext_pano_wr_valid    (1'b0),
    .ext_pano_wr_ready    (),
    .ext_pano_wr_addr     (24'd0),
    .ext_pano_wr_data     (256'd0)
  );

`ifndef SYNTHESIS
  always @(posedge core_clk) if (core_resetn) begin
    if (core.task_start && u_seg_mmu.any_inflight) begin
      $display("FATAL: opennpu_shell task_start while u_seg_mmu.any_inflight=1!");
      $finish;
    end
  end
`endif

endmodule
