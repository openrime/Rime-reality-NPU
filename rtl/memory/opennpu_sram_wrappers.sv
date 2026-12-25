`ifndef OPENNPU_SRAM_WRAPPERS_SV
`define OPENNPU_SRAM_WRAPPERS_SV
`timescale 1ns/1ps

// =============================================================================
// Foundry Memory Compiler Wrappers (TSMC N12 / N6 SP & Simple-2P Macros)
//   - Zero True-Dual-Port (TDP) macros across the entire 6 MB hierarchy
//   - Integrated MBIST muxing, Redundancy Repair hooks, and Deep-Sleep/Shutdown
//   - Zero `$readmemh` or `initial` synthesis hazards
// =============================================================================

// 1. Single-Port (1RW) Foundry High-Density SRAM Wrapper (Used by 4 MB Shared L2)
module opennpu_sram_sp_wrapper #(
    parameter int DEPTH  = 16384,
    parameter int DATA_W = 256,
    parameter int STRB_W = DATA_W / 8,
    parameter int ADDR_W = $clog2(DEPTH)
) (
    input  wire              clk,
    input  wire              rst_n,
    // Functional 1RW Port
    input  wire              ce,
    input  wire              we,
    input  wire [ADDR_W-1:0] addr,
    input  wire [DATA_W-1:0] wdata,
    input  wire [STRB_W-1:0] wstrb,
    output wire [DATA_W-1:0] rdata,
    // Low-power modes (Foundry SLP/SD pins)
    input  wire              slp_en,
    input  wire              sd_en,
    // DFT / MBIST & Redundancy Repair Interface
    input  wire              dft_scan_en,
    input  wire              mbist_en,
    input  wire              mbist_ce,
    input  wire              mbist_we,
    input  wire [ADDR_W-1:0] mbist_addr,
    input  wire [DATA_W-1:0] mbist_wdata,
    input  wire [STRB_W-1:0] mbist_wstrb,
    input  wire [7:0]        repair_fuse_cfg
);
    wire              eff_ce    = mbist_en ? mbist_ce    : (ce & ~slp_en & ~sd_en);
    wire              eff_we    = mbist_en ? mbist_we    : we;
    wire [ADDR_W-1:0] eff_addr  = mbist_en ? mbist_addr  : addr;
    wire [DATA_W-1:0] eff_wdata = mbist_en ? mbist_wdata : wdata;
    wire [STRB_W-1:0] eff_wstrb = mbist_en ? mbist_wstrb : wstrb;

    wire gated_clk;
    opennpu_icg u_sram_sp_icg (
        .clk_in      (clk),
        .en          (eff_ce),
        .dft_scan_en (dft_scan_en),
        .clk_out     (gated_clk)
    );

`ifdef TECH_TSMC_MACRO_SP
    // Placeholder hook for Foundry Memory Compiler generated HD 1RW macro (e.g. TS1N12FFCLL / TS1N06...)
    wire [DATA_W-1:0] bweb_n;
    genvar bi;
    generate
        for (bi = 0; bi < STRB_W; bi = bi + 1) begin : g_bweb
            assign bweb_n[bi*8 +: 8] = {8{~eff_wstrb[bi]}};
        end
    endgenerate
    TSMC_SP_HD_MACRO #(.WORDS(DEPTH), .BITS(DATA_W)) u_macro (
        .CLK  (gated_clk),
        .CEB  (~eff_ce),
        .WEB  (~eff_we),
        .A    (eff_addr),
        .D    (eff_wdata),
        .BWEB (bweb_n),
        .SLP  (slp_en),
        .SD   (sd_en),
        .BIST (mbist_en),
        .RTSEL(repair_fuse_cfg[1:0]),
        .WTSEL(repair_fuse_cfg[3:2]),
        .Q    (rdata)
    );
`else
    // Clean ASIC-behavioral model for Verilator / VCS / Black-box pre-macro synthesis
    reg [DATA_W-1:0] mem [0:DEPTH-1];
    reg [DATA_W-1:0] q_reg;
    integer b;

    always @(posedge gated_clk) begin
        if (eff_ce) begin
            if (eff_we) begin
                for (b = 0; b < STRB_W; b = b + 1) begin
                    if (eff_wstrb[b]) begin
                        mem[eff_addr][b*8 +: 8] <= eff_wdata[b*8 +: 8];
                    end
                end
            end else begin
                q_reg <= mem[eff_addr];
            end
        end
    end

    assign rdata = sd_en ? {DATA_W{1'b0}} : q_reg;
`endif
endmodule


// 2. Simple Two-Port (1R + 1W) Foundry High-Speed SRAM Wrapper (Used by 1 MB L1 Sub-Banks)
module opennpu_sram_2p_wrapper #(
    parameter int DEPTH  = 4096,
    parameter int DATA_W = 128,
    parameter int STRB_W = DATA_W / 8,
    parameter int ADDR_W = $clog2(DEPTH)
) (
    input  wire              clk,
    input  wire              rst_n,
    // Write Port (Port A)
    input  wire              wr_en,
    input  wire [ADDR_W-1:0] wr_addr,
    input  wire [DATA_W-1:0] wr_data,
    input  wire [STRB_W-1:0] wr_strb,
    // Read Port (Port B)
    input  wire              rd_en,
    input  wire [ADDR_W-1:0] rd_addr,
    output wire [DATA_W-1:0] rd_data,
    // Power & MBIST/Repair hooks (default tied clean for drop-in scratchpad replacement)
    input  wire              slp_en          = 1'b0,
    input  wire              sd_en           = 1'b0,
    input  wire              dft_scan_en     = 1'b0,
    input  wire              mbist_en        = 1'b0,
    input  wire              mbist_wr_en     = 1'b0,
    input  wire              mbist_rd_en     = 1'b0,
    input  wire [ADDR_W-1:0] mbist_addr      = {ADDR_W{1'b0}},
    input  wire [DATA_W-1:0] mbist_wdata     = {DATA_W{1'b0}},
    input  wire [STRB_W-1:0] mbist_wstrb     = {STRB_W{1'b0}},
    input  wire [7:0]        repair_fuse_cfg = 8'd0
);
    wire              eff_wr    = mbist_en ? mbist_wr_en : (wr_en & ~slp_en & ~sd_en);
    wire              eff_rd    = mbist_en ? mbist_rd_en : (rd_en & ~slp_en & ~sd_en);
    wire [ADDR_W-1:0] eff_waddr = mbist_en ? mbist_addr  : wr_addr;
    wire [ADDR_W-1:0] eff_raddr = mbist_en ? mbist_addr  : rd_addr;
    wire [DATA_W-1:0] eff_wdata = mbist_en ? mbist_wdata : wr_data;
    wire [STRB_W-1:0] eff_wstrb = mbist_en ? mbist_wstrb : wr_strb;

    wire gated_clk;
    opennpu_icg u_sram_2p_icg (
        .clk_in      (clk),
        .en          (eff_wr | eff_rd),
        .dft_scan_en (dft_scan_en),
        .clk_out     (gated_clk)
    );

`ifdef TECH_TSMC_MACRO_2P
    wire [DATA_W-1:0] bweb_n;
    genvar bi;
    generate
        for (bi = 0; bi < STRB_W; bi = bi + 1) begin : g_bweb2p
            assign bweb_n[bi*8 +: 8] = {8{~eff_wstrb[bi]}};
        end
    endgenerate
    TSMC_2P_HS_MACRO #(.WORDS(DEPTH), .BITS(DATA_W)) u_macro_2p (
        .CLKA (gated_clk),
        .CENA (~eff_wr),
        .AA   (eff_waddr),
        .DA   (eff_wdata),
        .BWEBA(bweb_n),
        .CLKB (gated_clk),
        .CENB (~eff_rd),
        .AB   (eff_raddr),
        .QB   (rd_data),
        .SLP  (slp_en),
        .SD   (sd_en),
        .BIST (mbist_en)
    );
`else
    reg [DATA_W-1:0] mem [0:DEPTH-1];
    reg [DATA_W-1:0] q_reg;
    integer b;

    always @(posedge gated_clk) begin
        if (eff_wr) begin
            for (b = 0; b < STRB_W; b = b + 1) begin
                if (eff_wstrb[b]) begin
                    mem[eff_waddr][b*8 +: 8] <= eff_wdata[b*8 +: 8];
                end
            end
        end
        if (eff_rd) begin
            q_reg <= mem[eff_raddr];
        end
    end

    assign rd_data = sd_en ? {DATA_W{1'b0}} : q_reg;
`endif

`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_n && eff_wr && eff_rd && (eff_waddr == eff_raddr)) begin
            $fatal(1, "opennpu_sram_2p_wrapper: R/W address collision on addr=%0d", eff_raddr);
        end
    end
`endif
endmodule
`endif
