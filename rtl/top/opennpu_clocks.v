`timescale 1ns/1ps

// =============================================================================
// Unified Single-Clock Domain & ARSR Wrapper for Rime-reality-NPU (TSMC N12 / N6)
//   - Replaces Xilinx ZCU102 MMCME4_ADV + BUFGCE_DIV 1:2 dual-clock tree
//   - Unifies shell_clk and matrix_clk onto single synchronous ASIC clock
//     (700/800 MHz on TSMC N12, 1.0 GHz on TSMC N6) to eliminate CDC overhead
//   - Uses SpyGlass-clean ARSR reset synchronizer with DFT scan bypass
// =============================================================================
module opennpu_clocks #(
    parameter bit UNIFIED_SINGLE_CLK = 1'b1
) (
    input  wire reference_clk,
    input  wire resetn,
    input  wire dft_scan_mode,
    input  wire dft_scan_rst_n,
    output wire shell_clk,
    output wire matrix_clk,
    output wire sync_rst_n,
    output wire locked
);
    assign shell_clk  = reference_clk;
    assign matrix_clk = reference_clk;

    opennpu_arsr_sync #(
        .STAGES(3)
    ) u_arsr (
        .clk            (reference_clk),
        .async_rst_n    (resetn),
        .dft_scan_mode  (dft_scan_mode),
        .dft_scan_rst_n (dft_scan_rst_n),
        .sync_rst_n     (sync_rst_n)
    );

    assign locked = sync_rst_n;
endmodule
