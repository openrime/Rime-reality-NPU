# =============================================================================
# MCMM Timing Constraints (SDC) — TSMC N12 @ 700 MHz (Boost Signoff: 800 MHz)
# Unified Single-Clock Architecture (Zero core-to-matrix dual-clock CDC)
# =============================================================================

# Primary unified clock: 700 MHz = 1.428 ns (set BOOST_800M=1 for 1.250 ns overdrive corner)
set CLK_PERIOD_NS [expr {[info exists BOOST_800M] && $BOOST_800M ? 1.250 : 1.428}]

create_clock -name sys_clk -period $CLK_PERIOD_NS [get_ports clk]

# Clock uncertainty (PLL jitter + OCV/LVF margin + CTS skew target @ N12 0.72-0.75V)
set_clock_uncertainty -setup 0.085 [get_clocks sys_clk]
set_clock_uncertainty -hold  0.035 [get_clocks sys_clk]
set_clock_transition  0.050 [get_clocks sys_clk]

# Async reset & static configuration / DFT false paths
set_false_path -from [get_ports {async_rst_n dft_scan_mode dft_scan_en dft_scan_rst_n}]
set_false_path -from [get_ports {repair_fuse_cfg[*]}]
set_case_analysis 0 [get_ports dft_scan_mode]
set_case_analysis 0 [get_ports dft_scan_en]
set_case_analysis 0 [get_ports mbist_en]

# SoC 256-bit AXI4 & AXI4-Lite interface I/O budgets (35% external / 65% internal)
set IO_IN_DLY  [expr {$CLK_PERIOD_NS * 0.35}]
set IO_OUT_DLY [expr {$CLK_PERIOD_NS * 0.35}]

set DATA_IN_PORTS [remove_from_collection [all_inputs] [get_ports {clk async_rst_n dft_scan_mode dft_scan_en dft_scan_rst_n}]]
set_input_delay  $IO_IN_DLY  -clock sys_clk $DATA_IN_PORTS
set_output_delay $IO_OUT_DLY -clock sys_clk [all_outputs]

set_max_fanout 48 [current_design]
set_max_transition 0.180 [current_design]
