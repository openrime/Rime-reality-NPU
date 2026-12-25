# =============================================================================
# MCMM Timing Constraints (SDC) — TSMC N6 @ 1.0 GHz (0.75V) & 650 MHz (0.65V DVFS)
# =============================================================================

# Default nominal 1.0 GHz = 1.000 ns; set DVFS_0P65V=1 for 650 MHz (1.538 ns) LVF corner
set CLK_PERIOD_NS [expr {[info exists DVFS_0P65V] && $DVFS_0P65V ? 1.538 : 1.000}]

create_clock -name sys_clk -period $CLK_PERIOD_NS [get_ports clk]

set_clock_uncertainty -setup 0.060 [get_clocks sys_clk]
set_clock_uncertainty -hold  0.025 [get_clocks sys_clk]
set_clock_transition  0.035 [get_clocks sys_clk]

set_false_path -from [get_ports {async_rst_n dft_scan_mode dft_scan_en dft_scan_rst_n}]
set_false_path -from [get_ports {repair_fuse_cfg[*]}]
set_case_analysis 0 [get_ports dft_scan_mode]
set_case_analysis 0 [get_ports dft_scan_en]
set_case_analysis 0 [get_ports mbist_en]

set IO_IN_DLY  [expr {$CLK_PERIOD_NS * 0.35}]
set IO_OUT_DLY [expr {$CLK_PERIOD_NS * 0.35}]

set DATA_IN_PORTS [remove_from_collection [all_inputs] [get_ports {clk async_rst_n dft_scan_mode dft_scan_en dft_scan_rst_n}]]
set_input_delay  $IO_IN_DLY  -clock sys_clk $DATA_IN_PORTS
set_output_delay $IO_OUT_DLY -clock sys_clk [all_outputs]

set_max_fanout 48 [current_design]
set_max_transition 0.120 [current_design]
