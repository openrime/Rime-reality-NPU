# =============================================================================
# Synopsys Design Compiler / Fusion Compiler Flow — TSMC N6 (1.0 GHz / 0.65V DVFS)
# Target: opennpu_subsystem_top (2x1024 MAC, ~4.2 mm^2, ~0.49 W @ 50% Util)
# =============================================================================

set DESIGN_TOP [expr {[info exists env(RRNPU_DESIGN_TOP)] ? $env(RRNPU_DESIGN_TOP) : "opennpu_subsystem_top"}]
set RTL_ROOT   [file normalize "../../rtl"]

set TSMC_N6_STDCELL_DB [expr {[info exists env(TSMC_N6_STDCELL_DB)] ? $env(TSMC_N6_STDCELL_DB) : "tsmc06_bwp240h8p57cpd_lvt_ulvt_tt0p75v85c.db"}]
set TSMC_N6_SRAM_DB    [expr {[info exists env(TSMC_N6_SRAM_DB)]    ? $env(TSMC_N6_SRAM_DB)    : "tsmc06_sram_l1_2p_l2_sp_tt0p75v85c.db"}]

set_app_var target_library [list $TSMC_N6_STDCELL_DB $TSMC_N6_SRAM_DB]
set_app_var link_library   [concat "*" $target_library dw_foundation.sldb]

define_design_lib WORK -path ./work_n6

set RTL_FILES [concat \
    [list "$RTL_ROOT/top/opennpu_asic_pkg.sv" \
          "$RTL_ROOT/top/opennpu_reset_icg.sv" \
          "$RTL_ROOT/top/opennpu_clocks.v" \
          "$RTL_ROOT/memory/opennpu_sram_wrappers.sv"] \
    [glob "$RTL_ROOT/arith/*.sv"] \
    [glob "$RTL_ROOT/control/*.sv"] \
    [glob "$RTL_ROOT/dma/*.sv"] \
    [glob "$RTL_ROOT/memory/*.sv"] \
    [glob "$RTL_ROOT/pe/*.sv"] \
    [glob "$RTL_ROOT/vpu/*.sv"] \
    [list "$RTL_ROOT/top/opennpu_core.sv" \
          "$RTL_ROOT/top/opennpu_asic_core_1024.sv" \
          "$RTL_ROOT/top/opennpu_subsystem_top.sv" \
          "$RTL_ROOT/top/rrnpu_subsystem_top.sv"] \
]
set RTL_UNIQUE [lsort -unique $RTL_FILES]

set_app_var search_path [concat $search_path "$RTL_ROOT/vpu/luts"]
analyze -format sverilog -define {SYNTHESIS TECH_TSMC_N6 TECH_TSMC_MACRO_SP TECH_TSMC_MACRO_2P} $RTL_UNIQUE
elaborate $DESIGN_TOP -parameters "NUM_CORES=2,CLUSTERS_PER_CORE=4,L2_SHARED_BYTES=4194304,AXI_DATA_W=256"
current_design $DESIGN_TOP
link

load_upf ../upf/opennpu_subsystem.upf

set_ungroup [get_designs "opennpu_asic_core_1024 opennpu_pe_core_1024 opennpu_pe_array opennpu_l2_shared opennpu_gridsample_2d opennpu_pano_proj_2d opennpu_rv32imc_sched_uc"] false

set_clock_gating_style -minimum_bitwidth 4 -max_fanout 64 \
    -positive_edge_logic {integrated:CKLNQD4BWP240H8P57CPDLVT} \
    -control_point before -control_signal scan_enable

source ./opennpu_n6_1ghz.sdc

# Cap ULVT <= 12% so wearables / AR glasses hold ~0.49 W @ 0.75V and ~0.38 W @ 0.65V DVFS
set_multi_vth_constraint -lvth_groups {ulvt} -lvth_percentage 12.0
set_leakage_optimization true
set_dynamic_optimization true

compile_ultra -gate_clock -no_autoungroup -retime -spg

check_design > ./reports/n6_check_design.rpt
check_mv_design > ./reports/n6_mv_upf.rpt
report_timing -max_paths 50 -nosplit > ./reports/n6_timing_1ghz.rpt
report_area -hierarchy -nosplit > ./reports/n6_area.rpt
report_power -hierarchy -nosplit > ./reports/n6_power.rpt
report_threshold_voltage_group > ./reports/n6_vth_mix.rpt

write -format verilog -hierarchy -output ./netlist/${DESIGN_TOP}_n6_1ghz.v
save_upf ./netlist/${DESIGN_TOP}_n6_1ghz.upf
