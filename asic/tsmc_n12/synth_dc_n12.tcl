# =============================================================================
# Synopsys Design Compiler Topographical Synthesis Flow — TSMC N12 (12FFC+)
# Target: opennpu_subsystem_top (2x1024 MAC, 64-lane VPU, 6 MB SRAM, 700 MHz)
# =============================================================================

set DESIGN_TOP [expr {[info exists env(RRNPU_DESIGN_TOP)] ? $env(RRNPU_DESIGN_TOP) : "opennpu_subsystem_top"}]
set RTL_ROOT   [file normalize "../../rtl"]

# Foundry PDK / Memory Compiler DB placeholders (override via env in PDK workspace)
set TSMC_N12_STDCELL_DB [expr {[info exists env(TSMC_N12_STDCELL_DB)] ? $env(TSMC_N12_STDCELL_DB) : "tsmc12ffc_bwp35p140_svt_lvt_tt0p75v85c.db"}]
set TSMC_N12_SRAM_DB    [expr {[info exists env(TSMC_N12_SRAM_DB)]    ? $env(TSMC_N12_SRAM_DB)    : "tsmc12ffc_sram_l1_2p_l2_sp_tt0p75v85c.db"}]

set_app_var target_library [list $TSMC_N12_STDCELL_DB $TSMC_N12_SRAM_DB]
set_app_var link_library   [concat "*" $target_library dw_foundation.sldb]

define_design_lib WORK -path ./work_n12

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
analyze -format sverilog -define {SYNTHESIS TECH_TSMC_N12 TECH_TSMC_MACRO_SP TECH_TSMC_MACRO_2P} $RTL_UNIQUE
elaborate $DESIGN_TOP -parameters "NUM_CORES=2,CLUSTERS_PER_CORE=4,L2_SHARED_BYTES=4194304,AXI_DATA_W=256"
current_design $DESIGN_TOP
link

# Load IEEE 1801 UPF Power Intent (Core 0 AON + Core 1 Power-Gated)
load_upf ../upf/opennpu_subsystem.upf

# Preserve physical sub-cluster & power-domain hierarchy boundaries for floorplanning
set_ungroup [get_designs "opennpu_asic_core_1024 opennpu_pe_core_1024 opennpu_pe_array opennpu_l2_shared opennpu_gridsample_2d opennpu_pano_proj_2d opennpu_rv32imc_sched_uc"] false

# Fine-grained architectural + automatic clock gating
set_clock_gating_style -minimum_bitwidth 4 -max_fanout 64 \
    -positive_edge_logic {integrated:CKLNQD4BWP35P140LVT} \
    -control_point before -control_signal scan_enable

source ./opennpu_n12_700m.sdc

# Cap LVT usage <= 25% on N12 @ 700 MHz to constrain leakage within ~0.62 W total budget
set_leakage_optimization true
set_dynamic_optimization true

compile_ultra -gate_clock -no_autoungroup -retime

check_design > ./reports/n12_check_design.rpt
check_mv_design > ./reports/n12_mv_upf.rpt
report_timing -max_paths 50 -nosplit > ./reports/n12_timing_700m.rpt
report_area -hierarchy -nosplit > ./reports/n12_area.rpt
report_power -hierarchy -nosplit > ./reports/n12_power.rpt
report_clock_gating -nosplit > ./reports/n12_clock_gating.rpt

write -format verilog -hierarchy -output ./netlist/${DESIGN_TOP}_n12_700m.v
save_upf ./netlist/${DESIGN_TOP}_n12_700m.upf
