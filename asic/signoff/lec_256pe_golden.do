# =============================================================================
# Synopsys Formality / Cadence Conformal LEC Script — Phase 1 Golden Exit Gate
# Verifies 0-ULP equivalence of refactored single-clock ASIC 256-PE `opennpu_core`
# (Standard-cell SFU/ACT ROMs + Foundry 2P SRAM Wrappers) against OpenNPU v1.1.0
# =============================================================================

set_svf -append ./opennpu_256pe_asic.svf

# Reference container: Original OpenNPU v1.1.0 `rtl_160m/` 256-PE core (mat_clk == clk tied 1:1)
read_sverilog -container r -libname WORK [list \
    $env(OPENNPU_REF_ROOT)/rtl_160m/top/opennpu_core.sv \
]
set_top r:/WORK/opennpu_core

# Implementation container: Refactored ASIC `rtl/` 256-PE core (`UNIFIED_SINGLE_CLK=1`)
read_sverilog -container i -libname WORK [glob ../../rtl/*/*.sv]
set_top i:/WORK/opennpu_core

# Tie DFT & MBIST inactive during functional Wire-ABI equivalence proof
set_constant i:/WORK/opennpu_core/*mbist_en* 0
set_constant i:/WORK/opennpu_core/*dft_scan_en* 0

match
verify
report_failing_points > ./reports/lec_256pe_wire_abi.rpt
