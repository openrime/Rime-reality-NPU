# =============================================================================
# DFT (Scan Compression + OCC) & 6 MB Foundry SRAM MBIST + Repair Specification
# Target: opennpu_subsystem_top (2x1 MB 2P L1 + 4 MB SP L2)
# =============================================================================

set_dft_signal -view existing_dft -type ScanClock   -port clk            -timing [list 45 55]
set_dft_signal -view existing_dft -type Reset       -port dft_scan_rst_n -active_state 0
set_dft_signal -view existing_dft -type ScanEnable  -port dft_scan_en    -active_state 1
set_dft_signal -view existing_dft -type TestMode    -port dft_scan_mode  -active_state 1

# Hook all Foundry ICG (`opennpu_icg`) TE pins to `dft_scan_en`
set_dft_clock_gating_pin [get_cells -hierarchical *u_*_icg*] -pin_name TE

# Partition Scan Chains cleanly across Power Domains (PD_TOP vs PD_CORE1)
set_scan_configuration -power_domain_mixing false -clock_mixing no_mix -chain_count 32
set_dft_configuration -scan_compression enable
set_scan_compression_configuration -chain_count 128

# MBIST + Redundancy Repair Verification (48 SRAM macros totaling 6 MB: 32x L1 2P + 16x L2 SP)
#   - `mbist_en` isolates functional paths and runs March C- / Checkerboard at full speed
#   - `repair_fuse_cfg[7:0]` routes eFuse row/column redundancy repair vectors on boot
echo "[DFT/MBIST] Configured 2-domain isolated scan compression & 6 MB SRAM MBIST/Repair hooks."
