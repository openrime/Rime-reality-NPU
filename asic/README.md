# Rime-reality-NPU (RR-NPU) ASIC Physical Implementation & Signoff Flows (`asic/`)

This directory replaces OpenNPU's FPGA board directory (`fpga/zcu102/`) with turnkey **TSMC N12 (`12FFC+`)** and **TSMC N6** physical synthesis, timing, power-intent (UPF), DFT/MBIST, and formal signoff flows for `opennpu_subsystem_top` ($2 \times 1024$ MAC · 64-lane VPU · 6 MB SRAM).

## Directory Layout

```text
asic/
├── tsmc_n12/                     # Sweet-spot 12nm flow: 700 MHz nominal (800 MHz Boost), ~9.1 mm², ~0.62 W
│   ├── synth_dc_n12.tcl          # Synopsys Design Compiler Topographical synthesis script
│   ├── opennpu_n12_700m.sdc      # MCMM SDC timing constraints (1.428 ns / 1.250 ns Boost)
│   └── sram_macros_n12.json      # Foundry N12 2P (L1) & HD SP (L2) SRAM macro allocation & 3MB option
├── tsmc_n6/                      # High-efficiency 6nm flow: 1.0 GHz (0.75V / 0.65V DVFS), ~4.2 mm², ~0.49 W
│   ├── synth_dc_n6.tcl           # Design Compiler / Fusion Compiler synthesis script (<15% ULvt cap)
│   ├── opennpu_n6_1ghz.sdc       # MCMM SDC constraints (1.000 ns nominal / 1.538 ns @ 0.65V DVFS)
│   └── sram_macros_n6.json       # Foundry N6 SRAM macro allocation & Left-Mid-Right floorplan guide
├── upf/
│   └── opennpu_subsystem.upf     # IEEE 1801 UPF 2.1 multi-domain power intent (PD_TOP AON + PD_CORE1 PG)
├── dft/
│   └── mbist_dft_spec.tcl        # Scan compression, OCC, ICG TE hookup, and 6 MB SRAM MBIST + Repair
└── signoff/
    ├── spyglass_lint_cdc_rdc.prj # SpyGlass ASIC Lint / single-clock CDC / ARSR RDC / UPF structural rules
    ├── lec_256pe_golden.do       # Formality / Conformal 0-ULP equivalence check for 256-PE Wire-ABI cluster
    └── fixtures/                 # Sealed 0-ULP Wire-ABI binary smoke test vectors
```

## Process Node Selection Guide

- **TSMC N12 (`12FFC+` @ 700 MHz)**: Recommended for robotics, embodied AI, drones, industrial cameras, and automotive perception with $< 5\text{M}$ first-generation volume (`2.87 TOPS`, `~9.1 mm²`, `~0.62 W`, `60%–70%` NRE savings vs. N6).
- **TSMC N6 (`N6` @ 1.0 GHz / 0.65V DVFS)**: Recommended for AR/AI smart glasses and wearables under a strict `0.5 W` thermal envelope or $> 10\text{M}$ high-volume SoCs (`4.10 TOPS`, `~4.2 mm²`, `~0.49 W`, `4.2–5.3 eTOPS/W`).
