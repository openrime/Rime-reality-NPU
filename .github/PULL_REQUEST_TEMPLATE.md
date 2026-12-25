## Summary

<!-- Briefly describe what this PR changes and why. -->

## Affected Subsystems

- [ ] `rtl/` — Parameterized SystemVerilog RTL (`rrnpu_subsystem_top` / `opennpu_*`)
- [ ] `asic/` — TSMC N12 (`700 MHz`) / N6 (`1.0 GHz`) Synthesis, SDC, Zero-TDP SRAM, UPF, DFT/MBIST, Signoff
- [ ] `runtime/` — Pure `Apache-2.0` C11/C++17 HAL, On-Chip `RV32IMC` Firmware, Lock-Free `SQ/CQ` Doorbell, Allocator
- [ ] `python/` — Dual-Track `rrnpu` / `opennpu` Compiler, ISA Extensions, Formal `symmem` Verifier, Model Recipes
- [ ] `model_eval/` or `benchmarks/` — Case-by-Case 3-Tier Model Simulation & PPA Evaluation
- [ ] `docs/` — Architecture, Compiler, Model Zoo, or Signoff Documentation

## RR-NPU Architecture & Hygiene Checklist

- [ ] **100% Pure `Apache-2.0`**: No `GPL`, `LGPL`, or `AGPL` code or non-redistributable weights added.
- [ ] **ASIC RTL Cleanliness** *(if `rtl/` changed)*: Zero FPGA vendor primitives (`MMCME4`, `BUFG*`, `use_dsp`, `ram_style`), zero synthesizable `$readmemh`/`initial` blocks, Zero-TDP SRAM compliance, and 1:1 port parity on `rrnpu_subsystem_top.sv`.
- [ ] **Manifest Sync** *(if `runtime/` or `python/opennpu/board/` changed)*: `release/SOURCE_MANIFEST.json` SHA-256 digests updated.
- [ ] **English Documentation Hygiene**: `README.md` and all files under `model_eval/` remain 100% English (and `model_eval/cases/*` use non-numbered semantic directory names).
- [ ] **Verification**: Passed `make test`, `make eval`, `make docs`, and Verilator `make sim` / `make asic-lint asic-sim`.
