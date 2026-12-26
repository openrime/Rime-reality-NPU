# Rime-reality-NPU (RR-NPU) Dual-Scope Verilator Simulator Makefile
#   1. `make sim` / `make lint` / `make smoke` : Single-cluster 256-PE 0-ULP Wire-ABI golden verification
#   2. `make asic-lint` / `make asic-sim`      : Full 2x1024 MAC + 6 MB SRAM + GridSample + CmdQueue subsystem
VERILATOR ?= verilator
PYTHON ?= python3
JOBS ?= 4
BUILD ?= build
ASIC_BUILD ?= build_asic
MEM_WORDS ?= 2097152
MAX_CYCLES ?= 20000000
FIXTURES ?= ../../asic/signoff/fixtures

PKG := ../top/opennpu_asic_pkg.sv ../top/opennpu_reset_icg.sv ../top/opennpu_clocks.v ../memory/opennpu_sram_wrappers.sv
SUBSYS_ONLY_RTL := ../control/opennpu_doorbell_sqcq.sv ../control/opennpu_rv32imc_sched_uc.sv ../control/opennpu_cmd_queue.sv \
                   ../dma/opennpu_gridsample_2d.sv ../dma/opennpu_pano_proj_2d.sv ../dma/opennpu_axi4_unified_dma.sv \
                   ../memory/opennpu_l2_shared.sv ../memory/opennpu_mcast_xbar.sv \
                   ../pe/opennpu_pe_core_1024.sv ../vpu/opennpu_vpu_32lane.sv \
                   ../top/opennpu_asic_core_1024.sv ../top/opennpu_subsystem_top.sv ../top/rrnpu_subsystem_top.sv
CORE_RTL := $(filter-out $(PKG) $(SUBSYS_ONLY_RTL),$(foreach dir,top control dma memory pe vpu arith,$(wildcard ../$(dir)/*.sv)))
SUBSYS_RTL := $(PKG) $(CORE_RTL) $(SUBSYS_ONLY_RTL)
HEADERS := $(wildcard ../vpu/luts/*.svh)

TB_CORE := tb_opennpu_top.sv
TB_ASIC := tb_opennpu_asic_subsystem.sv

FLAGS := --timing --top-module tb_opennpu_top -I../vpu/luts \
         -GMEM_WORDS=$(MEM_WORDS) -GMAX_CYCLES=$(MAX_CYCLES) --Mdir $(abspath $(BUILD))
ASIC_FLAGS := --timing --top-module tb_opennpu_asic_subsystem -I../vpu/luts \
              --Mdir $(abspath $(ASIC_BUILD))

VERILATED_MK := $(shell $(VERILATOR) --getenv VERILATOR_ROOT 2>/dev/null)/include/verilated.mk
ifneq ($(wildcard $(VERILATED_MK)),)
ifeq ($(shell grep -Ec '^CFG_CXXFLAGS_PCH_I[[:space:]]*=[[:space:]]*$$' "$(VERILATED_MK)"),1)
BUILD_FLAGS ?= -MAKEFLAGS CFG_CXXFLAGS_PCH_I=-include
endif
endif

SIM := $(BUILD)/opennpu_sim
ASIC_SIM := $(ASIC_BUILD)/opennpu_asic_sim
export TMPDIR := $(abspath $(BUILD))/tmp

.PHONY: all lint sim smoke run asic-lint asic-sim clean
all: sim
sim: $(SIM)

$(BUILD)/tmp:
	mkdir -p "$@"

$(ASIC_BUILD)/tmp:
	mkdir -p "$@"

lint: | $(BUILD)/tmp
	$(VERILATOR) --lint-only $(FLAGS) $(PKG) $(CORE_RTL) $(TB_CORE)

asic-lint: | $(ASIC_BUILD)/tmp
	$(VERILATOR) --lint-only $(ASIC_FLAGS) $(SUBSYS_RTL) $(TB_ASIC)

$(SIM): $(PKG) $(CORE_RTL) $(HEADERS) $(TB_CORE) Makefile | $(BUILD)/tmp
	$(VERILATOR) --binary -j $(JOBS) $(BUILD_FLAGS) $(FLAGS) $(PKG) $(CORE_RTL) $(TB_CORE) -o opennpu_sim

$(ASIC_SIM): $(SUBSYS_RTL) $(HEADERS) $(TB_ASIC) Makefile | $(ASIC_BUILD)/tmp
	$(VERILATOR) --binary -j $(JOBS) $(BUILD_FLAGS) $(ASIC_FLAGS) $(SUBSYS_RTL) $(TB_ASIC) -o opennpu_asic_sim

asic-sim: $(ASIC_SIM)
	"$(ASIC_SIM)"

smoke: $(SIM)
	$(PYTHON) -B opennpu_smoke.py "$(SIM)" "$(FIXTURES)/smoke_ro_guard" "$(FIXTURES)/smoke_high_ddr_stitch"

run: $(SIM)
	"$(SIM)" $(ARGS)

clean:
	rm -rf "$(BUILD)" "$(ASIC_BUILD)"
