.PHONY: build test eval sim asic-lint asic-sim docs clean help

PYTHON ?= python3
VERILATOR ?= verilator

help:
	@echo "Rime-reality-NPU (RR-NPU) — 12nm/6nm Scalable Perception & Multimodal ASIC NPU Targets:"
	@echo "  make build     - Build 100% Apache-2.0 C11/C++17 HAL (SQ/CQ Doorbell, RV32 FW, CmdQueue, PLE) & runners"
	@echo "  make sim       - Build Verilator simulator for single-cluster 256-PE Wire-ABI golden core"
	@echo "  make asic-lint - Run Verilator strict lint on full 2x1024 MAC + 6 MB SRAM + GridSample subsystem"
	@echo "  make asic-sim  - Build & run Verilator smoke on full 2x1024 MAC + CmdQueue + Core1 PG subsystem"
	@echo "  make test      - Run C11 runtime tests and full Python compiler/ISA/verifier/ASIC test suite"
	@echo "  make eval      - Run all 10 Case-by-Case model evaluations (Tier 0/1/2) & generate reports"
	@echo "  make docs      - Verify architecture, compiler, model zoo, and TSMC N12/N6 documentation & manifests"
	@echo "  make clean     - Remove local build artifacts"

build:
	$(MAKE) -C runtime

sim:
	@command -v "$(VERILATOR)" >/dev/null || { echo "Install Verilator >= 5.026 with --timing support." >&2; exit 1; }
	$(MAKE) -C rtl/sim sim

asic-lint:
	@command -v "$(VERILATOR)" >/dev/null || { echo "Install Verilator >= 5.026 with --timing support." >&2; exit 1; }
	$(MAKE) -C rtl/sim asic-lint

asic-sim:
	@command -v "$(VERILATOR)" >/dev/null || { echo "Install Verilator >= 5.026 with --timing support." >&2; exit 1; }
	$(MAKE) -C rtl/sim asic-sim

test: build
	$(MAKE) -C runtime test
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$$PWD/python:$$PWD$${PYTHONPATH:+:$$PYTHONPATH}" OPENNPU_ROOT="$$PWD" $(PYTHON) -B -m unittest discover -s tests -t . -v

eval:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$$PWD/python:$$PWD$${PYTHONPATH:+:$$PYTHONPATH}" OPENNPU_ROOT="$$PWD" $(PYTHON) -B -m model_eval.harness.eval_runner --case all --tier all --write-reports

docs:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$$PWD/python$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -B tests/release/test_docs_site.py

clean:
	$(MAKE) -C runtime clean
	$(MAKE) -C rtl/sim clean 2>/dev/null || true
