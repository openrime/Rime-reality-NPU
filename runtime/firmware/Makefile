# SPDX-License-Identifier: Apache-2.0
# Optional cross-build Makefile for custom 16 KB ITCM RV32IMC scheduler firmware image.
# Note: `rtl/control/opennpu_rv32imc_sched_uc.sv` includes a hardened ROM/FSM sequencer
# out of reset (`rv32_fw_mode_en = 0`) and supports hot-loading `build/opennpu_rv32_fw.bin`
# into the 16 KB ITCM (`rv32_fw_mode_en = 1`) for custom scheduling algorithms.

RV32_CROSS ?= riscv32-unknown-elf-
CC         := $(RV32_CROSS)gcc
OBJCOPY    := $(RV32_CROSS)objcopy
CFLAGS     := -march=rv32imc -mabi=ilp32 -Os -ffreestanding -fno-builtin \
              -Wall -Wextra -Werror -std=c11 -DOPENNPU_RV32_BAREMETAL

.PHONY: all clean
all: build/opennpu_rv32_fw.o

build/opennpu_rv32_fw.o: opennpu_rv32_fw.c opennpu_fw_abi.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c opennpu_rv32_fw.c -o $@

clean:
	rm -rf build
