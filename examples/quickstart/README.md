# Quickstart: PyTorch to OpenNPU Bundle

Compile a small two-layer PyTorch module into a verified `opennpu.bundle.v1`
bundle and execute it through the C11 resident runner in mock mode.

## Run

```sh
./examples/quickstart/run_quickstart.sh
```

Or step by step from the repository root:

```sh
make build
opennpu compile --torch examples/quickstart/model.py:build_model \
    --input-shape 1,64 --quant bf16 --out build/quickstart_bundle
opennpu verify build/quickstart_bundle --strict
opennpu run build/quickstart_bundle --mode resident --backend mock \
    --out-dir build/quickstart_run
```

## No-Board Cycle-Accurate RTL Simulation vs. PyTorch CPU/GPU

No FPGA board is required to simulate real hardware cycles and verify numerical
equivalence against PyTorch:

```sh
# 1. Build the open-source SystemVerilog Verilator simulator (Linux / macOS / Windows WSL2)
make sim

# 2. Compile the PyTorch model, run cycle-accurate RTL simulation, and compare against PyTorch FP32
python3 -B examples/quickstart/compare_pytorch_vs_rtl.py --sim rtl/sim/build/opennpu_sim

# Or run directly via the unified CLI on any compiled bundle:
opennpu verify build/quickstart_bundle --strict --rtl rtl/sim/build/opennpu_sim
```

To run the same bundle on a ZCU102 board after `sudo fpga/zcu102/scripts/board_up.sh --execute --owner "$USER"`:

```sh
opennpu run build/quickstart_bundle --mode resident --backend zcu102 --power \
    --out-dir build/quickstart_zcu102
```
