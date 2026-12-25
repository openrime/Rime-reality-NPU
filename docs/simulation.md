# Simulate OpenNPU without an FPGA

Start with the bundled demo to check installation. Use Verilator when you need numerical outputs and cycle counts. The mock backend checks host dispatch and data movement. Its timing and outputs cannot establish RTL correctness or board performance.

## Set up a host

On Ubuntu 24.04, install Verilator `>= 5.026` (e.g. 5.054 via `veryl-lang/setup-verilator` or from source). The default `apt` version 5.020 cannot parse the SystemVerilog default input value in `opennpu_scratchpad.sv:21`.

Run commands from the repository root. Use Python 3.10 or later, GNU Make, a C11/C++17 toolchain and Verilator with timing support. Linux supports the entire flow. On macOS, use native Python, Clang, GNU Make and Verilator for compilation and simulation. Use a Linux container for the Linux-specific runtime if needed. On Windows, Python compilation and strict bundle checks run in PowerShell. Use WSL2 or a Linux Docker environment for the C runtime and `make sim`. Build the simulator and run the Python capture in the same environment.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[host]'
opennpu verify examples/offline_demo --strict
```

In PowerShell use `py -m venv .venv` and `.venv\Scripts\Activate.ps1`. In a container, mount the checkout read-write for builds and use a separate Linux virtual environment.

## Run a known workload

The offline demo needs no downloads after installation. Build the host runners for mock execution. The smoke target builds the simulator and runs two RTL fixtures. Use `make sim` with a timing-capable Verilator to build just the simulator.

```bash
make build
open_demo_out=build/demo
opennpu run examples/offline_demo --backend mock --out-dir "$open_demo_out"
make sim JOBS=4  # Verilator with --timing support (frozen 140 MHz RTL)
make -C rtl/sim lint smoke JOBS=4
SIM=rtl/sim/build/opennpu_sim
opennpu verify examples/offline_demo --strict --rtl "$SIM"

# Optional: simulate the coexisting 160 / 320 MHz high-frequency RTL variant (rtl_160m/)
make sim-160m JOBS=4
make -C rtl_160m/sim lint smoke JOBS=4
opennpu verify examples/offline_demo --strict --rtl rtl_160m/sim/build/opennpu_sim
```

## Release files

The v1.0.0 board assets correspond to [tag v1.0.0](https://github.com/openasic-org/OpenNPU/releases/tag/v1.0.0) at `888925117ee89e225e6cb6905ca798790aa8064b`. This compiler update starts from `74a93669085f8016315eacb3474744a73c82ede9` and keeps the RTL tree unchanged. It does not reissue those assets.

Download [SHA256SUMS](https://github.com/openasic-org/OpenNPU/releases/download/v1.0.0/SHA256SUMS) and [SHA256SUMS.sig](https://github.com/openasic-org/OpenNPU/releases/download/v1.0.0/SHA256SUMS.sig) to the checkout. Confirm the Ed25519 public key fingerprint through an independent maintainer channel before trusting the list. The DER public key distributed with the release has SHA-256 `cda793b008053ace812d0ed69dda1dd0263ca92aa13c27c7957517ede1b2bc34`. A fingerprint from the same download alone does not authenticate the publisher. Save the verified DER key as `release-key.der`.

```bash
openssl pkeyutl -verify -pubin -inkey release-key.der -keyform DER -rawin -in SHA256SUMS -sigfile SHA256SUMS.sig
```

For Hugging Face, save the [dataset list](https://huggingface.co/datasets/yanxi-lin/OpenNPU-v1.0-prebuilt/resolve/main/SHA256SUMS) separately as `HF_SHA256SUMS`. Use `--source hf --repo yanxi-lin/OpenNPU-v1.0-prebuilt --revision main --sums HF_SHA256SUMS` in place of the GitHub source, repository and sums flags.

The starter pack includes the 7bin and 4wave runs. For an offline transfer, replace the GitHub source and repository flags with `--source local --local-dir release_assets`.

```bash
opennpu fetch --pack starter --source github --repo openasic-org/OpenNPU \
  --sums SHA256SUMS --packs-dir build/packs
python -m opennpu.board.prebuilt run --mock --pack starter \
  --packs-dir build/packs --runner-bin runtime/build/opennpu-run --out-dir build/starter
```

## Compare your own model with FP32

Use a trusted, deterministic factory returning an evaluation-mode model with fixed weights. Replace the [quickstart](https://github.com/openrime/Rime-reality-NPU/tree/main/examples/quickstart/) factory and dimensions below with yours. Generate **one** input and save its independent output before compiling. The example uses CPU FP32. To use a CUDA reference, set `device = "cuda"` on a CUDA host and keep TF32 disabled for the comparison. Export the same weights on CPU.

```bash
mkdir -p build
python - <<'PY'
import numpy as np
import torch
from examples.quickstart.model import build_model

device = "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = build_model().float().eval()
x = torch.randn(1, 64, generator=torch.Generator().manual_seed(42))
with torch.no_grad():
    y = model.to(device)(x.to(device)).cpu()
np.save("build/x.npy", x.numpy())
np.save("build/fp32.npy", y.numpy())
torch.onnx.export(model.cpu(), (x,), "build/model.onnx", input_names=["x"],
                  output_names=["y"], opset_version=17, dynamo=False)
PY

opennpu compile --torch examples/quickstart/model.py:build_model --torch-route direct \
  --input-shape 1,64 --inputs build/x.npy --quant bf16 --out ./bundle_torch
opennpu compile --onnx build/model.onnx --inputs build/x.npy --quant bf16 --out ./bundle_onnx
```

Choose either output directory. Use a fresh directory on each compile. For a multi-input ONNX graph, supply an NPZ with keys matching the ONNX input names.

```bash
BUNDLE=./bundle_torch
opennpu verify "$BUNDLE" --strict --rtl "$SIM" --ref-mode cosine --min-cosine 0.999
python examples/quickstart/compare_pytorch_vs_rtl.py --sim "$SIM" \
  --bundle "$BUNDLE" --reference build/fp32.npy
```

The first command checks integrity and symbolic memory safety, then simulates every stage. It compares RTL with the compiler reference. The second command reruns the bundle and compares its final logical output with your PyTorch array. Without the two file arguments it builds its own quickstart example.

* **Exact** is the default. Every physical byte, including padding, must match. A numerical failure exits with code 2 and includes the stage measurements.
* **Cosine** checks each stage's logical values. It retains the physical verdict, PSNR in dB and maximum absolute error. Add `--max-abs-diff` to bound scale error. A perfect logical match gives infinite PSNR. The verifier forwards actual RTL values across stage boundaries.
* **Cycles** are the sum of resolved simulator cycles. Check each stage's `schedule.json` for actual BF16, INT8 and W4 counts. A local simulator can report `approved_release_tb=false`. Board qualification requires separate hardware evidence.

## Check or extend operator coverage

Run `opennpu op-matrix` to see the import cases and restrictions. For a rejected graph, inspect the first unsupported node, its attributes and the static shapes. Follow the [custom operator walkthrough](https://github.com/openrime/Rime-reality-NPU/blob/main/examples/custom_op/README.md) to add an importer case and a lowering. Include a rejected variant, regenerate the matrix, then repeat strict verification and the independent FP32 comparison. See the [compiler guide](compiler.md) for partitioning and scheduling.


For physical execution, transfer the complete bundle directory to the board, install matching Linux kernel headers and a C/C++ toolchain, then follow the [ZCU102 guide](zcu102.md).
