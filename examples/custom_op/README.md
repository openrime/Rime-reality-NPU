# Adding a Custom Operator to OpenNPU

OpenNPU's compiler is model-agnostic: PyTorch and ONNX graphs lower through one
shared tensor IR into dual-issue SYS/VPU microcode without per-model special
cases. Adding a new operator takes four focused edits.

## 1. Register the Frontend Importer

Add or extend the operator lowering rule in:

- `python/opennpu/frontend/ops.py` (supported operator table & diagnostic report)
- `python/opennpu/frontend/onnx.py` and `modern_onnx.py` (ONNX graph translation)
- `python/opennpu/frontend/torch.py` (direct PyTorch FX/module translation)

Keep unsupported attributes explicitly rejected with `ops.Diagnostic` so users
get an actionable message before lowering begins.

## 2. Lower to Vector / Matrix Microcode

- **Elementwise, reduction, normalization, or activation ops**: emit vector
  unit microcode in `python/opennpu/lowering/` (such as `activation.py`,
  `layernorm.py`, `binary_broadcast.py`, or `gelu_erf_bf16.py`).
- **GEMM / Conv / W4-g32 matrix kernels**: extend tile emission in
  `python/opennpu/lowering/compiler.py`, `conv.py`, or `attention.py` while
  preserving the 16x16 systolic tile and 128-bit memory alignment invariants.

## 3. Update the Non-Circular Binary Verifier

Update `python/opennpu/verifier/symmem.py` so the standalone binary decoder
recognizes any new opcode or immediate encoding **without** importing compiler
modules (`compiler_imports == 0`). Add both positive and negative fault-injection
tests in `tests/unit/test_compiler_semantics.py`.

## 4. Validate End-to-End

```sh
# 1. Inspect the auto-generated operator matrix
opennpu op-matrix

# 2. Compile and strictly verify a small test graph
opennpu compile --torch my_custom_op.py:build_model --input-shape 1,64 --out build/custom_op
opennpu verify build/custom_op --strict

# 3. Verify bit-exact cycle simulation against the SystemVerilog RTL
make sim
make -C rtl/sim BUILD="$PWD/build/sim" lint smoke

# 4. Run full regression suite
make test
```
