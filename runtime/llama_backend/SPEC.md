---
id: rrnpu-runtime-llama-backend
type: module-design
title: RR-NPU Self-Contained GGML v3 Backend & GGUF Q4_0-to-W4g32 Execution Engine
status: active
parent: rrnpu-runtime-architecture
depends-on: [rrnpu-runtime-hal, rrnpu-rtl-pe]
implements: [rrnpu-runtime-architecture]
covers: [runtime/llama_backend/**]
tags: [runtime, ggml, llama-cpp, w4g32, gguf, cpp17]
---

# RR-NPU Self-Contained GGML v3 Backend & GGUF Q4_0-to-W4g32 Execution Engine

## Responsibility

Implements the **Self-Contained `GGML_BACKEND_API_VERSION 3` C11/C++17 Execution Backend** for `llama.cpp` / VLM `W4-g32` workloads under `runtime/llama_backend/`:

- `ggml_opennpu_abi.h`: Dual-mode GGML v3 ABI header working standalone with zero external submodules by default or directly against upstream `llama.cpp` headers when `-DOPENNPU_USE_UPSTREAM_GGML` is defined.
- `ggml_opennpu.h` & `ggml_opennpu.c`: GGML backend device/buffer/graph registration and `Q4_0` GEMV / Transformer decode block dispatch onto RR-NPU / OpenNPU `W4-g32` (`1x64x16K` / `M1_FOLD`) Wire-ABI programs.
- `opennpu_gguf_q4_repack.h`: Lossless deterministic repacker transforming standard GGUF `Q4_0` blocks (32 nibbles + FP16 scale) into hardware-aligned `W4-g32` striped PE weight layouts.
- `opennpu_llama_cli.c`, `test_ggml_opennpu.c`, `test_cpp17_consumer.cpp`: Standalone CLI runner, C11 backend verification suite, and strict C++17 `extern "C"` ABI consumer verification.
- `fixtures/` (`FIXTURES_MANIFEST.json`, `q4_0_gemv_t1`, `q4_0_gemv_t4`, `q4_0_decode_block_t1`): Sealed golden GGUF inputs, repacked `W4-g32` weights, Wire-ABI `image.bin` programs, numerical bounds, and simulation receipts.

## Boundaries

- **In Scope**:
  - GGML v3 backend ABI shim, GGUF `Q4_0 -> W4-g32` weight repacking, `ggml_opennpu` graph execution, C++17 header compatibility, and sealed `q4_0_*` regression fixtures.
- **Out of Scope**:
  - Python-side Gemma 4 E2B PLE / Shared-KV whole-graph lowering (`python/opennpu/lowering/perception_vlm_asic.py`).

## Key Contracts & Invariants

- **Bit-Exact `Q4_0 -> W4-g32` Repacking**: Repacked output must match `w4_repacked_golden.bin` / `wq_w4_repacked_golden.bin` byte-for-byte across all sealed fixtures in `FIXTURES_MANIFEST.json`.
- **Dual C11 & C++17 Cleanliness**: Public headers (`ggml_opennpu.h`, `ggml_opennpu_abi.h`, `opennpu_gguf_q4_repack.h`) must compile cleanly in both C11 and C++17 (`test_cpp17_consumer.cpp`) under GCC and Clang.
- **Immutability of `fixtures/*`**: Sealed fixture directories under `runtime/llama_backend/fixtures/` must not be modified or polluted with untracked files.

## Verification & Guardrails

- Verified by `make -C runtime test` (GCC + Clang `test_ggml_opennpu` and `test_cpp17_consumer`) in `.github/workflows/ci.yml`.
