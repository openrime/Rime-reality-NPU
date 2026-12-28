---
id: rrnpu-opennpu-verifier
type: submodule-design
title: OpenNPU Non-Circular Sparse Byte-Provenance Symbolic Verifier (symmem) & RTL Capture
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-isa]
references: [rrnpu-rtl-sim]
covers: [python/opennpu/verifier/**]
tags: [verifier, symmem, formal-verification, fail-closed, rtl-capture]
---

# OpenNPU Non-Circular Sparse Byte-Provenance Symbolic Verifier (symmem) & RTL Capture

## Responsibility

Implements the **Non-Circular Sparse Byte-Provenance Formal Symbolic Memory Verifier (`symmem`), Verilator RTL Simulation Capture Driver, and Board Signoff Auditor** under `python/opennpu/verifier/`:

- `symmem.py`: Decodes raw Program v2 `image.bin` pages (`MAGIC = 0x4E315047`, `VERSION = 2`) and `task.json` directly from bytes **with zero imports from compiler lowering or scheduler modules (`compiler_imports == 0`)**. Expands `OP32`/`OP33` micro-loops and 4D window DMAs, tracks the 3 engine queues (`PE`, `COMP`, `DMA`) with exact vector clocks, maintains sparse byte-interval provenance (`NonCircularSymMemory`) across `DDR` (`2 GiB` / `40-bit` ASIC), `W0/W1` (`512 KiB`), `X0/X1` (`640 KiB`), L2, and `IMEM` (`256 x 8B`), detects any uninitialized read or concurrent read/write bank hazard, and proves `100%` write coverage of the declared DDR output span.
- `capture.py`: Drives Verilator (`opennpu_sim` / `opennpu_asic_sim`) across single-stage or multi-stage bundles, forwarding actual RTL output bytes across stage boundaries and evaluating bit-exact or logical cosine/PSNR/max-abs-diff tolerances against `expected.bin`.
- `board_signoff.py`: Validates physical execution receipts, SHA-256 digests, cycle counts, and `hwmon` power telemetry from board runs.

## Boundaries

- **In Scope**:
  - Independent binary ISA legality, vector-clock hazard detection, byte-level memory safety/coverage proofs (`symmem.py`), RTL simulator invocation/comparison (`capture.py`), and hardware receipt auditing (`board_signoff.py`).
- **Out of Scope**:
  - Emitting or mutating compiled programs (strictly read-only referee).

## Key Contracts & Invariants

- **Strict Non-Circularity (`compiler_imports == 0`)**: `symmem.py` must never import `opennpu.lowering` or `opennpu.scheduler` modules; it reconstructs all semantics independently from the frozen Wire-ABI specification.
- **Fail-Closed ASIC Profile & `OP22` Format Isolation**:
  - `OP18` (`GRIDSAMPLE`), `OP19` (`UNFOLD3X3`), `OP22` (`PANO_PROJECT`), and `OP2 flags[16:14]` (`W8A16`, `NATIVE_BF16`, `TP2_REDUCE`) raise `FormalVerificationError` unless `is_asic_profile(task["hw_profile"])` is `True`.
  - On `OP22`, `symmem` fails closed on non-`NV12` external inputs (`ILLEGAL_PANO_SRC_FMT`), unlowered `DoubleSphere` extension slot `2` (`UNLOWERED_PANO_EXT_LENS`), and overlapping DDR source/writeback ranges (`PANO_DDR_ALIAS`).

## Verification & Guardrails

- Exercised on every compilation, `rrnpu verify examples/offline_demo --strict`, `tests/unit/test_pano_projection_asic.py`, `tests/unit/test_asic_perception_vlm.py`, and all 12 Tier-1 slices in `model_eval/`.
