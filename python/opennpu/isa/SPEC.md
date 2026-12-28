---
id: rrnpu-opennpu-isa
type: submodule-design
title: OpenNPU 64-Byte Wire-ABI Contract, Scalable ASIC Profiles & Graph-Plan Exporter
status: active
parent: rrnpu-python-opennpu
references: [rrnpu-rtl-top, rrnpu-runtime-firmware]
covers: [python/opennpu/isa/**]
tags: [compiler, isa, wire-abi, asic-profiles, graph-plan]
---

# OpenNPU 64-Byte Wire-ABI Contract, Scalable ASIC Profiles & Graph-Plan Exporter

## Responsibility

Serves as the **Authoritative Python Single Source of Truth for the 64-Byte OpenNPU Wire-ABI (`0x4E315047`), Scalable 12nm/6nm RR-NPU Hardware Profiles, Program v2 Page Encoding, and Whole-Graph Autonomous Schedule Export (`graph_plan.bin`)** under `python/opennpu/isa/`:

- `contract.py` & `commands.py`: Define all 64-byte Wire-ABI v2 command records (`8B control header + 14 x uint32 payload`), opcodes (`OP2`, `OP4`, `OP5`, `OP17`..`OP22`, `OP32`..`OP35`), `OP2` geometry/precision/TP2 flag bits (`flags[16:8]`), `OP20`/`OP21` VPU flags and `aux_meta` dtype provenance bits, and tile command constructors.
- `asic_profiles.py` & `profile.py`: Define `AsicHardwareProfile`, canonical `asic_*` profiles (`asic_1x256`, `asic_1x1024`, `asic_n12_700m`, `asic_n6_1ghz`, `asic_4x1024`), Scheme-A `rrnpu_*` aliases (`RRNPU_PROFILE_ALIASES`), and legacy `opennpu_v1` / `zcu102` profile selectors.
- `graph_plan.py`: Serializes and parses `graph_plan.bin` (`MAGIC = 0x47525048` `"GRPH"`, 64B header + 32B `GraphStageDescriptor` entries + CRC-32) and packs 64-byte lock-free user-mode SQEs (`encode_umq_sqe_from_graph_plan`, `encode_pano_umq_sqe`) matching `runtime/firmware/opennpu_fw_abi.h`.
- `page.py`, `program_store.py`, `task_table.py`, `dual_hp.py`, `preflight.py`: Encode 4 KB Program v2 instruction tables (`MAX_PAGE_RECORDS = 256`), dual-HP burst descriptors, and `task.json` metadata.
- `numeric.py` & `spatial_numeric.py`: Bit-exact hardware numeric emulators for `FP32`/`BF16`/`INT8`/`W4-g32`/`W8A16`, VPU PWL SFU tables, `OP18` 2D GridSample, and `OP22` `Q0.16` phase-aligned `RGB8` / `NV12` arithmetic.

## Boundaries

- **In Scope**:
  - Binary descriptor layouts, hardware capability profiles, `graph_plan.bin` / 64B SQE codecs, 4 KB page packing, and bit-exact hardware arithmetic models.
- **Out of Scope**:
  - High-level operator decomposition (`python/opennpu/lowering/`) and symbolic memory hazard verification (`python/opennpu/verifier/symmem.py`).

## Key Contracts & Invariants

- **3-Way Cross-Language Wire Parity**: Every bitfield in `contract.py` and `graph_plan.py` must remain 100% bit-identical to `rtl/top/opennpu_asic_pkg.sv` and `runtime/firmware/opennpu_fw_abi.h`.
- **Frozen 64-Byte Record Size**: Every core instruction is strictly 64 bytes; DMA DDR base relocation stays fixed at `w[2]` (`+16B`) for backward-compatible slot relocation.

## Verification & Guardrails

- Verified by `tests/unit/test_layout_and_activations.py`, `tests/unit/test_asic_perception_vlm.py`, `tests/unit/test_pano_projection_asic.py`, and `tests/release/test_pr_architecture_guard.py`.
