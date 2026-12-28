---
id: rrnpu-opennpu-scheduler
type: submodule-design
title: OpenNPU Single-Cut SSA Partitioner, 3-Engine Vector-Clock Scheduler & SRAM Bank Placer
status: active
parent: rrnpu-python-opennpu
depends-on: [rrnpu-opennpu-isa, rrnpu-opennpu-lowering]
references: [rrnpu-rtl-memory, rrnpu-rtl-control]
covers: [python/opennpu/scheduler/**]
tags: [compiler, scheduler, partitioner, sram-placement, multicast]
---

# OpenNPU Single-Cut SSA Partitioner, 3-Engine Vector-Clock Scheduler & SRAM Bank Placer

## Responsibility

Implements **Zero-Specialization SSA Graph Partitioning, 3-Engine Vector-Clock Instruction Scheduling, SRAM Bank Coloring, and Multicast Weight Routing** under `python/opennpu/scheduler/`:

- `partitioner.py`: Cuts arbitrary imported SSA graphs exclusively at single-live-result topological boundaries (`len(live) == 1`) within `--max-stage-ops` and `--max-stage-bytes` (`<= 512 MiB`) budgets, preserving channel layout provenance (`NCHW`, `NCT`, `rows`) across stage cuts without inspecting model names or tensor values.
- `engine_graph.py` & `engine_scheduler.py`: Construct the 3-engine (`Engine.PE = 0`, `Engine.COMP = 1`, `Engine.DMA = 2`) DAG and assign explicit cross-engine wait/signal dependency tokens (vector clocks) guaranteeing hazard-free concurrent execution.
- `bank_placement.py`, `ddr_layout.py`, `cross_page_prefetch.py`: Allocate `W0/W1` (512 KiB each) and `X0/X1` (640 KiB each) / 1 MB Private L1 / 4 MB Shared L2 lifetimes, pack non-aliasing DDR image offsets, and overlap cross-page weight prefetches.
- `attention_scheduler.py`, `tile_order.py`, `geometry_order.py`, `weight_route.py`: Optimize FlashAttention tile order, mixed row geometries, and 1-to-2 hardware multicast crossbar weight broadcasts (`XBAR_BCAST_BOTH`) vs. `TP=2` shard routing.

## Boundaries

- **In Scope**:
  - Stage cut selection, SRAM/DDR memory lifetime allocation, 3-engine vector-clock token assignment, tile/prefetch ordering, and multicast route selection.
- **Out of Scope**:
  - Per-operator mathematical microcode generation (`python/opennpu/lowering/`) and independent post-emission binary proof checking (`python/opennpu/verifier/symmem.py`).

## Key Contracts & Invariants

- **Value-Blind Deterministic Partitioning**: Cut selection in `partitioner.py` depends solely on graph topology, static shapes, and hardware budgets — never on model identifiers or runtime tensor values.
- **Deadlock-Free Vector-Clock Ordering**: Scheduled wait tokens across `PE`, `COMP`, and `DMA` queues must form a strict DAG with bounded counter deltas and zero RAW/WAR/WAW SRAM hazards.

## Verification & Guardrails

- Every scheduled stage is immediately re-verified from raw bytes by `python/opennpu/verifier/symmem.py` before bundle completion; tested in `tests/unit/test_compiler_semantics.py` and `tests/integration/test_end_to_end.py`.
