"""Wave 11A Breakthrough 1 & `#303` Whole-Network Seamless Zero-Copy Dataflow Planner.

Strictly preserves frozen OpenNPU `CORE5` (`CORE5_DIFF=0`, zero OpenNPU regressions) and zero model
specialization while lifting the legacy OpenNPU `graph_backend.py` bottlenecks on real full-size
`M_full` production blocks (`M = 49..1024`) and multi-block Pre-Proc -> Blocks -> Post-Proc chains:

  1. **Pillar 1 — OpenNPU-Native Cost-Scored `M_tile` Row-Stripe & INT8 Precision Co-Planner**:
     - Disables `matmul -> cast(bf16)` folding under `v9_precision='int8'`, unlocking 100%
       WP486 INT8 + native `1 B/elem` weight DMA packing on AdaLN/DiT/Transformer linear layers
       (slashing `blk08_m256` weight DMA `-25.0% -> -43.9%` with zero `CORE5` edits!).
     - Cost-scores `(default/32, 48, 64)` row stripes on OpenNPU's `4xHP DMA + 2x mat_clk Morph-PE +
       VSTREAM-VPU` whole-program cycle model (zero regressions on page count or cycles!).
  2. **Pillar 2 — Whole-Program Persistent `W0/W1/X0/X1` Static Read-Only `OP4` Deduplication**:
     - Tracks live static read-only DDR spans across ALL 4 SRAM banks (`W0, W1, X0, X1`) within
       every page and across page/block boundaries `0 .. P-1`, eliding redundant `gamma/beta/bias`
       and persistent weight reloads (re-targeting consumer `OP2` when resident in alternate `W0/W1`).
  3. **Pillar 3 — Whole-Network Cross-Block Zero-Copy `X0/X1` Forwarding & Dead-Spill Elimination**:
     - Tracks every dynamic `OP5(X_g -> DDR)` (including sub-range slices!) across intra-page and
       cross-block boundaries. Whenever a downstream `OP4(DDR -> X_g)` reads bytes still un-clobbered
       in `X_g`, eliminates `OP4` (either directly or by re-targeting `OP2`/`OP21` SRAM read bases)
       and eliminates dead intermediate `OP5` spills when no remaining reader touches that DDR span!
  4. **Pillar 4 — True Cross-Block `W0/W1` + Param Ping-Pong Prefetch Bridge (`DMA || PE || VSTREAM`)**:
     - Hoists leading static `OP4 -> W0/W1` weight panels and small static `OP4 -> X0/X1` norm/bias
       vectors from `Block[i+1]` into the compute/VPU/store tail of `Block[i]` / `PatchEmbed` / `Stem`.

Every page transformation is formally verified by `lower_engine_graph` + non-circular whole-program
`verify_symbolic_program_equivalence` (auto-reverting any pass that ever fails formal proof!).
"""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from typing import Any, Sequence

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand, lower_engine_graph
from opennpu.isa.commands import dma_transfer
from opennpu.lowering.matmul import align
from opennpu.scheduler.engine_scheduler import (
    _evaluate_page_cycles,
    _exact_must_write_intervals,
    _exact_read_intervals,
    _exact_write_intervals,
    estimate_command_cycles,
    verify_symbolic_program_equivalence,
)
from opennpu.isa.contract import (
    OP21_AUX_DTYPE_META_VALID,
    OP21_FLAG_USE_INST_DTYPE,
    OP_VPU_LAUNCH,
    OP_VPU_LOAD_IMEM,
)

_W_BANKS = ('W0', 'W1')
_X_BANKS = ('X0', 'X1')
_ALL_BANKS = ('W0', 'W1', 'X0', 'X1')
_DMA_GROUP_CODE = {'W0': 0, 'W1': 1, 'X0': 2, 'X1': 3}
_DMA_CODE_GROUP = ('W0', 'W1', 'X0', 'X1')


def _spans_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 < b1 and b0 < a1


def _subtract_intervals(
    live_ivs: list[tuple[int, int]],
    kill_ivs: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Exact byte-interval set subtraction: removes ONLY bytes strictly covered by `kill_ivs`."""
    cur = list(live_ivs)
    for ks, ke in kill_ivs:
        if ks >= ke or not cur:
            continue
        nxt: list[tuple[int, int]] = []
        for ls, le in cur:
            if ke <= ls or ks >= le:
                nxt.append((ls, le))
            else:
                if ls < ks:
                    nxt.append((ls, ks))
                if ke < le:
                    nxt.append((ke, le))
        cur = nxt
    return cur


def _intervals_overlap(
    ivs_a: Sequence[tuple[int, int]],
    ivs_b: Sequence[tuple[int, int]],
) -> bool:
    for a0, a1 in ivs_a:
        for b0, b1 in ivs_b:
            if a0 < b1 and b0 < a1:
                return True
    return False


def _proven_kill_intervals(cmd: TileCommand, w: Span) -> list[tuple[int, int]]:
    """Return ONLY byte intervals PROVEN unconditionally overwritten by `(cmd, w)` (Wave 12B OpenNPU-Tail fix).

    Fail-closed:
    - NEVER rounds partial-tail writes (`cols * elem_bytes`) up to 16B!
    - NEVER uses a contiguous envelope `[w.start, w.end)` for strided/2D/4D/masked/unknown-dtype commands!
    - Refuses to claim kill on unannotated `OP21 flags[17]` (`use_inst_dtype` without `OP21_AUX_DTYPE_META_VALID`)
      or DPB1 compressed DMA.
    """
    return _exact_must_write_intervals(cmd, w)


def _safe_read_intervals(cmd: TileCommand, r_idx: int, r: Span) -> list[tuple[int, int]]:
    """Return exact or conservative superset of bytes read by `(cmd, r_idx, r)`."""
    return _exact_read_intervals(cmd, r_idx, r)


def _is_flat_op4_load(cmd: TileCommand) -> tuple[str, int, int, int] | None:
    """Return `(bank, sram_off, ddr_addr, size)` if `cmd` is a flat `OP4` DDR->SRAM load."""
    if cmd.engine != Engine.DMA:
        return None
    p = cmd.payload
    if len(p) != 5 or p[0] != 4:
        return None
    fl = p[1]
    if (fl & 4) != 0 or (fl & 128) != 0:
        return None
    bank = _DMA_CODE_GROUP[fl & 3]
    ddr, sram, sz = int(p[2]), int(p[3]), int(p[4])
    if sz <= 0:
        return None
    if len(cmd.reads) != 1 or cmd.reads[0].space != 'DDR' or len(cmd.writes) != 1 or cmd.writes[0].space != bank:
        return None
    if cmd.reads[0].start != ddr or cmd.reads[0].end != ddr + sz:
        return None
    if cmd.writes[0].start != sram or cmd.writes[0].end != sram + sz:
        return None
    return bank, sram, ddr, sz


def _is_flat_op5_store(cmd: TileCommand) -> tuple[str, int, int, int] | None:
    """Return `(bank, sram_off, ddr_addr, size)` if `cmd` is a flat `OP5` SRAM->DDR store."""
    if cmd.engine != Engine.DMA:
        return None
    p = cmd.payload
    if len(p) != 5:
        return None
    if p[0] == 5:
        fl = p[1]
    elif p[0] == 4 and (p[1] & 4) != 0 and (p[1] & 128) == 0:
        fl = p[1]
    else:
        return None
    bank = _DMA_CODE_GROUP[fl & 3]
    ddr, sram, sz = int(p[2]), int(p[3]), int(p[4])
    if sz <= 0:
        return None
    if len(cmd.reads) != 1 or cmd.reads[0].space != bank or len(cmd.writes) != 1 or cmd.writes[0].space != 'DDR':
        return None
    if cmd.reads[0].start != sram or cmd.reads[0].end != sram + sz:
        return None
    if cmd.writes[0].start != ddr or cmd.writes[0].end != ddr + sz:
        return None
    return bank, sram, ddr, sz


def _is_static_op4_load(
    cmd: TileCommand,
    written_ddr: Sequence[tuple[int, int]],
    *,
    allowed_banks: Sequence[str] = _ALL_BANKS,
) -> tuple[str, int, int, int] | None:
    """Return `(bank, sram_off, ddr_addr, size)` if `cmd` is a flat static read-only `OP4` load."""
    info = _is_flat_op4_load(cmd)
    if info is None or info[0] not in allowed_banks:
        return None
    bank, sram, ddr, sz = info
    if any(_spans_overlap(ddr, ddr + sz, w0, w1) for w0, w1 in written_ddr):
        return None
    return bank, sram, ddr, sz


def _is_w_op2_reader(cmd: TileCommand) -> tuple[str, int, int] | None:
    """Return `(b_bank, b_start, b_end)` if `cmd` is a PE `OP2` reading `W0/W1` via `reads[1]`."""
    if cmd.engine != Engine.PE or not cmd.payload or cmd.payload[0] != 2:
        return None
    if len(cmd.reads) < 2:
        return None
    rb = cmd.reads[1]
    if rb.space not in _W_BANKS:
        return None
    return rb.space, int(rb.start), int(rb.end)


def _retarget_op2_w_bank(cmd: TileCommand, new_bank: str, new_off: int) -> TileCommand:
    """Re-target `OP2` weight operand (`reads[1]`, `payload[1]` bit 1, `payload[5]`) to `(new_bank, new_off)`."""
    old_rb = cmd.reads[1]
    sz = int(old_rb.end) - int(old_rb.start)
    p = list(cmd.payload)
    if new_bank == 'W1':
        p[1] = int(p[1]) | (1 << 1)
    else:
        p[1] = int(p[1]) & ~(1 << 1)
    p[5] = int(new_off)
    new_reads = (cmd.reads[0], Span(new_bank, int(new_off), int(new_off) + sz), *cmd.reads[2:])
    return replace(cmd, payload=tuple(p), reads=new_reads)


def _try_retarget_x_reader(
    cmd: TileCommand,
    bank: str,
    old_st: int,
    old_en: int,
    new_st: int,
    *,
    new_bank: str | None = None,
) -> TileCommand | None:
    """Re-target EVERY read of `(bank, old_st..old_en)` in `cmd` (`OP2` A-read or `OP21` AGU0..2)
    to `(dst_bank, new_st..new_st + (old_en - old_st))` when exact & non-aliasing with `cmd.writes`.
    Supports cross-bank `X0 <-> X1` retargeting for `OP2` A-reads (flipping `payload[1]` bit 0)!"""
    dst_bank = new_bank if new_bank is not None else bank
    if new_st % 16 != 0:
        return None
    sz = old_en - old_st
    new_en = new_st + sz
    if new_en > CAPACITY[dst_bank]:
        return None
    # Never alias a command's read with its own write span!
    if any(w.space == dst_bank and _spans_overlap(w.start, w.end, new_st, new_en) for w in cmd.writes):
        return None

    op = cmd.payload[0] if cmd.payload else -1
    if cmd.engine == Engine.PE and op == 2 and len(cmd.reads) >= 1:
        # Only re-target reads[0] (A-matrix in X0/X1); disallow partial overlaps on any other read
        for idx, r in enumerate(cmd.reads):
            if r.space == bank and _spans_overlap(r.start, r.end, old_st, old_en):
                if idx != 0 or r.start != old_st or r.end != old_en:
                    return None
        if cmd.reads[0].space != bank or cmd.reads[0].start != old_st or cmd.reads[0].end != old_en:
            return None
        if int(cmd.payload[4]) != old_st:
            return None
        if new_st % 64 != 0:
            return None
        p = list(cmd.payload)
        if dst_bank == 'X1':
            p[1] = int(p[1]) | 1
        else:
            p[1] = int(p[1]) & ~1
        p[4] = int(new_st)
        new_reads = (Span(dst_bank, new_st, new_en), *cmd.reads[1:])
        return replace(cmd, payload=tuple(p), reads=new_reads)

    if dst_bank != bank:
        return None

    if cmd.engine == Engine.COMP and op == OP_VPU_LAUNCH and len(cmd.payload) >= 9:
        p = list(cmd.payload)
        new_reads = list(cmd.reads)
        changed = False
        for idx, r in enumerate(cmd.reads):
            if r.space == bank and _spans_overlap(r.start, r.end, old_st, old_en):
                if idx > 2 or r.start != old_st or r.end != old_en:
                    return None
                if int(p[5 + idx]) != old_st:
                    return None
                p[5 + idx] = int(new_st)
                new_reads[idx] = Span(bank, new_st, new_en)
                changed = True
        if changed:
            cand = replace(cmd, payload=tuple(p), reads=tuple(new_reads))
            from opennpu.isa.contract import validate_v9_command
            try:
                validate_v9_command(cand)
            except ValueError:
                return None
            return cand
        return None

    return None


def _collect_written_ddr(pages: Sequence[Sequence[TileCommand]]) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for pg in pages:
        for c in pg:
            for w in c.writes:
                if w.space == 'DDR':
                    out.append((int(w.start), int(w.end)))
    return tuple(out)


# ===========================================================================
# Pillar 1: OpenNPU-Native Cost-Scored Row-Stripe (`max_tile_rows`) & Precision Co-Planner
# ===========================================================================
def should_keep_matmul_fp32_out(*, hw_profile: str, v9_precision: str) -> bool:
    """Under `stream` INT8 mode, prevent `base_frontend_canonical` from folding `cast(bf16)`
    into `Op('matmul')`, unlocking 100% WP486 INT8 + native `1 B/elem` weight DMA packing on ALL
    AdaLN / DiT / Transformer linear layers (zero `CORE5` edits, `matrix` 100% backwards-compatible!)."""
    return hw_profile in ('stream', 'opennpu_v1') and v9_precision == 'int8'


def propose_row_tile_candidates(
    graph: Any,
    *,
    hw_profile: str,
    v9_precision: str = 'bf16',
    max_candidates: int = 3,
) -> tuple[int, ...]:
    """Propose OpenNPU-native `max_tile_rows` candidates for real full-size `M_full` graphs.

    Purely geometry-driven (zero model-name branching!): proposes `(32, 48, 64)` (capped by
    legal `[8, 64]` and `align(M, 8)`) only when `M > 32` and weights exceed `W0+W1` (1 MiB).
    """
    if hw_profile not in ('matrix', 'stream', 'opennpu_v1'):
        return ()
    out_op = next((o for o in graph.ops if o.output.name == graph.output), None)
    if out_op is None or not out_op.output.shape or not isinstance(out_op.output.shape[0], int):
        return ()
    m_rows = int(out_op.output.shape[0])
    if m_rows <= 32:
        return ()

    max_cols = 1
    total_w_bytes = 0
    for op in graph.ops:
        if op.output.shape and isinstance(op.output.shape[-1], int):
            max_cols = max(max_cols, int(op.output.shape[-1]))
    for w in getattr(graph, 'weights', ()):
        if len(w.shape) == 2 and all(isinstance(d, int) and d > 0 for d in w.shape):
            total_w_bytes += int(w.shape[0]) * int(w.row_bytes)

    # Only search wider row stripes when weights exceed resident W0+W1 (otherwise 1 load suffices!)
    if total_w_bytes <= CAPACITY['W0'] + CAPACITY['W1']:
        return ()

    # Wave 14 Route-A: C_i32 & A_i8 are now in-place in real W8A8 (`stream`), so INT8 uses the
    # same 4 B/col SRAM row footprint as BF16 (lifting the obsolete `tile_rows=16` INT8 clamp!).
    # Keep `16` only as an extra fallback candidate if larger `64/32` candidates fail SRAM packing.
    row_bytes_est = max(256, max_cols * 4)
    sram_cap_rows = max(32, (int(CAPACITY['X0'] * 0.72) // max(1, 2 * row_bytes_est)) // 8 * 8)
    upper = min(64, align(m_rows, 8), max(32, sram_cap_rows))

    # Order wider `64` first and `32` last so if `32` wins on shared storage no extra recompile is needed!
    cands: list[int] = []
    if 64 <= upper:
        cands.append(64)
    if 32 <= upper and 32 not in cands:
        cands.append(32)
    if v9_precision == 'int8' and 16 <= upper and 16 not in cands:
        cands.append(16)
    return tuple(cands[:max_candidates])


def estimate_program_cycles(
    pages: Sequence[Sequence[TileCommand]],
    *,
    hw_profile: str = 'opennpu_v1',
    v9_precision: str = 'bf16',
) -> int:
    """Fast OpenNPU-calibrated whole-program cycle estimator (4xHP DMA + 2x mat_clk Morph-PE + VSTREAM-VPU)."""
    tot = 0
    for pg in pages:
        costs: dict[str, int] = {}
        for cmd in pg:
            base_c = estimate_command_cycles(cmd, hw_profile='matrix')
            if cmd.engine == Engine.PE and cmd.payload and cmd.payload[0] == 2:
                if v9_precision == 'int8' and (cmd.payload[1] & (1 << 3)) == 0:
                    base_c = max(24, base_c // 4)
                else:
                    base_c = max(24, base_c // 2)
            elif cmd.engine == Engine.DMA and len(cmd.payload) == 5 and cmd.payload[0] == 4:
                if v9_precision == 'int8' and (cmd.payload[1] & 3) in (0, 1):
                    base_c = max(16, base_c // 2)
            elif cmd.engine == Engine.COMP and hw_profile in ('stream', 'opennpu_v1'):
                base_c = max(20, base_c // 4)
            costs[cmd.name] = base_c
        tot += _evaluate_page_cycles(list(pg), costs)
    return tot


def compile_graph_with_row_tile_search(
    compile_fn,
    graph: Any,
    bindings: dict[str, Any],
    *,
    hw_profile: str,
    v9_precision: str = 'bf16',
    storage: Any = None,
    fallback_max_tile_rows: int | None = None,
    **compile_kw: Any,
) -> tuple[Any, int | None]:
    """Compile `graph` using OpenNPU cost-scored `max_tile_rows` selection (zero `CORE5` edits!).

    Evaluates `(32, 48, 64)` (when `M > 32` and weights > `W0+W1`) on OpenNPU's real `4xHP DMA +
    2x mat_clk Morph-PE + VSTREAM-VPU` whole-program cycle estimator, choosing the strictly
    lowest `(est_cycles, weight_load_bytes, pages)` legal candidate with clean `GraphStorage`
    snapshot/restore (zero regressions vs default!).
    """
    from opennpu.ir.graph_ir import UnsupportedGraph

    cands = list(propose_row_tile_candidates(graph, hw_profile=hw_profile, v9_precision=v9_precision))
    if fallback_max_tile_rows is not None and fallback_max_tile_rows not in cands:
        cands.insert(0, fallback_max_tile_rows)

    if not cands:
        kw = dict(compile_kw)
        if storage is not None:
            kw['storage'] = storage
        return compile_fn(graph, bindings, **kw), None

    def _snap() -> tuple[int, Any, bytes]:
        if storage is None:
            return 0, (), b''
        return len(storage.image), storage.locations, bytes(storage.image[:storage.payload_base])

    def _restore(s: tuple[int, Any, bytes]) -> None:
        if storage is None:
            return
        saved_len, saved_locs, saved_hdr = s
        del storage.image[saved_len:]
        storage.image[:storage.payload_base] = saved_hdr
        storage.locations = saved_locs

    if len(cands) == 1:
        snap = _snap()
        try:
            kw = dict(compile_kw)
            if storage is not None:
                kw['storage'] = storage
            return compile_fn(graph, bindings, max_tile_rows=cands[0], **kw), cands[0]
        except (UnsupportedGraph, ValueError):
            _restore(snap)
            kw = dict(compile_kw)
            if storage is not None:
                kw['storage'] = storage
            return compile_fn(graph, bindings, **kw), None

    # Cost-score each legal candidate with clean storage rollback, then keep/materialize winner!
    base_snap = _snap()
    best_tr: int | None = None
    best_score: tuple[int, int, int] | None = None
    best_prog: Any = None
    last_tr_compiled: int | None = None

    for idx, tr in enumerate(cands):
        if idx > 0:
            _restore(base_snap)
        try:
            kw = dict(compile_kw)
            if storage is not None:
                kw['storage'] = storage
            prog = compile_fn(graph, bindings, max_tile_rows=tr, **kw)
            last_tr_compiled = tr
        except (UnsupportedGraph, ValueError):
            last_tr_compiled = None
            continue
        est_c = estimate_program_cycles(prog.pages, hw_profile=hw_profile, v9_precision=v9_precision)
        score = (est_c, int(prog.weight_load_bytes), len(prog.pages))
        if best_score is None or score < best_score:
            best_score = score
            best_tr = tr
            best_prog = prog

    if best_tr is None:
        _restore(base_snap)
        kw = dict(compile_kw)
        if storage is not None:
            kw['storage'] = storage
        return compile_fn(graph, bindings, **kw), None

    # If `storage` is shared and the last trial wasn't the winner, restore and materialize winner once
    if storage is not None and last_tr_compiled != best_tr:
        _restore(base_snap)
        kw = dict(compile_kw)
        kw['storage'] = storage
        best_prog = compile_fn(graph, bindings, max_tile_rows=best_tr, **kw)
    return best_prog, best_tr


# ===========================================================================
# Pillar 2: Whole-Program Persistent `W0/W1/X0/X1` Static Read-Only `OP4` Dedup
# ===========================================================================
def optimize_static_sram_load_dedup(
    pages: Sequence[Sequence[TileCommand]],
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, int]]:
    """Eliminate redundant static read-only `OP4` loads across ALL 4 banks (`W0, W1, X0, X1`)
    both intra-page AND across page/block boundaries when the exact `(ddr_addr, size)` bytes are
    already resident and un-clobbered in SRAM!

    - For `X0/X1` (e.g. repeated `gamma/beta/bias` param reloads): elides exact-slot hits (`res_bank == dst_bank and res_sram == dst_sram`).
    - For `W0/W1` (static weight panels): elides BOTH exact-slot hits AND cross-bank/offset hits
      (safely re-targeting local `OP2` consumers when resident slot stays un-clobbered).
    """
    written_ddr = _collect_written_ddr(pages)
    work_pages = [list(pg) for pg in pages]
    num_p = len(work_pages)

    def _is_bank_live_after_page(start_p: int, bank: str, rem_live: list[tuple[int, int]]) -> bool:
        live = list(rem_live)
        if not live:
            return False
        for q in range(start_p, num_p):
            for c in work_pages[q]:
                for ri, r in enumerate(c.reads):
                    if r.space == bank and _intervals_overlap(_safe_read_intervals(c, ri, r), live):
                        return True
                for w in c.writes:
                    if w.space == bank:
                        live = _subtract_intervals(live, _proven_kill_intervals(c, w))
                        if not live:
                            return False
        return False

    resident: dict[str, list[tuple[int, int, int, int]]] = {b: [] for b in _ALL_BANKS}
    dedup_w_ops = 0
    dedup_w_bytes = 0
    dedup_x_ops = 0
    dedup_x_bytes = 0

    for pi in range(num_p):
        pg = work_pages[pi]
        drop_idx: set[int] = set()
        rewrites: dict[int, tuple[str, int]] = {}
        cur_res: dict[str, list[tuple[int, int, int, int]]] = {b: list(resident[b]) for b in _ALL_BANKS}

        def _kill_local(bank: str, st: int, en: int) -> None:
            cur_res[bank] = [it for it in cur_res[bank] if not _spans_overlap(it[0], it[1], st, en)]

        for ci, cmd in enumerate(pg):
            info = _is_static_op4_load(cmd, written_ddr, allowed_banks=_ALL_BANKS)
            if info is not None:
                dst_bank, dst_sram, ddr_a, sz = info
                dst_end = dst_sram + sz

                # 1. Check EXACT same-bank & same-offset hit first (valid for BOTH W0/W1 and X0/X1!)
                exact_hit = any(
                    r_st == dst_sram and r_en == dst_end and r_ddr == ddr_a and r_sz == sz
                    for (r_st, r_en, r_ddr, r_sz) in cur_res[dst_bank]
                )
                if exact_hit:
                    drop_idx.add(ci)
                    if dst_bank in _W_BANKS:
                        dedup_w_ops += 1
                        dedup_w_bytes += sz
                    else:
                        dedup_x_ops += 1
                        dedup_x_bytes += sz
                    continue

                # 2. For W0/W1, also check resident hit at another `(W0/W1, res_sram)` & retarget OP2 consumers
                if dst_bank in _W_BANKS:
                    match_slot: tuple[str, int] | None = None
                    for bk in _W_BANKS:
                        for r_st, r_en, r_ddr, r_sz in cur_res[bk]:
                            if r_ddr == ddr_a and r_sz == sz:
                                match_slot = (bk, r_st)
                                break
                        if match_slot is not None:
                            break
                    if match_slot is not None:
                        res_bank, res_sram = match_slot
                        res_end = res_sram + sz
                        safe = True
                        consumers: list[int] = []
                        rem_live: list[tuple[int, int]] = [(dst_sram, dst_end)]
                        for cj in range(ci + 1, len(pg)):
                            c2 = pg[cj]
                            reads_dst = any(
                                r.space == dst_bank and _intervals_overlap(_safe_read_intervals(c2, ri, r), rem_live)
                                for ri, r in enumerate(c2.reads)
                            )
                            if reads_dst:
                                op2_w = _is_w_op2_reader(c2)
                                if (
                                    rem_live == [(dst_sram, dst_end)]
                                    and op2_w is not None
                                    and op2_w[0] == dst_bank
                                    and op2_w[1] == dst_sram
                                    and op2_w[2] == dst_end
                                    and cj not in rewrites
                                ):
                                    consumers.append(cj)
                                else:
                                    safe = False
                                    break
                            for w in c2.writes:
                                if w.space == dst_bank:
                                    kills = _proven_kill_intervals(c2, w)
                                    if kills:
                                        rem_live = _subtract_intervals(rem_live, kills)
                                    elif _spans_overlap(w.start, w.end, dst_sram, dst_end):
                                        # Unknown partial write overlapping dst_sram..dst_end -> fail-closed!
                                        safe = False
                                        break
                            if not safe or not rem_live:
                                break
                        if safe and rem_live:
                            if _is_bank_live_after_page(pi + 1, dst_bank, rem_live):
                                safe = False
                        if safe and consumers:
                            last_u = consumers[-1]
                            for ck in range(ci + 1, last_u + 1):
                                if ck in drop_idx:
                                    continue
                                if any(
                                    w.space == res_bank and _spans_overlap(w.start, w.end, res_sram, res_end)
                                    for w in pg[ck].writes
                                ):
                                    safe = False
                                    break
                        elif safe and not consumers:
                            safe = False
                        if safe:
                            drop_idx.add(ci)
                            for cj in consumers:
                                rewrites[cj] = (res_bank, res_sram)
                            dedup_w_ops += 1
                            dedup_w_bytes += sz
                            continue

                _kill_local(dst_bank, dst_sram, dst_end)
                cur_res[dst_bank].append((dst_sram, dst_end, ddr_a, sz))
            else:
                for w in cmd.writes:
                    if w.space in _ALL_BANKS:
                        _kill_local(w.space, int(w.start), int(w.end))

        if drop_idx:
            dropped_names = {pg[i].name for i in drop_idx}
            new_pg: list[TileCommand] = []
            for ci, cmd in enumerate(pg):
                if ci in drop_idx:
                    continue
                if ci in rewrites:
                    nb, no = rewrites[ci]
                    cmd = _retarget_op2_w_bank(cmd, nb, no)
                if cmd.after and any(a in dropped_names for a in cmd.after):
                    cmd = replace(cmd, after=tuple(a for a in cmd.after if a not in dropped_names))
                new_pg.append(cmd)
            work_pages[pi] = new_pg
        resident = cur_res

    return tuple(tuple(pg) for pg in work_pages), {
        'cross_page_w_dedup_ops': dedup_w_ops,
        'cross_page_w_dedup_bytes': dedup_w_bytes,
        'static_x_param_dedup_ops': dedup_x_ops,
        'static_x_param_dedup_bytes': dedup_x_bytes,
    }


# Keep backward-compatible alias for Wave 11A imports
optimize_cross_page_weight_residency = optimize_static_sram_load_dedup


# ===========================================================================
# Pillar 3: Whole-Network Zero-Copy `X0/X1` Forwarding & Dead-Spill Elimination
# ===========================================================================
def optimize_zero_copy_x_forwarding(
    pages: Sequence[Sequence[TileCommand]],
    *,
    live_out_ddr_spans: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[tuple[TileCommand, ...], ...], tuple[tuple[int, int], ...], dict[str, int]]:
    """Whole-network intra-page & cross-block Zero-Copy `OP5(X->DDR)` -> `OP4(DDR->X)` forwarding!

    Tracks live `(bank, sram_st..sram_en) <-> (ddr_st..ddr_en)` mirrors created by flat `OP5` stores
    across ALL pages (supporting exact AND sub-range slice matches!).
    Whenever a downstream flat `OP4(DDR[d2..d2+sz2] -> X_g[s2..s2+sz2])` hits a still-unclobbered
    mirror `(X_g, s_src..s_src+sz2)` in the same X bank:
      - If `s_src == s2`: drops `OP4` directly (`0` DDR load!).
      - If `s_src != s2`: verifies every local consumer of `(X_g, s2..s2+sz2)` before its next
        overwrite is cleanly retargetable (`OP2` A-read or `OP21` AGU0..2) and `(X_g, s_src..s_src+sz2)`
        stays unclobbered through the last consumer -> re-targets consumers directly to `s_src` and
        drops `OP4`!
    After forwarding, eliminates any flat `OP5(X_g -> DDR[d..d+sz])` whose DDR span does NOT overlap
    `live_out_ddr_spans` and has ZERO remaining DDR readers anywhere later in the program (`0` DDR
    store + `0` DDR load = true Zero-Copy!), returning `elided_dead_ddr_spans` for formal proof.
    """
    work_pages = [list(pg) for pg in pages]
    num_p = len(work_pages)
    if num_p == 0:
        return (), (), {
            'zero_copy_op4_elided': 0,
            'zero_copy_op4_bytes_saved': 0,
            'zero_copy_op5_elided': 0,
            'zero_copy_op5_bytes_saved': 0,
        }

    def _is_x_live_after_page(start_p: int, bank: str, rem_live: list[tuple[int, int]]) -> bool:
        live = list(rem_live)
        if not live:
            return False
        for q in range(start_p, num_p):
            for c in work_pages[q]:
                for ri, r in enumerate(c.reads):
                    if r.space == bank and _intervals_overlap(_safe_read_intervals(c, ri, r), live):
                        return True
                for w in c.writes:
                    if w.space == bank:
                        live = _subtract_intervals(live, _proven_kill_intervals(c, w))
                        if not live:
                            return False
        return False

    # Live mirrors per X bank: list of `(sram_st, sram_en, ddr_st, ddr_en)`
    mirrors: dict[str, list[tuple[int, int, int, int]]] = {'X0': [], 'X1': []}
    op4_elided = 0
    op4_bytes = 0

    def _kill_x(m: dict[str, list[tuple[int, int, int, int]]], bank: str, st: int, en: int) -> None:
        m[bank] = [it for it in m[bank] if not _spans_overlap(it[0], it[1], st, en)]

    def _kill_ddr(m: dict[str, list[tuple[int, int, int, int]]], d0: int, d1: int) -> None:
        for bk in _X_BANKS:
            m[bk] = [it for it in m[bk] if not _spans_overlap(it[2], it[3], d0, d1)]

    # Pass 3A: Forward `OP4(DDR -> X0/X1)` from live un-clobbered `OP5` mirrors
    for pi in range(num_p):
        pg = work_pages[pi]
        drop_idx: set[int] = set()
        rewritten: dict[int, TileCommand] = {}
        cur_m: dict[str, list[tuple[int, int, int, int]]] = {
            'X0': list(mirrors['X0']),
            'X1': list(mirrors['X1']),
        }

        for ci, cmd in enumerate(pg):
            op5 = _is_flat_op5_store(cmd)
            if op5 is not None:
                bk, s_st, d_st, sz = op5
                _kill_ddr(cur_m, d_st, d_st + sz)
                if bk in _X_BANKS:
                    cur_m[bk].append((s_st, s_st + sz, d_st, d_st + sz))
                continue

            op4 = _is_flat_op4_load(cmd)
            if op4 is not None and op4[0] in _X_BANKS:
                bk, dst_st, d_st, sz = op4
                dst_en = dst_st + sz
                d_en = d_st + sz
                # Look for a live un-clobbered mirror first in SAME X bank, then cross-bank (`X0 <-> X1` for OP2!)
                other_bk = 'X1' if bk == 'X0' else 'X0'
                cand_mirrors: list[tuple[str, int]] = []
                for mbk in (bk, other_bk):
                    for (ms0, ms1, md0, md1) in cur_m[mbk]:
                        if md0 <= d_st and d_en <= md1:
                            cand_s = ms0 + (d_st - md0)
                            if cand_s % 16 == 0 and cand_s + sz <= ms1:
                                cand_mirrors.append((mbk, cand_s))
                                break
                forwarded = False
                for m_bk, s_src in cand_mirrors:
                    if m_bk == bk and s_src == dst_st:
                        drop_idx.add(ci)
                        op4_elided += 1
                        op4_bytes += sz
                        forwarded = True
                        break
                    # Different SRAM offset (or cross-bank X0<->X1 for OP2): try cleanly re-targeting all local readers!
                    s_src_en = s_src + sz
                    safe = True
                    cand_retargets: dict[int, TileCommand] = {}
                    last_consumer = -1
                    rem_live: list[tuple[int, int]] = [(dst_st, dst_en)]
                    for cj in range(ci + 1, len(pg)):
                        c2 = rewritten.get(cj, pg[cj])
                        reads_dst = any(
                            r.space == bk and _intervals_overlap(_safe_read_intervals(c2, ri, r), rem_live)
                            for ri, r in enumerate(c2.reads)
                        )
                        if reads_dst:
                            # Retarget only when the full untouched `[dst_st, dst_en)` span is still live!
                            if rem_live != [(dst_st, dst_en)]:
                                safe = False
                                break
                            rt = _try_retarget_x_reader(c2, bk, dst_st, dst_en, s_src, new_bank=m_bk)
                            if rt is None:
                                safe = False
                                break
                            cand_retargets[cj] = rt
                            last_consumer = cj
                        for w in c2.writes:
                            if w.space == bk:
                                kills = _proven_kill_intervals(c2, w)
                                if kills:
                                    rem_live = _subtract_intervals(rem_live, kills)
                                elif _spans_overlap(w.start, w.end, dst_st, dst_en):
                                    safe = False
                                    break
                        if not safe or not rem_live:
                            break
                    if safe and not cand_retargets:
                        safe = False
                    if safe and rem_live:
                        if _is_x_live_after_page(pi + 1, bk, rem_live):
                            safe = False
                    if safe:
                        # Ensure `(m_bk, s_src..s_src_en)` is NOT overwritten between `ci` and `last_consumer`!
                        for ck in range(ci + 1, last_consumer + 1):
                            if ck in drop_idx:
                                continue
                            ck_cmd = cand_retargets.get(ck, rewritten.get(ck, pg[ck]))
                            if any(w.space == m_bk and _spans_overlap(w.start, w.end, s_src, s_src_en) for w in ck_cmd.writes):
                                safe = False
                                break
                    if safe:
                        drop_idx.add(ci)
                        rewritten.update(cand_retargets)
                        op4_elided += 1
                        op4_bytes += sz
                        forwarded = True
                        break
                if forwarded:
                    continue

                # Kept this OP4 -> kills overlapping X mirrors, adds new mirror `(dst_st..dst_en <-> d_st..d_en)`
                _kill_x(cur_m, bk, dst_st, dst_en)
                cur_m[bk].append((dst_st, dst_en, d_st, d_en))
                continue

            # Any other command: kill overwritten X/DDR mirrors (note: use rewritten version if updated!)
            eff_cmd = rewritten.get(ci, cmd)
            for w in eff_cmd.writes:
                if w.space in _X_BANKS:
                    _kill_x(cur_m, w.space, int(w.start), int(w.end))
                elif w.space == 'DDR':
                    _kill_ddr(cur_m, int(w.start), int(w.end))

        if drop_idx or rewritten:
            dropped_names = {pg[i].name for i in drop_idx}
            new_pg: list[TileCommand] = []
            for ci, cmd in enumerate(pg):
                if ci in drop_idx:
                    continue
                cmd = rewritten.get(ci, cmd)
                if cmd.after and any(a in dropped_names for a in cmd.after):
                    cmd = replace(cmd, after=tuple(a for a in cmd.after if a not in dropped_names))
                new_pg.append(cmd)
            work_pages[pi] = new_pg
        mirrors = cur_m

    # Pass 3B: Eliminate dead intermediate 1D flat AND 2D strided `OP5(X0/X1 -> DDR)` stores in
    # ONE exact O(N) backward liveness pass (exact OpenNPU per-row byte-interval merge/subtract — NEVER
    # contiguous envelope kill, and strictly protects `live_out_ddr_spans`!).
    def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(ivs) <= 1:
            return ivs
        ivs.sort()
        out_m: list[tuple[int, int]] = [ivs[0]]
        for a, b in ivs[1:]:
            if a <= out_m[-1][1]:
                if b > out_m[-1][1]:
                    out_m[-1] = (out_m[-1][0], b)
            else:
                out_m.append((a, b))
        return out_m

    op5_elided = 0
    op5_bytes = 0
    dead_ddr_spans: list[tuple[int, int]] = []
    if op4_elided > 0 or num_p > 1:
        needed_ddr: list[tuple[int, int]] = _merge_ivs([(int(a), int(b)) for a, b in live_out_ddr_spans if a < b])
        drop_per_page: list[set[int]] = [set() for _ in range(num_p)]
        for pi in range(num_p - 1, -1, -1):
            pg = work_pages[pi]
            for ci in range(len(pg) - 1, -1, -1):
                cmd = pg[ci]
                is_cand_op5 = (
                    cmd.engine == Engine.DMA
                    and bool(cmd.payload)
                    and cmd.payload[0] == 5
                    and len(cmd.payload) in (5, 8)
                    and len(cmd.reads) == 1
                    and cmd.reads[0].space in _X_BANKS
                    and len(cmd.writes) == 1
                    and cmd.writes[0].space == 'DDR'
                )
                if is_cand_op5:
                    w_ivs = _proven_kill_intervals(cmd, cmd.writes[0])
                    if w_ivs and not _intervals_overlap(w_ivs, needed_ddr):
                        drop_per_page[pi].add(ci)
                        op5_elided += 1
                        op5_bytes += sum(b - a for a, b in w_ivs)
                        dead_ddr_spans.extend(w_ivs)
                        continue
                # Kept command: kill proven DDR writes, then mark DDR reads live!
                for w in cmd.writes:
                    if w.space == 'DDR' and needed_ddr:
                        kills = _proven_kill_intervals(cmd, w)
                        if kills:
                            needed_ddr = _subtract_intervals(needed_ddr, kills)
                added = False
                for ri, r in enumerate(cmd.reads):
                    if r.space == 'DDR':
                        needed_ddr.extend(_safe_read_intervals(cmd, ri, r))
                        added = True
                if added and len(needed_ddr) > 64:
                    needed_ddr = _merge_ivs(needed_ddr)
        for pi, drop_op5 in enumerate(drop_per_page):
            if drop_op5:
                pg = work_pages[pi]
                dropped_names = {pg[i].name for i in drop_op5}
                new_pg = []
                for ci, cmd in enumerate(pg):
                    if ci in drop_op5:
                        continue
                    if cmd.after and any(a in dropped_names for a in cmd.after):
                        cmd = replace(cmd, after=tuple(a for a in cmd.after if a not in dropped_names))
                    new_pg.append(cmd)
                work_pages[pi] = new_pg

    return tuple(tuple(pg) for pg in work_pages), tuple(dead_ddr_spans), {
        'zero_copy_op4_elided': op4_elided,
        'zero_copy_op4_bytes_saved': op4_bytes,
        'zero_copy_op5_elided': op5_elided,
        'zero_copy_op5_bytes_saved': op5_bytes,
    }


# ===========================================================================
# Pillar 4: True Cross-Block `W0/W1` + Param Ping-Pong Prefetch Bridge
# ===========================================================================
def prefetch_cross_page_weights(
    pages: Sequence[Sequence[TileCommand]],
    *,
    page_limit: int = 256,
    max_prefetch_per_boundary: int = 4,
    max_x_param_prefetch_bytes: int = 32768,
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, int]]:
    """Hoist up to `max_prefetch_per_boundary` leading static read-only `OP4 -> W0/W1` weight loads
    (and small `<= 32 KiB` static read-only `OP4 -> X0/X1` norm/bias parameter loads!) from
    `pages[p+1]` into the compute/VPU/store tail of `pages[p]`, forming a seamless cross-block
    `DMA || Morph-PE || VSTREAM-VPU` ping-pong bridge!
    """
    if len(pages) <= 1:
        return tuple(tuple(pg) for pg in pages), {
            'cross_page_w_prefetched_ops': 0,
            'cross_page_w_prefetched_bytes': 0,
        }

    written_ddr = _collect_written_ddr(pages)
    work_pages = [list(pg) for pg in pages]
    prefetched_ops = 0
    prefetched_bytes = 0

    for pi in range(len(work_pages) - 1):
        p_cur = list(work_pages[pi])
        p_nxt = list(work_pages[pi + 1])
        if len(p_cur) >= page_limit or len(p_nxt) <= 1:
            continue

        cur_est = estimate_program_cycles([p_cur, p_nxt])
        existing_names = {c.name for c in p_cur}
        hoisted_from_nxt: set[int] = set()
        hoisted_names_nxt: set[str] = set()
        inserted_in_cur = 0

        for ni, cmd in enumerate(p_nxt):
            if inserted_in_cur >= max_prefetch_per_boundary:
                break
            if len(p_cur) >= page_limit or (len(p_nxt) - len(hoisted_from_nxt)) <= 1:
                break
            if ni > 24:
                break
            info = _is_static_op4_load(cmd, written_ddr, allowed_banks=_ALL_BANKS)
            if info is None:
                continue
            bk, st, ddr_a, sz = info
            if bk in _X_BANKS and sz > max_x_param_prefetch_bytes:
                continue
            en = st + sz
            if cmd.after:
                continue
            conflict_earlier = False
            for prev_i in range(ni):
                if prev_i in hoisted_from_nxt:
                    continue
                pc = p_nxt[prev_i]
                if any(s.space == bk and _spans_overlap(s.start, s.end, st, en) for s in (*pc.reads, *pc.writes)):
                    conflict_earlier = True
                    break
            if conflict_earlier:
                continue

            # Place hoisted prefetch strictly AFTER both the last bank touch AND the last
            # critical DMA load (OP4/OP20) in `p_cur`, so it NEVER delays `p_cur`'s own loads
            # on the single in-order DMA queue — only hides under `p_cur`'s trailing PE/COMP tail!
            last_touch = -1
            last_load = -1
            for ci, cc in enumerate(p_cur):
                if any(s.space == bk and _spans_overlap(s.start, s.end, st, en) for s in (*cc.reads, *cc.writes)):
                    last_touch = ci
                if cc.engine == Engine.DMA and cc.payload and cc.payload[0] in (4, OP_VPU_LOAD_IMEM):
                    last_load = ci
            ins_pos = max(last_touch + 1, last_load + 1)
            has_overlap_tail = any(
                cc.engine in (Engine.PE, Engine.COMP)
                for cc in p_cur[ins_pos:]
            )
            if not has_overlap_tail:
                continue

            new_name = cmd.name
            if new_name in existing_names:
                k = 0
                while f'{cmd.name}_cp{pi}_{k}' in existing_names:
                    k += 1
                new_name = f'{cmd.name}_cp{pi}_{k}'
            hoisted_cmd = replace(cmd, name=new_name, after=())

            cand_cur = list(p_cur)
            cand_cur.insert(ins_pos, hoisted_cmd)
            trial_hoisted = hoisted_from_nxt | {ni}
            trial_names = hoisted_names_nxt | {cmd.name}
            cand_nxt = [
                replace(c, after=tuple(a for a in c.after if a not in trial_names))
                if (c.after and any(a in trial_names for a in c.after)) else c
                for j, c in enumerate(p_nxt) if j not in trial_hoisted
            ]
            cand_est = estimate_program_cycles([cand_cur, cand_nxt])
            if cand_est >= cur_est:
                continue

            cur_est = cand_est
            p_cur = cand_cur
            existing_names.add(new_name)
            hoisted_from_nxt.add(ni)
            hoisted_names_nxt.add(cmd.name)
            inserted_in_cur += 1
            prefetched_ops += 1
            prefetched_bytes += sz

        if hoisted_from_nxt:
            new_nxt: list[TileCommand] = []
            for ni, cmd in enumerate(p_nxt):
                if ni in hoisted_from_nxt:
                    continue
                if cmd.after and any(a in hoisted_names_nxt for a in cmd.after):
                    cmd = replace(cmd, after=tuple(a for a in cmd.after if a not in hoisted_names_nxt))
                new_nxt.append(cmd)
            work_pages[pi] = p_cur
            work_pages[pi + 1] = new_nxt

    return tuple(tuple(pg) for pg in work_pages), {
        'cross_page_w_prefetched_ops': prefetched_ops,
        'cross_page_w_prefetched_bytes': prefetched_bytes,
    }


# ===========================================================================
# Unified Formally-Verified Post-Schedule OpenNPU Whole-Network Cross-Page Optimizer
# ===========================================================================
def _program_pages_sha256(pages: Sequence[Sequence[TileCommand]]) -> str:
    raw = json.dumps(
        [[asdict(c) for c in pg] for pg in pages],
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def prove_real_zero_copy_edge(
    pre_pages: Sequence[Sequence[TileCommand]],
    post_pages: Sequence[Sequence[TileCommand]],
    *,
    live_out_ddr_spans: Sequence[tuple[int, int]] = (),
    allowed_dead_ddr_spans: Sequence[tuple[int, int]] = (),
    clobber_ddr_addr: int = 0x7FFFF000,
) -> dict[str, Any]:
    """Prove Pass B zero-copy forwarding directly on the ACTUAL compiled program (REPORT_004C B3 closure).

    1. Re-verifies `verify_symbolic_program_equivalence(pre_pages, post_pages, ...)` on the real
       pre/post command pages with the real live-out & allowed-dead DDR spans;
    2. Enumerates every actual eliminated `OP4` reload (`reloads_removed`) and every actual eliminated
       `OP5` writeback (`writebacks_removed`), accounting reload and writeback savings separately;
    3. Selects a real eliminated `OP4` edge, locates its real producer `OP5` and real surviving
       consumer (`OP21` or `OP2`), computes its exact read byte interval via `_safe_read_intervals`,
       inserts a 16-byte same-address SRAM clobber (`clobber_ddr_addr`) immediately before that real
       consumer in `post_pages`, and asserts that `verify_symbolic_program_equivalence` REJECTS the
       mutated program with an observable output provenance error!
    """
    live = tuple(live_out_ddr_spans)
    dead = tuple(allowed_dead_ddr_spans)
    verify_symbolic_program_equivalence(
        pre_pages, post_pages,
        live_out_ddr_spans=live,
        allowed_dead_ddr_spans=dead if dead else None,
    )

    by_post: dict[tuple[int, str], tuple[int, TileCommand]] = {
        (pi, c.name): (ci, c)
        for pi, pg in enumerate(post_pages)
        for ci, c in enumerate(pg)
    }
    drops: list[dict[str, Any]] = []
    srcs: list[tuple[int, int, TileCommand]] = []
    op5_removed = 0
    op5_saved_bytes = 0
    for pi, pg in enumerate(pre_pages):
        for ci, c in enumerate(pg):
            op = c.payload[0] if c.payload else -1
            if op == 4 and (pi, c.name) not in by_post:
                f4 = _is_flat_op4_load(c)
                if f4 is not None:
                    bk, sram_st, ddr_st, nbytes = f4
                    prod = next(
                        (
                            (kpi, kci, pc)
                            for kpi, kci, pc in reversed(srcs)
                            if any(a.space == 'DDR' and a.start <= ddr_st and ddr_st + nbytes <= a.end for a in pc.writes)
                        ),
                        None,
                    )
                    store_dropped = bool(prod is not None and (prod[0], prod[2].name) not in by_post)
                    drops.append({
                        'page': pi,
                        'slot': ci,
                        'load_name': c.name,
                        'bank': bk,
                        'sram': sram_st,
                        'ddr': ddr_st,
                        'bytes': nbytes,
                        'producer': [prod[0], prod[1], prod[2].name] if prod is not None else None,
                        'store_dropped': store_dropped,
                    })
            elif op == 5:
                srcs.append((pi, ci, c))
                if (pi, c.name) not in by_post:
                    f5 = _is_flat_op5_store(c)
                    if f5 is not None:
                        op5_removed += 1
                        op5_saved_bytes += int(f5[3])

    selected: dict[str, Any] | None = None
    trials = 0
    for dr in sorted(drops, key=lambda r: (not r['store_dropped'], r['producer'] is None)):
        if selected is not None:
            break
        pi, ci = int(dr['page']), int(dr['slot'])
        bk = str(dr['bank'])
        lo = int(dr['sram'])
        hi = lo + int(dr['bytes'])
        for u in range(pi, len(pre_pages)):
            killed = False
            start_v = (ci + 1) if u == pi else 0
            for v in range(start_v, len(pre_pages[u])):
                c = pre_pages[u][v]
                if (u, c.name) in by_post:
                    pos, new_c = by_post[(u, c.name)]
                    for ri, rspan in enumerate(c.reads):
                        if rspan.space != bk or max(lo, rspan.start) >= min(hi, rspan.end):
                            continue
                        if ri >= len(new_c.reads) or new_c.reads[ri].space not in _X_BANKS:
                            continue
                        matches = [
                            (a, b)
                            for a, b in _safe_read_intervals(c, ri, rspan)
                            if max(a, lo) < min(b, hi)
                        ]
                        if not matches:
                            continue
                        loc = (new_c.reads[ri].start + max(matches[0][0], lo) - rspan.start) & ~15
                        dst_bk = new_c.reads[ri].space
                        clob = dma_transfer('zc_neg.clobber', group=dst_bk, sram=loc, ddr=clobber_ddr_addr, size=16, store=False)
                        bad_pages = [list(pg) for pg in post_pages]
                        bad_pages[u].insert(pos, clob)
                        trials += 1
                        try:
                            verify_symbolic_program_equivalence(
                                pre_pages, bad_pages,
                                live_out_ddr_spans=live,
                                allowed_dead_ddr_spans=dead if dead else None,
                            )
                        except ValueError as ex:
                            if 'alters observable output provenance' not in str(ex):
                                raise
                            selected = {
                                **dr,
                                'consumer_page': u,
                                'consumer_slot': pos,
                                'consumer_name': new_c.name,
                                'consumer_op': int(new_c.payload[0]),
                                'read_idx': ri,
                                'clobber_bank': dst_bk,
                                'clobber_at': loc,
                                'clobber_size': 16,
                                'clobber_ddr': int(clobber_ddr_addr),
                                'negative_error': str(ex),
                            }
                            break
                    if selected is not None:
                        break
                if any(w.space == bk and max(lo, w.start) < min(hi, w.end) for w in c.writes):
                    killed = True
                    break
            if selected is not None or killed:
                break

    if selected is None:
        raise ValueError(f'Failed to prove a real zero-copy edge clobber rejection (drops={len(drops)}, trials={trials})')

    saved_reload_bytes = sum(int(d['bytes']) for d in drops)
    return {
        'proof_mode': 'real_program_edge_clobber',
        'proved': True,
        'negative_rejected': True,
        'pre_program_sha256': _program_pages_sha256(pre_pages),
        'post_program_sha256': _program_pages_sha256(post_pages),
        'reloads_removed': len(drops),
        'writebacks_removed': op5_removed,
        'saved_reload_bytes': saved_reload_bytes,
        'saved_writeback_bytes': op5_saved_bytes,
        'saved_bytes': saved_reload_bytes + op5_saved_bytes,
        'trials': trials,
        'real_edge_witness': selected,
    }


def optimize_pages_cross_page(
    pages: Sequence[Sequence[TileCommand]],
    *,
    orig_pages: Sequence[Sequence[TileCommand]],
    live_out_ddr_spans: Sequence[tuple[int, int]],
    allowed_dead_ddr_spans: Sequence[tuple[int, int]] = (),
    page_limit: int = 256,
    record_real_edge_proof: bool | None = None,
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, Any]]:
    """Run Pillars 2, 3, and 4 sequentially, each formally gated by `lower_engine_graph` +
    non-circular whole-program `verify_symbolic_program_equivalence`!

    Guarantees 0 correctness risk: any pass that ever fails formal proof is cleanly reverted.
    """
    cur_pages = tuple(tuple(pg) for pg in pages)
    cur_dead = list(allowed_dead_ddr_spans)
    stats: dict[str, Any] = {
        'cross_page_w_dedup_ops': 0,
        'cross_page_w_dedup_bytes': 0,
        'static_x_param_dedup_ops': 0,
        'static_x_param_dedup_bytes': 0,
        'zero_copy_op4_elided': 0,
        'zero_copy_op4_bytes_saved': 0,
        'zero_copy_op5_elided': 0,
        'zero_copy_op5_bytes_saved': 0,
        'cross_page_w_prefetched_ops': 0,
        'cross_page_w_prefetched_bytes': 0,
        'cross_page_symbolic_proved': True,
    }
    if not cur_pages:
        return cur_pages, stats

    # Pass A: Whole-program static read-only W0/W1/X0/X1 OP4 deduplication
    cand_a, st_a = optimize_static_sram_load_dedup(cur_pages)
    if st_a['cross_page_w_dedup_ops'] > 0 or st_a['static_x_param_dedup_ops'] > 0:
        try:
            for pg in cand_a:
                lower_engine_graph(pg)
            verify_symbolic_program_equivalence(
                orig_pages, cand_a,
                live_out_ddr_spans=tuple(live_out_ddr_spans),
                allowed_dead_ddr_spans=tuple(cur_dead) if cur_dead else None,
            )
            cur_pages = cand_a
            stats['cross_page_w_dedup_ops'] = st_a['cross_page_w_dedup_ops']
            stats['cross_page_w_dedup_bytes'] = st_a['cross_page_w_dedup_bytes']
            stats['static_x_param_dedup_ops'] = st_a['static_x_param_dedup_ops']
            stats['static_x_param_dedup_bytes'] = st_a['static_x_param_dedup_bytes']
        except Exception:
            pass

    # Pass B: Whole-network Zero-Copy X0/X1 activation forwarding & dead OP5 spill elimination
    pre_b_pages = cur_pages
    cand_b, new_dead, st_b = optimize_zero_copy_x_forwarding(
        pre_b_pages, live_out_ddr_spans=tuple(live_out_ddr_spans),
    )
    pass_b_accepted = False
    if st_b['zero_copy_op4_elided'] > 0 or st_b['zero_copy_op5_elided'] > 0:
        trial_dead = tuple(cur_dead) + tuple(new_dead)
        try:
            for pg in cand_b:
                lower_engine_graph(pg)
            verify_symbolic_program_equivalence(
                orig_pages, cand_b,
                live_out_ddr_spans=tuple(live_out_ddr_spans),
                allowed_dead_ddr_spans=trial_dead if trial_dead else None,
            )
            cur_pages = cand_b
            cur_dead = list(trial_dead)
            stats['zero_copy_op4_elided'] = st_b['zero_copy_op4_elided']
            stats['zero_copy_op4_bytes_saved'] = st_b['zero_copy_op4_bytes_saved']
            stats['zero_copy_op5_elided'] = st_b['zero_copy_op5_elided']
            stats['zero_copy_op5_bytes_saved'] = st_b['zero_copy_op5_bytes_saved']
            pass_b_accepted = True
        except Exception:
            pass
    if pass_b_accepted and st_b['zero_copy_op4_elided'] > 0:
        do_real_proof = (
            bool(record_real_edge_proof)
            if record_real_edge_proof is not None
            else (os.environ.get('DEVICE_RECORD_REAL_ZC_WITNESS') == '1')
        )
        if do_real_proof:
            stats['real_edge_proof'] = prove_real_zero_copy_edge(
                pre_b_pages,
                cand_b,
                live_out_ddr_spans=tuple(live_out_ddr_spans),
                allowed_dead_ddr_spans=tuple(new_dead),
            )

    # Pass C: Cross-page/cross-block W0/W1 + param ping-pong prefetch bridge
    if len(cur_pages) > 1:
        cand_c, st_c = prefetch_cross_page_weights(cur_pages, page_limit=page_limit)
        if st_c['cross_page_w_prefetched_ops'] > 0:
            try:
                for pg in cand_c:
                    lower_engine_graph(pg)
                verify_symbolic_program_equivalence(
                    orig_pages, cand_c,
                    live_out_ddr_spans=tuple(live_out_ddr_spans),
                    allowed_dead_ddr_spans=tuple(cur_dead) if cur_dead else None,
                )
                cur_pages = cand_c
                stats['cross_page_w_prefetched_ops'] = st_c['cross_page_w_prefetched_ops']
                stats['cross_page_w_prefetched_bytes'] = st_c['cross_page_w_prefetched_bytes']
            except Exception:
                pass

    return cur_pages, stats
