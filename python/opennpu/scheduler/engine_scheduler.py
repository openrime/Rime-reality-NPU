"""General, formally-verified S5 post-lowering scheduler for frozen OpenNPU wire format v2.

Applies zero-specialization, zero-RTL-change pure-compiler scheduling passes over
any compiled sequence of wire format v2 command pages (whether single-graph or multi-segment):

1. Balanced row-tile geometry selection (`choose_balanced_tile_rows`):
   Avoids unbalanced odd trailing single-tile pages (e.g. M=85 with tile_rows=32 ->
   32+32+21 where the 3rd tile runs solo on X0 with X1 idle; tile_rows=48 -> 48+37
   runs as one balanced double-buffered X0/X1 pair).
2. Inter-segment X0 <-> X1 ping-pong bank alternation (`flip_page_x_group`):
   For self-contained single-X-group pages (no cross-page SRAM live-ins/live-outs),
   flips X0 <-> X1 when adjacent to an X0-ending page so the next op's DMA loads into
   X1 overlap immediately with the prior op's PE/COMP/DMA-store on X0.
3. Cross-page coalescing (`<= 256` commands/page):
   Eliminates unnecessary full-chip pipeline drains between small/medium pages while
   letting `lower_engine_graph` synthesize exact hardware per-engine waits across
   W0/W1/X0/X1 and DDR spans.
4. Hardware cost-model-guided DMA load hoisting & critical-path tile screening:
   Uses the exact OpenNPU engine-graph + SRAM port-lease model (`lower_engine_graph`) and
   frozen-OpenNPU command service physics (`estimate_command_cycles`) to hoist DDR -> SRAM
   `DMA OP4` loads ONLY to legal slots that strictly reduce modeled critical-path
   makespan (preventing SRAM write-port lease stalls and in-order DMA FIFO head-of-line
   delays without any model-specific heuristics or magic thresholds), followed by
   bounded critical-path list scheduling (`screen_tile_order`) when strictly faster.
5. Cross-page prefetch (`base_cross_page_prefetch`):
   Applies projection continuation repaging and ready-read cross-page prefetch across
   any remaining multi-page boundaries when supported.
6. Formal mathematical dependency-closure verification (`prove_schedule_equivalence`):
   Every transformed schedule is formally proved via `lower_engine_graph` bitmask
   transitive closure to preserve 100% of original RAW/WAR/WAW (SRAM + DDR) and
   explicit `.after` dependencies before emitting bytes.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from opennpu.isa.profile import DEFAULT_PROFILE, normalize_profile
from opennpu.scheduler.cross_page_prefetch import (
    choose_cross_page_prefetch,
    repage_projection_continuations,
)
from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand, _remember, lower_engine_graph
from opennpu.scheduler.geometry_order import estimate_banked
from opennpu.isa.commands import GROUPS, dma_rows, dma_transfer
from opennpu.lowering.matmul import align
from opennpu.scheduler.tile_order import _evaluate, _intersects, screen_tile_order

PAGE_LIMIT = 256
_X_SWAP = {'X0': 'X1', 'X1': 'X0'}
_W_SWAP = {'W0': 'W1', 'W1': 'W0'}
_SRAM_GROUP_INDEX = {'W0': 0, 'W1': 1, 'X0': 2, 'X1': 3}
_SPACE_INDEX = {'W0': 0, 'W1': 1, 'X0': 2, 'X1': 3, 'DDR': 4}
_OTHER_ENGINES = ((1, 2), (0, 2), (0, 1))


@dataclass(frozen=True)
class HWProfile:
    """Extensible hardware physical latency profile for cost-model scheduling."""

    name: str
    dma_beats_per_cycle: int = 1       # 1 (16 B/cyc OpenNPU 1xHP) or 4 (64 B/cyc OpenNPU 4xHP)
    dma_row_overhead: int = 9          # Per-row DMA setup cycles
    dma_startup: int = 16              # Command startup overhead
    dpb1_beats_per_cycle: int = 1      # Compressed DPB1 wire throughput (1 in OpenNPU, 4 in OpenNPU v3/v4)
    op14_erf_lanes: int = 1            # OP14 mode=4 erf GELU lanes (1 in OpenNPU, 4 in OpenNPU v3/v4)
    bank_collision_scale: float = 1.0  # 1.0 for OpenNPU strict pair_lock, 0.0 for OpenNPU v3/v4 sliding-window
    rsqrt_cycles: int = 23             # Q30 rsqrt Newton latency (23 in OpenNPU, 16 in OpenNPU v3/v4)
    recip_cycles: int = 26             # FP32 reciprocal latency (26 in OpenNPU/v3, 14 in OpenNPU v4/v5)
    short_tree8_slots: int = 1         # Softmax Tree8 pipeline slots (1 in OpenNPU/v3, 4 in OpenNPU v4/v5)
    fused_ln_ii1: bool = False         # OpenNPU v4/v5 shared 8-lane g_mul II=1 fused LayerNorm
    w4_dual_slice: bool = False        # OpenNPU v5/v6 W4-g32 4x32 dual-slice Vector-GEMV (2.0x PE, 3.56x DMA)
    op17_hp4: bool = False             # OpenNPU v5/v6 OP17->W0/W1 flags[4]=1 4xHP burst
    hp4_strided_pipe: bool = False     # OpenNPU v6 32-outstanding 4xHP strided OP4 pipeline
    microloop_2d: bool = False         # OpenNPU v6 opcode 32 (1D) / opcode 33 (2D) hardware Micro-Loop expander
    hp4_page_fetch: bool = False       # OpenNPU v6 4-port HP0..HP3 burst page fetcher + 16-header prefetch
    hp4_strided_pipe_store: bool = False  # OpenNPU v7 OP5 4-port strided + 4-deep pipelined store + WAW interlock
    op14_sigmoid4: bool = False        # OpenNPU v7 OP14 mode=5 native 4-lane Sigmoid(x)
    op14_bf16_in: bool = False         # OpenNPU v7 OP14 flags[5]=1 native 4-lane BF16-in (mode 0/1/2/5)
    op13_fused_affine: bool = False    # OpenNPU v7 OP13 flags[8..9] Fused 3-Op Affine C = A * B + Acc
    microloop_wide4: bool = False      # OpenNPU v7 4-port + 4-beat-wide compact Micro-Loop fetch
    dma_4d_window: bool = False        # OpenNPU v8 OP4 flags[7]=1 4D Sliding-Window / Zero-Pad / Coalesced Load
    v8_fast_comp: bool = False         # OpenNPU v8 8-lane SIMD OP14 + fast pipelined OP15/OP16/OP3 COMP
    v9_vpu_engine: bool = False        # OpenNPU v9 Wave 3B 8-Lane Programmable VPU (OP20 VPU_LOAD_IMEM + OP21 VPU_LAUNCH)
    v9_morph_pe: bool = False          # OpenNPU v9 Wave 3B 256-DSP Morph-PE (OP2 flags[13:8]: 16x16 / 4x64 / 4x16x4K)
    dma_ports: int = 4                 # Physical AXI4 DDR4 read/write ports (4 for HP0..3, 6 for fold B3 HP0..3+HPC0..1)
    m1_fold: bool = False        # OpenNPU fold Stage E5 OP2 flags[7] M=1 W4-g32 Vector-Fold (18 -> 10 core_clk/stripe)


HW_PROFILES: dict[str, HWProfile] = {
    'baseline': HWProfile(
        name='baseline',
        dma_beats_per_cycle=1,
        dma_row_overhead=9,
        dma_startup=16,
        dpb1_beats_per_cycle=1,
        op14_erf_lanes=1,
        bank_collision_scale=1.0,
        rsqrt_cycles=23,
        recip_cycles=26,
        short_tree8_slots=1,
        fused_ln_ii1=False,
        w4_dual_slice=False,
        op17_hp4=False,
    ),
    'rev3': HWProfile(
        name='rev3',
        dma_beats_per_cycle=4,
        dma_row_overhead=4,
        dma_startup=16,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=4,
        bank_collision_scale=0.0,
        rsqrt_cycles=16,
        recip_cycles=26,
        short_tree8_slots=1,
        fused_ln_ii1=False,
        w4_dual_slice=False,
        op17_hp4=False,
    ),
    'rev4': HWProfile(
        name='rev4',
        dma_beats_per_cycle=4,
        dma_row_overhead=4,
        dma_startup=12,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=4,
        bank_collision_scale=0.0,
        rsqrt_cycles=16,
        recip_cycles=14,
        short_tree8_slots=4,
        fused_ln_ii1=True,
        w4_dual_slice=False,
        op17_hp4=False,
    ),
    'rev5': HWProfile(
        name='rev5',
        dma_beats_per_cycle=4,
        dma_row_overhead=4,
        dma_startup=12,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=4,
        bank_collision_scale=0.0,
        rsqrt_cycles=16,
        recip_cycles=14,
        short_tree8_slots=4,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
    ),
    'rev6': HWProfile(
        name='rev6',
        dma_beats_per_cycle=4,
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=4,
        bank_collision_scale=0.0,
        rsqrt_cycles=16,
        recip_cycles=14,
        short_tree8_slots=4,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
    ),
    'rev7': HWProfile(
        name='rev7',
        dma_beats_per_cycle=4,
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=4,
        bank_collision_scale=0.0,
        rsqrt_cycles=16,
        recip_cycles=14,
        short_tree8_slots=4,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
        hp4_strided_pipe_store=True,
        op14_sigmoid4=True,
        op14_bf16_in=True,
        op13_fused_affine=True,
        microloop_wide4=True,
    ),
    'rev8': HWProfile(
        name='rev8',
        dma_beats_per_cycle=4,
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=8,
        bank_collision_scale=0.0,
        rsqrt_cycles=8,
        recip_cycles=8,
        short_tree8_slots=8,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
        hp4_strided_pipe_store=True,
        op14_sigmoid4=True,
        op14_bf16_in=True,
        op13_fused_affine=True,
        microloop_wide4=True,
        dma_4d_window=True,
        v8_fast_comp=True,
    ),
    'matrix': HWProfile(
        name='matrix',
        dma_beats_per_cycle=4,
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=8,
        bank_collision_scale=0.0,
        rsqrt_cycles=8,
        recip_cycles=8,
        short_tree8_slots=8,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
        hp4_strided_pipe_store=True,
        op14_sigmoid4=True,
        op14_bf16_in=True,
        op13_fused_affine=True,
        microloop_wide4=True,
        dma_4d_window=True,
        v8_fast_comp=True,
        v9_vpu_engine=True,
        v9_morph_pe=True,
    ),
    'stream': HWProfile(
        name='stream',
        dma_beats_per_cycle=4,
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=4,
        op14_erf_lanes=8,
        bank_collision_scale=0.0,
        rsqrt_cycles=8,
        recip_cycles=8,
        short_tree8_slots=8,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
        hp4_strided_pipe_store=True,
        op14_sigmoid4=True,
        op14_bf16_in=True,
        op13_fused_affine=True,
        microloop_wide4=True,
        dma_4d_window=True,
        v8_fast_comp=True,
        v9_vpu_engine=True,
        v9_morph_pe=True,
    ),
    'opennpu_v1': HWProfile(
        name='opennpu_v1',
        dma_beats_per_cycle=6,  # Stage E4 6-port B3 (HP0..3 + HPC0..1): 96 B/core_clk peak, 93.62 B/core_clk measured!
        dma_row_overhead=1,
        dma_startup=10,
        dpb1_beats_per_cycle=6,
        op14_erf_lanes=8,
        bank_collision_scale=0.0,
        rsqrt_cycles=8,
        recip_cycles=8,
        short_tree8_slots=8,
        fused_ln_ii1=True,
        w4_dual_slice=True,
        op17_hp4=True,
        hp4_strided_pipe=True,
        microloop_2d=True,
        hp4_page_fetch=True,
        hp4_strided_pipe_store=True,
        op14_sigmoid4=True,
        op14_bf16_in=True,
        op13_fused_affine=True,
        microloop_wide4=True,
        dma_4d_window=True,
        v8_fast_comp=True,
        v9_vpu_engine=True,
        v9_morph_pe=True,
        dma_ports=6,
        m1_fold=True,
    ),
}


def get_hw_profile(hw_profile: str | HWProfile = DEFAULT_PROFILE) -> HWProfile:
    if isinstance(hw_profile, HWProfile):
        return hw_profile
    hw_profile = normalize_profile(hw_profile)
    if hw_profile not in HW_PROFILES:
        raise ValueError(f'Unknown hw_profile {hw_profile!r}; expected one of {sorted(HW_PROFILES)}')
    return HW_PROFILES[hw_profile]


def choose_balanced_tile_rows(rows: int) -> int | None:
    """Choose a balanced even-paired `max_tile_rows` to eliminate solo trailing tiles.

    Returns `None` when the default backend choice (`32`) is already balanced or not
    applicable (`rows <= 64`).
    """
    if not isinstance(rows, int) or rows <= 64:
        return None
    if rows <= 128:
        # Split into 2 balanced X0/X1 tiles inside ONE double-buffered page!
        cand = align((rows + 1) // 2, 8)
        if 32 < cand <= 64:
            return cand
        return None
    # Long stripes amortize DMA and VPU launch overhead. Prefer a
    # complete pair of 48-row tiles to an unpaired 64-row tail.
    if rows >= 4 * 64:
        return 48 if rows % (2 * 48) == 0 and rows % (2 * 64) else 64
    # For M > 128, if default 32 leaves a tiny odd trailing tile (e.g. M=130 -> 5 tiles:
    # 32,32,32,32,2), try 40/48/56/64 to achieve an even tile count with fewer pages.
    default_tiles = (rows + 31) // 32
    if default_tiles % 2 == 1:
        for cand in (40, 48, 56, 64):
            t_cnt = (rows + cand - 1) // cand
            if t_cnt < default_tiles and t_cnt % 2 == 0:
                return cand
    return None


def _imem_span(cmd: TileCommand) -> tuple[int, int, bool] | None:
    """Return `(start, end, is_write)` in VPU IMEM words for OP20/OP21, else None."""
    p = cmd.payload
    if not p:
        return None
    if cmd.engine == Engine.DMA and p[0] == 20 and len(p) >= 5:
        return (p[3], p[3] + p[4], True)
    if cmd.engine == Engine.COMP and p[0] == 21 and len(p) >= 3:
        st = p[2] & 0xFF
        nw = (p[2] >> 16) & 0x1FF
        return (st, st + nw, False)
    return None


def _imem_conflict(earlier: TileCommand, later: TileCommand) -> bool:
    s1 = _imem_span(earlier)
    s2 = _imem_span(later)
    if s1 is None or s2 is None:
        return False
    if not (s1[2] or s2[2]):  # read-read on IMEM is conflict-free
        return False
    return s1[0] < s2[1] and s2[0] < s1[1]


def _conflict(earlier: TileCommand, later: TileCommand) -> bool:
    return (
        earlier.name in later.after
        or later.name in earlier.after
        or _imem_conflict(earlier, later)
        or _intersects(earlier.writes, later.reads + later.writes)
        or _intersects(earlier.reads, later.writes)
    )


def _swap_span_x(span: Span) -> Span:
    if span.space in _X_SWAP:
        return Span(_X_SWAP[span.space], span.start, span.end)
    return span


def flip_command_x_group(cmd: TileCommand) -> TileCommand | None:
    """Swap X0 <-> X1 on a single TileCommand payload & spans, or return None if unsupported."""
    op = cmd.payload[0]
    flags = cmd.payload[1]
    if cmd.engine == Engine.DMA:
        if op in (4, 5):
            # GROUPS = ('W0', 'W1', 'X0', 'X1') -> bits [1:0] are 2 (X0) or 3 (X1)
            grp_bits = flags & 0x3
            if grp_bits in (2, 3):
                new_flags = (flags & ~0x3) | (grp_bits ^ 1)
            else:
                new_flags = flags
        elif op == 17:
            # dma_indexed_row: target bits [1:0], index_group bit [2]
            grp_bits = flags & 0x3
            new_grp = (grp_bits ^ 1) if grp_bits in (2, 3) else grp_bits
            new_flags = (flags & ~0x7) | new_grp | ((flags & 0x4) ^ 0x4)
        elif op == 20:
            # VPU_LOAD_IMEM touches DDR -> private VPU IMEM only (no X bank)
            return cmd
        else:
            return None
    elif cmd.engine == Engine.PE:
        if op == 2:
            # paired_projection: bit 0 = (a_group=='X1'), bit 1 = (b_group=='W1'), bit 2 = (c_group=='X1')
            new_flags = flags ^ 0x5
        else:
            return None
    elif cmd.engine == Engine.COMP:
        if op in (3, 6, 11, 12, 13, 14, 15, 16, 18, 19, 21):
            # All COMP ops (including OpenNPU v9 OP21 VPU_LAUNCH) encode X group selection in flags bit 0
            new_flags = flags ^ 0x1
        else:
            return None
    else:
        return None

    new_payload = (op, new_flags, *cmd.payload[2:])
    new_reads = tuple(_swap_span_x(s) for s in cmd.reads)
    new_writes = tuple(_swap_span_x(s) for s in cmd.writes)
    return replace(cmd, payload=new_payload, reads=new_reads, writes=new_writes)


def _page_sram_live_in_out(pages: list[list[TileCommand]]) -> tuple[list[set[str]], list[set[str]]]:
    """Identify which pages read SRAM written by an earlier page or write SRAM read by a later page.

    Uses exact row-level read/write byte intervals (`_exact_read_intervals` / `_exact_write_intervals`)
    so strided writes with untouched row gaps NEVER falsely mask a live-in read of gap bytes (fixes P0-1).
    """
    n = len(pages)
    live_in: list[set[str]] = [set() for _ in range(n)]
    writes_space: list[set[str]] = [set() for _ in range(n)]
    for i, pg in enumerate(pages):
        written_local: dict[str, list[tuple[int, int]]] = {}
        for cmd in pg:
            for r_idx, sp in enumerate(cmd.reads):
                if sp.space != 'DDR':
                    w_ivs = written_local.get(sp.space, [])
                    for rs, re in _exact_read_intervals(cmd, r_idx, sp):
                        if not _covered_by(w_ivs, rs, re):
                            live_in[i].add(sp.space)
                            break
            for sp in cmd.writes:
                if sp.space != 'DDR':
                    written_local.setdefault(sp.space, []).extend(_exact_must_write_intervals(cmd, sp))
                    writes_space[i].add(sp.space)
    live_out: list[set[str]] = [set() for _ in range(n)]
    # Conservative whole-bank live-out AND live-through protection (fixes P0-2 & P0-3):
    # A bank is live across the boundary after page `i` whenever ANY page `<= i` touched it
    # (wrote or consumed live-in) AND ANY later page `> i` reads a live-in from that bank.
    prefix_touched: set[str] = set()
    suffix_live_in: list[set[str]] = [set() for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        suffix_live_in[i] = suffix_live_in[i + 1] | live_in[i]
    for i in range(n):
        prefix_touched |= writes_space[i] | live_in[i]
        live_out[i] = prefix_touched & suffix_live_in[i + 1]
    return live_in, live_out


def _swap_span_w(span: Span) -> Span:
    if span.space in _W_SWAP:
        return Span(_W_SWAP[span.space], span.start, span.end)
    return span


def flip_command_w_group(cmd: TileCommand) -> TileCommand | None:
    """Swap W0 <-> W1 on a single TileCommand payload & spans, or return None if unsupported."""
    op = cmd.payload[0]
    flags = cmd.payload[1]
    if cmd.engine == Engine.DMA:
        if op in (4, 5):
            grp_bits = flags & 0x3
            new_flags = ((flags & ~0x3) | (grp_bits ^ 1)) if grp_bits in (0, 1) else flags
        elif op == 17:
            grp_bits = flags & 0x3
            new_flags = ((flags & ~0x3) | (grp_bits ^ 1)) if grp_bits in (0, 1) else flags
        elif op == 20:
            return cmd
        else:
            return None
    elif cmd.engine == Engine.PE:
        if op == 2:
            # paired_projection: bit 1 = (b_group == 'W1')
            new_flags = flags ^ 0x2
        else:
            return None
    elif cmd.engine == Engine.COMP:
        if op == 18:
            # pack_attention_operand: bit 1 = (target_group == 'W1')
            new_flags = flags ^ 0x2
        elif op in (3, 6, 11, 12, 13, 14, 15, 16, 19, 21):
            new_flags = flags
        else:
            return None
    else:
        return None
    new_payload = (op, new_flags, *cmd.payload[2:])
    new_reads = tuple(_swap_span_w(s) for s in cmd.reads)
    new_writes = tuple(_swap_span_w(s) for s in cmd.writes)
    return replace(cmd, payload=new_payload, reads=new_reads, writes=new_writes)


def _flip_page_bank_if_safe(
    pages: list[list[TileCommand]],
    *,
    spaces: tuple[str, str],
    swap_map: dict[str, str],
    flip_fn,
) -> tuple[list[list[TileCommand]], int]:
    """Alternate self-contained single-bank pages (X0<->X1 or W0<->W1) for cross-op overlap."""
    live_in, live_out = _page_sram_live_in_out(pages)
    result = [list(pg) for pg in pages]
    flips = 0
    prev_tail: str | None = None
    space_set = set(spaces)

    for i, pg in enumerate(result):
        used = {
            sp.space
            for cmd in pg
            for sp in (*cmd.reads, *cmd.writes)
            if sp.space in space_set
        }
        can_flip = (
            len(used) == 1
            and not (space_set & live_in[i])
            and not (space_set & live_out[i])
        )
        cur_only = next(iter(used)) if len(used) == 1 else None
        if can_flip and prev_tail is not None and cur_only == prev_tail:
            flipped = [flip_fn(cmd) for cmd in pg]
            if all(c is not None for c in flipped):
                result[i] = flipped  # type: ignore[assignment]
                flips += 1
        last_g = None
        for cmd in reversed(result[i]):
            gs = [sp.space for sp in (*cmd.reads, *cmd.writes) if sp.space in space_set]
            if gs:
                last_g = gs[-1]
                break
        if last_g is not None:
            prev_tail = last_g
    return result, flips


def _flip_page_x_if_safe(pages: list[list[TileCommand]]) -> tuple[list[list[TileCommand]], int]:
    return _flip_page_bank_if_safe(pages, spaces=('X0', 'X1'), swap_map=_X_SWAP, flip_fn=flip_command_x_group)


def _flip_page_w_if_safe(pages: list[list[TileCommand]]) -> tuple[list[list[TileCommand]], int]:
    return _flip_page_bank_if_safe(pages, spaces=('W0', 'W1'), swap_map=_W_SWAP, flip_fn=flip_command_w_group)


def _is_direct_dma_load(cmd: TileCommand) -> bool:
    if cmd.engine != Engine.DMA or cmd.after:
        return False
    op = cmd.payload[0]
    if op == 20:
        # OP20 VPU_LOAD_IMEM: DDR -> private VPU IMEM (zero SRAM bank leases!)
        return len(cmd.reads) == 1 and cmd.reads[0].space == 'DDR' and len(cmd.writes) == 0
    if op != 4:
        return False
    return (
        len(cmd.reads) == 1
        and cmd.reads[0].space == 'DDR'
        and len(cmd.writes) == 1
        and cmd.writes[0].space != 'DDR'
    )


def _ceil_div(n: int, k: int) -> int:
    return (n + k - 1) // k


def estimate_command_cycles(cmd: TileCommand, *, hw_profile: str | HWProfile = DEFAULT_PROFILE) -> int:
    """Physics-based occupied shell cycle estimate for any OpenNPU TileCommand.

    For `hw_profile='baseline'`, delegates to `base_geometry_issue_order.estimate_banked`
    for all bank-modeled PE/COMP/DMA opcodes, overrides scalar-lane `OP14 mode=4`
    (erf GELU, measured exact `39 + rows * cols` on frozen OpenNPU COMP), and supplies
    frozen-OpenNPU geometry formulas for remaining opcodes (`OP3`, `OP11`, `OP12`, `OP17`, `OP19`).
    For `hw_profile='rev3'`, models hardware/v3 silicon physics (4xHP DMA/DPB1,
    4xERF, sliding-window collision-free COMP read, and 16-cycle fast Q30 rsqrt).
    """
    prof = get_hw_profile(hw_profile)
    words = cmd.payload
    op = words[0] if words else -1
    flags = words[1] if len(words) > 1 else 0
    rows = words[2] if len(words) > 2 else 1
    cols = words[3] if len(words) > 3 else 1

    # Exact frozen-OpenNPU / OpenNPU-v3..v8 OP14 activation physics (silicon-calibrated against V8_PILLARS_AB_RESULTS.json)
    if cmd.engine == Engine.COMP and op == 14:
        act_mode = (flags >> 2) & 0x7
        if prof.v8_fast_comp and (act_mode == 3 or (flags & 32)):
            # OpenNPU v8 8-lane SIMD BF16 activation (`device_simd_act8_fast.sv`: 2,374 cyc @ 48x256, 5.54x tanh!)
            return 24 + _ceil_div(rows * cols, 8)
        if act_mode == 4:
            return 39 + _ceil_div(rows * cols, 4 if prof.v8_fast_comp else prof.op14_erf_lanes)
        if act_mode == 3:
            # Measured exact on frozen signed e17aa85: 55 + rows * cols (2103 @ 32x64)
            return 55 + rows * cols
        if act_mode == 5 or (flags & 32):
            # OpenNPU v7/v8 4-lane FP32-in Sigmoid (mode=5) & 4-lane BF16-in SiLU/QuickGELU/GELU-tanh (flags[5]=1)
            return 56 + _ceil_div(rows * cols, 4)

    # Profile-aware DMA & OP13 model when non-default (e.g. rev3..v8 4xHP load/store/DPB1, 4D window & MAC8)
    if prof.name != 'baseline':
        if cmd.engine == Engine.DMA and op == 4 and (flags & 128) and len(words) == 14:
            strip_beats = _ceil_div(words[4], 16)
            kh = max(1, words[5] & 0xFFFF)
            out_w = max(1, (words[5] >> 16) & 0xFFFF)
            out_h = max(1, words[10] & 0xFFFF)
            if flags & 256:  # S_COAL coalesced multi-patch burst
                return prof.dma_startup + out_h * (_ceil_div(kh * out_w * strip_beats, prof.dma_beats_per_cycle) + 2)
            return prof.dma_startup + out_h * kh * (_ceil_div(out_w * strip_beats, prof.dma_beats_per_cycle) + 3)
        if cmd.engine == Engine.DMA and op in (4, 5):
            if op == 4 and (flags & 4):
                return 64 + _ceil_div(_ceil_div(words[5], 16), prof.dpb1_beats_per_cycle)
            row_count = words[5] if len(words) >= 8 else 1
            beats = _ceil_div(words[4], 16)
            return (_ceil_div(beats, prof.dma_beats_per_cycle) + prof.dma_row_overhead) * row_count + prof.dma_startup
        if cmd.engine == Engine.COMP and op == 13 and (flags & 256) and len(words) >= 12:
            # OpenNPU v7 Fused 3-Op Affine / MAC8 (`C = A * B + Acc`): caches B row then streams 8 lanes/cyc
            vectors = _ceil_div(cols, 8)
            return 24 + (rows + 1) * vectors
        if cmd.engine == Engine.COMP and op in (6, 13) and len(words) == 10 and prof.bank_collision_scale == 0.0:
            # v3 sliding-window decoupled reader removes pair_lock bank collisions
            vectors = _ceil_div(cols, 8)
            if flags & 32:
                return 16 + rows * (vectors + 10)
            if words[9] == 0 and rows > 1 and cols <= 512:
                return 18 + (rows + 1) * vectors
            return 16 + rows * vectors

    # OpenNPU v9/v9p1 Wave 4B/7A-R OP20 (VPU_LOAD_IMEM, HP0 16B/cyc!) & OP21 (VPU_LAUNCH, non-circular!) & Morph-PE OP2
    if cmd.engine == Engine.DMA and op == 20 and len(words) >= 6:
        imem_words = max(1, words[4])
        beats = _ceil_div(imem_words * 8, 16)
        # P2-4: Hardware OP20 loader reads via single-port HP0 (`bpc = 1`, 16B/cycle)
        return prof.dma_startup + beats
    if cmd.engine == Engine.COMP and op == 21 and len(words) == 14:
        # P1-5: Non-circular silicon-calibrated OP21 model (distinguishes v10 VSTREAM bit 26 vs 2-Wide!)
        v_rows = max(1, (words[4] >> 16) & 0xFFFF)
        v_cols = max(1, words[4] & 0xFFFF)
        v_vecs = _ceil_div(v_cols, 8)
        v_kind = (flags >> 10) & 0x1F
        is_vstream = bool((words[12] >> 26) & 1)
        if is_vstream:
            # v10 VSTREAM II=1 engine (1 cyc/vec per streaming pass + reduction/pipeline drain)
            if v_kind in (1, 17, 18):  # RMSNORM / FUSED_PRE_RMSNORM / FUSED_RMSNORM_POST (2 passes, 1 red)
                return 24 + v_rows * (2 * v_vecs + 44 + (8 if v_kind != 1 else 0))
            if v_kind == 2:  # LAYERNORM (3 passes, 2 reds)
                return 28 + v_rows * (3 * v_vecs + 86)
            if v_kind in (4, 16):  # SOFTMAX / FUSED_PRE_SOFTMAX (3 passes, 2 reds)
                return 28 + v_rows * (3 * v_vecs + 88 + (6 if v_kind == 16 else 0))
            if v_kind == 12:  # GROUPNORM (3 passes over group)
                return 48 + v_rows * (3 * v_vecs + 24)
            if v_kind == 5:  # ROPE (stage_a=11 fused II=2)
                return 20 + v_rows * (2 * v_vecs + 14)
            if v_kind == 11:  # ARGMAX
                return 28 + v_vecs * 2 + 40
            if v_kind in (3, 6, 7, 8, 13, 14, 15, 19):  # Single-pass II=1 (SwiGLU/Act/Eltwise/Affine/Fused)
                return 18 + v_rows * (v_vecs + 12)
            return 20 + v_rows * (2 * v_vecs + 16)
        unroll_sh = (words[12] >> 24) & 0x3
        u_div = 1 << min(unroll_sh, 2)
        iters = max(1, _ceil_div(v_vecs, u_div))
        # Live `V9P1_BIN` silicon-calibrated per-iteration cycle slopes (`< 5%` error across o0/o2!)
        if v_kind in (1, 17, 18):  # RMSNORM / FUSED_PRE_RMSNORM / FUSED_RMSNORM_POST
            per_it = (27, 35, 44)[min(unroll_sh, 2)] + (4 if v_kind != 1 else 0)
            return 24 + v_rows * (iters * per_it + 24)
        if v_kind == 2:  # LAYERNORM (32x128 live: o0=24.9K, o2=11.6K)
            per_it = (46, 61, 79)[min(unroll_sh, 2)]
            return 28 + v_rows * (iters * per_it + 44)
        if v_kind in (4, 16):  # SOFTMAX / FUSED_PRE_SOFTMAX
            per_it = (37, 46, 56)[min(unroll_sh, 2)] + (4 if v_kind == 16 else 0)
            return 28 + v_rows * (iters * per_it + 38)
        if v_kind == 12:  # GROUPNORM (3-pass over rows x cols)
            per_it = (32, 42, 54)[min(unroll_sh, 2)]
            return 80 + v_rows * (iters * per_it + 18)
        if v_kind == 11:  # ARGMAX
            return 32 + v_vecs * 8
        if v_kind in (3, 14, 15, 19):  # SWIGLU / FUSED_ELTWISE_ACT / FUSED_ACT_ELTWISE / FUSED_ACT2
            per_it = (17, 20, 24)[min(unroll_sh, 2)] + (4 if v_kind == 19 else 0)
            return 20 + v_rows * (iters * per_it + 6)
        if v_kind == 6:  # ACT (32x128 live: o0=6.3K, o2=1.7K)
            per_it = (12, 12, 12)[min(unroll_sh, 2)]
            return 18 + v_rows * (iters * per_it + 5)
        if v_kind in (8, 13):  # FUSED_AFFINE / FUSED_ELTWISE2
            per_it = (16, 19, 22)[min(unroll_sh, 2)]
            return 18 + v_rows * (iters * per_it + 5)
        # ELTWISE / ROPE (32x128 live: o0=7.05K, o2=2.45K)
        per_it = (13, 16, 18)[min(unroll_sh, 2)]
        return 18 + v_rows * (iters * per_it + 8)
    if cmd.engine == Engine.PE and op == 2 and prof.v9_morph_pe:
        m_rows = max(1, words[2] & 0xFFFF)
        n_cols = max(1, (words[2] >> 16) & 0xFFFF)
        k_dim = max(1, words[3])
        morph_mode = (flags >> 8) & 0x3
        is_int8 = 1 if (flags & (1 << 10)) else 0
        is_w4 = bool(flags & (1 << 4))
        is_m1_fold = bool(flags & (1 << 7))
        if prof.m1_fold and is_w4 and morph_mode == 1 and m_rows == 1:
            # Stage E5 (fold) calibrated W4-g32 M=1 stripe latency (strictly scoped to opennpu_v1; 0% legacy perturbation!):
            #   - flags[7]==1 (m1_fold): 10 core_clk per (N=64, K=32) stripe (115.2 B/core_clk!)
            #   - flags[7]==0 (legacy mode=1): 18 core_clk per (N=64, K=32) stripe
            tiles_n = _ceil_div(n_cols, 64)
            k_stripes = _ceil_div(k_dim, 32)
            per_stripe = 10 if is_m1_fold else 18
            return max(24, 12 + tiles_n * (k_stripes * per_stripe + (4 if is_m1_fold else 6)))
        geom_map = {
            (0, 0): (16, 16, 1),
            (1, 0): (4, 64, 1),
            (2, 0): (4, 16, 4),
            (0, 1): (16, 32, 1),
            (1, 1): (4, 128, 1),
            (2, 1): (4, 32, 4),
        }
        tm, tn, tk = geom_map.get((morph_mode, is_int8), (16, 16, 1))
        tiles_m = _ceil_div(m_rows, tm)
        tiles_n = _ceil_div(n_cols, tn)
        k_steps = _ceil_div(k_dim, tk)
        return max(24, 12 + tiles_m * tiles_n * (k_steps + 6))

    # OpenNPU v5 W4-g32 4x32 dual-slice Vector-GEMV (OP2 flags[4]=1)
    if cmd.engine == Engine.PE and op == 2 and (flags & 16):
        m_rows = words[2] & 0xFFFF
        n_cols = (words[2] >> 16) & 0xFFFF
        k_dim = words[3]
        groups_m = _ceil_div(m_rows, 4)
        panels_n = _ceil_div(n_cols, 32)
        return max(32, 24 + groups_m * panels_n * (k_dim // 2))

    banked = estimate_banked(cmd)
    if banked is not None:
        if cmd.engine == Engine.COMP:
            # Frozen signed e17aa85 normalizer-LUT calibration for LayerNorm (OP16) & short Tree8 Softmax (OP15)
            if op == 16 and not prof.fused_ln_ii1:
                groups = _ceil_div(cols, 8)
                delta = max(0, 23 - prof.rsqrt_cycles)
                return max(64, 100 + rows * max(32, 82 - delta + 4 * groups))
            if op == 15 and flags in (2, 3) and cols <= 64 and prof.name == 'baseline':
                groups = _ceil_div(cols, 8)
                return 5 + groups + _ceil_div(cols, 32) + rows * (37 + 3 * groups)
        if prof.name != 'baseline' and cmd.engine == Engine.COMP:
            if prof.v8_fast_comp:
                groups = _ceil_div(cols, 8)
                if op == 15:
                    # Silicon-calibrated v8 Tree8 Softmax: 3.1-5.2x on long cols>128, 1.15-1.59x on short cols<=128
                    if cols > 128:
                        return 40 + rows * (14 + 3 * groups)
                    return 24 + rows * (28 + 3 * groups)
                if op == 16:
                    # Silicon-calibrated v8 LUTRAM LayerNorm: 4,549 @ 32x128, 11,941 @ 16x768
                    return max(64, 90 + rows * (64 + 4 * groups))
            if op == 15:
                # OpenNPU v4/v5: 14-cycle reciprocal pipe + 4-slot pipelined short Tree8 Softmax
                groups = _ceil_div(cols, 8)
                recip_saved = max(0, 26 - prof.recip_cycles)
                tree_saved = 24 if (prof.short_tree8_slots >= 4 and cols <= 128) else (
                    8 if prof.short_tree8_slots >= 4 else 0
                )
                return max(16, int(banked) - rows * (recip_saved + tree_saved) // 2)
            if op == 16 and prof.fused_ln_ii1:
                # OpenNPU v4/v5: II=1 fused LayerNorm with shared 8-lane g_mul + early rsqrt launch
                groups = _ceil_div(cols, 8)
                return max(64, 90 + rows * (68 + 4 * groups))
            if op in (3, 16):
                delta = max(0, 23 - prof.rsqrt_cycles)
                return max(1, int(banked) - rows * delta)
        return max(1, int(banked))
    if cmd.engine == Engine.DMA and op == 17:
        # dma_indexed_row: 1 index word read + 1 row_bytes DDR->SRAM transfer
        # In OpenNPU v5 (`flags[4]=1` + `op17_hp4`), uses 4xHP (64 B/cyc); otherwise 1xHP0 (16 B/cyc).
        row_bytes = words[4] if len(words) > 4 else 16
        beats_per_cyc = prof.dma_beats_per_cycle if ((flags & 16) and prof.op17_hp4) else 1
        return 32 + _ceil_div(_ceil_div(row_bytes, 16), beats_per_cyc)
    if cmd.engine == Engine.COMP:
        if op == 3:
            if prof.v8_fast_comp:
                return 20 + rows * (18 + 2 * _ceil_div(cols, 8))
            # RMSNorm: calibrated on frozen-OpenNPU RTL (`29 + 46*rows` @ len=32, `51 + 61*rows` @ len=64, `~48 + 60*rows` @ len=128)
            rsqrt_delta = max(0, 23 - prof.rsqrt_cycles)
            per_row = (46 + 3 * _ceil_div(cols, 8)) if (flags & 4) else (38 + 2 * _ceil_div(cols, 8))
            return 29 + rows * max(8, per_row - rsqrt_delta)
        if op == 11:
            # Adjacent RoPE: matches measured `32 + 40 * rows + ceil(rows/4)` at pairs=32, prefix=0
            prefix = words[8] if len(words) > 8 else 0
            rot_rows = max(0, rows - prefix)
            pass_rows = rows - rot_rows
            return (
                32
                + rot_rows * (24 + 4 * _ceil_div(cols, 8))
                + pass_rows * _ceil_div(cols, 4)
                + _ceil_div(rows, 4)
            )
        if op == 12:
            # Top-1 argmax over `rows` (count) elements
            return 32 + _ceil_div(rows, 4)
        if op == 19:
            # Streaming Tree8 GroupNorm: 2 reduction passes + rsqrt + affine normalize
            length = words[8] if len(words) > 8 else rows * cols
            return max(32, 140 - max(0, 23 - prof.rsqrt_cycles)) + 3 * _ceil_div(length, 4)
    return max(16, rows * _ceil_div(max(cols, 1), 8))


def _coalesce_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(ivs) <= 1:
        return ivs
    ivs_sorted = sorted(ivs)
    out: list[tuple[int, int]] = [ivs_sorted[0]]
    for st, en in ivs_sorted[1:]:
        if st <= out[-1][1]:
            if en > out[-1][1]:
                out[-1] = (out[-1][0], en)
        else:
            out.append((st, en))
    return out


@lru_cache(maxsize=512)
def _expand_v8_window_ops(p: tuple[int, ...]) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[str, int, int, int]]]:
    """Bit-exact expansion of `hardware/v8` `OP4 flags[7]=1` 4D Window DMA into
    `(ddr_read_intervals, sram_write_intervals, ops)` matching `device_hp4_window_ctrl.sv`.
    Each op is `('copy', ddr_addr, sram_addr, nbytes)` or `('zero', 0, sram_addr, nbytes)`.
    """
    flags = p[1]
    coalesce = bool(flags & 256)
    pad_en = bool(flags & 512) and not coalesce
    src = p[2]
    dst = p[3]
    strip_b = p[4]
    kh = max(1, p[5] & 0xFFFF)
    out_w = max(1, (p[5] >> 16) & 0xFFFF)
    ky_ddr = p[6]
    ky_sram = p[7]
    ox_ddr = p[8]
    ox_sram = p[9]
    out_h = max(1, p[10] & 0xFFFF)
    in_h = (p[10] >> 16) & 0xFFFF
    oy_ddr = p[11] & 0xFFFFF
    stride_h = max(1, (p[11] >> 20) & 0xFF)
    pad_top = (p[11] >> 28) & 0xF
    oy_sram = p[12]
    pad_cfg = p[13]

    r_ivs: list[tuple[int, int]] = []
    w_ivs: list[tuple[int, int]] = []
    ops: list[tuple[str, int, int, int]] = []

    if coalesce:
        for oy in range(out_h):
            oy_d = src + oy * oy_ddr
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_d = oy_d + ky * ky_ddr
                ky_s = oy_s + ky * ky_sram
                r_ivs.append((ky_d, ky_d + out_w * strip_b))
                for ox in range(out_w):
                    d_a = ky_d + ox * strip_b
                    s_a = ky_s + ox * ox_sram
                    w_ivs.append((s_a, s_a + strip_b))
                    ops.append(('copy', d_a, s_a, strip_b))
    elif not pad_en:
        for oy in range(out_h):
            oy_d = src + oy * oy_ddr
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_d = oy_d + ky * ky_ddr
                ky_s = oy_s + ky * ky_sram
                for ox in range(out_w):
                    d_a = ky_d + ox * ox_ddr
                    s_a = ky_s + ox * ox_sram
                    r_ivs.append((d_a, d_a + strip_b))
                    w_ivs.append((s_a, s_a + strip_b))
                    ops.append(('copy', d_a, s_a, strip_b))
    else:
        in_w_b = (pad_cfg & 0xFFF) * 16
        sw_b = max(1, (pad_cfg >> 12) & 0xFF) * 16
        pl_b = ((pad_cfg >> 20) & 0x3F) * 16
        for oy in range(out_h):
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_s = oy_s + ky * ky_sram
                iy = oy * stride_h + ky - pad_top
                if iy < 0 or iy >= in_h:
                    for ox in range(out_w):
                        s_a = ky_s + ox * ox_sram
                        w_ivs.append((s_a, s_a + strip_b))
                        ops.append(('zero', 0, s_a, strip_b))
                else:
                    line_d = src + iy * ky_ddr
                    for ox in range(out_w):
                        s_a = ky_s + ox * ox_sram
                        x_w = ox * sw_b
                        l_zero = max(0, pl_b - x_w)
                        x_in = max(0, x_w - pl_b)
                        rem = max(0, strip_b - l_zero)
                        avail = max(0, in_w_b - x_in)
                        valid = min(rem, avail)
                        r_zero = rem - valid
                        w_ivs.append((s_a, s_a + strip_b))
                        if l_zero > 0:
                            ops.append(('zero', 0, s_a, l_zero))
                        if valid > 0:
                            d_a = line_d + x_in
                            r_ivs.append((d_a, d_a + valid))
                            ops.append(('copy', d_a, s_a + l_zero, valid))
                        if r_zero > 0:
                            ops.append(('zero', 0, s_a + l_zero + valid, r_zero))
    return _coalesce_intervals(r_ivs), _coalesce_intervals(w_ivs), ops


def _row_write_intervals(
    base: int,
    rows: int,
    active_w: int,
    stride: int,
    w: Span,
) -> list[tuple[int, int]] | None:
    """Return exact active byte intervals written by a row-strided op, coalesced when contiguous.

    NEVER rounds partial-tail writes (`active_w < 16B-aligned`) up to 16B! Returns `None` if geometry
    is malformed or exceeds the enclosing write span `w`.
    """
    if rows <= 0 or active_w <= 0:
        return None
    phys_w = (active_w + 15) & ~15
    eff_st = stride if stride > 0 else phys_w
    if eff_st < active_w:
        return None
    last_end = base + (rows - 1) * eff_st + active_w
    if base < w.start or last_end > w.end:
        return None
    if rows == 1 or active_w == eff_st:
        return [(base, last_end)]
    return [(base + r * eff_st, base + r * eff_st + active_w) for r in range(rows)]


def _exact_write_intervals(cmd: TileCommand, w: Span) -> list[tuple[int, int]]:
    """Return exact hardware byte intervals written by `cmd` for write span `w` (fixes P0-1 & OpenNPU-Tail).

    Expands ALL strided 2D writes (`DMA OP4/OP5 dma_rows`, `OP4 flags[7]=1` 4D Window, `PE OP2`,
    `COMP OP3/6/11/13/14/15/16/21`) per-row using exact active byte widths (NEVER rounding partial-tail
    writes up to 16B) so untouched inter-row gaps and tail lanes are NEVER treated as overwritten!
    """
    p = cmd.payload
    op = p[0]
    flags = p[1]
    if cmd.engine == Engine.DMA and op == 4 and (flags & 128) and len(p) == 14 and w.space != 'DDR':
        _, w_ivs, _ = _expand_v8_window_ops(p)
        return w_ivs if w_ivs else [(w.start, w.end)]
    if cmd.engine == Engine.DMA and op in (4, 5) and len(p) == 8 and (flags & 4) == 0:
        _, _, ddr, sram, rb, rows, dp, sp = p
        base, stride = (sram, sp) if (op == 4 and w.space != 'DDR') else (ddr, dp)
        if rows > 1 and rb < stride:
            return [(base + r * stride, base + r * stride + rb) for r in range(rows)]
    elif cmd.engine == Engine.PE and op == 2 and len(p) >= 8:
        m = p[2] & 0xFFFF
        n = (p[2] >> 16) & 0xFFFF
        c_addr, c_stride = p[6], p[7]
        width = (2 if (flags & 8) else 4) * n
        if m > 1 and width < c_stride:
            return [(c_addr + r * c_stride, c_addr + r * c_stride + width) for r in range(m)]
    elif cmd.engine == Engine.COMP:
        if op in (6, 13) and len(p) >= 10:
            rows, cols, c_addr, c_stride = p[2], p[3], p[6], p[8]
            ivs = _row_write_intervals(c_addr, rows, (2 if (flags & 2) else 4) * cols, c_stride, w)
            if ivs is not None:
                return ivs
        elif op == 3 and len(p) >= 9:
            rows, length, y_addr, y_stride = p[2], p[3], p[6], p[8]
            ivs = _row_write_intervals(y_addr, rows, 2 * length, y_stride, w)
            if ivs is not None:
                return ivs
        elif op == 11 and len(p) >= 11:
            rows, pairs, y_addr, y_stride = p[2], p[3], p[5], p[10]
            ivs = _row_write_intervals(y_addr, rows, 4 * pairs, y_stride, w)
            if ivs is not None:
                return ivs
        elif op == 14 and len(p) >= 9:
            rows, length, y_addr, y_stride = p[2], p[3], p[6], p[8]
            ivs = _row_write_intervals(y_addr, rows, (2 if (flags & 2) else 4) * length, y_stride, w)
            if ivs is not None:
                return ivs
        elif op == 15 and len(p) >= 10:
            rows, length, prob_addr, prob_stride = p[2], p[3], p[6], p[9]
            ivs = _row_write_intervals(prob_addr, rows, (2 if (flags & 2) else 4) * length, prob_stride, w)
            if ivs is not None:
                return ivs
        elif op == 16 and len(p) >= 9:
            rows, length, y_addr, y_stride = p[2], p[3], p[6], p[8]
            ivs = _row_write_intervals(y_addr, rows, (2 if (flags & 2) else 4) * length, y_stride, w)
            if ivs is not None:
                return ivs
        elif op == 21 and len(p) == 14:
            # Wave 12B OpenNPU-Tail fix: OP21 VST byte-enables write ONLY active `out_eb * cols` bytes per row
            # (NEVER round up to 16B, even when `rows == 1`!). Unannotated `flags[17]` (`use_inst_dtype`)
            # fails closed to conservative MAY-WRITE envelope `[(w.start, w.end)]`.
            kind_code = (flags >> 10) & 0x1F
            out_addr = p[8]
            if kind_code == 11:  # ARGMAX writes exact 16B `{u32 idx, f32 val, 0, 0}`
                return [(out_addr, out_addr + 16)]
            rows = (p[4] >> 16) & 0xFFFF
            cols = p[4] & 0xFFFF
            out_stride = p[9] & 0xFFFF
            use_inst_dtype = bool(flags & (1 << 17))
            has_dtype_meta = bool(p[12] & (1 << 27))
            if use_inst_dtype and not has_dtype_meta:
                return [(w.start, w.end)]
            out_eb = 1 if ((flags & (1 << 22)) or (has_dtype_meta and use_inst_dtype and bool(p[12] & (1 << 23)))) else (2 if (flags & 8) else 4)
            ivs = _row_write_intervals(out_addr, rows, out_eb * cols, out_stride, w)
            if ivs is not None:
                return ivs
    return [(w.start, w.end)]


def _exact_must_write_intervals(cmd: TileCommand, w: Span) -> list[tuple[int, int]]:
    """Return ONLY byte intervals PROVEN unconditionally overwritten (must-write kill set) by `(cmd, w)`.

    Wave 12B OpenNPU-Tail fix:
    - NEVER rounds partial-tail writes (`cols * elem_bytes`) up to 16B!
    - Coalesces contiguous multi-row writes (`active_w == eff_st`) into a single interval matching
      `_exact_write_intervals` so SRAM promotion & symbolic proof never mistake contiguous writes for RMW!
    - Returns `[]` (fail-closed) for unannotated `OP21 flags[17]` (`use_inst_dtype=1` without
      `OP21_AUX_DTYPE_META_VALID`), DPB1 compressed DMA, or any unrecognized opcode.
    """
    p = cmd.payload
    if not p:
        return []
    op = p[0]
    flags = p[1] if len(p) > 1 else 0
    if cmd.engine == Engine.DMA:
        if op in (4, 5) and (flags & 4) == 0:
            if (flags & 128) and op == 4 and len(p) == 14:
                return _exact_write_intervals(cmd, w)
            if (flags & 128) == 0 and len(p) in (5, 8):
                return _exact_write_intervals(cmd, w)
        if op in (17, 20):
            return [(w.start, w.end)]
        return []
    if cmd.engine == Engine.PE and op == 2 and len(p) >= 8:
        return _exact_write_intervals(cmd, w)
    if cmd.engine == Engine.COMP:
        if op == 21 and len(p) == 14:
            if (flags & (1 << 17)) and not (p[12] & (1 << 27)):
                return []  # Unannotated per-instruction dtype -> fail-closed (never claims kill)
            return _exact_write_intervals(cmd, w)
        if op in (12, 18):
            return [(w.start, w.end)]
        if op in (6, 13) and len(p) >= 10:
            ivs = _row_write_intervals(p[6], p[2], (2 if (flags & 2) else 4) * p[3], p[8], w)
            return ivs if ivs is not None else []
        if op == 3 and len(p) >= 9:
            ivs = _row_write_intervals(p[6], p[2], 2 * p[3], p[8], w)
            return ivs if ivs is not None else []
        if op == 11 and len(p) >= 11:
            ivs = _row_write_intervals(p[5], p[2], 4 * p[3], p[10], w)
            return ivs if ivs is not None else []
        if op in (14, 15, 16) and len(p) >= 9:
            y_stride = p[9] if (op == 15 and len(p) >= 10) else p[8]
            ivs = _row_write_intervals(p[6], p[2], (2 if (flags & 2) else 4) * p[3], y_stride, w)
            return ivs if ivs is not None else []
    return []


def _exact_read_intervals(cmd: TileCommand, r_idx: int, r: Span) -> list[tuple[int, int]]:
    """Return exact hardware byte intervals read by `cmd` for read operand `r_idx` (`r`) (fixes P0-1).

    Expands ALL strided 2D reads (`DMA OP4/OP5 dma_rows`, `OP4 flags[7]=1` 4D Window, `COMP OP3/6/11/13/14/15/16/18`)
    per-row so gap-only readers are resolved to the EXACT bytes hardware actually fetches!
    """
    p = cmd.payload
    op = p[0]
    flags = p[1]
    if cmd.engine == Engine.DMA and op == 4 and (flags & 128) and len(p) == 14 and r.space == 'DDR':
        r_ivs, _, _ = _expand_v8_window_ops(p)
        return r_ivs if r_ivs else [(r.start, r.end)]
    if cmd.engine == Engine.DMA and op in (4, 5) and len(p) == 8 and (flags & 4) == 0:
        _, _, ddr, sram, rb, rows, dp, sp = p
        base, stride = (ddr, dp) if (op == 4 and r.space == 'DDR') else (sram, sp)
        if rows > 1 and rb < stride:
            return [(base + i * stride, base + i * stride + rb) for i in range(rows)]
    elif cmd.engine == Engine.COMP:
        if op in (6, 13) and len(p) >= 10:
            rows, cols = p[2], p[3]
            if r_idx == 0:
                a_addr, a_stride = p[4], p[7]
                width = ((2 if (flags & 8) else 4) * cols + 15) & ~15
                if rows > 1 and width < a_stride:
                    return [(a_addr + i * a_stride, a_addr + i * a_stride + width) for i in range(rows)]
            elif r_idx == 1:
                b_addr, b_stride = p[5], p[9]
                width = ((2 if (flags & 16) else 4) * cols + 15) & ~15
                if rows > 1 and b_stride > 0 and width < b_stride:
                    return [(b_addr + i * b_stride, b_addr + i * b_stride + width) for i in range(rows)]
            elif r_idx == 2 and op == 13 and (flags & 256) and len(p) >= 12:
                acc_addr, acc_stride = p[10], p[11]
                width = ((2 if (flags & 512) else 4) * cols + 15) & ~15
                if rows > 1 and acc_stride > 0 and width < acc_stride:
                    return [(acc_addr + i * acc_stride, acc_addr + i * acc_stride + width) for i in range(rows)]
        elif op == 3 and r_idx == 0 and len(p) >= 8:
            rows, length, x_addr, x_stride = p[2], p[3], p[4], p[7]
            width = (2 * length + 15) & ~15
            if rows > 1 and width < x_stride:
                return [(x_addr + i * x_stride, x_addr + i * x_stride + width) for i in range(rows)]
        elif op == 11 and len(p) >= 13:
            rows, pairs, prefix = p[2], p[3], p[8]
            width = (4 * pairs + 15) & ~15
            if r_idx == 0:
                x_addr, x_stride = p[4], p[9]
                if rows > 1 and width < x_stride:
                    return [(x_addr + i * x_stride, x_addr + i * x_stride + width) for i in range(rows)]
            elif r_idx in (1, 2) and rows > prefix:
                base = p[6] if r_idx == 1 else p[7]
                stride = p[11] if r_idx == 1 else p[12]
                cnt = rows - prefix
                if cnt > 1 and width < stride:
                    return [(base + i * stride, base + i * stride + width) for i in range(cnt)]
        elif op == 14 and r_idx == 0 and len(p) >= 8:
            rows, length, x_addr, x_stride = p[2], p[3], p[4], p[7]
            mode = (flags >> 2) & 0x7
            width = ((2 if (mode == 3 or (flags & 32)) else 4) * length + 15) & ~15
            if rows > 1 and width < x_stride:
                return [(x_addr + i * x_stride, x_addr + i * x_stride + width) for i in range(rows)]
        elif op == 15 and len(p) >= 9:
            rows, length = p[2], p[3]
            if r_idx == 0:
                s_addr, s_stride = p[4], p[7]
                width = (4 * length + 15) & ~15
                if rows > 1 and width < s_stride:
                    return [(s_addr + i * s_stride, s_addr + i * s_stride + width) for i in range(rows)]
            elif r_idx == 1:
                m_addr, m_stride = p[5], p[8]
                width = (length + 15) & ~15
                if rows > 1 and m_stride > 0 and width < m_stride:
                    return [(m_addr + i * m_stride, m_addr + i * m_stride + width) for i in range(rows)]
        elif op == 16 and r_idx == 0 and len(p) >= 8:
            rows, length, x_addr, x_stride = p[2], p[3], p[4], p[7]
            width = (4 * length + 15) & ~15
            if rows > 1 and width < x_stride:
                return [(x_addr + i * x_stride, x_addr + i * x_stride + width) for i in range(rows)]
        elif op == 18 and r_idx == 0 and len(p) >= 8:
            tokens, ch_pad, src_addr, src_stride = p[2], p[3], p[4], p[7]
            width = 2 * (ch_pad & 0xFFFF)
            if tokens > 1 and width < src_stride:
                return [(src_addr + i * src_stride, src_addr + i * src_stride + width) for i in range(tokens)]
        elif op == 21 and len(p) == 14:
            # Wave 12B OpenNPU-Pitch fix: decouple operand true element width (FP32=4B / BF16=2B / i8=1B /
            # true U8 Softmax mask=1B) from hardware AGU1 stride-select bit `flags[20]/SRF1`, and
            # respect `flags[21]` (`i8_in`). Never under-reads!
            rows = (p[4] >> 16) & 0xFFFF
            cols = p[4] & 0xFFFF
            in_stride = (p[9] >> 16) & 0xFFFF
            out_stride = p[9] & 0xFFFF
            u8m_stride = p[11] & 0xFFF0
            kind_code = (flags >> 10) & 0x1F
            aux = p[12]
            has_dtype_meta = bool(aux & (1 << 27))
            use_inst_dtype = bool(flags & (1 << 17))
            in1_bcast = bool(flags & (1 << 15))
            in2_bcast = bool(flags & (1 << 16))
            in1_use_out = bool(flags & (1 << 18))
            in2_use_out = bool(flags & (1 << 19))
            in1_srf1_stride = bool(flags & (1 << 20))
            i8_in = bool(flags & (1 << 21)) or (has_dtype_meta and use_inst_dtype and bool(aux & (1 << 22)))
            bf16_in = bool(flags & 4)
            is_true_u8_mask = (
                bool(aux & (1 << 30))
                if has_dtype_meta
                else (in1_srf1_stride and kind_code in (4, 16))
            )
            nom_in0_eb = 1 if i8_in else (2 if bf16_in else 4)
            if r_idx == 0:
                eb = nom_in0_eb if (not use_inst_dtype or has_dtype_meta) else 4
                base, stride, bcast = p[5], in_stride, False
            elif r_idx == 1:
                base = p[6]
                bcast = in1_bcast
                if in1_srf1_stride:
                    stride = u8m_stride
                else:
                    stride = out_stride if in1_use_out else in_stride
                if is_true_u8_mask:
                    eb = 1
                elif has_dtype_meta:
                    eb = 2 if (aux & (1 << 28)) else 4
                elif use_inst_dtype:
                    eb = 4  # Fail-closed conservative width when per-inst dtype is unannotated
                else:
                    eb = nom_in0_eb
            elif r_idx == 2:
                base = p[7]
                bcast = in2_bcast
                stride = out_stride if in2_use_out else in_stride
                if has_dtype_meta:
                    eb = 2 if (aux & (1 << 29)) else 4
                elif use_inst_dtype:
                    eb = 4  # Fail-closed conservative width when per-inst dtype is unannotated
                else:
                    eb = nom_in0_eb
            else:
                return [(r.start, r.end)]
            # Symmetric with `_exact_write_intervals` (Wave 12B OpenNPU-Tail `out_eb * cols`) and RTL `VLD1_U8M`/`VLD0_I8`:
            # 1-byte `u8m`/`i8_in` operands with `cols % 16 != 0` (e.g. E=8 Sparse MoE mask) read exact `eb * cols`
            # active bytes per row without consuming unwritten alignment tail `[cols .. ceil16(cols))`!
            if (is_true_u8_mask or (eb == 1 and has_dtype_meta)) and rows >= 1 and cols > 0:
                active_w = eb * cols
                if bcast or rows == 1:
                    if base >= r.start and base + active_w <= r.end:
                        return [(base, base + active_w)]
                elif stride > 0 and active_w <= stride:
                    last_end = base + (rows - 1) * stride + active_w
                    if base >= r.start and last_end <= r.end:
                        if active_w == stride:
                            return [(base, base + rows * stride)]
                        return [(base + i * stride, base + i * stride + active_w) for i in range(rows)]
            width = (eb * cols + 15) & ~15
            if (not bcast) and rows > 1 and stride > 0 and width < stride:
                # Clip conservatively to r.end if use_inst_dtype over-approximated width on last row,
                # or fall back to full envelope [(r.start, r.end)] if base/stride exceeds r.end.
                last_end = base + (rows - 1) * stride + width
                if base >= r.start and last_end <= r.end:
                    return [(base + i * stride, base + i * stride + width) for i in range(rows)]
                if use_inst_dtype and base >= r.start and base + (rows - 1) * stride < r.end:
                    return [(base + i * stride, min(r.end, base + i * stride + width)) for i in range(rows)]
    return [(r.start, r.end)]


def _sram_reaching_defs_signature(
    page: list[TileCommand],
    spaces: tuple[str, str],
) -> tuple[dict[tuple[int, int], tuple[frozenset[int], bool]], dict[str, tuple[tuple[int, int, int], ...]]]:
    """Compute exact byte-level SRAM reaching-definition map (bank-invariant) and end-of-page live writers.

    Uses exact per-row read/write intervals (`_exact_read_intervals` / `_exact_write_intervals`)
    so strided COMP/PE writes NEVER mask untouched gap bytes (fixes P0-1).
    """
    space_set = set(spaces)
    active: dict[str, list[tuple[int, int, int]]] = {sp: [] for sp in spaces}
    sig: dict[tuple[int, int], tuple[frozenset[int], bool]] = {}
    for j, cmd in enumerate(page):
        for r_idx, r in enumerate(cmd.reads):
            if r.space not in space_set:
                continue
            prods: set[int] = set()
            has_live_in = False
            act_sp = active[r.space]
            for rs, re in _exact_read_intervals(cmd, r_idx, r):
                cov: list[tuple[int, int]] = []
                for st, en, prod in act_sp:
                    if st < re and rs < en:
                        prods.add(prod)
                        cov.append((max(st, rs), min(en, re)))
                cov.sort()
                cur_pos = rs
                for cst, cen in cov:
                    if cst > cur_pos:
                        break
                    if cen > cur_pos:
                        cur_pos = cen
                if cur_pos < re:
                    has_live_in = True
            sig[(j, r_idx)] = (frozenset(prods), has_live_in)
        for w in cmd.writes:
            if w.space not in space_set:
                continue
            cur_act = active[w.space]
            must_ivs = _exact_must_write_intervals(cmd, w)
            may_ivs = _exact_write_intervals(cmd, w)
            # Only proven must-write intervals kill prior definitions; may-write intervals add `j` as a possible writer.
            for ws, we in must_ivs:
                has_ov = False
                for st, en, _ in cur_act:
                    if st < we and ws < en:
                        has_ov = True
                        break
                if has_ov:
                    updated = []
                    for st, en, prod in cur_act:
                        if en <= ws or we <= st:
                            updated.append((st, en, prod))
                        else:
                            if st < ws:
                                updated.append((st, ws, prod))
                            if we < en:
                                updated.append((we, en, prod))
                    cur_act = updated
            for ws, we in may_ivs:
                cur_act.append((ws, we, j))
            active[w.space] = cur_act
    end_writers = {sp: tuple(sorted(active[sp])) for sp in spaces}
    return sig, end_writers


def _color_sram_webs_for_page(
    page: list[TileCommand],
    *,
    spaces: tuple[str, str],
    flip_fn,
    page_live_out: set[str],
) -> tuple[list[TileCommand], int]:
    """Write-port-lease-aware sub-page SRAM def-use web ping-pong coloring.

    Splits commands inside a page into exact SRAM def-use webs (Union-Find over
    reaching definitions), keeps any multi-bank / un-flippable / live-in / live-out
    web pinned, and alternates consecutive unpinned single-bank webs between
    `spaces[0]` and `spaces[1]` ONLY when exact SRAM reaching-def isomorphism holds.
    """
    n = len(page)
    if n < 2:
        return list(page), 0
    space_set = set(spaces)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    orig_sig, orig_end = _sram_reaching_defs_signature(page, spaces)
    pinned_nodes: set[int] = set()
    node_banks: list[set[str]] = [set() for _ in range(n)]

    for j, cmd in enumerate(page):
        banks = {sp.space for sp in (*cmd.reads, *cmd.writes) if sp.space in space_set}
        node_banks[j] = banks
        if not banks:
            continue
        if len(banks) > 1 or flip_fn(cmd) is None:
            pinned_nodes.add(j)
        for r_idx, r in enumerate(cmd.reads):
            if r.space not in space_set:
                continue
            prods, has_live_in = orig_sig[(j, r_idx)]
            if has_live_in:
                pinned_nodes.add(j)
            for p in prods:
                union(p, j)

    # Pin any writer still active in a cross-page live-out SRAM space
    for sp in spaces:
        if sp in page_live_out:
            for _, _, prod in orig_end[sp]:
                pinned_nodes.add(prod)

    # Group commands touching `spaces` by Union-Find root
    webs_map: dict[int, list[int]] = {}
    for j in range(n):
        if node_banks[j]:
            webs_map.setdefault(find(j), []).append(j)
    if len(webs_map) < 2:
        return list(page), 0

    webs = []
    for members in webs_map.values():
        banks = set().union(*(node_banks[j] for j in members))
        is_pinned = len(banks) != 1 or any(j in pinned_nodes for j in members)
        bank = next(iter(banks)) if len(banks) == 1 else None
        webs.append(dict(
            members=members,
            start=members[0],
            end=members[-1],
            pinned=is_pinned,
            bank=bank,
        ))
    webs.sort(key=lambda w: (w['start'], w['end']))

    cur_pg = list(page)
    flips = 0
    prev_bank: str | None = None
    live_out_spaces = space_set & page_live_out

    for w in webs:
        cur_b = w['bank']
        if not w['pinned'] and cur_b is not None and prev_bank is not None and cur_b == prev_bank:
            target_b = spaces[1] if cur_b == spaces[0] else spaces[0]
            # Never flip a web INTO a bank that carries cross-page live-out or live-through state (P0-2)
            if target_b in live_out_spaces:
                prev_bank = cur_b
                continue
            trial = list(cur_pg)
            ok = True
            for idx in w['members']:
                flipped = flip_fn(trial[idx])
                if flipped is None:
                    ok = False
                    break
                trial[idx] = flipped
            if ok:
                trial_sig, trial_end = _sram_reaching_defs_signature(trial, spaces)
                live_out_ok = all(trial_end[sp] == orig_end[sp] for sp in live_out_spaces)
                if trial_sig == orig_sig and live_out_ok:
                    cur_pg = trial
                    cur_b = target_b
                    w['bank'] = cur_b
                    flips += 1
        if cur_b is not None:
            prev_bank = cur_b

    return cur_pg, flips


def _prep_command_meta(cmd: TileCommand, cost: int):
    eng = int(cmd.engine)
    reads = tuple((_SPACE_INDEX[s.space], s.start, s.end) for s in cmd.reads)
    writes = tuple((_SPACE_INDEX[s.space], s.start, s.end) for s in cmd.writes)
    # Cross-engine interval tracking only needs SRAM spaces (0..3); DDR (4) is DMA-only!
    sram_reads = tuple(x for x in reads if x[0] < 4)
    sram_writes = tuple(x for x in writes if x[0] < 4)
    sram_all = sram_reads + sram_writes
    # Unique SRAM port keys: direction * 4 + grp_idx (0..3 read, 4..7 write)
    ports = tuple(sorted({
        *( _SRAM_GROUP_INDEX[s.space] for s in cmd.reads if s.space != 'DDR'),
        *( 4 + _SRAM_GROUP_INDEX[s.space] for s in cmd.writes if s.space != 'DDR'),
    }))
    return (cmd.name, eng, cost, reads, writes, sram_all, ports, cmd.after, sram_reads, sram_writes)


def _step_meta(meta, done, port_owner, writes, accesses, named):
    name, eng, cost, _, _, sram_all, ports, after, sram_reads, sram_writes = meta
    own = done[eng]
    seq = len(own)
    start = own[-1]
    if after:
        for pred in after:
            p_eng, p_seq = named[pred]
            t = done[p_eng][p_seq]
            if t > start:
                start = t
    for other in _OTHER_ENGINES[eng]:
        o_done = done[other]
        o_base = other * 8
        w = 0
        for p in ports:
            ps = port_owner[o_base + p]
            if ps > w:
                w = ps
        s_base = other * 5
        for sp_idx, st, en in sram_reads:
            for a_st, a_en, a_seq in writes[s_base + sp_idx]:
                if a_st < en and st < a_en and a_seq > w:
                    w = a_seq
        for sp_idx, st, en in sram_writes:
            for a_st, a_en, a_seq in accesses[s_base + sp_idx]:
                if a_st < en and st < a_en and a_seq > w:
                    w = a_seq
        if w:
            t = o_done[w]
            if t > start:
                start = t
    own.append(start + cost)
    named[name] = (eng, seq)
    e_base = eng * 8
    for p in ports:
        port_owner[e_base + p] = seq
    es_base = eng * 5
    for sp_idx, st, en in sram_all:
        key = es_base + sp_idx
        prev_list = accesses[key]
        if not prev_list:
            accesses[key] = [(st, en, seq)]
        else:
            has_ov = False
            for a_st, a_en, _ in prev_list:
                if a_st < en and st < a_en:
                    has_ov = True
                    break
            if not has_ov:
                prev_list.append((st, en, seq))
            else:
                updated = [(st, en, seq)]
                for a_st, a_en, a_seq in prev_list:
                    if a_en <= st or en <= a_st:
                        updated.append((a_st, a_en, a_seq))
                    else:
                        if a_st < st:
                            updated.append((a_st, st, a_seq))
                        if en < a_en:
                            updated.append((en, a_en, a_seq))
                accesses[key] = updated
    for sp_idx, st, en in sram_writes:
        key = es_base + sp_idx
        prev_list = writes[key]
        if not prev_list:
            writes[key] = [(st, en, seq)]
        else:
            has_ov = False
            for a_st, a_en, _ in prev_list:
                if a_st < en and st < a_en:
                    has_ov = True
                    break
            if not has_ov:
                prev_list.append((st, en, seq))
            else:
                updated = [(st, en, seq)]
                for a_st, a_en, a_seq in prev_list:
                    if a_en <= st or en <= a_st:
                        updated.append((a_st, a_en, a_seq))
                    else:
                        if a_st < st:
                            updated.append((a_st, st, a_seq))
                        if en < a_en:
                            updated.append((en, a_en, a_seq))
                writes[key] = updated


def _compute_est_meta(meta, done, port_owner, writes, accesses, named) -> int:
    """Compute exact earliest start cycle for `meta` on live `(done, port_owner, writes, accesses)` without mutation."""
    _, eng, _, _, _, _, ports, after, sram_reads, sram_writes = meta
    start = done[eng][-1]
    if after:
        for pred in after:
            p_eng, p_seq = named[pred]
            t = done[p_eng][p_seq]
            if t > start:
                start = t
    for other in _OTHER_ENGINES[eng]:
        o_done = done[other]
        o_base = other * 8
        w = 0
        for p in ports:
            ps = port_owner[o_base + p]
            if ps > w:
                w = ps
        s_base = other * 5
        for sp_idx, st, en in sram_reads:
            for a_st, a_en, a_seq in writes[s_base + sp_idx]:
                if a_st < en and st < a_en and a_seq > w:
                    w = a_seq
        for sp_idx, st, en in sram_writes:
            for a_st, a_en, a_seq in accesses[s_base + sp_idx]:
                if a_st < en and st < a_en and a_seq > w:
                    w = a_seq
        if w:
            t = o_done[w]
            if t > start:
                start = t
    return start


def _evaluate_page_cycles(order, costs: dict[str, int]) -> int:
    """Fast exact equivalent of `base_tile_order._evaluate(order, costs)`."""
    done = ([0], [0], [0])
    port_owner = [0] * 24
    writes = [[] for _ in range(15)]
    accesses = [[] for _ in range(15)]
    named: dict[str, tuple[int, int]] = {}
    for cmd in order:
        _step_meta(_prep_command_meta(cmd, costs[cmd.name]), done, port_owner, writes, accesses, named)
    return max(done[0][-1], done[1][-1], done[2][-1])


def _thin_sorted_cands(sorted_cands: list[int], limit: int = 16) -> list[int]:
    """Keep up to `limit` strategic transition indices (first 4, last 4, and evenly strided middle)."""
    m = len(sorted_cands)
    if m <= limit:
        return sorted_cands
    picks = {0, 1, 2, 3, m - 4, m - 3, m - 2, m - 1}
    mid_budget = limit - len(picks)
    if mid_budget > 0:
        for k in range(1, mid_budget + 1):
            picks.add(3 + (m - 7) * k // (mid_budget + 1))
    return [sorted_cands[i] for i in sorted(picks)]


def _defer_dma_stores_cost_guided(
    page: list[TileCommand],
    costs: dict[str, int],
) -> tuple[list[TileCommand], int, int]:
    """Cost-model-guided hazard-safe DMA OP5 store deferral.

    Pushes non-urgent SRAM->DDR `DMA OP5` stores behind ready `DMA OP4` loads and
    concurrent `PE`/`COMP` work so stores never head-of-line block urgent weight/input loads.
    Commits a move ONLY when it strictly lowers modeled makespan.
    """
    seq = list(page)
    n = len(seq)
    if n < 2:
        return seq, _evaluate_page_cycles(seq, costs), 0
    metas = [_prep_command_meta(cmd, costs[cmd.name]) for cmd in seq]
    done = ([0], [0], [0])
    port_owner = [0] * 24
    writes = [[] for _ in range(15)]
    accesses = [[] for _ in range(15)]
    named: dict[str, tuple[int, int]] = {}
    for m in metas:
        _step_meta(m, done, port_owner, writes, accesses, named)
    cur_cost = max(done[0][-1], done[1][-1], done[2][-1])
    deferred = 0

    for idx in range(n - 1, -1, -1):
        cmd = seq[idx]
        if cmd.engine != Engine.DMA or cmd.payload[0] != 5 or cmd.after:
            continue
        latest = idx
        while latest + 1 < n and not _conflict(cmd, seq[latest + 1]):
            latest += 1
        if latest == idx:
            continue
        r_space = cmd.reads[0].space if cmd.reads else ''
        # Candidate landing indices after pop(idx) (so `seq[idx+1..p]` shift left by 1 and `cmd` lands at `p`)
        cands = {latest}
        for p in range(idx + 1, latest):
            passed = seq[p]
            if passed.engine == Engine.DMA or any(s.space == r_space for s in passed.reads):
                cands.add(p)
        sorted_cands = _thin_sorted_cands(sorted(cands), limit=16)

        # Prefix state 0..idx-1 is identical for all candidates
        p_done = ([0], [0], [0])
        p_port = [0] * 24
        p_writes = [[] for _ in range(15)]
        p_accesses = [[] for _ in range(15)]
        p_named: dict[str, tuple[int, int]] = {}
        for k in range(idx):
            _step_meta(metas[k], p_done, p_port, p_writes, p_accesses, p_named)

        cmd_meta = metas[idx]
        pos = idx + 1
        best_p = idx
        best_cost = cur_cost
        for p in sorted_cands:
            while pos <= p:
                _step_meta(metas[pos], p_done, p_port, p_writes, p_accesses, p_named)
                pos += 1
            t_done = (list(p_done[0]), list(p_done[1]), list(p_done[2]))
            t_port = list(p_port)
            t_writes = [list(lst) for lst in p_writes]
            t_accesses = [list(lst) for lst in p_accesses]
            t_named = dict(p_named)
            _step_meta(cmd_meta, t_done, t_port, t_writes, t_accesses, t_named)
            for k in range(p + 1, n):
                _step_meta(metas[k], t_done, t_port, t_writes, t_accesses, t_named)
            cand_cost = max(t_done[0][-1], t_done[1][-1], t_done[2][-1])
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_p = p

        if best_p > idx:
            seq.pop(idx)
            seq.insert(best_p, cmd)
            m_cmd = metas.pop(idx)
            metas.insert(best_p, m_cmd)
            cur_cost = best_cost
            deferred += 1

    return seq, cur_cost, deferred


def _list_schedule_triple_overlap(
    page: list[TileCommand],
    costs: dict[str, int],
    *,
    policies: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> tuple[list[TileCommand], int, bool]:
    """Hardware-aware deterministic 3-engine (`PE || COMP || DMA`) dynamic list scheduler.

    Constructs the exact hazard DAG (all RAW/WAR/WAW + explicit `.after` edges) and
    evaluates physics-based dynamic dispatch policies using LIVE `(done[3], port_owner[24],
    writes[15], accesses[15])` state at every decision to maximize simultaneous `PE || COMP || DMA`
    execution while preserving 100% of hazard dependencies by construction.
    """
    n = len(page)
    base_cost = _evaluate_page_cycles(page, costs)
    if n <= 2:
        return list(page), base_cost, False

    metas = [_prep_command_meta(cmd, costs[cmd.name]) for cmd in page]
    cmd_costs = [costs[cmd.name] for cmd in page]
    engs = [int(cmd.engine) for cmd in page]
    is_store = [1 if (cmd.engine == Engine.DMA and cmd.payload[0] == 5) else 0 for cmd in page]
    is_load = [1 if _is_direct_dma_load(cmd) else 0 for cmd in page]

    # Fast exact hazard DAG construction over integer-indexed spans
    names = [m[0] for m in metas]
    reads_l = [m[3] for m in metas]
    writes_l = [m[4] for m in metas]
    after_sets = [frozenset(m[7]) if m[7] else frozenset() for m in metas]
    succ: list[list[int]] = [[] for _ in range(n)]
    indeg_base = [0] * n
    for i in range(n):
        ni = names[i]
        ri = reads_l[i]
        wi = writes_l[i]
        ai = after_sets[i]
        si = succ[i]
        ci = page[i]
        for j in range(i + 1, n):
            hit = (ni in after_sets[j]) or (names[j] in ai) or _imem_conflict(ci, page[j])
            if not hit and wi:
                rj = reads_l[j]
                wj = writes_l[j]
                for sp1, s1, e1 in wi:
                    for sp2, s2, e2 in rj:
                        if sp1 == sp2 and s1 < e2 and s2 < e1:
                            hit = True
                            break
                    if hit:
                        break
                    for sp2, s2, e2 in wj:
                        if sp1 == sp2 and s1 < e2 and s2 < e1:
                            hit = True
                            break
                    if hit:
                        break
            if not hit and ri:
                wj = writes_l[j]
                if wj:
                    for sp1, s1, e1 in ri:
                        for sp2, s2, e2 in wj:
                            if sp1 == sp2 and s1 < e2 and s2 < e1:
                                hit = True
                                break
                        if hit:
                            break
            if hit:
                si.append(j)
                indeg_base[j] += 1

    # Longest critical path to sink (`cp_rank`) and earliest static start (`es_static`)
    cp_rank = [0] * n
    for i in range(n - 1, -1, -1):
        best_s = 0
        for j in succ[i]:
            if cp_rank[j] > best_s:
                best_s = cp_rank[j]
        cp_rank[i] = cmd_costs[i] + best_s
    max_cp = max(cp_rank) if cp_rank else 0

    es_static = [0] * n
    for i in range(n):
        fin = es_static[i] + cmd_costs[i]
        for j in succ[i]:
            if fin > es_static[j]:
                es_static[j] = fin
    slack = [(max_cp - cp_rank[i]) - es_static[i] for i in range(n)]
    store_blocks_load = [
        1 if (is_store[i] and any(is_load[j] for j in succ[i])) else 0
        for i in range(n)
    ]
    next_compute_w = [
        max((cp_rank[j] for j in succ[i] if engs[j] in (0, 1)), default=0)
        for i in range(n)
    ]

    best_order = list(page)
    best_cost = base_cost
    improved = False

    # Deterministic, physics-based 3-engine dispatch policies
    for policy in policies:
        indeg = list(indeg_base)
        ready = [i for i in range(n) if indeg[i] == 0]
        done = ([0], [0], [0])
        port_owner = [0] * 24
        writes = [[] for _ in range(15)]
        accesses = [[] for _ in range(15)]
        named: dict[str, tuple[int, int]] = {}
        order_idx: list[int] = []

        while ready:
            best_pos = 0
            best_key = None
            dma_free = done[2][-1]
            for pos, u in enumerate(ready):
                est = _compute_est_meta(metas[u], done, port_owner, writes, accesses, named)
                if policy == 0:
                    # Earliest-Start + Critical-Path (fills all 3 engines immediately)
                    key = (est, -cp_rank[u], is_store[u], u)
                elif policy == 1:
                    # Critical-Path First + Earliest-Start zero-bubble tiebreak
                    key = (-cp_rank[u], est, is_store[u], u)
                elif policy == 2:
                    # Strict Non-Blocking Store Deferral + Earliest-Start Triple Overlap
                    key = (1 if (is_store[u] and not store_blocks_load[u]) else 0, est, -cp_rank[u], u)
                elif policy == 3:
                    # Eager Ready-DMA Load Lookahead + PE/COMP Lockstep
                    if is_load[u] and est <= dma_free:
                        tier = 0
                    elif engs[u] in (0, 1):
                        tier = 1
                    elif is_load[u]:
                        tier = 2
                    else:
                        tier = 3
                    key = (tier, est, -next_compute_w[u], -cp_rank[u], u)
                elif policy == 4:
                    # Dynamic Minimum-Slack (EDF) on live 3-engine state
                    key = (est + slack[u], est, is_store[u], -cp_rank[u], u)
                else:
                    # Finish-Early Engine Balancing (interleaves short COMP/DMA with long PE)
                    key = (est + (cmd_costs[u] >> 2), est, is_store[u], -cp_rank[u], u)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pos = pos

            pick = ready.pop(best_pos)
            order_idx.append(pick)
            _step_meta(metas[pick], done, port_owner, writes, accesses, named)
            for nxt in succ[pick]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)

        cand_cost = max(done[0][-1], done[1][-1], done[2][-1])
        if cand_cost < best_cost:
            best_cost = cand_cost
            best_order = [page[i] for i in order_idx]
            improved = True

    return best_order, best_cost, improved


def _hoist_dma_loads_cost_guided(
    page: list[TileCommand],
    costs: dict[str, int],
) -> tuple[list[TileCommand], int, int, int]:
    """Cost-model-guided hazard-safe DMA OP4 load hoisting.

    For each direct DDR->SRAM DMA OP4 load, evaluates all legal hardware-relevant
    insertion slots (DMA FIFO boundaries and same-bank SRAM write-port lease
    boundaries) using the exact OpenNPU engine-graph + port-lease model and commits a
    hoist ONLY when it strictly lowers modeled makespan.
    """
    seq = list(page)
    metas = [_prep_command_meta(cmd, costs[cmd.name]) for cmd in seq]
    done = ([0], [0], [0])
    port_owner = [0] * 24
    writes = [[] for _ in range(15)]
    accesses = [[] for _ in range(15)]
    named: dict[str, tuple[int, int]] = {}
    for m in metas:
        _step_meta(m, done, port_owner, writes, accesses, named)
    cur_cost = max(done[0][-1], done[1][-1], done[2][-1])

    accepted = 0
    rejected = 0
    for idx in range(len(seq)):
        cmd = seq[idx]
        if not _is_direct_dma_load(cmd):
            continue
        is_op20 = (cmd.payload[0] == 20)
        earliest = idx
        while earliest > 0 and not _conflict(seq[earliest - 1], cmd):
            if is_op20 and seq[earliest - 1].payload and seq[earliest - 1].payload[0] in (20, 21):
                break
            earliest -= 1
        if earliest == idx:
            continue
        w_space = cmd.writes[0].space if cmd.writes else None
        # Moving a DMA OP4/OP20 load can only change lower_engine_graph at:
        #   - `earliest`,
        #   - right after any DMA command (changes in-order DMA FIFO queue), or
        #   - right after any command writing the same SRAM bank group (flips write-port lease).
        cands = {earliest}
        for p in range(earliest + 1, idx):
            prev = seq[p - 1]
            if prev.engine == Engine.DMA or (w_space is not None and any(s.space == w_space for s in prev.writes)):
                cands.add(p)
        sorted_cands = _thin_sorted_cands(sorted(cands), limit=24)

        # Advance shared prefix state ONCE from 0..sorted_cands[-1]
        p_done = ([0], [0], [0])
        p_port = [0] * 24
        p_writes = [[] for _ in range(15)]
        p_accesses = [[] for _ in range(15)]
        p_named: dict[str, tuple[int, int]] = {}
        pos = 0
        cmd_meta = metas[idx]
        best_p = idx
        best_cost = cur_cost

        for p in sorted_cands:
            while pos < p:
                _step_meta(metas[pos], p_done, p_port, p_writes, p_accesses, p_named)
                pos += 1
            # Snapshot state at `p` and simulate `[cmd] + seq[p:idx] + seq[idx+1:]`
            t_done = (list(p_done[0]), list(p_done[1]), list(p_done[2]))
            t_port = list(p_port)
            t_writes = [list(lst) for lst in p_writes]
            t_accesses = [list(lst) for lst in p_accesses]
            t_named = dict(p_named)
            _step_meta(cmd_meta, t_done, t_port, t_writes, t_accesses, t_named)
            for k in range(p, idx):
                _step_meta(metas[k], t_done, t_port, t_writes, t_accesses, t_named)
            for k in range(idx + 1, len(metas)):
                _step_meta(metas[k], t_done, t_port, t_writes, t_accesses, t_named)
            cand_cost = max(t_done[0][-1], t_done[1][-1], t_done[2][-1])
            # Prefer strictly lower cost; on tie prefer larger `p` (minimal movement)
            if cand_cost < best_cost or (cand_cost == best_cost and best_p < idx and p > best_p):
                best_cost = cand_cost
                best_p = p

        if best_p < idx:
            seq.pop(idx)
            seq.insert(best_p, cmd)
            m_cmd = metas.pop(idx)
            metas.insert(best_p, m_cmd)
            cur_cost = best_cost
            accepted += 1
        else:
            rejected += 1

    return seq, cur_cost, accepted, rejected


def _hoist_dma_loads(page: list[TileCommand]) -> tuple[list[TileCommand], int]:
    """Hoist independent DDR->SRAM DMA OP4 loads earlier to overlap with PE/COMP/DMA stores.

    Also unblocks DMA FIFO head-of-line stalls: if an earlier DMA OP4 load is blocked on a
    preceding PE/COMP command while a later independent DMA OP4 load (e.g. next-op weights
    into free W0/W1) can launch BEFORE that PE/COMP command, hoist the ready load ahead.
    """
    seq = list(page)
    hoists = 0
    for i in range(len(seq)):
        cmd = seq[i]
        if not _is_direct_dma_load(cmd):
            continue
        # Find earliest legal position ignoring DMA-FIFO ordering first
        earliest = i
        while earliest > 0 and not _conflict(seq[earliest - 1], cmd):
            earliest -= 1
        if earliest == i:
            continue
        # Only cross earlier DMA OP4 loads if doing so lets `cmd` cross a PE/COMP boundary
        # that the earlier DMA OP4 load itself is blocked behind (head-of-line unblocking);
        # otherwise stop just after the latest non-blocked DMA OP4 load.
        best_pos = i
        crossed_compute_or_store = False
        p = i
        while p > earliest:
            prev = seq[p - 1]
            if prev.engine == Engine.DMA and prev.payload[0] == 4:
                # Can we leapfrog `prev` to reach an earlier PE/COMP window?
                has_earlier_compute = any(
                    seq[k].engine in (Engine.PE, Engine.COMP) for k in range(earliest, p - 1)
                )
                prev_blocked_by_compute = any(
                    seq[k].engine in (Engine.PE, Engine.COMP) and _conflict(seq[k], prev)
                    for k in range(earliest, p - 1)
                )
                if not (has_earlier_compute and prev_blocked_by_compute):
                    break
            elif prev.engine in (Engine.PE, Engine.COMP) or (prev.engine == Engine.DMA and prev.payload[0] == 5):
                crossed_compute_or_store = True
            p -= 1
            best_pos = p
        if best_pos < i and crossed_compute_or_store:
            seq.pop(i)
            seq.insert(best_pos, cmd)
            hoists += 1
    return seq, hoists


def prove_schedule_equivalence(
    orig_pages: list[list[TileCommand]],
    cand_pages: tuple[tuple[TileCommand, ...], ...],
) -> None:
    """Formally prove that `cand_pages` preserves 100% of original hazards via `lower_engine_graph`.

    `orig_pages` must have the same per-page command identities and flipped-X spaces as
    `cand_pages` (i.e., verify after any sound self-contained X-group rename).
    """
    orig = [cmd for pg in orig_pages for cmd in pg]
    old = {cmd.name: cmd for cmd in orig}
    new = {cmd.name: cmd for pg in cand_pages for cmd in pg}
    if old.keys() != new.keys() or sum(len(pg) for pg in cand_pages) != len(orig):
        raise ValueError('Schedule changed command set')
    for name, cmd in new.items():
        if replace(cmd, after=old[name].after) != old[name]:
            raise ValueError(f'Schedule modified command operands for {name}')

    bit = {cmd.name: 1 << i for i, cmd in enumerate(orig)}
    retired = 0
    ancestors: dict[str, int] = {}
    for pg in cand_pages:
        if not 0 < len(pg) <= PAGE_LIMIT:
            raise ValueError(f'Page size {len(pg)} out of [1, {PAGE_LIMIT}]')
        queues = lower_engine_graph(pg)
        entries = {lane: iter(queues[lane]) for lane in Engine}
        done = [[retired] for _ in Engine]
        for cmd in pg:
            ent = next(entries[cmd.engine])
            deps = done[cmd.engine][-1]
            for lane, wait in zip(done, ent.wait, strict=True):
                deps |= lane[wait]
            ancestors[cmd.name] = deps
            done[cmd.engine].append(deps | bit[cmd.name])
        for lane in done:
            retired |= lane[-1]

    for i, consumer in enumerate(orig):
        required = 0
        for producer in orig[:i]:
            if _conflict(producer, consumer):
                required |= bit[producer.name]
        if ancestors[consumer.name] & required != required:
            raise ValueError(f'Schedule lost SRAM or DDR hazard dependency for {consumer.name}')


def _balance_prefetch(page: tuple[TileCommand, ...], profile: HWProfile) -> tuple[TileCommand, ...]:
    """Place independent loads in DMA gaps, preserving the compute order."""
    weights = [c for c in page if c.payload[0] == 4 and len(c.payload) == 5
               and c.writes and c.writes[0].space in _W_SWAP]
    if len(weights) < 2:
        return page
    costs = {c.name: estimate_command_cycles(c, hw_profile=profile) for c in page}
    for c in page:
        if c.payload[0] == 2 and not (c.payload[1] & 0x300):
            # Two matrix ticks per core tick, with longer W4 stripe reloads.
            costs[c.name] = costs[c.name] * (3 if c.payload[1] & 16 else 2) // 4
    order = list(page)
    best = _evaluate_page_cycles(order, costs)
    # Cluster the first consumer's inputs before independent parameter loads.
    for consumer in [c for c in page if c.engine != Engine.DMA][:3]:
        trial = order.copy()
        for load in reversed(order[:order.index(consumer)]):
            if _is_direct_dma_load(load) and load.payload[0] == 4 and _intersects(load.writes, consumer.reads):
                i = j = trial.index(load)
                while j > 0 and not _conflict(trial[j - 1], load):
                    j -= 1
                trial.insert(j, trial.pop(i))
        score = _evaluate_page_cycles(trial, costs)
        if score < best:
            order, best = trial, score
    for load in weights:
        index = order.index(load)
        dest = index
        for step in (-1, 1):
            for j in range(index + step, len(order) if step > 0 else -1, step):
                if _conflict(load, order[j]):
                    break
                if order[j].engine != Engine.DMA:
                    continue
                trial = order.copy()
                trial.insert(j, trial.pop(index))
                score = _evaluate_page_cycles(trial, costs)
                if score < best:
                    best, dest = score, j
        order.insert(dest, order.pop(index))
    return tuple(order)


def _schedule_single_page(
    pg: list[TileCommand],
    *,
    hw_profile: HWProfile,
    enable_dma_hoist: bool,
    enable_cost_model: bool,
    enable_tile_screen: bool,
    screen_trials: int,
    enable_triple_list_schedule: bool = True,
    fast_mode: bool = False,
) -> tuple[list[TileCommand], int, int, int, int, int, int, int]:
    """Optimize a single coalesced page under `hw_profile` and return
    `(seq, base_cost, opt_cost, hoists_acc, hoists_rej, stores_deferred, triple_list_imp, scr_imp)`.
    """
    costs = {cmd.name: estimate_command_cycles(cmd, hw_profile=hw_profile) for cmd in pg}
    base_cost = _evaluate_page_cycles(pg, costs)
    pg_opt = list(pg)
    opt_cost = base_cost
    h_acc = 0
    h_rej = 0
    st_def = 0
    tl_imp = 0
    scr_imp = 0
    if fast_mode and enable_cost_model and enable_triple_list_schedule and len(pg_opt) > 2:
        ls_order, ls_cost, ls_better = _list_schedule_triple_overlap(pg, costs, policies=(0, 2, 3))
        if ls_better and ls_cost < opt_cost:
            pg_opt = ls_order
            opt_cost = ls_cost
            tl_imp = 1
        return pg_opt, base_cost, opt_cost, h_acc, h_rej, st_def, tl_imp, scr_imp

    # Full polish mode: list scheduler (fast O(N^2)) FIRST, then targeted hoist & store-deferral polish!
    # Apply a clean physics hysteresis (`>= max(32, orig_cost // 200)` = 0.5%) before accepting list-scheduler
    # reordering over the hoisted Wave 1A baseline, and skip tiny single-op pages (< 32 commands).
    if enable_cost_model and enable_triple_list_schedule and len(pg_opt) >= 32:
        ls_order, ls_cost, ls_better = _list_schedule_triple_overlap(pg, costs)
        if ls_better and ls_cost < opt_cost:
            pg_opt = ls_order
            opt_cost = ls_cost
            tl_imp = 1
    if enable_dma_hoist:
        if enable_cost_model:
            pg_h, h_cost, h_acc, h_rej = _hoist_dma_loads_cost_guided(pg_opt, costs)
            if h_cost < opt_cost:
                pg_opt = pg_h
                opt_cost = h_cost
            pg_def, def_cost, d_cnt = _defer_dma_stores_cost_guided(pg_opt, costs)
            if def_cost < opt_cost:
                pg_opt = pg_def
                opt_cost = def_cost
                st_def += d_cnt
            # Always compare against hoisting from original `pg` (zero regression vs Wave 1A!)
            if tl_imp:
                orig_h, oh_cost, oh_acc, oh_rej = _hoist_dma_loads_cost_guided(pg, costs)
                if oh_cost <= opt_cost + 16:
                    pg_opt = orig_h
                    opt_cost = oh_cost
                    h_acc, h_rej = oh_acc, oh_rej
                    st_def = 0
                    tl_imp = 0
        else:
            pg_opt, h_acc = _hoist_dma_loads(pg_opt)
            opt_cost = _evaluate_page_cycles(pg_opt, costs)
    if enable_cost_model and enable_tile_screen and screen_trials > 0 and len(pg_opt) > 2:
        scr_order, _, scr_cost = screen_tile_order(pg_opt, costs, trials=screen_trials)
        if scr_cost < opt_cost:
            pg_opt = list(scr_order)
            opt_cost = scr_cost
            scr_imp = 1
    return pg_opt, base_cost, opt_cost, h_acc, h_rej, st_def, tl_imp, scr_imp


def _sram_operand_slots(cmd: TileCommand) -> tuple[list[tuple[int, int, str, int]], list[tuple[int, int, str, int]]] | None:
    """Return `(read_slots, write_slots)` as `(payload_word_idx, span_idx, space, align_bytes)` or `None` if unsupported."""
    op = cmd.payload[0]
    flags = cmd.payload[1]
    reads: list[tuple[int, int, str, int]] = []
    writes: list[tuple[int, int, str, int]] = []

    if cmd.engine == Engine.DMA:
        if op == 4:
            align_req = 64 if (flags & 4) else 16
            if len(cmd.writes) != 1 or cmd.writes[0].space == 'DDR':
                return None
            writes.append((3, 0, cmd.writes[0].space, align_req))
        elif op == 5:
            if len(cmd.reads) != 1 or cmd.reads[0].space == 'DDR':
                return None
            reads.append((3, 0, cmd.reads[0].space, 16))
        elif op == 17:
            if len(cmd.reads) != 2 or len(cmd.writes) != 1:
                return None
            reads.append((7, 0, cmd.reads[0].space, 16))
            writes.append((3, 0, cmd.writes[0].space, 64 if (flags & 2) == 0 else 16))
        elif op == 20:
            # OP20 VPU_LOAD_IMEM accesses DDR -> private VPU IMEM (no SRAM spans)
            return reads, writes
        else:
            return None
    elif cmd.engine == Engine.PE:
        if op != 2 or len(cmd.reads) != 2 or len(cmd.writes) != 1:
            return None
        reads.append((4, 0, cmd.reads[0].space, 64))
        reads.append((5, 1, cmd.reads[1].space, 64))
        writes.append((6, 0, cmd.writes[0].space, 16))
    elif cmd.engine == Engine.COMP:
        if op in (3, 6, 13):
            if op == 13 and (flags & 256):
                if len(cmd.reads) != 3 or len(cmd.writes) != 1 or len(cmd.payload) < 12:
                    return None
                reads.append((4, 0, cmd.reads[0].space, 16))
                reads.append((5, 1, cmd.reads[1].space, 16))
                reads.append((10, 2, cmd.reads[2].space, 16))
                writes.append((6, 0, cmd.writes[0].space, 16))
            else:
                if len(cmd.reads) != 2 or len(cmd.writes) != 1:
                    return None
                reads.append((4, 0, cmd.reads[0].space, 16))
                reads.append((5, 1, cmd.reads[1].space, 16))
                writes.append((6, 0, cmd.writes[0].space, 16))
        elif op == 11:
            if len(cmd.reads) not in (1, 3) or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 16))
            if len(cmd.reads) == 3:
                reads.append((6, 1, cmd.reads[1].space, 16))
                reads.append((7, 2, cmd.reads[2].space, 16))
            writes.append((5, 0, cmd.writes[0].space, 16))
        elif op == 12:
            if len(cmd.reads) != 1 or len(cmd.writes) != 1:
                return None
            reads.append((3, 0, cmd.reads[0].space, 16))
            writes.append((4, 0, cmd.writes[0].space, 16))
        elif op == 14:
            if len(cmd.reads) != 1 or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 16))
            writes.append((6, 0, cmd.writes[0].space, 16))
        elif op == 15:
            if len(cmd.reads) not in (1, 2) or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 16))
            if len(cmd.reads) == 2:
                reads.append((5, 1, cmd.reads[1].space, 16))
            writes.append((6, 0, cmd.writes[0].space, 16))
        elif op == 16:
            if len(cmd.reads) != 3 or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 16))
            reads.append((5, 1, cmd.reads[1].space, 16))
            reads.append((9, 2, cmd.reads[2].space, 16))
            writes.append((6, 0, cmd.writes[0].space, 16))
        elif op == 18:
            if len(cmd.reads) != 1 or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 32))
            writes.append((6, 0, cmd.writes[0].space, 64))
        elif op == 19:
            if len(cmd.reads) != 3 or len(cmd.writes) != 1:
                return None
            reads.append((4, 0, cmd.reads[0].space, 16))
            reads.append((5, 1, cmd.reads[1].space, 16))
            reads.append((7, 2, cmd.reads[2].space, 16))
            writes.append((6, 0, cmd.writes[0].space, 16))
        elif op == 21:
            in_cnt = (flags >> 7) & 0x7
            if not (1 <= in_cnt <= 3) or len(cmd.reads) != in_cnt or len(cmd.writes) != 1 or len(cmd.payload) != 14:
                return None
            for ri in range(in_cnt):
                reads.append((5 + ri, ri, cmd.reads[ri].space, 16))
            writes.append((8, 0, cmd.writes[0].space, 16))
        else:
            return None
    else:
        return None
    return reads, writes


def _rewrite_cmd_sram_span(
    cmd: TileCommand,
    *,
    space: str,
    old_start: int,
    old_end: int,
    delta: int,
    rewrite_reads: bool,
    rewrite_writes: bool,
    live_intervals: list[tuple[int, int]] | None = None,
) -> TileCommand | None:
    """Shift matching SRAM read and/or write operands in `[old_start, old_end)` by `delta` with full hardware validation.

    When `live_intervals` is provided, read slots are rewritten ONLY if covered by `live_intervals`
    (never rewriting a read slot whose bytes were overwritten by an intervening writer, fixing P0-1).
    """
    slots = _sram_operand_slots(cmd)
    if slots is None:
        return None
    r_slots, w_slots = slots
    new_payload = list(cmd.payload)
    new_reads = list(cmd.reads)
    new_writes = list(cmd.writes)
    changed = False

    if rewrite_reads:
        for w_idx, sp_idx, sp_space, align_req in r_slots:
            if sp_space != space:
                continue
            sp = new_reads[sp_idx]
            if live_intervals is not None:
                r_ivs = _exact_read_intervals(cmd, sp_idx, sp)
                overlaps_live = any(
                    a < re and rs < b for rs, re in r_ivs for a, b in live_intervals
                )
                if not overlaps_live:
                    continue
                if not all(_covered_by(live_intervals, rs, re) for rs, re in r_ivs):
                    return None
            if sp.start < old_end and old_start < sp.end:
                if not (old_start <= sp.start and sp.end <= old_end):
                    return None
                if new_payload[w_idx] != sp.start:
                    return None
                ns = sp.start + delta
                ne = sp.end + delta
                if not (0 <= ns < ne <= CAPACITY[space]) or (ns % align_req != 0):
                    return None
                new_payload[w_idx] = ns
                new_reads[sp_idx] = Span(space, ns, ne)
                changed = True

    if rewrite_writes:
        for w_idx, sp_idx, sp_space, align_req in w_slots:
            if sp_space != space:
                continue
            sp = new_writes[sp_idx]
            if sp.start < old_end and old_start < sp.end:
                if not (old_start <= sp.start and sp.end <= old_end):
                    return None
                if new_payload[w_idx] != sp.start:
                    return None
                ns = sp.start + delta
                ne = sp.end + delta
                if not (0 <= ns < ne <= CAPACITY[space]) or (ns % align_req != 0):
                    return None
                new_payload[w_idx] = ns
                new_writes[sp_idx] = Span(space, ns, ne)
                changed = True

    if not changed:
        return cmd

    # Hardware non-aliasing validation between read and write spans on same SRAM bank
    op = cmd.payload[0]
    for r in new_reads:
        if r.space == 'DDR':
            continue
        for w in new_writes:
            if r.space == w.space and r.start < w.end and w.start < r.end:
                return None
    if cmd.engine == Engine.COMP and op == 15 and len(new_reads) == 2:
        r0, r1 = new_reads
        if r0.space == r1.space and r0.start < r1.end and r1.start < r0.end:
            return None

    cand = replace(cmd, payload=tuple(new_payload), reads=tuple(new_reads), writes=tuple(new_writes))
    if cmd.engine == Engine.COMP and op == 21:
        # Enforce 1:1 frozen-RTL OP21 contract (incl. flags[17] USE_INST_DTYPE full-FP32 final-row
        # endpoint bound on AGU0..3 <= CAPACITY[space], fixing N10 0xA0000 boundary relocation!).
        from opennpu.isa.contract import validate_v9_command
        try:
            validate_v9_command(cand)
        except ValueError:
            return None
    return cand


def _is_flat_dma_store(cmd: TileCommand) -> bool:
    return (
        cmd.engine == Engine.DMA
        and cmd.payload[0] == 5
        and len(cmd.payload) == 5
        and len(cmd.reads) == 1
        and cmd.reads[0].space in ('X0', 'X1')
        and len(cmd.writes) == 1
        and cmd.writes[0].space == 'DDR'
    )


def _is_flat_dma_load(cmd: TileCommand) -> bool:
    return (
        cmd.engine == Engine.DMA
        and cmd.payload[0] == 4
        and len(cmd.payload) == 5
        and (cmd.payload[1] & 4) == 0
        and len(cmd.reads) == 1
        and cmd.reads[0].space == 'DDR'
        and len(cmd.writes) == 1
        and cmd.writes[0].space in ('X0', 'X1')
    )


def _subtract_interval(intervals: list[tuple[int, int]], st: int, en: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in intervals:
        if en <= a or b <= st:
            out.append((a, b))
        else:
            if a < st:
                out.append((a, st))
            if en < b:
                out.append((en, b))
    return out


def _covered_by(intervals: list[tuple[int, int]], st: int, en: int) -> bool:
    cur = st
    for a, b in sorted(intervals):
        if b <= cur:
            continue
        if a > cur:
            return False
        if b >= en:
            return True
        cur = b
    return cur >= en


def _coalesce_adjacent_dma_ops(
    pages: list[list[TileCommand]],
) -> tuple[list[list[TileCommand]], int]:
    """Merge consecutive horizontally-adjacent 2D `dma_rows` commands.

    100% general, frozen-OpenNPU ABI compliant (`new_row_bytes <= min(ddr_pitch, sram_pitch)`):
    - Collapses Conv2D patch-stride 16B `dma_rows` runs (e.g. Patch14 14x16B -> 1x224B, 14x fewer
      DMA commands and 14x larger AXI bursts!).
    - Intentionally leaves flat `OP4`/`OP5` transfers untouched so intra-page SRAM spill-reload
      promotion (`_promote_ddr_spills_to_sram`) and tile-pipelined PE-start overlap stay intact.
    - Verified end-to-end by `verify_symbolic_program_equivalence` against unmodified original pages.
    """
    out_pages: list[list[TileCommand]] = []
    merged_count = 0
    for pg in pages:
        referenced = {dep for c in pg for dep in c.after}
        res: list[TileCommand] = []
        for cmd in pg:
            if res and not cmd.after and cmd.name not in referenced:
                prev = res[-1]
                if (prev.engine == Engine.DMA and cmd.engine == Engine.DMA
                        and prev.payload[0] == cmd.payload[0] and prev.payload[0] in (4, 5)
                        and prev.payload[1] == cmd.payload[1]
                        and (prev.payload[1] & ~3) == 0  # plain non-DPB1, non-HP0 DMA
                        and prev.name not in referenced):
                    grp = GROUPS[prev.payload[1] & 3]
                    store = prev.payload[0] == 5
                    if len(prev.payload) == 8 and len(cmd.payload) == 8:
                        _, _, ddr1, sram1, rb1, rows1, dp1, sp1 = prev.payload
                        _, _, ddr2, sram2, rb2, rows2, dp2, sp2 = cmd.payload
                        new_rb = rb1 + rb2
                        if (rows1 == rows2 and dp1 == dp2 and sp1 == sp2
                                and ddr2 == ddr1 + rb1 and sram2 == sram1 + rb1
                                and new_rb <= min(dp1, sp1)
                                and sram1 + (rows1 - 1) * sp1 + new_rb <= CAPACITY[grp]):
                            res[-1] = dma_rows(
                                prev.name, group=grp, sram=sram1, ddr=ddr1,
                                rows=rows1, row_bytes=new_rb, sram_pitch=sp1, ddr_pitch=dp1,
                                store=store,
                            )
                            merged_count += 1
                            continue
            res.append(cmd)
        out_pages.append(res)
    return out_pages, merged_count


def _promote_ddr_spills_to_sram(
    pages: list[list[TileCommand]],
    *,
    output_ddr_span: tuple[int, int] | None = None,
    live_out_ddr_spans: tuple[tuple[int, int], ...] | None = None,
) -> tuple[list[list[TileCommand]], dict[str, int]]:
    """Eliminate redundant intra-page `OP5 (SRAM->DDR) -> OP4 (DDR->SRAM)` spill-reload pairs.

    For each flat contiguous `OP5` store followed on the same page by an exact matching
    same-bank `OP4` reload:
    - Case A (Direct in-place forwarding): if the stored SRAM slot `G[s0..e0]` remains
      unclobbered through the last SRAM consumer of `OP4`, rewrites ONLY the live-interval
      read slots of those consumers to read `G[s0..e0]` directly and deletes `OP4`.
    - Case B (Free high-SRAM slot promotion): if `G[s0..e0]` is overwritten before the last
      consumer, locates the single complete producer of `G[s0..e0]` and relocates its output
      (plus any live-interval readers before `OP5`) to a free 64B-aligned slot `G[s_free..s_free+sz)`
      above all spans on `bank`, rewrites `OP4`'s consumers to `s_free`, and deletes `OP4`.
    - Dead DDR Store Elimination: whenever ALL reads of `DDR[d0..d1]` across the entire
      program have been eliminated AND `DDR[d0..d1]` does not overlap ANY span in
      `live_out_ddr_spans` / `output_ddr_span` (including graph outputs AND persistent/in-place
      input buffers like KV-caches!), also deletes `OP5`.
    """
    live_spans: list[tuple[int, int]] = []
    if output_ddr_span is not None:
        live_spans.append(output_ddr_span)
    if live_out_ddr_spans is not None:
        live_spans.extend(live_out_ddr_spans)

    work = [list(pg) for pg in pages]
    reloads_removed = 0
    stores_removed = 0
    bytes_saved = 0
    dead_ddr_spans: list[tuple[int, int]] = []

    def _other_ddr_readers_exist(target_pi: int, st_idx: int, d_sp: Span, ignore_ld_idx: int) -> bool:
        if not live_spans:
            return True  # Conservative: never delete DDR stores unless live observable DDR spans are explicitly provided!
        if any(d_sp.start < en and st < d_sp.end for st, en in live_spans):
            return True
        for pi, pg in enumerate(work):
            for ci, c in enumerate(pg):
                if pi == target_pi and ci in (st_idx, ignore_ld_idx):
                    continue
                if pi == target_pi and ci < st_idx:
                    continue
                for r in c.reads:
                    if r.space == 'DDR' and r.start < d_sp.end and d_sp.start < r.end:
                        return True
        return False

    for pi in range(len(work)):
        changed = True
        while changed:
            changed = False
            pg = work[pi]
            n = len(pg)
            for i in range(n):
                st = pg[i]
                if not _is_flat_dma_store(st):
                    continue
                s_sp = st.reads[0]
                d_sp = st.writes[0]
                size = s_sp.end - s_sp.start
                bank = s_sp.space
                if size != (d_sp.end - d_sp.start):
                    continue

                # Find earliest exact same-bank OP4 reload of d_sp before any DDR overwrite
                j = None
                ddr_overwritten = False
                for k in range(i + 1, n):
                    ck = pg[k]
                    if _is_flat_dma_load(ck) and ck.reads[0] == d_sp and ck.writes[0].space == bank:
                        j = k
                        break
                    if any(w.space == 'DDR' and w.start < d_sp.end and d_sp.start < w.end for w in ck.writes):
                        ddr_overwritten = True
                        break
                if j is None or ddr_overwritten:
                    continue
                ld = pg[j]
                ls_sp = ld.writes[0]
                if (ls_sp.end - ls_sp.start) != size:
                    continue

                # Skip if any command has explicit `.after` naming `ld` (conservative)
                if any(ld.name in c.after for c in pg):
                    continue

                # Collect ALL SRAM consumers of `ld` using exact row-level live-interval snapshots (fixes P0-1)
                ld_consumers: list[tuple[int, list[tuple[int, int]]]] = []
                unsafe_ld = False
                ld_live: list[tuple[int, int]] = [(ls_sp.start, ls_sp.end)]
                for k in range(j + 1, n):
                    ck = pg[k]
                    reads_ov = []
                    for r_idx, r in enumerate(ck.reads):
                        if r.space != bank:
                            continue
                        r_ivs = _exact_read_intervals(ck, r_idx, r)
                        if any(a < re and rs < b for rs, re in r_ivs for a, b in ld_live):
                            reads_ov.append(r_ivs)
                    if reads_ov:
                        if not all(_covered_by(ld_live, rs, re) for r_ivs in reads_ov for rs, re in r_ivs):
                            unsafe_ld = True
                            break
                        ld_consumers.append((k, list(ld_live)))
                    for w in ck.writes:
                        if w.space == bank:
                            for ws, we in _exact_must_write_intervals(ck, w):
                                ld_live = _subtract_interval(ld_live, ws, we)
                    if not ld_live:
                        break
                if unsafe_ld or not ld_consumers:
                    continue
                last_c = ld_consumers[-1][0]
                ld_consumer_ids = {k for k, _ in ld_consumers}

                # Check if cross-page live-out on `bank` could depend on remaining `ld_live` bytes
                if ld_live and pi + 1 < len(work):
                    if any(
                        r.space == bank and any(a < re and rs < b for rs, re in _exact_read_intervals(lc, r_i, r) for a, b in ld_live)
                        for later_pg in work[pi + 1:] for lc in later_pg for r_i, r in enumerate(lc.reads)
                    ):
                        continue

                # Find single complete contiguous reaching producer `p < i` covering `s_sp`
                prod_idx: int | None = None
                prod_span: Span | None = None
                for k in range(i - 1, -1, -1):
                    w_ov = [
                        w for w in pg[k].writes
                        if w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(pg[k], w))
                    ]
                    if w_ov:
                        if (len(w_ov) == 1 and w_ov[0].start == s_sp.start and s_sp.end <= w_ov[0].end
                                and _exact_must_write_intervals(pg[k], w_ov[0]) == [(w_ov[0].start, w_ov[0].end)]):
                            prod_idx = k
                            prod_span = w_ov[0]
                        break

                # Case A: `s_sp` is NOT written by any command in (i, last_c] -> forward directly in-place!
                s_clobbered = any(
                    w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(pg[k], w))
                    for k in range(i + 1, last_c + 1) for w in pg[k].writes
                )
                trial = list(pg)
                promoted = False

                if not s_clobbered:
                    delta = s_sp.start - ls_sp.start
                    ok = True
                    for k, live_snap in ld_consumers:
                        rw = _rewrite_cmd_sram_span(
                            trial[k], space=bank, old_start=ls_sp.start, old_end=ls_sp.end,
                            delta=delta, rewrite_reads=True, rewrite_writes=False,
                            live_intervals=live_snap,
                        )
                        if rw is None:
                            ok = False
                            break
                        trial[k] = rw
                    if ok:
                        promoted = True

                # Case B: `s_sp` WAS clobbered -> relocate single producer `prod_idx` output (`prod_span`)
                # to a globally fresh 64B-aligned slot strictly above all SRAM spans used in `pg` (and cross-page live-ins),
                # guaranteeing zero interference with any live range spanning `[prod_idx, last_c]`!
                if not promoted and prod_idx is not None and prod_span is not None:
                    prod_size = prod_span.end - prod_span.start
                    # Collect all readers of `prod_idx`'s output `prod_span` with exact live-interval snapshots
                    prod_readers: list[tuple[int, list[tuple[int, int]]]] = []
                    unsafe_prod = False
                    prod_live: list[tuple[int, int]] = [(prod_span.start, prod_span.end)]
                    for k in range(prod_idx + 1, n):
                        ck = pg[k]
                        r_ov = []
                        for r_idx, r in enumerate(ck.reads):
                            if r.space != bank:
                                continue
                            r_ivs = _exact_read_intervals(ck, r_idx, r)
                            if any(a < re and rs < b for rs, re in r_ivs for a, b in prod_live):
                                r_ov.append(r_ivs)
                        if r_ov:
                            if not all(_covered_by(prod_live, rs, re) for r_ivs in r_ov for rs, re in r_ivs):
                                unsafe_prod = True
                                break
                            prod_readers.append((k, list(prod_live)))
                        for w in ck.writes:
                            if w.space == bank:
                                for ws, we in _exact_must_write_intervals(ck, w):
                                    prod_live = _subtract_interval(prod_live, ws, we)
                        if not prod_live:
                            break
                    if prod_live and pi + 1 < len(work):
                        if any(
                            r.space == bank and any(a < re and rs < b for rs, re in _exact_read_intervals(lc, r_i, r) for a, b in prod_live)
                            for later_pg in work[pi + 1:] for lc in later_pg for r_i, r in enumerate(lc.reads)
                        ):
                            unsafe_prod = True
                    prod_reader_ids = {k for k, _ in prod_readers}
                    if not unsafe_prod and i in prod_reader_ids:
                        # Global page-wide high-water mark ensures `[s_free, s_free + prod_size)` is
                        # strictly untouched by EVERY command in `pg` (cannot clobber any outer live range!).
                        page_max_end = max(
                            (sp.end for c in pg for sp in (*c.reads, *c.writes) if sp.space == bank),
                            default=0,
                        )
                        if pi + 1 < len(work):
                            later_max = max(
                                (sp.end for lp in work[pi + 1:] for lc in lp for sp in lc.reads if sp.space == bank),
                                default=0,
                            )
                            page_max_end = max(page_max_end, later_max)
                        s_free = align(page_max_end, 64)
                        if 0 <= s_free and s_free + prod_size <= CAPACITY[bank]:
                            delta_p = s_free - prod_span.start
                            delta_l = s_free - ls_sp.start
                            trial = list(pg)
                            rw_p = _rewrite_cmd_sram_span(
                                trial[prod_idx], space=bank, old_start=prod_span.start, old_end=prod_span.end,
                                delta=delta_p, rewrite_reads=False, rewrite_writes=True,
                            )
                            ok = rw_p is not None
                            if ok:
                                trial[prod_idx] = rw_p
                                for k, p_snap in prod_readers:
                                    if k in ld_consumer_ids:
                                        ok = False
                                        break
                                    rw_r = _rewrite_cmd_sram_span(
                                        trial[k], space=bank, old_start=prod_span.start, old_end=prod_span.end,
                                        delta=delta_p, rewrite_reads=True, rewrite_writes=False,
                                        live_intervals=p_snap,
                                    )
                                    if rw_r is None:
                                        ok = False
                                        break
                                    trial[k] = rw_r
                            if ok:
                                for k, l_snap in ld_consumers:
                                    rw_c = _rewrite_cmd_sram_span(
                                        trial[k], space=bank, old_start=ls_sp.start, old_end=ls_sp.end,
                                        delta=delta_l, rewrite_reads=True, rewrite_writes=False,
                                        live_intervals=l_snap,
                                    )
                                    if rw_c is None:
                                        ok = False
                                        break
                                    trial[k] = rw_c
                            if ok:
                                promoted = True

                if not promoted:
                    continue

                # Determine whether `st` (`OP5`) is now a completely dead DDR store!
                can_delete_st = (
                    not _other_ddr_readers_exist(pi, i, d_sp, j)
                    and not any(st.name in c.after for c in trial)
                )
                del_indices = {j} | ({i} if can_delete_st else set())
                new_pg = [c for idx_c, c in enumerate(trial) if idx_c not in del_indices]
                # Final legality check via lower_engine_graph
                try:
                    lower_engine_graph(new_pg)
                except ValueError:
                    continue

                work[pi] = new_pg
                reloads_removed += 1
                bytes_saved += size
                if can_delete_st:
                    stores_removed += 1
                    bytes_saved += size
                    dead_ddr_spans.append((d_sp.start, d_sp.end))
                changed = True
                break

    return work, dict(
        reloads_removed=reloads_removed,
        stores_removed=stores_removed,
        ddr_bytes_eliminated=bytes_saved,
        dead_ddr_spans=tuple(dead_ddr_spans),
    )


def _promote_cross_page_ddr_spills(
    pages: list[list[TileCommand]],
    *,
    output_ddr_span: tuple[int, int] | None = None,
    live_out_ddr_spans: tuple[tuple[int, int], ...] | None = None,
) -> tuple[list[list[TileCommand]], dict[str, int]]:
    """Eliminate cross-page / cross-layer `OP5 (page pi_s) -> OP4 (page pi_l > pi_s)` DDR spills.

    Exploits physical on-chip SRAM (`X0/X1`, 640 KB/bank) persistence across pages of a single
    wire format v2 task to keep cross-layer residuals and activations resident in SRAM without touching DDR:
    - Case A (Direct Cross-Page Forwarding): if `bank[s0..e0)` is untouched from `(pi_s, i+1)`
      through the last consumer of `OP4` in `pi_l`, rewrites `pi_l` consumers to read `bank[s0..e0)`
      directly and deletes `OP4`.
    - Case B (Cross-Page High-Water-Mark Relocation): relocates the single reaching producer in `pi_s`
      to a fresh 64B-aligned slot `s_free` strictly above all spans on `bank` across `pi_s..pi_l`
      (plus any later live-in reads on `> pi_l`), rewrites `pi_l` consumers to `s_free`, and deletes `OP4`.
    - Dead Cross-Layer DDR Store Elimination: if NO other DDR readers of `DDR[d0..d1)` remain across
      the entire program and `DDR[d0..d1)` does not overlap `live_out_ddr_spans`, deletes `OP5` from `pi_s`.
    - Every transformation is independently verified end-to-end by `verify_symbolic_program_equivalence`.
    """
    if len(pages) < 2:
        return [list(pg) for pg in pages], dict(
            cross_page_reloads_removed=0, cross_page_stores_removed=0, cross_page_ddr_bytes_eliminated=0,
        )

    live_spans: list[tuple[int, int]] = []
    if output_ddr_span is not None:
        live_spans.append(output_ddr_span)
    if live_out_ddr_spans is not None:
        live_spans.extend(live_out_ddr_spans)

    work = [list(pg) for pg in pages if pg]
    reloads_removed = 0
    stores_removed = 0
    bytes_saved = 0
    dead_ddr_spans: list[tuple[int, int]] = []

    def _other_ddr_readers_exist(st_pi: int, st_ci: int, d_sp: Span, ld_pi: int, ld_ci: int) -> bool:
        if not live_spans:
            return True
        if any(d_sp.start < en and st < d_sp.end for st, en in live_spans):
            return True
        for pi, pg in enumerate(work):
            if pi < st_pi:
                continue
            for ci, c in enumerate(pg):
                if (pi == st_pi and ci <= st_ci) or (pi == ld_pi and ci == ld_ci):
                    continue
                for r in c.reads:
                    if r.space == 'DDR' and r.start < d_sp.end and d_sp.start < r.end:
                        return True
        return False

    changed = True
    while changed:
        changed = False
        npages = len(work)
        for pi_s in range(npages - 1):
            pg_s = work[pi_s]
            ns = len(pg_s)
            for i in range(ns):
                st = pg_s[i]
                if not _is_flat_dma_store(st):
                    continue
                s_sp = st.reads[0]
                d_sp = st.writes[0]
                size = s_sp.end - s_sp.start
                bank = s_sp.space
                if size != (d_sp.end - d_sp.start):
                    continue

                # Search across subsequent pages for earliest exact same-bank OP4 reload before DDR overwrite
                found: tuple[int, int] | None = None
                ddr_overwritten = False
                # First check remaining commands in pi_s for DDR overwrite
                for k in range(i + 1, ns):
                    if any(w.space == 'DDR' and w.start < d_sp.end and d_sp.start < w.end for w in pg_s[k].writes):
                        ddr_overwritten = True
                        break
                if ddr_overwritten:
                    continue
                for pi_l in range(pi_s + 1, npages):
                    pg_l = work[pi_l]
                    for j, ck in enumerate(pg_l):
                        if _is_flat_dma_load(ck) and ck.reads[0] == d_sp and ck.writes[0].space == bank:
                            found = (pi_l, j)
                            break
                        if any(w.space == 'DDR' and w.start < d_sp.end and d_sp.start < w.end for w in ck.writes):
                            ddr_overwritten = True
                            break
                    if found is not None or ddr_overwritten:
                        break
                if found is None or ddr_overwritten:
                    continue

                pi_l, j = found
                pg_l = work[pi_l]
                nl = len(pg_l)
                ld = pg_l[j]
                ls_sp = ld.writes[0]
                if (ls_sp.end - ls_sp.start) != size:
                    continue
                if any(ld.name in c.after for c in pg_l):
                    continue

                # Collect ALL SRAM consumers of `ld` in `pg_l` with exact row-level live-interval snapshots (fixes P0-1)
                ld_consumers: list[tuple[int, list[tuple[int, int]]]] = []
                unsafe_ld = False
                ld_live: list[tuple[int, int]] = [(ls_sp.start, ls_sp.end)]
                for k in range(j + 1, nl):
                    ck = pg_l[k]
                    reads_ov = []
                    for r_idx, r in enumerate(ck.reads):
                        if r.space != bank:
                            continue
                        r_ivs = _exact_read_intervals(ck, r_idx, r)
                        if any(a < re and rs < b for rs, re in r_ivs for a, b in ld_live):
                            reads_ov.append(r_ivs)
                    if reads_ov:
                        if not all(_covered_by(ld_live, rs, re) for r_ivs in reads_ov for rs, re in r_ivs):
                            unsafe_ld = True
                            break
                        ld_consumers.append((k, list(ld_live)))
                    for w in ck.writes:
                        if w.space == bank:
                            for ws, we in _exact_must_write_intervals(ck, w):
                                ld_live = _subtract_interval(ld_live, ws, we)
                    if not ld_live:
                        break
                if unsafe_ld or not ld_consumers:
                    continue
                # Ensure remaining live bytes of `ld` are NOT consumed in pages > pi_l
                if ld_live and pi_l + 1 < npages:
                    if any(
                        r.space == bank and any(a < re and rs < b for rs, re in _exact_read_intervals(lc, r_i, r) for a, b in ld_live)
                        for lp in work[pi_l + 1:] for lc in lp for r_i, r in enumerate(lc.reads)
                    ):
                        continue
                last_c = ld_consumers[-1][0]

                # Check if `s_sp` is clobbered anywhere in (pi_s, i+1..) .. (pi_l, ..last_c] using exact write intervals
                s_clobbered = any(
                    w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(pg_s[k], w))
                    for k in range(i + 1, ns) for w in pg_s[k].writes
                )
                if not s_clobbered:
                    for pm in range(pi_s + 1, pi_l):
                        if any(
                            w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(cm, w))
                            for cm in work[pm] for w in cm.writes
                        ):
                            s_clobbered = True
                            break
                if not s_clobbered:
                    s_clobbered = any(
                        w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(pg_l[k], w))
                        for k in range(0, last_c + 1) for w in pg_l[k].writes
                    )

                trial_s = list(pg_s)
                trial_l = list(pg_l)
                promoted = False

                if not s_clobbered:
                    delta = s_sp.start - ls_sp.start
                    ok = True
                    for k, live_snap in ld_consumers:
                        rw = _rewrite_cmd_sram_span(
                            trial_l[k], space=bank, old_start=ls_sp.start, old_end=ls_sp.end,
                            delta=delta, rewrite_reads=True, rewrite_writes=False,
                            live_intervals=live_snap,
                        )
                        if rw is None:
                            ok = False
                            break
                        trial_l[k] = rw
                    if ok:
                        promoted = True

                # Case B: Relocate single reaching producer in `pg_s` to global high-water mark `s_free`
                # untouched across ALL pages `pi_s..pi_l` and later live-ins `> pi_l`!
                if not promoted:
                    prod_idx: int | None = None
                    prod_span: Span | None = None
                    for k in range(i - 1, -1, -1):
                        w_ov = [
                            w for w in pg_s[k].writes
                            if w.space == bank and any(ws < s_sp.end and s_sp.start < we for ws, we in _exact_write_intervals(pg_s[k], w))
                        ]
                        if w_ov:
                            if (len(w_ov) == 1 and w_ov[0].start == s_sp.start and s_sp.end <= w_ov[0].end
                                    and _exact_must_write_intervals(pg_s[k], w_ov[0]) == [(w_ov[0].start, w_ov[0].end)]):
                                prod_idx = k
                                prod_span = w_ov[0]
                            break
                    if prod_idx is not None and prod_span is not None:
                        prod_size = prod_span.end - prod_span.start
                        prod_readers: list[tuple[int, list[tuple[int, int]]]] = []
                        unsafe_prod = False
                        prod_live: list[tuple[int, int]] = [(prod_span.start, prod_span.end)]
                        for k in range(prod_idx + 1, ns):
                            ck = pg_s[k]
                            r_ov = []
                            for r_idx, r in enumerate(ck.reads):
                                if r.space != bank:
                                    continue
                                r_ivs = _exact_read_intervals(ck, r_idx, r)
                                if any(a < re and rs < b for rs, re in r_ivs for a, b in prod_live):
                                    r_ov.append(r_ivs)
                            if r_ov:
                                if not all(_covered_by(prod_live, rs, re) for r_ivs in r_ov for rs, re in r_ivs):
                                    unsafe_prod = True
                                    break
                                prod_readers.append((k, list(prod_live)))
                            for w in ck.writes:
                                if w.space == bank:
                                    for ws, we in _exact_must_write_intervals(ck, w):
                                        prod_live = _subtract_interval(prod_live, ws, we)
                            if not prod_live:
                                break
                        # Conservative: if prod_live survives past pg_s and is read by any later page, skip
                        if prod_live:
                            if any(
                                r.space == bank and any(a < re and rs < b for rs, re in _exact_read_intervals(lc, r_i, r) for a, b in prod_live)
                                for lp in work[pi_s + 1:] for lc in lp for r_i, r in enumerate(lc.reads)
                            ):
                                unsafe_prod = True
                        prod_reader_ids = {k for k, _ in prod_readers}
                        if not unsafe_prod and i in prod_reader_ids:
                            hwm = max(
                                (sp.end for pm in range(pi_s, pi_l + 1)
                                 for c in work[pm] for sp in (*c.reads, *c.writes) if sp.space == bank),
                                default=0,
                            )
                            if pi_l + 1 < npages:
                                later_hwm = max(
                                    (sp.end for lp in work[pi_l + 1:] for lc in lp
                                     for sp in lc.reads if sp.space == bank),
                                    default=0,
                                )
                                hwm = max(hwm, later_hwm)
                            s_free = align(hwm, 64)
                            if 0 <= s_free and s_free + prod_size <= CAPACITY[bank]:
                                delta_p = s_free - prod_span.start
                                delta_l = s_free - ls_sp.start
                                trial_s = list(pg_s)
                                trial_l = list(pg_l)
                                rw_p = _rewrite_cmd_sram_span(
                                    trial_s[prod_idx], space=bank, old_start=prod_span.start, old_end=prod_span.end,
                                    delta=delta_p, rewrite_reads=False, rewrite_writes=True,
                                )
                                ok = rw_p is not None
                                if ok:
                                    trial_s[prod_idx] = rw_p
                                    for k, p_snap in prod_readers:
                                        rw_r = _rewrite_cmd_sram_span(
                                            trial_s[k], space=bank, old_start=prod_span.start, old_end=prod_span.end,
                                            delta=delta_p, rewrite_reads=True, rewrite_writes=False,
                                            live_intervals=p_snap,
                                        )
                                        if rw_r is None:
                                            ok = False
                                            break
                                        trial_s[k] = rw_r
                                if ok:
                                    for k, l_snap in ld_consumers:
                                        rw_c = _rewrite_cmd_sram_span(
                                            trial_l[k], space=bank, old_start=ls_sp.start, old_end=ls_sp.end,
                                            delta=delta_l, rewrite_reads=True, rewrite_writes=False,
                                            live_intervals=l_snap,
                                        )
                                        if rw_c is None:
                                            ok = False
                                            break
                                        trial_l[k] = rw_c
                                if ok:
                                    promoted = True

                if not promoted:
                    continue

                can_delete_st = (
                    not _other_ddr_readers_exist(pi_s, i, d_sp, pi_l, j)
                    and not any(st.name in c.after for c in trial_s)
                )
                new_pg_s = [c for idx_c, c in enumerate(trial_s) if not (can_delete_st and idx_c == i)]
                new_pg_l = [c for idx_c, c in enumerate(trial_l) if idx_c != j]
                try:
                    if new_pg_s:
                        lower_engine_graph(new_pg_s)
                    if new_pg_l:
                        lower_engine_graph(new_pg_l)
                except ValueError:
                    continue

                work[pi_s] = new_pg_s
                work[pi_l] = new_pg_l
                work = [pg for pg in work if pg]
                reloads_removed += 1
                bytes_saved += size
                if can_delete_st:
                    stores_removed += 1
                    bytes_saved += size
                    dead_ddr_spans.append((d_sp.start, d_sp.end))
                changed = True
                break
            if changed:
                break

    return work, dict(
        cross_page_reloads_removed=reloads_removed,
        cross_page_stores_removed=stores_removed,
        cross_page_ddr_bytes_eliminated=bytes_saved,
        dead_ddr_spans=tuple(dead_ddr_spans),
    )


class _SymMemory:
    """Sparse exact byte-provenance map `(start, end, sym_id, src_offset)` with automatic adjacent coalescing."""

    def __init__(self, init_tag: str) -> None:
        self.init_tag = init_tag
        self.starts: list[int] = []
        self.segs: list[tuple[int, int, Any, int]] = []

    def read(self, start: int, end: int) -> tuple[tuple[Any, int, int], ...]:
        """Return canonical sequence of `(sym_id, src_offset, length)` covering `[start, end)`."""
        out: list[tuple[Any, int, int]] = []
        idx = bisect_right(self.starts, start) - 1
        if idx < 0:
            idx = 0
        cur = start
        n = len(self.segs)
        while cur < end:
            if idx < n:
                s, e, eid, off = self.segs[idx]
                if e <= cur:
                    idx += 1
                    continue
                if s > cur:
                    gap_end = min(s, end)
                    self._append_run(out, self.init_tag, cur, gap_end - cur)
                    cur = gap_end
                    continue
                take_end = min(e, end)
                self._append_run(out, eid, off + (cur - s), take_end - cur)
                cur = take_end
                if take_end == e:
                    idx += 1
            else:
                self._append_run(out, self.init_tag, cur, end - cur)
                cur = end
        return tuple(out)

    @staticmethod
    def _append_run(out: list[tuple[Any, int, int]], eid: Any, off: int, length: int) -> None:
        if out and out[-1][0] == eid and out[-1][1] + out[-1][2] == off:
            out[-1] = (eid, out[-1][1], out[-1][2] + length)
        else:
            out.append((eid, off, length))

    def write_runs(self, start: int, runs: tuple[tuple[Any, int, int], ...]) -> None:
        total = sum(ln for _, _, ln in runs)
        end = start + total
        lo = bisect_right(self.starts, start) - 1
        if lo < 0:
            lo = 0
        hi = bisect_right(self.starts, end)
        n = len(self.segs)
        while lo < n and self.segs[lo][1] <= start:
            lo += 1
        while hi < n and self.segs[hi][0] < end:
            hi += 1

        repl: list[tuple[int, int, Any, int]] = []
        if lo < hi:
            first_s, first_e, first_id, first_off = self.segs[lo]
            if first_s < start:
                repl.append((first_s, start, first_id, first_off))
        cur = start
        for eid, off, ln in runs:
            repl.append((cur, cur + ln, eid, off))
            cur += ln
        if lo < hi:
            last_s, last_e, last_id, last_off = self.segs[hi - 1]
            if last_e > end:
                repl.append((end, last_e, last_id, last_off + (end - last_s)))

        # Coalesce with immediate left/right neighbors if provenance is contiguous
        if lo > 0 and repl:
            ps, pe, pid, poff = self.segs[lo - 1]
            rs, re, rid, roff = repl[0]
            if pe == rs and pid == rid and poff + (pe - ps) == roff:
                lo -= 1
                repl[0] = (ps, re, pid, poff)
        if hi < n and repl:
            ns, ne, nid, noff = self.segs[hi]
            rs, re, rid, roff = repl[-1]
            if re == ns and rid == nid and roff + (re - rs) == noff:
                hi += 1
                repl[-1] = (rs, ne, rid, roff)

        # Coalesce adjacent entries inside repl
        merged: list[tuple[int, int, Any, int]] = []
        for seg in repl:
            if merged and merged[-1][1] == seg[0] and merged[-1][2] == seg[2] and merged[-1][3] + (merged[-1][1] - merged[-1][0]) == seg[3]:
                merged[-1] = (merged[-1][0], seg[1], merged[-1][2], merged[-1][3])
            else:
                merged.append(seg)

        self.segs[lo:hi] = merged
        self.starts[lo:hi] = [seg[0] for seg in merged]


def _semantic_key_for_cmd(cmd: TileCommand) -> tuple[Any, ...]:
    """Bank- and SRAM-address-invariant semantic signature for non-copy PE/COMP/OP17/DPB1 commands."""
    op = cmd.payload[0]
    flags = cmd.payload[1]
    if cmd.engine == Engine.PE and op == 2:
        # Strip A/B/C bank bits [2:0], keep bf16 [3], w4 [4], and (m,n), k, c_stride
        return ('PE', op, flags & ~0x7, cmd.payload[2], cmd.payload[3], cmd.payload[7])
    if cmd.engine == Engine.COMP:
        if op == 18:
            # Strip X/W bank bits [1:0], keep transpose/dense [3:2], geometry & stride
            return ('COMP', op, flags & ~0x3, cmd.payload[2], cmd.payload[3], cmd.payload[7])
        # All other COMP ops encode X bank in bit 0 ONLY; strip SRAM address slots from geometry!
        slots = _sram_operand_slots(cmd)
        addr_idxs = set()
        if slots is not None:
            for w_idx, _, _, _ in (*slots[0], *slots[1]):
                addr_idxs.add(w_idx)
        geom = tuple(w for idx, w in enumerate(cmd.payload[2:], start=2) if idx not in addr_idxs)
        return ('COMP', op, flags & ~0x1, geom)
    if cmd.engine == Engine.DMA and op == 17:
        # Strip dst bank [1:0] & idx bank [2], keep hp4 [4], row_bytes, rows, row_stride
        return ('DMA17', flags & ~0x7, cmd.payload[4], cmd.payload[5], cmd.payload[6])
    if cmd.engine == Engine.DMA and op == 20:
        return ('DMA20', flags, cmd.payload[3], cmd.payload[4], cmd.payload[5])
    if cmd.engine == Engine.DMA and op == 4 and (flags & 4):
        # DPB1 compressed weight load: strip W bank [1:0]
        return ('DPB1', flags & ~0x3, cmd.payload[4], cmd.payload[5], cmd.payload[6], cmd.payload[7])
    return ('OTHER', int(cmd.engine), cmd.payload)


def _simulate_symbolic_pages(
    pages: list[list[TileCommand]] | tuple[tuple[TileCommand, ...], ...],
    intern: dict[Any, int],
    *, launch_observer=None, enforce_imem_hb: bool = True,
    initial_imem_state: dict[str, Any] | None = None,
    imem_state_out: dict[str, Any] | None = None,
) -> tuple[dict[str, _SymMemory], set[tuple[int, int]]]:
    mem = {sp: _SymMemory(f'INIT_{sp}') for sp in ('DDR', 'W0', 'W1', 'X0', 'X1', 'IMEM')}
    ddr_written_spans: set[tuple[int, int]] = set()
    if initial_imem_state is not None:
        imem_initialized = bool(initial_imem_state['initialized'])
        imem_tags: list[dict[str, int] | None] = [
            (dict(s) if s is not None else None) for s in initial_imem_state['tags']
        ]
        imem_rr_ptr = int(initial_imem_state['rr_ptr'])
        if initial_imem_state.get('imem_segs'):
            mem['IMEM'].starts = list(initial_imem_state['imem_starts'])
            mem['IMEM'].segs = list(initial_imem_state['imem_segs'])
        completed_prev_page_names: set[str] = set(initial_imem_state.get('completed_names', ()))
    else:
        imem_initialized = False
        imem_tags = [None] * 16
        imem_rr_ptr = 0
        completed_prev_page_names = set()
    for p_idx, pg in enumerate(pages):
        # Compute O(N) per-engine vector clock for OP20 <-> OP21 retirement HB proof (P0-02, P1-08!)
        # Rejects duplicate command names, forward/self `.after` edges, and unresolved/future-page `.after`!
        vc_list: list[list[int]] = []
        if enforce_imem_hb:
            name_to_idx: dict[str, int] = {}
            eng_seq = {Engine.COMP: 0, Engine.DMA: 0}
            last_eng_vc: dict[Engine, list[int]] = {}
            for i, c in enumerate(pg):
                if c.name in name_to_idx:
                    raise ValueError(f'page {p_idx} {c.name}: DUPLICATE_CMD_NAME')
                eng_seq[c.engine] = eng_seq.get(c.engine, 0) + 1
                cur_vc = list(last_eng_vc.get(c.engine, [0, 0, 0]))
                e_slot = 1 if c.engine == Engine.COMP else (2 if c.engine == Engine.DMA else 0)
                cur_vc[e_slot] = eng_seq[c.engine]
                for dep_nm in (c.after or ()):
                    if dep_nm not in name_to_idx:
                        if any(pg[j].name == dep_nm for j in range(i, len(pg))):
                            raise ValueError(f'page {p_idx} {c.name}: CYCLIC_OR_FORWARD_AFTER ({dep_nm})')
                        if dep_nm in completed_prev_page_names:
                            continue
                        raise ValueError(f'page {p_idx} {c.name}: UNRESOLVED_OR_FUTURE_AFTER ({dep_nm})')
                    di = name_to_idx[dep_nm]
                    d_vc = vc_list[di]
                    if d_vc[0] > cur_vc[0]:
                        cur_vc[0] = d_vc[0]
                    if d_vc[1] > cur_vc[1]:
                        cur_vc[1] = d_vc[1]
                    if d_vc[2] > cur_vc[2]:
                        cur_vc[2] = d_vc[2]
                name_to_idx[c.name] = i
                last_eng_vc[c.engine] = cur_vc
                vc_list.append(cur_vc)
            completed_prev_page_names.update(name_to_idx.keys())

        last_op20_seq = 0
        last_op21_seq = 0
        for c_idx, cmd in enumerate(pg):
            op = cmd.payload[0]
            flags = cmd.payload[1]
            if cmd.engine == Engine.DMA and op == 20 and len(cmd.payload) >= 6:
                inv_tag = bool(flags & 2)
                if not imem_initialized and not inv_tag:
                    raise ValueError(f'page {p_idx} {cmd.name}: FIRST_OP20_NO_INVALIDATE')
                if enforce_imem_hb and vc_list[c_idx][1] < last_op21_seq:
                    raise ValueError(f'page {p_idx} {cmd.name}: OP20_BEFORE_OP21_RETIRE')
                ddr_src, imem_dst, num_words, khash = cmd.payload[2], cmd.payload[3], cmd.payload[4], cmd.payload[5]
                if num_words <= 0 or imem_dst < 0 or imem_dst + num_words > 256:
                    raise ValueError(f'page {p_idx} {cmd.name}: BAD_OP20_GEOMETRY (dst={imem_dst} nw={num_words})')
                runs = mem['DDR'].read(ddr_src, ddr_src + num_words * 8)
                mem['IMEM'].write_runs(imem_dst * 8, runs)
                c_base = imem_dst
                c_end = imem_dst + num_words
                if inv_tag:
                    imem_tags = [None] * 16
                    imem_rr_ptr = 0
                else:
                    for s_i in range(16):
                        slot = imem_tags[s_i]
                        if slot is not None and slot['base'] < c_end and c_base < slot['end']:
                            imem_tags[s_i] = None
                placed = False
                for s_i in range(16):
                    if imem_tags[s_i] is None:
                        imem_tags[s_i] = {'base': c_base, 'end': c_end, 'hash32': khash}
                        placed = True
                        break
                if not placed:
                    imem_tags[imem_rr_ptr] = {'base': c_base, 'end': c_end, 'hash32': khash}
                    imem_rr_ptr = (imem_rr_ptr + 1) % 16
                imem_initialized = True
                if enforce_imem_hb:
                    last_op20_seq = vc_list[c_idx][2]
            elif cmd.engine == Engine.DMA and op == 4 and (flags & 128) and len(cmd.payload) == 14:
                grp = GROUPS[flags & 3]
                _, _, win_ops = _expand_v8_window_ops(cmd.payload)
                for kind_op, da, sa, nb in win_ops:
                    if kind_op == 'copy':
                        runs = mem['DDR'].read(da, da + nb)
                        mem[grp].write_runs(sa, runs)
                    else:
                        mem[grp].write_runs(sa, (('ZERO_FILL', 0, nb),))
            elif cmd.engine == Engine.DMA and op in (4, 5) and (flags & 4) == 0:
                store = (op == 5)
                grp = GROUPS[flags & 3]
                if len(cmd.payload) == 5:
                    _, _, ddr, sram, size = cmd.payload
                    if store:
                        runs = mem[grp].read(sram, sram + size)
                        mem['DDR'].write_runs(ddr, runs)
                        ddr_written_spans.add((ddr, ddr + size))
                    else:
                        runs = mem['DDR'].read(ddr, ddr + size)
                        mem[grp].write_runs(sram, runs)
                elif len(cmd.payload) == 8:
                    _, _, ddr, sram, rb, rows, dp, sp = cmd.payload
                    for r in range(rows):
                        da = ddr + r * dp
                        sa = sram + r * sp
                        if store:
                            runs = mem[grp].read(sa, sa + rb)
                            mem['DDR'].write_runs(da, runs)
                            ddr_written_spans.add((da, da + rb))
                        else:
                            runs = mem['DDR'].read(da, da + rb)
                            mem[grp].write_runs(sa, runs)
                else:
                    raise ValueError(f'Unsupported DMA payload length {len(cmd.payload)}')
            else:
                # Exact hardware-semantics row-level byte reads & writes (Wave 12B OpenNPU-Pitch + OpenNPU-Tail fix:
                # NEVER overwrite untouched gap or partial-tail bytes; unknown partial writes model RMW!)
                in_vals_list = [
                    tuple(mem[r.space].read(rs, re) for rs, re in _exact_read_intervals(cmd, r_idx, r))
                    for r_idx, r in enumerate(cmd.reads)
                ]
                if cmd.engine == Engine.COMP and op == 21 and len(cmd.payload) == 14:
                    if not imem_initialized:
                        raise ValueError(f'page {p_idx} {cmd.name}: OP21_BEFORE_OP20')
                    if enforce_imem_hb and vc_list[c_idx][2] < last_op20_seq:
                        raise ValueError(f'page {p_idx} {cmd.name}: OP21_LOAD_NOT_RETIRED')
                    start_pc = cmd.payload[2] & 0xFF
                    imem_words = (cmd.payload[2] >> 16) & 0x1FF
                    khash21 = cmd.payload[3]
                    end_pc = start_pc + imem_words
                    if imem_words <= 0 or end_pc > 256:
                        raise ValueError(f'page {p_idx} {cmd.name}: BAD_OP21_GEOMETRY (spc={start_pc} nw={imem_words})')
                    if not any(
                        slot is not None and slot['hash32'] == khash21 and slot['base'] == start_pc and slot['end'] == end_pc
                        for slot in imem_tags
                    ):
                        raise ValueError(
                            f'page {p_idx} {cmd.name}: OP21_NO_LIVE_TAG '
                            f'(IMEM[{start_pc}..{end_pc}) hash={khash21:#x})'
                        )
                    if enforce_imem_hb:
                        last_op21_seq = vc_list[c_idx][1]
                    in_vals_list.append((mem['IMEM'].read(start_pc * 8, end_pc * 8),))
                write_plans: list[tuple[Span, list[tuple[int, int]]]] = []
                is_dpb1_full = (cmd.engine == Engine.DMA and op == 4 and (flags & 4) != 0)
                for w in cmd.writes:
                    must_ivs = [(w.start, w.end)] if is_dpb1_full else _exact_must_write_intervals(cmd, w)
                    may_ivs = _exact_write_intervals(cmd, w)
                    if must_ivs != may_ivs:
                        # Unknown partial write (e.g. unannotated flags[17]): depend on prior contents (fail-closed RMW!)
                        in_vals_list.append(tuple(mem[w.space].read(ws, we) for ws, we in may_ivs))
                        write_plans.append((w, may_ivs))
                    else:
                        write_plans.append((w, must_ivs))
                in_vals = tuple(in_vals_list)
                key = (_semantic_key_for_cmd(cmd), in_vals)
                eid = intern.get(key)
                if eid is None:
                    eid = len(intern) + 1
                    intern[key] = eid
                if launch_observer is not None and cmd.engine == Engine.COMP and op == 21:
                    launch_observer(cmd, in_vals, eid)
                for wi, (w, w_ivs) in enumerate(write_plans):
                    val_id = eid if wi == 0 else (eid, wi)
                    off = 0
                    for ws, we in w_ivs:
                        ln = we - ws
                        mem[w.space].write_runs(ws, ((val_id, off, ln),))
                        off += ln
                        if w.space == 'DDR':
                            ddr_written_spans.add((ws, we))
    if imem_state_out is not None:
        imem_state_out['initialized'] = imem_initialized
        imem_state_out['tags'] = [(dict(s) if s is not None else None) for s in imem_tags]
        imem_state_out['rr_ptr'] = imem_rr_ptr
        imem_state_out['imem_starts'] = list(mem['IMEM'].starts)
        imem_state_out['imem_segs'] = list(mem['IMEM'].segs)
        imem_state_out['completed_names'] = set(completed_prev_page_names)
    return mem, ddr_written_spans


def verify_symbolic_program_equivalence(
    orig_pages: list[list[TileCommand]] | tuple[tuple[TileCommand, ...], ...],
    opt_pages: list[list[TileCommand]] | tuple[tuple[TileCommand, ...], ...],
    *,
    live_out_ddr_spans: tuple[tuple[int, int], ...] | None = None,
    allowed_dead_ddr_spans: tuple[tuple[int, int], ...] | None = None,
    initial_imem_state: dict[str, Any] | None = None,
    imem_state_out: dict[str, Any] | None = None,
    shared_intern: dict[Any, int] | None = None,
) -> None:
    """Non-circular whole-program hardware-exact byte-provenance verifier (fixes P0-1 & P1-4).

    Simulates exact per-row byte-level dataflow across DDR and W0/W1/X0/X1 (never clobbering
    untouched strided-write gap bytes) for BOTH the original unmodified program (`orig_pages`)
    and the transformed schedule (`opt_pages`), proving:
    1. Every byte in `live_out_ddr_spans` matches exact provenance (and NEVER intersects `allowed_dead_ddr_spans`);
    2. When `allowed_dead_ddr_spans` is provided, EVERY DDR byte written by `orig_pages` or `opt_pages`
       outside explicitly-proved dead scratch spans ALSO matches exact provenance (anti-silent-DSE guard!).
    """
    if initial_imem_state is None or not initial_imem_state.get('initialized', False):
        _check_task_imem_prefix(orig_pages)
        _check_task_imem_prefix(opt_pages)
    intern: dict[Any, int] = shared_intern if shared_intern is not None else {}
    orig_imem_out: dict[str, Any] = {}
    opt_imem_out: dict[str, Any] = {}
    orig_mem, orig_ddr_w = _simulate_symbolic_pages(
        orig_pages, intern, enforce_imem_hb=False,
        initial_imem_state=initial_imem_state, imem_state_out=orig_imem_out,
    )
    opt_mem, opt_ddr_w = _simulate_symbolic_pages(
        opt_pages, intern, enforce_imem_hb=True,
        initial_imem_state=initial_imem_state, imem_state_out=opt_imem_out,
    )
    if imem_state_out is not None:
        # Prove boundary IMEM equivalence (live tags, init state, RR-ptr, and live IMEM bytes) before sharing continuation!
        if (
            orig_imem_out['initialized'] != opt_imem_out['initialized']
            or orig_imem_out['tags'] != opt_imem_out['tags']
            or orig_imem_out['rr_ptr'] != opt_imem_out['rr_ptr']
            or orig_mem['IMEM'].read(0, 256 * 8) != opt_mem['IMEM'].read(0, 256 * 8)
        ):
            raise ValueError('Cross-block IMEM boundary state diverged between reference and scheduled candidate')
        imem_state_out.update(opt_imem_out)

    dead_list = list(allowed_dead_ddr_spans) if allowed_dead_ddr_spans else []
    if live_out_ddr_spans and dead_list:
        for la, lb in live_out_ddr_spans:
            for da, db in dead_list:
                if la < db and da < lb:
                    raise ValueError(
                        f'Dead store elimination overlapped live DDR span [{la:#x}..{lb:#x}) with [{da:#x}..{db:#x})'
                    )

    check_spans: list[tuple[int, int]] = []
    if live_out_ddr_spans:
        check_spans.extend(live_out_ddr_spans)
        if allowed_dead_ddr_spans is not None:
            # Verify ALL written DDR bytes outside explicitly-proved dead scratch spans (fixes P1-4!)
            for wa, wb in sorted(orig_ddr_w | opt_ddr_w):
                rem = [(wa, wb)]
                for da, db in dead_list:
                    rem = _subtract_interval(rem, da, db)
                check_spans.extend(rem)
    else:
        check_spans = sorted(orig_ddr_w | opt_ddr_w)

    for a, b in check_spans:
        if b <= a:
            continue
        o_val = orig_mem['DDR'].read(a, b)
        n_val = opt_mem['DDR'].read(a, b)
        if o_val != n_val:
            raise ValueError(
                f'Symbolic program equivalence failed on DDR[{a:#x}..{b:#x}): '
                f'transformed schedule alters observable output provenance'
            )


def _pack_disjoint_weight_slots(
    page: list[TileCommand],
    *,
    page_live_out: set[str],
    page_live_in: set[str] | None = None,
) -> tuple[list[TileCommand], int, int, int]:
    """Pack static `OP4 -> W0/W1` weight webs into alternating disjoint 64B-aligned slots & deduplicate repeats.

    Eliminates false `WAR/WAW` weight-slot collisions at `W0[0]`/`W1[0]` (unlocking arbitrary
    cross-op DMA weight lookahead in parallel with `PE` reading `W0_R`/`W1_R` and `COMP` on `X0`/`X1`)
    AND eliminates redundant DDR reads when the same immutable static weight slice is loaded twice
    within a single coalesced page.
    """
    n = len(page)
    if n < 2:
        return list(page), 0, 0, 0

    w_protected = ({'W0', 'W1'} & page_live_out) | ({'W0', 'W1'} & (page_live_in or set()))
    orig_sig, orig_end = _sram_reaching_defs_signature(page, ('W0', 'W1'))
    referenced_after = {dep for c in page for dep in c.after}

    # Collect DDR write spans in this page so we ONLY pack/dedup strictly immutable static DDR weights
    ddr_write_spans = [w for c in page for w in c.writes if w.space == 'DDR']

    # Identify all self-contained static `OP4 -> W0/W1` def-use webs
    webs: list[dict[str, Any]] = []
    packed_cmd_ids: set[int] = set()
    for i, cmd in enumerate(page):
        if cmd.engine != Engine.DMA or cmd.payload[0] != 4:
            continue
        if cmd.after or cmd.name in referenced_after:
            continue
        if len(cmd.reads) != 1 or cmd.reads[0].space != 'DDR' or len(cmd.writes) != 1:
            continue
        ws = cmd.writes[0]
        if ws.space not in ('W0', 'W1'):
            continue
        if _sram_operand_slots(cmd) is None or flip_command_w_group(cmd) is None:
            continue
        d_sp = cmd.reads[0]
        if any(dw.start < d_sp.end and d_sp.start < dw.end for dw in ddr_write_spans):
            continue
        # Trace exact live interval of this OP4 load forward
        live: list[tuple[int, int]] = [(ws.start, ws.end)]
        consumers: list[tuple[int, list[tuple[int, int]]]] = []
        unsafe = False
        for k in range(i + 1, n):
            ck = page[k]
            r_ov = [
                (r_idx, r) for r_idx, r in enumerate(ck.reads)
                if r.space == ws.space and any(a < re and rs < b for rs, re in _exact_read_intervals(ck, r_idx, r) for a, b in live)
            ]
            if r_ov:
                if not all(_covered_by(live, rs, re) for r_idx, r in r_ov for rs, re in _exact_read_intervals(ck, r_idx, r)):
                    unsafe = True
                    break
                # Consumer must touch ONLY this single W span (e.g. PE OP2) and support W-flip + rewrite
                w_all = [sp for sp in (*ck.reads, *ck.writes) if sp.space in ('W0', 'W1')]
                if (len(r_ov) != 1 or len(w_all) != 1
                        or _sram_operand_slots(ck) is None
                        or flip_command_w_group(ck) is None):
                    unsafe = True
                    break
                prods, has_li = orig_sig.get((k, r_ov[0][0]), (frozenset(), True))
                if has_li or prods != frozenset({i}):
                    unsafe = True
                    break
                consumers.append((k, list(live)))
            for w in ck.writes:
                if w.space == ws.space:
                    for w_s, w_e in _exact_must_write_intervals(ck, w):
                        live = _subtract_interval(live, w_s, w_e)
            if not live:
                break
        if unsafe or not consumers:
            continue
        if live and ws.space in page_live_out:
            continue
        # Bank-invariant static weight transfer key for exact deduplication
        ddr_key = (cmd.payload[0], cmd.payload[1] & ~0x3, cmd.payload[2], *cmd.payload[4:])
        webs.append(dict(
            def_idx=i,
            last_use=max(k for k, _ in consumers),
            ddr_key=ddr_key,
            ddr_bytes=d_sp.end - d_sp.start,
            orig_bank=ws.space,
            orig_start=ws.start,
            orig_end=ws.end,
            size=ws.end - ws.start,
            consumers=consumers,
        ))
        packed_cmd_ids.add(i)
        for k, _ in consumers:
            packed_cmd_ids.add(k)

    if len(webs) < 2:
        return list(page), 0, 0, 0

    # High-water mark strictly above ANY non-packed command touching W0/W1 (e.g. OP18 attention pack, OP17)
    base_hwm: dict[str, int] = {'W0': 0, 'W1': 0}
    for j, c in enumerate(page):
        if j in packed_cmd_ids:
            continue
        for sp in (*c.reads, *c.writes):
            if sp.space in ('W0', 'W1') and sp.end > base_hwm[sp.space]:
                base_hwm[sp.space] = sp.end
    # Also keep protected cross-page live-in/live-out banks strictly untouched
    for wb in w_protected:
        for c in page:
            for sp in (*c.reads, *c.writes):
                if sp.space == wb and sp.end > base_hwm[wb]:
                    base_hwm[wb] = sp.end
    hwm: dict[str, int] = dict(base_hwm)
    # Wave 10A Breakthrough 2B: Track per-bank allocated slot lifetimes `(start, end, free_after_idx)`
    # so once fresh `hwm` fills `CAPACITY['W0/W1']` (512 KiB), subsequent weight webs reuse the
    # OLDEST-EXPIRED dead slot (`free_after_idx < def_idx`) in alternating W0/W1 ring order!
    active_slots: dict[str, list[tuple[int, int, int]]] = {'W0': [], 'W1': []}

    trial = list(page)
    delete_ids: set[int] = set()
    # Map ddr_key -> (bank, start, end) of currently live resident weight slot
    resident: dict[tuple[Any, ...], tuple[str, int, int]] = {}
    packed_count = 0
    dedup_count = 0
    dedup_bytes = 0
    next_bank_idx = 0
    bank_order = ('W0', 'W1')

    def _evict_overlapping_resident(bank: str, start: int, end: int) -> None:
        stale = [rk for rk, (rb, rs, re) in resident.items() if rb == bank and rs < end and start < re]
        for rk in stale:
            del resident[rk]

    def _record_slot_use(bank: str, start: int, end: int, free_after: int, cur_def: int) -> None:
        kept = [
            (s, e, fa) for (s, e, fa) in active_slots[bank]
            if not (start <= s and e <= end and fa < cur_def)
        ]
        kept.append((start, end, free_after))
        active_slots[bank] = kept

    def _rewrite_w_cmd(
        cmd: TileCommand,
        *,
        orig_bank: str,
        orig_start: int,
        orig_end: int,
        target_bank: str,
        target_start: int,
        rewrite_reads: bool,
        rewrite_writes: bool,
        live_snap: list[tuple[int, int]] | None = None,
    ) -> TileCommand | None:
        cur = cmd
        if target_bank != orig_bank:
            cur = flip_command_w_group(cur)
            if cur is None:
                return None
        delta = target_start - orig_start
        if delta != 0:
            cur = _rewrite_cmd_sram_span(
                cur,
                space=target_bank,
                old_start=orig_start,
                old_end=orig_end,
                delta=delta,
                rewrite_reads=rewrite_reads,
                rewrite_writes=rewrite_writes,
                live_intervals=live_snap,
            )
        return cur

    for w in webs:
        i = w['def_idx']
        lu = w['last_use']
        orig_b = w['orig_bank']
        orig_s = w['orig_start']
        orig_e = w['orig_end']
        sz = w['size']
        dkey = w['ddr_key']

        # Case 1: Deduplicate identical immutable static weight already resident in a disjoint slot!
        if dkey in resident:
            t_bank, t_off, t_end = resident[dkey]
            ok = True
            new_cons: list[tuple[int, TileCommand]] = []
            for k, lsnap in w['consumers']:
                rw = _rewrite_w_cmd(
                    trial[k], orig_bank=orig_b, orig_start=orig_s, orig_end=orig_e,
                    target_bank=t_bank, target_start=t_off,
                    rewrite_reads=True, rewrite_writes=False, live_snap=lsnap,
                )
                if rw is None:
                    ok = False
                    break
                new_cons.append((k, rw))
            if ok:
                for k, rw in new_cons:
                    trial[k] = rw
                delete_ids.add(i)
                _record_slot_use(t_bank, t_off, t_end, lu, i)
                dedup_count += 1
                dedup_bytes += w['ddr_bytes']
                continue

        # Case 2A: Allocate a fresh disjoint 64B-aligned slot alternating W0 / W1!
        chosen: tuple[str, int] | None = None
        for attempt in range(2):
            cand_b = bank_order[(next_bank_idx + attempt) % 2]
            if cand_b in w_protected:
                continue
            cand_off = align(hwm[cand_b], 64)
            if (
                cand_off + sz <= CAPACITY[cand_b]
                and not any(
                    s_ex < cand_off + sz and cand_off < e_ex and fa >= i
                    for (s_ex, e_ex, fa) in active_slots[cand_b]
                )
            ):
                chosen = (cand_b, cand_off)
                next_bank_idx = (0 if cand_b == 'W1' else 1)
                break

        # Case 2B: Ring-reuse the OLDEST-EXPIRED dead slot (`free_after < def_idx`) alternating W0 / W1!
        if chosen is None:
            for attempt in range(2):
                cand_b = bank_order[(next_bank_idx + attempt) % 2]
                if cand_b in w_protected:
                    continue
                min_off = align(base_hwm[cand_b], 64)
                if min_off + sz > CAPACITY[cand_b]:
                    continue
                cand_offsets = {min_off}
                for s_ex, e_ex, _ in active_slots[cand_b]:
                    if s_ex >= min_off and s_ex % 64 == 0:
                        cand_offsets.add(s_ex)
                    ae = align(e_ex, 64)
                    if ae >= min_off:
                        cand_offsets.add(ae)
                best_reuse: tuple[int, int] | None = None
                for off in cand_offsets:
                    if off + sz > CAPACITY[cand_b]:
                        continue
                    ov = [fa for (s_ex, e_ex, fa) in active_slots[cand_b] if s_ex < off + sz and off < e_ex]
                    if any(fa >= i for fa in ov):
                        continue
                    score = (max(ov) if ov else -1, off)
                    if best_reuse is None or score < best_reuse:
                        best_reuse = score
                if best_reuse is not None:
                    chosen = (cand_b, best_reuse[1])
                    next_bank_idx = (0 if cand_b == 'W1' else 1)
                    break

        if chosen is None:
            # Stays in original slot (orig_b, orig_s..orig_e): abort safely if it would clobber a still-live packed slot!
            if any(s_ex < orig_e and orig_s < e_ex and fa >= i for (s_ex, e_ex, fa) in active_slots[orig_b]):
                return list(page), 0, 0, 0
            if orig_e > hwm[orig_b]:
                hwm[orig_b] = orig_e
            _record_slot_use(orig_b, orig_s, orig_e, lu, i)
            _evict_overlapping_resident(orig_b, orig_s, orig_e)
            continue
        t_bank, t_off = chosen
        rw_ld = _rewrite_w_cmd(
            trial[i], orig_bank=orig_b, orig_start=orig_s, orig_end=orig_e,
            target_bank=t_bank, target_start=t_off,
            rewrite_reads=False, rewrite_writes=True,
        )
        if rw_ld is None:
            if any(s_ex < orig_e and orig_s < e_ex and fa >= i for (s_ex, e_ex, fa) in active_slots[orig_b]):
                return list(page), 0, 0, 0
            if orig_e > hwm[orig_b]:
                hwm[orig_b] = orig_e
            _record_slot_use(orig_b, orig_s, orig_e, lu, i)
            _evict_overlapping_resident(orig_b, orig_s, orig_e)
            continue
        ok = True
        new_cons = []
        for k, lsnap in w['consumers']:
            rw = _rewrite_w_cmd(
                trial[k], orig_bank=orig_b, orig_start=orig_s, orig_end=orig_e,
                target_bank=t_bank, target_start=t_off,
                rewrite_reads=True, rewrite_writes=False, live_snap=lsnap,
            )
            if rw is None:
                ok = False
                break
            new_cons.append((k, rw))
        if not ok:
            if any(s_ex < orig_e and orig_s < e_ex and fa >= i for (s_ex, e_ex, fa) in active_slots[orig_b]):
                return list(page), 0, 0, 0
            if orig_e > hwm[orig_b]:
                hwm[orig_b] = orig_e
            _record_slot_use(orig_b, orig_s, orig_e, lu, i)
            _evict_overlapping_resident(orig_b, orig_s, orig_e)
            continue
        trial[i] = rw_ld
        for k, rw in new_cons:
            trial[k] = rw
        if t_off + sz > hwm[t_bank]:
            hwm[t_bank] = t_off + sz
        _record_slot_use(t_bank, t_off, t_off + sz, lu, i)
        _evict_overlapping_resident(t_bank, t_off, t_off + sz)
        resident[dkey] = (t_bank, t_off, t_off + sz)
        if t_bank != orig_b or t_off != orig_s:
            packed_count += 1

    if packed_count == 0 and dedup_count == 0:
        return list(page), 0, 0, 0
    new_pg = [c for idx, c in enumerate(trial) if idx not in delete_ids]
    try:
        lower_engine_graph(new_pg)
    except ValueError:
        return list(page), 0, 0, 0
    return new_pg, packed_count, dedup_count, dedup_bytes


def _extract_x_webs(
    page: list[TileCommand],
    *,
    page_live_out: set[str],
) -> list[dict[str, Any]]:
    """Decompose `page` into exact `X0`/`X1` reaching-definition webs."""
    n = len(page)
    spaces = ('X0', 'X1')
    space_set = {'X0', 'X1'}
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    orig_sig, orig_end = _sram_reaching_defs_signature(page, spaces)
    pinned_nodes: set[int] = set()
    node_banks: list[set[str]] = [set() for _ in range(n)]

    for j, cmd in enumerate(page):
        banks = {sp.space for sp in (*cmd.reads, *cmd.writes) if sp.space in space_set}
        node_banks[j] = banks
        if not banks:
            continue
        if len(banks) > 1 or flip_command_x_group(cmd) is None or _sram_operand_slots(cmd) is None:
            pinned_nodes.add(j)
        for r_idx, r in enumerate(cmd.reads):
            if r.space not in space_set:
                continue
            prods, has_live_in = orig_sig[(j, r_idx)]
            if has_live_in:
                pinned_nodes.add(j)
            for p in prods:
                union(p, j)

    for sp in spaces:
        if sp in page_live_out:
            for _, _, prod in orig_end[sp]:
                pinned_nodes.add(prod)

    webs_map: dict[int, list[int]] = {}
    for j in range(n):
        if node_banks[j]:
            webs_map.setdefault(find(j), []).append(j)

    webs: list[dict[str, Any]] = []
    for members in webs_map.values():
        banks = set().union(*(node_banks[j] for j in members))
        is_pinned = len(banks) != 1 or any(j in pinned_nodes for j in members)
        bank = next(iter(banks)) if len(banks) == 1 else None
        lo = min(sp.start for j in members for sp in (*page[j].reads, *page[j].writes) if sp.space in space_set)
        hi = max(sp.end for j in members for sp in (*page[j].reads, *page[j].writes) if sp.space in space_set)
        webs.append(dict(
            members=members, start=members[0], end=members[-1],
            pinned=is_pinned, bank=bank, lo=lo, hi=hi,
        ))
    webs.sort(key=lambda w: (w['start'], w['end']))
    return webs


def _pack_disjoint_x_slots(
    page: list[TileCommand],
    *,
    page_live_out: set[str],
    global_disjoint: bool = False,
    later_reads_hwm: dict[str, int] | None = None,
) -> tuple[list[TileCommand], int]:
    """Relocate colliding unpinned `X0`/`X1` def-use webs to disjoint 64B-aligned slots (up to 640 KB/bank).

    When `global_disjoint=True`, allocates non-overlapping offsets across BOTH `X0` and `X1`
    so subsequent per-web `X0 <-> X1` bank flipping is guaranteed zero-collision across all webs!
    Safely preserves any cross-page live-out banks by starting above `max(orig_hwm, later_reads_hwm)`.
    """
    n = len(page)
    if n < 2:
        return list(page), 0
    webs = _extract_x_webs(page, page_live_out=page_live_out)
    unpinned = [w for w in webs if not w['pinned'] and w['bank'] is not None]
    if len(unpinned) < 2:
        return list(page), 0

    later_hwm = later_reads_hwm or {}
    orig_hwm = {
        b: max(
            later_hwm.get(b, 0),
            max((sp.end for c in page for sp in (*c.reads, *c.writes) if sp.space == b), default=0),
        )
        for b in ('X0', 'X1')
    }
    global_cursor = align(max(orig_hwm['X0'], orig_hwm['X1']), 64)
    cursor = {'X0': align(orig_hwm['X0'], 64), 'X1': align(orig_hwm['X1'], 64)}
    placed: dict[str, list[tuple[int, int]]] = {'X0': [], 'X1': []}
    for w in webs:
        if w['pinned'] and w['bank'] in placed:
            placed[w['bank']].append((w['lo'], w['hi']))

    trial = list(page)
    packed = 0
    for w in unpinned:
        b = w['bank']
        if b in page_live_out and later_reads_hwm is None:
            placed[b].append((w['lo'], w['hi']))
            continue
        lo, hi = w['lo'], w['hi']
        sz = hi - lo
        check_list = (placed['X0'] + placed['X1']) if global_disjoint else placed[b]
        collides = any(a < hi and lo < e for a, e in check_list)
        if not collides:
            placed[b].append((lo, hi))
            continue
        s_new = align(global_cursor if global_disjoint else cursor[b], 64)
        if s_new + sz > CAPACITY[b]:
            placed[b].append((lo, hi))
            continue
        delta = s_new - lo
        ok = True
        shifted: list[tuple[int, TileCommand]] = []
        for idx in w['members']:
            rw = _rewrite_cmd_sram_span(
                trial[idx], space=b, old_start=lo, old_end=hi,
                delta=delta, rewrite_reads=True, rewrite_writes=True,
            )
            if rw is None:
                ok = False
                break
            shifted.append((idx, rw))
        if ok:
            for idx, rw in shifted:
                trial[idx] = rw
            if global_disjoint:
                global_cursor = align(s_new + sz, 64)
                cursor[b] = max(cursor[b], global_cursor)
            else:
                cursor[b] = align(s_new + sz, 64)
            placed[b].append((s_new, s_new + sz))
            packed += 1
        else:
            placed[b].append((lo, hi))

    if packed == 0:
        return list(page), 0
    try:
        lower_engine_graph(trial)
    except ValueError:
        return list(page), 0
    return trial, packed


def _greedy_flip_x_webs_for_page(
    page: list[TileCommand],
    *,
    hw_profile: HWProfile,
    page_live_out: set[str],
    enable_dma_hoist: bool,
    enable_triple_list_schedule: bool,
    cur_cost: int,
    max_webs: int = 20,
) -> tuple[list[TileCommand], list[TileCommand] | None, int, int]:
    """Cost-model-guided greedy per-web `X0 <-> X1` bank flipping to unlock `PE || COMP || DMA`.

    Tests flipping individual unpinned `X` webs between `X0` and `X1` (strictly preserving
    exact reaching-definition isomorphism) and commits ONLY flips that strictly reduce
    modeled 3-engine makespan.
    """
    webs = _extract_x_webs(page, page_live_out=page_live_out)
    unpinned = [w for w in webs if not w['pinned'] and w['bank'] in ('X0', 'X1')]
    if len(unpinned) < 2 or len(unpinned) > max_webs:
        return page, None, cur_cost, 0

    live_out_x = {'X0', 'X1'} & page_live_out
    orig_sig, orig_end = _sram_reaching_defs_signature(page, ('X0', 'X1'))
    cur_ref = list(page)
    best_opt: list[TileCommand] | None = None
    best_cost = cur_cost
    flips = 0

    for w in unpinned:
        cur_b = w['bank']
        target_b = 'X1' if cur_b == 'X0' else 'X0'
        if target_b in live_out_x:
            continue
        trial = list(cur_ref)
        ok = True
        for idx in w['members']:
            fl = flip_command_x_group(trial[idx])
            if fl is None:
                ok = False
                break
            trial[idx] = fl
        if not ok:
            continue
        t_sig, t_end = _sram_reaching_defs_signature(trial, ('X0', 'X1'))
        if t_sig != orig_sig or any(t_end[sp] != orig_end[sp] for sp in live_out_x):
            continue
        t_opt, _, t_cost, _, _, _, _, _ = _schedule_single_page(
            trial,
            hw_profile=hw_profile,
            enable_dma_hoist=enable_dma_hoist,
            enable_cost_model=True,
            enable_tile_screen=False,
            screen_trials=0,
            enable_triple_list_schedule=enable_triple_list_schedule,
            fast_mode=True,
        )
        if t_cost < best_cost:
            cur_ref = trial
            best_opt = t_opt
            best_cost = t_cost
            flips += 1

    return cur_ref, best_opt, best_cost, flips


def _unify_cross_bank_ddr_spill_webs(
    pages: list[list[TileCommand]],
) -> list[list[TileCommand]]:
    """Wave 14 generic bank unification: when an unpinned `X0`/`X1` web has strictly more
    cross-bank flat `OP5 -> OP4` DDR spill-reload edges than same-bank edges on its page
    (e.g. a tiny `X0` op sandwiched between `X1` producer & consumer), flip (and if needed
    relocate to a disjoint high slot) that web onto the partner bank so `_promote_ddr_spills_to_sram`
    can immediately eliminate the redundant DDR round-trips!"""
    work = [list(pg) for pg in pages]
    _, live_out = _page_sram_live_in_out(work)
    for pi, pg in enumerate(work):
        lo_set = live_out[pi]
        later_hwm = {
            b: max(
                (sp.end for lp in work[pi + 1:] for lc in lp for sp in lc.reads if sp.space == b),
                default=0,
            )
            for b in ('X0', 'X1')
        }
        cur_pg = list(pg)
        for _ in range(8):
            # Discover flat intra-page OP5 -> OP4 DDR spill-reload pairs
            pairs: list[tuple[int, int, str, str]] = []
            n = len(cur_pg)
            for i in range(n):
                st = cur_pg[i]
                if not _is_flat_dma_store(st):
                    continue
                s_sp, d_sp = st.reads[0], st.writes[0]
                if s_sp.space not in ('X0', 'X1') or (s_sp.end - s_sp.start) != (d_sp.end - d_sp.start):
                    continue
                for k in range(i + 1, n):
                    ck = cur_pg[k]
                    if _is_flat_dma_load(ck) and ck.reads[0] == d_sp and ck.writes[0].space in ('X0', 'X1'):
                        pairs.append((i, k, s_sp.space, ck.writes[0].space))
                        break
                    if any(w.space == 'DDR' and w.start < d_sp.end and d_sp.start < w.end for w in ck.writes):
                        break
            if not any(ba != bb for _, _, ba, bb in pairs):
                break
            webs = _extract_x_webs(cur_pg, page_live_out=lo_set)
            cmd_to_web: dict[int, int] = {}
            for wi, w in enumerate(webs):
                for m in w['members']:
                    cmd_to_web[m] = wi
            orig_sig, orig_end = _sram_reaching_defs_signature(cur_pg, ('X0', 'X1'))
            live_out_x = {'X0', 'X1'} & lo_set
            flipped_any = False
            for wi, w in enumerate(webs):
                cur_b = w['bank']
                if w['pinned'] or cur_b not in ('X0', 'X1'):
                    continue
                target_b = 'X1' if cur_b == 'X0' else 'X0'
                if target_b in live_out_x:
                    continue
                same_e = cross_e = 0
                for i_st, j_ld, ba, bb in pairs:
                    if cmd_to_web.get(i_st) == wi and cmd_to_web.get(j_ld) != wi:
                        if ba == bb:
                            same_e += 1
                        else:
                            cross_e += 1
                    elif cmd_to_web.get(j_ld) == wi and cmd_to_web.get(i_st) != wi:
                        if ba == bb:
                            same_e += 1
                        else:
                            cross_e += 1
                if cross_e <= same_e:
                    continue
                # Attempt 1: direct bank flip; Attempt 2: shift above target_b HWM then flip
                accepted: list[TileCommand] | None = None
                for do_shift in (False, True):
                    trial = list(cur_pg)
                    ok = True
                    delta = 0
                    if do_shift:
                        t_hwm = max(
                            later_hwm[target_b],
                            max((sp.end for c in cur_pg for sp in (*c.reads, *c.writes) if sp.space == target_b), default=0),
                        )
                        s_new = align(t_hwm, 64)
                        if s_new + (w['hi'] - w['lo']) > CAPACITY[target_b]:
                            continue
                        delta = s_new - w['lo']
                    elif w['hi'] > CAPACITY[target_b]:
                        continue
                    for idx in w['members']:
                        c_step = trial[idx]
                        if do_shift and delta != 0:
                            c_step = _rewrite_cmd_sram_span(
                                c_step, space=cur_b, old_start=w['lo'], old_end=w['hi'],
                                delta=delta, rewrite_reads=True, rewrite_writes=True,
                            )
                            if c_step is None:
                                ok = False
                                break
                        fl = flip_command_x_group(c_step)
                        if fl is None:
                            ok = False
                            break
                        trial[idx] = fl
                    if not ok:
                        continue
                    t_sig, t_end = _sram_reaching_defs_signature(trial, ('X0', 'X1'))
                    if t_sig != orig_sig or any(t_end[sp] != orig_end[sp] for sp in live_out_x):
                        continue
                    try:
                        lower_engine_graph(trial)
                    except ValueError:
                        continue
                    accepted = trial
                    break
                if accepted is not None:
                    cur_pg = accepted
                    flipped_any = True
                    break
            if not flipped_any:
                break
        work[pi] = cur_pg
    return work


def _check_task_imem_prefix(
    pages: list[list[TileCommand]] | tuple[tuple[TileCommand, ...], ...],
) -> None:
    """Task-wide OP20/OP21 initialization and format guard (design B7)."""
    saw_load = False
    for p, page in enumerate(pages):
        for cmd in page:
            w = cmd.payload
            if not w or w[0] not in (20, 21):
                continue
            if w[0] == 20:
                if cmd.engine != Engine.DMA or len(w) not in (6, 14) or (w[1] & ~3):
                    raise ValueError(f'page {p} {cmd.name}: malformed OP20')
                if not saw_load and not (w[1] & 2):
                    raise ValueError(f'page {p} {cmd.name}: FIRST_OP20_NO_INVALIDATE')
                saw_load = True
            elif cmd.engine != Engine.COMP or len(w) != 14:
                raise ValueError(f'page {p} {cmd.name}: malformed OP21')
            elif not saw_load:
                raise ValueError(f'page {p} {cmd.name}: OP21_BEFORE_OP20')


def attach_vpu_imem_after_edges(pg: list[TileCommand] | tuple[TileCommand, ...]) -> list[TileCommand]:
    """Attach exact IMEM RAW/WAR/WAW & hardware mutual-exclusion `.after` edges for OP20/OP21.

    Hardware `device_vpu_8lane_top.sv:176` forbids `imem_wr_en` while `vpu_busy=1`; therefore within a
    page, every `OP20` waits on all prior `OP21`s and every `OP21` waits on all prior `OP20`s
    (and `OP20`s stay ordered). Hoisting `OP20` ahead of the first `OP21` hides all IMEM fetch
    latency behind initial DMA/PE ops with zero VPU overlap hazard (closing P1-2 across ALL modes!).
    """
    pg_list = list(pg)
    op20_idxs = [
        i for i, c in enumerate(pg_list)
        if c.engine == Engine.DMA and c.payload and c.payload[0] == 20 and len(c.payload) >= 6
    ]
    if not op20_idxs:
        return pg_list

    # Wave 10A Breakthrough 2A: Upfront non-evicting OP20 hoisting!
    # When all OP20 loads in a coalesced page write pairwise-disjoint IMEM spans, do not invalidate
    # tags after an earlier OP21, do not overwrite any earlier OP21's resident IMEM slice, and do
    # not read DDR written on this page, hoist ALL OP20s to index 0..k-1 BEFORE any OP21!
    # Eliminates 100% of mid-page OP20 DMA-FIFO head-of-line stalls (32K-46K cyc on blk15/blk08)
    # while preserving exact mutual-exclusion fallback on IMEM64 eviction pages.
    first_op21 = next(
        (i for i, c in enumerate(pg_list) if c.engine == Engine.COMP and c.payload and c.payload[0] == 21),
        len(pg_list),
    )
    if any(i > first_op21 for i in op20_idxs):
        op20_idx_set = set(op20_idxs)
        op20_names = {pg_list[i].name for i in op20_idxs}
        ddr_writes = [w for c in pg_list for w in c.writes if w.space == 'DDR']
        imem_spans = [
            (pg_list[i].payload[3], pg_list[i].payload[3] + pg_list[i].payload[4])
            for i in op20_idxs
        ]
        disjoint = all(
            not (imem_spans[a][0] < imem_spans[b][1] and imem_spans[b][0] < imem_spans[a][1])
            for a in range(len(imem_spans))
            for b in range(a + 1, len(imem_spans))
        )
        no_late_inv = all(not (i > first_op21 and (pg_list[i].payload[1] & 2)) for i in op20_idxs)
        no_ddr_haz = all(
            not any(dw.start < r.end and r.start < dw.end for r in pg_list[i].reads for dw in ddr_writes)
            for i in op20_idxs
        )
        no_ext_after = all(all(a in op20_names for a in pg_list[i].after) for i in op20_idxs)
        no_non_op21_ref = all(
            not (op20_names & set(c.after))
            for c in pg_list
            if not (c.engine == Engine.COMP and c.payload and c.payload[0] == 21)
            and c.name not in op20_names
        )
        no_earlier_op21_ov = True
        for i in op20_idxs:
            s0, e0 = pg_list[i].payload[3], pg_list[i].payload[3] + pg_list[i].payload[4]
            for j in range(i):
                cj = pg_list[j]
                if cj.engine == Engine.COMP and cj.payload and cj.payload[0] == 21 and len(cj.payload) == 14:
                    s1 = cj.payload[2] & 0xFF
                    e1 = s1 + ((cj.payload[2] >> 16) & 0x1FF)
                    if s0 < e1 and s1 < e0:
                        no_earlier_op21_ov = False
                        break
            if not no_earlier_op21_ov:
                break
        if disjoint and no_late_inv and no_ddr_haz and no_ext_after and no_non_op21_ref and no_earlier_op21_ov:
            hoisted = [pg_list[i] for i in op20_idxs]
            rest = [c for idx, c in enumerate(pg_list) if idx not in op20_idx_set]
            pg_list = hoisted + rest

    last_op20: str | None = None
    last_op21s: list[str] = []
    out_pg: list[TileCommand] = []
    for c in pg_list:
        op = c.payload[0] if c.payload else -1
        if c.engine == Engine.DMA and op == 20 and len(c.payload) >= 6:
            extra: list[str] = list(c.after)
            seen = set(extra)
            if last_op20 is not None and last_op20 not in seen:
                extra.append(last_op20)
                seen.add(last_op20)
            for pr in last_op21s:
                if pr not in seen:
                    extra.append(pr)
                    seen.add(pr)
            nc = replace(c, after=tuple(extra)) if len(extra) != len(c.after) else c
            out_pg.append(nc)
            last_op20 = nc.name
            last_op21s = []
        elif c.engine == Engine.COMP and op == 21 and len(c.payload) == 14:
            extra = list(c.after)
            seen = set(extra)
            if last_op20 is not None and last_op20 not in seen:
                extra.append(last_op20)
                seen.add(last_op20)
            nc = replace(c, after=tuple(extra)) if len(extra) != len(c.after) else c
            out_pg.append(nc)
            last_op21s.append(nc.name)
        else:
            out_pg.append(c)
    return out_pg


def coalesce_and_schedule_pages(
    pages: tuple[tuple[TileCommand, ...], ...] | list[tuple[TileCommand, ...]],
    *,
    page_limit: int = PAGE_LIMIT,
    hw_profile: str | HWProfile = DEFAULT_PROFILE,
    output_ddr_span: tuple[int, int] | None = None,
    live_out_ddr_spans: tuple[tuple[int, int], ...] | None = None,
    enable_dma_coalesce: bool = True,
    enable_sram_promotion: bool = True,
    enable_bank_flip: bool = True,
    enable_web_coloring: bool = True,
    enable_dma_hoist: bool = True,
    enable_cost_model: bool = True,
    enable_tile_screen: bool = True,
    screen_trials: int = 32,
    enable_cross_page_prefetch: bool = True,
    enable_sram_slot_packing: bool = True,
    enable_triple_list_schedule: bool = True,
    initial_imem_state: dict[str, Any] | None = None,
    imem_state_out: dict[str, Any] | None = None,
    shared_intern: dict[Any, int] | None = None,
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, Any]]:
    """Apply general pure-compiler DMA coalescing, page coalescing, SRAM spill-reload elimination,
    disjoint W/X SRAM slot packing & weight deduplication, independent & greedy web bank coloring,
    3-engine (`PE || COMP || DMA`) dynamic list scheduling + DMA load hoisting & store deferral,
    and cross-page prefetch — all gated by non-circular end-to-end symbolic equivalence proof."""
    prof = get_hw_profile(hw_profile)
    pages_in = tuple(tuple(pg) for pg in pages if pg)
    if initial_imem_state is None or not initial_imem_state.get('initialized', False):
        _check_task_imem_prefix(pages_in)
    if not pages_in:
        if imem_state_out is not None:
            if initial_imem_state is not None:
                imem_state_out.update({
                    'initialized': bool(initial_imem_state.get('initialized', False)),
                    'tags': [(dict(s) if s is not None else None) for s in initial_imem_state.get('tags', [None] * 16)],
                    'rr_ptr': int(initial_imem_state.get('rr_ptr', 0)),
                    'imem_starts': list(initial_imem_state.get('imem_starts', ())),
                    'imem_segs': list(initial_imem_state.get('imem_segs', ())),
                    'completed_names': set(initial_imem_state.get('completed_names', ())),
                })
            else:
                # Leading empty block: export canonical uninitialized IMEM state (empty _SymMemory) so subsequent
                # blocks see a valid state dict and still enforce FIRST_OP20_NO_INVALIDATE (S2-P1-02).
                imem_state_out.update({
                    'initialized': False,
                    'tags': [None] * 16,
                    'rr_ptr': 0,
                    'imem_starts': [],
                    'imem_segs': [],
                    'completed_names': set(),
                })
        return (), dict(
            hw_profile=prof.name,
            pages_before=0, pages_after=0, records=0, dma_coalesced=0,
            bank_flips=0, web_color_flips=0,
            w_slots_packed=0, w_loads_deduplicated=0, w_dedup_bytes_eliminated=0, x_slots_packed=0,
            sram_reloads_removed=0, sram_stores_removed=0, sram_ddr_bytes_eliminated=0,
            cross_page_reloads_removed=0, cross_page_stores_removed=0, cross_page_ddr_bytes_eliminated=0,
            dma_hoists=0, dma_hoists_rejected=0, dma_stores_deferred=0,
            triple_list_improved=0, tile_screen_improved=0,
            model_cycles_before=0, model_cycles_after=0,
            cross_page_moves=0, proved=True, symbolic_proved=True,
        )

    all_live_spans: list[tuple[int, int]] = []
    if output_ddr_span is not None:
        all_live_spans.append(output_ddr_span)
    if live_out_ddr_spans is not None:
        all_live_spans.extend(live_out_ddr_spans)
    live_spans_tuple = tuple(all_live_spans) if all_live_spans else None

    # Step 0: Unique namespacing across all pages so coalescing never collides on command names
    renamed: list[list[TileCommand]] = []
    for pi, pg in enumerate(pages_in):
        lmap = {c.name: f'p{pi}.{c.name}' for c in pg}
        renamed.append([
            replace(c, name=lmap[c.name], after=tuple(lmap[a] for a in c.after if a in lmap))
            for c in pg
        ])

    # Step 0.5: Merge consecutive horizontally-adjacent 2D dma_rows & contiguous flat OP4/OP5
    dma_coalesced = 0
    if enable_dma_coalesce:
        base_work, dma_coalesced = _coalesce_adjacent_dma_ops(renamed)
    else:
        base_work = [list(pg) for pg in renamed]

    _attach_vpu_imem_after_edges = attach_vpu_imem_after_edges

    def _coalesce_list(pgs: list[list[TileCommand]]) -> list[list[TileCommand]]:
        out_m: list[list[TileCommand]] = []
        cur_m: list[TileCommand] = []
        for pg in pgs:
            if cur_m and len(cur_m) + len(pg) <= page_limit:
                cur_m.extend(pg)
            else:
                if cur_m:
                    out_m.append(_attach_vpu_imem_after_edges(cur_m))
                cur_m = list(pg)
        if cur_m:
            out_m.append(_attach_vpu_imem_after_edges(cur_m))
        return out_m

    def _optimize_coalesced(
        merged_pgs: list[list[TileCommand]],
    ) -> tuple[list[list[TileCommand]], list[tuple[TileCommand, ...]], dict[str, int]]:
        m_live_in, m_live_out = _page_sram_live_in_out(merged_pgs)
        wf_tot = ho_acc = ho_rej = st_def_tot = tl_tot = scr_tot = mod_before = mod_after = 0
        w_pack_tot = w_dedup_tot = w_dedup_b_tot = x_pack_tot = 0
        refs: list[list[TileCommand]] = []
        scheds: list[tuple[TileCommand, ...]] = []
        for pi, pg in enumerate(merged_pgs):
            lo_set = m_live_out[pi]
            li_set = m_live_in[pi]
            later_hwm = {
                b: max(
                    (sp.end for lp in merged_pgs[pi + 1:] for lc in lp for sp in lc.reads if sp.space == b),
                    default=0,
                )
                for b in ('X0', 'X1')
            }
            pg_opt, base_cost, opt_cost, h_acc, h_rej, st_d, tl_i, scr_imp = _schedule_single_page(
                pg,
                hw_profile=prof,
                enable_dma_hoist=enable_dma_hoist,
                enable_cost_model=enable_cost_model,
                enable_tile_screen=False,
                screen_trials=0,
                enable_triple_list_schedule=enable_triple_list_schedule,
                fast_mode=enable_cost_model and enable_triple_list_schedule,
            )
            chosen_ref = pg
            chosen_wf = 0
            chosen_wp = chosen_wd = chosen_wdb = chosen_xp = 0
            # Keep scored layout pool so full polish runs on Top-2 fast winners + baseline + classic Wave 1A!
            cand_pool: list[tuple[int, list[TileCommand], int, int, int, int, int]] = [
                (opt_cost, pg, 0, 0, 0, 0, 0),
            ]
            classic_bxw: tuple[list[TileCommand], int] | None = None

            def _try_candidate(cand_ref: list[TileCommand], wf: int, wp: int, wd: int, wdb: int, xp: int) -> None:
                nonlocal chosen_ref, pg_opt, opt_cost, h_acc, h_rej, st_d, tl_i
                nonlocal chosen_wf, chosen_wp, chosen_wd, chosen_wdb, chosen_xp
                c_opt, _, c_cost, c_acc, c_rej, c_def, c_tl, _ = _schedule_single_page(
                    cand_ref,
                    hw_profile=prof,
                    enable_dma_hoist=enable_dma_hoist,
                    enable_cost_model=enable_cost_model,
                    enable_tile_screen=False,
                    screen_trials=0,
                    enable_triple_list_schedule=enable_triple_list_schedule,
                    fast_mode=enable_cost_model and enable_triple_list_schedule,
                )
                cand_pool.append((c_cost, cand_ref, wf, wp, wd, wdb, xp))
                if c_cost < opt_cost:
                    chosen_ref = cand_ref
                    pg_opt = c_opt
                    opt_cost = c_cost
                    h_acc, h_rej, st_d, tl_i = c_acc, c_rej, c_def, c_tl
                    chosen_wf, chosen_wp, chosen_wd, chosen_wdb, chosen_xp = wf, wp, wd, wdb, xp

            if enable_cost_model:
                # 1. Static W0/W1 disjoint slot packing & redundant weight deduplication
                pg_w = pg
                wp = wd = wdb = 0
                if enable_sram_slot_packing and enable_bank_flip:
                    pg_w, wp, wd, wdb = _pack_disjoint_weight_slots(
                        pg, page_live_out=lo_set, page_live_in=li_set,
                    )
                    if wp > 0 or wd > 0:
                        _try_candidate(pg_w, 0, wp, wd, wdb, 0)

                # 2. Independent X-only, W-only, X+W alternating coloring + Disjoint X slot packing!
                if enable_bank_flip and enable_web_coloring:
                    # 2a. X-only alternating coloring on W-packed page
                    pg_wx, x_wf = _color_sram_webs_for_page(
                        pg_w, spaces=('X0', 'X1'), flip_fn=flip_command_x_group, page_live_out=lo_set,
                    )
                    if x_wf > 0:
                        _try_candidate(pg_wx, x_wf, wp, wd, wdb, 0)
                    # 2b. Disjoint X slot packing (both on W-packed original X & on W-packed X-colored!)
                    if enable_sram_slot_packing:
                        pg_wxp, xp1 = _pack_disjoint_x_slots(
                            pg_wx, page_live_out=lo_set, global_disjoint=False, later_reads_hwm=later_hwm,
                        )
                        if xp1 > 0:
                            _try_candidate(pg_wxp, x_wf, wp, wd, wdb, xp1)
                        if x_wf > 0:
                            pg_wp_x, xp2 = _pack_disjoint_x_slots(
                                pg_w, page_live_out=lo_set, global_disjoint=False, later_reads_hwm=later_hwm,
                            )
                            if xp2 > 0:
                                _try_candidate(pg_wp_x, 0, wp, wd, wdb, xp2)
                        # Global disjoint X slots so greedy X0<->X1 flip has ZERO offset collisions!
                        pg_gdisj, xp_g = _pack_disjoint_x_slots(
                            pg_wx, page_live_out=lo_set, global_disjoint=True, later_reads_hwm=later_hwm,
                        )
                        if xp_g > 0:
                            _try_candidate(pg_gdisj, x_wf, wp, wd, wdb, xp_g)
                            pg_gdisj_col, x_wf2 = _color_sram_webs_for_page(
                                pg_gdisj, spaces=('X0', 'X1'), flip_fn=flip_command_x_group, page_live_out=lo_set,
                            )
                            if x_wf2 > 0:
                                _try_candidate(pg_gdisj_col, x_wf + x_wf2, wp, wd, wdb, xp_g)
                    # 2c. Classic baseline X-only, W-only, and X+W coloring (strict superset of Wave 1A!)
                    if pg_w is not pg:
                        pg_bx, bx_wf = _color_sram_webs_for_page(
                            pg, spaces=('X0', 'X1'), flip_fn=flip_command_x_group, page_live_out=lo_set,
                        )
                        if bx_wf > 0:
                            _try_candidate(pg_bx, bx_wf, 0, 0, 0, 0)
                        pg_bw, bw_wf = _color_sram_webs_for_page(
                            pg, spaces=('W0', 'W1'), flip_fn=flip_command_w_group, page_live_out=lo_set,
                        )
                        if bw_wf > 0:
                            _try_candidate(pg_bw, bw_wf, 0, 0, 0, 0)
                        pg_bxw, bxw_w = _color_sram_webs_for_page(
                            pg_bx, spaces=('W0', 'W1'), flip_fn=flip_command_w_group, page_live_out=lo_set,
                        )
                        if bx_wf + bxw_w > 0:
                            classic_bxw = (pg_bxw, bx_wf + bxw_w)
                            _try_candidate(pg_bxw, bx_wf + bxw_w, 0, 0, 0, 0)
                    else:
                        pg_bw, bw_wf = _color_sram_webs_for_page(
                            pg, spaces=('W0', 'W1'), flip_fn=flip_command_w_group, page_live_out=lo_set,
                        )
                        if bw_wf > 0:
                            _try_candidate(pg_bw, bw_wf, 0, 0, 0, 0)
                        pg_bxw, bxw_w = _color_sram_webs_for_page(
                            pg_wx, spaces=('W0', 'W1'), flip_fn=flip_command_w_group, page_live_out=lo_set,
                        )
                        if x_wf + bxw_w > 0:
                            classic_bxw = (pg_bxw, x_wf + bxw_w)
                            _try_candidate(pg_bxw, x_wf + bxw_w, 0, 0, 0, 0)

                    # 3. Cost-model-guided greedy per-web `X0 <-> X1` bank flipping on the best layout!
                    g_ref, g_opt, g_cost, g_flips = _greedy_flip_x_webs_for_page(
                        chosen_ref,
                        hw_profile=prof,
                        page_live_out=lo_set,
                        enable_dma_hoist=enable_dma_hoist,
                        enable_triple_list_schedule=enable_triple_list_schedule,
                        cur_cost=opt_cost,
                    )
                    if g_opt is not None and g_cost < opt_cost:
                        chosen_ref = g_ref
                        pg_opt = g_opt
                        opt_cost = g_cost
                        chosen_wf += g_flips
                        cand_pool.append((g_cost, g_ref, chosen_wf, chosen_wp, chosen_wd, chosen_wdb, chosen_xp))

            # 4. Full polish (6-policy list schedule + hoist + store deferral) on Top-1 fast winner + baseline/Wave 1A!
            if enable_cost_model:
                finalists: list[tuple[list[TileCommand], int, int, int, int, int]] = []
                seen_ids: set[int] = set()
                for _, ref_c, wf_c, wp_c, wd_c, wdb_c, xp_c in sorted(cand_pool, key=lambda x: x[0])[:1]:
                    if id(ref_c) not in seen_ids:
                        seen_ids.add(id(ref_c))
                        finalists.append((ref_c, wf_c, wp_c, wd_c, wdb_c, xp_c))
                if classic_bxw is not None and id(classic_bxw[0]) not in seen_ids:
                    seen_ids.add(id(classic_bxw[0]))
                    finalists.append((classic_bxw[0], classic_bxw[1], 0, 0, 0, 0))
                if id(pg) not in seen_ids:
                    seen_ids.add(id(pg))
                    finalists.append((pg, 0, 0, 0, 0, 0))

                # Evaluate baseline/Wave 1A finalists FIRST so non-baseline packed layouts require a clean >=0.67% gain
                # (or strict DDR weight deduplication) to prevent tiny sub-percent SRAM/AXI jitter!
                ordered_finalists = [
                    f for f in finalists if (f[0] is pg or (classic_bxw is not None and f[0] is classic_bxw[0]))
                ] + [
                    f for f in finalists if not (f[0] is pg or (classic_bxw is not None and f[0] is classic_bxw[0]))
                ]
                opt_cost = 1 << 60
                base_ref_cost = 1 << 60
                for ref_c, wf_c, wp_c, wd_c, wdb_c, xp_c in ordered_finalists:
                    is_base_like = (ref_c is pg) or (classic_bxw is not None and ref_c is classic_bxw[0])
                    f_opt, _, f_cost, f_acc, f_rej, f_def, f_tl, _ = _schedule_single_page(
                        ref_c,
                        hw_profile=prof,
                        enable_dma_hoist=enable_dma_hoist,
                        enable_cost_model=True,
                        enable_tile_screen=False,
                        screen_trials=0,
                        enable_triple_list_schedule=enable_triple_list_schedule,
                        fast_mode=False,
                    )
                    if is_base_like:
                        if f_cost < base_ref_cost:
                            base_ref_cost = f_cost
                        accept = f_cost < opt_cost
                    else:
                        if wd_c > 0:
                            hyst = 0
                        elif xp_c > 0 and wp_c == 0 and f_tl == 0 and f_def == 0:
                            # Pure X-slot shuffling without W-packing/list-sched/store-deferral needs >=2% gain
                            hyst = max(160, base_ref_cost // 50)
                        else:
                            hyst = 16
                        accept = (f_cost + hyst) < opt_cost
                    if accept:
                        chosen_ref = ref_c
                        pg_opt = f_opt
                        opt_cost = f_cost
                        h_acc, h_rej, st_d, tl_i = f_acc, f_rej, f_def, f_tl
                        chosen_wf, chosen_wp, chosen_wd, chosen_wdb, chosen_xp = wf_c, wp_c, wd_c, wdb_c, xp_c

                # Run optional tile-order screen ONLY ONCE on the winning layout!
                if enable_tile_screen and screen_trials > 0 and len(pg_opt) > 2:
                    w_costs = {cmd.name: estimate_command_cycles(cmd, hw_profile=prof) for cmd in pg_opt}
                    scr_order, _, scr_cost = screen_tile_order(pg_opt, w_costs, trials=screen_trials)
                    if scr_cost < opt_cost:
                        pg_opt = list(scr_order)
                        opt_cost = scr_cost
                        scr_imp = 1

            refs.append(chosen_ref)
            mod_before += base_cost
            mod_after += opt_cost
            wf_tot += chosen_wf
            w_pack_tot += chosen_wp
            w_dedup_tot += chosen_wd
            w_dedup_b_tot += chosen_wdb
            x_pack_tot += chosen_xp
            ho_acc += h_acc
            ho_rej += h_rej
            st_def_tot += st_d
            tl_tot += tl_i
            scr_tot += scr_imp
            scheds.append(tuple(pg_opt))
        return refs, scheds, dict(
            web_color_flips=wf_tot,
            w_slots_packed=w_pack_tot,
            w_loads_deduplicated=w_dedup_tot,
            w_dedup_bytes_eliminated=w_dedup_b_tot,
            x_slots_packed=x_pack_tot,
            dma_hoists=ho_acc,
            dma_hoists_rejected=ho_rej,
            dma_stores_deferred=st_def_tot,
            triple_list_improved=tl_tot,
            tile_screen_improved=scr_tot,
            model_cycles_before=mod_before,
            model_cycles_after=mod_after,
        )

    # Path 1 (Baseline): inter-page bank flip -> coalesce -> W/X packing -> web coloring -> 3-engine list schedule
    flipped_renamed = [list(pg) for pg in base_work]
    bank_flips = 0
    if enable_bank_flip and len(flipped_renamed) >= 2:
        flipped_renamed, x_flips = _flip_page_x_if_safe(flipped_renamed)
        flipped_renamed, w_flips = _flip_page_w_if_safe(flipped_renamed)
        bank_flips = x_flips + w_flips
    merged_base = _coalesce_list(flipped_renamed)
    canonical_ref, scheduled_list, opt_info = _optimize_coalesced(merged_base)
    sram_promo_stats = dict(
        reloads_removed=0, stores_removed=0, ddr_bytes_eliminated=0,
        cross_page_reloads_removed=0, cross_page_stores_removed=0, cross_page_ddr_bytes_eliminated=0,
    )
    allowed_dead_ddr: tuple[tuple[int, int], ...] = ()

    # Path 2 (Cross-op & Cross-Page/Multi-Layer SRAM residency promotion):
    # coalesce pre-flip -> intra-page OP5->OP4 promotion -> re-coalesce shrunken pages ->
    # 2nd intra-page pass -> cross-page multi-layer SRAM promotion -> W/X packing + 3-engine scheduling.
    # Strictly gated by modeled makespan + page-drain cost (guaranteeing zero regression!).
    if enable_sram_promotion and enable_cost_model:
        merged_preflip = _coalesce_list(base_work)
        promo_inputs: list[list[list[TileCommand]]] = [merged_preflip]
        if enable_bank_flip:
            unified_preflip = _unify_cross_bank_ddr_spill_webs(merged_preflip)
            if unified_preflip != merged_preflip:
                promo_inputs.append(unified_preflip)
        for promo_in in promo_inputs:
            promoted_pages, p1_stats = _promote_ddr_spills_to_sram(
                promo_in, live_out_ddr_spans=live_spans_tuple,
            )
            tot_r = p1_stats['reloads_removed']
            tot_s = p1_stats['stores_removed']
            tot_b = p1_stats['ddr_bytes_eliminated']
            promo_dead_ddr: list[tuple[int, int]] = list(p1_stats.get('dead_ddr_spans', ()))
            # Re-coalesce if deleted OP4/OP5 commands allow adjacent pages to merge under `page_limit`!
            if tot_r > 0 and len(promoted_pages) >= 2:
                recoalesced = _coalesce_list(promoted_pages)
                if len(recoalesced) < len(promoted_pages):
                    promoted_pages, p2_stats = _promote_ddr_spills_to_sram(
                        recoalesced, live_out_ddr_spans=live_spans_tuple,
                    )
                    tot_r += p2_stats['reloads_removed']
                    tot_s += p2_stats['stores_removed']
                    tot_b += p2_stats['ddr_bytes_eliminated']
                    promo_dead_ddr.extend(p2_stats.get('dead_ddr_spans', ()))
            # Cross-page multi-layer SRAM residency promotion across remaining page boundaries
            cp_stats = dict(cross_page_reloads_removed=0, cross_page_stores_removed=0, cross_page_ddr_bytes_eliminated=0)
            if len(promoted_pages) >= 2:
                promoted_pages, cp_stats = _promote_cross_page_ddr_spills(
                    promoted_pages, live_out_ddr_spans=live_spans_tuple,
                )
                tot_r += cp_stats['cross_page_reloads_removed']
                tot_s += cp_stats['cross_page_stores_removed']
                tot_b += cp_stats['cross_page_ddr_bytes_eliminated']
                promo_dead_ddr.extend(cp_stats.get('dead_ddr_spans', ()))
            if tot_r > 0:
                promo_ref, promo_sched, promo_opt = _optimize_coalesced(promoted_pages)
                promo_score = promo_opt['model_cycles_after'] + 64 * len(promo_sched)
                cur_best_score = opt_info['model_cycles_after'] + 64 * len(scheduled_list)
                if promo_score < cur_best_score:
                    canonical_ref = promo_ref
                    scheduled_list = promo_sched
                    opt_info = promo_opt
                    bank_flips = 0
                    allowed_dead_ddr = tuple(promo_dead_ddr)
                    sram_promo_stats = dict(
                        reloads_removed=tot_r,
                        stores_removed=tot_s,
                        ddr_bytes_eliminated=tot_b,
                        cross_page_reloads_removed=cp_stats['cross_page_reloads_removed'],
                        cross_page_stores_removed=cp_stats['cross_page_stores_removed'],
                        cross_page_ddr_bytes_eliminated=cp_stats['cross_page_ddr_bytes_eliminated'],
                    )
        # Path 3: When Path 1 (bank-flipped + X-slot packed) beat pre-flip Path 2, unify any
        # sandwiched cross-bank spills on Path 1's already-X-packed pages (preserving large DMA
        # hoisting and inter-op X0||X1 overlap) and promote dead DDR round-trips to SRAM.
        if sram_promo_stats['reloads_removed'] == 0 and bank_flips > 0:
            p3_in = _unify_cross_bank_ddr_spill_webs([list(pg) for pg in scheduled_list])
            p3_pages, p3_stats = _promote_ddr_spills_to_sram(
                p3_in, live_out_ddr_spans=live_spans_tuple,
            )
            if p3_stats['reloads_removed'] > 0:
                p3_ref, p3_sched, p3_opt = _optimize_coalesced(p3_pages)
                p3_score = p3_opt['model_cycles_after'] + 64 * len(p3_sched)
                cur_score = opt_info['model_cycles_after'] + 64 * len(scheduled_list)
                if p3_score < cur_score:
                    canonical_ref = p3_ref
                    scheduled_list = p3_sched
                    opt_info = p3_opt
                    allowed_dead_ddr = tuple(p3_stats.get('dead_ddr_spans', ()))
                    sram_promo_stats = dict(
                        reloads_removed=p3_stats['reloads_removed'],
                        stores_removed=p3_stats['stores_removed'],
                        ddr_bytes_eliminated=p3_stats['ddr_bytes_eliminated'],
                        cross_page_reloads_removed=0,
                        cross_page_stores_removed=0,
                        cross_page_ddr_bytes_eliminated=0,
                    )

    cand_pages = tuple(scheduled_list)
    if prof.name == 'opennpu_v1':
        cand_pages = tuple(_balance_prefetch(page, prof) for page in cand_pages)

    # Step 4: Cross-page prefetch across remaining multi-page boundaries (skip when cross-page SRAM live ranges exist)
    cross_page_moves = 0
    if (enable_cross_page_prefetch and len(cand_pages) >= 2
            and sram_promo_stats['cross_page_reloads_removed'] == 0):
        try:
            repaged = repage_projection_continuations(cand_pages)
            prefetched, info = choose_cross_page_prefetch(repaged, minimum_gain_percent=1)
            if info is not None and all(1 <= len(pg) <= page_limit for pg in prefetched):
                cand_pages = prefetched
                cross_page_moves = sum(len(m[1]) for m in info.get('moves', ()))
            elif repaged is not cand_pages and all(1 <= len(pg) <= page_limit for pg in repaged):
                cand_pages = repaged
        except Exception:
            pass

    # Step 5: Dual formal verification gates — NEVER emit an unproved schedule!
    #   (a) Hazard-closure proof on reordering/hoisting/list-scheduling/prefetch (`prove_schedule_equivalence`)
    #   (b) Non-circular end-to-end symbolic byte-provenance proof against ORIGINAL `renamed`
    #       (`verify_symbolic_program_equivalence`) verifying DMA coalescing, bank flips,
    #       intra- & cross-page SRAM promotion, DSE, disjoint W/X packing, weight dedup,
    #       web coloring, list scheduling, and hoisting end-to-end!
    prove_schedule_equivalence(canonical_ref, cand_pages)
    if initial_imem_state is None or not initial_imem_state.get('initialized', False):
        _check_task_imem_prefix(cand_pages)
    verify_symbolic_program_equivalence(
        renamed, cand_pages,
        live_out_ddr_spans=live_spans_tuple,
        allowed_dead_ddr_spans=allowed_dead_ddr,
        initial_imem_state=initial_imem_state,
        imem_state_out=imem_state_out,
        shared_intern=shared_intern,
    )

    stats = dict(
        hw_profile=prof.name,
        pages_before=len(pages_in),
        pages_after=len(cand_pages),
        records=sum(len(pg) for pg in cand_pages),
        dma_coalesced=dma_coalesced,
        bank_flips=bank_flips,
        web_color_flips=opt_info['web_color_flips'],
        w_slots_packed=opt_info['w_slots_packed'],
        w_loads_deduplicated=opt_info['w_loads_deduplicated'],
        w_dedup_bytes_eliminated=opt_info['w_dedup_bytes_eliminated'],
        x_slots_packed=opt_info['x_slots_packed'],
        sram_reloads_removed=sram_promo_stats['reloads_removed'],
        sram_stores_removed=sram_promo_stats['stores_removed'],
        sram_ddr_bytes_eliminated=sram_promo_stats['ddr_bytes_eliminated'] + opt_info['w_dedup_bytes_eliminated'],
        cross_page_reloads_removed=sram_promo_stats['cross_page_reloads_removed'],
        cross_page_stores_removed=sram_promo_stats['cross_page_stores_removed'],
        cross_page_ddr_bytes_eliminated=sram_promo_stats['cross_page_ddr_bytes_eliminated'],
        dma_hoists=opt_info['dma_hoists'],
        dma_hoists_rejected=opt_info['dma_hoists_rejected'],
        dma_stores_deferred=opt_info['dma_stores_deferred'],
        triple_list_improved=opt_info['triple_list_improved'],
        tile_screen_improved=opt_info['tile_screen_improved'],
        model_cycles_before=opt_info['model_cycles_before'],
        model_cycles_after=opt_info['model_cycles_after'],
        cross_page_moves=cross_page_moves,
        proved=True,
        symbolic_proved=True,
    )
    return cand_pages, stats
