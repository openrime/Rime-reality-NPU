"""Generic DDR4 Row/Burst Layout, 6-Port B3 Prefetch Characterization & KV/W4 Alignment (Milestone S2).

Implements zero-RTL-change software layout optimizations and §5.3 burst/alignment diagnostics
aligned with `BOARD_FINAL_FOLD_UNIFIED_SPEC.md §5.3` and `SW_DDR4_LAYOUT_AND_KV_PACKING_PRESTUDY.md`:
  1. `analyze_ddr4_burst_layout(image_bytes, task_meta, *, num_ports=6)`:
     Decodes EVERY raw and compact microloop (OP32/OP33 expanded via `decode_microloop_beats_rtl`)
     page into a single canonical list of logical DMA read/write transfers, guaranteeing exact
     accounting invariants (`sum(burst_len_histogram.values()) == read_reqs`,
     `short_transfers_lt_128B == le_64B + 65_127B`, exact per-row 4 KiB splits, exact port
     attribution with remainder handling, and `None` port balance on empty traffic).
  2. `fuse_adjacent_contiguous_op4(pages, *, max_fused_bytes=131072, allow_4kb_crossing=False)`:
     Zero-specialization compiler IR pass that validates DAG dependency order BEFORE fusing,
     fuses compatible adjacent plain single-row `OP4` reads (verifying exact `Span` match and
     defaulting to zero new 4 KiB boundary crossings), always retains the FIRST command's name,
     and rewrites absorbed-command aliases consistently across ALL subsequent pages.
  3. `pack_bf16_kv_head_major_4k(kv_u16)` / `unpack_bf16_kv_head_major_4k(packed, meta)`:
     Transforms persistent BF16 KV tensors `[H_kv, S_tok, D_head]` into head-major, token-contiguous,
     4 KiB-aligned page-packed storage with strict fail-closed unpack validation.
  4. `pack_w4_g32_superblock_36k(panel_bytes)`:
     Packs contiguous 576 B W4-g32 panels with final extent rounded up to 4 KiB. Note that exact
     64-panel multiples (`64 * 576 B = 36,864 B = 9 * 4 KiB`) achieve 100% 4 KiB page utilization
     with zero tail padding; partial tails (`panels % 64 != 0`) are 4 KiB-padded (not 36 KiB-padded),
     and individual 576 B panels inside a contiguous stream can straddle internal 4 KiB boundaries
     (e.g., panel #7 at byte 4032), which the AXI4 burst splitter segments automatically.
"""
from __future__ import annotations

from opennpu.isa.profile import OPENNPU_WIRE_MAGIC
import struct
from dataclasses import replace
from typing import Any

import numpy as np

from opennpu.verifier import symmem as bin_v7
from opennpu.scheduler.engine_scheduler import Engine, Span, TileCommand

AXI_4KB_BOUNDARY = 4096
W4_PANEL_BYTES = 576
W4_SUPERBLOCK_PANELS = 64
W4_SUPERBLOCK_BYTES = W4_PANEL_BYTES * W4_SUPERBLOCK_PANELS  # 36,864 B == 9 * 4096 B (exact!)


def _count_4kb_splits(addr: int, n_bytes: int) -> int:
    if n_bytes <= 0:
        return 0
    first_pg = addr // AXI_4KB_BOUNDARY
    last_pg = (addr + n_bytes - 1) // AXI_4KB_BOUNDARY
    return max(0, last_pg - first_pg)


def _burst_bucket(n_bytes: int) -> str:
    if n_bytes <= 64:
        return 'le_64B'
    if n_bytes < 128:
        return '65_127B'
    if n_bytes <= 512:
        return '128_512B'
    if n_bytes <= 2048:
        return '513_2048B'
    if n_bytes <= 4096:
        return '2049_4096B'
    return 'gt_4096B'


def _attribute_port_bytes(port_bytes: list[int], ddr_addr: int, n_bytes: int, fixed_port: int | None) -> None:
    if n_bytes <= 0:
        return
    if fixed_port is not None:
        port_bytes[fixed_port] += n_bytes
        return
    num_ports = len(port_bytes)
    base_p = (ddr_addr // 16) % num_ports
    full_beats, rem_bytes = divmod(n_bytes, 16)
    q, rem_beats = divmod(full_beats, num_ports)
    if q:
        q_bytes = q * 16
        for pi in range(num_ports):
            port_bytes[pi] += q_bytes
    for bi in range(rem_beats):
        port_bytes[(base_p + bi) % num_ports] += 16
    if rem_bytes:
        port_bytes[(base_p + full_beats) % num_ports] += rem_bytes


def analyze_ddr4_burst_layout(
    image_bytes: bytes,
    task_meta: dict[str, Any],
    *,
    num_ports: int = 6,
) -> dict[str, Any]:
    """Characterize DDR4 burst efficiency, 4 KiB splits, and 6-port balance from raw wire format v2 binary.

    Uses one canonical transfer list across ALL raw and compact (OP32/OP33 expanded) pages and
    asserts internal accounting invariants before returning.
    """
    if type(num_ports) is not int or num_ports not in (4, 6):
        raise ValueError(f'num_ports must be exact int 4 or 6, got {num_ports!r}')
    table_addr = int(task_meta['table'])
    num_pages = int(task_meta['pages'])

    # Canonical logical transfer tuples: (ddr_addr, n_bytes, op_kind, fixed_port_or_None)
    read_xfers: list[tuple[int, int, str, int | None]] = []
    write_xfers: list[tuple[int, int, str]] = []
    op4_count = op5_count = op17_count = op20_count = 0
    compact_pages_expanded = 0

    for p in range(num_pages):
        hdr_off = table_addr + p * 128
        magic, _ver, prog_addr, rec_field, _pe_c, _co_c, _dm_c, phys_beats = struct.unpack_from('<4I4H', image_bytes, hdr_off)
        if magic != OPENNPU_WIRE_MAGIC:
            raise ValueError(f'Bad wire program magic {magic:#x} on page {p}')
        n_recs = rec_field & 0x7FFFFFFF
        if rec_field & 0x80000000:
            compact_pages_expanded += 1
            beats = [image_bytes[prog_addr + b * 16: prog_addr + (b + 1) * 16] for b in range(phys_beats)]
            raw_recs = bin_v7.decode_microloop_beats_rtl(beats, p)
        else:
            raw_recs = [image_bytes[prog_addr + r_i * 64: prog_addr + (r_i + 1) * 64] for r_i in range(n_recs)]

        for rb in raw_recs:
            ctl, op, fl = struct.unpack_from('<QII', rb, 0)
            eng = (ctl >> 56) & 0x3
            if eng != 2:
                continue
            args = struct.unpack_from('<12I', rb, 16)
            if op == 4:
                op4_count += 1
                ddr_addr = args[0]
                is_w_bank = (fl & 3) in (0, 1)
                if fl & 128:
                    # 4D Window OP4: emit exact per-row or coalesced-oh logical transfers
                    row_b = args[2]
                    kh = max(1, args[3] & 0xFFFF)
                    ow = max(1, (args[3] >> 16) & 0xFFFF)
                    oh = max(1, args[8] & 0xFFFF)
                    in_row_stride = args[4] if args[4] > 0 else (row_b * ow)
                    if fl & 256:  # S_COAL coalesced burst per output row
                        burst_b = row_b * kh * ow
                        for yi in range(oh):
                            read_xfers.append((ddr_addr + yi * in_row_stride, burst_b, 'op4_win', None))
                    else:
                        burst_b = row_b * ow
                        for yi in range(oh):
                            for ki in range(kh):
                                read_xfers.append((ddr_addr + (yi + ki) * in_row_stride, burst_b, 'op4_win', None))
                else:
                    row_b = args[2]
                    rows = max(1, args[3]) if args[3] > 0 else 1
                    ddr_stride = args[4] if args[4] > 0 else row_b
                    kind = 'op4_w' if is_w_bank else 'op4_x'
                    if rows == 1 or ddr_stride == row_b:
                        read_xfers.append((ddr_addr, row_b * rows, kind, None))
                    else:
                        for ri in range(rows):
                            read_xfers.append((ddr_addr + ri * ddr_stride, row_b, kind, None))
            elif op == 5:
                op5_count += 1
                ddr_addr = args[0]
                row_b = args[2]
                rows = max(1, args[3]) if args[3] > 0 else 1
                ddr_stride = args[4] if args[4] > 0 else row_b
                if rows == 1 or ddr_stride == row_b:
                    write_xfers.append((ddr_addr, row_b * rows, 'op5'))
                else:
                    for ri in range(rows):
                        write_xfers.append((ddr_addr + ri * ddr_stride, row_b, 'op5'))
            elif op == 17:
                op17_count += 1
                ddr_addr = args[0]
                row_b = args[2]
                read_xfers.append((ddr_addr, row_b, 'op17', None))
            elif op == 20:
                op20_count += 1
                ddr_addr = args[0]
                nb = args[2] * 8
                read_xfers.append((ddr_addr, nb, 'op20', 0))  # OP20 always uses HP0

    hist: dict[str, int] = {
        'le_64B': 0, '65_127B': 0, '128_512B': 0,
        '513_2048B': 0, '2049_4096B': 0, 'gt_4096B': 0,
    }
    read_bytes = 0
    short_transfers = 0
    boundary_4kb_splits = 0
    w_bank_576b_multiple = 0
    w_bank_36kb_superblock = 0
    port_bytes = [0] * num_ports

    for ddr_a, nb, kind, fixed_p in read_xfers:
        read_bytes += nb
        hist[_burst_bucket(nb)] += 1
        if nb < 128:
            short_transfers += 1
        boundary_4kb_splits += _count_4kb_splits(ddr_a, nb)
        if kind == 'op4_w' and nb > 0 and (nb % W4_PANEL_BYTES) == 0:
            w_bank_576b_multiple += 1
            if (ddr_a % AXI_4KB_BOUNDARY) == 0 and (nb % W4_SUPERBLOCK_BYTES) == 0:
                w_bank_36kb_superblock += 1
        _attribute_port_bytes(port_bytes, ddr_a, nb, fixed_p)

    write_bytes = 0
    for ddr_a, nb, _kind in write_xfers:
        write_bytes += nb
        boundary_4kb_splits += _count_4kb_splits(ddr_a, nb)

    read_reqs = len(read_xfers)
    write_reqs = len(write_xfers)
    total_pb = sum(port_bytes)

    # Strict internal accounting invariants (fail closed on any discrepancy!)
    if sum(hist.values()) != read_reqs:
        raise RuntimeError(f'DDR4 accounting invariant broken: sum(hist)={sum(hist.values())} != read_reqs={read_reqs}')
    if short_transfers != hist['le_64B'] + hist['65_127B']:
        raise RuntimeError(f'DDR4 short-transfer invariant broken: {short_transfers} != {hist["le_64B"] + hist["65_127B"]}')
    if total_pb != read_bytes:
        raise RuntimeError(f'DDR4 port-byte invariant broken: total_pb={total_pb} != read_bytes={read_bytes}')

    port_balance: float | None = round(min(port_bytes) / max(port_bytes), 4) if max(port_bytes) > 0 else None
    return {
        'num_ports': num_ports,
        'compact_pages_expanded': compact_pages_expanded,
        'read_bytes': read_bytes,
        'write_bytes': write_bytes,
        'read_reqs': read_reqs,
        'write_reqs': write_reqs,
        'avg_read_burst_bytes': (read_bytes / read_reqs) if read_reqs > 0 else 0.0,
        'short_transfers_lt_128B': short_transfers,
        'boundary_4kb_splits': boundary_4kb_splits,
        'w_bank_576B_multiple_reqs': w_bank_576b_multiple,
        'w_bank_36KB_aligned_reqs': w_bank_36kb_superblock,
        'burst_len_histogram': hist,
        'port_bytes': port_bytes,
        'port_balance_min_over_max': port_balance,
        'total_port_attributed_bytes': total_pb,
        'dma_op_counts': {'op4': op4_count, 'op5': op5_count, 'op17': op17_count, 'op20': op20_count},
    }


def fuse_adjacent_contiguous_op4(
    pages: tuple[tuple[TileCommand, ...], ...] | list[list[TileCommand]],
    *,
    max_fused_bytes: int = 131072,
    allow_4kb_crossing: bool = False,
) -> tuple[tuple[tuple[TileCommand, ...], ...], dict[str, int]]:
    """Fuse adjacent physically contiguous single-row OP4 reads into longer DMA bursts (zero RTL change).

    Strict invariants:
      - Validates DAG dependency order BEFORE fusing (rejecting duplicate command names, self/forward
        `.after` edges, and unresolved/future-page `.after` references so malformed graphs can NEVER
        be silently repaired by fusion!).
      - Two consecutive plain 5-word OP4 commands `(a, b)` fuse ONLY when:
        * identical flags (`flags & 132 == 0`, excluding DPB1 and 4D window);
        * exact read/write `Span` match to `(DDR[ddr..ddr+n), Bank[sram..sram+n))`;
        * `b.ddr == a.ddr + a.bytes` and `b.sram == a.sram + a.bytes`;
        * `a.bytes + b.bytes <= max_fused_bytes`;
        * unless `allow_4kb_crossing=True`, fusion does not introduce a NEW 4 KiB AXI boundary crossing;
        * `b.after` references only `a.name` or predecessors already in `a.after`.
      - Always retains the FIRST command's name (`a.name`) and rewrites aliases across ALL subsequent pages!
    """
    def _validate_dag_pages(pg_seq: tuple[tuple[TileCommand, ...], ...] | list[list[TileCommand]], stage: str) -> None:
        completed_prev: set[str] = set()
        for p_idx, pg in enumerate(pg_seq):
            seen_in_page: set[str] = set()
            page_names = {c.name for c in pg}
            for c in pg:
                if c.name in seen_in_page:
                    raise ValueError(f'page {p_idx} {c.name}: DUPLICATE_CMD_NAME {stage}')
                for dep in (c.after or ()):
                    if dep == c.name or (dep in page_names and dep not in seen_in_page):
                        raise ValueError(f'page {p_idx} {c.name}: CYCLIC_OR_FORWARD_AFTER ({dep}) {stage}')
                    if dep in seen_in_page or dep in completed_prev:
                        continue
                    raise ValueError(f'page {p_idx} {c.name}: UNRESOLVED_OR_FUTURE_AFTER ({dep}) {stage}')
                seen_in_page.add(c.name)
            completed_prev.update(seen_in_page)

    # Step 1: Validate DAG dependency order across ALL pages BEFORE any fusion!
    # Check self/forward intra-page references BEFORE prior-page lookup so page-local name reuse
    # can NEVER mask a self-dependency or forward intra-page cycle (S2-P1-03).
    pages_list = [list(pg) for pg in pages]
    _validate_dag_pages(pages_list, 'before OP4 fusion')

    def _survivor_shadowed_while_absorbed_live(page_idx: int, survivor_name: str, absorbed_name: str) -> bool:
        """Return True iff `absorbed_name` is referenced across pages before being redefined AND
        `survivor_name` is redefined (shadowed) on some later page at or before that reference.
        In that case, rewriting `absorbed_name -> survivor_name` would either create a self-dependency
        or bind the consumer to the later page's shadowed `survivor_name` (S2-P1-03)."""
        survivor_shadowed = False
        for q_idx in range(page_idx + 1, len(pages_list)):
            q_pg = pages_list[q_idx]
            q_names = {c.name for c in q_pg}
            # Apply survivor shadowing at full page scope BEFORE examining references on page q_idx:
            # _validate_dag_pages treats any name in `q_names` as page-local across the entire page,
            # so a consumer preceding a later `survivor_name` redefinition on page q_idx would fail
            # post-fusion validation as a forward reference if rewritten to `survivor_name` (S2-P1-03).
            if survivor_name in q_names:
                survivor_shadowed = True
            absorbed_redefined_here = False
            for c in q_pg:
                if not absorbed_redefined_here and absorbed_name in (c.after or ()):
                    if survivor_shadowed:
                        return True
                if c.name == absorbed_name:
                    absorbed_redefined_here = True
            if absorbed_redefined_here:
                # Subsequent pages refer to q_idx's new `absorbed_name`, not page_idx's.
                return False
        return False

    out_pages: list[tuple[TileCommand, ...]] = []
    fused_pairs = 0
    reqs_before = 0
    reqs_after = 0
    # Cross-page alias map with page-aware shadowing: a newly defined name on a later page
    # takes current-page precedence and clears any earlier page's absorbed-load alias (S2-P1-03).
    global_alias: dict[str, str] = {}

    def _is_plain_exact_op4(c: TileCommand) -> tuple[bool, str | None]:
        if not (
            c.engine == Engine.DMA
            and len(c.payload) == 5
            and c.payload[0] == 4
            and (c.payload[1] & 132) == 0
            and len(c.reads) == 1
            and len(c.writes) == 1
        ):
            return False, None
        _op, _fl, ddr_a, sram_a, n_b = c.payload
        w_sp = c.writes[0].space
        if c.reads[0] != Span('DDR', ddr_a, ddr_a + n_b) or c.writes[0] != Span(w_sp, sram_a, sram_a + n_b):
            return False, None
        return True, w_sp

    for p_idx, cmds in enumerate(pages_list):
        for c in cmds:
            if c.engine == Engine.DMA and c.payload and c.payload[0] == 4:
                reqs_before += 1
        local_defined: set[str] = set()
        local_alias: dict[str, str] = {}

        def _resolve_after(aft: tuple[str, ...]) -> tuple[str, ...]:
            if not aft:
                return aft
            out_a: list[str] = []
            for a in aft:
                if a in local_defined:
                    mapped = local_alias.get(a, a)
                else:
                    mapped = global_alias.get(a, a)
                if mapped not in out_a:
                    out_a.append(mapped)
            return tuple(out_a)

        merged: list[TileCommand] = []
        i = 0
        while i < len(cmds):
            cur = cmds[i]
            new_aft = _resolve_after(cur.after)
            if new_aft != cur.after:
                cur = replace(cur, after=new_aft)
            local_defined.add(cur.name)
            ok_cur, cur_w_sp = _is_plain_exact_op4(cur)
            if ok_cur and cur_w_sp is not None:
                cur_fl, cur_ddr, cur_sram, cur_bytes = cur.payload[1], cur.payload[2], cur.payload[3], cur.payload[4]
                j = i + 1
                while j < len(cmds):
                    nxt = cmds[j]
                    nxt_aft = _resolve_after(nxt.after)
                    ok_nxt, nxt_w_sp = _is_plain_exact_op4(nxt)
                    if not (
                        ok_nxt
                        and nxt_w_sp == cur_w_sp
                        and nxt.payload[1] == cur_fl
                        and nxt.payload[2] == cur_ddr + cur_bytes
                        and nxt.payload[3] == cur_sram + cur_bytes
                        and cur_bytes + nxt.payload[4] <= max_fused_bytes
                    ):
                        break
                    if not allow_4kb_crossing:
                        # Do not merge across a 4 KiB AXI boundary if the join edge lands on a new 4 KiB page!
                        if ((cur_ddr + cur_bytes - 1) // AXI_4KB_BOUNDARY) != (nxt.payload[2] // AXI_4KB_BOUNDARY):
                            break
                    cur_aft_set = set(cur.after)
                    if any(a != cur.name and a not in cur_aft_set for a in nxt_aft):
                        break
                    # S2-P1-03: Decline fusion if survivor `cur.name` is shadowed on a later page while
                    # absorbed `nxt.name` still has a live cross-page reference!
                    if _survivor_shadowed_while_absorbed_live(p_idx, cur.name, nxt.name):
                        break
                    new_bytes = cur_bytes + nxt.payload[4]
                    local_defined.add(nxt.name)
                    local_alias[nxt.name] = cur.name
                    cur = replace(
                        cur,
                        payload=(4, cur_fl, cur_ddr, cur_sram, new_bytes),
                        reads=(Span('DDR', cur_ddr, cur_ddr + new_bytes),),
                        writes=(Span(cur_w_sp, cur_sram, cur_sram + new_bytes),),
                    )
                    cur_bytes = new_bytes
                    fused_pairs += 1
                    j += 1
                merged.append(cur)
                i = j
            else:
                merged.append(cur)
                i += 1
        # Update cross-page alias table after completing the page: shadowed names clear prior aliases,
        # and newly absorbed loads propagate to subsequent pages until shadowed.
        for nm in local_defined:
            if nm in local_alias:
                global_alias[nm] = local_alias[nm]
            else:
                global_alias.pop(nm, None)
        for c in merged:
            if c.engine == Engine.DMA and c.payload and c.payload[0] == 4:
                reqs_after += 1
        out_pages.append(tuple(merged))

    out_tuple = tuple(out_pages)
    # Step 3: Post-fusion DAG integrity check (guarantees zero self-deps, forward edges, or dangling refs!)
    _validate_dag_pages(out_tuple, 'after OP4 fusion')

    return out_tuple, {
        'op4_fused_pairs': fused_pairs,
        'op4_reqs_before': reqs_before,
        'op4_reqs_after': reqs_after,
    }


def pack_bf16_kv_head_major_4k(kv_u16: np.ndarray) -> tuple[bytes, dict[str, Any]]:
    """Pack BF16 KV cache `[H_kv, S_tok, D_head]` (uint16 bit patterns) into 4 KiB-aligned head-major pages."""
    if not isinstance(kv_u16, np.ndarray) or kv_u16.ndim != 3 or kv_u16.dtype != np.uint16:
        raise ValueError(f'Expected 3D uint16 BF16 KV array [H_kv, S_tok, D_head], got shape={getattr(kv_u16, "shape", None)} dtype={getattr(kv_u16, "dtype", None)}')
    h_kv, s_tok, d_head = (int(x) for x in kv_u16.shape)
    if h_kv <= 0 or s_tok <= 0 or d_head <= 0:
        raise ValueError(f'BF16 KV dimensions must be strictly positive, got {(h_kv, s_tok, d_head)}')
    head_payload_bytes = s_tok * d_head * 2
    head_stride_bytes = ((head_payload_bytes + AXI_4KB_BOUNDARY - 1) // AXI_4KB_BOUNDARY) * AXI_4KB_BOUNDARY
    buf = bytearray(h_kv * head_stride_bytes)
    head_offsets: list[int] = []
    for h in range(h_kv):
        off = h * head_stride_bytes
        head_offsets.append(off)
        raw_h = np.ascontiguousarray(kv_u16[h], dtype='<u2').tobytes()
        buf[off:off + len(raw_h)] = raw_h
    meta = {
        'layout': 'bf16_kv_head_major_4k',
        'h_kv': h_kv,
        's_tok': s_tok,
        'd_head': d_head,
        'head_payload_bytes': head_payload_bytes,
        'head_stride_bytes': head_stride_bytes,
        'head_offsets': head_offsets,
        'total_bytes': len(buf),
        'pages_per_head': head_stride_bytes // AXI_4KB_BOUNDARY,
    }
    return bytes(buf), meta


def unpack_bf16_kv_head_major_4k(packed: bytes, meta: dict[str, Any]) -> np.ndarray:
    """Fail-closed inverse of `pack_bf16_kv_head_major_4k` validating full layout & canonical disjoint offsets."""
    if not isinstance(meta, dict) or meta.get('layout') != 'bf16_kv_head_major_4k':
        raise ValueError(f'Unexpected KV layout metadata: {meta.get("layout") if isinstance(meta, dict) else type(meta)}')
    for k in ('h_kv', 's_tok', 'd_head', 'head_payload_bytes', 'head_stride_bytes', 'total_bytes'):
        if type(meta.get(k)) is not int or meta[k] <= 0:
            raise ValueError(f'Invalid KV metadata field {k}={meta.get(k)!r}')
    h_kv, s_tok, d_head = meta['h_kv'], meta['s_tok'], meta['d_head']
    exp_payload = s_tok * d_head * 2
    exp_stride = ((exp_payload + AXI_4KB_BOUNDARY - 1) // AXI_4KB_BOUNDARY) * AXI_4KB_BOUNDARY
    exp_total = h_kv * exp_stride
    if meta['head_payload_bytes'] != exp_payload or meta['head_stride_bytes'] != exp_stride or meta['total_bytes'] != exp_total:
        raise ValueError(
            f'Inconsistent KV metadata extents: payload={meta["head_payload_bytes"]} (exp {exp_payload}), '
            f'stride={meta["head_stride_bytes"]} (exp {exp_stride}), total={meta["total_bytes"]} (exp {exp_total})'
        )
    offsets = meta.get('head_offsets')
    exp_offsets = [h * exp_stride for h in range(h_kv)]
    if not isinstance(offsets, list) or len(offsets) != h_kv or any(type(o) is not int for o in offsets) or offsets != exp_offsets:
        raise ValueError(f'Invalid or non-canonical KV head_offsets={offsets!r} (expected {exp_offsets!r})')
    if not isinstance(packed, (bytes, bytearray)) or len(packed) != exp_total:
        raise ValueError(f'Invalid packed KV buffer length {len(packed) if isinstance(packed, (bytes, bytearray)) else None} != {exp_total}')
    out = np.empty((h_kv, s_tok, d_head), dtype='<u2')
    for h, off in enumerate(offsets):
        out[h] = np.frombuffer(packed[off:off + exp_payload], dtype='<u2').reshape(s_tok, d_head)
    return out


def pack_w4_g32_superblock_36k(panel_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
    """Pack contiguous 576 B W4-g32 panels with final extent rounded up to 4 KiB.

    Exact 64-panel superblocks (`64 * 576 B = 36,864 B = 9 * 4 KiB`) achieve 100% 4 KiB page utilization
    with zero tail padding; partial tails (`panels % 64 != 0`) are rounded up to the next 4 KiB boundary
    (not 36 KiB), and individual 576 B panels may straddle internal 4 KiB boundaries (handled by AXI4 burst
    splitting in hardware DMA).
    """
    if len(panel_bytes) == 0 or (len(panel_bytes) % W4_PANEL_BYTES) != 0:
        raise ValueError(f'panel_bytes length {len(panel_bytes)} must be a positive multiple of {W4_PANEL_BYTES}')
    n_panels = len(panel_bytes) // W4_PANEL_BYTES
    n_sb = (n_panels + W4_SUPERBLOCK_PANELS - 1) // W4_SUPERBLOCK_PANELS
    aligned_len = ((len(panel_bytes) + AXI_4KB_BOUNDARY - 1) // AXI_4KB_BOUNDARY) * AXI_4KB_BOUNDARY
    padded = panel_bytes + (b'\x00' * (aligned_len - len(panel_bytes)))
    return padded, {
        'layout': 'w4_g32_superblock_36k',
        'panels': n_panels,
        'full_superblocks_36k': n_panels // W4_SUPERBLOCK_PANELS,
        'total_superblocks_ceiled': n_sb,
        'useful_bytes': len(panel_bytes),
        'aligned_4k_bytes': len(padded),
        'page_utilization': round(len(panel_bytes) / len(padded), 6),
    }
