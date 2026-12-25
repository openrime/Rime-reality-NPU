"""Resolve a typed, nonescaping column concatenation at full-row DMA consumers."""
from dataclasses import dataclass, replace

from opennpu.scheduler.engine_graph import Engine, lower_engine_graph
from opennpu.lowering.concat import ColumnConcatOp
from opennpu.ir.storage import DDRValue
from opennpu.isa.commands import dma_rows
from opennpu.scheduler.geometry_order import estimate_banked
from opennpu.scheduler.tile_order import _evaluate


@dataclass(frozen=True)
class ConcatView:
    op: ColumnConcatOp
    operands: tuple[DDRValue, ...]
    output: DDRValue
    commands: tuple


def intersects(span, ref):
    return (span.space == 'DDR' and span.start < ref.address+(ref.rows-1)*ref.pitch+ref.row_bytes
            and ref.address < span.end)


def segment_reads(cmd, view):
    p = cmd.payload
    out = view.output
    # Only whole, contiguous, beat-aligned OP4 reads into one X group.
    if (len(p) != 5 or p[0] != 4 or p[1] not in (2, 3) or
            (p[2]-out.address) % out.pitch or p[4] % out.row_bytes or out.pitch != out.row_bytes):
        return ()
    first = (p[2]-out.address)//out.pitch
    rows = p[4]//out.row_bytes
    if (not 0 < rows <= 65535 or first < 0 or first + rows > out.rows
            or (rows > 1 and max(out.row_bytes, *(ref.pitch for ref in view.operands)) >= 1 << 20)):
        return ()
    offset = 0
    reads = []
    for i, src in enumerate(view.operands):
        start = src.address+first*src.pitch
        dest = p[3]+offset
        reads.append(dma_rows(f'{cmd.name}.column.{i}', group=f'X{p[1]-2}', ddr=start, sram=dest,
                              rows=rows, row_bytes=src.row_bytes, sram_pitch=out.row_bytes, ddr_pitch=src.pitch))
        offset += src.row_bytes
    if offset != out.row_bytes:
        return ()
    # The first segment inherits incoming waits. The last keeps the aggregate
    # command name, since outgoing consumers refer to this DMA completion.
    reads[0] = replace(reads[0], after=cmd.after)
    reads[-1] = replace(reads[-1], name=cmd.name)
    return tuple(reads)


def ancestors(page):
    queues = {e: iter(q) for e, q in lower_engine_graph(page).items()}
    done = [[set()] for _ in Engine]
    required = {}
    for cmd in page:
        entry = next(queues[cmd.engine])
        prior = done[cmd.engine][-1].union(*(done[i][n] for i, n in enumerate(entry.wait)))
        required[cmd.name] = prior
        done[cmd.engine].append(prior | {cmd.name})
    return required


def scratch_is_dead(removed, following):
    """Prove that no live X byte depends on a deleted producer page."""
    dirty = {}
    for c in removed:
        for w in c.writes:
            if w.space in ('X0', 'X1'):
                buf = dirty.setdefault(w.space, bytearray())
                if len(buf) < w.end:
                    buf.extend(bytes(w.end-len(buf)))
                buf[w.start:w.end] = bytes([1])*(w.end-w.start)
    for page in following:
        for c in page:
            if any(any(dirty[r.space][r.start:r.end]) for r in c.reads if r.space in dirty):
                return False
            p = c.payload
            if p[0] == 4 and p[1] in (2, 3):
                buf = dirty.get(f'X{p[1]-2}')
                if buf is None:
                    continue
                count, stride = (p[5], p[7]) if len(p) == 8 else (1, 0)
                for row in range(count):
                    start = p[3] + row*stride
                    stop = min(start+p[4], len(buf))
                    if start < stop:
                        buf[start:stop] = bytes(stop-start)
            if not any(any(buf) for buf in dirty.values()):
                return True
    return True


def _cost(pages):
    total = 0
    for page in pages:
        costs = {}
        for cmd in page:
            cycles = estimate_banked(cmd)
            if cmd.engine == Engine.COMP and cmd.payload[0] == 19:
                # Budget shared adapter reads, reductions and affine passes.
                # Charge two clocks per FP32 element plus setup. This page
                # cannot itself be removed by the concat-only transformation.
                rows, columns = cmd.payload[2:4]
                cycles = 128 + 2*rows*columns
            if cycles is None:
                return None
            costs[cmd.name] = cycles
        total += _evaluate(page, costs)
    return total


def _try_view(pages, view):
    out = view.output
    if any(not isinstance(v, DDRValue) or v.arena is not out.arena or v.rows != out.rows
           or v.row_bytes % 16 or v.overlaps(out) for v in view.operands):
        return None

    def signature(cmd):
        return cmd.name, cmd.engine, cmd.payload, cmd.reads, cmd.writes

    # Match a whole materialization page, including original physical operands.
    wanted = tuple(map(signature, view.commands))
    hits = [i for i, page in enumerate(pages) if tuple(map(signature, page)) == wanted]
    if len(hits) != 1:
        return None
    producer = hits[0]
    rewrites = {}
    for i, page in enumerate(pages):
        if i == producer:
            continue
        replacements = {}
        for j, cmd in enumerate(page):
            if any(intersects(w, out) or (i > producer and any(intersects(w, v) for v in view.operands))
                   for w in cmd.writes):
                return None
            if any(intersects(r, out) for r in cmd.reads):
                segments = segment_reads(cmd, view)
                if i <= producer or not segments:
                    return None
                replacements[j] = segments
        if replacements:
            updated = tuple(part for j, cmd in enumerate(page) for part in replacements.get(j, (cmd,)))
            if len(updated) > 256 or len({cmd.name for cmd in updated}) != len(updated):
                return None
            old, new = ancestors(page), ancestors(updated)
            if any(not old[key] <= new[key] for key in old):
                return None
            rewrites[i] = updated
    if not rewrites:
        return None
    before = _cost([pages[producer], *(pages[i] for i in rewrites)])
    after = _cost(rewrites.values())
    if before is None or after is None or before <= after:
        return None
    following = tuple(rewrites.get(i, pages[i]) for i in range(producer + 1, len(pages)))
    if not scratch_is_dead(pages[producer], following):
        return None
    return pages[:producer] + following


def fuse_column_views(pages, views):
    """Screen fully proven view rewrites together against the original whole-task cost."""
    result = pages
    removed = set()
    for view in views:
        updated = _try_view(result, view)
        if updated is not None:
            result = updated
            removed.add(view.op.output.name)
    if removed:
        before, after = _cost(pages), _cost(result)
        if before is not None and after is not None and 100 * after <= 98 * before:
            return result, frozenset(removed)
    return pages, frozenset()
