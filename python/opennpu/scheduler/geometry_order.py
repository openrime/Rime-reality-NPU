"""Screen grouped pages using only command geometry and the frozen DDR service."""

from dataclasses import replace

from opennpu.scheduler.engine_graph import Engine
from opennpu.scheduler.tile_order import screen_tile_order


def _ceil(n, k):
    return (n+k-1)//k


def estimate(command):
    """Approximate occupied shell cycles, excluding inter-engine waits.

    The coefficients describe the one-beat-per-cycle frozen OpenNPU service.
    Unsupported commands leave their entire page on the established order.
    """
    words = command.payload
    if len(words) < 4:
        return None
    op, flags, rows, columns = words[:4]
    if command.engine == Engine.PE:
        if op != 2:
            return None
        m, n, k = rows & 65535, rows >> 16, columns
        return m*n*k//256 + 20*_ceil(m,8)*_ceil(n,16) + 128
    if command.engine == Engine.DMA:
        if op not in (4,5):
            return None
        if op == 4 and flags & 4:
            return 64+_ceil(words[5],16)
        row_count = words[5] if len(words) >= 8 else 1
        return (_ceil(words[4],16)+9)*row_count+16
    # Measured ordered service for the real Visage RMSNorm and adjacent RoPE.
    if op == 3 and columns == 64:
        return 51 + 61 * rows
    if op == 11 and columns == 32:
        return 32 + 40 * rows + _ceil(rows, 4)
    if op in (6,13):
        return 16+rows*(_ceil(columns,4)+3*_ceil(columns,128))
    if op == 14:
        return 60+rows*_ceil(columns,4)
    if op == 15:
        if flags in (2, 3):
            # Unmasked BF16 Tree8: exact occupied duration across 352
            # captured commands with 256, 304 and 1024 keys.
            groups = _ceil(columns, 8)
            return 5 + groups + _ceil(columns, 32) + rows * (77 + 3 * groups)
        return 16+rows*(80+(columns if flags & 64 else _ceil(columns,8)))
    if op == 16:
        return 140+rows*(135+7*_ceil(columns,8))
    if op == 18:
        return 16+2*_ceil(rows*_ceil(columns & 65535,8),2)
    return None


def estimate_banked(command):
    """Approximate the paired PE and COMP service using SRAM word geometry."""
    words = command.payload
    fallback = estimate(command)
    if fallback is None:
        return None
    op, flags, rows, columns = words[:4]
    if command.engine == Engine.PE:
        m, n = rows & 65535, rows >> 16
        # Two matrix clocks per shell clock. Budget restart and retirement per
        # physical 8 x 16 tile, including the padded lanes in the tail.
        return 32 + _ceil(m, 8) * _ceil(n, 16) * (_ceil(columns, 2) + 14)
    if command.engine != Engine.COMP or op not in (6, 13) or len(words) != 10:
        return fallback
    a, b, _, a_stride, _, b_stride = words[4:]
    vectors = _ceil(columns, 8)
    if flags & 32:  # Scalar B is fetched separately for each row.
        return 16 + rows * (vectors + 10)
    if b_stride == 0 and rows > 1 and columns <= 512:
        return 18 + (rows + 1) * vectors  # Fill and replay the broadcast cache.
    if columns < 8 or (a | b | a_stride | b_stride) & 15:
        return fallback

    a_words = 1 if flags & 8 else 2
    b_words = 1 if flags & 16 else 2
    collisions = 0
    # Each input supplies one eight-element vector per issue. Word address
    # modulo four chooses the bank. Both row and vector phases repeat every
    # four steps, so large matrices need at most sixteen phase observations.
    for r in range(min(rows, 4)):
        a_start, b_start = (a + r * a_stride) // 16, (b + r * b_stride) // 16
        for v in range(min(vectors, 4)):
            delta = a_start - b_start + v * (a_words - b_words)
            if any((delta + i - j) % 4 == 0 for i in range(a_words) for j in range(b_words)):
                collisions += _ceil(rows - r, 4) * _ceil(vectors - v, 4)
    return 16 + rows * vectors + collisions


def choose_mixed_row_order(pages):
    """Screen LayerNorm, binary and activation work sharing a grouped page.

    Keep the original page boundaries and preserve explicit dependencies and
    physical span hazards within each page. The proposed issue order uses the
    bank service model for the frozen one-beat DDR profile.
    """
    ordered_pages = []
    eligible_pages = changed_pages = control_cycles = candidate_cycles = 0
    for page in pages:
        comp_ops = {cmd.payload[0] for cmd in page if cmd.engine == Engine.COMP}
        if comp_ops == {13, 14, 16}:
            costs = {cmd.name: estimate_banked(cmd) for cmd in page}
            if all(costs.values()):
                eligible_pages += 1
                page, control, candidate = screen_tile_order(page, costs, trials=64)
                changed_pages += control != candidate
                control_cycles += control
                candidate_cycles += candidate
        ordered_pages.append(page)
    diagnostics = dict(eligible_pages=eligible_pages, changed_pages=changed_pages,
                       modeled_control_cycles=control_cycles,
                       modeled_candidate_cycles=candidate_cycles)
    return tuple(ordered_pages), diagnostics


def choose_geometry_order(pages, *, minimum_gain_percent=2, banked_service=False):
    """Choose one legal order for all pages if its modeled task gain qualifies."""
    pages = tuple(pages)
    if not pages:
        return pages, None
    selected, before, predicted = [], 0, 0
    service = estimate_banked if banked_service else estimate
    for page in pages:
        costs = {cmd.name: service(cmd) for cmd in page}
        if None in costs.values():
            return pages, None
        order, baseline, estimate_after = screen_tile_order(page,costs,trials=96 if banked_service else 32)
        selected.append(order)
        before += baseline
        predicted += estimate_after
    diagnostics = dict(control=before, candidate=predicted,
                       selected=100*(before-predicted) >= minimum_gain_percent*before)
    return (tuple(selected) if diagnostics['selected'] else pages), diagnostics


def screen_program(program, *, minimum_gain_percent=2, banked_service=False):
    """Screen a complete compiled graph using its existing DDR allocation."""
    pages, diagnostics = choose_geometry_order(
        program.pages, minimum_gain_percent=minimum_gain_percent, banked_service=banked_service)
    if diagnostics is None or not diagnostics['selected']:
        return program, diagnostics
    out = program.output_value
    arena = getattr(out, 'arena', None)
    if arena is None:
        arena = out.source.arena
    if arena.image is not program.image:
        raise ValueError('Graph program lost its source arena')
    arena.encode(pages)
    return replace(program, pages=pages), diagnostics
