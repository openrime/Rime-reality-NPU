"""Choose the first W panel for two row stripes sharing streamed weights."""


def paired_panel_widths(width, depth, limit, tile_rows):
    """Account for the second X load before the next W DMA can run.

    Model the single-return-port DPB1 service at 208 wire bytes per 256
    expanded bytes. Compare equal record counts and 16-column PE panels.
    A saturated PE stripe pair issues up to 256 useful MACs per shell cycle.
    """
    base = tuple(min(limit, width - i) for i in range(0, width, limit))
    count = len(base)
    if count < 2 or width % 16 or limit % 16:
        return base

    def exposed(sizes):
        # Common PE work and the first X load are identical.
        def weight(n):
            return 64 + (2 * depth * n * 13 + 255) // 256

        pending = weight(sizes[0])
        for i, (prev, n) in enumerate(zip(sizes, sizes[1:])):
            other_x = (2 * tile_rows * depth + 15) // 16 + 32 if i == 0 else 0
            pe = 2 * tile_rows * depth * prev // 256
            pending += max(0, weight(n) + other_x - pe)
        return pending

    best, score = base, exposed(base)
    for first in range(max(16, width - (count - 1) * limit), limit, 16):
        q, extra = divmod((width - first) // 16, count - 1)
        if not q:
            continue
        # Smaller panels first, leaving the largest DMA the longest PE overlap.
        sizes = (first,) + (16*q,) * (count-1-extra) + (16*(q+1),) * extra
        if sizes[-1] > limit:
            continue
        projected = exposed(sizes)
        if projected < score:
            best, score = sizes, projected
    return best
