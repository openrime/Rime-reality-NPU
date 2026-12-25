"""SRAM phases for the shared COMP two-operand read port."""

from opennpu.lowering.matmul import align


def phase_delta(first_bytes, second_bytes, columns, *, broadcast=False):
    """Return the byte displacement for disjoint requests or no preference.

    The row reader consumes eight elements per issue from four 16-byte
    banks. A broadcast of up to 512 elements uses the local replay cache.
    """
    if first_bytes not in (2, 4) or first_bytes != second_bytes or (broadcast and columns <= 512):
        return None
    return 8 * first_bytes


def fit_phase(start, size, limit, alignment, preferences):
    """Find the cheapest bank phase in a free interval, preserving alignment."""
    candidates = range(align(start, alignment), min(start + 64, limit - size + 1), alignment)
    return min(candidates, key=lambda address: sum(
        (address - preferred) % 64 not in allowed for preferred, allowed in preferences
    ), default=None)


def phase_preferences(other, displacement):
    """A one-bank request accepts any different initial bank phase."""
    return other, (16, 32, 48) if displacement == 16 else (32,)
