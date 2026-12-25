"""wire format v2 task-table entries for grouped command pages, in DDR byte order."""

from opennpu.isa.profile import OPENNPU_WIRE_MAGIC
import struct


def encode_grouped_task_table(table_address, pages, *, ddr_limit=0x80000000):
    """Encode 128-byte headers for (command_address, (PE, COMP, DMA)) pages."""
    pages = tuple(pages)
    if not 0 < ddr_limit <= 1 << 32:
        raise ValueError('DDR limit must fit the physical address port')
    if (not pages or table_address < 0 or table_address % 64
            or table_address + len(pages)*128 > ddr_limit):
        raise ValueError('Invalid grouped task-table extent')
    table = bytearray()
    for address, counts in pages:
        pe, comp, dma = counts
        total = pe + comp + dma
        if min(pe, comp, dma) < 0 or not 1 <= total <= 256:
            raise ValueError('Invalid grouped page counts')
        if address < 0 or address % 16 or address + 64*total > ddr_limit:
            raise ValueError('Invalid grouped command extent')
        table.extend(struct.pack('<6I104x', OPENNPU_WIRE_MAGIC, 2, address, total, pe | comp << 16, dma))
    return bytes(table)
