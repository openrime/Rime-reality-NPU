"""Encode a OpenNPU grouped page in topological order, little endian, 64 bytes per record."""

import struct

from opennpu.scheduler.engine_graph import Engine, lower_engine_graph
from opennpu.isa.task_table import encode_grouped_task_table


def encode_grouped_page(commands, payload_bytes):
    """Return (PE, COMP, DMA) record counts and the contiguous record bytes.

    payload_bytes(cmd) encodes the lane's 56-byte operand descriptor. The
    other eight bytes are derived from the same commands' physical accesses.
    Credit numbers start over at each fully drained page boundary.
    """
    commands = tuple(commands)
    if not 1 <= len(commands) <= 256:
        raise ValueError('A grouped page must contain 1 to 256 commands')
    queues = lower_engine_graph(commands)
    counts = tuple(len(queues[lane]) for lane in Engine)
    lanes = {lane: iter(queue) for lane, queue in queues.items()}
    records = bytearray()
    for command in commands:
        entry = next(lanes[command.engine])
        payload = payload_bytes(command)
        if not isinstance(payload, (bytes, bytearray)) or len(payload) != 56:
            raise ValueError(f'{command.name} needs a 56-byte grouped operand descriptor')
        word = (int(command.engine) << 56 | entry.write_groups << 52 | entry.read_groups << 48
                | entry.wait[2] << 32 | entry.wait[1] << 16 | entry.wait[0])
        records.extend(word.to_bytes(8, 'little'))
        records.extend(payload)
    return counts, bytes(records)


def encode_command_page(commands):
    """Encode the canonical 14-word payload carried by grouped TileCommands."""
    def payload(command):
        words = command.payload
        if not 1 <= len(words) <= 14 or any(type(word) is not int or not 0 <= word < 1 << 32
                                            for word in words):
            raise ValueError(f'{command.name} needs 1–14 unsigned descriptor words')
        return struct.pack('<14I', *words, *([0] * (14-len(words))))

    return encode_grouped_page(commands, payload)


def write_grouped_program(image, pages, *, table_address, command_base, payload_base,
                          allow_trailing_records=False):
    """Place the wire program table below the operands and encode its command locations."""
    pages = tuple(pages)
    if not pages or not 0 <= table_address < payload_base <= len(image):
        raise ValueError('Expected nonempty grouped pages and a reserved DDR program region')
    table_end = table_address + 128 * len(pages)
    if table_end > payload_base:
        raise ValueError('Grouped page table overlaps DDR operands')
    cursor = max(command_base, table_end)
    encoded = [encode_command_page(page) for page in pages]
    code_bytes = sum(len(records) for _, records in encoded)
    if cursor + code_bytes > payload_base:
        if not allow_trailing_records:
            raise ValueError('Grouped program overlaps DDR operands')
        cursor = (len(image) + 63) & ~63
        if cursor + code_bytes > 0x80000000:
            raise ValueError('Grouped program exceeds the DDR aperture')
    locations = []
    for counts, records in encoded:
        locations.append((cursor, counts))
        cursor += len(records)
    table = encode_grouped_task_table(table_address, locations)
    if cursor > len(image):
        image.extend(bytes(cursor-len(image)))
    for (start, _), (_, records) in zip(locations, encoded, strict=True):
        image[start:start+len(records)] = records
    image[table_address:table_address+len(table)] = table
    return tuple(locations)
