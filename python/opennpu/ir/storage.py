"""Program-owned DDR tensor storage for composed grouped graph lowering."""

from dataclasses import dataclass

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.matmul import align
from opennpu.isa.page import encode_command_page, write_grouped_program
from opennpu.isa.task_table import encode_grouped_task_table


@dataclass(frozen=True)
class DDRValue:
    """A live tensor range in an arena. Its bytes may be produced on device."""

    arena: 'GraphStorage'
    address: int
    rows: int
    row_bytes: int
    pitch: int

    def columns(self, offset, row_bytes):
        if (offset < 0 or row_bytes <= 0 or offset + row_bytes > self.row_bytes
                or (offset | row_bytes) % 16):
            raise ValueError('Column view must fit complete AXI beats in the tensor')
        return DDRValue(self.arena, self.address + offset, self.rows, row_bytes, self.pitch)

    def row_slice(self, first, count):
        if not 0 <= first < first+count <= self.rows:
            raise ValueError('Row slice exceeds its backing tensor')
        return DDRValue(self.arena, self.address+first*self.pitch,count,self.row_bytes,self.pitch)

    def overlaps(self, other):
        """Compare enclosing address ranges in the same arena."""
        end = self.address+(self.rows-1)*self.pitch+self.row_bytes
        other_end = other.address+(other.rows-1)*other.pitch+other.row_bytes
        return (self.arena is other.arena
                and self.address < other_end and other.address < end)


@dataclass(frozen=True)
class ResidentRows:
    """BF16 row view in a producer-owned X allocation."""

    group: str
    address: int
    rows: int
    row_bytes: int
    pitch: int
    lease_base: int

    def __post_init__(self):
        if (self.group not in ('X0', 'X1') or self.rows < 1
                or not 0 <= self.lease_base <= self.address
                or not 0 < self.row_bytes <= self.pitch
                or (self.lease_base | self.address | self.row_bytes | self.pitch) % 32
                or self.address + (self.rows - 1)*self.pitch + self.row_bytes > CAPACITY[self.group]):
            raise ValueError('Invalid resident BF16 view')

    def columns(self, offset, row_bytes):
        if offset < 0 or offset + row_bytes > self.row_bytes:
            raise ValueError('Column view exceeds resident producer')
        return ResidentRows(self.group, self.address + offset, self.rows,
                            row_bytes, self.pitch, self.lease_base)


@dataclass(frozen=True)
class IndexedRows:
    """Read-only logical row view with indices known at compilation."""
    source: DDRValue
    indices: tuple[int, ...]

    def __post_init__(self):
        if not self.indices or any(type(i) is not int or not 0 <= i < self.source.rows
                                   for i in self.indices):
            raise ValueError('Static row index outside the table')

    def runs(self, start, count):
        """Yield output row, source row and length of each consecutive run."""
        rows = self.indices[start:start+count]
        if len(rows) != count:
            raise ValueError('Static row view does not cover the requested extent')
        i = 0
        while i < count:
            j = i + 1
            while j < count and rows[j] == rows[i] + j - i:
                j += 1
            yield i, rows[i], j-i
            i = j


@dataclass(frozen=True)
class ScatteredRows(IndexedRows):
    """Writable row view with a distinct physical destination for each row."""

    def __post_init__(self):
        super().__post_init__()
        if len(set(self.indices)) != len(self.indices):
            raise ValueError('Static output rows must be distinct')

    @property
    def rows(self):
        return len(self.indices)

    @property
    def row_bytes(self):
        return self.source.row_bytes

    @property
    def address(self):
        """Base of the backing frame. Use runs to address logical rows."""
        return self.source.address


class GraphStorage:
    """Separate generated descriptor storage from static and runtime tensors."""

    def __init__(self, *, table=0x5fc0, payload_base=0x40000):
        if table % 64 or not 0 <= table < payload_base <= 0x80000000:
            raise ValueError('Invalid grouped DDR address space')
        self.table, self.payload_base = table, payload_base
        self.image = bytearray(payload_base)
        self.locations = ()

    def place(self, raw):
        start = align(len(self.image), 64)
        if start + len(raw) > 0x80000000:
            raise ValueError('Graph operands exceed grouped DDR aperture')
        self.image.extend(bytes(start - len(self.image)))
        self.image.extend(raw)
        return start

    def allocate(self, rows, row_bytes, *, physical_rows=None, fill=0xa5):
        physical_rows = rows if physical_rows is None else physical_rows
        if not 0 < rows <= physical_rows or row_bytes <= 0 or row_bytes % 16:
            raise ValueError('Invalid DDR tensor allocation')
        addr = self.place(bytes([fill]) * (rows * row_bytes)
                          + bytes((physical_rows - rows) * row_bytes))
        return DDRValue(self, addr, rows, row_bytes, row_bytes)

    def require(self, value, rows, row_bytes):
        if (value.arena is not self or value.rows != rows or value.row_bytes != row_bytes
                or value.address % 16 or value.pitch % 16 or value.pitch < row_bytes
                or not self.payload_base <= value.address
                or value.address + (rows-1)*value.pitch + row_bytes > len(self.image)):
            raise ValueError('DDR tensor view does not match the live graph binding')
        return value

    def require_output(self, value, rows, row_bytes):
        if isinstance(value, ScatteredRows):
            self.require(value.source, value.source.rows, row_bytes)
            if value.rows != rows:
                raise ValueError('Static output view does not match the graph row count')
            return value
        return self.require(value, rows, row_bytes)

    def encode(self, pages):
        self.locations = write_grouped_program(
            self.image, pages, table_address=self.table,
            command_base=self.table + 128 * len(pages),
            payload_base=self.payload_base, allow_trailing_records=True)
        return self.locations

    def rewrite_page_order(self, pages):
        """Replace records in their existing slots after reordering within pages."""
        encoded = [encode_command_page(page) for page in pages]
        if (len(encoded) != len(self.locations)
                or any(counts != old_counts for (counts, _), (_, old_counts)
                       in zip(encoded, self.locations))):
            raise ValueError('Page reorder changed the encoded engine counts')
        for (_, records), (address, _) in zip(encoded, self.locations):
            self.image[address:address + len(records)] = records

    def replace_encoded_pages(self, original, candidate, *, allow_shrink=False):
        """Replace a finalized schedule using its existing descriptor extent."""
        if (not self.locations or len(original) != len(self.locations) or not candidate or
                (len(candidate) > len(original) if allow_shrink else len(candidate) != len(original))):
            raise ValueError('Replacement page count does not match the encoded program budget')
        start = self.locations[0][0]
        cursor = start
        for page, (address, counts) in zip(original, self.locations, strict=True):
            expected_counts, expected_records = encode_command_page(page)
            if (address != cursor or counts != expected_counts
                    or self.image[address:address+len(expected_records)] != expected_records):
                raise ValueError('Original pages no longer match the encoded descriptor region')
            cursor += len(expected_records)
        old_table = encode_grouped_task_table(self.table, self.locations)
        table_end = self.table+len(old_table)
        if (table_end > min(start, self.payload_base) or cursor > len(self.image)
                or self.image[self.table:table_end] != old_table
                or start < self.payload_base < cursor):
            raise ValueError('Original page table or descriptor placement is invalid')
        records = bytearray()
        locations = []
        for page in candidate:
            counts, data = encode_command_page(page)
            locations.append((start+len(records), counts))
            records.extend(data)
        if start+len(records) > cursor or (not allow_shrink and start+len(records) != cursor):
            raise ValueError('Replacement exceeds the existing descriptor region')
        table = encode_grouped_task_table(self.table, locations)
        self.image[start:start+len(records)] = records
        self.image[self.table:self.table+len(table)] = table
        self.locations = tuple(locations)
