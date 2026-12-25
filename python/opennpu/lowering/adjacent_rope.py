"""Lower a typed adjacent-pair RoPE with SRAM coefficients to the ARP1 COMP profile.

The input is the BF16 result of its graph producer. Each active pair (u,v)
has one FP32 cosine c and sine s. The real operations are u*c and v*(-s),
and the imaginary operations are v*c and u*s, in that order. Every product
and subsequent sum rounds independently to FP32, followed by BF16 RNE at
the output. Negation flips the FP32 sine sign bit. Prefix rows copy BF16
bits verbatim. Each final SRAM word writes only its live byte strobes.
"""
from dataclasses import dataclass
from typing import Literal


CAPABILITY = 'opennpu.comp.rope.adjacent-bf16-fp32-table.arp1.v1'
PROFILE = 'opennpu.rope.adjacent-bf16-fp32-mul-add-rne-bf16.v1'
ARP1 = int.from_bytes(b'ARP1', 'little')
COMMON = 0x4e315331


def _u32(value, field):
    if type(value) is not int or not 0 <= value < 1 << 32:
        raise ValueError(f'{field} must be an unsigned 32-bit integer')


@dataclass(frozen=True)
class RowView:
    """A placed graph tensor with contiguous lanes and a byte stride between rows.

    For a coefficient table, rows counts *logical active rows*. Zero stride
    reuses the same physical row. extent includes the last 16-byte bus word.
    """
    dtype: Literal['bf16', 'fp32']
    rows: int
    columns: int
    base: int
    stride: int

    def extent(self, *, dtype, rows, columns, capacity, broadcast=False):
        if self.dtype != dtype or self.rows != rows or self.columns != columns:
            raise ValueError(f'Expected {dtype} view of shape ({rows}, {columns})')
        for name in ('rows', 'columns', 'base', 'stride'):
            _u32(getattr(self, name), name)
        if self.base % 16 or self.stride % 16:
            raise ValueError('Row bases and strides must be aligned to 16 bytes')
        row_bytes = columns * (2 if dtype == 'bf16' else 4)
        padded = (row_bytes + 15) & ~15
        if rows > 1 and self.stride < padded and not (broadcast and self.stride == 0):
            raise ValueError('Overlapping successive rows require explicit coefficient broadcast')
        end = self.base + (rows-1)*self.stride + padded if rows else self.base
        if end > capacity:
            raise ValueError('View exceeds the physical SRAM capacity')
        return self.base, end


@dataclass(frozen=True)
class AdjacentRoPE:
    """Single-head rotation after producer scheduling and before serialization.

    Source and destination are [all rows, 2*pairs]. Table row zero is the
    first rotated row. The destination owns an out-of-place physical span.
    Read-only inputs may alias. One operation can be reused for each Q/K head.
    """
    source: RowView
    output: RowView
    cosine: RowView
    sine: RowView
    prefix_rows: int
    numeric_profile: str = PROFILE

    def lower(self, *, capacity: int, target: str, tag: int = 0) -> tuple[int, ...]:
        """Produce the 16 words for Page.emit from geometry and placement alone."""
        if target != CAPABILITY or self.numeric_profile != PROFILE:
            raise ValueError('ARP1 requires its adjacent pair target and numeric profile')
        _u32(tag, 'tag')
        if tag > 0xffff:
            raise ValueError('Tag exceeds 16 bits')
        if type(capacity) is not int or not 16 <= capacity <= 1 << 32 or capacity % 16:
            raise ValueError('Expected a whole-word SRAM capacity within the address space')
        rows, columns = self.source.rows, self.source.columns
        _u32(rows, 'rows')
        _u32(columns, 'columns')
        _u32(self.prefix_rows, 'prefix')
        if not rows or not columns or columns % 2 or self.prefix_rows > rows:
            raise ValueError('Expected positive even channels and a prefix within the input')
        pairs = columns//2
        active = rows - self.prefix_rows
        source = self.source.extent(dtype='bf16', rows=rows, columns=columns, capacity=capacity)
        dest = self.output.extent(dtype='bf16', rows=rows, columns=columns, capacity=capacity)
        inputs = [source]
        for table in (self.cosine, self.sine):
            span = table.extent(dtype='fp32', rows=active, columns=pairs,
                                broadcast=True, capacity=capacity)
            if active:
                inputs.append(span)
        if any(dest[0] < end and start < dest[1] for start, end in inputs):
            raise ValueError('The output must own a span disjoint from every live input')
        return (COMMON, 1, 11, tag, self.source.base, self.output.base,
                self.cosine.base, self.sine.base, rows, pairs, self.prefix_rows,
                self.source.stride, self.output.stride, self.cosine.stride, self.sine.stride, ARP1)
