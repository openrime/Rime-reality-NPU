"""Compile coordinate-indexed axial RoPE into the OpenNPU half-split COMP format."""

from dataclasses import dataclass
import math
import struct

from opennpu.isa.numeric import float_to_fp32_bits, fp32_to_bf16_bits


@dataclass(frozen=True)
class AxialRoPE:
    """The i-th pair uses channels i and i+D/2 and one coordinate axis."""

    query_positions: tuple[tuple[int, int], ...]
    key_positions: tuple[tuple[int, int], ...]
    pair_axes: tuple[int, ...]
    inverse_frequencies: tuple[float, ...]

    def tables(self, queries, keys, width):
        if (width % 32 or len(self.pair_axes) != width//2
                or len(self.inverse_frequencies) != width//2
                or any(type(a) is not int or a not in (0, 1) for a in self.pair_axes)
                or any(type(f) not in (float, int) or not 0 < f <= 1
                       for f in self.inverse_frequencies)):
            raise ValueError('Axial RoPE requires aligned half-split pairs and inverse frequencies in (0,1]')
        for positions, rows in ((self.query_positions, queries), (self.key_positions, keys)):
            if (len(positions) != rows or any(len(row) != 2 or
                    any(type(v) is not int or not -(1<<31) <= v < 1<<31 for v in row)
                    for row in positions)):
                raise ValueError('Axial RoPE requires one signed 2D coordinate per token')

        def encode(positions):
            cosine, sine, negative_sine = bytearray(), bytearray(), bytearray()
            for row in positions:
                angles = [row[axis]*inv for axis, inv in
                          zip(self.pair_axes, self.inverse_frequencies, strict=True)]
                c = [fp32_to_bf16_bits(float_to_fp32_bits(math.cos(t))) for t in angles]
                s = [fp32_to_bf16_bits(float_to_fp32_bits(math.sin(t))) for t in angles]
                cosine.extend(struct.pack('<'+'H'*width, *(c+c)))
                sine.extend(struct.pack('<'+'H'*width, *(s+s)))
                negative_sine.extend(struct.pack('<'+'H'*width, *([x^0x8000 for x in s]*2)))
            return bytes(cosine), bytes(sine), bytes(negative_sine)

        q = encode(self.query_positions)
        return q, q if self.query_positions == self.key_positions else encode(self.key_positions)
