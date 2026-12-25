"""Typed exact BF16/FP32 Top1 reduction, before public opcode allocation."""
from dataclasses import dataclass
import struct

MAGIC = 0x4E315431  # N1T1; N1A1 is already used by residual Add.


@dataclass(frozen=True)
class ArgmaxProgram:
    count: int
    input_base: int
    output_base: int
    dtype: str = 'fp32'
    tag: int = 0

    def validate(self, capacity=1 << 20):
        for name in ('count', 'input_base', 'output_base', 'tag'):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 0xFFFFFFFF:
                raise ValueError(name)
        if self.count == 0 or self.tag > 0xFFFF or self.dtype not in ('fp32', 'bf16'):
            raise ValueError('count/tag/dtype')
        if (self.input_base | self.output_base) & 15:
            raise ValueError('16byte alignment')
        end = self.input_base + ((self.count * (4 if self.dtype == 'fp32' else 2) + 15) & ~15)
        output_end = self.output_base + 16
        if end > capacity or output_end > capacity:
            raise ValueError('SRAM span')
        if self.output_base < end and self.input_base < output_end:
            raise ValueError('input/output alias')
        return self

    def to_words(self, capacity=1 << 20):
        self.validate(capacity)
        return (MAGIC, 1, self.count, self.input_base, self.output_base,
                int(self.dtype == 'fp32'), self.tag, *([0] * 9))

    def to_bytes(self, capacity=1 << 20):
        return struct.pack('<16I', *self.to_words(capacity))

    @classmethod
    def from_bytes(cls, data, capacity=1 << 20):
        if len(data) != 64:
            raise ValueError('64byte descriptor required')
        w = struct.unpack('<16I', data)
        if w[:2] != (MAGIC, 1) or w[5] not in (0, 1) or any(w[7:]):
            raise ValueError('N1T1 header/flags/reserved')
        return cls(w[2], w[3], w[4], 'fp32' if w[5] else 'bf16', w[6]).validate(capacity)
