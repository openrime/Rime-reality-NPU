"""Plan BF16 matrix tiles for the OpenNPU candidate with grouped 128-bit banks."""
from dataclasses import dataclass

WORD_BYTES = 16
GROUP_BANKS = 4
GROUP_ROW_BYTES = WORD_BYTES * GROUP_BANKS
WEIGHT_BYTES = 8192 * GROUP_ROW_BYTES
TENSOR_BYTES = 10240 * GROUP_ROW_BYTES


def align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class GroupedMatrixTile:
    rows: int
    columns: int
    k: int

    @property
    def a_pitch(self):
        # Cover the final rounded A read even on an exact-K command.
        return align(2 * self.k, GROUP_ROW_BYTES)

    @property
    def b_bytes(self):
        # Pair-major B, one group row for two K and sixteen columns.
        return ((self.k + 1) // 2) * (align(self.columns, 16) // 16) * GROUP_ROW_BYTES

    @property
    def c_pitch(self):
        return align(4 * self.columns, GROUP_ROW_BYTES)

    @property
    def c_base(self):
        return self.rows * self.a_pitch

    @property
    def tensor_bytes(self):
        return self.c_base + self.rows * self.c_pitch

    def layout(self, slot):
        if slot not in (0, 1) or self.b_bytes > WEIGHT_BYTES or self.tensor_bytes > TENSOR_BYTES:
            raise ValueError('The matrix tile exceeds its weight or tensor group')
        return {
            'a': (f'X{slot}', 0, self.c_base),
            'b': (f'W{slot}', 0, self.b_bytes),
            'c': (f'X{slot}', self.c_base, self.tensor_bytes),
        }


def tile_matrix(rows, columns, k):
    """Split rows and columns without changing the dot product's K sequence."""
    if min(rows, columns, k) < 1:
        raise ValueError('Matrix tile dimensions must be positive')
    bytes_per_panel = ((k + 1) // 2) * GROUP_ROW_BYTES
    max_panels = WEIGHT_BYTES // bytes_per_panel
    if max_panels < 1:
        raise ValueError('One sixteen-column B panel exceeds the weight group')
    for first_column in range(0, columns, max_panels * 16):
        width = min(columns - first_column, max_panels * 16)
        probe = GroupedMatrixTile(1, width, k)
        row_step = TENSOR_BYTES // (probe.a_pitch + probe.c_pitch)
        if row_step < 1:
            raise ValueError('One input row and its output exceed the tensor group')
        if row_step < rows:
            # Leave a partial matrix row group only at the logical end.
            row_step = max(8, row_step // 8 * 8) if row_step >= 8 else row_step
        for first_row in range(0, rows, row_step):
            height = min(rows - first_row, row_step)
            yield first_row, first_column, GroupedMatrixTile(height, width, k)
