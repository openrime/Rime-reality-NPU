"""Lay out BF16 B panels for two K positions per four-bank SRAM read."""

from opennpu.lowering.affine18 import Affine18


def pack_b_pairs(*, k, n, source, destination, k_stride, n_stride, capacity=1 << 20):
    """Lower B[K, N] to B[K/2, N/16, 2, 16] with no padding."""
    if k % 2 or n % 16:
        raise ValueError('Paired B panels require even K and complete 16-column tiles')
    if destination % 64:
        raise ValueError('Paired B panels start on a four-bank boundary')
    return Affine18((k // 2, n // 16, 2, 16),
                    (2 * k_stride, 16 * n_stride, k_stride, n_stride),
                    2, source, destination, capacity).validate()
