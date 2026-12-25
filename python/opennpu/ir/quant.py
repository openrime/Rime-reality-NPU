"""Opt-in OpenNPU hardware/v5 W4-g32 quantization, packing, and Narrow-M 4x32 Dual-Slice PE lowering.

Strictly opt-in via `--weight-quant w4_g32`. NEVER emitted under default frozen OpenNPU (`bf16`) mode.
Bit-for-bit matched to `hardware/v5/rtl/device_w4_b_panel_reader.sv` and `core_grouped_record_check.sv`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand
from opennpu.ir.graph_ir import Tensor
from opennpu.ir.storage import DDRValue, GraphStorage
from opennpu.isa.commands import GROUPS, broadcast_bias, dma_rows, dma_transfer
from opennpu.lowering.matmul import align
from opennpu.ir.bf16_striped_numpy import fp32_binary_bits, striped_matmul


def fp32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """IEEE-754 RNE FP32 -> BF16 uint16 matching OpenNPU hardware."""
    u = np.ascontiguousarray(x, dtype='<f4').view('<u4')
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    nan_mask = ((u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & ((u & np.uint32(0x007FFFFF)) != 0)
    out = (rounded >> 16).astype('<u2')
    return np.where(nan_mask, np.uint16(0x7FC0), out)


def bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype='<u2').astype('<u4') << 16).view('<f4')


def w4_dequant_exact_u16(q_i8: np.ndarray, scale_u16: np.ndarray) -> np.ndarray:
    """0-ULP bit-exact software model of RTL `device_w4_bf16_dequant` (INT4 [-8..+7] * BF16 -> RNE BF16)."""
    q = (q_i8.astype(np.int32) & 0xF)
    s_u = scale_u16.astype(np.uint32)
    s_sign = (s_u >> 15) & 1
    s_exp = (s_u >> 7) & 0xFF
    s_mant = s_u & 0x7F
    q_sign = (q >> 3) & 1
    o_sign = q_sign ^ s_sign
    mag = np.where(q_sign != 0, (16 - q) & 0xF, q)  # 0..8
    sig_s = 0x80 | s_mant
    prod = mag.astype(np.uint32) * sig_s.astype(np.uint32)  # 0..2040

    m10 = (prod & (1 << 10)) != 0
    m9 = (~m10) & ((prod & (1 << 9)) != 0)
    m8 = (~m10) & (~m9) & ((prod & (1 << 8)) != 0)

    shift = np.where(m10, 3, np.where(m9, 2, np.where(m8, 1, 0)))
    mant_raw = np.where(
        m10, (prod >> 3) & 0x7F,
        np.where(m9, (prod >> 2) & 0x7F, np.where(m8, (prod >> 1) & 0x7F, prod & 0x7F)),
    )
    guard = np.where(m10, (prod >> 2) & 1, np.where(m9, (prod >> 1) & 1, np.where(m8, prod & 1, 0)))
    sticky = np.where(m10, ((prod & 3) != 0).astype(np.uint32), np.where(m9, (prod & 1), 0))

    round_inc = ((guard != 0) & ((sticky != 0) | ((mant_raw & 1) != 0))).astype(np.uint32)
    mant_rnd = mant_raw + round_inc
    exp_out = s_exp + shift + (mant_rnd >> 7)
    normal_res = np.where(
        exp_out >= 255,
        (o_sign << 15) | (0xFF << 7),
        (o_sign << 15) | ((exp_out & 0xFF) << 7) | (mant_rnd & 0x7F),
    )
    inf_nan = np.where(s_mant != 0, 0x7FC0, (o_sign << 15) | (0xFF << 7))
    res = np.where((q == 0) | (s_exp == 0), 0, np.where(s_exp == 0xFF, inf_nan, normal_res))
    return res.astype('<u2')


def quantize_pack_w4_b_panel(w_fp32_kn: np.ndarray) -> tuple[bytes, np.ndarray, float]:
    """Quantize `[K, N]` FP32 weight -> `(packed_w4_bytes, w_deq_u16_kn, weight_cosine)`.

    Layout matches `device_w4_b_panel_reader.sv`: `[N/32, K/32, 9 * 64B]` (`576 B` per `32x32` block):
      - Line 0 (64 B): 32 x BF16 per-column scales
      - Lines 1..8 (512 B): 32 K-steps x 32 columns x 4-bit two's-complement nibbles (even col low nibble)
    """
    w = np.ascontiguousarray(w_fp32_kn, dtype='<f4')
    k_dim, n_dim = w.shape
    if k_dim < 32 or k_dim % 32 != 0 or n_dim < 32 or n_dim % 32 != 0:
        raise ValueError(f'W4-g32 requires K>=32, N>=32, K%32==0, N%32==0, got {(k_dim, n_dim)}')
    groups = k_dim // 32
    w_g = w.reshape(groups, 32, n_dim)
    amax = np.max(np.abs(w_g), axis=1)  # [G, N]
    scales_fp32 = np.where(amax > 0.0, amax / 7.0, 1.0 / 128.0).astype('<f4')
    scales_u16 = fp32_to_bf16_u16_rne(scales_fp32)  # [G, N]
    scales_eff = bf16_u16_to_fp32(scales_u16)
    q_i8 = np.clip(np.round(w_g / scales_eff[:, None, :]), -8, 7).astype(np.int8)

    w_deq_u16 = w4_dequant_exact_u16(q_i8, scales_u16[:, None, :]).reshape(k_dim, n_dim)
    w_deq_f = bf16_u16_to_fp32(w_deq_u16)
    cos = float(np.dot(w.ravel(), w_deq_f.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_deq_f) + 1e-12))

    out = bytearray()
    for p in range(n_dim // 32):
        c0, c1 = p * 32, (p + 1) * 32
        for g in range(groups):
            out.extend(np.ascontiguousarray(scales_u16[g, c0:c1], dtype='<u2').tobytes())
            qg = (q_i8[g, :, c0:c1].astype(np.uint8) & 0xF)  # [32, 32]
            packed = (qg[:, 0::2] | (qg[:, 1::2] << 4)).astype(np.uint8)  # [32, 16] = 512 B
            out.extend(np.ascontiguousarray(packed).tobytes())
    expected_bytes = (n_dim // 32) * groups * 576
    assert len(out) == expected_bytes
    return bytes(out), w_deq_u16, cos


def w4_panel_bytes(k: int, n: int) -> int:
    return (n // 32) * (k // 32) * 576


def device_w4_projection(
    name: str,
    *,
    m: int,
    n: int,
    k: int,
    a_group: str,
    b_group: str,
    c_group: str,
    a: int,
    b: int,
    c: int,
    c_stride: int,
    bf16: bool = False,
) -> TileCommand:
    """Emit OpenNPU v5 `OP2` (`flags[4]=1`) W4-g32 4x32 Dual-Slice Vector-GEMV command."""
    if not (0 < m <= 65535 and (m <= 4 or m % 4 == 0)):
        raise ValueError(f'OpenNPU v5 W4 OP2 requires M<=4 or M%4==0, got M={m}')
    if not (32 <= k <= 12288 and k % 32 == 0 and 32 <= n <= 65535 and n % 32 == 0):
        raise ValueError(f'OpenNPU v5 W4 OP2 requires K,N multiples of 32 (>=32), got K={k}, N={n}')
    if a_group not in GROUPS[2:] or b_group not in GROUPS[:2] or c_group not in GROUPS[2:]:
        raise ValueError('OpenNPU v5 W4 OP2 expects A/C in X0/X1 and B in W0/W1')
    result_row = (2 if bf16 else 4) * n
    if not (result_row <= c_stride < (1 << 20) and c_stride % 16 == 0):
        raise ValueError(f'Invalid c_stride={c_stride} for result_row={result_row}')
    if (a | b) % 64 != 0 or c % 16 != 0:
        raise ValueError(f'Unaligned W4 OP2 addresses a={a} b={b} c={c}')
    a_size = m * 2 * k
    b_size = w4_panel_bytes(k, n)
    c_size = (m - 1) * c_stride + result_row
    if a + a_size > CAPACITY[a_group] or b + b_size > CAPACITY[b_group] or c + c_size > CAPACITY[c_group]:
        raise ValueError(f'W4 OP2 footprint exceeds SRAM capacity: A={a+a_size} B={b+b_size} C={c+c_size}')
    op_a = Span(a_group, a, a + a_size)
    op_b = Span(b_group, b, b + b_size)
    op_c = Span(c_group, c, c + c_size)
    if a_group == c_group and max(op_a.start, op_c.start) < min(op_a.end, op_c.end):
        raise ValueError('W4 OP2 output aliases input A on same X bank')
    flags = (
        int(a_group == 'X1')
        | (int(b_group == 'W1') << 1)
        | (int(c_group == 'X1') << 2)
        | (int(bf16) << 3)
        | (1 << 4)  # cmd_w4 = 1 (hardware/v5)
    )
    payload = (2, flags, (n << 16) | m, k, a, b, c, c_stride)
    return TileCommand(name, Engine.PE, payload, (op_a, op_b), (op_c,))


@dataclass(frozen=True)
class W4LinearOp:
    """Opt-in OpenNPU v5 W4-g32 quantized Linear `[M, K] @ [N, K]^T (+ bias)` using `OP2 flags[4]=1`."""

    inputs: tuple[str, ...]  # (x_bf16 [M, K],) or (x_bf16, bias_fp32)
    output: Tensor           # [M, N] FP32 or a folded BF16 cast
    k_dim: int
    n_dim: int
    chunk_n: int
    w4_chunks: tuple[bytes, ...]     # Packed W4 panels for each N-chunk
    chunk_widths: tuple[int, ...]    # Column width of each N-chunk (multiple of 32)
    bias_fp32_bytes: bytes | None = None
    weight_cosine: float = 1.0


def lower_w4_linear(
    op: W4LinearOp,
    *,
    x_val: DDRValue,
    storage: GraphStorage,
    page_limit: int = 256,
    overlap: bool = True,
) -> tuple[list[tuple], DDRValue, dict[str, Any]]:
    """Lower W4LinearOp with double-buffered weights and tile-local M padding."""
    from opennpu.frontend.lowlevel import _pack_pages

    m_total = x_val.rows
    k_dim = op.k_dim
    n_dim = op.n_dim
    in_rb = 2 * k_dim
    bf16 = op.output.dtype == 'bf16'
    if bf16 and op.bias_fp32_bytes is not None:
        raise ValueError('W4 bias requires an FP32 accumulator')
    out_rb = op.output.row_bytes
    storage.require(x_val, m_total, in_rb)

    # Place W4 weight panels and optional bias in DDR
    chunk_addrs = [storage.place(ch) for ch in op.w4_chunks]
    bias_ddr = storage.place(op.bias_fp32_bytes) if op.bias_fp32_bytes is not None else None
    dst = storage.allocate(m_total, out_rb)

    # Compute row tile size fitting A + C (+ bias + bias_out if bias present) inside X0
    x_cap = min(CAPACITY['X0'], CAPACITY['X1'])
    bias_overhead = align(out_rb, 64) if bias_ddr is not None else 0
    per_row_bytes = in_rb + (2 * out_rb if bias_ddr is not None else out_rb)
    if m_total <= 4:
        m_tile = m_total
    else:
        max_rows = max(4, ((x_cap - bias_overhead - 256) // per_row_bytes) & ~3)
        # Align a two-tile wave with the row-wise consumers on X0/X1.
        if overlap and 16 < m_total <= 32:
            max_rows = min(max_rows, 16)
        m_tile = min(m_total, max_rows)

    tag = op.output.name
    commands: list[TileCommand] = []
    peak_x = 0
    weight_bytes_total = sum(len(ch) for ch in op.w4_chunks)

    for tile_idx, r0 in enumerate(range(0, m_total, m_tile)):
        cnt = min(m_tile, m_total - r0)
        x_grp = f'X{tile_idx % 2 if overlap else 0}'
        tt = f'{tag}.t{tile_idx}'

        # OP2 masks a single short group. Larger tiles need complete
        # groups of four. Only the live prefix reaches bias and DDR.
        pe_rows = cnt if cnt <= 4 else align(cnt, 4)
        s_a = 0
        s_c = align(s_a + pe_rows * in_rb, 64)
        s_b = align(s_c + pe_rows * out_rb, 64)
        s_y = align(s_b + out_rb, 64) if bias_ddr is not None else s_c
        need_x = (s_y + cnt * out_rb) if bias_ddr is not None else s_b
        if need_x > CAPACITY[x_grp]:
            raise ValueError(f'W4LinearOp SRAM workspace {need_x} exceeds {x_grp} capacity')
        peak_x = max(peak_x, need_x)

        commands.append(dma_rows(
            f'{tt}.x_ld', group=x_grp, sram=s_a,
            ddr=x_val.address + r0 * x_val.pitch,
            rows=cnt, row_bytes=in_rb, sram_pitch=in_rb, ddr_pitch=x_val.pitch,
        ))
        if pe_rows > cnt:
            size = (pe_rows - cnt) * in_rb
            commands.append(dma_transfer(
                f'{tt}.pad', group=x_grp, sram=s_a + cnt * in_rb,
                ddr=storage.place(bytes(size)), size=size,
            ))
        if bias_ddr is not None:
            commands.append(dma_transfer(
                f'{tt}.b_ld', group=x_grp, sram=s_b, ddr=bias_ddr, size=out_rb,
            ))

        col_off = 0
        for ci, (w_addr, ch_bytes, ch_n) in enumerate(zip(chunk_addrs, op.w4_chunks, op.chunk_widths, strict=True)):
            w_grp = f'W{ci % 2 if overlap else 0}'
            commands.append(dma_transfer(
                f'{tt}.w{ci}.ld', group=w_grp, sram=0, ddr=w_addr, size=len(ch_bytes),
            ))
            commands.append(device_w4_projection(
                f'{tt}.w{ci}.pe', m=pe_rows, n=ch_n, k=k_dim,
                a_group=x_grp, b_group=w_grp, c_group=x_grp,
                a=s_a, b=0, c=s_c + col_off * (2 if bf16 else 4), c_stride=out_rb, bf16=bf16,
            ))
            col_off += ch_n

        out_sram = s_c
        if bias_ddr is not None:
            commands.append(broadcast_bias(
                f'{tt}.bias', group=x_grp, rows=cnt, columns=n_dim,
                a=s_c, bias=s_b, c=s_y, a_stride=out_rb, b_stride=0, c_stride=out_rb, bf16=False,
            ))
            out_sram = s_y

        commands.append(dma_rows(
            f'{tt}.st', group=x_grp, sram=out_sram,
            ddr=dst.address + r0 * dst.pitch,
            rows=cnt, row_bytes=out_rb, sram_pitch=out_rb, ddr_pitch=dst.pitch, store=True,
        ))

    pages = _pack_pages(commands, page_limit=page_limit, overlap=overlap)
    return pages, dst, dict(
        isa_extension='op2_w4_g32_dual_slice',
        m=m_total, k=k_dim, n=n_dim,
        w4_weight_bytes=weight_bytes_total,
        bf16_weight_bytes=2 * k_dim * n_dim,
        weight_compression_x=round((2 * k_dim * n_dim) / weight_bytes_total, 3),
        weight_cosine=round(op.weight_cosine, 6),
        peak_x_bytes=peak_x, commands=len(commands), pages=len(pages),
    )


def eval_w4_linear(
    x_u16: np.ndarray,
    w_deq_u16_nk: np.ndarray,
    bias_u32: np.ndarray | None = None,
) -> np.ndarray:
    """0-ULP bit-exact software reference for OpenNPU v5 W4LinearOp."""
    y_u32 = striped_matmul(x_u16, w_deq_u16_nk)
    if bias_u32 is not None:
        b_row = np.broadcast_to(bias_u32.reshape(1, -1), y_u32.shape)
        y_u32 = fp32_binary_bits(y_u32, b_row, operation='add')
    return y_u32
