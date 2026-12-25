"""Half-split RoPE over FP32 projection results and FP32 coefficient tables."""

from dataclasses import dataclass
import hashlib
import struct
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY, Span
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer
from opennpu.lowering.matmul import align
from opennpu.lowering.rope import PROFILE

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class HalfSplitRoPEOp:
    """FP32 non-FMA rotation, followed by one BF16 RNE at the output.

    Supports both standard 1D half-split RoPE (`segment_widths=()`) and arbitrary
    k-D Axial RoPE (`segment_widths=(w0, w1, ...)` with `sum(segment_widths) == head_width`
    and every `w_i % 16 == 0`) directly in `[T, H*D]` token-major layout with zero
    `HeadLayoutOp`, `SliceColsOp`, or `ConcatColsOp` round-trips.
    """

    inputs: tuple[str, str, str]  # projection, cosine, sine
    output: 'Tensor'
    head_width: int
    profile: str = PROFILE
    hw_profile: str = 'opennpu_v1'
    segment_widths: tuple[int, ...] = ()


def _build_v10_half_split_rope_imem(
    seg_half_vecs: tuple[int, ...],
    *,
    bf16_out: bool = True,
) -> tuple[tuple[int, ...], dict]:
    """Emit 1-OP21-per-head VRF/RowBuf-resident 2-Wide Half-Split / k-D Axial RoPE microprogram (`0 VS_DRAIN`).

    Inputs:
      - AGU0: `x` `[rows, D]` FP32 (row stride = `source_pitch`)
      - AGU1: packed `[cos_s0 | sin_s0 | cos_s1 | sin_s1 | ...]` `[rows, D]` FP32 (row stride = `scalar1 = head_bytes`)
      - AGU3: `out` `[rows, D]` BF16 or FP32 (row stride = `output_pitch`)
    For each axial segment `h_s` in `seg_half_vecs`, computes:
      `y_lo = RN32(RN32(x_lo * cos) + RN32(x_hi * (-sin)))`
      `y_hi = RN32(RN32(x_hi * cos) + RN32(x_lo * sin))`
    (with BF16 RNE store iff `bf16_out=True`, else exact FP32 store).
    Arithmetic contract (`NEW-P2-01`): Hardware `OP_VFMA` in `device_vpu_8lane_top.sv:558-578` executes
    on Execution Unit 0 as a two-stage rounded FP32 pipeline (`mul_pipe4` -> `mul_od` FP32 -> `add_fast6`),
    NOT single-rounding IEEE-754 FMA; thus `RN32(RN32(a * b) + c)` matches RTL bit-for-bit (0 ULP),
    including on the cancellation vector `a = 1 + 2^-23, b = 1 - 2^-23, c = -1 -> 0.0`.
    """
    from opennpu.lowering.vpu_microcode import (
        VCHAIN_A_BYPASS,
        VCHAIN_RB_S0,
        VCHAIN_S0_VLD0,
        VCHAIN_VST_NONE,
        VPUHardwareAssembler,
        schedule_vpu_2wide_dual_issue,
    )

    a = VPUHardwareAssembler()
    a.loop_begin(0, 1)
    if all(h <= 4 for h in seg_half_vecs):
        # Every axial segment fits directly in V0..V15 (`x_lo` saved to RB[0..h-1] while computing `y_lo`)!
        for h in seg_half_vecs:
            for k in range(h):
                a.vld(k, 0, bf16=False)
            for k in range(h):
                a.vrst(k, k)
            for k in range(h):
                a.vld(h + k, 0, bf16=False)
            for k in range(h):
                a.vld(2 * h + k, 1, bf16=False)
            for k in range(h):
                a.vld(3 * h + k, 1, bf16=False)
            for k in range(h):
                a.vmul(k, k, 2 * h + k)
            for k in range(h):
                a.vfma(k, h + k, 3 * h + k, k, neg_b=True)
            for k in range(h):
                a.vst(3, k, bf16=bf16_out)
            for k in range(h):
                a.vrld(k, k)
            for k in range(h):
                a.vmul(h + k, h + k, 2 * h + k)
            for k in range(h):
                a.vfma(h + k, k, 3 * h + k, h + k)
            for k in range(h):
                a.vst(3, h + k, bf16=bf16_out)
    elif len(seg_half_vecs) == 1:
        # Arbitrary wide 1D head (`h = head_width // 16` up to 128 -> `hd <= 2048` in ONLY ~24 IMEM words!):
        # Stage entire `x` (`2h` vecs) & `[cos|sin]` (`2h` vecs) into RowBuf[0..4h-1], then run two
        # hardware `loop_begin(1, h, subop=1)` (`step=16` -> `l1_ov_cnt == cols/16 == h`) loops!
        h = seg_half_vecs[0]
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0,
            tap_rb=VCHAIN_RB_S0, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, rb_base_off=0)
        a.vchain_run(agu_dst=3, src0=1, rb_base_off=2 * h)
        # Low half: `y_lo[i] = x_lo[i] * cos[i] + x_hi[i] * (-sin[i])` for i = 0..h-1
        a.loop_begin(1, h, subop=1)
        a.vrld(0, 0)
        a.vrld(1, h)
        a.vrld(2, 2 * h)
        a.vrld(3, 3 * h)
        a.vmul(0, 0, 2)
        a.vfma(0, 1, 3, 0, neg_b=True)
        a.vst(3, 0, bf16=bf16_out)
        a.loop_end(1, no_reset=True)
        # High half: `y_hi[i] = x_hi[i] * cos[i] + x_lo[i] * sin[i]` for i = 0..h-1
        a.loop_begin(1, h, subop=1)
        a.vrld(0, 0)
        a.vrld(1, h)
        a.vrld(2, 2 * h)
        a.vrld(3, 3 * h)
        a.vmul(1, 1, 2)
        a.vfma(1, 0, 3, 1)
        a.vst(3, 1, bf16=bf16_out)
        a.loop_end(1, no_reset=True)
    else:
        # Wide multi-segment axial fallback (caller enforces `len(words) <= 64` IMEM64 capacity bound)
        tot_h = sum(seg_half_vecs)
        a.vchain_cfg(
            stage_a=VCHAIN_A_BYPASS, s0_src=VCHAIN_S0_VLD0,
            tap_rb=VCHAIN_RB_S0, sink_vst=VCHAIN_VST_NONE,
        )
        a.vchain_run(agu_dst=3, src0=0, rb_base_off=0)
        a.vchain_run(agu_dst=3, src0=1, rb_base_off=2 * tot_h)
        seg_base = 0
        for h in seg_half_vecs:
            for off in range(0, h, 4):
                c = min(4, h - off)
                for k in range(c):
                    a.vrld(k, seg_base + off + k)
                    a.vrld(4 + k, seg_base + h + off + k)
                    a.vrld(8 + k, 2 * tot_h + seg_base + off + k)
                    a.vrld(12 + k, 2 * tot_h + seg_base + h + off + k)
                for k in range(c):
                    a.vmul(k, k, 8 + k)
                for k in range(c):
                    a.vfma(k, 4 + k, 12 + k, k, neg_b=True)
                for k in range(c):
                    a.vst(3, k, bf16=bf16_out)
            for off in range(0, h, 4):
                c = min(4, h - off)
                for k in range(c):
                    a.vrld(k, seg_base + off + k)
                    a.vrld(4 + k, seg_base + h + off + k)
                    a.vrld(8 + k, 2 * tot_h + seg_base + off + k)
                    a.vrld(12 + k, 2 * tot_h + seg_base + h + off + k)
                for k in range(c):
                    a.vmul(4 + k, 4 + k, 8 + k)
                for k in range(c):
                    a.vfma(4 + k, k, 12 + k, 4 + k)
                for k in range(c):
                    a.vst(3, 4 + k, bf16=bf16_out)
            seg_base += 2 * h
    a.loop_end(0)
    a.halt()
    return schedule_vpu_2wide_dual_issue(tuple(a.code), any2_pipes=False)


def lower_half_split_rope(op, source, cosine, sine, output, *, max_tile_rows, overlap):
    """Lower head-half (or multi-segment axial) views: 1-OP21-per-head VRF-fused on matrix/v10, or OpenNPU OP13."""
    width = op.head_width
    segs = tuple(op.segment_widths) if getattr(op, 'segment_widths', ()) else (width,)
    if width <= 0 or width % 16 != 0 or sum(segs) != width or any(w <= 0 or w % 16 != 0 for w in segs):
        raise ValueError(f'Invalid HalfSplitRoPEOp segment_widths={segs} for head_width={width}')
    half = width // 2
    half_bytes = 4 * half
    head_bytes = 4 * width
    if source.row_bytes <= 0 or source.row_bytes % head_bytes != 0:
        raise ValueError(
            f'HalfSplitRoPEOp source.row_bytes={source.row_bytes} must be a positive multiple of 4*head_width={head_bytes}'
        )
    heads = source.row_bytes // head_bytes
    bf16_out = (getattr(op.output, 'dtype', 'bf16') == 'bf16')
    out_elem_bytes = 2 if bf16_out else 4
    expected_out_rb = heads * width * out_elem_bytes
    if output.rows != source.rows or output.row_bytes != expected_out_rb:
        raise ValueError(
            f'HalfSplitRoPEOp output geometry ({output.rows}, {output.row_bytes}B) != '
            f'expected ({source.rows}, {expected_out_rb}B, bf16_out={bf16_out})'
        )
    if cosine.rows != source.rows or sine.rows != source.rows or cosine.row_bytes != half_bytes or sine.row_bytes != half_bytes:
        raise ValueError(
            f'HalfSplitRoPEOp cos/sin geometry cos=({cosine.rows},{cosine.row_bytes}B), '
            f'sin=({sine.rows},{sine.row_bytes}B) != expected ({source.rows},{half_bytes}B)'
        )
    source_pitch = source.row_bytes
    output_pitch = output.row_bytes

    hw_profile = getattr(op, 'hw_profile', 'opennpu_v1')
    seg_half_vecs = tuple((w // 2) // 8 for w in segs)
    tot_half_vecs = sum(seg_half_vecs)
    can_v10_geom = (
        hw_profile in ('matrix', 'stream', 'opennpu_v1')
        and 1 <= min(seg_half_vecs)
        and (4 * tot_half_vecs <= 512)  # RowBuf holds 512 x 8-elem vectors
        and source_pitch <= 0xFFFF
        and output_pitch <= 0xFFFF
        and head_bytes <= 0xFFFF
    )
    v10_words: tuple[int, ...] | None = None
    if can_v10_geom:
        cand_words, _ = _build_v10_half_split_rope_imem(seg_half_vecs, bf16_out=bf16_out)
        # Strict proven IMEM64 capacity bound (`<= 64` words) before committing to V10 fast path!
        if len(cand_words) <= 64:
            v10_words = cand_words

    if v10_words is not None:
        from opennpu.isa.contract import (
            OP21_AUX_DTYPE_META_VALID,
            make_op20_command,
            make_op21_command,
        )
        words = v10_words
        imem_raw = b''.join(struct.pack('<Q', int(w)) for w in words)
        imem_pad = (-len(imem_raw)) % 16
        imem_ddr = int(source.arena.place(imem_raw + bytes(imem_pad)))
        khash = int.from_bytes(
            hashlib.sha256(f'v10_hsrope_{seg_half_vecs}_{int(bf16_out)}:'.encode() + imem_raw).digest()[:4], 'little'
        ) or 1

        # Precompute segment offsets in element & byte coordinates
        seg_specs: list[tuple[int, int, int, int]] = []  # (seg_idx, seg_w, col_off, half_off)
        col_off = 0
        for s_i, seg_w in enumerate(segs):
            seg_specs.append((s_i, seg_w, col_off, col_off // 2))
            col_off += seg_w

        # Zero scratch SRAM needed (no neg_sin, no direct/cross buffers!): only x + out + [cos|sin]!
        row_bytes = source_pitch + output_pitch + head_bytes
        tile_rows = min(max_tile_rows, (CAPACITY['X0'] - 256) // row_bytes)
        if not tile_rows:
            raise ValueError('Half-split RoPE cannot place one token in the X bank')

        for tile, first in enumerate(range(0, source.rows, tile_rows)):
            rows = min(tile_rows, source.rows - first)
            group = f'X{tile % 2 if overlap else 0}'
            tag = f'{op.output.name}.{first}'
            x_base = 0
            out_base = align(x_base + rows * source_pitch, 64)
            cs_base = align(out_base + rows * output_pitch, 64)

            yield dma_rows(
                tag + '.x', group=group, sram=x_base,
                ddr=source.address + first * source.pitch,
                rows=rows, row_bytes=source.row_bytes, sram_pitch=source.row_bytes,
                ddr_pitch=source.pitch,
            )
            # Pack [cos_s0 | sin_s0 | cos_s1 | sin_s1 | ...] side-by-side in `cs_base` (stride `head_bytes`)
            for s_i, seg_w, c_off, h_off in seg_specs:
                seg_hb = 4 * (seg_w // 2)
                sfx = '' if len(seg_specs) == 1 else f'.s{s_i}'
                yield dma_rows(
                    f'{tag}.cos{sfx}', group=group, sram=cs_base + c_off * 4,
                    ddr=cosine.address + first * cosine.pitch + h_off * 4,
                    rows=rows, row_bytes=seg_hb, sram_pitch=head_bytes,
                    ddr_pitch=cosine.pitch,
                )
                yield dma_rows(
                    f'{tag}.sin{sfx}', group=group, sram=cs_base + c_off * 4 + seg_hb,
                    ddr=sine.address + first * sine.pitch + h_off * 4,
                    rows=rows, row_bytes=seg_hb, sram_pitch=head_bytes,
                    ddr_pitch=sine.pitch,
                )

            ld_name = f'{tag}.rope_ld_imem'
            yield make_op20_command(
                ld_name, ddr_src_byte=imem_ddr, imem_dst_word=0,
                num_words=len(words), kernel_hash32=khash, hp4_burst=True, invalidate_tag=(tile == 0),
            )
            cs_span = Span(group, cs_base, cs_base + rows * head_bytes)
            out_head_bytes = out_elem_bytes * width
            for head in range(heads):
                x_h = x_base + head * head_bytes
                o_h = out_base + head * out_head_bytes
                x_end = x_h + (rows - 1) * source_pitch + head_bytes
                o_end = o_h + (rows - 1) * output_pitch + out_head_bytes
                yield make_op21_command(
                    f'{tag}.h{head}.rope',
                    x_group=group, start_pc=0, imem_words=len(words), kernel_hash32=khash,
                    rows=rows, cols=width,
                    reads=(Span(group, x_h, x_end), cs_span),
                    writes=(Span(group, o_h, o_end),),
                    in_row_stride_bytes=source_pitch, out_row_stride_bytes=output_pitch,
                    scalar1_f32_bits=head_bytes,
                    bf16_in=False, bf16_out=bf16_out,
                    in1_u8_mask=True, use_inst_dtype=True,
                    kernel_kind='ROPE',
                    aux_meta=OP21_AUX_DTYPE_META_VALID,
                    after=(ld_name,) if head == 0 else (),
                )
            yield dma_rows(
                tag + '.out', group=group, sram=out_base,
                ddr=output.address + first * output.pitch,
                rows=rows, row_bytes=output.row_bytes, sram_pitch=output.row_bytes,
                ddr_pitch=output.pitch, store=True,
            )
        return

    # Frozen OpenNPU fallback: one shared coefficient row and its negated sine per token, plus
    # direct/cross product scratch reused across heads (supports both 1D and multi-segment axial).
    row_bytes = source_pitch + output_pitch + 3 * half_bytes + 2 * head_bytes
    tile_rows = min(max_tile_rows, (CAPACITY['X0'] - half_bytes) // row_bytes)
    if not tile_rows:
        raise ValueError('Half-split RoPE cannot place one token in the X bank')
    minus_one = source.arena.place(b'\x00\x00\x80\xbf' * half)

    def transfer(name, value, first, rows, group, address, *, store=False):
        return dma_rows(name, group=group, sram=address,
                        ddr=value.address + first * value.pitch,
                        rows=rows, row_bytes=value.row_bytes, sram_pitch=value.row_bytes,
                        ddr_pitch=value.pitch, store=store)

    for tile, first in enumerate(range(0, source.rows, tile_rows)):
        rows = min(tile_rows, source.rows - first)
        group = f'X{tile % 2 if overlap else 0}'
        tag = f'{op.output.name}.{first}'
        x_base = 0
        out_base = rows * source_pitch
        cos_base = out_base + rows * output_pitch
        sin_base = cos_base + rows * half_bytes
        neg_base = sin_base + rows * half_bytes
        direct = neg_base + rows * half_bytes
        cross = direct + rows * head_bytes
        factor = cross + rows * head_bytes

        def binary(name, columns, a, b, c, a_pitch, b_pitch, c_pitch, *, mul=False, narrow=False):
            return broadcast_bias(f'{tag}.{name}', group=group, rows=rows, columns=columns,
                                  a=a, bias=b, c=c, a_stride=a_pitch, b_stride=b_pitch,
                                  c_stride=c_pitch, multiply=mul, bf16=narrow)

        yield transfer(tag + '.x', source, first, rows, group, x_base)
        yield transfer(tag + '.cos', cosine, first, rows, group, cos_base)
        yield transfer(tag + '.sin', sine, first, rows, group, sin_base)
        yield dma_transfer(tag + '.neg_factor', group=group, sram=factor, ddr=minus_one, size=half_bytes)
        yield binary('negative_sine', half, sin_base, factor, neg_base, half_bytes, 0, half_bytes, mul=True)
        for head in range(heads):
            col_off = 0
            for s_i, seg_w in enumerate(segs):
                seg_half = seg_w // 2
                seg_hb = 4 * seg_half
                h_off = (col_off // 2) * 4
                sfx = '' if len(segs) == 1 else f'.s{s_i}'
                x = x_base + head * head_bytes + col_off * 4
                out = out_base + head * (out_elem_bytes * width) + col_off * out_elem_bytes
                d_s = direct + col_off * 4
                c_s = cross + col_off * 4
                yield binary(f'{head}{sfx}.direct_low', seg_half, x, cos_base + h_off, d_s,
                             source_pitch, half_bytes, head_bytes, mul=True)
                yield binary(f'{head}{sfx}.direct_high', seg_half, x + seg_hb, cos_base + h_off, d_s + seg_hb,
                             source_pitch, half_bytes, head_bytes, mul=True)
                yield binary(f'{head}{sfx}.cross_low', seg_half, x + seg_hb, neg_base + h_off, c_s,
                             source_pitch, half_bytes, head_bytes, mul=True)
                yield binary(f'{head}{sfx}.cross_high', seg_half, x, sin_base + h_off, c_s + seg_hb,
                             source_pitch, half_bytes, head_bytes, mul=True)
                yield binary(f'{head}{sfx}.result', seg_w, d_s, c_s, out,
                             head_bytes, head_bytes, output_pitch, narrow=bf16_out)
                col_off += seg_w
        yield transfer(tag + '.out', output, first, rows, group, out_base, store=True)
