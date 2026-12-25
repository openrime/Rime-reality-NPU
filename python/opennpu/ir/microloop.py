"""Opt-in 2D Micro-Loop Compression Analyzer & Real `hardware/v6` Executable Emitter.

Exact bit-level ABI match to `rtl/device_micro_loop_sequencer.sv` and
`rtl/core_grouped_task_table.sv`:
  - Literal packets: 1..4 16B beats (`beat0[63:60]==0`, `beat0[59:58]==extra_beats`)
  - 1D Micro-Loop (`opcode 32`, `beat[63:58]==32`, 16B / 1 beat): up to 3 independent 32-bit word strides
    across any of the 16 32-bit words of a 512-bit wire format v2 record, emitting 1..256 additional records.
  - 2D Nested Micro-Loop (`opcode 33`, `beat0[63:58]==33`, 32B / 2 beats): up to 3 independent inner
    32-bit strides + up to 3 independent outer 32-bit strides, emitting `outer*inner - 1` additional records.
  - Compact page header: `rec_field = total_records | 0x80000000`, `phys_beats` (`uint16` at +22B)
    satisfying `0 < phys_beats < total_records * 4` (stored in-place at the exact original `prog_addr`,
    leaving ALL weights/inputs/outputs/relocations untouched!).

Every compressed page is mandatorily replayed through `decode_v6_microloop_stream` (a bit-exact Python
model of `device_micro_loop_sequencer.sv`) and asserted 100% byte-identical to the uncompressed 64B records.
Micro-loop emission is opt-in.
"""

from __future__ import annotations

from opennpu.isa.profile import OPENNPU_WIRE_MAGIC
import struct
from typing import Any


def _unpack_record(raw: bytes) -> tuple[int, int, int, tuple[int, ...]]:
    ctl, op, flags = struct.unpack_from('<QII', raw, 0)
    args = struct.unpack_from('<12I', raw, 16)
    return ctl, op, flags, args


def _reconstruct_1d(base: tuple[int, int, int, tuple[int, ...]], strides: tuple[int, ...], count: int) -> list[bytes]:
    ctl, op, flags, args = base
    out: list[bytes] = []
    for k in range(count):
        cur_args = tuple((a + k * s) & 0xFFFFFFFF for a, s in zip(args, strides, strict=True))
        out.append(struct.pack('<QII12I', ctl, op, flags, *cur_args))
    return out


def _reconstruct_2d(
    base: tuple[int, int, int, tuple[int, ...]],
    stride_i: tuple[int, ...],
    stride_j: tuple[int, ...],
    count_i: int,
    count_j: int,
) -> list[bytes]:
    ctl, op, flags, args = base
    out: list[bytes] = []
    for i in range(count_i):
        for j in range(count_j):
            cur_args = tuple(
                (a + i * si + j * sj) & 0xFFFFFFFF
                for a, si, sj in zip(args, stride_i, stride_j, strict=True)
            )
            out.append(struct.pack('<QII12I', ctl, op, flags, *cur_args))
    return out


def _signed_delta(a: int, b: int) -> int:
    d = (b - a) & 0xFFFFFFFF
    return d - 0x100000000 if d >= 0x80000000 else d


def _compress_page_records(raw_records: list[bytes]) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Analyze a page's 64-byte records into exact 1D/2D affine Micro-Loop descriptors + lossless replay."""
    runs_1d: list[dict[str, Any]] = []
    n = len(raw_records)
    i = 0
    while i < n:
        r0 = _unpack_record(raw_records[i])
        if i + 1 < n:
            r1 = _unpack_record(raw_records[i + 1])
            if r1[:3] == r0[:3]:
                st = tuple(_signed_delta(a, b) for a, b in zip(r0[3], r1[3], strict=True))
                cnt = 2
                while i + cnt < n:
                    rk = _unpack_record(raw_records[i + cnt])
                    if rk[:3] != r0[:3]:
                        break
                    if any(((a + cnt * s) & 0xFFFFFFFF) != cur for a, s, cur in zip(r0[3], st, rk[3], strict=True)):
                        break
                    cnt += 1
                runs_1d.append(dict(kind='1d', base=r0, stride_j=st, count_j=cnt, count_i=1, stride_i=(0,) * 12))
                i += cnt
                continue
        runs_1d.append(dict(kind='raw', base=r0, stride_j=(0,) * 12, count_j=1, count_i=1, stride_i=(0,) * 12))
        i += 1

    descs: list[dict[str, Any]] = []
    m = len(runs_1d)
    k = 0
    while k < m:
        d0 = runs_1d[k]
        if d0['count_j'] >= 2 and k + 1 < m:
            d1 = runs_1d[k + 1]
            if (d1['base'][:3] == d0['base'][:3]
                    and d1['count_j'] == d0['count_j']
                    and d1['stride_j'] == d0['stride_j']):
                si = tuple(_signed_delta(a, b) for a, b in zip(d0['base'][3], d1['base'][3], strict=True))
                ci = 2
                while k + ci < m:
                    dk = runs_1d[k + ci]
                    if (dk['base'][:3] != d0['base'][:3]
                            or dk['count_j'] != d0['count_j']
                            or dk['stride_j'] != d0['stride_j']):
                        break
                    if any(((a + ci * s) & 0xFFFFFFFF) != cur for a, s, cur in zip(d0['base'][3], si, dk['base'][3], strict=True)):
                        break
                    ci += 1
                descs.append(dict(
                    kind='2d_affine', op=d0['base'][1], flags=d0['base'][2],
                    base=d0['base'], count_i=ci, count_j=d0['count_j'],
                    stride_i=si, stride_j=d0['stride_j'],
                    expanded_records=ci * d0['count_j'],
                ))
                k += ci
                continue
        descs.append(dict(
            kind='1d_affine' if d0['count_j'] >= 2 else 'single',
            op=d0['base'][1], flags=d0['base'][2],
            base=d0['base'], count_i=1, count_j=d0['count_j'],
            stride_i=(0,) * 12, stride_j=d0['stride_j'],
            expanded_records=d0['count_j'],
        ))
        k += 1

    replayed: list[bytes] = []
    for d in descs:
        if d['kind'] == '2d_affine':
            replayed.extend(_reconstruct_2d(d['base'], d['stride_i'], d['stride_j'], d['count_i'], d['count_j']))
        else:
            replayed.extend(_reconstruct_1d(d['base'], d['stride_j'], d['count_j']))
    return descs, replayed


def analyze_microloop_2d_image(image_bytes: bytes, *, table_addr: int, pages: int) -> dict[str, Any]:
    """Analyze an wire format v2 binary image for hardware/v6 2D Micro-Loop compression & lossless replay."""
    total_records = 0
    total_descriptors = 0
    loop_2d_count = 0
    loop_1d_count = 0
    single_count = 0
    all_lossless = True
    top_loops: list[dict[str, Any]] = []

    for pi in range(pages):
        hdr = struct.unpack_from('<4I4H', image_bytes, table_addr + pi * 128)
        pc, rec_field = hdr[2], hdr[3]
        nrecs = rec_field & 0x7FFFFFFF
        if rec_field & 0x80000000:
            phys_beats = hdr[7]
            beats = [image_bytes[pc + b * 16: pc + (b + 1) * 16] for b in range(phys_beats)]
            raw_recs = decode_v6_microloop_stream(beats)
            if len(raw_recs) != nrecs:
                all_lossless = False
        else:
            raw_recs = [image_bytes[pc + ri * 64: pc + (ri + 1) * 64] for ri in range(nrecs)]
        descs, replayed = _compress_page_records(raw_recs)
        if replayed != raw_recs:
            all_lossless = False
        total_records += nrecs
        total_descriptors += len(descs)
        for d in descs:
            if d['kind'] == '2d_affine':
                loop_2d_count += 1
            elif d['kind'] == '1d_affine':
                loop_1d_count += 1
            else:
                single_count += 1
            if d['expanded_records'] >= 4:
                top_loops.append(dict(
                    page=pi, kind=d['kind'], op=d['op'], flags=d['flags'],
                    count_i=d['count_i'], count_j=d['count_j'],
                    expanded_records=d['expanded_records'],
                ))

    top_loops.sort(key=lambda x: -x['expanded_records'])
    raw_fetch_bytes = total_records * 64
    compressed_fetch_bytes = (loop_2d_count + loop_1d_count) * 128 + single_count * 64
    return dict(
        pages=pages,
        raw_records=total_records,
        descriptor_count=total_descriptors,
        loop_2d_descriptors=loop_2d_count,
        loop_1d_descriptors=loop_1d_count,
        single_records=single_count,
        record_compression_x=round(total_records / max(1, total_descriptors), 3),
        raw_fetch_bytes=raw_fetch_bytes,
        compressed_fetch_bytes=compressed_fetch_bytes,
        fetch_bytes_compression_x=round(raw_fetch_bytes / max(1, compressed_fetch_bytes), 3),
        lossless_bit_exact=all_lossless,
        top_loops=top_loops[:10],
    )


# ---------------------------------------------------------------------------
# Real executable `hardware/v6` Micro-Loop encoder & bit-exact RTL decoder
# ---------------------------------------------------------------------------

def encode_literal_beats(rec64: bytes) -> list[bytes]:
    """Encode a 64B wire format v2 record into 1..4 16B literal beats (`beat0[63:60]==0`, `[59:58]==extra`)."""
    if len(rec64) != 64:
        raise ValueError(f'Expected 64B wire format v2 record, got {len(rec64)}B')
    if (rec64[7] & 0xFC) != 0:
        raise ValueError(f'Standard wire format v2 record byte[7] upper bits must be zero, got {rec64[7]:#x}')
    beats = [rec64[i:i + 16] for i in range(0, 64, 16)]
    extra = 3
    while extra > 0 and beats[extra] == b'\x00' * 16:
        extra -= 1
    b0 = bytearray(beats[0])
    b0[7] = (b0[7] & 0x03) | ((extra & 0x3) << 2)
    return [bytes(b0)] + beats[1:1 + extra]


def encode_loop1d_beat(count: int, edits: list[tuple[int, int]]) -> bytes:
    """Encode a 16B (1-beat) `hardware/v6` 1D Micro-Loop packet (`opcode 32`, emits `count` records)."""
    if not (1 <= count <= 256) or not (0 <= len(edits) <= 3):
        raise ValueError(f'Invalid 1D loop count={count}, edits={len(edits)}')
    idxs = [idx for idx, _ in edits]
    if len(set(idxs)) != len(idxs) or any(not (0 <= idx <= 15) for idx in idxs):
        raise ValueError(f'Invalid 1D edit word indices {idxs}')
    e = list(edits) + [(0, 0)] * (3 - len(edits))
    (i0, s0), (i1, s1), (i2, s2) = e[0], e[1], e[2]
    w0 = s0 & 0xFFFFFFFF
    w1 = (
        (i0 & 0xF)
        | ((i1 & 0xF) << 4)
        | ((i2 & 0xF) << 8)
        | ((len(edits) & 0x3) << 12)
        | (((count - 1) & 0xFF) << 16)
        | (32 << 26)
    )
    w2 = s1 & 0xFFFFFFFF
    w3 = s2 & 0xFFFFFFFF
    return struct.pack('<4I', w0, w1, w2, w3)


def encode_loop2d_beats(
    outer_count: int,
    inner_count: int,
    in_edits: list[tuple[int, int]],
    out_edits: list[tuple[int, int]],
    *,
    pingpong: bool = False,
) -> list[bytes]:
    """Encode a 32B (2-beat) `hardware/v6` 2D Nested Micro-Loop packet (`opcode 33`)."""
    if not (1 <= outer_count <= 256 and 1 <= inner_count <= 256):
        raise ValueError(f'Invalid 2D counts outer={outer_count} inner={inner_count}')
    if outer_count == 1 and inner_count == 1:
        raise ValueError('2D Micro-Loop requires outer_count*inner_count >= 2')
    if len(in_edits) > 3 or len(out_edits) > 3:
        raise ValueError(f'2D Micro-Loop supports <=3 inner & <=3 outer edits')
    in_idxs = [idx for idx, _ in in_edits]
    out_idxs = [idx for idx, _ in out_edits]
    if len(set(in_idxs)) != len(in_idxs) or any(not (0 <= x <= 15) for x in in_idxs):
        raise ValueError(f'Invalid 2D inner indices {in_idxs}')
    if len(set(out_idxs)) != len(out_idxs) or any(not (0 <= x <= 15) for x in out_idxs):
        raise ValueError(f'Invalid 2D outer indices {out_idxs}')
    ie = list(in_edits) + [(0, 0)] * (3 - len(in_edits))
    oe = list(out_edits) + [(0, 0)] * (3 - len(out_edits))
    (ii0, is0), (ii1, is1), (ii2, is2) = ie[0], ie[1], ie[2]
    (oi0, os0), (oi1, os1), (oi2, os2) = oe[0], oe[1], oe[2]
    b0_w0 = is0 & 0xFFFFFFFF
    b0_w1 = (
        (ii0 & 0xF)
        | ((len(out_edits) & 0x3) << 4)
        | ((len(in_edits) & 0x3) << 6)
        | (((outer_count - 1) & 0xFF) << 8)
        | (((inner_count - 1) & 0xFF) << 16)
        | (33 << 26)
    )
    b0_w2 = is1 & 0xFFFFFFFF
    b0_w3 = is2 & 0xFFFFFFFF
    b1_w0 = (
        (ii1 & 0xF)
        | ((ii2 & 0xF) << 4)
        | ((oi0 & 0xF) << 8)
        | ((oi1 & 0xF) << 12)
        | ((oi2 & 0xF) << 16)
        | ((1 if pingpong else 0) << 20)
    )
    b1_w1 = os0 & 0xFFFFFFFF
    b1_w2 = os1 & 0xFFFFFFFF
    b1_w3 = os2 & 0xFFFFFFFF
    return [
        struct.pack('<4I', b0_w0, b0_w1, b0_w2, b0_w3),
        struct.pack('<4I', b1_w0, b1_w1, b1_w2, b1_w3),
    ]


def decode_v6_microloop_stream(beats: list[bytes]) -> list[bytes]:
    """Bit-exact Python model of `rtl/device_micro_loop_sequencer.sv`."""
    out: list[bytes] = []
    have_template = False
    prev = [0] * 16
    row_base = [0] * 16
    bi = 0
    nb = len(beats)

    def _swap_pair(g: int) -> int:
        return ((g & 0x3) << 2) | ((g >> 2) & 0x3)

    def _apply_pingpong(words: list[int], src_prev: list[int]) -> None:
        rg = (src_prev[1] >> 16) & 0xF
        wg = (src_prev[1] >> 20) & 0xF
        words[1] = (words[1] & ~0x00FF0000) | (_swap_pair(rg) << 16) | (_swap_pair(wg) << 20)

    while bi < nb:
        b0 = beats[bi]
        if len(b0) != 16:
            raise ValueError(f'Beat {bi} length {len(b0)} != 16')
        w0, w1, w2, w3 = struct.unpack('<4I', b0)
        tag6 = (w1 >> 26) & 0x3F
        tag4 = (w1 >> 28) & 0xF
        if tag4 == 0:
            extra = (w1 >> 26) & 0x3
            if bi + extra >= nb:
                raise ValueError('Truncated literal packet')
            prev = [0] * 16
            prev[0] = w0
            prev[1] = w1 & 0x03FFFFFF
            prev[2] = w2
            prev[3] = w3
            for p in range(1, extra + 1):
                pw = struct.unpack('<4I', beats[bi + p])
                prev[4 * p: 4 * p + 4] = list(pw)
            out.append(struct.pack('<16I', *prev))
            have_template = True
            bi += 1 + extra
        elif tag6 == 32:
            if not have_template or ((w1 >> 24) & 0x3) != 0 or ((w1 >> 14) & 0x3) != 0:
                raise ValueError('Malformed 1D micro-loop beat')
            in_edits = (w1 >> 12) & 0x3
            idx = [w1 & 0xF, (w1 >> 4) & 0xF, (w1 >> 8) & 0xF]
            if (in_edits >= 2 and idx[0] == idx[1]) or (in_edits == 3 and (idx[0] == idx[2] or idx[1] == idx[2])):
                raise ValueError('Duplicate 1D edit index')
            strd = [w0, w2, w3]
            cnt = ((w1 >> 16) & 0xFF) + 1
            for _ in range(cnt):
                nxt = list(prev)
                for ei in range(in_edits):
                    nxt[idx[ei]] = (prev[idx[ei]] + strd[ei]) & 0xFFFFFFFF
                prev = nxt
                out.append(struct.pack('<16I', *prev))
            bi += 1
        elif tag6 == 33:
            if not have_template or bi + 1 >= nb or ((w1 >> 24) & 0x3) != 0:
                raise ValueError('Malformed 2D micro-loop beat0')
            inner_m1 = (w1 >> 16) & 0xFF
            outer_m1 = (w1 >> 8) & 0xFF
            if inner_m1 == 0 and outer_m1 == 0:
                raise ValueError('Malformed 2D micro-loop zero trip count')
            in_edits = (w1 >> 6) & 0x3
            out_edits = (w1 >> 4) & 0x3
            ii0 = w1 & 0xF
            in_str = [w0, w2, w3]

            bw0, bw1, bw2, bw3 = struct.unpack('<4I', beats[bi + 1])
            if (bw0 >> 21) != 0:
                raise ValueError('Malformed 2D micro-loop beat1 reserved bits')
            in_idx = [ii0, bw0 & 0xF, (bw0 >> 4) & 0xF]
            out_idx = [(bw0 >> 8) & 0xF, (bw0 >> 12) & 0xF, (bw0 >> 16) & 0xF]
            pp = bool((bw0 >> 20) & 0x1)
            if (in_edits >= 2 and in_idx[0] == in_idx[1]) or (
                in_edits == 3 and (in_idx[0] == in_idx[2] or in_idx[1] == in_idx[2])
            ):
                raise ValueError('Duplicate 2D inner edit index')
            if (out_edits >= 2 and out_idx[0] == out_idx[1]) or (
                out_edits == 3 and (out_idx[0] == out_idx[2] or out_idx[1] == out_idx[2])
            ):
                raise ValueError('Duplicate 2D outer edit index')
            out_str = [bw1, bw2, bw3]

            row_base = list(prev)
            inner_rem = inner_m1
            outer_rem = outer_m1
            while inner_rem != 0 or outer_rem != 0:
                if inner_rem != 0:
                    nxt = list(prev)
                    for ei in range(in_edits):
                        nxt[in_idx[ei]] = (prev[in_idx[ei]] + in_str[ei]) & 0xFFFFFFFF
                    if pp:
                        _apply_pingpong(nxt, prev)
                    prev = nxt
                    inner_rem -= 1
                else:
                    nxt = list(row_base)
                    for ei in range(out_edits):
                        nxt[out_idx[ei]] = (row_base[out_idx[ei]] + out_str[ei]) & 0xFFFFFFFF
                    if pp:
                        _apply_pingpong(nxt, prev)
                    row_base = nxt
                    prev = nxt
                    outer_rem -= 1
                    inner_rem = inner_m1
                out.append(struct.pack('<16I', *prev))
            bi += 2
        else:
            raise ValueError(f'Unknown micro-loop packet tag6={tag6}')
    return out


def _word_edits(w_a: tuple[int, ...], w_b: tuple[int, ...]) -> tuple[tuple[int, int], ...] | None:
    edits: list[tuple[int, int]] = []
    for idx in range(16):
        if w_a[idx] != w_b[idx]:
            edits.append((idx, (w_b[idx] - w_a[idx]) & 0xFFFFFFFF))
            if len(edits) > 3:
                return None
    return tuple(edits)


def _matches_step(
    w_base: tuple[int, ...],
    edits: tuple[tuple[int, int], ...],
    step: int,
    w_cur: tuple[int, ...],
) -> bool:
    emap = dict(edits)
    for idx in range(16):
        s = emap.get(idx, 0)
        if ((w_base[idx] + step * s) & 0xFFFFFFFF) != w_cur[idx]:
            return False
    return True


def compress_page_to_v6_beats(raw_records: list[bytes]) -> tuple[list[bytes], dict[str, Any]]:
    """Compress a page of 64B wire format v2 records into an exact `hardware/v6` beat stream + verify lossless."""
    words = [struct.unpack('<16I', r) for r in raw_records]
    n = len(raw_records)

    # Pass 1: maximal 1D affine runs with <= 3 edited 32-bit words (opcode 32 candidates)
    runs: list[dict[str, Any]] = []
    i = 0
    while i < n:
        w0 = words[i]
        if i + 1 < n:
            ed = _word_edits(w0, words[i + 1])
            if ed is not None:
                cnt = 2
                while i + cnt < n and cnt < 257 and _matches_step(w0, ed, cnt, words[i + cnt]):
                    cnt += 1
                runs.append(dict(base_idx=i, base_w=w0, count_j=cnt, in_edits=ed))
                i += cnt
                continue
        runs.append(dict(base_idx=i, base_w=w0, count_j=1, in_edits=()))
        i += 1

    # Pass 2: fold consecutive identical-shape 1D runs into true 2D nested loops (opcode 33)
    beats: list[bytes] = []
    op32_cnt = 0
    op33_cnt = 0
    lit_cnt = 0
    m = len(runs)
    k = 0
    while k < m:
        r0 = runs[k]
        # Try 2D fold when count_j >= 2 and consecutive runs share (count_j, in_edits) with <=3 outer edits
        if r0['count_j'] >= 2 and k + 1 < m:
            r1 = runs[k + 1]
            if r1['count_j'] == r0['count_j'] and r1['in_edits'] == r0['in_edits']:
                out_ed = _word_edits(r0['base_w'], r1['base_w'])
                if out_ed is not None:
                    ci = 2
                    while k + ci < m and ci < 256:
                        rk = runs[k + ci]
                        if (rk['count_j'] != r0['count_j']
                                or rk['in_edits'] != r0['in_edits']
                                or not _matches_step(r0['base_w'], out_ed, ci, rk['base_w'])):
                            break
                        ci += 1
                    lit = encode_literal_beats(raw_records[r0['base_idx']])
                    l2d = encode_loop2d_beats(ci, r0['count_j'], list(r0['in_edits']), list(out_ed))
                    # Only emit 2D packet if strictly smaller than ci separate 1D runs
                    indiv_beats = sum(len(encode_literal_beats(raw_records[runs[k + j]['base_idx']])) + 1 for j in range(ci))
                    if len(lit) + len(l2d) < indiv_beats:
                        beats.extend(lit)
                        beats.extend(l2d)
                        op33_cnt += 1
                        lit_cnt += 1
                        k += ci
                        continue

        if r0['count_j'] >= 2:
            lit = encode_literal_beats(raw_records[r0['base_idx']])
            raw_lit_cost = sum(len(encode_literal_beats(raw_records[r0['base_idx'] + j])) for j in range(r0['count_j']))
            if len(lit) + 1 < raw_lit_cost:
                beats.extend(lit)
                beats.append(encode_loop1d_beat(r0['count_j'] - 1, list(r0['in_edits'])))
                op32_cnt += 1
                lit_cnt += 1
                k += 1
                continue
            for j in range(r0['count_j']):
                beats.extend(encode_literal_beats(raw_records[r0['base_idx'] + j]))
                lit_cnt += 1
            k += 1
            continue

        beats.extend(encode_literal_beats(raw_records[r0['base_idx']]))
        lit_cnt += 1
        k += 1

    # Mandatory hardware-exact lossless replay verification
    replayed = decode_v6_microloop_stream(beats)
    if replayed != raw_records:
        raise ValueError(
            f'v6 Micro-Loop lossless replay mismatch: expected {len(raw_records)} records, got {len(replayed)}'
        )
    return beats, dict(
        raw_records=n,
        raw_beats=n * 4,
        phys_beats=len(beats),
        opcode32_1d=op32_cnt,
        opcode33_2d=op33_cnt,
        literals=lit_cnt,
    )


def emit_v6_microloop_image(
    image_bytes: bytes,
    *,
    table_addr: int,
    pages: int,
) -> tuple[bytes, dict[str, Any]]:
    """Rewrite an wire format v2 image IN-PLACE into an executable `hardware/v6` Micro-Loop image.

    Each compressible page (`0 < phys_beats < total_records * 4`) is stored in-place at its exact
    original `prog_addr` (zeroing unused trailing bytes) and marked compact in its 128B header
    (`rec_field = total_records | 0x80000000`, `phys_beats` at offset +22B). All DDR weights,
    inputs, outputs, scratch buffers, and relocations remain 100% invariant.
    """
    buf = bytearray(image_bytes)
    total_records = 0
    raw_prog_bytes = 0
    cmp_prog_bytes = 0
    compact_pages = 0
    uncompressed_pages = 0
    op32_total = 0
    op33_total = 0
    lit_total = 0
    page_details: list[dict[str, Any]] = []

    for pi in range(pages):
        hdr_off = table_addr + pi * 128
        magic, ver, pc, rec_field, c0, c1, c2, old_pb = struct.unpack_from('<4I4H', buf, hdr_off)
        if magic != OPENNPU_WIRE_MAGIC or ver != 2:
            raise ValueError(f'Unexpected wire program header at page {pi}: magic={magic:#x} ver={ver}')
        if rec_field & 0x80000000 or old_pb != 0:
            raise ValueError(f'Page {pi} is already compact')
        nrecs = rec_field
        raw_recs = [bytes(buf[pc + ri * 64: pc + (ri + 1) * 64]) for ri in range(nrecs)]
        beats, st = compress_page_to_v6_beats(raw_recs)
        phys_beats = len(beats)
        raw_b = nrecs * 64
        total_records += nrecs
        raw_prog_bytes += raw_b

        if 0 < phys_beats < nrecs * 4:
            stream = b''.join(beats)
            buf[pc: pc + len(stream)] = stream
            if len(stream) < raw_b:
                buf[pc + len(stream): pc + raw_b] = bytes(raw_b - len(stream))
            struct.pack_into('<4I4H', buf, hdr_off, magic, ver, pc, nrecs | 0x80000000, c0, c1, c2, phys_beats)
            cmp_prog_bytes += len(stream)
            compact_pages += 1
            op32_total += st['opcode32_1d']
            op33_total += st['opcode33_2d']
            lit_total += st['literals']
            page_details.append(dict(page=pi, compact=True, **st))
        else:
            cmp_prog_bytes += raw_b
            uncompressed_pages += 1
            page_details.append(dict(page=pi, compact=False, raw_records=nrecs, raw_beats=nrecs * 4, phys_beats=nrecs * 4))

    return bytes(buf), dict(
        enabled=True,
        hw_abi='opennpu_microloop_opcode32_33',
        pages=pages,
        compact_pages=compact_pages,
        uncompressed_pages=uncompressed_pages,
        raw_records=total_records,
        raw_program_bytes=raw_prog_bytes,
        compressed_program_bytes=cmp_prog_bytes,
        program_bytes_compression_x=round(raw_prog_bytes / max(1, cmp_prog_bytes), 3),
        opcode32_1d_count=op32_total,
        opcode33_2d_count=op33_total,
        literal_records=lit_total,
        lossless_bit_exact=True,
        page_details=page_details,
    )
