"""Bounded symbolic verification of a raw OpenNPU program and its task table.

The decoder expands micro-loops and window DMA transfers from the image. It
checks page and record legality, follows the three engine queues with vector
clocks, and models byte provenance in DDR, the SRAM banks and instruction
memory. A separate write map verifies stores to the declared output even if
the buffer lies inside the initial image. These checks cover memory safety
and ordering. Model semantics require a separate source reference.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opennpu.isa.profile import DEFAULT_PROFILE, is_asic_profile, normalize_profile

# OpenNPU v1.0 Wire-ABI hardware constant
OPENNPU_WIRE_MAGIC = 0x4E315047
OPENNPU_WIRE_VERSION = 2
MAX_PAGE_RECORDS = 256
DDR_LIMIT = 0x80000000  # 2 GiB (33'h080000000)
W_BYTES = 524288        # 512 KiB (W0, W1)
X_BYTES = 655360        # 640 KiB (X0, X1)
DEFAULT_IMEM_DEPTH = 256
IMEM_WORD_BYTES = 8
IMEM_TAG_SLOTS = 16
DMA_PIPE_MAX_ROWS = 8193  # DMA dispatch row limit

GROUPS = ('W0', 'W1', 'X0', 'X1')
BANK_LIMITS = {'W0': W_BYTES, 'W1': W_BYTES, 'X0': X_BYTES, 'X1': X_BYTES, 'DDR': DDR_LIMIT}
ENGINE_NAMES = {0: 'PE', 1: 'COMP', 2: 'DMA'}


class FormalVerificationError(Exception):
    """Fail-closed formal violation with structured error code for auditability."""

    def __init__(self, code: str, message: str, *, page: int | None = None, cmd: str | None = None) -> None:
        self.code = code
        # Preserve the broad PE flag category for consumers grouping diagnostics.
        self.category = 'ILLEGAL_PE_FLAGS' if code == 'ILLEGAL_OP2_M1_FOLD_FLAGS' else code
        self.message = message
        self.page = page
        self.cmd = cmd
        loc = ''
        if page is not None:
            loc += f'[page={page}]'
        if cmd is not None:
            loc += f'[{cmd}]'
        diagnostic = code if self.category == code else f'{self.category}/{code}'
        super().__init__(f'{diagnostic}{loc}: {message}')


# ===========================================================================
# 1. Exact Byte-Interval Helpers & Sparse Symbolic Memory (`_SymMemory`)
# ===========================================================================
def coalesce_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = [(a, b) for a, b in ivs if b > a]
    if len(clean) <= 1:
        return clean
    clean.sort()
    out = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = out[-1]
        if a <= pb:
            if b > pb:
                out[-1] = (pa, b)
        else:
            out.append((a, b))
    return out


def intervals_overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Two-pointer O(|a|+|b|) exact byte overlap test on coalesced sorted intervals."""
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        s0, e0 = a[i]
        s1, e1 = b[j]
        lo = s0 if s0 > s1 else s1
        hi = e0 if e0 < e1 else e1
        if lo < hi:
            return (lo, hi)
        if e0 <= e1:
            i += 1
        else:
            j += 1
    return None


class NonCircularSymMemory:
    """Independent sparse exact byte-provenance memory map `(start, end, tag, src_off)`."""

    def __init__(self, space: str, default_tag: str = 'UNINIT') -> None:
        self.space = space
        self.default_tag = default_tag
        self.starts: list[int] = []
        self.segs: list[tuple[int, int, Any, int]] = []

    def read(self, start: int, end: int) -> tuple[tuple[Any, int, int], ...]:
        if end <= start:
            return ()
        out: list[tuple[Any, int, int]] = []
        idx = bisect.bisect_right(self.starts, start) - 1
        if idx < 0:
            idx = 0
        cur = start
        n = len(self.segs)
        while cur < end:
            if idx < n:
                s, e, tag, off = self.segs[idx]
                if e <= cur:
                    idx += 1
                    continue
                if s > cur:
                    gap_e = s if s < end else end
                    self._append(out, self.default_tag, cur, gap_e - cur)
                    cur = gap_e
                    continue
                take_e = e if e < end else end
                self._append(out, tag, off + (cur - s), take_e - cur)
                cur = take_e
                if take_e == e:
                    idx += 1
            else:
                self._append(out, self.default_tag, cur, end - cur)
                cur = end
        return tuple(out)

    @staticmethod
    def _append(out: list[tuple[Any, int, int]], tag: Any, off: int, ln: int) -> None:
        if out and out[-1][0] == tag and out[-1][1] + out[-1][2] == off:
            out[-1] = (tag, out[-1][1], out[-1][2] + ln)
        else:
            out.append((tag, off, ln))

    def write_runs(self, start: int, runs: tuple[tuple[Any, int, int], ...]) -> None:
        total = sum(ln for _, _, ln in runs)
        if total <= 0:
            return
        end = start + total
        lo = bisect.bisect_right(self.starts, start) - 1
        if lo < 0:
            lo = 0
        hi = bisect.bisect_right(self.starts, end)
        n = len(self.segs)
        while lo < n and self.segs[lo][1] <= start:
            lo += 1
        while hi < n and self.segs[hi][0] < end:
            hi += 1

        repl: list[tuple[int, int, Any, int]] = []
        if lo < hi:
            fs, fe, ftag, foff = self.segs[lo]
            if fs < start:
                repl.append((fs, start, ftag, foff))
        cur = start
        for tag, off, ln in runs:
            if ln > 0:
                repl.append((cur, cur + ln, tag, off))
                cur += ln
        if lo < hi:
            ls, le, ltag, loff = self.segs[hi - 1]
            if le > end:
                repl.append((end, le, ltag, loff + (end - ls)))

        if lo > 0 and repl:
            ps, pe, ptag, poff = self.segs[lo - 1]
            rs, re, rtag, roff = repl[0]
            if pe == rs and ptag == rtag and poff + (pe - ps) == roff:
                lo -= 1
                repl[0] = (ps, re, ptag, poff)
        if hi < n and repl:
            ns, ne, ntag, noff = self.segs[hi]
            rs, re, rtag, roff = repl[-1]
            if re == ns and rtag == ntag and roff + (re - rs) == noff:
                hi += 1
                repl[-1] = (rs, ne, rtag, roff)

        merged: list[tuple[int, int, Any, int]] = []
        for seg in repl:
            if (
                merged
                and merged[-1][1] == seg[0]
                and merged[-1][2] == seg[2]
                and merged[-1][3] + (merged[-1][1] - merged[-1][0]) == seg[3]
            ):
                merged[-1] = (merged[-1][0], seg[1], merged[-1][2], merged[-1][3])
            else:
                merged.append(seg)

        self.segs[lo:hi] = merged
        self.starts[lo:hi] = [s[0] for s in merged]

    def find_uninit(self, ivs: list[tuple[int, int]]) -> tuple[int, int] | None:
        """Return first byte interval `[a, b)` inside `ivs` that reads `UNINIT`, or None."""
        for a, b in ivs:
            cur = a
            for tag, _off, ln in self.read(a, b):
                if tag == 'UNINIT':
                    return (cur, cur + ln)
                cur += ln
        return None


# ===========================================================================
# 2. Independent RTL-Exact micro loop sequencer Binary Stream Decoder
# ===========================================================================
def _swap_pair(g: int) -> int:
    return ((g & 0x3) << 2) | ((g >> 2) & 0x3)


def _apply_step(base_words: list[int], edits: int, idxs: tuple[int, int, int],
                strs: tuple[int, int, int], pp: bool, prev_ctl: int) -> list[int]:
    rec = list(base_words)
    for i in range(edits):
        wi = idxs[i]
        rec[wi] = (rec[wi] + strs[i]) & 0xFFFFFFFF
    if pp:
        # Swap read_groups [51:48] and write_groups [55:52] in word[1] (bits [23:16])
        prev_rg = (prev_ctl >> 48) & 0xF
        prev_wg = (prev_ctl >> 52) & 0xF
        new_rg = _swap_pair(prev_rg)
        new_wg = _swap_pair(prev_wg)
        rec[1] = (rec[1] & ~0x00FF0000) | (new_rg << 16) | (new_wg << 20)
    return rec


def decode_microloop_beats_rtl(beats: list[bytes], page_idx: int) -> list[bytes]:
    """Bit-exact independent Python model of micro loop sequencer."""
    out: list[bytes] = []
    have_template = False
    prev_words = [0] * 16
    i = 0
    n = len(beats)
    while i < n:
        b0 = beats[i]
        if len(b0) != 16:
            raise FormalVerificationError('MICROLOOP_BAD_BEAT', f'Expected 16B beat, got {len(b0)}', page=page_idx)
        w0, w1, w2, w3 = struct.unpack('<4I', b0)
        hi6 = (w1 >> 26) & 0x3F
        hi4 = (w1 >> 28) & 0xF

        if hi4 == 0:
            # Literal packet: lit_need = b0[59:58] + 1
            lit_need = ((w1 >> 26) & 0x3) + 1
            if i + lit_need > n:
                raise FormalVerificationError(
                    'MICROLOOP_TRUNCATED_LITERAL',
                    f'Literal needs {lit_need} beats at beat {i}/{n}', page=page_idx,
                )
            words = [0] * 16
            words[0] = w0
            words[1] = w1 & 0x03FFFFFF  # clear bits [63:58]
            words[2] = w2
            words[3] = w3
            for k in range(1, lit_need):
                bw = struct.unpack('<4I', beats[i + k])
                words[4 * k: 4 * k + 4] = bw
            prev_words = words
            have_template = True
            out.append(struct.pack('<16I', *words))
            i += lit_need
        elif hi6 == 32:
            # 1D Micro-Loop
            cnt_m1 = (w1 >> 16) & 0xFF
            edits = (w1 >> 12) & 0x3
            idx0 = (w1 >> 0) & 0xF
            idx1 = (w1 >> 4) & 0xF
            idx2 = (w1 >> 8) & 0xF
            malformed = (
                (not have_template)
                or (((w1 >> 24) & 0x3) != 0)
                or (((w1 >> 14) & 0x3) != 0)
                or (edits >= 2 and idx0 == idx1)
                or (edits == 3 and (idx0 == idx2 or idx1 == idx2))
            )
            if malformed:
                raise FormalVerificationError('MICROLOOP_MALFORMED_1D', f'Malformed OP32 at beat {i}', page=page_idx)
            idxs = (idx0, idx1, idx2)
            strs = (w0, w2, w3)
            for _ in range(cnt_m1 + 1):
                prev_ctl = prev_words[0] | (prev_words[1] << 32)
                prev_words = _apply_step(prev_words, edits, idxs, strs, False, prev_ctl)
                out.append(struct.pack('<16I', *prev_words))
            i += 1
        elif hi6 == 33:
            # 2D Micro-Loop (2 beats)
            inner_m1 = (w1 >> 16) & 0xFF
            outer_m1 = (w1 >> 8) & 0xFF
            if (not have_template) or (((w1 >> 24) & 0x3) != 0) or (inner_m1 == 0 and outer_m1 == 0):
                raise FormalVerificationError('MICROLOOP_MALFORMED_2D_B0', f'Malformed OP33 b0 at beat {i}', page=page_idx)
            if i + 2 > n:
                raise FormalVerificationError('MICROLOOP_TRUNCATED_2D', f'Truncated OP33 at beat {i}/{n}', page=page_idx)
            bw1 = struct.unpack('<4I', beats[i + 1])
            b1w0, b1w1, b1w2, b1w3 = bw1
            in_edits = (w1 >> 6) & 0x3
            out_edits = (w1 >> 4) & 0x3
            in0 = w1 & 0xF
            in1 = (b1w0 >> 0) & 0xF
            in2 = (b1w0 >> 4) & 0xF
            out0 = (b1w0 >> 8) & 0xF
            out1 = (b1w0 >> 12) & 0xF
            out2 = (b1w0 >> 16) & 0xF
            pp = bool((b1w0 >> 20) & 1)
            dup_in = (in_edits >= 2 and in0 == in1) or (in_edits == 3 and (in0 == in2 or in1 == in2))
            dup_out = (out_edits >= 2 and out0 == out1) or (out_edits == 3 and (out0 == out2 or out1 == out2))
            if ((b1w0 >> 21) != 0) or dup_in or dup_out:
                raise FormalVerificationError('MICROLOOP_MALFORMED_2D_B1', f'Malformed OP33 b1 at beat {i}', page=page_idx)
            in_idxs = (in0, in1, in2)
            in_strs = (w0, w2, w3)
            out_idxs = (out0, out1, out2)
            out_strs = (b1w1, b1w2, b1w3)

            row_base = list(prev_words)
            first_outer = True
            for o_iter in range(outer_m1 + 1):
                if first_outer:
                    first_outer = False
                    # Emit inner_m1 inner steps on row 0 (initial template was iter (0,0))
                    for _ in range(inner_m1):
                        prev_ctl = prev_words[0] | (prev_words[1] << 32)
                        prev_words = _apply_step(prev_words, in_edits, in_idxs, in_strs, pp, prev_ctl)
                        out.append(struct.pack('<16I', *prev_words))
                else:
                    # Outer step from row_base
                    prev_ctl = prev_words[0] | (prev_words[1] << 32)
                    stepped = _apply_step(row_base, out_edits, out_idxs, out_strs, pp, prev_ctl)
                    row_base = list(stepped)
                    prev_words = list(stepped)
                    out.append(struct.pack('<16I', *prev_words))
                    for _ in range(inner_m1):
                        prev_ctl = prev_words[0] | (prev_words[1] << 32)
                        prev_words = _apply_step(prev_words, in_edits, in_idxs, in_strs, pp, prev_ctl)
                        out.append(struct.pack('<16I', *prev_words))
            i += 2
        else:
            raise FormalVerificationError('MICROLOOP_BAD_OPCODE', f'Illegal microloop hi6={hi6} at beat {i}', page=page_idx)
    return out


# ===========================================================================
# 3. Independent RTL-Exact 4D Window Expansion (hp4 window ctrl)
# ===========================================================================
def expand_op4_window_rtl(flags: int, args: tuple[int, ...]) -> tuple[
    list[tuple[int, int]], list[tuple[int, int]], list[tuple[str, int, int, int]]
]:
    coalesce = bool(flags & (1 << 8))
    pad_en = bool(flags & (1 << 9)) and not coalesce
    src, dst, strip_b = args[0], args[1], args[2]
    kh = args[3] & 0xFFFF
    out_w = (args[3] >> 16) & 0xFFFF
    ky_ddr, ky_sram = args[4] & 0xFFFFF, args[5] & 0xFFFFF
    ox_ddr, ox_sram = args[6] & 0xFFFFF, args[7] & 0xFFFFF
    out_h = args[8] & 0xFFFF
    if out_h == 0:
        out_h = 1
    in_h = (args[8] >> 16) & 0xFFFF
    oy_ddr = args[9] & 0xFFFFF
    stride_h = (args[9] >> 20) & 0xFF
    if stride_h == 0:
        stride_h = 1
    pad_top = (args[9] >> 28) & 0xF
    oy_sram = args[10] & 0xFFFFF
    pad_cfg = args[11]

    r_ivs: list[tuple[int, int]] = []
    w_ivs: list[tuple[int, int]] = []
    ops: list[tuple[str, int, int, int]] = []

    if coalesce:
        for oy in range(out_h):
            oy_d = src + oy * oy_ddr
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_d = oy_d + ky * ky_ddr
                ky_s = oy_s + ky * ky_sram
                r_ivs.append((ky_d, ky_d + out_w * strip_b))
                for ox in range(out_w):
                    da = ky_d + ox * strip_b
                    sa = ky_s + ox * ox_sram
                    w_ivs.append((sa, sa + strip_b))
                    ops.append(('copy', da, sa, strip_b))
    elif not pad_en:
        for oy in range(out_h):
            oy_d = src + oy * oy_ddr
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_d = oy_d + ky * ky_ddr
                ky_s = oy_s + ky * ky_sram
                for ox in range(out_w):
                    da = ky_d + ox * ox_ddr
                    sa = ky_s + ox * ox_sram
                    r_ivs.append((da, da + strip_b))
                    w_ivs.append((sa, sa + strip_b))
                    ops.append(('copy', da, sa, strip_b))
    else:
        in_w_b = (pad_cfg & 0xFFF) * 16
        sw_w = (pad_cfg >> 12) & 0xFF
        if sw_w == 0:
            sw_w = 1
        sw_b = sw_w * 16
        pl_b = ((pad_cfg >> 20) & 0x3F) * 16
        for oy in range(out_h):
            oy_s = dst + oy * oy_sram
            for ky in range(kh):
                ky_s = oy_s + ky * ky_sram
                iy = oy * stride_h + ky - pad_top
                if iy < 0 or iy >= in_h:
                    for ox in range(out_w):
                        sa = ky_s + ox * ox_sram
                        w_ivs.append((sa, sa + strip_b))
                        ops.append(('zero', 0, sa, strip_b))
                else:
                    line_d = src + iy * ky_ddr
                    for ox in range(out_w):
                        sa = ky_s + ox * ox_sram
                        x_w = ox * sw_b
                        l_zero = min(strip_b, max(0, pl_b - x_w))
                        x_in = max(0, x_w - pl_b)
                        rem = strip_b - l_zero
                        avail = max(0, in_w_b - x_in)
                        valid = min(rem, avail)
                        r_zero = rem - valid
                        w_ivs.append((sa, sa + strip_b))
                        if l_zero > 0:
                            ops.append(('zero', 0, sa, l_zero))
                        if valid > 0:
                            da = line_d + x_in
                            r_ivs.append((da, da + valid))
                            ops.append(('copy', da, sa + l_zero, valid))
                        if r_zero > 0:
                            ops.append(('zero', 0, sa + l_zero + valid, r_zero))
    return coalesce_intervals(r_ivs), coalesce_intervals(w_ivs), ops


# ===========================================================================
# 4. Decoded Hardware Command Model & RTL Validator (`V9_STRIP_LEGACY=1`)
# ===========================================================================
@dataclass
class DecodedCmd:
    page: int
    rec_idx: int
    engine: int              # 0=PE, 1=COMP, 2=DMA
    seq: int                 # 1-based hardware sequence number on this engine within page
    waits: tuple[int, int, int]
    read_groups: int         # 4-bit mask: bit0=W0, bit1=W1, bit2=X0, bit3=X1
    write_groups: int
    op: int
    flags: int
    args: tuple[int, ...]    # 12 uint32 words (arg2..arg13)
    # Exact byte intervals per memory space ('DDR','W0','W1','X0','X1','IMEM')
    reads: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    must_writes: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    may_writes: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # Extra metadata for exact symbolic execution & hardware DMA pipelining model
    win_ops: list[tuple[str, int, int, int]] | None = None
    op20_meta: dict[str, Any] | None = None
    op21_meta: dict[str, Any] | None = None
    op22_calib_span: tuple[int, int] | None = None
    dma_pipe_meta: dict[str, Any] | None = None
    aux_meta_warnings: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f'E{self.engine}({ENGINE_NAMES.get(self.engine, "?")})#{self.seq}:OP{self.op}'


def decode_op21_imem_widths_rtl(
    imem_slice: list[int],
    fl: int,
) -> tuple[dict[int, int], dict[int, int]]:
    """Decode exact hardware AGU read/write element byte widths directly from loaded 64-bit VPU IMEM words.

    The hardware ignores `aux_meta` at w[12][31:27]. Derive widths from the
    VPU instruction stream instead.
    """
    override_agu = bool(fl & (1 << 5))
    cfg_bf16_in = bool(fl & (1 << 2))
    cfg_bf16_out = bool(fl & (1 << 3))
    use_inst_dtype = bool(fl & (1 << 17))

    rd_eb: dict[int, int] = {}
    wr_eb: dict[int, int] = {}

    cfg_stage_a = 0
    cfg_stage_b = 0
    cfg_stage_c = 0
    cfg_sink_vst = 0
    cfg_s0_src = 0
    cfg_s1_src = 0
    cfg_s2_src = 0
    cfg_use_cfg_in_dt = False
    cfg_use_cfg_out_dt = False
    cfg_bg_pf_mode = 0
    cfg_bg_pf_bf16 = False

    for w in imem_slice:
        opc = (w >> 58) & 0x3F
        if opc == 8:  # OP_VLD
            agu = (w >> 50) & 0x7
            mflags = (w >> 34) & 0xFF
            m_bf16 = bool((mflags >> 4) & 1)
            m_subop = (mflags >> 5) & 0x7
            eff_bf16 = cfg_bf16_in if (override_agu and not use_inst_dtype and agu < 4) else m_bf16
            eb = 1 if m_subop in (2, 3) else (2 if eff_bf16 else 4)
            if agu < 4:
                rd_eb[agu] = max(rd_eb.get(agu, 0), eb)
        elif opc == 9:  # OP_VST
            agu = (w >> 50) & 0x7
            mflags = (w >> 34) & 0xFF
            m_bf16 = bool((mflags >> 4) & 1)
            m_subop = (mflags >> 5) & 0x7
            eff_bf16 = cfg_bf16_out if (override_agu and not use_inst_dtype and agu < 4) else m_bf16
            eb = 1 if m_subop == 2 else (2 if (m_subop == 1 or eff_bf16) else 4)
            if agu < 4:
                wr_eb[agu] = max(wr_eb.get(agu, 0), eb)
        elif opc == 30:  # OP_VCHAIN_CFG
            cfg_stage_a = (w >> 54) & 0xF
            cfg_stage_b = (w >> 50) & 0xF
            cfg_stage_c = (w >> 46) & 0xF
            cfg_sink_vst = (w >> 44) & 0x3
            imm = w & 0xFFFFFFFF
            cfg_s0_src = imm & 0x7
            cfg_s1_src = (imm >> 3) & 0x7
            cfg_s2_src = (imm >> 6) & 0x7
            cfg_use_cfg_in_dt = bool((imm >> 9) & 1)
            cfg_use_cfg_out_dt = bool((imm >> 10) & 1)
            cfg_bg_pf_mode = (imm >> 14) & 0x3
            cfg_bg_pf_bf16 = bool((imm >> 16) & 1)
        elif opc == 31:  # OP_VCHAIN_RUN
            run_dst = (w >> 54) & 0x7
            run_s0 = (w >> 50) & 0x7
            run_s1 = (w >> 46) & 0x7
            run_s2 = (w >> 42) & 0x7
            aflags = (w >> 34) & 0xFF
            asubop = (aflags >> 5) & 0x7
            imm = w & 0xFFFFFFFF
            sm_req = (asubop == 7) and (imm == 0x20000001) and ((aflags & 0x1F) == 12)
            sm_flush = (asubop == 6) and (imm == 0x20000001)

            a_is_rope = cfg_stage_a in (11, 12)
            s1_needed = (cfg_stage_a in (1, 2, 3, 4) or a_is_rope) or (cfg_stage_b in (3, 5))
            s2_needed = (cfg_stage_a == 4 or a_is_rope) or (cfg_stage_b in (1, 2, 4, 5)) or (cfg_stage_c in (1, 2, 4, 5))
            s0_is_vld = cfg_s0_src in (0, 1, 2)
            s0_is_rb = (cfg_s0_src == 3)
            s1_is_vld = s1_needed and (cfg_s1_src in (1, 2, 3))
            s2_is_vld = s2_needed and (cfg_s2_src in (1, 2))

            if s0_is_vld and run_s0 < 4:
                s0_i8 = (cfg_s0_src == 2)
                s0_bf16 = (cfg_s0_src == 1) or (
                    cfg_s0_src == 0
                    and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and cfg_bf16_in))
                )
                eb = 1 if s0_i8 else (2 if s0_bf16 else 4)
                rd_eb[run_s0] = max(rd_eb.get(run_s0, 0), eb)
            elif s0_is_rb and cfg_bg_pf_mode != 0 and run_s0 < 4:
                pf_bf16 = cfg_bf16_in if cfg_use_cfg_in_dt else cfg_bg_pf_bf16
                eb = 2 if pf_bf16 else 4
                rd_eb[run_s0] = max(rd_eb.get(run_s0, 0), eb)

            if s1_is_vld and run_s1 < 4:
                s1_u8m = (cfg_s1_src == 3)
                s1_bf16 = (cfg_s1_src == 2) or (
                    cfg_s1_src == 1
                    and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and cfg_bf16_in))
                )
                eb = 1 if s1_u8m else (2 if s1_bf16 else 4)
                rd_eb[run_s1] = max(rd_eb.get(run_s1, 0), eb)

            if s2_is_vld and run_s2 < 4:
                s2_bf16 = (cfg_s2_src == 2) or (
                    cfg_s2_src == 1
                    and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and cfg_bf16_in))
                )
                eb = 2 if s2_bf16 else 4
                rd_eb[run_s2] = max(rd_eb.get(run_s2, 0), eb)

            if (sm_req or sm_flush) and run_dst < 4:
                eb = 2 if cfg_bf16_out else 4
                wr_eb[run_dst] = max(wr_eb.get(run_dst, 0), eb)
            elif cfg_sink_vst in (1, 2, 3) and run_dst < 4:
                dst_i8 = (cfg_sink_vst == 3)
                dst_bf16 = (cfg_sink_vst == 2) or (
                    cfg_sink_vst == 1
                    and (cfg_bf16_out if cfg_use_cfg_out_dt else (override_agu and not use_inst_dtype and cfg_bf16_out))
                )
                eb = 1 if dst_i8 else (2 if dst_bf16 else 4)
                wr_eb[run_dst] = max(wr_eb.get(run_dst, 0), eb)

    return rd_eb, wr_eb


def check_op21_vstream_guards(
    imem_slice: list[int],
    fl: int,
    vpu_rows: int,
    vpu_cols: int,
    in_st: int,
    out_st: int,
    in_rb: int,
    out_rb: int,
    *,
    page: int,
    cl: str,
) -> dict[str, int]:
    """Check VSTREAM configuration and addressing against hardware guard 0x1001.

    Check the sum of squares tap, broadcast wrapping, explicit strides,
    accumulated column offsets, tail masking and prefetch constraints.
    """
    override_dims = bool(fl & (1 << 4))
    override_agu = bool(fl & (1 << 5))
    cfg_bf16_in = bool(fl & (1 << 2))
    cfg_bf16_out = bool(fl & (1 << 3))
    use_inst_dtype = bool(fl & (1 << 17))
    in1_bcast = bool(fl & (1 << 15))
    in2_bcast = bool(fl & (1 << 16))
    in1_u8_mask = bool(fl & (1 << 20))
    in1_use_out = bool(fl & (1 << 18))
    in2_use_out = bool(fl & (1 << 19))

    cfg_stage_a = 0
    cfg_stage_b = 0
    cfg_stage_c = 0
    cfg_sink_vst = 0
    cfg_s0_src = 0
    cfg_s1_src = 0
    cfg_s2_src = 0
    cfg_tap_rb = 0
    cfg_tap_red = 0
    cfg_bg_pf_mode = 0
    cfg_tap_red_a_sq = False
    cfg_use_cfg_in_dt = False
    cfg_use_cfg_out_dt = False
    # accumulated AGU word-offset & inner-stride tracker (mirrors vpu 8lane top)
    agu_istride = [0] * 8
    if override_agu:
        for _a in range(3):
            agu_istride[_a] = 1 if cfg_bf16_in else 2
        agu_istride[3] = 1 if cfg_bf16_out else 2
    agu_col_w = [0] * 8
    in_loop1 = False
    loop1_cnt = 1
    loop1_start_col_w = [0] * 8
    loop1_max_pre_vst_w = [0] * 8
    loop1_vst_limit = [0x4000] * 8
    stats = {
        'tap_red_a_sq_ops': 0,
        's1_wrap_ops': 0,
        'explicit_inner_strides': 0,
        'max_explicit_inner_stride': 0,
        'max_accum_vst_col_words': 0,
        'bg_pf_mode3_ops': 0,
        'bg_pf_mode3_with_s2_ops': 0,
    }

    for w in imem_slice:
        opc = (w >> 58) & 0x3F
        if opc == 2:  # OP_LOOP_SET
            lsel = (w >> 54) & 0x1
            subop = (w >> 39) & 0x7
            imm_cnt = w & 0xFFFF
            if lsel == 1:
                unroll_sh = subop & 0x3
                if override_dims:
                    step_e = 8 << unroll_sh
                    l1_raw = (vpu_cols + step_e - 1) >> (3 + unroll_sh)
                    loop1_cnt = max(1, l1_raw)
                else:
                    loop1_cnt = max(1, imm_cnt)
                in_loop1 = True
                loop1_start_col_w = list(agu_col_w)
                loop1_max_pre_vst_w = [-1] * 8
                loop1_vst_limit = [0x4000] * 8
        elif opc == 3:  # OP_LOOP_END
            lsel = (w >> 54) & 0x1
            no_reset = bool((w >> 39) & 1)
            if lsel == 1:
                if in_loop1:
                    for _a in range(8):
                        delta = agu_col_w[_a] - loop1_start_col_w[_a]
                        final_w = loop1_start_col_w[_a] + delta * loop1_cnt
                        if loop1_max_pre_vst_w[_a] >= 0:
                            last_iter_pre = loop1_max_pre_vst_w[_a] + delta * (loop1_cnt - 1)
                            if last_iter_pre > stats['max_accum_vst_col_words']:
                                stats['max_accum_vst_col_words'] = last_iter_pre
                            if last_iter_pre >= loop1_vst_limit[_a]:
                                raise FormalVerificationError(
                                    'ILLEGAL_AGU_COL_OVERFLOW',
                                    f'loop1 accumulated VST col_w={last_iter_pre:#x} >= {loop1_vst_limit[_a]:#x} on AGU{_a}',
                                    page=page, cmd=cl,
                                )
                        agu_col_w[_a] = final_w
                    in_loop1 = False
                if not no_reset:
                    agu_col_w = [0] * 8
            else:
                agu_col_w = [0] * 8
        elif opc == 5:  # OP_ASET_BASE
            agu = (w >> 54) & 0x7
            agu_col_w[agu] = 0
        elif opc == 6:  # OP_ASET_STRIDE
            agu = (w >> 54) & 0x7
            imm_in = w & 0xFFFF
            stats['explicit_inner_strides'] += 1
            if imm_in > stats['max_explicit_inner_stride']:
                stats['max_explicit_inner_stride'] = imm_in
            eff_explicit = (not override_agu) or (agu >= 4) or use_inst_dtype
            if eff_explicit:
                if imm_in >= 0x4000:
                    raise FormalVerificationError(
                        'ILLEGAL_AGU_STRIDE',
                        f'OP_ASET_STRIDE inner_stride={imm_in:#x} >= 0x4000 on AGU{agu} overflows 14-bit tail-mask base',
                        page=page, cmd=cl,
                    )
                agu_istride[agu] = imm_in
            else:
                agu_istride[agu] = (1 if cfg_bf16_out else 2) if agu == 3 else (1 if cfg_bf16_in else 2)
        elif opc == 8:  # OP_VLD
            agu = (w >> 50) & 0x7
            mflags = (w >> 34) & 0xFF
            m_bf16 = bool((mflags >> 4) & 1)
            m_subop = (mflags >> 5) & 0x7
            eff_bf16 = cfg_bf16_in if (override_agu and not use_inst_dtype and agu < 4) else m_bf16
            lim_w = 0x1000 if m_subop in (2, 3) else (0x2000 if eff_bf16 else 0x4000)
            if agu_col_w[agu] >= lim_w:
                raise FormalVerificationError(
                    'ILLEGAL_AGU_COL_OVERFLOW',
                    f'VLD accumulated agu_col_w={agu_col_w[agu]:#x} >= {lim_w:#x} on AGU{agu}',
                    page=page, cmd=cl,
                )
            if m_subop in (2, 3):
                step_w = 1
            elif override_agu and use_inst_dtype and agu < 4:
                step_w = 1 if m_bf16 else 2
            else:
                step_w = agu_istride[agu]
            agu_col_w[agu] += step_w
        elif opc == 9:  # OP_VST
            agu = (w >> 50) & 0x7
            mflags = (w >> 34) & 0xFF
            m_bf16 = bool((mflags >> 4) & 1)
            m_subop = (mflags >> 5) & 0x7
            eff_bf16 = cfg_bf16_out if (override_agu and not use_inst_dtype and agu < 4) else m_bf16
            lim_w = 0x1000 if m_subop == 2 else (0x2000 if (m_subop == 1 or eff_bf16) else 0x4000)
            if agu_col_w[agu] > stats['max_accum_vst_col_words']:
                stats['max_accum_vst_col_words'] = agu_col_w[agu]
            if agu_col_w[agu] >= lim_w:
                raise FormalVerificationError(
                    'ILLEGAL_AGU_COL_OVERFLOW',
                    f'VST accumulated agu_col_w={agu_col_w[agu]:#x} >= {lim_w:#x} on AGU{agu}',
                    page=page, cmd=cl,
                )
            if in_loop1:
                if agu_col_w[agu] > loop1_max_pre_vst_w[agu]:
                    loop1_max_pre_vst_w[agu] = agu_col_w[agu]
                if lim_w < loop1_vst_limit[agu]:
                    loop1_vst_limit[agu] = lim_w
            if m_subop in (1, 2):
                step_w = 1
            elif override_agu and use_inst_dtype and agu < 4:
                step_w = 1 if m_bf16 else 2
            else:
                step_w = agu_istride[agu]
            agu_col_w[agu] += step_w
        elif opc == 30:  # OP_VCHAIN_CFG
            cfg_stage_a = (w >> 54) & 0xF
            cfg_stage_b = (w >> 50) & 0xF
            cfg_stage_c = (w >> 46) & 0xF
            cfg_sink_vst = (w >> 44) & 0x3
            imm = w & 0xFFFFFFFF
            cfg_s0_src = imm & 0x7
            cfg_s1_src = (imm >> 3) & 0x7
            cfg_s2_src = (imm >> 6) & 0x7
            cfg_tap_red = (w >> 42) & 0x3
            cfg_tap_rb = (w >> 37) & 0x3
            cfg_use_cfg_in_dt = bool((imm >> 9) & 1)
            cfg_use_cfg_out_dt = bool((imm >> 10) & 1)
            cfg_bg_pf_mode = (imm >> 14) & 0x3
            cfg_tap_red_a_sq = bool((imm >> 17) & 1)
            # Check VCHAIN configuration at configuration time.
            d_packed_cs = (cfg_stage_a == 12)
            d_a_is_rope = cfg_stage_a in (11, 12)
            d_a_uses_mul = cfg_stage_a in (3, 4, 8, 9, 11, 12)
            d_a_uses_add = cfg_stage_a in (1, 2, 4, 10, 11, 12)
            d_a_uses_s1 = cfg_stage_a in (1, 2, 3, 4, 11, 12)
            d_a_uses_s2 = cfg_stage_a in (4, 11, 12)
            d_b_uses_mul = cfg_stage_b in (3, 4, 5, 8)
            d_b_uses_add = cfg_stage_b in (1, 2, 5)
            d_b_uses_s1 = cfg_stage_b in (3, 5)
            d_b_uses_s2 = cfg_stage_b in (1, 2, 4, 5)
            d_b_owns_mul1 = (not d_a_is_rope) and d_b_uses_mul and d_a_uses_mul
            d_c_uses_mul = (cfg_stage_c == 2)
            d_c_uses_add = (cfg_stage_c == 1)
            d_c_uses_s2 = cfg_stage_c in (1, 2, 4, 5)
            d_a_sfu, d_b_sfu, d_c_sfu = (cfg_stage_a == 7), (cfg_stage_b == 6), (cfg_stage_c == 7)
            d_a_act, d_b_act, d_c_act = (cfg_stage_a == 6), (cfg_stage_b == 7), (cfg_stage_c == 6)
            d_a_cvt, d_b_cvt, d_c_cvt = (cfg_stage_a == 5), (cfg_stage_b == 9), (cfg_stage_c == 3)
            d_s1_needed = d_a_uses_s1 or d_b_uses_s1
            d_s2_needed = d_a_uses_s2 or d_b_uses_s2 or d_c_uses_s2
            d_s1_uses_f = d_s1_needed and (cfg_s1_src in (1, 2, 3, 4))
            d_s2_uses_f = (d_s2_needed and (cfg_s2_src in (1, 2))) or d_packed_cs
            d_s0_is_rb = (cfg_s0_src == 3)
            d_s1_is_rb = d_s1_needed and (cfg_s1_src == 4)
            if (
                cfg_stage_a > 12 or cfg_stage_b > 9 or cfg_stage_c > 7
                or cfg_s0_src > 4 or cfg_s1_src > 6 or cfg_s2_src > 4
                or (d_a_uses_add and (d_b_uses_add or d_c_uses_add)) or (d_b_uses_add and d_c_uses_add)
                or (d_a_is_rope and (d_b_uses_mul or d_c_uses_mul)) or (d_b_owns_mul1 and d_c_uses_mul)
                or (d_a_sfu and (d_b_sfu or d_c_sfu)) or (d_b_sfu and d_c_sfu)
                or (d_a_act and (d_b_act or d_c_act)) or (d_b_act and d_c_act)
                or (d_a_cvt and (d_b_cvt or d_c_cvt)) or (d_b_cvt and d_c_cvt)
                or (d_s1_uses_f and d_a_uses_s1 and d_b_uses_s1)
                or (d_s2_uses_f and d_a_uses_s2 and d_b_uses_s2 and d_c_uses_s2)
                or (d_s0_is_rb and d_s1_is_rb)
            ):
                raise FormalVerificationError(
                    'ILLEGAL_VSTREAM',
                    f'illegal VCHAIN CFG: a={cfg_stage_a} b={cfg_stage_b} c={cfg_stage_c} '
                    f's0={cfg_s0_src} s1={cfg_s1_src} s2={cfg_s2_src}',
                    page=page, cmd=cl,
                )
            if cfg_bg_pf_mode == 3:
                stats['bg_pf_mode3_ops'] += 1
                if d_s2_uses_f:
                    stats['bg_pf_mode3_with_s2_ops'] += 1
                    raise FormalVerificationError(
                        'ILLEGAL_BG_PF3_WITH_S2',
                        f'VCHAIN_CFG combines bg_pf_mode=3 with active S2 VLD (a={cfg_stage_a} b={cfg_stage_b} c={cfg_stage_c} s2={cfg_s2_src})',
                        page=page, cmd=cl,
                    )
            if cfg_tap_red_a_sq:
                stats['tap_red_a_sq_ops'] += 1
                if not (cfg_tap_red == 1 and cfg_stage_b != 0 and cfg_bg_pf_mode == 0 and not d_packed_cs):
                    raise FormalVerificationError(
                        'ILLEGAL_VSTREAM',
                        f'tap_red_a_sq=1 requires tap_red==SUM(1) & stage_b!=0 & bg_pf_mode==0 '
                        f'(got tap_red={cfg_tap_red}, stage_b={cfg_stage_b}, bg_pf={cfg_bg_pf_mode})',
                        page=page, cmd=cl,
                    )
        elif opc == 31:  # OP_VCHAIN_RUN
            run_dst = (w >> 54) & 0x7
            run_s0 = (w >> 50) & 0x7
            run_s1 = (w >> 46) & 0x7
            run_s2 = (w >> 42) & 0x7
            aflags = (w >> 34) & 0xFF
            asubop = (aflags >> 5) & 0x7
            imm = w & 0xFFFFFFFF
            no_reset_agu = bool(aflags & 1)
            use_imm_cnt = bool((aflags >> 1) & 1)
            rb_base = (imm >> 16) & 0x1FF
            vec_count = imm & 0xFFFF
            sm_req = (asubop == 7) and (imm == 0x20000001) and ((aflags & 0x1F) == 12)
            a_is_rope = cfg_stage_a in (11, 12)
            s1_needed = (cfg_stage_a in (1, 2, 3, 4) or a_is_rope) or (cfg_stage_b in (3, 5))
            s2_needed = (cfg_stage_a == 4 or a_is_rope) or (cfg_stage_b in (1, 2, 4, 5)) or (cfg_stage_c in (1, 2, 4, 5))
            s0_is_vld = cfg_s0_src in (0, 1, 2)
            s0_is_rb = (cfg_s0_src == 3)
            s1_is_vld = s1_needed and (cfg_s1_src in (1, 2, 3))
            s1_is_rb = s1_needed and (cfg_s1_src == 4)
            s2_is_vld = (s2_needed and (cfg_s2_src in (1, 2))) or (cfg_stage_a == 12)
            need_vst = cfg_sink_vst in (1, 2, 3)
            # simultaneous S0 + S1 RowBuf sourcing is illegal (0x1001)
            if s0_is_rb and s1_is_rb:
                raise FormalVerificationError(
                    'ILLEGAL_VSTREAM',
                    'simultaneous s0_is_rb and s1_is_rb is illegal',
                    page=page, cmd=cl,
                )
            # bg_pf_mode=3 + active S2 VLD guard on OP_VCHAIN_RUN
            if cfg_bg_pf_mode == 3 and s2_is_vld:
                stats['bg_pf_mode3_with_s2_ops'] += 1
                raise FormalVerificationError(
                    'ILLEGAL_BG_PF3_WITH_S2',
                    f'VCHAIN_RUN combines bg_pf_mode=3 with active S2 VLD (a={cfg_stage_a} b={cfg_stage_b} c={cfg_stage_c} s2={cfg_s2_src})',
                    page=page, cmd=cl,
                )
            # when start_tmask=1, reject non-dense / non-broadcast custom inner strides on active VSTREAM channels (AGU0..7)
            start_tmask = (not use_imm_cnt) and override_dims
            if start_tmask:
                st_s0_i8 = (cfg_s0_src == 2)
                st_s0_bf16 = (cfg_s0_src == 1) or (
                    cfg_s0_src == 0 and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and run_s0 < 4 and cfg_bf16_in))
                )
                st_s1_u8m = (cfg_s1_src == 3)
                st_s1_bf16 = (cfg_s1_src == 2) or (
                    cfg_s1_src == 1 and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and run_s1 < 4 and cfg_bf16_in))
                )
                st_s2_bf16 = (cfg_s2_src == 2) or (
                    cfg_s2_src == 1 and (cfg_bf16_in if cfg_use_cfg_in_dt else (override_agu and not use_inst_dtype and run_s2 < 4 and cfg_bf16_in))
                )
                st_dst_i8 = (cfg_sink_vst == 3)
                st_dst_bf16 = (cfg_sink_vst == 2) or (
                    cfg_sink_vst == 1 and (cfg_bf16_out if cfg_use_cfg_out_dt else (override_agu and not use_inst_dtype and run_dst < 4 and cfg_bf16_out))
                )
                step_s0 = 1 if st_s0_bf16 else (2 if (override_agu and run_s0 < 4) else agu_istride[run_s0])
                step_s1 = 1 if st_s1_bf16 else (2 if (override_agu and run_s1 < 4) else agu_istride[run_s1])
                step_s2 = 1 if st_s2_bf16 else (2 if (override_agu and run_s2 < 4) else agu_istride[run_s2])
                step_dst = 1 if st_dst_bf16 else (2 if (override_agu and run_dst < 4) else agu_istride[run_dst])
                if (
                    (s0_is_vld and not st_s0_i8 and not st_s0_bf16 and step_s0 not in (0, 2))
                    or (s1_is_vld and not st_s1_u8m and not st_s1_bf16 and step_s1 not in (0, 2))
                    or (s2_is_vld and not st_s2_bf16 and step_s2 not in (0, 2))
                    or (need_vst and not st_dst_i8 and not st_dst_bf16 and step_dst != 2)
                ):
                    raise FormalVerificationError(
                        'ILLEGAL_TMASK_STRIDE',
                        f'VCHAIN_RUN with start_tmask=1 has non-dense custom FP32 inner stride '
                        f'(s0=AGU{run_s0}:{step_s0:#x} s1=AGU{run_s1}:{step_s1:#x} s2=AGU{run_s2}:{step_s2:#x} dst=AGU{run_dst}:{step_dst:#x})',
                        page=page, cmd=cl,
                    )
            # tap_red_a_sq shape & softmax mutual exclusion
            if cfg_tap_red_a_sq:
                if sm_req:
                    raise FormalVerificationError(
                        'ILLEGAL_VSTREAM',
                        'sm_req with tap_red_a_sq=1 is illegal',
                        page=page, cmd=cl,
                    )
                if vpu_cols == 0 or (use_imm_cnt and (vpu_cols % 8) != 0):
                    raise FormalVerificationError(
                        'ILLEGAL_VSTREAM',
                        f'tap_red_a_sq=1 illegal shape cols={vpu_cols} use_imm_cnt={use_imm_cnt}',
                        page=page, cmd=cl,
                    )
            if use_imm_cnt and override_dims and override_agu:
                s1_is_vld = s1_needed and (cfg_s1_src in (1, 2, 3))
                s2_is_vld = s2_needed and (cfg_s2_src in (1, 2))
                s1_wrap = s1_is_vld and in1_bcast
                s2_wrap = s2_is_vld and in2_bcast
                rb_wrap = s1_is_rb
                if s1_wrap or s2_wrap or rb_wrap:
                    stats['s1_wrap_ops'] += 1
                    row_vecs = vpu_cols // 8
                    if (
                        vpu_cols <= 0 or (vpu_cols % 8) != 0 or vec_count <= 0
                        or no_reset_agu or cfg_bg_pf_mode != 0 or cfg_tap_rb != 0
                        or (rb_wrap and (vpu_cols > 4096 or rb_base + row_vecs > 512))
                        or (vec_count > vpu_rows * row_vecs)
                        or (in_st != in_rb)
                        or (cfg_sink_vst in (1, 2, 3) and out_st != out_rb)
                        or (s1_is_vld and not s1_wrap and (in1_u8_mask or (out_st if in1_use_out else in_st) != (out_rb if in1_use_out else in_rb)))
                        or (s2_is_vld and not s2_wrap and ((out_st if in2_use_out else in_st) != (out_rb if in2_use_out else in_rb)))
                    ):
                        raise FormalVerificationError(
                            'ILLEGAL_VSTREAM',
                            f'wrap guard violated: cols={vpu_cols} rows={vpu_rows} vec_count={vec_count} '
                            f'in_st={in_st}/{in_rb} out_st={out_st}/{out_rb} no_reset={no_reset_agu} tap_rb={cfg_tap_rb}',
                            page=page, cmd=cl,
                        )
    return stats


def _add_ivs(d: dict[str, list[tuple[int, int]]], space: str, ivs: list[tuple[int, int]]) -> None:
    if not ivs:
        return
    if space in d:
        d[space].extend(ivs)
    else:
        d[space] = list(ivs)


def _ceil16(v: int) -> int:
    return (v + 15) & ~15


def _hd_pitch_span_rtl(rows: int, pitch: int) -> tuple[int, bool]:
    """Bit-exact model of engine dispatch lines 83-107 (`rows <= 8193` guard!)."""
    if rows > DMA_PIPE_MAX_ROWS:
        return (0, True)
    rm1 = 0 if rows <= 1 else (rows - 1)
    if rm1 == 0:
        span = 0
    elif rm1 == 1:
        span = pitch
    elif rm1 == 2:
        span = pitch << 1
    elif rm1 == 3:
        span = (pitch << 1) + pitch
    elif rm1 == 4:
        span = pitch << 2
    else:
        # Next power-of-2 ceiling up to 8192 (since rows <= 8193 -> rm1 <= 8192)
        p2 = 8
        while p2 < rm1:
            p2 <<= 1
        span = pitch * p2
    return (span, False)


def decode_and_validate_record(
    rec: bytes,
    *,
    page: int,
    rec_idx: int,
    lane_seq: int,
    imem_depth: int,
    imem_words_raw: list[int | None] | None = None,
    allow_m1_fold: bool = True,
    allow_asic_ext: bool = False,
    image_bytes: bytes | None = None,
) -> DecodedCmd:
    """Independently decode & bounds-check one 64B wire format v2 record matching the OpenNPU v1.0 ABI."""
    if len(rec) != 64:
        raise FormalVerificationError('BAD_RECORD_SIZE', f'Expected 64B record, got {len(rec)}', page=page)
    ctl, op, fl = struct.unpack_from('<QII', rec, 0)
    args = struct.unpack_from('<12I', rec, 16)

    w0 = ctl & 0xFFFF
    w1 = (ctl >> 16) & 0xFFFF
    w2 = (ctl >> 32) & 0xFFFF
    rg = (ctl >> 48) & 0xF
    wg = (ctl >> 52) & 0xF
    engine = (ctl >> 56) & 0x3
    resv = (ctl >> 58) & 0x3F

    if engine > 2 or resv != 0:
        raise FormalVerificationError(
            'BAD_RECORD_CTL', f'Invalid engine={engine} or reserved bits={resv:#x}', page=page, cmd=f'rec{rec_idx}'
        )
    waits = (w0, w1, w2)
    if waits[engine] != 0:
        raise FormalVerificationError(
            'SELF_WAIT_FORBIDDEN', f'Engine {engine} has non-zero self-wait {waits[engine]}',
            page=page, cmd=f'E{engine}#{lane_seq}:OP{op}',
        )

    cmd = DecodedCmd(
        page=page, rec_idx=rec_idx, engine=engine, seq=lane_seq,
        waits=waits, read_groups=rg, write_groups=wg, op=op, flags=fl, args=args,
    )
    cl = cmd.label

    # Bitmasks matching grouped record ports
    pe_a_mask = 0b1000 if (fl & 1) else 0b0100
    pe_b_mask = 0b0010 if (fl & 2) else 0b0001
    pe_c_mask = 0b1000 if (fl & 4) else 0b0100
    dma_g_mask = 1 << (fl & 3)

    # ------------------------------------------------------------------
    # Engine 0: PE (OP2 Morph-PE GEMM ONLY)
    # ------------------------------------------------------------------
    if engine == 0:
        if op != 2:
            raise FormalVerificationError('ILLEGAL_PE_OPCODE', f'Unsupported PE opcode {op}', page=page, cmd=cl)
        morph_bits = (fl >> 8) & 0x3F
        if morph_bits == 0:
            raise FormalVerificationError('LEGACY_OP2_STRIPPED', 'Legacy OP2 rejected', page=page, cmd=cl)
        gemv_m1_fold = bool(fl & (1 << 7))
        if gemv_m1_fold:
            if not allow_m1_fold:
                raise FormalVerificationError(
                    'ILLEGAL_OP2_M1_FOLD_FLAGS',
                    f'OP2 gemv_m1_fold (flags[7]=1) forbidden when allow_m1_fold=False (flags={fl:#x})',
                    page=page, cmd=cl,
                )
            # Single-row W4-g32 legality for OP2 flags[7] (gemv_m1_fold):
            # W4-g32 (flags[4]==1 && flags[11]==1), !int8 (flags[10]==0), morph_mode==1 (4x64), K32, flags[6:5]==0, M==1
            fold_m_rows = args[0] & 0xFFFF
            fold_legal = (
                bool(fl & (1 << 4))
                and bool(fl & (1 << 11))
                and not bool(fl & (1 << 10))
                and (((fl >> 8) & 0x3) == 1)
                and (((fl >> 12) & 0x3) == 1)
                and (((fl >> 5) & 0x3) == 0)
                and (fold_m_rows == 1)
            )
            if not fold_legal:
                raise FormalVerificationError(
                    'ILLEGAL_OP2_M1_FOLD_FLAGS',
                    f'OP2 gemv_m1_fold (flags[7]=1) violates the single-row W4-g32 constraints (flags={fl:#x}, M={fold_m_rows})',
                    page=page, cmd=cl,
                )
        pe_hi_ok = ((fl >> 17) == 0) if allow_asic_ext else ((fl >> 14) == 0)
        pe_morph_valid = (
            pe_hi_ok
            and (((fl >> 5) & 0x3) == 0)
            and (((fl >> 8) & 0x3) != 3)
            and (((fl >> 12) & 0x3) != 3)
            and not ((fl & (1 << 10)) and ((fl & (1 << 11)) or (fl & (1 << 4))))
            and not ((fl & (1 << 14)) and (fl & (1 << 15)))
            and (bool(fl & (1 << 11)) == bool(fl & (1 << 4)))
            and (not (fl & (1 << 11)) or (((fl >> 12) & 0x3) == 1))
            and (not (fl & (1 << 10)) or not (fl & (1 << 3)))
        )
        if not pe_morph_valid or any(a != 0 for a in args[6:]):
            raise FormalVerificationError('ILLEGAL_PE_FLAGS', f'Invalid Morph-PE flags={fl:#x} or tail args', page=page, cmd=cl)
        if rg != (pe_a_mask | pe_b_mask) or wg != pe_c_mask:
            raise FormalVerificationError(
                'BAD_PORT_LEASE', f'PE lease mismatch rg={rg:#x} wg={wg:#x}', page=page, cmd=cl
            )
        rows = args[0] & 0xFFFF
        cols = (args[0] >> 16) & 0xFFFF
        k = args[1]
        a_addr, b_addr, c_addr, c_stride = args[2], args[3], args[4], args[5]
        is_int8 = bool(fl & (1 << 10))
        is_w4 = bool(fl & (1 << 4))
        c_bf16 = bool(fl & (1 << 3))
        if rows == 0 or cols == 0:
            raise FormalVerificationError('BAD_PE_SHAPE', f'Zero PE dim rows={rows} cols={cols}', page=page, cmd=cl)
        if (is_w4 or is_int8) and ((cols & 31) != 0 or k < 32 or (k & 31) != 0):
            raise FormalVerificationError('BAD_PE_ALIGN', f'W4/INT8 alignment cols={cols} k={k}', page=page, cmd=cl)
        if not (is_w4 or is_int8) and ((cols & 15) != 0 or k < 16 or (k & 15) != 0):
            raise FormalVerificationError('BAD_PE_ALIGN', f'BF16 alignment cols={cols} k={k}', page=page, cmd=cl)
        if k > 12288 or (a_addr & 63) != 0 or (b_addr & 63) != 0 or (c_addr & 15) != 0 or (c_stride & 15) != 0 or c_stride >= (1 << 20):
            raise FormalVerificationError('BAD_PE_ADDR', f'Alignment/range violation a={a_addr:#x} b={b_addr:#x} c={c_addr:#x}', page=page, cmd=cl)
        a_step = k if is_int8 else 2 * k
        result_row = (2 if c_bf16 else 4) * cols
        c_row = _ceil16(result_row)
        if c_stride < result_row:
            raise FormalVerificationError('BAD_PE_STRIDE', f'c_stride {c_stride} < result_row {result_row}', page=page, cmd=cl)
        a_end = a_addr + rows * a_step
        if is_w4:
            b_bytes = (cols // 32) * ((k // 32) * 576)
        else:
            b_bytes = cols * a_step
        b_end = b_addr + b_bytes
        c_end = c_addr + (rows - 1) * c_stride + c_row
        if a_end > X_BYTES or b_end > W_BYTES or c_end > X_BYTES:
            raise FormalVerificationError(
                'SRAM_OOB',
                f'PE OOB a_end={a_end} (X={X_BYTES}) b_end={b_end} (W={W_BYTES}) c_end={c_end}', page=page, cmd=cl,
            )
        a_sp = 'X1' if (fl & 1) else 'X0'
        b_sp = 'W1' if (fl & 2) else 'W0'
        c_sp = 'X1' if (fl & 4) else 'X0'
        if a_sp == c_sp and (a_addr < c_end and c_addr < a_end):
            raise FormalVerificationError('PE_AC_ALIAS', f'PE A/C overlap on {a_sp}', page=page, cmd=cl)
        _add_ivs(cmd.reads, a_sp, [(a_addr, a_end)])
        _add_ivs(cmd.reads, b_sp, [(b_addr, b_end)])
        c_ivs = [(c_addr + r * c_stride, c_addr + r * c_stride + result_row) for r in range(rows)]
        _add_ivs(cmd.must_writes, c_sp, c_ivs)
        _add_ivs(cmd.may_writes, c_sp, c_ivs)

    # ------------------------------------------------------------------
    # Engine 1: COMP (OP18 X->W Packer & OP21 VPU_LAUNCH ONLY)
    # ------------------------------------------------------------------
    elif engine == 1:
        if op == 18:
            if (fl >> 4) != 0 or ((fl & 8) and not (fl & 4)) or any(a != 0 for a in args[6:]):
                raise FormalVerificationError('ILLEGAL_OP18_FLAGS', f'OP18 flags={fl:#x}', page=page, cmd=cl)
            if rg != pe_a_mask or wg != pe_b_mask:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP18 lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            rows = args[0] & 0xFFFF
            if (args[0] >> 16) != 0:
                raise FormalVerificationError('BAD_OP18_SHAPE', f'OP18 arg2 hi nonzero', page=page, cmd=cl)
            cols = args[1] & 0xFFFF
            pad_rows = (args[1] >> 16) & 0xFFFF
            x_addr, arg5, w_addr, x_stride = args[2], args[3], args[4], args[5]
            pack_row = 2 * cols
            if (
                rows == 0 or rows > pad_rows or pad_rows > 4096 or (pad_rows & 15) != 0
                or cols == 0 or cols > 4096 or (cols & 15) != 0
                or (x_addr & 31) != 0 or arg5 != 0 or (w_addr & 63) != 0
                or (x_stride & 31) != 0 or x_stride >= (1 << 20) or x_stride < pack_row
            ):
                raise FormalVerificationError('BAD_OP18_GEOM', f'OP18 geometry invalid', page=page, cmd=cl)
            x_end = x_addr + (rows - 1) * x_stride + pack_row
            w_end = w_addr + pad_rows * pack_row
            if x_end > X_BYTES or w_end > W_BYTES:
                raise FormalVerificationError('SRAM_OOB', f'OP18 OOB x_end={x_end} w_end={w_end}', page=page, cmd=cl)
            x_sp = 'X1' if (fl & 1) else 'X0'
            w_sp = 'W1' if (fl & 2) else 'W0'
            x_ivs = [(x_addr + r * x_stride, x_addr + r * x_stride + pack_row) for r in range(rows)]
            _add_ivs(cmd.reads, x_sp, x_ivs)
            _add_ivs(cmd.must_writes, w_sp, [(w_addr, w_end)])
            _add_ivs(cmd.may_writes, w_sp, [(w_addr, w_end)])

        elif op == 21:
            in_cnt = (fl >> 7) & 0x7
            if (fl >> 24) != 0 or (fl & 2) != 0 or not (1 <= in_cnt <= 3):
                raise FormalVerificationError('ILLEGAL_OP21_FLAGS', f'OP21 flags={fl:#x}', page=page, cmd=cl)
            if rg != pe_a_mask or wg != pe_a_mask:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP21 lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            start_pc = args[0] & 0xFF
            pc_hi_zero = ((args[0] >> 8) & 0xFF) == 0 and ((args[0] >> 25) & 0x7F) == 0
            imem_words = (args[0] >> 16) & 0x1FF
            khash = args[1]
            vpu_rows = (args[2] >> 16) & 0xFFFF
            vpu_cols = args[2] & 0xFFFF
            a0_addr, a1_addr, a2_addr, out_addr = args[3], args[4], args[5], args[6]
            in_st_raw = (args[7] >> 16) & 0xFFFF
            out_st_raw = args[7] & 0xFFFF
            srf0, srf1, aux_meta = args[8], args[9], args[10]
            kind_code = (fl >> 10) & 0x1F
            is_sm = (kind_code == 4)
            is_argm = (kind_code == 11)
            uses_rb = kind_code in (1, 2, 4, 9, 10, 12)
            rb_ok = (not uses_rb) or (vpu_cols <= 2048 if is_sm else vpu_cols <= 4096)
            if not pc_hi_zero or imem_words < 1 or imem_words > imem_depth or (start_pc + imem_words) > imem_depth:
                raise FormalVerificationError(
                    'IMEM_OOB', f'OP21 IMEM [{start_pc}..{start_pc + imem_words}) > {imem_depth}', page=page, cmd=cl
                )
            if khash == 0 or vpu_rows == 0 or vpu_cols == 0 or not rb_ok:
                raise FormalVerificationError(
                    'BAD_OP21_META', f'OP21 khash={khash:#x} rows={vpu_rows} cols={vpu_cols} rb_ok={rb_ok}', page=page, cmd=cl
                )

            # Hardware physical bounds matching grouped record check lines 411-445
            u8m_rb = _ceil16(vpu_cols)
            bf16_rb = _ceil16(vpu_cols * 2)
            fp32_rb = _ceil16(vpu_cols * 4)
            in_rb = u8m_rb if (fl & (1 << 21)) else (bf16_rb if (fl & 4) else fp32_rb)
            out_rb = 16 if is_argm else (u8m_rb if (fl & (1 << 22)) else (bf16_rb if (fl & 8) else fp32_rb))
            a1_rb = u8m_rb if (fl & (1 << 20)) else (out_rb if (fl & (1 << 18)) else in_rb)
            a2_rb = out_rb if (fl & (1 << 19)) else in_rb
            use_inst_dtype = bool(fl & (1 << 17))
            a0_chk_rb = fp32_rb if use_inst_dtype else in_rb
            a1_chk_rb = 16 if ((fl & (1 << 15)) and kind_code == 7) else (u8m_rb if (fl & (1 << 20)) else (fp32_rb if use_inst_dtype else a1_rb))
            a2_chk_rb = 16 if ((fl & (1 << 16)) and kind_code == 7) else (fp32_rb if use_inst_dtype else a2_rb)
            out_chk_rb = 16 if is_argm else (fp32_rb if use_inst_dtype else out_rb)

            in_st = in_st_raw if in_st_raw != 0 else in_rb
            out_st = out_st_raw if out_st_raw != 0 else out_rb
            u8m_st_raw = srf1 & 0xFFFF
            u8m_st = u8m_st_raw if u8m_st_raw != 0 else u8m_rb
            prior = vpu_rows - 1
            in_span = prior * in_st
            out_span = prior * out_st
            u8m_span = prior * u8m_st
            a1_span = 0 if (fl & (1 << 15)) else (u8m_span if (fl & (1 << 20)) else (out_span if (fl & (1 << 18)) else in_span))
            a2_span = 0 if (fl & (1 << 16)) else (out_span if (fl & (1 << 19)) else in_span)

            a0_end = a0_addr + in_span + a0_chk_rb
            a1_end = a1_addr + a1_span + a1_chk_rb
            a2_end = a2_addr + a2_span + a2_chk_rb
            out_end = out_addr + (0 if is_argm else out_span) + out_chk_rb

            if (
                (vpu_rows > 1 and in_st_raw != 0 and in_st_raw < in_rb)
                or (vpu_rows > 1 and not is_argm and out_st_raw != 0 and out_st_raw < out_rb)
                or ((fl & (1 << 20)) and ((srf1 & 0xF) != 0 or (vpu_rows > 1 and not (fl & (1 << 15)) and u8m_st_raw != 0 and u8m_st_raw < u8m_rb)))
                or (a0_addr & 0xF) != 0 or a0_end > X_BYTES
                or (in_cnt < 2 and a1_addr != 0) or (in_cnt >= 2 and ((a1_addr & 0xF) != 0 or a1_end > X_BYTES))
                or (in_cnt < 3 and a2_addr != 0) or (in_cnt >= 3 and ((a2_addr & 0xF) != 0 or a2_end > X_BYTES))
                or (out_addr & 0xF) != 0 or out_end > X_BYTES
                or (args[7] & 0xF) != 0 or ((args[7] >> 16) & 0xF) != 0
            ):
                raise FormalVerificationError(
                    'SRAM_OOB',
                    f'OP21 bounds/align fail a0_end={a0_end} a1_end={a1_end} a2_end={a2_end} out_end={out_end} (X={X_BYTES})',
                    page=page, cmd=cl,
                )

            # Exact active byte widths for `_SymMemory` provenance:
            # PRIMARY SOURCE OF TRUTH: decode actual 64-bit VPU machine code loaded into IMEM by OP20
            # (ZERO reliance on compiler software-hint `aux_meta`, which silicon ignores!).
            # Fallback to `fl`/`aux_meta` ONLY for synthetic unit-test NOP IMEM stubs.
            has_dtype_meta = bool(aux_meta & (1 << 27))
            hint_in0_eb = 1 if ((fl & (1 << 21)) or (use_inst_dtype and has_dtype_meta and bool(aux_meta & (1 << 22)))) else (2 if (fl & 4) else 4)
            hint_out_eb = 1 if ((fl & (1 << 22)) or (use_inst_dtype and has_dtype_meta and bool(aux_meta & (1 << 23)))) else (2 if (fl & 8) else 4)
            if has_dtype_meta:
                if aux_meta & (1 << 31):
                    hint_a1_eb = 4  # broadcast scalar lane
                elif aux_meta & (1 << 30):
                    hint_a1_eb = 1  # true u8 mask
                elif aux_meta & (1 << 28):
                    hint_a1_eb = 2  # bf16
                else:
                    hint_a1_eb = 4  # fp32
                hint_a2_eb = 2 if (aux_meta & (1 << 29)) else 4
            else:
                hint_a1_eb = 1 if (fl & (1 << 20)) else (hint_out_eb if (fl & (1 << 18)) else hint_in0_eb)
                hint_a2_eb = hint_out_eb if (fl & (1 << 19)) else hint_in0_eb

            imem_rd_eb: dict[int, int] = {}
            imem_wr_eb: dict[int, int] = {}
            vstream_stats: dict[str, int] = {}
            if imem_words_raw is not None:
                sl = imem_words_raw[start_pc: start_pc + imem_words]
                if len(sl) == imem_words and all(v is not None for v in sl):
                    sl_ints = [int(v) for v in sl]
                    imem_rd_eb, imem_wr_eb = decode_op21_imem_widths_rtl(sl_ints, fl)
                    vstream_stats = check_op21_vstream_guards(
                        sl_ints, fl, vpu_rows, vpu_cols, in_st, out_st, in_rb, out_rb,
                        page=page, cl=cl,
                    )

            in0_eb = imem_rd_eb.get(0, hint_in0_eb)
            a1_eb = imem_rd_eb.get(1, hint_a1_eb)
            a2_eb = imem_rd_eb.get(2, hint_a2_eb)
            out_eb = imem_wr_eb.get(3, hint_out_eb)

            # Advisory transparency audit: flag any discrepancy between compiler `aux_meta` hint and actual IMEM machine code!
            if has_dtype_meta and (imem_rd_eb or imem_wr_eb):
                if 0 in imem_rd_eb and imem_rd_eb[0] != hint_in0_eb:
                    cmd.aux_meta_warnings.append(f'{cl}: AGU0 aux_meta hint={hint_in0_eb}B vs hardware IMEM={imem_rd_eb[0]}B (khash={khash:#x})')
                if in_cnt >= 2 and 1 in imem_rd_eb and imem_rd_eb[1] != hint_a1_eb and not (aux_meta & (1 << 31)):
                    cmd.aux_meta_warnings.append(f'{cl}: AGU1 aux_meta hint={hint_a1_eb}B vs hardware IMEM={imem_rd_eb[1]}B (khash={khash:#x})')
                if in_cnt >= 3 and 2 in imem_rd_eb and imem_rd_eb[2] != hint_a2_eb:
                    cmd.aux_meta_warnings.append(f'{cl}: AGU2 aux_meta hint={hint_a2_eb}B vs hardware IMEM={imem_rd_eb[2]}B (khash={khash:#x})')
                if 3 in imem_wr_eb and imem_wr_eb[3] != hint_out_eb and not is_argm:
                    cmd.aux_meta_warnings.append(f'{cl}: AGU3 aux_meta hint={hint_out_eb}B vs hardware IMEM={imem_wr_eb[3]}B (khash={khash:#x})')

            x_sp = 'X1' if (fl & 1) else 'X0'
            # Read AGU0
            a0_ivs = [(a0_addr + r * in_st, a0_addr + r * in_st + vpu_cols * in0_eb) for r in range(vpu_rows)]
            _add_ivs(cmd.reads, x_sp, a0_ivs)
            # Read AGU1
            if in_cnt >= 2:
                a1_bcast = bool(fl & (1 << 15))
                if kind_code == 12:
                    # GROUPNORM: AGU1 is per-channel gamma[0..vpu_rows-1] (4B FP32 per channel in group)
                    a1_ivs = [(a1_addr, a1_addr + vpu_rows * 4)]
                elif a1_bcast and kind_code == 7 and (not has_dtype_meta or bool(aux_meta & (1 << 31))):
                    a1_ivs = [(a1_addr, a1_addr + 4)]
                elif a1_bcast:
                    a1_ivs = [(a1_addr, a1_addr + vpu_cols * a1_eb)]
                else:
                    a1_st = u8m_st if (fl & (1 << 20)) else (out_st if (fl & (1 << 18)) else in_st)
                    a1_ivs = [(a1_addr + r * a1_st, a1_addr + r * a1_st + vpu_cols * a1_eb) for r in range(vpu_rows)]
                _add_ivs(cmd.reads, x_sp, a1_ivs)
            # Read AGU2
            if in_cnt >= 3:
                a2_bcast = bool(fl & (1 << 16))
                if kind_code == 12:
                    # GROUPNORM: AGU2 is per-channel beta[0..vpu_rows-1] (4B FP32 per channel in group)
                    a2_ivs = [(a2_addr, a2_addr + vpu_rows * 4)]
                elif a2_bcast and kind_code == 7:
                    a2_ivs = [(a2_addr, a2_addr + 4)]
                elif a2_bcast:
                    a2_ivs = [(a2_addr, a2_addr + vpu_cols * a2_eb)]
                else:
                    a2_st = out_st if (fl & (1 << 19)) else in_st
                    a2_ivs = [(a2_addr + r * a2_st, a2_addr + r * a2_st + vpu_cols * a2_eb) for r in range(vpu_rows)]
                _add_ivs(cmd.reads, x_sp, a2_ivs)

            # Read IMEM
            _add_ivs(cmd.reads, 'IMEM', [(start_pc * IMEM_WORD_BYTES, (start_pc + imem_words) * IMEM_WORD_BYTES)])

            # Write AGU3
            if is_argm:
                w_ivs = [(out_addr, out_addr + 16)]
                _add_ivs(cmd.must_writes, x_sp, w_ivs)
                _add_ivs(cmd.may_writes, x_sp, w_ivs)
            elif use_inst_dtype and (not has_dtype_meta) and (3 not in imem_wr_eb):
                # Fail-closed: unknown per-instruction VST dtype -> may write physical envelope, must_write = empty!
                _add_ivs(cmd.may_writes, x_sp, [(out_addr, out_end)])
            else:
                w_ivs = [(out_addr + r * out_st, out_addr + r * out_st + vpu_cols * out_eb) for r in range(vpu_rows)]
                _add_ivs(cmd.must_writes, x_sp, w_ivs)
                _add_ivs(cmd.may_writes, x_sp, w_ivs)

            cmd.op21_meta = dict(
                start_pc=start_pc, num_words=imem_words, hash32=khash, kind_code=kind_code,
                vstream_stats=vstream_stats,
            )
        else:
            raise FormalVerificationError(
                'LEGACY_COMP_STRIPPED', f'Legacy COMP OP{op} rejected', page=page, cmd=cl
            )

    # ------------------------------------------------------------------
    # Engine 2: DMA (OP4 linear/2D/4D-window, OP5 linear/2D, OP17, OP20)
    # ------------------------------------------------------------------
    elif engine == 2:
        if op == 20:
            if (fl >> 2) != 0 or any(a != 0 for a in args[4:]):
                raise FormalVerificationError('ILLEGAL_OP20_FLAGS', f'OP20 flags={fl:#x}', page=page, cmd=cl)
            if rg != 0 or wg != 0:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP20 must have rg=0 wg=0', page=page, cmd=cl)
            ddr_src, imem_dst, num_w, khash = args[0], args[1], args[2], args[3]
            ddr_bytes = _ceil16(num_w * IMEM_WORD_BYTES)
            if (
                (ddr_src & 0xF) != 0 or imem_dst >= imem_depth or num_w < 1 or num_w > imem_depth
                or (imem_dst + num_w) > imem_depth or khash == 0 or (ddr_src + ddr_bytes) > DDR_LIMIT
            ):
                raise FormalVerificationError(
                    'IMEM_OOB', f'OP20 OOB/bad ddr={ddr_src:#x} dst={imem_dst} words={num_w} khash={khash:#x}',
                    page=page, cmd=cl,
                )
            _add_ivs(cmd.reads, 'DDR', [(ddr_src, ddr_src + ddr_bytes)])
            im_iv = [(imem_dst * IMEM_WORD_BYTES, (imem_dst + num_w) * IMEM_WORD_BYTES)]
            _add_ivs(cmd.must_writes, 'IMEM', im_iv)
            # If invalidate_tag=1, OP20 mutates ALL IMEM tag state -> may_writes entire IMEM!
            if fl & 2:
                _add_ivs(cmd.may_writes, 'IMEM', [(0, imem_depth * IMEM_WORD_BYTES)])
            else:
                _add_ivs(cmd.may_writes, 'IMEM', im_iv)
            cmd.op20_meta = dict(
                ddr_src=ddr_src, imem_dst=imem_dst, num_words=num_w, hash32=khash,
                invalidate_tag=bool(fl & 2),
            )

        elif op == 17:
            if (fl >> 5) != 0 or (fl & 8) != 0 or any(a != 0 for a in args[6:]):
                raise FormalVerificationError('ILLEGAL_OP17_FLAGS', f'OP17 flags={fl:#x}', page=page, cmd=cl)
            if rg != pe_c_mask or wg != dma_g_mask:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP17 lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            tbl_base, dst_sram, row_bytes, tbl_rows, row_stride, idx_byte = args[:6]
            if (
                row_bytes == 0 or tbl_rows == 0 or (tbl_rows >> 16) != 0 or row_stride < row_bytes
                or (row_stride >> 24) != 0
                or ((tbl_base | dst_sram | row_bytes | row_stride) & 0xF) != 0 or (idx_byte & 3) != 0
            ):
                raise FormalVerificationError('BAD_OP17_GEOM', f'OP17 bad alignment/geom', page=page, cmd=cl)
            ddr_end = tbl_base + (tbl_rows - 1) * row_stride + row_bytes
            dst_sp = GROUPS[fl & 3]
            sram_end = dst_sram + row_bytes
            if ddr_end > DDR_LIMIT or sram_end > BANK_LIMITS[dst_sp] or idx_byte > (X_BYTES - 4):
                raise FormalVerificationError('SRAM_OOB', f'OP17 OOB ddr_end={ddr_end:#x} sram_end={sram_end}', page=page, cmd=cl)
            idx_sp = 'X1' if (fl & 4) else 'X0'
            idx_beat = idx_byte & ~0xF
            if dst_sp == idx_sp and not (sram_end <= idx_beat or idx_beat + 16 <= dst_sram):
                raise FormalVerificationError('OP17_IDX_ALIAS', f'OP17 dst aliases index beat on {dst_sp}', page=page, cmd=cl)
            _add_ivs(cmd.reads, idx_sp, [(idx_byte, idx_byte + 4)])
            _add_ivs(cmd.reads, 'DDR', [(tbl_base, ddr_end)])
            _add_ivs(cmd.must_writes, dst_sp, [(dst_sram, sram_end)])
            _add_ivs(cmd.may_writes, dst_sp, [(dst_sram, sram_end)])

        elif op == 4 and (fl & 128):
            # 4D Sliding-Window / Zero-Pad / Coalesced OP4 load
            if (fl >> 10) != 0 or (fl & 0x7C) != 0 or ((fl & 256) and (fl & 512)):
                raise FormalVerificationError('ILLEGAL_OP4WIN_FLAGS', f'OP4-win flags={fl:#x}', page=page, cmd=cl)
            if rg != 0 or wg != dma_g_mask:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP4-win lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            dst_sp = GROUPS[fl & 3]
            strip_b = args[2]
            kh = args[3] & 0xFFFF
            out_w = (args[3] >> 16) & 0xFFFF
            if strip_b == 0 or kh == 0 or out_w == 0:
                raise FormalVerificationError('BAD_OP4WIN_GEOM', 'OP4-win zero dim', page=page, cmd=cl)
            if any((args[k] & 0xF) != 0 for k in (0, 1, 2, 4, 5, 6, 7, 9, 10)):
                raise FormalVerificationError('BAD_OP4WIN_ALIGN', 'OP4-win 16B alignment violation', page=page, cmd=cl)
            if any((args[k] >> 20) != 0 for k in (4, 5, 6, 7, 10)):
                raise FormalVerificationError('BAD_OP4WIN_HI', 'OP4-win hi bits nonzero', page=page, cmd=cl)
            r_ivs, w_ivs, win_ops = expand_op4_window_rtl(fl, args)
            for a, b in r_ivs:
                if b > DDR_LIMIT:
                    raise FormalVerificationError('DDR_OOB', f'OP4-win DDR OOB {b:#x}', page=page, cmd=cl)
            for a, b in w_ivs:
                if b > BANK_LIMITS[dst_sp]:
                    raise FormalVerificationError('SRAM_OOB', f'OP4-win {dst_sp} OOB {b} > {BANK_LIMITS[dst_sp]}', page=page, cmd=cl)
            _add_ivs(cmd.reads, 'DDR', r_ivs)
            _add_ivs(cmd.must_writes, dst_sp, w_ivs)
            _add_ivs(cmd.may_writes, dst_sp, w_ivs)
            cmd.win_ops = win_ops

        elif op in (18, 19) and allow_asic_ext:
            # ASIC Perception Extension on Engine.DMA:
            #   OP18 = 2D GridSample (Gather + Bilinear Interpolation for RAFT / ZipDepth / ERP Wrap-X)
            #   OP19 = 3x3 Spatial Unfold (for RAFT Convex 8x Upsampling / ERP Circular Wrap-X)
            if (fl >> 6) != 0 or any(a != 0 for a in args[6:]):
                raise FormalVerificationError('ILLEGAL_GRIDSAMPLE_FLAGS', f'OP{op} flags={fl:#x}', page=page, cmd=cl)
            if rg != 0 or wg != dma_g_mask:
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP{op} lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            feat_base, dst_sram, grid_base, hw_packed, num_q, pitch = args[:6]
            in_h = (hw_packed >> 16) & 0xFFFF
            in_w = hw_packed & 0xFFFF
            if in_h == 0 or in_w == 0 or num_q == 0 or (num_q >> 16) != 0 or pitch < 16:
                raise FormalVerificationError('BAD_GRIDSAMPLE_GEOM', f'OP{op} bad dims', page=page, cmd=cl)
            if ((feat_base | dst_sram | grid_base | pitch) & 0xF) != 0 or (op == 19 and grid_base != 0):
                raise FormalVerificationError('BAD_GRIDSAMPLE_ALIGN', f'OP{op} 16B align fail', page=page, cmd=cl)
            dst_sp = GROUPS[fl & 3]
            out_bytes = num_q * (144 if op == 19 else 16)
            feat_end = feat_base + (in_h - 1) * pitch + _ceil16(in_w * (8 if (fl & 8) else 16))
            sram_end = dst_sram + out_bytes
            if feat_end > DDR_LIMIT or sram_end > BANK_LIMITS[dst_sp]:
                raise FormalVerificationError('SRAM_OOB', f'OP{op} OOB feat_end={feat_end:#x} sram_end={sram_end}', page=page, cmd=cl)
            _add_ivs(cmd.reads, 'DDR', [(feat_base, feat_end)])
            if op == 18:
                grid_end = grid_base + _ceil16(num_q * 8)
                if grid_end > DDR_LIMIT:
                    raise FormalVerificationError('DDR_OOB', f'OP18 grid OOB {grid_end:#x}', page=page, cmd=cl)
                _add_ivs(cmd.reads, 'DDR', [(grid_base, grid_end)])
            _add_ivs(cmd.must_writes, dst_sp, [(dst_sram, sram_end)])
            _add_ivs(cmd.may_writes, dst_sp, [(dst_sram, sram_end)])

        elif op == 22 and allow_asic_ext:
            # ASIC Panoramic Projection Engine (`OP_DMA_PANO_PROJECT = 22`, Engine.DMA):
            #   - Unified external input: strictly NV12 (YUV420, BT.601=0 / BT.709=1)
            #   - Internal phase-aligned RGB8 4-tap bilinear resampling
            #   - Branch 1 (`write_onchip`): RGB8 / Norm INT8 / Norm Q8.8 -> On-Chip SRAM
            #   - Branch 2 (`write_ddr`): RGB2YUV Dual-Plane NV12 -> LPDDR for Display / Bring-Up
            if (fl >> 23) != 0 or (args[9] >> 17) != 0 or any(a != 0 for a in args[10:]):
                raise FormalVerificationError('ILLEGAL_PANO_FLAGS', f'OP22 flags={fl:#x} or tail args', page=page, cmd=cl)
            cfg16 = (fl >> 2) & 0xFFFF
            num_views = (fl >> 18) & 0xF
            tgt = cfg16 & 0x7
            lens = (cfg16 >> 3) & 0x7
            sfmt = (cfg16 >> 6) & 0x7
            dfmt = (cfg16 >> 9) & 0x7
            write_onchip = bool(cfg16 & (1 << 13))
            write_ddr = bool(cfg16 & (1 << 14))
            if tgt not in (0, 1, 2, 3) or lens not in (0, 1, 2, 3, 4, 6):
                raise FormalVerificationError('ILLEGAL_PANO_MODEL', f'OP22 tgt={tgt} lens={lens}', page=page, cmd=cl)
            if sfmt not in (0, 1):
                raise FormalVerificationError('ILLEGAL_PANO_SRC_FMT', f'OP22 requires NV12 src_fmt in (0,1), got {sfmt}', page=page, cmd=cl)
            if dfmt not in (0, 1, 2):
                raise FormalVerificationError('ILLEGAL_PANO_DST_FMT', f'OP22 bad onchip_fmt={dfmt}', page=page, cmd=cl)
            if lens == 2 and tgt != 3:
                raise FormalVerificationError(
                    'UNLOWERED_PANO_EXT_LENS',
                    'OP22 reserved lens slot 2 (DoubleSphere) requires COARSE_MESH target=3 lowering',
                    page=page, cmd=cl,
                )
            if not (write_onchip or write_ddr):
                raise FormalVerificationError('ILLEGAL_PANO_OUTPUT_MODE', 'OP22 has neither onchip nor DDR output enabled', page=page, cmd=cl)
            if write_onchip:
                if rg != 0 or wg != dma_g_mask:
                    raise FormalVerificationError('BAD_PORT_LEASE', f'OP22 onchip lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            else:
                if rg != 0 or wg != 0 or (fl & 3) != 0:
                    raise FormalVerificationError('BAD_PORT_LEASE', f'OP22 DDR-only lease must be rg=0 wg=0 grp=0, got rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            if num_views < 1 or num_views > 8 or (tgt != 1 and num_views != 1):
                raise FormalVerificationError('BAD_PANO_VIEWS', f'OP22 num_views={num_views} tgt={tgt}', page=page, cmd=cl)

            src_base, dst_sram, dst_ddr, src_hw, dst_hw, pitch, calib_ddr = args[:7]
            src_h, src_w = (src_hw >> 16) & 0xFFFF, src_hw & 0xFFFF
            dst_h, dst_w = (dst_hw >> 16) & 0xFFFF, dst_hw & 0xFFFF
            dual_eye = bool(cfg16 & (1 << 12))
            if (
                src_h < 2 or src_w < 2 or dst_h < 2 or dst_w < 2
                or (src_h & 1) != 0 or (src_w & 1) != 0 or (dst_h & 1) != 0 or (dst_w & 1) != 0
            ):
                raise FormalVerificationError('BAD_PANO_GEOM', f'OP22 NV12 dims src=({src_h},{src_w}) dst=({dst_h},{dst_w})', page=page, cmd=cl)
            if pitch < src_w or ((src_base | dst_sram | dst_ddr | pitch | calib_ddr) & 0xF) != 0:
                raise FormalVerificationError('BAD_PANO_ALIGN', 'OP22 16B alignment or pitch violation', page=page, cmd=cl)
            if (not write_onchip and dst_sram != 0) or (not write_ddr and dst_ddr != 0):
                raise FormalVerificationError('BAD_PANO_ALIGN', 'OP22 disabled branch address must be 0', page=page, cmd=cl)

            if tgt == 3 and calib_ddr == 0:
                raise FormalVerificationError('BAD_PANO_MESH_ADDR', 'OP22 COARSE_MESH requires calib_or_mesh_ddr != 0', page=page, cmd=cl)
            calib_bytes = 2048 if tgt == 3 else (128 if dual_eye else 64)
            eye_offsets: tuple[int, ...] = (0,)
            if calib_ddr != 0:
                calib_end = calib_ddr + calib_bytes
                if calib_end > DDR_LIMIT:
                    raise FormalVerificationError('DDR_OOB', f'OP22 calib/mesh OOB {calib_end:#x}', page=page, cmd=cl)
                _add_ivs(cmd.reads, 'DDR', [(calib_ddr, calib_end)])
                if tgt != 3:
                    if image_bytes is None or calib_end > len(image_bytes):
                        raise FormalVerificationError(
                            'UNINIT_PANO_CALIB',
                            f'OP22 calibration [{calib_ddr:#x}..{calib_end:#x}) outside static image '
                            f'({0 if image_bytes is None else len(image_bytes):#x})',
                            page=page, cmd=cl,
                        )
                    off0 = struct.unpack_from('<I', image_bytes, calib_ddr + 52)[0]
                    if dual_eye:
                        off1 = struct.unpack_from('<I', image_bytes, calib_ddr + 64 + 52)[0]
                        eye_offsets = (off0, off1)
                    else:
                        eye_offsets = (off0,)
                    cmd.op22_calib_span = (calib_ddr, calib_end)

            nv12_src_rows = src_h + (src_h // 2)
            src_span = (nv12_src_rows - 1) * pitch + _ceil16(src_w)
            eff_src_ivs: list[tuple[int, int]] = []
            for eye_i, eye_off in enumerate(eye_offsets):
                if (eye_off & 1) != 0:
                    raise FormalVerificationError(
                        'BAD_PANO_ALIGN', f'OP22 eye{eye_i} cal_src_off={eye_off:#x} must be 2B-aligned', page=page, cmd=cl
                    )
                eff_src_base = src_base + eye_off
                eff_src_end = eff_src_base + src_span
                if eff_src_end > DDR_LIMIT:
                    raise FormalVerificationError(
                        'DDR_OOB',
                        f'OP22 eye{eye_i} NV12 Y+UV source OOB {eff_src_end:#x} (base={src_base:#x} + off={eye_off:#x})',
                        page=page, cmd=cl,
                    )
                eff_src_ivs.append((eff_src_base, eff_src_end))
            _add_ivs(cmd.reads, 'DDR', eff_src_ivs)

            if write_onchip:
                dst_sp = GROUPS[fl & 3]
                bpp = 8 if dfmt == 2 else 4
                onchip_row_pitch = (dst_w * bpp + 31) & ~31
                onchip_bytes = num_views * dst_h * onchip_row_pitch
                sram_end = dst_sram + onchip_bytes
                if sram_end > BANK_LIMITS[dst_sp]:
                    raise FormalVerificationError('SRAM_OOB', f'OP22 {dst_sp} OOB {sram_end} > {BANK_LIMITS[dst_sp]}', page=page, cmd=cl)
                _add_ivs(cmd.must_writes, dst_sp, [(dst_sram, sram_end)])
                _add_ivs(cmd.may_writes, dst_sp, [(dst_sram, sram_end)])

            if write_ddr:
                # RTL writes only actual Dual-Plane NV12 Y+UV bytes using byte WSTRB (e.g. 54B for 18x2),
                # leaving tail padding bytes untouched. Certify only the exact written interval!
                nv12_exact_bytes = num_views * ((dst_h * dst_w * 3) // 2)
                ddr_out_end = dst_ddr + nv12_exact_bytes
                if ddr_out_end > DDR_LIMIT:
                    raise FormalVerificationError('DDR_OOB', f'OP22 NV12 DDR writeback OOB {ddr_out_end:#x}', page=page, cmd=cl)
                for eff_src_base, eff_src_end in eff_src_ivs:
                    if dst_ddr < eff_src_end and eff_src_base < ddr_out_end:
                        raise FormalVerificationError('PANO_DDR_ALIAS', 'OP22 NV12 DDR writeback aliases NV12 source', page=page, cmd=cl)
                if calib_ddr != 0:
                    c_end = calib_ddr + calib_bytes
                    if dst_ddr < c_end and calib_ddr < ddr_out_end:
                        raise FormalVerificationError('PANO_DDR_ALIAS', 'OP22 NV12 DDR writeback aliases calib/mesh LUT', page=page, cmd=cl)
                _add_ivs(cmd.must_writes, 'DDR', [(dst_ddr, ddr_out_end)])
                _add_ivs(cmd.may_writes, 'DDR', [(dst_ddr, ddr_out_end)])

        elif op in (4, 5):
            if (fl & 4) != 0:
                raise FormalVerificationError('LEGACY_DPB1_STRIPPED', 'DPB1 rejected', page=page, cmd=cl)
            if (fl >> 4) != 0 or any(a != 0 for a in args[6:]):
                raise FormalVerificationError('ILLEGAL_DMA_FLAGS', f'OP{op} flags={fl:#x} or tail args', page=page, cmd=cl)
            if op == 4 and (rg != 0 or wg != dma_g_mask):
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP4 lease rg={rg:#x} wg={wg:#x}', page=page, cmd=cl)
            if op == 5 and ((fl & 0xC) != 0 or rg != dma_g_mask or wg != 0):
                raise FormalVerificationError('BAD_PORT_LEASE', f'OP5 lease rg={rg:#x} wg={wg:#x} fl={fl:#x}', page=page, cmd=cl)
            ddr_addr, sram_addr, rb, rows, dp, sp = args[:6]
            if rb == 0 or ((ddr_addr | sram_addr | rb) & 0xF) != 0:
                raise FormalVerificationError('BAD_DMA_ALIGN', f'OP{op} align/size fail', page=page, cmd=cl)
            is_rows = (rows != 0)
            if not is_rows and (dp != 0 or sp != 0):
                raise FormalVerificationError('BAD_DMA_PITCH', f'OP{op} pitch nonzero when rows=0', page=page, cmd=cl)
            if is_rows:
                if rows < 2 or (rows >> 16) != 0 or ((dp | sp) & 0xF) != 0 or dp >= (1 << 20) or sp >= (1 << 20) or dp < rb or sp < rb:
                    raise FormalVerificationError('BAD_DMA_2D', f'OP{op} 2D geom invalid rows={rows} dp={dp} sp={sp} rb={rb}', page=page, cmd=cl)
            eff_rows = rows if is_rows else 1
            ddr_end = ddr_addr + (eff_rows - 1) * dp + rb
            sram_end = sram_addr + (eff_rows - 1) * sp + rb
            grp = GROUPS[fl & 3]
            if ddr_end > DDR_LIMIT:
                raise FormalVerificationError('DDR_OOB', f'OP{op} DDR OOB {ddr_end:#x} > {DDR_LIMIT:#x}', page=page, cmd=cl)
            if sram_end > BANK_LIMITS[grp]:
                raise FormalVerificationError('SRAM_OOB', f'OP{op} {grp} OOB {sram_end} > {BANK_LIMITS[grp]}', page=page, cmd=cl)

            ddr_ivs = [(ddr_addr, ddr_end)] if (eff_rows == 1 or dp == rb) else [(ddr_addr + r * dp, ddr_addr + r * dp + rb) for r in range(eff_rows)]
            sram_ivs = [(sram_addr, sram_end)] if (eff_rows == 1 or sp == rb) else [(sram_addr + r * sp, sram_addr + r * sp + rb) for r in range(eff_rows)]
            if op == 4:
                _add_ivs(cmd.reads, 'DDR', ddr_ivs)
                _add_ivs(cmd.must_writes, grp, sram_ivs)
                _add_ivs(cmd.may_writes, grp, sram_ivs)
            else:
                _add_ivs(cmd.reads, grp, sram_ivs)
                _add_ivs(cmd.must_writes, 'DDR', ddr_ivs)
                _add_ivs(cmd.may_writes, 'DDR', ddr_ivs)

            # Hardware 4-deep DMA pipelining & `rows > 8193` metadata (engine dispatch)
            waw_lo = ddr_addr if op == 5 else sram_addr
            waw_pitch = dp if op == 5 else sp
            pitch_span, rows_gt_8193 = _hd_pitch_span_rtl(rows, waw_pitch)
            store_span_w = rb + pitch_span
            store_hi_w = waw_lo + store_span_w
            span_ovf = rows_gt_8193 or (store_span_w >= (1 << 33)) or (store_hi_w >= (1 << 33))
            pipe_ok = (not span_ovf) and ((fl & 0xC) == 0)
            cmd.dma_pipe_meta = dict(
                mode=(2 if op == 5 else 1),
                group_mask=dma_g_mask,
                rows=rows,
                rows_gt_8193=rows_gt_8193,
                span_ovf=span_ovf,
                pipe_ok=pipe_ok,
                waw_lo=waw_lo,
                waw_hi=store_hi_w & ((1 << 33) - 1),
            )
        else:
            raise FormalVerificationError('ILLEGAL_DMA_OPCODE', f'Unsupported DMA opcode {op}', page=page, cmd=cl)

    # Coalesce all interval lists
    for d in (cmd.reads, cmd.must_writes, cmd.may_writes):
        for sp in list(d.keys()):
            d[sp] = coalesce_intervals(d[sp])
    return cmd


# ===========================================================================
# 5. Whole-Program Non-Circular Formal Verifier (HB Concurrency + _SymMemory + IMEM)
# ===========================================================================
def verify_binary_program(
    image_bytes: bytes,
    task_meta: dict[str, Any],
    *,
    imem_depth: int = DEFAULT_IMEM_DEPTH,
    check_output_written: bool = True,
    allow_m1_fold: bool = True,
    task_start_clears_tags: bool = False,
) -> dict[str, Any]:
    """Check binary memory accesses and ordering directly from the input image.

    Normal programs must invalidate IMEM tags on the first load. The pinned
    board self-tests also support a hardware task-start reset of all tags.
    This assumption is supplied by the caller, never by an image or manifest.
    """
    # The default profile supports folded W4-g32 GEMV. An explicit older
    # profile or a caller disabling folding must still reject bit 7.
    profile = normalize_profile(task_meta.get('hw_profile', DEFAULT_PROFILE))
    asic_ext = is_asic_profile(profile)
    allow_m1_fold = allow_m1_fold and (profile == DEFAULT_PROFILE or asic_ext)
    table_addr = int(task_meta['table'])
    num_pages = int(task_meta['pages'])
    declared_records = int(task_meta.get('records', -1))
    out_addr = int(task_meta.get('output', 0))
    out_bytes = int(task_meta.get('output_bytes', 0))

    if (table_addr & 0x3F) != 0 or num_pages <= 0 or (table_addr + num_pages * 128) > min(DDR_LIMIT, len(image_bytes)):
        raise FormalVerificationError(
            'BAD_TASK_TABLE',
            f'Invalid task table addr={table_addr:#x} pages={num_pages} img_len={len(image_bytes)}',
        )

    # The entire image initializes DDR. Track OP5 output coverage separately.
    # SRAM banks and instruction memory start uninitialized.
    sym_mem: dict[str, NonCircularSymMemory] = {
        'DDR': NonCircularSymMemory('DDR', default_tag='UNINIT'),
        'W0': NonCircularSymMemory('W0', default_tag='UNINIT'),
        'W1': NonCircularSymMemory('W1', default_tag='UNINIT'),
        'X0': NonCircularSymMemory('X0', default_tag='UNINIT'),
        'X1': NonCircularSymMemory('X1', default_tag='UNINIT'),
        'IMEM': NonCircularSymMemory('IMEM', default_tag='UNINIT'),
    }
    sym_mem['DDR'].write_runs(0, (('INIT_DDR', 0, len(image_bytes)),))
    ddr_written_mem = NonCircularSymMemory('DDR_OP5', default_tag='UNINIT')

    # Exact 16-slot IMEM Segment Tag Table model (vpu imem loader) + raw 64-bit IMEM mirror
    imem_tags: list[dict[str, Any] | None] = [None] * IMEM_TAG_SLOTS
    imem_rr_ptr = 0
    imem_words_raw: list[int | None] = [None] * imem_depth
    aux_meta_warnings: list[str] = []

    total_records_decoded = 0
    total_op2 = 0
    total_op2_m1_fold = 0
    total_op2_m1_fold_active = 0
    total_op4 = 0
    total_op4_win = 0
    total_op5 = 0
    total_op17 = 0
    total_op18 = 0
    total_op20 = 0
    total_op21 = 0
    total_op22 = 0
    total_dma_rows_gt_8193 = 0
    total_dma_pipelined_pairs_checked = 0
    total_cross_engine_pairs_checked = 0
    max_sram_hwm = {'W0': 0, 'W1': 0, 'X0': 0, 'X1': 0}
    vstream_census = {
        'explicit_inner_strides': 0,
        'max_explicit_inner_stride': 0,
        'max_accum_vst_col_words': 0,
        'bg_pf_mode3_ops': 0,
        'bg_pf_mode3_with_s2_ops': 0,
    }

    for p in range(num_pages):
        hdr_off = table_addr + p * 128
        magic, ver, prog_addr, rec_field = struct.unpack_from('<4I', image_bytes, hdr_off)
        pe_cnt, comp_cnt, dma_cnt, phys_beats_raw = struct.unpack_from('<4H', image_bytes, hdr_off + 16)
        phys_beats = phys_beats_raw & 0x7FF
        tail_nonzero = (phys_beats_raw >> 11) != 0 or any(b != 0 for b in image_bytes[hdr_off + 24: hdr_off + 128])
        if magic != OPENNPU_WIRE_MAGIC or ver != OPENNPU_WIRE_VERSION or tail_nonzero:
            raise FormalVerificationError(
                'BAD_PAGE_HEADER',
                f'Bad wire format v2 header magic={magic:#x} ver={ver} tail_nz={tail_nonzero}', page=p,
            )
        compact = bool(rec_field & 0x80000000)
        n_recs = rec_field & 0x7FFFFFFF
        total = pe_cnt + comp_cnt + dma_cnt
        if total == 0 or total > MAX_PAGE_RECORDS or n_recs != total or (prog_addr & 0xF) != 0:
            raise FormalVerificationError(
                'BAD_PAGE_EXTENT',
                f'total={total} n_recs={n_recs} prog_addr={prog_addr:#x}', page=p,
            )
        if compact:
            packed_end = prog_addr + phys_beats * 16
            if phys_beats == 0 or phys_beats >= total * 4 or packed_end > min(DDR_LIMIT, len(image_bytes)):
                raise FormalVerificationError(
                    'BAD_COMPACT_PAGE', f'phys_beats={phys_beats} packed_end={packed_end:#x}', page=p,
                )
            beats = [image_bytes[prog_addr + b * 16: prog_addr + (b + 1) * 16] for b in range(phys_beats)]
            raw_recs = decode_microloop_beats_rtl(beats, p)
            if len(raw_recs) != total:
                raise FormalVerificationError(
                    'MICROLOOP_COUNT_MISMATCH',
                    f'Decoded {len(raw_recs)} records != header total {total}', page=p,
                )
        else:
            prog_end = prog_addr + total * 64
            if phys_beats != 0 or prog_end > min(DDR_LIMIT, len(image_bytes)):
                raise FormalVerificationError(
                    'BAD_RAW_PAGE', f'phys_beats={phys_beats} prog_end={prog_end:#x}', page=p,
                )
            raw_recs = [image_bytes[prog_addr + i * 64: prog_addr + (i + 1) * 64] for i in range(total)]

        total_records_decoded += len(raw_recs)

        # Decode records into 3 engine lanes, enforcing grouped page load-order causality!
        expected_counts = (pe_cnt, comp_cnt, dma_cnt)
        seen = [0, 0, 0]
        lanes: list[list[DecodedCmd]] = [[], [], []]
        page_cmds: list[DecodedCmd] = []
        for r_i, rb in enumerate(raw_recs):
            ctl_lo = struct.unpack_from('<Q', rb, 0)[0]
            eng = (ctl_lo >> 56) & 0x3
            if eng > 2:
                raise FormalVerificationError('BAD_RECORD_LANE', f'Invalid lane {eng}', page=p, cmd=f'rec{r_i}')
            w_tuple = (ctl_lo & 0xFFFF, (ctl_lo >> 16) & 0xFFFF, (ctl_lo >> 32) & 0xFFFF)
            for prod in range(3):
                if prod == eng:
                    if w_tuple[prod] != 0:
                        raise FormalVerificationError('SELF_WAIT_FORBIDDEN', f'Self-wait on lane {eng}', page=p, cmd=f'rec{r_i}')
                elif w_tuple[prod] > seen[prod]:
                    raise FormalVerificationError(
                        'WAIT_CAUSALITY_VIOLATION',
                        f'rec{r_i} (lane {eng}) waits for lane {prod} seq {w_tuple[prod]} > seen {seen[prod]}',
                        page=p, cmd=f'rec{r_i}',
                    )
            if seen[eng] >= expected_counts[eng]:
                raise FormalVerificationError('LANE_OVERFLOW', f'Lane {eng} exceeds header count {expected_counts[eng]}', page=p)
            seen[eng] += 1
            dcmd = decode_and_validate_record(
                rb, page=p, rec_idx=r_i, lane_seq=seen[eng], imem_depth=imem_depth,
                imem_words_raw=imem_words_raw, allow_m1_fold=allow_m1_fold,
                allow_asic_ext=asic_ext, image_bytes=image_bytes,
            )
            if (dcmd.op == 20 and total_op20 == 0 and not (dcmd.flags & 2)
                    and not task_start_clears_tags):
                raise FormalVerificationError(
                    'FIRST_OP20_NO_INVALIDATE',
                    'First OP20 in hardware task must set invalidate_tag (flags[1] == 1)',
                    page=p, cmd=dcmd.label,
                )
            if dcmd.op == 21 and total_op20 == 0:
                raise FormalVerificationError(
                    'OP21_BEFORE_OP20',
                    'VPU launch OP21 encountered before any OP20 IMEM load in task',
                    page=p, cmd=dcmd.label,
                )
            if dcmd.op20_meta is not None:
                m20 = dcmd.op20_meta
                ddr_src = m20['ddr_src']
                dst_w = m20['imem_dst']
                nw = m20['num_words']
                if ddr_src + nw * IMEM_WORD_BYTES <= len(image_bytes):
                    for k_w in range(nw):
                        imem_words_raw[dst_w + k_w] = struct.unpack_from('<Q', image_bytes, ddr_src + k_w * 8)[0]
                else:
                    for k_w in range(nw):
                        imem_words_raw[dst_w + k_w] = None
            if dcmd.aux_meta_warnings:
                aux_meta_warnings.extend(dcmd.aux_meta_warnings)
            lanes[eng].append(dcmd)
            page_cmds.append(dcmd)

            # Update HWM stats & opcode histograms
            for sp in ('W0', 'W1', 'X0', 'X1'):
                for iv_d in (dcmd.reads, dcmd.may_writes):
                    for _, b in iv_d.get(sp, ()):
                        if b > max_sram_hwm[sp]:
                            max_sram_hwm[sp] = b
            if dcmd.op == 2:
                total_op2 += 1
                if dcmd.flags & (1 << 7):
                    total_op2_m1_fold += 1
                    if (dcmd.args[0] & 0xFFFF) == 1:
                        total_op2_m1_fold_active += 1
            elif dcmd.op == 4:
                if dcmd.flags & 128:
                    total_op4_win += 1
                else:
                    total_op4 += 1
            elif dcmd.op == 5:
                total_op5 += 1
            elif dcmd.op == 17:
                total_op17 += 1
            elif dcmd.op == 18:
                total_op18 += 1
            elif dcmd.op == 20:
                total_op20 += 1
            elif dcmd.op == 22:
                total_op22 += 1
            elif dcmd.op == 21:
                total_op21 += 1
                rs = (dcmd.op21_meta or {}).get('vstream_stats') or {}
                vstream_census['explicit_inner_strides'] += int(rs.get('explicit_inner_strides', 0))
                if int(rs.get('max_explicit_inner_stride', 0)) > vstream_census['max_explicit_inner_stride']:
                    vstream_census['max_explicit_inner_stride'] = int(rs['max_explicit_inner_stride'])
                if int(rs.get('max_accum_vst_col_words', 0)) > vstream_census['max_accum_vst_col_words']:
                    vstream_census['max_accum_vst_col_words'] = int(rs['max_accum_vst_col_words'])
                vstream_census['bg_pf_mode3_ops'] += int(rs.get('bg_pf_mode3_ops', 0))
                vstream_census['bg_pf_mode3_with_s2_ops'] += int(rs.get('bg_pf_mode3_with_s2_ops', 0))
            if dcmd.dma_pipe_meta and dcmd.dma_pipe_meta['rows_gt_8193']:
                total_dma_rows_gt_8193 += 1

        if tuple(seen) != expected_counts:
            raise FormalVerificationError('LANE_COUNT_MISMATCH', f'seen={tuple(seen)} != header={expected_counts}', page=p)

        # ------------------------------------------------------------------
        # Build EXACT Happens-Before (`HB`) Transitive Closure inside page `p`!
        #
        # Every command `i` has a vector clock `vc[i] = (max_pe_seq, max_comp_seq, max_dma_seq)`
        # representing all commands guaranteed to have RETIRED before `i` launches:
        #   - PE (lane 0) & COMP (lane 1): strictly sequential (`seq - 1` retires before `seq`).
        #   - DMA (lane 2): can pipeline up to 4-deep if `pipe_ok` & same `mode` & same `group_mask`
        #     & hardware `hd_store_ovl == 0`; otherwise previous DMA retires before this DMA!
        #   - Explicit cross-engine `wait[e]` guarantees `(e, wait[e])` retired before `i`.
        # Because `page_cmds` is ALREADY in valid causal load order (`wait[prod] <= seen[prod]`),
        # one single linear sweep computes the EXACT transitive vector clock `vc[i]`!
        # ------------------------------------------------------------------
        n_pg = len(page_cmds)
        node_of: dict[tuple[int, int], int] = {(c.engine, c.seq): idx for idx, c in enumerate(page_cmds)}
        vc: list[list[int]] = [[0, 0, 0] for _ in range(n_pg)]

        # Track active hardware DMA pipelining window for exact engine dispatch modeling
        dma_window: list[int] = []  # indices in page_cmds currently eligible to be concurrently in-flight

        for idx, c in enumerate(page_cmds):
            cur_vc = [0, 0, 0]
            if c.engine in (0, 1):
                if c.seq > 1:
                    prev_i = node_of[(c.engine, c.seq - 1)]
                    p_vc = vc[prev_i]
                    cur_vc[0] = max(cur_vc[0], p_vc[0])
                    cur_vc[1] = max(cur_vc[1], p_vc[1])
                    cur_vc[2] = max(cur_vc[2], p_vc[2])
                    cur_vc[c.engine] = max(cur_vc[c.engine], c.seq - 1)
            else:
                # Engine 2 (DMA): single in-order FIFO issue queue, so everything retired before DMA#(seq-1)
                # launched (`vc[prev_i]`) is ALWAYS retired before DMA#seq launches!
                if c.seq > 1:
                    prev_i = node_of[(2, c.seq - 1)]
                    p_vc = vc[prev_i]
                    cur_vc[0] = max(cur_vc[0], p_vc[0])
                    cur_vc[1] = max(cur_vc[1], p_vc[1])
                    cur_vc[2] = max(cur_vc[2], p_vc[2])
                # Now check exact hardware 4-deep pipelining eligibility against currently in-flight `dma_window`
                dm = c.dma_pipe_meta
                can_pipe = False
                if dm is not None and dm['pipe_ok'] and dma_window:
                    first_dm = page_cmds[dma_window[0]].dma_pipe_meta
                    if (
                        first_dm is not None
                        and first_dm['pipe_ok']
                        and first_dm['mode'] == dm['mode']
                        and first_dm['group_mask'] == dm['group_mask']
                    ):
                        # Hardware only holds up to 4 in-flight; oldest slot retires if len == 4
                        while len(dma_window) >= 4:
                            ret_i = dma_window.pop(0)
                            r_vc = vc[ret_i]
                            cur_vc[0] = max(cur_vc[0], r_vc[0])
                            cur_vc[1] = max(cur_vc[1], r_vc[1])
                            cur_vc[2] = max(cur_vc[2], r_vc[2], page_cmds[ret_i].seq)
                        # Check hardware `hd_store_ovl` against remaining window entries
                        ovl_idx = -1
                        for w_pos, w_cmd_i in enumerate(dma_window):
                            w_dm = page_cmds[w_cmd_i].dma_pipe_meta
                            if dm['waw_lo'] < w_dm['waw_hi'] and w_dm['waw_lo'] < dm['waw_hi']:
                                ovl_idx = w_pos
                        if ovl_idx >= 0:
                            # Hardware stalls until overlapping slot (and everything before it in FIFO) retires!
                            for _ in range(ovl_idx + 1):
                                ret_i = dma_window.pop(0)
                                r_vc = vc[ret_i]
                                cur_vc[0] = max(cur_vc[0], r_vc[0])
                                cur_vc[1] = max(cur_vc[1], r_vc[1])
                                cur_vc[2] = max(cur_vc[2], r_vc[2], page_cmds[ret_i].seq)
                        can_pipe = True
                if not can_pipe:
                    # Non-pipelined DMA (OP20, OP17, OP4-win, `rows > 8193`, mode/group switch):
                    # hardware waits until ALL prior DMA ops retire!
                    for ret_i in dma_window:
                        r_vc = vc[ret_i]
                        cur_vc[0] = max(cur_vc[0], r_vc[0])
                        cur_vc[1] = max(cur_vc[1], r_vc[1])
                        cur_vc[2] = max(cur_vc[2], r_vc[2], page_cmds[ret_i].seq)
                    dma_window.clear()
                    if c.seq > 1:
                        cur_vc[2] = max(cur_vc[2], c.seq - 1)
                if dm is not None and dm['pipe_ok']:
                    dma_window.append(idx)
                else:
                    # Non-pipelined op drains after itself
                    dma_window = [idx]

            # Apply explicit cross-engine `wait[e]` edges
            for prod in range(3):
                w_seq = c.waits[prod]
                if w_seq > 0:
                    dep_i = node_of[(prod, w_seq)]
                    d_vc = vc[dep_i]
                    cur_vc[0] = max(cur_vc[0], d_vc[0])
                    cur_vc[1] = max(cur_vc[1], d_vc[1])
                    cur_vc[2] = max(cur_vc[2], d_vc[2])
                    cur_vc[prod] = max(cur_vc[prod], w_seq)

            vc[idx] = cur_vc

        def happens_before(a_idx: int, b_idx: int) -> bool:
            ca = page_cmds[a_idx]
            return vc[b_idx][ca.engine] >= ca.seq

        # Property #2b: Strict OP20 <-> OP21 IMEM hardware mutual-exclusion HB gate
        last20_seq = 0
        last21_seq = 0
        for i_im, c_im in enumerate(page_cmds):
            if c_im.op == 20:
                if vc[i_im][1] < last21_seq:
                    raise FormalVerificationError(
                        'OP20_BEFORE_OP21_RETIRE',
                        f'IMEM load {c_im.label} may overlap an earlier VPU launch (vc[COMP]={vc[i_im][1]} < {last21_seq})',
                        page=p, cmd=c_im.label,
                    )
                last20_seq = c_im.seq
            elif c_im.op == 21:
                if vc[i_im][2] < last20_seq:
                    raise FormalVerificationError(
                        'OP21_LOAD_NOT_RETIRED',
                        f'VPU launch {c_im.label} may precede IMEM load completion (vc[DMA]={vc[i_im][2]} < {last20_seq})',
                        page=p, cmd=c_im.label,
                    )
                last21_seq = c_im.seq

        # ------------------------------------------------------------------
        # Property #2: Zero Concurrent Write Conflicts (RAW / WAR / WAW)
        # Check EVERY unordered pair `(i, j)` in page `p` that is NOT ordered by `HB`!
        # ------------------------------------------------------------------
        for i in range(n_pg):
            ci = page_cmds[i]
            ci_w_spaces = set(ci.may_writes.keys())
            ci_r_spaces = set(ci.reads.keys())
            for j in range(i + 1, n_pg):
                if happens_before(i, j) or happens_before(j, i):
                    continue
                cj = page_cmds[j]
                if ci.engine == cj.engine:
                    total_dma_pipelined_pairs_checked += 1
                else:
                    total_cross_engine_pairs_checked += 1
                # WAW check
                for sp in ci_w_spaces & set(cj.may_writes.keys()):
                    ov = intervals_overlap(ci.may_writes[sp], cj.may_writes[sp])
                    if ov is not None:
                        code = 'IMEM_RACE_WAW' if sp == 'IMEM' else ('DMA_PIPE_WAW' if ci.engine == 2 and cj.engine == 2 else 'CONCURRENT_WAW')
                        raise FormalVerificationError(
                            code,
                            f'Unordered WAW race on {sp}[{ov[0]:#x}..{ov[1]:#x}) between {ci.label} and {cj.label}',
                            page=p, cmd=f'{ci.label}<->{cj.label}',
                        )
                # RAW check (i writes, j reads)
                for sp in ci_w_spaces & set(cj.reads.keys()):
                    ov = intervals_overlap(ci.may_writes[sp], cj.reads[sp])
                    if ov is not None:
                        code = 'IMEM_RACE_RAW' if sp == 'IMEM' else 'CONCURRENT_RAW'
                        raise FormalVerificationError(
                            code,
                            f'Unordered RAW race on {sp}[{ov[0]:#x}..{ov[1]:#x}) between writer {ci.label} and reader {cj.label}',
                            page=p, cmd=f'{ci.label}<->{cj.label}',
                        )
                # WAR check (i reads, j writes)
                for sp in ci_r_spaces & set(cj.may_writes.keys()):
                    ov = intervals_overlap(ci.reads[sp], cj.may_writes[sp])
                    if ov is not None:
                        code = 'IMEM_RACE_WAR' if sp == 'IMEM' else 'CONCURRENT_WAR'
                        raise FormalVerificationError(
                            code,
                            f'Unordered WAR race on {sp}[{ov[0]:#x}..{ov[1]:#x}) between reader {ci.label} and writer {cj.label}',
                            page=p, cmd=f'{ci.label}<->{cj.label}',
                        )

        # ------------------------------------------------------------------
        # Property #1 & #3 (IMEM Tag Integrity): Execute page in causal order on `_SymMemory`!
        # Because EVERY RAW/WAR/WAW pair is proven strictly ordered by `HB`, ALL legal hardware
        # schedules are confluent and yield identical byte-level provenance!
        # ------------------------------------------------------------------
        for idx, c in enumerate(page_cmds):
            # 0. Reject dynamically overwritten OP22 calibration blobs whose `cal_src_off` cannot be proven statically!
            if c.op22_calib_span is not None:
                cal_a, cal_b = c.op22_calib_span
                if any(tag != 'UNINIT' for tag, _off, _ln in ddr_written_mem.read(cal_a, cal_b)):
                    raise FormalVerificationError(
                        'DYNAMIC_PANO_CALIB_FORBIDDEN',
                        f'{c.label} calibration DDR[{cal_a:#x}..{cal_b:#x}) was dynamically modified in-program',
                        page=p, cmd=c.label,
                    )
            # 1. Verify ZERO uninitialized reads across ALL spaces (`DDR, W0, W1, X0, X1, IMEM`)!
            for sp, r_ivs in c.reads.items():
                uninit_span = sym_mem[sp].find_uninit(r_ivs)
                if uninit_span is not None:
                    code = 'UNINIT_IMEM_READ' if sp == 'IMEM' else ('UNINIT_DDR_READ' if sp == 'DDR' else 'UNINIT_SRAM_READ')
                    raise FormalVerificationError(
                        code,
                        f'{c.label} reads uninitialized {sp}[{uninit_span[0]:#x}..{uninit_span[1]:#x})',
                        page=p, cmd=c.label,
                    )

            # 2. Verify IMEM 16-slot segment tag match on EVERY `OP21` (vpu imem loader)!
            if c.op21_meta is not None:
                spc = c.op21_meta['start_pc']
                nw = c.op21_meta['num_words']
                khash = c.op21_meta['hash32']
                end_pc = spc + nw
                tag_hit = False
                for slot in imem_tags:
                    if slot is not None and slot['hash32'] == khash and slot['base'] == spc and slot['end'] == end_pc:
                        tag_hit = True
                        break
                if not tag_hit:
                    raise FormalVerificationError(
                        'IMEM_TAG_MISMATCH',
                        f'{c.label} requires IMEM[{spc}..{end_pc}) hash={khash:#x}, no matching resident OP20 tag!',
                        page=p, cmd=c.label,
                    )

            # 3. Update `_SymMemory` and IMEM tag table!
            cmd_tag = (p, c.engine, c.seq, c.op)
            if c.op20_meta is not None:
                m20 = c.op20_meta
                dst_b = m20['imem_dst'] * IMEM_WORD_BYTES
                nb = m20['num_words'] * IMEM_WORD_BYTES
                runs = sym_mem['DDR'].read(m20['ddr_src'], m20['ddr_src'] + nb)
                sym_mem['IMEM'].write_runs(dst_b, runs)
                # Update 16-slot IMEM tag table identically to vpu imem loader!
                c_base = m20['imem_dst']
                c_end = c_base + m20['num_words']
                for s_i in range(IMEM_TAG_SLOTS):
                    slot = imem_tags[s_i]
                    if slot is not None and (m20['invalidate_tag'] or (slot['base'] < c_end and c_base < slot['end'])):
                        imem_tags[s_i] = None
                if m20['invalidate_tag']:
                    imem_rr_ptr = 0
                placed = False
                for s_i in range(IMEM_TAG_SLOTS):
                    if imem_tags[s_i] is None:
                        imem_tags[s_i] = {'base': c_base, 'end': c_end, 'hash32': m20['hash32']}
                        placed = True
                        break
                if not placed:
                    imem_tags[imem_rr_ptr] = {'base': c_base, 'end': c_end, 'hash32': m20['hash32']}
                    imem_rr_ptr = (imem_rr_ptr + 1) % IMEM_TAG_SLOTS
            elif c.win_ops is not None:
                dst_sp = GROUPS[c.flags & 3]
                for kind_op, da, sa, nb in c.win_ops:
                    if kind_op == 'copy':
                        sym_mem[dst_sp].write_runs(sa, sym_mem['DDR'].read(da, da + nb))
                    else:
                        sym_mem[dst_sp].write_runs(sa, (('ZERO_FILL', 0, nb),))
            elif c.engine == 2 and c.op in (4, 5):
                grp = GROUPS[c.flags & 3]
                ddr_a, sram_a, rb, rows, dp, sp = c.args[:6]
                eff_rows = rows if rows != 0 else 1
                for r in range(eff_rows):
                    da = ddr_a + r * dp
                    sa = sram_a + r * sp
                    if c.op == 4:
                        sym_mem[grp].write_runs(sa, sym_mem['DDR'].read(da, da + rb))
                    else:
                        runs = sym_mem[grp].read(sa, sa + rb)
                        sym_mem['DDR'].write_runs(da, runs)
                        ddr_written_mem.write_runs(da, ((cmd_tag, r * rb, rb),))
            else:
                # Non-copy compute / OP17 / OP18 / OP21 / OP22 writes
                for sp, w_ivs in c.must_writes.items():
                    off = 0
                    for a, b in w_ivs:
                        ln = b - a
                        sym_mem[sp].write_runs(a, ((cmd_tag, off, ln),))
                        if sp == 'DDR':
                            ddr_written_mem.write_runs(a, ((cmd_tag, off, ln),))
                        off += ln

    if declared_records >= 0 and total_records_decoded != declared_records:
        raise FormalVerificationError(
            'RECORD_COUNT_MISMATCH',
            f'Decoded {total_records_decoded} total records != task.json records={declared_records}',
        )

    # Verify declared output buffer in DDR was 100% written by OP5 before completion!
    if check_output_written and out_bytes > 0:
        unwritten_out = ddr_written_mem.find_uninit([(out_addr, out_addr + out_bytes)])
        if unwritten_out is not None:
            raise FormalVerificationError(
                'UNWRITTEN_OUTPUT_DDR',
                f'Output DDR[{unwritten_out[0]:#x}..{unwritten_out[1]:#x}) inside [{out_addr:#x}..{out_addr + out_bytes:#x}) was never written by OP5!',
            )

    op_hist = dict(
        op2_pe=total_op2, op2_m1_fold=total_op2_m1_fold, op2_m1_fold_active=total_op2_m1_fold_active,
        op4_dma=total_op4, op4_win=total_op4_win,
        op5_store=total_op5, op17_moe=total_op17, op18_pack=total_op18,
        op20_imem=total_op20, op21_vpu=total_op21,
    )
    if asic_ext or total_op22 > 0:
        op_hist['op22_pano'] = total_op22

    return dict(
        passed=True,
        non_circular=True,
        compiler_imports=0,
        imem_depth=imem_depth,
        pages=num_pages,
        total_records=total_records_decoded,
        op_histogram=op_hist,
        dma_rows_gt_8193_count=total_dma_rows_gt_8193,
        dma_pipelined_pairs_checked=total_dma_pipelined_pairs_checked,
        cross_engine_unordered_pairs_checked=total_cross_engine_pairs_checked,
        max_sram_hwm_bytes=max_sram_hwm,
        sram_bounds_ok=all(max_sram_hwm[k] <= BANK_LIMITS[k] for k in GROUPS),
        output_ddr_100pct_written=(out_bytes == 0 or check_output_written),
        aux_meta_warnings=aux_meta_warnings,
        vstream_census=vstream_census,
        image_sha256=hashlib.sha256(image_bytes).hexdigest(),
    )


def verify_package_dir(pkg_dir: Path, *, imem_depth: int = DEFAULT_IMEM_DEPTH) -> dict[str, Any]:
    task = json.loads((pkg_dir / 'task.json').read_text(encoding='utf-8'))
    img = (pkg_dir / 'image.bin').read_bytes()
    return verify_binary_program(img, task, imem_depth=imem_depth)


# ===========================================================================
# 6. Fault injection checks
# ===========================================================================
def _pack_record(
    *, engine: int, op: int, flags: int, args: list[int],
    waits: tuple[int, int, int] = (0, 0, 0), rg: int = 0, wg: int = 0,
) -> bytes:
    assert len(args) <= 12
    a12 = list(args) + [0] * (12 - len(args))
    ctl = (
        (waits[0] & 0xFFFF)
        | ((waits[1] & 0xFFFF) << 16)
        | ((waits[2] & 0xFFFF) << 32)
        | ((rg & 0xF) << 48)
        | ((wg & 0xF) << 52)
        | ((engine & 0x3) << 56)
    )
    return struct.pack('<QII12I', ctl, op, flags, *a12)


def _build_synthetic_image(
    pages_recs: list[list[bytes]],
    *,
    ddr_size: int = 65536,
    out_addr: int = 0x4000,
    out_bytes: int = 1024,
    corrupt_hdr_fn=None,
) -> tuple[bytes, dict[str, Any]]:
    buf = bytearray(ddr_size)
    table_addr = 0x0040  # 64B aligned
    prog_cur = 0x1000
    total_recs = 0
    for pi, recs in enumerate(pages_recs):
        pe_c = comp_c = dma_c = 0
        for rb in recs:
            eng = (struct.unpack_from('<Q', rb, 0)[0] >> 56) & 0x3
            if eng == 0:
                pe_c += 1
            elif eng == 1:
                comp_c += 1
            elif eng == 2:
                dma_c += 1
        prog_addr = prog_cur
        for rb in recs:
            buf[prog_cur: prog_cur + 64] = rb
            prog_cur += 64
        hdr = bytearray(128)
        struct.pack_into('<4I4H', hdr, 0, OPENNPU_WIRE_MAGIC, OPENNPU_WIRE_VERSION, prog_addr, len(recs), pe_c, comp_c, dma_c, 0)
        if corrupt_hdr_fn is not None:
            corrupt_hdr_fn(pi, hdr)
        buf[table_addr + pi * 128: table_addr + (pi + 1) * 128] = hdr
        total_recs += len(recs)
    task = dict(table=table_addr, pages=len(pages_recs), records=total_recs, output=out_addr, output_bytes=out_bytes)
    return bytes(buf), task


def run_negative_fault_injection_suite() -> dict[str, Any]:
    """Verify two positive controls, then check all 19 faults against expected failure codes."""
    # Helper valid building blocks:
    #   OP4 load 1024B DDR 0x2000 -> X0[0x0] (16 rows x 32 cols bf16 = 1024B)
    #   OP20 load 4 IMEM words DDR 0x3000 -> IMEM[0..4) hash=0xABCD1234
    #   OP21 VPU_LAUNCH on X0[0x0] -> X0[0x1000] (rows=16, cols=32, bf16->bf16, in_cnt=1, kind=6 ACT)
    #   OP5 store 1024B X0[0x1000] -> DDR 0x4000
    def _mk_op4(ddr=0x2000, sram=0x0, size=1024, rows=0, dp=0, sp=0, grp=2, waits=(0, 0, 0)):
        return _pack_record(engine=2, op=4, flags=grp, args=[ddr, sram, size, rows, dp, sp], waits=waits, rg=0, wg=(1 << grp))

    def _mk_op5(ddr=0x4000, sram=0x1000, size=1024, rows=0, dp=0, sp=0, grp=2, waits=(0, 0, 0)):
        return _pack_record(engine=2, op=5, flags=grp, args=[ddr, sram, size, rows, dp, sp], waits=waits, rg=(1 << grp), wg=0)

    def _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True, waits=(0, 0, 0)):
        fl = 1 | (2 if inv else 0)
        return _pack_record(engine=2, op=20, flags=fl, args=[ddr, dst, nw, kh], waits=waits, rg=0, wg=0)

    def _mk_op21(spc=0, nw=4, kh=0xABCD1234, rows=16, cols=32, a0=0x0, out=0x1000, x1=False, waits=(0, 0, 0)):
        fl = (1 if x1 else 0) | (1 << 2) | (1 << 3) | (1 << 7) | (6 << 10)  # bf16 in/out, in_cnt=1, ACT
        rg_m = 0b1000 if x1 else 0b0100
        return _pack_record(
            engine=1, op=21, flags=fl,
            args=[(nw << 16) | spc, kh, (rows << 16) | cols, a0, 0, 0, out, 0, 0, 0, 0, 0],
            waits=waits, rg=rg_m, wg=rg_m,
        )

    def _mk_op2(m=16, n=16, k=32, a=0x0, b=0x0, c=0x1000, cs=32, a_x1=False, b_w1=False, c_x1=False, waits=(0, 0, 0)):
        fl = (1 if a_x1 else 0) | (2 if b_w1 else 0) | (4 if c_x1 else 0) | (1 << 3) | (1 << 12)  # morph 16x16, kg=32, bf16 out
        rg_m = (0b1000 if a_x1 else 0b0100) | (0b0010 if b_w1 else 0b0001)
        wg_m = 0b1000 if c_x1 else 0b0100
        return _pack_record(engine=0, op=2, flags=fl, args=[(n << 16) | m, k, a, b, c, cs], waits=waits, rg=rg_m, wg=wg_m)

    def _build_synthetic_fault_image(*, mode: str) -> tuple[bytes, dict[str, Any]]:
        if mode == 'bad_tap_red_a_sq':
            # OP_VCHAIN_CFG(opc=30): stage_a=SUB(2), stage_b=BYPASS(0!), tap_red=SUM(1), imm[17]=tap_red_a_sq=1
            w_cfg = (30 << 58) | (2 << 54) | (0 << 50) | (1 << 42) | (1 << 17)
            w_halt = 1 << 58
            imem_blob = struct.pack('<2Q', w_cfg, w_halt)
            kh = 0x51A10001
            fl_v = (1 << 4) | (1 << 5) | (1 << 7) | (6 << 10)  # override_dims|override_agu, in_cnt=1, FP32
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(2 << 16) | 0, kh, (16 << 16) | 32, 0x0, 0, 0, 0x1000, 0, 0, 0, 0, 0],
                waits=(0, 0, 2), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=2048, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=2, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x1000, size=2048, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=2048)
            ba = bytearray(img)
            ba[0x3000: 0x3000 + len(imem_blob)] = imem_blob
            return bytes(ba), task
        elif mode == 'bad_aset_stride_0x4000':
            # negative control: OP_ASET_STRIDE(agu=3, inner=0x4000) + 2x OP_VST -> wraps 14-bit FP32 tail-mask base!
            w_aset = (6 << 58) | (3 << 54) | 0x4000
            w_vst = (9 << 58) | (3 << 50)
            w_halt = 1 << 58
            imem_blob = struct.pack('<4Q', w_aset, w_vst, w_vst, w_halt)
            kh = 0x51A10003
            fl_v = (1 << 4) | (1 << 5) | (1 << 7) | (6 << 10) | (1 << 17)  # use_inst_dtype=1 so explicit ASET_STRIDE takes effect!
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(4 << 16) | 0, kh, (1 << 16) | 16, 0x0, 0, 0, 0x1000, 0, 0, 0, 0, 0],
                waits=(0, 0, 2), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=64, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x1000, size=64, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=64)
            ba = bytearray(img)
            ba[0x3000: 0x3000 + len(imem_blob)] = imem_blob
            return bytes(ba), task
        elif mode == 'bad_accum_vst_0x4000':
            # accumulated offset control: OP_ASET_STRIDE(agu=3, inner=0x2000 < 0x4000) + 3x OP_VST -> 3rd VST at col_w=0x4000!
            w_aset = (6 << 58) | (3 << 54) | 0x2000
            w_vst = (9 << 58) | (3 << 50)
            w_halt = 1 << 58
            imem_blob = struct.pack('<5Q', w_aset, w_vst, w_vst, w_vst, w_halt)
            kh = 0x51A10005
            fl_v = (1 << 4) | (1 << 7) | (6 << 10)  # override_agu=0 so explicit ASET_STRIDE(0x2000) applies directly to VST!
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(5 << 16) | 0, kh, (1 << 16) | 16, 0x0, 0, 0, 0x1000, 0, 0, 0, 0, 0],
                waits=(0, 0, 2), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=64, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=5, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x1000, size=64, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=64)
            ba = bytearray(img)
            ba[0x3000: 0x3000 + len(imem_blob)] = imem_blob
            return bytes(ba), task
        elif mode == 'bad_bg_pf3_with_s2':
            # negative control: VCHAIN_CFG combining bg_pf_mode=3 with active S2 VLD (stage_a=FMA(4), s0=RB(3), s1=VLD1(1), s2=VLD2(1))!
            w_cfg = (30 << 58) | (4 << 54) | (1 << 44) | 3 | (1 << 3) | (1 << 6) | (3 << 14)
            w_halt = 1 << 58
            imem_blob = struct.pack('<2Q', w_cfg, w_halt)
            kh = 0x51A10004
            fl_v = (1 << 4) | (1 << 5) | (3 << 7) | (7 << 10)  # in_cnt=3, FP32
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(2 << 16) | 0, kh, (16 << 16) | 32, 0x0, 0x800, 0x1000, 0x2000, 0, 0, 0, 0, 0],
                waits=(0, 0, 4), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=2048, grp=2),
                _mk_op4(ddr=0x2800, sram=0x800, size=2048, grp=2),
                _mk_op4(ddr=0x3000, sram=0x1000, size=2048, grp=2),
                _mk_op20(ddr=0x3800, dst=0, nw=2, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x2000, size=2048, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=2048)
            ba = bytearray(img)
            ba[0x3800: 0x3800 + len(imem_blob)] = imem_blob
            return bytes(ba), task
        elif mode == 'bad_tmask_non_dense_stride':
            # negative control: OP_ASET_STRIDE(agu=4, inner=0x100 < 0x4000) + VCHAIN_RUN(dst=4, start_tmask=1)!
            w_aset = (6 << 58) | (4 << 54) | 0x100
            w_cfg = (30 << 58) | (0 << 54) | (1 << 44) | 0  # pass-through S0=VLD0 -> sink_vst=FP32(1)
            w_run = (31 << 58) | (4 << 54) | (0 << 50)  # dst=AGU4, s0=AGU0, use_imm_cnt=0 -> start_tmask=1!
            w_halt = 1 << 58
            imem_blob = struct.pack('<4Q', w_aset, w_cfg, w_run, w_halt)
            kh = 0x51A10006
            fl_v = (1 << 4) | (1 << 5) | (1 << 7) | (7 << 10)  # override_dims=1, override_agu=1, in_cnt=1, FP32
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(4 << 16) | 0, kh, (1 << 16) | 16, 0x0, 0, 0, 0x1000, 0, 0, 0, 0, 0],
                waits=(0, 0, 2), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=64, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x1000, size=64, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=64)
            ba = bytearray(img)
            ba[0x3000: 0x3000 + len(imem_blob)] = imem_blob
            return bytes(ba), task
        else:
            # s1_wrap: OP_VCHAIN_CFG(A=ADD(1), s0=VLD0(0), s1=VLD1(1), sink_vst=FP32(1))
            # + OP_VCHAIN_RUN(use_imm_cnt=1, vec_count=65 > 16*(32/8)=64!)
            w_cfg = (30 << 58) | (1 << 54) | (1 << 44) | (1 << 3)
            w_run = (31 << 58) | (3 << 54) | (0 << 50) | (1 << 46) | (1 << 35) | 65
            w_halt = 1 << 58
            imem_blob = struct.pack('<3Q', w_cfg, w_run, w_halt)
            kh = 0x51A10002
            fl_v = (1 << 4) | (1 << 5) | (2 << 7) | (7 << 10) | (1 << 15)  # in_cnt=2, ELTWISE, in1_bcast
            op21_rec = _pack_record(
                engine=1, op=21, flags=fl_v,
                args=[(3 << 16) | 0, kh, (16 << 16) | 32, 0x0, 0x800, 0, 0x1000, 0, 0, 0, 0, 0],
                waits=(0, 0, 3), rg=0b0100, wg=0b0100,
            )
            recs = [
                _mk_op4(ddr=0x2000, sram=0x0, size=2048, grp=2),
                _mk_op4(ddr=0x2800, sram=0x800, size=128, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=3, kh=kh, inv=True),
                op21_rec,
                _mk_op5(ddr=0x4000, sram=0x1000, size=2048, grp=2, waits=(0, 1, 0)),
            ]
            img, task = _build_synthetic_image([recs], out_bytes=2048)
            ba = bytearray(img)
            ba[0x3000: 0x3000 + len(imem_blob)] = imem_blob
            return bytes(ba), task

    # Positive control: clean valid minimal program MUST PASS!
    ctrl_recs = [
        _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),                 # DMA#1: load X0[0..1024)
        _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),      # DMA#2: load IMEM[0..4)
        _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 2)),  # COMP#1 waits DMA#2
        _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 1, 0)),        # DMA#3 waits COMP#1
    ]
    ctrl_img, ctrl_task = _build_synthetic_image([ctrl_recs])
    ctrl_res = verify_binary_program(ctrl_img, ctrl_task)
    if not ctrl_res['passed']:
        raise AssertionError('VPU positive control failed')

    # Raw, single-row W4-g32 matrix operation, followed by a BF16 store.
    # Two 32-column groups each carry 512 B of weights and 64 B of scales.
    fold_img, fold_task = _build_synthetic_image([[
        _mk_op4(size=64),
        _mk_op4(ddr=0x3000, size=1152, grp=0),
        _pack_record(engine=0, op=2, flags=0x1998,
                     args=[(64 << 16) | 1, 32, 0, 0, 0x1000, 128],
                     waits=(0, 0, 2), rg=5, wg=4),
        _mk_op5(size=128, waits=(1, 0, 0)),
    ]], out_bytes=128)
    fold_res = verify_binary_program(fold_img, fold_task)
    if not fold_res['passed'] or fold_res['op_histogram']['op2_m1_fold_active'] != 1:
        raise AssertionError('Folded matrix positive control failed')

    # The IMEM retirement gate runs before the general RAW/WAR checks.
    # FI01 and FI08 must fail at that first gate.
    fault_cases: list[tuple[str, str, set[str], Any]] = [
        (
            'FI01_deleted_raw_wait_dep',
            'Delete wait[DMA] on COMP OP21 reading X0[0..1024) loaded by DMA#1 before the IMEM load retires',
            {'OP21_LOAD_NOT_RETIRED'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 0)),  # DELETED WAIT!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 1, 0)),
            ]]),
        ),
        (
            'FI02_deleted_war_wait_dep',
            'Delete wait[COMP] on DMA OP4 overwriting X0[0..1024) while COMP OP21 still reads X0[0..1024) -> WAR race',
            {'CONCURRENT_WAR'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 2)),
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2, waits=(0, 0, 0)),  # Overwrites X0[0] without waiting COMP#1!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 1, 0)),
            ]]),
        ),
        (
            'FI03_uninitialized_sram_read',
            'COMP OP21 reads X0[0x2000..0x2400) that was NEVER loaded into SRAM -> UNINIT_SRAM_READ',
            {'UNINIT_SRAM_READ'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x2000, out=0x1000, waits=(0, 0, 2)),  # UNINIT X0[0x2000]!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 1, 0)),
            ]]),
        ),
        (
            'FI04_bad_page_header_prog_addr',
            'Corrupt wire format v2 page header prog_addr to unaligned/OOB DDR address -> BAD_PAGE_EXTENT / BAD_RAW_PAGE',
            {'BAD_PAGE_EXTENT', 'BAD_RAW_PAGE'},
            lambda: _build_synthetic_image(
                [ctrl_recs],
                corrupt_hdr_fn=lambda pi, hdr: struct.pack_into('<I', hdr, 8, 0x0FFFF004),  # unaligned + OOB!
            ),
        ),
        (
            'FI05_16B_overlap_overwrite_waw',
            'Concurrent PE OP2 writing X0[0x1000..0x1200) and COMP OP21 writing X0[0x11F0..0x15F0) (16B tail overlap!) -> CONCURRENT_WAW',
            {'CONCURRENT_WAW'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),        # DMA#1 -> X0[0..1024)
                _mk_op4(ddr=0x2400, sram=0x0, size=1024, grp=0),        # DMA#2 -> W0[0..1024)
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),  # DMA#3 -> IMEM
                _mk_op2(m=16, n=16, k=32, a=0x0, b=0x0, c=0x1000, cs=32, waits=(0, 0, 3)),      # PE#1 writes X0[0x1000..0x1200)
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x11F0, waits=(0, 0, 3)),      # COMP#1 writes X0[0x11F0..0x15F0) — 16B overlap, NO wait PE#1!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(1, 1, 0)),
            ]]),
        ),
        (
            'FI06_sram_x0_oob_write',
            'DMA OP4 writes past X0 640 KiB (655,360 B) boundary -> SRAM_OOB',
            {'SRAM_OOB'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=655360 - 512, size=1024, grp=2),  # ends at 655,872 > 655,360!
            ]]),
        ),
        (
            'FI07_sram_w0_oob_write',
            'DMA OP4 writes past W0 512 KiB (524,288 B) boundary -> SRAM_OOB',
            {'SRAM_OOB'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=524288 - 256, size=512, grp=0),  # ends at 524,544 > 524,288!
            ]]),
        ),
        (
            'FI08_imem_overwrite_race_war',
            'DMA OP20 overwrites IMEM[0..4) without waiting for COMP OP21 reading IMEM[0..4) before the VPU retires',
            {'OP20_BEFORE_OP21_RETIRE'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 2)),
                _mk_op20(ddr=0x3100, dst=0, nw=4, kh=0xDEADBEEF, inv=False, waits=(0, 0, 0)),  # NO wait COMP#1!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 1, 0)),
            ]]),
        ),
        (
            'FI09_imem_tag_eviction_hash_mismatch',
            'OP20(invalidate_tag=1) evicts IMEM segment before second OP21 tries to execute stale hash -> IMEM_TAG_MISMATCH',
            {'IMEM_TAG_MISMATCH'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 2)),
                _mk_op20(ddr=0x3100, dst=8, nw=4, kh=0xDEADBEEF, inv=True, waits=(0, 1, 0)),   # Global inv clears slot 0!
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 3)),     # Stale hash!
                _mk_op5(ddr=0x4000, sram=0x1000, size=1024, grp=2, waits=(0, 2, 0)),
            ]]),
        ),
        (
            'FI10_imem_oob_depth_exceeded',
            'OP20 tries to load IMEM words [250..260) exceeding IMEM_DEPTH=256 -> IMEM_OOB',
            {'IMEM_OOB'},
            lambda: _build_synthetic_image([[
                _mk_op20(ddr=0x3000, dst=250, nw=10, kh=0xABCD1234, inv=True),
            ]]),
        ),
        (
            'FI11_dma_rows_gt_8193_sram_oob_and_guard',
            'DMA OP4 2D strided with rows=8194 (> 8193) overflowing X0 SRAM limit -> SRAM_OOB',
            {'SRAM_OOB'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=64, rows=8194, dp=64, sp=80, grp=2),  # 8193*80+64 = 655,504 > 655,360!
            ]]),
        ),
        (
            'FI12_legacy_stripped_comp_opcode',
            'Inject stripped legacy COMP OP15 Softmax -> LEGACY_COMP_STRIPPED',
            {'LEGACY_COMP_STRIPPED'},
            lambda: _build_synthetic_image([[
                _pack_record(engine=1, op=15, flags=0, args=[16, 32, 0, 0, 0x1000, 128, 0, 128], rg=0b0100, wg=0b0100),
            ]]),
        ),
        (
            'FI13_unwritten_output_ddr_silent_drop',
            'Program finishes without writing declared task.json output DDR[0x4000..0x4400) -> UNWRITTEN_OUTPUT_DDR',
            {'UNWRITTEN_OUTPUT_DDR'},
            lambda: _build_synthetic_image([[
                _mk_op4(ddr=0x2000, sram=0x0, size=1024, grp=2),
                _mk_op20(ddr=0x3000, dst=0, nw=4, kh=0xABCD1234, inv=True),
                _mk_op21(spc=0, nw=4, kh=0xABCD1234, a0=0x0, out=0x1000, waits=(0, 0, 2)),
                # Missing OP5 store to 0x4000!
            ]]),
        ),
        (
            'FI14_illegal_tap_red_a_sq_stage_b_bypass',
            'VCHAIN_CFG sets imm[17]=tap_red_a_sq with stage_b=BYPASS(0) -> ILLEGAL_VSTREAM',
            {'ILLEGAL_VSTREAM'},
            lambda: _build_synthetic_fault_image(mode='bad_tap_red_a_sq'),
        ),
        (
            'FI15_s1_wrap_vec_count_exceeds_rows_cols',
            's1_wrap VCHAIN_RUN requests vec_count > rows*(cols/8) -> ILLEGAL_VSTREAM',
            {'ILLEGAL_VSTREAM'},
            lambda: _build_synthetic_fault_image(mode='bad_s1_wrap_oob'),
        ),
        (
            'FI16_aset_stride_0x4000_vst_wrap',
            'explicit OP_ASET_STRIDE inner_stride=0x4000 overflows 14-bit FP32 tail-mask base -> ILLEGAL_AGU_STRIDE',
            {'ILLEGAL_AGU_STRIDE', 'ILLEGAL_AGU_COL_OVERFLOW'},
            lambda: _build_synthetic_fault_image(mode='bad_aset_stride_0x4000'),
        ),
        (
            'FI17_vstream_bg_pf_mode3_with_s2',
            'VCHAIN_CFG combines bg_pf_mode=3 with active S2 VLD input -> ILLEGAL_BG_PF3_WITH_S2',
            {'ILLEGAL_BG_PF3_WITH_S2'},
            lambda: _build_synthetic_fault_image(mode='bad_bg_pf3_with_s2'),
        ),
        (
            'FI18_accumulated_vst_crosses_0x4000',
            'accumulated 3x OP_VST with inner_stride=0x2000 reaches col_w=0x4000 -> ILLEGAL_AGU_COL_OVERFLOW',
            {'ILLEGAL_AGU_COL_OVERFLOW'},
            lambda: _build_synthetic_fault_image(mode='bad_accum_vst_0x4000'),
        ),
        (
            'FI19_vstream_tmask_non_dense_stride',
            'VCHAIN_RUN with start_tmask=1 and custom AGU4 inner_stride=0x100 != 2 -> ILLEGAL_TMASK_STRIDE',
            {'ILLEGAL_TMASK_STRIDE'},
            lambda: _build_synthetic_fault_image(mode='bad_tmask_non_dense_stride'),
        ),
    ]

    results = []
    passed_cnt = 0
    for fid, desc, expected_codes, builder in fault_cases:
        img, task = builder()
        try:
            verify_binary_program(img, task)
            results.append(dict(id=fid, desc=desc, intercepted=False, error_code=None, detail='ESCAPED (FAIL!)'))
        except FormalVerificationError as exc:
            ok = exc.code in expected_codes
            if ok:
                passed_cnt += 1
            results.append(dict(
                id=fid, desc=desc, intercepted=True, expected_codes=sorted(expected_codes),
                actual_code=exc.code, matched_expected=ok, detail=str(exc),
            ))
    return dict(
        positive_control_passed=True,
        fold_positive_control_passed=True,
        total_fault_cases=len(fault_cases),
        intercepted_count=passed_cnt,
        all_100pct_fail_closed=(passed_cnt == len(fault_cases)),
        cases=results,
    )


if __name__ == '__main__':
    if len(sys.argv) == 1 or sys.argv[1] == '--self-test':
        res = run_negative_fault_injection_suite()
        print(json.dumps(res, indent=2))
        sys.exit(0 if res['all_100pct_fail_closed'] else 1)
    else:
        pkg = Path(sys.argv[1])
        imem_d = int(sys.argv[2]) if len(sys.argv) >= 3 else DEFAULT_IMEM_DEPTH
        res = verify_package_dir(pkg, imem_depth=imem_d)
        print(json.dumps(res, indent=2))
