"""Jointslim opt-in COMP lowering. Only whole, versioned terminal segments.

The ordinary VPU assembler retains its strict reserved-bit checks. These extensions
are intentionally checked as complete programs, never as extra generic opcodes.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import struct

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand
from opennpu.isa.commands import dma_rows
from opennpu.isa.contract import decode_op21_vpu_launch, validate_v9_command

PROFILE = 'r4_jointslim'
FEATURES = frozenset(('sm11', 'rms_chain', 'rope12'))

# SM11: prime MAX, overlap EXP/SUM with next MAX and previous normalization,
# then drain exactly one row. LOOP_SET addresses are segment-relative here.
SM11 = (
    0x8000000800000000, 0x7800082000002000, 0x7CC0480000000001,
    0x0800000000040001, 0x9100000000000000, 0x8000000C00000000,
    0x789800000000E02B, 0x7CC103B020000001, 0x8D40000000000000,
    0xAD94010000000000, 0x0C00000000000000, 0x7CC1030020000001,
    0x0400000000000000,
)
# BF16 prime x^2, SUM, scale, epsilon, rsqrt, then terminal RUN.imm[31].
RMS_CHAIN = (
    0x8000000400000000, 0x7A00042000002001, 0x7CC0480000000001,
    0x7A4C20000001A013, 0x8D00000000000000, 0xA550400000000000,
    0xA954000000000000, 0xAD94018000000000, 0x8000000400000000,
    0x7CC048008C000001, 0x0400000000000000,
)
ROPE_CFG = 0x7B00200400002009
RUN = 0x7CC0480000000000
HALT = 1 << 58


def _f32(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def _extent(a, rows, pitch, width):
    return a.start + (rows - 1) * pitch + width


def _aliases(r, w):
    return r.space == w.space and r.start < w.end and w.start < r.end


def assess(spec, *, hw_profile, empty_rows='zero', features=FEATURES):
    """Pure decision on a normalized standalone spec. No address allocation."""
    if hw_profile != PROFILE:
        return 'fallback:profile'
    kind = spec['kernel_kind']
    mode = {'SOFTMAX': 'sm11', 'RMSNORM': 'rms_chain', 'ROPE': 'rope12'}.get(kind)
    if mode is None or mode not in features:
        return 'fallback:disabled_or_fused'
    m, n = spec['rows'], spec['cols']
    if not (1 <= m <= 65535 and 1 <= n <= 2048):
        return 'fallback:geometry'
    if not spec.get('terminal', True) or spec.get('sanitize', False):
        return 'fallback:live_state'
    xs, ys = spec['in_stride'], spec['out_stride']
    g = spec['x_group']
    reads, writes = spec['reads'], spec['writes']
    if g not in ('X0', 'X1') or len(writes) != 1:
        return 'fallback:group'
    if (min(xs, ys) <= 0 or max(xs, ys) > 65535 or (xs | ys) & 15
            or any(x.space != g or x.start & 15 for x in (*reads, *writes))):
        return 'fallback:alignment'
    if (spec.get('has_mask') or spec.get('in1_u8_mask') or spec.get('in1_use_out_stride')
            or spec.get('in2_use_out_stride') or spec.get('in2_bcast')
            or spec.get('scalar_lane') is not None or spec.get('submode', 0)
            or spec.get('i8_in') or spec.get('i8_out')):
        return 'fallback:extra_operand'
    if len(reads) != (1 if mode == 'sm11' else 2):
        return 'fallback:arity'
    v = (n + 7) // 8
    if mode == 'sm11':
        if empty_rows != 'zero':
            return 'fallback:empty_row_contract'
        if spec['bf16_in'] or spec['scalar0'] != 0x3F800000 or spec['scalar1'] != 0:
            return 'fallback:input_or_scale'
        if spec.get('in1_bcast') or spec.get('aux_meta', 0) & 0xffffff:
            return 'fallback:softmax_flags'
        if xs < 32*v or ys < (16 if spec['bf16_out'] else 32)*v:
            return 'fallback:row_pitch'
    elif mode == 'rms_chain':
        if (m < 2 or not spec['bf16_in'] or not spec['bf16_in1'] or not spec['bf16_out']
                or not spec['in1_bcast'] or xs != 16*v or ys != 16*v
                or spec.get('aux_meta', 0) & 0xfffffe):
            return 'fallback:rms_layout'
        if not (0x00800000 <= spec['scalar0'] < 0x7f800000 and spec['scalar1'] == _f32(1/n)):
            return 'fallback:epsilon_or_scale'
    else:
        if (spec.get('pairing') != 'adjacent' or not spec.get('packed_static')
                or not spec['bf16_in'] or spec['bf16_in1'] or not spec['bf16_out']
                or n % 32 or (m > 1 and xs % 64) or reads[0].start % 64 or reads[1].start % 128):
            return 'fallback:coefficient_contract'
        if (xs < 2*n or ys < 2*n or
                (not spec['in1_bcast'] and (xs < 4*n or xs % 128))):
            return 'fallback:table_stride'
    y, = writes
    views = [(reads[0], m, xs, 2 if spec['bf16_in'] else 4),
             (y, m, ys, 2 if spec['bf16_out'] else 4)]
    if len(reads) == 2:
        views.append((reads[1], 1 if spec['in1_bcast'] else m, xs,
                      2 if spec['bf16_in1'] else 4))
    # flags[17] checks a full FP32 final row even for BF16 and broadcast views.
    for a, rows, pitch, eb in views:
        if _extent(a, rows, pitch, (n*eb + 15) & ~15) > a.end:
            return 'fallback:truncated_span'
        if _extent(a, rows, pitch, (4*n + 15) & ~15) > CAPACITY[g]:
            return 'fallback:record_endpoint'
    if any(_aliases(x, y) for x in reads):
        return 'fallback:alias'
    return mode


def words_for(mode, spec):
    if mode == 'sm11':
        return SM11
    if mode == 'rms_chain':
        return RMS_CHAIN
    if mode != 'rope12':
        raise ValueError('Unknown jointslim template')
    m, n = spec['rows'], spec['cols']
    count = m * (n // 8)
    if spec['in_stride'] == spec['out_stride'] == 2*n and count <= 65535:
        return (ROPE_CFG, RUN | (2 << 34) | count, HALT)
    return (ROPE_CFG, 0x0800000000020001, RUN | 1, 0x0C00000000000000, HALT)


def r4_cost(mode, m, n, nw):
    v = (n+7)//8
    if mode == 'sm11':
        return m*(v+38) + 2*v + 26
    if mode == 'rms_chain':
        return m*(v+16) + v + 67 + (m-2)*max(0, 11-v)
    return m*v + (23 if nw == 3 else 20*m+5)


def _raw(words):
    return struct.pack('<%dQ' % len(words), *words)


def _need(test, reason):
    if not test:
        raise ValueError('jointslim: ' + reason)


@dataclass(frozen=True)
class AdjacentLaunch(TileCommand):
    """Compiler-only intent after allocating the coefficient DMA, never a wire OP11."""
    packed: bool = False
    broadcast: bool = False
    constants: tuple = ()   # (immutable DDR start, raw bytes) for each input table


def _hole(group, occupied, size, alignment):
    p = 0
    for a in sorted((r for r in occupied if r.space == group), key=lambda z: z.start):
        if p + size <= a.start:
            break
        p = max(p, (a.end + alignment - 1) & -alignment)
    return Span(group, p, p + size)


def adjacent_commands(name, storage, *, rows, cols, x, y, cosine, sine, group,
                      layout, static, hw_profile, features=FEATURES, reserved=(),
                      x_pitch=None, y_pitch=None):
    """Allocate an adjacent-pair tile before OP20 selection.

    cosine and sine are immutable FP32 little-endian bytes, one value per pair.
    Dynamic callers must supply the already expanded stage-11 DDR views instead.
    Reserve every other live-in/live-out span of this tile, including state.
    """
    _need(layout == 'adjacent', 'rotate_half requires its own lowering')
    _need(group in ('X0', 'X1') and 0 < rows <= 65535 and 0 < cols <= 2048
          and cols % 2 == 0, 'invalid adjacent geometry')
    row = (2*cols + 15) & ~15
    full = (4*cols + 15) & ~15
    xs = row if x_pitch is None else x_pitch
    ys = row if y_pitch is None else y_pitch
    _need(not (x | y | xs | ys) & 15 and row <= min(xs, ys) and max(xs, ys) <= 65535,
          'X/Y pitch or base')
    a = Span(group, x, x + (rows-1)*xs + row)
    dst = Span(group, y, y + (rows-1)*ys + row)
    _need(not _aliases(a, dst) and max(a.end, dst.end) + full-row <= CAPACITY[group],
          'alias or flags[17] endpoint')
    _need(not any(_aliases(dst, other) for other in reserved), 'live output overlap')
    packed = (hw_profile == PROFILE and 'rope12' in features and static is True
              and not (cols % 32 or x % 64 or (rows > 1 and xs % 64)))
    placements = [a, dst, *reserved]
    sources = []
    constants = []
    if static is True:
        _need(type(cosine) is bytes and type(sine) is bytes and
              len(cosine) == len(sine) and len(cosine) in (2*cols, 2*cols*rows),
              'require immutable FP32 pair coefficients')
        nr = len(cosine) // (2*cols)
        # Accept no NaN/Inf constants. Never convert FP32 to BF16.
        for raw in (cosine, sine):
            _need(all(w & 0x7f800000 != 0x7f800000 for (w,) in struct.iter_unpack('<I', raw)),
                  'nonfinite coefficient')
        if packed:
            buf = bytearray()
            for i in range(0, len(cosine), 64):
                for slot in (2, 0, 3, 1):
                    for pos in range(i + 16*slot, i + 16*slot + 16, 4):
                        buf.extend(cosine[pos:pos+4])
                        buf.extend(sine[pos:pos+4])
            # Verify inverse lane mapping directly against both original byte strings.
            for i in range(0, len(cosine), 4):
                logical = (i // 16) % 4
                offset = (i // 64)*128 + (1, 3, 0, 2)[logical]*32 + (i % 16)*2
                _need(buf[offset:offset+8] == cosine[i:i+4] + sine[i:i+4], 'pair order')
            tables = [bytes(buf)]
        else:
            tables = []
            for raw in (cosine, sine):
                t = bytearray()
                for j in range(nr):
                    off = 2*cols*j
                    for k in range(off, off+2*cols, 4):
                        t.extend(raw[k:k+4]*2)
                    t.extend(bytes(full - 4*cols))
                tables.append(bytes(t))
        for table in tables:
            addr = storage.place(table)
            _need(bytes(storage.image[addr:addr+len(table)]) == table, 'constant placement')
            constants.append((addr, table))
            sources.append(addr)
    else:
        # A runtime buffer's current bytes can never authorize compile-time packing.
        _need(static is False and all(isinstance(t, Span) and t.space == 'DDR'
              and t.end-t.start in (full, full*rows) for t in (cosine, sine))
              and cosine.end-cosine.start == sine.end-sine.start, 'dynamic stage-11 tables')
        nr = (cosine.end-cosine.start)//full
        sources = [cosine.start, sine.start]
    # OP21 has no separate CS pitch. Use one-row launches when X cannot
    # represent the FP32 stride. No runtime packing or scatter microcode.
    split = nr > 1 and (xs < full or (packed and xs % 128))
    pitch = full if split or nr == 1 else xs
    result = []
    inputs = []
    for i, addr in enumerate(sources):
        t = _hole(group, placements, (nr-1)*pitch + full, 128 if packed else 16)
        placements.append(t)
        inputs.append(t)
        result.append(dma_rows(f'{name}.table{i}', group=group, ddr=addr, sram=t.start,
                               rows=nr, row_bytes=full, ddr_pitch=full, sram_pitch=pitch))
    for i in range(rows if split else 1):
        r = 1 if split else rows
        src = Span(group, x+i*xs, x+(i+r-1)*xs+row)
        out = Span(group, y+i*ys, y+(i+r-1)*ys+row)
        coeffs = tuple(Span(group, t.start+i*pitch, t.start+(nr-1 if not split else i)*pitch+full)
                       for t in inputs)
        binds = tuple((addr+i*pitch, b[i*pitch:i*pitch+full]) for addr,b in constants) if split else tuple(constants)
        # The typed command is consumed before physical record encoding.
        result.append(AdjacentLaunch(name if i+r == rows else f'{name}.row{i}', Engine.COMP,
                                     (11, int(group == 'X1'), r, cols//2, src.start, out.start,
                                      coeffs[0].start, coeffs[-1].start, 0, xs, ys, pitch, pitch),
                                     (src,*coeffs), (out,), (), packed, nr == 1 or split, binds))
    return tuple(result)


def rope_spec(cmd):
    p = cmd.payload
    _need(isinstance(cmd, AdjacentLaunch) and len(p)==13 and p[0]==11 and p[8]==0,
          'unproved RoPE layout')
    _need(len(cmd.reads) == (2 if cmd.packed else 3), 'RoPE arity')
    return dict(name=cmd.name, after=cmd.after, kernel_kind='ROPE', rows=p[2], cols=p[3]*2,
                reads=cmd.reads, writes=cmd.writes, x_group=cmd.reads[0].space,
                bf16_in=True, bf16_in1=False, bf16_in2=False, bf16_out=True,
                in_stride=p[9], out_stride=p[10], submode=0, scalar_lane=None,
                in1_bcast=cmd.broadcast, in2_bcast=cmd.broadcast and not cmd.packed,
                in1_use_out_stride=False, in2_use_out_stride=False, use_inst_dtype=True,
                has_mask=False, in1_u8_mask=False, scalar0=0, scalar1=0, aux_meta=0,
                packed_static=cmd.packed and bool(cmd.constants), pairing='adjacent')


def _layout(spec, mode):
    """Cross-check the encoded ABI independently of the OP21 encoder."""
    which = int(spec['x_group'] == 'X1')
    if mode == 'sm11':
        return (0x210f0 | (int(spec['bf16_out']) << 3) | which, 0x0c000000)
    if mode == 'rms_chain':
        return (0x2857c | which, 0x1c000000 | (spec['aux_meta'] & 1))
    return (0x2157c | (int(spec['in1_bcast']) << 15) | which, 0x0c000000)


def _check_op21(c, mode, spec):
    p = c.payload
    _need(len(p) == 14 and p[0] == 21 and c.engine == Engine.COMP, 'OP21 header')
    flags, aux = _layout(spec, mode)
    _need(p[1] == flags and p[12] == aux, 'descriptor type/override bits')
    _need(p[4] == spec['rows'] << 16 | spec['cols'], 'geometry')
    _need(p[9:12] == (spec['in_stride'] << 16 | spec['out_stride'],
                      spec['scalar0'],spec['scalar1']), 'strides or scalar')
    _need(c.reads == spec['reads'] and c.writes == spec['writes'], 'declared footprint')
    _need(p[5:9] == tuple(a.start for a in c.reads) + (0,)*(3-len(c.reads))
          + (c.writes[0].start,), 'AGU binding')
    _need(p[3] != 0, 'zero tag')


class Session:
    def __init__(self, profile, features, empty_rows):
        self.profile = profile
        self.features = frozenset(features)
        _need(self.features <= FEATURES and empty_rows in ('zero','preserve'), 'options')
        self.empty_rows = empty_rows
        self.decisions = Counter()
        self.issued = []

    def choose(self, cmd, spec):
        if spec['kernel_kind'] == 'SOFTMAX' and spec['cols'] > 2048 and self.profile == PROFILE:
            raise ValueError('jointslim: record_check limits standalone Softmax to 2048 columns')
        # A legacy packed pair payload is not an expanded VPU operand.
        if isinstance(cmd, AdjacentLaunch) and not cmd.packed:
            self.decisions['rope11'] += 1
            return None
        mode = assess(spec, hw_profile=self.profile, features=self.features,
                      empty_rows=self.empty_rows)
        if cmd.payload[0] in (3,15) and mode in FEATURES:
            p = cmd.payload
            expected = ((p[4],p[5]) if p[0]==3 else (p[4],))
            _need(tuple(a.start for a in cmd.reads)==expected and p[6]==cmd.writes[0].start,
                  'source spans disagree with operands')
            if ((p[0]==15 and (p[1] & ~3 or p[5] or p[8])) or (p[0]==3 and p[1] & ~1)):
                mode = 'fallback:legacy_semantics'
        self.decisions[mode] += 1
        if mode not in FEATURES:
            _need(not isinstance(cmd, AdjacentLaunch), 'packed intent requires matching capability')
            return None
        spec.update(use_inst_dtype=True, bf16_in2=False, bf16_in1=(mode=='rms_chain'))
        return mode

    def bind(self, source, mode, spec, launch):
        _check_op21(launch, mode, spec)
        words = words_for(mode, spec)
        pc = launch.payload[2] & 255
        # Separate reconstruction of the expected wire bytes, without the
        # production relocator/cache. Bind loop target, raw length and count.
        expected = tuple(w + (pc << 16) if w >> 58 == 2 else w for w in words)
        raw = _raw(expected)
        _need(launch.payload[2] == (len(words)<<16 | pc) and
              int.from_bytes(hashlib.sha256(raw).digest()[:4], 'little') == launch.payload[3],
              'unverified relocated segment')
        self.issued.append((mode, launch, raw, getattr(source, 'constants', ())))

    def prove(self, before, after, storage, depth, live):
        if self.issued:
            _need(hasattr(storage,'image'), 'need concrete compiler image')
            verify_schedule(before, after, storage.image, depth, self.issued, live)
        return dict(profile=self.profile, features=sorted(self.features),
                    empty_rows=self.empty_rows, decisions=dict(self.decisions),
                    verified_launches=len(self.issued))


def verify_schedule(before, after, image, depth, witnesses, live=()):
    """Compare two *different stages*, preserving all standard provenance gates.

    Validate the concrete lowered programs against the source-bound template
    witnesses. Do not treat an OP20 tag alone as a proof of its DDR contents.
    """
    from opennpu.scheduler.engine_scheduler import _simulate_symbolic_pages
    _need(depth in (64, 256), 'IMEM depth')
    intern = {}
    def simulate(pages, original):
        tags = {}
        protected = []
        launched = []
        static = []
        writers = [w for pg in pages for cmd in pg for w in cmd.writes if w.space=='DDR']
        for pg in pages:
            for cmd in pg:
                p = cmd.payload
                if not p or p[0] not in (20,21):
                    continue
                validate_v9_command(cmd, strict_strip_legacy=True)
                if p[0] == 20:
                    _, flags, src, pc, nw, h = p[:6]
                    padded = ((nw+1)//2)*16
                    _need(h and 0 <= pc < pc+nw <= depth and src%16==0
                          and 0 <= src < src+padded <= min(len(image),1<<31), 'OP20 range')
                    data = bytes(image[src:src+8*nw])
                    _need(int.from_bytes(hashlib.sha256(data).digest()[:4], 'little')==h,
                          'OP20 SHA32')
                    if flags & 2:
                        tags.clear()
                    tags = {k:v for k,v in tags.items()
                            if k[0]+k[1] <= pc or k[0] >= pc+nw}
                    _need(len(tags)<16, 'tag slots')
                    tags[pc,nw,h] = (src,data)
                    protected.append(Span('DDR',src,src+padded))
                else:
                    pc,nw,h = p[2]&255,p[2]>>16,p[3]
                    _need((pc,nw,h) in tags, 'OP21 stale or uninitialized segment')
                    src,raw = tags[pc,nw,h]
                    launched.append((src,raw))
        indexed = {}
        for mode,cmd,expected,coeff in witnesses:
            key = cmd.payload[2:4]
            _need(key not in indexed or indexed[key]==(mode,expected), 'segment collision')
            indexed[key] = (mode,expected)
            for addr,b in coeff:
                _need(bytes(image[addr:addr+len(b)])==b, 'coefficient bytes changed')
                protected.append(Span('DDR',addr,addr+len(b)))
        for r in protected:
            _need(not any(_aliases(r,w) for w in writers), 'mutable segment or static table')
        trace = Counter()
        source_records = Counter()
        positions = iter(launched)
        def observe(cmd, inputs, symbol):
            src,raw = next(positions)
            _need(inputs[-1] == ((('INIT_DDR',src,len(raw)),),), 'IMEM reaching definition')
            p = cmd.payload
            if p[2:4] not in indexed:
                return
            mode,expected = indexed[p[2:4]]
            _need(expected==raw, 'unapproved microprogram')
            g = 'X1' if p[1]&1 else 'X0'
            m,n = p[4]>>16,p[4]&65535
            _need(p[5:9] == tuple(x.start for x in cmd.reads)+(0,)*(3-len(cmd.reads))+
                  (cmd.writes[0].start,), 'post-schedule operands')
            _need(all(x.space==g for x in (*cmd.reads,*cmd.writes)) and
                  all(not _aliases(a,cmd.writes[0]) for a in cmd.reads), 'post-schedule alias')
            code = struct.unpack('<%dQ' % (len(raw)//8), raw)
            rel = tuple(w - ((p[2]&255)<<16) if w >> 58 == 2 else w for w in code)
            _need(verify_wire(rel, p)==mode, 'replay program mismatch')
            if mode == 'rope12':
                _need(p[5]%64==p[6]%128==0, 'recolored RoPE alignment')
                static.append((p,inputs[1]))
            source_records[p,cmd.reads,cmd.writes] += 1
            trace[symbol] += 1
        mem, written = _simulate_symbolic_pages(
            pages, intern, launch_observer=observe, enforce_imem_hb=not original
        )
        _need(next(positions, None) is None, 'unvisited OP21')
        if original:
            _need(source_records == Counter((c.payload,c.reads,c.writes)
                  for _,c,_,_ in witnesses), 'pre-schedule descriptor mismatch')
            def runs(c, coeff):
                addr, b = coeff[0]
                rows = 1 if c.payload[1] & (1<<15) else c.payload[4]>>16
                rb = 4*(c.payload[4]&65535)
                _need(len(b)==rows*rb, 'coefficient length')
                if rows>1 and c.payload[9]>>16 > rb:
                    return tuple((('INIT_DDR',addr+i*rb,rb),) for i in range(rows))
                return ((('INIT_DDR',addr,len(b)),),)
            _need(Counter(static)==Counter((c.payload,runs(c,co)) for mode,c,_,co in witnesses
                  if mode=='rope12'), 'coefficient reaching definition')
        return trace,mem['DDR'],written
    a,old,ow = simulate(before,True)
    b,new,nw = simulate(after,False)
    _need(a==b, 'launch byte provenance changed')
    for start,end in (live or sorted(ow|nw)):
        _need(old.read(start,end)==new.read(start,end), 'live DDR byte provenance changed')


def segment_mode(words):
    """Recognize only the closed programs. Keep ordinary ISA validation strict."""
    w = tuple(words)
    if w == SM11:
        return 'sm11'
    if w == RMS_CHAIN:
        return 'rms_chain'
    if w == (ROPE_CFG, 0x0800000000020001, RUN | 1, 0x0C00000000000000, HALT):
        return 'rope12'
    if (len(w) == 3 and w[0] == ROPE_CFG and w[2] == HALT and
            w[1] >> 16 == (RUN | (2 << 34)) >> 16 and w[1] & 65535):
        return 'rope12'
    return None


def verify_wire(words, payload):
    """Re-decode the serialized (unrelocated IMEM, OP21) pair, not the emitter's spec."""
    mode = segment_mode(words)
    _need(mode in FEATURES, 'unknown terminal program')
    p = tuple(payload)
    x = decode_op21_vpu_launch(p)
    m, n, g = x['rows'], x['cols'], x['x_group']
    xs, ys = p[9] >> 16, p[9] & 65535

    def span(addr, rows, pitch, size):
        return Span(g,addr,addr+(rows-1)*pitch+((size*n+15)&~15))

    rd = [span(p[5],m,xs,2 if x['bf16_in'] else 4)]
    if x['in_count'] > 1:
        rd.append(span(p[6],1 if x['in1_broadcast_row'] else m,xs,
                       2 if mode == 'rms_chain' else 4))
    wr = (span(p[8],m,ys,2 if x['bf16_out'] else 4),)
    spec = dict(rows=m, cols=n, x_group=g, reads=tuple(rd), writes=wr,
                kernel_kind=x['kernel_kind'], in_stride=xs, out_stride=ys,
                in1_bcast=x['in1_broadcast_row'], bf16_in=x['bf16_in'],
                bf16_out=x['bf16_out'], bf16_in1=mode=='rms_chain',
                aux_meta=p[12]&0xffffff, scalar0=p[10], scalar1=p[11],
                packed_static=True, pairing='adjacent')
    _need(assess(spec, hw_profile=PROFILE)==mode and words_for(mode,spec)==tuple(words),
          'invalid template parameters or vector count')
    c = TileCommand('wire', Engine.COMP, p, tuple(rd), wr)
    validate_v9_command(c, strict_strip_legacy=True)
    _check_op21(c,mode,spec)
    pc = p[2] & 255
    absolute = tuple(w + (pc << 16) if w >> 58 == 2 else w for w in words)
    _need(len(words) == p[2] >> 16 and int.from_bytes(hashlib.sha256(_raw(absolute)).digest()[:4],
                                                       'little') == p[3], 'segment tag')
    return mode
