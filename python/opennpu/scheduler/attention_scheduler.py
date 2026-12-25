"""Schedule exact Attention heads in a drained wire program page."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
import re

from opennpu.scheduler.engine_graph import Engine, Span, lower_engine_graph
from opennpu.lowering.matmul import align
from opennpu.scheduler.tile_order import screen_tile_order


def _role(cmd):
    match = re.fullmatch(r'q(\d+)_(.+)', cmd.name)
    if match:
        return 'query', int(match[1]), match[2]
    if cmd.name in ('factor0', 'factor1'):
        return 'factor', int(cmd.name[-1]), ''
    for role in ('key', 'value'):
        if cmd.name.startswith(role + '_'):
            return role, 0, cmd.name[len(role)+1:]
    raise ValueError('Unknown Attention lowering role')


def _signature(cmd, resident_base=None):
    """Only accept the current single-head ABI, including operand position."""
    role, _, suffix = _role(cmd)
    if role == 'factor':
        opcode = 4
    elif suffix == 'pack' and role in ('key','value'):
        opcode = 18
    elif role == 'query' and suffix in ('qk','av','softmax','scale','score_bias','context_store'):
        opcode = {'qk':2, 'av':2, 'softmax':15, 'scale':13, 'score_bias':13, 'context_store':5}[suffix]
    elif suffix.startswith('rope_') and role in ('key','query'):
        part = suffix[len('rope_'):]
        if part in ('cos','sin','negative_sin','tail'):
            opcode = 4
        elif part in ('direct','cross_low','cross_high','result_low','result_high'):
            opcode = 13
        else:
            raise ValueError('Unknown RoPE operation')
    elif suffix in ('input','zero_channels','q_tail','p_tail','mask','bias_input'):
        opcode = 4
    else:
        raise ValueError('Unknown per-head operation')
    if cmd.payload[0] != opcode:
        raise ValueError('Unexpected per-head opcode')
    # External bindings and fixed K/V bases may differ. Scratch geometry may not.
    words = cmd.payload
    if (resident_base is not None and role in ('key','value')
            and opcode in (13,18) and words[4] >= resident_base):
        words = words[:4] + (resident_base,) + words[5:]
    return cmd.name,cmd.engine,words[:2]+(0,)+words[3:] if opcode in (4,5) else words


def _independent_io(heads):
    # Interleaved head slices share enclosing DDR spans, but each row's
    # valid bytes must be disjoint from every other output and all inputs.
    inputs, outputs = [], []
    for head in heads:
        for cmd in head.commands:
            if cmd.engine != Engine.DMA:
                continue
            w = cmd.payload
            if w[0] not in (4, 5) or w[1] not in (2, 3) or len(w) not in (5, 8):
                return False
            if w[0] == 4:
                inputs.extend((s.start, s.end) for s in cmd.reads if s.space == 'DDR')
            else:
                rows, stride = (w[5], w[6]) if len(w) == 8 else (1, 0)
                outputs.extend((w[2]+r*stride, w[2]+r*stride+w[4]) for r in range(rows))
    outputs.sort()
    if not outputs or any(right[0] < left[1] for left,right in zip(outputs,outputs[1:])):
        return False
    starts = [a for a,_ in outputs]
    return all((i := bisect_left(starts, b)) == 0 or outputs[i-1][1] <= a for a,b in inputs)


def _service(cmd):
    w = cmd.payload
    if w[0] in (4, 5):
        rows = w[5] if len(w) == 8 else 1
        return 6 + rows*(w[4]//16 + (6 if rows > 1 else 0))
    if w[0] == 2:
        rows, n, k = w[2]&0xffff, w[2]>>16, w[3]
        return rows*n*k//256 + rows*k//32 + rows*n//32 + 32
    if w[0] == 18:
        return 32 + w[2]*(w[3]&0xffff)//16 + (w[3]>>16)*4
    if w[0] == 13:
        return 15 + w[2]*w[3]//(4 if w[1]&8 else 8) + w[2]
    if w[0] == 15:
        return w[2]*(48 + w[3]*(3 if w[1]&64 else 1)//(1 if w[1]&64 else 2))
    raise ValueError('Unknown service profile')


def _move(cmd, name, xgroup, offset, woffset, factor=None, resident_base=None):
    """Relocate SRAM operands and spans together; never rewrite a DDR view."""
    w = list(cmd.payload)
    op, flags = w[:2]
    bit = int(xgroup == 'X1')

    def fixed(address):
        return resident_base is not None and address >= resident_base

    if op in (4, 5):
        w[1], w[3] = 2+bit, w[3]+offset
    elif op == 18:
        w[1] = (flags & ~1) | bit
        if not fixed(w[4]):
            w[4] += offset
        w[6] += woffset
    elif op == 2:
        w[1] = (flags & ~5) | bit | (bit<<2)
        w[4] += offset
        w[5] += woffset
        w[6] += offset
    elif op == 13:
        w[1] = (flags & ~1) | bit
        if not fixed(w[4]):
            w[4] += offset
        w[5] = factor if factor is not None else w[5]+offset
        w[6] += offset
    elif op == 15:
        w[1] = (flags & ~1) | bit
        w[4] += offset
        if flags & 4:
            w[5] += offset
        w[6] += offset
    else:
        raise ValueError('Unsupported Attention SRAM opcode')

    def move(sp, shift):
        if sp.space == 'DDR':
            return sp
        if sp.space in ('W0','W1'):
            return Span(sp.space, sp.start+woffset, sp.end+woffset)
        if fixed(sp.start):
            if sp.space != xgroup:
                raise ValueError('Cannot relocate a resident Attention operand')
            return sp
        return Span(xgroup, sp.start+shift, sp.end+shift)

    reads = tuple(move(s, factor-s.start if factor is not None and i==1 else offset)
                  for i,s in enumerate(cmd.reads))
    writes = tuple(move(s,offset) for s in cmd.writes)
    return replace(cmd, name=name, payload=tuple(w), reads=reads, writes=writes, after=())


def _order(commands, deps, costs):
    # Each edge is a value dependency or the end of a physical slot's life.
    # A same-direction SRAM port is exclusive for the entire command.
    children = [[] for _ in commands]
    for i, pred in enumerate(deps):
        for p in pred:
            if p >= i:
                raise ValueError('Non-topological Attention dependency')
            children[p].append(i)
    rank = [0]*len(commands)
    for i in reversed(range(len(commands))):
        rank[i] = costs[i] + max((rank[j] for j in children[i]), default=0)
    ports = [{c.engine} | {(d,s.space) for d,ss in enumerate((c.reads,c.writes))
                           for s in ss if s.space != 'DDR'} for c in commands]
    counts = list(map(len,deps))
    ready = {i for i,n in enumerate(counts) if not n}
    out, ends, free = [], [0]*len(commands), defaultdict(int)
    while ready:
        start,_,i = min((max(max(free[p] for p in ports[j]),
                             max((ends[p] for p in deps[j]),default=0)), -rank[j], j) for j in ready)
        ready.remove(i)
        ends[i] = start + costs[i] + 5
        for p in ports[i]:
            free[p] = ends[i]
        out.append(replace(commands[i],after=tuple(commands[p].name for p in sorted(deps[i]))))
        for j in children[i]:
            counts[j] -= 1
            if not counts[j]:
                ready.add(j)
    page = tuple(out)
    # Re-evaluate the *encoded* conservative access/lease edges and FIFO order.
    queues = lower_engine_graph(page)
    iters = {e:iter(q) for e,q in queues.items()}
    finish = [[0] for _ in Engine]
    durations = {c.name:t for c,t in zip(commands,costs)}
    for cmd in page:
        entry = next(iters[cmd.engine])
        end = max(finish[cmd.engine][-1], *(finish[e][n] for e,n in enumerate(entry.wait)))
        finish[cmd.engine].append(end+durations[cmd.name]+5)
    return max(q[-1] for q in finish), page


def _stage_conflict(left, right):
    def intersects(writes, accesses):
        return any(a.space.startswith('X') and a.space == b.space and a.start < b.end
                   and b.start < a.end for a in writes for b in accesses)

    return (intersects(left.writes, (*right.reads, *right.writes))
            or intersects(right.writes, left.reads))


def _page(heads, first, qslots, wslots, alternating, times, *, shared_kv=False, overlay_stage=False):
    roles = [_role(c) for c in heads[0].commands]
    resident_base = heads[0].layout.get('resident_kv_base')
    if resident_base is not None and (alternating or overlay_stage):
        raise ValueError('Resident K/V uses a fixed stage group')

    def size(kind):
        return align(max((s.end for c,r in zip(heads[0].commands,roles) if r[0]==kind
                          for s in (*c.reads,*c.writes) if s.space.startswith('X')
                          and (resident_base is None or s.start < resident_base)),default=0),64)
    query_size, ksize, vsize = (size(k) for k in ('query','key','value'))
    groups = heads[0].layout['group_bytes']
    weight_size = tuple(align(groups[g],64) for g in ('W0','W1'))
    factor_size = align(4*heads[0].layout['score_columns'],64)
    factor_base = qslots*query_size
    stage_base = factor_base + 2*factor_size
    if resident_base is not None and stage_base + 2*(ksize+vsize) > resident_base:
        raise ValueError('Relocated Attention scratch overlaps resident K/V')
    commands, deps, costs = [], [], []
    stage_commands = []
    # Last consumers of each reusable region, independent of engine ordering.
    free_query, free_stage, free_w, free_factor = {}, {}, {}, {}
    shared_packs = {}
    turn = [0,0]
    for h,head in enumerate(heads):
        last, chain, mapped, indices = {}, {}, {}, {}
        used_w, used_f = defaultdict(set), defaultdict(set)
        for j,cmd in enumerate(head.commands):
            role,s,suffix = _role(cmd)
            after = {indices[n] for n in cmd.after}
            i = len(commands)
            xi = s%2
            factor = None
            wo = 0
            fid = (xi,h%2)
            factor_at = factor_base+(h%2)*factor_size
            if role in ('key','value'):
                which = int(role=='value')
                wid = (which,h%wslots)
                wo = wid[1]*weight_size[which]
                xi = h%2 if alternating else 1
                sid = (role,h%2)
                offset = stage_base+(0 if alternating else h%2*(ksize+vsize))+(ksize if which else 0)
                if overlay_stage:
                    offset = 0
                if role in last:
                    after.add(last[role])
                elif sid in free_stage:
                    after.add(free_stage[sid])
                if suffix=='pack':
                    after.update(free_w.get(wid,()))
                    free_stage[sid] = i
                    if shared_kv:
                        shared_packs[role] = i
                last[role] = i
            elif role=='factor':
                after.update(free_factor.get(fid,()))
                offset = factor_at-cmd.payload[3]
                last['factor',xi] = i
            else:
                if s not in mapped:
                    mapped[s] = (xi,turn[xi]%qslots)
                    turn[xi] += 1
                qid = mapped[s]
                offset = qid[1]*query_size
                if s in chain:
                    after.add(chain[s])
                elif qid in free_query:
                    after.add(free_query[qid])
                if suffix in ('qk','av'):
                    which = int(suffix=='av')
                    wid = (which,h%wslots)
                    wo = wid[1]*weight_size[which]
                    pack = shared_packs if shared_kv else last
                    after.add(pack['value' if which else 'key'])
                    used_w[wid].add(i)
                elif suffix=='scale':
                    after.add(last['factor',xi])
                    used_f[fid].add(i)
                    factor = factor_at
                elif suffix=='context_store':
                    free_query[qid] = i
                chain[s] = i
            indices[cmd.name] = i
            stage = role in ('key','value')
            moved = _move(cmd,f'h{first+h}.{cmd.name}',f'X{xi}',offset,wo,factor,
                          resident_base if stage else None)
            if overlay_stage:
                # A pack can borrow an X slot only after its previous
                # contents die. Keep the original order of aliased accesses
                # while allowing disjoint Q and K/V regions to interleave.
                previous = range(i) if stage else stage_commands
                after.update(j for j in previous if _stage_conflict(commands[j],moved))
                if stage:
                    stage_commands.append(i)
            commands.append(moved)
            deps.append(after)
            costs.append(times[first+h][j])
        free_w.update(used_w)
        free_factor.update(used_f)
    return _order(commands,deps,costs)


def schedule_attention_heads(heads, *, page_limit=256, service_cycles=None, shared_kv=False):
    """Return drained pages, or () to keep the original per-head lowering.

    Inputs are HeadPrograms in one GraphStorage. For shared K/V they must come
    from a single KV group; only the first head installs its W0/W1 operands.
    service_cycles(head_index, original_command) optionally supplies measured
    durations. No model identifiers, frozen addresses or runtime data are used.
    """
    heads = tuple(heads)
    if not 1 <= page_limit <= 256 or len(heads)<2:
        return ()
    first = heads[0]
    resident_base = first.layout.get('resident_kv_base')
    try:
        def pattern(commands):
            return tuple(_signature(c, resident_base) for c in commands)

        if shared_kv:
            setup = tuple(c for c in first.commands if _role(c)[0] in ('key','value'))
            query = tuple(c for c in first.commands if _role(c)[0] not in ('key','value'))
            if (resident_base is not None or first.commands != setup+query or
                    [_role(c)[0] for c in setup if _role(c)[2]=='pack'] != ['key','value']):
                return ()
            pattern(setup)
            signature = pattern(query)
            uniform = all(h.image is first.image and h.score is None and h.probability is None
                          and h.layout['group_bytes']['X0']==first.layout['group_bytes']['X0']
                          and h.layout['stripes']==first.layout['stripes'] and pattern(h.commands)==signature
                          for h in heads[1:])
            fits = sum(len(h.commands) for h in heads)<=page_limit
        else:
            signature = pattern(first.commands)
            uniform = all(h.image is first.image and h.layout==first.layout and h.score is None
                          and h.probability is None and pattern(h.commands)==signature
                          for h in heads)
            fits = len(signature)*2<=page_limit
    except ValueError:
        return ()
    single = first.layout['stripes'] == 1
    if single and (shared_kv or resident_base is not None or first.layout['query_rows'] > 16):
        return ()
    if (not signature or not fits or first.score is not None
            or first.probability is not None or not uniform or not _independent_io(heads)):
        return ()
    per_page = len(heads) if shared_kv else page_limit//len(signature)
    times = [[int(service_cycles(i,c) if service_cycles else _service(c)) for c in h.commands]
             for i,h in enumerate(heads)]
    if any(n <= 0 for t in times for n in t):
        raise ValueError('Expected positive Attention service times')
    out = []
    for start in range(0,len(heads),per_page):
        batch = heads[start:start+per_page]
        if len(batch)==1:
            out.extend(batch[0].pages)
            continue
        best = None
        plans = (((qs,1,alt) for qs in (1,2) for alt in (False,True)) if shared_kv else
                 ((1,1,True),(1,2,False),(2,2,False),(2,2,True)))
        # Keep up to three K/V pairs in flight so the next pack need
        # not wait for both previous AV products. A partial final stripe
        # reuses the paired query slots. Whole pairs can stage on both banks.
        if not shared_kv and resident_base is None and service_cycles is None:
            stripes = first.layout['stripes']
            if single:
                plans = ((2, 2, False),)
            elif stripes <= 3:
                slots = min(len(batch), 3)
                plans = ((slots, slots, True),) if stripes == 2 else ((2, slots, False),)
        for qs,ws,alternate in plans:
            try:
                cost,page = _page(batch,start,qs,ws,alternate,times,shared_kv=shared_kv)
            except ValueError:
                continue
            if best is None or cost < best[0]:
                best = cost,page
        if best is None and resident_base is None:
            choices = ((1,True),) if shared_kv else ((1,True),(2,True),(2,False))
            for ws, alternate in choices:
                try:
                    cost,page = _page(batch,start,1,ws,alternate,times,shared_kv=shared_kv,
                                      overlay_stage=True)
                except ValueError:
                    continue
                if best is None or cost < best[0]:
                    best = cost,page
        if best is None:
            return ()
        out.append(best[1])
    return tuple(out)


def overlap_kv_decode_head(head):
    """Use separate K and V staging when it shortens one exact decode head page."""
    if (len(head.pages) != 1 or head.layout['stripes'] != 1 or head.score is not None
            or head.probability is not None or 'resident_kv_base' in head.layout):
        return head.pages
    page, = head.pages
    try:
        roles = tuple(_role(command) for command in page)
        values = tuple(c for c, (role, _, _) in zip(page, roles, strict=True) if role == 'value')
        if (len(values) < 2 or values[-1].payload[0] != 18
                or any(c.payload[0] != 4 for c in values[:-1])
                or any(c.after for c in values)):
            return head.pages
        # Keep both operand layouts and use separate SRAM ranges. The X1
        # read port used by K packing can run with the X1 write port for V.
        stage = align(max(s.end for c in page for s in (*c.reads, *c.writes)
                          if s.space == 'X1'), 64)
        moved = {c.name: _move(c, c.name, 'X1', stage, 0) for c in values}
        relocated = tuple(moved.get(c.name, c) for c in page)
        costs = {c.name: _service(c) for c in page}
        _, baseline, _ = screen_tile_order(page, costs, trials=1)
        candidate, _, cycles = screen_tile_order(relocated, costs, trials=48)
    except ValueError:
        # Keep the installed layout for an unknown command or a full bank.
        return head.pages
    return (candidate,) if cycles * 100 <= baseline * 98 else head.pages
