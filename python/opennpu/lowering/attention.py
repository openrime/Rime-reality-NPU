"""BF16 self/cross attention and grouped query heads to grouped wire format v2.

Q/K/V bindings are compact logical tensors. Runtime DMA and OP18 materialize
channel/token padding and both paired layouts. The caller supplies no bank
addresses. Query stripes alternate X groups and share one resident K/V pair.
"""
from dataclasses import dataclass, replace
import math
import struct

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.axial_rope import AxialRoPE
from opennpu.lowering.grouped_attention import QuerySlot, ScoreBias, ScoreScale, attention_stripe, half_split_rope
from opennpu.isa.commands import dma_rows, dma_transfer, pack_attention_operand
from opennpu.lowering.matmul import align
from opennpu.lowering.long_softmax import PROFILE as TREE_SOFTMAX
from opennpu.lowering.softmax_program import PROFILE as ORDERED_SOFTMAX
from opennpu.ir.storage import DDRValue, GraphStorage, ResidentRows


@dataclass(frozen=True)
class Attention:
    queries: int
    keys: int
    width: int
    # None denotes FP32(1/sqrt(logical width)); multiply before FP32 Softmax.
    scale_bits: int | None = None
    rope: tuple[bytes, bytes, bytes] | AxialRoPE | None = None
    softmax_profile: str = TREE_SOFTMAX
    score_bias: bytes | None = None


@dataclass
class HeadProgram:
    image: bytearray
    commands: tuple
    context: int
    context_pitch: int
    score: int | None
    probability: int | None
    layout: dict
    pages: tuple


@dataclass
class GroupedHeadProgram:
    image: bytearray
    commands: tuple
    context: DDRValue
    heads: tuple[HeadProgram, ...]
    layout: dict
    pages: tuple


def compile_head(head, *, q, k, v, mask=None, context_pitch=None, observe=False,
                 overlap=True, page_limit=256, storage=None, destination=None, ordered_sum_supported=False, max_keys=1024):
    """Lower compact input bytes, preserving logical widths and result pitch."""
    return _compile_head(head, q=q, k=k, v=v, mask=mask, context_pitch=context_pitch, observe=observe,
                         overlap=overlap, page_limit=page_limit, storage=storage, destination=destination,
                         ordered_sum_supported=ordered_sum_supported, install_kv=True, max_keys=max_keys)


def _record_bound(head, stripes):
    return ((22 if head.rope is not None else 12) + 2*(head.score_bias is not None))*stripes+24


def _compile_head(head, *, q, k, v, mask, context_pitch, observe, overlap,
                  page_limit, storage, destination, ordered_sum_supported, install_kv, max_keys, exact_softmax_scale=False):
    if head.softmax_profile != TREE_SOFTMAX and (
            head.softmax_profile != ORDERED_SOFTMAX or not ordered_sum_supported):
        raise ValueError('Softmax reduction profile is not supported by the target')
    m, n, d = head.queries, head.keys, head.width
    if (max_keys not in (1024, 1152) or any(type(dim) is not int or dim <= 0 for dim in (m,n,d))
            or m > 65528 or n > max_keys or d > 4096 or d % 8):
        raise ValueError(f'Expected static head, <= {max_keys} keys and whole BF16 DMA beats')
    if any(not isinstance(blob, allowed) and
           (not isinstance(blob, (bytes, bytearray)) or len(blob) != length)
           for blob, length, allowed in ((q,2*m*d,DDRValue),
                                         (k,2*n*d,(DDRValue,ResidentRows)),
                                         (v,2*n*d,(DDRValue,ResidentRows)))):
        raise ValueError('Q/K/V bindings must match logical BF16 shapes')
    if mask is not None and (not isinstance(mask,(bytes,bytearray)) or len(mask) != m*n or
                             any(b not in (0,1) for b in mask)):
        raise ValueError('Expected a logical [queries,keys] 0/1 byte mask')
    bias = head.score_bias
    if bias is not None:
        if not isinstance(bias, bytes) or len(bias) != 4*m*n:
            raise ValueError('Expected logical [queries,keys] FP32 score bias')
        if any((bits & 0x7f800000) == 0x7f800000 for bits, in struct.iter_unpack('<I', bias)):
            raise ValueError('Score bias must be finite; use the separate visibility mask')
    if context_pitch is None:
        context_pitch = destination.pitch if destination is not None else 2*d
    if type(context_pitch) is not int or not 2*d <= context_pitch < 1<<20 or context_pitch % 16:
        raise ValueError('Context pitch in bytes must cover the logical head in full DMA beats')
    if head.scale_bits is None:
        scale = struct.pack('<f', 1/math.sqrt(d))
    elif type(head.scale_bits) is int and 0 < head.scale_bits < 0x7f800000:
        scale = struct.pack('<I', head.scale_bits)
    else:
        raise ValueError('Expected a finite positive FP32 scale')
    scale_word, = struct.unpack('<I', scale)
    # The grouped Softmax scaler implements RNE through the subnormal range
    # for shifts 1..4. Additive bias still requires the separate FP32 multiply.
    scale_shift = next((shift for shift in range(1, 5)
                        if scale_word == (127-shift) << 23), 0)
    # Short masked rows can use the register-resident fused mask/scale kernel.
    # Leave an explicit FP32 scale before unmasked multi-row softmax
    # so its unit-scale controller can pipeline adjacent rows.
    if ((mask is None and m >= 8 and n <= 2048) or not exact_softmax_scale
            or head.softmax_profile != TREE_SOFTMAX
            or (mask is not None and n <= 128) or observe or bias is not None):
        scale_shift = 0
    rope = head.rope
    if isinstance(rope, AxialRoPE):
        query_rope, key_tables = rope.tables(m,n,d)
    elif rope is not None and (m != n or d % 32 or len(rope) != 3 or
                               any(len(t) != 2*m*d for t in rope)):
        raise ValueError('Half-split RoPE expects shared, aligned query/key coefficient tables')
    else:
        query_rope = key_tables = rope
    qk, av = align(d,32), align(d,16)
    resident = k if isinstance(k, ResidentRows) else None
    if resident is not None or isinstance(v, ResidentRows):
        if (not install_kv or storage is None or resident is None or not isinstance(v, ResidentRows)
                or resident.group != 'X1' or v.group != resident.group or resident.lease_base != v.lease_base
                or any(r.rows != n or r.row_bytes != 2*d for r in (resident,v)) or qk != d):
            raise ValueError('Incompatible resident K/V operands')
    cols, reduction, mask_pitch = align(n,16), align(n,32), align(n,16)
    if type(page_limit) is not int or not 1 <= page_limit <= 256:
        raise ValueError('Expected 1..256 grouped records per page')
    # Keep up to two 16-row PE tiles together. Split longer queries to
    # overlap the next load with the current stripe.
    row_limit = align(m, 8) if m <= 32 else min(64, max(32, (m // 32) * 16))
    def slots(height):
        bump, offsets = 0, {}
        for name,size in (('q',2*height*qk),('scores',4*height*cols),
                          ('scaled',0 if scale_shift else 4*height*cols),('p',2*height*reduction),
                          ('c',2*height*av),('factor',0 if scale_shift else 4*cols),
                          ('mask',height*mask_pitch if mask is not None else 0),
                          ('bias',4*height*cols if bias is not None else 0),
                          ('biased',4*height*cols if bias is not None and observe else 0)):
            offsets[name] = align(bump,64)
            bump = offsets[name]+size
        if rope is not None:
            for name, size in rope_buffers(height):
                offsets[name] = align(bump,64)
                bump = offsets[name]+size
        return offsets,bump

    def rope_buffers(height):
        return [(name, height*d*(1 if name.startswith('half') else 2))
                for name in ('rotated','cos','sin','negative_sin','direct','half_low','half_high')]
    rows = next((r for r in range(row_limit,0,-8) if slots(r)[1]<=CAPACITY['X0']),0)
    if not rows:
        raise ValueError('No eight-query stripe fits its X group')
    off, x_bytes = slots(rows)
    kv_stage = 2*n*max(qk,av)
    key_bytes, value_bytes = 2*cols*qk, 2*reduction*av
    key_rope = {}
    if rope is not None:
        for name, size in rope_buffers(n):
            key_rope[name] = align(kv_stage,64)
            kv_stage = key_rope[name] + size
    if kv_stage>CAPACITY['X1'] or key_bytes>CAPACITY['W0'] or value_bytes>CAPACITY['W1']:
        raise ValueError('Head needs key/channel tiling beyond current capability')
    if resident is not None and max(kv_stage,x_bytes) > resident.lease_base:
        raise ValueError('Attention scratch overlaps resident K/V')
    # The fixed ABI table is followed by actual instructions and data. Reserve
    # a conservative bound before assigning external addresses; DDR input
    # placement is identical for serial and interleaved schedules.
    stripes = (m+rows-1)//rows
    max_records = _record_bound(head, stripes)
    table = 0x5fc0
    payload_base = max(0x30000,align(table+128*((max_records+page_limit-1)//page_limit)+64*max_records,64))
    standalone = storage is None
    storage = GraphStorage(table=table, payload_base=payload_base) if standalone else storage
    image, external = storage.image, storage.place
    zero = external(bytes(max(2*rows*qk,kv_stage if install_kv else 0,2*rows*reduction)))

    def binding(value, count):
        if isinstance(value, DDRValue):
            return storage.require(value, count, 2*d)
        return DDRValue(storage, external(value), count, 2*d, 2*d)

    def clear(name, group, addr, size):
        return dma_transfer(name,group=group,sram=addr,ddr=zero,size=size)

    def input_rows(name, group, ref, addr, first, count, width):
        return dma_rows(name,group=group,sram=addr,ddr=ref.address+first*ref.pitch,rows=count,
                        row_bytes=2*d,sram_pitch=2*width,ddr_pitch=ref.pitch)
    q_rope_ddr = tuple(external(t) for t in query_rope) if query_rope is not None else ()
    k_rope_ddr = (q_rope_ddr if key_tables is query_rope or not install_kv
                  else tuple(external(t) for t in key_tables))
    def rotate(name, group, source, offsets, first, count, tables, source_stride=None):
        loads = [dma_transfer(f'{name}_{coef}', group=group, sram=offsets[coef],
                              ddr=base+first*2*d, size=count*2*d)
                 for coef, base in zip(('cos','sin','negative_sin'), tables, strict=True)]
        ops = half_split_rope(name,group=group,rows=count,width=d,source=source,
                              cosine=offsets['cos'],sine=offsets['sin'],negative_sine=offsets['negative_sin'],
                              direct=offsets['direct'],cross_low=offsets['half_low'],cross_high=offsets['half_high'],
                              result=offsets['rotated'],stride=2*d,source_stride=source_stride)
        return loads, ops

    def install_pair():
        commands = []
        for role, blob, width, tokens, target in (('key',k,qk,cols,'W0'),('value',v,av,reduction,'W1')):
            if width != d:
                commands.append(clear(role+'_zero_channels','X1',0,2*n*width))
            if resident is None:
                commands.append(input_rows(role+'_input','X1',binding(blob,n),0,0,n,width))
                source, source_stride = 0, width*2
            else:
                source, source_stride = blob.address, blob.pitch
            if role == 'key' and rope is not None:
                loads, ops = rotate('key_rope','X1',source,key_rope,0,n,k_rope_ddr,source_stride)
                commands.extend((*loads,*ops))
                source, source_stride = key_rope['rotated'], width*2
            commands.append(pack_attention_operand(role+'_pack',source_group='X1',target_group=target,
                            tokens=n,padded_tokens=tokens,channels=width,source=source,target=0,
                            source_stride=source_stride,transpose=role=='key'))
        return commands

    commands = install_pair() if install_kv else []
    q_ref = binding(q,m)
    scale_ddr = external(scale*cols) if not scale_shift else None
    if mask is not None:
        physical = bytearray(align(m,8)*mask_pitch)
        for row in range(m):
            physical[row*mask_pitch:row*mask_pitch+n] = mask[row*n:(row+1)*n]
        mask_ddr = external(physical)
    if bias is not None:
        bias_pitch = 4*cols
        packed_bias = bytearray(align(m,8)*bias_pitch)
        for row in range(m):
            packed_bias[row*bias_pitch:row*bias_pitch+4*n] = bias[row*4*n:(row+1)*4*n]
        bias_ddr = external(packed_bias)
    if scale_ddr is not None:
        for i in range(min(2,stripes)):
            commands.append(dma_transfer(f'factor{i}',group=f'X{i}',sram=off['factor'],ddr=scale_ddr,size=4*cols))
    score = external(bytes([0xa5])*(m*4*cols)) if observe else None
    probability = external(bytes([0xa5])*(m*2*reduction)) if observe else None
    if m*context_pitch > (1<<27):
        raise ValueError('Context image exceeds bounded head binding size')
    if destination is None:
        context = external(bytes([0xa5])*(m*context_pitch))
    else:
        context = storage.require(destination, m, d*2).address
        if context_pitch != destination.pitch:
            raise ValueError('Context pitch differs from destination view')

    def stripe(i):
        first = i*rows
        count = min(rows,m-first)
        h = align(count,8)
        group, name = f'X{i%2}', f'q{i}'
        loads, stores = [], []
        if count != h or qk != d:
            loads.append(clear(name+'_q_tail',group,off['q'],2*h*qk))
        loads.append(input_rows(name+'_input',group,q_ref,off['q'],first,count,qk))
        if reduction != n:
            loads.append(clear(name+'_p_tail',group,off['p'],2*h*reduction))
        if mask is not None:
            loads.append(dma_transfer(name+'_mask',group=group,sram=off['mask'],
                                      ddr=mask_ddr+first*mask_pitch,size=h*mask_pitch))
        score_bias = None
        if bias is not None:
            loads.append(dma_transfer(name+'_bias_input',group=group,sram=off['bias'],
                                      ddr=bias_ddr+first*bias_pitch,size=h*bias_pitch))
            score_bias = ScoreBias(off['bias'],off['biased'] if observe else off['scores'])
        query, pre = off['q'], ()
        if rope is not None:
            add_loads, pre = rotate(name+'_rope',group,query,off,first,count,q_rope_ddr)
            loads.extend(add_loads)
            query = off['rotated']
            if count != h:
                loads.append(clear(name+'_rope_tail',group,query+2*count*d,2*(h-count)*d))
        slot = QuerySlot(group,query,off['scores'],0,off['p'],off['c'],0)
        ops = attention_stripe(name,slot,rows=h,columns=n,head_width=d,key=0,value=0,
                               weight_group='W0',value_group='W1',scale_shift=scale_shift,
                               mask=off['mask'] if mask is not None else None,
                               mask_stride=mask_pitch if mask is not None else 0,
                               score_scale=None if scale_shift else ScoreScale(off['factor'],off['scaled']),
                               direct_probability=True,
                               ordered_sum=head.softmax_profile == ORDERED_SOFTMAX,max_keys=max_keys,score_bias=score_bias)
        if observe:
            for kind, addr, pitch, dest in (('qk',off['scores'],4*cols,score),
                                             ('prob',off['p'],2*reduction,probability)):
                stores.append(dma_transfer(name+'_'+kind+'_store',group=group,sram=addr,
                                           ddr=dest+first*pitch,size=count*pitch,store=True))
        stores.append(dma_rows(name+'_context_store',group=group,sram=off['c'],
                      ddr=context+first*context_pitch,rows=count,row_bytes=2*d,
                      sram_pitch=2*av,ddr_pitch=context_pitch,store=True))
        return loads, (*pre,*ops), stores

    for first in range(0,stripes,2):
        pair = [stripe(i) for i in range(first,min(first+2,stripes))]
        if overlap:
            for loads,ops,_ in pair:
                commands.extend((*loads,*ops[:-1]))
            for _,ops,stores in pair:
                commands.extend((ops[-1],*stores))
        else:
            for j,(loads,ops,stores) in enumerate(pair):
                if first or j:
                    loads[0] = replace(loads[0],after=(commands[-1].name,))
                commands.extend((*loads,*ops,*stores))
    pages = []
    for first in range(0,len(commands),page_limit):
        # Each preceding page has retired; named waits do not span pages.
        page = []
        local = set()
        for cmd in commands[first:first+page_limit]:
            page.append(replace(cmd,after=tuple(name for name in cmd.after if name in local)))
            local.add(cmd.name)
        pages.append(page)
    if standalone:
        storage.encode(pages)
    return HeadProgram(image,tuple(c for p in pages for c in p),context,context_pitch,score,probability,
                       dict(logical_width=d,qk_depth=qk,av_width=av,query_rows=align(m,8),stripe_rows=rows,
                            stripes=stripes,pages=len(pages),score_columns=cols,av_depth=reduction,
                            scale_fp32_le=scale.hex(),group_bytes={'X0':x_bytes,'X1':max(x_bytes,kv_stage),
                            'W0':key_bytes,'W1':value_bytes},kv_pack_records=2 if install_kv else 0,
                            **({'resident_kv_base':resident.lease_base} if resident is not None else {})),
                       tuple(tuple(p) for p in pages))


def _ddr_rows_overlap(a, b):
    # Bounding spans can intersect even when two column views are disjoint.
    # Walk only logical rows so safe views of one pitched tensor are legal.
    ai, bi = a.address, b.address
    ae, be = ai + a.rows*a.pitch, bi + b.rows*b.pitch
    while ai < ae and bi < be:
        if ai + a.row_bytes <= bi:
            ai += ((bi - ai - a.row_bytes)//a.pitch + 1)*a.pitch
        elif bi + b.row_bytes <= ai:
            bi += ((ai - bi - b.row_bytes)//b.pitch + 1)*b.pitch
        else:
            return True
    return False


def compile_grouped_heads(head, *, q, k, v, mask=None, masks=None, context_pitch=None,
                          observe=False, overlap=True, page_limit=256, storage=None,
                          destination=None, ordered_sum_supported=False, max_keys=1024, score_biases=None,
                          joint_heads=False, exact_softmax_scale=False):
    """Lower head-major bindings and produce a row-major BF16 projection input.

    Each K/V head feeds the corresponding contiguous group of Q heads. Q rows
    and K/V rows may come from different projections and have different lengths.
    A shared mask or per-Q-head masks use logical [queries, keys] byte layout.
    """
    if not all(isinstance(bindings, (tuple, list)) for bindings in (q,k,v)):
        raise ValueError('Expected head-major Q/K/V sequences')
    if not k or len(k) != len(v) or not q or len(q) % len(k):
        raise ValueError('Query heads must divide evenly among matching K/V heads')
    if masks is not None and (mask is not None or not isinstance(masks,(tuple,list)) or len(masks) != len(q)):
        raise ValueError('Expected one shared mask or one mask per query head')
    m, n, d = head.queries, head.keys, head.width
    if (max_keys not in (1024, 1152) or any(type(dim) is not int or dim <= 0 for dim in (m,n,d))
            or m > 65528 or n > max_keys or d > 4096 or d % 8):
        raise ValueError(f'Expected static head, <= {max_keys} keys and whole BF16 DMA beats')
    if type(page_limit) is not int or not 1 <= page_limit <= 256:
        raise ValueError('Expected 1..256 grouped records per page')
    if score_biases is not None and (head.score_bias is not None
            or not isinstance(score_biases,(tuple,list)) or len(score_biases) != len(q)):
        raise ValueError('Expected one shared score bias or one per query head')
    row_bytes = 2*d*len(q)
    if context_pitch is None:
        context_pitch = destination.pitch if destination is not None else row_bytes
    if type(context_pitch) is not int or not row_bytes <= context_pitch < 1<<20 or context_pitch % 16:
        raise ValueError('Context pitch must cover all query heads in full DMA beats')
    if m*context_pitch > 1<<27:
        raise ValueError('Context DDR allocation is too large')
    standalone = storage is None
    if standalone:
        # At worst head stripes have eight rows, and all heads retire separately.
        bound_head = head if score_biases is None else replace(head,score_bias=b'')
        bound = _record_bound(bound_head, (m+7)//8)
        table = 0x5fc0
        payload = table + len(q)*(64*bound + 128*((bound+page_limit-1)//page_limit))
        storage = GraphStorage(table=table, payload_base=max(0x30000,align(payload,64)))
    ddr_inputs = tuple(storage.require(value, count, 2*d)
                       for inputs,count in ((q,m),(k,n),(v,n)) for value in inputs
                       if isinstance(value,DDRValue))
    if destination is None:
        dest = storage.allocate(m,context_pitch).columns(0,row_bytes)
    else:
        dest = storage.require(destination,m,row_bytes)
        if dest.pitch != context_pitch:
            raise ValueError('Context destination must use the selected row pitch')
        if any(_ddr_rows_overlap(dest, value) for value in ddr_inputs):
            raise ValueError('Context destination overlaps a live Q/K/V input')

    heads, sharing = [], len(q)//len(k)
    for i, query in enumerate(q):
        group, index = divmod(i,sharing)
        # A page retires all PE/COMP/DMA work before the next head. W0/W1
        # remain installed until the first head of the next K/V group.
        profile = head if score_biases is None else replace(head,score_bias=score_biases[i])
        heads.append(_compile_head(profile, q=query, k=k[group], v=v[group],
                                  mask=mask if masks is None else masks[i], context_pitch=context_pitch,
                                  observe=observe, overlap=overlap, page_limit=page_limit, storage=storage,
                                  destination=dest.columns(2*i*d,2*d),
                                  ordered_sum_supported=ordered_sum_supported, install_kv=index == 0,
                                  exact_softmax_scale=exact_softmax_scale,
                                  max_keys=max_keys))
    joint = ()
    if joint_heads and overlap and not observe:
        from opennpu.scheduler.attention_scheduler import schedule_attention_heads

        if sharing == 1:
            joint = schedule_attention_heads(heads, page_limit=page_limit)
        else:
            # Drain before installing the next group's K/V at the same W addresses.
            joint = tuple(page for i in range(0,len(heads),sharing)
                          for batch in (heads[i:i+sharing],)
                          for page in (schedule_attention_heads(batch, page_limit=page_limit, shared_kv=True)
                                       or tuple(p for program in batch for p in program.pages)))
    pages = joint or tuple(page for program in heads for page in program.pages)
    if standalone:
        storage.encode(pages)
    return GroupedHeadProgram(storage.image,tuple(cmd for page in pages for cmd in page),dest,tuple(heads),
                              dict(query_heads=len(q),kv_heads=len(k),query_heads_per_kv=sharing,
                                   kv_pack_records=2*len(k),pages=len(pages)),pages)
