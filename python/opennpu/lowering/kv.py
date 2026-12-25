"""Grouped lowering for canonical BF16 KV append and its live attention consumer."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from opennpu.scheduler.attention_scheduler import overlap_kv_decode_head
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.attention import Attention, compile_head
from opennpu.ir.storage import DDRValue, GraphStorage
from opennpu.isa.commands import dma_transfer

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class KVDecodeOp:
    """Append one post-RoPE key and value, then return the BF16 context.

    Inputs are Q, new K, new V, cache K, and cache V. The caches are
    compact token-major tensors. Their new binding is in Program.kv_states.
    Shared in-place decode can use separate K and V staging when it fits
    and the schedule reduces the estimated critical path.
    """

    inputs: tuple[str, str, str, str, str]
    output: 'Tensor'
    valid: int
    kv_heads: int
    head_width: int
    scale_bits: int
    softmax_profile: str
    copy_prefix: bool = False
    share_kv: bool = True
    overlap_value_install: bool = True


@dataclass(frozen=True)
class KVState:
    """Canonical DDR K and V tensors, each [capacity, kv_heads, head_width]."""

    key: DDRValue
    value: DDRValue
    valid: int
    heads: int
    width: int


@dataclass(frozen=True)
class KVDecode:
    """New live cache binding and BF16 context from the just-appended state."""

    state: KVState
    context: DDRValue
    pages: tuple


def lower_kv_prefill(state, *, key, value):
    """Initialize an empty compact KV cache from live prefill graph values."""
    arena = state.key.arena
    rows = key.rows
    if any(type(n) is not int or n <= 0 for n in (state.heads,state.width)):
        raise ValueError('KV cache requires positive static head geometry')
    row_bytes = 2 * state.heads * state.width
    capacity = state.key.rows
    if state.valid != 0 or not 0 < rows <= capacity or row_bytes % 16 or row_bytes > CAPACITY['X0']:
        raise ValueError('KV prefill requires an empty cache with sufficient capacity')
    values = ((state.key, capacity), (state.value, capacity), (key, rows), (value, rows))
    for view, count in values:
        arena.require(view, count, row_bytes)
        if view.pitch != row_bytes:
            raise ValueError('KV prefill requires compact token rows')
    for i, (left, _) in enumerate(values):
        if any(left.overlaps(right) for right, _ in values[i + 1:]):
            raise ValueError('KV prefill operands and cache must be disjoint')
    pages = []
    for role, source, dest, group in (('k', key, state.key, 'X0'),
                                      ('v', value, state.value, 'X1')):
        step = CAPACITY[group] // row_bytes
        for first in range(0, rows, step):
            offset = first * row_bytes
            size = min(step, rows - first) * row_bytes
            pages.append((dma_transfer(f'{role}.prefill.{first}.load', group=group, sram=0,
                                       ddr=source.address + offset, size=size),
                          dma_transfer(f'{role}.prefill.{first}.store', group=group, sram=0,
                                       ddr=dest.address + offset, size=size, store=True)))
    return KVState(state.key, state.value, rows, state.heads, state.width), tuple(pages)


def lower_kv_decode(state, *, query, key, value, scale_bits, softmax_profile,
                    ordered_sum_supported, copy_prefix=False, share_kv=True, max_keys=1024,
                    destination=None, overlap=True, page_limit=256, overlap_value_install=False):
    """Append post-RoPE K and V, then lower one query per attention head.

    All bindings are live DDR tensors. ``state.valid`` is the expected
    previous valid length, known when the task is bound. The returned length
    may be committed by the runtime only after successful task/AXI drain.
    The in-place path does not roll back partial writes on a failed task.
    The control copies the valid prefix before appending to a separate cache.
    """
    arena = state.key.arena
    if not isinstance(arena, GraphStorage):
        raise ValueError('KV state must belong to the graph arena')
    cap, pos, heads, width = state.key.rows, state.valid, state.heads, state.width
    if (max_keys not in (1024, 1152) or any(type(n) is not int for n in (cap,pos,heads,width))
            or not 0 <= pos < min(cap, max_keys) or not 0 < heads or not 0 < width or width % 8):
        raise ValueError('Expected an in-range KV append and full BF16 head beats')
    row_bytes, head_bytes = 2*heads*width, 2*width
    query_heads, remainder = divmod(query.row_bytes,head_bytes)
    if remainder or not query_heads or query_heads % heads:
        raise ValueError('Query heads must be an integral multiple of KV heads')
    refs = ((state.key,cap,row_bytes),(state.value,cap,row_bytes),(key,1,row_bytes),
            (value,1,row_bytes),(query,1,query_heads*head_bytes))
    extents = []
    for ref,rows,bytes_per_row in refs:
        arena.require(ref,rows,bytes_per_row)
        if ref.pitch != bytes_per_row:
            raise ValueError('KV decode expects compact token rows')
        extent = (ref.address, ref.address+rows*bytes_per_row)
        if any(max(lo,extent[0]) < min(hi,extent[1]) for lo,hi in extents):
            raise ValueError('KV state and input bindings must not alias')
        extents.append(extent)
    if row_bytes > CAPACITY['X0']:
        raise ValueError('One KV token does not fit the DMA staging group')
    if type(page_limit) is not int or not 1 <= page_limit <= 256:
        raise ValueError('Expected a supported KV command page limit')
    if destination is not None:
        arena.require(destination, 1, query_heads*head_bytes)
        if any(destination.overlaps(ref) for ref, _, _ in refs):
            raise ValueError('KV context overlaps a live input or cache')

    k, v = ((arena.allocate(cap,row_bytes,fill=0), arena.allocate(cap,row_bytes,fill=0))
            if copy_prefix else (state.key,state.value))
    updates = []
    for role, old, new, dest, group in (('k',state.key,key,k,'X0'),('v',state.value,value,v,'X1')):
        def transfer(name, source, target, size):
            updates.extend((dma_transfer(name+'.load',group=group,sram=0,ddr=source,size=size),
                            dma_transfer(name+'.store',group=group,sram=0,ddr=target,size=size,store=True)))
        if copy_prefix:
            step = CAPACITY[group]//row_bytes
            for first in range(0,pos,step):
                start, size = first*row_bytes, min(step,pos-first)*row_bytes
                transfer(f'{role}.prefix.{first}',old.address+start,dest.address+start,size)
        transfer(f'{role}.append',new.address,dest.address+pos*row_bytes,row_bytes)

    # The state writes drain before attention's page loads. The input views
    # point to that state and never contain host-preassembled updated K/V.
    pages = [tuple(updates[i:i+page_limit]) for i in range(0,len(updates),page_limit)]
    context = arena.allocate(1,query_heads*head_bytes) if destination is None else destination
    fanout = query_heads//heads
    query_rows = fanout if share_kv else 1
    for head in range(0,query_heads,query_rows):
        offset = head//fanout*head_bytes

        def prefix(ref):
            return DDRValue(arena,ref.address,pos+1,row_bytes,ref.pitch).columns(offset,head_bytes)

        def head_rows(ref):
            return DDRValue(arena,ref.address+head*head_bytes,query_rows,head_bytes,head_bytes)

        # Independent query heads are rows of one matmul against shared K/V.
        attention = compile_head(Attention(query_rows,pos+1,width,scale_bits,softmax_profile=softmax_profile),
                                 q=head_rows(query), k=prefix(k), v=prefix(v),
                                 storage=arena, destination=head_rows(context),
                                 ordered_sum_supported=ordered_sum_supported,max_keys=max_keys,
                                 overlap=overlap,page_limit=page_limit)
        pages.extend(overlap_kv_decode_head(attention) if overlap and overlap_value_install else attention.pages)
    return KVDecode(KVState(k,v,pos+1,heads,width),context,tuple(pages))
