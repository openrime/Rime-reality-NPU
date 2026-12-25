"""Capacity-driven dense lowering that retains activation rows across N panels."""

from dataclasses import dataclass, replace

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.ir.graph_ir import _packed_weight, _pages, Tensor
from opennpu.isa.commands import (
    activation_rows, broadcast_bias, dma_rows, dma_transfer, layernorm_rows,
    paired_projection,
)
from opennpu.lowering.matmul import align
from opennpu.ir.storage import DDRValue
from opennpu.scheduler.weight_route import choose_weight_route


@dataclass(frozen=True)
class RowNormalization:
    """FP32 LayerNorm, optional FP32 modulation, then BF16 rounding."""

    gamma: DDRValue
    beta: DDRValue
    epsilon_bits: int
    modulation: tuple[DDRValue, DDRValue] | None = None

    def layout(self, start, width, tile, capacity):
        vectors = (self.gamma, self.beta, *(self.modulation or ()))
        pitch = width * 4
        coeffs = tuple(start + i*pitch for i in range(len(vectors)))
        source = start + len(vectors)*pitch
        for rows in range(tile, 0, -8):
            tmp = source + rows*pitch
            if tmp + (rows*pitch if self.modulation else 0) <= capacity:
                return rows, tuple(zip(vectors, coeffs, strict=True)), source, tmp
        return None

    def commands(self, layout, target, x, *, group, first, count, width):
        step, coeffs, source, tmp = layout
        pitch = width*4
        tag = f'norm.{group}'
        gamma, beta, *modulation = (offset for _, offset in coeffs)
        for i, (tensor, offset) in enumerate(coeffs):
            yield dma_transfer(f'{tag}.coeff.{i}', group=group, sram=offset,
                               ddr=tensor.address, size=pitch)
        for offset in range(0, count, step):
            part = f'{tag}.{offset}'
            rows = min(count-offset, step)
            output = offset*width*2
            yield dma_rows(part+'.input', group=group, sram=source,
                           ddr=x.address+(first+offset)*x.pitch, rows=rows,
                           row_bytes=pitch, sram_pitch=pitch, ddr_pitch=x.pitch)
            yield layernorm_rows(part+'.ln', group=group, rows=rows, length=width,
                                 x=source, gamma=gamma, beta=beta, y=tmp if modulation else output,
                                 x_stride=pitch, y_stride=pitch if modulation else 2*width,
                                 epsilon_bits=self.epsilon_bits, bf16=not modulation,
                                 max_length=target.max_norm_width)
            if modulation:
                scale, shift = modulation
                yield broadcast_bias(part+'.scale', group=group, rows=rows, columns=width,
                                     a=tmp, bias=scale, c=source, a_stride=pitch, c_stride=pitch,
                                     bf16=False, multiply=True)
                yield broadcast_bias(part+'.shift', group=group, rows=rows, columns=width,
                                     a=source, bias=shift, c=output, a_stride=pitch, c_stride=2*width,
                                     bf16=True)


def lower_gated_panel_stream(storage, target, x, output, *, k, n, up, gate, dpb1=False):
    """Keep both parts of the input resident and ping-pong paired weights."""
    m = x.rows
    if not (16 <= m <= 256 and m % 8 == 0 and 0 < k <= target.max_k and k % 32 == 0
            and n > 0 and n % 16 == 0 and x.row_bytes == 2*k and len(up) == len(gate) == 2*k*n):
        return ()
    limit = CAPACITY['W0']//(64*k)
    if not 0 < limit < n//16:
        return ()
    panels = (n//16+limit-1)//limit
    step = 16*((n//16+panels-1)//panels)
    half = ((m+15)//16)*8
    stride = step*4
    size = half*stride
    if half*step > 12288 or half*2*k+3*size+half*step*2 > CAPACITY['X0']:
        return ()
    base = half*2*k
    groups = (('X0',0,half), ('X1',half,m-half))
    commands = [dma_rows('input.'+group,group=group,sram=0,ddr=x.address+row*x.pitch,
                         rows=count,row_bytes=x.row_bytes,sram_pitch=x.row_bytes,ddr_pitch=x.pitch)
                for group,row,count in groups]
    loads = []
    for i,col in enumerate(range(0,n,step)):
        width = min(step,n-col)
        wgroup = f'W{i%2}'
        pair = []
        for j,operand in enumerate((gate,up)):
            raw = _packed_weight(Tensor('panel',(width,k),'bf16'),operand[2*col*k:2*(col+width)*k])
            route = choose_weight_route(raw,read_beats_per_cycle=1,dpb1_enabled=dpb1,hp0_enabled=target.hp0)
            address = storage.place(route.payload)
            name = f'weight.{i}.{j}'
            cmd = route.command(name,group=wgroup,sram=j*len(raw),ddr=address,expanded_bytes=len(raw))
            pair.append(cmd)
        loads.append(pair)
    commands.extend(loads[0])
    for i,col in enumerate(range(0,n,step)):
        width = min(step,n-col)
        wgroup = f'W{i%2}'
        if i+1 < len(loads):
            commands.extend(loads[i+1])
        for group,_,count in groups:
            commands.append(paired_projection(f'{i}.{group}.gate',m=count,n=width,k=k,
                            a_group=group,b_group=wgroup,c_group=group,a=0,b=0,c=base,
                            c_stride=stride,max_k=target.max_k))
        for group,row,count in groups:
            tag = f'{i}.{group}'
            commands.extend((
                activation_rows(tag+'.gelu',group=group,rows=count,length=width,x=base,y=base+size,
                                x_stride=stride,y_stride=stride,mode=2,bf16=False),
                paired_projection(tag+'.up',m=count,n=width,k=k,a_group=group,b_group=wgroup,
                                  c_group=group,a=0,b=width*2*k,c=base+2*size,c_stride=stride,
                                  max_k=target.max_k),
                broadcast_bias(tag+'.mul',group=group,rows=count,columns=width,a=base+size,
                               bias=base+2*size,c=base+3*size,a_stride=stride,b_stride=stride,
                               c_stride=step*2,bf16=True,multiply=True),
                dma_rows(tag+'.store',group=group,sram=base+3*size,
                         ddr=output.address+row*output.pitch+2*col,rows=count,row_bytes=2*width,
                         sram_pitch=step*2,ddr_pitch=output.pitch,store=True),
            ))
    return tuple(_pages(commands,256))


def lower_small_m_panel_stream(storage, target, x, output, *, k, n, weights, dpb1=False,
                              read_beats_per_cycle=1, page_limit=256):
    """Keep a short activation in X0 and stream disjoint output slots in X1."""
    m = x.rows
    if not (0 < m <= 8 and 0 < k <= target.max_k and k % 32 == 0 and n > 0
            and n % 16 == 0 and x.row_bytes == 2*k and len(weights) == 2*k*n):
        return ()
    step = CAPACITY['W0']//(32*k)*16
    if step >= n:
        return ()
    height = align(m, 8)
    slot = align(height*step*4, 64)
    if 2*slot > CAPACITY['X1']:
        return ()
    commands = []
    if height != m:
        commands.append(dma_transfer('fill_tail', group='X0', sram=m*2*k,
                                     ddr=storage.place(bytes((height-m)*2*k)), size=(height-m)*2*k))
    commands.append(dma_rows('input', group='X0', sram=0, ddr=x.address, rows=m,
                             row_bytes=2*k, sram_pitch=2*k, ddr_pitch=x.pitch))
    weights_dma, projections, stores = [], [], []
    for i,col in enumerate(range(0,n,step)):
        width = min(step,n-col)
        raw = _packed_weight(Tensor('panel',(width,k),'bf16'),weights[2*col*k:2*(col+width)*k])
        route = choose_weight_route(raw,read_beats_per_cycle=read_beats_per_cycle,
                                    dpb1_enabled=dpb1,hp0_enabled=target.hp0)
        address, group = storage.place(route.payload), f'W{i%2}'
        weight = route.command(f'weight.{i}',group=group,sram=0,ddr=address,expanded_bytes=len(raw))
        weights_dma.append(weight)
        result = (i%2)*slot
        projections.append(paired_projection(f'panel.{i}',m=height,n=width,k=k,
                           a_group='X0',b_group=group,c_group='X1',a=0,b=0,c=result,
                           c_stride=4*width,max_k=target.max_k))
        stores.append(dma_rows(f'output.{i}',group='X1',sram=result,ddr=output.address+4*col,
                      rows=m,row_bytes=4*width,sram_pitch=4*width,ddr_pitch=output.pitch,store=True))
    commands.append(weights_dma[0])
    for i, projection in enumerate(projections):
        commands.append(projection)
        if i+1 < len(weights_dma):
            commands.append(weights_dma[i+1])
        if i:
            commands.append(stores[i-1])
    commands.append(stores[-1])
    return tuple(_pages(commands,page_limit))


def band_layout(k, panel, *, residual, bias, scale, gelu=False):
    """Reserve one band and two disjoint epilogue temporaries per X group."""
    # Frozen CORE5 `activation_rows` enforces `rows * length <= 12288`; keep `12288` when `gelu=True`
    # so `ELTWISE + ACT` and `W8A8_DEQUANT + ADD + GELU` fuse 1:1, and lift to `24576` when `gelu=False`.
    elem_cap = 12288 if gelu else 24576
    tile = min(32, (elem_cap // panel) // 8 * 8)
    if tile < 8:
        return None
    # Reserve panel-wide residuals so both X slots can be primed before PE.
    width = panel * 4
    fixed = 2 * tile * width + 2 * width
    rows = min(128, ((CAPACITY['X0'] - fixed) // (2*k + (width if residual else 0))) // 8 * 8)
    if rows < 8:
        return None
    tile = min(tile, rows)
    start = rows*2*k
    skip = start
    start += rows*width if residual else 0
    bias_at = start
    start += width if bias else 0
    scale_at = start
    start += width if scale else 0
    scratch = tuple(start+i*tile*width for i in range(2))
    return rows, tile, skip, bias_at, scale_at, scratch


def lower_dense_band(storage, target, x, output, *, k, n, weights, bias=None, residual=None,
                     scale=None, gelu=False, bf16=False, dpb1=False, prefetch_after_first_pe=False,
                     normalization=None, resident_tail=None, balance_bands=False, prior_weight_waves=None,
                     read_beats_per_cycle=1):
    """Return pages when activation residency reduces estimated external bytes.

    The caller only adopts a nonempty page sequence. Unsupported or
    unprofitable geometry leaves the image untouched. No arithmetic is reassociated, including the long K reduction.
    """
    m = x.rows
    if k <= 0:
        return None
    step = min(n, CAPACITY['W0']//(32*k)*16)
    # Wave 14 Route-A: Align multi-panel step to 32 columns when `n % 32 == 0` so WP486 INT8
    # (`TN=32`) never emits odd-16 BF16 split tails (e.g. `336 -> 320` on `k=768`, zero split tails!).
    if step < n and (n % 32) == 0 and step >= 32 and (step % 32) == 16:
        step -= 16
    if (not 0 < k <= target.max_k or k % 32 or n % 16 or step >= n or m % 8
            or x.row_bytes != k*(4 if normalization else 2) or len(weights) != k*n*2):
        return None
    layout = band_layout(k,step,residual=residual is not None,bias=bias is not None,
                         scale=scale is not None,gelu=gelu)
    if layout is None:
        return None
    band,tile,skip,bias_at,scale_at,scratch = layout
    split = n
    scratch_end = scratch[-1]+tile*step*4
    if resident_tail is not None:
        split = output.row_bytes//2
        if (not bf16 or gelu or any(v is not None for v in (bias,residual,scale))
                or not 0 < split < n or split % 16 or resident_tail.rows != m
                or resident_tail.row_bytes != 2*(n-split)
                or scratch_end > resident_tail.lease_base):
            return None
    norm_layout = None
    if normalization is not None:
        if k > target.max_norm_width:
            return None
        for value in (normalization.gamma, normalization.beta, *(normalization.modulation or ())):
            storage.require(value, 1, 4*k)
        # LayerNorm operates on the full input band `(band, k)` independent of output-panel `tile`;
        # allow up to `min(64, band)` rows per LN launch (cuts fragmented `r=16` LN launches by up to 4x!).
        norm_layout = normalization.layout(align(scratch_end, 64), k, min(64, band),
                                           CAPACITY['X0'] if resident_tail is None else resident_tail.lease_base)
        if norm_layout is None:
            return None
    batches = (m+2*band-1)//(2*band)
    ranges = [(col,min(step,end-col)) for first,end in ((0,split),(split,n))
              for col in range(first,end,step)]
    panels = len(ranges)
    # Raw upper-bound traffic screen. Require at least 2% net bytes saved;
    # simulation compares cycle and handshake changes independently.
    weight_bytes, act_bytes = 2*k*n, 2*k*m
    prior_bytes = (weight_bytes+panels*act_bytes if prior_weight_waves is None
                   else prior_weight_waves*weight_bytes+act_bytes)
    if 100*(batches*weight_bytes+act_bytes) >= 98*prior_bytes:
        return None
    table = []
    for col,width in ranges:
        raw = _packed_weight(Tensor('panel',(width,k),'bf16'),weights[2*col*k:2*(col+width)*k])
        route = choose_weight_route(raw, read_beats_per_cycle=read_beats_per_cycle,
                                    dpb1_enabled=dpb1, hp0_enabled=target.hp0)
        table.append((col,width,len(raw),storage.place(route.payload),route))

    el = 2 if bf16 else 4
    ps = step*4
    for batch in range(batches):
        start = batch*2*band
        count = min(m-start,2*band)
        first = min(count,band)
        if balance_bands and count > 8:
            first = min(band,align((count+1)//2,8))
        sites = (('X0',start,first),)
        if count > first:
            sites += (('X1',start+first,count-first),)

        def load(i):
            _,_,size,ddr,route = table[i]
            group,name = f'W{i%2}',f'weight.{i}'
            return route.command(name,group=group,sram=0,ddr=ddr,expanded_bytes=size)

        commands = [load(0)]
        for group,row,count in sites:
            if norm_layout is not None:
                commands.extend(normalization.commands(norm_layout, target, x, group=group,
                                                       first=row, count=count, width=k))
            else:
                commands.append(dma_rows(f'input.{group}',group=group,sram=0,ddr=x.address+row*x.pitch,
                                rows=count,row_bytes=x.row_bytes,sram_pitch=x.row_bytes,ddr_pitch=x.pitch))
        for i,(col,width,_,_,_) in enumerate(table):
            for group,row,count in sites:
                tag = f'{i}.{group}'
                if residual is not None:
                    commands.append(dma_rows(tag+'.residual',group=group,sram=skip,
                                    ddr=residual.address+row*residual.pitch+4*col,
                                    rows=count,row_bytes=4*width,sram_pitch=ps,ddr_pitch=residual.pitch))
                for kind, ref, at in (('bias', bias, bias_at), ('scale', scale, scale_at)):
                    if ref is not None:
                        commands.append(dma_transfer(tag+'.'+kind,group=group,sram=at,
                                        ddr=ref.address+4*col,size=4*width))
            pending_weight = load(i+1) if i+1 < len(table) else None
            defer = prefetch_after_first_pe and len(sites) == 2 and (bias is not None or gelu or
                                                                   scale is not None or residual is not None)
            if pending_weight is not None and not defer:
                commands.append(pending_weight)
                pending_weight = None
            for offset in range(0,band,tile):
                for group,row,count in sites:
                    height = min(count-offset,tile)
                    if height <= 0:
                        continue
                    tag = f'{i}.{group}.{offset}'
                    stages = []
                    if bias is not None:
                        stages.append(('bias',bias_at,0,False))
                    if gelu:
                        stages.append(('gelu',None,0,False))
                    if scale is not None:
                        stages.append(('scale',scale_at,0,True))
                    if residual is not None:
                        stages.append(('skip',skip+offset*ps,ps,False))
                    resident = resident_tail if col >= split else None
                    c_group, c, c_pitch = group,scratch[0],el*step if not stages else ps
                    if resident is not None:
                        c_group, c_pitch = resident.group,resident.pitch
                        c = resident.address+(row+offset)*c_pitch+el*(col-split)
                    commands.append(paired_projection(tag+'.pe',m=height,n=width,k=k,
                        a_group=group,b_group=f'W{i%2}',c_group=c_group,a=offset*2*k,b=0,c=c,
                        c_stride=c_pitch,bf16=bf16 and not stages,max_k=target.max_k))
                    if pending_weight is not None:
                        commands.append(replace(pending_weight, after=(tag+'.pe',)))
                        pending_weight = None
                    current = scratch[0]
                    for index,(kind,at,b_pitch,multiply) in enumerate(stages):
                        result = scratch[(index+1)%2]
                        is_bf16 = bf16 and index == len(stages)-1
                        out_pitch = (2 if is_bf16 else 4)*step
                        if kind == 'gelu':
                            cmd = activation_rows(tag+'.gelu',group=group,rows=height,length=width,
                                x=current,y=result,x_stride=ps,y_stride=out_pitch,mode=2,bf16=is_bf16)
                        else:
                            cmd = broadcast_bias(tag+'.'+kind,group=group,rows=height,columns=width,
                                a=current,bias=at,c=result,a_stride=ps,b_stride=b_pitch,c_stride=out_pitch,
                                bf16=is_bf16,multiply=multiply)
                        commands.append(cmd)
                        current = result
                    if resident is None:
                        commands.append(dma_rows(tag+'.store',group=group,sram=current,
                            ddr=output.address+(row+offset)*output.pitch+el*col,rows=height,row_bytes=el*width,
                            sram_pitch=el*step,ddr_pitch=output.pitch,store=True))
        yield from _pages(commands,256)
