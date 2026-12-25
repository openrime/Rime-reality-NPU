"""Keep a normalized BF16 band in SRAM across independent dense projections."""

from dataclasses import dataclass
from itertools import accumulate

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.dense_band import RowNormalization
from opennpu.ir.graph_ir import (
    ADD_PROFILE, CAST_PROFILE, LAYERNORM_PROFILE, MATMUL_PROFILE,
    Graph, Program, Tensor, UnsupportedGraph, _packed_weight, _pages, legalize,
)
from opennpu.ir.storage import DDRValue
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer, paired_projection
from opennpu.lowering.matmul import align
from opennpu.scheduler.weight_route import choose_weight_route


@dataclass(frozen=True)
class Branch:
    output: Tensor
    weight: str
    bias: str | None


@dataclass(frozen=True)
class Fanout:
    branches: tuple[Branch, ...]
    end: int
    source: Tensor
    gamma: str
    beta: str
    epsilon_bits: int
    depth: int
    panel: int
    band: int
    compute_rows: int
    output_pitch: int


def match(ops, start, end, values, uses, weights, *, target, max_tile_rows):
    if start+4 > end:
        return None
    normalization, cast = ops[start:start+2]
    if (normalization.kind != 'layernorm' or normalization.profile != LAYERNORM_PROFILE
            or len(normalization.inputs) != 3 or uses[normalization.output.name] != 1
            or normalization.output.dtype != 'fp32'
            or cast.kind != 'cast' or cast.profile != CAST_PROFILE
            or cast.inputs != (normalization.output.name,) or cast.output.dtype != 'bf16'):
        return None
    source, gamma, beta = (values[name] for name in normalization.inputs)
    if (len(source.shape) != 2 or source.dtype != 'fp32'
            or normalization.output.shape != source.shape or cast.output.shape != source.shape):
        return None
    rows, depth = source.shape
    if (rows % 8 or depth % 32 or depth > min(target.max_k,target.max_norm_width)
            or any(t.dtype != 'fp32' or t.shape != (1,depth) for t in (gamma,beta))
            or not 0 < (normalization.epsilon_bits or 0) < 0x7f800000):
        return None
    panel = CAPACITY['W0']//(32*depth)*16
    branches = []
    position = start+2
    while position < end:
        project = ops[position]
        if (project.kind != 'matmul' or project.profile != MATMUL_PROFILE or len(project.inputs) != 2
                or project.inputs[0] != cast.output.name or project.inputs[1] not in weights
                or project.output.dtype != 'fp32' or uses[project.output.name] != 1):
            break
        weight = values[project.inputs[1]]
        if len(weight.shape) != 2:
            break
        width, weight_depth = weight.shape
        if (weight.dtype != 'bf16' or weight_depth != depth or not panel < width <= 65535
                or width % 16 or project.output.shape != (rows,width)):
            break
        position += 1
        bias = None
        if position < end and (bias_op := ops[position]).kind == 'add':
            if (bias_op.profile != ADD_PROFILE or len(bias_op.inputs) != 2
                    or bias_op.inputs[0] != project.output.name
                    or bias_op.output.shape != (rows,width) or bias_op.output.dtype != 'fp32'
                    or uses[bias_op.output.name] != 1 or bias_op.inputs[1] in weights):
                break
            coefficient = values[bias_op.inputs[1]]
            if coefficient.shape != (1,width) or coefficient.dtype != 'fp32':
                break
            bias = coefficient.name
            position += 1
        if position == end:
            break
        narrow = ops[position]
        if (narrow.kind != 'cast' or narrow.profile != CAST_PROFILE
                or narrow.inputs != ((bias_op.output.name if bias else project.output.name),)
                or narrow.output.shape != (rows,width) or narrow.output.dtype != 'bf16'):
            break
        branches.append(Branch(narrow.output,weight.name,bias))
        position += 1
    if len(branches) < 2 or len(branches) != uses[cast.output.name]:
        return None
    if panel >= 32 and panel % 32 == 16 and all(b.output.shape[1] % 32 == 0 for b in branches):
        panel -= 16

    region = ops[start:position]
    defined = {op.output.name for op in region}
    external = dict.fromkeys(name for op in region for name in op.inputs if name not in defined)
    branch_names = tuple(branch.output.name for branch in branches)
    graph = Graph(tuple(values[name] for name in external if name not in weights),
                  tuple(values[name] for name in external if name in weights),
                  region, branch_names[-1], branch_names[:-1])
    try:
        legalize(graph,target=target)
    except UnsupportedGraph:
        return None

    output_pitch = max(branch.output.row_bytes for branch in branches)
    band = min(128,align(rows//2,8))
    # The two scratch tiles allow PE and the bias stage to use different rows.
    scratch_pitch = 4*panel
    compute_rows = min(max_tile_rows,32)
    any_bias = any(branch.bias is not None for branch in branches)
    while compute_rows >= 8:
        norm_bytes = (compute_rows+2)*4*depth
        epilogue_bytes = band*output_pitch + (2*compute_rows+1)*scratch_pitch if any_bias else band*output_pitch
        if band*2*depth + max(norm_bytes,epilogue_bytes) <= CAPACITY['X0']:
            return Fanout(tuple(branches),position,source,gamma.name,beta.name,normalization.epsilon_bits,
                          depth,panel,band,compute_rows,output_pitch)
        compute_rows -= 8
    return None


def lower(storage, plan, live, *, target, dpb1_enabled, prefetch=False, read_beats_per_cycle=1):
    rows, depth = plan.source.shape
    weight_bytes = [live[branch.weight] for branch in plan.branches]
    if any(not isinstance(raw,(bytes,bytearray,memoryview)) or len(raw)!=depth*branch.output.row_bytes
           for raw,branch in zip(weight_bytes,plan.branches,strict=True)):
        return None

    external = {plan.source.name:(rows,4*depth),plan.gamma:(1,4*depth),plan.beta:(1,4*depth)}
    external.update({branch.bias:(1,2*branch.output.row_bytes) for branch in plan.branches if branch.bias})
    values = {}
    for name,(height,pitch) in external.items():
        value = live[name]
        if isinstance(value,DDRValue):
            values[name] = storage.require(value,height,pitch)
        elif not isinstance(value,(bytes,bytearray,memoryview)) or len(value)!=height*pitch:
            return None
    for name,(height,pitch) in external.items():
        if name not in values:
            values[name] = DDRValue(storage,storage.place(live[name]),height,pitch,pitch)
    normalization = RowNormalization(values[plan.gamma],values[plan.beta],plan.epsilon_bits)
    norm_start = 2*depth*plan.band
    norm_layout = normalization.layout(norm_start,depth,plan.compute_rows,CAPACITY['X0'])
    outputs = {branch.output.name:storage.allocate(rows,branch.output.row_bytes) for branch in plan.branches}
    panel_sets = []
    for branch,raw in zip(plan.branches,weight_bytes,strict=True):
        width = branch.output.shape[1]
        columns = [min(plan.panel,width-col) for col in range(0,width,plan.panel)]
        panels = []
        for col,count in zip(accumulate(columns,initial=0),columns):
            weight = _packed_weight(Tensor('panel',(count,depth),'bf16'),raw[2*col*depth:2*(col+count)*depth])
            route = choose_weight_route(weight,read_beats_per_cycle=read_beats_per_cycle,dpb1_enabled=dpb1_enabled,
                                        hp0_enabled=target.hp0)
            panels.append((col,count,len(weight),route,storage.place(route.payload)))
        panel_sets.append(tuple(panels))

    page_limit = 256
    scratch_pitch = 4*plan.panel
    scratch_start = norm_start + plan.band*plan.output_pitch
    all_x0_tiles = (plan.band + plan.compute_rows - 1) // plan.compute_rows
    first_branch = plan.branches[0]
    extra_slots = max(2, all_x0_tiles) if first_branch.bias else 2
    extra_bias_start = scratch_start + extra_slots*plan.compute_rows*scratch_pitch
    prefetch = prefetch and extra_bias_start+scratch_pitch <= CAPACITY['X0']
    bias_start = extra_bias_start if prefetch else scratch_start + 2*plan.compute_rows*scratch_pitch
    peak_x = norm_start + (plan.compute_rows+2)*4*depth
    peak_x = max(peak_x,bias_start+scratch_pitch if any(branch.bias for branch in plan.branches)
                 else scratch_start)
    pages, wire_bytes, routes = [], 0, {}
    for wave in range(0,rows,2*plan.band):
        first = min(plan.band,align(min(rows-wave,2*plan.band)//2,8))
        remaining = min(rows-wave,2*plan.band)-first
        sites = (('X0',wave,first),)
        if remaining:
            sites += (('X1',wave+first,remaining),)
        commands, deferred_norm = [], []
        for group,start,count in sites:
            initialization = normalization.commands(norm_layout,target,values[plan.source.name],
                                                     group=group,first=start,count=count,width=depth)
            (deferred_norm if prefetch and group=='X1' else commands).extend(initialization)
        panel_index = 0
        previous_stores = None
        for branch,panels in zip(plan.branches,panel_sets,strict=True):
            out = outputs[branch.output.name]
            for col,width,size,route,address in panels:
                warm_first_panel = bool(deferred_norm) and panel_index==0
                tag = f'projection.{panel_index}'
                weight_group = f'W{panel_index%2}'
                panel_index += 1
                weight_load = route.command(tag+'.weight',group=weight_group,sram=0,ddr=address,
                                            expanded_bytes=size)
                flags = weight_load.payload[1]
                mode = 'dpb1' if flags & 4 else 'hp0' if flags & 8 else 'grouped_raw'
                routes[mode] = routes.get(mode,0)+1
                wire_bytes += weight_load.payload[5] if flags & 4 else weight_load.payload[4]
                if prefetch and col==0 and previous_stores is not None:
                    commands.insert(previous_stores,weight_load)
                else:
                    commands.append(weight_load)

                def tile_commands(group, count, offset):
                    height = min(count-offset,plan.compute_rows)
                    prefix = f'{tag}.{group}.{offset}'
                    result_at = norm_start + offset*out.row_bytes + 2*col
                    slots = extra_slots if warm_first_panel and group=='X0' else 2
                    scratch = scratch_start + ((offset//plan.compute_rows)%slots)*plan.compute_rows*scratch_pitch
                    pe = paired_projection(prefix+'.pe',m=height,n=width,k=depth,
                        a_group=group,b_group=weight_group,c_group=group,a=2*offset*depth,b=0,
                        c=scratch if branch.bias else result_at,
                        c_stride=scratch_pitch if branch.bias else out.row_bytes,
                        bf16=not branch.bias,max_k=target.max_k)
                    if not branch.bias:
                        return pe,
                    return pe, broadcast_bias(prefix+'.bias',group=group,rows=height,columns=width,
                        a=scratch,bias=bias_start,c=result_at,a_stride=scratch_pitch,
                        c_stride=out.row_bytes,bf16=True)

                early_epilogues = []
                if warm_first_panel:
                    for offset in range(0,first,plan.compute_rows):
                        pe,*epilogue = tile_commands('X0',first,offset)
                        commands.append(pe)
                        early_epilogues.extend(epilogue)
                    commands.extend(deferred_norm)
                    deferred_norm.clear()
                if branch.bias:
                    for group,_,_ in sites:
                        commands.append(dma_transfer(f'{tag}.bias.{group}',group=group,sram=bias_start,
                                                     ddr=values[branch.bias].address+4*col,size=4*width))
                commands.extend(early_epilogues)
                for offset in range(0,plan.band,plan.compute_rows):
                    for group,_,count in sites:
                        if offset>=count or (warm_first_panel and group=='X0'):
                            continue
                        commands.extend(tile_commands(group,count,offset))
            previous_stores = len(commands)
            for group,start,count in sites:
                commands.append(dma_rows(f'store.{branch.output.name}.{group}',group=group,
                    sram=norm_start,ddr=out.address+start*out.pitch,rows=count,row_bytes=out.row_bytes,
                    sram_pitch=out.row_bytes,ddr_pitch=out.pitch,store=True))
        pages.extend(_pages(commands,page_limit))
    out = outputs[plan.branches[-1].output.name]
    return Program(storage.image,tuple(pages),out.address,rows*out.row_bytes,plan.band,peak_x,
                   0,wire_bytes,'streamed',routes,0,out,region_outputs=tuple(outputs.items()))
