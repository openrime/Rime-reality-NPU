"""Keep BF16 activations resident across the two panels of a SwiGLU projection."""

from dataclasses import dataclass

from opennpu.scheduler.bank_placement import fit_phase, phase_delta, phase_preferences
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.ir.graph_ir import (
    ADD_PROFILE, CAST_PROFILE, MATMUL_PROFILE, SWIGLU_PROFILE, Program, Tensor, _packed_weight, _pages,
)
from opennpu.ir.storage import DDRValue
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer, paired_projection, swiglu_rows
from opennpu.scheduler.weight_route import choose_weight_route


@dataclass(frozen=True)
class GateBand:
    source: str
    weights: tuple[str, str]
    biases: tuple[str | None, str | None]
    end: int
    rows: int
    depth: int
    width: int
    band_rows: int
    panel_width: int


def match(ops, start, stop, values, uses, weight_names, *, target, tile_rows, share_weight_panels):
    """Match two simultaneous BF16 projection branches with private intermediates."""
    index = start
    branches = []
    for _ in range(2):
        if index >= stop:
            return None
        project = ops[index]
        if (project.kind != 'matmul' or project.profile != MATMUL_PROFILE
                or len(project.inputs) != 2 or project.inputs[1] not in weight_names
                or project.inputs[0] in weight_names
                or project.output.dtype != 'fp32'):
            return None
        index += 1
        src = project.output.name
        bias = None
        if index < stop and ops[index].kind == 'add':
            add = ops[index]
            if (len(add.inputs) != 2 or add.inputs[0] != src or add.profile != ADD_PROFILE
                    or add.output.shape != project.output.shape or add.output.dtype != 'fp32'
                    or values[add.inputs[1]].shape != (1, project.output.shape[-1])
                    or values[add.inputs[1]].dtype not in ('fp32', 'bf16')):
                return None
            bias = add.inputs[1]
            src = add.output.name
            index += 1
        if index >= stop:
            return None
        cast = ops[index]
        if (cast.kind != 'cast' or cast.profile != CAST_PROFILE or cast.inputs != (src,)
                or cast.output.shape != project.output.shape or cast.output.dtype != 'bf16'):
            return None
        index += 1
        branches.append((project, bias, cast))
    if index >= stop:
        return None
    join = ops[index]
    if (join.kind != 'swiglu' or join.profile != SWIGLU_PROFILE or join.output.dtype != 'bf16'
            or len(join.inputs) != 2 or set(join.inputs) != {b[2].output.name for b in branches}
            or any(uses[op.output.name] != 1 for op in ops[start:index])):
        return None
    by_output = {b[2].output.name: b for b in branches}
    ordered = tuple(by_output[name] for name in join.inputs)
    gate, up = (b[0] for b in ordered)
    source = gate.inputs[0]
    x = values[source]
    if (up.inputs[0] != source or x.dtype != 'bf16' or len(x.shape) != 2
            or len(join.output.shape) != 2 or any(b[2].output.shape != join.output.shape for b in ordered)):
        return None
    rows, depth = x.shape
    m, width = join.output.shape
    if (m != rows or rows % 8 or rows < 16 or depth % 32 or depth > target.max_k
            or width % 16 or width > 65535 or any(values[p.inputs[1]].dtype != 'bf16'
            or values[p.inputs[1]].shape != (width, depth) for p in (gate, up))):
        return None
    # One complete panel per W bank. Align tiles to PE's sixteen columns.
    # Keeping one FP32 and three BF16 planes in X also leaves room for
    # both immutable bias vectors and the input rows.
    panel = min(width, CAPACITY['W0'] // (32 * depth) * 16, 256)
    if not panel or panel == width:
        return None
    band_limit = (CAPACITY['X0'] - 8 * panel) // (2 * depth + 10 * panel)
    band_rows = min((rows + 15) // 16 * 8, band_limit // 8 * 8)
    if band_rows <= tile_rows:
        return None
    prior_wave = tile_rows * (2 if share_weight_panels else 1)
    new_waves = (rows + 2 * band_rows - 1) // (2 * band_rows)
    old_waves = (rows + prior_wave - 1) // prior_wave
    if 2 * new_waves >= old_waves:
        return None
    return GateBand(source, (gate.inputs[1], up.inputs[1]), tuple(b[1] for b in ordered),
                    index + 1, rows, depth, width, band_rows, panel)


def lower(storage, op, band, values, live, *, target, dpb1_enabled, comp_bank_placement=False,
          read_beats_per_cycle=1):
    inputs = [live[name] for name in band.weights]
    k, n, panel = band.depth, band.width, band.panel_width
    if any(not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != 2 * k * n
           for blob in inputs):
        return None
    saved = len(storage.image)
    x = live[band.source]
    if not isinstance(x, DDRValue):
        if not isinstance(x, (bytes, bytearray, memoryview)) or len(x) != 2 * band.rows * k:
            return None
        x = DDRValue(storage, storage.place(x), band.rows, 2 * k, 2 * k)
    storage.require(x, band.rows, 2 * k)
    biases = []
    bias_bytes = []
    for name in band.biases:
        if name is None:
            item = None
            bias_bytes.append(0)
        else:
            item = live[name]
            el = 2 if values[name].dtype == 'bf16' else 4
            if not isinstance(item, DDRValue):
                if not isinstance(item, (bytes, bytearray, memoryview)) or len(item) != el * n:
                    del storage.image[saved:]
                    return None
                item = DDRValue(storage, storage.place(item), 1, el * n, el * n)
            storage.require(item, 1, el * n)
            bias_bytes.append(el)
        biases.append(item)
    out = storage.allocate(band.rows, op.output.row_bytes)
    fp32 = 2 * k * band.band_rows
    gate = fp32 + 4 * panel * band.band_rows
    up = gate + 2 * panel * band.band_rows
    result = up + 2 * panel * band.band_rows
    bias = result + 2 * panel * band.band_rows
    if comp_bank_placement and bias + 8 * panel + 16 <= CAPACITY['X0']:
        delta = phase_delta(2, 2, panel)
        up = fit_phase(up, 2 * panel * band.band_rows, result + 16,
                       16, [phase_preferences(gate, delta)])
        result = up + 2 * panel * band.band_rows
        bias = result + 2 * panel * band.band_rows
    step = panel * 2
    routed = []
    for first in range(0, n, panel):
        width = min(panel, n - first)
        weights = []
        for raw in inputs:
            data = _packed_weight(Tensor('panel', (width, k), 'bf16'), raw[2 * first * k:2 * (first + width) * k])
            route = choose_weight_route(data, read_beats_per_cycle=read_beats_per_cycle, dpb1_enabled=dpb1_enabled,
                                        hp0_enabled=target.hp0)
            weights.append((route, storage.place(route.payload), len(data)))
        routed.append((first, width, weights))

    pages = []
    for wave in range(0, band.rows, 2 * band.band_rows):
        groups = [(f'X{i}', row, min(band.band_rows, band.rows - row))
                  for i, row in enumerate((wave, wave + band.band_rows)) if row < band.rows]
        commands = [dma_rows(f'input.{group}', group=group, sram=0,
                             ddr=x.address + row * x.pitch, rows=count, row_bytes=2 * k,
                             sram_pitch=2 * k, ddr_pitch=x.pitch)
                    for group, row, count in groups]
        for first, width, weights in routed:
            for group, _, _ in groups:
                for index, (tensor, el) in enumerate(zip(biases, bias_bytes, strict=True)):
                    if tensor is None:
                        continue
                    commands.append(dma_transfer(f'{first}.{group}.bias{index}', group=group,
                                     sram=bias + index * 4 * panel, ddr=tensor.address + first * el,
                                     size=width * el))
            for index, (route, addr, size) in enumerate(weights):
                wgroup = f'W{index}'
                prefix = f'{first}.{wgroup}'
                commands.append(route.command(prefix + '.load', group=wgroup, sram=0,
                                               ddr=addr, expanded_bytes=size))
                for group, row, count in groups:
                    tag = f'{prefix}.{group}'
                    narrowed = up if index else gate
                    has_bias = biases[index] is not None
                    commands.append(paired_projection(tag + '.pe', m=count, n=width, k=k,
                        a_group=group, b_group=wgroup, c_group=group, a=0, b=0,
                        c=fp32 if has_bias else narrowed, c_stride=2 * step if has_bias else step,
                        max_k=target.max_k, bf16=not has_bias))
                    if has_bias:
                        commands.append(broadcast_bias(tag + '.bias', group=group, rows=count,
                            columns=width, a=fp32, bias=bias + index * 4 * panel,
                            c=narrowed, a_stride=2 * step, c_stride=step, bf16=True,
                            b_bf16=bias_bytes[index] == 2))
                    if index == 1:
                        commands.append(swiglu_rows(tag + '.swiglu', group=group, rows=count,
                            columns=width, gate=gate, up=up, output=result, gate_stride=step,
                            up_stride=step, output_stride=step, input_bf16=True))
                        commands.append(dma_rows(tag + '.store', group=group, sram=result,
                            ddr=out.address + row * out.pitch + 2 * first, rows=count,
                            row_bytes=2 * width, sram_pitch=step, ddr_pitch=out.pitch, store=True))
        pages.extend(_pages(commands, 256))
    loads = [command for page in pages for command in page
             if command.payload[0] == 4 and command.writes[0].space.startswith('W')]
    routes = {}
    for command in loads:
        flags = command.payload[1]
        mode = 'dpb1' if flags & 4 else 'hp0' if flags & 8 else 'grouped_raw'
        routes[mode] = routes.get(mode, 0) + 1
    wire = sum(c.payload[5] if c.payload[1] & 4 else c.payload[4] for c in loads)
    return Program(storage.image, tuple(pages), out.address, band.rows * out.row_bytes,
                   band.band_rows, bias + 8 * panel, 0, wire, 'streamed', routes, 0, out)
