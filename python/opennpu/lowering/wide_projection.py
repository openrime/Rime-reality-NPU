"""Keep complete BF16 activation row bands live across output panels."""

from dataclasses import dataclass

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.ir.graph_ir import CAST_PROFILE, MATMUL_PROFILE, Program, Tensor, _packed_weight, _pages
from opennpu.ir.storage import DDRValue
from opennpu.isa.commands import dma_rows, paired_projection
from opennpu.scheduler.weight_route import choose_weight_route


@dataclass(frozen=True)
class WideProjection:
    rows: int
    depth: int
    width: int
    panel: int
    band: int


def match(project, cast, values, uses, weight_names, *, target, tile_rows, share_weight_panels):
    if (project.kind != 'matmul' or project.profile != MATMUL_PROFILE or len(project.inputs) != 2
            or project.inputs[0] in weight_names or project.inputs[1] not in weight_names
            or cast.kind != 'cast' or cast.profile != CAST_PROFILE
            or cast.inputs != (project.output.name,) or uses[project.output.name] != 1):
        return None
    source, weight = (values[name] for name in project.inputs)
    if (any(len(value.shape) != 2 for value in (source, weight, cast.output, project.output))
            or source.dtype != 'bf16' or weight.dtype != 'bf16'
            or project.output.dtype != 'fp32' or cast.output.dtype != 'bf16'):
        return None
    rows, depth = source.shape
    width, weight_depth = weight.shape
    if (min(rows, depth, width) <= 0 or depth != weight_depth or depth % 32 or depth > target.max_k
            or project.output.shape != (rows, width) or cast.output.shape != (rows, width)
            or rows % 8 or width % 16 or width > 65535):
        return None
    panel = CAPACITY['W0'] // (32 * depth) * 16
    if width % 32 == 0 and panel >= 32 and panel % 32 == 16:
        panel -= 16
    if not 0 < panel < width:
        return None
    # Keep one dense output per branch so DMA can drain complete rows.
    band = min((rows + 15) // 16, CAPACITY['X0'] // (16 * (depth + width))) * 8
    if not band or (share_weight_panels and band <= tile_rows):
        return None
    wave = tile_rows * (2 if share_weight_panels else 1)
    old_waves = (rows + wave - 1) // wave
    new_waves = (rows + 2 * band - 1) // (2 * band)
    weight_bytes, input_bytes = width * depth * 2, rows * depth * 2
    if (old_waves - new_waves) * weight_bytes <= input_bytes * 2:
        return None
    return WideProjection(rows, depth, width, panel, band)


def lower(storage, projections, match, live, *, target, dpb1_enabled, read_beats_per_cycle=1):
    rows, depth, width, panel, band = (match.rows, match.depth, match.width, match.panel, match.band)
    x = live[projections[0][0].inputs[0]]
    weight_blobs = [live[project.inputs[1]] for project, _ in projections]
    if any(not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != width * depth * 2
           for blob in weight_blobs):
        return None
    pitch = depth * 2
    if not isinstance(x, DDRValue):
        if not isinstance(x, (bytes, bytearray, memoryview)) or len(x) != rows * pitch:
            return None
        x = DDRValue(storage, storage.place(x), rows, pitch, pitch)
    storage.require(x, rows, pitch)
    outputs = {result.name: storage.allocate(rows, result.row_bytes) for _, result in projections}
    weights_by_panel = []
    for weights, (_, result) in zip(weight_blobs, projections, strict=True):
        for first in range(0, width, panel):
            columns = min(panel, width - first)
            raw = _packed_weight(Tensor('panel', (columns, depth), 'bf16'),
                                 weights[2 * first * depth:2 * (first + columns) * depth])
            route = choose_weight_route(raw, read_beats_per_cycle=read_beats_per_cycle, dpb1_enabled=dpb1_enabled,
                                        hp0_enabled=target.hp0)
            weights_by_panel.append((outputs[result.name], first, columns, len(raw), route,
                                     storage.place(route.payload)))
    base = band * pitch
    pages, wire, routes = [], 0, {}
    for wave in range(0, rows, 2 * band):
        sites = [(f'X{i}', start, min(band, rows - start))
                 for i, start in enumerate((wave, wave + band)) if start < rows]
        commands = [dma_rows(f'input.{group}', group=group, sram=0, ddr=x.address + start * x.pitch,
                             rows=count, row_bytes=pitch, sram_pitch=pitch, ddr_pitch=x.pitch)
                    for group, start, count in sites]
        loads, panel_commands, stores = [], [], {}
        for i, (out, first, columns, expanded, route, address) in enumerate(weights_by_panel):
            wgroup = f'W{i % 2}'
            cmd = route.command(f'weight.{i}', group=wgroup, sram=0, ddr=address, expanded_bytes=expanded)
            loads.append(cmd)
            flags = cmd.payload[1]
            mode = 'dpb1' if flags & 4 else 'hp0' if flags & 8 else 'grouped_raw'
            wire += cmd.payload[5] if flags & 4 else cmd.payload[4]
            routes[mode] = routes.get(mode, 0) + 1
            panel_commands.append([paired_projection(f'panel.{i}.{group}', m=count, n=columns, k=depth,
                                     a_group=group, b_group=wgroup, c_group=group, a=0, b=0,
                                     c=base + first * 2, c_stride=out.row_bytes, bf16=True,
                                     max_k=target.max_k)
                                     for group, _, count in sites])
            if first + columns == width:
                stores[i] = [dma_rows(f'store.{i}.{group}', group=group, sram=base,
                                     ddr=out.address + start * out.pitch, rows=count,
                                     row_bytes=out.row_bytes, sram_pitch=out.row_bytes,
                                     ddr_pitch=out.pitch, store=True)
                             for group, start, count in sites]
        commands.append(loads[0])
        for i, group_commands in enumerate(panel_commands):
            commands.extend(group_commands)
            if i + 1 < len(loads):
                commands.append(loads[i + 1])
            commands.extend(stores.get(i, ()))
        pages.extend(_pages(commands, 256))
    out = outputs[projections[-1][1].name]
    return Program(storage.image, tuple(pages), out.address, rows * out.row_bytes,
                   band, base + band * width * 2, 0, wire, 'streamed', routes, 0, out,
                   region_outputs=tuple(outputs.items()))
