"""Default Graph IR policy for the merged OpenNPU S2 grouped target."""

from dataclasses import replace

from opennpu.ir import graph_ir
from opennpu.ir.views import fuse_column_views
from opennpu.scheduler.geometry_order import choose_geometry_order, estimate, estimate_banked
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.scheduler.cross_page_prefetch import (
    CROSS_X_FROZEN_DMA_SERVICE, choose_cross_page_prefetch, cross_page_service_cost,
    repage_projection_continuations,
)
from opennpu.scheduler.tile_order import _evaluate


BUILD_MANIFEST_SHA256 = 'aebec8e3d5f2d38f3cd12f62675b3cfcaea02f91f0eb8293019928f2ae6e5db8'
CROSS_X_BUILD_MANIFEST_SHA256 = '1e0237f80cfefe5d05df2e6bbaaf81ea8ee1500759c97411cb3d4c0a7d0a0271'
QUALIFIED_BUILD_MANIFESTS = frozenset((BUILD_MANIFEST_SHA256, CROSS_X_BUILD_MANIFEST_SHA256))


TARGET = graph_ir.GroupedTarget(
    max_k=12288,
    max_norm_width=1152,
    ordered_softmax=True,
    max_attention_keys=1152,
    max_rmsnorm_width=4096,
    exact_newton_rmsnorm=True,
    max_online_attention_keys=2048,
    streaming_groupnorm=True,
    binary_softmax_tanh=True,
    gelu_erf_bf16=True,
    dense_transpose=True,
    indexed_embedding=True,
)


CROSS_X_TARGET = replace(TARGET, exact_softmax_scale=True)
_S2_TARGETS = (TARGET, CROSS_X_TARGET)


def _has_streamed_projection(graph, target):
    weights = {weight.name: weight for weight in graph.weights}
    for op in graph.ops:
        if (not isinstance(op, graph_ir.Op) or op.kind != 'matmul'
                or op.profile != graph_ir.MATMUL_PROFILE
                or len(op.inputs) != 2 or len(op.output.shape) != 2):
            continue
        weight = weights.get(op.inputs[1])
        rows, columns = op.output.shape
        if weight is None or weight.dtype != 'bf16' or len(weight.shape) != 2:
            continue
        width, depth = weight.shape
        if (all(type(n) is int for n in (rows, columns, width, depth))
                and rows > 128 and rows % 8 == 0 and 0 < width == columns <= 65535
                and width % 16 == 0 and 0 < depth <= target.max_k and depth % 32 == 0
                and 2 * width * depth > CAPACITY['W0']):
            return True
    return False


def _has_gated_projection(graph):
    producers = {op.output.name: op for op in graph.ops}
    weights = {weight.name for weight in graph.weights}

    def is_projected(tensor):
        cast = producers.get(tensor)
        if (not isinstance(cast, graph_ir.Op) or cast.kind != 'cast'
                or cast.profile != graph_ir.CAST_PROFILE or len(cast.inputs) != 1):
            return False
        source = producers.get(cast.inputs[0])
        if (isinstance(source, graph_ir.Op) and source.kind == 'add'
                and source.profile == graph_ir.ADD_PROFILE and len(source.inputs) == 2):
            source = producers.get(source.inputs[0])
        return (isinstance(source, graph_ir.Op) and source.kind == 'matmul'
                and source.profile == graph_ir.MATMUL_PROFILE and len(source.inputs) == 2
                and source.inputs[1] in weights)

    return any(isinstance(op, graph_ir.Op) and op.kind == 'swiglu'
               and op.profile == graph_ir.SWIGLU_PROFILE and len(op.inputs) == 2
               and all(is_projected(arg) for arg in op.inputs) for op in graph.ops)


def compile_options(graph, **overrides):
    """Use the frozen DDR service unless the caller supplies another rate."""
    options = dict(
        target=TARGET,
        joint_attention_heads=True,
        fuse_row_exports=True,
        share_weight_panels=True,
        panel_epilogues=True,
        compact_panel_intermediates=True,
        dpb1_enabled=True,
        mixed_row_issue_order=overrides.get('read_beats_per_cycle', 1) == 1,
    )
    if 'max_tile_rows' not in overrides and overrides.get('overlap', True):
        output = next((op.output for op in graph.ops if op.output.name == graph.output), None)
        if output and output.shape:
            rows = output.shape[0]
            # Try one pair of row tiles before streaming the same panels
            # through a second wave. Region layout still checks SRAM fit.
            if type(rows) is int and 64 < rows <= 128:
                weight_bytes = sum(w.shape[0] * w.row_bytes for w in graph.weights
                                   if w.dtype == 'bf16' and len(w.shape) == 2
                                   and all(type(n) is int and n > 0 for n in w.shape))
                if weight_bytes > CAPACITY['W0'] + CAPACITY['W1']:
                    options['max_tile_rows'] = 8 * ((rows + 15) // 16)
    if (overrides.get('target', TARGET) in _S2_TARGETS and overrides.get('overlap', True)
            and overrides.get('page_limit', 256) == 256
            and not graph.exports and overrides.get('resident_weight_group') is None
            and _has_streamed_projection(graph, TARGET)):
        gated = _has_gated_projection(graph)
        options.update(dense_projection_bands=True, gated_projection_bands=gated,
                       wide_bf16_projection_bands=True, comp_bank_placement=gated,
                       resident_rms_rope=any(isinstance(op, graph_ir.AdjacentRoPEOp)
                                             for op in graph.ops),
                       normalized_projection_fanout=True, normalized_projection_prefetch=True)
    return options | overrides


def _page_cost(pages, service=estimate_banked):
    total = 0
    for page in pages:
        costs = {command.name: service(command) for command in page}
        if any(cost is None for cost in costs.values()):
            return None
        total += _evaluate(page, costs)
    return total


def _choose_projection_rows(compile_ir, graph, bindings, options, overrides, program):
    # Each trial needs its own arena and freely chosen row geometry.
    if (options.get('target') not in _S2_TARGETS or options.get('storage') is not None
            or options.get('destination') is not None or options.get('resident_weight_group') is not None
            or 'max_tile_rows' in overrides or graph.exports or not options.get('overlap', True)
            or options.get('read_beats_per_cycle', 1) != 1 or not program.weight_load_bytes
            or len(program.pages) < 2
            or not any(len(tensor.shape) == 2 and tensor.shape[0] > 128 for tensor in graph.inputs)):
        return program
    base_cost = _page_cost(program.pages)
    if base_cost is None:
        return program

    # Charge the complete schedule so that saving weight reads cannot hide a
    # higher estimated cost in PE, COMP, or their dependencies.
    best = program
    best_score = (base_cost, program.weight_load_bytes)
    for rows in (48, 56, 64):
        try:
            alternate = compile_graph(graph, bindings, _compile_ir=compile_ir, **overrides, max_tile_rows=rows)
        except graph_ir.UnsupportedGraph:
            continue
        if alternate.weight_load_bytes >= program.weight_load_bytes or len(alternate.pages) > len(program.pages):
            continue
        cost = _page_cost(alternate.pages)
        if cost is None or 100 * cost > 98 * base_cost:
            continue
        score = (cost, alternate.weight_load_bytes)
        if score < best_score:
            best, best_score = alternate, score
    return best


def _order_streamed_projection(compile_ir, graph, bindings, options, program):
    # Compare the legacy geometry order to each layout before any mixed row
    # reorder. The mixed order already chosen by Graph IR competes on the
    # whole-program service estimate, without a second improvement threshold.
    cost = _page_cost(program.pages)
    plain_cost = _page_cost(program.pages, estimate)
    if cost is None or plain_cost is None:
        return program

    try:
        candidate = compile_ir(graph, bindings, **(options | {
            'max_tile_rows': 48,
            'comp_bank_placement': True,
            'mixed_row_issue_order': False,
        }))
    except graph_ir.UnsupportedGraph:
        return program
    if candidate.weight_load_bytes > program.weight_load_bytes:
        return program
    pages, order = choose_geometry_order(candidate.pages)
    if order is None or not order['selected'] or order['candidate'] > plain_cost:
        return program
    candidate_cost = _page_cost(pages)
    if candidate_cost is None or candidate_cost >= cost:
        return program
    candidate.output_value.arena.rewrite_page_order(pages)
    return replace(candidate, pages=pages)


def finalize_cross_page_prefetch(program, *, dma_service, legacy_cost=None):
    """Optionally reschedule a complete encoded Cross-X program in place."""
    if dma_service != CROSS_X_FROZEN_DMA_SERVICE:
        return program
    output = program.output_value
    arena = output.source.arena if isinstance(output, graph_ir.ScatteredRows) else output.arena
    if arena.image is not program.image or len(arena.locations) != len(program.pages):
        return program
    projection_pages = repage_projection_continuations(program.pages)
    pages, prefetch = choose_cross_page_prefetch(projection_pages, minimum_gain_percent=0)
    if prefetch is not None:
        before = prefetch['control_cycles']
        after = prefetch['candidate_cycles']
        # A small additional win can be part of a profitable whole-graph change.
        # Recompile the same inputs with the original target only for such ties.
        if 100 * after > 98 * before:
            if legacy_cost is not None:
                anchor = legacy_cost()
            elif projection_pages is not program.pages:
                anchor = _page_cost(program.pages, cross_page_service_cost)
            else:
                anchor = None
            if anchor is None or 100 * after > 98 * anchor:
                pages = projection_pages
    removed = frozenset()
    if program.concat_views:
        pages, removed = fuse_column_views(pages, program.concat_views)
    if pages is program.pages:
        return program
    arena.replace_encoded_pages(program.pages, pages, allow_shrink=bool(removed))
    return replace(program, pages=pages, concat_views=(),
                   region_outputs=tuple(item for item in program.region_outputs if item[0] not in removed))


def compile_graph(graph, bindings, *, _compile_ir=None, cross_page_dma_service=None, **overrides):
    compile_ir = graph_ir.compile_graph if _compile_ir is None else _compile_ir
    options = compile_options(graph, **overrides)
    program = compile_ir(graph, bindings, **options)
    # A second stripe width can change materialization and weight lifetimes.
    # Compare complete costs when the gated graph is compiled in its own
    # arena, so each candidate owns its image and allocations.
    if (options.get('gated_projection_bands') and options.get('comp_bank_placement')
            and options.get('target') in _S2_TARGETS and options.get('overlap', True)
            and options.get('read_beats_per_cycle', 1) == 1
            and options.get('page_limit', 256) == 256):
        cost = _page_cost(program.pages)
        if cost is not None:
            if ('max_tile_rows' not in overrides and options.get('max_tile_rows', 32) < 48
                    and options.get('storage') is None and options.get('destination') is None):
                try:
                    alternate = compile_ir(graph, bindings, **(options | {'max_tile_rows': 48}))
                except graph_ir.UnsupportedGraph:
                    alternate = None
                if alternate is not None and alternate.weight_load_bytes <= program.weight_load_bytes:
                    alternate_cost = _page_cost(alternate.pages)
                    if alternate_cost is not None and alternate_cost < cost:
                        program = alternate
            pages, diagnostics = choose_geometry_order(program.pages, banked_service=True)
            if diagnostics is not None and diagnostics['selected']:
                if options.get('storage') is None:
                    output = program.output_value
                    arena = output.source.arena if isinstance(output, graph_ir.ScatteredRows) else output.arena
                    arena.rewrite_page_order(pages)
                program = replace(program, pages=pages)
    elif (options.get('dense_projection_bands') and options.get('mixed_row_issue_order')
          and options.get('target') in _S2_TARGETS and options.get('overlap', True)
          and options.get('read_beats_per_cycle', 1) == 1
          and options.get('page_limit', 256) == 256
          and options.get('storage') is None and options.get('destination') is None
          and not {'comp_bank_placement', 'max_tile_rows', 'mixed_row_issue_order'} & overrides.keys()
          and not graph.exports and options.get('resident_weight_group') is None
          and _has_streamed_projection(graph, TARGET) and not _has_gated_projection(graph)):
        program = _order_streamed_projection(compile_ir, graph, bindings, options, program)
    program = _choose_projection_rows(compile_ir, graph, bindings, options, overrides, program)
    if (cross_page_dma_service == CROSS_X_FROZEN_DMA_SERVICE
            and options.get('target') in _S2_TARGETS and options.get('overlap', True)
            and options.get('read_beats_per_cycle', 1) == 1 and options.get('page_limit', 256) == 256
            and all(options.get(key) is None for key in ('storage', 'destination', 'resident_weight_group'))):
        legacy_cost = None
        if (options['target'].exact_softmax_scale and any(
                cmd.payload[0] == 15 and (cmd.payload[1] >> 3) & 7
                for page in program.pages for cmd in page)):
            def legacy_cost():
                try:
                    control = compile_graph(graph, bindings, _compile_ir=compile_ir,
                                            **(overrides | {'target': TARGET}))
                except graph_ir.UnsupportedGraph:
                    return None
                return _page_cost(control.pages, cross_page_service_cost)
        return finalize_cross_page_prefetch(program, dma_service=cross_page_dma_service,
                                           legacy_cost=legacy_cost)
    return program


def compile_onnx_graph(path, inputs, *, numeric_contract, **overrides):
    from opennpu.frontend.graph_onnx import import_onnx_graph

    graph, bindings = import_onnx_graph(path, inputs, numeric_contract=numeric_contract)
    return compile_graph(graph, bindings, **overrides)
