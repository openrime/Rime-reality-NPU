"""Cut the imported SSA graph only at single-result boundaries.

Import once so constant expressions, aliases and frontend fusions stay intact.
No model identifiers, tensor values or saved images influence cut selection.
"""
from dataclasses import replace
from pathlib import Path
import math
import shutil
import tempfile

from opennpu import manifest as metadata
from opennpu.isa.profile import DEFAULT_PROFILE, SHELL_HZ, is_asic_profile
from opennpu.bundle import dump, verify_stage, unpack, make_plan, check_stage


def live_graph(graph):
    needed = set(graph.outputs)
    nodes = []
    for node in reversed(graph.nodes):
        if node.output in needed:
            nodes.append(node)
            needed.remove(node.output)
            needed.update(n for n in node.inputs if n)
    missing = needed - graph.inputs.keys() - graph.constants.keys()
    if missing or not nodes:
        raise ValueError(f'No executable topological graph or unbound tensors {sorted(missing)}')
    return nodes[::-1]


def candidates(nodes, start, stop, users):
    live = set()
    result = []
    for i in range(start, stop):
        for x in nodes[i].inputs:
            if users.get(x) == i:
                live.discard(x)
        live.add(nodes[i].output)
        if len(live) == 1:
            result.append(i + 1)
    # A narrow join immediately before a pointwise projection can bind
    # the next stage's padded K directly, avoiding a device concat of zeros.
    first = nodes[start]
    if (start + 1 in result and start + 1 < stop and first.op in ('add', 'mul')
            and len(first.shape) == 4 and first.shape[1] % 32
            and nodes[start + 1].op == 'conv2d' and nodes[start + 1].inputs[0] == first.output
            and nodes[start + 1].shape[2:] == first.shape[2:]):
        return [result[0], *reversed(result[1:])]
    # Keep a terminal projection and residual add in one stage. The
    # small branch can have much higher relative rounding error than
    # the sum. Prefer a cut before its activation when both fit.
    if (stop == len(nodes) - 1 and stop in result and stop - 2 in result
            and nodes[stop].op == 'add' and len(nodes[stop].inputs) == 2
            and nodes[stop - 1].op == 'linear'
            and nodes[stop - 1].output in nodes[stop].inputs
            and nodes[stop - 2].op == 'gelu_erf'
            and nodes[stop - 2].output == nodes[stop - 1].inputs[0]):
        result.remove(stop - 2)
        result.append(stop - 2)
    return result[::-1]


def tensor_layouts(graph, nodes):
    """Carry channel order through cuts, including ambiguous square and 1x1 tensors."""
    from opennpu.frontend.canonical import image_layouts, nct_layouts

    layouts = image_layouts(graph, nodes)
    layouts.update(dict.fromkeys(nct_layouts(graph, nodes), 'nct'))
    for node in nodes:
        if len(node.shape) == 3 and node.shape[0] != 1:
            layouts[node.output] = 'rows'
    return layouts


def _stage_reference(cut, incoming, weight_quant, precision):
    """Evaluate the imported cut before page construction, independent of its image."""
    from opennpu.frontend.canonical import canonicalize_to_graph_ir, evaluate_exact_reference
    from opennpu.lowering.graph_planner import should_keep_matmul_fp32_out

    graph = canonicalize_to_graph_ir(
        cut, incoming, hw_profile=DEFAULT_PROFILE, weight_quant=weight_quant,
        device_keep_matmul_fp32_out=should_keep_matmul_fp32_out(
            hw_profile=DEFAULT_PROFILE, v9_precision=precision),
    )
    return evaluate_exact_reference(graph, int8=precision == 'int8').tobytes()


def compile_stages(graph, inputs, out, args, *, input_names=None):
    from opennpu.verifier.symmem import FormalVerificationError
    from opennpu.lowering.driver import compile_frontend_graph
    from opennpu.frontend.canonical import FrontendGraph, FrontendNode, nct_spatial
    from opennpu.frontend.ops import Diagnostic
    # Each exported value must have a device producer, even when an
    # identity alias or a tuple element returns an input unchanged.
    returned = set(graph.outputs) & graph.inputs.keys()
    if returned:
        taken = set(graph.inputs) | set(graph.constants) | {n.output for n in graph.nodes}
        copies = {}
        nodes = list(graph.nodes)
        for name in sorted(returned):
            result = f'result_{len(nodes)}'
            while result in taken:
                result += '_'
            copies[name] = result
            shape, dtype = graph.inputs[name]
            nodes.append(FrontendNode('mul', (name,), result, shape, dtype, attrs={'scalar': 1.0}))
        outputs = tuple(copies.get(name, name) for name in graph.outputs)
        graph = replace(graph, nodes=nodes, output=outputs[0], extra_outputs=outputs[1:])
    if any(name in graph.constants for name in graph.outputs):
        raise ValueError('Graph outputs must be runtime tensors')
    nodes = live_graph(graph)
    layouts = tensor_layouts(graph, nodes)
    # A cut input coming from logical rows is not a packable graph input.
    nodes = [replace(n, attrs=dict(n.attrs, from_rows=True))
             if nct_spatial(n) and layouts.get(n.inputs[0]) != 'nct' else n for n in nodes]
    users = {name: i for i, node in enumerate(nodes) for name in node.inputs}
    users.update(dict.fromkeys(graph.outputs, len(nodes)))
    shapes = dict(graph.inputs)
    shapes.update({n.output: (n.shape, n.dtype) for n in nodes})
    values = dict(inputs)
    # Boundaries have portable identifiers even when FX/ONNX uses absolute-looking names.
    aliases = {n: n if n.isidentifier() and n.isascii() and not n.startswith('slot_')
               else f'slot_{i}' for i, n in enumerate(inputs)}
    producer = {}
    entries = []
    start = 0
    while start < len(nodes):
        stop = min(start + args.max_stage_ops, len(nodes))
        if args.partition == 'single' and stop != len(nodes):
            raise ValueError('single graph exceeds --max-stage-ops')
        failures = []
        stage_id = f'stage_{len(entries):03d}'
        for end in candidates(nodes, start, stop, users):
            if args.partition == 'single' and end != len(nodes):
                continue
            group = nodes[start:end]
            result = group[-1].output
            local = {n.output for n in group}
            used = dict.fromkeys(x for n in group for x in n.inputs if x and x not in local)
            boundary = [x for x in used if x not in graph.constants]
            params = {x: graph.constants[x] for x in used if x in graph.constants}
            mapping = {x: aliases[x] for x in boundary}
            if any(v != k and v in local | set(params) for k,v in mapping.items()):
                raise ValueError('reserved boundary name collision')
            sources = {mapping[x]: producer.get(x) for x in boundary}
            incoming = {mapping[x]: values[x] for x in boundary}
            cut = FrontendGraph({mapping[x]: shapes[x] for x in boundary}, params,
                                [replace(n, inputs=tuple(mapping.get(x, x) for x in n.inputs))
                                 for n in group], result, graph.source_frontend,
                                {mapping[x]: layouts[x] for x in boundary if x in layouts})
            with tempfile.TemporaryDirectory(dir=out) as temp:
                built = Path(temp)
                try:
                    weight_quant = 'w4_g32' if args.quant == 'w4g32' else 'bf16'
                    precision = 'int8' if args.quant == 'int8' else 'bf16'
                    reference = _stage_reference(cut, incoming, weight_quant, precision)
                    compile_frontend_graph(
                        cut, incoming, built, target_name='cross-x', hw_profile=DEFAULT_PROFILE,
                        schedule_mode='s5', shell_hz=SHELL_HZ, emit_reference=True,
                        weight_quant=weight_quant, v9_precision=precision)
                    if (built / 'expected.bin').read_bytes() != reference:
                        raise ValueError('compiled reference differs from the pre-lowering result')
                    task = metadata.read_doc(built / 'task.json')
                    # Canonicalization flattens batch-one and spatial outputs.
                    # Restore the graph rank when it matches a runtime layout.
                    shape = list(group[-1].shape)
                    logical = task['logical_output_shape']
                    layout = layouts.get(result)
                    if task['output_dtype'] == 'u32':
                        flat = [math.prod(shape), 1]
                    elif (shape and logical == [math.prod(shape), 1] and shape[-1] != 1
                          and len(shape) <= 3 and layout not in ('nchw', 'nct')):
                        # A squeezed last-axis reduction still occupies one lane per row.
                        flat = logical
                        task['output_layout'] = 'column'
                    elif layout == 'nct':
                        flat = [shape[2], shape[1]]
                        if task.get('spatial_output_shape') != [1, shape[1], 1, shape[2]]:
                            raise ValueError('Inconsistent NCT output layout')
                    elif layout == 'nchw':
                        flat = [shape[2] * shape[3], shape[1]]
                    elif len(shape) >= 4 or (len(shape) == 3 and layout == 'rows'):
                        flat = [math.prod(shape[:-1]), shape[-1]]
                        task['output_layout'] = 'rows'
                    else:
                        flat = shape[1:] if len(shape) == 3 and shape[0] == 1 else shape
                    if shape and flat != logical:
                        raise ValueError(f'unsupported output layout {logical} for {shape}')
                    if shape and shape != logical:
                        task['logical_output_shape'] = shape
                        dump(built / 'task.json', task)
                    if task['image_bytes'] > args.max_stage_bytes:
                        raise ValueError(f"image {task['image_bytes']} exceeds --max-stage-bytes")
                    diag = metadata.read_doc(built / 'diagnostics.json')
                    if diag['host_cpu_fallback_used'] or not diag['passed']:
                        raise ValueError('compiler did not produce a hardware-only schedule')
                    report = verify_stage(built)
                    check_stage(built, task, report)
                    actual = {x['name'] for x in task['inputs']}
                    if actual != set(incoming):
                        raise ValueError(f'unbound stage inputs {actual ^ set(incoming)}')
                    output = unpack(reference, task)
                except (ValueError, RuntimeError, OverflowError, KeyError, IndexError, AssertionError,
                        NotImplementedError, TypeError, FormalVerificationError) as exc:
                    if isinstance(exc, Diagnostic) and args.partition == 'single':
                        raise
                    failures.append(f'{start}:{end} {type(exc).__name__} {str(exc)[:400]}')
                    continue
                dest = out / 'stages' / stage_id
                dest.mkdir(parents=True)
                for filename in ('image.bin','task.json','expected.bin'):
                    shutil.copyfile(built / filename, dest / filename)
                dump(dest / 'symmem.json', report)
                dump(dest / 'schedule.json', {k: diag[k] for k in
                     ('weight_quant','v9_precision','hw_profile','host_cpu_fallback_used',
                      'schedule_mode','matrix') if k in diag})
                entries.append(dict(stage_id=stage_id, sources=sources, ops=[n.op for n in group]))
                values[result] = output
                producer[result] = stage_id
                aliases[result] = f'slot_{len(inputs)+len(entries)}'
                for x in boundary:
                    if users.get(x, end) < end:
                        values.pop(x, None)
                start = end
                break
        else:
            raise Diagnostic(frontend=graph.source_frontend, op=nodes[start].op, index=start,
                             reason='No legal cut', failures=list(dict.fromkeys(failures[:2] + failures[-1:])))
    if len(entries) == 1:
        (out / 'stages/stage_000').rename(out / 'stages/main')
        entries[0]['stage_id'] = 'main'
        producer[nodes[-1].output] = 'main'
    names = [f"stages/{row['stage_id']}/task.json" for row in entries]
    manifest = dict(schema=metadata.SCHEMA, target='opennpu_v1', model='onnx',
                    stages=names, source=graph.source_frontend, quant=args.quant,
                    input_names=dict(zip(input_names or inputs, (aliases[k] for k in inputs), strict=True)),
                    bindings=entries,
                    recipe=args.recipe, tiny=args.tiny)
    if len(graph.outputs) > 1:
        manifest['output_stages'] = [producer[name] for name in graph.outputs]
    # Arbitrary external names are data, never file names. Preserve their exact UTF-8 bytes.
    manifest['input_names'] = {k.encode().hex():v for k,v in manifest['input_names'].items()}
    dump(out / metadata.MANIFEST, manifest)
    for path, plan in make_plan(out, manifest).items():
        dump(out / path, plan)
    if is_asic_profile(getattr(args, 'hw_profile', DEFAULT_PROFILE)):
        from opennpu.isa.graph_plan import (
            GraphStageDescriptor,
            JOB_STATIC_VISION,
            PRIO_VISION_RT,
            build_autonomous_graph_plan_bytes,
        )
        stage_descs = []
        first_pages = 1
        first_table = 0x1000
        for idx, rel_task in enumerate(names):
            t_doc = metadata.read_doc(out / rel_task)
            pg = int(t_doc.get('pages', 1))
            tb = int(t_doc.get('table', 0x1000))
            if idx == 0:
                first_pages = pg
                first_table = tb
            stage_descs.append(
                GraphStageDescriptor(
                    core_mask=0x3,
                    barrier_after=1,
                    pages=pg,
                    loop_iters=1,
                    c0_va=tb,
                    c1_va=tb,
                )
            )
        plan_bin = build_autonomous_graph_plan_bytes(
            job_type=JOB_STATIC_VISION,
            prio_class=PRIO_VISION_RT,
            core1_pg_sleep=False,
            num_stages=len(stage_descs),
            iters_or_tokens=1,
            pages_per_stage=first_pages,
            c0_table_base_va=first_table,
            c1_table_base_va=first_table,
            stages=stage_descs,
        )
        (out / 'graph_plan.bin').write_bytes(plan_bin)
    sums = ''.join(f'{metadata.digest(p)}  {rel}\n' for rel, p in metadata.files(out))
    (out / 'SHA256SUMS').write_text(sums, encoding='utf-8')
    return manifest
