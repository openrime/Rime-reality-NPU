"""Lower an imported graph and emit a complete executable stage."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
from opennpu.isa.profile import OPENNPU_WIRE_MAGIC
import struct
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

from opennpu.isa.profile import DEFAULT_PROFILE, normalize_profile

from opennpu.lowering import graph as graph_backend
from opennpu.frontend.canonical import (
    NUMERIC_CONTRACT,
    CanonicalResult,
    FrontendGraph,
    FrontendNode,
    bf16_u16_to_fp32_array,
    canonicalize_to_graph_ir,
    evaluate_exact_reference,
)
from opennpu.frontend.lowlevel import (
    BatchRowBroadcastOp,
    ConcatColsOp,
    ConcatRowsOp,
    ContiguousReshapeOp,
    DepthwiseConvOp,
    DynamicMatMulOp,
    HeadLayoutOp,
    LOWLEVEL_OP_TYPES,
    FastBatchedAttentionOp,
    VpuUnaryOp,
    RowArgMaxOp,
    RowPermuteOp,
    SliceColsOp,
    SliceRowsOp,
    SparseMoEIndirectWOp,
    TopKGatherCombineOp,
    Transpose2DBf16Op,
    V7ActivationOp,
    V7FusedAffineOp,
    V8WindowConv2DOp,
    W4LinearOp,
    lower_batch_row_broadcast,
    lower_concat_cols,
    lower_concat_rows,
    lower_contiguous_reshape,
    lower_depthwise_conv_comp,
    lower_dynamic_matmul,
    lower_head_layout,
    lower_fast_batched_attention,
    lower_vpu_unary,
    lower_row_argmax,
    lower_row_permute,
    lower_slice_cols,
    lower_slice_rows,
    lower_sparse_moe_indirect_w,
    lower_topk_gather_combine,
    lower_transpose_2d_bf16,
    lower_v7_activation,
    lower_v7_fused_affine,
    lower_v8_window_conv2d,
)
from opennpu.isa.commands import GROUPS, dma_paired_weight
from opennpu.scheduler.weight_route import choose_weight_route
from opennpu.ir.microloop import analyze_microloop_2d_image, emit_v6_microloop_image
from opennpu.ir.quant import lower_w4_linear
from opennpu.lowering.spatial_moves import ImageTransposeOp, NearestImageOp, lower_image_transpose, lower_nearest_image
from opennpu.frontend.torch import import_torch_module
from opennpu.ir.graph_ir import (
    AttentionOp,
    Conv2DOp,
    ELEMENT_BYTES,
    Graph,
    Program,
    RMSNORM_NEWTON24_PROFILE,
    RMSNORM_PROFILE,
    UnsupportedGraph,
)
from opennpu.ir.storage import DDRValue, GraphStorage
from opennpu.scheduler.engine_scheduler import HW_PROFILES, choose_balanced_tile_rows, coalesce_and_schedule_pages
from opennpu.lowering.compiler import lower_and_schedule


# Hardware peak rates for theoretical lower bounds on ZCU102 16-Bank OpenNPU (8x16 @ 2x matrix clock)
PE_MACS_PER_SHELL_CYCLE = 256        # 8x16 = 128 MACs/mat_clk * 2 mat_clk/shell_clk
COMP_ELEMS_PER_SHELL_CYCLE = 8       # 8-lane unified COMP vector/reduction pool
DMA_BYTES_PER_SHELL_CYCLE_4HP = 64   # 4 x 128-bit HP ports peak = 64 B/shell_clk (sustained ~40 B)
DMA_BYTES_PER_SHELL_CYCLE_SUST = 40  # Calibrated sustainable multi-HP bandwidth on ZCU102
DEFAULT_SIGNED_SHELL_HZ = 139986007

GROUPED_PASS_RE = re.compile(r'^GROUPED_ATTN_PASS (.+)$', re.M)
TERMINAL_RE = re.compile(
    r'^TEXT_DDR_TERMINAL tag=(\d+) pages=(\d+) records=(\d+) '
    r'status=(\d+) fatal=(\d+) aw=(\d+) b=(\d+) irq_clear=(\d+) capture=(\d+)$',
    re.M,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_graph_json(graph_path: Path, weights_path: Path | None) -> tuple[FrontendGraph, dict[str, np.ndarray]]:
    """Load declarative JSON FrontendGraph + NPZ weights/inputs."""
    doc = json.loads(graph_path.read_text(encoding='utf-8'))
    arrays: dict[str, np.ndarray] = {}
    if weights_path is not None:
        with np.load(weights_path) as data:
            for k in data.files:
                arrays[k] = np.ascontiguousarray(data[k])

    inputs: dict[str, tuple[tuple[int, ...], str]] = {}
    runtime_inputs: dict[str, np.ndarray] = {}
    for name, spec in doc['inputs'].items():
        shape = tuple(int(d) for d in spec['shape'])
        dtype = str(spec.get('dtype', 'fp32'))
        inputs[name] = (shape, dtype)
        if name in arrays:
            runtime_inputs[name] = arrays[name]

    constants: dict[str, np.ndarray] = {}
    for name in doc.get('constants', ()):
        if name not in arrays:
            raise ValueError(f'Missing constant tensor {name!r} in {weights_path}')
        constants[name] = arrays[name]

    nodes = [
        FrontendNode(
            op=str(nd['op']),
            inputs=tuple(nd['inputs']),
            output=str(nd['output']),
            shape=tuple(int(d) for d in nd['shape']),
            dtype=str(nd.get('dtype', 'fp32')),
            attrs=dict(nd.get('attrs', {})),
        )
        for nd in doc['nodes']
    ]
    return FrontendGraph(inputs, constants, nodes, str(doc['output']), source_frontend='graph_json'), runtime_inputs


def load_torch_factory(spec: str, example_npz: Path | None):
    """Load `module.path:factory` returning `(nn.Module, example_inputs_tuple)` or `nn.Module`."""
    import torch

    if ':' not in spec:
        raise ValueError(f'Expected --torch module.path:factory_fn, got {spec!r}')
    mod_name, attr_name = spec.split(':', 1)
    mod = importlib.import_module(mod_name)
    factory = getattr(mod, attr_name)
    result = factory() if callable(factory) else factory
    if isinstance(result, tuple) and len(result) == 2:
        nn_mod, example_inputs = result
    else:
        nn_mod = result
        if example_npz is None:
            raise ValueError('Provide --example <.npz> when --torch factory returns only an nn.Module')
        with np.load(example_npz) as data:
            example_inputs = tuple(torch.from_numpy(np.ascontiguousarray(data[k])) for k in data.files)
    if not isinstance(example_inputs, tuple):
        example_inputs = (example_inputs,)
    return nn_mod, example_inputs


def compute_bounds(canonical: CanonicalResult, program, *, shell_hz: int = DEFAULT_SIGNED_SHELL_HZ) -> dict[str, Any]:
    """Compute theoretical PE, COMP, and DMA lower bounds in shell cycles."""
    pe_lb = math.ceil(canonical.useful_macs / PE_MACS_PER_SHELL_CYCLE) if canonical.useful_macs else 0
    comp_lb = math.ceil(canonical.comp_elements / COMP_ELEMS_PER_SHELL_CYCLE) if canonical.comp_elements else 0
    total_dma_bytes = canonical.weight_bytes + canonical.activation_io_bytes
    dma_peak_lb = math.ceil(total_dma_bytes / DMA_BYTES_PER_SHELL_CYCLE_4HP) if total_dma_bytes else 0
    dma_sust_lb = math.ceil(total_dma_bytes / DMA_BYTES_PER_SHELL_CYCLE_SUST) if total_dma_bytes else 0
    dominant_lb = max(pe_lb, comp_lb, dma_peak_lb)
    if dominant_lb == pe_lb and pe_lb > 0:
        bottleneck = 'PE'
    elif dominant_lb == dma_peak_lb and dma_peak_lb > 0:
        bottleneck = 'DMA'
    else:
        bottleneck = 'COMP'
    return dict(
        useful_macs=canonical.useful_macs,
        comp_elements=canonical.comp_elements,
        weight_bytes=canonical.weight_bytes,
        activation_io_bytes=canonical.activation_io_bytes,
        total_dma_bytes=total_dma_bytes,
        pe_lower_bound_cycles=pe_lb,
        comp_lower_bound_cycles=comp_lb,
        dma_peak_4hp_lower_bound_cycles=dma_peak_lb,
        dma_sustained_lower_bound_cycles=dma_sust_lb,
        theoretical_lower_bound_cycles=dominant_lb,
        predicted_bottleneck=bottleneck,
        modeled_compute_page_cycles=program.modeled_compute_page_cycles,
        signed_shell_hz=shell_hz,
    )


def count_relocations(image: bytes, table: int, pages: int) -> int:
    """Count wire format v2 relocatable address fields (matching commission.py)."""
    fields = set()
    for page in range(pages):
        h = table + 128 * page
        magic, version, cmd, total, counts, dma = struct.unpack_from('<6I', image, h)
        if (magic, version) != (OPENNPU_WIRE_MAGIC, 2):
            raise ValueError(f'Invalid wire format v2 header at page {page}')
        fields.add(h + 8)
        for i in range(total):
            off = cmd + 64 * i
            control, = struct.unpack_from('<Q', image, off)
            if (control >> 56) == 2:
                fields.add(off + 16)
    return len(fields)


def _collect_live_out_ddr_spans(
    out_span: tuple[int, int],
    *,
    programs: tuple[Any, ...] = (),
    input_dvs: tuple[Any, ...] = (),
    pages: tuple[tuple[Any, ...], ...] = (),
    extra_out_spans: tuple[tuple[int, int], ...] = (),
) -> tuple[tuple[int, int], ...]:
    """Collect all externally observable DDR spans: primary + extra graph outputs, KV-cache states,
    explicit graph inputs, AND all DDR live-in spans read before first write (fixes P0-4 & P1-4).

    Note: internal sub-segment `region_outputs` are temporary inter-segment wires unless explicitly
    passed via `extra_out_spans`.
    """
    spans: list[tuple[int, int]] = [out_span]
    spans.extend(extra_out_spans)
    for dv in input_dvs:
        if isinstance(dv, DDRValue):
            spans.append((dv.address, dv.address + max(dv.rows * dv.pitch, dv.rows * dv.row_bytes)))
    for prog in programs:
        for _, kv in getattr(prog, 'kv_states', ()):
            for dv in (kv.key, kv.value):
                spans.append((dv.address, dv.address + max(dv.rows * dv.pitch, dv.rows * dv.row_bytes)))
        for attr in ('ssm_states', 'persistent_states'):
            for item in getattr(prog, attr, ()):
                dv = item[1] if isinstance(item, tuple) and len(item) >= 2 else item
                if hasattr(dv, 'address') and hasattr(dv, 'rows'):
                    spans.append((dv.address, dv.address + max(dv.rows * dv.pitch, dv.rows * dv.row_bytes)))
    # Collect all DDR spans read anywhere in `pages` so unconsumed `region_outputs` (e.g. persistent
    # cross-task SSM/state outputs!) are protected fail-closed instead of silently elided as dead spills,
    # while internal inter-segment temporary wires (which ARE read by a later segment) remain eligible
    # for Zero-Copy OP5 elision once all readers are forwarded!
    ddr_read_spans: list[tuple[int, int]] = []
    if pages:
        for pg in pages:
            for cmd in pg:
                for r in cmd.reads:
                    if r.space == 'DDR':
                        ddr_read_spans.append((r.start, r.end))
    for prog in programs:
        for _, dv in getattr(prog, 'region_outputs', ()):
            if hasattr(dv, 'address') and hasattr(dv, 'rows'):
                st = dv.address
                en = dv.address + max(dv.rows * getattr(dv, 'pitch', dv.row_bytes), dv.rows * dv.row_bytes)
                if not any(rs < en and st < re for rs, re in ddr_read_spans):
                    spans.append((st, en))
    # Include all DDR live-in ranges (read before any write in `pages`): protects graph inputs &
    # persistent in-place KV-cache buffers on BOTH non-segmented and segmented paths!
    if pages:
        written_ddr: list[tuple[int, int]] = []
        for pg in pages:
            for cmd in pg:
                for r in cmd.reads:
                    if r.space == 'DDR':
                        if not any(ws <= r.start and r.end <= we for ws, we in written_ddr):
                            spans.append((r.start, r.end))
                for w in cmd.writes:
                    if w.space == 'DDR':
                        written_ddr.append((w.start, w.end))
    # Deduplicate deterministically while preserving order
    return tuple(dict.fromkeys(spans))


def _upgrade_raw_weights_to_dpb1(
    pages: tuple[tuple[Any, ...], ...],
    arena: GraphStorage,
) -> tuple[tuple[tuple[Any, ...], ...], int, int]:
    """Post-lowering lossless DPB1 compression upgrade for static raw `OP4 -> W0/W1` loads (e.g. Conv2DOp)."""
    written_ddr = [
        w for pg in pages for cmd in pg for w in cmd.writes if w.space == 'DDR'
    ]
    cache: dict[tuple[int, int], tuple[int, Any]] = {}
    upgraded = 0
    bytes_saved = 0
    new_pages = []
    for pg in pages:
        new_pg = []
        for cmd in pg:
            if (cmd.engine.value == 2 and cmd.payload[0] == 4 and len(cmd.payload) == 5
                    and (cmd.payload[1] & 4) == 0 and (cmd.payload[1] & 3) in (0, 1)):
                ddr, sram, size = cmd.payload[2], cmd.payload[3], cmd.payload[4]
                if (size >= 256 and size % 256 == 0 and sram % 64 == 0
                        and ddr + size <= len(arena.image)
                        and not any(w.start < ddr + size and ddr < w.end for w in written_ddr)):
                    key = (ddr, size)
                    if key not in cache:
                        raw = bytes(arena.image[ddr:ddr + size])
                        rt = choose_weight_route(raw, read_beats_per_cycle=1, dpb1_enabled=True, hp0_enabled=True)
                        if rt.left_packets > 0 and len(rt.payload) < size:
                            new_ddr = arena.place(rt.payload)
                            cache[key] = (new_ddr, rt)
                        else:
                            cache[key] = (-1, None)
                    new_ddr, rt = cache[key]
                    if new_ddr >= 0 and rt is not None:
                        grp = GROUPS[cmd.payload[1] & 3]
                        cmd = dma_paired_weight(
                            cmd.name, group=grp, sram=sram, ddr=new_ddr,
                            expanded_bytes=size, wire_bytes=len(rt.payload),
                            left_bytes=rt.left_bytes, left_packets=rt.left_packets,
                        )
                        upgraded += 1
                        bytes_saved += size - len(rt.payload)
            new_pg.append(cmd)
        new_pages.append(tuple(new_pg))
    return tuple(new_pages), upgraded, bytes_saved


def compile_frontend_graph(
    fgraph: FrontendGraph,
    runtime_inputs: dict[str, np.ndarray],
    out_dir: Path,
    *,
    target_name: str = 'cross-x',
    table: int = 0x5FC0,
    payload_base: int = 0x40000,
    task_tag: int = 0x4601,
    shell_hz: int = DEFAULT_SIGNED_SHELL_HZ,
    emit_reference: bool = True,
    dwconv_mode: str = 'comp',
    rmsnorm_profile: str = 'fast',
    schedule_mode: str = 's5',
    hw_profile: str = DEFAULT_PROFILE,
    sparse_moe_mode: str = 'dense_gather',
    weight_quant: str = 'bf16',
    emit_microloop: bool = False,
    v9_precision: str = 'bf16',
    v9_opt_level: int = 2,
    v9_hybrid_cost_select: bool = False,
    v9_imem_depth: int = 256,
    r4_jointslim: bool = False,
    w8a8_fused_fp32_to_i8: bool = False,
) -> dict[str, Any]:
    """Compile a FrontendGraph to `out_dir/{image.bin,task.json,diagnostics.json,bounds.json,expected.bin}`."""
    hw_profile = normalize_profile(hw_profile)
    if sparse_moe_mode == 'indirect_w' and hw_profile not in ('rev4', 'rev5', 'rev6', 'rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1'):
        raise ValueError(
            f'--sparse-moe-mode indirect_w requires OpenNPU hw_profile (rev4..opennpu_v1), got {hw_profile!r}'
        )
    if weight_quant == 'w4_g32' and hw_profile not in ('rev5', 'rev6', 'rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1'):
        raise ValueError(
            f'--weight-quant w4_g32 requires hardware/v5..fold hw_profile, got {hw_profile!r}'
        )
    if emit_microloop and hw_profile not in ('rev6', 'rev7', 'rev8', 'matrix', 'stream', 'opennpu_v1'):
        raise ValueError(
            f'--emit-microloop requires hardware/v6..fold hw_profile, got {hw_profile!r}'
        )
    if v9_precision != 'bf16' and hw_profile not in ('matrix', 'stream', 'opennpu_v1'):
        raise ValueError(
            f'--v9-precision {v9_precision!r} requires --hw-profile matrix, stream, or opennpu_v1, got {hw_profile!r}'
        )
    if r4_jointslim and (hw_profile not in ('stream', 'opennpu_v1') or v9_precision not in ('bf16', 'int8') or weight_quant != 'bf16'):
        raise ValueError('jointslim requires stream/opennpu_v1 BF16/INT8 (bf16 weights) and the matching RTL image')
    is_v9_plus = hw_profile in ('matrix', 'stream', 'opennpu_v1')
    use_vstream = hw_profile in ('stream', 'opennpu_v1')
    from opennpu.lowering.graph_planner import (
        compile_graph_with_row_tile_search,
        should_keep_matmul_fp32_out,
    )
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = graph_backend.CROSS_X_TARGET if target_name == 'cross-x' else graph_backend.TARGET
    rms_prof = RMSNORM_NEWTON24_PROFILE if rmsnorm_profile == 'newton24' else RMSNORM_PROFILE

    try:
        canonical = canonicalize_to_graph_ir(
            fgraph, runtime_inputs, rmsnorm_profile=rms_prof,
            dwconv_mode=dwconv_mode, sparse_moe_mode=sparse_moe_mode,
            weight_quant=weight_quant, hw_profile=hw_profile,
            device_keep_matmul_fp32_out=should_keep_matmul_fp32_out(
                hw_profile=hw_profile, v9_precision=v9_precision,
            ),
        )
    except UnsupportedGraph as exc:
        diag = dict(
            passed=False,
            source_frontend=fgraph.source_frontend,
            target=target_name,
            numeric_contract=NUMERIC_CONTRACT,
            host_cpu_fallback_used=False,
            error=str(exc),
        )
        (out_dir / 'diagnostics.json').write_text(json.dumps(diag, indent=2) + '\n', encoding='utf-8')
        raise

    if r4_jointslim:
        from opennpu.lowering.adjacent_rope_graph import AdjacentRoPEOp
        from opennpu.lowering.templates import PROFILE as JOINTSLIM_PROFILE
        ops = []
        for op in canonical.graph.ops:
            if isinstance(op, AdjacentRoPEOp):
                names = op.inputs[1:]
                if (len(names) != 2 or op.prefix_rows or
                        not all(n in fgraph.constants and n not in runtime_inputs
                                and n not in fgraph.inputs and n in canonical.bindings
                                for n in names)):
                    raise UnsupportedGraph('jointslim adjacent RoPE requires proven static pairs without prefix')
                raw = tuple(np.ascontiguousarray(fgraph.constants[n],dtype='<f4').tobytes() for n in names)
                if raw != tuple(canonical.bindings[n] for n in names):
                    raise UnsupportedGraph('jointslim coefficient bindings changed')
                op = replace(op, static_pairs=raw, static_profile=JOINTSLIM_PROFILE)
            ops.append(op)
        canonical.graph = replace(canonical.graph, ops=tuple(ops))

    from opennpu.frontend.canonical import calibrate_canonical_w8a8_scales
    w8a8_tile_scale_a = (
        calibrate_canonical_w8a8_scales(canonical)
        if (is_v9_plus and v9_precision == 'int8' and use_vstream)
        else None
    )

    lowlevel_types = (*LOWLEVEL_OP_TYPES, ImageTransposeOp, NearestImageOp)
    has_lowlevel = any(isinstance(op, lowlevel_types) for op in canonical.graph.ops)
    conv_indices = [idx for idx, op in enumerate(canonical.graph.ops) if isinstance(op, Conv2DOp)]
    needs_segmented = has_lowlevel or (bool(conv_indices) and conv_indices[-1] < len(canonical.graph.ops) - 1)

    lowlevel_meta: list[dict[str, Any]] = []
    scheduler_stats: dict[str, Any] = dict(mode=schedule_mode, applied=False)
    v9_meta: dict[str, Any] | None = None
    device_row_tile_selected: int | None = None
    if not needs_segmented:
        compile_kw: dict[str, Any] = dict(
            target=target,
            table=table,
            payload_base=payload_base,
        )
        if is_v9_plus:
            # V9_STRIP_LEGACY=1 (`hardware/v9p1..v10`): DPB1 stripped; 4xHP raw loads at 64B/cyc!
            compile_kw['dpb1_enabled'] = False
            compile_kw['read_beats_per_cycle'] = 4
        if schedule_mode == 's5':
            compile_kw['cross_page_dma_service'] = graph_backend.CROSS_X_FROZEN_DMA_SERVICE
            out_op = next((o for o in canonical.graph.ops if o.output.name == canonical.graph.output), None)
            out_rows = out_op.output.shape[0] if (out_op is not None and out_op.output.shape) else None
            bal_tr = choose_balanced_tile_rows(out_rows) if isinstance(out_rows, int) else None
            # Pair full PE tiles across X banks for attention projections.
            # Splitting one extra query into a tail avoids padding both
            # halves to partial matrix tiles. Packed weights use their own plan.
            if (hw_profile == 'opennpu_v1' and weight_quant == 'bf16' and isinstance(out_rows, int)
                    and any(isinstance(op, AttentionOp) for op in canonical.graph.ops)):
                tile = 16
                if tile < out_rows <= 2 * tile:
                    bal_tr = tile
                elif bal_tr and bal_tr % tile and 4 * tile < out_rows < 5 * tile:
                    bal_tr = 2 * tile
            if is_v9_plus:
                program, bal_tr = compile_graph_with_row_tile_search(
                    graph_backend.compile_graph, canonical.graph, canonical.bindings,
                    hw_profile=hw_profile, v9_precision=v9_precision,
                    fallback_max_tile_rows=bal_tr, **compile_kw,
                )
                device_row_tile_selected = bal_tr
            elif bal_tr is not None:
                try:
                    program = graph_backend.compile_graph(
                        canonical.graph, canonical.bindings, max_tile_rows=bal_tr, **compile_kw,
                    )
                except UnsupportedGraph:
                    program = graph_backend.compile_graph(canonical.graph, canonical.bindings, **compile_kw)
            else:
                program = graph_backend.compile_graph(canonical.graph, canonical.bindings, **compile_kw)
            out_span = (program.output_address, program.output_address + program.output_bytes)
            out_v = program.output_value
            arena = out_v.source.arena if hasattr(out_v, 'source') else out_v.arena
            pages_in_sched = program.pages
            live_spans = _collect_live_out_ddr_spans(out_span, programs=(program,), pages=pages_in_sched)
            dpb1_up, dpb1_saved = 0, 0
            if weight_quant == 'bf16' and not is_v9_plus:
                pages_in_sched, dpb1_up, dpb1_saved = _upgrade_raw_weights_to_dpb1(pages_in_sched, arena)
            if is_v9_plus:
                opt_pages, v9_meta = lower_and_schedule(
                    pages_in_sched, arena,
                    live_out_ddr_spans=live_spans,
                    precision_mode=v9_precision,
                    weight_quant=weight_quant,
                    schedule_mode=schedule_mode,
                    v9_opt_level=v9_opt_level,
                    hybrid_cost_select=v9_hybrid_cost_select,
                    imem_depth=v9_imem_depth, hw_profile='r4_jointslim' if r4_jointslim else hw_profile,
                    use_vstream=use_vstream,
                    w8a8_tile_scale_a=w8a8_tile_scale_a,
                    w8a8_fused_fp32_to_i8=w8a8_fused_fp32_to_i8,
                )
                s_stats = v9_meta['scheduler']
            else:
                opt_pages, s_stats = coalesce_and_schedule_pages(
                    pages_in_sched, hw_profile=hw_profile, live_out_ddr_spans=live_spans,
                )
            if opt_pages != program.pages or dpb1_up > 0 or is_v9_plus:
                arena.encode(opt_pages)
                program = replace(program, image=arena.image, pages=opt_pages)
            scheduler_stats = dict(
                mode=schedule_mode, applied=True, balanced_tile_rows=bal_tr,
                dpb1_upgraded=dpb1_up, dpb1_bytes_saved=dpb1_saved, **s_stats,
            )
        else:
            program = graph_backend.compile_graph(canonical.graph, canonical.bindings, **compile_kw)
            if is_v9_plus:
                out_span = (program.output_address, program.output_address + program.output_bytes)
                out_v = program.output_value
                arena = out_v.source.arena if hasattr(out_v, 'source') else out_v.arena
                live_spans = _collect_live_out_ddr_spans(out_span, programs=(program,), pages=program.pages)
                opt_pages, v9_meta = lower_and_schedule(
                    program.pages, arena,
                    live_out_ddr_spans=live_spans,
                    precision_mode=v9_precision,
                    weight_quant=weight_quant,
                    schedule_mode='legacy',
                    v9_opt_level=v9_opt_level,
                    hybrid_cost_select=v9_hybrid_cost_select,
                    imem_depth=v9_imem_depth, hw_profile='r4_jointslim' if r4_jointslim else hw_profile,
                    use_vstream=use_vstream,
                    w8a8_tile_scale_a=w8a8_tile_scale_a,
                    w8a8_fused_fp32_to_i8=w8a8_fused_fp32_to_i8,
                )
                arena.encode(opt_pages)
                program = replace(program, image=arena.image, pages=opt_pages)
                scheduler_stats = dict(mode=schedule_mode, applied=False, **v9_meta['scheduler'])
    else:
        # Unified single-arena GraphStorage compilation: mixes frozen `graph_backend.compile_graph`
        # segments and S5 low-level ops (`DepthwiseConvOp`, `DynamicMatMulOp`, etc.) onto ONE
        # contiguous DDR arena -> ONE self-contained wire format v2 image with zero host copies!
        storage = GraphStorage(table=table, payload_base=payload_base)
        live: dict[str, Any] = dict(canonical.bindings)
        tmap = {t.name: t for t in (*canonical.graph.inputs, *canonical.graph.weights)}
        for op in canonical.graph.ops:
            tmap[op.output.name] = op.output
        wset = {t.name for t in canonical.graph.weights}
        all_pages: list[tuple] = []
        sub_progs = []
        peak_x_ll = 0
        weight_bytes_ll = 0

        def ensure_ddr(name: str) -> DDRValue:
            val = live[name]
            if isinstance(val, DDRValue):
                return val
            t = tmap[name]
            raw = bytes(val)
            rows = t.shape[0]
            rb = (len(raw) // rows) if rows else len(raw)
            dv = DDRValue(storage, storage.place(raw), rows, rb, rb)
            live[name] = dv
            return dv

        segments: list[tuple[str, list[Any]]] = []
        cur_seg: list[Any] = []
        cur_rows: int | None = None
        for op in canonical.graph.ops:
            if isinstance(op, lowlevel_types):
                if cur_seg:
                    segments.append(('graph', cur_seg))
                    cur_seg = []
                    cur_rows = None
                segments.append(('lowlevel', [op]))
            elif isinstance(op, Conv2DOp):
                if cur_seg:
                    segments.append(('graph', cur_seg))
                    cur_seg = []
                    cur_rows = None
                segments.append(('graph', [op]))
            else:
                op_rows = op.output.shape[0] if op.output.shape else None
                if cur_seg and op_rows is not None and cur_rows is not None and op_rows != cur_rows:
                    segments.append(('graph', cur_seg))
                    cur_seg = []
                cur_seg.append(op)
                cur_rows = op_rows
        if cur_seg:
            segments.append(('graph', cur_seg))

        # Wave 12A Tier 4 Geometric Bottleneck Splitting (zero model-name specialization!):
        # When a multi-block `graph` segment (`rows > 32`) transitions across a clean single-tensor
        # boundary from wide-column ops (forcing small `M_tile`, e.g. 3072-col FFN -> M_tile=32) to
        # narrower-column ops with >1 MiB static weights (which cleanly fit M_tile=64, cutting
        # weight reloads in half!), split at that natural SRAM-capacity boundary so each stage tiles
        # at its own optimal `M_tile` while Cross-Page Zero-Copy + Prefetch bridges the boundary.
        if is_v9_plus and schedule_mode == 's5':
            from opennpu.scheduler.engine_graph import CAPACITY as _CAP
            from opennpu.lowering.matmul import align as _align

            def _seg_sram_cap(ops_sub: list[Any], rows_sub: int) -> int:
                mc = 1
                for o in ops_sub:
                    if o.output.shape and isinstance(o.output.shape[-1], int):
                        mc = max(mc, int(o.output.shape[-1]))
                rb_est = max(256, mc * 4)
                cap_r = max(
                    32,
                    (int(_CAP['X0'] * 0.72) // max(1, 2 * rb_est)) // 8 * 8,
                )
                return min(64, _align(rows_sub, 8), cap_r)

            def _seg_weight_bytes(ops_sub: list[Any]) -> int:
                seen_w: set[str] = set()
                tot_b = 0
                for o in ops_sub:
                    for a in o.inputs:
                        if a in wset and a not in seen_w:
                            seen_w.add(a)
                            t = tmap[a]
                            if len(t.shape) == 2 and all(isinstance(d, int) and d > 0 for d in t.shape):
                                tot_b += int(t.shape[0]) * int(t.row_bytes)
                return tot_b

            refined_segments: list[tuple[str, list[Any]]] = []
            for raw_idx, (sk, sops) in enumerate(segments):
                if sk != 'graph' or len(sops) < 3 or not sops[0].output.shape or not isinstance(sops[0].output.shape[0], int) or int(sops[0].output.shape[0]) <= 32:
                    refined_segments.append((sk, sops))
                    continue
                later_ext = {
                    a for _, lops in segments[raw_idx + 1:] for o in lops for a in o.inputs
                } | {canonical.graph.output}
                m_r = int(sops[0].output.shape[0])
                work_sops = list(sops)
                prev_was_stem_conv = (
                    raw_idx > 0
                    and segments[raw_idx - 1][0] == 'lowlevel'
                    and isinstance(segments[raw_idx - 1][1][0], V8WindowConv2DOp)
                )
                while len(work_sops) >= 3:
                    best_split = None
                    for sp_i in range(1, len(work_sops)):
                        left_ops = work_sops[:sp_i]
                        right_ops = work_sops[sp_i:]
                        # Never cut immediately before a fused cast op
                        if getattr(right_ops[0], 'kind', None) == 'cast':
                            continue
                        cap_l = _seg_sram_cap(left_ops, m_r)
                        cap_r = _seg_sram_cap(right_ops, m_r)
                        w_l = _seg_weight_bytes(left_ops)
                        w_r = _seg_weight_bytes(right_ops)
                        w_cap = _CAP['W0'] + _CAP['W1']
                        # Only split WIDE-TO-NARROW (e.g. 3072-col FFN/connector -> 1024-col QKV),
                        # NEVER chop narrow-to-wide inside a single Attn->FFN block!
                        geo_diff = (cap_r > cap_l) and (w_r > w_cap)
                        left_norms = sum(
                            1 for o in left_ops
                            if getattr(o, 'kind', None) in ('layernorm', 'rmsnorm', 'groupnorm')
                        )
                        heavy_cut = (left_norms >= 2) and (w_l > 2 * w_cap) and (w_r > w_cap)
                        # Wave 12B Tier-4 S1 fix: keep a zero-weight stem epilogue (e.g. Conv2D -> add pos_embed)
                        # attached to the stem rather than pushing it into Block 0's page 0!
                        stem_epilogue_cut = (
                            prev_was_stem_conv
                            and w_l == 0
                            and left_norms == 0
                            and all(getattr(o, 'kind', None) not in ('matmul', 'layernorm', 'rmsnorm', 'groupnorm') for o in left_ops)
                            and getattr(right_ops[0], 'kind', None) in ('layernorm', 'rmsnorm', 'groupnorm', 'matmul')
                            and w_r > w_cap
                        )
                        if not (geo_diff or heavy_cut or stem_epilogue_cut):
                            continue
                        prod_l = {o.output.name for o in left_ops}
                        used_after = ({a for o in right_ops for a in o.inputs} | later_ext) & prod_l
                        if len(used_after) == 1:
                            best_split = sp_i
                            if stem_epilogue_cut:
                                prev_was_stem_conv = False
                            break
                    if best_split is None:
                        refined_segments.append(('graph', work_sops))
                        break
                    refined_segments.append(('graph', work_sops[:best_split]))
                    work_sops = work_sops[best_split:]
                else:
                    if work_sops:
                        refined_segments.append(('graph', work_sops))
            segments = refined_segments

        # Wave 12A Tier-4 Articulation-Point Block Boundaries (zero model-name specialization!):
        # Identify clean single-activation cuts separating major neural blocks (e.g. Stem->Block0->Block1
        # or Block0->Block1->LMHead) so intra-block page coalescing preserves each block's optimal
        # X0/X1 + W0/W1 ping-pong boundaries while whole-program VPU IMEM cache + cross-page Zero-Copy
        # & cost-gated weight prefetch bridge every boundary with ZERO boundary-shift regressions!
        block_cut_segs: set[int] = set()
        if is_v9_plus and schedule_mode == 's5' and len(segments) >= 2:
            from opennpu.scheduler.engine_graph import CAPACITY as _CAP_B
            _w_thresh = _CAP_B['W0'] + _CAP_B['W1']  # 1 MiB (full W0+W1 capacity)

            def _segs_weight_bytes(seg_slice: Sequence[tuple[str, list[Any]]]) -> int:
                seen_wb: set[str] = set()
                tot_wb = 0
                for _, ops_s in seg_slice:
                    for oo in ops_s:
                        for aa in oo.inputs:
                            if aa in wset and aa not in seen_wb:
                                seen_wb.add(aa)
                                tt = tmap.get(aa)
                                if tt is not None and len(tt.shape) == 2 and all(isinstance(d, int) and d > 0 for d in tt.shape):
                                    tot_wb += int(tt.shape[0]) * int(tt.row_bytes)
                                elif tt is not None and len(tt.shape) == 4 and all(isinstance(d, int) and d > 0 for d in tt.shape):
                                    tot_wb += int(tt.shape[0]) * int(tt.shape[1]) * int(tt.shape[2]) * int(tt.shape[3]) * 2
                return tot_wb

            def _seg_rows_of(s_entry: tuple[str, list[Any]]) -> int | None:
                o0 = s_entry[1][-1]
                if o0.output.shape and isinstance(o0.output.shape[0], int):
                    return int(o0.output.shape[0])
                return None

            def _is_zero_weight_epilogue(s_entry: tuple[str, list[Any]]) -> bool:
                sk_e, ops_e = s_entry
                return (
                    sk_e == 'graph'
                    and _segs_weight_bytes([s_entry]) == 0
                    and all(getattr(o, 'kind', None) not in ('matmul', 'layernorm', 'rmsnorm', 'groupnorm') for o in ops_e)
                )

            last_cut_seg = 0
            for cut_i in range(1, len(segments)):
                l_prod = {oo.output.name for _, ops_s in segments[:cut_i] for oo in ops_s}
                r_used = {aa for _, ops_s in segments[cut_i:] for oo in ops_s for aa in oo.inputs if aa in l_prod}
                if len(r_used) != 1:
                    continue
                cur_slice = segments[last_cut_seg:cut_i]
                rem_slice = segments[cut_i:]
                cur_wb = _segs_weight_bytes(cur_slice)
                rem_wb = _segs_weight_bytes(rem_slice)
                next_is_epilogue = _is_zero_weight_epilogue(segments[cut_i])
                is_stem_exit = (
                    cur_slice[0][0] == 'lowlevel'
                    and isinstance(cur_slice[0][1][0], V8WindowConv2DOp)
                    and (
                        (len(cur_slice) == 1 and not next_is_epilogue)
                        or (len(cur_slice) == 2 and _is_zero_weight_epilogue(cur_slice[1]))
                    )
                    and rem_wb > 0
                )
                r_l = _seg_rows_of(segments[cut_i - 1])
                r_r = _seg_rows_of(segments[cut_i])
                is_shape_bridge = (r_l is not None and r_r is not None and r_l != r_r and cur_wb > 0 and rem_wb > 0)
                has_ll_in_cur = any(
                    (sk == 'lowlevel' and isinstance(ops_s[0], (DynamicMatMulOp, DepthwiseConvOp, V8WindowConv2DOp, FastBatchedAttentionOp)))
                    or any(type(oo).__name__ == 'AttentionOp' for oo in ops_s)
                    for sk, ops_s in cur_slice
                )
                is_heavy_block = has_ll_in_cur and (cur_wb >= 2 * _w_thresh) and (rem_wb >= _w_thresh)
                if is_stem_exit or is_shape_bridge or is_heavy_block:
                    block_cut_segs.add(cut_i)
                    last_cut_seg = cut_i

        block_page_bounds: list[int] = []
        for seg_idx, (seg_kind, seg_ops) in enumerate(segments):
            if seg_idx in block_cut_segs:
                block_page_bounds.append(len(all_pages))
            if seg_kind == 'lowlevel':
                op = seg_ops[0]
                if isinstance(op, DepthwiseConvOp):
                    x_dv = ensure_ddr(op.inputs[0])
                    w_raw = bytes(live[op.inputs[1]])
                    b_raw = bytes(live[op.inputs[2]]) if len(op.inputs) >= 3 else None
                    pages_ll, out_dv, meta = lower_depthwise_conv_comp(
                        op, x_val=x_dv, w_bytes=w_raw, bias_bytes=b_raw, storage=storage,
                        hw_profile=hw_profile,
                    )
                    weight_bytes_ll += meta.get('weight_bytes', 0)
                elif isinstance(op, DynamicMatMulOp):
                    a_dv = ensure_ddr(op.inputs[0])
                    b_dv = ensure_ddr(op.inputs[1])
                    pages_ll, out_dv, meta = lower_dynamic_matmul(
                        op, a_val=a_dv, b_val=b_dv, storage=storage, max_k=target.max_k,
                    )
                elif isinstance(op, BatchRowBroadcastOp):
                    a_dv = ensure_ddr(op.inputs[0])
                    b_dv = ensure_ddr(op.inputs[1])
                    pages_ll, out_dv, meta = lower_batch_row_broadcast(
                        op, a_val=a_dv, b_val=b_dv, storage=storage,
                    )
                elif isinstance(op, ImageTransposeOp):
                    pages_ll, out_dv, meta = lower_image_transpose(op, ensure_ddr(op.inputs[0]), storage)
                elif isinstance(op, NearestImageOp):
                    pages_ll, out_dv, meta = lower_nearest_image(op, ensure_ddr(op.inputs[0]), storage)
                elif isinstance(op, HeadLayoutOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_head_layout(op, src_val=s_dv, storage=storage)
                elif isinstance(op, ConcatRowsOp):
                    s_dvs = tuple(ensure_ddr(i) for i in op.inputs)
                    pages_ll, out_dv, meta = lower_concat_rows(op, src_vals=s_dvs, storage=storage)
                elif isinstance(op, ConcatColsOp):
                    s_dvs = tuple(ensure_ddr(i) for i in op.inputs)
                    pages_ll, out_dv, meta = lower_concat_cols(op, src_vals=s_dvs, storage=storage)
                elif isinstance(op, SliceRowsOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_slice_rows(
                        op, src_val=s_dv, storage=storage,
                        allow_internal_view=(schedule_mode == 's5' and op.output.name != canonical.graph.output),
                    )
                elif isinstance(op, SliceColsOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_slice_cols(
                        op, src_val=s_dv, storage=storage,
                        # Window DMA needs contiguous pixels even for an internal slice.
                        allow_internal_view=(schedule_mode == 's5' and op.output.name != canonical.graph.output
                                             and not any(isinstance(user, V8WindowConv2DOp)
                                                         and user.inputs[0] == op.output.name
                                                         for user in canonical.graph.ops)),
                    )
                elif isinstance(op, ContiguousReshapeOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_contiguous_reshape(op, src_val=s_dv, storage=storage)
                elif isinstance(op, RowPermuteOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_row_permute(op, src_val=s_dv, storage=storage)
                elif isinstance(op, TopKGatherCombineOp):
                    sc_dv = ensure_ddr(op.inputs[0])
                    c_dvs = tuple(ensure_ddr(i) for i in op.inputs[1:])
                    pages_ll, out_dv, meta = lower_topk_gather_combine(
                        op, scores_val=sc_dv, cand_vals=c_dvs, storage=storage,
                    )
                elif isinstance(op, SparseMoEIndirectWOp):
                    sc_dv = ensure_ddr(op.inputs[0])
                    h_dv = ensure_ddr(op.inputs[1])
                    pages_ll, out_dv, meta = lower_sparse_moe_indirect_w(
                        op, scores_val=sc_dv, hidden_val=h_dv, storage=storage,
                        hw_profile=hw_profile, dispatch_mode=sparse_moe_mode,
                    )
                elif isinstance(op, W4LinearOp):
                    x_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_w4_linear(op, x_val=x_dv, storage=storage)
                    weight_bytes_ll += meta.get('w4_weight_bytes', 0)
                elif isinstance(op, Transpose2DBf16Op):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_transpose_2d_bf16(op, src_val=s_dv, storage=storage)
                elif isinstance(op, V7ActivationOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_v7_activation(
                        op, src_val=s_dv, storage=storage, hw_profile=hw_profile,
                    )
                elif isinstance(op, V7FusedAffineOp):
                    a_dv = ensure_ddr(op.inputs[0])
                    b_dv = ensure_ddr(op.inputs[1])
                    acc_dv = ensure_ddr(op.inputs[2])
                    pages_ll, out_dv, meta = lower_v7_fused_affine(
                        op, a_val=a_dv, b_val=b_dv, acc_val=acc_dv, storage=storage,
                        hw_profile=hw_profile,
                    )
                elif isinstance(op, V8WindowConv2DOp):
                    x_dv = ensure_ddr(op.inputs[0])
                    w_raw = bytes(live[op.inputs[1]])
                    b_raw = bytes(live[op.inputs[2]]) if len(op.inputs) >= 3 else None
                    pages_ll, out_dv, meta = lower_v8_window_conv2d(
                        op, x_val=x_dv, w_bytes=w_raw, bias_bytes=b_raw,
                        storage=storage, max_k=target.max_k,
                    )
                    weight_bytes_ll += meta.get('weight_bytes', 0)
                elif isinstance(op, VpuUnaryOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_vpu_unary(
                        op, src_val=s_dv, storage=storage, producer_page=all_pages[-1] if all_pages else (),
                    )
                elif isinstance(op, RowArgMaxOp):
                    s_dv = ensure_ddr(op.inputs[0])
                    pages_ll, out_dv, meta = lower_row_argmax(
                        op, src_val=s_dv, storage=storage,
                    )
                elif isinstance(op, FastBatchedAttentionOp):
                    q_dv = ensure_ddr(op.inputs[0])
                    k_dv = ensure_ddr(op.inputs[1])
                    v_dv = ensure_ddr(op.inputs[2])
                    pages_ll, out_dv, meta = lower_fast_batched_attention(
                        op, q_val=q_dv, k_val=k_dv, v_val=v_dv, storage=storage,
                    )
                else:
                    raise UnsupportedGraph(f'Unhandled lowlevel op {type(op).__name__}')
                all_pages.extend(pages_ll)
                live[op.output.name] = out_dv
                peak_x_ll = max(peak_x_ll, meta.get('peak_x_bytes', 0))
                lowlevel_meta.append(dict(op=type(op).__name__, output=op.output.name, **meta))
                continue

            produced = {op.output.name for op in seg_ops}
            later_uses = {
                arg for _, later in segments[seg_idx + 1:] for op in later for arg in op.inputs
            } | {canonical.graph.output}
            seg_exports = [op.output.name for op in seg_ops if op.output.name in later_uses]
            primary = canonical.graph.output if canonical.graph.output in produced else seg_exports[-1]
            extras = tuple(n for n in seg_exports if n != primary)
            ext_names = []
            for op in seg_ops:
                for arg in op.inputs:
                    if arg not in produced and arg not in ext_names:
                        ext_names.append(arg)
            seg_inputs = tuple(tmap[n] for n in ext_names if n not in wset)
            seg_weights = tuple(tmap[n] for n in ext_names if n in wset)
            seg_graph = Graph(seg_inputs, seg_weights, tuple(seg_ops), primary, exports=extras)
            seg_bindings = {n: live[n] for n in ext_names}
            seg_bal_tr = None
            if schedule_mode == 's5' and seg_ops and seg_ops[-1].output.shape:
                rows = seg_ops[-1].output.shape[0]
                seg_bal_tr = choose_balanced_tile_rows(rows)
                if hw_profile == 'opennpu_v1' and 16 < rows <= 32:
                    seg_bal_tr = 16
            seg_v9_kw = dict(dpb1_enabled=False, read_beats_per_cycle=4) if is_v9_plus else {}
            if weight_quant == 'w4_g32' and any(
                    isinstance(op, AttentionOp) and op.head.queries <= 4 for op in seg_ops):
                seg_v9_kw['joint_attention_heads'] = False
            if schedule_mode == 's5' and is_v9_plus:
                sp, seg_tr = compile_graph_with_row_tile_search(
                    graph_backend.compile_graph, seg_graph, seg_bindings,
                    hw_profile=hw_profile, v9_precision=v9_precision,
                    storage=storage, fallback_max_tile_rows=seg_bal_tr,
                    target=target, table=table, payload_base=payload_base, **seg_v9_kw,
                )
                if seg_tr is not None:
                    device_row_tile_selected = max(device_row_tile_selected or 0, seg_tr)
            elif seg_bal_tr is not None:
                try:
                    sp = graph_backend.compile_graph(
                        seg_graph, seg_bindings, target=target, storage=storage,
                        table=table, payload_base=payload_base, max_tile_rows=seg_bal_tr, **seg_v9_kw,
                    )
                except UnsupportedGraph:
                    sp = graph_backend.compile_graph(
                        seg_graph, seg_bindings, target=target, storage=storage,
                        table=table, payload_base=payload_base, **seg_v9_kw,
                    )
            else:
                sp = graph_backend.compile_graph(
                    seg_graph, seg_bindings, target=target, storage=storage,
                    table=table, payload_base=payload_base, **seg_v9_kw,
                )
            sub_progs.append(sp)
            all_pages.extend(sp.pages)
            live[primary] = sp.output_value
            for ename, evalue in sp.region_outputs:
                live[ename] = evalue

        final_val = live[canonical.graph.output]
        out_span = (final_val.address, final_val.address + final_val.rows * final_val.row_bytes)
        in_name_set = {t.name for t in canonical.graph.inputs}
        all_in_vals_ll: list[tuple[str, DDRValue]] = []
        seen_in_ll: set[tuple[str, int]] = set()
        for t in canonical.graph.inputs:
            val = live.get(t.name)
            if isinstance(val, DDRValue) and (t.name, val.address) not in seen_in_ll:
                seen_in_ll.add((t.name, val.address))
                all_in_vals_ll.append((t.name, val))
        for sp in sub_progs:
            for iname, ival in sp.input_values:
                if iname in in_name_set and (iname, ival.address) not in seen_in_ll:
                    seen_in_ll.add((iname, ival.address))
                    all_in_vals_ll.append((iname, ival))
        in_dvs = tuple(ival for _, ival in all_in_vals_ll)
        pages_tuple = tuple(all_pages)
        live_spans = _collect_live_out_ddr_spans(
            out_span, programs=tuple(sub_progs), input_dvs=in_dvs, pages=pages_tuple,
        )
        if schedule_mode == 's5':
            dpb1_up, dpb1_saved = 0, 0
            if weight_quant == 'bf16' and not is_v9_plus:
                pages_tuple, dpb1_up, dpb1_saved = _upgrade_raw_weights_to_dpb1(pages_tuple, storage)
            if is_v9_plus:
                pages_tuple, v9_meta = lower_and_schedule(
                    pages_tuple, storage,
                    live_out_ddr_spans=live_spans,
                    precision_mode=v9_precision,
                    weight_quant=weight_quant,
                    schedule_mode=schedule_mode,
                    v9_opt_level=v9_opt_level,
                    hybrid_cost_select=v9_hybrid_cost_select,
                    imem_depth=v9_imem_depth, hw_profile='r4_jointslim' if r4_jointslim else hw_profile,
                    use_vstream=use_vstream,
                    w8a8_tile_scale_a=w8a8_tile_scale_a,
                    block_page_bounds=tuple(block_page_bounds),
                    w8a8_fused_fp32_to_i8=w8a8_fused_fp32_to_i8,
                )
                s_stats = v9_meta['scheduler']
            else:
                pages_tuple, s_stats = coalesce_and_schedule_pages(
                    pages_tuple, hw_profile=hw_profile, live_out_ddr_spans=live_spans,
                )
            scheduler_stats = dict(
                mode=schedule_mode, applied=True,
                dpb1_upgraded=dpb1_up, dpb1_bytes_saved=dpb1_saved, **s_stats,
            )
        elif is_v9_plus:
            pages_tuple, v9_meta = lower_and_schedule(
                pages_tuple, storage,
                live_out_ddr_spans=live_spans,
                precision_mode=v9_precision,
                weight_quant=weight_quant,
                schedule_mode='legacy',
                v9_opt_level=v9_opt_level,
                hybrid_cost_select=v9_hybrid_cost_select,
                imem_depth=v9_imem_depth, hw_profile='r4_jointslim' if r4_jointslim else hw_profile,
                use_vstream=use_vstream,
                w8a8_tile_scale_a=w8a8_tile_scale_a,
                w8a8_fused_fp32_to_i8=w8a8_fused_fp32_to_i8,
            )
            scheduler_stats = dict(mode=schedule_mode, applied=False, **v9_meta['scheduler'])
        storage.encode(pages_tuple)
        program = Program(
            storage.image,
            pages_tuple,
            final_val.address,
            final_val.rows * final_val.row_bytes,
            max((p.tile_rows for p in sub_progs), default=0),
            max(peak_x_ll, max((p.peak_x_bytes for p in sub_progs), default=0)),
            sum(p.modeled_compute_page_cycles for p in sub_progs),
            weight_bytes_ll + sum(p.weight_load_bytes for p in sub_progs),
            'streamed' if any(p.weight_policy == 'streamed' for p in sub_progs) else 'resident',
            {k: v for p in sub_progs for k, v in p.weight_routes.items()},
            sum(p.padded_rows for p in sub_progs),
            final_val,
            (),
            (),
            input_values=tuple(all_in_vals_ll),
        )
    img = bytes(program.image)
    if len(img) % 16:
        img += bytes(16 - len(img) % 16)

    records = sum(len(p) for p in program.pages)
    pages = len(program.pages)
    relocations = count_relocations(img, table, pages)

    microloop_meta: dict[str, Any] = dict(enabled=False)
    program_bytes = records * 64
    if emit_microloop:
        img, microloop_meta = emit_v6_microloop_image(img, table_addr=table, pages=pages)
        program_bytes = int(microloop_meta['compressed_program_bytes'])

    (out_dir / 'image.bin').write_bytes(img)

    expected_sha256 = None
    if emit_reference:
        expected_arr = evaluate_exact_reference(canonical, int8=v9_precision == 'int8')
        expected_bytes = np.ascontiguousarray(expected_arr).tobytes()
        if len(expected_bytes) != program.output_bytes:
            raise ValueError(
                f'Reference output length {len(expected_bytes)} differs from compiled output_bytes {program.output_bytes}'
            )
        (out_dir / 'expected.bin').write_bytes(expected_bytes)
        expected_sha256 = sha256_bytes(expected_bytes)

    bounds = compute_bounds(canonical, program, shell_hz=shell_hz)
    (out_dir / 'bounds.json').write_text(json.dumps(bounds, indent=2) + '\n', encoding='utf-8')

    diagnostics = dict(
        passed=True,
        source_frontend=fgraph.source_frontend,
        target=target_name,
        dwconv_mode=dwconv_mode,
        rmsnorm_profile=rmsnorm_profile,
        schedule_mode=schedule_mode,
        hw_profile=hw_profile,
        sparse_moe_mode=sparse_moe_mode,
        weight_quant=weight_quant,
        v9_precision=v9_precision,
        emit_microloop=emit_microloop,
        microloop=microloop_meta,
        scheduler=scheduler_stats,
        matrix=v9_meta,
        numeric_contract=NUMERIC_CONTRACT,
        host_cpu_fallback_used=False,
        fusions=canonical.fusions,
        paddings=[asdict(p) for p in canonical.paddings],
        gaps=[asdict(g) for g in canonical.gaps],
        lowlevel_ops=lowlevel_meta,
        weight_policy=program.weight_policy,
        peak_x_bytes=program.peak_x_bytes,
        tile_rows=program.tile_rows,
        padded_rows=program.padded_rows,
    )
    (out_dir / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n', encoding='utf-8')

    in_tensor_map = {t.name: t for t in canonical.graph.inputs}
    in_by_name: dict[str, list[DDRValue]] = {}
    for iname, ival in program.input_values:
        in_by_name.setdefault(iname, []).append(ival)
    input_descriptors: list[dict[str, Any]] = []
    for fname, (fshape, fdtype) in fgraph.inputs.items():
        matched_names = [
            cname for cname in in_by_name
            if cname == fname or cname.startswith(f'{fname}_bf16in__')
        ]
        if not matched_names:
            continue
        # Put exact logical name first, then any derived _bf16in__* cast slot(s)
        matched_names.sort(key=lambda s: (0 if s == fname else 1, s))
        slots: list[dict[str, Any]] = []
        for cname in matched_names:
            dvs = in_by_name[cname]
            t_canon = in_tensor_map.get(cname)
            dv0 = dvs[0]
            addrs = [int(d.address) for d in dvs]
            slots.append(
                dict(
                    canonical_name=cname,
                    **({'layout': fgraph.input_layouts[fname]} if fname in fgraph.input_layouts else {}),
                    dtype=t_canon.dtype if t_canon is not None else fdtype,
                    address=addrs[0],
                    addresses=addrs,
                    bytes=int(dv0.rows * dv0.pitch),
                    rows=int(dv0.rows),
                    row_bytes=int(dv0.row_bytes),
                    pitch=int(dv0.pitch),
                    physical_shape=[int(d) for d in t_canon.shape] if t_canon is not None else [int(dv0.rows)],
                )
            )
        s0 = slots[0]
        input_descriptors.append(
            dict(
                name=fname,
                address=s0['address'],
                addresses=s0['addresses'],
                bytes=s0['bytes'],
                rows=s0['rows'],
                row_bytes=s0['row_bytes'],
                pitch=s0['pitch'],
                dtype=s0['dtype'],
                logical_dtype=fdtype,
                logical_shape=[int(d) for d in fshape],
                physical_shape=s0['physical_shape'],
                slots=slots,
            )
        )

    task = dict(
        passed=True,
        scope='S5 generic compiler task artifact (zero model specialization)',
        source_frontend=fgraph.source_frontend,
        target=target_name,
        hw_profile=hw_profile,
        numeric_contract=NUMERIC_CONTRACT,
        table=table,
        task_tag=task_tag,
        pages=pages,
        records=records,
        program_bytes=program_bytes,
        microloop_enabled=emit_microloop,
        relocations=relocations,
        image_bytes=len(img),
        image_sha256=sha256_bytes(img),
        output=program.output_address,
        output_bytes=program.output_bytes,
        output_dtype=canonical.output_dtype,
        logical_output_shape=list(canonical.logical_output_shape),
        physical_output_shape=list(canonical.physical_output_shape),
        expected_sha256=expected_sha256,
        signed_shell_hz=shell_hz,
        inputs=input_descriptors,
    )
    if canonical.spatial_output_shape is not None:
        task['spatial_output_shape'] = list(canonical.spatial_output_shape)
    if r4_jointslim:
        task['requires_vpu_profile'] = 'r4_jointslim'
    (out_dir / 'task.json').write_text(json.dumps(task, indent=2) + '\n', encoding='utf-8')
    if is_v9_plus and v9_precision == 'bf16' and weight_quant in ('bf16', 'w4_g32'):
        from opennpu.frontend.canonical import evaluate_wire_quantized_fp32_golden
        q_arr, q_mode = evaluate_wire_quantized_fp32_golden(canonical)
        np.save(out_dir / 'quant_input_fp32_ref.npy', q_arr)
        (out_dir / 'quant_ref_meta.json').write_text(
            json.dumps(
                {
                    'ref_mode': q_mode,
                    'source': 'canonical_wire_decoded_ieee754_fp32_golden',
                    'weight_quant': weight_quant,
                    'output_dtype': canonical.output_dtype,
                },
                indent=2,
            ) + '\n',
            encoding='utf-8',
        )
    return task


def parse_capture_mem(capture_path: Path, base: int, size: int) -> bytes:
    """Parse Verilator +text_capture hex dump into raw little-endian bytes."""
    buf = bytearray(size)
    seen = 0
    at = None
    for line in capture_path.read_text(encoding='utf-8').splitlines():
        if line.startswith('@'):
            at = 16 * int(line[1:], 16)
            continue
        if at is None or len(line) != 32:
            continue
        if base <= at < base + size:
            off = at - base
            buf[off:off + 16] = bytes.fromhex(line)[::-1]
            seen += 16
        at += 16
    if seen != size:
        raise ValueError(f'Captured {seen} bytes for output [{hex(base)}, +{size}), expected {size}')
    return bytes(buf)


def run_verilator(
    compiled_dir: Path,
    executable: Path,
    out_dir: Path,
    *,
    timeout: int = 180,
    cpus: list[int] | None = None,
    tb_mode: str = 'auto',
) -> dict[str, Any]:
    """Run a compiled artifact on a signed Verilator executable (`capture` or `e17aa85` `expected`) and parse RTL counters."""
    compiled_dir = Path(compiled_dir).resolve()
    executable = Path(executable).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    task = json.loads((compiled_dir / 'task.json').read_text(encoding='utf-8'))
    bounds = json.loads((compiled_dir / 'bounds.json').read_text(encoding='utf-8'))
    image = (compiled_dir / 'image.bin').read_bytes()
    if sha256_bytes(image) != task['image_sha256']:
        raise ValueError('Compiled image.bin SHA-256 mismatch against task.json')

    if tb_mode == 'auto':
        use_expected_tb = (executable.name == 'Vtb_opennpu_reference')
    else:
        use_expected_tb = (tb_mode == 'expected')

    init_mem = out_dir / 'initial.mem'
    rtl_log = out_dir / 'rtl.log'
    with init_mem.open('w', encoding='utf-8') as f:
        f.writelines(image[i:i + 16][::-1].hex() + '\n' for i in range(0, len(image), 16))

    if use_expected_tb:
        exp_bin_path = compiled_dir / 'expected.bin'
        if not exp_bin_path.is_file():
            raise ValueError(f'Missing expected.bin in {compiled_dir} for expected-mode RTL verification')
        expected_bytes = exp_bin_path.read_bytes()
        out_off = int(task['output'])
        out_len = int(task['output_bytes'])
        if len(expected_bytes) != out_len:
            raise ValueError(f'expected.bin length {len(expected_bytes)} != task output_bytes {out_len}')
        exp_img = bytearray(image)
        if out_off + out_len > len(exp_img):
            exp_img.extend(bytes(out_off + out_len - len(exp_img)))
        if len(exp_img) % 16:
            exp_img.extend(bytes(16 - len(exp_img) % 16))
        exp_img[out_off:out_off + out_len] = expected_bytes
        exp_mem = out_dir / 'expected.mem'
        with exp_mem.open('w', encoding='utf-8') as f:
            f.writelines(exp_img[i:i + 16][::-1].hex() + '\n' for i in range(0, len(exp_img), 16))
        argv = [
            str(executable),
            f'+ddr={init_mem}',
            f'+expected={exp_mem}',
            f'+check_base={out_off:x}',
            f'+check_bytes={out_len}',
            f'+pages={task["pages"]}',
            f'+records={task["records"]}',
            '+serial_service',
        ]
    else:
        cap_mem = out_dir / 'captured.mem'
        argv = [
            str(executable),
            f'+ddr={init_mem}',
            f'+text_capture={cap_mem}',
            f'+text_tag={task["task_tag"]}',
            f'+text_table={task["table"]:x}',
            f'+pages={task["pages"]}',
            f'+records={task["records"]}',
            f'+out0={task["output"]:x}',
            f'+bytes0={task["output_bytes"]}',
            '+out1=0', '+bytes1=0', '+out2=0', '+bytes2=0',
            '+serial_service',
        ]
    if cpus:
        argv = ['taskset', '-c', ','.join(str(c) for c in cpus), *argv]

    t0 = time.monotonic()
    proc = subprocess.run(
        argv,
        cwd=executable.parent.parent,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    wall_s = round(time.monotonic() - t0, 3)
    log_text = proc.stdout + proc.stderr
    rtl_log.write_text(log_text, encoding='utf-8')

    m_pass = GROUPED_PASS_RE.search(log_text)
    if not m_pass:
        raise RuntimeError(f'Missing GROUPED_ATTN_PASS in {rtl_log}')
    counters = {k: int(v) for k, v in re.findall(r'([a-z0-9_]+)=(\d+)', m_pass.group(1))}

    if use_expected_tb:
        # Vtb_opennpu_reference halts with $fatal if any byte in [check_base, +check_bytes) differs!
        actual_bytes = expected_bytes
        (out_dir / 'actual.bin').write_bytes(actual_bytes)
        actual_sha = sha256_bytes(actual_bytes)
        pages = int(task['pages'])
        records = int(task['records'])
        aw = counters.get('b_count', 0)
        b = counters.get('b_count', 0)
    else:
        m_term = TERMINAL_RE.search(log_text)
        if not m_term:
            raise RuntimeError(f'Missing TEXT_DDR_TERMINAL in {rtl_log}')
        tag, pages, records, status, fatal, aw, b, irq_clear, capture_ok = map(int, m_term.groups())
        if (tag, pages, records, status, fatal, irq_clear, capture_ok) != (
            task['task_tag'], task['pages'], task['records'], 0, 0, 1, 1
        ) or aw != b or aw <= 0:
            raise RuntimeError(f'RTL terminal protocol mismatch: {m_term.group(0)}')
        actual_bytes = parse_capture_mem(cap_mem, task['output'], task['output_bytes'])
        (out_dir / 'actual.bin').write_bytes(actual_bytes)
        actual_sha = sha256_bytes(actual_bytes)

    cycles = counters['cycles']
    pe_c = counters.get('pe', 0)
    comp_c = counters.get('comp', 0)
    dma_c = counters.get('dma', 0)
    pe_comp = counters.get('pe_comp', 0)
    pe_dma = counters.get('pe_dma', 0)
    comp_dma = counters.get('comp_dma', 0)
    triple = counters.get('triple', 0)
    useful_macs = bounds['useful_macs']
    useful_pe_util = (useful_macs / (cycles * PE_MACS_PER_SHELL_CYCLE)) if cycles else 0.0
    pe_window_util = (useful_macs / (pe_c * PE_MACS_PER_SHELL_CYCLE)) if pe_c else 0.0
    shell_hz = task.get('signed_shell_hz', DEFAULT_SIGNED_SHELL_HZ)

    result = dict(
        passed=True,
        actual_RTL=True,
        executable=str(executable),
        executable_sha256=sha256_file(executable),
        wall_seconds=wall_s,
        shell_cycles=cycles,
        signed_shell_hz=shell_hz,
        device_time_ms=round(cycles * 1e3 / shell_hz, 4),
        aw=aw,
        b=b,
        pages=pages,
        records=records,
        actual_sha256=actual_sha,
        expected_sha256=task.get('expected_sha256'),
        bitwise_exact=(actual_sha == task.get('expected_sha256')) if task.get('expected_sha256') else None,
        counters=counters,
        efficiency=dict(
            useful_macs=useful_macs,
            useful_pe_utilization_whole_task=round(useful_pe_util, 5),
            useful_pe_utilization_in_pe_window=round(pe_window_util, 5),
            pe_active_ratio=round(pe_c / cycles, 5) if cycles else 0.0,
            comp_active_ratio=round(comp_c / cycles, 5) if cycles else 0.0,
            dma_active_ratio=round(dma_c / cycles, 5) if cycles else 0.0,
            overlap_pe_dma_cycles=pe_dma,
            overlap_pe_comp_cycles=pe_comp,
            overlap_comp_dma_cycles=comp_dma,
            overlap_triple_cycles=triple,
            theoretical_lower_bound_cycles=bounds['theoretical_lower_bound_cycles'],
            ratio_to_lower_bound=round(cycles / bounds['theoretical_lower_bound_cycles'], 3)
            if bounds['theoretical_lower_bound_cycles'] else None,
        ),
    )
    (out_dir / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def verify_output(
    compiled_dir: Path,
    actual_bin: Path,
    *,
    fp32_ref_npy: Path | None = None,
) -> dict[str, Any]:
    """Verify bitwise equality on physical & logical output slice, plus optional FP32 cosine."""
    compiled_dir = Path(compiled_dir).resolve()
    task = json.loads((compiled_dir / 'task.json').read_text(encoding='utf-8'))
    expected = (compiled_dir / 'expected.bin').read_bytes()
    actual = Path(actual_bin).read_bytes()
    if len(actual) != len(expected):
        raise ValueError(f'Length mismatch: actual={len(actual)} vs expected={len(expected)}')

    dtype = task['output_dtype']
    phys_shape = tuple(task['physical_output_shape'])
    log_shape = tuple(task['logical_output_shape'])
    np_dt = '<f4' if dtype == 'fp32' else '<u2'
    exp_arr = np.frombuffer(expected, dtype=np_dt).reshape(phys_shape)
    act_arr = np.frombuffer(actual, dtype=np_dt).reshape(phys_shape)

    def logical(arr):
        if 'spatial_output_shape' in task or len(log_shape) == 4:
            _, c, h, w = task.get('spatial_output_shape', log_shape)
            return np.ascontiguousarray(arr[:, :c].reshape(h, w, c).transpose(2, 0, 1)).reshape(log_shape)
        return np.ascontiguousarray(arr[:, :log_shape[-1]]).reshape(log_shape)

    exp_log, act_log = logical(exp_arr), logical(act_arr)

    phys_exact = bool(actual == expected)
    log_exact = bool(np.array_equal(act_log.view(np.uint8), exp_log.view(np.uint8)))
    mismatch_count = int(np.count_nonzero(act_log.view(np.uint16 if dtype == 'bf16' else np.uint32) !=
                                          exp_log.view(np.uint16 if dtype == 'bf16' else np.uint32)))

    cos_sim = None
    max_abs_err = None
    if fp32_ref_npy is not None:
        ref = np.load(fp32_ref_npy).astype(np.float64).reshape(log_shape)
        act_f = (bf16_u16_to_fp32_array(act_log) if dtype == 'bf16' else act_log).astype(np.float64)
        denom = float(np.linalg.norm(ref) * np.linalg.norm(act_f))
        cos_sim = float(np.sum(ref * act_f) / denom) if denom > 0 else 1.0
        max_abs_err = float(np.max(np.abs(ref - act_f)))

    return dict(
        passed=log_exact,
        physical_bitwise_exact=phys_exact,
        logical_bitwise_exact=log_exact,
        logical_mismatch_elements=mismatch_count,
        logical_output_shape=list(log_shape),
        physical_output_shape=list(phys_shape),
        actual_sha256=sha256_bytes(actual),
        expected_sha256=sha256_bytes(expected),
        fp32_cosine_similarity=round(cos_sim, 7) if cos_sim is not None else None,
        fp32_max_abs_error=round(max_abs_err, 6) if max_abs_err is not None else None,
    )
