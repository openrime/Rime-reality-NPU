"""OpenNPU-Next Morphing `16x16 <-> 4x64 / 4x16x4K` PE Array Auto-Planner.

Zero-specialization compiler planner targeting the Wave 3A/3B Morphing 256-MAC/cyc
DSP-Heavy PE Array (`4 x 4x16` sub-arrays with 0-cycle dynamic shape reconfiguration):

  - `MODE=0` (`16x16` Square Tile):    `tm=16, tn=16, tk_par=1`  -> Prefill / Vision / DiT / Conv (`M >= 16`)
  - `MODE=1` (`4x64` Wide-N Tile):     `tm=4,  tn=64, tk_par=1`  -> Decode / Small-Batch (`M <= 8, N >= 32`)
  - `MODE=2` (`4x16x4K` Wide-K Tile):  `tm=4,  tn=16, tk_par=4`  -> Narrow-N Decode / Router / Attention (`M <= 8, N <= 32`)

All three modes use the EXACT SAME 4 × `4×16` DSP-Heavy sub-arrays (`256` BF16/BFP MAC/cyc,
or `512` INT8 MAC/cyc with dual-lane WP486 DSP48E2 packing), eliminating the `4.0x` row
underutilization collapse of rigid `16x16` arrays on LLM Decode `T=1..4`!

Provides:
  - Per-layer `(M, N, K)` automatic optimal mode selection (`select_morph_pe_mode`)
  - Full `FrontendGraph` GEMM/Conv2D/Attention extraction & planning (`plan_graph_morph_pe`)
  - Quantitative comparison across Frozen OpenNPU `8x16` vs Rigid `16x16` vs Morphing `16x16<->4x64<->4x16x4K`
    (with optional `W4-g32` / `INT8` co-planning) across unseen blind architectures AND production blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import struct
import subprocess
from typing import Any

import numpy as np

from opennpu.frontend.canonical import FrontendGraph


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m


@dataclass(frozen=True)
class MorphModeSpec:
    """Physical tile geometry of one Morphing PE array operating mode."""

    mode_id: int
    name: str
    tile_m: int
    tile_n: int
    k_parallel: int          # Sub-array K-parallelism (1 for MODE 0/1, 4 for MODE 2)
    k_step_per_cyc: int      # Base K elements retired per sub-array cycle (2 for BF16 paired-K)
    startup_cycles: int      # Tile pipeline fill/drain latency (shell cycles)
    peak_macs_per_cyc: int   # 256 for BF16/BFP (4 x 4x16 @ 2-K paired or 2x mat_clk)


MORPH_PE_MODES: tuple[MorphModeSpec, ...] = (
    MorphModeSpec(
        mode_id=0, name='MODE0_16x16', tile_m=16, tile_n=16,
        k_parallel=1, k_step_per_cyc=2, startup_cycles=14, peak_macs_per_cyc=512,
    ),
    MorphModeSpec(
        mode_id=1, name='MODE1_4x64', tile_m=4, tile_n=64,
        k_parallel=1, k_step_per_cyc=2, startup_cycles=14, peak_macs_per_cyc=512,
    ),
    MorphModeSpec(
        mode_id=2, name='MODE2_4x16x4K', tile_m=4, tile_n=16,
        k_parallel=4, k_step_per_cyc=2, startup_cycles=18, peak_macs_per_cyc=512,
    ),
)

# Frozen OpenNPU 8x16 baseline (`128 MAC/mat_clk * 2 mat_clk/shell_clk = 256 MAC/shell_clk`)
# Note: Morphing 4 x (4x16) = 256 MAC/mat_clk * 2 mat_clk/shell_clk = 512 MAC/shell_clk (2.0x peak of OpenNPU!)
BASE_PE_SPEC = MorphModeSpec(
    mode_id=-1, name='BASE_8x16', tile_m=8, tile_n=16,
    k_parallel=1, k_step_per_cyc=2, startup_cycles=16, peak_macs_per_cyc=256,
)

RIGID_16X16_SPEC = MORPH_PE_MODES[0]


@dataclass(frozen=True)
class LayerGEMM:
    """Single canonical matrix-multiply workload `(name, M, N, K, batch)`."""

    name: str
    op_kind: str
    m: int
    n: int
    k: int
    batch: int = 1

    @property
    def useful_macs(self) -> int:
        return self.batch * self.m * self.n * self.k


@dataclass(frozen=True)
class LayerMorphDecision:
    """Planned PE mode & cycle/utilization comparison for one layer."""

    layer: LayerGEMM
    chosen_mode: int
    chosen_mode_name: str
    base_cycles: int
    rigid_16x16_cycles: int
    morph_cycles: int
    base_utilization: float
    rigid_16x16_utilization: float
    morph_utilization: float
    speedup_vs_c1: float
    speedup_vs_rigid16: float
    precision_mode: str = 'bf16'


def estimate_pe_cycles_for_spec(
    m: int,
    n: int,
    k: int,
    spec: MorphModeSpec,
    *,
    batch: int = 1,
    precision_mode: str = 'bf16',
) -> int:
    """Physics-calibrated PE cycle model for a `(batch, M, N, K)` GEMM under `spec`.

    - In `bf16` / `w4_g32`: each `4x16` sub-array retires `k_step_per_cyc=2` K-elements per
      shell cycle (matching OpenNPU's `2x` matrix clock `K/2` shell-cycle formula!).
    - In `int8`: WP486 dual-lane DSP48E2 packing doubles K retirement (`k_step_per_cyc * 2`).
    """
    k_pad = _align(max(1, k), 32)
    m_tiles = _ceil_div(max(1, m), spec.tile_m)
    n_tiles = _ceil_div(max(1, n), spec.tile_n)
    k_eff_step = spec.k_step_per_cyc * spec.k_parallel * (2 if precision_mode == 'int8' else 1)
    k_cycles = _ceil_div(k_pad, k_eff_step)
    per_batch = spec.startup_cycles + m_tiles * n_tiles * k_cycles
    return max(1, batch * per_batch)


def select_morph_pe_mode(
    layer: LayerGEMM,
    *,
    precision_mode: str = 'bf16',
) -> LayerMorphDecision:
    """Automatically select optimal Morphing PE mode (`0`, `1`, or `2`) for `(M, N, K)`."""
    base_cyc = estimate_pe_cycles_for_spec(layer.m, layer.n, layer.k, BASE_PE_SPEC, batch=layer.batch, precision_mode='bf16')
    rig_cyc = estimate_pe_cycles_for_spec(
        layer.m, layer.n, layer.k, RIGID_16X16_SPEC, batch=layer.batch, precision_mode=precision_mode,
    )

    best_spec = MORPH_PE_MODES[0]
    best_cyc = 1 << 60
    for spec in MORPH_PE_MODES:
        # MODE=2 requires K >= 32 (always true after K alignment) and pays +4 cyc tree-reduction startup
        cyc = estimate_pe_cycles_for_spec(
            layer.m, layer.n, layer.k, spec, batch=layer.batch, precision_mode=precision_mode,
        )
        # Prefer lower cycles; tie-break by lower mode_id (MODE=0 > MODE=1 > MODE=2 for simpler dataflow)
        if cyc < best_cyc:
            best_cyc = cyc
            best_spec = spec

    peak_mul = 2 if precision_mode == 'int8' else 1
    macs = float(layer.useful_macs)
    base_util = min(1.0, macs / max(1.0, base_cyc * BASE_PE_SPEC.peak_macs_per_cyc))
    rig_util = min(1.0, macs / max(1.0, rig_cyc * RIGID_16X16_SPEC.peak_macs_per_cyc * peak_mul))
    morph_util = min(1.0, macs / max(1.0, best_cyc * best_spec.peak_macs_per_cyc * peak_mul))

    return LayerMorphDecision(
        layer=layer,
        chosen_mode=best_spec.mode_id,
        chosen_mode_name=best_spec.name,
        base_cycles=base_cyc,
        rigid_16x16_cycles=rig_cyc,
        morph_cycles=best_cyc,
        base_utilization=round(base_util, 4),
        rigid_16x16_utilization=round(rig_util, 4),
        morph_utilization=round(morph_util, 4),
        speedup_vs_c1=round(base_cyc / max(1, best_cyc), 3),
        speedup_vs_rigid16=round(rig_cyc / max(1, best_cyc), 3),
        precision_mode=precision_mode,
    )


def extract_gemms_from_frontend_graph(fgraph: FrontendGraph) -> list[LayerGEMM]:
    """Extract all PE matrix-multiply workloads (`linear`, `matmul`, `conv2d`, `conv1d`) from ANY `FrontendGraph`."""
    by_out = {nd.output: nd for nd in fgraph.nodes}

    def _shape_of(nm: str) -> tuple[int, ...] | None:
        if nm in by_out:
            return by_out[nm].shape
        if nm in fgraph.inputs:
            return fgraph.inputs[nm][0]
        if nm in fgraph.constants:
            return tuple(int(d) for d in fgraph.constants[nm].shape)
        return None

    layers: list[LayerGEMM] = []
    for nd in fgraph.nodes:
        if nd.op == 'linear':
            w_sh = _shape_of(nd.inputs[1])
            if w_sh is None or len(w_sh) != 2:
                continue
            n_out, k_in = int(w_sh[0]), int(w_sh[1])
            m_rows = max(1, int(math.prod(nd.shape[:-1]))) if len(nd.shape) >= 2 else 1
            layers.append(LayerGEMM(nd.output, 'linear', m_rows, n_out, k_in, batch=1))
        elif nd.op == 'matmul':
            a_sh = _shape_of(nd.inputs[0])
            b_sh = _shape_of(nd.inputs[1])
            if a_sh is None or b_sh is None or len(a_sh) < 2 or len(b_sh) < 2:
                continue
            trans_a = bool(nd.attrs.get('transA', False))
            trans_b = bool(nd.attrs.get('transB', False))
            m_rows = int(a_sh[-1] if trans_a else a_sh[-2])
            k_in = int(a_sh[-2] if trans_a else a_sh[-1])
            n_out = int(b_sh[-2] if trans_b else b_sh[-1])
            batch = int(math.prod(nd.shape[:-2])) if len(nd.shape) > 2 else 1
            layers.append(LayerGEMM(nd.output, 'matmul', max(1, m_rows), max(1, n_out), max(1, k_in), batch=max(1, batch)))
        elif nd.op == 'conv2d':
            w_sh = _shape_of(nd.inputs[1])
            if w_sh is None or len(w_sh) != 4:
                continue
            groups = int(nd.attrs.get('groups', 1))
            co, ci_g, kh, kw = (int(v) for v in w_sh)
            if groups > 1 and groups == co and ci_g == 1:
                continue  # DepthwiseConv runs on COMP/VPU, not PE!
            oh = int(nd.shape[2]) if len(nd.shape) == 4 else 1
            ow = int(nd.shape[3]) if len(nd.shape) == 4 else 1
            layers.append(LayerGEMM(nd.output, 'conv2d', max(1, oh * ow), co, max(1, kh * kw * ci_g), batch=1))
        elif nd.op == 'conv1d':
            w_sh = _shape_of(nd.inputs[1])
            if w_sh is None or len(w_sh) != 3:
                continue
            groups = int(nd.attrs.get('groups', 1))
            co, ci_g, k_len = (int(v) for v in w_sh)
            if groups > 1 and groups == co and ci_g == 1:
                continue
            t_out = int(nd.shape[-1])
            layers.append(LayerGEMM(nd.output, 'conv1d', max(1, t_out), co, max(1, k_len * ci_g), batch=1))
    return layers


def plan_layers_morph_pe(
    layers: list[LayerGEMM],
    *,
    precision_mode: str = 'bf16',
) -> dict[str, Any]:
    """Run per-layer Morphing PE auto-selection across `layers` and aggregate exact speedup & utilization."""
    decisions = [select_morph_pe_mode(ly, precision_mode=precision_mode) for ly in layers]
    tot_macs = sum(d.layer.useful_macs for d in decisions)
    tot_c1 = sum(d.base_cycles for d in decisions)
    tot_rig = sum(d.rigid_16x16_cycles for d in decisions)
    tot_morph = sum(d.morph_cycles for d in decisions)

    mode_counts = {0: 0, 1: 0, 2: 0}
    mode_macs = {0: 0, 1: 0, 2: 0}
    for d in decisions:
        mode_counts[d.chosen_mode] += 1
        mode_macs[d.chosen_mode] += d.layer.useful_macs

    peak_mul = 2 if precision_mode == 'int8' else 1
    base_util = (tot_macs / max(1.0, tot_c1 * BASE_PE_SPEC.peak_macs_per_cyc)) if tot_c1 else 0.0
    rig_util = (tot_macs / max(1.0, tot_rig * RIGID_16X16_SPEC.peak_macs_per_cyc * peak_mul)) if tot_rig else 0.0
    morph_util = (tot_macs / max(1.0, tot_morph * RIGID_16X16_SPEC.peak_macs_per_cyc * peak_mul)) if tot_morph else 0.0

    return dict(
        precision_mode=precision_mode,
        num_layers=len(decisions),
        total_useful_macs=tot_macs,
        base_pe_cycles=tot_c1,
        rigid_16x16_pe_cycles=tot_rig,
        morph_pe_cycles=tot_morph,
        speedup_vs_c1=round(tot_c1 / max(1, tot_morph), 3) if tot_morph else 1.0,
        speedup_vs_rigid16=round(tot_rig / max(1, tot_morph), 3) if tot_morph else 1.0,
        base_pe_utilization_pct=round(100.0 * min(1.0, base_util), 2),
        rigid_16x16_utilization_pct=round(100.0 * min(1.0, rig_util), 2),
        morph_pe_utilization_pct=round(100.0 * min(1.0, morph_util), 2),
        mode_counts={f'MODE{k}': v for k, v in mode_counts.items()},
        mode_mac_share_pct={
            f'MODE{k}': round(100.0 * v / max(1, tot_macs), 1) for k, v in mode_macs.items()
        },
        decisions=decisions,
    )


def plan_graph_morph_pe(
    fgraph: FrontendGraph,
    *,
    precision_mode: str = 'bf16',
) -> dict[str, Any]:
    """Automatically plan Morphing PE modes (`0/1/2`) for EVERY GEMM/Conv/Attention layer in `fgraph`."""
    layers = extract_gemms_from_frontend_graph(fgraph)
    return plan_layers_morph_pe(layers, precision_mode=precision_mode)


# Representative 25 production blocks (exact shapes from Wave 3A 25-block cross-family matrix)
PRODUCTION_25_BLOCKS: tuple[dict[str, Any], ...] = (
    dict(id='blk01_qwen3_prefill', family='LLM-Prefill', layers=[
        LayerGEMM('qkv', 'linear', 128, 3072, 1024), LayerGEMM('o', 'linear', 128, 1024, 1024),
        LayerGEMM('qk', 'matmul', 128, 128, 128, batch=8), LayerGEMM('av', 'matmul', 128, 128, 128, batch=8),
        LayerGEMM('gate_up', 'linear', 128, 6144, 1024), LayerGEMM('down', 'linear', 128, 1024, 3072),
    ]),
    dict(id='blk02_smollm2_prefill', family='LLM-Prefill', layers=[
        LayerGEMM('qkv', 'linear', 128, 1728, 576), LayerGEMM('o', 'linear', 128, 576, 576),
        LayerGEMM('qk', 'matmul', 128, 128, 64, batch=9), LayerGEMM('av', 'matmul', 128, 64, 128, batch=9),
        LayerGEMM('gate_up', 'linear', 128, 3072, 576), LayerGEMM('down', 'linear', 128, 576, 1536),
    ]),
    dict(id='blk03_clip_text', family='Text-Enc', layers=[
        LayerGEMM('qkv', 'linear', 77, 1536, 512), LayerGEMM('o', 'linear', 77, 512, 512),
        LayerGEMM('qk', 'matmul', 77, 77, 64, batch=8), LayerGEMM('av', 'matmul', 77, 64, 77, batch=8),
        LayerGEMM('fc1', 'linear', 77, 2048, 512), LayerGEMM('fc2', 'linear', 77, 512, 2048),
    ]),
    dict(id='blk04_clip_vision', family='Vision-ViT', layers=[
        LayerGEMM('qkv', 'linear', 197, 2304, 768), LayerGEMM('o', 'linear', 197, 768, 768),
        LayerGEMM('qk', 'matmul', 197, 197, 64, batch=12), LayerGEMM('av', 'matmul', 197, 64, 197, batch=12),
        LayerGEMM('fc1', 'linear', 197, 3072, 768), LayerGEMM('fc2', 'linear', 197, 768, 3072),
    ]),
    dict(id='blk05_tinyclip_text', family='Text-Enc', layers=[
        LayerGEMM('qkv', 'linear', 77, 768, 256), LayerGEMM('o', 'linear', 77, 256, 256),
        LayerGEMM('qk', 'matmul', 77, 77, 64, batch=4), LayerGEMM('av', 'matmul', 77, 64, 77, batch=4),
        LayerGEMM('fc1', 'linear', 77, 1024, 256), LayerGEMM('fc2', 'linear', 77, 256, 1024),
    ]),
    dict(id='blk06_tinyclip_vis', family='Vision-ViT', layers=[
        LayerGEMM('qkv', 'linear', 197, 1152, 384), LayerGEMM('o', 'linear', 197, 384, 384),
        LayerGEMM('qk', 'matmul', 197, 197, 64, batch=6), LayerGEMM('av', 'matmul', 197, 64, 197, batch=6),
        LayerGEMM('fc1', 'linear', 197, 1536, 384), LayerGEMM('fc2', 'linear', 197, 384, 1536),
    ]),
    dict(id='blk07_vit_tiny', family='Vision-ViT', layers=[
        LayerGEMM('qkv', 'linear', 197, 576, 192), LayerGEMM('o', 'linear', 197, 192, 192),
        LayerGEMM('qk', 'matmul', 197, 197, 64, batch=3), LayerGEMM('av', 'matmul', 197, 64, 197, batch=3),
        LayerGEMM('fc1', 'linear', 197, 768, 192), LayerGEMM('fc2', 'linear', 197, 192, 768),
    ]),
    dict(id='blk08_dit_xl2', family='Diffusion-DiT', layers=[
        LayerGEMM('ada', 'linear', 1, 6912, 1152),
        LayerGEMM('qkv', 'linear', 256, 3456, 1152), LayerGEMM('o', 'linear', 256, 1152, 1152),
        LayerGEMM('qk', 'matmul', 256, 256, 72, batch=16), LayerGEMM('av', 'matmul', 256, 72, 256, batch=16),
        LayerGEMM('fc1', 'linear', 256, 4608, 1152), LayerGEMM('fc2', 'linear', 256, 1152, 4608),
    ]),
    dict(id='blk09_visage_dit_v2', family='Diffusion-DiT', layers=[
        LayerGEMM('ada', 'linear', 1, 4608, 768),
        LayerGEMM('qkv', 'linear', 256, 2304, 768), LayerGEMM('o', 'linear', 256, 768, 768),
        LayerGEMM('qk', 'matmul', 256, 256, 64, batch=12), LayerGEMM('av', 'matmul', 256, 64, 256, batch=12),
        LayerGEMM('fc1', 'linear', 256, 3072, 768), LayerGEMM('fc2', 'linear', 256, 768, 3072),
    ]),
    dict(id='blk10_swin_regular', family='Vision-Swin', layers=[
        LayerGEMM('qkv', 'linear', 49, 1152, 384, batch=16), LayerGEMM('o', 'linear', 49, 384, 384, batch=16),
        LayerGEMM('qk', 'matmul', 49, 49, 32, batch=192), LayerGEMM('av', 'matmul', 49, 32, 49, batch=192),
        LayerGEMM('fc1', 'linear', 784, 1536, 384), LayerGEMM('fc2', 'linear', 784, 384, 1536),
    ]),
    dict(id='blk11_swin_shifted', family='Vision-Swin', layers=[
        LayerGEMM('qkv', 'linear', 49, 1152, 384, batch=16), LayerGEMM('o', 'linear', 49, 384, 384, batch=16),
        LayerGEMM('qk', 'matmul', 49, 49, 32, batch=192), LayerGEMM('av', 'matmul', 49, 32, 49, batch=192),
        LayerGEMM('fc1', 'linear', 784, 1536, 384), LayerGEMM('fc2', 'linear', 784, 384, 1536),
    ]),
    dict(id='blk12_smolvlm2_vision', family='VLM-Vision', layers=[
        LayerGEMM('qkv', 'linear', 729, 2304, 768), LayerGEMM('o', 'linear', 729, 768, 768),
        LayerGEMM('qk', 'matmul', 729, 729, 64, batch=12), LayerGEMM('av', 'matmul', 729, 64, 729, batch=12),
        LayerGEMM('fc1', 'linear', 729, 3072, 768), LayerGEMM('fc2', 'linear', 729, 768, 3072),
    ]),
    dict(id='blk13_internvl_vision', family='VLM-Vision', layers=[
        LayerGEMM('qkv', 'linear', 256, 3072, 1024), LayerGEMM('o', 'linear', 256, 1024, 1024),
        LayerGEMM('qk', 'matmul', 256, 256, 64, batch=16), LayerGEMM('av', 'matmul', 256, 64, 256, batch=16),
        LayerGEMM('fc1', 'linear', 256, 4096, 1024), LayerGEMM('fc2', 'linear', 256, 1024, 4096),
    ]),
    dict(id='blk14_internvl_qwen2', family='VLM-LLM', layers=[
        LayerGEMM('qkv', 'linear', 128, 1792, 896), LayerGEMM('o', 'linear', 128, 896, 896),
        LayerGEMM('qk', 'matmul', 128, 128, 64, batch=14), LayerGEMM('av', 'matmul', 128, 64, 128, batch=14),
        LayerGEMM('gate_up', 'linear', 128, 9728, 896), LayerGEMM('down', 'linear', 128, 896, 4864),
    ]),
    dict(id='blk15_qwen3vl_text', family='VLM-LLM', layers=[
        LayerGEMM('qkv', 'linear', 256, 4096, 2048), LayerGEMM('o', 'linear', 256, 2048, 2048),
        LayerGEMM('qk', 'matmul', 256, 256, 128, batch=16), LayerGEMM('av', 'matmul', 256, 128, 256, batch=16),
        LayerGEMM('gate_up', 'linear', 256, 12288, 2048), LayerGEMM('down', 'linear', 256, 2048, 6144),
    ]),
    dict(id='blk16_qwen3vl_vision', family='VLM-Vision', layers=[
        LayerGEMM('qkv', 'linear', 256, 3072, 1024), LayerGEMM('o', 'linear', 256, 1024, 1024),
        LayerGEMM('qk', 'matmul', 256, 256, 64, batch=16), LayerGEMM('av', 'matmul', 256, 64, 256, batch=16),
        LayerGEMM('fc1', 'linear', 256, 4096, 1024), LayerGEMM('fc2', 'linear', 256, 1024, 4096),
    ]),
    dict(id='blk17_uvit_enc', family='Diffusion-UViT', layers=[
        LayerGEMM('qkv', 'linear', 261, 1536, 512), LayerGEMM('o', 'linear', 261, 512, 512),
        LayerGEMM('qk', 'matmul', 261, 261, 64, batch=8), LayerGEMM('av', 'matmul', 261, 64, 261, batch=8),
        LayerGEMM('fc1', 'linear', 261, 2048, 512), LayerGEMM('fc2', 'linear', 261, 512, 2048),
    ]),
    dict(id='blk18_uvit_dec', family='Diffusion-UViT', layers=[
        LayerGEMM('skip', 'linear', 261, 512, 1024),
        LayerGEMM('qkv', 'linear', 261, 1536, 512), LayerGEMM('o', 'linear', 261, 512, 512),
        LayerGEMM('qk', 'matmul', 261, 261, 64, batch=8), LayerGEMM('av', 'matmul', 261, 64, 261, batch=8),
        LayerGEMM('fc1', 'linear', 261, 2048, 512), LayerGEMM('fc2', 'linear', 261, 512, 2048),
    ]),
    dict(id='blk19_modernbert_global', family='Encoder-BERT', layers=[
        LayerGEMM('qkv', 'linear', 256, 2304, 768), LayerGEMM('o', 'linear', 256, 768, 768),
        LayerGEMM('qk', 'matmul', 256, 256, 64, batch=12), LayerGEMM('av', 'matmul', 256, 64, 256, batch=12),
        LayerGEMM('wi', 'linear', 256, 2304, 768), LayerGEMM('wo', 'linear', 256, 768, 1152),
    ]),
    dict(id='blk20_modernbert_local', family='Encoder-BERT', layers=[
        LayerGEMM('qkv', 'linear', 256, 2304, 768), LayerGEMM('o', 'linear', 256, 768, 768),
        LayerGEMM('qk', 'matmul', 256, 128, 64, batch=12), LayerGEMM('av', 'matmul', 256, 64, 128, batch=12),
        LayerGEMM('wi', 'linear', 256, 2304, 768), LayerGEMM('wo', 'linear', 256, 768, 1152),
    ]),
    dict(id='blk21_modernbert_decode_t1', family='LLM-Decode', layers=[
        LayerGEMM('qkv', 'linear', 1, 2304, 768), LayerGEMM('o', 'linear', 1, 768, 768),
        LayerGEMM('qk', 'matmul', 1, 128, 64, batch=12), LayerGEMM('av', 'matmul', 1, 64, 128, batch=12),
        LayerGEMM('wi', 'linear', 1, 2304, 768), LayerGEMM('wo', 'linear', 1, 768, 1152),
    ]),
    dict(id='blk22_whisper_enc', family='Audio-ASR', layers=[
        LayerGEMM('qkv', 'linear', 150, 1536, 512), LayerGEMM('o', 'linear', 150, 512, 512),
        LayerGEMM('qk', 'matmul', 150, 150, 64, batch=8), LayerGEMM('av', 'matmul', 150, 64, 150, batch=8),
        LayerGEMM('fc1', 'linear', 150, 2048, 512), LayerGEMM('fc2', 'linear', 150, 512, 2048),
    ]),
    dict(id='blk23_whisper_dec_t1', family='Audio-Decode', layers=[
        LayerGEMM('qkv', 'linear', 1, 1536, 512), LayerGEMM('o', 'linear', 1, 512, 512),
        LayerGEMM('ca_q', 'linear', 1, 512, 512), LayerGEMM('ca_qk', 'matmul', 1, 150, 64, batch=8),
        LayerGEMM('ca_av', 'matmul', 1, 64, 150, batch=8), LayerGEMM('ca_o', 'linear', 1, 512, 512),
        LayerGEMM('fc1', 'linear', 1, 2048, 512), LayerGEMM('fc2', 'linear', 1, 512, 2048),
    ]),
    dict(id='blk24_visage_vae_enc', family='CNN-VAE', layers=[
        LayerGEMM('conv1', 'conv2d', 1024, 128, 1152), LayerGEMM('conv2', 'conv2d', 1024, 128, 1152),
    ]),
    dict(id='blk25_visage_vae_dec', family='CNN-VAE', layers=[
        LayerGEMM('conv1', 'conv2d', 1024, 256, 2304), LayerGEMM('conv2', 'conv2d', 1024, 128, 2304),
    ]),
)


def evaluate_production_25_blocks(*, precision_mode: str = 'bf16') -> dict[str, Any]:
    """Evaluate Morphing PE planner across ALL 25 production representative blocks."""
    rows: list[dict[str, Any]] = []
    tot_c1 = tot_rig = tot_morph = tot_macs = 0
    for blk in PRODUCTION_25_BLOCKS:
        res = plan_layers_morph_pe(blk['layers'], precision_mode=precision_mode)
        tot_c1 += res['base_pe_cycles']
        tot_rig += res['rigid_16x16_pe_cycles']
        tot_morph += res['morph_pe_cycles']
        tot_macs += res['total_useful_macs']
        rows.append(dict(
            id=blk['id'],
            family=blk['family'],
            base_pe_cycles=res['base_pe_cycles'],
            rigid_16x16_pe_cycles=res['rigid_16x16_pe_cycles'],
            morph_pe_cycles=res['morph_pe_cycles'],
            speedup_vs_c1=res['speedup_vs_c1'],
            speedup_vs_rigid16=res['speedup_vs_rigid16'],
            base_util_pct=res['base_pe_utilization_pct'],
            rigid16_util_pct=res['rigid_16x16_utilization_pct'],
            morph_util_pct=res['morph_pe_utilization_pct'],
            mode_counts=res['mode_counts'],
        ))
    geomean_vs_c1 = math.exp(sum(math.log(r['speedup_vs_c1']) for r in rows) / len(rows))
    geomean_vs_rig = math.exp(sum(math.log(r['speedup_vs_rigid16']) for r in rows) / len(rows))
    return dict(
        precision_mode=precision_mode,
        num_blocks=len(rows),
        total_useful_macs=tot_macs,
        total_c1_pe_cycles=tot_c1,
        total_rigid_16x16_pe_cycles=tot_rig,
        total_morph_pe_cycles=tot_morph,
        aggregate_speedup_vs_c1=round(tot_c1 / max(1, tot_morph), 3),
        aggregate_speedup_vs_rigid16=round(tot_rig / max(1, tot_morph), 3),
        geomean_speedup_vs_c1=round(geomean_vs_c1, 3),
        geomean_speedup_vs_rigid16=round(geomean_vs_rig, 3),
        blocks=rows,
    )


# ===========================================================================
# Wave 5A Pillar 1: Bit-Exact Wave 3B `device_morph_pe_256_top.sv` Hardware
# Frame Encoder, Operand/Weight/Scale Packer & Live Verilator Verification
# ===========================================================================

MORPH_PE_HEADER_BYTES = 32
MORPH_PE_CYCLE_REC_BYTES = 376

# Hardware tile dimensions per (mode, is_int8) matching `device_morph_pe_256_top.sv`:
#   is_int8=0 (BFP/W4-g32, 256 MAC/cyc): MODE0=16x16, MODE1=4x64,  MODE2=4x16x4K
#   is_int8=1 (WP486 INT8, 512 MAC/cyc): MODE0=16x32, MODE1=4x128, MODE2=4x32x4K
MORPH_PE_HW_TILE_SHAPES: dict[tuple[int, bool], tuple[int, int, int, int]] = {
    # (mode, is_int8) -> (tm, tn, k_par, expected_out_rows)
    (0, False): (16, 16, 1, 16),
    (1, False): (4, 64, 1, 16),
    (2, False): (4, 16, 4, 4),
    (0, True):  (16, 32, 1, 32),
    (1, True):  (4, 128, 1, 32),
    (2, True):  (4, 32, 4, 8),
}

CTRL_SFIRST = 1 << 0
CTRL_SLAST  = 1 << 1
CTRL_TFIRST = 1 << 2
CTRL_TLAST  = 1 << 3


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to RNE BF16 uint16 matching `device_bfp_group_aligner.sv`."""
    arr = np.ascontiguousarray(x, dtype='<f4')
    u = arr.view('<u4')
    r = u.astype(np.uint64) + np.uint64(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)).astype(np.uint64)
    return (r >> np.uint64(16)).astype('<u2')


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    """Widen BF16 uint16 array to exact FP32."""
    return (np.ascontiguousarray(b, dtype='<u2').astype('<u4') << np.uint32(16)).view('<f4')


def quantize_w4_g32(
    w_f32: np.ndarray,
    *,
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-group W4-g32 quantization matching `device_bfp_group_aligner.sv`.

    Args:
        w_f32: weight matrix of shape `(K, N)` where `K % group_size == 0`.
        group_size: K-stripe group size (`>= 16`, typically `32`).

    Returns:
        `(w4_s4, scale_bf16_u16, w_dequant_f32)` with shapes:
          - `w4_s4`: `int8` `(K, N)` in `[-7, +7]` (strictly within 4-bit signed `[-8..+7]`)
          - `scale_bf16_u16`: `uint16` `(K // group_size, N)` positive RNE BF16 group scales
          - `w_dequant_f32`: `float32` `(K, N)` exact `w4_s4 * bf16_to_f32(scale)` reference
    """
    if group_size < 16:
        raise ValueError(f'W4 group_size must be >= 16 for collision-free 4x4 FP32 drain, got {group_size}')
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] % group_size != 0:
        raise ValueError(f'Expected 2D weight (K, N) with K % {group_size} == 0, got {w.shape}')
    k_dim, n_dim = w.shape
    n_grp = k_dim // group_size
    wg = w.reshape(n_grp, group_size, n_dim)
    amax = np.max(np.abs(wg), axis=1)  # (n_grp, N)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    scale_bf16 = f32_to_bf16_u16(scale_f32)
    scale_q_f32 = bf16_u16_to_f32(scale_bf16)
    safe_scale = np.where(scale_q_f32 > 0.0, scale_q_f32, np.float32(1.0))
    q = np.rint(wg / safe_scale[:, None, :]).clip(-7.0, 7.0).astype(np.int8)
    q = np.where(scale_q_f32[:, None, :] > 0.0, q, np.int8(0))
    w_deq = (q.astype(np.float32) * scale_q_f32[:, None, :]).reshape(k_dim, n_dim)
    return q.reshape(k_dim, n_dim), scale_bf16, w_deq


def validate_morph_pe_hw_header(
    mode: int,
    is_int8: int | bool,
    is_w4: int | bool,
    num_stripes: int,
    stripe_k: int,
    exp_rows: int,
) -> None:
    """Strict pre-pack contract validator matching `device_morph_pe_256_top.sv` & `sim_pe_main.cpp`."""
    if not isinstance(mode, int) or mode not in (0, 1, 2):
        raise ValueError(f'Morph-PE mode must be 0, 1, or 2; got {mode!r}')
    i8 = int(bool(is_int8))
    w4 = int(bool(is_w4))
    if i8 and w4:
        raise ValueError('Morph-PE hardware forbids setting both is_int8=1 and is_w4=1 simultaneously')
    if num_stripes < 1 or num_stripes > 65535:
        raise ValueError(f'Morph-PE num_stripes out of range [1, 65535]: {num_stripes}')
    if i8:
        if num_stripes != 1:
            raise ValueError(f'Morph-PE INT8 mode requires num_stripes==1, got {num_stripes}')
        if stripe_k < 1 or stripe_k > 65535:
            raise ValueError(f'Morph-PE INT8 stripe_k out of range [1, 65535]: {stripe_k}')
    else:
        if stripe_k < 16 or stripe_k > 65535:
            raise ValueError(
                f'Morph-PE BFP/W4 stripe_k must be >= 16 (16-cycle amortized 4x4 FP32 drain), got {stripe_k}'
            )
    expected_rows = MORPH_PE_HW_TILE_SHAPES[(mode, bool(i8))][3]
    if exp_rows != expected_rows:
        raise ValueError(
            f'Morph-PE exp_rows mismatch for mode={mode}, is_int8={i8}: expected {expected_rows}, got {exp_rows}'
        )


def encode_morph_pe_header(
    mode: int,
    is_int8: int | bool,
    is_w4: int | bool,
    num_stripes: int,
    stripe_k: int,
    exp_rows: int,
) -> bytes:
    """Encode 32-byte Wave 3B `device_morph_pe_256_top` tile command header with strict pre-pack validation."""
    validate_morph_pe_hw_header(mode, is_int8, is_w4, num_stripes, stripe_k, exp_rows)
    return struct.pack('<8I', mode, int(bool(is_int8)), int(bool(is_w4)), num_stripes, stripe_k, exp_rows, 0, 0)


def decode_morph_pe_header(hdr_bytes: bytes) -> dict[str, int]:
    """Decode & validate 32-byte Wave 3B `device_morph_pe_256_top` tile command header."""
    if len(hdr_bytes) != MORPH_PE_HEADER_BYTES:
        raise ValueError(f'Expected {MORPH_PE_HEADER_BYTES}B Morph-PE header, got {len(hdr_bytes)}B')
    mode, is_int8, is_w4, num_stripes, stripe_k, exp_rows, rsv0, rsv1 = struct.unpack('<8I', hdr_bytes)
    if rsv0 != 0 or rsv1 != 0:
        raise ValueError(f'Morph-PE reserved header words must be 0, got ({rsv0}, {rsv1})')
    validate_morph_pe_hw_header(mode, is_int8, is_w4, num_stripes, stripe_k, exp_rows)
    return dict(
        mode=mode, is_int8=is_int8, is_w4=is_w4,
        num_stripes=num_stripes, stripe_k=stripe_k, exp_rows=exp_rows,
    )


def pack_morph_pe_tile_int8(mode: int, a_i8: np.ndarray, b_i8: np.ndarray) -> tuple[bytes, int]:
    """Vectorized bit-exact hardware packer for ONE WP486 INT8 tile command (`512 MAC/cyc`).

    Shapes:
      - `mode=0` (`16x32`):   `a_i8=(16, K)`, `b_i8=(K, 32)`  -> `32` out rows
      - `mode=1` (`4x128`):   `a_i8=(4, K)`,  `b_i8=(K, 128)` -> `32` out rows
      - `mode=2` (`4x32x4K`): `a_i8=(4, K)`,  `b_i8=(K, 32)` (`K % 4 == 0`) -> `8` out rows
    """
    tm, tn, k_par, exp_rows = MORPH_PE_HW_TILE_SHAPES[(mode, True)]
    if a_i8.dtype != np.int8 or b_i8.dtype != np.int8:
        raise ValueError(f'INT8 packer requires int8 arrays, got {a_i8.dtype}, {b_i8.dtype}')
    if a_i8.shape[0] != tm or b_i8.shape[1] != tn or a_i8.shape[1] != b_i8.shape[0]:
        raise ValueError(f'Mode {mode} INT8 shape mismatch: A={a_i8.shape}, B={b_i8.shape}, expected ({tm},K)x(K,{tn})')
    k_tot = int(a_i8.shape[1])
    if k_tot == 0 or k_tot % k_par != 0:
        raise ValueError(f'Mode {mode} INT8 requires K > 0 and K % {k_par} == 0, got K={k_tot}')
    k_per_tile = k_tot // k_par

    hdr = encode_morph_pe_header(mode, 1, 0, 1, k_per_tile, exp_rows)
    a_u8 = a_i8.view(np.uint8).astype(np.uint16)
    b_u8 = b_i8.view(np.uint8).astype(np.uint16)

    rec_dtype = np.dtype([
        ('a_data', '<u2', (4, 4)),
        ('a_exp',  'u1',  (4, 4)),
        ('b_data', '<u2', (4, 16)),
        ('b_exp',  'u1',  (4, 16)),
        ('b_sc',   '<u2', (4, 16)),
        ('flags',  '<u4'),
        ('pad',    '<u4'),
    ])
    assert rec_dtype.itemsize == MORPH_PE_CYCLE_REC_BYTES
    recs = np.zeros(k_per_tile, dtype=rec_dtype)

    if mode == 0:
        recs['a_data'] = a_u8.T.reshape(k_per_tile, 4, 4)
        recs['b_data'][:, 0, :] = (b_u8[:, 16:32] << 8) | b_u8[:, 0:16]
    elif mode == 1:
        recs['a_data'][:, 0, :] = a_u8.T
        b_tiles = b_u8.reshape(k_per_tile, 4, 32)
        recs['b_data'] = (b_tiles[:, :, 16:32] << 8) | b_tiles[:, :, 0:16]
    else:  # mode == 2 (4x32x4K)
        a_4k = a_u8.reshape(4, 4, k_per_tile).transpose(2, 1, 0)  # (k_per_tile, t=4, r=4)
        recs['a_data'] = a_4k
        b_4k = b_u8.reshape(4, k_per_tile, 32).transpose(1, 0, 2)  # (k_per_tile, t=4, 32)
        recs['b_data'] = (b_4k[:, :, 16:32] << 8) | b_4k[:, :, 0:16]

    flags = np.full(k_per_tile, CTRL_TFIRST | CTRL_TLAST, dtype=np.uint32)
    flags[0] |= CTRL_SFIRST
    flags[-1] |= CTRL_SLAST
    recs['flags'] = flags
    return hdr + recs.tobytes(), exp_rows


def pack_morph_pe_tile_bfp(
    mode: int,
    a_bf16: np.ndarray,
    b_bf16: np.ndarray | None = None,
    *,
    k_group: int = 16,
    is_w4: bool = False,
    b_w4_s4: np.ndarray | None = None,
    b_w4_scale_bf16: np.ndarray | None = None,
) -> tuple[bytes, int]:
    """Vectorized bit-exact hardware packer for ONE BFP/BF16 or W4-g32 tile command (`256 MAC/cyc`).

    Shapes:
      - `mode=0` (`16x16`):   `a_bf16=(16, K)`, `b=(K, 16)`  -> `16` out rows
      - `mode=1` (`4x64`):    `a_bf16=(4, K)`,  `b=(K, 64)`  -> `16` out rows
      - `mode=2` (`4x16x4K`): `a_bf16=(4, K)`,  `b=(K, 16)` (`K % (4*k_group) == 0`) -> `4` out rows
    """
    tm, tn, k_par, exp_rows = MORPH_PE_HW_TILE_SHAPES[(mode, False)]
    if a_bf16.dtype != np.uint16 or a_bf16.shape[0] != tm:
        raise ValueError(f'Mode {mode} BFP A shape/dtype mismatch: {a_bf16.shape} {a_bf16.dtype}')
    k_tot = int(a_bf16.shape[1])
    if k_tot == 0 or k_tot % (k_par * k_group) != 0:
        raise ValueError(f'Mode {mode} requires K % ({k_par}*{k_group}) == 0, got K={k_tot}')
    k_per_tile = k_tot // k_par
    num_stripes = k_per_tile // k_group

    if is_w4:
        if b_w4_s4 is None or b_w4_scale_bf16 is None:
            raise ValueError('is_w4=True requires b_w4_s4 and b_w4_scale_bf16')
        if b_w4_s4.shape != (k_tot, tn):
            raise ValueError(f'W4 b_w4_s4 shape mismatch: {b_w4_s4.shape}, expected ({k_tot}, {tn})')
        if b_w4_scale_bf16.shape != (k_tot // k_group, tn):
            raise ValueError(
                f'W4 b_w4_scale_bf16 shape mismatch: {b_w4_scale_bf16.shape}, expected ({k_tot // k_group}, {tn})'
            )
    else:
        if b_bf16 is None or b_bf16.dtype != np.uint16 or b_bf16.shape != (k_tot, tn):
            raise ValueError(f'Mode {mode} BFP B shape/dtype mismatch: expected uint16 ({k_tot}, {tn})')

    hdr = encode_morph_pe_header(mode, 0, int(is_w4), num_stripes, k_group, exp_rows)
    n_cyc = num_stripes * k_group

    rec_dtype = np.dtype([
        ('a_data', '<u2', (4, 4)),
        ('a_exp',  'u1',  (4, 4)),
        ('b_data', '<u2', (4, 16)),
        ('b_exp',  'u1',  (4, 16)),
        ('b_sc',   '<u2', (4, 16)),
        ('flags',  '<u4'),
        ('pad',    '<u4'),
    ])
    recs = np.zeros((num_stripes, k_group), dtype=rec_dtype)

    if mode == 0:
        a_s = a_bf16.reshape(4, 4, num_stripes, k_group)
        recs['a_data'] = a_s.transpose(2, 3, 0, 1)
        a_ex = ((a_s >> np.uint16(7)) & np.uint16(0xFF)).max(axis=3).astype(np.uint8)  # (4,4,S)
        recs['a_exp'] = np.broadcast_to(a_ex.transpose(2, 0, 1)[:, None, :, :], (num_stripes, k_group, 4, 4))
        if is_w4:
            bw = (b_w4_s4.astype(np.int32) & 0xF).astype(np.uint16).reshape(num_stripes, k_group, 16)
            recs['b_data'][:, :, 0, :] = bw
            recs['b_sc'][:, :, 0, :] = b_w4_scale_bf16[:, None, :]
        else:
            bs = b_bf16.reshape(num_stripes, k_group, 16)
            recs['b_data'][:, :, 0, :] = bs
            b_ex = ((bs >> np.uint16(7)) & np.uint16(0xFF)).max(axis=1).astype(np.uint8)  # (S, 16)
            recs['b_exp'][:, :, 0, :] = b_ex[:, None, :]
    elif mode == 1:
        a_s = a_bf16.reshape(4, num_stripes, k_group)
        recs['a_data'][:, :, 0, :] = a_s.transpose(1, 2, 0)
        a_ex = ((a_s >> np.uint16(7)) & np.uint16(0xFF)).max(axis=2).astype(np.uint8)  # (4, S)
        recs['a_exp'][:, :, 0, :] = a_ex.T[:, None, :]
        if is_w4:
            bw = (b_w4_s4.astype(np.int32) & 0xF).astype(np.uint16).reshape(num_stripes, k_group, 4, 16)
            recs['b_data'] = bw
            sc = b_w4_scale_bf16.reshape(num_stripes, 4, 16)
            recs['b_sc'] = sc[:, None, :, :]
        else:
            bs = b_bf16.reshape(num_stripes, k_group, 4, 16)
            recs['b_data'] = bs
            b_ex = ((bs >> np.uint16(7)) & np.uint16(0xFF)).max(axis=1).astype(np.uint8)  # (S, 4, 16)
            recs['b_exp'] = b_ex[:, None, :, :]
    else:  # mode == 2 (4x16x4K)
        a_s = a_bf16.reshape(4, 4, num_stripes, k_group)  # (r=4, t=4, S, kg)
        recs['a_data'] = a_s.transpose(2, 3, 1, 0)
        a_ex = ((a_s >> np.uint16(7)) & np.uint16(0xFF)).max(axis=3).astype(np.uint8)  # (r=4, t=4, S)
        recs['a_exp'] = np.broadcast_to(a_ex.transpose(2, 1, 0)[:, None, :, :], (num_stripes, k_group, 4, 4))
        if is_w4:
            bw = (b_w4_s4.astype(np.int32) & 0xF).astype(np.uint16).reshape(4, num_stripes, k_group, 16)
            recs['b_data'] = bw.transpose(1, 2, 0, 3)
            sc = b_w4_scale_bf16.reshape(4, num_stripes, 16).transpose(1, 0, 2)  # (S, t=4, 16)
            recs['b_sc'] = sc[:, None, :, :]
        else:
            bs = b_bf16.reshape(4, num_stripes, k_group, 16)
            recs['b_data'] = bs.transpose(1, 2, 0, 3)
            b_ex = ((bs >> np.uint16(7)) & np.uint16(0xFF)).max(axis=2).astype(np.uint8)  # (t=4, S, 16)
            recs['b_exp'] = b_ex.transpose(1, 0, 2)[:, None, :, :]

    flags = np.zeros((num_stripes, k_group), dtype=np.uint32)
    flags[:, 0] |= CTRL_SFIRST
    flags[:, -1] |= CTRL_SLAST
    flags[0, :] |= CTRL_TFIRST
    flags[-1, :] |= CTRL_TLAST
    recs['flags'] = flags
    assert recs.size == n_cyc
    return hdr + recs.reshape(n_cyc).tobytes(), exp_rows


def decode_morph_pe_tile_int8(raw_u32: np.ndarray, mode: int) -> np.ndarray:
    """Decode `device_morph_pe_256_top` INT8 tile output stream into `(tm, tn)` signed INT32."""
    arr = raw_u32.view('<i4').reshape(-1, 16)
    if mode == 0:
        out = np.zeros((16, 32), dtype=np.int32)
        for t in range(4):
            for r in range(4):
                out[t * 4 + r, 0:16] = arr[t * 8 + r * 2 + 0]
                out[t * 4 + r, 16:32] = arr[t * 8 + r * 2 + 1]
        return out
    if mode == 1:
        out = np.zeros((4, 128), dtype=np.int32)
        for t in range(4):
            for r in range(4):
                out[r, t * 32:t * 32 + 16] = arr[t * 8 + r * 2 + 0]
                out[r, t * 32 + 16:t * 32 + 32] = arr[t * 8 + r * 2 + 1]
        return out
    if mode == 2:
        out = np.zeros((4, 32), dtype=np.int32)
        for r in range(4):
            out[r, 0:16] = arr[r * 2 + 0]
            out[r, 16:32] = arr[r * 2 + 1]
        return out
    raise ValueError(f'Unknown Morph-PE mode {mode}')


def decode_morph_pe_tile_bfp(raw_u32: np.ndarray, mode: int) -> np.ndarray:
    """Decode `device_morph_pe_256_top` BFP/W4 tile output stream into `(tm, tn)` FP32."""
    arr = raw_u32.view('<f4').reshape(-1, 16)
    if mode == 0:
        return arr.reshape(16, 16)
    if mode == 1:
        out = np.zeros((4, 64), dtype=np.float32)
        for t in range(4):
            out[:, t * 16:(t + 1) * 16] = arr[t * 4:(t + 1) * 4]
        return out
    if mode == 2:
        return arr.reshape(4, 16)
    raise ValueError(f'Unknown Morph-PE mode {mode}')


@dataclass(frozen=True)
class MorphPEHardwareSlice:
    """One logical GEMM workload packed inside a `MorphPEHardwareBundle`."""

    name: str
    mode: int
    precision_mode: str      # 'int8', 'bf16', or 'w4_g32'
    m: int
    n: int
    k: int
    m_pad: int
    n_pad: int
    k_pad: int
    k_group: int
    tiles: tuple[tuple[int, int, int], ...]  # (m0, n0, exp_rows)
    reference: np.ndarray                     # int64 (INT8) or float32 (BFP/W4 quantized ref)
    fp32_unquant_ref: np.ndarray | None = None


@dataclass
class MorphPEHardwareBundle:
    """Self-contained Wave 3B `device_morph_pe_256_top` hardware stimulus stream (1+ back-to-back GEMMs)."""

    name: str
    stim_bytes: bytes
    slices: tuple[MorphPEHardwareSlice, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_tile_cmds(self) -> int:
        return sum(len(s.tiles) for s in self.slices)

    @property
    def modes_used(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(s.mode for s in self.slices))

    def write_stim(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.stim_bytes)
        return path


def _select_hw_mode_for_gemm(m: int, n: int, k: int, precision_mode: str) -> int:
    """Select optimal `device_morph_pe_256_top` hardware mode (`0/1/2`) accounting for real WP486/BFP tiles."""
    is_i8 = (precision_mode == 'int8')
    k_grp = 1 if is_i8 else (32 if precision_mode == 'w4_g32' else 16)
    best_mode = 0
    best_cyc = 1 << 60
    for mode in (0, 1, 2):
        tm, tn, k_par, _ = MORPH_PE_HW_TILE_SHAPES[(mode, is_i8)]
        k_align = k_par * k_grp
        k_pad = _align(max(1, k), k_align)
        m_tiles = _ceil_div(max(1, m), tm)
        n_tiles = _ceil_div(max(1, n), tn)
        drain = 28 if (mode == 2 and not is_i8) else (16 if not is_i8 else (8 if mode == 2 else 32))
        cyc = m_tiles * n_tiles * (k_pad // k_par + drain)
        if cyc < best_cyc:
            best_cyc = cyc
            best_mode = mode
    return best_mode


def compile_gemm_to_morph_pe_hw(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    *,
    precision_mode: str = 'bf16',
    mode: int | None = None,
    k_group: int | None = None,
    name: str = 'gemm',
) -> MorphPEHardwareBundle:
    """Compile a 2D GEMM `(M, K) x (K, N)` into a bit-exact Wave 3B `device_morph_pe_256_top` stimulus bundle."""
    if precision_mode not in ('int8', 'bf16', 'bfp', 'w4_g32'):
        raise ValueError(f'Unsupported Morph-PE precision_mode={precision_mode!r}')
    norm_prec = 'bf16' if precision_mode == 'bfp' else precision_mode
    is_i8 = (norm_prec == 'int8')
    is_w4 = (norm_prec == 'w4_g32')
    if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(f'Expected compatible 2D GEMM A={a_arr.shape}, B={b_arr.shape}')
    m, k = int(a_arr.shape[0]), int(a_arr.shape[1])
    n = int(b_arr.shape[1])

    chosen_mode = _select_hw_mode_for_gemm(m, n, k, norm_prec) if mode is None else int(mode)
    if chosen_mode not in (0, 1, 2):
        raise ValueError(f'Invalid Morph-PE mode {chosen_mode}')
    tm, tn, k_par, _ = MORPH_PE_HW_TILE_SHAPES[(chosen_mode, is_i8)]

    kg = 1 if is_i8 else (32 if is_w4 else (16 if k_group is None else int(k_group)))
    if not is_i8 and kg < 16:
        raise ValueError(f'BFP/W4 k_group must be >= 16, got {kg}')

    m_pad = _align(m, tm)
    n_pad = _align(n, tn)
    k_pad = _align(k, k_par * kg)

    stim = bytearray()
    tiles: list[tuple[int, int, int]] = []

    if is_i8:
        a_i8 = np.ascontiguousarray(a_arr, dtype=np.int8)
        b_i8 = np.ascontiguousarray(b_arr, dtype=np.int8)
        ap = np.zeros((m_pad, k_pad), dtype=np.int8)
        bp = np.zeros((k_pad, n_pad), dtype=np.int8)
        ap[:m, :k] = a_i8
        bp[:k, :n] = b_i8
        for m0 in range(0, m_pad, tm):
            for n0 in range(0, n_pad, tn):
                tb, er = pack_morph_pe_tile_int8(chosen_mode, ap[m0:m0 + tm, :], bp[:, n0:n0 + tn])
                stim.extend(tb)
                tiles.append((m0, n0, er))
        ref = a_i8.astype(np.int64) @ b_i8.astype(np.int64)
        fp32_unq = None
    elif is_w4:
        a_f32 = np.ascontiguousarray(a_arr, dtype=np.float32)
        b_f32 = np.ascontiguousarray(b_arr, dtype=np.float32)
        ap_f = np.zeros((m_pad, k_pad), dtype=np.float32)
        bp_f = np.zeros((k_pad, n_pad), dtype=np.float32)
        ap_f[:m, :k] = a_f32
        bp_f[:k, :n] = b_f32
        ap_bf16 = f32_to_bf16_u16(ap_f)
        bw4_s4, bw4_sc, bw4_deq = quantize_w4_g32(bp_f, group_size=kg)
        for m0 in range(0, m_pad, tm):
            for n0 in range(0, n_pad, tn):
                tb, er = pack_morph_pe_tile_bfp(
                    chosen_mode, ap_bf16[m0:m0 + tm, :], None,
                    k_group=kg, is_w4=True,
                    b_w4_s4=bw4_s4[:, n0:n0 + tn],
                    b_w4_scale_bf16=bw4_sc[:, n0:n0 + tn],
                )
                stim.extend(tb)
                tiles.append((m0, n0, er))
        ref = (bf16_u16_to_f32(ap_bf16[:m, :k]).astype(np.float64) @ bw4_deq[:k, :n].astype(np.float64)).astype(np.float32)
        fp32_unq = (a_f32.astype(np.float64) @ b_f32.astype(np.float64)).astype(np.float32)
    else:
        a_f32 = np.ascontiguousarray(a_arr, dtype=np.float32)
        b_f32 = np.ascontiguousarray(b_arr, dtype=np.float32)
        ap_f = np.zeros((m_pad, k_pad), dtype=np.float32)
        bp_f = np.zeros((k_pad, n_pad), dtype=np.float32)
        ap_f[:m, :k] = a_f32
        bp_f[:k, :n] = b_f32
        ap_bf16 = f32_to_bf16_u16(ap_f)
        bp_bf16 = f32_to_bf16_u16(bp_f)
        for m0 in range(0, m_pad, tm):
            for n0 in range(0, n_pad, tn):
                tb, er = pack_morph_pe_tile_bfp(
                    chosen_mode, ap_bf16[m0:m0 + tm, :], bp_bf16[:, n0:n0 + tn],
                    k_group=kg, is_w4=False,
                )
                stim.extend(tb)
                tiles.append((m0, n0, er))
        ref = (bf16_u16_to_f32(ap_bf16[:m, :k]).astype(np.float64) @ bf16_u16_to_f32(bp_bf16[:k, :n]).astype(np.float64)).astype(np.float32)
        fp32_unq = (a_f32.astype(np.float64) @ b_f32.astype(np.float64)).astype(np.float32)

    sl = MorphPEHardwareSlice(
        name=name, mode=chosen_mode, precision_mode=norm_prec,
        m=m, n=n, k=k, m_pad=m_pad, n_pad=n_pad, k_pad=k_pad, k_group=kg,
        tiles=tuple(tiles), reference=ref, fp32_unquant_ref=fp32_unq,
    )
    return MorphPEHardwareBundle(
        name=name,
        stim_bytes=bytes(stim),
        slices=(sl,),
        meta=dict(precision_mode=norm_prec, mode=chosen_mode, m=m, n=n, k=k, tiles=len(tiles)),
    )


def concat_morph_pe_hw_bundles(
    bundles: list[MorphPEHardwareBundle],
    *,
    name: str = 'dynamic_morph_stream',
) -> MorphPEHardwareBundle:
    """Concatenate multiple `MorphPEHardwareBundle`s into ONE zero-reconfig hardware stream."""
    if not bundles:
        raise ValueError('Cannot concatenate empty list of MorphPEHardwareBundles')
    stim = bytearray()
    slices: list[MorphPEHardwareSlice] = []
    for b in bundles:
        stim.extend(b.stim_bytes)
        slices.extend(b.slices)
    return MorphPEHardwareBundle(
        name=name,
        stim_bytes=bytes(stim),
        slices=tuple(slices),
        meta=dict(
            num_slices=len(slices),
            modes=[s.mode for s in slices],
            precisions=[s.precision_mode for s in slices],
        ),
    )


def compile_frontend_graph_linear_to_morph_pe_hw(
    fgraph: FrontendGraph,
    runtime_inputs: dict[str, np.ndarray],
    *,
    precision_mode: str = 'bf16',
    mode: int | None = None,
    name: str | None = None,
) -> MorphPEHardwareBundle:
    """Compile a generic PyTorch/ONNX linear (`Y = X @ W^T`) `FrontendGraph` directly to Wave 3B Morph-PE HW!

    Zero model specialization: extracts `linear` node, reads constant weight `W[N, K]` directly from
    `fgraph.constants`, binds runtime activation `X[M, K]`, auto-selects `MODE=0/1/2` (or honors `mode`),
    and emits a ready-to-run `MorphPEHardwareBundle`.
    """
    lin_nodes = [nd for nd in fgraph.nodes if nd.op in ('linear', 'matmul')]
    if not lin_nodes:
        raise ValueError('FrontendGraph contains no linear/matmul node for Morph-PE hardware lowering')
    nd = lin_nodes[0]
    x_name, w_name = nd.inputs[0], nd.inputs[1]
    if x_name not in runtime_inputs:
        raise ValueError(f'Linear/MatMul input {x_name!r} not in runtime_inputs {list(runtime_inputs.keys())}')
    if w_name not in fgraph.constants:
        raise ValueError(f'Linear/MatMul weight {w_name!r} not found in fgraph.constants')
    x_raw = np.asarray(runtime_inputs[x_name])
    w_raw = np.asarray(fgraph.constants[w_name])
    trans_b = (nd.op == 'linear') or bool(nd.attrs.get('transB', False))
    if trans_b:
        k_dim = int(w_raw.shape[1])
        b_mat = np.ascontiguousarray(w_raw.T)  # (K, N)
    else:
        k_dim = int(w_raw.shape[0])
        b_mat = np.ascontiguousarray(w_raw)    # (K, N)
    a_mat = x_raw.reshape(-1, k_dim)
    return compile_gemm_to_morph_pe_hw(
        a_mat, b_mat, precision_mode=precision_mode, mode=mode, name=name or f'morph_{nd.output}',
    )


def run_morph_pe_hw_verilator(
    bundle: MorphPEHardwareBundle,
    work_dir: Path,
    *,
    pe_bin: Path | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Execute `MorphPEHardwareBundle` LIVE on Wave 3B Verilator `Vopennpu_matrix` and verify output!"""
    if pe_bin is None or not pe_bin.is_file():
        raise FileNotFoundError(f'Wave 3B Morph-PE Verilator binary not found: {pe_bin}')
    cdir = Path(work_dir) / bundle.name
    cdir.mkdir(parents=True, exist_ok=True)
    stim_p = cdir / 'stim.bin'
    out_p = cdir / 'out.bin'
    bundle.write_stim(stim_p)

    r = subprocess.run([str(pe_bin), str(stim_p), str(out_p)], capture_output=True, text=True, timeout=timeout_s)
    m_re = re.search(r'MORPH_PE_PASS cmds=(\d+) total_cycles=(\d+)', r.stdout)
    if r.returncode != 0 or m_re is None:
        raise RuntimeError(
            f'Morph-PE Verilator FAIL ({bundle.name}): rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()}'
        )
    cmds_exec = int(m_re.group(1))
    total_cycles = int(m_re.group(2))
    raw_u32 = np.frombuffer(out_p.read_bytes(), dtype='<u4')

    off = 0
    slice_reports: list[dict[str, Any]] = []
    all_ok = True
    tot_c1_cyc = 0
    tot_rig16_cyc = 0

    for sl in bundle.slices:
        is_i8 = (sl.precision_mode == 'int8')
        tm, tn, _, _ = MORPH_PE_HW_TILE_SHAPES[(sl.mode, is_i8)]
        got_full = np.zeros((sl.m_pad, sl.n_pad), dtype=np.int32 if is_i8 else np.float32)
        for m0, n0, er in sl.tiles:
            chunk = raw_u32[off:off + er * 16]
            off += er * 16
            if is_i8:
                got_full[m0:m0 + tm, n0:n0 + tn] = decode_morph_pe_tile_int8(chunk, sl.mode)
            else:
                got_full[m0:m0 + tm, n0:n0 + tn] = decode_morph_pe_tile_bfp(chunk, sl.mode)
        got = got_full[:sl.m, :sl.n]
        base_c = _ceil_div(sl.m, 8) * _ceil_div(sl.n, 16) * sl.k
        rig_c = _ceil_div(sl.m, 16) * _ceil_div(sl.n, 16) * sl.k
        tot_c1_cyc += base_c
        tot_rig16_cyc += rig_c

        if is_i8:
            exact = bool(np.array_equal(got.astype(np.int64), sl.reference))
            max_abs = int(np.max(np.abs(got.astype(np.int64) - sl.reference))) if got.size else 0
            ok = exact
            rep = dict(
                name=sl.name, mode=sl.mode, precision_mode='int8',
                shape=[sl.m, sl.n, sl.k], tiles=len(sl.tiles),
                exact_0ulp=exact, max_abs_err=max_abs, cos_sim=1.0 if exact else 0.0,
                rel_l2=0.0 if exact else 1.0, nan_inf=False, ok=ok,
            )
        else:
            g = got.astype(np.float64).ravel()
            rf = sl.reference.astype(np.float64).ravel()
            nan_inf = bool(np.any(~np.isfinite(g)))
            diff = g - rf
            nr = float(np.linalg.norm(rf)) + 1e-30
            ng = float(np.linalg.norm(g)) + 1e-30
            cos_sim = float(np.dot(g, rf) / (ng * nr)) if not nan_inf else 0.0
            rel_l2 = float(np.linalg.norm(diff) / nr) if not nan_inf else float('inf')
            max_abs = float(np.max(np.abs(diff))) if (not nan_inf and diff.size) else float('inf')
            g2, r2 = got.reshape(sl.m, sl.n), sl.reference.reshape(sl.m, sl.n)
            top1_ok = bool(np.all(np.argmax(g2, axis=-1) == np.argmax(r2, axis=-1))) if (not nan_inf and sl.n > 1) else True
            cos_unq = None
            if sl.fp32_unquant_ref is not None and not nan_inf:
                ru = sl.fp32_unquant_ref.astype(np.float64).ravel()
                cos_unq = round(float(np.dot(g, ru) / (ng * (float(np.linalg.norm(ru)) + 1e-30))), 7)
            ok = (not nan_inf) and cos_sim >= 0.9999 and rel_l2 <= 1e-2
            rep = dict(
                name=sl.name, mode=sl.mode, precision_mode=sl.precision_mode,
                shape=[sl.m, sl.n, sl.k], tiles=len(sl.tiles),
                exact_0ulp=False, cos_sim=round(cos_sim, 8), cos_vs_fp32_unquant=cos_unq,
                rel_l2=float(f'{rel_l2:.4e}'), max_abs_err=round(max_abs, 6),
                top1_exact=top1_ok, nan_inf=nan_inf, ok=ok,
            )
        all_ok = all_ok and rep['ok']
        slice_reports.append(rep)

    return dict(
        name=bundle.name,
        passed=all_ok and cmds_exec == bundle.num_tile_cmds,
        cmds_executed=cmds_exec,
        total_cycles=total_cycles,
        base_8x16_compute_cycles=tot_c1_cyc,
        rigid_16x16_compute_cycles=tot_rig16_cyc,
        speedup_vs_c1=round(tot_c1_cyc / max(1, total_cycles), 3),
        speedup_vs_rigid16=round(tot_rig16_cyc / max(1, total_cycles), 3),
        modes_used=list(bundle.modes_used),
        binary=str(pe_bin),
        binary_sha256=hashlib.sha256(pe_bin.read_bytes()).hexdigest()[:16],
        slices=slice_reports,
    )


# ===========================================================================
# Wave 5A Pillar 3: Full-Generation Empirical Pareto Model
# (`OpenNPU e17aa85` vs `rev7` vs `rev8` vs `OpenNPU-Next BigBang VPU+MorphPE`)
# ===========================================================================

def project_bigbang_v9_pareto(
    *,
    e17_cycles: int,
    v8_cycles: int,
    morph_plan_bf16: dict[str, Any],
    morph_plan_int8: dict[str, Any] | None = None,
    vpu_report: dict[str, Any] | None = None,
    base_mhz: float = 100.0,
    v8_mhz: float = 115.0,
    bigbang_mhz: float = 200.0,
    v8_w4_cycles: int | None = None,
) -> dict[str, Any]:
    """Compute conservative cycle & routed-Fmax wall-clock Pareto projection for `hardware/v9`
    (Wave 3B `device_vpu_8lane_top` @ 200.6 MHz + `device_morph_pe_256_top`).

    Uses real measured `e17aa85` and `hardware/v8` RTL cycles as anchor, subtracting real PE/COMP
    savings while preserving the residual DMA / control / synchronization floor from `v8`!
    """
    pe_c1 = int(morph_plan_bf16.get('base_pe_cycles', 0))
    pe_morph_bf16 = int(morph_plan_bf16.get('morph_pe_cycles', 0))
    pe_morph_int8 = int(morph_plan_int8.get('morph_pe_cycles', pe_morph_bf16 // 2)) if morph_plan_int8 else max(1, pe_morph_bf16 // 2)

    vpu_c1 = int(vpu_report.get('base_comp_est_cycles', 0)) if vpu_report else 0
    vpu_cyc = int(vpu_report.get('vpu_est_cycles', 0)) if vpu_report else 0
    vpu_exposed = int(vpu_report.get('exposed_vpu_cycles', vpu_cyc)) if vpu_report else 0

    # Anchor to real measured v8 RTL cycles: estimate non-PE/non-COMP residual (DMA + page/control)
    # conservatively so BigBang never under-predicts memory-bound / DMA-heavy workloads!
    v8_anchor = min(v8_cycles, v8_w4_cycles) if v8_w4_cycles is not None else v8_cycles
    # Residual DMA/sync fraction observed on v8 (at least 18% of v8_anchor or v8 - pe_c1 - vpu_c1*0.45)
    est_dma_ctrl = max(int(0.18 * v8_anchor), v8_anchor - pe_c1 - int(0.45 * vpu_c1))

    # BigBang BF16/W4: Morph-PE (256 MAC) + exposed VPU (hidden in PE window via X0/X1) + DMA/ctrl overlap
    # In double-buffered X0/X1 + 4xHP DMA, ~60% of DMA overlaps with PE+VPU
    bb_bf16_cyc = max(
        pe_morph_bf16 + vpu_exposed + int(0.40 * est_dma_ctrl),
        est_dma_ctrl + int(0.35 * pe_morph_bf16),
        1,
    )
    bb_bf16_cyc = min(bb_bf16_cyc, v8_anchor)

    # BigBang INT8 (WP486 512 MAC/cyc, 2x weight bandwidth savings vs BF16):
    est_dma_int8 = max(int(0.55 * est_dma_ctrl), 1)
    bb_int8_cyc = max(
        pe_morph_int8 + vpu_exposed + int(0.40 * est_dma_int8),
        est_dma_int8 + int(0.35 * pe_morph_int8),
        1,
    )
    bb_int8_cyc = min(bb_int8_cyc, bb_bf16_cyc)

    # Wall-clock latency (microseconds) using real Vivado routed Fmax
    e17_us = e17_cycles / base_mhz
    v8_us = v8_cycles / v8_mhz
    bb_bf16_us = bb_bf16_cyc / bigbang_mhz
    bb_int8_us = bb_int8_cyc / bigbang_mhz

    return dict(
        e17_cycles=e17_cycles,
        v8_cycles=v8_cycles,
        bigbang_bf16_cycles=bb_bf16_cyc,
        bigbang_int8_cycles=bb_int8_cyc,
        e17_us_100mhz=round(e17_us, 2),
        v8_us_115mhz=round(v8_us, 2),
        bigbang_bf16_us=round(bb_bf16_us, 2),
        bigbang_int8_us=round(bb_int8_us, 2),
        cycle_speedup_bf16_vs_e17=round(e17_cycles / bb_bf16_cyc, 3),
        cycle_speedup_int8_vs_e17=round(e17_cycles / bb_int8_cyc, 3),
        wall_speedup_v8_vs_e17=round(e17_us / v8_us, 3),
        wall_speedup_bf16_vs_e17=round(e17_us / bb_bf16_us, 3),
        wall_speedup_int8_vs_e17=round(e17_us / bb_int8_us, 3),
        bigbang_mhz=bigbang_mhz,
    )
