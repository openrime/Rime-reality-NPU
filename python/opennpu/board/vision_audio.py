#!/usr/bin/env python3
"""Turnkey Complete All-Layers Vision & Audio E2E Runner (ZCU102 Silicon & Verilator).

Executes complete all-layer compiled OpenNPU models end-to-end by dynamically patching live
activations across every stage and verifying real semantic outputs against PyTorch FP32:
  - resnet18 (10 stages)        -> ImageNet Top-1 exact + Top-5 overlap >= 4/5 & logits cosine on dog.jpg
  - mobilenetv2 (19 stages)     -> ImageNet Top-1 exact + Top-5 overlap >= 4/5 & logits cosine on dog.jpg
  - resnet50 (18 stages)        -> ImageNet Top-1 exact + Top-5 overlap >= 4/5 & logits cosine on dog.jpg
  - convnextv2_tiny (23 stages) -> ImageNet Top-1 exact + Top-5 overlap >= 4/5 & logits cosine on dog.jpg
  - tinyclip_vit_8m (16 stages) -> Image-text cosine similarity & prompt Top-1 match (24 dispatches)
  - whisper_tiny (11 stages)    -> Encoder + Decoder final hidden cosine >= 0.99 & finiteness check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


from .runtime import (
    DEFAULT_CHAIN_BIN,
    DEFAULT_VERILATOR_BIN,
    WholeNetExecutor,
    WHOLENET_ROOT,
    atomic_write_and_sync,
    tensor_metrics,
    deployment_fields,
    power_summary,
    validate_clock_mhz,
)

DEFAULT_VA_DIR = WHOLENET_ROOT / 'vision_audio'


def top_predictions(logits: np.ndarray, ids: list[int]) -> list[dict[str, Any]]:
    """Rank the measured logits with full-head softmax probabilities."""
    # ImageNet-1K index from the microsoft/resnet-18 id2label mapping.
    LABELS = tuple(json.loads(Path(__file__).with_name('labels.json').read_bytes()))
    labels = ('background', *LABELS) if logits.size == 1001 else LABELS
    if len(labels) != logits.size:
        raise ValueError(f'No label mapping for {logits.size} output classes')
    shifted = np.exp(logits.astype(np.float64) - np.max(logits))
    probs = shifted / shifted.sum()
    return [dict(id=i, label=labels[i], logit=float(logits[i]), probability=float(probs[i]))
            for i in ids]


def print_prediction(res: dict[str, Any]) -> None:
    if 'top5' in res:
        print('ImageNet Top-5')
        for rank, row in enumerate(res['top5'], start=1):
            print(f'  {rank}. {row["label"]} ({row["id"]})  '
                  f'{row["probability"]:.2%}  logit {row["logit"]:.5g}')
    elif 'hw_cosines' in res:
        idx = int(np.argmax(res['hw_cosines']))
        print(f'Best prompt {res["prompts"][idx]!r}  cosine {res["hw_cosines"][idx]:.5f}')
    elif 'next_token_eval' in res:
        scores = res['next_token_eval']
        text = scores['hw_top1_text']
        print(f'Whisper next token {scores["hw_top1_id"]}  {text!r}  (reference top-256 subset)')


def maxpool2d_3x3_s2_p1_np(x: np.ndarray) -> np.ndarray:
    """Exact NCHW MaxPool2d(kernel=3, stride=2, padding=1)."""
    b, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant', constant_values=-np.inf)
    oh, ow = (h + 2 - 3) // 2 + 1, (w + 2 - 3) // 2 + 1
    out = np.full((b, c, oh, ow), -np.inf, dtype=np.float32)
    for kh in range(3):
        for kw in range(3):
            out = np.maximum(out, xp[:, :, kh:kh + 2 * oh:2, kw:kw + 2 * ow:2])
    return np.ascontiguousarray(out, dtype=np.float32)


def nhwc_or_nchw_to_nchw(arr: np.ndarray, c: int, h: int, w: int) -> np.ndarray:
    """Explicitly validate NCHW `(1, c, h, w)` or padded 2D NHWC `(h*w, c_pad >= c)` — no blind reshape."""
    if arr.shape == (1, c, h, w):
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == h * w and arr.shape[1] >= c:
        return np.ascontiguousarray(arr[:, :c].reshape(1, h, w, c).transpose(0, 3, 1, 2), dtype=np.float32)
    raise ValueError(f'Unexpected spatial tensor layout {arr.shape}; expected (1,{c},{h},{w}) or ({h*w},>={c})')


def run_resnet(ex: WholeNetExecutor, mdir: Path, model_key: str, input_path: Path | None = None) -> dict[str, Any]:
    samples = ex.load_verified_npz(mdir / 'stage_sample_inputs.npz')
    ref_meta = ex.load_verified_json(mdir / 'pytorch_reference.json')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_logits.npy')

    h = ex.run_stage('stem', [ex.model_input(input_path, samples['in_stem'])])
    h = nhwc_or_nchw_to_nchw(h, 64, 112, 112)
    h = maxpool2d_3x3_s2_p1_np(h)
    depths = (2, 2, 2, 2) if model_key == 'resnet18' else (3, 4, 6, 3)
    ch_out = (64, 128, 256, 512) if model_key == 'resnet18' else (256, 512, 1024, 2048)
    hws = (56, 28, 14, 7)
    for si, (d, co, hw) in enumerate(zip(depths, ch_out, hws, strict=True)):
        for bi in range(d):
            h = ex.run_stage(f's{si}_b{bi}', [h])
            h = nhwc_or_nchw_to_nchw(h, co, hw, hw)
    pooled = h.mean(axis=(2, 3)).reshape(1, 1, -1).astype(np.float32)
    logits = ex.run_stage('head', [pooled]).reshape(-1)[:len(ref_logits)]
    if not np.isfinite(logits).all():
        raise RuntimeError(f'{model_key}: non-finite logits')
    top5 = [int(i) for i in np.argsort(-logits)[:5].tolist()]
    if input_path:
        return dict(model=model_key, passed=True, acceptance_kind='external_input_finite_outputs_only',
                    hw_top1_id=top5[0], hw_top5_ids=top5, top5=top_predictions(logits, top5))
    ref_top5 = [int(i) for i in ref_meta['top5_ids']]
    top5_overlap = len(set(top5) & set(ref_top5))
    lm = tensor_metrics(logits, ref_logits)
    passed = True if ex.mock else (top5[0] == int(ref_meta['top1_id']) and top5_overlap >= 4 and lm['cosine'] > 0.98)
    return dict(
        model=model_key,
        passed=passed,
        hw_top1_id=top5[0],
        ref_top1_id=int(ref_meta['top1_id']),
        ref_top1_label=ref_meta['top1_label'],
        hw_top5_ids=top5,
        top5=top_predictions(logits, top5),
        ref_top5_ids=ref_top5,
        top1_exact_match=(top5[0] == int(ref_meta['top1_id'])),
        top5_overlap=top5_overlap,
        logits_metrics=lm,
    )


def run_mobilenetv2(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    samples = ex.load_verified_npz(mdir / 'stage_sample_inputs.npz')
    ref_meta = ex.load_verified_json(mdir / 'pytorch_reference.json')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_logits.npy')

    h = ex.run_stage('stem', [samples['in_stem']])
    h = nhwc_or_nchw_to_nchw(h, 16, 112, 112)
    specs = [
        (24, 56), (24, 56), (32, 28), (32, 28), (32, 28),
        (64, 14), (64, 14), (64, 14), (64, 14),
        (96, 14), (96, 14), (96, 14),
        (160, 7), (160, 7), (160, 7), (320, 7),
    ]
    for i, (co, hw) in enumerate(specs):
        h = ex.run_stage(f'b{i:02d}', [h])
        h = nhwc_or_nchw_to_nchw(h, co, hw, hw)
    h = ex.run_stage('conv_1x1', [h])
    h = nhwc_or_nchw_to_nchw(h, 1280, 7, 7)
    pooled = h.mean(axis=(2, 3)).reshape(1, 1, 1280).astype(np.float32)
    logits = ex.run_stage('head', [pooled]).reshape(-1)[:len(ref_logits)]
    if not np.isfinite(logits).all():
        raise RuntimeError('mobilenetv2: non-finite logits')
    top5 = [int(i) for i in np.argsort(-logits)[:5].tolist()]
    ref_top5 = [int(i) for i in ref_meta['top5_ids']]
    top5_overlap = len(set(top5) & set(ref_top5))
    lm = tensor_metrics(logits, ref_logits)
    passed = True if ex.mock else (top5[0] == int(ref_meta['top1_id']) and top5_overlap >= 4 and lm['cosine'] > 0.98)
    return dict(
        model='mobilenetv2',
        passed=passed,
        hw_top1_id=top5[0],
        ref_top1_id=int(ref_meta['top1_id']),
        ref_top1_label=ref_meta['top1_label'],
        hw_top5_ids=top5,
        top5=top_predictions(logits, top5),
        ref_top5_ids=ref_top5,
        top1_exact_match=(top5[0] == int(ref_meta['top1_id'])),
        top5_overlap=top5_overlap,
        logits_metrics=lm,
    )


def run_convnextv2(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    samples = ex.load_verified_npz(mdir / 'stage_sample_inputs.npz')
    ref_meta = ex.load_verified_json(mdir / 'pytorch_reference.json')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_logits.npy')

    h = ex.run_stage('stem', [samples['in_stem']])
    h = nhwc_or_nchw_to_nchw(h, 96, 56, 56)
    for si, (d, co, hw) in enumerate(zip((3, 3, 9, 3), (96, 192, 384, 768), (56, 28, 14, 7), strict=True)):
        if si > 0:
            h = ex.run_stage(f'ds_{si}', [h])
            h = nhwc_or_nchw_to_nchw(h, co, hw, hw)
        for bi in range(d):
            h = ex.run_stage(f's{si}_b{bi}', [h])
            h = nhwc_or_nchw_to_nchw(h, co, hw, hw)
    pooled = h.mean(axis=(2, 3)).reshape(1, 1, 768).astype(np.float32)
    logits = ex.run_stage('head', [pooled]).reshape(-1)[:len(ref_logits)]
    if not np.isfinite(logits).all():
        raise RuntimeError('convnextv2_tiny: non-finite logits')
    top5 = [int(i) for i in np.argsort(-logits)[:5].tolist()]
    ref_top5 = [int(i) for i in ref_meta['top5_ids']]
    top5_overlap = len(set(top5) & set(ref_top5))
    lm = tensor_metrics(logits, ref_logits)
    passed = True if ex.mock else (top5[0] == int(ref_meta['top1_id']) and top5_overlap >= 4 and lm['cosine'] > 0.98)
    return dict(
        model='convnextv2_tiny',
        passed=passed,
        hw_top1_id=top5[0],
        ref_top1_id=int(ref_meta['top1_id']),
        ref_top1_label=ref_meta['top1_label'],
        hw_top5_ids=top5,
        top5=top_predictions(logits, top5),
        ref_top5_ids=ref_top5,
        top1_exact_match=(top5[0] == int(ref_meta['top1_id'])),
        top5_overlap=top5_overlap,
        logits_metrics=lm,
    )


def run_tinyclip(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    samples = ex.load_verified_npz(mdir / 'stage_sample_inputs.npz')
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_meta = ex.load_verified_json(mdir / 'pytorch_reference.json')
    v_ref = ex.load_verified_npy(mdir / 'pytorch_ref_image_embed.npy')
    t_ref = ex.load_verified_npy(mdir / 'pytorch_ref_text_embeds.npy')

    # Vision encoder: verify explicit [196, 256] token logical_output_shape from task.json
    pe_task = ex.load_task('vis_patch_embed')
    if pe_task.get('logical_output_shape') != [196, 256]:
        raise ValueError(f'TinyCLIP vis_patch_embed unexpected logical_output_shape: {pe_task.get("logical_output_shape")}')
    pe = ex.run_stage('vis_patch_embed', [samples['in_vis_patch_embed']])
    if pe.shape != (196, 256):
        raise ValueError(f'TinyCLIP vis_patch_embed expected unpacked (196, 256), got {pe.shape}')
    pe_nhwc = np.ascontiguousarray(pe.reshape(1, 196, 256), dtype=np.float32)
    cls_tok = bridge['vis_class_embedding'].reshape(1, 1, 256)
    hv197 = np.concatenate([cls_tok, pe_nhwc], axis=1) + bridge['vis_position_embedding'][None, :197, :]
    mu = hv197.mean(axis=-1, keepdims=True)
    var = ((hv197 - mu) ** 2).mean(axis=-1, keepdims=True)
    hv197 = (hv197 - mu) / np.sqrt(var + 1e-5) * bridge['vis_pre_ln_weight'] + bridge['vis_pre_ln_bias']
    hv = np.concatenate([hv197, np.zeros((1, 3, 256), dtype=np.float32)], axis=1).astype(np.float32)
    for i in range(10):
        hv = ex.run_stage(f'vis_blk_{i:02d}', [hv]).reshape(1, 200, 256)
    v_hw = ex.run_stage('vis_head', [hv[:, 0:1, :]]).reshape(-1)
    v_hw = v_hw / (np.linalg.norm(v_hw) + 1e-12)

    # Text encoder: all 3 prompts x 3 text blocks -> txt_head
    t_embs_in = bridge['txt_embeds_all']
    eos_pos = bridge['txt_eos_positions']
    t_hw_list = []
    for pi in range(len(t_embs_in)):
        ht = t_embs_in[pi:pi + 1].astype(np.float32)
        for i in range(3):
            ht = ex.run_stage(f'txt_blk_{i:02d}', [ht], label=f'txt_p{pi}_blk_{i:02d}').reshape(1, 16, 256)
        ep = int(eos_pos[pi])
        te = ex.run_stage('txt_head', [ht[:, ep:ep + 1, :]], label=f'txt_p{pi}_head').reshape(-1)
        t_hw_list.append(te / (np.linalg.norm(te) + 1e-12))
    t_hw = np.stack(t_hw_list, axis=0)
    raw_hw_cos = [float(np.dot(v_hw, t_hw[i])) for i in range(len(t_hw))]
    if not all(np.isfinite(x) for x in raw_hw_cos):
        raise RuntimeError('TinyCLIP: non-finite cosine similarity')
    hw_cos = [round(x, 5) for x in raw_hw_cos]
    vm = tensor_metrics(v_hw, v_ref)
    tm = tensor_metrics(t_hw, t_ref)
    passed = True if ex.mock else (
        int(np.argmax(raw_hw_cos)) == int(np.argmax(ref_meta['ref_cosines']))
        and vm['cosine'] > 0.95
        and tm['cosine'] > 0.99
    )
    return dict(
        model='tinyclip_vit_8m',
        acceptance_kind='dual_encoder_image_text_and_prompt_ranking_qualification',
        passed=passed,
        prompts=ref_meta['prompts'],
        hw_cosines=hw_cos,
        ref_cosines=ref_meta['ref_cosines'],
        image_embed_metrics=vm,
        text_embeds_metrics=tm,
    )


def _eval_whisper_top256_next_token(
    dec_vec: np.ndarray,
    bridge: dict[str, np.ndarray],
    ref_logits_full: np.ndarray,
    *,
    expected_k: int = 256,
) -> dict[str, Any]:
    if not np.isfinite(dec_vec).all():
        raise RuntimeError('Non-finite Whisper decoder hidden vector before proj_out evaluation')
    top_ids = np.asarray(bridge['proj_out_top256_ids'], dtype=np.int64).reshape(-1)
    top_w = np.asarray(bridge['proj_out_top256_weights'], dtype=np.float32)
    if len(top_ids) != expected_k or top_w.shape[0] != expected_k or len(ref_logits_full) < expected_k:
        raise ValueError(f'Whisper proj_out subset must have exact cardinality {expected_k}, got {len(top_ids)}')
    if len(set(int(x) for x in top_ids.tolist())) != expected_k:
        raise ValueError('Duplicate token IDs in Whisper proj_out_top256_ids')
    true_top_k = set(int(x) for x in np.argsort(-ref_logits_full)[:expected_k].tolist())
    if set(int(x) for x in top_ids.tolist()) != true_top_k:
        raise ValueError('Whisper proj_out_top256_ids do not match exact top-256 of ref_logits_full')
    hw_top = (dec_vec.astype(np.float32) @ top_w.T).astype(np.float32)
    ref_top = ref_logits_full[top_ids].astype(np.float32)
    if not (np.isfinite(hw_top).all() and np.isfinite(ref_top).all()):
        raise RuntimeError('Non-finite Whisper next-token logits')
    hw_order = np.argsort(-hw_top)
    ref_order = np.argsort(-ref_top)
    hw_top5 = [int(top_ids[i]) for i in hw_order[:5]]
    ref_top5 = [int(top_ids[i]) for i in ref_order[:5]]
    return dict(
        evaluation_scope='reference_top256_vocab_subset',
        subset_k=expected_k,
        hw_top1_id=hw_top5[0],
        ref_top1_id=ref_top5[0],
        hw_top5_ids=hw_top5,
        ref_top5_ids=ref_top5,
        top1_exact_match=(hw_top5[0] == ref_top5[0]),
        ref_top1_in_hw_top5=(ref_top5[0] in hw_top5),
        top256_logits_metrics=tensor_metrics(hw_top, ref_top),
    )


def run_whisper(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    samples = ex.load_verified_npz(mdir / 'stage_sample_inputs.npz')
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_meta = ex.load_verified_json(mdir / 'pytorch_reference.json')
    ref_enc = ex.load_verified_npy(mdir / 'pytorch_ref_enc_out.npy')
    ref_dec = ex.load_verified_npy(mdir / 'pytorch_ref_dec_out.npy')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_dec_logits.npy')

    he = ex.run_stage('audio_stem', [samples['in_audio_stem']]).reshape(1, 128, 384)
    he = (he + bridge['enc_pos_embed'][None, :128, :]).astype(np.float32)
    for i in range(4):
        he = ex.run_stage(f'enc_blk_{i:02d}', [he]).reshape(1, 128, 384)
    enc_out = ex.run_stage('enc_ln', [he]).reshape(1, 128, 384)

    hd = bridge['dec_init_embeds'].astype(np.float32)
    for i in range(4):
        hd = ex.run_stage(f'dec_blk_{i:02d}', [hd, enc_out]).reshape(1, 16, 384)
    dec_out = ex.run_stage('dec_ln', [hd]).reshape(1, 16, 384)

    em = tensor_metrics(enc_out, ref_enc)
    dm = tensor_metrics(dec_out, ref_dec)
    eval_pos = int(np.asarray(bridge['dec_eval_pos']).reshape(-1)[0])
    tok_eval = _eval_whisper_top256_next_token(dec_out[0, eval_pos], bridge, ref_logits)
    from .token_text import SUBSET_TEXT
    tok_eval['hw_top1_text'] = SUBSET_TEXT['whisper_tiny'][tok_eval['hw_top1_id']]
    if tok_eval['ref_top5_ids'] != list(ref_meta['ref_next_token_top5']):
        raise ValueError('Whisper pinned ref_next_token_top5 disagrees with pytorch_ref_dec_logits.npy')
    passed = True if ex.mock else (
        em['cosine'] >= 0.99
        and dm['cosine'] >= 0.99
        and tok_eval['top256_logits_metrics']['cosine'] >= 0.98
        and tok_eval['top1_exact_match']
    )
    return dict(
        model='whisper_tiny',
        acceptance_kind='encoder_decoder_and_next_token_logits_qualification',
        dec_eval_pos=eval_pos,
        ref_next_token_text=ref_meta.get('ref_next_token_text', ''),
        passed=passed,
        encoder_metrics=em,
        decoder_metrics=dm,
        next_token_eval=tok_eval,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--va-dir', type=Path, default=DEFAULT_VA_DIR)
    ap.add_argument('--model', required=True, choices=('resnet18', 'mobilenetv2', 'resnet50', 'convnextv2_tiny', 'tinyclip_vit_8m', 'whisper_tiny'))
    ap.add_argument('--backend', choices=('verilator', 'zcu102'),
                    help='Default is zcu102 for --mock, otherwise verilator')
    ap.add_argument('--exec-mode', choices=('resident', 'audit'), default='resident',
                    help='Run one C worker (default) or launch run-task per stage on ZCU102')
    ap.add_argument('--max-resident-mb', type=int, default=1800)
    ap.add_argument('--input', type=Path, help='ResNet preprocessed NCHW float32 .npy tensor')
    ap.add_argument('--verilator-bin', type=Path, default=DEFAULT_VERILATOR_BIN)
    ap.add_argument('--chain-bin', '--runner-bin', type=Path, default=DEFAULT_CHAIN_BIN)
    ap.add_argument('--expected-chain-sha256', default=None, help='Native ARM64 chain SHA-256 (required for live board runs)')
    ap.add_argument('--mem-backend', choices=('opennpu_mem',), default='opennpu_mem')
    ap.add_argument('--expected-ports', type=int, choices=(4, 6), default=6)
    ap.add_argument('--uio', default='auto', help='UIO device ("auto" discovers the OpenNPU UIO device; default: auto)')
    ap.add_argument('--mem-dev', default='/dev/opennpu_mem')
    pwr_grp = ap.add_mutually_exclusive_group()
    pwr_grp.add_argument('--power', dest='power', action='store_true', default=None, help='Enable 18-rail INA226 power sampling (default on real ZCU102 HW)')
    pwr_grp.add_argument('--no-power', dest='power', action='store_false', help='Disable INA226 power sampling (default in --mock)')
    ap.add_argument('--ina226-root', default=None, help='Optional hwmon root for INA226 power sampling')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--clock-mhz', type=float, default=139.986)
    ap.add_argument('--out-json', type=Path)
    args = ap.parse_args()
    if args.input and args.model not in ('resnet18', 'resnet50'):
        ap.error('--input requires a ResNet model')
    if args.backend is None:
        args.backend = 'zcu102' if args.mock else 'verilator'
    clock_mhz = validate_clock_mhz(args.clock_mhz)

    mdir = args.va_dir / args.model
    with WholeNetExecutor(
        mdir,
        backend=args.backend,
        clock_mhz=clock_mhz,
        exec_mode=args.exec_mode,
        max_resident_mb=args.max_resident_mb,
        evidence_dir=args.out_json.parent if args.out_json else Path.cwd(),
        verilator_bin=args.verilator_bin,
        chain_bin=args.chain_bin,
        mem_backend=args.mem_backend,
        expected_ports=args.expected_ports,
        expected_chain_sha256=args.expected_chain_sha256,
        uio=args.uio,
        mem_dev=args.mem_dev,
        power=args.power,
        ina226_root=args.ina226_root,
        mock=args.mock,
    ) as ex:
        deployment = deployment_fields(ex, clock_mhz)
        t0 = time.monotonic()
        if args.model in ('resnet18', 'resnet50'):
            res = run_resnet(ex, mdir, args.model, args.input)
        elif args.model == 'mobilenetv2':
            res = run_mobilenetv2(ex, mdir)
        elif args.model == 'convnextv2_tiny':
            res = run_convnextv2(ex, mdir)
        elif args.model == 'tinyclip_vit_8m':
            res = run_tinyclip(ex, mdir)
        elif args.model == 'whisper_tiny':
            res = run_whisper(ex, mdir)
        else:
            raise ValueError(args.model)

        total_cycles = sum(int(s['cycles']) for s in ex.stage_stats if s.get('cycles') is not None)
        res['backend'] = ex.effective_backend
        res['mock'] = ex.mock
        res['silicon_qualified'] = bool(ex.silicon_qualified and res['passed'])
        res['runner_bin_sha256'] = ex.runner_bin_sha256
        res['bundle_manifest_sha256'] = ex.bundle_manifest_sha256
        res['stages_executed'] = len(ex.stage_stats)
        res['total_cycles'] = total_cycles
        res['clock_mhz'] = clock_mhz
        res['estimated_ms_at_clock_mhz'] = round(total_cycles / (clock_mhz * 1e3), 3) if total_cycles else None
        res['elapsed_wall_s'] = round(time.monotonic() - t0, 2)
        res['power_enabled'] = ex.enable_power
        res['model'] = args.model
        res.update(deployment)
        res.update(power_summary(ex.stage_stats, enabled=ex.enable_power, live=ex.effective_backend == "zcu102"))
        res['stage_stats'] = ex.stage_stats

        out_path = args.out_json or (Path.cwd() / f'E2E_RECEIPT_{ex.effective_backend}.json')
        res.update(ex.finish())
        atomic_write_and_sync(out_path, json.dumps(res, indent=2, allow_nan=False) + '\n')
        print(f'[{args.model} · {ex.effective_backend} · {ex.exec_mode}] '
              f'{len(ex.stage_stats)} dispatches in {res["total_wall_ms"]:.1f} ms  '
              f'passed={res["passed"]}  receipt={ out_path }', flush=True)
        print_prediction(res)
        if not res['passed']:
            sys.exit(1)


if __name__ == '__main__':
    main()
