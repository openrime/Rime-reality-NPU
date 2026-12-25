#!/usr/bin/env python3
"""Turnkey Complete All-Layers LLM / VLM / SSM E2E Runner (ZCU102 Silicon & Verilator).

Zero PyTorch/HuggingFace runtime dependency — runs natively on ZCU102 ARM64 Linux (`--backend zcu102`)
and on sealed Verilator RTL (`--backend verilator`):
  1. qwen3_0p6b_w4       : ALL 28 Qwen3-0.6B layers (W4-g32) + final_norm                   (29 stages)
  2. qwen3_1p7b_w4       : ALL 28 Qwen3-1.7B layers (W4-g32) + final_norm                   (29 stages)
  3. smolvlm2_256m       : SigLIP Vision 12L + post_ln + Connector (15) + ALL 30 Text L + norm (31) = 46 stages
  4. mamba2_370m         : ALL 48 SSD layers (in_proj W4 + conv1d + SSD + out W4) + norm_f  (145 stages)
  5. gated_deltanet_340m : ALL 24 DeltaNet layers (in W4 + conv1d + DeltaRule + out_mlp W4) (73 stages)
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

DEFAULT_DIR = WHOLENET_ROOT / 'llm_vlm_ssm'
ALL_MODELS = ('qwen3_0p6b_w4', 'qwen3_1p7b_w4', 'smolvlm2_256m', 'mamba2_370m', 'gated_deltanet_340m')


def smolvlm_pixel_shuffle_np(x: np.ndarray, scale_factor: int = 4) -> np.ndarray:
    bsz, seq, embed_dim = x.shape
    h = w = int(round(seq ** 0.5))
    y = x.reshape(bsz, h, w, embed_dim)
    y = y.reshape(bsz, h, w // scale_factor, embed_dim * scale_factor)
    y = y.transpose(0, 2, 1, 3)
    y = y.reshape(bsz, w // scale_factor, h // scale_factor, embed_dim * (scale_factor ** 2))
    y = y.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(y.reshape(bsz, seq // (scale_factor ** 2), embed_dim * (scale_factor ** 2)), dtype=np.float32)


def mamba2_ssd_scan_np(
    x_ssm: np.ndarray,
    b_ssm: np.ndarray,
    c_ssm: np.ndarray,
    dt_raw: np.ndarray,
    dt_bias: np.ndarray,
    a_log: np.ndarray,
    d_param: np.ndarray,
) -> np.ndarray:
    """Exact float32 Mamba-2 SSD recurrence (32 heads, head_dim=64, d_state=128)."""
    seq = x_ssm.shape[1]
    xh = x_ssm[0].reshape(seq, 32, 64).astype(np.float64)
    bh = b_ssm[0].astype(np.float64)
    ch = c_ssm[0].astype(np.float64)
    dt = np.log1p(np.exp(np.clip(dt_raw[0].astype(np.float64) + dt_bias[None, :].astype(np.float64), -30, 30)))
    A = -np.exp(a_log.astype(np.float64))
    D = d_param.astype(np.float64)
    state = np.zeros((32, 64, 128), dtype=np.float64)
    ys = np.zeros((seq, 32, 64), dtype=np.float64)
    for t in range(seq):
        dA = np.exp(dt[t] * A)[:, None, None]
        dBx = (dt[t][:, None] * xh[t])[:, :, None] * bh[t][None, None, :]
        state = state * dA + dBx
        ys[t] = np.einsum('hdn,n->hd', state, ch[t]) + D[:, None] * xh[t]
    return np.ascontiguousarray(ys.reshape(1, seq, 2048), dtype=np.float32)


def gated_deltanet_recurrence_np(
    q_c: np.ndarray,
    k_c: np.ndarray,
    v_c: np.ndarray,
    a_raw: np.ndarray,
    b_raw: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
) -> np.ndarray:
    """Exact float32 Gated Delta-Rule recurrence (4 heads, head_dim=256)."""
    seq = q_c.shape[1]
    qh = q_c[0].reshape(seq, 4, 256).astype(np.float64)
    kh = k_c[0].reshape(seq, 4, 256).astype(np.float64)
    vh = v_c[0].reshape(seq, 4, 256).astype(np.float64)
    qh = qh / (np.linalg.norm(qh, axis=-1, keepdims=True) + 1e-6)
    kh = kh / (np.linalg.norm(kh, axis=-1, keepdims=True) + 1e-6)
    qh = qh * (256.0 ** -0.5)
    softplus_a = np.log1p(np.exp(np.clip(a_raw[0].astype(np.float64) + dt_bias[None, :].astype(np.float64), -30, 30)))
    alpha = np.exp(-np.exp(a_log.astype(np.float64))[None, :] * softplus_a)
    beta = 1.0 / (1.0 + np.exp(-np.clip(b_raw[0].astype(np.float64), -30, 30)))
    S = np.zeros((4, 256, 256), dtype=np.float64)
    os_arr = np.zeros((seq, 4, 256), dtype=np.float64)
    for t in range(seq):
        S = S * alpha[t][:, None, None]
        pred = np.einsum('hvk,hk->hv', S, kh[t])
        delta = (vh[t] - pred) * beta[t][:, None]
        S = S + delta[:, :, None] * kh[t][:, None, :]
        os_arr[t] = np.einsum('hvk,hk->hv', S, qh[t])
    return np.ascontiguousarray(os_arr.reshape(1, seq, 1024), dtype=np.float32)


def _eval_top256_logits(
    h_last: np.ndarray,
    bridge: Any,
    ref_logits_full: np.ndarray,
    *,
    id_key: str = 'lm_head_top256_ids',
    w_key: str = 'lm_head_top256_weights',
    expected_k: int = 256,
) -> dict[str, Any]:
    if not np.isfinite(h_last).all():
        raise RuntimeError('Non-finite final hidden vector before lm_head evaluation')
    top256_ids = np.asarray(bridge[id_key], dtype=np.int64).reshape(-1)
    top256_w = np.asarray(bridge[w_key], dtype=np.float32)  # [256, D]
    # Enforce exact intended subset cardinality (256), uniqueness, and exact top-K membership!
    if len(top256_ids) != expected_k or top256_w.shape[0] != expected_k or len(ref_logits_full) < expected_k:
        raise ValueError(
            f'Stored {id_key} must have exact cardinality {expected_k} (got {len(top256_ids)}, vocab={len(ref_logits_full)})'
        )
    if len(set(int(x) for x in top256_ids.tolist())) != expected_k:
        raise ValueError(f'Duplicate token IDs in {id_key}')
    hw_top256 = (h_last.astype(np.float32) @ top256_w.T).astype(np.float32)
    ref_top256 = ref_logits_full[top256_ids].astype(np.float32)
    if not (np.isfinite(hw_top256).all() and np.isfinite(ref_top256).all()):
        raise RuntimeError('Non-finite values in top-256 logits evaluation')
    true_top_k_ids = set(int(x) for x in np.argsort(-ref_logits_full)[:expected_k].tolist())
    if set(int(x) for x in top256_ids.tolist()) != true_top_k_ids:
        raise ValueError(f'Stored {id_key} do not match exact top-{expected_k} of ref_logits_full')
    hw_order = np.argsort(-hw_top256)
    ref_order = np.argsort(-ref_top256)
    hw_top5_ids = [int(top256_ids[i]) for i in hw_order[:5]]
    ref_top5_ids = [int(top256_ids[i]) for i in ref_order[:5]]
    return dict(
        evaluation_scope='reference_top256_vocab_subset',
        subset_k=expected_k,
        hw_top1_id=hw_top5_ids[0],
        ref_top1_id=ref_top5_ids[0],
        hw_top5_ids=hw_top5_ids,
        ref_top5_ids=ref_top5_ids,
        top1_exact_match=(hw_top5_ids[0] == ref_top5_ids[0]),
        ref_top1_in_hw_top5=(ref_top5_ids[0] in hw_top5_ids),
        top256_logits_metrics=tensor_metrics(hw_top256, ref_top256),
    )


def run_qwen3(ex: WholeNetExecutor, mdir: Path, model_key: str, input_path: Path | None = None) -> dict[str, Any]:
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_h = ex.load_verified_npy(mdir / 'pytorch_ref_hidden.npy')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_last_logits.npy')
    ref_info = ex.load_verified_json(mdir / 'reference_info.json')

    h = np.ascontiguousarray(ex.model_input(input_path, bridge['embed_input']), dtype=np.float32)
    for i in range(28):
        h = ex.run_stage(f'layer_{i:02d}', [h]).reshape(h.shape)
    h_norm = ex.run_stage('final_norm', [h]).reshape(ref_h.shape)
    if input_path:
        ids = np.asarray(bridge['lm_head_top256_ids']).reshape(-1)
        logits = h_norm[0, -1] @ bridge['lm_head_top256_weights'].T
        if not np.isfinite(logits).all():
            raise RuntimeError('Nonfinite external-input logits')
        ranked = [int(ids[i]) for i in np.argsort(-logits)[:5]]
        return dict(model=model_key, acceptance_kind='external_input_finite_outputs_only',
                    logits_eval=dict(evaluation_scope='reference_top256_vocab_subset',
                                     hw_top1_id=ranked[0], hw_top5_ids=ranked), passed=True)
    hm = tensor_metrics(h_norm, ref_h)
    lm_eval = _eval_top256_logits(h_norm[0, -1], bridge, ref_logits)
    return dict(
        model=model_key,
        passed=(bool(np.isfinite(h_norm).all()) if ex.mock else (hm['cosine'] > 0.90 and (lm_eval['top1_exact_match'] or lm_eval['ref_top1_in_hw_top5']))),
        prompt=ref_info.get('prompt', ''),
        ref_top1_token=ref_info.get('top1_token', ''),
        hidden_metrics=hm,
        logits_eval=lm_eval,
    )


def run_smolvlm2(ex: WholeNetExecutor, mdir: Path, branch: str = 'both') -> dict[str, Any]:
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_conn = ex.load_verified_npy(mdir / 'pytorch_ref_connector.npy')
    ref_txt = ex.load_verified_npy(mdir / 'pytorch_ref_txt_hidden.npy')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_last_logits.npy')
    ref_info = ex.load_verified_json(mdir / 'reference_info.json')

    out: dict[str, Any] = {
        'model': 'smolvlm2_256m',
        'branch': branch,
        'acceptance_kind': (
            'integrated_vision_connector_to_text_multimodal_qualification'
            if branch == 'both'
            else f'single_branch_{branch}_qualification'
        ),
        'execution_scope': (
            'integrated_vision_connector_15st_spliced_into_text30L_31st_multimodal_chain'
            if branch == 'both'
            else f'smolvlm2_{branch}_branch'
        ),
    }
    passed = True
    cv: np.ndarray | None = None

    if branch in ('both', 'vision'):
        px = np.ascontiguousarray(bridge['vis_pixel_values'], dtype=np.float32)
        pe_task = ex.load_task('vis_patch_embed')
        if pe_task.get('logical_output_shape') != [256, 768]:
            raise ValueError(f'SmolVLM vis_patch_embed unexpected logical_output_shape: {pe_task.get("logical_output_shape")}')
        pe = ex.run_stage('vis_patch_embed', [px])
        if pe.shape != (256, 768):
            raise ValueError(f'SmolVLM vis_patch_embed expected unpacked (256, 768), got {pe.shape}')
        pe_flat = np.ascontiguousarray(pe.reshape(1, 256, 768), dtype=np.float32)
        hv = np.ascontiguousarray(pe_flat + bridge['vis_pos_added'], dtype=np.float32)
        for i in range(12):
            hv = ex.run_stage(f'vis_blk_{i:02d}', [hv]).reshape(1, 256, 768)
        hv = ex.run_stage('vis_post_ln', [hv]).reshape(1, 256, 768)
        ps = smolvlm_pixel_shuffle_np(hv, scale_factor=4)
        cv = ex.run_stage('connector_proj', [ps]).reshape(ref_conn.shape)
        cm = tensor_metrics(cv, ref_conn)
        out['vision_connector_metrics'] = cm
        passed = passed and (bool(np.isfinite(cv).all()) if ex.mock else (cm['cosine'] > 0.95))

    if branch == 'both':
        # Integrated multimodal execution — splice LIVE vision connector output `cv` directly into
        # the 16-token text sequence `[mm_prefix_embeds, cv[:, :mm_vis_n, :], mm_suffix_embeds]` -> 30L text!
        assert cv is not None
        ref_mm_h = ex.load_verified_npy(mdir / 'pytorch_ref_mm_hidden.npy')
        ref_mm_logits = ex.load_verified_npy(mdir / 'pytorch_ref_mm_logits.npy')
        vis_n = int(np.asarray(bridge['mm_vis_count']).reshape(-1)[0])
        if vis_n < 1 or vis_n > cv.shape[1]:
            raise ValueError(f'SmolVLM mm_vis_count={vis_n} out of valid range [1, {cv.shape[1]}]')
        ht = np.ascontiguousarray(
            np.concatenate([bridge['mm_prefix_embeds'], cv[:, :vis_n, :], bridge['mm_suffix_embeds']], axis=1),
            dtype=np.float32,
        )
        if ht.shape != (1, 16, 576):
            raise ValueError(f'SmolVLM integrated multimodal input shape mismatch: {ht.shape}')
        for i in range(30):
            ht = ex.run_stage(f'txt_layer_{i:02d}', [ht]).reshape(1, 16, 576)
        ht = ex.run_stage('txt_norm', [ht]).reshape(ref_mm_h.shape)
        tm = tensor_metrics(ht, ref_mm_h)
        lm_eval = _eval_top256_logits(
            ht[0, -1], bridge, ref_mm_logits,
            id_key='mm_lm_head_top256_ids', w_key='mm_lm_head_top256_weights',
        )
        out['multimodal_vis_tokens_spliced'] = vis_n
        out['text_hidden_metrics'] = tm
        out['text_logits_eval'] = lm_eval
        out['ref_top1_token'] = ref_info.get('mm_top1_token', '')
        mm_ok = bool(np.isfinite(ht).all()) if ex.mock else (
            tm['cosine'] > 0.90
            and lm_eval['top256_logits_metrics']['cosine'] > 0.98
            and (lm_eval['top1_exact_match'] or lm_eval['ref_top1_in_hw_top5'])
        )
        passed = passed and mm_ok
    elif branch == 'text':
        ht = np.ascontiguousarray(bridge['txt_embed_input'], dtype=np.float32)
        for i in range(30):
            ht = ex.run_stage(f'txt_layer_{i:02d}', [ht]).reshape(1, 16, 576)
        ht = ex.run_stage('txt_norm', [ht]).reshape(ref_txt.shape)
        tm = tensor_metrics(ht, ref_txt)
        lm_eval = _eval_top256_logits(ht[0, -1], bridge, ref_logits)
        out['text_hidden_metrics'] = tm
        out['text_logits_eval'] = lm_eval
        out['ref_top1_token'] = ref_info.get('top1_token', '')
        txt_ok = bool(np.isfinite(ht).all()) if ex.mock else (
            tm['cosine'] > 0.90
            and lm_eval['top256_logits_metrics']['cosine'] > 0.98
            and (lm_eval['top1_exact_match'] or lm_eval['ref_top1_in_hw_top5'])
        )
        passed = passed and txt_ok

    out['passed'] = passed
    return out


def run_mamba2(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_h = ex.load_verified_npy(mdir / 'pytorch_ref_hidden.npy')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_last_logits.npy')
    a_logs = bridge['A_log']
    ds = bridge['D']
    dt_biases = bridge['dt_bias']

    h = np.ascontiguousarray(bridge['embed_input'], dtype=np.float32)
    for i in range(48):
        zxbcdt = ex.run_stage(f'l{i:02d}_in', [h]).reshape(1, 16, 4384)
        z = np.ascontiguousarray(zxbcdt[:, :, :2048], dtype=np.float32)
        xbc = zxbcdt[:, :, 2048:4352]
        dt_raw = zxbcdt[:, :, 4352:4384]
        xbc_pad = np.ascontiguousarray(np.pad(xbc, ((0, 0), (3, 0), (0, 0)), mode='constant'), dtype=np.float32)
        xbc_c = ex.run_stage(f'l{i:02d}_conv', [xbc_pad]).reshape(1, 16, 2304)
        y_ssm = mamba2_ssd_scan_np(
            xbc_c[:, :, :2048], xbc_c[:, :, 2048:2176], xbc_c[:, :, 2176:2304],
            dt_raw, dt_biases[i], a_logs[i], ds[i],
        )
        h = ex.run_stage(f'l{i:02d}_out', [h, y_ssm, z]).reshape(1, 16, 1024)

    h_norm = ex.run_stage('norm_f', [h]).reshape(ref_h.shape)
    hm = tensor_metrics(h_norm, ref_h)
    lm_eval = _eval_top256_logits(h_norm[0, -1], bridge, ref_logits)
    return dict(
        model='mamba2_370m',
        acceptance_kind='hidden_state_and_top256_logits_qualification',
        passed=(
            bool(np.isfinite(h_norm).all())
            if ex.mock
            else (
                hm['cosine'] > 0.85
                and lm_eval['top256_logits_metrics']['cosine'] > 0.98
                and (lm_eval['top1_exact_match'] or lm_eval['ref_top1_in_hw_top5'])
            )
        ),
        hidden_metrics=hm,
        logits_eval=lm_eval,
    )


def run_gated_deltanet(ex: WholeNetExecutor, mdir: Path) -> dict[str, Any]:
    bridge = ex.load_verified_npz(mdir / 'bridge_constants.npz')
    ref_h = ex.load_verified_npy(mdir / 'pytorch_ref_hidden.npy')
    ref_logits = ex.load_verified_npy(mdir / 'pytorch_ref_last_logits.npy')
    ref_info = ex.load_verified_json(mdir / 'reference_info.json')
    a_logs = bridge['A_log']
    dt_biases = bridge['dt_bias']

    h = np.ascontiguousarray(bridge['embed_input'], dtype=np.float32)
    for i in range(24):
        qkvgab = ex.run_stage(f'l{i:02d}_in', [h]).reshape(1, 16, 4112)
        qkv = qkvgab[:, :, :3072]
        g = np.ascontiguousarray(qkvgab[:, :, 3072:4096], dtype=np.float32)
        a_raw = qkvgab[:, :, 4096:4100]
        b_raw = qkvgab[:, :, 4100:4104]
        qkv_pad = np.ascontiguousarray(np.pad(qkv, ((0, 0), (3, 0), (0, 0)), mode='constant'), dtype=np.float32)
        qkv_c = ex.run_stage(f'l{i:02d}_conv', [qkv_pad]).reshape(1, 16, 3072)
        o_rec = gated_deltanet_recurrence_np(
            qkv_c[:, :, :1024], qkv_c[:, :, 1024:2048], qkv_c[:, :, 2048:3072],
            a_raw, b_raw, a_logs[i], dt_biases[i],
        )
        h = ex.run_stage(f'l{i:02d}_out_mlp', [h, o_rec, g]).reshape(1, 16, 1024)

    h_norm = ex.run_stage('final_norm', [h]).reshape(ref_h.shape)
    hm = tensor_metrics(h_norm, ref_h)
    lm_eval = _eval_top256_logits(h_norm[0, -1], bridge, ref_logits)
    return dict(
        model='gated_deltanet_340m',
        acceptance_kind='hidden_state_and_top256_logits_qualification',
        passed=(
            bool(np.isfinite(h_norm).all())
            if ex.mock
            else (
                hm['cosine'] > 0.85
                and lm_eval['top256_logits_metrics']['cosine'] > 0.98
                and (lm_eval['top1_exact_match'] or lm_eval['ref_top1_in_hw_top5'])
            )
        ),
        prompt=ref_info.get('prompt', ''),
        ref_top1_token=ref_info.get('top1_token', ''),
        hidden_metrics=hm,
        logits_eval=lm_eval,
    )


def describe_prediction(res: dict[str, Any]) -> None:
    """Decode the measured ID in the fixed projection vocabulary, when available."""
    scores = res.get('logits_eval') or res.get('text_logits_eval')
    if scores:
        from .token_text import SUBSET_TEXT
        vocabulary = SUBSET_TEXT.get(res['model'], {})
        token = scores['hw_top1_id']
        res['prediction'] = dict(token_id=token, text=vocabulary.get(token),
                                 evaluation_scope=scores['evaluation_scope'])
    if 'branch' in res:
        branch = res['branch']
        # Keep unexecuted branches explicitly unmeasured. Combined logits
        # depend on live connector embeddings and a distinct reference.
        results: dict[str, Any] = dict(vision=None, text=None, combined=None)
        if 'vision_connector_metrics' in res:
            results['vision'] = dict(connector=res['vision_connector_metrics'])
        if scores:
            results['combined' if branch == 'both' else 'text'] = dict(
                hidden=res['text_hidden_metrics'], logits=scores['top256_logits_metrics'],
                top1_exact_match=scores['top1_exact_match'],
                ref_top1_in_hw_top5=scores['ref_top1_in_hw_top5'],
            )
        res['branch_metrics'] = results


def print_prediction(res: dict[str, Any]) -> None:
    if 'prediction' in res:
        token = res['prediction']
        text = repr(token['text']) if token['text'] is not None else '(text unavailable)'
        print(f'Next token {token["token_id"]}  {text}  (reference top-256 subset)')
    for branch, values in res.get('branch_metrics', {}).items():
        if values is None:
            print(f'  {branch} branch unmeasured')
            continue
        for key in ('connector', 'hidden', 'logits'):
            if key in values:
                print(f'  {branch} {key}  cosine {values[key]["cosine"]:.6f}  '
                      f'relative L2 {values[key]["rel_l2"]:.6f}')


def main() -> int:
    ap = argparse.ArgumentParser(description='Run complete all-layers LLM/VLM/SSM E2E on ZCU102 or Verilator.')
    ap.add_argument('--backend', choices=('zcu102', 'verilator'), default='zcu102')
    ap.add_argument('--exec-mode', choices=('resident', 'audit'), default='resident')
    ap.add_argument('--max-resident-mb', type=int, default=1800)
    ap.add_argument('--input', type=Path, help='Qwen3 input embeddings (float32 .npy)')
    ap.add_argument('--model', choices=ALL_MODELS, required=True)
    ap.add_argument('--smolvlm-branch', choices=('both', 'vision', 'text'), default='both')
    ap.add_argument('--models-dir', type=Path, default=DEFAULT_DIR)
    ap.add_argument('--chain-bin', '--runner-bin', type=Path, default=DEFAULT_CHAIN_BIN)
    ap.add_argument('--expected-chain-sha256', default=None, help='Native ARM64 chain SHA-256 (required for live board runs)')
    ap.add_argument('--verilator-bin', type=Path, default=DEFAULT_VERILATOR_BIN)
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
    ap.add_argument('--out-json', type=Path, default=None)
    args = ap.parse_args()
    if args.input and not args.model.startswith('qwen3_'):
        ap.error('--input requires a Qwen3 model')
    clock_mhz = validate_clock_mhz(args.clock_mhz)

    mdir = args.models_dir / args.model
    t0 = time.monotonic()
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

        if args.model in ('qwen3_0p6b_w4', 'qwen3_1p7b_w4'):
            res = run_qwen3(ex, mdir, args.model, args.input)
        elif args.model == 'smolvlm2_256m':
            res = run_smolvlm2(ex, mdir, branch=args.smolvlm_branch)
        elif args.model == 'mamba2_370m':
            res = run_mamba2(ex, mdir)
        elif args.model == 'gated_deltanet_340m':
            res = run_gated_deltanet(ex, mdir)
        else:
            raise ValueError(args.model)

        describe_prediction(res)
        total_cycles = sum(int(s['cycles']) for s in ex.stage_stats if s.get('cycles') is not None)
        receipt = dict(
            schema='opennpu_llm_vlm_ssm_e2e_receipt_v2',
            backend=ex.effective_backend,
            mock=ex.mock,
            silicon_qualified=bool(ex.silicon_qualified and res['passed']),
            runner_bin_sha256=ex.runner_bin_sha256,
            bundle_manifest_sha256=ex.bundle_manifest_sha256,
            verilator_bin=str(args.verilator_bin) if args.backend == 'verilator' else None,
            clock_mhz=clock_mhz,
            elapsed_wall_s=round(time.monotonic() - t0, 2),
            stages_executed=len(ex.stage_stats),
            total_cycles=total_cycles,
            estimated_ms_at_clock_mhz=round(total_cycles / (clock_mhz * 1e3), 3) if total_cycles else None,
            power_enabled=ex.enable_power,
            result=res,
            stage_stats=ex.stage_stats,
        )
        receipt['passed'] = bool(res['passed'])
        receipt['model'] = args.model
        if args.model == 'smolvlm2_256m':
            receipt['smolvlm_branch'] = args.smolvlm_branch
        receipt.update(deployment)
        receipt.update(power_summary(ex.stage_stats, enabled=ex.enable_power, live=ex.effective_backend == "zcu102"))
        suffix = f'_{args.smolvlm_branch}' if args.model == 'smolvlm2_256m' and args.smolvlm_branch != 'both' else ''
        rpath = args.out_json or (Path.cwd() / f'E2E_RECEIPT_{ex.effective_backend}{suffix}.json')
        rpath.parent.mkdir(parents=True, exist_ok=True)
        receipt.update(ex.finish())
        atomic_write_and_sync(rpath, json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        print(f'[{args.model} · {ex.effective_backend} · {ex.exec_mode}] '
              f'{len(ex.stage_stats)} dispatches in {receipt["total_wall_ms"]:.1f} ms  '
              f'passed={res["passed"]}  receipt={ rpath }', flush=True)
        print_prediction(res)
        return 0 if res['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
