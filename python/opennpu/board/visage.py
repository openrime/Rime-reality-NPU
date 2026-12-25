#!/usr/bin/env python3
"""Turnkey Complete All-Layers Visage-Image Text-to-Image E2E Runner (ZCU102 Silicon & Verilator).

Drives ALL 77 unique compiled OpenNPU stages (8 Qwen3-0.6B layers + 22 DiT stages + 47 VAE Decoder stages;
107 hardware dispatches in `all-77-chain` because each halo refiner executes 16 tiles) with zero PyTorch
runtime dependency via the shared hardened `WholeNetExecutor` (`runtime.py`):
  - `--backend zcu102`: drives `opennpu-chain` strictly over `/dev/opennpu_mem` (SegMMU 40-bit,
    6-port CAP check, >= 512 MiB OS reserve, verified RO prefix, 0x00C==0 + 0x098==0 + MMU fault==0)
  - `--backend verilator`: executes on pinned Verilator RTL ELF (`+ddr` + `+text_capture`)

Modes:
  - `text-only`    : 8-layer Qwen3-0.6B Text Encoder (8 dispatches)
  - `dit-step0`    : Step-0 conditional DiT (22 dispatches)
  - `vae-only`     : Full 47-stage VAE Decoder from pinned final latent -> 256x256 RGB PNG (77 dispatches)
  - `all-77-chain` : Decoupled 3-chain verification (text 8L + DiT step-0 + VAE from pinned final latent; 107 dispatches)
  - `full`         : True multi-step CFG SDE text-to-image denoising (`--steps >= 1`) -> 256x256 RGB PNG
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image


from .runtime import (
    BUNDLE_ROOT,
    DEFAULT_CHAIN_BIN,
    DEFAULT_VERILATOR_BIN,
    WHOLENET_ROOT,
    WholeNetExecutor,
    atomic_write_and_sync,
    sha256_file,
    save_npy,
    tensor_metrics,
    deployment_fields,
    power_summary,
    validate_clock_mhz,
)

DEFAULT_VISAGE_DIR = WHOLENET_ROOT / 'visage_image'


def resolve_visage_trajectory(
    visage_dir: Path,
    ref_dir: Path | None = None,
    trajectory_npz: Path | None = None,
) -> Path:
    """Portable TRAJECTORY.npz search order (zero hardcoded host paths)."""
    if trajectory_npz is not None:
        if trajectory_npz.is_file():
            return trajectory_npz
        raise FileNotFoundError(f'--trajectory-npz not found: {trajectory_npz}')
    if ref_dir is not None:
        cand = ref_dir / 'TRAJECTORY.npz'
        if cand.is_file():
            return cand
        raise FileNotFoundError(f'TRAJECTORY.npz not found under --ref-dir: {cand}')
    candidates = (
        visage_dir / 'TRAJECTORY.npz',
        visage_dir.parent / 'external' / 'visage_TRAJECTORY.npz',
        visage_dir / 'stages' / 'external' / 'visage_TRAJECTORY.npz',
        WHOLENET_ROOT / 'visage_image' / 'TRAJECTORY.npz',
        WHOLENET_ROOT / 'external' / 'visage_TRAJECTORY.npz',
        BUNDLE_ROOT / 'external' / 'visage_TRAJECTORY.npz',
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Visage TRAJECTORY.npz not found in portable search paths ({searched}); '
        f'stage it at wholenet_e2e/external/visage_TRAJECTORY.npz or pass --trajectory-npz'
    )


def pixel_shuffle_np(x: np.ndarray, r: int) -> np.ndarray:
    """Exact NCHW pixel_shuffle(x, r): [1, C*r*r, H, W] -> [1, C, H*r, W*r]."""
    b, crr, h, w = x.shape
    c = crr // (r * r)
    y = x.reshape(b, c, r, r, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(b, c, h * r, w * r)
    return np.ascontiguousarray(y, dtype=np.float32)


def extract_halo_tiles_4x4(img_nchw: np.ndarray, halo: int = 4, tile: int = 64) -> list[tuple[int, int, np.ndarray]]:
    win = tile + 2 * halo
    tiles = []
    for r in range(4):
        y0 = min(max(r * tile - halo, 0), 256 - win)
        for c in range(4):
            x0 = min(max(c * tile - halo, 0), 256 - win)
            tiles.append((r, c, img_nchw[:, :, y0:y0 + win, x0:x0 + win].copy()))
    return tiles


def stitch_halo_tiles_4x4(tiles: list[tuple[int, int, np.ndarray]], halo: int = 4, tile: int = 64) -> np.ndarray:
    win = tile + 2 * halo
    out = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for r, c, t in tiles:
        y0 = min(max(r * tile - halo, 0), 256 - win)
        x0 = min(max(c * tile - halo, 0), 256 - win)
        dy = r * tile - y0
        dx = c * tile - x0
        out[:, :, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t[:, :, dy:dy + tile, dx:dx + tile]
    return out


def image_metrics_rgb01(got_rgb_m11: np.ndarray, ref_rgb_m11: np.ndarray) -> dict[str, float]:
    """Compute PSNR (dB), windowed SSIM, cosine, and relL2 on [-1, 1] RGB images."""
    if not (np.isfinite(got_rgb_m11).all() and np.isfinite(ref_rgb_m11).all()):
        raise RuntimeError('Non-finite pixel values in Visage image comparison')
    g01 = np.clip((got_rgb_m11[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0).astype(np.float64)
    r01 = np.clip((ref_rgb_m11[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0).astype(np.float64)
    mse = float(np.mean((g01 - r01) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10(1.0 / mse))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_vals = []
    for ch in range(3):
        gx = g01[:, :, ch].reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        rx = r01[:, :, ch].reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        mu_g, mu_r = gx.mean(axis=1), rx.mean(axis=1)
        var_g, var_r = gx.var(axis=1), rx.var(axis=1)
        cov = ((gx - mu_g[:, None]) * (rx - mu_r[:, None])).mean(axis=1)
        s = ((2 * mu_g * mu_r + c1) * (2 * cov + c2)) / ((mu_g ** 2 + mu_r ** 2 + c1) * (var_g + var_r + c2))
        ssim_vals.append(float(s.mean()))
    base = tensor_metrics(got_rgb_m11, ref_rgb_m11)
    return dict(
        psnr_db=round(psnr, 3),
        ssim=round(float(np.mean(ssim_vals)), 6),
        cosine=base['cosine'],
        rel_l2=base['rel_l2'],
        max_abs=base['max_abs'],
    )


def save_rgb_png(rgb_m11: np.ndarray, path: Path) -> str:
    rgb01 = np.clip((rgb_m11[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)
    u8 = np.rint(rgb01 * 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.BytesIO() as buf:
        Image.fromarray(u8).save(buf, format='PNG')
        atomic_write_and_sync(path, buf.getvalue())
    return sha256_file(path)


def run_text_encoder(ex: WholeNetExecutor, bridge: dict[str, np.ndarray]) -> np.ndarray:
    h = np.ascontiguousarray(bridge['qwen_pinned_input_embeds'], dtype=np.float32)
    for l in range(8):
        h = ex.run_stage(f'qwen_layer_{l:02d}', [h]).reshape(1, 24, 1024)
    n_pre = int(len(bridge['qwen_pinned_prefix_ids']))
    n_prm = int(len(bridge['qwen_pinned_prompt_ids']))
    return np.ascontiguousarray(h[:, n_pre:n_pre + n_prm, :], dtype=np.float32)


def prepare_dit_text_branch(
    ex: WholeNetExecutor,
    bridge: dict[str, np.ndarray],
    caption: np.ndarray,
    *,
    label_prefix: str,
) -> np.ndarray:
    L = caption.shape[1]
    cap32 = np.zeros((1, 32, caption.shape[2]), dtype=np.float32)
    cap32[:, :L, :] = caption
    txt32 = ex.run_stage('dit_text_proj', [cap32], label=f'{label_prefix}_text_proj').reshape(1, 32, 768)
    txt32[:, L:, :] = bridge['dit_text_pad_embed'][L:32][None, :, :]
    regs = bridge['dit_text_registers'][None, :, :]
    return np.ascontiguousarray(np.concatenate([regs, txt32], axis=1), dtype=np.float32)


def run_dit_single_branch(
    ex: WholeNetExecutor,
    bridge: dict[str, np.ndarray],
    x_nchw: np.ndarray,
    t_scalar: float,
    txt48: np.ndarray,
    *,
    cond_pre: np.ndarray | None = None,
    img_tok_pre: np.ndarray | None = None,
    label_prefix: str = 'dit',
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cond_pre is None:
        ang = bridge['dit_angular_speeds'] * np.float32(t_scalar)
        t_sin = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).reshape(1, 1, 256).astype(np.float32)
        cond = ex.run_stage('dit_time_cond', [t_sin], label=f'{label_prefix}_time_cond').reshape(1, 1, 768)
    else:
        cond = cond_pre
    if img_tok_pre is None:
        x_flat = np.ascontiguousarray(x_nchw.reshape(1, 96, 256).transpose(0, 2, 1), dtype=np.float32)
        img_tok = ex.run_stage('dit_patch_proj', [x_flat], label=f'{label_prefix}_patch_proj').reshape(1, 256, 768)
    else:
        img_tok = img_tok_pre

    h = np.ascontiguousarray(np.concatenate([txt48, img_tok], axis=1), dtype=np.float32)
    for b in range(18):
        h = ex.run_stage(f'dit_blk_{b:02d}', [h, cond], label=f'{label_prefix}_blk_{b:02d}').reshape(1, 304, 768)
    v_flat = ex.run_stage('dit_vel_head', [np.ascontiguousarray(h[:, 48:, :]), cond], label=f'{label_prefix}_vel_head').reshape(1, 256, 96)
    vel = np.ascontiguousarray(v_flat.transpose(0, 2, 1).reshape(1, 96, 16, 16), dtype=np.float32)
    return vel, cond, img_tok


def run_vae_decoder(ex: WholeNetExecutor, latent_nchw: np.ndarray, *, tile_workers: int = 1) -> np.ndarray:
    z_flat = np.ascontiguousarray(latent_nchw.reshape(1, 96, 256).transpose(0, 2, 1), dtype=np.float32)
    h = ex.run_stage('vae_entry', [z_flat]).reshape(1, 256, 768)
    for i in range(6):
        h = ex.run_stage(f'vae_dec_{i:02d}', [h]).reshape(1, 256, 768)
    up = ex.run_stage('vae_upsample_proj', [h]).reshape(1, 256, -1)
    up_nchw = np.ascontiguousarray(up.transpose(0, 2, 1).reshape(1, -1, 16, 16), dtype=np.float32)
    h = np.ascontiguousarray(pixel_shuffle_np(up_nchw, 2).reshape(1, -1, 1024).transpose(0, 2, 1), dtype=np.float32)

    for i in range(6):
        if tile_workers > 1 and ex.backend == 'verilator':
            parts_map: dict[int, np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=min(4, tile_workers)) as pool:
                futs = {pool.submit(ex.run_stage, f'vae_hires_{i:02d}_attn_g{g}', [h]): g for g in range(4)}
                for fut in as_completed(futs):
                    parts_map[futs[fut]] = fut.result().reshape(1, 1024, 192)
            parts = [parts_map[g] for g in range(4)]
        else:
            parts = [ex.run_stage(f'vae_hires_{i:02d}_attn_g{g}', [h]).reshape(1, 1024, 192) for g in range(4)]
        acat = np.ascontiguousarray(np.concatenate(parts, axis=-1), dtype=np.float32)
        h = ex.run_stage(f'vae_hires_{i:02d}_out_proj', [h, acat]).reshape(1, 1024, 768)
        h = ex.run_stage(f'vae_hires_{i:02d}_mlp', [h]).reshape(1, 1024, 768)

    px = ex.run_stage('vae_pixel_head', [h]).reshape(1, 1024, 192)
    px_nchw = np.ascontiguousarray(px.transpose(0, 2, 1).reshape(1, 192, 32, 32), dtype=np.float32)
    img = pixel_shuffle_np(px_nchw, 8)

    def _run_tile(sname: str, tile_nchw: np.ndarray, lbl: str) -> np.ndarray:
        tmeta = ex.load_task(sname)
        if tmeta.get('logical_output_shape') != [5184, 3]:
            raise ValueError(f'{sname}: unexpected logical_output_shape {tmeta.get("logical_output_shape")} (expected [5184, 3])')
        raw = ex.run_stage(sname, [tile_nchw], label=lbl)
        if raw.shape != (5184, 3):
            raise ValueError(f'{sname}: unexpected tile output shape {raw.shape} (expected (5184, 3))')
        return np.ascontiguousarray(raw.reshape(1, 72, 72, 3).transpose(0, 3, 1, 2), dtype=np.float32)

    for stage_name in ('vae_refiner1_tile72', 'vae_refiner2_tanh_tile72'):
        tiles = extract_halo_tiles_4x4(img)
        if tile_workers > 1 and ex.backend == 'verilator':
            out_tiles: list[tuple[int, int, np.ndarray]] = []
            with ThreadPoolExecutor(max_workers=tile_workers) as pool:
                futs = {
                    pool.submit(_run_tile, stage_name, t, f'{stage_name}_r{r}c{c}'): (r, c)
                    for r, c, t in tiles
                }
                for fut in as_completed(futs):
                    r, c = futs[fut]
                    out_tiles.append((r, c, fut.result()))
        else:
            out_tiles = [
                (r, c, _run_tile(stage_name, t, f'{stage_name}_r{r}c{c}'))
                for r, c, t in tiles
            ]
        img = stitch_halo_tiles_4x4(out_tiles)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--visage-dir', type=Path, default=DEFAULT_VISAGE_DIR)
    ap.add_argument('--ref-dir', type=Path, default=None, help='Optional directory containing TRAJECTORY.npz')
    ap.add_argument('--trajectory-npz', type=Path, default=None, help='Optional explicit path to Visage TRAJECTORY.npz')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--out-json', type=Path, help='Override the receipt filename')
    ap.add_argument('--backend', choices=('verilator', 'zcu102'),
                    help='Default is zcu102 for --mock, otherwise verilator')
    ap.add_argument('--exec-mode', choices=('resident', 'audit'), default='resident',
                    help='Run one C worker (default) or launch run-task per stage on ZCU102')
    ap.add_argument('--max-resident-mb', type=int, default=1800)
    ap.add_argument('--mode', choices=('full', 'vae-only', 'dit-step0', 'text-only', 'all-77-chain'), default='all-77-chain')
    ap.add_argument('--steps', type=int, default=50, help='Denoising steps for --mode full (must be >= 1, default 50)')
    ap.add_argument('--cfg', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=1, help='Deterministic NumPy SDE RNG seed for --mode full (default: 1)')
    ap.add_argument('--prompt-npz', type=Path, default=None, help='Optional alternate prompt embeds NPZ (in-memory swap; skips default red-hair text cosine gate)')
    ap.add_argument('--custom-prompt', action='store_true', help='Skip default red-hair trajectory text cosine gate when custom prompt embeds are supplied')
    ap.add_argument('--allow-unverified-bundle-v1', action='store_true',
                    help='Explicitly opt into self-attested bundle_manifest.json + SHA256SUMS when sealed BUNDLE_INTEGRITY_MANIFEST.json is absent')
    ap.add_argument('--expected-bundle-sha256', default=None,
                    help='Optional 64-hex SHA-256 pin for bundle_manifest.json when --allow-unverified-bundle-v1 is set')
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
    ap.add_argument('--tile-workers', type=int, default=4, help='Parallel Verilator workers (hardware always runs sequentially)')
    args = ap.parse_args()
    if args.backend is None:
        args.backend = 'zcu102' if args.mock else 'verilator'

    if args.mode == 'full' and args.steps < 1:
        raise ValueError(f'--steps must be >= 1 in full mode (got {args.steps})')
    if not math.isfinite(args.cfg):
        ap.error('--cfg must be finite')
    clock_mhz = validate_clock_mhz(args.clock_mhz)

    visage_dir = args.visage_dir
    if (visage_dir / 'stages' / 'visage_image' / 'stages').is_dir():
        visage_dir = visage_dir / 'stages' / 'visage_image'

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with WholeNetExecutor(
        visage_dir,
        backend=args.backend,
        clock_mhz=clock_mhz,
        exec_mode=args.exec_mode,
        max_resident_mb=args.max_resident_mb,
        evidence_dir=args.out_dir,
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
        allow_bundle_v1=args.allow_unverified_bundle_v1,
        expected_bundle_sha256=args.expected_bundle_sha256,
    ) as ex:
        deployment = deployment_fields(ex, clock_mhz)
        bridge = ex.load_verified_npz(visage_dir / 'bridge_constants.npz')
        prompt_npz_sha256 = None
        if args.prompt_npz is not None:
            if not args.prompt_npz.is_file():
                raise FileNotFoundError(f'--prompt-npz not found: {args.prompt_npz}')
            prompt_npz_sha256 = sha256_file(args.prompt_npz)
            with np.load(args.prompt_npz, allow_pickle=False) as prm:
                for key in ('qwen_pinned_input_embeds', 'qwen_pinned_prefix_ids', 'qwen_pinned_prompt_ids'):
                    if key not in prm.files:
                        raise ValueError(f'--prompt-npz missing required key {key!r}')
                    bridge[key] = prm[key].copy()
            embeds = bridge['qwen_pinned_input_embeds']
            if embeds.shape != (1, 24, 1024) or not np.isfinite(embeds).all():
                raise ValueError(f'Invalid custom qwen_pinned_input_embeds shape/values: {embeds.shape}')
        custom_prompt = bool(args.prompt_npz is not None or args.custom_prompt or bridge.get('qwen_prompt_custom', False))
        traj_path = resolve_visage_trajectory(visage_dir, args.ref_dir, args.trajectory_npz)
        traj = ex.load_verified_npz(traj_path, manifest_key='external/visage_TRAJECTORY.npz')

        t_start = time.monotonic()
        scope_map = {
            'text-only': 'text_encoder_8L_chain',
            'dit-step0': 'dit_step0_cond_22stage_chain',
            'vae-only': 'vae_decoder_47unique_77dispatches_from_pinned_final_latent',
            'all-77-chain': 'decoupled_3chain_text8L_ditStep0_vaeFromPinnedFinalLatent_77unique_107dispatches',
            'full': f'full_{args.steps}step_cfg_generation_smoke_test_non_reference_rng',
        }
        report: dict[str, Any] = dict(
            schema='opennpu.visage_e2e_run_receipt.v2',
            backend=ex.effective_backend,
            mock=ex.mock,
            silicon_qualified=False,
            proof_source=ex.proof_source,
            runner_bin_sha256=ex.runner_bin_sha256,
            bundle_manifest_sha256=ex.bundle_manifest_sha256,
            mode=args.mode,
            execution_scope=scope_map[args.mode],
            acceptance_kind=('smoke_generation_non_reference_rng' if args.mode == 'full' else 'reference_numerical_verification'),
            visage_dir=str(visage_dir),
            trajectory_npz=str(traj_path),
            custom_prompt=custom_prompt,
            prompt_npz=(str(args.prompt_npz) if args.prompt_npz is not None else None),
            prompt_npz_sha256=prompt_npz_sha256,
            power_enabled=ex.enable_power,
        )

        checks_passed = True

        if args.mode in ('text-only', 'all-77-chain', 'full'):
            print(f'[Visage-E2E] Running Qwen3-0.6B 8-layer Text Encoder on {ex.effective_backend}...', flush=True)
            cap_hw = run_text_encoder(ex, bridge)
            if custom_prompt:
                t_ok = bool(np.isfinite(cap_hw).all() and (args.mock or float(np.std(cap_hw)) > 1e-4))
                checks_passed = checks_passed and t_ok
                report['text_encoder'] = dict(
                    layers=8,
                    passed=t_ok,
                    custom_prompt=True,
                    metrics_vs_pinned_ref=None,
                )
                print(f'  text_encoder (custom prompt): std={float(np.std(cap_hw)):.6f} passed={t_ok}', flush=True)
            else:
                cap_ref = traj['text'].astype(np.float32)
                tm = tensor_metrics(cap_hw, cap_ref)
                t_ok = (tm['cosine'] > 0.99 and tm['rel_l2'] < 0.10) if not args.mock else bool(np.isfinite(cap_hw).all())
                checks_passed = checks_passed and t_ok
                report['text_encoder'] = dict(layers=8, passed=t_ok, custom_prompt=False, metrics_vs_pinned_ref=tm)
                print('  text_encoder:', tm, f'passed={t_ok}', flush=True)
        else:
            cap_hw = traj['text'].astype(np.float32)

        if args.mode in ('dit-step0', 'all-77-chain', 'full'):
            ex.unload_all('dit')
        if args.mode in ('dit-step0', 'all-77-chain'):
            print(f'[Visage-E2E] Running ALL 22 DiT stages (step-0 cond) on {ex.effective_backend}...', flush=True)
            txt48 = prepare_dit_text_branch(ex, bridge, cap_hw, label_prefix='dit_step0_cond')
            x0 = traj['denoiser_inputs'][0:1].astype(np.float32)
            t0 = float(np.asarray(traj['timesteps'][0]).reshape(-1)[0])
            v_hw, _, _ = run_dit_single_branch(ex, bridge, x0, t0, txt48, label_prefix='dit_step0_cond')
            v_ref = traj['branch_velocities'][0, 0:1].astype(np.float32)
            dm = tensor_metrics(v_hw, v_ref)
            d_ok = (dm['cosine'] > 0.99 and dm['rel_l2'] < 0.15) if not args.mock else bool(np.isfinite(v_hw).all())
            checks_passed = checks_passed and d_ok
            report['dit_step0_cond'] = dict(blocks=18, passed=d_ok, metrics_vs_pinned_ref=dm)
            save_npy(args.out_dir / 'dit_step0_vel_hw.npy', v_hw)
            print('  dit_step0_cond:', dm, f'passed={d_ok}', flush=True)

        if args.mode == 'full':
            # Pure NumPy deterministic SDE loop starting from pinned initial noise (zero PyTorch dependency on ZCU102!)
            print(f'[Visage-E2E] Running FULL {args.steps}-step CFG={args.cfg} SDE DiT generation on {ex.effective_backend}...', flush=True)
            txt48_cond = prepare_dit_text_branch(ex, bridge, cap_hw, label_prefix='full_cond')
            txt48_uncond = prepare_dit_text_branch(ex, bridge, np.zeros_like(cap_hw), label_prefix='full_uncond')
            x = traj['denoiser_inputs'][0:1].astype(np.float32).copy()
            rng = np.random.default_rng(args.seed)
            t_lin = np.linspace(1.0, 0.0, args.steps + 1, dtype=np.float32)
            shift = 3.3
            ts = shift * t_lin / (1.0 + (shift - 1.0) * t_lin)
            for s in range(args.steps):
                t_cur, t_next = float(ts[s]), float(ts[s + 1])
                t = t_cur
                if 0.0 < t_cur < 0.9:
                    t = min(t_cur * 1.3, 0.9)
                    scale = (1.0 - t) / (1.0 - t_cur)
                    var = max(t * t - (scale * t_cur) ** 2, 0.0)
                    z_n = rng.standard_normal(x.shape, dtype=np.float32)
                    x = scale * x + math.sqrt(var) * z_n
                v_c, cond_s, img_s = run_dit_single_branch(ex, bridge, x, t, txt48_cond, label_prefix=f's{s:02d}_cond')
                v_u, _, _ = run_dit_single_branch(
                    ex, bridge, x, t, txt48_uncond, cond_pre=cond_s, img_tok_pre=img_s, label_prefix=f's{s:02d}_uncond'
                )
                v = v_u + args.cfg * (v_c - v_u)
                x = x + (t_next - t) * v
                print(f'  step {s+1:02d}/{args.steps:02d} done (t={t:.4f} -> {t_next:.4f})', flush=True)
            final_latent = x
            save_npy(args.out_dir / 'full_gen_latent_hw.npy', final_latent)
            lm = tensor_metrics(final_latent, traj['final_latent'].astype(np.float32))
            f_ok = bool(np.isfinite(final_latent).all() and float(np.std(final_latent)) > 1e-4)
            checks_passed = checks_passed and f_ok
            report['full_denoise'] = dict(steps=args.steps, cfg=args.cfg, passed=f_ok, latent_metrics_vs_pinned_ref=lm)
        elif args.mode in ('vae-only', 'all-77-chain'):
            final_latent = traj['final_latent'].astype(np.float32)

        if args.mode in ('vae-only', 'all-77-chain', 'full'):
            ex.unload_all('vae')
            print(f'[Visage-E2E] Running ALL 47 VAE Decoder stages (77 dispatches) -> 256x256 RGB PNG on {ex.effective_backend}...', flush=True)
            rgb_hw = run_vae_decoder(ex, final_latent, tile_workers=args.tile_workers)
            ref_rgb = traj['pixels'].astype(np.float32)
            hw_png = args.out_dir / f'visage_{ex.effective_backend}_{args.mode}.png'
            ref_png = args.out_dir / 'visage_pytorch_reference.png'
            hw_png_sha = save_rgb_png(rgb_hw, hw_png)
            ref_png_sha = save_rgb_png(ref_rgb, ref_png)
            img_m = image_metrics_rgb01(rgb_hw, ref_rgb)
            if args.mock:
                v_ok = bool(np.isfinite(rgb_hw).all())
            elif args.mode == 'full':
                v_ok = bool(np.isfinite(rgb_hw).all() and float(np.std(rgb_hw)) > 1e-3)
            else:
                v_ok = bool(img_m['psnr_db'] > 30.0 and img_m['cosine'] > 0.99)
            checks_passed = checks_passed and v_ok
            save_npy(args.out_dir / 'vae_rgb_hw.npy', rgb_hw)
            report['vae_decoder'] = dict(
                unique_stages=47,
                dispatches=77,
                passed=v_ok,
                hw_png=str(hw_png),
                hw_png_sha256=hw_png_sha,
                ref_png=str(ref_png),
                ref_png_sha256=ref_png_sha,
                metrics_vs_pinned_ref=img_m,
            )
            print(f'  {hw_png}  256×256 RGB  PSNR {img_m["psnr_db"]:.3f} dB  '
                  f'SSIM {img_m["ssim"]:.6f}  passed={v_ok}', flush=True)

        total_cycles = sum(int(s['cycles']) for s in ex.stage_stats if s.get('cycles') is not None)
        report['passed'] = bool(checks_passed)
        report['silicon_qualified'] = bool(ex.silicon_qualified and report['passed'])
        report['stages_executed'] = len(ex.stage_stats)
        report['total_cycles'] = total_cycles
        report['clock_mhz'] = clock_mhz
        report['estimated_ms_at_clock_mhz'] = round(total_cycles / (clock_mhz * 1e3), 3) if total_cycles else None
        report['elapsed_wall_s'] = round(time.monotonic() - t_start, 2)
        report['model'] = 'visage_image'
        report['trajectory_sha256'] = (
            ex._bundle_manifest.get('reference_files_sha256', {}).get('external/visage_TRAJECTORY.npz')
            or sha256_file(traj_path)
        )
        report.update(deployment)
        report.update(power_summary(ex.stage_stats, enabled=ex.enable_power, live=ex.effective_backend == "zcu102"))
        report['stage_stats'] = ex.stage_stats

        rpath = args.out_json or (args.out_dir / f'VISAGE_E2E_RECEIPT_{ex.effective_backend}_{args.mode}.json')
        report.update(ex.finish())
        atomic_write_and_sync(rpath, json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(
            f'[Visage-E2E] COMPLETE! passed={report["passed"]} dispatches={len(ex.stage_stats)} '
            f'total_cycles={total_cycles:,} receipt={rpath}',
            flush=True,
        )
        if not report['passed']:
            sys.exit(1)


if __name__ == '__main__':
    main()
