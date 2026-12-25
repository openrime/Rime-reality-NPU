"""Portable sample capture and stage construction adapted from build_visage_wholenet_e2e.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from .registry import digest as sha256_file

CHECKPOINT: Path
_WORKER_MODELS: dict[str, Any] = {}


def _get_worker_models() -> dict[str, Any]:
    if not _WORKER_MODELS:
        import torch
        import transformers
        from . import visage_wholenet_modules as vm

        torch.set_num_threads(1)
        dit, vae, dit_cfg, vae_cfg = vm.load_upstream_visage_models(CHECKPOINT, dtype=torch.float32)
        qwen = transformers.AutoModel.from_pretrained(
            (CHECKPOINT / 'Qwen3-0.6B-visage'), local_files_only=True, torch_dtype=torch.float32
        )
        qwen.layers = qwen.layers[:8]
        qwen.norm = torch.nn.Identity()
        qwen.eval()
        _WORKER_MODELS.update(dit=dit, vae=vae, qwen=qwen, dit_cfg=dit_cfg, vae_cfg=vae_cfg)
    return _WORKER_MODELS


def _build_stage_module_and_inputs(stage_name: str, sample_dir: Path) -> tuple[Any, tuple[Any, ...], tuple[str, ...]]:
    import torch
    from . import visage_wholenet_modules as vm

    m = _get_worker_models()
    dit, vae, qwen = m['dit'], m['vae'], m['qwen']
    samples = np.load(sample_dir / 'stage_sample_inputs.npz')

    if stage_name.startswith('qwen_layer_'):
        idx = int(stage_name.split('_')[-1])
        mod = vm.Qwen3TextLayerStage(qwen.layers[idx], seq=24).eval()
        x = torch.from_numpy(samples[f'qwen_in_{idx:02d}']).float()
        return mod, (x,), ('x',)
    if stage_name == 'dit_time_cond':
        mod = vm.DiTTimeCondStage(dit).eval()
        return mod, (torch.from_numpy(samples['dit_t_sin']).float(),), ('t_sin',)
    if stage_name == 'dit_text_proj':
        mod = vm.DiTTextProjStage(dit).eval()
        return mod, (torch.from_numpy(samples['dit_text32']).float(),), ('text',)
    if stage_name == 'dit_patch_proj':
        mod = vm.DiTPatchProjStage(dit).eval()
        return mod, (torch.from_numpy(samples['dit_x_flat']).float(),), ('x_flat',)
    if stage_name.startswith('dit_blk_'):
        idx = int(stage_name.split('_')[-1])
        mod = vm.DiTBlockStage(dit.blocks[idx]).eval()
        x = torch.from_numpy(samples[f'dit_blk_in_{idx:02d}']).float()
        cond = torch.from_numpy(samples['dit_cond']).float()
        return mod, (x, cond), ('x', 'cond')
    if stage_name == 'dit_vel_head':
        mod = vm.DiTVelHeadStage(dit).eval()
        return (
            mod,
            (torch.from_numpy(samples['dit_vel_in']).float(), torch.from_numpy(samples['dit_cond']).float()),
            ('x_img', 'cond'),
        )
    if stage_name == 'vae_entry':
        mod = vm.VAEEntryStage(vae).eval()
        return mod, (torch.from_numpy(samples['vae_z_flat']).float(),), ('latent_flat',)
    if stage_name.startswith('vae_dec_'):
        idx = int(stage_name.split('_')[-1])
        mod = vm.VAEDecoderBlockStage(vae.vit_decoder.blocks[idx], grid=16).eval()
        return mod, (torch.from_numpy(samples[f'vae_dec_in_{idx:02d}']).float(),), ('x',)
    if stage_name == 'vae_upsample_proj':
        mod = vm.VAEUpsampleProjStage(vae.vit_decoder).eval()
        return mod, (torch.from_numpy(samples['vae_up_in']).float(),), ('x',)
    if stage_name.startswith('vae_hires_'):
        parts = stage_name.split('_')
        idx = int(parts[2])
        sub = '_'.join(parts[3:])
        blk = vae.vit_decoder.hires_blocks[idx]
        if sub.startswith('attn_g'):
            g = int(sub[-1])
            mod = vm.VAEHiresAttnHeadGroupStage(blk, h_start=3 * g, h_count=3, grid=32).eval()
            return mod, (torch.from_numpy(samples[f'vae_hires_in_{idx:02d}']).float(),), ('x',)
        if sub == 'out_proj':
            mod = vm.VAEHiresOutProjStage(blk).eval()
            return (
                mod,
                (
                    torch.from_numpy(samples[f'vae_hires_in_{idx:02d}']).float(),
                    torch.from_numpy(samples[f'vae_hires_acat_{idx:02d}']).float(),
                ),
                ('x', 'attn_cat'),
            )
        if sub == 'mlp':
            mod = vm.VAEHiresMlpStage(blk).eval()
            return mod, (torch.from_numpy(samples[f'vae_hires_mlp_in_{idx:02d}']).float(),), ('x',)
    if stage_name == 'vae_pixel_head':
        mod = vm.VAEPixelHeadStage(vae.vit_decoder).eval()
        return mod, (torch.from_numpy(samples['vae_px_in']).float(),), ('x',)
    if stage_name == 'vae_refiner1_tile72':
        mod = vm.VAERefinerTileStage(vae.vit_decoder.refiner, apply_tanh=False).eval()
        return mod, (torch.from_numpy(samples['vae_ref1_tile']).float(),), ('img_tile',)
    if stage_name == 'vae_refiner2_tanh_tile72':
        mod = vm.VAERefinerTileStage(vae.vit_decoder.refiner2, apply_tanh=True).eval()
        return mod, (torch.from_numpy(samples['vae_ref2_tile']).float(),), ('img_tile',)
    raise ValueError(f'Unknown stage: {stage_name}')


def prepare_real_sample_inputs_and_bridge(out_root: Path) -> dict[str, Any]:
    """Run one PyTorch FP32 forward pass on the pinned reference inputs to capture
    real-distribution calibration inputs for every stage + export frozen bridge constants."""
    import torch
    import transformers
    from . import visage_wholenet_modules as vm

    out_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # Verify upstream checkpoints against official reference RESULT.json
    ref_res = json.loads((CHECKPOINT / 'reference' / 'RESULT.json').read_text(encoding='utf-8'))
    inp_meta = json.loads((CHECKPOINT / 'reference' / 'INPUT.json').read_text(encoding='utf-8'))
    exp_w = ref_res['weights_sha256']
    for key, path in (
        ('transformer/model.safetensors', (CHECKPOINT / 'Visage-Image-dit') / 'model.safetensors'),
        ('vae/model.safetensors', (CHECKPOINT / 'Visage-Image-vae') / 'model.safetensors'),
        ('text/model.safetensors', (CHECKPOINT / 'Qwen3-0.6B-visage') / 'model.safetensors'),
    ):
        got = sha256_file(path)
        if got != exp_w[key]:
            raise RuntimeError(f'Checkpoint SHA mismatch for {key}: {got} != {exp_w[key]}')
    if sha256_file((CHECKPOINT / 'visage_image-1.0.1-py3-none-any.whl')) != ref_res['wheel_sha256']:
        raise RuntimeError('Visage wheel SHA mismatch!')

    sample_npz = out_root / 'stage_sample_inputs.npz'
    bridge_npz = out_root / 'bridge_constants.npz'
    if sample_npz.is_file() and bridge_npz.is_file():
        return dict(
            weights_sha256=exp_w,
            wheel_sha256=ref_res['wheel_sha256'],
            ref_image_sha256=ref_res['artifacts']['image.png'],
            ref_trajectory_sha256=ref_res['artifacts']['TRAJECTORY.npz'],
            bridge_constants_sha256=sha256_file(bridge_npz),
        )

    dit, vae, _, _ = vm.load_upstream_visage_models(CHECKPOINT, dtype=torch.float32)
    qwen = transformers.AutoModel.from_pretrained((CHECKPOINT / 'Qwen3-0.6B-visage'), local_files_only=True, torch_dtype=torch.float32)
    qwen.layers = qwen.layers[:8]
    qwen.norm = torch.nn.Identity()
    qwen.eval()

    traj = np.load(CHECKPOINT / 'reference' / 'TRAJECTORY.npz')
    arrays: dict[str, np.ndarray] = {}

    with torch.no_grad():
        # 1. Qwen3-0.6B 8 layers (real pinned prompt tokens)
        ids = inp_meta['prefix_ids'] + inp_meta['prompt_ids']
        tok24 = torch.tensor([ids + [0] * (24 - len(ids))], dtype=torch.long)
        hq = qwen.embed_tokens(tok24)
        qwen_embed_pinned = hq.numpy().copy()
        for l in range(8):
            arrays[f'qwen_in_{l:02d}'] = hq.numpy().astype(np.float32)
            hq = vm.Qwen3TextLayerStage(qwen.layers[l], seq=24).eval()(hq)

        # 2. DiT step-0 conditional branch
        x0 = torch.from_numpy(traj['denoiser_inputs'][0:1]).float()
        t0 = torch.from_numpy(traj['timesteps'][0:1]).float().reshape(1, 1)
        cap = torch.from_numpy(traj['text']).float()
        mask = torch.from_numpy(traj['mask']).bool()
        t_sin = dit.time_embed[0](t0).reshape(1, 1, 256)
        arrays['dit_t_sin'] = t_sin.numpy().astype(np.float32)
        cond = vm.DiTTimeCondStage(dit).eval()(t_sin)
        arrays['dit_cond'] = cond.numpy().astype(np.float32)

        cap32 = torch.cat([cap, torch.zeros(1, 32 - cap.shape[1], cap.shape[-1])], dim=1)
        arrays['dit_text32'] = cap32.numpy().astype(np.float32)
        txt32 = vm.DiTTextProjStage(dit).eval()(cap32)
        L = int(mask.sum().item())
        txt32[:, L:] = dit.text_pad_embed[L:32]
        txt48 = torch.cat([dit.text_registers[None], txt32], dim=1)

        x_flat = x0.flatten(2).transpose(1, 2).contiguous()
        arrays['dit_x_flat'] = x_flat.numpy().astype(np.float32)
        img_tok = vm.DiTPatchProjStage(dit).eval()(x_flat)
        hd = torch.cat([txt48, img_tok], dim=1)
        for i in range(18):
            arrays[f'dit_blk_in_{i:02d}'] = hd.numpy().astype(np.float32)
            hd = vm.DiTBlockStage(dit.blocks[i]).eval()(hd, cond)
        arrays['dit_vel_in'] = hd[:, 48:].contiguous().numpy().astype(np.float32)

        # 3. VAE Decoder on real final_latent
        z = torch.from_numpy(traj['final_latent']).float()
        z_flat = z.flatten(2).transpose(1, 2).contiguous()
        arrays['vae_z_flat'] = z_flat.numpy().astype(np.float32)
        hv = vm.VAEEntryStage(vae).eval()(z_flat)
        for i in range(6):
            arrays[f'vae_dec_in_{i:02d}'] = hv.numpy().astype(np.float32)
            hv = vm.VAEDecoderBlockStage(vae.vit_decoder.blocks[i], grid=16).eval()(hv)
        arrays['vae_up_in'] = hv.numpy().astype(np.float32)
        up = vm.VAEUpsampleProjStage(vae.vit_decoder).eval()(hv)
        hv = torch.nn.functional.pixel_shuffle(up.transpose(1, 2).reshape(1, -1, 16, 16), 2).flatten(2).transpose(1, 2).contiguous()
        for i in range(6):
            blk = vae.vit_decoder.hires_blocks[i]
            arrays[f'vae_hires_in_{i:02d}'] = hv.numpy().astype(np.float32)
            parts = [vm.VAEHiresAttnHeadGroupStage(blk, h_start=3 * g, h_count=3, grid=32).eval()(hv) for g in range(4)]
            acat = torch.cat(parts, dim=-1)
            arrays[f'vae_hires_acat_{i:02d}'] = acat.numpy().astype(np.float32)
            hv = vm.VAEHiresOutProjStage(blk).eval()(hv, acat)
            arrays[f'vae_hires_mlp_in_{i:02d}'] = hv.numpy().astype(np.float32)
            hv = vm.VAEHiresMlpStage(blk).eval()(hv)
        arrays['vae_px_in'] = hv.numpy().astype(np.float32)
        px = vm.VAEPixelHeadStage(vae.vit_decoder).eval()(hv)
        im = torch.nn.functional.pixel_shuffle(px.transpose(1, 2).reshape(1, 192, 32, 32), 8).numpy().astype(np.float32)
        tiles1 = vm.extract_halo_tiles_4x4(im)
        arrays['vae_ref1_tile'] = tiles1[0][2].astype(np.float32)
        r1 = vm.VAERefinerTileStage(vae.vit_decoder.refiner, apply_tanh=False).eval()
        im1 = vm.stitch_halo_tiles_4x4([(r, c, r1(torch.from_numpy(t)).numpy()) for r, c, t in tiles1])
        tiles2 = vm.extract_halo_tiles_4x4(im1)
        arrays['vae_ref2_tile'] = tiles2[0][2].astype(np.float32)

        # Save bridge constants (tiny non-compute host glue tables)
        np.savez(
            bridge_npz,
            dit_angular_speeds=dit.time_embed[0].angular_speeds.detach().numpy().astype(np.float32),
            dit_text_pad_embed=dit.text_pad_embed.detach().numpy().astype(np.float32),
            dit_text_registers=dit.text_registers.detach().numpy().astype(np.float32),
            vae_latent_mean=vae.latent_mean.detach().numpy().astype(np.float32),
            vae_latent_std=vae.latent_std.detach().numpy().astype(np.float32),
            qwen_pinned_input_embeds=qwen_embed_pinned.astype(np.float32),
            qwen_pinned_prefix_ids=np.array(inp_meta['prefix_ids'], dtype=np.int64),
            qwen_pinned_prompt_ids=np.array(inp_meta['prompt_ids'], dtype=np.int64),
        )
        np.savez(sample_npz, **arrays)

    return dict(
        weights_sha256=exp_w,
        wheel_sha256=ref_res['wheel_sha256'],
        ref_image_sha256=ref_res['artifacts']['image.png'],
        ref_trajectory_sha256=ref_res['artifacts']['TRAJECTORY.npz'],
        bridge_constants_sha256=sha256_file(bridge_npz),
    )


def all_stage_names() -> list[str]:
    names: list[str] = []
    # 1. Text Encoder: Qwen3-0.6B 8 layers
    for i in range(8):
        names.append(f'qwen_layer_{i:02d}')
    # 2. DiT: entry + all 18 blocks + velocity head
    names.extend(['dit_time_cond', 'dit_text_proj', 'dit_patch_proj'])
    for i in range(18):
        names.append(f'dit_blk_{i:02d}')
    names.append('dit_vel_head')
    # 3. VAE Decoder: entry + all 6 dec blocks + upsample + all 6 hires blocks (4x3h+proj+mlp) + pixel head + 2 halo refiners
    names.append('vae_entry')
    for i in range(6):
        names.append(f'vae_dec_{i:02d}')
    names.append('vae_upsample_proj')
    for i in range(6):
        for g in range(4):
            names.append(f'vae_hires_{i:02d}_attn_g{g}')
        names.append(f'vae_hires_{i:02d}_out_proj')
        names.append(f'vae_hires_{i:02d}_mlp')
    names.extend(['vae_pixel_head', 'vae_refiner1_tile72', 'vae_refiner2_tanh_tile72'])
    return names


