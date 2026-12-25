"""Portable sample capture and stage construction adapted from build_llm_vlm_ssm_wholenet_e2e.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from .registry import sample_image

CHECKPOINT: Path
_CACHE: dict[str, Any] = {}



def _load_weights(model_key: str) -> Any:
    if model_key not in _CACHE:
        import torch
        from safetensors.torch import load_file
        import transformers
        from . import llm_vlm_ssm_wholenet_modules as lm

        torch.set_num_threads(1)
        if model_key == 'qwen3_0p6b_w4':
            _CACHE[model_key] = transformers.AutoModelForCausalLM.from_pretrained(
                CHECKPOINT, torch_dtype=torch.float32, local_files_only=True
            ).eval()
        elif model_key == 'qwen3_1p7b_w4':
            _CACHE[model_key] = transformers.AutoModelForCausalLM.from_pretrained(
                CHECKPOINT, torch_dtype=torch.float32, local_files_only=True
            ).eval()
        elif model_key == 'smolvlm2_256m':
            _CACHE[model_key] = load_file(str(CHECKPOINT / 'model.safetensors'))
        elif model_key == 'mamba2_370m':
            _CACHE[model_key] = torch.load(
                str(CHECKPOINT / 'pytorch_model.bin'), map_location='cpu', weights_only=True
            )
        elif model_key == 'gated_deltanet_340m':
            _CACHE[model_key] = load_file(str(CHECKPOINT / 'model.safetensors'))
        else:
            raise ValueError(f'Unknown model_key: {model_key}')
    return _CACHE[model_key]


def stage_list_for_model(model_key: str) -> list[str]:
    if model_key in ('qwen3_0p6b_w4', 'qwen3_1p7b_w4'):
        return [f'layer_{i:02d}' for i in range(28)] + ['final_norm']
    if model_key == 'smolvlm2_256m':
        return (
            ['vis_patch_embed']
            + [f'vis_blk_{i:02d}' for i in range(12)]
            + ['vis_post_ln', 'connector_proj']
            + [f'txt_layer_{i:02d}' for i in range(30)]
            + ['txt_norm']
        )
    if model_key == 'mamba2_370m':
        out = []
        for i in range(48):
            out.extend([f'l{i:02d}_in', f'l{i:02d}_conv', f'l{i:02d}_out'])
        out.append('norm_f')
        return out
    if model_key == 'gated_deltanet_340m':
        out = []
        for i in range(24):
            out.extend([f'l{i:02d}_in', f'l{i:02d}_conv', f'l{i:02d}_out_mlp'])
        out.append('final_norm')
        return out
    raise ValueError(f'Unknown model_key: {model_key}')


def weight_quant_for_stage(model_key: str, stage_name: str) -> str:
    if stage_name in ('final_norm', 'txt_norm', 'norm_f', 'vis_patch_embed', 'vis_post_ln'):
        return 'none'
    if stage_name.startswith('vis_blk_') or stage_name.endswith('_conv'):
        return 'none'
    return 'w4_g32'


def prepare_model_references(model_key: str, out_root: Path) -> dict[str, Any]:
    import torch
    import transformers
    from . import llm_vlm_ssm_wholenet_modules as lm

    mdir = out_root / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    ref_json = mdir / 'reference_info.json'
    inputs_npz = mdir / 'stage_inputs.npz'
    if ref_json.is_file() and inputs_npz.is_file():
        return json.loads(ref_json.read_text(encoding='utf-8'))

    arrays: dict[str, np.ndarray] = {}
    ref_info: dict[str, Any] = {'model': model_key}
    torch.set_num_threads(1)

    with torch.no_grad():
        if model_key in ('qwen3_0p6b_w4', 'qwen3_1p7b_w4'):
            ckpt = CHECKPOINT
            hidden = 1024 if model_key == 'qwen3_0p6b_w4' else 2048
            tok = transformers.AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
            prompt = 'In modern FPGA accelerator design, hardware-software co-design enables efficient real-time neural'
            ids = tok(prompt, return_tensors='pt')['input_ids'][:, :16]
            m = _load_weights(model_key)
            ref_out = m(input_ids=ids, output_hidden_states=True)
            h = m.model.embed_tokens(ids)
            embed_np = h.numpy().astype(np.float32)
            for i in range(28):
                arrays[f'in_layer_{i:02d}'] = h.numpy().astype(np.float32)
                h = lm.Qwen3LayerStage(
                    m.model.layers[i], seq=16, hidden=hidden, q_heads=16, kv_heads=8, head_dim=128
                ).eval()(h)
            arrays['in_final_norm'] = h.numpy().astype(np.float32)
            h_norm = lm.RMSNormStage(m.model.norm.weight, eps=float(m.model.norm.variance_epsilon)).eval()(h)
            logits_last = m.lm_head(h_norm)[0, -1].numpy().astype(np.float32)
            ref_logits_last = ref_out.logits[0, -1].numpy().astype(np.float32)
            diff = float(np.max(np.abs(logits_last - ref_logits_last)))
            if not (diff < 1e-3):
                raise ValueError(f'{model_key} wrapper diff={diff}')
            top5 = np.argsort(-ref_logits_last)[:5].tolist()
            top256 = np.argsort(-ref_logits_last)[:256].astype(np.int64)
            lm_w_top256 = m.lm_head.weight.detach().float().numpy()[top256].astype(np.float32)
            np.savez(
                mdir / 'bridge_constants.npz',
                embed_input=embed_np,
                input_ids=ids.numpy().astype(np.int64),
                lm_head_top256_ids=top256,
                lm_head_top256_weights=lm_w_top256,
            )
            np.save(mdir / 'pytorch_ref_hidden.npy', h_norm.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_last_logits.npy', ref_logits_last)
            ref_info.update(
                prompt=tok.decode(ids[0]),
                seq_len=16,
                wrapper_max_abs_diff=diff,
                top1_id=int(top5[0]),
                top1_token=tok.decode([int(top5[0])]),
                top5_ids=[int(x) for x in top5],
                top5_tokens=[tok.decode([int(x)]) for x in top5],
            )

        elif model_key == 'smolvlm2_256m':
            ckpt = CHECKPOINT
            m2 = transformers.AutoModelForImageTextToText.from_pretrained(
                ckpt, torch_dtype=torch.float32, local_files_only=True
            ).eval()
            tok2 = transformers.AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
            sd = _load_weights(model_key)

            # Real dog.jpg resized to 256x256 -> (x/255 - 0.5)/0.5
            img = sample_image().resize((256, 256), Image.BICUBIC)
            px_np = ((np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
            px = torch.from_numpy(px_np)
            pm = torch.ones((1, 16, 16), dtype=torch.bool)
            vref = m2.model.vision_model(pixel_values=px, patch_attention_mask=pm).last_hidden_state
            cref = m2.model.connector(vref)

            arrays['in_vis_patch_embed'] = px_np.astype(np.float32)
            pe = lm.SigLIPPatchEmbedStage(sd).eval()(px)
            emb_ref = m2.model.vision_model.embeddings(px, patch_attention_mask=pm)
            vis_pos_added = (emb_ref - pe.flatten(2).transpose(1, 2)).numpy().astype(np.float32)
            hv = emb_ref.clone()
            for i in range(12):
                arrays[f'in_vis_blk_{i:02d}'] = hv.numpy().astype(np.float32)
                hv = lm.SigLIPBlockStage(sd, i, seq=256).eval()(hv)
            arrays['in_vis_post_ln'] = hv.numpy().astype(np.float32)
            hv = lm.LayerNormStage(
                sd['model.vision_model.post_layernorm.weight'],
                sd['model.vision_model.post_layernorm.bias'],
                eps=1e-6,
            ).eval()(hv)
            vdiff = float((hv - vref).abs().max().item())
            if not (vdiff < 1e-4):
                raise ValueError(f'SmolVLM2 vision diff={vdiff}')
            ps_np = lm.smolvlm_pixel_shuffle_np(hv.numpy().astype(np.float32), scale_factor=4)
            arrays['in_connector_proj'] = ps_np
            cv = lm.SmolVLMConnectorStage(sd).eval()(torch.from_numpy(ps_np))
            cdiff = float((cv - cref).abs().max().item())
            if not (cdiff < 1e-4):
                raise ValueError(f'SmolVLM2 connector diff={cdiff}')

            # Text 30L branch
            prompt = 'A photo of a friendly golden retriever dog sitting on green grass in bright sunlight today'
            ids = tok2(prompt, return_tensors='pt')['input_ids'][:, :16]
            ref_txt = m2.model.text_model(input_ids=ids).last_hidden_state
            ht = m2.model.text_model.embed_tokens(ids)
            txt_embed_np = ht.numpy().astype(np.float32)
            for i in range(30):
                arrays[f'in_txt_layer_{i:02d}'] = ht.numpy().astype(np.float32)
                ht = lm.SmolVLMTextLayerStage(sd, i, seq=16).eval()(ht)
            arrays['in_txt_norm'] = ht.numpy().astype(np.float32)
            ht_norm = lm.RMSNormStage(sd['model.text_model.norm.weight'], eps=1e-5).eval()(ht)
            tdiff = float((ht_norm - ref_txt).abs().max().item())
            if not (tdiff < 1e-4):
                raise ValueError(f'SmolVLM2 text diff={tdiff}')
            ref_logits_last = m2.lm_head(ref_txt)[0, -1].numpy().astype(np.float32)
            top5 = np.argsort(-ref_logits_last)[:5].tolist()
            top256 = np.argsort(-ref_logits_last)[:256].astype(np.int64)
            lm_w_top256 = sd['lm_head.weight'].float().numpy()[top256].astype(np.float32)

            # Multimodal bridge in the final board runner uses ten of sixteen visual tokens.
            prefix_ids, suffix_ids = [49189, 49152], [49189, 669, 2744, 253]
            prefix = m2.model.text_model.embed_tokens(torch.tensor([prefix_ids]))
            suffix = m2.model.text_model.embed_tokens(torch.tensor([suffix_ids]))
            mixed = torch.cat([prefix, cref[:, :10], suffix], dim=1)
            mm_hidden = m2.model.text_model(inputs_embeds=mixed).last_hidden_state
            mm_logits = m2.lm_head(mm_hidden)[0, -1].numpy().astype(np.float32)
            mm_ids = np.argsort(-mm_logits)[:256].astype(np.int64)
            np.save(mdir / 'pytorch_ref_mm_hidden.npy', mm_hidden.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_mm_logits.npy', mm_logits)
            ref_info.update(
                mm_prefix_ids=prefix_ids,
                mm_suffix_ids=suffix_ids,
                mm_vis_tokens=10,
                mm_top1_id=int(mm_ids[0]),
                mm_top1_token=tok2.decode([int(mm_ids[0])]),
                mm_top5_ids=mm_ids[:5].tolist(),
                mm_top5_tokens=[tok2.decode([int(x)]) for x in mm_ids[:5]],
            )
            np.savez(
                mdir / 'bridge_constants.npz',
                mm_vis_count=np.asarray([10], dtype=np.int64),
                mm_prefix_embeds=prefix.numpy().astype(np.float32),
                mm_suffix_embeds=suffix.numpy().astype(np.float32),
                mm_lm_head_top256_ids=mm_ids,
                mm_lm_head_top256_weights=sd['lm_head.weight'][mm_ids].float().numpy(),
                vis_pixel_values=px_np.astype(np.float32),
                vis_pos_added=vis_pos_added,
                txt_embed_input=txt_embed_np,
                input_ids=ids.numpy().astype(np.int64),
                lm_head_top256_ids=top256,
                lm_head_top256_weights=lm_w_top256,
            )
            np.save(mdir / 'pytorch_ref_connector.npy', cref.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_txt_hidden.npy', ref_txt.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_last_logits.npy', ref_logits_last)
            ref_info.update(
                prompt=tok2.decode(ids[0]),
                vision_max_abs_diff=vdiff,
                connector_max_abs_diff=cdiff,
                text_max_abs_diff=tdiff,
                top1_id=int(top5[0]),
                top1_token=tok2.decode([int(top5[0])]),
                top5_ids=[int(x) for x in top5],
                top5_tokens=[tok2.decode([int(x)]) for x in top5],
            )
            del m2

        elif model_key == 'mamba2_370m':
            ckpt = CHECKPOINT
            sd = _load_weights(model_key)
            # Standard GPT-2 token IDs: "The capital of France is Paris, and it is known for its iconic architecture and"
            ids = torch.tensor([[464, 3139, 286, 4881, 318, 6342, 11, 290, 340, 318, 1900, 329, 663, 7420, 2652, 290]], dtype=torch.long)
            emb_w = sd['backbone.embedding.weight'].float()
            h = emb_w[ids]  # [1, 16, 1024]
            embed_np = h.numpy().astype(np.float32)

            a_logs = np.stack([sd[f'backbone.layers.{i}.mixer.A_log'].float().numpy() for i in range(48)], axis=0)
            ds = np.stack([sd[f'backbone.layers.{i}.mixer.D'].float().numpy() for i in range(48)], axis=0)
            dt_biases = np.stack([sd[f'backbone.layers.{i}.mixer.dt_bias'].float().numpy() for i in range(48)], axis=0)

            for i in range(48):
                arrays[f'in_l{i:02d}_in'] = h.numpy().astype(np.float32)
                zxbcdt = lm.Mamba2InProjStage(sd, i).eval()(h).numpy().astype(np.float32)
                z = zxbcdt[:, :, :2048]
                xbc = zxbcdt[:, :, 2048:4352]  # [1, 16, 2304]
                dt_raw = zxbcdt[:, :, 4352:4384]  # [1, 16, 32]
                # Left causal pad 3 zeros along seq -> [1, 19, 2304]
                xbc_pad = np.ascontiguousarray(np.pad(xbc, ((0, 0), (3, 0), (0, 0)), mode='constant'), dtype=np.float32)
                arrays[f'in_l{i:02d}_conv'] = xbc_pad
                xbc_seq = lm.Mamba2Conv1dStage(sd, i, seq=16).eval()(torch.from_numpy(xbc_pad)).numpy().astype(np.float32)
                y_ssm = lm.mamba2_ssd_scan_np(
                    xbc_seq[:, :, :2048], xbc_seq[:, :, 2048:2176], xbc_seq[:, :, 2176:2304],
                    dt_raw, dt_biases[i], a_logs[i], ds[i],
                )
                arrays[f'in_l{i:02d}_out_x'] = h.numpy().astype(np.float32)
                arrays[f'in_l{i:02d}_out_y'] = y_ssm
                arrays[f'in_l{i:02d}_out_z'] = np.ascontiguousarray(z, dtype=np.float32)
                h = lm.Mamba2OutStage(sd, i).eval()(h, torch.from_numpy(y_ssm), torch.from_numpy(np.ascontiguousarray(z)))

            arrays['in_norm_f'] = h.numpy().astype(np.float32)
            h_norm = lm.RMSNormStage(sd['backbone.norm_f.weight'], eps=1e-5).eval()(h)
            lm_w = sd['lm_head.weight'].float().numpy()
            logits_last = (h_norm[0, -1].numpy().astype(np.float32) @ lm_w.T).astype(np.float32)
            top5 = np.argsort(-logits_last)[:5].tolist()
            top256 = np.argsort(-logits_last)[:256].astype(np.int64)
            np.savez(
                mdir / 'bridge_constants.npz',
                embed_input=embed_np,
                input_ids=ids.numpy().astype(np.int64),
                A_log=a_logs.astype(np.float32),
                D=ds.astype(np.float32),
                dt_bias=dt_biases.astype(np.float32),
                lm_head_top256_ids=top256,
                lm_head_top256_weights=lm_w[top256].astype(np.float32),
            )
            np.save(mdir / 'pytorch_ref_hidden.npy', h_norm.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_last_logits.npy', logits_last)
            ref_info.update(
                seq_len=16,
                top1_id=int(top5[0]),
                top5_ids=[int(x) for x in top5],
                hidden_finite=bool(np.isfinite(h_norm.numpy()).all()),
            )

        elif model_key == 'gated_deltanet_340m':
            ckpt = CHECKPOINT
            sd = _load_weights(model_key)
            tok = transformers.AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
            prompt = 'The capital of France is Paris, and it is widely famous for its historic architecture'
            ids = tok(prompt, return_tensors='pt')['input_ids'][:, :16]
            emb_w = sd['model.embeddings.weight'].float()
            h = emb_w[ids]  # [1, 16, 1024]
            embed_np = h.numpy().astype(np.float32)

            a_logs = np.stack([sd[f'model.layers.{i}.attn.A_log'].float().numpy() for i in range(24)], axis=0)
            dt_biases = np.stack([sd[f'model.layers.{i}.attn.dt_bias'].float().numpy() for i in range(24)], axis=0)

            for i in range(24):
                arrays[f'in_l{i:02d}_in'] = h.numpy().astype(np.float32)
                qkvgab = lm.GatedDeltaNetInStage(sd, i).eval()(h).numpy().astype(np.float32)
                qkv = qkvgab[:, :, :3072]
                g = np.ascontiguousarray(qkvgab[:, :, 3072:4096], dtype=np.float32)
                a_raw = qkvgab[:, :, 4096:4100]
                b_raw = qkvgab[:, :, 4100:4104]
                qkv_pad = np.ascontiguousarray(np.pad(qkv, ((0, 0), (3, 0), (0, 0)), mode='constant'), dtype=np.float32)
                arrays[f'in_l{i:02d}_conv'] = qkv_pad
                qkv_seq = lm.GatedDeltaNetConvStage(sd, i, seq=16).eval()(torch.from_numpy(qkv_pad)).numpy().astype(np.float32)
                o_rec = lm.gated_deltanet_recurrence_np(
                    qkv_seq[:, :, :1024], qkv_seq[:, :, 1024:2048], qkv_seq[:, :, 2048:3072],
                    a_raw, b_raw, a_logs[i], dt_biases[i],
                )
                arrays[f'in_l{i:02d}_out_x'] = h.numpy().astype(np.float32)
                arrays[f'in_l{i:02d}_out_o'] = o_rec
                arrays[f'in_l{i:02d}_out_g'] = g
                h = lm.GatedDeltaNetOutMlpStage(sd, i, seq=16).eval()(h, torch.from_numpy(o_rec), torch.from_numpy(g))

            arrays['in_final_norm'] = h.numpy().astype(np.float32)
            h_norm = lm.RMSNormStage(sd['model.norm.weight'], eps=1e-6).eval()(h)
            lm_w = sd['lm_head.weight'].float().numpy()
            logits_last = (h_norm[0, -1].numpy().astype(np.float32) @ lm_w.T).astype(np.float32)
            top5 = np.argsort(-logits_last)[:5].tolist()
            top256 = np.argsort(-logits_last)[:256].astype(np.int64)
            np.savez(
                mdir / 'bridge_constants.npz',
                embed_input=embed_np,
                input_ids=ids.numpy().astype(np.int64),
                A_log=a_logs.astype(np.float32),
                dt_bias=dt_biases.astype(np.float32),
                lm_head_top256_ids=top256,
                lm_head_top256_weights=lm_w[top256].astype(np.float32),
            )
            np.save(mdir / 'pytorch_ref_hidden.npy', h_norm.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_last_logits.npy', logits_last)
            ref_info.update(
                prompt=tok.decode(ids[0]),
                seq_len=16,
                top1_id=int(top5[0]),
                top1_token=tok.decode([int(top5[0])]),
                top5_ids=[int(x) for x in top5],
                top5_tokens=[tok.decode([int(x)]) for x in top5],
                hidden_finite=bool(np.isfinite(h_norm.numpy()).all()),
            )

    np.savez(inputs_npz, **arrays)
    ref_json.write_text(json.dumps(ref_info, indent=2) + '\n', encoding='utf-8')
    return ref_info


def _build_stage(model_key: str, stage_name: str, mdir: Path) -> tuple[Any, tuple[Any, ...], tuple[str, ...]]:
    import torch
    from . import llm_vlm_ssm_wholenet_modules as lm

    arrs = np.load(mdir / 'stage_inputs.npz')

    if model_key in ('qwen3_0p6b_w4', 'qwen3_1p7b_w4'):
        m = _load_weights(model_key)
        hidden = 1024 if model_key == 'qwen3_0p6b_w4' else 2048
        if stage_name == 'final_norm':
            mod = lm.RMSNormStage(m.model.norm.weight, eps=float(m.model.norm.variance_epsilon)).eval()
            return mod, (torch.from_numpy(arrs['in_final_norm'].copy()),), ('x',)
        idx = int(stage_name.split('_')[1])
        mod = lm.Qwen3LayerStage(
            m.model.layers[idx], seq=16, hidden=hidden, q_heads=16, kv_heads=8, head_dim=128
        ).eval()
        return mod, (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('x',)

    if model_key == 'smolvlm2_256m':
        sd = _load_weights(model_key)
        if stage_name == 'vis_patch_embed':
            return lm.SigLIPPatchEmbedStage(sd).eval(), (torch.from_numpy(arrs['in_vis_patch_embed'].copy()),), ('pixel_values',)
        if stage_name.startswith('vis_blk_'):
            idx = int(stage_name.split('_')[2])
            return lm.SigLIPBlockStage(sd, idx, seq=256).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('x',)
        if stage_name == 'vis_post_ln':
            mod = lm.LayerNormStage(
                sd['model.vision_model.post_layernorm.weight'],
                sd['model.vision_model.post_layernorm.bias'],
                eps=1e-6,
            ).eval()
            return mod, (torch.from_numpy(arrs['in_vis_post_ln'].copy()),), ('x',)
        if stage_name == 'connector_proj':
            return lm.SmolVLMConnectorStage(sd).eval(), (torch.from_numpy(arrs['in_connector_proj'].copy()),), ('x',)
        if stage_name.startswith('txt_layer_'):
            idx = int(stage_name.split('_')[2])
            return lm.SmolVLMTextLayerStage(sd, idx, seq=16).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('x',)
        if stage_name == 'txt_norm':
            return lm.RMSNormStage(sd['model.text_model.norm.weight'], eps=1e-5).eval(), (torch.from_numpy(arrs['in_txt_norm'].copy()),), ('x',)

    if model_key == 'mamba2_370m':
        sd = _load_weights(model_key)
        if stage_name == 'norm_f':
            return lm.RMSNormStage(sd['backbone.norm_f.weight'], eps=1e-5).eval(), (torch.from_numpy(arrs['in_norm_f'].copy()),), ('x',)
        idx = int(stage_name[1:3])
        kind = stage_name[4:]
        if kind == 'in':
            return lm.Mamba2InProjStage(sd, idx).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('x',)
        if kind == 'conv':
            return lm.Mamba2Conv1dStage(sd, idx).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('xbc',)
        if kind == 'out':
            return (
                lm.Mamba2OutStage(sd, idx).eval(),
                (
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_x'].copy()),
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_y'].copy()),
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_z'].copy()),
                ),
                ('x', 'y_ssm', 'z'),
            )

    if model_key == 'gated_deltanet_340m':
        sd = _load_weights(model_key)
        if stage_name == 'final_norm':
            return lm.RMSNormStage(sd['model.norm.weight'], eps=1e-6).eval(), (torch.from_numpy(arrs['in_final_norm'].copy()),), ('x',)
        idx = int(stage_name[1:3])
        kind = stage_name[4:]
        if kind == 'in':
            return lm.GatedDeltaNetInStage(sd, idx).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('x',)
        if kind == 'conv':
            return lm.GatedDeltaNetConvStage(sd, idx).eval(), (torch.from_numpy(arrs[f'in_{stage_name}'].copy()),), ('qkv',)
        if kind == 'out_mlp':
            return (
                lm.GatedDeltaNetOutMlpStage(sd, idx, seq=16).eval(),
                (
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_x'].copy()),
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_o'].copy()),
                    torch.from_numpy(arrs[f'in_l{idx:02d}_out_g'].copy()),
                ),
                ('x', 'o_rec', 'g'),
            )

    raise ValueError(f'Unknown stage {model_key}/{stage_name}')


