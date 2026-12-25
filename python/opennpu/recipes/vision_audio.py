"""Portable sample capture and stage construction adapted from build_vision_audio_wholenet_e2e.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from .registry import sample_image

CHECKPOINT: Path
_MODEL_CACHE: dict[str, Any] = {}


def _load_hf_model(model_key: str) -> Any:
    if model_key not in _MODEL_CACHE:
        import torch
        import transformers
        from . import vision_audio_wholenet_modules as vam

        torch.set_num_threads(1)
        if model_key == 'resnet18':
            _MODEL_CACHE[model_key] = transformers.AutoModelForImageClassification.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        elif model_key == 'mobilenetv2':
            _MODEL_CACHE[model_key] = transformers.AutoModelForImageClassification.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        elif model_key == 'resnet50':
            _MODEL_CACHE[model_key] = transformers.AutoModelForImageClassification.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        elif model_key == 'convnextv2_tiny':
            _MODEL_CACHE[model_key] = transformers.AutoModelForImageClassification.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        elif model_key == 'tinyclip_vit_8m':
            _MODEL_CACHE[model_key] = transformers.CLIPModel.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        elif model_key == 'whisper_tiny':
            _MODEL_CACHE[model_key] = transformers.WhisperForConditionalGeneration.from_pretrained(
                CHECKPOINT, local_files_only=True
            ).eval()
        else:
            raise ValueError(f'Unknown model_key: {model_key}')
    return _MODEL_CACHE[model_key]


def stage_list_for_model(model_key: str) -> list[str]:
    if model_key == 'resnet18':
        return ['stem', 's0_b0', 's0_b1', 's1_b0', 's1_b1', 's2_b0', 's2_b1', 'board_b0', 'board_b1', 'head']
    if model_key == 'mobilenetv2':
        return ['stem'] + [f'b{i:02d}' for i in range(16)] + ['conv_1x1', 'head']
    if model_key == 'resnet50':
        out = ['stem']
        for si, depth in enumerate((3, 4, 6, 3)):
            for bi in range(depth):
                out.append(f's{si}_b{bi}')
        out.append('head')
        return out
    if model_key == 'convnextv2_tiny':
        out = ['stem']
        for si, depth in enumerate((3, 3, 9, 3)):
            if si > 0:
                out.append(f'ds_{si}')
            for bi in range(depth):
                out.append(f's{si}_b{bi}')
        out.append('head')
        return out
    if model_key == 'tinyclip_vit_8m':
        return (
            ['vis_patch_embed']
            + [f'vis_blk_{i:02d}' for i in range(10)]
            + ['vis_head']
            + [f'txt_blk_{i:02d}' for i in range(3)]
            + ['txt_head']
        )
    if model_key == 'whisper_tiny':
        return (
            ['audio_stem']
            + [f'enc_blk_{i:02d}' for i in range(4)]
            + ['enc_ln']
            + [f'dec_blk_{i:02d}' for i in range(4)]
            + ['dec_ln']
        )
    raise ValueError(model_key)


def prepare_model_samples(model_key: str, out_root: Path) -> dict[str, Any]:
    """Capture real-input intermediate tensors and PyTorch golden semantic outputs."""
    import torch
    import torch.nn.functional as F
    import transformers
    from . import vision_audio_wholenet_modules as vam

    mdir = out_root / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    samp_path = mdir / 'stage_sample_inputs.npz'
    ref_path = mdir / 'pytorch_reference.json'
    if samp_path.is_file() and ref_path.is_file():
        return json.loads(ref_path.read_text(encoding='utf-8'))

    torch.set_num_threads(1)
    img = sample_image() if model_key != 'whisper_tiny' else None
    arrays: dict[str, np.ndarray] = {}
    ref_info: dict[str, Any] = dict(model=model_key)

    with torch.no_grad():
        if model_key in ('resnet18', 'resnet50'):
            proc = transformers.AutoImageProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
            m = _load_hf_model(model_key)
            px = proc(images=img, return_tensors='pt')['pixel_values'].float()
            ref_logits = m(px).logits[0].numpy().astype(np.float32)

            arrays['in_stem'] = px.numpy().astype(np.float32)
            h = vam.ResNetStemStage(m.resnet.embedder).eval()(px)
            h = F.max_pool2d(h, kernel_size=3, stride=2, padding=1)
            blk_cls = vam.ResNetBasicBlockStage if model_key == 'resnet18' else vam.ResNetBottleneckBlockStage
            for si, stg in enumerate(m.resnet.encoder.stages):
                for bi, blk in enumerate(stg.layers):
                    arrays[f'in_s{si}_b{bi}'] = h.numpy().astype(np.float32)
                    h = blk_cls(blk).eval()(h)
            pooled = h.mean(dim=(2, 3)).reshape(1, 1, -1)
            arrays['in_head'] = pooled.numpy().astype(np.float32)
            w_logits = vam.LinearHeadStage(m.classifier[1]).eval()(pooled).reshape(-1).numpy().astype(np.float32)
            diff = float(np.max(np.abs(w_logits - ref_logits)))
            if not (diff < 1e-3):
                raise ValueError(f'{model_key} wrapper diff={diff}')
            top5_idx = np.argsort(-ref_logits)[:5].tolist()
            ref_info.update(
                wrapper_max_abs_diff=diff,
                top1_id=int(top5_idx[0]),
                top1_label=m.config.id2label[int(top5_idx[0])],
                top5_ids=[int(i) for i in top5_idx],
                top5_labels=[m.config.id2label[int(i)] for i in top5_idx],
            )
            np.save(mdir / 'pytorch_ref_logits.npy', ref_logits)

        elif model_key == 'mobilenetv2':
            proc = transformers.AutoImageProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
            m = _load_hf_model(model_key)
            px = proc(images=img, return_tensors='pt')['pixel_values'].float()
            ref_logits = m(px).logits[0].numpy().astype(np.float32)

            arrays['in_stem'] = px.numpy().astype(np.float32)
            h = vam.MobileNetV2StemStage(m.mobilenet_v2.conv_stem).eval()(px)
            for i, blk in enumerate(m.mobilenet_v2.layer):
                arrays[f'in_b{i:02d}'] = h.numpy().astype(np.float32)
                h = vam.MobileNetV2BlockStage(blk).eval()(h)
            arrays['in_conv_1x1'] = h.numpy().astype(np.float32)
            h = vam.MobileNetV2Conv1x1Stage(m.mobilenet_v2.conv_1x1).eval()(h)
            pooled = h.mean(dim=(2, 3)).reshape(1, 1, -1)
            arrays['in_head'] = pooled.numpy().astype(np.float32)
            w_logits = vam.LinearHeadStage(m.classifier).eval()(pooled).reshape(-1).numpy().astype(np.float32)
            top5_ref = np.argsort(-ref_logits)[:5].tolist()
            top5_w = np.argsort(-w_logits)[:5].tolist()
            if not (top5_w[0] == top5_ref[0]):
                raise ValueError(f"MobileNetV2 wrapper top-1 {top5_w[0]} differs from upstream {top5_ref[0]} "
                                 "under symmetric stride-2 padding. Supply the original image via "
                                 "OPENNPU_SAMPLE_IMAGE and check the recipe calibration requirements.")
            ref_info.update(
                note='Symmetric padding=1 on stride-2 DWConv; Top-1 exact match verified vs HF TF-padding reference',
                top1_id=int(top5_w[0]),
                top1_label=m.config.id2label[int(top5_w[0])],
                top5_ids=[int(i) for i in top5_w],
                top5_labels=[m.config.id2label[int(i)] for i in top5_w],
                hf_ref_top1_id=int(top5_ref[0]),
            )
            np.save(mdir / 'pytorch_ref_logits.npy', w_logits)
            np.save(mdir / 'hf_upstream_logits.npy', ref_logits)

        elif model_key == 'convnextv2_tiny':
            proc = transformers.AutoImageProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
            m = _load_hf_model(model_key)
            px = proc(images=img, return_tensors='pt')['pixel_values'].float()
            ref_logits = m(px).logits[0].numpy().astype(np.float32)

            arrays['in_stem'] = px.numpy().astype(np.float32)
            h = vam.ConvNeXtV2StemStage(m.convnextv2.embeddings).eval()(px)
            for si, stg in enumerate(m.convnextv2.encoder.stages):
                if si > 0:
                    arrays[f'in_ds_{si}'] = h.numpy().astype(np.float32)
                    h = vam.ConvNeXtV2DownsampleStage(stg.downsampling_layer).eval()(h)
                for bi, blk in enumerate(stg.layers):
                    arrays[f'in_s{si}_b{bi}'] = h.numpy().astype(np.float32)
                    h = vam.ConvNeXtV2BlockStage(blk, hw=(56, 28, 14, 7)[si]).eval()(h)
            pooled = h.mean(dim=(2, 3)).reshape(1, 1, -1)
            arrays['in_head'] = pooled.numpy().astype(np.float32)
            w_logits = vam.ConvNeXtV2HeadStage(m.convnextv2.layernorm, m.classifier).eval()(pooled).reshape(-1).numpy().astype(np.float32)
            diff = float(np.max(np.abs(w_logits - ref_logits)))
            if not (diff < 1e-3):
                raise ValueError(f'ConvNeXtV2 wrapper diff={diff}')
            top5_idx = np.argsort(-ref_logits)[:5].tolist()
            ref_info.update(
                wrapper_max_abs_diff=diff,
                top1_id=int(top5_idx[0]),
                top1_label=m.config.id2label[int(top5_idx[0])],
                top5_ids=[int(i) for i in top5_idx],
                top5_labels=[m.config.id2label[int(i)] for i in top5_idx],
            )
            np.save(mdir / 'pytorch_ref_logits.npy', ref_logits)

        elif model_key == 'tinyclip_vit_8m':
            proc = transformers.CLIPProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
            m = _load_hf_model(model_key)
            prompts = ['a photo of a dog', 'a photo of a sports car', 'a photo of a mountain']
            cin = proc(text=prompts, images=img, return_tensors='pt', padding='max_length', max_length=16, truncation=True)
            out_ref = m(**cin)
            v_ref = (out_ref.image_embeds / out_ref.image_embeds.norm(dim=-1, keepdim=True))[0].numpy().astype(np.float32)
            t_ref = (out_ref.text_embeds / out_ref.text_embeds.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)

            px = cin['pixel_values'].float()
            arrays['in_vis_patch_embed'] = px.numpy().astype(np.float32)
            pe = vam.CLIPPatchEmbedStage(m.vision_model.embeddings).eval()(px)
            # Bridge: prepend CLS + add pos_embed + pre_layrnorm (197 tokens -> pad 3 zeros -> 200)
            cls_tok = m.vision_model.embeddings.class_embedding.reshape(1, 1, -1)
            patches = pe.flatten(2).transpose(1, 2)
            hv197 = torch.cat([cls_tok, patches], dim=1) + m.vision_model.embeddings.position_embedding(
                torch.arange(197, dtype=torch.long)
            )[None]
            hv197 = m.vision_model.pre_layrnorm(hv197)
            hv = torch.cat([hv197, torch.zeros(1, 3, hv197.shape[-1])], dim=1)
            for i, blk in enumerate(m.vision_model.encoder.layers):
                arrays[f'in_vis_blk_{i:02d}'] = hv.numpy().astype(np.float32)
                hv = vam.CLIPTransformerBlockStage(blk, seq=200, dim=256, heads=4, is_causal=False).eval()(hv)
            arrays['in_vis_head'] = hv[:, 0:1, :].numpy().astype(np.float32)

            # Text branch (prompt 0: 'a photo of a dog', seq=16 causal)
            ids = cin['input_ids']
            ht_all = m.text_model.embeddings(input_ids=ids)
            ht = ht_all[0:1]
            for i, blk in enumerate(m.text_model.encoder.layers):
                arrays[f'in_txt_blk_{i:02d}'] = ht.numpy().astype(np.float32)
                ht = vam.CLIPTransformerBlockStage(blk, seq=16, dim=256, heads=4, is_causal=True).eval()(ht)
            eos_pos = int(ids[0].argmax().item())
            arrays['in_txt_head'] = ht[:, eos_pos:eos_pos + 1, :].numpy().astype(np.float32)

            np.savez(
                mdir / 'bridge_constants.npz',
                vis_class_embedding=m.vision_model.embeddings.class_embedding.detach().numpy().astype(np.float32),
                vis_position_embedding=m.vision_model.embeddings.position_embedding.weight.detach().numpy().astype(np.float32),
                vis_pre_ln_weight=m.vision_model.pre_layrnorm.weight.detach().numpy().astype(np.float32),
                vis_pre_ln_bias=m.vision_model.pre_layrnorm.bias.detach().numpy().astype(np.float32),
                txt_embeds_all=ht_all.detach().numpy().astype(np.float32),
                txt_eos_positions=ids.argmax(dim=-1).numpy().astype(np.int64),
            )
            np.save(mdir / 'pytorch_ref_image_embed.npy', v_ref)
            np.save(mdir / 'pytorch_ref_text_embeds.npy', t_ref)
            ref_info.update(
                prompts=prompts,
                ref_cosines=[round(float(np.dot(v_ref, t_ref[i])), 5) for i in range(len(prompts))],
            )

        elif model_key == 'whisper_tiny':
            m = _load_hf_model(model_key)
            # Deterministic synthetic speech-like log-mel spectrogram [1, 80, 256] -> 128 encoder frames
            rng = np.random.default_rng(42)
            t_ax = np.linspace(0.0, 2.56, 256, dtype=np.float32)
            mel = -0.6 + 0.4 * np.sin(2.0 * np.pi * (np.arange(80, dtype=np.float32)[:, None] * 0.05 + t_ax[None, :] * 3.0))
            mel = (mel + 0.05 * rng.standard_normal(mel.shape)).astype(np.float32)[None, :, :]
            mel_4d = torch.from_numpy(mel[:, :, None, :]).float()
            arrays['in_audio_stem'] = mel_4d.numpy().astype(np.float32)

            enc = m.model.encoder
            he = vam.WhisperAudioStemStage(enc).eval()(mel_4d).squeeze(2).transpose(1, 2)
            pos_enc = enc.embed_positions.weight[:128][None]
            he = he + pos_enc
            for i, blk in enumerate(enc.layers):
                arrays[f'in_enc_blk_{i:02d}'] = he.numpy().astype(np.float32)
                he = vam.WhisperEncoderBlockStage(blk, seq=128).eval()(he)
            arrays['in_enc_ln'] = he.numpy().astype(np.float32)
            enc_out = vam.LayerNormStage(enc.layer_norm).eval()(he)

            dec = m.model.decoder
            # Standard Whisper English prompt prefix: <|startoftranscript|><|en|><|transcribe|><|notimestamps|> + pad to 16
            init_ids = [50258, 50259, 50359, 50363] + [50257] * 12
            dec_ids = torch.tensor([init_ids], dtype=torch.long)
            hd = dec.embed_tokens(dec_ids) + dec.embed_positions.weight[:16][None]
            for i, blk in enumerate(dec.layers):
                arrays[f'in_dec_blk_{i:02d}'] = hd.numpy().astype(np.float32)
                arrays[f'in_dec_enc_{i:02d}'] = enc_out.numpy().astype(np.float32)
                hd = vam.WhisperDecoderBlockStage(blk, dec_seq=16, enc_seq=128).eval()(hd, enc_out)
            arrays['in_dec_ln'] = hd.numpy().astype(np.float32)
            dec_final = vam.LayerNormStage(dec.layer_norm).eval()(hd)
            logits_pos3 = (dec_final[0, 3] @ m.proj_out.weight.T).numpy().astype(np.float32)
            top256 = np.argsort(-logits_pos3)[:256].astype(np.int64)
            top5_tok = top256[:5].tolist()
            np.save(mdir / 'pytorch_ref_dec_logits.npy', logits_pos3)
            tok = transformers.WhisperTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
            np.savez(
                mdir / 'bridge_constants.npz',
                enc_pos_embed=enc.embed_positions.weight[:128].detach().numpy().astype(np.float32),
                dec_pos_embed=dec.embed_positions.weight[:16].detach().numpy().astype(np.float32),
                dec_init_embeds=(dec.embed_tokens(dec_ids) + dec.embed_positions.weight[:16][None]).detach().numpy().astype(np.float32),
                dec_init_ids=np.array(init_ids, dtype=np.int64),
                dec_eval_pos=np.asarray([3], dtype=np.int64),
                proj_out_top256_ids=top256,
                proj_out_top256_weights=m.proj_out.weight[top256].detach().numpy().astype(np.float32),
            )
            np.save(mdir / 'pytorch_ref_enc_out.npy', enc_out.numpy().astype(np.float32))
            np.save(mdir / 'pytorch_ref_dec_out.npy', dec_final.numpy().astype(np.float32))
            ref_info.update(
                enc_frames=128,
                dec_seq=16,
                init_prompt_ids=init_ids[:4],
                ref_next_token_top5=top5_tok,
                ref_next_token_text=tok.decode([top5_tok[0]]),
            )

    np.savez(samp_path, **arrays)
    ref_path.write_text(json.dumps(ref_info, indent=2) + '\n', encoding='utf-8')
    return ref_info


def _build_stage(model_key: str, stage_name: str, mdir: Path) -> tuple[Any, tuple[Any, ...], tuple[str, ...]]:
    import torch
    from . import vision_audio_wholenet_modules as vam

    m = _load_hf_model(model_key)
    samples = np.load(mdir / 'stage_sample_inputs.npz')

    if model_key in ('resnet18', 'resnet50'):
        blk_cls = vam.ResNetBasicBlockStage if model_key == 'resnet18' else vam.ResNetBottleneckBlockStage
        if stage_name == 'stem':
            return vam.ResNetStemStage(m.resnet.embedder).eval(), (torch.from_numpy(samples['in_stem']).float(),), ('x',)
        if stage_name == 'head':
            return vam.LinearHeadStage(m.classifier[1]).eval(), (torch.from_numpy(samples['in_head']).float(),), ('x',)
        si, bi = int(stage_name[1]), int(stage_name.split('_b')[1])
        return blk_cls(m.resnet.encoder.stages[si].layers[bi]).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)

    if model_key == 'mobilenetv2':
        if stage_name == 'stem':
            return vam.MobileNetV2StemStage(m.mobilenet_v2.conv_stem).eval(), (torch.from_numpy(samples['in_stem']).float(),), ('x',)
        if stage_name == 'conv_1x1':
            return vam.MobileNetV2Conv1x1Stage(m.mobilenet_v2.conv_1x1).eval(), (torch.from_numpy(samples['in_conv_1x1']).float(),), ('x',)
        if stage_name == 'head':
            return vam.LinearHeadStage(m.classifier).eval(), (torch.from_numpy(samples['in_head']).float(),), ('x',)
        bi = int(stage_name[1:])
        return vam.MobileNetV2BlockStage(m.mobilenet_v2.layer[bi]).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)

    if model_key == 'convnextv2_tiny':
        if stage_name == 'stem':
            return vam.ConvNeXtV2StemStage(m.convnextv2.embeddings).eval(), (torch.from_numpy(samples['in_stem']).float(),), ('x',)
        if stage_name == 'head':
            return vam.ConvNeXtV2HeadStage(m.convnextv2.layernorm, m.classifier).eval(), (torch.from_numpy(samples['in_head']).float(),), ('x',)
        if stage_name.startswith('ds_'):
            si = int(stage_name.split('_')[1])
            return vam.ConvNeXtV2DownsampleStage(m.convnextv2.encoder.stages[si].downsampling_layer).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)
        si, bi = int(stage_name[1]), int(stage_name.split('_b')[1])
        return vam.ConvNeXtV2BlockStage(m.convnextv2.encoder.stages[si].layers[bi], hw=(56, 28, 14, 7)[si]).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)

    if model_key == 'tinyclip_vit_8m':
        if stage_name == 'vis_patch_embed':
            return vam.CLIPPatchEmbedStage(m.vision_model.embeddings).eval(), (torch.from_numpy(samples['in_vis_patch_embed']).float(),), ('pixel_values',)
        if stage_name.startswith('vis_blk_'):
            bi = int(stage_name.split('_')[-1])
            return vam.CLIPTransformerBlockStage(m.vision_model.encoder.layers[bi], seq=200, dim=256, heads=4, is_causal=False).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)
        if stage_name == 'vis_head':
            return vam.CLIPHeadStage(m.vision_model.post_layernorm, m.visual_projection).eval(), (torch.from_numpy(samples['in_vis_head']).float(),), ('x',)
        if stage_name.startswith('txt_blk_'):
            bi = int(stage_name.split('_')[-1])
            return vam.CLIPTransformerBlockStage(m.text_model.encoder.layers[bi], seq=16, dim=256, heads=4, is_causal=True).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)
        if stage_name == 'txt_head':
            return vam.CLIPHeadStage(m.text_model.final_layer_norm, m.text_projection).eval(), (torch.from_numpy(samples['in_txt_head']).float(),), ('x',)

    if model_key == 'whisper_tiny':
        if stage_name == 'audio_stem':
            return vam.WhisperAudioStemStage(m.model.encoder).eval(), (torch.from_numpy(samples['in_audio_stem']).float(),), ('mel_4d',)
        if stage_name.startswith('enc_blk_'):
            bi = int(stage_name.split('_')[-1])
            return vam.WhisperEncoderBlockStage(m.model.encoder.layers[bi], seq=128).eval(), (torch.from_numpy(samples[f'in_{stage_name}']).float(),), ('x',)
        if stage_name == 'enc_ln':
            return vam.LayerNormStage(m.model.encoder.layer_norm).eval(), (torch.from_numpy(samples['in_enc_ln']).float(),), ('x',)
        if stage_name.startswith('dec_blk_'):
            bi = int(stage_name.split('_')[-1])
            return (
                vam.WhisperDecoderBlockStage(m.model.decoder.layers[bi], dec_seq=16, enc_seq=128).eval(),
                (torch.from_numpy(samples[f'in_dec_blk_{bi:02d}']).float(), torch.from_numpy(samples[f'in_dec_enc_{bi:02d}']).float()),
                ('x', 'enc_out'),
            )
        if stage_name == 'dec_ln':
            return vam.LayerNormStage(m.model.decoder.layer_norm).eval(), (torch.from_numpy(samples['in_dec_ln']).float(),), ('x',)
    raise ValueError(f'Unknown stage {model_key}/{stage_name}')


