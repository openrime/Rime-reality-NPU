"""WholeNet PyTorch stages adapted from vision_audio_wholenet_modules.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fold_conv_bn(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    *,
    padding_override: tuple[int, int] | None = None,
) -> nn.Conv2d:
    """Exact algebraic Conv2d + BatchNorm2d folding (zero approximation)."""
    pad = padding_override if padding_override is not None else conv.padding
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=pad,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * inv_std.reshape(-1, 1, 1, 1)
        b = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, dtype=conv.weight.dtype)
        b = (b - bn.running_mean) * inv_std + bn.bias
        fused.weight.copy_(w)
        fused.bias.copy_(b)
    return fused.eval()


# ---------------------------------------------------------------------------
# 1 & 3. ResNet-18 & ResNet-50 (Fused Conv+BN, All Blocks + Stem + Head)
# ---------------------------------------------------------------------------

class ResNetStemStage(nn.Module):
    def __init__(self, embedder: nn.Module) -> None:
        super().__init__()
        self.conv = fold_conv_bn(embedder.embedder.convolution, embedder.embedder.normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x))


class ResNetBasicBlockStage(nn.Module):
    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.c1 = fold_conv_bn(blk.layer[0].convolution, blk.layer[0].normalization)
        self.c2 = fold_conv_bn(blk.layer[1].convolution, blk.layer[1].normalization)
        self.has_sc = not isinstance(blk.shortcut, nn.Identity)
        if self.has_sc:
            self.sc = fold_conv_bn(blk.shortcut.convolution, blk.shortcut.normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(F.relu(self.c1(x)))
        skip = self.sc(x) if self.has_sc else x
        return F.relu(h + skip)


class ResNetBottleneckBlockStage(nn.Module):
    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.c1 = fold_conv_bn(blk.layer[0].convolution, blk.layer[0].normalization)
        self.c2 = fold_conv_bn(blk.layer[1].convolution, blk.layer[1].normalization)
        self.c3 = fold_conv_bn(blk.layer[2].convolution, blk.layer[2].normalization)
        self.has_sc = not isinstance(blk.shortcut, nn.Identity)
        if self.has_sc:
            self.sc = fold_conv_bn(blk.shortcut.convolution, blk.shortcut.normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x))
        h = F.relu(self.c2(h))
        h = self.c3(h)
        skip = self.sc(x) if self.has_sc else x
        return F.relu(h + skip)


class LinearHeadStage(nn.Module):
    """Generic 1-row classifier head [1, 1, C_in] -> [1, 1, C_out]."""
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.fc = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


# ---------------------------------------------------------------------------
# 2. MobileNetV2-1.0-224 (Stem + All 16 InvertedResidual + Conv1x1 + Head)
# ---------------------------------------------------------------------------

class MobileNetV2StemStage(nn.Module):
    def __init__(self, stem: nn.Module) -> None:
        super().__init__()
        self.c1 = fold_conv_bn(stem.first_conv.convolution, stem.first_conv.normalization, padding_override=(1, 1))
        self.dw = fold_conv_bn(stem.conv_3x3.convolution, stem.conv_3x3.normalization, padding_override=(1, 1))
        self.r = fold_conv_bn(stem.reduce_1x1.convolution, stem.reduce_1x1.normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu6(self.c1(x))
        h = F.relu6(self.dw(h))
        return self.r(h)


class MobileNetV2BlockStage(nn.Module):
    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.e = fold_conv_bn(blk.expand_1x1.convolution, blk.expand_1x1.normalization)
        self.dw = fold_conv_bn(blk.conv_3x3.convolution, blk.conv_3x3.normalization, padding_override=(1, 1))
        self.r = fold_conv_bn(blk.reduce_1x1.convolution, blk.reduce_1x1.normalization)
        self.use_res = bool(blk.use_residual)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu6(self.e(x))
        h = F.relu6(self.dw(h))
        h = self.r(h)
        return (h + x) if self.use_res else h


class MobileNetV2Conv1x1Stage(nn.Module):
    def __init__(self, conv_layer: nn.Module) -> None:
        super().__init__()
        self.c = fold_conv_bn(conv_layer.convolution, conv_layer.normalization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(self.c(x))


# ---------------------------------------------------------------------------
# 4. ConvNeXt-V2-Tiny (Stem + All 18 GRN Blocks + 3 Downsamplers + Head)
# ---------------------------------------------------------------------------

class ConvNeXtV2StemStage(nn.Module):
    def __init__(self, emb: nn.Module) -> None:
        super().__init__()
        self.patch = emb.patch_embeddings
        self.ln_w = nn.Parameter(emb.layernorm.weight.detach().clone())
        self.ln_b = nn.Parameter(emb.layernorm.bias.detach().clone())
        self.ln_eps = float(emb.layernorm.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch(x)
        b, c, hh, ww = h.shape
        h = h.permute(0, 2, 3, 1).reshape(1, hh * ww, c)
        h = F.layer_norm(h, (c,), self.ln_w, self.ln_b, self.ln_eps)
        return h.reshape(1, hh, ww, c).permute(0, 3, 1, 2)


class ConvNeXtV2DownsampleStage(nn.Module):
    def __init__(self, ds: nn.Sequential) -> None:
        super().__init__()
        self.ln_w = nn.Parameter(ds[0].weight.detach().clone())
        self.ln_b = nn.Parameter(ds[0].bias.detach().clone())
        self.ln_eps = float(ds[0].eps)
        self.conv = ds[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, hh, ww = x.shape
        h = x.permute(0, 2, 3, 1).reshape(1, hh * ww, c)
        h = F.layer_norm(h, (c,), self.ln_w, self.ln_b, self.ln_eps)
        h = h.reshape(1, hh, ww, c).permute(0, 3, 1, 2)
        return self.conv(h)


class ConvNeXtV2BlockStage(nn.Module):
    def __init__(self, blk: nn.Module, *, hw: int) -> None:
        super().__init__()
        self.dw = blk.dwconv
        self.ln_w = nn.Parameter(blk.layernorm.weight.detach().clone())
        self.ln_b = nn.Parameter(blk.layernorm.bias.detach().clone())
        self.ln_eps = float(blk.layernorm.eps)
        self.pw1 = blk.pwconv1
        self.grn_w = nn.Parameter(blk.grn.weight.detach().clone().reshape(1, 1, -1))
        self.grn_b = nn.Parameter(blk.grn.bias.detach().clone().reshape(1, 1, -1))
        self.pw2 = blk.pwconv2
        self.c_mid = int(blk.pwconv1.out_features)
        n_pix = hw * hw
        max_m = 32 * max(1, (240_000 // (self.c_mid * 2)) // 32)
        chunk_m = max_m
        for cand in range(max_m, 31, -32):
            if n_pix % cand == 0:
                chunk_m = cand
                break
        self.n_chunks = (n_pix + chunk_m - 1) // chunk_m
        n_pad = self.n_chunks * chunk_m
        self.pad_h_rows = n_pad - n_pix
        self.pad_g_rows = (32 - self.n_chunks) if self.n_chunks > 1 else 0
        if self.pad_h_rows > 0:
            self.register_buffer('pad_h_zeros', torch.zeros((1, self.pad_h_rows, self.c_mid), dtype=torch.float32))
        if self.pad_g_rows > 0:
            self.register_buffer('pad_g_zeros', torch.zeros((1, self.pad_g_rows, self.c_mid), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        b, c, hh, ww = h.shape
        h = h.permute(0, 2, 3, 1).reshape(1, hh * ww, c)
        h = F.layer_norm(h, (c,), self.ln_w, self.ln_b, self.ln_eps)
        h = F.gelu(self.pw1(h))
        h_for_norm = torch.cat([h, self.pad_h_zeros], dim=1) if self.pad_h_rows > 0 else h
        if self.n_chunks > 1:
            parts = h_for_norm.chunk(self.n_chunks, dim=1)
            gs = [torch.sqrt(torch.sum(p * p, dim=1, keepdim=True) + 1e-12) for p in parts]
            if self.pad_g_rows > 0:
                gs.append(self.pad_g_zeros)
            g_stack = torch.cat(gs, dim=1)
            gx = torch.sqrt(torch.sum(g_stack * g_stack, dim=1, keepdim=True) + 1e-12)
        else:
            gx = torch.sqrt(torch.sum(h_for_norm * h_for_norm, dim=1, keepdim=True) + 1e-12)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        h = self.grn_w * (h * nx) + self.grn_b + h
        h = self.pw2(h).reshape(1, hh, ww, c).permute(0, 3, 1, 2)
        return x + h


class ConvNeXtV2HeadStage(nn.Module):
    def __init__(self, norm: nn.LayerNorm, classifier: nn.Linear) -> None:
        super().__init__()
        self.norm = norm
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.norm(x))


# ---------------------------------------------------------------------------
# 5. TinyCLIP-ViT-8M (Vision 10L + Text 3L + Projections)
# ---------------------------------------------------------------------------

class CLIPPatchEmbedStage(nn.Module):
    def __init__(self, emb: nn.Module) -> None:
        super().__init__()
        self.patch = emb.patch_embedding

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.patch(pixel_values)


class CLIPTransformerBlockStage(nn.Module):
    """Complete CLIP Encoder Layer (Vision bidirectional or Text causal)."""
    def __init__(self, blk: nn.Module, *, seq: int, dim: int, heads: int, is_causal: bool = False) -> None:
        super().__init__()
        self.blk = blk
        self.seq = seq
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.is_causal = is_causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blk.layer_norm1(x)
        sa = self.blk.self_attn
        q = sa.q_proj(h).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k = sa.k_proj(h).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        v = sa.v_proj(h).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x = x + sa.out_proj(o.transpose(1, 2).reshape(1, self.seq, self.dim))
        h2 = self.blk.layer_norm2(x)
        return x + self.blk.mlp.fc2(F.gelu(self.blk.mlp.fc1(h2)))


class CLIPHeadStage(nn.Module):
    def __init__(self, ln: nn.LayerNorm, proj: nn.Linear) -> None:
        super().__init__()
        self.ln = ln
        self.proj = proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.ln(x))


# ---------------------------------------------------------------------------
# 6. Whisper-Tiny (Audio Stem + 4 Encoder + 4 Decoder + LM Head)
# ---------------------------------------------------------------------------

class WhisperAudioStemStage(nn.Module):
    """Mel spectrogram [1, 80, 1, 256] -> Conv1d(k=3,s=1,p=1)+GELU -> Conv1d(k=3,s=2,p=1)+GELU -> [1, 384, 1, 128]."""
    def __init__(self, enc: nn.Module) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(80, 384, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1), bias=True)
        self.c2 = nn.Conv2d(384, 384, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=True)
        with torch.no_grad():
            self.c1.weight.copy_(enc.conv1.weight.unsqueeze(2))
            self.c1.bias.copy_(enc.conv1.bias)
            self.c2.weight.copy_(enc.conv2.weight.unsqueeze(2))
            self.c2.bias.copy_(enc.conv2.bias)

    def forward(self, mel_4d: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.c1(mel_4d))
        return F.gelu(self.c2(h))


class WhisperEncoderBlockStage(nn.Module):
    def __init__(self, blk: nn.Module, *, seq: int = 128) -> None:
        super().__init__()
        self.blk = blk
        self.seq = seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blk.self_attn_layer_norm(x)
        sa = self.blk.self_attn
        q = sa.q_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        k = sa.k_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        v = sa.v_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, self.seq, 384)
        x = x + sa.out_proj(o)
        h2 = self.blk.final_layer_norm(x)
        return x + self.blk.fc2(F.gelu(self.blk.fc1(h2)))


class WhisperDecoderBlockStage(nn.Module):
    """Complete Whisper Decoder Block: causal self-attn [1, 16, 384] + cross-attn over [1, 128, 384] + FFN."""
    def __init__(self, blk: nn.Module, *, dec_seq: int = 16, enc_seq: int = 128) -> None:
        super().__init__()
        self.blk = blk
        self.dec_seq = dec_seq
        self.enc_seq = enc_seq

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        # 1. Causal self-attention
        h = self.blk.self_attn_layer_norm(x)
        sa = self.blk.self_attn
        q = sa.q_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        k = sa.k_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        v = sa.v_proj(h).unflatten(-1, (6, 64)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, self.dec_seq, 384)
        x = x + sa.out_proj(o)

        # 2. Cross-attention (Q from decoder [16], K/V from encoder [128])
        h_ca = self.blk.encoder_attn_layer_norm(x)
        ca = self.blk.encoder_attn
        qc = ca.q_proj(h_ca).unflatten(-1, (6, 64)).transpose(1, 2)
        kc = ca.k_proj(enc_out).unflatten(-1, (6, 64)).transpose(1, 2)
        vc = ca.v_proj(enc_out).unflatten(-1, (6, 64)).transpose(1, 2)
        oc = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(1, self.dec_seq, 384)
        x = x + ca.out_proj(oc)

        # 3. FFN
        h2 = self.blk.final_layer_norm(x)
        return x + self.blk.fc2(F.gelu(self.blk.fc1(h2)))


class LayerNormStage(nn.Module):
    def __init__(self, ln: nn.LayerNorm) -> None:
        super().__init__()
        self.ln = ln

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)
