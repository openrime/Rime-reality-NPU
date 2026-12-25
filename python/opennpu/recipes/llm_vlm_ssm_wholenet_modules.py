"""WholeNet PyTorch stages adapted from llm_vlm_ssm_wholenet_modules.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormStage(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(weight.shape[0])
        self.w = nn.Parameter(weight.detach().float().clone())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.w, self.eps)


class LayerNormStage(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(weight.shape[0])
        self.ln = nn.LayerNorm(self.dim, eps=float(eps))
        with torch.no_grad():
            self.ln.weight.copy_(weight.detach().float())
            self.ln.bias.copy_(bias.detach().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


def smolvlm_pixel_shuffle_np(x: np.ndarray, scale_factor: int = 4) -> np.ndarray:
    bsz, seq, embed_dim = x.shape
    h = w = int(round(seq ** 0.5))
    y = x.reshape(bsz, h, w, embed_dim)
    y = y.reshape(bsz, h, w // scale_factor, embed_dim * scale_factor)
    y = y.transpose(0, 2, 1, 3)
    y = y.reshape(bsz, w // scale_factor, h // scale_factor, embed_dim * (scale_factor ** 2))
    y = y.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(y.reshape(bsz, seq // (scale_factor ** 2), embed_dim * (scale_factor ** 2)), dtype=np.float32)


# ---------------------------------------------------------------------------
# 1 & 2. Qwen3-0.6B (28L) & Qwen3-1.7B (28L)
# ---------------------------------------------------------------------------

class Qwen3LayerStage(nn.Module):
    """Complete Qwen3 Transformer Block (GQA, QK-RMSNorm, RoPE, causal SDPA, SwiGLU)."""
    def __init__(
        self,
        blk: nn.Module,
        *,
        seq: int = 16,
        hidden: int = 1024,
        q_heads: int = 16,
        kv_heads: int = 8,
        head_dim: int = 128,
        rope_theta: float = 1000000.0,
    ) -> None:
        super().__init__()
        self.seq, self.hidden = seq, hidden
        self.q_heads, self.kv_heads, self.head_dim = q_heads, kv_heads, head_dim
        self.in_w = nn.Parameter(blk.input_layernorm.weight.detach().float().clone())
        self.in_eps = float(blk.input_layernorm.variance_epsilon)
        self.post_w = nn.Parameter(blk.post_attention_layernorm.weight.detach().float().clone())
        self.post_eps = float(blk.post_attention_layernorm.variance_epsilon)

        sa = blk.self_attn
        self.q_proj = sa.q_proj
        self.k_proj = sa.k_proj
        self.v_proj = sa.v_proj
        self.o_proj = sa.o_proj
        self.q_nw = nn.Parameter(sa.q_norm.weight.detach().float().clone())
        self.k_nw = nn.Parameter(sa.k_norm.weight.detach().float().clone())
        self.qk_eps = float(sa.q_norm.variance_epsilon)

        self.gate_proj = blk.mlp.gate_proj
        self.up_proj = blk.mlp.up_proj
        self.down_proj = blk.mlp.down_proj

        inv = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        fr = torch.outer(torch.arange(seq, dtype=torch.float32), inv)
        ch = torch.cat([fr.cos(), fr.cos()], dim=-1)
        sh = torch.cat([fr.sin(), fr.sin()], dim=-1)
        self.register_buffer('cq', ch[:, None, :].expand(seq, q_heads, head_dim).reshape(1, seq * q_heads, head_dim).contiguous())
        self.register_buffer('sq', sh[:, None, :].expand(seq, q_heads, head_dim).reshape(1, seq * q_heads, head_dim).contiguous())
        self.register_buffer('ck', ch[:, None, :].expand(seq, kv_heads, head_dim).reshape(1, seq * kv_heads, head_dim).contiguous())
        self.register_buffer('sk', sh[:, None, :].expand(seq, kv_heads, head_dim).reshape(1, seq * kv_heads, head_dim).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (self.hidden,), self.in_w, self.in_eps)
        q = F.rms_norm(
            self.q_proj(h).unflatten(-1, (self.q_heads, self.head_dim)),
            (self.head_dim,), self.q_nw, self.qk_eps,
        ).reshape(1, self.seq * self.q_heads, self.head_dim)
        k = F.rms_norm(
            self.k_proj(h).unflatten(-1, (self.kv_heads, self.head_dim)),
            (self.head_dim,), self.k_nw, self.qk_eps,
        ).reshape(1, self.seq * self.kv_heads, self.head_dim)
        v = self.v_proj(h).reshape(1, self.seq * self.kv_heads, self.head_dim)

        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cq + torch.cat((-q2, q1), dim=-1) * self.sq).reshape(
            1, self.seq, self.q_heads * self.head_dim
        ).unflatten(-1, (self.q_heads, self.head_dim))
        k1, k2 = k.chunk(2, dim=-1)
        k = k * self.ck + torch.cat((-k2, k1), dim=-1) * self.sk
        rep = self.q_heads // self.kv_heads
        k_full = torch.cat([k] * rep, dim=-1).reshape(1, self.seq, self.q_heads * self.head_dim).unflatten(
            -1, (self.q_heads, self.head_dim)
        )
        v_full = torch.cat([v] * rep, dim=-1).reshape(1, self.seq, self.q_heads * self.head_dim).unflatten(
            -1, (self.q_heads, self.head_dim)
        )
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2), is_causal=True)
        x = x + self.o_proj(o.transpose(1, 2).reshape(1, self.seq, self.q_heads * self.head_dim))
        h2 = F.rms_norm(x, (self.hidden,), self.post_w, self.post_eps)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


# ---------------------------------------------------------------------------
# 3. SmolVLM2-256M (SigLIP Vision 12L + Connector + Llama-135M Text 30L)
# ---------------------------------------------------------------------------

class SigLIPPatchEmbedStage(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 768, kernel_size=16, stride=16, bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(sd['model.vision_model.embeddings.patch_embedding.weight'].float())
            self.conv.bias.copy_(sd['model.vision_model.embeddings.patch_embedding.bias'].float())

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.conv(pixel_values)


class SigLIPBlockStage(nn.Module):
    """Complete SigLIP Vision Encoder Layer (768d, 12 heads, GELU-tanh MLP)."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int, *, seq: int = 256) -> None:
        super().__init__()
        p = f'model.vision_model.encoder.layers.{idx}.'
        self.seq = seq
        self.ln1 = nn.LayerNorm(768, eps=1e-6)
        self.ln2 = nn.LayerNorm(768, eps=1e-6)
        self.q_proj = nn.Linear(768, 768, bias=True)
        self.k_proj = nn.Linear(768, 768, bias=True)
        self.v_proj = nn.Linear(768, 768, bias=True)
        self.o_proj = nn.Linear(768, 768, bias=True)
        self.fc1 = nn.Linear(768, 3072, bias=True)
        self.fc2 = nn.Linear(3072, 768, bias=True)
        with torch.no_grad():
            self.ln1.weight.copy_(sd[p + 'layer_norm1.weight'].float())
            self.ln1.bias.copy_(sd[p + 'layer_norm1.bias'].float())
            self.ln2.weight.copy_(sd[p + 'layer_norm2.weight'].float())
            self.ln2.bias.copy_(sd[p + 'layer_norm2.bias'].float())
            for dst, src in (
                (self.q_proj, 'self_attn.q_proj'),
                (self.k_proj, 'self_attn.k_proj'),
                (self.v_proj, 'self_attn.v_proj'),
                (self.o_proj, 'self_attn.out_proj'),
                (self.fc1, 'mlp.fc1'),
                (self.fc2, 'mlp.fc2'),
            ):
                dst.weight.copy_(sd[p + src + '.weight'].float())
                dst.bias.copy_(sd[p + src + '.bias'].float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q = self.q_proj(h).unflatten(-1, (12, 64)).transpose(1, 2)
        k = self.k_proj(h).unflatten(-1, (12, 64)).transpose(1, 2)
        v = self.v_proj(h).unflatten(-1, (12, 64)).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, self.seq, 768)
        x = x + self.o_proj(o)
        h2 = self.ln2(x)
        return x + self.fc2(F.gelu(self.fc1(h2), approximate='tanh'))


class SmolVLMConnectorStage(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.proj = nn.Linear(12288, 576, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(sd['model.connector.modality_projection.proj.weight'].float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SmolVLMTextLayerStage(nn.Module):
    """Complete SmolVLM2-256M Llama-135M Text Layer (576d, 1536 inter, 9Q/3KV, head_dim=64, RoPE)."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int, *, seq: int = 16, rope_theta: float = 100000.0) -> None:
        super().__init__()
        p = f'model.text_model.layers.{idx}.'
        self.seq, self.hidden = seq, 576
        self.q_heads, self.kv_heads, self.head_dim = 9, 3, 64
        self.in_w = nn.Parameter(sd[p + 'input_layernorm.weight'].float().clone())
        self.post_w = nn.Parameter(sd[p + 'post_attention_layernorm.weight'].float().clone())
        self.q_proj = nn.Linear(576, 576, bias=False)
        self.k_proj = nn.Linear(576, 192, bias=False)
        self.v_proj = nn.Linear(576, 192, bias=False)
        self.o_proj = nn.Linear(576, 576, bias=False)
        self.gate_proj = nn.Linear(576, 1536, bias=False)
        self.up_proj = nn.Linear(576, 1536, bias=False)
        self.down_proj = nn.Linear(1536, 576, bias=False)
        with torch.no_grad():
            for dst, src in (
                (self.q_proj, 'self_attn.q_proj.weight'),
                (self.k_proj, 'self_attn.k_proj.weight'),
                (self.v_proj, 'self_attn.v_proj.weight'),
                (self.o_proj, 'self_attn.o_proj.weight'),
                (self.gate_proj, 'mlp.gate_proj.weight'),
                (self.up_proj, 'mlp.up_proj.weight'),
                (self.down_proj, 'mlp.down_proj.weight'),
            ):
                dst.weight.copy_(sd[p + src].float())

        inv = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        fr = torch.outer(torch.arange(seq, dtype=torch.float32), inv)
        ch = torch.cat([fr.cos(), fr.cos()], dim=-1)
        sh = torch.cat([fr.sin(), fr.sin()], dim=-1)
        self.register_buffer('cq', ch[:, None, :].expand(seq, 9, 64).reshape(1, seq * 9, 64).contiguous())
        self.register_buffer('sq', sh[:, None, :].expand(seq, 9, 64).reshape(1, seq * 9, 64).contiguous())
        self.register_buffer('ck', ch[:, None, :].expand(seq, 3, 64).reshape(1, seq * 3, 64).contiguous())
        self.register_buffer('sk', sh[:, None, :].expand(seq, 3, 64).reshape(1, seq * 3, 64).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (576,), self.in_w, 1e-5)
        q = self.q_proj(h).reshape(1, self.seq * 9, 64)
        k = self.k_proj(h).reshape(1, self.seq * 3, 64)
        v = self.v_proj(h).reshape(1, self.seq * 3, 64)
        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cq + torch.cat((-q2, q1), dim=-1) * self.sq).reshape(1, self.seq, 576).unflatten(-1, (9, 64))
        k1, k2 = k.chunk(2, dim=-1)
        k = k * self.ck + torch.cat((-k2, k1), dim=-1) * self.sk
        # Exact 3:1 GQA repeat_interleave
        k9 = torch.cat([k, k, k], dim=-1).reshape(1, self.seq, 576).unflatten(-1, (9, 64))
        v9 = torch.cat([v, v, v], dim=-1).reshape(1, self.seq, 576).unflatten(-1, (9, 64))
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k9.transpose(1, 2), v9.transpose(1, 2), is_causal=True)
        x = x + self.o_proj(o.transpose(1, 2).reshape(1, self.seq, 576))
        h2 = F.rms_norm(x, (576,), self.post_w, 1e-5)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


# ---------------------------------------------------------------------------
# 4. Mamba-2-370M (ALL 48 SSD Layers: in_proj + causal conv1d + gated_norm/out_proj)
# ---------------------------------------------------------------------------

class Mamba2InProjStage(nn.Module):
    """RMSNorm(1024) -> in_proj(1024 -> 4384) producing [z(2048), x(2048), B(128), C(128), dt(32)]."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int) -> None:
        super().__init__()
        p = f'backbone.layers.{idx}.'
        self.nw = nn.Parameter(sd[p + 'norm.weight'].float().clone())
        self.in_proj = nn.Linear(1024, 4384, bias=False)
        with torch.no_grad():
            self.in_proj.weight.copy_(sd[p + 'mixer.in_proj.weight'].float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(F.rms_norm(x, (1024,), self.nw, 1e-5))


class Mamba2Conv1dStage(nn.Module):
    """Exact 3D Causal DWConv1d(2304, k=4) + SiLU on [1, seq+3, 2304] -> [1, seq, 2304] (pure OP21, zero transpose)."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int, *, seq: int = 16) -> None:
        super().__init__()
        p = f'backbone.layers.{idx}.'
        self.seq = seq
        wf = sd[p + 'mixer.conv1d.weight'].detach().float().squeeze(1)  # [2304, 4]
        bf = sd[p + 'mixer.conv1d.bias'].detach().float()
        self.register_buffer('w0', wf[:, 0].reshape(1, 1, -1).contiguous())
        self.register_buffer('w1', wf[:, 1].reshape(1, 1, -1).contiguous())
        self.register_buffer('w2', wf[:, 2].reshape(1, 1, -1).contiguous())
        self.register_buffer('w3', wf[:, 3].reshape(1, 1, -1).contiguous())
        self.register_buffer('bias', bf.reshape(1, 1, -1).contiguous())

    def forward(self, xbc_padded: torch.Tensor) -> torch.Tensor:
        s = self.seq
        y = (
            xbc_padded[:, 0:s, :] * self.w0
            + xbc_padded[:, 1:s + 1, :] * self.w1
            + xbc_padded[:, 2:s + 2, :] * self.w2
            + xbc_padded[:, 3:s + 3, :] * self.w3
            + self.bias
        )
        return F.silu(y)


class Mamba2OutStage(nn.Module):
    """Gated RMSNorm(y * silu(z)) -> out_proj(2048 -> 1024) + residual."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int) -> None:
        super().__init__()
        p = f'backbone.layers.{idx}.'
        self.gnw = nn.Parameter(sd[p + 'mixer.norm.weight'].float().clone())
        self.out_proj = nn.Linear(2048, 1024, bias=False)
        with torch.no_grad():
            self.out_proj.weight.copy_(sd[p + 'mixer.out_proj.weight'].float())

    def forward(self, x: torch.Tensor, y_ssm: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gated = F.rms_norm(y_ssm * F.silu(z), (2048,), self.gnw, 1e-5)
        return x + self.out_proj(gated)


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
    bh = b_ssm[0].astype(np.float64)  # [seq, 128]
    ch = c_ssm[0].astype(np.float64)  # [seq, 128]
    dt = np.log1p(np.exp(np.clip(dt_raw[0].astype(np.float64) + dt_bias[None, :].astype(np.float64), -30, 30)))  # softplus
    A = -np.exp(a_log.astype(np.float64))  # [32]
    D = d_param.astype(np.float64)  # [32]
    state = np.zeros((32, 64, 128), dtype=np.float64)
    ys = np.zeros((seq, 32, 64), dtype=np.float64)
    for t in range(seq):
        dA = np.exp(dt[t] * A)[:, None, None]  # [32, 1, 1]
        dBx = (dt[t][:, None] * xh[t])[:, :, None] * bh[t][None, None, :]  # [32, 64, 128]
        state = state * dA + dBx
        ys[t] = np.einsum('hdn,n->hd', state, ch[t]) + D[:, None] * xh[t]
    return ys.reshape(1, seq, 2048).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Gated-DeltaNet-340M (ALL 24 Layers: qkvgab + qkv_conv1d + out_mlp)
# ---------------------------------------------------------------------------

class GatedDeltaNetInStage(nn.Module):
    """attn_norm -> fused [q(1024), k(1024), v(1024), g(1024), a(4), b(4), pad(8)] -> [1, seq, 4112]."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int) -> None:
        super().__init__()
        p = f'model.layers.{idx}.'
        self.nw = nn.Parameter(sd[p + 'attn_norm.weight'].float().clone())
        # Stack q/k/v/g/a/b + 8 zero rows into one clean [4112, 1024] linear (exact 16-col aligned!)
        w_cat = torch.cat(
            [
                sd[p + 'attn.q_proj.weight'].float(),
                sd[p + 'attn.k_proj.weight'].float(),
                sd[p + 'attn.v_proj.weight'].float(),
                sd[p + 'attn.g_proj.weight'].float(),
                sd[p + 'attn.a_proj.weight'].float(),
                sd[p + 'attn.b_proj.weight'].float(),
                torch.zeros((8, 1024), dtype=torch.float32),
            ],
            dim=0,
        )
        self.qkvgab = nn.Linear(1024, 4112, bias=False)
        with torch.no_grad():
            self.qkvgab.weight.copy_(w_cat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qkvgab(F.rms_norm(x, (1024,), self.nw, 1e-6))


class GatedDeltaNetConvStage(nn.Module):
    """Exact 3D stacked causal DWConv1d for Q, K, V (3072 channels, k=4) + SiLU on [1, seq+3, 3072] -> [1, seq, 3072]."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int, *, seq: int = 16) -> None:
        super().__init__()
        p = f'model.layers.{idx}.'
        self.seq = seq
        wf = torch.cat(
            [
                sd[p + 'attn.q_conv1d.weight'].detach().float(),
                sd[p + 'attn.k_conv1d.weight'].detach().float(),
                sd[p + 'attn.v_conv1d.weight'].detach().float(),
            ],
            dim=0,
        ).squeeze(1)  # [3072, 4]
        self.register_buffer('w0', wf[:, 0].reshape(1, 1, -1).contiguous())
        self.register_buffer('w1', wf[:, 1].reshape(1, 1, -1).contiguous())
        self.register_buffer('w2', wf[:, 2].reshape(1, 1, -1).contiguous())
        self.register_buffer('w3', wf[:, 3].reshape(1, 1, -1).contiguous())

    def forward(self, qkv_padded: torch.Tensor) -> torch.Tensor:
        s = self.seq
        y = (
            qkv_padded[:, 0:s, :] * self.w0
            + qkv_padded[:, 1:s + 1, :] * self.w1
            + qkv_padded[:, 2:s + 2, :] * self.w2
            + qkv_padded[:, 3:s + 3, :] * self.w3
        )
        return F.silu(y)


class GatedDeltaNetOutMlpStage(nn.Module):
    """Per-head o_norm * silu(g) -> o_proj + residual -> mlp_norm -> SwiGLU + residual."""
    def __init__(self, sd: dict[str, torch.Tensor], idx: int, *, seq: int = 16) -> None:
        super().__init__()
        p = f'model.layers.{idx}.'
        self.seq = seq
        self.o_nw = nn.Parameter(sd[p + 'attn.o_norm.weight'].float().clone())
        self.o_proj = nn.Linear(1024, 1024, bias=False)
        self.mlp_nw = nn.Parameter(sd[p + 'mlp_norm.weight'].float().clone())
        self.gate_up = nn.Linear(1024, 5632, bias=False)
        self.down = nn.Linear(2816, 1024, bias=False)
        with torch.no_grad():
            self.o_proj.weight.copy_(sd[p + 'attn.o_proj.weight'].float())
            self.gate_up.weight.copy_(sd[p + 'mlp.gate_proj.weight'].float())
            self.down.weight.copy_(sd[p + 'mlp.down_proj.weight'].float())

    def forward(self, x: torch.Tensor, o_rec: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        o_n = F.rms_norm(o_rec.unflatten(-1, (4, 256)), (256,), self.o_nw, 1e-6).reshape(1, self.seq, 1024)
        x = x + self.o_proj(o_n * F.silu(g))
        h2 = F.rms_norm(x, (1024,), self.mlp_nw, 1e-6)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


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
    # L2-normalize Q and K per head
    qh = qh / (np.linalg.norm(qh, axis=-1, keepdims=True) + 1e-6)
    kh = kh / (np.linalg.norm(kh, axis=-1, keepdims=True) + 1e-6)
    qh = qh * (256.0 ** -0.5)
    softplus_a = np.log1p(np.exp(np.clip(a_raw[0].astype(np.float64) + dt_bias[None, :].astype(np.float64), -30, 30)))
    alpha = np.exp(-np.exp(a_log.astype(np.float64))[None, :] * softplus_a)  # [seq, 4]
    beta = 1.0 / (1.0 + np.exp(-np.clip(b_raw[0].astype(np.float64), -30, 30)))  # [seq, 4]
    S = np.zeros((4, 256, 256), dtype=np.float64)
    os_arr = np.zeros((seq, 4, 256), dtype=np.float64)
    for t in range(seq):
        S = S * alpha[t][:, None, None]
        pred = np.einsum('hvk,hk->hv', S, kh[t])
        delta = (vh[t] - pred) * beta[t][:, None]
        S = S + delta[:, :, None] * kh[t][:, None, :]
        os_arr[t] = np.einsum('hvk,hk->hv', S, qh[t])
    return os_arr.reshape(1, seq, 1024).astype(np.float32)
