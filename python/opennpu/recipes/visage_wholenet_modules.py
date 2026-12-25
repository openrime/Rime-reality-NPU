"""WholeNet PyTorch stages adapted from visage_wholenet_modules.py."""
from __future__ import annotations

from dataclasses import fields
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_visage_wheel(WHEEL: Path) -> None:
    w = str(WHEEL)
    if w not in sys.path:
        sys.path.insert(0, w)


def load_upstream_visage_models(root: Path, *, dtype: torch.dtype = torch.float32) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Load exact upstream VisageDiT and VisageVAE with strict=True real weights."""
    ensure_visage_wheel(root / 'visage_image-1.0.1-py3-none-any.whl')
    DIT_DIR = root / 'Visage-Image-dit'
    VAE_DIR = root / 'Visage-Image-vae'
    from visage import DiTConfig, VAEConfig, VisageDiT, VisageVAE

    dit_cfg_raw = json.loads((DIT_DIR / 'config.json').read_text(encoding='utf-8'))
    vae_cfg_raw = json.loads((VAE_DIR / 'config.json').read_text(encoding='utf-8'))
    dit_params = {f.name: dit_cfg_raw[f.name] for f in fields(DiTConfig) if f.name in dit_cfg_raw}
    vae_params = {f.name: vae_cfg_raw[f.name] for f in fields(VAEConfig) if f.name in vae_cfg_raw}
    dit = VisageDiT(DiTConfig(**dit_params))
    dit.load_state_dict(load_file(str(DIT_DIR / 'model.safetensors')), strict=True)
    dit = dit.eval().to(dtype=dtype)

    vae = VisageVAE(VAEConfig(**vae_params))
    vae.load_state_dict(load_file(str(VAE_DIR / 'model.safetensors')), strict=True)
    vae = vae.eval().to(dtype=dtype)
    return dit, vae, dit_cfg_raw, vae_cfg_raw


def head_even_odd_perm(head_dim: int) -> torch.Tensor:
    """Orthogonal permutation mapping interleaved (0,1,2,3,...) -> half-split (0,2,...,1,3,...)."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)], dim=0)


# ---------------------------------------------------------------------------
# DiT Stage Wrappers (100% Real Weights, Mathematically Equivalent)
# ---------------------------------------------------------------------------

class DiTTimeCondStage(nn.Module):
    """Sinusoidal embedding [1, 1, 256] -> time_embed MLP -> cond [1, 1, 768]."""
    def __init__(self, dit: nn.Module) -> None:
        super().__init__()
        self.fc1 = dit.time_embed[1]
        self.fc2 = dit.time_embed[3]

    def forward(self, t_sin: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(t_sin)))


class DiTTextProjStage(nn.Module):
    """Caption embeddings [1, 32, 1024] -> text_proj -> [1, 32, 768]."""
    def __init__(self, dit: nn.Module) -> None:
        super().__init__()
        self.text_proj = dit.text_proj

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        return self.text_proj(text)


class DiTPatchProjStage(nn.Module):
    """Noisy latent tokens [1, 256, 96] -> 1x1 patch_embed -> [1, 256, 768]."""
    def __init__(self, dit: nn.Module) -> None:
        super().__init__()
        w = dit.patch_embed.weight.detach().reshape(dit.config.width, dit.config.in_channels).clone()
        b = dit.patch_embed.bias.detach().clone()
        self.proj = nn.Linear(dit.config.in_channels, dit.config.width, bias=True)
        with torch.no_grad():
            self.proj.weight.copy_(w)
            self.proj.bias.copy_(b)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        return self.proj(x_flat)


class DiTBlockStage(nn.Module):
    """Complete VisageDiT Block (adaLN-Zero + QK-RMSNorm + Spiral 2D RoPE + 12h SDPA + SwiGLU).

    Uses the exact orthogonal head-channel permutation identity so adjacent-pair Spiral 2D RoPE
    maps identically onto half-split rotate_half RoPE with zero approximation.
    """
    def __init__(
        self,
        blk: nn.Module,
        *,
        n_text: int = 48,
        grid_h: int = 16,
        grid_w: int = 16,
    ) -> None:
        super().__init__()
        from visage.dit import spiral_rope_tables

        self.heads = blk.attn.heads
        width = blk.attn.qkv.in_features
        self.width = width
        self.head_dim = width // self.heads
        self.n_tokens = n_text + grid_h * grid_w

        # Copy adaLN modulation + MLP directly
        self.mod_lin = nn.Linear(width, 6 * width, bias=True)
        with torch.no_grad():
            self.mod_lin.weight.copy_(blk.mod[1].weight)
            self.mod_lin.bias.copy_(blk.mod[1].bias)

        # Permute Q and K head channels by perm_h = [0,2,...,62, 1,3,...,63]; keep V and out_proj untouched!
        perm_h = head_even_odd_perm(self.head_dim)
        qkv_w = blk.attn.qkv.weight.detach().clone()  # [3*W, W]
        q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
        q_w = q_w.reshape(self.heads, self.head_dim, width)[:, perm_h, :].reshape(width, width)
        k_w = k_w.reshape(self.heads, self.head_dim, width)[:, perm_h, :].reshape(width, width)

        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(q_w)
            self.k_proj.weight.copy_(k_w)
            self.v_proj.weight.copy_(v_w)
            self.out_proj.weight.copy_(blk.attn.out_proj.weight)

        self.q_norm_w = nn.Parameter(blk.attn.q_norm.weight.detach()[perm_h].clone())
        self.k_norm_w = nn.Parameter(blk.attn.k_norm.weight.detach()[perm_h].clone())
        self.qk_eps = float(blk.attn.q_norm.eps or 1e-6)

        self.fc1 = nn.Linear(width, blk.mlp.fc1.out_features, bias=True)
        self.fc2 = nn.Linear(blk.mlp.fc2.in_features, width, bias=True)
        with torch.no_grad():
            self.fc1.weight.copy_(blk.mlp.fc1.weight)
            self.fc1.bias.copy_(blk.mlp.fc1.bias)
            self.fc2.weight.copy_(blk.mlp.fc2.weight)
            self.fc2.bias.copy_(blk.mlp.fc2.bias)

        # Precompute 2D Spiral RoPE tables with identity prefix on [0:n_text]
        cos_img, sin_img = spiral_rope_tables(grid_h, grid_w, self.head_dim, device='cpu')
        # [1, 1, 256, 32] -> [256, 32]
        cos_img = cos_img[0, 0]
        sin_img = sin_img[0, 0]
        cos_full = torch.cat([torch.ones(n_text, self.head_dim // 2), cos_img], dim=0)
        sin_full = torch.cat([torch.zeros(n_text, self.head_dim // 2), sin_img], dim=0)
        # Half-split rotate_half: cos_dup = [cos, cos], sin_dup = [sin, sin]
        cos_dup = torch.cat([cos_full, cos_full], dim=-1)  # [304, 64]
        sin_dup = torch.cat([sin_full, sin_full], dim=-1)  # [304, 64]
        cos_3d = cos_dup[:, None, :].expand(self.n_tokens, self.heads, self.head_dim).reshape(
            1, self.n_tokens * self.heads, self.head_dim
        ).contiguous()
        sin_3d = sin_dup[:, None, :].expand(self.n_tokens, self.heads, self.head_dim).reshape(
            1, self.n_tokens * self.heads, self.head_dim
        ).contiguous()
        self.register_buffer('cos_flat', cos_3d)
        self.register_buffer('sin_flat', sin_3d)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond: [1, 1, 768]
        m = self.mod_lin(F.silu(cond))
        shift1, scale1, gate1, shift2, scale2, gate2 = m.chunk(6, dim=-1)

        # Attention branch
        h1 = F.layer_norm(x, (self.width,), eps=1e-5)
        h1 = h1 * (1.0 + scale1) + shift1

        q = F.rms_norm(
            self.q_proj(h1).unflatten(-1, (self.heads, self.head_dim)),
            (self.head_dim,), self.q_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.heads, self.head_dim)
        k = F.rms_norm(
            self.k_proj(h1).unflatten(-1, (self.heads, self.head_dim)),
            (self.head_dim,), self.k_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.heads, self.head_dim)
        v = self.v_proj(h1).unflatten(-1, (self.heads, self.head_dim))

        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cos_flat + torch.cat((-q2, q1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.width
        ).unflatten(-1, (self.heads, self.head_dim))
        k1, k2 = k.chunk(2, dim=-1)
        k = (k * self.cos_flat + torch.cat((-k2, k1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.width
        ).unflatten(-1, (self.heads, self.head_dim))

        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        a_out = self.out_proj(o.transpose(1, 2).reshape(1, self.n_tokens, self.width))
        x = x + gate1 * a_out

        # SwiGLU MLP branch
        h2 = F.layer_norm(x, (self.width,), eps=1e-5)
        h2 = h2 * (1.0 + scale2) + shift2
        val, gate = self.fc1(h2).chunk(2, dim=-1)
        m_out = self.fc2(F.silu(val) * gate)
        return x + gate2 * m_out


class DiTVelHeadStage(nn.Module):
    """Final adaLN + out_proj on image tokens [1, 256, 768] + cond [1, 1, 768] -> [1, 256, 96]."""
    def __init__(self, dit: nn.Module) -> None:
        super().__init__()
        self.width = dit.config.width
        self.final_mod_lin = dit.final_mod[1]
        self.out_proj = dit.out_proj

    def forward(self, x_img: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.final_mod_lin(F.silu(cond)).chunk(2, dim=-1)
        h = F.layer_norm(x_img, (self.width,), eps=1e-5)
        h = h * (1.0 + scale) + shift
        return self.out_proj(h)


# ---------------------------------------------------------------------------
# VAE Decoder Stage Wrappers (100% Real Weights, Mathematically Exact)
# ---------------------------------------------------------------------------

class VAEEntryStage(nn.Module):
    """Denormalize normalized latent [1, 256, 96] + from_latent -> [1, 256, 768]."""
    def __init__(self, vae: nn.Module) -> None:
        super().__init__()
        self.register_buffer('latent_std', vae.latent_std.detach().clone().reshape(1, 1, -1))
        self.register_buffer('latent_mean', vae.latent_mean.detach().clone().reshape(1, 1, -1))
        self.from_latent = vae.vit_decoder.from_latent

    def forward(self, latent_flat: torch.Tensor) -> torch.Tensor:
        return self.from_latent(latent_flat * self.latent_std + self.latent_mean)


class VAEDecoderBlockStage(nn.Module):
    """Complete VAE f16 Decoder Block (256 tokens, 12 heads, Axial 2D RoPE + SwiGLU)."""
    def __init__(self, blk: nn.Module, *, grid: int = 16) -> None:
        super().__init__()
        from visage.vae import axial_rope_tables

        self.heads = blk.attn.heads
        self.head_dim = blk.attn.head_dim
        self.width = self.heads * self.head_dim
        self.n_tokens = grid * grid

        self.norm1_w = nn.Parameter(blk.norm1.weight.detach().clone())
        self.norm1_eps = float(blk.norm1.eps)
        self.norm2_w = nn.Parameter(blk.norm2.weight.detach().clone())
        self.norm2_eps = float(blk.norm2.eps)
        self.q_norm_w = nn.Parameter(blk.attn.q_norm.weight.detach().clone())
        self.k_norm_w = nn.Parameter(blk.attn.k_norm.weight.detach().clone())
        self.qk_eps = float(blk.attn.q_norm.eps)

        qkv_w = blk.attn.qkv.weight.detach().clone()
        q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
        self.q_proj = nn.Linear(self.width, self.width, bias=False)
        self.k_proj = nn.Linear(self.width, self.width, bias=False)
        self.v_proj = nn.Linear(self.width, self.width, bias=False)
        self.proj = nn.Linear(self.width, self.width, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(q_w)
            self.k_proj.weight.copy_(k_w)
            self.v_proj.weight.copy_(v_w)
            self.proj.weight.copy_(blk.attn.proj.weight)

        self.gamma1 = nn.Parameter(blk.gamma1.detach().clone().reshape(1, 1, self.width))
        self.gamma2 = nn.Parameter(blk.gamma2.detach().clone().reshape(1, 1, self.width))
        self.gate = blk.mlp.gate
        self.up = blk.mlp.up
        self.down = blk.mlp.down

        cos, sin = axial_rope_tables(self.head_dim, grid, device='cpu')
        cos_dup = torch.cat([cos, cos], dim=-1)
        sin_dup = torch.cat([sin, sin], dim=-1)
        self.register_buffer(
            'cos_flat',
            cos_dup[:, None, :].expand(self.n_tokens, self.heads, self.head_dim).reshape(
                1, self.n_tokens * self.heads, self.head_dim
            ).contiguous(),
        )
        self.register_buffer(
            'sin_flat',
            sin_dup[:, None, :].expand(self.n_tokens, self.heads, self.head_dim).reshape(
                1, self.n_tokens * self.heads, self.head_dim
            ).contiguous(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (self.width,), self.norm1_w, self.norm1_eps)
        q = F.rms_norm(
            self.q_proj(h).unflatten(-1, (self.heads, self.head_dim)),
            (self.head_dim,), self.q_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.heads, self.head_dim)
        k = F.rms_norm(
            self.k_proj(h).unflatten(-1, (self.heads, self.head_dim)),
            (self.head_dim,), self.k_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.heads, self.head_dim)
        v = self.v_proj(h).unflatten(-1, (self.heads, self.head_dim))

        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cos_flat + torch.cat((-q2, q1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.width
        ).unflatten(-1, (self.heads, self.head_dim))
        k1, k2 = k.chunk(2, dim=-1)
        k = (k * self.cos_flat + torch.cat((-k2, k1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.width
        ).unflatten(-1, (self.heads, self.head_dim))

        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.gamma1 * self.proj(o.transpose(1, 2).reshape(1, self.n_tokens, self.width))

        h2 = F.rms_norm(x, (self.width,), self.norm2_w, self.norm2_eps)
        return x + self.gamma2 * self.down(F.silu(self.gate(h2)) * self.up(h2))


class VAEUpsampleProjStage(nn.Module):
    """norm + to_hires: [1, 256, 768] -> [1, 256, 4*hires_width]."""
    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.width = dec.norm.weight.shape[0]
        self.norm_w = nn.Parameter(dec.norm.weight.detach().clone())
        self.norm_eps = float(dec.norm.eps)
        self.to_hires = dec.to_hires

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_hires(F.rms_norm(x, (self.width,), self.norm_w, self.norm_eps))


class VAEHiresAttnHeadGroupStage(nn.Module):
    """Exact 3-head partition of a 1024-token VAE hires attention block (bit-exact to 12-head)."""
    def __init__(self, blk: nn.Module, *, h_start: int, h_count: int = 3, grid: int = 32) -> None:
        super().__init__()
        from visage.vae import axial_rope_tables

        self.h_count = h_count
        self.head_dim = blk.attn.head_dim
        self.width = blk.attn.heads * self.head_dim
        self.sub_w = h_count * self.head_dim
        self.n_tokens = grid * grid

        self.norm1_w = nn.Parameter(blk.norm1.weight.detach().clone())
        self.norm1_eps = float(blk.norm1.eps)
        self.q_norm_w = nn.Parameter(blk.attn.q_norm.weight.detach().clone())
        self.k_norm_w = nn.Parameter(blk.attn.k_norm.weight.detach().clone())
        self.qk_eps = float(blk.attn.q_norm.eps)

        qkv_w = blk.attn.qkv.weight.detach().clone()
        q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
        r0, r1 = h_start * self.head_dim, (h_start + h_count) * self.head_dim
        self.q_proj = nn.Linear(self.width, self.sub_w, bias=False)
        self.k_proj = nn.Linear(self.width, self.sub_w, bias=False)
        self.v_proj = nn.Linear(self.width, self.sub_w, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(q_w[r0:r1])
            self.k_proj.weight.copy_(k_w[r0:r1])
            self.v_proj.weight.copy_(v_w[r0:r1])

        cos, sin = axial_rope_tables(self.head_dim, grid, device='cpu')
        cos_dup = torch.cat([cos, cos], dim=-1)
        sin_dup = torch.cat([sin, sin], dim=-1)
        self.register_buffer(
            'cos_flat',
            cos_dup[:, None, :].expand(self.n_tokens, h_count, self.head_dim).reshape(
                1, self.n_tokens * h_count, self.head_dim
            ).contiguous(),
        )
        self.register_buffer(
            'sin_flat',
            sin_dup[:, None, :].expand(self.n_tokens, h_count, self.head_dim).reshape(
                1, self.n_tokens * h_count, self.head_dim
            ).contiguous(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (self.width,), self.norm1_w, self.norm1_eps)
        q = F.rms_norm(
            self.q_proj(h).unflatten(-1, (self.h_count, self.head_dim)),
            (self.head_dim,), self.q_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.h_count, self.head_dim)
        k = F.rms_norm(
            self.k_proj(h).unflatten(-1, (self.h_count, self.head_dim)),
            (self.head_dim,), self.k_norm_w, self.qk_eps,
        ).reshape(1, self.n_tokens * self.h_count, self.head_dim)
        v = self.v_proj(h).unflatten(-1, (self.h_count, self.head_dim))

        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cos_flat + torch.cat((-q2, q1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.sub_w
        ).unflatten(-1, (self.h_count, self.head_dim))
        k1, k2 = k.chunk(2, dim=-1)
        k = (k * self.cos_flat + torch.cat((-k2, k1), dim=-1) * self.sin_flat).reshape(
            1, self.n_tokens, self.sub_w
        ).unflatten(-1, (self.h_count, self.head_dim))

        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return o.transpose(1, 2).reshape(1, self.n_tokens, self.sub_w)


class VAEHiresOutProjStage(nn.Module):
    """Combine concatenated attention heads [1, 1024, W] with residual x [1, 1024, W]."""
    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.proj = blk.attn.proj
        self.gamma1 = nn.Parameter(blk.gamma1.detach().clone().reshape(1, 1, -1))

    def forward(self, x: torch.Tensor, attn_cat: torch.Tensor) -> torch.Tensor:
        return x + self.gamma1 * self.proj(attn_cat)


class VAEHiresMlpStage(nn.Module):
    """VAE hires RMSNorm + SwiGLU + gamma2 residual on [1, 1024, W]."""
    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.width = blk.norm2.weight.shape[0]
        self.norm2_w = nn.Parameter(blk.norm2.weight.detach().clone())
        self.norm2_eps = float(blk.norm2.eps)
        self.gamma2 = nn.Parameter(blk.gamma2.detach().clone().reshape(1, 1, self.width))
        self.gate = blk.mlp.gate
        self.up = blk.mlp.up
        self.down = blk.mlp.down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (self.width,), self.norm2_w, self.norm2_eps)
        return x + self.gamma2 * self.down(F.silu(self.gate(h)) * self.up(h))


class VAEPixelHeadStage(nn.Module):
    """hires_norm + head: [1, 1024, W] -> [1, 1024, 192]."""
    def __init__(self, dec: nn.Module) -> None:
        super().__init__()
        self.width = dec.hires_norm.weight.shape[0]
        self.norm_w = nn.Parameter(dec.hires_norm.weight.detach().clone())
        self.norm_eps = float(dec.hires_norm.eps)
        self.head = dec.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.rms_norm(x, (self.width,), self.norm_w, self.norm_eps))


class VAERefinerTileStage(nn.Module):
    """Exact 4px-halo 72x72 tile stage for refiner1 (no tanh) or refiner2 (+ tanh)."""
    def __init__(self, refiner: nn.Sequential, *, apply_tanh: bool = False) -> None:
        super().__init__()
        self.refiner = refiner
        self.apply_tanh = apply_tanh

    def forward(self, img_tile: torch.Tensor) -> torch.Tensor:
        out = img_tile + self.refiner(img_tile)
        return torch.tanh(out) if self.apply_tanh else out


# ---------------------------------------------------------------------------
# Exact 4x4 Halo-Tile Helpers (4px zero-padded halo -> 64x64 interior -> 256x256)
# ---------------------------------------------------------------------------

def extract_halo_tiles_4x4(img_nchw: np.ndarray, halo: int = 4, tile: int = 64) -> list[tuple[int, int, np.ndarray]]:
    """Split [1, 3, 256, 256] into 16 [1, 3, 72, 72] clamped-origin halo tiles.

    Clamping tile origins to [0, 256-72] preserves exact Conv2d(padding=1) boundary
    conditions on all 4 outer image edges while keeping >=4px (>=3px RF radius) real
    neighbor halo on every interior seam -> 100% mathematically bit-exact to full 256x256.
    """
    if img_nchw.shape != (1, 3, 256, 256):
        raise ValueError(f'Expected (1, 3, 256, 256), got {img_nchw.shape}')
    win = tile + 2 * halo  # 72
    tiles = []
    for r in range(4):
        y0 = min(max(r * tile - halo, 0), 256 - win)
        for c in range(4):
            x0 = min(max(c * tile - halo, 0), 256 - win)
            t = img_nchw[:, :, y0:y0 + win, x0:x0 + win].copy()
            tiles.append((r, c, t))
    return tiles


def stitch_halo_tiles_4x4(tiles: list[tuple[int, int, np.ndarray]], halo: int = 4, tile: int = 64) -> np.ndarray:
    """Stitch 16 [1, 3, 72, 72] output tiles by cropping each clamped valid 64x64 interior."""
    win = tile + 2 * halo  # 72
    out = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for r, c, t in tiles:
        y0 = min(max(r * tile - halo, 0), 256 - win)
        x0 = min(max(c * tile - halo, 0), 256 - win)
        dy = r * tile - y0
        dx = c * tile - x0
        out[:, :, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t[:, :, dy:dy + tile, dx:dx + tile]
    return out


# ---------------------------------------------------------------------------
# Qwen3-0.6B Text Encoder Layer Wrapper (8 Layers, seq=24 causal -> 19 prompt tokens)
# ---------------------------------------------------------------------------

class Qwen3TextLayerStage(nn.Module):
    """Complete Qwen3-0.6B Transformer block (16Q/8KV GQA, QK-RMSNorm, RoPE, causal SDPA, SwiGLU)."""
    def __init__(self, blk: nn.Module, *, seq: int = 24, rope_theta: float = 1000000.0) -> None:
        super().__init__()
        self.seq = seq
        self.hidden = blk.input_layernorm.weight.shape[0]
        self.q_heads = 16
        self.kv_heads = 8
        self.head_dim = 128
        self.in_norm_w = nn.Parameter(blk.input_layernorm.weight.detach().clone())
        self.in_norm_eps = float(blk.input_layernorm.variance_epsilon)
        self.post_norm_w = nn.Parameter(blk.post_attention_layernorm.weight.detach().clone())
        self.post_norm_eps = float(blk.post_attention_layernorm.variance_epsilon)

        sa = blk.self_attn
        self.q_proj = sa.q_proj
        self.k_proj = sa.k_proj
        self.v_proj = sa.v_proj
        self.o_proj = sa.o_proj
        self.q_norm_w = nn.Parameter(sa.q_norm.weight.detach().clone())
        self.k_norm_w = nn.Parameter(sa.k_norm.weight.detach().clone())
        self.qk_eps = float(sa.q_norm.variance_epsilon)

        self.gate_proj = blk.mlp.gate_proj
        self.up_proj = blk.mlp.up_proj
        self.down_proj = blk.mlp.down_proj

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(torch.arange(seq, dtype=torch.float32), inv_freq)
        cos_h = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
        sin_h = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        self.register_buffer(
            'cos_q',
            cos_h[:, None, :].expand(seq, self.q_heads, self.head_dim).reshape(1, seq * self.q_heads, self.head_dim).contiguous(),
        )
        self.register_buffer(
            'sin_q',
            sin_h[:, None, :].expand(seq, self.q_heads, self.head_dim).reshape(1, seq * self.q_heads, self.head_dim).contiguous(),
        )
        self.register_buffer(
            'cos_k',
            cos_h[:, None, :].expand(seq, self.kv_heads, self.head_dim).reshape(1, seq * self.kv_heads, self.head_dim).contiguous(),
        )
        self.register_buffer(
            'sin_k',
            sin_h[:, None, :].expand(seq, self.kv_heads, self.head_dim).reshape(1, seq * self.kv_heads, self.head_dim).contiguous(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (self.hidden,), self.in_norm_w, self.in_norm_eps)
        q = F.rms_norm(
            self.q_proj(h).unflatten(-1, (self.q_heads, self.head_dim)),
            (self.head_dim,), self.q_norm_w, self.qk_eps,
        ).reshape(1, self.seq * self.q_heads, self.head_dim)
        k = F.rms_norm(
            self.k_proj(h).unflatten(-1, (self.kv_heads, self.head_dim)),
            (self.head_dim,), self.k_norm_w, self.qk_eps,
        ).reshape(1, self.seq * self.kv_heads, self.head_dim)
        v = self.v_proj(h).reshape(1, self.seq * self.kv_heads, self.head_dim)

        q1, q2 = q.chunk(2, dim=-1)
        q = (q * self.cos_q + torch.cat((-q2, q1), dim=-1) * self.sin_q).reshape(
            1, self.seq, self.q_heads * self.head_dim
        ).unflatten(-1, (self.q_heads, self.head_dim))
        k1, k2 = k.chunk(2, dim=-1)
        k = k * self.cos_k + torch.cat((-k2, k1), dim=-1) * self.sin_k
        # Exact 2:1 GQA repeat_interleave via channel concat + reshape
        k16 = torch.cat([k, k], dim=-1).reshape(1, self.seq, self.q_heads * self.head_dim).unflatten(
            -1, (self.q_heads, self.head_dim)
        )
        v16 = torch.cat([v, v], dim=-1).reshape(1, self.seq, self.q_heads * self.head_dim).unflatten(
            -1, (self.q_heads, self.head_dim)
        )
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k16.transpose(1, 2), v16.transpose(1, 2), is_causal=True)
        x = x + self.o_proj(o.transpose(1, 2).reshape(1, self.seq, self.q_heads * self.head_dim))
        h2 = F.rms_norm(x, (self.hidden,), self.post_norm_w, self.post_norm_eps)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

