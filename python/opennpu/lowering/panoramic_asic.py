# SPDX-License-Identifier: Apache-2.0
"""ASIC Panoramic Projection Transformer (`OP22`) Lowering, Phase-Aligned RGB8 Reference & Schedule Planners.

Clean-room Apache-2.0 reference model and compiler lowering for Rime-reality-NPU's
hardware Panoramic Projection Engine (`rtl/dma/opennpu_pano_proj_2d.sv`):
  1. Unified External Input (`NV12 / YUV420` Only):
     - Hardware `OP22` strictly consumes `NV12` (`BT.601` or `BT.709`) from 40-bit LPDDR.
     - Upstream `RGB8` static panoramic images are pre-converted via `rgb8_to_nv12(...)`.
  2. Phase-Aligned `RGB8` Internal Grid Resampling:
     - Reconstructs co-sited `RGB8` at all 4 source bilinear corners by compensating
       MPEG-2/H.264 `NV12` chroma siting phase offsets before `YUV2RGB`, then executes
       `Q0.16` 4-tap bilinear interpolation and dual-eye equatorial `smoothstep` seam
       blending purely in `RGB8` space (eliminating `NV12` chroma phase fringing).
  3. Dual-Branch Output:
     - Branch 1 (On-Chip L2 / Core L1 for NN Compute): Phase-aligned `RGB8` or fused
       ImageNet-normalized `INT8` / `Q8.8_BF16`.
     - Branch 2 (40-bit LPDDR Writeback for Display Engine / VENC / Post-Silicon Bring-Up):
       Converts resampled `RGB8` via `RGB2YUV` with tile-local `2x2` chroma subsampling into
       dual-plane `NV12 (YUV420)` + IEEE 802.3 CRC-32 stream signature (`CQE.w[6]`).
  4. Full Parametric Model Suite + Extensibility (`DoubleSphere` via `16x16` Coarse Mesh):
     - Targets: `ERP (0)`, `Multi-View Pinhole 1..8 (1)`, `UnifiedSphere (2)`, `CoarseMesh (3)`.
     - Lenses : `ERP (0)`, `Equidistant (1)`, `ExtSlot (2)`, `Mei (3)`, `PinholeRadTan (4)`,
                `13-Param OmniRadtanPro (6)`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import TYPE_CHECKING, Any, Callable
import zlib

if TYPE_CHECKING:
    import numpy as np

from opennpu.isa.asic_profiles import estimate_roofline_latency_ms, get_asic_profile
from opennpu.isa.contract import (
    OP_DMA_PANO_PROJECT,
    PANO_LENS_EQUIDISTANT,
    PANO_LENS_ERP,
    PANO_LENS_EXT_SLOT,
    PANO_LENS_MEI,
    PANO_LENS_OMNI_RADTAN_PRO,
    PANO_LENS_PINHOLE_RADTAN,
    PANO_ONCHIP_NORM_INT8,
    PANO_ONCHIP_NORM_Q88,
    PANO_ONCHIP_RGB8,
    PANO_SRC_NV12_BT601,
    PANO_SRC_NV12_BT709,
    PANO_TGT_COARSE_MESH,
    PANO_TGT_ERP,
    PANO_TGT_PINHOLE,
    PANO_TGT_UNIFIED_SPHERE,
    decode_op22_dma_pano_project,
    encode_asic_op2_flags,
    encode_op19_dma_unfold3x3,
    encode_op22_dma_pano_project,
    pack_pano_cfg16,
)
from opennpu.isa.graph_plan import (
    GraphStageDescriptor,
    JOB_PANO_VISION,
    PRIO_VISION_RT,
    build_autonomous_graph_plan_bytes,
    encode_pano_umq_sqe,
)
from opennpu.lowering.perception_vlm_asic import (
    audit_mixed_precision_contract,
    build_flash_attention_l1_schedule,
)
from opennpu.verifier.symmem import verify_binary_program

CustomLensProjectFn = Callable[["np.ndarray", int, int, dict[str, float]], tuple["np.ndarray", "np.ndarray"]]
_CUSTOM_LENS_REGISTRY: dict[str, CustomLensProjectFn] = {}


# ===========================================================================
# 1. Color-Space Conversion & MPEG-2/H.264 NV12 Chroma Phase Compensation
# ===========================================================================
def rgb8_to_nv12(
    rgb: np.ndarray,
    *,
    bt709: bool = False,
    wrap_x: bool = False,
    subsample_mode: str = "cosited",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(H, W, 3)` `uint8` `RGB8` image to Dual-Plane `NV12 (Y, UV)`.

    Supports:
      - `subsample_mode="cosited"` (default upstream MPEG-2/H.264 co-sited `[1,2,1]/4` horizontal filter)
      - `subsample_mode="box2x2"` (4-sample `2x2` rounded box average `((c00+c01+c10+c11+2)>>2)` matching
        hardware `opennpu_pano_proj_2d.sv` Branch-2 DDR NV12 writeback bit-for-bit).
    """
    import numpy as np

    if subsample_mode not in ("cosited", "box2x2"):
        raise ValueError(f"Unknown subsample_mode {subsample_mode!r}")
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB8 array, got shape {arr.shape}")
    h, w, _ = arr.shape
    if (h & 1) != 0 or (w & 1) != 0:
        raise ValueError(f"NV12 requires even (H, W), got {(h, w)}")

    r = arr[:, :, 0].astype(np.int32)
    g = arr[:, :, 1].astype(np.int32)
    b = arr[:, :, 2].astype(np.int32)

    if bt709:
        y_full = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16
        cb_full = ((-26 * r - 87 * g + 112 * b + 128) >> 8) + 128
        cr_full = ((112 * r - 102 * g - 10 * b + 128) >> 8) + 128
    else:
        y_full = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16
        cb_full = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128
        cr_full = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128

    y_plane = np.clip(y_full, 0, 255).astype(np.uint8)

    def _subsample(c_full: np.ndarray) -> np.ndarray:
        if subsample_mode == "box2x2":
            hsum_even = c_full[0::2, 0::2] + c_full[0::2, 1::2]
            hsum_odd = c_full[1::2, 0::2] + c_full[1::2, 1::2]
            return np.clip((hsum_even + hsum_odd + 2) >> 2, 0, 255).astype(np.uint8)
        c_v = (c_full[0::2, :] + c_full[1::2, :] + 1) >> 1
        even = c_v[:, 0::2]
        if wrap_x:
            left = np.roll(c_v[:, 1::2], 1, axis=1)
        else:
            left = np.concatenate([c_v[:, 0:1], c_v[:, 1:-1:2]], axis=1)
        right = c_v[:, 1::2]
        return np.clip((left + 2 * even + right + 2) >> 2, 0, 255).astype(np.uint8)

    cb_sub = _subsample(cb_full)
    cr_sub = _subsample(cr_full)
    uv_plane = np.empty((h // 2, w), dtype=np.uint8)
    uv_plane[:, 0::2] = cb_sub
    uv_plane[:, 1::2] = cr_sub
    return y_plane, uv_plane


def pack_nv12_dual_plane(
    y_plane: np.ndarray,
    uv_plane: np.ndarray,
    *,
    row_pitch: int | None = None,
) -> bytes:
    """Pack `(Y, UV)` planes into contiguous or row-pitched dual-plane `NV12` bytes."""
    import numpy as np

    y = np.asarray(y_plane, dtype=np.uint8)
    uv = np.asarray(uv_plane, dtype=np.uint8)
    h, w = y.shape
    if uv.shape != (h // 2, w):
        raise ValueError(f"UV shape {uv.shape} mismatches Y shape {y.shape}")
    pitch = w if row_pitch is None else int(row_pitch)
    if pitch < w:
        raise ValueError(f"row_pitch {pitch} < width {w}")
    if pitch == w:
        return y.tobytes() + uv.tobytes()
    out = np.zeros((h + h // 2, pitch), dtype=np.uint8)
    out[:h, :w] = y
    out[h:, :w] = uv
    return out.tobytes()


def nv12_to_phase_aligned_rgb8_plane(
    y_plane: np.ndarray,
    uv_plane: np.ndarray,
    *,
    bt709: bool = False,
    wrap_x: bool = True,
) -> np.ndarray:
    """Reconstruct co-sited `RGB8` at every luma pixel compensating MPEG-2/H.264 `NV12` chroma siting.

    Matches `opennpu_pano_proj_2d.sv`:
      - Even luma columns (`x = 2*cx`) are horizontally co-sited with `(Cb[cx], Cr[cx])`.
      - Odd luma columns (`x = 2*cx + 1`) sit halfway between `cx` and `cx + 1`, so hardware
        interpolates `0.5 * (C[cx] + C[cx + 1])` (wrapping across `W` when `wrap_x=True`).
      - Vertically, chroma row `cy` sits at `y = 2*cy + 0.5`, so hardware applies `[3, 1]/4`
        vertical siting compensation before fixed-point `YUV2RGB` conversion.
    """
    import numpy as np

    y = np.asarray(y_plane, dtype=np.int32)
    uv = np.asarray(uv_plane, dtype=np.int32)
    h, w = y.shape
    if uv.shape != (h // 2, w):
        raise ValueError(f"Expected UV shape {(h // 2, w)}, got {uv.shape}")

    cb = uv[:, 0::2]
    cr = uv[:, 1::2]

    def _upsample_phase_aligned(c_sub: np.ndarray) -> np.ndarray:
        c_next_x = np.roll(c_sub, -1, axis=1) if wrap_x else np.concatenate([c_sub[:, 1:], c_sub[:, -1:]], axis=1)
        c_h = np.empty((h // 2, w), dtype=np.int32)
        c_h[:, 0::2] = c_sub
        c_h[:, 1::2] = (c_sub + c_next_x + 1) >> 1

        c_prev_y = np.concatenate([c_h[:1, :], c_h[:-1, :]], axis=0)
        c_next_y = np.concatenate([c_h[1:, :], c_h[-1:, :]], axis=0)
        c_full = np.empty((h, w), dtype=np.int32)
        c_full[0::2, :] = (3 * c_h + c_prev_y + 2) >> 2
        c_full[1::2, :] = (3 * c_h + c_next_y + 2) >> 2
        return c_full

    cb_al = _upsample_phase_aligned(cb) - 128
    cr_al = _upsample_phase_aligned(cr) - 128
    c_luma = np.maximum(0, y - 16)

    if bt709:
        r = (298 * c_luma + 459 * cr_al + 128) >> 8
        g = (298 * c_luma - 55 * cb_al - 136 * cr_al + 128) >> 8
        b = (298 * c_luma + 541 * cb_al + 128) >> 8
    else:
        r = (298 * c_luma + 409 * cr_al + 128) >> 8
        g = (298 * c_luma - 100 * cb_al - 208 * cr_al + 128) >> 8
        b = (298 * c_luma + 516 * cb_al + 128) >> 8

    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def sample_rgb8_bilinear_q16(
    rgb_plane: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    wrap_x: bool = True,
) -> np.ndarray:
    """Execute hardware-exact `Q16.8 -> Q0.16` 4-tap bilinear resampling in phase-aligned `RGB8` space."""
    import numpy as np

    h, w, _ = rgb_plane.shape
    u_q8 = np.clip(np.round(np.asarray(u, dtype=np.float64) * 256.0), -8388608, 8388607).astype(np.int64)
    v_q8 = np.clip(np.round(np.asarray(v, dtype=np.float64) * 256.0), -8388608, 8388607).astype(np.int64)

    x0_raw = u_q8 >> 8
    y0_raw = v_q8 >> 8
    wx_q8 = (u_q8 & 0xFF)[..., None]
    wy_q8 = (v_q8 & 0xFF)[..., None]

    if wrap_x:
        x0 = np.mod(x0_raw, w)
        x1 = np.mod(x0_raw + 1, w)
    else:
        x0 = np.clip(x0_raw, 0, w - 1)
        x1 = np.clip(x0_raw + 1, 0, w - 1)
    y0 = np.clip(y0_raw, 0, h - 1)
    y1 = np.clip(y0_raw + 1, 0, h - 1)

    p00 = rgb_plane[y0, x0].astype(np.int64)
    p01 = rgb_plane[y0, x1].astype(np.int64)
    p10 = rgb_plane[y1, x0].astype(np.int64)
    p11 = rgb_plane[y1, x1].astype(np.int64)

    one_m_wx = 256 - wx_q8
    one_m_wy = 256 - wy_q8
    w00 = one_m_wx * one_m_wy
    w01 = wx_q8 * one_m_wy
    w10 = one_m_wx * wy_q8
    w11 = wx_q8 * wy_q8

    out = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 32768) >> 16
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_pano_macro_tile_rgb8_crc32(rgb_views: np.ndarray) -> int:
    """Compute the exact hardware `OP22` IEEE 802.3 CRC-32 signature (`out_crc32_sig` / `CQE.w[6]`).

    Matches `rtl/dma/opennpu_pano_proj_2d.sv` (`crc32_step_triple(out_crc32_sig, res_r, res_g, res_b)`):
    feeds `[R, G, B]` bytes per pixel in `16x16` macro-tile traversal order
    `(view_idx, tile_y0, tile_x0, loc_y, loc_x)`.
    """
    import numpy as np

    arr = np.asarray(rgb_views, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"Expected (V, H, W, 3) uint8 RGB8 views, got {arr.shape}")
    num_v, dst_h, dst_w, _ = arr.shape
    crc = 0
    for v_i in range(num_v):
        for ty0 in range(0, dst_h, 16):
            ty1 = min(dst_h, ty0 + 16)
            for tx0 in range(0, dst_w, 16):
                tx1 = min(dst_w, tx0 + 16)
                tile = np.ascontiguousarray(arr[v_i, ty0:ty1, tx0:tx1, :])
                crc = zlib.crc32(tile.tobytes(), crc)
    return crc & 0xFFFFFFFF


def simulate_naive_unaligned_nv12_warp(
    y_plane: np.ndarray,
    uv_plane: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    bt709: bool = False,
    wrap_x: bool = True,
) -> np.ndarray:
    """Baseline demonstrating why naive direct `NV12` grid resampling suffers chroma phase error.

    Directly resamples `Y` at `(u, v)` and `UV` at uncompensated `(0.5 * u, 0.5 * v)` (ignoring
    the 0.5-luma-pixel chroma siting offset and nearest/decimated UV phase mismatch) before
    converting to `RGB8`. Used in unit tests and `model_eval` Tier-2 to quantify the fidelity gain
    of RR-NPU's phase-aligned `RGB8` internal resampler.
    """
    import numpy as np

    h, w = y_plane.shape
    y3 = np.repeat(y_plane[:, :, None], 3, axis=2)
    y_res = sample_rgb8_bilinear_q16(y3, u, v, wrap_x=wrap_x)[..., 0].astype(np.int32)

    # Naive uncompensated UV nearest/half-grid lookup without siting phase alignment
    cw, ch = w // 2, h // 2
    cx = np.mod(np.floor(u * 0.5).astype(np.int32), cw) if wrap_x else np.clip(np.floor(u * 0.5).astype(np.int32), 0, cw - 1)
    cy = np.clip(np.floor(v * 0.5).astype(np.int32), 0, ch - 1)
    cb_res = uv_plane[:, 0::2][cy, cx].astype(np.int32) - 128
    cr_res = uv_plane[:, 1::2][cy, cx].astype(np.int32) - 128
    c_luma = np.maximum(0, y_res - 16)

    if bt709:
        r = (298 * c_luma + 459 * cr_res + 128) >> 8
        g = (298 * c_luma - 55 * cb_res - 136 * cr_res + 128) >> 8
        b = (298 * c_luma + 541 * cb_res + 128) >> 8
    else:
        r = (298 * c_luma + 409 * cr_res + 128) >> 8
        g = (298 * c_luma - 100 * cb_res - 208 * cr_res + 128) >> 8
        b = (298 * c_luma + 516 * cb_res + 128) >> 8
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


# ===========================================================================
# 2. Target Virtual Cameras, SO(3) IMU Stabilization & Parametric Lens Models
# ===========================================================================
UNIFIED_SPHERE_PRESETS: dict[str, tuple[float, float]] = {
    "dewarp": (0.0, 95.0),
    "wide": (0.45, 120.0),
    "ultrawide": (0.85, 150.0),
    "little_planet": (1.35, 165.0),
}


def pack_pano_calibration_blob(
    eye0_params: dict[str, float],
    eye1_params: dict[str, float] | None = None,
    *,
    fov_deg: float | None = None,
    sphere_dist: float | None = None,
) -> bytes:
    """Pack a 64-byte (single-eye) or 128-byte (dual-eye) `16 x int32` RTL calibration block.

    Matches `PP_LOAD_CALIB` in `rtl/dma/opennpu_pano_proj_2d.sv` word-for-word:
      `w[0..3]`  : `fx, fy, cx, cy` in signed `Q23.8` (`1.0 px = 256`)
      `w[4..12]` : `xi, k1, k2, k3, k4, p1, p2, s1, s2` in signed `Q17.14` (`1.0 = 16384`)
      `w[13]`    : `eye_src_offset_byte` (`uint32` DDR byte offset for separate second-eye frame)
      `w[14]`    : `fov_tan_half_q14` (`tan(fov/2)` in `Q17.14`, `0` = keep default `90 deg`)
      `w[15]`    : `[15:0] = sphere_dist_q14` (`UnifiedSphere` $\\xi_t$ in signed `Q2.14`),
                   `[16] = sphere_dist_present` (`1` overrides `\\xi_t`, including exact `0.0` dewarp!)
    """
    tan_q14 = int(round(math.tan(math.radians(fov_deg) * 0.5) * 16384.0)) if fov_deg is not None else 0
    if sphere_dist is not None:
        dist_i16 = max(-32768, min(32767, int(round(float(sphere_dist) * 16384.0))))
        dist_q14 = (1 << 16) | (dist_i16 & 0xFFFF)
    else:
        dist_q14 = 0

    def _pack_eye(p: dict[str, float], is_eye0: bool) -> bytes:
        fx_q8 = int(round(float(p.get("fx", 128.0)) * 256.0))
        fy_q8 = int(round(float(p.get("fy", p.get("fx", 128.0))) * 256.0))
        cx_q8 = int(round(float(p.get("cx", 127.5)) * 256.0))
        cy_q8 = int(round(float(p.get("cy", 63.5)) * 256.0))
        coeffs_q14 = [
            int(round(float(p.get(k, 0.0)) * 16384.0))
            for k in ("xi", "k1", "k2", "k3", "k4", "p1", "p2", "s1", "s2")
        ]
        src_off = int(p.get("eye_src_offset_byte", 0)) & 0xFFFFFFFF
        w14 = tan_q14 if is_eye0 else 0
        w15 = dist_q14 if is_eye0 else 0
        return struct.pack("<13iIii", fx_q8, fy_q8, cx_q8, cy_q8, *coeffs_q14, src_off, w14, w15)

    blob0 = _pack_eye(eye0_params, True)
    if eye1_params is None:
        return blob0
    return blob0 + _pack_eye(eye1_params, False)


def quat_float_to_q14(quat_wxyz: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Normalize a `(qw, qx, qy, qz)` quaternion and quantize to signed `Q2.14` (`1.0 = 16384`)."""
    qw, qx, qy, qz = (float(x) for x in quat_wxyz)
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return (16384, 0, 0, 0)
    scale = 16384.0 / n
    return (
        max(-32768, min(32767, int(round(qw * scale)))),
        max(-32768, min(32767, int(round(qx * scale)))),
        max(-32768, min(32767, int(round(qy * scale)))),
        max(-32768, min(32767, int(round(qz * scale)))),
    )


def rotate_rays_by_quaternion(
    rays: np.ndarray,
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Apply SO(3) IMU attitude stabilization `v' = q * v * q^*` to unit 3D ray vectors `(..., 3)`."""
    import numpy as np

    qw, qx, qy, qz = (float(c) for c in quat_wxyz)
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return rays
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    q_vec = np.array([qx, qy, qz], dtype=np.float64)
    t = 2.0 * np.cross(q_vec, rays)
    return rays + qw * t + np.cross(q_vec, t)


def generate_target_rays(
    *,
    target_model: int,
    dst_h: int,
    dst_w: int,
    num_views: int = 1,
    fov_deg: float = 90.0,
    sphere_dist: float = 0.5,
    unified_preset: str | None = None,
    endpoint_knots: bool = False,
    aspect_override: float | None = None,
) -> np.ndarray:
    """Generate unit 3D camera rays of shape `(num_views, dst_h, dst_w, 3)` for a target projection."""
    import numpy as np

    if unified_preset is not None:
        if unified_preset not in UNIFIED_SPHERE_PRESETS:
            raise ValueError(f"Unknown unified_preset {unified_preset!r}; valid: {sorted(UNIFIED_SPHERE_PRESETS)}")
        sphere_dist, fov_deg = UNIFIED_SPHERE_PRESETS[unified_preset]

    if endpoint_knots and dst_h > 1 and dst_w > 1:
        ys = np.linspace(0.0, 1.0, dst_h, dtype=np.float64)
        xs = np.linspace(0.0, 1.0, dst_w, dtype=np.float64)
    else:
        ys = (np.arange(dst_h, dtype=np.float64) + 0.5) / float(dst_h)
        xs = (np.arange(dst_w, dtype=np.float64) + 0.5) / float(dst_w)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    aspect = float(aspect_override) if aspect_override is not None else (float(dst_w) / float(dst_h))

    if target_model == PANO_TGT_ERP:
        lon = (grid_x * 2.0 - 1.0) * math.pi
        lat = (0.5 - grid_y) * math.pi
        cos_lat = np.cos(lat)
        rays = np.stack([cos_lat * np.sin(lon), np.sin(lat), cos_lat * np.cos(lon)], axis=-1)
        return rays[None, ...]

    if target_model == PANO_TGT_PINHOLE:
        tan_half = math.tan(math.radians(fov_deg) * 0.5)
        xc = (grid_x * 2.0 - 1.0) * tan_half * aspect
        yc = (1.0 - grid_y * 2.0) * tan_half
        zc = np.ones_like(xc)
        base = np.stack([xc, yc, zc], axis=-1)
        base /= np.linalg.norm(base, axis=-1, keepdims=True)
        views = []
        for v_idx in range(num_views):
            yaw = (2.0 * math.pi * v_idx) / float(max(1, num_views))
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx = cy * base[..., 0] + sy * base[..., 2]
            ry = base[..., 1]
            rz = -sy * base[..., 0] + cy * base[..., 2]
            views.append(np.stack([rx, ry, rz], axis=-1))
        return np.stack(views, axis=0)

    if target_model == PANO_TGT_UNIFIED_SPHERE:
        tan_half = math.tan(math.radians(fov_deg) * 0.5)
        mx = (grid_x * 2.0 - 1.0) * tan_half * aspect
        my = (1.0 - grid_y * 2.0) * tan_half
        r2 = mx * mx + my * my
        xi = float(sphere_dist)
        disc = np.maximum(0.0, 1.0 + (1.0 - xi * xi) * r2)
        eta = (xi + np.sqrt(disc)) / (1.0 + r2)
        rx = eta * mx
        ry = eta * my
        rz = eta - xi
        rays = np.stack([rx, ry, rz], axis=-1)
        rays /= np.maximum(1e-12, np.linalg.norm(rays, axis=-1, keepdims=True))
        return rays[None, ...]

    raise ValueError(f"Unsupported parametric ray target_model={target_model} (use evaluate_coarse_mesh_16x16 for mode 3)")


def project_rays_through_lens(
    rays: np.ndarray,
    *,
    lens_model: int,
    src_h: int,
    src_w: int,
    params: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-project 3D unit rays `(..., 3)` onto source `(u, v)` pixel coordinates."""
    import numpy as np

    p = dict(params or {})
    fx = float(p.get("fx", 0.48 * min(src_w, src_h)))
    fy = float(p.get("fy", fx))
    cx = float(p.get("cx", (src_w - 1) * 0.5))
    cy = float(p.get("cy", (src_h - 1) * 0.5))

    x = rays[..., 0]
    y = rays[..., 1]
    z = rays[..., 2]

    if lens_model == PANO_LENS_ERP:
        lon = np.arctan2(x, z)
        lat = np.arcsin(np.clip(y, -1.0, 1.0))
        u = ((lon / (2.0 * math.pi)) + 0.5) * float(src_w) - 0.5
        v = (0.5 - (lat / math.pi)) * float(src_h) - 0.5
        return u, v

    if lens_model == PANO_LENS_EQUIDISTANT:
        r_xy = np.hypot(x, y)
        theta = np.arctan2(r_xy, z)
        t2 = theta * theta
        k1, k2, k3, k4 = (float(p.get(k, 0.0)) for k in ("k1", "k2", "k3", "k4"))
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2 + k3 * (t2 ** 3) + k4 * (t2 ** 4))
        scale = np.where(r_xy > 1e-9, theta_d / np.maximum(r_xy, 1e-9), 1.0)
        u = fx * (x * scale) + cx
        v = fy * (-y * scale) + cy
        return u, v

    if lens_model == PANO_LENS_MEI:
        xi = float(p.get("xi", 0.9))
        denom = np.maximum(1e-6, z + xi * np.linalg.norm(rays, axis=-1))
        xn, yn = x / denom, -y / denom
        r2 = xn * xn + yn * yn
        k1, k2 = float(p.get("k1", 0.0)), float(p.get("k2", 0.0))
        p1, p2 = float(p.get("p1", 0.0)), float(p.get("p2", 0.0))
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        return fx * xd + cx, fy * yd + cy

    if lens_model == PANO_LENS_PINHOLE_RADTAN:
        denom = np.maximum(1e-6, z)
        xn, yn = x / denom, -y / denom
        r2 = xn * xn + yn * yn
        k1, k2, k3 = float(p.get("k1", 0.0)), float(p.get("k2", 0.0)), float(p.get("k3", 0.0))
        p1, p2 = float(p.get("p1", 0.0)), float(p.get("p2", 0.0))
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * (r2 ** 3)
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        return fx * xd + cx, fy * yd + cy

    if lens_model == PANO_LENS_OMNI_RADTAN_PRO:
        # Full 13-parameter Mei (xi) + 4th-order radial (k1..k4) + tangential (p1,p2) + thin-prism (s1,s2)
        xi = float(p.get("xi", 0.95))
        denom = np.maximum(1e-6, z + xi * np.linalg.norm(rays, axis=-1))
        xn, yn = x / denom, -y / denom
        r2 = xn * xn + yn * yn
        r4 = r2 * r2
        k1, k2, k3, k4 = (float(p.get(k, 0.0)) for k in ("k1", "k2", "k3", "k4"))
        p1, p2 = float(p.get("p1", 0.0)), float(p.get("p2", 0.0))
        s1, s2 = float(p.get("s1", 0.0)), float(p.get("s2", 0.0))
        rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r2 * r4 + k4 * r4 * r4
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn) + s1 * r2
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn + s2 * r2
        return fx * xd + cx, fy * yd + cy

    raise ValueError(
        f"Lens model {lens_model} is not hardened in Phase-1 parametric RTL; "
        "lower custom/DoubleSphere models via lower_custom_lens_to_coarse_mesh_16x16(...)"
    )


# ===========================================================================
# 3. Model Extensibility Registry (`DoubleSphere` -> `16x16` Coarse Mesh)
# ===========================================================================
def register_custom_lens_model(name: str, fn: CustomLensProjectFn) -> None:
    """Register a custom / post-silicon camera lens model for `16x16` Coarse Control-Mesh lowering."""
    _CUSTOM_LENS_REGISTRY[name] = fn


def _project_double_sphere(
    rays: np.ndarray,
    src_h: int,
    src_w: int,
    params: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Clean-room Double-Sphere camera projection (Usenko et al.) lowered via `PANO_TGT_COARSE_MESH`."""
    import numpy as np

    xi = float(params.get("xi", -0.18))
    alpha = float(params.get("alpha", 0.58))
    fx = float(params.get("fx", 0.45 * min(src_w, src_h)))
    fy = float(params.get("fy", fx))
    cx = float(params.get("cx", (src_w - 1) * 0.5))
    cy = float(params.get("cy", (src_h - 1) * 0.5))

    x, y, z = rays[..., 0], -rays[..., 1], rays[..., 2]
    d1 = np.sqrt(x * x + y * y + z * z)
    z_xi = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + z_xi * z_xi)
    denom = np.maximum(1e-6, alpha * d2 + (1.0 - alpha) * z_xi)
    return fx * (x / denom) + cx, fy * (y / denom) + cy


register_custom_lens_model("double_sphere", _project_double_sphere)


def lower_custom_lens_to_coarse_mesh_16x16(
    lens_name: str,
    *,
    src_h: int,
    src_w: int,
    dst_h: int | None = None,
    dst_w: int | None = None,
    target_model: int = PANO_TGT_PINHOLE,
    fov_deg: float = 110.0,
    imu_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    lens_params: dict[str, float] | None = None,
) -> tuple[bytes, np.ndarray]:
    """Compile any registered custom lens (e.g. `'double_sphere'`) into a 2048B `16x16` `Q16.8` control mesh.

    Control knots span the canonical normalized domain `i / 15` (`[-1, +1]`), matching
    `evaluate_coarse_mesh_16x16` and RTL `PP_RAY_SETUP -> PP_MESH_WAIT` (`((x + 0.5)/W)*15`).
    """
    import numpy as np

    if lens_name not in _CUSTOM_LENS_REGISTRY:
        raise KeyError(f"Unregistered custom lens {lens_name!r}; registered: {sorted(_CUSTOM_LENS_REGISTRY)}")
    aspect_ov = (float(dst_w) / float(dst_h)) if (dst_h is not None and dst_w is not None) else None
    rays_16 = generate_target_rays(
        target_model=target_model,
        dst_h=16,
        dst_w=16,
        num_views=1,
        fov_deg=fov_deg,
        endpoint_knots=True,
        aspect_override=aspect_ov,
    )[0]
    rays_16 = rotate_rays_by_quaternion(rays_16, imu_quat_wxyz)
    u16, v16 = _CUSTOM_LENS_REGISTRY[lens_name](rays_16, src_h, src_w, dict(lens_params or {}))
    mesh_uv = np.stack([u16, v16], axis=-1).astype(np.float64)

    u_q = np.clip(np.round(u16 * 256.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
    v_q = np.clip(np.round(v16 * 256.0), -(1 << 30), (1 << 30) - 1).astype("<i4")
    interleaved = np.stack([u_q, v_q], axis=-1)
    blob = interleaved.tobytes()
    assert len(blob) == 2048
    return blob, mesh_uv


def evaluate_coarse_mesh_16x16(
    mesh_bytes: bytes,
    *,
    dst_h: int,
    dst_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a 2048-byte `16x16` `Q16.8` Coarse Control-Mesh across `(dst_h, dst_w)` pixels."""
    import numpy as np

    if len(mesh_bytes) != 2048:
        raise ValueError(f"Expected 2048-byte 16x16 control mesh, got {len(mesh_bytes)} bytes")
    mesh_q = np.frombuffer(mesh_bytes, dtype="<i4").reshape(16, 16, 2).astype(np.float64) / 256.0

    gy = ((np.arange(dst_h, dtype=np.float64) + 0.5) / float(dst_h)) * 15.0
    gx = ((np.arange(dst_w, dtype=np.float64) + 0.5) / float(dst_w)) * 15.0
    yy, xx = np.meshgrid(gy, gx, indexing="ij")

    ix = np.clip(np.floor(xx).astype(np.int32), 0, 14)
    iy = np.clip(np.floor(yy).astype(np.int32), 0, 14)
    fx = (xx - ix)[..., None]
    fy = (yy - iy)[..., None]

    m00 = mesh_q[iy, ix]
    m10 = mesh_q[iy, ix + 1]
    m01 = mesh_q[iy + 1, ix]
    m11 = mesh_q[iy + 1, ix + 1]
    uv = m00 * (1.0 - fx) * (1.0 - fy) + m10 * fx * (1.0 - fy) + m01 * (1.0 - fx) * fy + m11 * fx * fy
    return uv[..., 0], uv[..., 1]


# ===========================================================================
# 4. End-to-End Hardware-Accurate Panoramic Projection Pipeline Simulator
# ===========================================================================
def simulate_pano_projection_pipeline(
    src_nv12_y: np.ndarray,
    src_nv12_uv: np.ndarray,
    *,
    dst_h: int,
    dst_w: int,
    target_model: int = PANO_TGT_ERP,
    lens_model: int = PANO_LENS_EQUIDISTANT,
    src_fmt: int = PANO_SRC_NV12_BT601,
    onchip_fmt: int = PANO_ONCHIP_RGB8,
    num_views: int = 1,
    dual_eye: bool = False,
    wrap_x: bool = True,
    write_onchip: bool = True,
    write_ddr_nv12: bool = True,
    fov_deg: float = 90.0,
    sphere_dist: float = 0.5,
    unified_preset: str | None = None,
    imu_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    lens_params: dict[str, float] | None = None,
    coarse_mesh_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Simulate `OP22` (`NV12 -> Phase-Aligned RGB8 Resample -> On-Chip NN + Dual-Plane NV12 DDR`)."""
    import numpy as np

    if src_fmt not in (PANO_SRC_NV12_BT601, PANO_SRC_NV12_BT709):
        raise ValueError(f"OP22 strictly accepts NV12 external input (0 or 1), got {src_fmt}")
    bt709 = src_fmt == PANO_SRC_NV12_BT709
    src_h, src_w = src_nv12_y.shape

    # Step 1: Reconstruct co-sited phase-aligned RGB8 at integer corners
    rgb_src = nv12_to_phase_aligned_rgb8_plane(
        src_nv12_y, src_nv12_uv, bt709=bt709, wrap_x=(wrap_x and lens_model == PANO_LENS_ERP)
    )

    # Step 2: Evaluate target camera rays / coarse control mesh and resample in phase-aligned RGB8
    if target_model == PANO_TGT_COARSE_MESH:
        if coarse_mesh_bytes is None:
            raise ValueError("PANO_TGT_COARSE_MESH requires coarse_mesh_bytes")
        u_map, v_map = evaluate_coarse_mesh_16x16(coarse_mesh_bytes, dst_h=dst_h, dst_w=dst_w)
        rgb_views = sample_rgb8_bilinear_q16(rgb_src, u_map, v_map, wrap_x=wrap_x)[None, ...]
    else:
        rays = generate_target_rays(
            target_model=target_model,
            dst_h=dst_h,
            dst_w=dst_w,
            num_views=num_views,
            fov_deg=fov_deg,
            sphere_dist=sphere_dist,
            unified_preset=unified_preset,
        )
        rays = rotate_rays_by_quaternion(rays, imu_quat_wxyz)

        if dual_eye:
            # Side-by-side dual fisheye in single NV12 frame: left half [0..W/2), right half [W/2..W)
            half_w = src_w // 2
            p_front = dict(lens_params or {})
            p_front.setdefault("cx", (half_w - 1) * 0.5)
            p_front.setdefault("cy", (src_h - 1) * 0.5)
            p_front.setdefault("fx", 0.48 * min(half_w, src_h))
            u_f, v_f = project_rays_through_lens(
                rays, lens_model=lens_model, src_h=src_h, src_w=half_w, params=p_front
            )
            u_f = np.clip(u_f, 0.0, float(half_w - 1))

            rear_rays = np.stack([-rays[..., 0], rays[..., 1], -rays[..., 2]], axis=-1)
            u_r, v_r = project_rays_through_lens(
                rear_rays, lens_model=lens_model, src_h=src_h, src_w=half_w, params=p_front
            )
            u_r = np.clip(u_r, 0.0, float(half_w - 1)) + float(half_w)

            rgb_front = sample_rgb8_bilinear_q16(rgb_src, u_f, v_f, wrap_x=False)
            rgb_rear = sample_rgb8_bilinear_q16(rgb_src, u_r, v_r, wrap_x=False)

            # Equatorial smoothstep seam blend in phase-aligned RGB8 space across |z| <= 0.12
            band = 0.12
            t = np.clip((rays[..., 2] + band) / (2.0 * band), 0.0, 1.0)
            alpha = (t * t * (3.0 - 2.0 * t))[..., None]
            rgb_views = np.clip(
                np.round(alpha * rgb_front.astype(np.float64) + (1.0 - alpha) * rgb_rear.astype(np.float64)),
                0,
                255,
            ).astype(np.uint8)
        else:
            u_map, v_map = project_rays_through_lens(
                rays, lens_model=lens_model, src_h=src_h, src_w=src_w, params=lens_params
            )
            rgb_views = sample_rgb8_bilinear_q16(
                rgb_src, u_map, v_map, wrap_x=(wrap_x and lens_model == PANO_LENS_ERP)
            )

    # Step 3: Branch 1 (On-Chip Shared L2 / Core L1 NN Tensor - exact RTL fixed-point ImageNet contract)
    onchip_tensor: np.ndarray | None = None
    onchip_q88_raw: np.ndarray | None = None
    if write_onchip:
        if onchip_fmt == PANO_ONCHIP_RGB8:
            onchip_tensor = np.transpose(rgb_views, (0, 3, 1, 2)).copy()
        else:
            r_i32 = rgb_views[..., 0].astype(np.int32)
            g_i32 = rgb_views[..., 1].astype(np.int32)
            b_i32 = rgb_views[..., 2].astype(np.int32)
            nr_q88 = (((r_i32 * 2 - 247) * 561) + 128) >> 8
            ng_q88 = (((g_i32 * 2 - 233) * 574) + 128) >> 8
            nb_q88 = (((b_i32 * 2 - 207) * 571) + 128) >> 8
            q88_nchw = np.stack([nr_q88, ng_q88, nb_q88], axis=1).astype(np.int16)
            onchip_q88_raw = q88_nchw
            if onchip_fmt == PANO_ONCHIP_NORM_INT8:
                onchip_tensor = np.clip((q88_nchw.astype(np.int32) + 4) >> 3, -128, 127).astype(np.int8)
            elif onchip_fmt == PANO_ONCHIP_NORM_Q88:
                onchip_tensor = (q88_nchw.astype(np.float32) / 256.0).astype(np.float32)
            else:
                raise ValueError(f"Unsupported onchip_fmt {onchip_fmt}")

    # Step 4: Branch 2 (40-bit LPDDR Dual-Plane NV12 Writeback using 4-sample 2x2 box chroma average)
    ddr_y_list = []
    ddr_uv_list = []
    ddr_blobs = []
    if write_ddr_nv12:
        for v_i in range(rgb_views.shape[0]):
            yv, uvv = rgb8_to_nv12(rgb_views[v_i], bt709=bt709, subsample_mode="box2x2")
            ddr_y_list.append(yv)
            ddr_uv_list.append(uvv)
            ddr_blobs.append(pack_nv12_dual_plane(yv, uvv))
    nv12_blob = b"".join(ddr_blobs)
    crc32_sig = compute_pano_macro_tile_rgb8_crc32(rgb_views)
    ddr_nv12_crc32 = zlib.crc32(nv12_blob) & 0xFFFFFFFF

    return {
        "phase_aligned_rgb8_views": rgb_views,
        "onchip_tensor": onchip_tensor,
        "onchip_q88_int16": onchip_q88_raw,
        "ddr_nv12_y_views": ddr_y_list,
        "ddr_nv12_uv_views": ddr_uv_list,
        "ddr_nv12_bytes": nv12_blob,
        "ddr_nv12_crc32": ddr_nv12_crc32,
        "out_crc32_sig": crc32_sig,
    }


def conv3x3_circular_wrap_x(
    feat_nchw: np.ndarray,
    weight_oihw: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Reference `3x3` convolution with periodic horizontal (`X`) wrap and vertical (`Y`) clamp (`OP19 wrap_x`)."""
    import numpy as np

    x = np.asarray(feat_nchw, dtype=np.float64)
    w = np.asarray(weight_oihw, dtype=np.float64)
    if x.ndim != 4 or w.shape[2:] != (3, 3):
        raise ValueError(f"Expected NCHW input and (Co, Ci, 3, 3) weight, got {x.shape} and {w.shape}")
    # Periodic horizontal longitude wrap across +/-180 deg ERP seam + vertical clamp at poles
    x_wx = np.concatenate([x[:, :, :, -1:], x, x[:, :, :, :1]], axis=3)
    x_pad = np.concatenate([x_wx[:, :, :1, :], x_wx, x_wx[:, :, -1:, :]], axis=2)

    n, _, h, width = x.shape
    co = w.shape[0]
    out = np.zeros((n, co, h, width), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            patch = x_pad[:, :, ky : ky + h, kx : kx + width]
            out += np.einsum("nchw,oc->nohw", patch, w[:, :, ky, kx], optimize=False)
    if bias is not None:
        out += np.asarray(bias, dtype=np.float64).reshape(1, -1, 1, 1)
    return out.astype(np.float32)


# ===========================================================================
# 5. Turnkey Schedule & Post-Silicon Bring-Up Builders
# ===========================================================================
@dataclass(frozen=True)
class Jepa360PanoramicSchedulePlan:
    recipe_name: str
    src_nv12_hw: tuple[int, int]
    erp_hw: tuple[int, int]
    patch_tokens: int
    pano_cfg16: int
    op22_pano_payload: tuple[int, ...]
    op19_circular_unfold_payload: tuple[int, ...]
    flash_attn_plan: dict[str, Any]
    l2_erp_rgb8_bytes: int
    ddr_display_nv12_bytes: int
    l2_fits_without_ddr_spill: bool
    autonomous_graph_plan_bytes: bytes
    umq_pano_sqe_64b_hex: str
    perf_estimate: dict[str, float]


def build_jepa360_panoramic_erp_schedule(
    *,
    src_h: int = 1280,
    src_w: int = 2560,
    erp_h: int = 256,
    erp_w: int = 512,
    dual_eye: bool = True,
    write_ddr_nv12: bool = True,
    hw_profile: str = "asic_n12_700m",
) -> Jepa360PanoramicSchedulePlan:
    """Plan `Rime-360-JEPA` dual-fisheye NV12 -> Phase-Aligned RGB8 ERP -> ViT-S/16 + JEPA Predictor."""
    prof = get_asic_profile(hw_profile)
    tokens = (erp_h // 16) * (erp_w // 16)
    cfg16 = pack_pano_cfg16(
        target_model=PANO_TGT_ERP,
        lens_model=PANO_LENS_OMNI_RADTAN_PRO,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_NORM_INT8,
        dual_eye=dual_eye,
        write_onchip=True,
        write_ddr_nv12=write_ddr_nv12,
        wrap_x=True,
    )
    src_pitch = ((src_w + 63) // 64) * 64
    op22 = encode_op22_dma_pano_project(
        dst_group="X0",
        src_nv12_base_byte=0x0010_0000,
        dst_sram_byte=0x0000_0000,
        dst_nv12_ddr_byte=0x0080_0000 if write_ddr_nv12 else 0,
        src_h=src_h,
        src_w=src_w,
        dst_h=erp_h,
        dst_w=erp_w,
        src_row_pitch=src_pitch,
        target_model=PANO_TGT_ERP,
        lens_model=PANO_LENS_OMNI_RADTAN_PRO,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_NORM_INT8,
        dual_eye=dual_eye,
        write_onchip=True,
        write_ddr_nv12=write_ddr_nv12,
        wrap_x=True,
        mcast_both=True,
    )
    op19_wrap = encode_op19_dma_unfold3x3(
        dst_group="X1",
        feat_base_byte=0x0008_0000,
        dst_sram_byte=0x0000_0000,
        in_h=erp_h // 16,
        in_w=erp_w // 16,
        feat_row_pitch=max(64, ((erp_w // 16) * 16 + 15) & ~15),
        clamp_border=True,
        wrap_x=True,
    )
    fa = build_flash_attention_l1_schedule(
        seq_len=tokens, num_heads=6, head_dim=64, rope_mode="axial_2d", cross_view_frames=1, hw_profile=hw_profile
    )
    dec_jepa_op22 = decode_op22_dma_pano_project(op22)
    l2_erp_bytes = dec_jepa_op22["onchip_out_bytes"]
    nv12_disp_bytes = dec_jepa_op22["nv12_ddr_out_bytes"]

    stages = [
        GraphStageDescriptor(
            core_mask=0x3,
            dma_async_opcode=OP_DMA_PANO_PROJECT,
            dma_mcast_mode=2,
            barrier_after=1,
            pages=2,
            c0_va=0x0000_1000,
            c1_va=0x0010_1000,
            dma_ext_pa=0x0010_0000,
            dma_l1_dst=0x0000_0000,
            dma_len_or_queries=l2_erp_bytes,
        ),
        GraphStageDescriptor(core_mask=0x3, barrier_after=1, pages=3, c0_va=0x0000_3000, c1_va=0x0010_3000),
    ]
    gplan = build_autonomous_graph_plan_bytes(
        job_type=JOB_PANO_VISION,
        prio_class=PRIO_VISION_RT,
        num_stages=12,
        pages_per_stage=2,
        ext_base_pa=0x0010_0000,
        stages=stages,
    )
    sqe = encode_pano_umq_sqe(
        job_tag=0x3601,
        prio_class=PRIO_VISION_RT,
        pano_cfg16=cfg16,
        num_vision_stages=12,
        num_views=1,
        src_nv12_ddr_pa=0x0010_0000,
        src_w=src_w,
        src_h=src_h,
        dst_onchip_sram=0x0000_0000,
        dst_nv12_ddr_pa=0x0080_0000 if write_ddr_nv12 else 0,
        dst_w=erp_w,
        dst_h=erp_h,
        pages_per_stage=2,
    )
    ext_ddr = int((src_h * src_w * 1.5) + nv12_disp_bytes + 24 * 1024 * 1024)
    perf = estimate_roofline_latency_ms(
        prof,
        total_gmacs=11.8,
        int8_ratio=0.75,
        w8a16_ratio=0.25,
        bf16_ratio=0.0,
        ext_ddr_bytes=ext_ddr,
        mac_utilization=0.68,
    )
    return Jepa360PanoramicSchedulePlan(
        recipe_name="jepa360_vits16_erp",
        src_nv12_hw=(src_h, src_w),
        erp_hw=(erp_h, erp_w),
        patch_tokens=tokens,
        pano_cfg16=cfg16,
        op22_pano_payload=op22,
        op19_circular_unfold_payload=op19_wrap,
        flash_attn_plan=fa,
        l2_erp_rgb8_bytes=l2_erp_bytes,
        ddr_display_nv12_bytes=nv12_disp_bytes,
        l2_fits_without_ddr_spill=(l2_erp_bytes + fa["multi_view_kv_bytes"]) <= prof.l2_shared_bytes,
        autonomous_graph_plan_bytes=gplan,
        umq_pano_sqe_64b_hex=sqe.hex(),
        perf_estimate=perf,
    )


@dataclass(frozen=True)
class PanoSurround6ViewSchedulePlan:
    recipe_name: str
    src_erp_nv12_hw: tuple[int, int]
    view_hw: tuple[int, int]
    num_views: int
    pano_cfg16: int
    op22_pano_payload: tuple[int, ...]
    dpt_op2_bf16_flags: int
    l2_all_views_rgb8_bytes: int
    ddr_display_nv12_bytes: int
    l2_fits_without_ddr_spill: bool
    precision_contract: dict[str, Any]
    umq_pano_sqe_64b_hex: str
    perf_estimate: dict[str, float]


def build_pano_surround_6view_schedule(
    *,
    src_h: int = 1920,
    src_w: int = 3840,
    view_h: int = 384,
    view_w: int = 384,
    num_views: int = 6,
    write_ddr_nv12: bool = True,
    hw_profile: str = "asic_n12_700m",
) -> PanoSurround6ViewSchedulePlan:
    """Plan `Rime-reality-view` 3840x1920 NV12 ERP -> 6-View Horizon-Stabilized Pinhole -> VGGT-Mobile 3D."""
    prof = get_asic_profile(hw_profile)
    cfg16 = pack_pano_cfg16(
        target_model=PANO_TGT_PINHOLE,
        lens_model=PANO_LENS_ERP,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_NORM_INT8,
        dual_eye=False,
        write_onchip=True,
        write_ddr_nv12=write_ddr_nv12,
        wrap_x=True,
    )
    # Encode requested `(view_h, view_w)` and derive 32B-aligned 4 B/px Shared L2 footprint directly from decoder
    op22_view = encode_op22_dma_pano_project(
        dst_group="X0",
        src_nv12_base_byte=0x0010_0000,
        dst_sram_byte=0x0000_0000,
        dst_nv12_ddr_byte=0x0100_0000 if write_ddr_nv12 else 0,
        src_h=src_h,
        src_w=src_w,
        dst_h=view_h,
        dst_w=view_w,
        src_row_pitch=src_w,
        target_model=PANO_TGT_PINHOLE,
        lens_model=PANO_LENS_ERP,
        src_fmt=PANO_SRC_NV12_BT709,
        onchip_fmt=PANO_ONCHIP_NORM_INT8,
        write_onchip=True,
        write_ddr_nv12=write_ddr_nv12,
        wrap_x=True,
        num_views=num_views,
        mcast_both=True,
    )
    dec_surround_op22 = decode_op22_dma_pano_project(op22_view)
    assert (dec_surround_op22["dst_h"], dec_surround_op22["dst_w"]) == (view_h, view_w)
    assert dec_surround_op22["num_views"] == num_views
    l2_views_bytes = dec_surround_op22["onchip_out_bytes"]
    ddr_nv12_bytes = dec_surround_op22["nv12_ddr_out_bytes"]
    fa_6v = build_flash_attention_l1_schedule(
        seq_len=(view_h // 16) * (view_w // 16),
        num_heads=6,
        head_dim=64,
        rope_mode="proportional_2d",
        cross_view_frames=num_views,
        hw_profile=hw_profile,
    )
    contract = audit_mixed_precision_contract(
        "vggt_pano_6view", int8_gmacs=150.5, w8a16_gmacs=43.0, bf16_gmacs=21.5, max_bf16_ratio=0.10
    )
    bf16_flags = encode_asic_op2_flags(0, morph_mode=0, precision="bf16", tp2_all_reduce=True)
    sqe = encode_pano_umq_sqe(
        job_tag=0x3606,
        prio_class=PRIO_VISION_RT,
        pano_cfg16=cfg16,
        num_vision_stages=24,
        num_views=num_views,
        src_nv12_ddr_pa=0x0010_0000,
        src_w=src_w,
        src_h=src_h,
        dst_onchip_sram=0x0000_0000,
        dst_nv12_ddr_pa=0x0100_0000 if write_ddr_nv12 else 0,
        dst_w=view_w,
        dst_h=view_h,
        pages_per_stage=3,
    )
    ext_ddr = int((src_h * src_w * 1.5) + ddr_nv12_bytes + 310 * 1024 * 1024)
    perf = estimate_roofline_latency_ms(
        prof,
        total_gmacs=215.0,
        int8_ratio=0.70,
        w8a16_ratio=0.20,
        bf16_ratio=0.10,
        ext_ddr_bytes=ext_ddr,
        mac_utilization=0.71,
    )
    return PanoSurround6ViewSchedulePlan(
        recipe_name="vggt_pano_6view",
        src_erp_nv12_hw=(src_h, src_w),
        view_hw=(view_h, view_w),
        num_views=num_views,
        pano_cfg16=cfg16,
        op22_pano_payload=op22_view,
        dpt_op2_bf16_flags=bf16_flags,
        l2_all_views_rgb8_bytes=l2_views_bytes,
        ddr_display_nv12_bytes=ddr_nv12_bytes,
        l2_fits_without_ddr_spill=(l2_views_bytes <= prof.l2_shared_bytes) and fa_6v["kv_cached_in_4mb_shared_l2"],
        precision_contract=contract,
        umq_pano_sqe_64b_hex=sqe.hex(),
        perf_estimate=perf,
    )


def build_pano_post_silicon_bringup_plan(
    *,
    src_h: int = 64,
    src_w: int = 128,
    dst_h: int = 64,
    dst_w: int = 128,
    target_model: int = PANO_TGT_UNIFIED_SPHERE,
    lens_model: int = PANO_LENS_EQUIDISTANT,
    src_fmt: int = PANO_SRC_NV12_BT601,
    sphere_dist: float = 0.5,
    fov_deg: float = 90.0,
    unified_preset: str | None = None,
    hw_profile: str = "asic_n12_700m",
) -> dict[str, Any]:
    """Build & formally verify a standalone `num_stages=0` Post-Silicon Bring-Up / Display Engine NV12 plan.

    Emits a single-record 64-byte Wire-ABI `OP22` program AND a matching 64-byte User-Mode SQE with
    `write_onchip=False, write_ddr_nv12=True` (zero PE/VPU involvement), embeds a 64-byte calibration
    block carrying the exact `fov_deg` and `sphere_dist`, and proves 100% exact `NV12` output DDR
    coverage via `symmem.verify_binary_program`.
    """
    img = bytearray(0x40000)
    table_off = 0x1000
    cmd_off = 0x2000
    calib_off = 0x3000
    src_off = 0x4000
    out_off = 0x20000

    if unified_preset is not None:
        if unified_preset not in UNIFIED_SPHERE_PRESETS:
            raise ValueError(f"Unknown unified_preset {unified_preset!r}")
        sphere_dist, fov_deg = UNIFIED_SPHERE_PRESETS[unified_preset]
    dist_q14 = max(-32768, min(32767, int(round(float(sphere_dist) * 16384.0))))
    tan_fov_q14 = int(round(math.tan(math.radians(float(fov_deg)) * 0.5) * 16384.0))

    default_xi = 0.75 if lens_model in (PANO_LENS_MEI, PANO_LENS_OMNI_RADTAN_PRO) else 0.0
    cal_blob = pack_pano_calibration_blob(
        {
            "fx": float(src_w) * 0.5,
            "fy": float(src_h) * 0.5,
            "cx": (float(src_w) - 1.0) * 0.5,
            "cy": (float(src_h) - 1.0) * 0.5,
            "xi": default_xi,
        },
        fov_deg=float(fov_deg),
        sphere_dist=float(sphere_dist),
    )
    img[calib_off : calib_off + len(cal_blob)] = cal_blob

    src_row_pitch = max(64, (src_w + 15) & ~15)
    nv12_out_bytes = (dst_h * dst_w * 3) // 2
    nv12_alloc_bytes = (nv12_out_bytes + 15) & ~15
    cfg16 = pack_pano_cfg16(
        target_model=target_model,
        lens_model=lens_model,
        src_fmt=src_fmt,
        onchip_fmt=PANO_ONCHIP_RGB8,
        write_onchip=False,
        write_ddr_nv12=True,
        wrap_x=True,
    )
    p22 = encode_op22_dma_pano_project(
        dst_group="W0",
        src_nv12_base_byte=src_off,
        dst_sram_byte=0,
        dst_nv12_ddr_byte=out_off,
        src_h=src_h,
        src_w=src_w,
        dst_h=dst_h,
        dst_w=dst_w,
        src_row_pitch=src_row_pitch,
        calib_or_mesh_ddr_byte=calib_off,
        target_model=target_model,
        lens_model=lens_model,
        src_fmt=src_fmt,
        onchip_fmt=PANO_ONCHIP_RGB8,
        write_onchip=False,
        write_ddr_nv12=True,
        wrap_x=True,
        sphere_dist_q14=dist_q14,
    )
    # Single DMA record (engine=2, rg=0, wg=0 because write_onchip=False)
    struct.pack_into("<4I", img, table_off, 0x4E315047, 2, cmd_off, 1)
    struct.pack_into("<4H", img, table_off + 16, 0, 0, 1, 0)
    ctl0 = 2 << 56
    struct.pack_into("<Q14I", img, cmd_off, ctl0, *p22)

    task = {
        "hw_profile": hw_profile,
        "table": table_off,
        "pages": 1,
        "records": 1,
        "output": out_off,
        "output_bytes": nv12_out_bytes,
    }
    symmem_rep = verify_binary_program(bytes(img), task)
    sqe = encode_pano_umq_sqe(
        job_tag=0xB100,
        prio_class=PRIO_VISION_RT,
        pano_cfg16=cfg16,
        num_vision_stages=0,
        num_views=1,
        src_nv12_ddr_pa=src_off,
        src_w=src_w,
        src_h=src_h,
        dst_onchip_sram=0,
        dst_nv12_ddr_pa=out_off,
        dst_w=dst_w,
        dst_h=dst_h,
        pages_per_stage=0,
        sphere_dist_q14=dist_q14,
        calib_or_mesh_ddr_pa=calib_off,
        src_nv12_pitch=src_row_pitch,
    )
    return {
        "image_bytes": bytes(img),
        "task": task,
        "symmem_report": symmem_rep,
        "pano_cfg16_hex": hex(cfg16),
        "calib_ddr_byte": calib_off,
        "sphere_dist_q14": dist_q14,
        "fov_deg": float(fov_deg),
        "fov_tan_half_q14": tan_fov_q14,
        "nv12_out_bytes": nv12_out_bytes,
        "nv12_alloc_bytes": nv12_alloc_bytes,
        "nv12_output_ddr_bytes": nv12_out_bytes,
        "umq_bringup_sqe_64b_hex": sqe.hex(),
    }
