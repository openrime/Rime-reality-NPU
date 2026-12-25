"""Numerical Quantization Simulators & Domain-Specific Accuracy Metrics for RR-NPU.

Simulates the hardware arithmetic formats of Rime-reality-NPU (`rtl/pe/opennpu_pe_core_1024.sv`
and `rtl/vpu/opennpu_vpu_sfu8_bram.sv`):
  - `INT8` (`W8A8` per-channel symmetric weight + per-tensor/per-token activation)
  - `W8A16` (`0.5x` rate: INT8 per-channel weight x INT16 / BF16 high-dynamic-range activation)
  - `W4-g32` (`1.0x` rate: group-size-32 symmetric 4-bit weight + BF16 group scale)
  - `BF16` (`0.25x` rate: IEEE bfloat16 x bfloat16 -> FP32 accumulation)
"""
from __future__ import annotations

from typing import Any
import numpy as np


def fake_quant_bf16(x: np.ndarray) -> np.ndarray:
    """Truncate/round IEEE FP32 mantissa to bfloat16 (7-bit mantissa) in FP32 container."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32)


def fake_quant_int8_per_channel(w: np.ndarray, axis: int = 0) -> np.ndarray:
    """Per-output-channel symmetric INT8 weight quantization."""
    arr = np.asarray(w, dtype=np.float32)
    reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
    amax = np.maximum(np.max(np.abs(arr), axis=reduce_axes, keepdims=True), 1e-8)
    scale = amax / 127.0
    q = np.clip(np.round(arr / scale), -127, 127)
    return (q * scale).astype(np.float32)


def fake_quant_int8_tensor(x: np.ndarray) -> np.ndarray:
    """Per-tensor symmetric INT8 activation quantization."""
    arr = np.asarray(x, dtype=np.float32)
    amax = max(float(np.max(np.abs(arr))), 1e-8)
    scale = amax / 127.0
    return (np.clip(np.round(arr / scale), -127, 127) * scale).astype(np.float32)


def fake_quant_int16_tensor(x: np.ndarray) -> np.ndarray:
    """High-dynamic-range 16-bit activation quantization for `W8A16` outlier/geometry layers."""
    arr = np.asarray(x, dtype=np.float32)
    amax = max(float(np.max(np.abs(arr))), 1e-8)
    scale = amax / 32767.0
    return (np.clip(np.round(arr / scale), -32767, 32767) * scale).astype(np.float32)


def fake_quant_w4_g32(w: np.ndarray) -> np.ndarray:
    """Group-32 symmetric 4-bit weight quantization with BF16 group scale (`1x64x16K` PE mode)."""
    arr = np.asarray(w, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    pad = (-flat.size) % 32
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, 32)
    amax = np.maximum(np.max(np.abs(groups), axis=1, keepdims=True), 1e-8)
    scale_bf16 = fake_quant_bf16(amax / 7.0)
    q = np.clip(np.round(groups / np.maximum(scale_bf16, 1e-8)), -8, 7)
    deq = (q * scale_bf16).reshape(-1)[: arr.size]
    return deq.reshape(orig_shape).astype(np.float32)


def simulate_linear_or_matmul(
    x: np.ndarray,
    w: np.ndarray,
    *,
    mode: str = "int8",
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(y_fp32_ref, y_hw_quant)` for `x @ w.T` under RR-NPU precision modes."""
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)
    y_ref = x_f @ w_f.T

    if mode == "int8":
        y_q = fake_quant_int8_tensor(x_f) @ fake_quant_int8_per_channel(w_f, axis=0).T
    elif mode == "w8a16":
        y_q = fake_quant_int16_tensor(x_f) @ fake_quant_int8_per_channel(w_f, axis=0).T
    elif mode == "w4_g32":
        y_q = fake_quant_bf16(x_f) @ fake_quant_w4_g32(w_f).T
    elif mode == "bf16":
        y_q = fake_quant_bf16(x_f) @ fake_quant_bf16(w_f).T
    else:
        raise ValueError(f"Unsupported precision simulation mode: {mode!r}")
    return y_ref, y_q.astype(np.float32)


def cosine_similarity(ref: np.ndarray, pred: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(pred, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 1.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def sqnr_db(ref: np.ndarray, pred: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64)
    err = a - np.asarray(pred, dtype=np.float64)
    sig_pwr = float(np.mean(a * a))
    err_pwr = max(float(np.mean(err * err)), 1e-15)
    return round(10.0 * float(np.log10(max(sig_pwr, 1e-15) / err_pwr)), 2)


def optical_flow_epe(flow_ref_hw2: np.ndarray, flow_pred_hw2: np.ndarray) -> float:
    """End-Point Error (EPE in pixels) for 2D optical flow fields `(..., 2)`."""
    diff = np.asarray(flow_ref_hw2, dtype=np.float64) - np.asarray(flow_pred_hw2, dtype=np.float64)
    epe = np.sqrt(np.sum(diff * diff, axis=-1))
    return round(float(np.mean(epe)), 5)


def depth_abs_rel(depth_ref: np.ndarray, depth_pred: np.ndarray) -> float:
    """Absolute Relative Error (`|d_ref - d_pred| / d_ref`) for continuous depth estimation."""
    ref = np.maximum(np.asarray(depth_ref, dtype=np.float64), 1e-3)
    pred = np.asarray(depth_pred, dtype=np.float64)
    return round(float(np.mean(np.abs(ref - pred) / ref)), 5)


def logits_topk_and_kl(logits_ref: np.ndarray, logits_pred: np.ndarray) -> dict[str, float]:
    """Compute Top-1 token agreement and Softmax KL divergence for VLM/LLM decode."""
    r = np.asarray(logits_ref, dtype=np.float64)
    q = np.asarray(logits_pred, dtype=np.float64)
    r_shift = r - np.max(r, axis=-1, keepdims=True)
    q_shift = q - np.max(q, axis=-1, keepdims=True)
    p_r = np.exp(r_shift) / np.sum(np.exp(r_shift), axis=-1, keepdims=True)
    p_q = np.exp(q_shift) / np.sum(np.exp(q_shift), axis=-1, keepdims=True)
    kl = float(np.mean(np.sum(p_r * (np.log(np.maximum(p_r, 1e-12)) - np.log(np.maximum(p_q, 1e-12))), axis=-1)))
    top1_match = float(np.mean(np.argmax(r, axis=-1) == np.argmax(q, axis=-1)))
    return {"top1_agreement": round(top1_match, 4), "kl_divergence": round(kl, 6)}


def summarize_tensor_fidelity(ref: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    diff = np.abs(np.asarray(ref, dtype=np.float64) - np.asarray(pred, dtype=np.float64))
    return {
        "cosine": round(cosine_similarity(ref, pred), 6),
        "sqnr_db": sqnr_db(ref, pred),
        "max_abs_err": round(float(np.max(diff)), 6),
        "mean_abs_err": round(float(np.mean(diff)), 6),
    }
