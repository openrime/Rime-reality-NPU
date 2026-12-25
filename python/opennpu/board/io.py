"""OpenNPU host and ZCU102 adapters. Pillow is imported only for images."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .io_decode import decode


def _digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def persist(path, payload):
    """Commit data first and then the parent directory entry."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def _bilinear_resample(image_mod):
    resampling = getattr(image_mod, "Resampling", None)
    return resampling.BILINEAR if resampling is not None else image_mod.BILINEAR


def preprocess_image(path, size=224, resize=256, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Return an RGB float32 [1,3,S,S] center crop, with EXIF rotation applied."""
    from PIL import Image, ImageOps

    if not 1 <= size <= resize <= 4096 or not np.isfinite([mean, std]).all() or min(std) <= 0:
        raise ValueError("need 1 <= size <= resize <= 4096 and finite normalization with positive std")
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
        # Resize the shorter side, then center crop. Crop during resizing to avoid huge panoramas.
        w, h = image.size
        extent = min(w, h) * size / resize
        box = ((w - extent) / 2, (h - extent) / 2, (w + extent) / 2, (h + extent) / 2)
        image = image.resize((size, size), _bilinear_resample(Image), box=box)
        x = np.asarray(image, dtype=np.float32) / 255
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def top5(logits, labels=None):
    """A single sample of logits. Class names are opt-in for custom models."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim < 1 or logits.size != logits.shape[-1] or not logits.size or not np.isfinite(logits).all():
        raise ValueError("expected finite logits with a single nonempty class vector")
    logits = logits.ravel()
    names = {}
    if labels:
        path = Path(__file__).with_name("labels.json") if labels == "imagenet" else Path(labels)
        entries = json.loads(path.read_text(encoding="utf-8"))
        if labels == "imagenet":
            if logits.size == 1001:
                entries = ["background", *entries]
            if logits.size != len(entries):
                raise ValueError("ImageNet labels require 1000 or 1001 logits")
        names = dict(enumerate(entries)) if isinstance(entries, list) else {int(k): v for k, v in entries.items()}
        if any(not isinstance(v, str) or i < 0 or i >= logits.size for i, v in names.items()):
            raise ValueError("labels must map valid class IDs to strings")
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return [dict(id=int(i), label=names.get(i, str(i)), logit=float(logits[i]), probability=float(probs[i]))
            for i in np.argsort(-logits, kind="stable")[:5]]


def save_visage(rgb, path):
    """Use the Visage VAE output contract and flush the PNG to removable storage."""
    from PIL import Image

    rgb = np.asarray(rgb)
    if rgb.shape != (1, 3, 256, 256) or not np.isfinite(rgb).all():
        raise ValueError("expected finite Visage [1,3,256,256] RGB values in the [-1,1] convention")
    pixels = np.clip((rgb[0].transpose(1, 2, 0).astype(np.float32) + 1) * 0.5, 0, 1)
    buf = io.BytesIO()
    Image.fromarray(np.rint(255 * pixels).astype(np.uint8)).save(buf, format="PNG")
    persist(path, buf.getvalue())
    os.sync()
    return dict(png=Path(path).name, sha256=_digest(path), width=256, height=256)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def metrics(receipt):
    """Preserve timing provenance and expose power only for complete live intervals."""
    if receipt.get("passed", receipt.get("ok")) is not True:
        raise ValueError("run did not pass")
    sim = receipt.get("mock") or receipt.get("timing_source") in ("mock_cycles", "rtl_cycles")
    live = not sim and (receipt.get("silicon_qualified") is True or receipt.get("mock") is False)
    power = None
    if live:
        if receipt.get("power_qualified") is True and _positive(receipt.get("avg_power_w")):
            power = receipt["avg_power_w"]
        else:
            samples = receipt.get("steps", [receipt])
            if samples and all(
                s.get("power_degraded") is False and s.get("power_qualified", True) is True
                and s.get("power_rail_count") == 18 and s.get("power_missing_samples") == 0
                and _positive(s.get("power_sample_count")) and _positive(s.get("power_duration_s"))
                and _positive(s.get("energy_mj")) and _positive(s.get("power_w"))
                for s in samples
            ):
                power = sum(s["energy_mj"] for s in samples) / (1000 * sum(s["power_duration_s"] for s in samples))
    return dict(exec_mode=receipt.get("exec_mode"), mock=receipt.get("mock"),
                timing_source=receipt.get("timing_source", "mock_cycles" if sim else "unspecified"),
                latency_ms=receipt.get("total_wall_ms"), hardware_ms=receipt.get("total_hw_ms") if live else None,
                avg_power_w=power, power_qualified=power is not None)


def describe_tensor(path):
    path = Path(path)
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "uifb":
        raise ValueError("expected a numeric tensor in an .npy file")
    return dict(output=path.name, shape=list(data.shape), dtype=str(data.dtype), sha256=_digest(path))


def describe_tokens(ids, tokenizer=None, elapsed_ms=None, prediction=None):
    ids = np.asarray(ids)
    if ids.ndim > 2 or (ids.ndim == 2 and ids.shape[0] != 1) or ids.dtype.kind not in "iu" or not ids.size:
        raise ValueError("expected an integer ID or one nonempty sequence of token IDs")
    values = ids.reshape(-1).tolist()
    if tokenizer:
        text = decode(values, tokenizer)
    elif prediction is not None:
        text = prediction
    else:
        raise ValueError("supply --tokenizer tokenizer.json for this vocabulary")
    if elapsed_ms is not None and not _positive(elapsed_ms):
        raise ValueError("elapsed milliseconds must be finite and positive")
    return dict(text=text, token_ids=values, elapsed_ms=elapsed_ms,
                tokens_per_second=1000 * len(values) / elapsed_ms if elapsed_ms else None,
                throughput_scope="output IDs per elapsed interval, including all work in the interval")
