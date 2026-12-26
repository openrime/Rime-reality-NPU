"""Public recipe API. All model and ML-library imports are lazy."""
from __future__ import annotations

from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import re
import os
from urllib.parse import urlsplit

_CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))
_IMAGE = ContextVar("calibration_image", default=None)
_VISAGE = {
    "reference/RESULT.json": "db868897e2067d3f1b907abeb087a4ee09ac62ce826ddd036e0b988f5185a6c5",
    "reference/INPUT.json": "915e01674067a16d98de16ac8f7ee2c381660a5a3a32547255af7a471a990b4c",
    "reference/TRAJECTORY.npz": "d65a5db190484703c8027eca3a883e26d9f74a2484df5e212f84e360434386dd",
    "visage_image-1.0.1-py3-none-any.whl": "f2c02a5ffee4f1625593326e4889d13d7e0a579f5ca7c570237df75925a5e1db",
}
_DOG_SHA256 = "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def names():
    return list(_CATALOG)


def plan(name):
    """Describe one build without accessing model weights, ML frameworks or the network."""
    from copy import deepcopy

    if name not in _CATALOG:
        raise ValueError("Unknown recipe. Run opennpu list-recipes")
    row = deepcopy(_CATALOG[name])
    vision = row["family"] in ("vision_audio", "vision_perception")
    llm = row["family"] == "llm_vlm_ssm"
    default_prec = row.get("precision_policy") or ("BF16 + W4-g32 on selected projections" if llm else "BF16")
    row.update(
        host_requires=["numpy", "torch", "transformers", "safetensors", "Pillow"],
        hf_requires=["huggingface_hub"] if name != "visage_image" else [],
        precision=default_prec,
        download_note="weight_bytes excludes tokenizer/config metadata and local calibration assets",
        input_directory="HF snapshot with config and applicable tokenizer/image processor files",
        provenance="12nm/6nm 2x1024 MAC ASIC target plan & OpenNPU Wire-ABI verified schedule.",
        tiny="Deterministic zero-weight architectural fragment for compiler + symmem verification",
    )
    if name in ("raft_small", "raft_large"):
        from ..lowering.perception_vlm_asic import build_raft_tiled_correlation_and_gru_schedule
        rplan = build_raft_tiled_correlation_and_gru_schedule(variant=name)
        row["asic_schedule_template"] = {
            "l2_tiled_corr_bytes": rplan.tiled_l2_corr_bytes,
            "num_corr_tiles": rplan.num_corr_tiles,
            "l2_fits_without_ddr_spill": rplan.l2_fits_without_ddr_spill,
            "gru_iters": rplan.gru_iters,
            "cmdq_loop_descriptors": len(rplan.cmdq_loop_stream_hex),
        }
    elif name in ("dinov3_vits16", "dinov3_vitb16", "vggt_mobile"):
        from ..lowering.perception_vlm_asic import audit_mixed_precision_contract, build_flash_attention_l1_schedule
        row["asic_schedule_template"] = build_flash_attention_l1_schedule(
            seq_len=576 if name == "vggt_mobile" else 196,
            num_heads=12 if name != "dinov3_vits16" else 6,
            cross_view_frames=4 if name == "vggt_mobile" else 1,
        )
        if name == "vggt_mobile":
            row["precision_contract_audit"] = audit_mixed_precision_contract(
                "vggt_mobile", int8_gmacs=24.5, w8a16_gmacs=7.0, bf16_gmacs=3.5, max_bf16_ratio=0.10
            )
    elif name in ("gemma_1p5b_w4", "gemma4_e2b_w4", "gemma_4b_w4"):
        from ..lowering.perception_vlm_asic import build_gemma_vlm_decode_schedule
        vmap = {"gemma_1p5b_w4": "gemma_1p5b", "gemma4_e2b_w4": "gemma4_e2b", "gemma_4b_w4": "gemma4_4b"}
        row["asic_schedule_template"] = build_gemma_vlm_decode_schedule(variant=vmap[name])
    elif name == "jepa360_vits16_erp":
        from ..lowering.panoramic_asic import build_jepa360_panoramic_erp_schedule
        jplan = build_jepa360_panoramic_erp_schedule()
        row["asic_schedule_template"] = {
            "src_nv12_hw": jplan.src_nv12_hw,
            "erp_hw": jplan.erp_hw,
            "patch_tokens": jplan.patch_tokens,
            "pano_cfg16_hex": hex(jplan.pano_cfg16),
            "l2_erp_rgb8_bytes": jplan.l2_erp_rgb8_bytes,
            "ddr_display_nv12_bytes": jplan.ddr_display_nv12_bytes,
            "l2_fits_without_ddr_spill": jplan.l2_fits_without_ddr_spill,
        }
    elif name == "vggt_pano_6view":
        from ..lowering.panoramic_asic import build_pano_surround_6view_schedule
        pplan = build_pano_surround_6view_schedule()
        row["asic_schedule_template"] = {
            "src_erp_nv12_hw": pplan.src_erp_nv12_hw,
            "view_hw": pplan.view_hw,
            "num_views": pplan.num_views,
            "pano_cfg16_hex": hex(pplan.pano_cfg16),
            "l2_all_views_rgb8_bytes": pplan.l2_all_views_rgb8_bytes,
            "ddr_display_nv12_bytes": pplan.ddr_display_nv12_bytes,
            "l2_fits_without_ddr_spill": pplan.l2_fits_without_ddr_spill,
        }
        row["precision_contract_audit"] = pplan.precision_contract
    if name in ("resnet18", "resnet50", "mobilenetv2"):
        row["tiny"] = "BF16 synthetic residual CNN block, no checkpoint or hardware measurement"
    if (vision and name != "whisper_tiny") or name == "smolvlm2_256m":
        row["calibration"] = {
            "optional": "Set OPENNPU_SAMPLE_IMAGE or place sample.jpg in the checkpoint folder. Otherwise use a generated color ramp.",
            "original_image_sha256": _DOG_SHA256,
        }
    if name == "mobilenetv2":
        row["calibration"]["warning"] = ("Stride-2 padding differs from upstream. Top-1 agreement is required. "
                                         "Supply the original sample image. The generated ramp fails this check.")
    if name == "whisper_tiny":
        row["calibration"] = "Seeded synthetic spectrogram and a fixed English decoder prefix"
    if llm:
        row["scope"] = "Fixed inputs and a reference-selected top-256 vocabulary subset for validation"
    if name == "visage_image":
        row["input_directory"] = "Local only. Put each model in its model_id subdirectory."
        row["extra_files_sha256"] = dict(_VISAGE)
    return row


def sample_image():
    import numpy as np
    from PIL import Image

    if _IMAGE.get() is not None:
        with Image.open(_IMAGE.get()) as im:
            return im.convert("RGB")
    y, x = np.indices((256, 256), dtype=np.uint8)
    return Image.fromarray(np.stack((x, y, x ^ y), axis=-1))


def _resolve_weights(row, weights_dir, hf_repo, hf_endpoint):
    if bool(weights_dir) == bool(hf_repo):
        raise ValueError("Select exactly one of --weights-dir or --hf-repo, or use a tiny fragment")
    multi = row["name"] == "visage_image"
    if hf_repo:
        if multi:
            raise ValueError("Visage needs three checkpoints, wheel and reference data. Use --weights-dir")
        # Restrict downloads to the inventory and inert config/tokenizer assets.
        # Mirror repositories must expose the same revision and weight hashes.
        if hf_endpoint:
            url = urlsplit(hf_endpoint)
            if (url.scheme != "https" or not url.hostname or url.username is not None
                    or url.password is not None or url.fragment or url.query):
                raise ValueError("Use an HTTPS HF endpoint without credentials, query or fragment")
        from huggingface_hub import snapshot_download
        revision = row["weights"][0]["revision"]
        root = Path(snapshot_download(
            repo_id=hf_repo, endpoint=hf_endpoint, token=False, max_workers=1,
            revision=revision if re.fullmatch("[0-9a-f]{40}", revision) else "main",
            allow_patterns=[w["weight_file"] for w in row["weights"]] + [
                "*.json", "merges.txt", "vocab.txt", "tokenizer.model", "*.spm"],
        ))
    else:
        root = Path(weights_dir).expanduser().resolve()
        if not multi and (root / row["weights"][0]["model_id"]).is_dir():
            root = root / row["weights"][0]["model_id"]
    for f in row["weights"]:
        base = root / f["model_id"] if multi else root
        path = base / f["weight_file"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {f['model_id']}/{path.name}. Check opennpu compile --recipe {row['name']} --dry-run")
        if path.stat().st_size != f["bytes"] or digest(path) != f["sha256"]:
            raise ValueError(f"Weight mismatch for {f['model_id']}/{path.name}")
    for rel, sha in row.get("extra_files_sha256", {}).items():
        if not (root / rel).is_file() or digest(root / rel) != sha:
            raise ValueError(f"Missing or mismatched Visage dependency {rel}")
    return root


def build(name, weights_dir=None, hf_repo=None, hf_endpoint=None, tiny=False, work_dir=None):
    """Return a custom ONNX compile request, or a directory containing a compiled WholeNet bundle."""
    row = plan(name)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if tiny:
        if weights_dir or hf_repo:
            raise ValueError("Tiny mode never consumes weights. Omit --hf-repo and --weights-dir")
        from .tiny import export
        return export(name, work)

    root = _resolve_weights(row, weights_dir, hf_repo, hf_endpoint)
    from .whole import emit
    target = work / "whole_bundle"
    sample = root / "sample.jpg"
    if isinstance(row.get("calibration"), dict) and os.getenv("OPENNPU_SAMPLE_IMAGE"):
        sample = Path(os.environ["OPENNPU_SAMPLE_IMAGE"])
        if not sample.is_file():
            raise ValueError("OPENNPU_SAMPLE_IMAGE does not name a readable file")
    token = _IMAGE.set(sample if sample.is_file() else None)
    try:
        emit(row, root, target)
    finally:
        _IMAGE.reset(token)
    return {"wholenet": str(target)}


def verify(root):
    from .whole import verify_bundle
    return verify_bundle(Path(root))
