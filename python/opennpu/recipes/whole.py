"""Compile the explicit WholeNet boundaries and preserve bridge artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import tempfile
import threading

from .registry import plan, digest, _IMAGE

_BUILD = threading.Lock()


def _builders(row):
    if row["family"] == "vision_audio":
        from . import vision_audio as family
        return family, family._MODEL_CACHE
    if row["family"] == "llm_vlm_ssm":
        from . import llm_vlm_ssm as family
        return family, family._CACHE
    from . import visage as family
    return family, family._WORKER_MODELS


def _prefix(row):
    family, key = row["family"], row["model_key"]
    return Path("stages") / family if family == "visage_image" else Path("stages") / family / key


def _emit_stage(module, inputs, names, quant, target):
    from ..bundle import check_stage, dump
    from opennpu import manifest
    from opennpu.frontend.torch import import_torch_module
    from opennpu.lowering.driver import compile_frontend_graph
    from opennpu.verifier.symmem import verify_package_dir

    fg, np_inputs = import_torch_module(module, inputs, input_names=names)
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        path = Path(temp)
        compile_frontend_graph(
            fg, np_inputs, path, hw_profile="opennpu_v1", schedule_mode="s5",
            v9_precision="bf16", weight_quant=quant, shell_hz=139986007, emit_reference=True,
        )
        diag = manifest.read_doc(path / "diagnostics.json")
        task = manifest.read_doc(path / "task.json")
        if not diag["passed"] or diag["host_cpu_fallback_used"]:
            raise RuntimeError("Expected a hardware schedule for " + target.name)
        if set(names) != {i["name"] for i in task["inputs"]}:
            raise ValueError("Unbound stage inputs in " + target.name)
        report = verify_package_dir(path)
        check_stage(path, task, report)
        dump(target / "symmem.json", report)
        for filename in ("image.bin", "task.json", "expected.bin"):
            shutil.copyfile(path / filename, target / filename)


def emit(row, checkpoint, root):
    from ..bundle import dump
    from opennpu import manifest

    family, cache = _builders(row)
    key = row["model_key"]
    root.mkdir()
    base = root / _prefix(row)
    with _BUILD:
        cache.clear()
        family.CHECKPOINT = checkpoint
        try:
            if row["family"] == "visage_image":
                family.prepare_real_sample_inputs_and_bridge(base)
                external = root / "stages/external"
                external.mkdir(parents=True)
                shutil.copyfile(checkpoint / "reference/TRAJECTORY.npz", external / "visage_TRAJECTORY.npz")
                names = family.all_stage_names()
            else:
                if row["family"] == "vision_audio":
                    family.prepare_model_samples(key, base.parent)
                else:
                    family.prepare_model_references(key, base.parent)
                names = family.stage_list_for_model(key)
            if len(set(names)) != row["unique_stages"] or len(names) != row["unique_stages"]:
                raise ValueError("Recipe stage count differs from inventory")
            stages = []
            for name in names:
                if row["family"] == "visage_image":
                    args = family._build_stage_module_and_inputs(name, base)
                else:
                    args = family._build_stage(key, name, base)
                quant = family.weight_quant_for_stage(key, name) if row["family"] == "llm_vlm_ssm" else "bf16"
                target = base / "stages" / name
                _emit_stage(*args, quant=quant, target=target)
                stages.append((target / "task.json").relative_to(root).as_posix())
        finally:
            cache.clear()
            del family.CHECKPOINT

    runner = "visage" if row["family"] == "visage_image" else row["family"]
    doc = dict(schema=manifest.SCHEMA, target="opennpu_v1", model="recipe",
               recipe=row["name"], model_key=key, stages=stages,
               source="torch", tiny=False, weights_sha256=[f["sha256"] for f in row["weights"]],
               bridge_script=f"run_zcu102_{runner}_e2e.py", approved_silicon_profile=False)
    sample = _IMAGE.get()
    if "calibration" in row and isinstance(row["calibration"], dict):
        doc["sample"] = digest(sample) if sample else "generated-xy-xor"
    dump(root / manifest.MANIFEST, doc)
    (root / "SHA256SUMS").write_text("".join(
        f"{manifest.digest(p)}  {rel}\n" for rel, p in manifest.files(root)))
    verify_bundle(root)


def verify_bundle(root):
    """Verify locally compiled stage bytes. No authorization to replace signed model profiles."""
    from ..bundle import check_stage
    from opennpu import manifest
    from opennpu.verifier.symmem import verify_package_dir

    sums = root / "SHA256SUMS"
    if sums.is_symlink() or not sums.is_file():
        raise ValueError("Missing or unsafe recipe checksums")
    actual = dict(manifest.files(root))
    pinned = {}
    for line in sums.read_text().splitlines():
        sha, sep, name = line.partition("  ")
        if not sep or not re.fullmatch("[0-9a-f]{64}", sha) or name in pinned:
            raise ValueError("Malformed recipe checksums")
        pinned[name] = sha
    if set(pinned) != set(actual):
        raise ValueError("Missing or unexpected recipe files")
    for name, p in actual.items():
        if manifest.digest(p) != pinned[name]:
            raise ValueError("Recipe checksum mismatch " + name)
        if p.suffix == ".json":
            manifest.read_doc(p)
    doc = manifest.read_doc(root / manifest.MANIFEST)
    row = plan(doc["recipe"])
    family, _ = _builders(row)
    names = (family.all_stage_names() if row["family"] == "visage_image"
             else family.stage_list_for_model(row["model_key"]))
    expected = [(_prefix(row) / "stages" / n / "task.json").as_posix() for n in names]
    if (doc["schema"] != manifest.SCHEMA or doc["model"] != "recipe" or manifest.normalize_profile(doc["target"]) != manifest.DEFAULT_PROFILE
            or doc["model_key"] != row["model_key"] or doc["approved_silicon_profile"] is not False
            or doc["weights_sha256"] != [f["sha256"] for f in row["weights"]]
            or doc["stages"] != expected or sorted(expected) != sorted(
                n for n in actual if n.endswith("/task.json"))):
        raise ValueError("Recipe identity or stage inventory mismatch")
    base = _prefix(row)
    for ref in row["required_reference_files"]:
        if (base / ref).as_posix() not in pinned:
            raise ValueError("Missing reference " + ref)
    if "bridge_fields" in row:
        import zipfile
        with zipfile.ZipFile(root / base / "bridge_constants.npz") as archive:
            if sorted(archive.namelist()) != sorted(key + ".npy" for key in row["bridge_fields"]):
                raise ValueError("Unexpected bridge field inventory")
    if row["family"] == "visage_image" and (
            pinned.get("stages/external/visage_TRAJECTORY.npz") !=
            row["extra_files_sha256"]["reference/TRAJECTORY.npz"]):
        raise ValueError("Missing or mismatched Visage trajectory")
    for name in doc["stages"]:
        folder = (root / name).parent
        task = manifest.read_doc(root / name)
        report = verify_package_dir(folder)
        if json.loads(json.dumps(report)) != manifest.read_doc(folder / "symmem.json"):
            raise ValueError("Stale recipe verification report " + name)
        check_stage(folder, task, report)
    return doc, pinned
