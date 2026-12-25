"""Public Python entry points. Frameworks load only when a model needs them."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from . import bundle as bundles, manifest
from .frontend.reference import Reference
from .isa.profile import (
    DEFAULT_PROFILE,
    PORT_COUNT,
    SHELL_HZ,
    SUPPORTED_PROFILES,
    get_asic_profile,
    is_asic_profile,
)


def _path(value):
    return None if value is None else Path(value)


def compile_model(*, onnx=None, torch=None, recipe=None, out=None, inputs=None,
                  input_shape=None, torch_route="auto", partition="auto", quant=None,
                  hw_profile=DEFAULT_PROFILE, max_stage_ops=512, max_stage_bytes=512 << 20,
                  weights_dir=None, hf_repo=None, hf_endpoint=None, tiny=False, dry_run=False):
    """Compile one ONNX file, trusted file.py:Factory, or registered recipe.

    Return the published manifest. A dry run returns the recipe plan without
    importing a framework, loading a checkpoint or accessing the network.
    """
    from . import recipes

    if sum(x is not None for x in (onnx, torch, recipe)) != 1:
        raise ValueError("choose one of --onnx, --torch or --recipe")
    if hw_profile not in SUPPORTED_PROFILES:
        raise ValueError(f"unsupported hardware profile {hw_profile!r}")
    if dry_run and recipe:
        plan_doc = recipes.plan(recipe)
        if is_asic_profile(hw_profile):
            plan_doc["target_asic_profile"] = get_asic_profile(hw_profile).to_dict()
        return plan_doc
    if not out or dry_run:
        raise ValueError("supply --out, or --recipe NAME --dry-run")
    if partition not in ("auto", "single") or torch_route not in ("auto", "direct", "onnx"):
        raise ValueError("unknown partition or PyTorch import route")
    if quant not in (None, "bf16", "int8", "w8a16", "w4g32"):
        raise ValueError("unsupported quantization")
    if max_stage_ops < 1 or not 0 < max_stage_bytes <= 512 << 20:
        raise ValueError("stage budgets must be positive and images at most 512 MiB")
    if hf_endpoint and not hf_repo:
        raise ValueError("--hf-endpoint requires --hf-repo")
    if not recipe and (weights_dir or hf_repo or hf_endpoint or tiny):
        raise ValueError("weight options and --tiny require --recipe")
    if recipe and not tiny and (quant or inputs or partition != "auto" or
                                max_stage_ops != 512 or max_stage_bytes != 512 << 20):
        raise ValueError("checkpoint recipes fix precision, inputs and stage boundaries")
    dest = Path(out).absolute()
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError("output must be absent or an empty directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".opennpu-build-") as temp:
        work = Path(temp)
        if recipe:
            config = recipes.build(recipe, weights_dir, hf_repo, hf_endpoint, tiny, work)
            if "wholenet" in config:
                path = Path(config["wholenet"])
                doc, _ = recipes.registry.verify(path)
                if dest.exists() and dest.is_dir() and not any(dest.iterdir()):
                    dest.rmdir()
                os.replace(path, dest)
                return doc
            onnx = config["onnx"]
            quant = quant or config.get("quant")
        from .frontend.importer import build

        if isinstance(input_shape, (list, tuple)):
            shapes = input_shape if input_shape and isinstance(input_shape[0], (list, tuple)) else [input_shape]
            input_shape = ";".join(",".join(map(str, shape)) for shape in shapes)
        eff_quant = "bf16" if quant == "w8a16" else (quant or "bf16")
        args = SimpleNamespace(onnx=_path(onnx), torch=torch, inputs=_path(inputs),
                               input_shape=input_shape, torch_route=torch_route,
                               quant=eff_quant, requested_quant=quant or "bf16",
                               hw_profile=hw_profile, partition=partition,
                               max_stage_ops=max_stage_ops, max_stage_bytes=max_stage_bytes,
                               recipe=recipe, tiny=tiny)
        path = work / "bundle"
        path.mkdir()
        build(args, work, path)
        doc, _ = bundles.verify(path)
        if dest.exists() and dest.is_dir() and not any(dest.iterdir()):
            dest.rmdir()
        os.replace(path, dest)
        return doc


def _verified(root):
    from .verifier.symmem import verify_package_dir

    index = root / manifest.MANIFEST
    if index.is_symlink():
        raise ValueError("unsafe bundle manifest")
    doc = manifest.read_doc(index)
    if doc.get("model") == "recipe":
        from .recipes.registry import verify
        return verify(root)
    if doc.get("model") == "onnx" and "bindings" in doc:
        return bundles.verify(root)
    doc, pinned = manifest.verify(root)
    for name in doc["stages"]:
        verify_package_dir((root / name).parent)
    return doc, pinned


def verify_bundle(bundle, *, strict=False, rtl=None, ref_mode=None, min_cosine=None,
                  max_abs_diff=None):
    """Check an inventory or standalone stage, then verify the actual binary.

    Strict mode also requires a pinned reference and validates each schedule
    against the deployment profile where a custom schedule is present.
    """
    root = Path(bundle).resolve()
    policy = Reference(ref_mode or "exact", min_cosine, max_abs_diff)
    if ref_mode and not rtl:
        raise ValueError("--ref-mode requires --rtl for verification")
    if not (root / manifest.MANIFEST).exists() and (root / "task.json").is_file():
        if rtl or (root / manifest.MANIFEST).is_symlink() or (root / "SHA256SUMS").exists():
            raise ValueError("expected a complete bundle")
        if any((root / name).is_symlink() for name in ("task.json", "image.bin", "expected.bin")):
            raise ValueError("unsafe stage member")
        task = manifest.read_doc(root / "task.json")
        manifest.check_task(task, root / "image.bin")
        report = bundles.verify_stage(root)
        if task["image_sha256"] != report["image_sha256"]:
            raise ValueError("image digest mismatch")
        if strict or (root / "expected.bin").exists():
            bundles.check_stage(root, task, report)
        return dict(verified=True, stages=1, strict=strict, symmem=report)
    doc, _ = _verified(root)
    if strict:
        for stage in doc["stages"]:
            path = (root / stage).parent
            task = manifest.read_doc(path / "task.json")
            if task.get("expected_sha256") != manifest.digest(path / "expected.bin"):
                raise ValueError(f"reference digest mismatch in {stage}")
            if "bindings" in doc:
                schedule = manifest.read_doc(path / "schedule.json")
                if (schedule.get("host_cpu_fallback_used") is not False or
                        schedule.get("matrix", {}).get("legacy_math_comp_ops") != 0 or
                        manifest.normalize_profile(schedule.get("hw_profile")) not in SUPPORTED_PROFILES):
                    raise ValueError(f"invalid hardware schedule in {stage}")
    result = dict(verified=True, model=doc["model"], stages=len(doc["stages"]), strict=strict)
    if rtl:
        if "bindings" not in doc:
            raise ValueError("RTL capture requires a custom graph bundle")
        from .verifier.capture import capture
        result["rtl"] = capture({"bundle": root}, Path(rtl), policy=policy)
    return result


def _resolve_clock(backend, freq_mhz):
    """Resolve shell clock MHz, honoring /run/opennpu/deployment_record.json on live zcu102."""
    default_mhz = SHELL_HZ / 1e6
    if backend != "zcu102":
        if freq_mhz is None:
            return default_mhz, "opennpu_v1", False
        return float(freq_mhz), "user_override", True
    rec_path = Path(os.environ.get("OPENNPU_DEPLOYMENT_RECORD", "/run/opennpu/deployment_record.json"))
    dep_mhz = None
    if rec_path.is_file():
        doc = json.loads(rec_path.read_text(encoding="utf-8"))
        raw = doc.get("board_mhz")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            dep_mhz = float(raw)
    if dep_mhz is not None:
        if freq_mhz is None:
            return dep_mhz, "deployment_record", False
        if abs(float(freq_mhz) - dep_mhz) > 0.5:
            raise ValueError(
                f"--freq-mhz {freq_mhz} conflicts with live deployment record board_mhz={dep_mhz} "
                f"(delta {abs(float(freq_mhz) - dep_mhz):.3f} MHz > 0.5 MHz)"
            )
        return float(freq_mhz), "deployment_record_confirmed", False
    if freq_mhz is None:
        return default_mhz, "opennpu_v1", False
    return float(freq_mhz), "user_override", True


def run_bundle(bundle, *, input=None, mode="resident", backend="mock", power=None,
               runner_bin=None, out_dir="opennpu-results", uio="auto", ports=PORT_COUNT,
               max_resident_mb=1800, freq_mhz=None, approved_source=None, steps=20,
               ref_mode=None, min_cosine=None, max_abs_diff=None):
    """Verify before dispatch. The mock backend exercises transport only."""
    if backend not in ("mock", "zcu102", "asic_soc") or mode not in ("resident", "audit"):
        raise ValueError("unknown backend or execution mode")
    if ports != PORT_COUNT:
        raise ValueError("the deployment profile requires six ports")
    policy = Reference(ref_mode or "exact", min_cosine, max_abs_diff)
    root = Path(bundle).resolve()
    doc, pins = _verified(root)
    if ref_mode and ("bindings" not in doc or input or backend == "mock"):
        raise ValueError("reference comparison requires a real custom run with embedded inputs")
    resolved_mhz, clock_source, clock_override = _resolve_clock(backend, freq_mhz)
    args = SimpleNamespace(bundle=root, input=_path(input), mode=mode, mock=backend == "mock",
                           power=power, runner_bin=_path(runner_bin), out_dir=Path(out_dir),
                           uio=uio, ports=ports, max_resident_mb=max_resident_mb,
                           clock_override=clock_override,
                           clock_source=clock_source,
                           freq_mhz=resolved_mhz,
                           approved_source=_path(approved_source), steps=steps)
    if doc["model"] == "recipe":
        from .recipes.launch import launch
        return launch(args, doc, pins)
    if "bindings" in doc:
        from .dispatch import run
        return run(args, doc, pins, policy=policy)
    return _run_prebuilt(args, doc["model"])


def _run_prebuilt(args, model):
    from .board.portable_models import MODEL_DIRS
    from .board.runners import runner_path

    if model not in MODEL_DIRS:
        raise ValueError("expected a registered prebuilt model")
    out = args.out_dir.resolve()
    if args.bundle == out or args.bundle in out.parents:
        raise ValueError("run directory overlaps the bundle")
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "receipt.json"
    if receipt.exists() or receipt.is_symlink():
        raise ValueError("choose a fresh output directory")
    chain = runner_path("chain", args.runner_bin)
    family = "visage" if model == "visage_image" else MODEL_DIRS[model].split("/")[0]
    cmd = [sys.executable, "-B", "-m", "opennpu.board." + family,
           "--backend", "zcu102", "--chain-bin", chain,
           "--expected-chain-sha256", manifest.digest(chain), "--exec-mode", args.mode,
           "--clock-mhz", str(args.freq_mhz), "--expected-ports", str(args.ports),
           "--max-resident-mb", str(args.max_resident_mb), "--uio", args.uio,
           "--out-json", receipt]
    if args.mock:
        cmd.append("--mock")
    if args.power is not None:
        cmd.append("--power" if args.power else "--no-power")
    if family == "visage":
        if args.input:
            raise ValueError("this profile uses a fixed prompt and noise trajectory")
        cmd.extend(["--mode", "full", "--steps", str(args.steps), "--out-dir", out])
    else:
        cmd.extend(["--model", model])
        if args.input:
            cmd.extend(["--input", args.input.resolve()])
    env = dict(os.environ, OPENNPU_WHOLENET_ROOT=str(args.bundle / "stages"))
    env.setdefault("OPENNPU_TMPDIR", str(out / ".work"))
    subprocess.run(cmd, env=env, check=True)
    return json.loads(receipt.read_text())
