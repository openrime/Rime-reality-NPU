#!/usr/bin/env python3
"""No-board end-to-end proof: compile a PyTorch model, simulate exact RTL cycles, and compare against PyTorch CPU/GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from opennpu import compile_model, verify_bundle  # noqa: E402
from opennpu.verifier.capture import capture  # noqa: E402
from model import build_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", type=Path, default=REPO_ROOT / "rtl" / "sim" / "build" / "opennpu_sim",
                    help="Path to Verilator simulator built via `make sim`")
    ap.add_argument("--quant", choices=["bf16", "int8"], default="bf16")
    ap.add_argument("--work-dir", type=Path, help="Optional directory to keep compiled bundle")
    ap.add_argument("--bundle", type=Path, help="Compare an existing bundle with --reference")
    ap.add_argument("--reference", type=Path, help="Independent FP32 .npy output for the embedded inputs")
    args = ap.parse_args()
    if bool(args.bundle) != bool(args.reference):
        ap.error("supply both --bundle and --reference")

    if not args.sim.is_file():
        sys.exit(f"Simulator not found at {args.sim}. Build it first with: make sim")

    tmp_ctx = tempfile.TemporaryDirectory(dir=REPO_ROOT) if not args.bundle and not args.work_dir else None
    try:
        if args.bundle:
            bundle_dir = args.bundle
            y_pytorch = np.load(args.reference, allow_pickle=False)
        else:
            torch.manual_seed(42)
            x = torch.randn(1, 64, dtype=torch.float32)
            with torch.no_grad():
                y_pytorch = build_model()(x).numpy()
            work = Path(tmp_ctx.name) if tmp_ctx else args.work_dir.resolve()
            work.mkdir(parents=True, exist_ok=True)
            in_path = work / "input.npy"
            np.save(in_path, x.numpy())
            bundle_dir = work / "bundle"
            compile_model(
                torch=f"{Path(__file__).resolve().with_name('model.py')}:build_model",
                input_shape="1,64", inputs=in_path, quant=args.quant, out=bundle_dir,
            )
        verify_bundle(bundle_dir, strict=True)

        observations: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        rtl_report = capture({"quickstart": bundle_dir}, args.sim, observations=observations)
        y_rtl, _y_compiler_ref = observations["quickstart"]
        if y_rtl.shape != y_pytorch.shape or y_pytorch.dtype != np.float32:
            raise ValueError(f"Expected a {y_rtl.shape} FP32 reference")
        y_rtl_f32 = y_rtl.astype(np.float32)

        diff = np.abs(y_rtl_f32 - y_pytorch)
        cos = float(
            np.dot(y_rtl_f32.ravel(), y_pytorch.ravel())
            / (np.linalg.norm(y_rtl_f32.ravel()) * np.linalg.norm(y_pytorch.ravel()) + 1e-12)
        )
        summary = {
            "passed": cos >= 0.999,
            "quant": json.loads((bundle_dir / "bundle_manifest.json").read_text())["quant"],
            "rtl_cycles": rtl_report["total_cycles"],
            "projected_zcu102_ms_at_140m": rtl_report["projected_hw_ms_at_140m"],
            "cosine_vs_pytorch_fp32": round(cos, 6),
            "max_abs_diff_vs_pytorch_fp32": round(float(diff.max()), 6),
            "mean_abs_diff_vs_pytorch_fp32": round(float(diff.mean()), 6),
            "stages": len(rtl_report["models"]["quickstart"]),
        }
        print(json.dumps(summary, indent=2))
        return 0 if summary["passed"] else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
