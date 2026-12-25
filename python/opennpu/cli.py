"""Command-line interface for compilation, verification and board deployment."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from . import __version__, compile_model, run_bundle, verify_bundle
from .board import prebuilt
from .board.runners import runner_path
from .frontend import ops
from .frontend.reference import NumericalMismatch, reference_options
from .isa.profile import (
    ADDRESS_BITS,
    ASIC_PROFILES,
    DEFAULT_PROFILE,
    MATRIX_HZ,
    PORT_COUNT,
    SHELL_HZ,
    SUPPORTED_PROFILES,
    get_asic_profile,
    is_asic_profile,
)
from .recipes import names


def parser(prog: str = "opennpu"):
    ver_banner = (
        f"Rime-reality-NPU (RR-NPU) {__version__} (OpenNPU Wire-ABI compatible)"
        if prog == "rrnpu"
        else f"OpenNPU {__version__}"
    )
    app = argparse.ArgumentParser(prog=prog, description=__doc__)
    app.add_argument("--version", action="version", version=ver_banner)
    commands = app.add_subparsers(dest="command", required=True)
    build = commands.add_parser("compile", help="build a hardware bundle")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path)
    source.add_argument("--torch", help="trusted file.py:Factory")
    source.add_argument("--recipe", choices=names())
    build.add_argument("--torch-route", choices=["auto", "direct", "onnx"], default="auto")
    build.add_argument("--input-shape", help="comma-separated PyTorch dimensions, separate positional inputs with semicolons")
    build.add_argument("--inputs", type=Path, help="example .npy or named arrays in .npz")
    build.add_argument("--partition", choices=["auto", "single"], default="auto")
    build.add_argument("--max-stage-ops", type=int, default=512)
    build.add_argument("--max-stage-bytes", type=int, default=512 << 20)
    build.add_argument("--quant", choices=["bf16", "int8", "w8a16", "w4g32"])
    build.add_argument("--hw-profile", choices=sorted(SUPPORTED_PROFILES), default=DEFAULT_PROFILE,
                       help="target hardware profile (e.g. rrnpu_n12_700m, rrnpu_n6_1ghz, asic_n12_700m, opennpu_v1)")
    weights = build.add_mutually_exclusive_group()
    weights.add_argument("--weights-dir", type=Path)
    weights.add_argument("--hf-repo")
    build.add_argument("--hf-endpoint", help="HTTPS mirror for the pinned checkpoint")
    build.add_argument("--dry-run", "--plan", action="store_true")
    build.add_argument("--tiny", action="store_true", help="deterministic fragment without weights")
    build.add_argument("--out", type=Path)

    verify = commands.add_parser("verify", help="check integrity and binary memory safety")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--strict", action="store_true")
    verify.add_argument("--rtl", type=Path, help="compare using an approved capture executable")
    reference_options(verify)

    run = commands.add_parser("run", help="dispatch a verified bundle")
    run.add_argument("bundle", type=Path)
    run.add_argument("--input", type=Path)
    run.add_argument("--approved-source", type=Path, help="approved checkpoint replay directory")
    run.add_argument("--out-dir", type=Path, default=Path("opennpu-results"))
    run.add_argument("--mode", choices=["resident", "audit"], default="resident")
    run.add_argument("--backend", choices=["zcu102", "asic_soc", "mock"], default="mock")
    run.add_argument("--runner-bin", type=Path, help="override the chain executable")
    run.add_argument("--max-resident-mb", type=int, default=1800)
    run.add_argument("--freq-mhz", type=float,
                     help="shell clock MHz (on zcu102 auto-detected from /run/opennpu/deployment_record.json; conflicts > 0.5 MHz are rejected)")
    run.add_argument("--steps", type=int, default=20)
    run.add_argument("--ports", type=int, choices=[PORT_COUNT], default=PORT_COUNT)
    run.add_argument("--uio", default="auto")
    run.add_argument("--power", action=argparse.BooleanOptionalAction)
    reference_options(run)

    fetch = commands.add_parser("fetch", help="install verified hardware or model packs")
    prebuilt.add_fetch_arguments(fetch)
    doctor = commands.add_parser("doctor", help="inspect dependencies and native executables")
    doctor.add_argument("--runner-bin", type=Path)
    doctor.add_argument("--backend", choices=["zcu102", "asic_soc", "mock"], default="mock")
    doctor.add_argument("--hw-profile", choices=sorted(SUPPORTED_PROFILES), default="asic_n12_700m")
    doctor.add_argument("--uio", default="auto")
    bench = commands.add_parser("bench", help="measure local binary verification throughput")
    bench.add_argument("bundle", type=Path)
    bench.add_argument("--repeat", type=int, default=1, choices=range(1, 11))
    commands.add_parser("list-recipes", help="list supported checkpoint recipes")
    commands.add_parser("list-profiles", help="list scalable 12nm/6nm ASIC and baseline profiles")
    commands.add_parser("op-matrix", help="show imported operator cases")
    return app


def _doctor(args):
    paths = {name: runner_path(name, args.runner_bin if name == "chain" else None)
             for name in ("run", "chain", "llama")}
    binaries = {k: path.is_file() and os.access(path, os.X_OK) for k, path in paths.items()}
    modules = {k: importlib.util.find_spec(k) is not None for k in ("numpy", "PIL", "onnx", "torch")}
    hw_prof = getattr(args, "hw_profile", DEFAULT_PROFILE)
    report = dict(version=__version__, python=sys.version.split()[0], packages=modules,
                  profile=hw_prof, ports=PORT_COUNT, address_bits=ADDRESS_BITS,
                  shell_hz=SHELL_HZ, matrix_hz=MATRIX_HZ, binaries=binaries)
    if is_asic_profile(hw_prof):
        report["asic_profile"] = get_asic_profile(hw_prof).to_dict()
    if args.backend == "zcu102":
        from .board.contract import resolve_uio_path
        if not binaries["chain"]:
            raise FileNotFoundError(paths["chain"])
        report["uio"] = str(resolve_uio_path(args.uio, False, Path("/sys/class/uio")))
    return report


def main(argv=None, *, prog: str | None = None):
    eff_prog = prog
    if eff_prog is None:
        stem = Path(sys.argv[0]).stem.lower() if sys.argv else ""
        eff_prog = "rrnpu" if stem.startswith("rrnpu") else "opennpu"
    args = parser(prog=eff_prog).parse_args(argv)
    command = vars(args).pop("command")
    try:
        if command == "compile":
            result = compile_model(**vars(args))
            if not args.dry_run:
                result = dict(verified=True, stages=len(result["stages"]), target=result["target"],
                              source=result.get("source", result.get("recipe")), out=str(args.out))
        elif command == "verify":
            result = verify_bundle(**vars(args))
        elif command == "run":
            result = run_bundle(**vars(args))
        elif command == "doctor":
            result = _doctor(args)
        elif command == "fetch":
            return prebuilt.fetch(args) or 0
        elif command == "bench":
            start = time.perf_counter()
            for _ in range(args.repeat):
                report = verify_bundle(args.bundle, strict=True)
            result = dict(kind="host_verification", stages=report["stages"],
                          repeat=args.repeat, seconds=time.perf_counter() - start)
        elif command == "op-matrix":
            print(ops.matrix(), end="")
            return 0
        elif command == "list-profiles":
            result = {k: v.to_dict() for k, v in ASIC_PROFILES.items()}
        else:
            result = names()
        print(json.dumps(result, allow_nan=False))
    except Exception as exc:
        error = exc.report if isinstance(exc, ops.Diagnostic) else dict(
            error=type(exc).__name__, detail=str(exc))
        if isinstance(exc, NumericalMismatch):
            error["measurement"] = exc.measurement
            if command == "verify" and "models" in exc.measurement:
                error["verified"] = False
        print(json.dumps(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
