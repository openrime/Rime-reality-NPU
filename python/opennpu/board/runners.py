"""Discover OpenNPU executables in a checkout or a configured installation."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


def _root():
    configured = os.environ.get("OPENNPU_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    # Editable installs have a python/opennpu/board subtree.
    package = Path(__file__).resolve().parents[2]
    return package.parent if package.name == "python" else Path.cwd()


ROOT = _root()
RUNTIME = ROOT / "runtime"
BOARD = ROOT / "fpga" / "zcu102"


def runner_path(kind="run", override=None) -> Path:
    """Resolve the selected binary. Discovery also works before the native build."""
    if kind not in ("run", "chain", "llama"):
        raise ValueError(f"unknown OpenNPU runner {kind!r}")
    if override is not None:
        return Path(override).expanduser().absolute()
    return RUNTIME / "build" / f"opennpu-{kind}"


def invoke(kind, *args, runner_bin=None, **options):
    """Execute one native command. Propagate failures without retrying a dispatch."""
    executable = runner_path(kind, runner_bin)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f"Build {executable} or supply --runner-bin")
    return subprocess.run([executable, *args], check=True, **options)
