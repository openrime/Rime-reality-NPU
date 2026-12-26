"""Rime-reality-NPU (`rrnpu`) Primary Python SDK Package.

Provides a first-class `import rrnpu` brand namespace while remaining 100% compatible
with the underlying `opennpu` compiler, 64-byte Wire-ABI (`0x4E315047`), and formal
symbolic memory verifier (`symmem`).
"""
from __future__ import annotations

import importlib
from typing import Any

from opennpu import __version__, compile_model, run_bundle, verify_bundle
import opennpu.isa as isa
from opennpu.isa.asic_profiles import (
    ASIC_PROFILES,
    RRNPU_PROFILE_ALIASES,
    AsicHardwareProfile,
    get_asic_profile,
    is_asic_profile,
)
from opennpu.isa.graph_plan import (
    GRAPH_PLAN_MAGIC,
    GRAPH_PLAN_VERSION,
    JOB_PANO_VISION,
    GraphStageDescriptor,
    build_autonomous_graph_plan_bytes,
    encode_pano_umq_sqe,
    encode_umq_sqe_from_graph_plan,
    parse_autonomous_graph_plan_bytes,
)
from opennpu.isa.profile import (
    DEFAULT_RRNPU_N12_PROFILE,
    DEFAULT_RRNPU_N6_PROFILE,
    OPENNPU_WIRE_MAGIC,
    SUPPORTED_PROFILES,
)
import opennpu.verifier as verifier


def __getattr__(name: str) -> Any:
    if name in ("lowering", "recipes", "frontend", "scheduler"):
        return importlib.import_module(f"opennpu.{name}")
    raise AttributeError(f"module 'rrnpu' has no attribute {name!r}")


__all__ = [
    "ASIC_PROFILES",
    "AsicHardwareProfile",
    "DEFAULT_RRNPU_N12_PROFILE",
    "DEFAULT_RRNPU_N6_PROFILE",
    "GRAPH_PLAN_MAGIC",
    "GRAPH_PLAN_VERSION",
    "GraphStageDescriptor",
    "JOB_PANO_VISION",
    "OPENNPU_WIRE_MAGIC",
    "RRNPU_PROFILE_ALIASES",
    "SUPPORTED_PROFILES",
    "__version__",
    "build_autonomous_graph_plan_bytes",
    "compile_model",
    "encode_pano_umq_sqe",
    "encode_umq_sqe_from_graph_plan",
    "get_asic_profile",
    "is_asic_profile",
    "isa",
    "lowering",
    "parse_autonomous_graph_plan_bytes",
    "recipes",
    "run_bundle",
    "verifier",
    "verify_bundle",
]
