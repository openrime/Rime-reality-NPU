"""Verify Rime-reality-NPU architecture docs, model zoo specs, and TSMC N12/N6 ASIC flow manifests."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
ASIC_DIR = REPO_ROOT / "asic"


def verify_docs_and_asic_manifests() -> None:
    required_docs = (
        "vit_llm_cnn_12_6nm_npu.md",
        "architecture.md",
        "compiler.md",
        "model_zoo.md",
        "asic_implementation.md",
        "simulation.md",
    )
    for name in required_docs:
        p = DOCS_DIR / name
        assert p.is_file() and p.stat().st_size > 500, f"Missing or empty documentation file: {p}"

    required_asic_files = (
        ASIC_DIR / "tsmc_n12" / "synth_dc_n12.tcl",
        ASIC_DIR / "tsmc_n12" / "opennpu_n12_700m.sdc",
        ASIC_DIR / "tsmc_n12" / "sram_macros_n12.json",
        ASIC_DIR / "tsmc_n6" / "synth_dc_n6.tcl",
        ASIC_DIR / "tsmc_n6" / "opennpu_n6_1ghz.sdc",
        ASIC_DIR / "tsmc_n6" / "sram_macros_n6.json",
        ASIC_DIR / "upf" / "opennpu_subsystem.upf",
        ASIC_DIR / "dft" / "mbist_dft_spec.tcl",
        ASIC_DIR / "signoff" / "spyglass_lint_cdc_rdc.prj",
        ASIC_DIR / "signoff" / "lec_256pe_golden.do",
    )
    for path in required_asic_files:
        assert path.is_file() and path.stat().st_size > 100, f"Missing ASIC signoff artifact: {path}"
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data.get("zero_tdp_policy") is True, f"Zero-TDP policy missing in {path}"
            assert data.get("total_sram_bytes") == 6291456, f"Expected 6 MB SRAM in {path}"


class DocsAndAsicManifestTests(unittest.TestCase):
    def test_docs_and_asic_manifests_complete(self) -> None:
        verify_docs_and_asic_manifests()


if __name__ == "__main__":
    verify_docs_and_asic_manifests()
    print("PASS docs and TSMC N12/N6 ASIC manifest verification")
    sys.exit(0)
