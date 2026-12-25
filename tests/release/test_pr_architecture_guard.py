"""PR Architectural, Synthesizability, Manifest-Binding & Dual-Track Guardrails for RR-NPU.

Executed on every Pull Request by GitHub Actions (`.github/workflows/ci.yml`) and `make test`
to prevent regressions across:
  1. `release/SOURCE_MANIFEST.json` SHA-256 binding against `CHAIN_SOURCES` & `board/*.py`.
  2. ASIC RTL synthesizability (zero Xilinx/FPGA primitives, zero `$readmemh`, balanced modules).
  3. 1:1 top-level port parity between `rrnpu_subsystem_top.sv` and `opennpu_subsystem_top.sv`.
  4. 100% English documentation enforcement on `README.md` and `model_eval/**` + non-numbered cases.
  5. Scheme-A dual-track `rrnpu` / `opennpu` SDK, `rrnpu_*` profiles, and `offline_demo` verification.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class PrArchitectureGuardTests(unittest.TestCase):
    def test_runtime_source_manifest_sha256_binding(self) -> None:
        manifest_path = REPO_ROOT / "release" / "SOURCE_MANIFEST.json"
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = doc.get("files", [])
        self.assertGreaterEqual(len(entries), 35)

        index: dict[str, str] = {}
        for item in entries:
            rel = item["path"]
            expected = item["sha256"]
            full = REPO_ROOT / rel
            self.assertTrue(full.is_file(), f"Missing file listed in SOURCE_MANIFEST.json: {rel}")
            actual = hashlib.sha256(full.read_bytes()).hexdigest()
            self.assertEqual(
                actual,
                expected,
                f"SOURCE_MANIFEST.json SHA-256 mismatch for {rel}: update release/SOURCE_MANIFEST.json",
            )
            index[rel] = actual

        # Cross-check `CHAIN_SOURCES` declared in `python/opennpu/board/contract.py`
        contract_src = (REPO_ROOT / "python" / "opennpu" / "board" / "contract.py").read_text(encoding="utf-8")
        m = re.search(r"CHAIN_SOURCES\s*=\s*\((.*?)\)", contract_src, re.S)
        self.assertIsNotNone(m, "Could not locate CHAIN_SOURCES in contract.py")
        chain_rels = [f"runtime/{s}" for s in re.findall(r"'([^']+)'", m.group(1))]
        self.assertGreaterEqual(len(chain_rels), 16)
        for crel in chain_rels:
            self.assertIn(crel, index, f"{crel} from CHAIN_SOURCES missing in release/SOURCE_MANIFEST.json")

    def test_asic_rtl_synthesizability_and_zero_fpga_primitives(self) -> None:
        rtl_root = REPO_ROOT / "rtl"
        forbidden_re = re.compile(
            r"\b(?:MMCME4|MMCME4_ADV|BUFGCE_DIV|use_dsp|ram_style|rom_style|X_INTERFACE_INFO)\b|\$readmemh\b"
        )
        rtl_files = [
            p for p in sorted(rtl_root.rglob("*"))
            if p.is_file() and p.suffix in (".sv", ".v") and "sim" not in p.relative_to(rtl_root).parts
        ]
        self.assertGreaterEqual(len(rtl_files), 60)
        for rf in rtl_files:
            raw = rf.read_text(encoding="utf-8")
            no_block = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
            clean = re.sub(r"//.*$", "", no_block, flags=re.M)
            opens = len(re.findall(r"^\s*(?:module|package)\b", clean, flags=re.M))
            closes = len(re.findall(r"^\s*(?:endmodule|endpackage)\b", clean, flags=re.M))
            self.assertGreaterEqual(opens, 1, f"No module/package declaration in {rf.name}")
            self.assertEqual(opens, closes, f"Unbalanced module/package blocks in {rf.name}")
            hit = forbidden_re.search(clean)
            self.assertIsNone(hit, f"Forbidden FPGA primitive or $readmemh {hit.group(0) if hit else ''} in {rf}")

    def test_soc_top_wrapper_1to1_port_parity(self) -> None:
        rr_sv = (REPO_ROOT / "rtl" / "top" / "rrnpu_subsystem_top.sv").read_text(encoding="utf-8")
        op_sv = (REPO_ROOT / "rtl" / "top" / "opennpu_subsystem_top.sv").read_text(encoding="utf-8")
        port_re = re.compile(r"^\s*(?:input|output)\s+wire\s+(?:\[[^\]]+\]\s+)?([a-zA-Z0-9_]+)", re.M)
        rr_ports = port_re.findall(rr_sv[: rr_sv.index(");") + 2])
        op_ports = port_re.findall(op_sv[: op_sv.index(");") + 2])
        self.assertGreaterEqual(len(rr_ports), 70)
        self.assertEqual(rr_ports, op_ports, "rrnpu_subsystem_top.sv ports drifted from opennpu_subsystem_top.sv")

    def test_english_only_readme_and_model_eval_and_non_numbered_cases(self) -> None:
        cjk_re = re.compile(r"[\u4e00-\u9fff]")
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIsNone(cjk_re.search(readme_txt), "README.md must remain 100% English")

        model_eval_dir = REPO_ROOT / "model_eval"
        for p in sorted(model_eval_dir.rglob("*")):
            if p.is_file() and p.suffix in (".md", ".py", ".json"):
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(cjk_re.search(txt), f"Non-English text detected in {p.relative_to(REPO_ROOT)}")
                if p.suffix == ".py":
                    ast.parse(txt, filename=str(p))

        cases_dir = model_eval_dir / "cases"
        case_dirs = [d for d in sorted(cases_dir.iterdir()) if d.is_dir() and d.name != "__pycache__"]
        self.assertEqual(len(case_dirs), 10)
        for d in case_dirs:
            self.assertIsNone(re.match(r"^\d+_", d.name), f"Case directory {d.name} must not start with digits_")

    def test_scheme_a_dual_track_rrnpu_sdk_and_offline_bundle(self) -> None:
        import rrnpu

        for alias in ("rrnpu_1x256", "rrnpu_1x1024", "rrnpu_2x1024", "rrnpu_n12_700m", "rrnpu_n6_1ghz", "rrnpu_4x1024"):
            self.assertTrue(rrnpu.is_asic_profile(alias))
        plan = rrnpu.compile_model(recipe="raft_small", hw_profile="rrnpu_n12_700m", dry_run=True)
        self.assertEqual(plan["target_asic_profile"]["total_macs"], 2048)
        ver = rrnpu.verify_bundle(REPO_ROOT / "examples" / "offline_demo", strict=True)
        self.assertTrue(ver["verified"])


if __name__ == "__main__":
    unittest.main()
