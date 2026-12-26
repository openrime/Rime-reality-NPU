"""Unified CLI Entry Point for Rime-reality-NPU (`RR-NPU`) Case-by-Case Model Evaluation."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any

from model_eval.harness.report_builder import write_case_reports

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"

CANONICAL_CASE_ORDER = (
    "resnet50",
    "raft_optical_flow",
    "mobileclip_s1_s2",
    "zipdepth",
    "dinov3_vits16",
    "dinov3_vitb16",
    "vggt_mobile",
    "jepa360_panoramic_erp",
    "pano_surround_6view",
    "gemma4_vlm",
    "gemma_1p5b",
    "concurrent_preemption",
)


def discover_cases() -> list[Path]:
    order_index = {name: idx for idx, name in enumerate(CANONICAL_CASE_ORDER)}
    valid = [
        p for p in CASES_DIR.iterdir()
        if p.is_dir() and (p / "case_spec.json").is_file() and (p / "eval_case.py").is_file()
    ]
    return sorted(valid, key=lambda p: (order_index.get(p.name, len(CANONICAL_CASE_ORDER)), p.name))


def run_single_case(case_dir: Path, *, tier: str = "all", write_reports: bool = False) -> dict[str, Any]:
    spec = json.loads((case_dir / "case_spec.json").read_text(encoding="utf-8"))
    mod_name = f"model_eval.cases.{case_dir.name}.eval_case"
    mod = importlib.import_module(mod_name)
    result: dict[str, Any] = mod.evaluate_case(spec=spec, tier=tier)
    if write_reports and tier == "all":
        write_case_reports(case_dir, result)
    return result


def run_suite(*, case_filter: str = "all", tier: str = "all", write_reports: bool = False) -> dict[str, Any]:
    cases = discover_cases()
    if case_filter != "all":
        cases = [c for c in cases if c.name == case_filter or c.name.startswith(case_filter)]
        if not cases:
            raise ValueError(f"Unknown model_eval case: {case_filter!r}")

    summaries = []
    all_passed = True
    for cdir in cases:
        res = run_single_case(cdir, tier=tier, write_reports=write_reports)
        passed = bool(res.get("overall_passed", False))
        all_passed = all_passed and passed
        summaries.append({
            "case_id": res["spec"]["case_id"],
            "model_family": res["spec"]["model_family"],
            "priority": res["spec"]["priority"],
            "passed": passed,
        })
    return {
        "project": "Rime-reality-NPU",
        "short_name": "RR-NPU",
        "cases_evaluated": len(summaries),
        "all_passed": all_passed,
        "cases": summaries,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RR-NPU Case-by-Case Model Simulation & Evaluation Runner")
    ap.add_argument("--case", default="all", help="Case folder name (e.g. raft_optical_flow) or 'all'")
    ap.add_argument("--tier", choices=("0", "1", "2", "all"), default="all")
    ap.add_argument("--write-reports", action="store_true", help="Refresh reports/eval_report.md & metrics.json")
    args = ap.parse_args(argv)

    summary = run_suite(case_filter=args.case, tier=args.tier, write_reports=args.write_reports)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
