"""Unit tests for the Rime-reality-NPU (`RR-NPU`) `model_eval/` Case-by-Case Simulation Suite."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_eval.harness.eval_runner import discover_cases, run_single_case, run_suite
from model_eval.harness.report_builder import render_case_markdown_report


class ModelEvalSuiteTests(unittest.TestCase):
    def test_all_twelve_target_model_cases_discoverable_and_pass_3_tiers(self) -> None:
        cases = discover_cases()
        self.assertEqual(len(cases), 12)
        expected_ids = [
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
        ]
        self.assertEqual([c.name for c in cases], expected_ids)

        summary = run_suite(case_filter="all", tier="all", write_reports=False)
        self.assertTrue(
            summary["all_passed"],
            f"Failed model_eval cases: {[c for c in summary['cases'] if not c['passed']]}",
        )
        self.assertEqual(summary["cases_evaluated"], 12)

    def test_markdown_report_generation_for_raft_pano_and_preemption(self) -> None:
        cases_map = {c.name: c for c in discover_cases()}
        for cid in ("raft_optical_flow", "vggt_mobile", "jepa360_panoramic_erp", "pano_surround_6view", "concurrent_preemption"):
            res = run_single_case(cases_map[cid], tier="all", write_reports=False)
            self.assertTrue(
                res["overall_passed"],
                f"{cid} failed evaluation gates: {res.get('tier2_quant_and_ppa', {}).get('accuracy_metrics')}",
            )
            md = render_case_markdown_report(res)
            self.assertIn("Tier-0", md)
            self.assertIn("Tier-1", md)
            self.assertIn("Tier-2", md)
            self.assertIn("PASS", md)


if __name__ == "__main__":
    unittest.main()
