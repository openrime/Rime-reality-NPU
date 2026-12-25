"""Verification tests for Rime-reality-NPU TSMC N12 / N6 PPA & Target Model Benchmark Ledger."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_JSON = REPO_ROOT / "benchmarks" / "receipts" / "asic_n12_n6_ppa_baseline.json"


class AsicBenchmarkLedgerTests(unittest.TestCase):
    def test_n12_and_n6_ppa_invariants_and_priority_models(self) -> None:
        self.assertTrue(BASELINE_JSON.is_file(), f"Missing {BASELINE_JSON}")
        doc = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        nodes = doc["process_nodes"]
        n12 = nodes["TSMC_N12_700MHz"]
        n6 = nodes["TSMC_N6_1GHz"]

        self.assertEqual(n12["clock_mhz"], 700)
        self.assertEqual(n6["clock_mhz"], 1000)
        self.assertAlmostEqual(n12["peak_tops"]["int8_w4"], 2.867, places=3)
        self.assertAlmostEqual(n6["peak_tops"]["int8_w4"], 4.096, places=3)
        self.assertLess(n6["area_mm2"]["subsystem_total_median"], n12["area_mm2"]["subsystem_total_median"])
        self.assertLess(n6["active_power_w_median"], n12["active_power_w_median"])

        models = {m["model"] for m in doc["target_model_benchmarks"]}
        self.assertGreaterEqual(len(models), 12)
        for keyword in ("ResNet-50", "RAFT-Small", "MobileCLIP-S1", "ZipDepth", "DINOv3 ViT-S/16",
                        "DINOv3 ViT-B/16", "VGGT-Mobile", "Gemma 4 E2B", "Gemma-4B", "Gemma-1.5B"):
            self.assertTrue(any(keyword in m for m in models), f"Missing {keyword} in benchmark ledger")


if __name__ == "__main__":
    unittest.main()
