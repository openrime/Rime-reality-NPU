"""Unit tests for non-circular binary verification, recipes, and compiler semantics."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from opennpu import api, recipes
from opennpu.frontend import ops
from opennpu.verifier.symmem import (
    run_negative_fault_injection_suite,
    verify_package_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_DEMO = REPO_ROOT / "examples" / "offline_demo"


class CompilerSemanticsTests(unittest.TestCase):
    def test_negative_fault_injection_suite_intercepts_all_faults(self) -> None:
        report = run_negative_fault_injection_suite()
        self.assertIs(report["all_100pct_fail_closed"], True)
        self.assertIs(report["positive_control_passed"], True)
        self.assertIs(report["fold_positive_control_passed"], True)
        self.assertGreaterEqual(report["total_fault_cases"], 19)
        self.assertEqual(report["intercepted_count"], report["total_fault_cases"])

    def test_offline_demo_strict_verification_and_zero_compiler_imports(self) -> None:
        res = api.verify_bundle(OFFLINE_DEMO, strict=True)
        self.assertIs(res["verified"], True)
        self.assertEqual(res["stages"], 2)
        self.assertIs(res["strict"], True)

        stage0 = verify_package_dir(OFFLINE_DEMO / "stages" / "stage_000")
        self.assertIs(stage0["passed"], True)
        self.assertIs(stage0["non_circular"], True)
        self.assertEqual(stage0["compiler_imports"], 0)
        self.assertIs(stage0["sram_bounds_ok"], True)
        self.assertIs(stage0["output_ddr_100pct_written"], True)

    def test_recipe_catalog_and_dry_run_plans(self) -> None:
        all_recipes = recipes.names()
        for required in ("resnet18", "whisper_tiny", "qwen3_0p6b_w4", "visage_image"):
            self.assertIn(required, all_recipes)
            plan = api.compile_model(recipe=required, dry_run=True)
            self.assertIsInstance(plan, dict)
            self.assertTrue(plan)

    def test_operator_matrix_non_empty(self) -> None:
        text = ops.matrix()
        self.assertIn("MatMul", text)
        self.assertIn("Conv", text)
        self.assertIn("Softmax", text)

    def test_legacy_stage_paths_on_windows(self) -> None:
        from pathlib import PureWindowsPath
        from unittest.mock import patch
        from opennpu import manifest
        from opennpu.board.portable_models import PORTABLE_SHA256

        with tempfile.TemporaryDirectory() as tmp, patch.object(manifest, 'Path', PureWindowsPath):
            root = Path(tmp)
            stage = root / 'stages/main'
            stage.mkdir(parents=True)
            for name in ('task.json', 'image.bin'):
                shutil.copyfile(OFFLINE_DEMO / 'stages/stage_000' / name, stage / name)
            image_sha = manifest.digest(stage / 'image.bin')
            profile = stage.parent / 'BUNDLE_INTEGRITY_MANIFEST.json'
            profile.write_text(json.dumps({
                'stages': {'main/task.json': {'task_sha256': manifest.digest(stage / 'task.json'),
                                              'image_sha256': image_sha}},
                'reference_files_sha256': {},
            }), encoding='utf-8')
            model = next(iter(PORTABLE_SHA256))
            doc = dict(schema=manifest.SCHEMA, target='opennpu_v1', model=model, stages=['stages/main/task.json'])
            (root / manifest.MANIFEST).write_text(json.dumps(doc), encoding='utf-8')
            sums = ''.join(f'{manifest.digest(p)}  {rel}\n' for rel, p in manifest.files(root))
            (root / 'SHA256SUMS').write_text(sums, encoding='utf-8')
            with patch.dict(PORTABLE_SHA256, {model: manifest.digest(profile)}):
                verified, pinned = manifest.verify(root)
            self.assertEqual(verified, doc)
            self.assertEqual(pinned['stages/main/image.bin'], image_sha)

    def test_tampered_stage_image_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / "tampered_demo"
            shutil.copytree(OFFLINE_DEMO, copy_dir)
            img = copy_dir / "stages" / "stage_000" / "image.bin"
            raw = bytearray(img.read_bytes())
            raw[0] ^= 0xFF
            img.write_bytes(raw)

            with self.assertRaises(ValueError):
                api.verify_bundle(copy_dir, strict=True)

    def test_live_runtime_source_binding_and_tamper_rejection(self) -> None:
        from opennpu.board import contract
        from opennpu.board.runtime import verify_runtime_source_binding

        resident_sha, manifest_sha = verify_runtime_source_binding(required=True)
        self.assertEqual(len(resident_sha or ""), 64)
        self.assertEqual(len(manifest_sha or ""), 64)

        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = Path(tmp) / "SOURCE_MANIFEST.json"
            doc = json.loads(contract.STACK_MANIFEST.read_text(encoding="utf-8"))
            doc["files"][0]["sha256"] = "0" * 64
            bad_manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            orig = contract.STACK_MANIFEST
            try:
                contract.STACK_MANIFEST = bad_manifest
                with self.assertRaises(ValueError):
                    verify_runtime_source_binding(required=True)
            finally:
                contract.STACK_MANIFEST = orig

    @unittest.skipUnless(importlib.util.find_spec("onnx") is not None, "onnx not installed")
    def test_unknown_onnx_op_gives_clear_diagnostic(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])
            node = helper.make_node("CustomUnsupportedOp", ["x"], ["y"])
            graph = helper.make_graph([node], "bad_graph", [x], [y])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model_path = tmp_path / "unsupported.onnx"
            onnx.save(model, str(model_path))

            with self.assertRaises(ops.Diagnostic) as exc_info:
                api.compile_model(onnx=model_path, out=tmp_path / "out_bundle")
            self.assertIn("CustomUnsupportedOp", json.dumps(exc_info.exception.report))


if __name__ == "__main__":
    unittest.main()
