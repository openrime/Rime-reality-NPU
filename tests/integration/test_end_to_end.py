"""Cross-track integration tests: Python compiler/CLI <-> C11 runtime <-> ZCU102 DTSI."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_DEMO = REPO_ROOT / "examples" / "offline_demo"
QUICKSTART_MODEL = REPO_ROOT / "examples" / "quickstart" / "model.py"
CHAIN_BIN = REPO_ROOT / "runtime" / "build" / "opennpu-chain"
DTSI_PATH = REPO_ROOT / "fpga" / "zcu102" / "dts" / "opennpu-zcu102-6port.dtsi"


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENNPU_ROOT"] = str(REPO_ROOT)
    py_dir = str(REPO_ROOT / "python")
    env["PYTHONPATH"] = py_dir if not env.get("PYTHONPATH") else f"{py_dir}:{env['PYTHONPATH']}"
    return env


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "opennpu.cli", *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_cli_env(),
    )


class EndToEndIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(CHAIN_BIN.is_file(), "C11 runtime not built; run `make build` first")
    def test_doctor_reports_built_c11_binaries(self) -> None:
        res = _run_cli("doctor")
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = json.loads(res.stdout)
        self.assertEqual(doc["profile"], "opennpu_v1")
        self.assertEqual(doc["ports"], 6)
        self.assertEqual(doc["address_bits"], 40)
        self.assertEqual(doc["binaries"], {"run": True, "chain": True, "llama": True})

    @unittest.skipUnless(CHAIN_BIN.is_file(), "C11 runtime not built; run `make build` first")
    def test_offline_demo_dispatches_through_c11_chain_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("resident", "audit"):
                out_dir = Path(tmp) / f"demo_{mode}"
                res = _run_cli(
                    "run",
                    str(OFFLINE_DEMO),
                    "--mode",
                    mode,
                    "--backend",
                    "mock",
                    "--runner-bin",
                    str(CHAIN_BIN),
                    "--out-dir",
                    str(out_dir),
                )
                self.assertEqual(res.returncode, 0, f"mode={mode}\nstdout={res.stdout}\nstderr={res.stderr}")
                receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
                self.assertIs(receipt["passed"], True)
                self.assertIs(receipt["mock"], True)
                self.assertEqual(receipt["backend"], "c_runner")
                self.assertEqual(receipt["dispatches"], 2)
                self.assertEqual(receipt["subprocess_spawns"], 1 if mode == "resident" else 2)
                self.assertTrue((out_dir / "output.npy").is_file())

    @unittest.skipUnless(
        CHAIN_BIN.is_file() and importlib.util.find_spec("torch") is not None,
        "requires built C11 runtime and torch",
    )
    def test_quickstart_pytorch_compile_verify_and_resident_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "quickstart_bundle"
            comp = _run_cli(
                "compile",
                "--torch",
                f"{QUICKSTART_MODEL}:build_model",
                "--input-shape",
                "1,64",
                "--quant",
                "bf16",
                "--out",
                str(bundle_dir),
            )
            self.assertEqual(comp.returncode, 0, f"stdout={comp.stdout}\nstderr={comp.stderr}")
            comp_doc = json.loads(comp.stdout)
            self.assertIs(comp_doc["verified"], True)
            self.assertEqual(comp_doc["target"], "opennpu_v1")

            ver = _run_cli("verify", str(bundle_dir), "--strict")
            self.assertEqual(ver.returncode, 0, ver.stderr)
            self.assertIs(json.loads(ver.stdout)["verified"], True)

            run_dir = tmp_path / "quickstart_run"
            run = _run_cli(
                "run",
                str(bundle_dir),
                "--mode",
                "resident",
                "--backend",
                "mock",
                "--runner-bin",
                str(CHAIN_BIN),
                "--out-dir",
                str(run_dir),
            )
            self.assertEqual(run.returncode, 0, f"stdout={run.stdout}\nstderr={run.stderr}")
            receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
            self.assertIs(receipt["passed"], True)
            self.assertEqual(receipt["backend"], "c_runner")

    @unittest.skipUnless(shutil.which("dtc") is not None, "dtc not installed")
    def test_zcu102_dtsi_compiles_with_dtc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dtbo = Path(tmp) / "opennpu.dtbo"
            res = subprocess.run(
                [shutil.which("dtc"), "-@", "-I", "dts", "-O", "dtb", "-o", str(out_dtbo), str(DTSI_PATH)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(out_dtbo.is_file() and out_dtbo.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
