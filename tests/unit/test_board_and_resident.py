"""Tests for PL-first resident runtime upgrades, ARM64 DMA sync discipline, and multi-frequency board resonance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "fpga/zcu102/scripts"
BASE_DTSI = REPO / "fpga/zcu102/dts/opennpu-zcu102-6port.dtsi"
DEMO_STAGE = REPO / "examples/offline_demo"
CHAIN_BIN = REPO / "runtime/build/opennpu-chain"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_stage(dst: Path, *, tag: int, payload_byte: int = 0x5A) -> dict:
    """Create a valid Program v2 stage with non-overlapping input and output spans."""
    dst.mkdir(parents=True, exist_ok=True)
    img_bytes = 65536
    table_off = 0x1000
    cmd_off = 0x2000
    in_off = 0x4000
    in_bytes = 4096
    out_off = 0x8000
    out_bytes = 4096

    img = bytearray(img_bytes)
    # Program v2 page header at table_off (128 bytes): magic='N1PG' (0x4e315047), ver=2, cmd_addr, total_records=1
    struct.pack_into("<4I", img, table_off, 0x4E315047, 2, cmd_off, 1)
    # Engine record counts (eng0=0, eng1=0, eng2=1 DMA OP5)
    struct.pack_into("<3H", img, table_off + 16, 0, 0, 1)
    # Single OP5 store covering [out_off, out_off + out_bytes) (eng=2 -> ctl bit 57)
    ctl = 2 << 56
    struct.pack_into("<QII5I", img, cmd_off, ctl, 5, 0, out_off, 0, out_bytes, 1, out_bytes)
    # Distinct output bytes in mock image so stage-to-stage copy bytes are verifiable
    img[out_off : out_off + out_bytes] = bytes([payload_byte]) * out_bytes

    img_path = dst / "image.bin"
    img_path.write_bytes(img)
    img_sha = hashlib.sha256(img).hexdigest()
    task = {
        "hw_profile": "zcu102",
        "table": table_off,
        "pages": 1,
        "records": 1,
        "task_tag": tag,
        "image_bytes": img_bytes,
        "image_sha256": img_sha,
        "output": out_off,
        "output_bytes": out_bytes,
        "output_dtype": "fp32",
        "logical_output_shape": [1, 1024],
        "physical_output_shape": [1, 1024],
        "inputs": [
            {
                "name": "x",
                "logical_shape": [1, 1024],
                "dtype": "fp32",
                "layout": "rows",
                "rows": 1,
                "pitch": in_bytes,
                "bytes": in_bytes,
                "addresses": [in_off],
            }
        ],
    }
    task_path = dst / "task.json"
    task_bytes = (json.dumps(task, indent=2) + "\n").encode("utf-8")
    task_path.write_bytes(task_bytes)
    return {
        "dir": dst,
        "image_path": img_path,
        "task_json": task_path,
        "image_sha256": img_sha,
        "task_sha256": hashlib.sha256(task_bytes).hexdigest(),
        "in_off": in_off,
        "in_bytes": in_bytes,
        "out_off": out_off,
        "out_bytes": out_bytes,
        "tag": tag,
    }


def _make_fake_bitstream(path: Path, profile: int) -> str:
    """Create a synthetic bitstream carrying the Xilinx UltraScale+ 665599aa sync word."""
    body = b"\xff" * 32 + bytes.fromhex("665599aa") + f"OPENNPU-{profile}M-TEST".encode("ascii") + b"\x00" * 1024
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


@unittest.skipUnless(SCRIPTS.is_dir() and BASE_DTSI.is_file(), "ZCU102 FPGA scripts pruned in 12nm/6nm ASIC repo")
class MultiFrequencyResonanceTests(unittest.TestCase):
    def test_contract_six_profiles_and_compat_firmware(self):
        from opennpu.board import contract

        expected = {
            125: 124.988,
            140: 139.986,
            150: 149.985,
            160: 159.984,
            166: 166.650,
            170: 169.983,
        }
        self.assertEqual(contract.CLOCKS, expected)
        for prof, mhz in expected.items():
            self.assertEqual(contract.expected_clock_mhz(prof), mhz)
            fw = contract.firmware_name_for_profile(prof)
            self.assertEqual(fw, f"opennpu-zcu102-{prof}m.bit.bin")
            self.assertEqual(contract.parse_firmware_profile(fw), prof)
            compat_fw = contract.firmware_name_for_profile(prof, compat=True)
            self.assertEqual(contract.parse_firmware_profile(compat_fw), prof)
        with self.assertRaises(ValueError):
            contract.expected_clock_mhz(180)
        with self.assertRaises(ValueError):
            contract.parse_firmware_profile("opennpu-zcu102-180m.bit.bin")

    def test_contract_signed_multi_freq_manifest_and_compat_profile(self):
        from opennpu.board import contract
        from opennpu.isa.profile import COMPAT_PROFILE

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for prof, use_compat in ((160, False), (166, False), (170, False), (150, True)):
                sub = root / f"p{prof}"
                sub.mkdir()
                fw = contract.firmware_name_for_profile(prof, compat=use_compat)
                bit_path = sub / fw
                bit_sha = _make_fake_bitstream(bit_path, prof)
                dtsi_name = f"opennpu-zcu102-6port-{prof}m.dtsi"
                dtsi_text = BASE_DTSI.read_text(encoding="utf-8").replace(
                    'firmware-name = "opennpu-zcu102-140m.bit.bin";',
                    f'firmware-name = "{fw}";',
                )
                dtsi_path = sub / dtsi_name
                dtsi_path.write_text(dtsi_text, encoding="utf-8")
                dtsi_sha = contract.digest(dtsi_path)
                dcp_sha = hashlib.sha256(f"dcp-{prof}".encode()).hexdigest()
                checker_path = sub / "signoff_checker.json"
                checker_doc = {
                    "passed": True,
                    "bitbin": {"sha256": bit_sha},
                    "dtsi": {"sha256": dtsi_sha, "firmware_name": fw},
                }
                checker_path.write_text(json.dumps(checker_doc), encoding="utf-8")
                mhz = contract.expected_clock_mhz(prof)
                man_path = sub / contract.FINAL_NAME
                man_doc = {
                    "schema": contract.FINAL_SCHEMA,
                    "hw_profile": COMPAT_PROFILE if use_compat else contract.DEFAULT_PROFILE,
                    "dma_ports": 6,
                    "pa_w": 40,
                    "shell_profile_mhz": prof,
                    "board_mhz": mhz,
                    "fast_mhz": round(2 * mhz, 4),
                    "bitstream": {
                        "path": fw,
                        "sha256": bit_sha,
                        "bytes": bit_path.stat().st_size,
                        "firmware_name": fw,
                        "routed_dcp_sha256": dcp_sha,
                        "bitstream_usr_access": "0x" + dcp_sha[:8],
                    },
                    "dtsi": {
                        "path": dtsi_name,
                        "sha256": dtsi_sha,
                        "bytes": dtsi_path.stat().st_size,
                    },
                    "signoff_checker": {
                        "path": "signoff_checker.json",
                        "sha256": contract.digest(checker_path),
                        "c14_summary": {"passed": True},
                    },
                }
                man_path.write_text(json.dumps(man_doc), encoding="utf-8")
                loaded = contract.load_final(man_path)
                self.assertEqual(loaded["firmware_name"], fw)
                self.assertEqual(loaded["shell_profile_mhz"], prof)
                self.assertEqual(loaded["board_mhz"], mhz)
                # Multi-frequency verified_final MUST reject without an independent bitstream pin
                old_pin = os.environ.pop("OPENNPU_EXPECTED_BIT_SHA256", None)
                try:
                    with self.assertRaises(ValueError):
                        contract.verified_final(man_path)
                    with self.assertRaises(ValueError):
                        contract.verified_final(man_path, expected_bitstream_sha256="a" * 64)
                    verified = contract.verified_final(man_path, expected_bitstream_sha256=bit_sha)
                    self.assertEqual(verified["bit_bin"]["sha256"], bit_sha)
                finally:
                    if old_pin is not None:
                        os.environ["OPENNPU_EXPECTED_BIT_SHA256"] = old_pin

                # Reject wrong clock OR missing independent pin in provenance check
                old_env = os.environ.get("OPENNPU_FINAL_MANIFEST")
                old_pin = os.environ.get("OPENNPU_EXPECTED_BIT_SHA256")
                try:
                    os.environ["OPENNPU_FINAL_MANIFEST"] = str(man_path)
                    os.environ.pop("OPENNPU_EXPECTED_BIT_SHA256", None)
                    with self.assertRaises(ValueError):
                        contract.provenance(sub, mhz, mock=False)
                    os.environ["OPENNPU_EXPECTED_BIT_SHA256"] = bit_sha
                    prov = contract.provenance(sub, mhz, mock=False)
                    self.assertEqual(prov["bitstream_sha256"], bit_sha)
                    self.assertEqual(prov["shell_profile_mhz"], prof)
                    with self.assertRaises(ValueError):
                        contract.provenance(sub, 139.986, mock=False)
                finally:
                    if old_env is None:
                        os.environ.pop("OPENNPU_FINAL_MANIFEST", None)
                    else:
                        os.environ["OPENNPU_FINAL_MANIFEST"] = old_env
                    if old_pin is None:
                        os.environ.pop("OPENNPU_EXPECTED_BIT_SHA256", None)
                    else:
                        os.environ["OPENNPU_EXPECTED_BIT_SHA256"] = old_pin

            # Negative control: non-sealed 140 MHz manifest with co-located checker MUST be rejected
            sub140 = root / "forged_140"
            sub140.mkdir()
            fw140 = contract.firmware_name_for_profile(140)
            bit140 = sub140 / fw140
            bit140_sha = _make_fake_bitstream(bit140, 140)
            dtsi140 = sub140 / "opennpu-zcu102-6port.dtsi"
            dtsi140.write_text(BASE_DTSI.read_text(encoding="utf-8"), encoding="utf-8")
            dtsi140_sha = contract.digest(dtsi140)
            dcp140_sha = hashlib.sha256(b"forged-140").hexdigest()
            chk140 = sub140 / "signoff_checker.json"
            chk140.write_text(json.dumps({
                "passed": True,
                "bitbin": {"sha256": bit140_sha},
                "dtsi": {"sha256": dtsi140_sha, "firmware_name": fw140},
            }), encoding="utf-8")
            man140 = sub140 / contract.FINAL_NAME
            man140.write_text(json.dumps({
                "schema": contract.FINAL_SCHEMA,
                "hw_profile": contract.DEFAULT_PROFILE,
                "dma_ports": 6,
                "pa_w": 40,
                "shell_profile_mhz": 140,
                "board_mhz": 139.986,
                "fast_mhz": round(2 * 139.986, 4),
                "bitstream": {
                    "path": fw140, "sha256": bit140_sha, "bytes": bit140.stat().st_size,
                    "firmware_name": fw140, "routed_dcp_sha256": dcp140_sha,
                    "bitstream_usr_access": "0x" + dcp140_sha[:8],
                },
                "dtsi": {"path": dtsi140.name, "sha256": dtsi140_sha, "bytes": dtsi140.stat().st_size},
                "signoff_checker": {
                    "path": "signoff_checker.json", "sha256": contract.digest(chk140),
                    "c14_summary": {"passed": True},
                },
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                contract.verified_final(man140, expected_bitstream_sha256=bit140_sha)

            # Verify live deployment record check under hw.lock (accept matching boot_id+SHA, reject stale/mismatched)
            live_state = root / "live_state"
            live_state.mkdir()
            (live_state / "hw.lock").write_text("", encoding="utf-8")
            boot_file = root / "boot_id"
            cur_boot = str(uuid.uuid4())
            boot_file.write_text(cur_boot + "\n", encoding="utf-8")
            live_bit_sha = hashlib.sha256(b"live-160m-bitstream").hexdigest()
            rec_path = live_state / "deployment_record.json"
            rec_doc = {
                "schema": "opennpu.deployment.v1",
                "deployed_by_opennpu": True,
                "synthetic": False,
                "boot_id": cur_boot,
                "firmware_name": "opennpu-zcu102-160m.bit.bin",
                "shell_profile_mhz": 160,
                "board_mhz": 159.984,
                "bit_bin_sha256": live_bit_sha,
            }
            rec_path.write_text(json.dumps(rec_doc), encoding="utf-8")
            live_info = contract.verify_live_deployment(
                live_bit_sha, 159.984, state_dir=live_state, boot_id_path=boot_file,
            )
            self.assertEqual(live_info["live_bitstream_sha256"], live_bit_sha)
            self.assertEqual(live_info["live_deployment_boot_id"], cur_boot)
            # Reject mismatched bitstream SHA, wrong clock, or stale boot_id
            with self.assertRaises(RuntimeError):
                contract.verify_live_deployment(
                    hashlib.sha256(b"other").hexdigest(), 159.984, state_dir=live_state, boot_id_path=boot_file,
                )
            with self.assertRaises(RuntimeError):
                contract.verify_live_deployment(
                    live_bit_sha, 139.986, state_dir=live_state, boot_id_path=boot_file,
                )
            boot_file.write_text(str(uuid.uuid4()) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                contract.verify_live_deployment(
                    live_bit_sha, 159.984, state_dir=live_state, boot_id_path=boot_file,
                )

    def test_deployment_record_board_up_guard_preflight_fetch_multi_freq(self):
        dep = _load_script_module("deployment_record_mod", SCRIPTS / "deployment_record.py")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for prof in (125, 150, 160, 166, 170):
                fw = f"opennpu-zcu102-{prof}m.bit.bin"
                bit = root / fw
                bit_sha = _make_fake_bitstream(bit, prof)

                # 1. fetch_bitstream.sh requires --expected-sha256 for non-140M and verifies sync word
                bad_fetch = subprocess.run(
                    [str(SCRIPTS / "fetch_bitstream.sh"), "--freq-profile", str(prof), "--verify-only", str(bit)],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(bad_fetch.returncode, 0)
                ok_fetch = subprocess.run(
                    [
                        str(SCRIPTS / "fetch_bitstream.sh"),
                        "--freq-profile", str(prof),
                        "--expected-sha256", bit_sha,
                        "--verify-only", str(bit),
                    ],
                    capture_output=True, text=True, check=True,
                )
                self.assertTrue(json.loads(ok_fetch.stdout)["verified"])

                # 2. board_up.sh --dry-run succeeds with both --freq-profile and --profile <N>m / --sha256 aliases
                bad_up = subprocess.run(
                    [str(SCRIPTS / "board_up.sh"), "--dry-run", "--profile", f"{prof}m", "--bitstream", str(bit)],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(bad_up.returncode, 0)
                ok_up = subprocess.run(
                    [
                        str(SCRIPTS / "board_up.sh"),
                        "--dry-run",
                        "--profile", f"{prof}m",
                        "--sha256", bit_sha,
                        "--bitstream", str(bit),
                    ],
                    capture_output=True, text=True, check=True,
                )
                self.assertIn(f"{prof} MHz", ok_up.stdout)

                # 3. Synthetic-root deployment_record.py publish + board_guard.py dry-run validation
                syn = root / f"syn_{prof}"
                proc_dir = syn / "proc"
                (proc_dir / "sys/kernel/random").mkdir(parents=True)
                (proc_dir / "sys/kernel/random/boot_id").write_text(str(uuid.uuid4()) + "\n")
                (proc_dir / "modules").write_text("opennpu_mem 16384 0 - Live 0x0\n")
                sysfs_dir = syn / "sys"
                sysfs_dir.mkdir()
                cfg_dir = syn / "config"
                (cfg_dir / "device-tree/overlays/opennpu").mkdir(parents=True)
                (cfg_dir / "device-tree/overlays/opennpu/status").write_text("applied\n")
                fw_dir = syn / "firmware"
                fw_dir.mkdir()
                (fw_dir / fw).write_bytes(bit.read_bytes())
                state_dir = syn / "state"
                dtsi_path = syn / f"opennpu-zcu102-6port-{prof}m.dtsi"
                dtsi_path.write_text(
                    BASE_DTSI.read_text(encoding="utf-8").replace(
                        'firmware-name = "opennpu-zcu102-140m.bit.bin";',
                        f'firmware-name = "{fw}";',
                    ),
                    encoding="utf-8",
                )
                env = {
                    **os.environ,
                    "ALLOW_SYNTHETIC_ROOTS_FOR_TEST": "1",
                    "PROC_ROOT": str(proc_dir),
                    "SYSFS_ROOT": str(sysfs_dir),
                    "CONFIGFS_ROOT": str(cfg_dir),
                    "FIRMWARE_DIR": str(fw_dir),
                    "OPENNPU_STATE_DIR": str(state_dir),
                }
                subprocess.run(
                    [
                        sys.executable, "-B", str(SCRIPTS / "deployment_record.py"),
                        "--firmware-name", fw,
                        "--freq-profile", str(prof),
                        "--expected-bit-sha256", bit_sha,
                        "--bit-bin", str(bit),
                        "--dtsi", str(dtsi_path),
                        "--module-loaded-by-us",
                        "--firmware-copied-by-us",
                        "--state-dir", str(state_dir),
                    ],
                    env=env, check=True, capture_output=True, text=True,
                )
                rec = json.loads((state_dir / "deployment_record.json").read_text())
                self.assertEqual(rec["firmware_name"], fw)
                self.assertEqual(rec["shell_profile_mhz"], prof)
                self.assertEqual(rec["board_mhz"], dep.CLOCK_PROFILES[prof])
                self.assertEqual(rec["bit_bin_sha256"], bit_sha)

                subprocess.run(
                    [str(SCRIPTS / "board_down.sh"), "--dry-run", "--check-board"],
                    env=env, check=True, capture_output=True, text=True,
                )

                # Non-zero opennpu_mem refcnt MUST block teardown BEFORE overlay removal
                (proc_dir / "modules").write_text("opennpu_mem 16384 1 - Live 0x0\n")
                busy_guard = subprocess.run(
                    [str(SCRIPTS / "board_down.sh"), "--dry-run", "--check-board"],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(busy_guard.returncode, 0)
                (proc_dir / "modules").write_text("opennpu_mem 16384 0 - Live 0x0\n")

                # Tampering installed firmware must fail board_guard.py
                (fw_dir / fw).write_bytes(b"\x00" * 64)
                bad_guard = subprocess.run(
                    [str(SCRIPTS / "board_down.sh"), "--dry-run", "--check-board"],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(bad_guard.returncode, 0)

            # Negative: reject bitstream missing Xilinx 665599aa sync word
            no_sync = root / "opennpu-zcu102-160m.bit.bin"
            no_sync.write_bytes(b"\x00" * 1024)
            no_sync_sha = hashlib.sha256(no_sync.read_bytes()).hexdigest()
            dtsi160 = root / "opennpu-zcu102-6port-160m.dtsi"
            dtsi160.write_text(
                BASE_DTSI.read_text(encoding="utf-8").replace(
                    'firmware-name = "opennpu-zcu102-140m.bit.bin";',
                    'firmware-name = "opennpu-zcu102-160m.bit.bin";',
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                dep.verify_assets(no_sync, dtsi160, freq_profile=160, expected_bit_sha256=no_sync_sha)

            # Negative: preflight.sh rejects unsupported 180M profile and mismatched --freq-profile/--expected-firmware
            bad_pre1 = subprocess.run(
                [str(SCRIPTS / "preflight.sh"), "--freq-profile", "180"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_pre1.returncode, 0)
            bad_pre2 = subprocess.run(
                [
                    str(SCRIPTS / "preflight.sh"),
                    "--freq-profile", "160",
                    "--expected-firmware", "opennpu-zcu102-170m.bit.bin",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_pre2.returncode, 0)


class ResidentPlFirstTests(unittest.TestCase):
    def test_resident_copy_from_stage_optional_hash_4ctx_and_arm64_dma_trace(self):
        if not CHAIN_BIN.is_file():
            self.skipTest("Build runtime/build/opennpu-chain first")
        from opennpu.board.resident_worker import ResidentWorker

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s0 = _make_stage(root / "s0", tag=101, payload_byte=0x3C)
            s1 = _make_stage(root / "s1", tag=102, payload_byte=0xA5)
            s2 = _make_stage(root / "s2", tag=103, payload_byte=0x5F)
            lock_f = root / "hw.lock"
            quar_f = root / "quar.marker"

            cmd = [
                str(CHAIN_BIN), "serve-resident", "--mock", "--ports", "6",
                "--no-power", "--max-resident-mb", "128",
                "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
            ]
            # 1. Verify copy_from_stage + src_offset, hash_output=false, optional output_path, and 4-ctx reuse
            worker = ResidentWorker(cmd, 60)
            try:
                for sid, s in (("s0", s0), ("s1", s1), ("s2", s2)):
                    ld = worker.request(
                        "load_stage", stage_id=sid,
                        image_path=str(s["image_path"]), task_json=str(s["task_json"]),
                        expected_image_sha256=s["image_sha256"], expected_task_sha256=s["task_sha256"],
                    )
                    self.assertFalse(ld["already_loaded"])

                # Run s0 with hash_output=False and NO output_path -> skips hash & defers TO_CPU
                r0 = worker.request("run_stage", stage_id="s0", patches=[], tag=s0["tag"], power=False, hash_output=False)
                self.assertIsNone(r0["output_sha256"])
                self.assertEqual(r0["done_status"], "0x00000000")
                self.assertEqual(r0["first_err_diag"], "0x00000000")
                self.assertEqual(r0["mmu_fault_status"], "0x00000000")
                self.assertTrue(r0["quiescent"])
                self.assertGreater(r0["run_id"], 0)
                ctx0 = r0["ctx_id"]

                # Run s1 consuming s0 via copy_from_stage + src_offset + exact src_run (no disk file, hash_output=False)
                r1 = worker.request(
                    "run_stage", stage_id="s1",
                    patches=[{"offset": s1["in_off"], "bytes": s1["in_bytes"], "copy_from_stage": "s0", "src_offset": 0, "src_run": r0["run_id"]}],
                    tag=s1["tag"], power=False, hash_output=False,
                )
                self.assertIsNone(r1["output_sha256"])
                self.assertNotEqual(r1["ctx_id"], ctx0)

                # Run s2 consuming s1 via from_stage + from_offset + from_run and dumping final output with hash_output=True
                final_out = root / "final.bin"
                r2 = worker.request(
                    "run_stage", stage_id="s2",
                    patches=[{"offset": s2["in_off"], "bytes": s2["in_bytes"], "from_stage": "s1", "from_offset": 0, "from_run": r1["run_id"]}],
                    output_path=str(final_out), tag=s2["tag"], power=False, hash_output=True,
                )
                self.assertEqual(r2["output_sha256"], hashlib.sha256(final_out.read_bytes()).hexdigest())
                self.assertEqual(len(final_out.read_bytes()), s2["out_bytes"])

                # Re-run s0 (warm ctx switch across 4 HW contexts -> 0 reprograms!) and s0 again (active ctx hit!)
                r0_b = worker.request("run_stage", stage_id="s0", patches=[], tag=s0["tag"], power=False, hash_output=False)
                r0_c = worker.request("run_stage", stage_id="s0", patches=[], tag=s0["tag"], power=False, hash_output=False)
                self.assertEqual(r0_b["ctx_id"], ctx0)
                self.assertEqual(r0_c["ctx_id"], ctx0)
                self.assertGreater(r0_c["run_id"], r0["run_id"])

                st = worker.request("stats")
                self.assertEqual(st["dispatches"], 5)
                self.assertEqual(st["stage_copies"], 2)
                self.assertEqual(st["stage_copy_bytes"], s1["in_bytes"] + s2["in_bytes"])
                self.assertEqual(st["skipped_output_hashes"], 4)
                self.assertEqual(st["deferred_output_syncs"], 4)
                self.assertEqual(st["mmu_ctx_reprograms"], 3)
                self.assertEqual(st["mmu_ctx_switches"], 1)
                self.assertEqual(st["mmu_ctx_hits"], 1)
                # s0 run #1 skipped pre-sync (1), s1 run #1 (2), s2 run #1 (3), s0 run #2 HAD to pre-sync because s1 read s0!
                # s0 run #3 skipped pre-sync because s0 run #2 was unconsumed (4)!
                self.assertEqual(st["skipped_pre_output_syncs"], 4)

                # Stale src_run pointing to superseded r0["run_id"] MUST be rejected cleanly!
                with self.assertRaises(RuntimeError):
                    worker.request(
                        "run_stage", stage_id="s1",
                        patches=[{"offset": s1["in_off"], "bytes": s1["in_bytes"], "copy_from_stage": "s0", "src_offset": 0, "src_run": r0["run_id"]}],
                        tag=s1["tag"], power=False, hash_output=False,
                    )
            finally:
                worker.close()

            # 2. Verify run-chain native plan with hash_outputs=false & copy_from_stage
            plan_path = root / "plan.json"
            out_bin = root / "plan_out.bin"
            plan = {
                "hash_outputs": False,
                "stages": [
                    {
                        "stage_id": "s0",
                        "image_path": str(s0["image_path"]),
                        "task_json": str(s0["task_json"]),
                        "expected_image_sha256": s0["image_sha256"],
                        "expected_task_sha256": s0["task_sha256"],
                    },
                    {
                        "stage_id": "s1",
                        "image_path": str(s1["image_path"]),
                        "task_json": str(s1["task_json"]),
                        "expected_image_sha256": s1["image_sha256"],
                        "expected_task_sha256": s1["task_sha256"],
                    },
                ],
                "steps": [
                    {"stage_id": "s0", "tag": s0["tag"], "patches": []},
                    {
                        "stage_id": "s1", "tag": s1["tag"], "hash_output": True,
                        "output_path": str(out_bin),
                        "patches": [{"offset": s1["in_off"], "bytes": s1["in_bytes"], "copy_from_stage": "s0", "src_offset": 0}],
                    },
                ],
            }
            plan_path.write_text(json.dumps(plan, indent=2) + "\n")
            res_json = root / "plan_result.json"
            env = {**os.environ, "OPENNPU_MOCK_SYNC_TRACE": "1"}
            proc = subprocess.run(
                [
                    str(CHAIN_BIN), "run-chain", "--mock", "--ports", "6", "--no-power",
                    "--plan", str(plan_path), "--json-out", str(res_json),
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                env=env, capture_output=True, text=True, check=True,
            )
            doc = json.loads(res_json.read_text())
            self.assertTrue(doc["ok"])
            self.assertIsNone(doc["steps"][0]["output_sha256"])
            self.assertEqual(doc["steps"][1]["output_sha256"], hashlib.sha256(out_bin.read_bytes()).hexdigest())
            self.assertEqual(doc["stats"]["stage_copies"], 1)
            self.assertEqual(doc["stats"]["skipped_output_hashes"], 1)
            self.assertEqual(doc["stats"]["skipped_pre_output_syncs"], 2)
            self.assertIn("mock_dma memcpy", proc.stderr)

            # 3. Negative control: reject ambiguous from_stage + copy_from_stage
            bad_plan = root / "bad_plan.json"
            bad = json.loads(json.dumps(plan))
            bad["steps"][1]["patches"][0]["from_stage"] = "s0"
            bad_plan.write_text(json.dumps(bad))
            bad_res_json = root / "bad_plan_result.json"
            bad_proc = subprocess.run(
                [
                    str(CHAIN_BIN), "run-chain", "--mock", "--ports", "6", "--no-power",
                    "--plan", str(bad_plan), "--json-out", str(bad_res_json),
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            bad_doc = json.loads(bad_res_json.read_text())
            self.assertFalse(bad_doc["ok"])
            self.assertFalse(bad_doc["passed"])
            self.assertEqual(bad_doc["stage_id"], "s1")
            self.assertTrue(bad_doc["quiescent"])
            self.assertFalse(bad_doc["needs_board_reset"])

            # 4. Fault-isolated fail-soft receipt: injected hardware CSR error emits structured FAIL JSON
            #    with exact done_status / first_err_diag / quiescent / needs_board_reset without hanging!
            fault_json = root / "fault_result.json"
            fault_proc = subprocess.run(
                [
                    str(CHAIN_BIN), "run-chain", "--mock", "--ports", "6", "--no-power",
                    "--mock-inject-done-status", "0x1001",
                    "--mock-inject-err-diag", "0xa0000200",
                    "--plan", str(plan_path), "--json-out", str(fault_json),
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(fault_proc.returncode, 0)
            fdoc = json.loads(fault_json.read_text())
            self.assertFalse(fdoc["ok"])
            self.assertEqual(fdoc["stage_id"], "s0")
            self.assertEqual(fdoc["done_status"], "0x00001001")
            self.assertEqual(fdoc["first_err_diag"], "0xa0000200")
            self.assertTrue(fdoc["quiescent"])
            self.assertFalse(fdoc["quarantined"])
            self.assertTrue(fdoc["needs_diag_clear"])
            self.assertFalse(fdoc["needs_board_reset"])

            # 4b. Fail-Soft sticky FIRST_ERR_DIAG (0x098) clean smoke recovery via CLI + Python helper:
            #     clears sticky 0xa0000200 -> 0x00000000 cleanly and refuses busy/MMU-faulted hardware!
            from opennpu.board import runtime as rt_mod
            rec = rt_mod.recover_sticky_diag(
                CHAIN_BIN, s0["dir"],
                expected_task_sha256=s0["task_sha256"],
                mock=True, mock_inject_err_diag=0xA0000200, mock_inject_done_status=0x1001,
                lock_file=lock_f, quarantine_file=quar_f,
            )
            self.assertTrue(rec["passed"])
            self.assertEqual(rec["pre_diag"], "0xa0000200")
            self.assertEqual(rec["pre_done_status"], "0x00001001")
            self.assertEqual(rec["post_diag"], "0x00000000")
            self.assertEqual(rec["post_done_status"], "0x00000000")
            self.assertTrue(rec["quiescent"])

            # Negative: recover-sticky-diag MUST refuse when core is BUSY or MMU is faulted
            bad_rec = subprocess.run(
                [
                    str(CHAIN_BIN), "recover-sticky-diag", "--mock", "--ports", "6",
                    "--image", str(s0["image_path"]), "--task-json", str(s0["task_json"]),
                    "--mock-inject-err-diag", "0xa0000200", "--mock-inject-core-status", "0x01",
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_rec.returncode, 0)
            bad_rec_mmu = subprocess.run(
                [
                    str(CHAIN_BIN), "recover-sticky-diag", "--mock", "--ports", "6",
                    "--image", str(s0["image_path"]), "--task-json", str(s0["task_json"]),
                    "--mock-inject-err-diag", "0xa0000200", "--mock-inject-mmu-status", "0x431",
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad_rec_mmu.returncode, 0)

            # 4c. In-session serve-resident recover_sticky_diag clears sticky 0x098 and lets next stage run!
            rec_cmd = [
                str(CHAIN_BIN), "serve-resident", "--mock", "--ports", "6",
                "--no-power", "--max-resident-mb", "128",
                "--mock-inject-done-status", "0x1001", "--mock-inject-err-diag", "0xa0000200",
                "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
            ]
            p_res = subprocess.Popen(rec_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                assert p_res.stdin is not None and p_res.stdout is not None
                def _rpc(obj: dict) -> dict:
                    p_res.stdin.write(json.dumps(obj) + "\n")
                    p_res.stdin.flush()
                    return json.loads(p_res.stdout.readline())

                ld0 = _rpc({
                    "cmd": "load_stage", "stage_id": "s0",
                    "image_path": str(s0["image_path"]), "task_json": str(s0["task_json"]),
                    "expected_image_sha256": s0["image_sha256"], "expected_task_sha256": s0["task_sha256"],
                })
                self.assertTrue(ld0["ok"])
                ld1 = _rpc({
                    "cmd": "load_stage", "stage_id": "s1",
                    "image_path": str(s1["image_path"]), "task_json": str(s1["task_json"]),
                    "expected_image_sha256": s1["image_sha256"], "expected_task_sha256": s1["task_sha256"],
                })
                self.assertTrue(ld1["ok"])
                # First run hits quiescent CORE_STATUS fault -> sticky 0x098!
                fail_r = _rpc({"cmd": "run_stage", "stage_id": "s0", "patches": [], "tag": s0["tag"], "power": False, "hash_output": False})
                self.assertFalse(fail_r["ok"])
                self.assertTrue(fail_r["quiescent"])
                self.assertTrue(fail_r["needs_diag_clear"])
                self.assertFalse(fail_r["needs_board_reset"])
                # Next normal run_stage is blocked by sticky 0x098 until recovered!
                blocked_r = _rpc({"cmd": "run_stage", "stage_id": "s1", "patches": [], "tag": s1["tag"], "power": False, "hash_output": False})
                self.assertFalse(blocked_r["ok"])
                self.assertTrue(blocked_r["needs_diag_clear"])
                # Explicit clean smoke recovery clears 0x098 -> 0x00000000!
                rec_r = _rpc({"cmd": "recover_sticky_diag", "stage_id": "s0"})
                self.assertTrue(rec_r["ok"])
                self.assertTrue(rec_r["recovered"])
                self.assertEqual(rec_r["pre_diag"], "0xa0000200")
                self.assertEqual(rec_r["post_diag"], "0x00000000")
                # Subsequent model stage s1 now succeeds cleanly!
                ok_next = _rpc({"cmd": "run_stage", "stage_id": "s1", "patches": [], "tag": s1["tag"], "power": False, "hash_output": False})
                self.assertTrue(ok_next["ok"])
                self.assertEqual(ok_next["first_err_diag"], "0x00000000")
                q_r = _rpc({"cmd": "quit"})
                self.assertTrue(q_r["ok"])
            finally:
                if p_res.stdin:
                    p_res.stdin.close()
                p_res.wait(timeout=15)
                if p_res.stdout:
                    p_res.stdout.close()
            self.assertEqual(p_res.returncode, 0)

            # 5. Fault-isolated sticky MMU fault sets needs_board_reset=True cleanly and never writes illegal CTRL=2
            mmu_fault_json = root / "mmu_fault_result.json"
            mmu_proc = subprocess.run(
                [
                    str(CHAIN_BIN), "run-chain", "--mock", "--ports", "6", "--no-power",
                    "--mock-inject-mmu-status", "0x431",
                    "--plan", str(plan_path), "--json-out", str(mmu_fault_json),
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(mmu_proc.returncode, 0)
            mdoc = json.loads(mmu_fault_json.read_text())
            self.assertFalse(mdoc["ok"])
            self.assertEqual(mdoc["stage_id"], "s0")
            self.assertEqual(mdoc["mmu_fault_status"], "0x00000431")
            self.assertFalse(mdoc["quiescent"])
            self.assertTrue(mdoc["needs_board_reset"])

            # 6. Pre-arm dirty BUSY hardware (STATUS=0x01) MUST report quiescent=False & needs_board_reset=True
            busy_json = root / "busy_result.json"
            busy_proc = subprocess.run(
                [
                    str(CHAIN_BIN), "run-chain", "--mock", "--ports", "6", "--no-power",
                    "--mock-inject-core-status", "0x01",
                    "--plan", str(plan_path), "--json-out", str(busy_json),
                    "--lock-file", str(lock_f), "--quarantine-file", str(quar_f),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(busy_proc.returncode, 0)
            bdoc = json.loads(busy_json.read_text())
            self.assertFalse(bdoc["ok"])
            self.assertEqual(bdoc["stage_id"], "s0")
            self.assertEqual(bdoc["status"], "0x00000001")
            self.assertFalse(bdoc["quiescent"])
            self.assertFalse(bdoc["needs_diag_clear"])
            self.assertTrue(bdoc["needs_board_reset"])

    def test_runtime_deployment_fields_path_and_stageref_import(self):
        from opennpu.board import runtime

        ref = runtime.StageRef("stage_0", 64, 7)
        self.assertEqual((ref.stage_id, ref.offset, ref.run_id), ("stage_0", 64, 7))
        # Ensure deployment_fields has no unbound `path` NameError (check bytecode/code names)
        self.assertNotIn("path", runtime.deployment_fields.__code__.co_freevars)
        self.assertIn("path", runtime.deployment_fields.__code__.co_varnames)

    def test_preprocess_image_compatible_with_pillow_9_0_1(self):
        from types import SimpleNamespace
        from PIL import Image
        from opennpu.board import io as board_io

        # Pillow 9.0.1 (ZCU102 Ubuntu 22.04) lacks Image.Resampling; Pillow 10+ removes Image.BILINEAR.
        legacy_pil = SimpleNamespace(BILINEAR=2)
        modern_pil = SimpleNamespace(Resampling=SimpleNamespace(BILINEAR=2))
        self.assertEqual(board_io._bilinear_resample(legacy_pil), 2)
        self.assertEqual(board_io._bilinear_resample(modern_pil), 2)
        io_src = Path(board_io.__file__).read_text(encoding="utf-8")
        self.assertNotIn("Image.Resampling", io_src)

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.png"
            Image.new("RGB", (64, 48), color=(64, 128, 192)).save(img_path)
            arr = board_io.preprocess_image(img_path, size=32, resize=40)
            self.assertEqual(arr.shape, (1, 3, 32, 32))
            self.assertEqual(arr.dtype.name, "float32")

    def test_starter_pack_typing_any_and_photoreal_sr_example(self):
        from opennpu.board import starter_pack

        self.assertIn("Any", starter_pack.__dict__)
        sr_script = REPO / "examples/photoreal_1k_sr/run_photoreal_tiled_sr.py"
        sr_wire = REPO / "examples/photoreal_1k_sr/sr_wire.py"
        if not sr_script.is_file():
            return
        self.assertTrue(sr_script.is_file())
        self.assertTrue(sr_wire.is_file())
        mod = _load_script_module("opennpu_test_photoreal_sr", sr_script)
        self.assertIn("160m", mod.CLOCKS)
        self.assertEqual(mod.CLOCKS["160m"], 159.984)
        self.assertEqual(mod.PIN160, "1c33407fa08100502122652978c70210e4a99e0faa122364faa198e0bf5cf4cd")

    def test_visage_bundle_v1_and_custom_prompt_text_only_mock(self):
        import numpy as np
        from opennpu.board import visage

        if not CHAIN_BIN.is_file():
            self.skipTest("opennpu-chain not built")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "visage_bundle_v1"
            vdir = bdir / "stages/visage_image"
            ext_dir = bdir / "stages/external"
            ext_dir.mkdir(parents=True, exist_ok=True)

            stage_rels = []
            for l in range(8):
                sdir = vdir / f"stages/qwen_layer_{l:02d}"
                st = _make_stage(sdir, tag=100 + l, payload_byte=0x3F)
                # Patch task.json shapes to match (1, 24, 1024) fp32 stage expected by run_text_encoder
                t = json.loads(st["task_json"].read_text(encoding="utf-8"))
                img_bytes = 262144
                table_off = 0x1000
                cmd_off = 0x2000
                in_off = 0x4000
                io_bytes = 24 * 1024 * 4
                out_off = 0x20000
                img = bytearray(img_bytes)
                struct.pack_into("<4I", img, table_off, 0x4E315047, 2, cmd_off, 1)
                struct.pack_into("<3H", img, table_off + 16, 0, 0, 1)
                struct.pack_into("<QII5I", img, cmd_off, 2 << 56, 5, 0, out_off, 0, io_bytes, 1, io_bytes)
                # Fill output with finite non-zero fp32 0.25f (0x3e800000)
                out_arr = np.linspace(-0.5, 0.5, 24 * 1024, dtype=np.float32)
                img[out_off : out_off + io_bytes] = out_arr.tobytes()
                st["image_path"].write_bytes(img)
                isha = hashlib.sha256(img).hexdigest()
                t.update(
                    image_bytes=img_bytes,
                    image_sha256=isha,
                    output=out_off,
                    output_bytes=io_bytes,
                    output_dtype="fp32",
                    logical_output_shape=[1, 24, 1024],
                    physical_output_shape=[24, 1024],
                    inputs=[
                        {
                            "name": "x",
                            "logical_shape": [1, 24, 1024],
                            "slots": [
                                {
                                    "dtype": "fp32",
                                    "layout": "rows",
                                    "rows": 24,
                                    "pitch": 1024 * 4,
                                    "bytes": io_bytes,
                                    "physical_shape": [24, 1024],
                                    "addresses": [in_off],
                                }
                            ],
                        }
                    ],
                )
                st["task_json"].write_text(json.dumps(t, indent=2) + "\n", encoding="utf-8")
                stage_rels.append(f"stages/visage_image/stages/qwen_layer_{l:02d}/task.json")

            manifest_path = bdir / "bundle_manifest.json"
            manifest_bytes = (
                json.dumps({"schema": "opennpu.bundle.v1", "model": "recipe", "recipe": "visage_image", "stages": stage_rels}, indent=2) + "\n"
            ).encode("utf-8")
            manifest_path.write_bytes(manifest_bytes)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            np.savez(
                vdir / "bridge_constants.npz",
                qwen_pinned_input_embeds=np.zeros((1, 24, 1024), dtype=np.float32),
                qwen_pinned_prefix_ids=np.arange(10, dtype=np.int64),
                qwen_pinned_prompt_ids=np.arange(8, dtype=np.int64),
            )
            np.savez(
                ext_dir / "visage_TRAJECTORY.npz",
                text=np.ones((1, 8, 1024), dtype=np.float32),
            )
            prompt_npz = root / "alt_prompt.npz"
            np.savez(
                prompt_npz,
                qwen_pinned_input_embeds=np.full((1, 24, 1024), 0.125, dtype=np.float32),
                qwen_pinned_prefix_ids=np.arange(10, dtype=np.int64),
                qwen_pinned_prompt_ids=np.arange(8, dtype=np.int64),
            )

            env = dict(os.environ, PYTHONPATH=str(REPO / "python"), OPENNPU_WHOLENET_ROOT=str(root / "empty_legacy"))
            base_cmd = [
                sys.executable, "-B", "-m", "opennpu.board.visage",
                "--visage-dir", str(bdir),
                "--prompt-npz", str(prompt_npz),
                "--backend", "zcu102", "--mock",
                "--mode", "text-only",
                "--chain-bin", str(CHAIN_BIN),
            ]

            # 1. Default invocation MUST fail closed when BUNDLE_INTEGRITY_MANIFEST.json is absent
            p_default = subprocess.run(base_cmd + ["--out-dir", str(root / "out_default")], env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(p_default.returncode, 0)
            self.assertIn("BUNDLE_INTEGRITY_MANIFEST.json", p_default.stderr)

            # 2. Explicit --allow-unverified-bundle-v1 MUST still fail closed if SHA256SUMS is absent
            p_nosums = subprocess.run(
                base_cmd + ["--allow-unverified-bundle-v1", "--out-dir", str(root / "out_nosums")],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_nosums.returncode, 0)
            self.assertIn("SHA256SUMS", p_nosums.stderr)

            # Build complete SHA256SUMS for the compiled bundle
            sums_rows = []
            for fp in sorted(bdir.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(bdir).as_posix()
                    sums_rows.append(f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {rel}\n")
            (bdir / "SHA256SUMS").write_text("".join(sums_rows), encoding="utf-8")

            # 3. Wrong --expected-bundle-sha256 MUST fail closed
            p_badpin = subprocess.run(
                base_cmd + [
                    "--allow-unverified-bundle-v1",
                    "--expected-bundle-sha256", "0" * 64,
                    "--out-dir", str(root / "out_badpin"),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_badpin.returncode, 0)
            self.assertIn("mismatch", p_badpin.stderr)

            # 4. Explicit --allow-unverified-bundle-v1 + SHA256SUMS + exact pin succeeds with self_attested proof_source
            out_dir = root / "out"
            proc = subprocess.run(
                base_cmd + [
                    "--allow-unverified-bundle-v1",
                    "--expected-bundle-sha256", manifest_sha,
                    "--out-dir", str(out_dir),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            rec = json.loads((out_dir / "VISAGE_E2E_RECEIPT_zcu102_mock_text-only.json").read_text(encoding="utf-8"))
            self.assertTrue(rec["passed"])
            self.assertFalse(rec["silicon_qualified"])
            self.assertEqual(rec["proof_source"], "self_attested")
            self.assertTrue(rec["custom_prompt"])
            self.assertTrue(rec["text_encoder"]["custom_prompt"])
            self.assertIsNone(rec["text_encoder"]["metrics_vs_pinned_ref"])
            self.assertEqual(rec["stages_executed"], 8)
            self.assertIsNotNone(rec["trajectory_sha256"])

    def test_zcu102_clock_auto_detect_and_conflict_rejection(self):
        from types import SimpleNamespace
        from opennpu import api, dispatch

        with tempfile.TemporaryDirectory() as td:
            rec_path = Path(td) / "deployment_record.json"
            old_env = os.environ.get("OPENNPU_DEPLOYMENT_RECORD")
            try:
                # 1. Missing deployment record -> falls back to default 139.986 MHz
                os.environ["OPENNPU_DEPLOYMENT_RECORD"] = str(rec_path)
                mhz, src, ov = api._resolve_clock("zcu102", None)
                self.assertAlmostEqual(mhz, 139.986007, places=3)
                self.assertEqual(src, "opennpu_v1")
                self.assertFalse(ov)

                # 2. Live 160m deployment record -> auto-detects 159.984 MHz without user override
                rec_path.write_text(json.dumps({"profile": "160m", "board_mhz": 159.984}) + "\n", encoding="utf-8")
                mhz, src, ov = api._resolve_clock("zcu102", None)
                self.assertAlmostEqual(mhz, 159.984, places=3)
                self.assertEqual(src, "deployment_record")
                self.assertFalse(ov)
                clk_meta = dispatch._clock(SimpleNamespace(freq_mhz=mhz, clock_source=src, clock_override=ov))
                self.assertEqual(clk_meta["clock_source"], "deployment_record")
                self.assertFalse(clk_meta["clock_override_unverified"])

                # 3. Matching explicit --freq-mhz 160.0 (within 0.5 MHz) -> accepted & confirmed
                mhz, src, ov = api._resolve_clock("zcu102", 160.0)
                self.assertAlmostEqual(mhz, 160.0, places=3)
                self.assertEqual(src, "deployment_record_confirmed")
                self.assertFalse(ov)

                # 4. Conflicting explicit --freq-mhz 139.986 vs live 159.984 -> rejected with ValueError
                with self.assertRaisesRegex(ValueError, "conflicts with live deployment record"):
                    api._resolve_clock("zcu102", 139.986)
            finally:
                if old_env is None:
                    os.environ.pop("OPENNPU_DEPLOYMENT_RECORD", None)
                else:
                    os.environ["OPENNPU_DEPLOYMENT_RECORD"] = old_env


if __name__ == "__main__":
    unittest.main()
