# SPDX-License-Identifier: Apache-2.0
"""Six-step ZCU102 reproduction. Mock receipts can never qualify as silicon."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path

from . import contract
from .runners import BOARD, RUNTIME, runner_path
from .prebuilt import REQUIRED, FIRMWARE


SCRIPTS = BOARD / "scripts"
FIXTURE = RUNTIME / "llama_backend/fixtures/q4_0_gemv_t1"
VERIFIER = Path(__file__).resolve().parents[1] / "verifier" / "symmem.py"
STATE = Path("/run/opennpu")
QUARANTINE = (STATE / "markers" / "dma_uncertain.json", STATE / "markers" / "dma_uncertain.marker")
# OpenNPU v1.0 Wire-ABI hardware constants
MMU_ID = "0x4e324d55"
IDENTITY = dict(core_magic="0x4e315042", mmu_id=MMU_ID, mmu_cap="0x64280100",
                n_ports=6, expected_ports=6, pa_w=40, n_ctx=4, n_tbl=256,
                init_done=True, mmu_status="0x00000400")
# The real selftest needs a high-DDR/low-DDR stitch and a separate RO fault.
STITCH = "smoke_high_ddr_stitch"
POISON = "smoke_ro_guard"
STAGE0_HASHES = {
    STITCH: {
        "image.bin": "170d5df43a9c561533e0cf27d8050ced18b408ef58d44fa7b8aaa49ab7a14a04",
        "task.json": "39fef3b679ec19952370dd993ffbb7b9c583571bd1e4c39af4f81b7c21203959",
        "expected_output.bin": "94a78e68c431fbc665ab4bd251273cfb9eb3623fa4ab6557d160b9b4e67cf5e0",
    },
    POISON: {
        "image.bin": "3ced2accd848e4be1b192a6d10c92f37b3e84d6aabad7adf9e3ecc561b39b5bb",
        "task.json": "9e90b31f01789548b96980b69da4e2f5004c6248e52a81186a93d173666f8b73",
        "expected_output.bin": "6c03e941449ed0d702e46947fcfc5ce361f3f1ed16fa2063e5e8165bf355625f",
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(doc, **fields):
    for key, value in fields.items():
        actual = doc.get(key)
        require(type(actual) is type(value) and actual == value,
                f"{key} expected {value!r}, got {actual!r}")


def positive(value):
    return type(value) is int and value > 0


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate JSON key {k}")
        result[k] = v
    return result


def read(path):
    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(type(doc) is dict, f"invalid object in {path.name}")
    json.dumps(doc, allow_nan=False)
    return doc


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"missing regular file {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def lock(stack, path, *, device=False):
    flags = os.O_NONBLOCK if device else os.O_CREAT
    fd = os.open(path, flags | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stack.callback(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def boot_id():
    return str(uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()))


def quiescent():
    module = Path("/sys/module/opennpu_mem")
    if module.exists():
        require(int((module / "refcnt").read_text()) == 0, "opennpu_mem is in use")
    device = Path("/dev/opennpu_mem")
    if device.exists():
        with ExitStack() as stack:
            lock(stack, device, device=True)


def parse_args():
    p = argparse.ArgumentParser(prog="python -m opennpu.board.repro_zcu102", description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mock", dest="board", action="store_false", help="host CI (default)")
    mode.add_argument("--board", action="store_true", help="live PL setup and teardown, root required")
    p.set_defaults(board=False)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--candidate-id", default="opennpu-v1.0.0")
    p.add_argument("--owner", help="login to own the board devices (required for --board)")
    p.add_argument("--runner-bin", type=Path, help="prebuilt unified C11 runner")
    p.add_argument("--bundle-dir", type=Path, default=FIXTURE,
                   help="single-stage image.bin, task.json and expected_out.bin (RTL golden)")
    p.add_argument("--stage0-dir", type=Path, default=BOARD / "fixtures")
    p.add_argument("--freq-profile", type=int, choices=sorted(contract.CLOCKS), default=contract.DEFAULT_FREQ_PROFILE,
                   help="Shell frequency profile in MHz (125/140/150/160/166/170, default 140)")
    p.add_argument("--bitstream", type=Path, help="check path against the pinned hardware package")
    p.add_argument("--expected-bit-sha256", help="additional independent firmware pin (required for non-140M profiles)")
    p.add_argument("--expected-design-id", default=MMU_ID, help="expected MMU ID (hex)")
    p.add_argument("--verifier", type=Path, default=VERIFIER, help="must match the packaged verifier")
    p.add_argument("--repeat", type=int, help="dispatch count (board default 2000, mock 1)")
    p.add_argument("--inject-fail-step", type=int, choices=range(1, 7), help="mock only")
    a = p.parse_args()
    if a.board and (not a.owner or a.inject_fail_step):
        p.error("--board requires --owner LOGIN and forbids --inject-fail-step")
    if not a.candidate_id.strip():
        p.error("--candidate-id must not be empty")
    if a.repeat is None:
        a.repeat = 2000 if a.board else 1
    if not 1 <= a.repeat <= 100000:
        p.error("--repeat must be in 1..100000")
    return a


def verify_fixture(tag, src, out):
    """Authenticate and stage the same bytes checked for the hardware self-test."""
    from ..verifier.symmem import verify_binary_program

    pins = STAGE0_HASHES[tag]
    payload = {}
    for name, pin in pins.items():
        path = src / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 20 << 20,
                f"missing or invalid {tag}/{name}")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == pin, f"bad {tag}/{name}")
        payload[name] = data
    task = json.loads(payload["task.json"], object_pairs_hook=unique)
    check(task, image_sha256=pins["image.bin"], image_bytes=len(payload["image.bin"]),
          expected_sha256=pins["expected_output.bin"], output_bytes=len(payload["expected_output.bin"]))
    # The sealed loader clears tags at task_start. These two independently
    # pinned images predate the compiler's extra first-load invalidation.
    report = verify_binary_program(payload["image.bin"], task, task_start_clears_tags=True)
    check(report, passed=True, non_circular=True, output_ddr_100pct_written=True,
          image_sha256=pins["image.bin"])
    publish(out / f"step2_verify_{tag}.json", dict(report, task_start_clears_tags=True))
    dst = out / tag
    dst.mkdir(mode=0o700)
    for name, data in payload.items():
        with (dst / name).open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    sync_directory(dst)


def prepare_task(bundle, dst, verify):
    """Change only the proven output span, forcing every byte to differ."""
    image = bundle / "image.bin"
    task = read(bundle / "task.json")
    golden = bundle / "expected_out.bin"
    image_hash, expected_hash = sha(image), sha(golden)
    out, size = task["output"], task["output_bytes"]
    require(type(out) is int and out >= 0 and positive(size), "invalid output span")
    check(task, image_sha256=image_hash, image_bytes=image.stat().st_size)
    require(size == golden.stat().st_size and out + size <= task["image_bytes"],
            "expected_out.bin size or output extent mismatch")
    if (bundle / "sim_receipt.json").exists():
        evidence = read(bundle / "sim_receipt.json")
        check(evidence, passed=True)
        check(evidence["sim"], out_sha256=expected_hash, verilator_returncode=0)
    verify(bundle, image_hash, "source")
    dst.mkdir()
    shutil.copyfile(golden, dst / "expected_out.bin")
    require(sha(dst / "expected_out.bin") == expected_hash, "golden changed")
    shutil.copyfile(image, dst / "image.bin")
    require(sha(dst / "image.bin") == image_hash, "source changed")
    inverse = bytes(255 - b for b in range(256))
    with (dst / "expected_out.bin").open("rb") as src, (dst / "image.bin").open("r+b") as f:
        f.seek(out)
        for block in iter(lambda: src.read(1024 * 1024), b""):
            f.write(block.translate(inverse))
    task["image_sha256"] = sha(dst / "image.bin")
    publish(dst / "task.json", task)
    verify(dst, task["image_sha256"], "poisoned")
    return dict(source_image_sha256=image_hash, poisoned_image_sha256=task["image_sha256"],
                golden_sha256=expected_hash, output=out, output_bytes=size,
                store_span_only_poison=True)


class Repro:
    def __init__(self, args, stack):
        self.a = args
        self.stack = stack
        self.fleet_lock = stack.enter_context(ExitStack())
        self.live = args.board
        self.mode = "board" if self.live else "mock"
        self.down_needed = False
        self.unsafe = False
        self.step = 1
        self.runner = args.runner_bin
        self.env = os.environ.copy()
        for key in ("OPENNPU_HARDWARE_PACKAGE", "OPENNPU_STATE_DIR", "OPENNPU_HW_LOCK_FD", "SYSFS_ROOT",
                    "DEV_ROOT", "ALLOW_SYNTHETIC_ROOTS_FOR_TEST", "PYTHONOPTIMIZE"):
            self.env.pop(key, None)
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        out = args.out_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        lock(stack, out / ".repro.lock")
        if self.live:
            lock(stack, Path("/var/lock/opennpu_zcu102_repro.lock"))
        self.path = Path(tempfile.mkdtemp(dir=out, prefix="run-"))
        self.task = self.path / "dispatch"
        self.summary = out / "REPRO_RECEIPT.json"
        self.metadata = dict(run_id=self.path.name, execution_mode=self.mode)
        self.receipt = dict(self.metadata, schema="opennpu.repro.v1",
                            candidate_id=args.candidate_id, run_dir=self.path.name,
                            eligible_for_silicon_gate=False, all_steps_passed=False,
                            runner_cleanup_verified=False, os_continuity_verified=False,
                            boot_id_unchanged=False, steps_completed=[])

    def run(self, log, argv, timeout=None, *, board_lock=None):
        env, pass_fds = self.env, ()
        if board_lock is not None:
            env = dict(env, OPENNPU_HW_LOCK_FD=str(board_lock))
            pass_fds = (board_lock,)
        with (self.path / log).open("xb") as f:
            rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT,
                                timeout=timeout, env=env, pass_fds=pass_fds).returncode
            f.flush()
            os.fsync(f.fileno())
        require(rc == 0, f"{Path(argv[0]).name} returned {rc}, see {self.path / log}")

    def record(self, name, **fields):
        publish(self.path / name, dict(self.metadata, step=self.step, passed=True, **fields))

    def verify(self, bundle, digest, tag):
        log = f"step2_verify_{tag}.json"
        self.run(log, [sys.executable, "-B", "-m", "opennpu.verifier.symmem", bundle])
        check(read(self.path / log), passed=True, non_circular=True,
              output_ddr_100pct_written=True, image_sha256=digest)

    def preflight(self):
        arch, kernel = platform.machine(), platform.release()
        before = self.receipt["boot_id_before"] = boot_id()
        avail = re.search(r"^MemAvailable:\s*(\d+)", Path("/proc/meminfo").read_text(), re.M)
        require(avail, "MemAvailable unavailable")
        kib = int(avail[1])
        if self.live:
            require(os.geteuid() == 0, "live board setup requires a root shell")
            require(arch == "aarch64" and kernel.startswith("5.15."), "expected ARM64 Linux 5.15")
            require(kib >= 1048576, "board_up requires >= 1024 MiB available")
            require(Path("/sys/class/fpga_manager/fpga0/state").is_file(), "fpga0 unavailable")
            for tool in ("make", "dtc", "insmod", "rmmod", "flock"):
                require(shutil.which(tool), f"missing {tool}")
        self.runner = runner_path("run", self.runner)
        self.runner = self.runner.resolve()
        require(os.access(self.runner, os.X_OK), f"missing executable {self.runner}")
        self.receipt["runner_sha256"] = sha(self.runner)
        self.record("step1_preflight.json", arch=arch, kernel=kernel, mem_available_kib=kib,
                    runner_sha256=self.receipt["runner_sha256"], boot_id_before=before)

    def hashes(self):
        require(sha(self.a.verifier) == sha(VERIFIER), "verifier differs from packaged verifier")
        self.run("step2_symmem.log", [sys.executable, "-B", "-m", "opennpu.verifier.symmem", "--self-test"])
        check(read(self.path / "step2_symmem.log"), positive_control_passed=True,
              all_100pct_fail_closed=True, intercepted_count=19, total_fault_cases=19)
        expected_fw = contract.firmware_name_for_profile(self.a.freq_profile)
        fw = self.a.bitstream or (BOARD / "bitstream" / expected_fw)
        require(fw.name == expected_fw, f"unexpected firmware name (expected {expected_fw})")
        self.env["OPENNPU_BITSTREAM"] = str(fw.resolve())
        self.env["OPENNPU_FREQ_PROFILE"] = str(self.a.freq_profile)
        require(fw.is_file(), "install the release asset with scripts/fetch_bitstream.sh --local-file PATH")
        digest = sha(fw)
        if self.a.freq_profile == contract.DEFAULT_FREQ_PROFILE:
            require((fw.stat().st_size, digest) == REQUIRED[FIRMWARE], "firmware binding mismatch")
            if self.a.expected_bit_sha256:
                require(digest == self.a.expected_bit_sha256.lower(), "bitstream pin mismatch")
        else:
            require(contract.is_digest((self.a.expected_bit_sha256 or "").lower()),
                    f"non-140M profile {self.a.freq_profile} MHz requires explicit --expected-bit-sha256")
            require(digest == self.a.expected_bit_sha256.lower(), "bitstream pin mismatch")
            self.env["OPENNPU_EXPECTED_BIT_SHA256"] = digest
        with fw.open("rb") as f:
            require(bytes.fromhex("665599aa") in f.read(256), "missing bitstream sync word")
        require(self.a.expected_design_id.lower() == MMU_ID, "unexpected design ID pin")
        self.receipt["bitstream_sha256"] = digest
        self.receipt["shell_profile_mhz"] = self.a.freq_profile
        self.receipt["board_mhz"] = contract.expected_clock_mhz(self.a.freq_profile)
        self.task_info = prepare_task(self.a.bundle_dir, self.task, self.verify)
        for tag in STAGE0_HASHES:
            verify_fixture(tag, self.a.stage0_dir / tag, self.path)
        self.record("step2_build_hashes.json", bitstream_sha256=digest,
                    shell_profile_mhz=self.a.freq_profile,
                    board_mhz=contract.expected_clock_mhz(self.a.freq_profile),
                    symmem_selftest="executed_pass", task=self.task_info, stage0=STAGE0_HASHES)


    def driver(self, command, extra=(), dma=0):
        raw = self.path / f"step{self.step}_{command}.json"
        argv = [self.runner, command, "--expected-ports", "6", "--pa-w", "40", "--uio", "auto",
                "--json-out", raw, *extra]
        if not self.live:
            argv.append("--mock")
        require(sha(self.runner) == self.receipt["runner_sha256"], "runner changed")
        # A killed runner or uncertain DMA must never be followed by blind teardown.
        self.unsafe = bool(dma)
        if self.live and dma:
            # The fleet owns the JSON marker. The chain owns the separate
            # .marker file, which must stay absent even for inherited locks.
            marker, chain_marker = QUARANTINE
            require(not os.path.lexists(chain_marker), "unresolved chain quarantine")
            with marker.open("x") as f:
                json.dump(dict(self.metadata, state="in_flight", command=command), f)
                f.flush()
                os.fsync(f.fileno())
            sync_directory(marker.parent)
        self.run(f"step{self.step}_{command}.log", argv, timeout=300,
                 board_lock=self.board_lock if self.live else None)
        d = read(raw)
        check(d, mode=command, passed=True, mock=not self.live, pa_w=40)
        if dma:
            check(d, dma_begin_count=dma, dma_end_count=dma)
            if self.live:
                require(not os.path.lexists(chain_marker), "unresolved chain quarantine")
                check(read(marker), run_id=self.metadata["run_id"], state="in_flight", command=command)
                marker.unlink()
                sync_directory(marker.parent)
        self.unsafe = False
        return d

    def setup(self):
        opts = ["--dry-run", "--freq-profile", str(self.a.freq_profile)]
        if self.live:
            quiescent()
            opts = ["--execute", "--owner", self.a.owner, "--freq-profile", str(self.a.freq_profile)]
            self.receipt["board_setup_started"] = True
        if self.a.freq_profile != contract.DEFAULT_FREQ_PROFILE:
            opts.extend(["--expected-bit-sha256", self.receipt["bitstream_sha256"]])
        self.run("step3_board_up.log", [SCRIPTS / "board_up.sh", *opts])
        if self.live:
            # Exclude both the resident and fleet runners. Teardown takes hw.lock itself.
            lock(self.stack, STATE / "zcu102.lock")
            self.board_lock = lock(self.fleet_lock, STATE / "hw.lock")
            for marker in QUARANTINE:
                require(not os.path.lexists(marker), "unresolved DMA quarantine")
        self.down_needed = True
        state = None
        if self.live:
            state = Path("/sys/class/fpga_manager/fpga0/state").read_text().strip()
            require(state == "operating", f"FPGA state {state}")
        identity = self.driver("verify-mmu-id")
        check(identity, **IDENTITY)
        self.receipt["pl_design_id"] = identity["mmu_id"]
        self.record("step3_fpga_program.json", fpga_state=state, hardware_programmed=self.live,
                    pl_design_id=identity["mmu_id"], capability=identity["mmu_cap"])

    def selftest(self):
        args = ["--mem-backend", "opennpu_mem"]
        rails = None
        if self.live:
            require(Path("/dev/opennpu_mem").is_char_device(), "allocator missing")
            rails = sum(bool(re.fullmatch("ina226(?:_.*)?", p.read_text().strip().lower()))
                        for p in Path("/sys/class/hwmon").glob("hwmon*/name"))
            require(rails == 18, f"expected 18 INA226 rails, found {rails}")
            stitch, poison = self.path / STITCH, self.path / POISON
            for tag, files in STAGE0_HASHES.items():
                for name, pin in files.items():
                    require(sha(self.path / tag / name) == pin, f"changed {tag}/{name}")
            args.extend(["--image", stitch / "image.bin", "--task-json", stitch / "task.json",
                         "--expected-out", stitch / "expected_output.bin",
                         "--poison-image", poison / "image.bin",
                         "--poison-task-json", poison / "task.json"])
        result = self.driver("selftest-segmmu", args, dma=3)
        check(result, loopback_passed=True, loopback_byte_exact=True, ro_fault_caught=True,
              ro_fault_cleared=True, p3_recovery_passed=True, post_selftest_clean_entry_ready=True,
              p3_done_status="0x00000000", p3_first_err_diag="0x00000000")
        require(positive(result["high_ddr_slots"]) and positive(result["rw_slots"]),
                "missing high-DDR or RW segments")
        if self.live:
            golden = STAGE0_HASHES[STITCH]["expected_output.bin"]
            check(result, loopback_sha256=golden, p3_sha256=golden)
        self.record("step4_mem_mmu_init.json", dma_begin_count=result["dma_begin_count"],
                    dma_end_count=result["dma_end_count"], cleanup_ok=True,
                    segmmu_selftest="passed", ina226_rails_detected=rails)

    def inference(self):
        args = ["--image", self.task / "image.bin", "--task-json", self.task / "task.json",
                "--mem-backend", "opennpu_mem", "--repeat", str(self.a.repeat)]
        if self.live:
            args.extend(["--expected-out", self.task / "expected_out.bin"])
        else:
            args.append("--no-power")
        d = self.driver("run-task", args, dma=self.a.repeat)
        self.receipt["runner_cleanup_verified"] = True
        check(d, backend="opennpu_mem", repeat=self.a.repeat, done_status="0x00000000",
              first_err_diag="0x00000000", byte_exact_match=True if self.live else None)
        require(positive(d["task_cycles"]), "missing runner cycles")
        if self.live:
            check(d, sha256=self.task_info["golden_sha256"], power_degraded=False,
                  power_missing_samples=0, power_rail_count=18)
            require(positive(d["power_sample_count"]), "no INA226 samples")
            for key in ("power_w", "power_duration_s"):
                v = d[key]
                require(type(v) in (int, float) and math.isfinite(v) and v > 0, f"invalid {key}")
        else:
            check(d, power_sample_count=0, power_rail_count=0)
        self.record("step5_ina226.json", telemetry_measured=self.live, rails_sampled=d["power_rail_count"],
                    sample_count=d["power_sample_count"],
                    total_power_mw=d["power_w"] * 1000 if self.live else None)
        self.record("step5_inference_receipt.json", dma_begin_count=d["dma_begin_count"],
                    dma_end_count=d["dma_end_count"], cleanup_ok=True, repeat=d["repeat"],
                    hw_cycles=d["task_cycles"] if self.live else None,
                    tensor_match=d["byte_exact_match"], **self.task_info)

    def teardown(self):
        self.down_needed = False
        self.receipt["board_down"] = "failed"
        self.fleet_lock.close()
        self.run("step6_board_down.log", [SCRIPTS / "board_down.sh",
                                         "--execute" if self.live else "--dry-run"])
        self.receipt["board_down"] = "executed" if self.live else "dry-run"

    def continuity(self):
        self.teardown()
        after = self.receipt["boot_id_after"] = boot_id()
        require(after == self.receipt["boot_id_before"], "boot ID changed")
        self.receipt.update(boot_id_unchanged=True, os_continuity_verified=True,
                            boot_id_continuity_mode="kernel_boot_id")
        self.record("step6_continuity.json", boot_id_unchanged=True,
                    board_down=self.receipt["board_down"])

    def publish_receipt(self):
        # The output root is only the latest result. Each run keeps its own copy.
        publish(self.path / self.summary.name, self.receipt)
        publish(self.summary, self.receipt)

    def execute(self):
        try:
            steps = (self.preflight, self.hashes, self.setup, self.selftest,
                     self.inference, self.continuity)
            for self.step, action in enumerate(steps, 1):
                print(f"[step {self.step}/6] {action.__name__} ({self.mode})", flush=True)
                require(self.step != self.a.inject_fail_step, "injected failure")
                action()
                self.receipt["steps_completed"].append(self.step)
            self.receipt.update(all_steps_passed=True, eligible_for_silicon_gate=self.live)
            self.publish_receipt()
        except (Exception, KeyboardInterrupt) as exc:
            self.receipt.update(failed_step=self.step, all_steps_passed=False,
                                eligible_for_silicon_gate=False, error=str(exc))
            if self.live and self.down_needed:
                if self.unsafe:
                    self.receipt["board_down"] = "skipped: DMA unconfirmed, preserve state"
                else:
                    try:
                        self.teardown()
                    except Exception as cleanup:
                        self.receipt["teardown_error"] = str(cleanup)
            try:
                self.receipt["boot_id_after"] = boot_id()
            except (ValueError, OSError):
                self.receipt["boot_id_after"] = None
            self.publish_receipt()
            raise
        print(f"[done] 6/6 steps passed ({self.mode}), boot ID unchanged. {self.summary}")


if __name__ == "__main__":
    try:
        with ExitStack() as resources:
            Repro(parse_args(), resources).execute()
    except (Exception, KeyboardInterrupt) as error:
        sys.exit(f"Reproduction failed: {error}")

