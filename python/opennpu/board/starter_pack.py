"""Run independent prebuilt tasks. A passing mock establishes transport only.

A starter PACK_MANIFEST.json binds "pack" ("7bin" or "4wave"), "files"
(relative POSIX path to SHA-256) and a nonempty ordered list "tasks".
Each task has a unique "id" and "task_json", "image_bin", "expected_out_bin"
paths into files. Each entry denotes one dispatch with embedded input.
Use raw expected bytes, not a NumPy container. Subsets are allowed and
the receipt covers only the listed tasks. No throughput is extrapolated.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from . import contract as hw
from .runtime import inspect_program, power_summary, stage_power_fields
from .portable_models import load_pack
from .runners import BOARD, RUNTIME, runner_path


MAX_IMAGE_BYTES_C = 512 * 1024 * 1024
MAX_TASK_JSON_BYTES_C = 1 * 1024 * 1024
SUBPROC_TIMEOUT_S = 300
SYNTHETIC_ENV_KEYS = ('SYSFS_ROOT', 'PROC_ROOT', 'DEV_ROOT', 'CONFIGFS_ROOT', 'PROC_ZONEINFO', 'SYS_UIO_ROOT', 'ALLOW_SYNTHETIC_ROOTS_FOR_TEST')


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run_cli_json(
    cmd: list[str],
    json_out: Path,
    timeout_s: int = SUBPROC_TIMEOUT_S,
    *,
    mock: bool,
    uncertain_marker: Path | None,
    tag: str,
    lock_fd=None,
) -> dict[str, Any]:
    """Execute opennpu-run with bounded timeout, persistent DMA containment marker, and structured errors."""
    full_cmd = cmd + ['--json-out', str(json_out)]
    child = {}
    if not mock:
        if lock_fd is None or uncertain_marker is None:
            raise RuntimeError('live runner needs a locked lifecycle descriptor and DMA marker')
        fd = lock_fd.fileno()
        child = dict(pass_fds=(fd,), env=dict(os.environ,
                     OPENNPU_HW_LOCK_FD=str(fd), OPENNPU_STATE_DIR=str(uncertain_marker.parent.parent)))
    if not mock and uncertain_marker is not None:
        hw.write_json(uncertain_marker, dict(state='in_flight', pid=os.getpid(), tag=tag, cmd=full_cmd))
    try:
        p = subprocess.run(full_cmd, capture_output=True, text=True, timeout=timeout_s, **child)
    except subprocess.TimeoutExpired as exc:
        if not mock and uncertain_marker is not None:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_timeout', pid=os.getpid(), tag=tag, timeout_s=timeout_s))
        return dict(_rc=124, passed=False, error=f'timeout_after_{timeout_s}s', _stderr=str(exc)[-300:])
    except OSError as exc:
        if not mock and uncertain_marker is not None:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_oserror', pid=os.getpid(), tag=tag, error=str(exc)))
        return dict(_rc=127, passed=False, error=f'exec_error: {exc}')
    if not json_out.is_file():
        if not mock and uncertain_marker is not None:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_missing_json', pid=os.getpid(), tag=tag, rc=p.returncode))
        return dict(_rc=p.returncode if p.returncode != 0 else 1, passed=False, error='missing_json_output', _stderr=p.stderr.strip()[-400:])
    try:
        doc = json.loads(json_out.read_text(encoding='utf-8'))
    except Exception as exc:
        if not mock and uncertain_marker is not None:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_bad_json', pid=os.getpid(), tag=tag, rc=p.returncode))
        return dict(_rc=p.returncode if p.returncode != 0 else 1, passed=False, error=f'malformed_json: {exc}')
    if not isinstance(doc, dict):
        if not mock and uncertain_marker is not None:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_nondict', pid=os.getpid(), tag=tag, rc=p.returncode))
        return dict(_rc=1, passed=False, error='non_dict_json')
    doc['_rc'] = p.returncode
    if p.stderr.strip():
        doc['_stderr'] = p.stderr.strip()[-400:]
    if not mock and uncertain_marker is not None:
        if p.returncode == 0 and doc.get('passed') is True:
            uncertain_marker.unlink(missing_ok=True)
            sync_directory(uncertain_marker.parent)
        else:
            hw.write_json(uncertain_marker, dict(state='uncertain_dma_failed_exit', pid=os.getpid(), tag=tag, rc=p.returncode, error=doc.get('error')))
    return doc


def prepare(root, doc, pack):
    tasks = doc.get('tasks')
    if doc['pack'] != pack or not isinstance(tasks, list) or not tasks:
        raise ValueError(f'expected a {pack} pack with a nonempty tasks array')
    ids = set()
    for row in tasks:
        key = row['id']
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError('expected unique nonempty task ids')
        ids.add(key)
        names = [row[k] for k in ('task_json', 'image_bin', 'expected_out_bin')]
        if any(n not in doc['files'] for n in names):
            raise ValueError(f'{key} references a path outside the pack manifest')
        task, image, reference = (root / n for n in names)
        if task.stat().st_size > MAX_TASK_JSON_BYTES_C or image.stat().st_size > MAX_IMAGE_BYTES_C:
            raise ValueError(f'{key} exceeds single-runner input limits')
        meta = hw.read_json(task)
        if (meta['image_bytes'] != image.stat().st_size or meta['image_sha256'] != doc['files'][names[1]]
                or meta['output_bytes'] != reference.stat().st_size
                or meta.get('expected_sha256', doc['files'][names[2]]) != doc['files'][names[2]]):
            raise ValueError(f'{key} task metadata does not match pack files')
        layout = inspect_program(image.read_bytes(), meta)
        yield key, names, layout['min_writable_slot']


def lock_board(stack, report, runner):
    if platform.machine().lower() not in ('arm64', 'aarch64'):
        raise ValueError('--hardware requires a ZCU102 with native AArch64 executables')
    if any(k in os.environ for k in (*SYNTHETIC_ENV_KEYS, 'OPENNPU_STATE_DIR', 'OPENNPU_HW_LOCK_FD')):
        raise ValueError('hardware requires the standard system device and lifecycle paths')
    hw.require_native(runner)
    build = Path(os.getenv('OPENNPU_ARM64_BUILD_SHAS', RUNTIME / 'build/BOARD_BUILD_SHAS.json'))
    record = hw.verify_build(build)
    if hw.digest(runner) != record['runner_bin_sha256']:
        raise ValueError('runner binary differs from the verified board build')
    state = Path('/run/opennpu')
    lock = stack.enter_context(os.fdopen(os.open(state / 'hw.lock', os.O_RDWR | os.O_NOFOLLOW), 'r+b'))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any(os.path.lexists(d / f) for d in (state, state / 'markers')
           for f in ('dma_uncertain.marker', 'dma_uncertain.json')):
        raise ValueError('unresolved DMA quarantine')
    path = state / 'deployment_record.json'
    info = hw.read_json(path)
    fw_name = info.get('firmware_name')
    if not isinstance(fw_name, str):
        raise ValueError('deployment record missing firmware_name')
    profile = hw.parse_firmware_profile(fw_name)
    exp_mhz = hw.expected_clock_mhz(profile)
    exp_bit_sha = record['bitstream_sha256']
    valid_dtsi_shas = {record['dtsi_sha256']}
    if profile == hw.DEFAULT_FREQ_PROFILE:
        valid_dtsi_shas.add(hw.digest(BOARD / 'dts/opennpu-zcu102-6port.dtsi'))
    if (info.get('schema') != 'opennpu.deployment.v1'
            or info.get('deployed_by_opennpu') is not True or info.get('synthetic') is not False
            or info.get('boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            or info.get('overlay_name') != 'opennpu'
            or info.get('bit_bin_sha256') != exp_bit_sha
            or info.get('dtsi_sha256') not in valid_dtsi_shas
            or record.get('board_mhz') != exp_mhz
            or (info.get('shell_profile_mhz') is not None and info.get('shell_profile_mhz') != profile)
            or (info.get('board_mhz') is not None and info.get('board_mhz') != exp_mhz)):
        raise ValueError(f'requires a current verified {profile} MHz deployment matching the board build')
    report.update(board_build_sha256=hw.digest(build), deployment_record_sha256=hw.digest(path),
                  shell_profile_mhz=profile, board_mhz=exp_mhz)
    return lock, state / 'markers/dma_uncertain.json'


def execute(args, result):
    runner = runner_path('run', args.runner_bin)
    root = args.pack_dir
    manifest = root / 'PACK_MANIFEST.json'
    doc = load_pack(root, args.expected_sha256)
    tasks = list(prepare(root, doc, result['pack']))
    if not runner.is_file():
        raise ValueError('build the canonical worker with make -C runtime')
    result.update(manifest_sha256=hw.digest(manifest), runner_sha256=hw.digest(runner), task_count=len(tasks))
    with ExitStack() as stack:
        lock, marker = (None, None) if args.mock else lock_board(stack, result, runner)
        for i, (key, names, ro) in enumerate(tasks):
            if (hw.digest(runner) != result['runner_sha256']
                    or any(hw.digest(root / n) != doc['files'][n] for n in names)):
                raise ValueError(f'{key} input or runner changed')
            command = [str(runner), 'run-task', '--expected-ports', '6', '--uio', 'auto',
                       '--pa-w', '40', '--mem-backend', 'opennpu_mem', '--ro-slots', str(ro),
                       '--task-json', str(root / names[0]), '--image', str(root / names[1]),
                       '--expected-out', str(root / names[2]), '--repeat', str(args.repeat)]
            if args.mock:
                command.extend(['--mock', '--mock-ports', '6', '--no-power'])
            raw = args.out_dir / f'raw-{i:04d}.json'
            row = run_cli_json(command, raw, mock=args.mock, lock_fd=lock, uncertain_marker=marker, tag=key)
            cycles, _ = hw.unit_cycles(row, args.repeat)
            if (row['_rc'] or row.get('passed') is not True or row.get('mock') is not args.mock
                    or row.get('mode') != 'run-task' or row.get('backend') != 'opennpu_mem'
                    or row.get('pa_w') != 40 or row.get('ro_slots') != ro or not cycles
                    or not row.get('dma_begin_count') or row['dma_begin_count'] != row.get('dma_end_count')
                    or any(row.get(k) != '0x00000000' for k in ('mmu_fault_status', 'done_status', 'first_err_diag'))
                    or (args.hardware and (row.get('byte_exact_match') is not True
                                          or row.get('sha256') != doc['files'][names[2]]))):
                raise RuntimeError(f'{key} dispatch failed, inspect {raw.name} and stderr')
            telemetry = stage_power_fields(row, enabled=args.hardware, live=args.hardware)
            result['steps'].append(dict(id=key, cycles=cycles, raw_file=raw.name, raw_sha256=hw.digest(raw),
                                        byte_exact_match=row.get('byte_exact_match'), **telemetry))
    metrics = power_summary(result['steps'], enabled=args.hardware, live=args.hardware)
    result.update(passed=True, energy_mj=metrics['total_energy_mj'], power_w=metrics['avg_power_w'],
                  total_cycles=sum(r['cycles'] for r in result['steps']), **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', choices=('4wave', '7bin'))
    parser.add_argument('pack_dir', type=Path)
    parser.add_argument('--runner-bin', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mock', action='store_true')
    mode.add_argument('--hardware', action='store_true')
    parser.add_argument('--expected-sha256', help='independently trusted PACK_MANIFEST.json SHA-256')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if args.hardware and not args.expected_sha256:
        parser.error('--hardware requires --expected-sha256')
    if not 1 <= args.repeat <= 10000:
        parser.error('repeat must be between 1 and 10000')
    if args.out_dir.resolve().is_relative_to(args.pack_dir.resolve()) or args.out_dir.exists():
        parser.error('select a fresh --out-dir outside the pack')
    args.out_dir.mkdir(parents=True)
    result = dict(pack=args.pack, mock=args.mock, repeat=args.repeat, passed=False, silicon_qualified=False,
                  provenance='mock_transport' if args.mock else 'community_local_build',
                  power_w=None, energy_mj=None, power_qualified=False, steps=[])
    try:
        execute(args, result)
    except (Exception, KeyboardInterrupt) as exc:
        result['error'] = str(exc) or type(exc).__name__
        print(result['error'], file=sys.stderr)
    hw.write_json(args.out_dir / 'receipt.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'steps'}))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
