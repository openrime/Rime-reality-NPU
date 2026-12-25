"""Hardened shared runtime executor for Complete All-Layers Whole-Net E2E Runners (ZCU102 & Verilator).

Runtime integrity checks include the following safeguards.
  - Rejects duplicate JSON keys in `task.json`;
  - Performs pre-read OS `MemAvailable` (>= DMA + userspace + 512 MiB reserve) and 168-slot admission;
  - Verifies stage `image.bin` SHA-256 on cache fill (every audit dispatch) and binds runner binaries against
    `BUNDLE_INTEGRITY_MANIFEST.json` / approved Verilator ELF allowlist;
  - Inspects program v2 binary page tables to reject overlapping command spans, reject OP5 DDR writes
    intersecting command/table regions, verify OP5 writes cover the declared output span, derive
    exact `min_writable_slot` (RO prefix), and detect folded `M=1` instructions (`OP2 flags[7]=1`);
  - Enforces the exact same patch-overlap, command-region exclusion, and post-patch command-hash
    contract on BOTH ZCU102 and Verilator paths;
  - Enforces strict `opennpu_mem` SegMMU backend, 6-port / 40-bit PA deployment identity on real
    hardware, board-wide exclusion lock & persistent DMA uncertainty quarantine, strict `done_status==0`
    + `first_err_diag==0` + `mmu_fault_status==0` + output digest verification, and nanosecond-unique
    failure evidence preservation (including TimeoutExpired stdout/stderr/partial JSON);
  - Rejects `--backend verilator --mock`, separates `zcu102_mock` receipts (`silicon_qualified=False`),
    and requires finite positive `--clock-mhz`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import struct
import subprocess
import tempfile
import time
from typing import Any
import zipfile

import numpy as np

from .resident_worker import ResidentWorker
from .portable_models import PORTABLE_SHA256, SOURCE_SHA256, load_pack


from .runners import ROOT, RUNTIME, runner_path
from .portable_models import BUNDLE_SCHEMA, PACK_SCHEMA, schema_id
from ..isa.profile import DEFAULT_PROFILE, COMPAT_PROFILE, normalize_profile


WHOLENET_ROOT = Path(os.getenv('OPENNPU_WHOLENET_ROOT', ROOT / 'models')).resolve()
BUNDLE_ROOT = WHOLENET_ROOT.parent
DEFAULT_CHAIN_BIN = runner_path('chain')
DEFAULT_VERILATOR_BIN = Path(os.getenv('OPENNPU_VERILATOR_BIN', ROOT / 'build/opennpu-sim'))
BUNDLE_INTEGRITY_MANIFEST = WHOLENET_ROOT / 'BUNDLE_INTEGRITY_MANIFEST.json'

APPROVED_BUNDLE_MANIFEST_SHA256 = SOURCE_SHA256
EXPECTED_DEPLOYMENT_PROFILE = 'zcu102_6port_40bit'
EXPECTED_LAYOUT_ABI = DEFAULT_PROFILE + '_row_major_hw_raster_v1'
COMPAT_DEPLOYMENT_PROFILE = 'zcu102_' + COMPAT_PROFILE.split('_', 1)[1] + '_6port_40bit'
COMPAT_LAYOUT_ABI = COMPAT_PROFILE + '_row_major_hw_raster_v1'
def normalize_task_profile(value):
    return DEFAULT_PROFILE if value == "opennpu-v1" else normalize_profile(value)


BASELINE_SHA256 = '9685a535c61c279d094da150230accf6fa1281f6793a506949094fab22f87303'
FOLDED_IMEM256_SHA256 = 'ffb37122dd8b55efb53a92263b662d700a370669ef258d4685837026e145eb83'
FOLDED_IMEM64_SHA256 = '8a117c53a6e6ed16cd68ea18fc26eb18826aca342def1361fbb7e614f79d96f5'
APPROVED_VERILATOR_ELFS: dict[str, dict[str, Any]] = {
    BASELINE_SHA256: {'profile': 'baseline', 'supports_m1_fold': False, 'grammar': 'grouped_attn'},
    FOLDED_IMEM256_SHA256: {'profile': 'folded_imem256', 'supports_m1_fold': True, 'grammar': 'grouped_attn'},
    FOLDED_IMEM64_SHA256: {'profile': 'folded_imem64', 'supports_m1_fold': True, 'grammar': 'grouped_attn'},
}

MAX_JSON_READ_BYTES = 16 * 1024 * 1024     # Bounded manifest/task JSON read cap
MAX_IMG_READ_BYTES = 512 * 1024 * 1024     # Matches C MAX_IMG_FILE_BYTES
MAX_REF_READ_BYTES = 512 * 1024 * 1024     # Bounded reference artifact read cap
MAX_NPZ_DECODED_BYTES = 256 * 1024 * 1024  # Bounded total uncompressed NPZ member budget
OPENNPU_WIRE_MAGIC = 0x4E315047  # OpenNPU v1.0 Wire-ABI hardware constant
MAX_CMD_PAGES = 511                        # Matches C cmd_spans[512] (1 page table + <= 511 command pages)


def resolve_tmp_root() -> Path:
    """Use explicit scratch space or a local work directory, never a sealed model directory."""
    explicit = os.getenv('OPENNPU_TMPDIR')
    configured = explicit or os.getenv('TMPDIR')
    root = Path(configured or '.opennpu-work').expanduser().resolve()
    package_root = ROOT.resolve()
    protected = tuple(Path(value).resolve() for value in ('/tmp', '/var/tmp', '/dev/shm'))
    unsafe = any(root == base or root.is_relative_to(base) for base in protected)
    if explicit and unsafe:
        raise RuntimeError('OPENNPU_TMPDIR must stay outside system temporary directories (/tmp, /var/tmp, /dev/shm)')
    if unsafe:
        root = (package_root / '.opennpu-work').resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_write_and_sync(path: Path, data: bytes | str) -> None:
    """Durably publish a complete artifact on the destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data.encode('utf-8') if isinstance(data, str) else data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        os.sync()
    finally:
        Path(temp_name).unlink(missing_ok=True)


def save_npy(path: Path, array: np.ndarray) -> None:
    with io.BytesIO() as buf:
        np.save(buf, array, allow_pickle=False)
        atomic_write_and_sync(path, buf.getvalue())


MAX_OUT_COV_SPANS = 65536                  # Bounded working storage for OP5 output-coverage analysis
BF16_CONV_CHUNK_ELEMS = 1_048_576          # 4 MiB FP32 chunk -> <= 16 MiB bounded conversion workspace
PY_PACK_WORKSPACE_BYTES = 16 * 1024 * 1024
OPENNPU_SEG_SHIFT = 24
OPENNPU_SEG_SIZE = 1 << OPENNPU_SEG_SHIFT  # 16 MiB
OPENNPU_ZCU102_MAX_SLOTS = 168             # 168 x 16 MiB = 2,688 MiB
OPENNPU_MIN_OS_RESERVE_BYTES = 512 * 1024 * 1024
OPENNPU_PY_HEADROOM_BYTES = 128 * 1024 * 1024

_PASS_WORD_RE = re.compile(r'(?<![A-Z0-9_])PASS(?![A-Z0-9_=])')
_NEG_PASS_RE = re.compile(r'\b(?:NOT\s+PASS|PASS\s*=\s*0|FAIL(?:ED)?)\b')
_DIAG_ASSIGN_RE = re.compile(
    r'(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?(?:0[xX][0-9A-Fa-f]+|[0-9]+|[A-Za-z_][A-Za-z0-9_]*))'
)


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_runtime_source_binding(*, required: bool) -> tuple[str | None, str | None]:
    """Authenticate the included resident engine before any physical dispatch."""
    from . import contract
    if not required and not contract.STACK_MANIFEST.is_file():
        return None, None
    sources = contract.verified_sources()['sources']
    return sources['runner/resident.inc'], sha256_file(contract.STACK_MANIFEST)


def _strict_no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f'Duplicate JSON key rejected: {k!r}')
        obj[k] = v
    return obj


class _ZeroCopyBufReader(io.RawIOBase):
    """Seekable zero-copy read-only stream over an existing bytes/bytearray buffer."""

    def __init__(self, buf: bytes | bytearray) -> None:
        self._mv = memoryview(buf)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            npos = offset
        elif whence == io.SEEK_CUR:
            npos = self._pos + offset
        elif whence == io.SEEK_END:
            npos = len(self._mv) + offset
        else:
            raise ValueError(f'Invalid whence: {whence}')
        if npos < 0:
            raise ValueError('Negative seek position')
        self._pos = npos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b: Any) -> int:
        rem = len(self._mv) - self._pos
        if rem <= 0:
            return 0
        n = min(len(b), rem)
        b[:n] = self._mv[self._pos:self._pos + n]
        self._pos += n
        return n

    def read(self, size: int = -1) -> bytes:
        rem = len(self._mv) - self._pos
        if rem <= 0:
            return b''
        n = rem if size is None or size < 0 else min(size, rem)
        out = self._mv[self._pos:self._pos + n].tobytes()
        self._pos += n
        return out


def read_file_bounded(path: Path, max_bytes: int, *, exact_bytes: int | None = None) -> bytearray:
    """Single-open, single-allocation bounded regular-file reader:
    checks fstat() BEFORE allocating a single bytearray of exact st_size, reads directly
    into its memoryview (ZERO chunks + b''.join double-buffer peak!), and probes 1 extra byte
    to guarantee zero post-stat growth."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f'Expected regular file: {path}')
        if st.st_size > max_bytes or (exact_bytes is not None and st.st_size != exact_bytes):
            raise RuntimeError(
                f'File size {st.st_size} violates bound (max={max_bytes}, exact={exact_bytes}): {path}'
            )
        target = st.st_size
        buf = bytearray(target)
        mv = memoryview(buf)
        with os.fdopen(fd, 'rb', buffering=0) as f:
            fd = -1  # Ownership transferred to file object
            pos = 0
            while pos < target:
                n = f.readinto(mv[pos:min(target, pos + (1 << 20))])
                if not n:
                    break
                pos += n
            if pos != target:
                raise RuntimeError(f'File shrank during read ({pos} != {target}): {path}')
            if f.read(1):
                raise RuntimeError(f'File grew past bounded read limit ({target} B): {path}')
        return buf
    finally:
        if fd >= 0:
            os.close(fd)


def load_json_bytes_strict(raw: bytes | bytearray, *, source_name: str = '<bytes>') -> dict[str, Any]:
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=_strict_no_dup_pairs)
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object in {source_name}')
    return data


def load_json_strict(path: Path) -> dict[str, Any]:
    return load_json_bytes_strict(read_file_bounded(path, MAX_JSON_READ_BYTES), source_name=str(path))


def validate_clock_mhz(clock_mhz: float) -> float:
    if isinstance(clock_mhz, bool) or not isinstance(clock_mhz, (int, float)):
        raise ValueError(f'--clock-mhz must be numeric, got {clock_mhz!r}')
    val = float(clock_mhz)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f'--clock-mhz must be finite and strictly positive, got {clock_mhz!r}')
    return val


def _is_measurement(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def stage_power_fields(res: dict[str, Any], *, enabled: bool, live: bool) -> dict[str, Any]:
    """Preserve stage telemetry and qualify only a complete measured interval."""
    fields = {key: res.get(key) for key in (
        'power_w', 'energy_mj', 'power_degraded', 'power_sample_count',
        'power_missing_samples', 'power_duration_s', 'power_rail_count',
    )}
    count, missing, rails = (fields[k] for k in (
        'power_sample_count', 'power_missing_samples', 'power_rail_count',
    ))
    fields['power_qualified'] = (
        enabled and live and fields['power_degraded'] is False
        and type(count) is int and count > 0 and type(missing) is int and missing == 0
        and type(rails) is int and rails == 18
        and all(_is_measurement(fields[k]) for k in ('power_duration_s', 'power_w', 'energy_mj'))
    )
    if not fields["power_qualified"]:
        fields.update(power_w=None, energy_mj=None)
    return fields


def power_summary(stages: list[dict[str, Any]], *, enabled: bool, live: bool) -> dict[str, Any]:
    """Energy and average power cover the same measured intervals, or both remain absent."""
    def count(key: str) -> int | None:
        vals = [s.get(key) for s in stages]
        return sum(vals) if vals and all(type(v) is int and v >= 0 for v in vals) else None

    qualified = sum(
        s.get('power_qualified') is True
        and stage_power_fields(s, enabled=enabled, live=live)['power_qualified']
        for s in stages
    )
    complete = bool(stages) and qualified == len(stages)
    times = [s.get('power_duration_s') for s in stages]
    duration = math.fsum(times) if times and all(map(_is_measurement, times)) else None
    energy = math.fsum(s['energy_mj'] for s in stages) if complete else None
    return dict(
        power_enabled=enabled, power_qualified=complete, power_stages_qualified=qualified,
        power_degraded=bool(enabled and not complete),
        power_sample_count=count('power_sample_count'),
        power_missing_samples=count('power_missing_samples'),
        power_duration_s=duration, power_rail_count=18 if complete else None,
        total_energy_mj=round(energy, 4) if complete else None,
        avg_power_w=round(energy / (1000.0 * duration), 4) if complete else None,
    )


def deployment_fields(ex: WholeNetExecutor, clock_mhz: float) -> dict[str, Any]:
    """Bind the adjacent board release when available. A clock label alone is not evidence."""
    identity = dict(bitstream_sha256=None, deployment_manifest_sha256=None,
                    resident_inc_sha256=ex.resident_inc_sha256,
                    stack_manifest_sha256=ex.stack_manifest_sha256)
    if getattr(ex, 'is_pack', False):
        identity.update(provenance='community_pack_mock' if ex.mock else 'community_pack',
                        board_build_sha256=ex.local_build_sha256)
        return identity
    if ex.effective_backend != 'zcu102' or ex.bundle_manifest_sha256 in PORTABLE_SHA256.values():
        identity['provenance'] = ('mock_simulation' if ex.mock else
                                  'unqualified_portable' if ex.backend == 'zcu102' else 'verilator')
        return identity
    # Reuse the pinned bitstream, profile and signoff checks.
    from . import contract
    build = os.environ.get('OPENNPU_ARM64_BUILD_SHAS')
    if not build or not ex.expected_chain_sha256:
        raise RuntimeError('Live execution requires OPENNPU_ARM64_BUILD_SHAS and --expected-chain-sha256')
    contract.verify_arm_chain(ex.chain_bin, ex.expected_chain_sha256)
    identity = contract.provenance(BUNDLE_ROOT, clock_mhz, mock=False,
                                   runner_sha=ex.runner_bin_sha256, build_shas=Path(build))
    if (identity['stack_manifest_sha256'] != ex.stack_manifest_sha256
            or identity['resident_inc_sha256'] != ex.resident_inc_sha256):
        raise RuntimeError('OpenNPU runtime changed after worker initialization')
    path = Path(os.environ.get('OPENNPU_FINAL_MANIFEST', BUNDLE_ROOT / contract.FINAL_NAME))
    raw = read_file_bounded(path, MAX_JSON_READ_BYTES)
    doc = load_json_bytes_strict(raw, source_name=path.name)
    expected = (doc.get('pinned_bundle_artifacts') or {}).get('wholenet_integrity_manifest') or {}
    if (expected.get('sha256') != ex.bundle_manifest_sha256
            or sha256_bytes(raw) != identity['deployment_manifest_sha256']):
        raise RuntimeError('ZCU102 deployment manifest differs from the active whole-network bundle')
    if ex._worker is not None:
        raise RuntimeError('Live deployment verification must occur before starting the resident worker')
    identity.update(contract.verify_live_deployment(identity['bitstream_sha256'], clock_mhz))
    return identity


def _req_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f'Metadata field {name!r} must be an exact int, got {type(val).__name__}: {val!r}')
    if min_val is not None and val < min_val:
        raise ValueError(f'Metadata field {name!r}={val} < {min_val}')
    if max_val is not None and val > max_val:
        raise ValueError(f'Metadata field {name!r}={val} > {max_val}')
    return val


def _req_int_list(val: Any, name: str, *, non_empty: bool = True, min_val: int = 0) -> list[int]:
    if not isinstance(val, list) or (non_empty and len(val) == 0):
        raise ValueError(f'Metadata field {name!r} must be a non-empty list[int], got {val!r}')
    return [_req_int(x, f'{name}[{i}]', min_val=min_val) for i, x in enumerate(val)]


def read_mem_available_bytes(meminfo_path: Path = Path('/proc/meminfo')) -> int:
    for line in meminfo_path.read_text(encoding='utf-8').splitlines():
        if line.startswith('MemAvailable:'):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) * 1024
    raise RuntimeError(f'MemAvailable not found in {meminfo_path}')


def _hash_spans(buf: bytes | bytearray, spans: list[tuple[int, int]]) -> str:
    h = hashlib.sha256()
    mv = memoryview(buf)
    for s, e in spans:
        h.update(mv[s:e])
    return h.hexdigest()


def _coalesce_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(spans) <= 1:
        return spans
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s0, e0 in spans[1:]:
        ps, pe = merged[-1]
        if s0 <= pe:
            if e0 > pe:
                merged[-1] = (ps, e0)
        else:
            merged.append((s0, e0))
    return merged


def _append_bounded_cov(out_cov: list[tuple[int, int]], s0: int, e0: int) -> list[tuple[int, int]]:
    if s0 >= e0:
        return out_cov
    if len(out_cov) >= MAX_OUT_COV_SPANS:
        out_cov = _coalesce_spans(out_cov)
        if len(out_cov) >= MAX_OUT_COV_SPANS:
            raise ValueError(f'OP5 output coverage interval table exceeded bounded cap ({MAX_OUT_COV_SPANS})')
    out_cov.append((s0, e0))
    return out_cov


def _row_hits_cmd(rs: int, re_: int, cmd_spans: list[tuple[int, int]]) -> bool:
    for cs, ce in cmd_spans:
        if rs < ce and cs < re_:
            return True
    return False


def _spans_subset_of_allowed(spans: list[tuple[int, int]], allowed: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Verify every byte in `spans` is contained in coalesced `allowed` writable ranges.
    Returns None if completely contained, or the first violating `(start, end)` span."""
    if not spans:
        return None
    if not allowed:
        return spans[0]
    a = _coalesce_spans(list(allowed))
    s_list = _coalesce_spans(list(spans))
    j = 0
    na = len(a)
    for s0, e0 in s_list:
        cur = s0
        while j < na and a[j][1] <= cur:
            j += 1
        while cur < e0:
            if j >= na or a[j][0] > cur:
                return (cur, e0)
            cur = a[j][1]
            if cur < e0:
                j += 1
    return None


def _proof(entry, name, *, revision=None, wire=False):
    """Support revision-qualified proof keys in sealed board packs.

    If both spellings are present, every declaration must be true.
    """
    if wire:
        wire_id = OPENNPU_WIRE_MAGIC.to_bytes(4, "big").decode("ascii").lower()
        previous = name.replace("_program_", f"_{wire_id}_")
    else:
        previous = f"r{revision}_{name}"
    values = [entry[key] for key in (name, previous) if key in entry]
    return bool(values) and all(value is True for value in values)


def inspect_program(img_bytes: bytes | bytearray, task: dict[str, Any]) -> dict[str, Any]:
    """Verify program v2 headers/records, reject overlapping command spans & OP5-into-command writes
    (row-accurate for strided stores), prove OP5 covers declared output with bounded working memory,
    collect coalesced OP5 write spans, derive exact min_writable_slot, and detect M=1 fold."""
    table_off = _req_int(task.get('table'), 'table', min_val=0)
    pages = _req_int(task.get('pages'), 'pages', min_val=1, max_val=MAX_CMD_PAGES)
    out_off = _req_int(task.get('output'), 'output', min_val=0)
    out_bytes = _req_int(task.get('output_bytes'), 'output_bytes', min_val=1)
    img_len = len(img_bytes)
    tbl_end = table_off + pages * 128
    if tbl_end > img_len:
        raise ValueError('program page table exceeds image_bytes')
    out_end = out_off + out_bytes
    if out_end > img_len:
        raise ValueError('Output span exceeds image_bytes')

    cmd_spans: list[tuple[int, int]] = [(table_off, tbl_end)]
    page_cmds: list[tuple[int, int]] = []
    for pg in range(pages):
        h_off = table_off + pg * 128
        magic, ver, cmd_a, total = struct.unpack_from('<4I', img_bytes, h_off)
        if (total & 0x80000000) != 0:
            raise ValueError(f'Compact microloop program page {pg} (rec_field={total:#x}) unsupported')
        if magic != OPENNPU_WIRE_MAGIC or ver != 2 or total == 0:
            raise ValueError(f'Invalid program v2 header on page {pg}: magic={magic:#x} ver={ver} total={total}')
        c_end = cmd_a + total * 64
        if c_end > img_len:
            raise ValueError(f'Page {pg} command buffer exceeds image_bytes')
        for ps, pe in cmd_spans:
            if cmd_a < pe and ps < c_end:
                raise ValueError(f'Overlapping/duplicate program command/table span at {hex(cmd_a)}')
        cmd_spans.append((cmd_a, c_end))
        page_cmds.append((cmd_a, total))

    min_writable_slot = out_off >> OPENNPU_SEG_SHIFT
    has_m1_fold = False
    op5_count = 0
    out_cov: list[tuple[int, int]] = []
    op5_spans: list[tuple[int, int]] = []

    for pg, (cmd_a, total) in enumerate(page_cmds):
        for r in range(total):
            rec_off = cmd_a + r * 64
            ctl, op, fl = struct.unpack_from('<QII', img_bytes, rec_off)
            eng = (ctl >> 56) & 0x3
            if eng == 0 and op == 2:
                if (fl & (1 << 7)) != 0:
                    has_m1_fold = True
            elif eng == 2 and op == 5:
                ddr_addr, _sram, rb, rows, dp = struct.unpack_from('<5I', img_bytes, rec_off + 16)
                eff_rows = 1 if rows == 0 else rows
                if rb == 0 or (eff_rows > 1 and dp < rb):
                    raise ValueError(f'Invalid OP5 geometry on page {pg} rec {r}')
                ddr_end = ddr_addr + (eff_rows - 1) * dp + rb
                if ddr_end > img_len:
                    raise ValueError(f'OP5 DDR store OOB on page {pg} rec {r}: {ddr_end} > {img_len}')
                # Exact row-accurate command-region exclusion for strided OP5 stores
                if eff_rows == 1 or dp == rb:
                    if _row_hits_cmd(ddr_addr, ddr_end, cmd_spans):
                        raise ValueError(
                            f'OP5 DDR write [{hex(ddr_addr)}, {hex(ddr_end)}) intersects program command region'
                        )
                    op5_spans = _append_bounded_cov(op5_spans, ddr_addr, ddr_end)
                else:
                    for row in range(eff_rows):
                        rs = ddr_addr + row * dp
                        re_ = rs + rb
                        if _row_hits_cmd(rs, re_, cmd_spans):
                            raise ValueError(
                                f'Strided OP5 row [{hex(rs)}, {hex(re_)}) intersects program command region'
                            )
                        op5_spans = _append_bounded_cov(op5_spans, rs, re_)
                w_slot = ddr_addr >> OPENNPU_SEG_SHIFT
                if w_slot < min_writable_slot:
                    min_writable_slot = w_slot
                op5_count += 1
                if ddr_addr < out_end and out_off < ddr_end:
                    if eff_rows == 1 or dp == rb:
                        out_cov = _append_bounded_cov(out_cov, max(ddr_addr, out_off), min(ddr_end, out_end))
                    else:
                        for row in range(eff_rows):
                            rs = ddr_addr + row * dp
                            re_ = rs + rb
                            if re_ > out_off and rs < out_end:
                                out_cov = _append_bounded_cov(out_cov, max(rs, out_off), min(re_, out_end))
            elif (eng == 1 and op in (18, 21)) or (eng == 2 and op in (4, 17, 18, 19, 20)):
                pass
            else:
                raise ValueError(f'Unrecognized program v2 opcode eng={eng} op={op} on page {pg} rec {r}')

    covered = False
    if op5_count > 0 and out_cov:
        merged = _coalesce_spans(out_cov)
        covered = len(merged) == 1 and merged[0][0] <= out_off and merged[0][1] >= out_end
    if not covered:
        raise ValueError(f'program OP5 stores do not cover declared output [{hex(out_off)}, {hex(out_end)})')

    return dict(
        min_writable_slot=min_writable_slot,
        has_m1_fold=has_m1_fold,
        op5_count=op5_count,
        op5_spans=_coalesce_spans(op5_spans),
        cmd_spans=cmd_spans,
        cmd_sha256=_hash_spans(img_bytes, cmd_spans),
    )


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Bounded-workspace IEEE-754 Round-to-Nearest-Even FP32 -> BF16 uint16."""
    f32 = np.ascontiguousarray(arr, dtype='<f4')
    flat = f32.reshape(-1)
    out = np.empty(flat.size, dtype='<u2')
    for s in range(0, flat.size, BF16_CONV_CHUNK_ELEMS):
        e = min(s + BF16_CONV_CHUNK_ELEMS, flat.size)
        u32 = flat[s:e].view('<u4')
        is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
        lsb = (u32 >> 16) & 1
        rounded = u32 + np.uint32(0x7FFF) + lsb
        bf16 = (rounded >> 16).astype('<u2')
        if np.any(is_nan):
            bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16)
        out[s:e] = bf16
    return out.reshape(f32.shape)


def bf16_u16_to_fp32(raw_bytes: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype='<u2').reshape(shape)
    u32 = u16.astype('<u4') << np.uint32(16)
    return u32.view('<f4').copy()


def _extract_slot_addresses(slot: dict[str, Any]) -> list[int]:
    if 'addresses' in slot:
        return _req_int_list(slot['addresses'], 'slot.addresses', non_empty=True, min_val=0)
    if 'address' in slot:
        return [_req_int(slot['address'], 'slot.address', min_val=0)]
    raise ValueError(f'Slot descriptor missing both addresses and address: {slot}')


def pack_input_for_slot(arr: np.ndarray, logical_shape: list[int], slot: dict[str, Any]) -> bytes:
    """Pack logical FP32 tensor into the exact DDR byte layout of `task.json['inputs'][i]['slots'][j]`."""
    log_shape = _req_int_list(logical_shape, 'logical_shape', non_empty=True, min_val=1)
    a = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError('Non-finite values in live input tensor')
    if tuple(a.shape) != tuple(log_shape):
        raise ValueError(f'Strict input shape mismatch: got {tuple(a.shape)}, expected logical_shape {tuple(log_shape)}')

    rows = _req_int(slot.get('rows'), 'slot.rows', min_val=1)
    pitch = _req_int(slot.get('pitch'), 'slot.pitch', min_val=1)
    expected_b = _req_int(slot.get('bytes'), 'slot.bytes', min_val=1)
    phys_shape = _req_int_list(slot.get('physical_shape'), 'slot.physical_shape', non_empty=True, min_val=1)
    dtype = slot.get('dtype')
    if dtype not in ('fp32', 'bf16'):
        raise ValueError(f'Unsupported slot dtype: {dtype!r}')
    # Require physical_shape[0] == rows and rows * pitch == bytes unconditionally
    if len(phys_shape) != 2 or phys_shape[0] != rows:
        raise ValueError(f'Inconsistent slot physical_shape {phys_shape} vs rows={rows}')
    if rows * pitch != expected_b:
        raise ValueError(f'Inconsistent slot extent: rows({rows}) * pitch({pitch}) != bytes({expected_b})')

    layout = slot.get('layout')
    if ((layout == 'rows' and len(log_shape) >= 3 or layout == 'nhwc' and len(log_shape) == 4)
            and math.prod(log_shape[:-1]) == rows):
        mat = a.reshape(rows, log_shape[-1])
    elif layout == 'nct' and len(log_shape) == 3 and log_shape[0] == 1 and log_shape[2] == rows:
        mat = a[0].T
    elif layout not in (None, 'nchw'):
        raise ValueError(f'Invalid input layout {layout} for {log_shape}')
    elif len(log_shape) == 4:
        if log_shape[0] != 1 or phys_shape[0] != log_shape[2] * log_shape[3]:
            raise ValueError(f'Unsupported 4D input layout: logical={log_shape} physical={phys_shape}')
        _, c, h, w = log_shape
        mat = np.transpose(a, (0, 2, 3, 1)).reshape(h * w, c)
    elif len(log_shape) == 3:
        if log_shape[0] != 1 or log_shape[1] != rows:
            raise ValueError(f'Unsupported 3D input layout: logical={log_shape} rows={rows}')
        mat = a.reshape(rows, log_shape[2])
    elif len(log_shape) == 2:
        if log_shape[0] != rows:
            raise ValueError(f'Unsupported 2D input layout: logical={log_shape} rows={rows}')
        mat = a
    else:
        raise ValueError(f'Unsupported logical_shape rank {len(log_shape)}: {log_shape}')

    if mat.shape[0] != rows:
        raise ValueError(f'Packed row count {mat.shape[0]} != slot rows {rows}')

    phys_cols = phys_shape[1]
    if mat.shape[1] < phys_cols:
        mat = np.pad(mat, ((0, 0), (0, phys_cols - mat.shape[1])), mode='constant', constant_values=0.0)
    elif mat.shape[1] != phys_cols:
        raise ValueError(f'Input shape mismatch: mat={mat.shape} vs phys_cols={phys_cols} (slot={slot})')

    if dtype == 'fp32':
        raw_mat = np.ascontiguousarray(mat, dtype='<f4')
        row_b = phys_cols * 4
    else:
        raw_mat = fp32_to_bf16_u16(mat)
        row_b = phys_cols * 2

    raw_bytes_rows = raw_mat.tobytes()
    if pitch == row_b:
        out = raw_bytes_rows
    elif pitch > row_b:
        pad = bytes(pitch - row_b)
        out = b''.join(raw_bytes_rows[r * row_b:(r + 1) * row_b] + pad for r in range(rows))
    else:
        raise ValueError(f'pitch {pitch} < row_b {row_b}')

    if len(out) != expected_b:
        raise ValueError(f'Packed input size {len(out)} != slot bytes {expected_b}')
    return out


def unpack_output_bytes(raw_bytes: bytes, task: dict[str, Any]) -> np.ndarray:
    """Unpack hardware output DDR bytes back into logical FP32 numpy tensor with strict validation."""
    expected_bytes = _req_int(task.get('output_bytes'), 'output_bytes', min_val=1)
    if len(raw_bytes) != expected_bytes:
        raise ValueError(f'Output byte length mismatch: got {len(raw_bytes)}, expected {expected_bytes}')
    dtype = task.get('output_dtype')
    if dtype == 'u32':
        # Each Top1 record contains the winning index, value and two reserved words.
        logical = _req_int_list(task.get('logical_output_shape'), 'logical_output_shape', non_empty=True, min_val=1)
        rows = math.prod(logical)
        if task.get('physical_output_shape') != [rows, 4] or len(raw_bytes) != rows * 16:
            raise ValueError('Invalid row index output layout')
        return np.frombuffer(raw_bytes, dtype='<u4').reshape(rows, 4)[:, 0].astype(np.int64).reshape(logical)
    if dtype not in ('fp32', 'bf16'):
        raise ValueError(f'Unsupported output_dtype: {dtype!r}')
    log_shape = _req_int_list(task.get('logical_output_shape'), 'logical_output_shape', non_empty=True, min_val=1)
    phys_shape = _req_int_list(task.get('physical_output_shape'), 'physical_output_shape', non_empty=True, min_val=1)

    if dtype == 'fp32':
        phys = np.frombuffer(raw_bytes, dtype='<f4').reshape(phys_shape).copy()
    else:
        phys = bf16_u16_to_fp32(raw_bytes, tuple(phys_shape))

    # Strict explicit physical->logical conversion (reject ambiguous 4D physical shapes!)
    if len(phys_shape) != 2:
        raise ValueError(f'Unsupported non-2D physical_output_shape: {phys_shape} (logical={log_shape})')
    if task.get('output_layout') == 'column':
        if (len(log_shape) > 3 or 'spatial_output_shape' in task
                or math.prod(log_shape) != phys_shape[0]):
            raise ValueError(f'Invalid reduced column layout {log_shape} for {phys_shape}')
        out = np.ascontiguousarray(phys[:, 0].reshape(log_shape), dtype=np.float32)
    elif 'output_layout' in task:
        if (task['output_layout'] != 'rows' or len(log_shape) < 3 or 'spatial_output_shape' in task
                or math.prod(log_shape[:-1]) != phys_shape[0] or log_shape[-1] > phys_shape[1]):
            raise ValueError(f'Invalid row-major output layout {log_shape} for {phys_shape}')
        out = np.ascontiguousarray(phys[:, :log_shape[-1]].reshape(log_shape), dtype=np.float32)
    elif 'spatial_output_shape' in task or len(log_shape) == 4:
        spatial = _req_int_list(task.get('spatial_output_shape', log_shape),
                                'spatial_output_shape', non_empty=True, min_val=1)
        if (len(spatial) != 4 or spatial[0] != 1 or phys_shape[0] != spatial[2] * spatial[3]
                or phys_shape[1] < spatial[1] or math.prod(spatial) != math.prod(log_shape)
                or ('spatial_output_shape' in task and not
                    (len(log_shape) == 2 or (len(log_shape) == 3 and log_shape[0] == 1)))):
            raise ValueError(f'Invalid spatial output layout: {spatial} -> {log_shape}, physical={phys_shape}')
        # Remove per-pixel channel padding before the logical CHW reshape.
        _, c, h, w = spatial
        nhwc = phys[:, :c].reshape(1, h, w, c)
        out = np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2), dtype=np.float32).reshape(log_shape)
    elif len(log_shape) == 3:
        if log_shape[0] != 1 or phys_shape[0] != log_shape[1] or phys_shape[1] < log_shape[2]:
            raise ValueError(f'Invalid 3D output layout: logical={log_shape} physical={phys_shape}')
        out = np.ascontiguousarray(phys[:, :log_shape[2]].reshape(log_shape), dtype=np.float32)
    elif len(log_shape) == 2:
        if phys_shape[0] != log_shape[0] or phys_shape[1] < log_shape[1]:
            raise ValueError(f'Invalid 2D output layout: logical={log_shape} physical={phys_shape}')
        out = np.ascontiguousarray(phys[:, :log_shape[1]], dtype=np.float32)
    else:
        raise ValueError(f'Unsupported logical_output_shape rank {len(log_shape)}: {log_shape}')

    if not np.isfinite(out).all():
        raise RuntimeError('Non-finite values detected in unpacked hardware output tensor')
    return out


def parse_verilator_capture(capture_path: Path, base: int, size: int) -> bytes:
    """Parse Verilator capture.mem with strict unique 16B word coverage tracking."""
    if (base & 0xF) != 0 or (size & 0xF) != 0 or size <= 0:
        raise ValueError(f'Unaligned or empty capture span: base={hex(base)} size={size}')
    n_words = size // 16
    buf = bytearray(size)
    seen_mask = bytearray(n_words)
    unique_words = 0
    at: int | None = None
    with capture_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('@'):
                at = 16 * int(line[1:], 16)
                continue
            if at is None or len(line) != 32:
                continue
            if base <= at < base + size:
                off = at - base
                widx = off // 16
                word_b = bytes.fromhex(line)[::-1]
                if seen_mask[widx]:
                    if buf[off:off + 16] != word_b:
                        raise RuntimeError(f'Conflicting duplicate Verilator capture word @ {hex(at)}')
                else:
                    buf[off:off + 16] = word_b
                    seen_mask[widx] = 1
                    unique_words += 1
            at += 16
    if unique_words != n_words:
        raise RuntimeError(
            f'Incomplete unique Verilator capture: {unique_words * 16}/{size} unique bytes @ {hex(base)}'
        )
    return bytes(buf)


def parse_verilator_stdout(
    stdout: str,
    stderr: str = '',
    *,
    grammar: str = 'grouped_attn',
    expected_tag: int | None = None,
    expected_pages: int | None = None,
    expected_records: int | None = None,
) -> dict[str, Any]:
    """Strictly parse Verilator stdout+stderr using grammar bound to the approved ELF."""
    if grammar not in ('grouped_attn', 'generic'):
        raise ValueError(f'Unsupported Verilator telemetry grammar: {grammar!r}')
    # 1. Inspect BOTH stdout and stderr for fatal/error/assertion/timeout AND key=val diagnostics
    zero_required_keys = (
        'done_status', 'status', 'expected_status', 'fatal',
        'first_err_diag', 'mmu_fault_status', 'err', 'error_code',
    )
    all_diag_kv: dict[str, int] = {}

    def _record_diag(k: str, val: int, stream_name: str, line: str) -> None:
        kl = k.lower()
        if kl in zero_required_keys:
            if val != 0:
                raise RuntimeError(f'Nonzero Verilator diagnostic {k}={val} in {stream_name}: {line}')
            if kl in all_diag_kv and all_diag_kv[kl] != val:
                raise RuntimeError(f'Contradictory Verilator diagnostic {k} in {stream_name}: {line}')
            all_diag_kv[kl] = val
        elif kl == 'pass' and val != 1:
            raise RuntimeError(f'Negative Verilator pass={val} in {stream_name}: {line}')

    for stream_name, text in (('stdout', stdout), ('stderr', stderr)):
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if any(tok in upper for tok in ('FATAL:', 'FATAL ', 'ASSERTION FAILED', 'TIMEOUT', 'REJECTED', 'ERROR:', '%ERROR')):
                raise RuntimeError(f'Verilator {stream_name} reported error/fatal diagnostic: {line}')
            if _NEG_PASS_RE.search(upper):
                raise RuntimeError(f'Verilator {stream_name} reported negative completion diagnostic: {line}')
            for m in _DIAG_ASSIGN_RE.finditer(line):
                k, v = m.group(1), m.group(2)
                kl = k.lower()
                if kl in zero_required_keys or kl == 'pass':
                    try:
                        val = int(v, 0)
                    except ValueError as exc:
                        raise RuntimeError(f'Non-integer Verilator diagnostic {m.group(0)!r} in {stream_name}') from exc
                    _record_diag(k, val, stream_name, line)

    saw_grouped_pass = False
    grouped_pass_cycles: int | None = None
    terminal_kv: dict[str, int] | None = None
    generic_kv: dict[str, int] = {}
    saw_whole_word_pass = False

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if _PASS_WORD_RE.search(upper):
            saw_whole_word_pass = True

        if line == 'GROUPED_ATTN_PASS' or line.startswith('GROUPED_ATTN_PASS '):
            if saw_grouped_pass:
                raise RuntimeError('Duplicate GROUPED_ATTN_PASS line in Verilator stdout')
            saw_grouped_pass = True
            seen_gp: set[str] = set()
            for m in _DIAG_ASSIGN_RE.finditer(line[len('GROUPED_ATTN_PASS'):]):
                k, v = m.group(1), m.group(2)
                if k in seen_gp:
                    raise RuntimeError(f'Duplicate field {k!r} in GROUPED_ATTN_PASS')
                seen_gp.add(k)
                if k == 'cycles':
                    grouped_pass_cycles = int(v, 0)
        elif line == 'TEXT_DDR_TERMINAL' or line.startswith('TEXT_DDR_TERMINAL '):
            if terminal_kv is not None:
                raise RuntimeError('Duplicate TEXT_DDR_TERMINAL line in Verilator stdout')
            terminal_kv = {}
            for m in _DIAG_ASSIGN_RE.finditer(line[len('TEXT_DDR_TERMINAL'):]):
                k, v = m.group(1), m.group(2)
                if k in terminal_kv:
                    raise RuntimeError(f'Duplicate field {k!r} in TEXT_DDR_TERMINAL')
                terminal_kv[k] = int(v, 0)
        else:
            for m in _DIAG_ASSIGN_RE.finditer(line):
                k, v = m.group(1), m.group(2)
                if k in ('task_cycles', 'cycles', 'total_cycles', 'done_status', 'first_err_diag', 'fetch_bytes'):
                    val = int(v, 0)
                    if k in generic_kv and generic_kv[k] != val:
                        raise RuntimeError(f'Conflicting repeated Verilator telemetry {k}: {generic_kv[k]} vs {val}')
                    generic_kv[k] = val

    # Unconditionally reject any explicitly reported nonzero completion/diagnostic status across BOTH grammars
    if generic_kv.get('done_status', 0) != 0:
        raise RuntimeError(f'Nonzero Verilator done_status={generic_kv["done_status"]}')
    if generic_kv.get('first_err_diag', 0) != 0:
        raise RuntimeError(f'Nonzero Verilator first_err_diag={generic_kv["first_err_diag"]}')

    if grammar == 'grouped_attn':
        if grouped_pass_cycles is None or grouped_pass_cycles <= 0 or terminal_kv is None:
            raise RuntimeError(
                f'Incomplete grouped-attention Verilator completion: cycles={grouped_pass_cycles} terminal={terminal_kv}'
            )
        if terminal_kv.get('status') != 0 or terminal_kv.get('expected_status') != 0 or terminal_kv.get('fatal') != 0:
            raise RuntimeError(f'Nonzero terminal error in Verilator stdout: {terminal_kv}')
        if terminal_kv.get('capture') != 1:
            raise RuntimeError(f'Verilator terminal capture flag not confirmed: {terminal_kv}')
        if expected_tag is not None and terminal_kv.get('tag') != expected_tag:
            raise RuntimeError(f'Verilator tag mismatch: {terminal_kv.get("tag")} != {expected_tag}')
        if expected_pages is not None and terminal_kv.get('pages') != expected_pages:
            raise RuntimeError(f'Verilator pages mismatch: {terminal_kv.get("pages")} != {expected_pages}')
        if expected_records is not None and terminal_kv.get('records') != expected_records:
            raise RuntimeError(f'Verilator records mismatch: {terminal_kv.get("records")} != {expected_records}')
        return dict(resolved_cycles=grouped_pass_cycles, resolved_done_status=0, terminal=terminal_kv)

    # Generic grammar: require whole-word PASS + explicit done_status=0 + explicit first_err_diag=0 + cycles > 0
    cycles = generic_kv.get('task_cycles') or generic_kv.get('cycles') or generic_kv.get('total_cycles')
    if not saw_whole_word_pass:
        raise RuntimeError(f'Verilator stdout missing whole-word PASS marker (parsed={generic_kv})')
    if not isinstance(cycles, int) or cycles <= 0:
        raise RuntimeError(f'Missing or non-positive Verilator cycle count (parsed={generic_kv})')
    if generic_kv.get('done_status') != 0:
        raise RuntimeError(f'Missing or nonzero Verilator done_status (parsed={generic_kv})')
    if generic_kv.get('first_err_diag') != 0:
        raise RuntimeError(f'Missing or nonzero Verilator first_err_diag (parsed={generic_kv})')
    return dict(resolved_cycles=cycles, resolved_done_status=0)


def tensor_metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    if not (np.isfinite(g).all() and np.isfinite(r).all()):
        raise RuntimeError('Non-finite tensor values in tensor_metrics')
    diff = g - r
    mse = float(np.mean(diff * diff))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(r) + 1e-12))
    cos = float(np.dot(g, r) / ((np.linalg.norm(g) + 1e-12) * (np.linalg.norm(r) + 1e-12)))
    max_abs = float(np.max(np.abs(diff)))
    return dict(cosine=round(cos, 6), rel_l2=round(rel_l2, 6), max_abs=round(max_abs, 6), mse=mse)


def recover_sticky_diag(
    chain_bin: Path,
    smoke_stage_dir: Path,
    *,
    expected_task_sha256: str | None = None,
    uio: str = 'auto',
    mem_dev: str = '/dev/opennpu_mem',
    expected_ports: int = 6,
    mock: bool = False,
    mock_inject_err_diag: int = 0,
    mock_inject_done_status: int = 0,
    lock_file: Path | None = None,
    quarantine_file: Path | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Run ONE verified clean smoke task via `opennpu-chain recover-sticky-diag` to clear
    sticky FIRST_ERR_DIAG (0x098) after a quiescent task-level CORE_STATUS failure.
    Refuses recovery if hardware is busy, fatal, MMU-faulted, or quarantined."""
    stage = Path(smoke_stage_dir)
    img = stage / 'image.bin'
    task_json = stage / 'task.json'
    if not img.is_file() or not task_json.is_file():
        raise FileNotFoundError(f'Clean smoke stage missing image.bin or task.json: {stage}')
    with tempfile.TemporaryDirectory(prefix='opennpu_rec_', dir=str(resolve_tmp_root())) as td:
        out_json = Path(td) / 'recover.json'
        cmd = [
            str(chain_bin), 'recover-sticky-diag',
            '--image', str(img),
            '--task-json', str(task_json),
            '--mem-backend', 'opennpu_mem',
            '--pa-w', '40',
            '--expected-ports', str(expected_ports),
            '--uio', uio,
            '--mem-dev', mem_dev,
            '--json-out', str(out_json),
        ]
        if expected_task_sha256:
            cmd.extend(['--expected-task-sha256', expected_task_sha256])
        if mock:
            cmd.extend(['--mock', '--mock-ports', str(expected_ports)])
            if mock_inject_err_diag:
                cmd.extend(['--mock-inject-err-diag', f'0x{mock_inject_err_diag:x}'])
            if mock_inject_done_status:
                cmd.extend(['--mock-inject-done-status', f'0x{mock_inject_done_status:x}'])
        if lock_file is not None:
            cmd.extend(['--lock-file', str(lock_file)])
        if quarantine_file is not None:
            cmd.extend(['--quarantine-file', str(quarantine_file)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not out_json.is_file():
            raise RuntimeError(
                f'recover-sticky-diag failed (rc={proc.returncode}): {proc.stderr[-800:]}'
            )
        doc = load_json_strict(out_json)
        if (doc.get('mode') != 'recover-sticky-diag' or doc.get('passed') is not True
                or doc.get('quiescent') is not True
                or doc.get('post_diag') != '0x00000000'
                or doc.get('post_done_status') != '0x00000000'):
            raise RuntimeError(f'recover-sticky-diag did not restore clean idle CSRs: {doc}')
        return doc


@dataclass(frozen=True)
class StageRef:
    """Reference to a live resident producer stage output for C11 direct DMA-buffer handoff."""
    stage_id: str
    offset: int = 0
    run_id: int = 0


class WholeNetExecutor:
    """Hardened executor for compiled stages under `<model_dir>/stages/<stage_name>/`."""

    def __init__(
        self,
        model_dir: Path,
        *,
        backend: str = 'verilator',
        verilator_bin: Path = DEFAULT_VERILATOR_BIN,
        chain_bin: Path = DEFAULT_CHAIN_BIN,
        mem_backend: str = 'opennpu_mem',
        uio: str = 'auto',
        mem_dev: str = '/dev/opennpu_mem',
        expected_ports: int = 6,
        expected_chain_sha256: str | None = None,
        power: bool | None = None,
        ina226_root: str | None = None,
        lock_file: Path | None = None,
        quarantine_file: Path | None = None,
        meminfo_file: Path | None = None,
        bundle_manifest: Path | None = None,
        expected_manifest_sha256: str | None = None,
        mock: bool = False,
        timeout: int = 900,
        exec_mode: str = 'resident',
        clock_mhz: float = 139.986,
        max_resident_mb: int = 1800,
        evidence_dir: Path | None = None,
        hash_outputs: bool | None = None,
        allow_bundle_v1: bool = False,
        expected_bundle_sha256: str | None = None,
    ) -> None:
        if backend not in ('verilator', 'zcu102'):
            raise ValueError(f'Unsupported backend: {backend!r}')
        if backend == 'verilator' and mock:
            raise ValueError('--mock is forbidden with --backend verilator')
        if mem_backend != 'opennpu_mem':
            raise ValueError(
                f'Silicon qualification restricts --mem-backend strictly to opennpu_mem (got {mem_backend!r})'
            )
        if expected_ports not in (4, 6):
            raise ValueError(f'expected_ports must be 4 or 6 (got {expected_ports})')
        if backend == 'zcu102' and not mock:
            if expected_ports != 6:
                raise ValueError('ZCU102 real silicon deployment requires expected_ports=6')
            if meminfo_file is not None or lock_file is not None or quarantine_file is not None:
                raise ValueError('meminfo_file/lock_file/quarantine_file overrides are forbidden in real hardware mode')
            if bundle_manifest is not None or expected_manifest_sha256 is not None:
                raise ValueError('Custom bundle_manifest overrides are forbidden in real ZCU102 silicon mode')

        self.model_dir = Path(model_dir)
        self.resident_inc_sha256, self.stack_manifest_sha256 = verify_runtime_source_binding(
            required=backend == 'zcu102' and not mock)
        self.backend = backend
        self.verilator_bin = Path(verilator_bin)
        self.chain_bin = Path(chain_bin)
        self.mem_backend = mem_backend
        self.uio = uio
        self.mem_dev = mem_dev
        self.expected_ports = expected_ports
        # Host-only tests use a locally rebuilt worker. Keep the digest
        # fixed from initialization through launch and publish it in the receipt.
        if mock and expected_chain_sha256 is None and bundle_manifest is None:
            expected_chain_sha256 = sha256_file(self.chain_bin)
        self.expected_chain_sha256 = expected_chain_sha256
        self.enable_power = (not bool(mock)) if power is None else bool(power)
        self.ina226_root = ina226_root
        self.lock_file = Path(lock_file) if lock_file is not None else None
        self.quarantine_file = Path(quarantine_file) if quarantine_file is not None else None
        self.meminfo_file = Path(meminfo_file) if meminfo_file is not None else None
        self.mock = bool(mock)
        self.timeout = int(timeout)
        self.stage_stats: list[dict[str, Any]] = []
        self._dma_uncertain = False
        if exec_mode not in ('resident', 'audit'):
            raise ValueError(f'Unsupported execution mode: {exec_mode!r}')
        self.exec_mode = exec_mode if backend == 'zcu102' else 'audit'
        self.hash_outputs = (self.exec_mode != 'resident') if hash_outputs is None else bool(hash_outputs)
        self.max_resident_mb = _req_int(max_resident_mb, 'max_resident_mb', min_val=1)
        self.clock_mhz = validate_clock_mhz(clock_mhz)
        self.evidence_dir = evidence_dir
        self.input_sha256: str | None = None
        self._started = time.monotonic()
        self._worker: ResidentWorker | None = None
        self._resident_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._closed = False
        self._worker_stats: dict[str, Any] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        self._subprocess_spawns = 0
        self._cache_hits = 0
        self._loads = 0
        self._stage_names: set[str] = set()
        self._stage_run_id: dict[str, int] = {}
        self._phase_boundaries: list[dict[str, Any]] = []

        # Mandatory authenticated BUNDLE_INTEGRITY_MANIFEST.json anchored to an independent digest!
        # Read ONCE into memory, verify SHA-256 on exact consumed bytes, and parse directly (zero reopen TOCTOU!)
        is_default_manifest = bundle_manifest is None
        mpath = BUNDLE_INTEGRITY_MANIFEST if is_default_manifest else Path(bundle_manifest)
        self.is_pack = is_default_manifest and (WHOLENET_ROOT / 'PACK_MANIFEST.json').exists()
        self._is_bundle_v1 = False
        self.proof_source = 'sealed_manifest'
        self._manifest_rel_root = WHOLENET_ROOT.resolve()
        self._bundle_v1_allowed_stages: set[str] = set()
        self._bundle_v1_pins: dict[str, str] = {}
        self.local_build_sha256 = None
        self._deployment_bound = False
        self._bound_bitstream_sha256: str | None = None
        if self.is_pack:
            mpath = WHOLENET_ROOT / 'PACK_MANIFEST.json'
            self.proof_source = 'portable_pack'
        if not mpath.is_file() and allow_bundle_v1 and is_default_manifest:
            resolved_model = self.model_dir.resolve()
            for cand_root in (resolved_model, resolved_model.parent, resolved_model.parent.parent):
                cand_man = cand_root / 'bundle_manifest.json'
                if cand_man.is_file():
                    self._is_bundle_v1 = True
                    self.proof_source = 'self_attested'
                    self._manifest_rel_root = cand_root.resolve()
                    mpath = cand_man
                    break
        if not mpath.is_file():
            raise FileNotFoundError(f'Mandatory BUNDLE_INTEGRITY_MANIFEST.json missing: {mpath}')
        self.bundle_manifest_path = mpath
        mraw = read_file_bounded(mpath, MAX_JSON_READ_BYTES)
        self.bundle_manifest_sha256 = sha256_bytes(mraw)
        portable = (not self._is_bundle_v1) and is_default_manifest and self.bundle_manifest_sha256 in PORTABLE_SHA256.values()
        if self._is_bundle_v1:
            if expected_bundle_sha256 is not None:
                if not isinstance(expected_bundle_sha256, str) or len(expected_bundle_sha256) != 64:
                    raise RuntimeError(f'Invalid --expected-bundle-sha256: {expected_bundle_sha256!r}')
                if self.bundle_manifest_sha256 != expected_bundle_sha256.lower():
                    raise RuntimeError(
                        f'bundle_manifest.json SHA-256 mismatch vs --expected-bundle-sha256 '
                        f'({self.bundle_manifest_sha256} != {expected_bundle_sha256.lower()})'
                    )
            bdoc = load_json_bytes_strict(mraw, source_name=str(mpath))
            if bdoc.get('schema') != 'opennpu.bundle.v1':
                raise RuntimeError(f'Invalid compiled bundle schema: {bdoc.get("schema")!r}')
            raw_stages = bdoc.get('stages')
            if not isinstance(raw_stages, list) or not raw_stages:
                raise RuntimeError(f'Invalid/empty stages list in {mpath}')
            self._bundle_v1_allowed_stages = {str(Path(s)) for s in raw_stages if isinstance(s, str)}
            if len(self._bundle_v1_allowed_stages) != len(raw_stages):
                raise RuntimeError(f'Malformed or duplicate stages list in {mpath}')
            sums_path = self._manifest_rel_root / 'SHA256SUMS'
            if not sums_path.is_file():
                raise FileNotFoundError(f'Mandatory SHA256SUMS missing for bundle_manifest.json mode: {sums_path}')
            for raw_line in read_file_bounded(sums_path, MAX_JSON_READ_BYTES).decode('utf-8').splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2 or len(parts[0]) != 64:
                    raise RuntimeError(f'Malformed SHA256SUMS row in {sums_path}: {line!r}')
                rel_f = parts[1].lstrip('*')
                if rel_f.startswith('./'):
                    rel_f = rel_f[2:]
                if rel_f in self._bundle_v1_pins:
                    raise RuntimeError(f'Duplicate SHA256SUMS entry {rel_f!r} in {sums_path}')
                self._bundle_v1_pins[rel_f] = parts[0].lower()
            if not self._bundle_v1_pins:
                raise RuntimeError(f'Empty SHA256SUMS in {sums_path}')
            if 'bundle_manifest.json' in self._bundle_v1_pins and self._bundle_v1_pins['bundle_manifest.json'] != self.bundle_manifest_sha256:
                raise RuntimeError('bundle_manifest.json SHA-256 mismatch vs SHA256SUMS')
            self._bundle_manifest = dict(
                schema='opennpu.bundle.v1',
                proof_source='self_attested',
                deployment_profile=EXPECTED_DEPLOYMENT_PROFILE,
                layout_abi=EXPECTED_LAYOUT_ABI,
                expected_ports=6,
                expected_pa_w=40,
                stage_count=len(self._bundle_v1_allowed_stages),
                stages={},
                reference_files_sha256={},
            )
        elif self.is_pack:
            expected = os.environ.get("OPENNPU_PACK_SHA256")
            if (not self.mock or expected is not None) and expected != self.bundle_manifest_sha256:
                raise RuntimeError("set independent OPENNPU_PACK_SHA256 to authenticate PACK_MANIFEST.json")
            load_pack(WHOLENET_ROOT, self.bundle_manifest_sha256)
            if backend == 'zcu102' and not self.mock:
                from . import contract
                record = Path(os.environ.get("OPENNPU_ARM64_BUILD_SHAS",
                                             RUNTIME / "build/BOARD_BUILD_SHAS.json"))
                build = contract.verify_build(record, expected_chain_sha256)
                self.expected_chain_sha256 = build['chain_bin_sha256']
                self.local_build_sha256 = sha256_file(record)
        elif is_default_manifest:
            if not portable and self.bundle_manifest_sha256 != APPROVED_BUNDLE_MANIFEST_SHA256:
                raise RuntimeError('BUNDLE_INTEGRITY_MANIFEST.json SHA-256 mismatch vs approved trust anchor')
            if portable and backend == 'zcu102' and not expected_chain_sha256:
                raise ValueError('A portable package requires a separately pinned --expected-chain-sha256')
        elif not isinstance(expected_manifest_sha256, str) or len(expected_manifest_sha256) != 64:
            raise RuntimeError('Explicit 64-hex expected_manifest_sha256 is required for custom bundle manifests')
        elif self.bundle_manifest_sha256 != expected_manifest_sha256:
            raise RuntimeError('BUNDLE_INTEGRITY_MANIFEST.json SHA-256 mismatch vs approved trust anchor')
        if not self._is_bundle_v1:
            self._bundle_manifest = load_json_bytes_strict(mraw, source_name=str(mpath))
            schema = schema_id(self._bundle_manifest.get('schema'))
            if schema != BUNDLE_SCHEMA and not (self.is_pack and schema == PACK_SCHEMA):
                raise RuntimeError(f'Invalid manifest schema: {self._bundle_manifest.get("schema")!r}')
            if self._bundle_manifest.get('deployment_profile') not in (EXPECTED_DEPLOYMENT_PROFILE, COMPAT_DEPLOYMENT_PROFILE):
                raise RuntimeError(f'Invalid manifest deployment_profile: {self._bundle_manifest.get("deployment_profile")!r}')
            if self._bundle_manifest.get('layout_abi') not in (EXPECTED_LAYOUT_ABI, COMPAT_LAYOUT_ABI):
                raise RuntimeError(f'Invalid manifest layout_abi: {self._bundle_manifest.get("layout_abi")!r}')
            if self._bundle_manifest.get('expected_ports') != 6 or self._bundle_manifest.get('expected_pa_w') != 40:
                raise RuntimeError(
                    f'Invalid manifest HW deployment binding: ports={self._bundle_manifest.get("expected_ports")} '
                    f'pa_w={self._bundle_manifest.get("expected_pa_w")}'
                )
            stages_tbl = self._bundle_manifest.get('stages')
            if not isinstance(stages_tbl, dict) or not stages_tbl:
                raise RuntimeError(f'Invalid/empty stages table in {mpath}')
            if self._bundle_manifest.get('stage_count') != len(stages_tbl):
                raise RuntimeError(
                    f'Manifest stage_count ({self._bundle_manifest.get("stage_count")}) != len(stages) ({len(stages_tbl)})'
                )
            if not isinstance(self._bundle_manifest.get('reference_files_sha256'), dict):
                raise RuntimeError(f'Missing reference_files_sha256 in {mpath}')
            if is_default_manifest and not portable and not self.is_pack:
                sub_m = self._bundle_manifest.get('sub_manifests_sha256')
                if not isinstance(sub_m, dict) or len(sub_m) != 3:
                    raise RuntimeError('Manifest missing sub_manifests_sha256 bindings')
                for rel_sm, exp_sm_sha in sub_m.items():
                    smp = WHOLENET_ROOT / rel_sm
                    if not smp.is_file() or sha256_file(smp) != exp_sm_sha:
                        raise RuntimeError(f'Sub-manifest {rel_sm!r} missing or SHA-256 mismatch vs bundle manifest')

        if backend == 'verilator':
            if not self.verilator_bin.is_file():
                raise FileNotFoundError(f'Verilator binary not found: {self.verilator_bin}')
            self.runner_bin_sha256 = sha256_file(self.verilator_bin)
            # Built-in immutable allowlist ONLY (manifest cannot inject unapproved ELFs!)
            if self.runner_bin_sha256 not in APPROVED_VERILATOR_ELFS:
                raise RuntimeError(
                    f'Unapproved Verilator binary SHA-256 {self.runner_bin_sha256} (not in built-in approved allowlist)'
                )
            self._verilator_caps = APPROVED_VERILATOR_ELFS[self.runner_bin_sha256]
        else:
            if not self.chain_bin.is_file():
                raise FileNotFoundError(f'Chain runner binary not found: {self.chain_bin}')
            self.runner_bin_sha256 = sha256_file(self.chain_bin)
            # Architecture and hash checks are independent. A digest cannot turn a host ELF into an ARM image.
            arm_host = platform.machine().lower() in ('aarch64', 'arm64')
            if arm_host:
                with self.chain_bin.open('rb') as f:
                    header = f.read(64)
                if (len(header) != 64 or header[:6] != b'\x7fELF\x02\x01'
                        or struct.unpack_from('<H', header, 18)[0] != 183):
                    raise RuntimeError('Expected ELF64 little-endian EM_AARCH64. Run make clean && make on ZCU102.')
            if not self.mock and not self.expected_chain_sha256:
                raise RuntimeError('Live execution requires --expected-chain-sha256')
            if self.expected_chain_sha256 is not None:
                if not isinstance(self.expected_chain_sha256, str) or len(self.expected_chain_sha256) != 64:
                    raise RuntimeError(f'Invalid --expected-chain-sha256: {self.expected_chain_sha256!r}')
                if self.runner_bin_sha256 != self.expected_chain_sha256.lower():
                    raise RuntimeError(
                        f'opennpu-chain SHA-256 mismatch vs --expected-chain-sha256 '
                        f'({self.runner_bin_sha256} != {self.expected_chain_sha256.lower()})'
                    )
            elif self.runner_bin_sha256 != self._bundle_manifest.get('chain_bin_sha256'):
                raise RuntimeError('Mock worker needs a matching manifest or explicit SHA-256')
            if not self.mock and not portable and not self.is_pack:
                # Validate the build record even for direct API callers, before dispatch.
                dep = deployment_fields(self, self.clock_mhz)
                self._bound_bitstream_sha256 = dep.get('bitstream_sha256')
                self._deployment_bound = True

    @property
    def effective_backend(self) -> str:
        if self.backend == 'zcu102' and self.mock:
            return 'zcu102_mock'
        return self.backend

    @property
    def silicon_qualified(self) -> bool:
        return (self.backend == 'zcu102' and not self.mock and self.input_sha256 is None
                and getattr(self, '_deployment_bound', False) and not self.is_pack
                and self.bundle_manifest_sha256 == SOURCE_SHA256)

    def model_input(self, path: Path | None, example: np.ndarray) -> np.ndarray:
        if path is None:
            return example
        raw = read_file_bounded(path, example.size * 4 + 16384)
        # Reject forged headers before allocating from an untrusted shape.
        with io.BytesIO(raw) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('--input requires NumPy .npy format v1 or v2')
            offset = stream.tell()
        if shape != example.shape or dtype != np.float32 or len(raw) != offset + example.size * 4:
            raise ValueError(f'--input must be a float32 tensor of shape {example.shape}')
        arr = np.frombuffer(raw, dtype=dtype, offset=offset).reshape(shape, order='F' if fortran else 'C')
        if not np.isfinite(arr).all():
            raise ValueError(f'--input must be a finite float32 tensor of shape {example.shape}')
        self.input_sha256 = sha256_bytes(raw)
        return arr

    def read_verified_reference_bytes(self, path: Path, *, manifest_key: str | None = None) -> bytearray:
        """Single-read, single-allocation bounded verification of reference artifact bytes."""
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Reference artifact missing: {p}')
        raw = read_file_bounded(p, MAX_REF_READ_BYTES)
        got = sha256_bytes(raw)
        if self._is_bundle_v1:
            try:
                rel_key = str(p.relative_to(self._manifest_rel_root))
            except ValueError as exc:
                raise RuntimeError(f'Reference artifact outside bundle root: {p}') from exc
            if rel_key not in self._bundle_v1_pins:
                raise RuntimeError(f'Reference artifact {rel_key!r} absent from bundle SHA256SUMS')
            exp = self._bundle_v1_pins[rel_key]
            if got != exp:
                raise RuntimeError(f'Reference artifact {rel_key!r} SHA-256 mismatch ({got} != {exp})')
            store_key = manifest_key if manifest_key is not None else rel_key
            self._bundle_manifest['reference_files_sha256'][store_key] = got
            return raw
        key = manifest_key if manifest_key is not None else str(p.relative_to(self._manifest_rel_root))
        ref_map = self._bundle_manifest['reference_files_sha256']
        if key not in ref_map:
            raise RuntimeError(f'Reference artifact {key!r} absent from mandatory BUNDLE_INTEGRITY_MANIFEST.json')
        exp = ref_map[key]
        if got != exp:
            raise RuntimeError(f'Reference artifact {key!r} SHA-256 mismatch ({got} != {exp})')
        return raw

    def verify_reference_file(self, path: Path, *, manifest_key: str | None = None) -> str:
        """Verify bridge/reference artifact SHA-256 against mandatory BUNDLE_INTEGRITY_MANIFEST.json."""
        return sha256_bytes(self.read_verified_reference_bytes(path, manifest_key=manifest_key))

    def load_verified_json(self, path: Path, *, manifest_key: str | None = None) -> dict[str, Any]:
        raw = self.read_verified_reference_bytes(path, manifest_key=manifest_key)
        return load_json_bytes_strict(raw, source_name=str(path))

    def load_verified_npy(self, path: Path, *, manifest_key: str | None = None) -> np.ndarray:
        raw = self.read_verified_reference_bytes(path, manifest_key=manifest_key)
        return np.load(_ZeroCopyBufReader(raw), allow_pickle=False)

    def load_verified_npz(
        self,
        path: Path,
        *,
        manifest_key: str | None = None,
        max_decoded_bytes: int = MAX_NPZ_DECODED_BYTES,
    ) -> dict[str, np.ndarray]:
        """Verify archive digest on single-allocation bytes, inspect ZIP member uncompressed
        sizes & OS MemAvailable watermark BEFORE decompressing ANY member, then materialize safely."""
        raw = self.read_verified_reference_bytes(path, manifest_key=manifest_key)
        with zipfile.ZipFile(_ZeroCopyBufReader(raw), 'r') as zf:
            total_uncomp = sum(info.file_size for info in zf.infolist())
        if total_uncomp > max_decoded_bytes:
            raise RuntimeError(
                f'NPZ decoded size {total_uncomp} B exceeds bounded budget ({max_decoded_bytes} B): {path}'
            )
        if self.backend == 'zcu102' and (not self.mock or self.meminfo_file is not None):
            avail = read_mem_available_bytes(self.meminfo_file or Path('/proc/meminfo'))
            req = len(raw) + total_uncomp + OPENNPU_PY_HEADROOM_BYTES + OPENNPU_MIN_OS_RESERVE_BYTES
            if avail < req:
                raise RuntimeError(
                    f'NPZ load OS MemAvailable watermark violation ({avail >> 20} MiB < required {req >> 20} MiB): {path}'
                )
        with np.load(_ZeroCopyBufReader(raw), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def _get_stage_manifest_entry(self, tpath: Path) -> dict[str, Any]:
        rel = str(tpath.resolve().relative_to(self._manifest_rel_root))
        stages = self._bundle_manifest['stages']
        if self._is_bundle_v1 and rel not in stages:
            if rel not in self._bundle_v1_allowed_stages:
                raise RuntimeError(f'Stage {rel!r} absent from bundle_manifest.json')
            if rel not in self._bundle_v1_pins:
                raise RuntimeError(f'Stage {rel!r} absent from bundle SHA256SUMS')
            traw = read_file_bounded(tpath, MAX_JSON_READ_BYTES)
            tsha = sha256_bytes(traw)
            if tsha != self._bundle_v1_pins[rel]:
                raise RuntimeError(f'Stage {rel!r} task.json SHA-256 mismatch vs SHA256SUMS')
            task = load_json_bytes_strict(traw, source_name=str(tpath))
            img_path = tpath.with_name('image.bin')
            img_rel = str(img_path.resolve().relative_to(self._manifest_rel_root))
            if img_rel not in self._bundle_v1_pins:
                raise RuntimeError(f'Stage {img_rel!r} absent from bundle SHA256SUMS')
            exp_img_b = _req_int(task.get('image_bytes'), 'image_bytes', min_val=1, max_val=MAX_IMG_READ_BYTES)
            img_raw = read_file_bounded(img_path, MAX_IMG_READ_BYTES, exact_bytes=exp_img_b)
            isha = sha256_bytes(img_raw)
            if isha != self._bundle_v1_pins[img_rel]:
                raise RuntimeError(f'Stage {img_rel!r} image.bin SHA-256 mismatch vs SHA256SUMS')
            if task.get('image_sha256') != isha:
                raise RuntimeError(f'Stage {rel!r} image.bin SHA-256 mismatch vs task.json')
            prog = inspect_program(img_raw, task)
            num_slots = (exp_img_b + OPENNPU_SEG_SIZE - 1) // OPENNPU_SEG_SIZE
            min_w = int(prog['min_writable_slot'])
            stages[rel] = dict(
                task_sha256=tsha,
                image_sha256=isha,
                num_slots=num_slots,
                min_writable_slot=min_w,
                writable_ranges=[[min_w * OPENNPU_SEG_SIZE, num_slots * OPENNPU_SEG_SIZE]],
                proof_source='self_attested',
                layout_proven=False,
                order_independent_immutable_proven=False,
                static_sentinel_proven=False,
                non_compact_program_proven=False,
            )
        if rel not in stages:
            raise RuntimeError(f'Stage {rel!r} absent from mandatory BUNDLE_INTEGRITY_MANIFEST.json')
        return stages[rel]

    def load_task(self, stage_name: str) -> dict[str, Any]:
        if stage_name in self._tasks:
            return self._tasks[stage_name]
        tpath = self.model_dir / 'stages' / stage_name / 'task.json'
        entry = self._get_stage_manifest_entry(tpath)
        traw = read_file_bounded(tpath, MAX_JSON_READ_BYTES)
        got_tsha = sha256_bytes(traw)
        if got_tsha != entry['task_sha256']:
            raise RuntimeError(
                f'{stage_name}: task.json SHA-256 mismatch vs bundle manifest ({got_tsha} != {entry["task_sha256"]})'
            )
        task = load_json_bytes_strict(traw, source_name=str(tpath))
        if self.exec_mode == 'resident':
            self._tasks[stage_name] = task
        return task

    def _persist_failure_evidence(self, stage_name: str, payload: dict[str, Any]) -> Path:
        ev_dir = (self.evidence_dir or resolve_tmp_root()) / '_failed_stage_evidence'
        ev_dir.mkdir(parents=True, exist_ok=True)
        ev_path = ev_dir / f'{stage_name}_{time.time_ns()}.json'
        atomic_write_and_sync(ev_path, json.dumps(payload, indent=2) + '\n')
        return ev_path

    def __enter__(self) -> WholeNetExecutor:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._worker is not None:
                try:
                    if not self._worker.failed:
                        self._worker_stats = self._worker.request('stats')
                finally:
                    self._worker.close()
        finally:
            if self._resident_tmp is not None:
                self._resident_tmp.cleanup()
                self._resident_tmp = None

    def finish(self) -> dict[str, Any]:
        """Flush worker statistics and include teardown in executor wall time."""
        self.close()
        cycles = sum(s.get('cycles') or 0 for s in self.stage_stats)
        if self._worker_stats:
            for field, measured in [('loads', self._loads), ('hits', self._cache_hits),
                                    ('dispatches', len(self.stage_stats)), ('total_cycles', cycles),
                                    ('unload_all_count', len(self._phase_boundaries))]:
                if self._worker_stats.get(field) != measured:
                    raise RuntimeError(f'Resident counters disagree on {field}')
        return dict(
            exec_mode=self.exec_mode,
            proof_source=self.proof_source,
            timing_source='mock_cycles' if self.mock else ('rtl_cycles' if self.backend == 'verilator' else 'npu_cycles'),
            input_sha256=self.input_sha256,
            input_kind='external_tensor' if self.input_sha256 else 'packaged_sample',
            unique_stage_loads=len(self._stage_names),
            stage_loads=self._loads if self.exec_mode == 'resident' else len(self.stage_stats),
            dispatches=len(self.stage_stats),
            resident_cache_hits=self._cache_hits,
            subprocess_spawns=self._subprocess_spawns,
            total_hw_ms=round(cycles / (self.clock_mhz * 1000), 6),
            total_wall_ms=round((time.monotonic() - self._started) * 1000, 3),
            unload_all_count=len(self._phase_boundaries),
            resident_phase_transitions=self._phase_boundaries,
            resident_worker_stats=self._worker_stats,
        )

    def unload_all(self, next_phase: str) -> None:
        """Drop slot residency only. The worker retains its UIO lock between phases."""
        if self._worker is not None:
            self._worker.request('unload_all')
            self._stage_run_id.clear()
            self._phase_boundaries.append(dict(
                next_phase=next_phase, after_dispatch=len(self.stage_stats),
                loads=self._loads, hits=self._cache_hits,
            ))

    def _start_worker(self) -> ResidentWorker:
        if self._worker is not None:
            return self._worker
        if sha256_file(self.chain_bin) != self.runner_bin_sha256:
            raise RuntimeError('opennpu-chain executable SHA-256 changed before launch')
        cmd = [
            str(self.chain_bin), 'serve-resident',
            '--ports', str(self.expected_ports), '--uio', self.uio,
            '--mem-dev', self.mem_dev, '--freq-mhz', str(self.clock_mhz),
            '--max-resident-mb', str(self.max_resident_mb),
            '--power' if self.enable_power else '--no-power',
        ]
        if self.mock:
            cmd.append('--mock')
        if self.enable_power and self.ina226_root:
            cmd.extend(['--ina226-root', self.ina226_root])
        for flag, path in [('--lock-file', self.lock_file), ('--quarantine-file', self.quarantine_file),
                           ('--meminfo-file', self.meminfo_file)]:
            if path is not None:
                cmd.extend([flag, str(path)])
        worker = ResidentWorker(cmd, self.timeout)
        self._subprocess_spawns += 1
        try:
            if self.backend == 'zcu102' and not self.mock and self._deployment_bound and self._bound_bitstream_sha256:
                # Handshake guarantees the child worker already holds LOCK_EX on /run/opennpu/hw.lock;
                # re-verify deployment_record.json under that live exclusive lock (0-ns TOCTOU gap).
                worker.request('stats')
                from . import contract
                contract.verify_live_deployment(self._bound_bitstream_sha256, self.clock_mhz, acquire_lock=False)
        except BaseException:
            worker.close()
            raise
        self._worker = worker
        return self._worker

    def _resident_dispatch(
        self, stage: str, stage_dir: Path, task: dict[str, Any], entry: dict[str, Any],
        patches: list[dict[str, Any]], output: Path | None, *, hash_output: bool,
        pinned_stages: list[str] | None = None,
    ) -> dict[str, Any]:
        worker = self._start_worker()
        try:
            # Idempotent load on every use tolerates LRU eviction while pinning live
            # StageRef producers so they cannot be evicted while loading this consumer.
            load_fields: dict[str, Any] = dict(
                stage_id=stage, image_path=str(stage_dir / 'image.bin'),
                task_json=str(stage_dir / 'task.json'), ro_slots=entry['min_writable_slot'],
                expected_task_sha256=entry['task_sha256'], expected_image_sha256=entry['image_sha256'],
            )
            if pinned_stages:
                load_fields['pinned_stages'] = list(pinned_stages)
            loaded = worker.request('load_stage', **load_fields)
            if (loaded.get('sha256') != entry['image_sha256'] or loaded.get('slots') != entry['num_slots']
                    or loaded.get('image_bytes') != task['image_bytes']
                    or type(loaded.get('already_loaded')) is not bool):
                raise RuntimeError(f'{stage}: resident load binding mismatch: {loaded}')
            if loaded['already_loaded']:
                self._cache_hits += 1
            else:
                self._loads += 1
            tag = _req_int(task['task_tag'], 'task_tag', min_val=0, max_val=65535)
            req_fields: dict[str, Any] = dict(
                stage_id=stage, patches=patches, tag=tag, power=self.enable_power,
                hash_output=hash_output,
            )
            if output is not None:
                req_fields['output_path'] = str(output)
            res = worker.request('run_stage', **req_fields)
            if (type(res.get('done_tag')) is not int or res['done_tag'] != tag
                    or res.get('quiescent') is not True or res.get('output_bytes') != task['output_bytes']
                    or res.get('done_status') != '0x00000000'
                    or res.get('first_err_diag') != '0x00000000'
                    or res.get('mmu_fault_status') != '0x00000000'):
                raise RuntimeError(f'{stage}: invalid DONE ownership, CSR status, or quiescence: {res}')
            out_sha = res.get('output_sha256')
            if hash_output:
                if not isinstance(out_sha, str) or len(out_sha) != 64:
                    raise RuntimeError(f'{stage}: missing output_sha256 when hash_output=True: {res}')
            elif out_sha is not None:
                raise RuntimeError(f'{stage}: unexpected output_sha256 when hash_output=False: {res}')
            return dict(res, passed=True, task_cycles=res['cycles'], sha256=out_sha,
                        backend='opennpu_mem', ro_slots=entry['min_writable_slot'],
                        cache_hit=loaded['already_loaded'], load_ms=loaded.get('load_ms'))
        except Exception as exc:
            self._dma_uncertain = True
            ev = self._persist_failure_evidence(stage, dict(stage=stage, error=str(exc)))
            raise RuntimeError(f'Resident failure on {stage} (evidence={ev}): {exc}') from exc

    def run_stage(
        self,
        stage_name: str,
        inputs: list[np.ndarray | StageRef],
        *,
        label: str | None = None,
        hash_output: bool | None = None,
        fetch_output: bool = True,
    ) -> np.ndarray | StageRef:
        if self._closed:
            raise RuntimeError('Executor is closed')
        if self._dma_uncertain:
            raise RuntimeError(f'Refusing to dispatch {stage_name}: prior ZCU102 stage left DMA state uncertain')
        task = self.load_task(stage_name)
        self._stage_names.add(stage_name)
        stage_dir = self.model_dir / 'stages' / stage_name
        img_path = stage_dir / 'image.bin'
        in_descs = task.get('inputs', [])
        if not isinstance(in_descs, list) or len(inputs) != len(in_descs):
            raise ValueError(
                f'{stage_name}: expected {len(in_descs) if isinstance(in_descs, list) else "?"} inputs, got {len(inputs)}'
            )

        # Pre-read admission check (size, 168-slot ceiling, OS MemAvailable watermark) BEFORE reading image.bin!
        # Compute input FP32 working bytes strictly from shape metadata WITHOUT materializing converted tensors!
        exp_img_b = _req_int(task.get('image_bytes'), 'image_bytes', min_val=1, max_val=MAX_IMG_READ_BYTES)
        exp_out_b = _req_int(task.get('output_bytes'), 'output_bytes', min_val=1)
        # Resident hits are independent of storage once loaded. The worker
        # verifies the real length and digest against these pins on cache fill.
        img_len = exp_img_b if self.exec_mode == 'resident' else img_path.stat().st_size
        if img_len != exp_img_b:
            raise RuntimeError(f'{stage_name}: image.bin size {img_len} != task.json image_bytes {exp_img_b}')
        num_slots = (img_len + OPENNPU_SEG_SIZE - 1) // OPENNPU_SEG_SIZE
        if num_slots == 0 or num_slots > OPENNPU_ZCU102_MAX_SLOTS:
            raise RuntimeError(f'{stage_name}: requires {num_slots} slots (> ZCU102 168-slot ceiling)')
        if self.backend == 'zcu102' and (not self.mock or self.meminfo_file is not None):
            in_total_b = sum(
                0 if isinstance(a, StageRef) else int(math.prod(int(d) for d in np.shape(a))) * 4
                for a in inputs
            )
            avail = read_mem_available_bytes(self.meminfo_file or Path('/proc/meminfo'))
            req = (
                num_slots * OPENNPU_SEG_SIZE
                + 2 * img_len
                + 2 * exp_out_b
                + 2 * in_total_b
                + PY_PACK_WORKSPACE_BYTES
                + OPENNPU_PY_HEADROOM_BYTES
                + OPENNPU_MIN_OS_RESERVE_BYTES
            )
            if avail < req:
                raise RuntimeError(
                    f'{stage_name}: OS MemAvailable watermark violation ({avail >> 20} MiB < required {req >> 20} MiB incl. 512 MiB reserve)'
                )

        # The approved manifest pins exact image and task bytes, verified on cache
        # fill by C. Audit also independently decodes program OP5 coverage in Python.
        manifest_entry = self._get_stage_manifest_entry(stage_dir / 'task.json')
        if int(manifest_entry.get('num_slots', -1)) != num_slots:
            raise RuntimeError(
                f'{stage_name}: computed num_slots {num_slots} != manifest {manifest_entry.get("num_slots")}'
            )
        exp_sha = task.get('image_sha256')
        if not isinstance(exp_sha, str) or len(exp_sha) != 64 or exp_sha != manifest_entry['image_sha256']:
            raise RuntimeError(f'{stage_name}: task.json image_sha256 mismatch vs bundle manifest')
        if self._is_bundle_v1:
            if manifest_entry.get('proof_source') != 'self_attested' or not isinstance(manifest_entry.get('writable_ranges'), list):
                raise RuntimeError(f'{stage_name}: malformed self-attested bundle_v1 stage entry')
        elif (
            not _proof(manifest_entry, 'layout_proven', revision=7)
            or manifest_entry.get('order_independent_immutable_proven') is not True
            or manifest_entry.get('static_sentinel_proven') is not True
            or not _proof(manifest_entry, 'non_compact_program_proven', wire=True)
            or not isinstance(manifest_entry.get('writable_ranges'), list)
        ):
            raise RuntimeError(f'{stage_name}: manifest missing order-independent writable_ranges contract')
        allowed_wr = [
            (_req_int(r[0], 'writable_ranges.start', min_val=0), _req_int(r[1], 'writable_ranges.end', min_val=1))
            for r in manifest_entry['writable_ranges']
            if isinstance(r, list) and len(r) == 2
        ]
        if len(allowed_wr) != len(manifest_entry['writable_ranges']) or not allowed_wr:
            raise RuntimeError(f'{stage_name}: malformed writable_ranges in bundle manifest')
        ro_slots = _req_int(manifest_entry.get('min_writable_slot'), 'min_writable_slot',
                            min_val=0, max_val=num_slots)
        got_sha = exp_sha
        if self.exec_mode == 'audit':
            img_bytes = read_file_bounded(img_path, MAX_IMG_READ_BYTES, exact_bytes=exp_img_b)
            got_sha = sha256_bytes(img_bytes)
            if got_sha != exp_sha:
                raise RuntimeError(f'{stage_name}: image.bin SHA-256 mismatch ({got_sha} != {exp_sha})')
            program = inspect_program(img_bytes, task)
            if int(program['min_writable_slot']) != int(manifest_entry['min_writable_slot']):
                raise RuntimeError(
                    f'{stage_name}: decoded min_writable_slot {program["min_writable_slot"]} != manifest {manifest_entry["min_writable_slot"]}'
                )
            bad_wr = _spans_subset_of_allowed(program['op5_spans'], allowed_wr)
            if bad_wr is not None:
                raise RuntimeError(
                    f'{stage_name}: OP5 write [{hex(bad_wr[0])}, {hex(bad_wr[1])}) violates independent writable_ranges contract'
                )

        t0 = time.monotonic()
        if self.backend == 'verilator':
            if program['has_m1_fold'] and not self._verilator_caps.get('supports_m1_fold', False):
                raise RuntimeError(
                    f'{stage_name}: stage uses Folded decode M=1 fold (OP2 flags[7]=1), unsupported by Verilator ELF {self.runner_bin_sha256}'
                )
            raw_img = img_bytes  # Single mutable bytearray from read_file_bounded (zero extra copy!)
            applied_spans: list[tuple[int, int]] = []
            cmd_spans: list[tuple[int, int]] = program['cmd_spans']
            # Enforce identical overlap + command-region exclusion + post-patch command hash on Verilator path
            for arr, desc in zip(inputs, in_descs, strict=True):
                slots = desc.get('slots') if 'slots' in desc else [desc]
                if not isinstance(slots, list) or len(slots) == 0:
                    raise ValueError(f'{stage_name}: empty/invalid slots descriptor: {desc}')
                for sl in slots:
                    packed = pack_input_for_slot(arr, desc['logical_shape'], sl)
                    for addr in _extract_slot_addresses(sl):
                        pend = addr + len(packed)
                        if pend > len(raw_img):
                            raise ValueError(f'{stage_name}: patch OOB @ {hex(addr)} len={len(packed)}')
                        for ps, pe in applied_spans:
                            if addr < pe and ps < pend:
                                raise ValueError(f'{stage_name}: overlapping input patch @ {hex(addr)}')
                        for cs, ce in cmd_spans:
                            if addr < ce and cs < pend:
                                raise ValueError(f'{stage_name}: input patch @ {hex(addr)} overlaps program command/table region')
                        applied_spans.append((addr, pend))
                        raw_img[addr:pend] = packed
            if _hash_spans(raw_img, cmd_spans) != program['cmd_sha256']:
                raise RuntimeError(f'{stage_name}: post-patch Verilator program command-region integrity mismatch')

            if len(raw_img) % 16:
                raw_img.extend(bytes(16 - (len(raw_img) % 16)))

            tag_i = _req_int(task['task_tag'], 'task_tag', min_val=0)
            pages_i = _req_int(task['pages'], 'pages', min_val=1)
            recs_i = _req_int(task['records'], 'records', min_val=1)
            with tempfile.TemporaryDirectory(prefix=f'opennpu_{stage_name}_', dir=str(resolve_tmp_root())) as td:
                td_p = Path(td)
                init_mem = td_p / 'initial.mem'
                cap_mem = td_p / 'capture.mem'
                with init_mem.open('w', encoding='utf-8') as f:
                    mv = memoryview(raw_img)
                    f.writelines(bytes(mv[i:i + 16])[::-1].hex() + '\n' for i in range(0, len(raw_img), 16))
                cmd = [
                    str(self.verilator_bin),
                    f'+ddr={init_mem}',
                    f'+text_capture={cap_mem}',
                    f'+text_tag={tag_i}',
                    f'+text_table={_req_int(task["table"], "table", min_val=0):x}',
                    f'+pages={pages_i}',
                    f'+records={recs_i}',
                    f'+out0={_req_int(task["output"], "output", min_val=0):x}',
                    f'+bytes0={exp_out_b}',
                    '+out1=0', '+bytes1=0', '+out2=0', '+bytes2=0',
                    '+opennpu_r_delay=16',
                    '+opennpu_b_delay=12',
                ]
                # Re-verify approved Verilator binary digest immediately before launch (TOCTOU guard)
                if sha256_file(self.verilator_bin) != self.runner_bin_sha256:
                    raise RuntimeError('Verilator executable SHA-256 changed before launch')
                self._subprocess_spawns += 1
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f'Verilator failed on {stage_name} (rc={proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}'
                    )
                cyc_info = parse_verilator_stdout(
                    proc.stdout, proc.stderr,
                    grammar=str(self._verilator_caps['grammar']),
                    expected_tag=tag_i, expected_pages=pages_i, expected_records=recs_i,
                )
                out_bytes = parse_verilator_capture(cap_mem, int(task['output']), exp_out_b)
                wall_s = time.monotonic() - t0
                self.stage_stats.append(
                    dict(
                        stage=label or stage_name,
                        backend='verilator',
                        wall_s=round(wall_s, 3),
                        cycles=int(cyc_info['resolved_cycles']),
                        task_sha256=manifest_entry['task_sha256'],
                        image_sha256=got_sha,
                        output_sha256=sha256_bytes(out_bytes),
                        done_status=int(cyc_info['resolved_done_status']),
                    )
                )
                return unpack_output_bytes(out_bytes, task)

        # ZCU102 silicon or explicit mock path (strictly opennpu_mem)
        do_hash = self.hash_outputs if hash_output is None else bool(hash_output)
        if self.exec_mode != 'resident':
            if not fetch_output or any(isinstance(a, StageRef) for a in inputs):
                raise ValueError('StageRef and fetch_output=False are supported only in resident exec_mode')
            do_hash = True

        def _execute_in_dir(td_p: Path) -> np.ndarray | StageRef:
            patch_args: list[str] = []
            patches: list[dict[str, Any]] = []
            pinned_producers: list[str] = []
            # Skip redundant per-step input-patch SHA-256 hashing in resident fast path
            # (image.bin is still SHA-256 verified once at load_stage and all CSRs checked).
            patch_digest = hashlib.sha256() if (do_hash or self.exec_mode != 'resident') else None
            pidx = 0
            temp_files: list[Path] = []
            try:
                for arr, desc in zip(inputs, in_descs, strict=True):
                    slots = desc.get('slots') if 'slots' in desc else [desc]
                    if not isinstance(slots, list) or len(slots) == 0:
                        raise ValueError(f'{stage_name}: empty/invalid slots descriptor: {desc}')
                    if isinstance(arr, StageRef):
                        cur_run = self._stage_run_id.get(arr.stage_id, 0)
                        if cur_run == 0:
                            raise RuntimeError(
                                f'{stage_name}: StageRef({arr.stage_id!r}) refers to a stage with no live resident output'
                            )
                        if arr.run_id != 0 and arr.run_id != cur_run:
                            raise RuntimeError(
                                f'{stage_name}: stale StageRef({arr.stage_id!r}, run_id={arr.run_id}) '
                                f'superseded by run_id={cur_run}'
                            )
                        if arr.stage_id not in pinned_producers:
                            pinned_producers.append(arr.stage_id)
                    for sl in slots:
                        if isinstance(arr, StageRef):
                            sl_bytes = _req_int(sl.get('bytes'), 'slot.bytes', min_val=1)
                            src_off = _req_int(arr.offset, 'StageRef.offset', min_val=0)
                            bind_run = arr.run_id if arr.run_id != 0 else self._stage_run_id[arr.stage_id]
                            for addr in _extract_slot_addresses(sl):
                                if patch_digest is not None:
                                    patch_digest.update(struct.pack('<QQQQ', addr, sl_bytes, src_off, bind_run))
                                    patch_digest.update(arr.stage_id.encode('utf-8'))
                                patches.append(dict(
                                    offset=addr, bytes=sl_bytes,
                                    copy_from_stage=arr.stage_id, src_offset=src_off,
                                    src_run=bind_run,
                                ))
                        else:
                            packed = pack_input_for_slot(arr, desc['logical_shape'], sl)
                            pfile = td_p / f'in_{pidx}.bin'
                            pfile.write_bytes(packed)
                            temp_files.append(pfile)
                            for addr in _extract_slot_addresses(sl):
                                if patch_digest is not None:
                                    patch_digest.update(struct.pack('<QQ', addr, len(packed)))
                                    patch_digest.update(packed)
                                patches.append(dict(offset=addr, path=str(pfile), bytes=len(packed)))
                                patch_args.extend(['--patch-in', f'0x{addr:x}:{pfile}'])
                        pidx += 1
                dump_file = (td_p / 'out.bin') if fetch_output else None
                if dump_file is not None:
                    dump_file.unlink(missing_ok=True)
                    temp_files.append(dump_file)
                if self.exec_mode == 'resident':
                    res = self._resident_dispatch(
                        stage_name, stage_dir, task, manifest_entry, patches, dump_file,
                        hash_output=do_hash, pinned_stages=pinned_producers,
                    )
                else:
                    assert dump_file is not None
                    json_file = td_p / 'run.json'
                    cmd = [
                        str(self.chain_bin), 'run-task',
                        '--image', str(img_path),
                        '--task-json', str(stage_dir / 'task.json'),
                        '--expected-task-sha256', str(manifest_entry['task_sha256']),
                        '--mem-backend', 'opennpu_mem',
                        '--pa-w', '40',
                        '--expected-ports', str(self.expected_ports),
                        '--ro-slots', str(ro_slots),
                        '--uio', self.uio,
                        '--mem-dev', self.mem_dev,
                        '--dump-out', str(dump_file),
                        '--json-out', str(json_file),
                        *([] if self.enable_power else ['--no-power']),
                        *(['--ina226-root', self.ina226_root] if (self.enable_power and self.ina226_root) else []),
                        *patch_args,
                    ]
                    if self.lock_file is not None:
                        cmd.extend(['--lock-file', str(self.lock_file)])
                    if self.quarantine_file is not None:
                        cmd.extend(['--quarantine-file', str(self.quarantine_file)])
                    if self.meminfo_file is not None:
                        cmd.extend(['--meminfo-file', str(self.meminfo_file)])
                    if self.mock:
                        cmd.extend(['--mock', '--mock-ports', str(self.expected_ports)])

                    # Re-verify chain runner binary digest immediately before launch (TOCTOU guard)
                    if sha256_file(self.chain_bin) != self.runner_bin_sha256:
                        raise RuntimeError('opennpu-chain executable SHA-256 changed before launch')
                    try:
                        self._subprocess_spawns += 1
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, check=False)
                    except subprocess.TimeoutExpired as exc:
                        self._dma_uncertain = True
                        partial_json = json_file.read_text(encoding='utf-8', errors='replace') if json_file.is_file() else None
                        ev = self._persist_failure_evidence(
                            stage_name,
                            dict(
                                stage=stage_name,
                                error='timeout',
                                timeout_s=self.timeout,
                                cmd=cmd,
                                stdout=(exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or ''))[-1500:],
                                stderr=(exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or ''))[-1500:],
                                partial_json=partial_json,
                            ),
                        )
                        raise RuntimeError(
                            f'opennpu-chain timed out on {stage_name} after {self.timeout}s; DMA uncertain (evidence: {ev})'
                        ) from exc

                    res = None
                    if json_file.is_file():
                        try:
                            res = load_json_strict(json_file)
                        except (json.JSONDecodeError, ValueError):
                            res = None

                    if proc.returncode != 0 or res is None:
                        self._dma_uncertain = True
                        ev = self._persist_failure_evidence(
                            stage_name,
                            dict(
                                stage=stage_name, rc=proc.returncode, res=res,
                                stderr=proc.stderr[-1500:], stdout=proc.stdout[-1500:],
                            ),
                        )
                        raise RuntimeError(
                            f'opennpu-chain failed on {stage_name} (rc={proc.returncode}, evidence={ev}):\n{proc.stderr[-800:]}'
                        )

                ok_hw = (
                    res.get('passed') is True
                    and res.get('mock') is self.mock
                    and res.get('backend') == 'opennpu_mem'
                    and res.get('pa_w') == 40
                    and res.get('n_ports') == self.expected_ports
                    and res.get('n_ctx') == 4
                    and res.get('ro_slots') == ro_slots
                    and res.get('done_status') == '0x00000000'
                    and res.get('first_err_diag') == '0x00000000'
                    and res.get('mmu_fault_status') == '0x00000000'
                    and isinstance(res.get('task_cycles'), int)
                    and not isinstance(res.get('task_cycles'), bool)
                    and int(res['task_cycles']) > 0
                )
                if not ok_hw or (dump_file is not None and not dump_file.is_file()):
                    self._dma_uncertain = True
                    ev = self._persist_failure_evidence(stage_name, dict(stage=stage_name, res=res))
                    raise RuntimeError(f'ZCU102 hardware contract violation on {stage_name} (evidence={ev}): {res}')

                got_out_sha: str | None = res.get('sha256')
                out_bytes: bytearray | None = None
                if dump_file is not None:
                    try:
                        out_bytes = read_file_bounded(dump_file, exp_out_b, exact_bytes=exp_out_b)
                    except (OSError, RuntimeError) as err:
                        ev = self._persist_failure_evidence(stage_name, dict(stage=stage_name, error=str(err), res=res))
                        raise RuntimeError(f'Cannot verify {stage_name} output (evidence={ev})') from err
                    if len(out_bytes) != exp_out_b:
                        ev = self._persist_failure_evidence(
                            stage_name,
                            dict(stage=stage_name, len=len(out_bytes), expected_len=exp_out_b, res=res),
                        )
                        raise RuntimeError(f'ZCU102 output size mismatch on {stage_name} (evidence={ev})')
                    if do_hash:
                        got_out_sha = sha256_bytes(out_bytes)
                        if got_out_sha != res.get('sha256'):
                            ev = self._persist_failure_evidence(
                                stage_name,
                                dict(stage=stage_name, len=len(out_bytes), expected_len=exp_out_b, got_sha=got_out_sha, res=res),
                            )
                            raise RuntimeError(f'ZCU102 output size/SHA-256 mismatch on {stage_name} (evidence={ev})')

                wall_s = time.monotonic() - t0
                st_entry: dict[str, Any] = dict(
                    stage=label or stage_name,
                    backend=self.effective_backend,
                    mock=self.mock,
                    silicon_qualified=self.silicon_qualified,
                    wall_s=round(wall_s, 3),
                    cycles=int(res['task_cycles']),
                    stage_id=stage_name,
                    cache_hit=res.get('cache_hit', False),
                    ctx_id=res.get('ctx_id'),
                    load_ms=res.get('load_ms'),
                    dispatch_wall_ms=res.get('dispatch_wall_ms'),
                    fetch_bytes=res.get('fetch_bytes'),
                    hw_ms=res.get('hw_ms', int(res['task_cycles']) / (self.clock_mhz * 1000)),
                    patch_bytes=sum(patch['bytes'] for patch in patches),
                    passed=True,
                    task_sha256=manifest_entry['task_sha256'],
                    image_sha256=got_sha,
                    input_patches_sha256=patch_digest.hexdigest() if patch_digest is not None else None,
                    output_sha256=got_out_sha,
                    task_tag=task.get('task_tag'),
                    done_tag=res.get('done_tag'),
                    pa_w=res['pa_w'],
                    n_ctx=res['n_ctx'],
                    done_status=res['done_status'],
                    first_err_diag=res['first_err_diag'],
                    mmu_fault_status=res['mmu_fault_status'],
                    ro_slots=ro_slots,
                    n_ports=int(res['n_ports']),
                    power_enabled=self.enable_power,
                )
                st_entry.update(stage_power_fields(res, enabled=self.enable_power and res.get('power_qualified', True) is True, live=self.effective_backend == "zcu102"))
                self.stage_stats.append(st_entry)
                if self.exec_mode == 'resident':
                    run_id = res.get('run_id')
                    if not isinstance(run_id, int) or isinstance(run_id, bool) or run_id <= 0:
                        run_id = self._stage_run_id.get(stage_name, 0) + 1
                    self._stage_run_id[stage_name] = run_id
                    if out_bytes is None:
                        return StageRef(stage_name, 0, run_id)
                elif out_bytes is None:
                    return StageRef(stage_name, 0)
                return unpack_output_bytes(out_bytes, task)
            finally:
                if self.exec_mode == 'resident':
                    for tf in temp_files:
                        tf.unlink(missing_ok=True)

        if self.exec_mode == 'resident':
            if self._resident_tmp is None:
                self._resident_tmp = tempfile.TemporaryDirectory(prefix='zcu102_res_', dir=str(resolve_tmp_root()))
            return _execute_in_dir(Path(self._resident_tmp.name))
        with tempfile.TemporaryDirectory(prefix=f'zcu102_{stage_name}_', dir=str(resolve_tmp_root())) as td:
            return _execute_in_dir(Path(td))
