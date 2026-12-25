#!/usr/bin/env python3
"""Shared receipt, file identity and physical measurement checks for the six-port bundle."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import tempfile

from ..isa.profile import COMPAT_PROFILE, normalize_profile, DEFAULT_PROFILE
from .runners import ROOT, RUNTIME


FINAL_NAME = "FINAL_MANIFEST.json"
FINAL_SCHEMA = "opennpu.final_bitstream.v1"
OPENNPU_UIO_COMPAT_NAMES = {"opennpu", "n1pb"}
DEFAULT_FREQ_PROFILE = 140
CLOCKS = {
    125: 124.988,
    140: 139.986,
    150: 149.985,
    160: 159.984,
    166: 166.650,
    170: 169.983,
}
COMPAT_FIRMWARE = COMPAT_PROFILE + "_zcu102_{profile}m.bit.bin"
FIRMWARE_RE = re.compile(
    rf"^(?:opennpu-zcu102-|{re.escape(COMPAT_PROFILE)}_zcu102_)(125|140|150|160|166|170)m\.bit\.bin$"
)


def firmware_name_for_profile(profile: int, *, compat: bool = False) -> str:
    """Return canonical ZCU102 bitstream filename for a supported shell frequency profile."""
    if type(profile) is not int or profile not in CLOCKS:
        raise ValueError(f"Unsupported shell frequency profile: {profile!r} (expected one of {sorted(CLOCKS)})")
    if compat:
        return COMPAT_FIRMWARE.format(profile=profile)
    return f"opennpu-zcu102-{profile}m.bit.bin"


def expected_clock_mhz(profile: int) -> float:
    """Return exact calibrated ZCU102 PL shell clock in MHz for a supported profile."""
    if type(profile) is not int or profile not in CLOCKS:
        raise ValueError(f"Unsupported shell frequency profile: {profile!r} (expected one of {sorted(CLOCKS)})")
    return CLOCKS[profile]


def parse_firmware_profile(name: str) -> int:
    """Extract integer MHz profile from a canonical ZCU102 bitstream filename."""
    m = FIRMWARE_RE.fullmatch(Path(name).name)
    if not m:
        raise ValueError(f"Unsupported ZCU102 firmware filename: {name!r}")
    return int(m.group(1))


def resolve_uio_path(uio_arg="auto", mock=False, uio_sys=Path("/sys/class/uio")):
    """Resolve one six-port UIO device and bind its device number and register map."""
    if mock:
        device = "/dev/uio4" if uio_arg == "auto" else uio_arg
    else:
        matches = []
        for entry in Path(uio_sys).glob('uio*'):
            name = entry / "name"
            if name.is_file() and name.read_text().strip() in OPENNPU_UIO_COMPAT_NAMES:
                matches.append(entry)
        if len(matches) != 1:
            raise RuntimeError(f"expected exactly one OpenNPU UIO device, found {len(matches)}")
        entry = matches[0]
        device = f"/dev/{entry.name}"
    if not re.fullmatch(r"/dev/uio(?:[4-9]|[1-9][0-9]+)", device) or uio_arg not in ("auto", device):
        raise RuntimeError("reserved or mismatched UIO device (uio0..3 reserved for axi-pmon)")
    if not mock:
        mapping = entry / "maps/map0"
        address, size = (int((mapping / key).read_text(), 0) for key in ("addr", "size"))
        if (address, size) != (0xA0000000, 0x1000):
            raise RuntimeError("unexpected UIO address or length")
        major, minor = map(int, (entry / "dev").read_text().strip().split(":"))
        info = os.stat(device, follow_symlinks=False)
        if not stat.S_ISCHR(info.st_mode) or info.st_rdev != os.makedev(major, minor):
            raise RuntimeError("UIO character device does not match sysfs")
    return device


def read_json(path):
    def reject(v):
        raise ValueError(f'nonfinite JSON number {v}')
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate JSON key')
        return result
    doc = json.loads(Path(path).read_bytes(), parse_constant=reject, object_pairs_hook=unique)
    if not isinstance(doc, dict):
        raise ValueError(f'expected object in {path}')
    return doc


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def is_digest(value):
    return isinstance(value, str) and bool(re.fullmatch('[0-9a-f]{64}', value)) and len(set(value)) > 1


def checked_file(root, spec):
    base = Path(root).resolve()
    name = spec['path']
    if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('relative artifact path required')
    p = (base / name).resolve(strict=True)
    if not p.is_relative_to(base) or not p.is_file() or digest(p) != spec['sha256']:
        raise ValueError(f'artifact mismatch {name}')
    if 'bytes' in spec and spec['bytes'] != p.stat().st_size:
        raise ValueError(f'size mismatch {name}')
    return p


def write_json(path, doc, *, exclusive=False):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.' + target.name + '.', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write((json.dumps(doc, allow_nan=False, indent=2)+'\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if exclusive:
                os.link(tmp, target)
            else:
                os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def require_native(path):
    if platform.machine().lower() in ('aarch64', 'arm64'):
        with Path(path).open('rb') as f:
            hdr = f.read(20)
        if hdr[:6] != b'\x7fELF\x02\x01' or int.from_bytes(hdr[18:20], 'little') != 183:
            raise ValueError('Expected ELF64 AArch64 runner. Rebuild with make clean && make.')


def load_final(path):
    """Validate the release and convert only its deployment fields to the previous fleet schema."""
    path = Path(path)
    doc = read_json(path)
    if ((doc.get('schema') != FINAL_SCHEMA and digest(path) != SEALED['deployment_manifest_sha256']) or doc.get('dma_ports', doc.get('ports')) != 6 or doc.get('pa_w') != 40
            or normalize_profile(doc.get('hw_profile')) != DEFAULT_PROFILE):
        raise ValueError('Expected a six-port 40-bit final manifest')
    clock = doc.get('board_mhz')
    profile = doc.get('shell_profile_mhz')
    bit = doc['bitstream']
    expected = (COMPAT_FIRMWARE.format(profile=profile) if doc['hw_profile'] == COMPAT_PROFILE
                else f'opennpu-zcu102-{profile}m.bit.bin')
    if (type(profile) is not int or profile not in CLOCKS or clock != CLOCKS[profile]
            or doc.get('fast_mhz') != round(2*clock, 4) or bit['firmware_name'] != expected):
        raise ValueError('firmware profile and signed clocks disagree')
    files = {}
    signer = doc.get('signoff_checker')
    fields = [('bitstream', 'bit_bin'), ('dtsi', 'dtsi_overlay')]
    if signer is not None:
        fields.append(('signoff_checker', 'signoff_receipt'))
    for field, legacy in fields:
        f = checked_file(path.parent, doc[field])
        files[legacy] = dict(path=doc[field]['path'], sha256=doc[field]['sha256'], bytes=f.stat().st_size)
    if signer is None:
        if digest(path) != SEALED['deployment_manifest_sha256']:
            raise ValueError('unsigned deployment manifest')
    else:
        checker = read_json(path.parent / files['signoff_receipt']['path'])
        if (checker.get('passed') is not True
                or checker['bitbin']['sha256'] != bit['sha256']
                or checker['dtsi']['sha256'] != doc['dtsi']['sha256']
                or checker['dtsi']['firmware_name'] != expected
                or signer['c14_summary']['passed'] is not True
                or not is_digest(bit['routed_dcp_sha256'])
                or bit['bitstream_usr_access'].lower() != '0x'+bit['routed_dcp_sha256'][:8]):
            raise ValueError('unbound bitstream, DTSI, checkpoint or checker result')
    if Path(bit['path']).name != expected:
        raise ValueError('unexpected firmware filename')
    return dict(status='ATTACHED_SIGNED_40BIT', firmware_name=expected, shell_profile_mhz=profile,
                board_mhz=clock, dma_ports=6, pa_w=40, **files)


def provenance(root, clock, mock, runner_sha=None, *, build_shas=None, expected_bitstream_sha256=None):
    p = Path(os.getenv("OPENNPU_FINAL_MANIFEST", Path(root) / FINAL_NAME))
    if mock or (build_shas is None and not p.is_file()):
        return dict(deployment_manifest_sha256=None, bitstream_sha256=None)
    s = load_final(p)
    if clock != s['board_mhz']:
        raise ValueError('use the exact calibrated --clock-mhz in the final manifest')
    verified_final(p, expected_bitstream_sha256=expected_bitstream_sha256)
    if build_shas is not None:
        if not is_digest(runner_sha):
            raise ValueError('missing chain SHA-256')
        record = verify_build(build_shas, runner_sha, final_manifest=p)
        return dict(provenance='zcu102_real_silicon', build_shas_sha256=digest(build_shas),
                    shell_profile_mhz=s['shell_profile_mhz'], board_mhz=s['board_mhz'],
                    **{k: record[k] for k in ('deployment_manifest_sha256', 'bitstream_sha256',
                        'dtsi_sha256', 'stack_manifest_sha256', 'runtime_binding_sha256', 'resident_inc_sha256')})
    if runner_sha is not None and runner_sha != read_json(p)['verified_zcu102_arm64_chain_bin_sha256']:
        raise ValueError('native chain digest differs from the final manifest')
    return dict(deployment_manifest_sha256=digest(p), bitstream_sha256=s['bit_bin']['sha256'],
                shell_profile_mhz=s['shell_profile_mhz'], board_mhz=s['board_mhz'])


def measure(row, enabled=True):
    data = {k: row.get(k) for k in ('power_w','energy_mj','power_sample_count',
            'power_missing_samples','power_duration_s','power_rail_count','power_degraded')}
    count, missing = data['power_sample_count'], data['power_missing_samples']
    valid = (enabled and row.get('passed') is True and row.get('mock') is not True
             and data['power_degraded'] is False and type(count) is int and count > 0
             and type(missing) is int and missing == 0 and data['power_rail_count'] == 18
             and all(positive(data[k]) for k in ('power_duration_s','power_w','energy_mj')))
    data['power_qualified'] = bool(valid)
    return data


def aggregate_power(rows):
    rows = list(rows)
    valid = bool(rows) and all(r.get('power_qualified') is True and measure(r)['power_qualified'] for r in rows)
    def total(key):
        return sum(r[key] for r in rows) if rows and all(type(r.get(key)) is int and r[key] >= 0 for r in rows) else None
    seconds = math.fsum(r['power_duration_s'] for r in rows) if valid else None
    energy = math.fsum(r['energy_mj'] for r in rows) if valid else None
    return dict(power_qualified=valid, power_degraded=any(r.get('power_degraded') is True for r in rows),
                power_sample_count=total('power_sample_count'), power_missing_samples=total('power_missing_samples'),
                power_duration_s=seconds, power_rail_count=18 if valid else None,
                total_energy_mj=energy, avg_power_w=energy/(1000*seconds) if valid else None)


def unit_cycles(result, repeat):
    total = result.get('total_cycles', result.get('task_cycles'))
    valid = (type(total) is int and total > 0 and result.get('repeat') == repeat
             and result.get('task_cycles') == total)
    return (total, total / repeat) if valid else (0, 0.0)


# Bind the separately distributed, signed six-port bitstream and task set.
STACK_MANIFEST = ROOT / 'release' / 'SOURCE_MANIFEST.json'
SEALED = dict(
    deployment_manifest_sha256='1ecc4d513b0239eb1eb2ce55c0029f342e04b889442fed72f0b87247e500b8c5',
    bitstream_sha256='09096be36c10609753163b61666f8b7bc81cadc5b293ece2e9da381edf6a51d0',
    dtsi_sha256='a8e18f7749a64f86915942b0349c906d4a6a32455c66e7e3b59a8c5e72a31834',
    bundle_manifest_sha256='31ee04e371356f54abb4b43d5e35783cae666db87707a8ee4d3cdd7606a873d2',
    data_files=1049, data_bytes=5455914179, board_mhz=139.986, ports=6, pa_w=40,
)
CHAIN_SOURCES = (
    'runner/opennpu_chain.c', 'runner/resident.inc', 'Makefile',
    'hal/opennpu_hal.c', 'hal/opennpu_hal.h', 'hal/opennpu_lifecycle.h',
    'runner/opennpu_run.c', 'runner/opennpu_runner.c', 'runner/opennpu_runner.h',
    'hal/opennpu_receipt.h', 'hal/opennpu_power.c', 'hal/opennpu_power.h',
    'hal/opennpu_mem_abi.h', 'hal/opennpu_allocator.c',
    'firmware/opennpu_fw_abi.h', 'firmware/opennpu_rv32_fw.c',
    'hal/opennpu_umq.h', 'hal/opennpu_umq.c',
)


def source_binding():
    hashes = {}
    paths = [RUNTIME / name for name in CHAIN_SOURCES]
    paths.extend(sorted(path for path in Path(__file__).parent.glob('*.py') if path.name != 'contract.py'))
    for path in paths:
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f'invalid runtime source {path}')
        name = (path.relative_to(RUNTIME).as_posix() if path.is_relative_to(RUNTIME)
                else f"python/opennpu/board/{path.name}")
        hashes[name] = digest(path)
    return dict(schema='opennpu.runtime_binding.v1', sealed=SEALED, sources=hashes)


def verified_sources():
    """Check all C and Python runtime inputs against the release source index."""
    actual = source_binding()
    if STACK_MANIFEST.is_symlink():
        raise ValueError('unsafe source manifest')
    manifest = read_json(STACK_MANIFEST)
    entries = manifest.get('files')
    if not isinstance(entries, list):
        raise ValueError('source manifest requires a files list')
    index = {e['path']: e['sha256'] for e in entries if isinstance(e, dict) and
             isinstance(e.get('path'), str) and isinstance(e.get('sha256'), str)}
    if len(index) != len(entries):
        raise ValueError('duplicate stack manifest path')
    for name, pin in actual['sources'].items():
        key = name if name.startswith('python/') else 'runtime/' + name
        if index.get(key) != pin:
            raise ValueError(f'source mismatch {name}')
    return actual


def verified_final(manifest, *, expected_bitstream_sha256=None):
    manifest = Path(manifest)
    man_sha = digest(manifest)
    info = load_final(manifest)
    doc = read_json(manifest)
    # 140 MHz default profile ALWAYS binds strictly to the immutable SEALED trust anchor;
    # a co-located signoff_checker.json cannot substitute an unsealed 140 MHz bitstream.
    if info['shell_profile_mhz'] == DEFAULT_FREQ_PROFILE:
        if man_sha != SEALED['deployment_manifest_sha256']:
            raise ValueError('140 MHz profile requires the sealed deployment manifest')
        pin = doc['pinned_bundle_artifacts']['wholenet_integrity_manifest']
        if (info['bit_bin']['sha256'] != SEALED['bitstream_sha256']
                or info['dtsi_overlay']['sha256'] != SEALED['dtsi_sha256']
                or pin['sha256'] != SEALED['bundle_manifest_sha256']):
            raise ValueError('sealed data or PL digest mismatch')
        integrity = checked_file(manifest.parent, pin)
        return read_json(integrity)
    # Non-140 MHz profiles (125/150/160/166/170 MHz): require BOTH signed checker
    # verification (via load_final) AND an independent bitstream SHA-256 trust pin
    # supplied out-of-band (expected_bitstream_sha256 or OPENNPU_EXPECTED_BIT_SHA256).
    if doc.get('schema') != FINAL_SCHEMA or doc.get('signoff_checker') is None:
        raise ValueError('unrecognized multi-frequency deployment manifest')
    pin_sha = (expected_bitstream_sha256 or os.getenv('OPENNPU_EXPECTED_BIT_SHA256') or '').strip().lower()
    if not is_digest(pin_sha):
        raise ValueError(
            f'non-140 MHz profile {info["shell_profile_mhz"]} MHz requires an independent '
            '64-hex bitstream pin via expected_bitstream_sha256 or OPENNPU_EXPECTED_BIT_SHA256'
        )
    if info['bit_bin']['sha256'] != pin_sha:
        raise ValueError('multi-frequency bitstream SHA-256 mismatch vs independent pin')
    pinned_bundle = (doc.get('pinned_bundle_artifacts') or {}).get('wholenet_integrity_manifest')
    if pinned_bundle is not None:
        integrity = checked_file(manifest.parent, pinned_bundle)
        return read_json(integrity)
    return info


def verify_live_deployment(
    expected_bitstream_sha256,
    clock_mhz,
    *,
    state_dir=None,
    boot_id_path=None,
    acquire_lock=True,
):
    """Verify that the live ZCU102 deployment matches the pinned bitstream on this boot.
    When acquire_lock=True, acquires LOCK_SH on hw.lock; pass acquire_lock=False ONLY
    after this process's own resident worker already holds LOCK_EX on hw.lock."""
    if not is_digest(expected_bitstream_sha256):
        raise ValueError('expected_bitstream_sha256 must be a 64-hex digest')
    sdir = Path('/run/opennpu') if state_dir is None else Path(state_dir)
    if sdir.is_symlink() or not sdir.is_dir():
        raise RuntimeError(f'Live deployment state directory unavailable: {sdir}')
    lock_path = sdir / 'hw.lock'
    rec_path = sdir / 'deployment_record.json'
    if lock_path.is_symlink() or not lock_path.is_file():
        raise RuntimeError(f'Missing board lock file: {lock_path}')
    if rec_path.is_symlink() or not rec_path.is_file():
        raise RuntimeError(f'Missing live deployment record: {rec_path}')

    def _check_record():
        if rec_path.is_symlink() or not rec_path.is_file():
            raise RuntimeError(f'Missing live deployment record: {rec_path}')
        rec = read_json(rec_path)
        bpath = Path('/proc/sys/kernel/random/boot_id') if boot_id_path is None else Path(boot_id_path)
        boot_id = bpath.read_text(encoding='utf-8').strip()
        if not boot_id:
            raise RuntimeError(f'Empty kernel boot_id at {bpath}')
        if (rec.get('schema') != 'opennpu.deployment.v1'
                or rec.get('deployed_by_opennpu') is not True
                or rec.get('synthetic') is not False):
            raise RuntimeError(f'Live deployment record is not an authentic OpenNPU deployment: {rec_path}')
        if rec.get('boot_id') != boot_id:
            raise RuntimeError('Live deployment record boot_id does not match current boot')
        if rec.get('bit_bin_sha256') != expected_bitstream_sha256:
            raise RuntimeError('Live deployed bitstream SHA-256 differs from pinned manifest')
        fw = rec.get('firmware_name')
        if not isinstance(fw, str) or CLOCKS.get(parse_firmware_profile(fw)) != clock_mhz:
            raise RuntimeError(f'Live deployment firmware {fw!r} disagrees with --clock-mhz {clock_mhz}')
        if rec.get('board_mhz') is not None and rec.get('board_mhz') != clock_mhz:
            raise RuntimeError(f'Live deployment board_mhz {rec.get("board_mhz")} != {clock_mhz}')
        if rec.get('shell_profile_mhz') is not None and CLOCKS.get(rec.get('shell_profile_mhz')) != clock_mhz:
            raise RuntimeError(f'Live deployment shell_profile_mhz {rec.get("shell_profile_mhz")} disagrees with {clock_mhz}')
        return dict(
            live_deployment_boot_id=boot_id,
            live_firmware_name=fw,
            live_bitstream_sha256=rec['bit_bin_sha256'],
        )

    if not acquire_lock:
        return _check_record()
    fd = os.open(str(lock_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f'Invalid board lock file type: {lock_path}')
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Board lock {lock_path} is held exclusively by another process') from exc
        try:
            return _check_record()
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def verify_data(root, integrity):
    """Expensive once-per-build preflight. Dispatch also checks each actual input."""
    if digest(root / 'BUNDLE_INTEGRITY_MANIFEST.json') != SEALED['bundle_manifest_sha256']:
        raise ValueError('staged integrity manifest mismatch')
    pins = {**integrity['reference_files_sha256'], **integrity['sub_manifests_sha256']}
    for task, row in integrity['stages'].items():
        pins[task] = row['task_sha256']
        pins[Path(task).with_name('image.bin').as_posix()] = row['image_sha256']
    count = len(pins)
    size = sum(checked_file(root, dict(path=name, sha256=pin)).stat().st_size for name, pin in pins.items())
    if (count, size) != (SEALED['data_files'], SEALED['data_bytes']):
        raise ValueError('incomplete data set')
    return count, size


def verify_arm_chain(chain, expected):
    with chain.open('rb') as stream:
        header = stream.read(64)
    if (chain.is_symlink() or not chain.is_file() or not os.access(chain, os.X_OK)
            or len(header) != 64 or header[:7] != b'\x7fELF\x02\x01\x01'
            or int.from_bytes(header[16:18], 'little') not in (2, 3)
            or int.from_bytes(header[18:20], 'little') != 183):
        raise ValueError('OpenNPU requires an executable ELF64 little-endian EM_AARCH64')
    if not is_digest(expected) or digest(chain) != expected:
        raise ValueError('--expected-chain-sha256 mismatch')


def build_identity(expected, runner_sha, *, final_manifest=None):
    if not is_digest(expected) or not is_digest(runner_sha):
        raise ValueError('missing native chain digest')
    sources = verified_sources()['sources']
    deployment = dict(SEALED)
    if final_manifest is not None:
        manifest_path = Path(final_manifest)
        man_sha = digest(manifest_path)
        if man_sha != SEALED['deployment_manifest_sha256']:
            verified_final(manifest_path)
            info = load_final(manifest_path)
            doc = read_json(manifest_path)
            deployment.update(
                deployment_manifest_sha256=man_sha,
                bitstream_sha256=info['bit_bin']['sha256'],
                dtsi_sha256=info['dtsi_overlay']['sha256'],
                board_mhz=info['board_mhz'],
                shell_profile_mhz=info['shell_profile_mhz'],
                firmware_name=info['firmware_name'],
            )
            pin = (doc.get('pinned_bundle_artifacts') or {}).get('wholenet_integrity_manifest')
            if isinstance(pin, dict) and is_digest(pin.get('sha256')):
                deployment['bundle_manifest_sha256'] = pin['sha256']
    return dict(schema='opennpu.arm64_build.v1', **deployment, chain_bin_sha256=expected, runner_bin_sha256=runner_sha,
                elf_machine=183, sources=sources, resident_inc_sha256=sources['runner/resident.inc'],
                runtime_binding_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
                stack_manifest_sha256=digest(STACK_MANIFEST))


def verify_build(path, expected=None, *, final_manifest=None):
    record = read_json(path)
    if final_manifest is None and os.getenv('OPENNPU_FINAL_MANIFEST'):
        cand = Path(os.environ['OPENNPU_FINAL_MANIFEST'])
        if cand.is_file() and record.get('deployment_manifest_sha256') == digest(cand):
            final_manifest = cand
    if Path(path).is_symlink() or record != build_identity(
            record.get('chain_bin_sha256') if expected is None else expected,
            record.get('runner_bin_sha256'),
            final_manifest=final_manifest):
        raise ValueError('build record differs from verified release or native chain pin')
    return record
