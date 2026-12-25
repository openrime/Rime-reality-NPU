"""Prebuilt transport and board demo. All execution is explicit and defaults to mock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from .runners import BOARD, ROOT, runner_path
from .portable_models import load_pack
from ..isa.profile import COMPAT_PROFILE

FIRMWARE = "opennpu-zcu102-140m.bit.bin"
COMPAT_FIRMWARE = COMPAT_PROFILE + "_zcu102_140m.bit.bin"
SMOKE_IMAGE = "opennpu-smoke-highddr.bin"
COMPAT_SMOKE_IMAGE = "S0_05_image.bin"
REQUIRED = {
    FIRMWARE: (26510780, "09096be36c10609753163b61666f8b7bc81cadc5b293ece2e9da381edf6a51d0"),
    SMOKE_IMAGE: (19679488, "170d5df43a9c561533e0cf27d8050ced18b408ef58d44fa7b8aaa49ab7a14a04"),
}
DTSI = "opennpu-zcu102-6port.dtsi"
COMPAT_DTSI = "pl-amba-40bit-6port-140m-nofclk.dtsi"
DTSI_SHAS = {
    DTSI: "77ba9c4d7c0c4fd5d9d16dd7c918027965370944c168185e5e9239139006b960",
    COMPAT_DTSI: "a8e18f7749a64f86915942b0349c906d4a6a32455c66e7e3b59a8c5e72a31834",
}

# A trusted digest list can also identify a signed archive by its release suffix.
ARCHIVE_SUFFIXES = {
    '7bin': ('-7bin-w4-decode-pack.tar.gz',),
    '4wave': ('-4wave-arch-pack.tar.gz',),
    'vision-audio': ('-wholenet-vision-audio-4models.tar.gz',
                     '-wholenet-vision-audio-6models.tar.gz'),
    'qwen3-0p6b-w4': ('-wholenet-qwen3-0p6b-w4.tar.gz',),
}
HUB_NAMES = {'qwen3-0p6b-w4': 'qwen3'}
PACKS = {'7bin': ['7bin'], '4wave': ['4wave'], 'starter': ['7bin', '4wave'], 'vision-audio': ['vision-audio'],
         'qwen3': ['qwen3-0p6b-w4'], 'llm-open': ['llm-open'],
         'visage': ['visage-image'], 'visage-image': ['visage-image'],
         'all': ['7bin', '4wave', 'vision-audio', 'qwen3-0p6b-w4',
                 'llm-open', 'visage-image'],
         'hardware': [], 'offline': []}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def extract(path, dest, key):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        total = 0
        with tarfile.open(path, 'r:*') as archive:
            for i, entry in enumerate(archive):
                name = Path(entry.name)
                total += entry.size
                if (name.is_absolute() or '..' in name.parts or '\\' in entry.name
                        or ':' in entry.name or i > 50000 or total > 16 << 30):
                    raise ValueError('invalid archive path or size')
                if entry.isdir():
                    continue
                if not entry.isfile() or entry.issparse():
                    raise ValueError('regular pack members only')
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as f, target.open('xb') as out:
                    shutil.copyfileobj(f, out)
        manifests = list(root.rglob('PACK_MANIFEST.json'))
        if len(manifests) != 1:
            raise ValueError('expected exactly one PACK_MANIFEST.json')
        data = manifests[0].parent
        install(data, dest, key)


def check_identity(doc, key):
    public = HUB_NAMES.get(key, key)
    expected = 'full' if key in ('all', 'llm-open', 'visage-image') else public
    if doc['pack'] not in (key, expected) or doc.get('pack_id', public) not in (key, public):
        raise ValueError(f'wrong pack identity for {key}')
    if key in ('llm-open', 'visage-image') and doc.get('pack_id') != key:
        raise ValueError(f'expected {key} pack_id')
    if key == 'visage-image' and doc.get('models') != ['visage_image']:
        raise ValueError('expected Visage-Image model directory')


def install(data, dest, key):
    check_identity(load_pack(data), key)
    pin = digest(data / 'PACK_MANIFEST.json')
    if dest.exists() or dest.is_symlink():
        load_pack(dest, pin)
    else:
        data.rename(dest)
    print(key, 'PACK_MANIFEST.json SHA-256', pin)


def transfer(args, base, name, pin, target):
    """Only names from the release allowlist or validated Hub index reach here."""
    if args.source == 'local':
        root = args.local_dir.resolve(strict=True)
        src = root / name
        if src.resolve(strict=True) != src or not src.is_file():
            raise ValueError(f'unsafe source for {name}')
        if target is None:
            target = src
        else:
            with src.open('rb') as inp, target.open('xb') as out:
                shutil.copyfileobj(inp, out)
    else:
        target = target or args.packs_dir / name
        if not target.exists():
            partial = target.with_suffix(target.suffix + '.part')
            if partial.is_symlink() or (partial.exists() and partial.stat().st_nlink != 1):
                raise ValueError('unsafe partial download')
            subprocess.run(['curl', '--fail', '--location', '--proto', '=https', '--proto-redir', '=https',
                            '--retry', '2', '--continue-at', '-', '--output', partial, base + '/' + name], check=True)
            if digest(partial) != pin:
                raise ValueError(f'corrupt download, inspect {partial}')
            partial.rename(target)
    if target.is_symlink() or not target.is_file() or digest(target) != pin:
        raise ValueError(f'SHA-256 mismatch for {name}')
    return target


def install_hardware(paths):
    for name, (_, pin) in REQUIRED.items():
        if digest(paths[name]) != pin:
            raise ValueError(f'unapproved firmware asset {name}')
    for dtsi_name, dtsi_pin in DTSI_SHAS.items():
        if dtsi_name in paths and digest(paths[dtsi_name]) != dtsi_pin:
            raise ValueError('unapproved device tree')
    for name in REQUIRED:
        subprocess.run([BOARD / 'scripts/fetch_bitstream.sh', *(['--stage0'] if name == SMOKE_IMAGE else []),
                        '--local-file', paths[name]], check=True)


def fetch_directory(args, base, pins, key):
    prefix = 'packs/' + HUB_NAMES.get(key, key) + '/'
    members = {name[len(prefix):]: pin for name, pin in pins.items() if name.startswith(prefix)}
    if 'PACK_MANIFEST.json' not in members:
        raise ValueError(f'missing pinned {prefix}PACK_MANIFEST.json')
    dest = args.packs_dir / key
    with tempfile.TemporaryDirectory(dir=args.packs_dir) as tmp:
        data = Path(tmp) / key
        for name, pin in members.items():
            target = data / name
            target.parent.mkdir(parents=True, exist_ok=True)
            transfer(args, base, prefix + name, pin, target)
        install(data, dest, key)
    if key == 'hardware':
        paths = {}
        fw_path = dest / 'bitstream' / FIRMWARE
        paths[FIRMWARE] = fw_path if fw_path.exists() else dest / 'bitstream' / COMPAT_FIRMWARE
        smoke_path = dest / SMOKE_IMAGE
        paths[SMOKE_IMAGE] = smoke_path if smoke_path.exists() else dest / COMPAT_SMOKE_IMAGE
        for dtsi_name in DTSI_SHAS:
            if (dest / 'bitstream' / dtsi_name).exists():
                paths[dtsi_name] = dest / 'bitstream' / dtsi_name
        install_hardware(paths)


def selected_packs(name, has_visage):
    # Older Hub indexes and short archive sets omit the separate Visage pack.
    keys = PACKS[name]
    if name == 'all' and not has_visage:
        return [key for key in keys if key != 'visage-image']
    return keys


def fetch(args):
    pins = {}
    if args.sums:
        for row in args.sums.read_text().splitlines():
            h, name = row.split(maxsplit=1)
            if (name in pins or not re.fullmatch('[a-f0-9]{64}', h)
                    or not all(re.fullmatch(r'[\w.-][\w.+-]*', part) and part not in ('.', '..')
                               for part in name.split('/'))):
                raise ValueError('invalid checksum list')
            pins[name] = h
    elif args.pack != 'hardware':
        raise ValueError('supply an independently trusted --sums SHA-256 list')
    base = None
    if args.source == 'local':
        if not args.local_dir:
            raise ValueError('--local-dir is required')
    else:
        if not args.repo or not re.fullmatch(r'[\w.-]+/[\w.-]+', args.repo):
            raise ValueError('supply --repo OWNER/REPO')
        if not re.fullmatch(r'[\w.-]+', args.revision):
            raise ValueError('invalid revision')
        if args.source == 'github':
            base = f'https://github.com/{args.repo}/releases/download/{args.revision}'
        else:
            domain = 'hf-mirror.com' if args.source == 'hf-mirror' else 'huggingface.co'
            prefix = 'datasets/' if args.repo_type == 'dataset' else ''
            base = f'https://{domain}/{prefix}{args.repo}/resolve/{args.revision}'
    args.packs_dir.mkdir(parents=True, exist_ok=True)
    if any(name.startswith('packs/') for name in pins):
        keys = selected_packs(args.pack, any(name.startswith('packs/visage-image/') for name in pins))
        for key in (['hardware'] if args.pack == 'hardware' else keys):
            fetch_directory(args, base, pins, key)
        return
    if args.pack == 'hardware':
        required = {k: v[1] for k, v in REQUIRED.items()}
        for dtsi_name, dtsi_pin in DTSI_SHAS.items():
            if dtsi_name in pins:
                required[dtsi_name] = dtsi_pin
        aliases = {FIRMWARE: COMPAT_FIRMWARE, SMOKE_IMAGE: COMPAT_SMOKE_IMAGE}
        resolved = {}
        for name, pin in required.items():
            compat = aliases.get(name)
            use_compat = (
                compat is not None
                and name not in pins
                and not (args.source == 'local' and (args.local_dir / name).is_file())
                and (compat in pins or (args.source == 'local' and (args.local_dir / compat).is_file()))
            )
            remote = compat if use_compat else name
            if remote in pins and pins[remote] != pin:
                raise ValueError(f'checksum conflicts with release pin for {remote}')
            resolved[name] = transfer(args, base, remote, pin, None)
        install_hardware(resolved)
        return
    keys = selected_packs(args.pack, 'visage-image.tar.gz' in pins)
    if args.pack == 'all' and 'all.tar.gz' in pins:
        keys = ['all']
    selected = {}
    for key in keys:
        public = HUB_NAMES.get(key, key)
        options = {key + '.tar.gz', public + '.tar.gz', 'opennpu-' + public + '.tar.gz'}
        matches = [name for name in pins if '/' not in name and
                   (name in options or name.endswith(ARCHIVE_SUFFIXES.get(key, ())))]
        if len(matches) != 1:
            raise ValueError(f'expected one pinned archive for {key}')
        selected[matches[0]] = key
    for name, key in selected.items():
        path = transfer(args, base, name, pins[name], None)
        extract(path, args.packs_dir / key, key)


def run(args):
    scripts = BOARD / 'scripts'
    cli = [sys.executable, '-B', '-m', 'opennpu.cli']
    worker = runner_path('chain', args.runner_bin)
    demo = ROOT / 'examples/offline_demo'
    out = args.out_dir.absolute()
    packs = args.packs_dir.absolute()
    pins = {}
    for pair in args.pin:
        name, pin = pair.split('=', 1)
        key = 'visage-image' if name == 'visage' else name
        if key in pins:
            raise ValueError(f'duplicate --pin for {key}')
        pins[key] = pin
    if args.visage_mode == 'full' and args.steps < 1:
        raise ValueError('--steps must be at least 1 in Visage full mode')
    mode = '--hardware' if args.hardware else '--mock'
    def call(*cmd, **opts):
        subprocess.run(cmd, check=True, **opts)
    if args.hardware and (os.geteuid() != 0 or not args.owner):
        raise ValueError('explicit hardware setup needs a root shell and --owner LOGIN')
    worker_kind = 'run' if args.pack in ('starter', '4wave', '7bin') else 'chain'
    if (args.hardware or args.pack != 'offline') and not runner_path(worker_kind, args.runner_bin).is_file():
        raise ValueError('build the local workers with make -C runtime')
    if args.pack == 'hardware':
        if args.hardware:
            raise ValueError('hardware pack is a mock preflight only')
        call(*cli, 'doctor')
        return
    checked = {}
    keys = selected_packs(args.pack, (packs / 'visage-image').exists())
    if args.pack == 'all' and (packs / 'all').exists():
        if any((packs / key).exists() for key in keys):
            raise ValueError('use separate pack directories for all.tar.gz and individual packs')
        keys = ['all']
    for key in keys:
        if args.hardware and key not in pins:
            raise ValueError(f'provide --pin {key}=PACK_MANIFEST_SHA256')
        checked[key] = load_pack(packs / key, pins.get(key))
        check_identity(checked[key], key)
    if args.pack == 'offline':
        call(*cli, 'verify', demo)
    out.mkdir(parents=True, exist_ok=False)
    started = False
    rows = []
    try:
        if args.hardware:
            call(scripts / 'board_up.sh', '--execute', '--owner', args.owner)
            started = True
            call(*cli, 'doctor', '--backend', 'zcu102')
        elif worker.is_file() and (BOARD / 'bitstream' / FIRMWARE).is_file():
            call(*cli, 'doctor')
            started = True
        else:
            print('Offline mock only. Firmware and hardware checks skipped.', flush=True)
        flags = [] if args.hardware else ['--mock']
        if args.pack == 'offline':
            call(*cli, 'run', demo, '--mode', 'resident', '--backend',
                 'zcu102' if args.hardware else 'mock', '--out-dir', out / 'offline')
            rows.append(('offline', out / 'offline/receipt.json'))
        for key, doc in checked.items():
            root = packs / key
            if key in ('7bin', '4wave'):
                call(sys.executable, '-B', '-m', 'opennpu.board.starter_pack', key, root, mode,
                     '--out-dir', out / key,
                     *(['--runner-bin', args.runner_bin] if args.runner_bin else []),
                     *(['--expected-sha256', pins[key]] if args.hardware else []))
                rows.append((key, out / key / 'receipt.json'))
                continue
            models = doc.get('models', [])
            if not models or len(set(models)) != len(models):
                raise ValueError('expected unique WholeNet model directories')
            env = dict(os.environ, OPENNPU_WHOLENET_ROOT=str(root), OPENNPU_TMPDIR=str(out / 'work'),
                       OPENNPU_PACK_SHA256=pins.get(key, digest(root / 'PACK_MANIFEST.json')))
            for model in models:
                if model == 'visage_image':
                    family, name = 'visage', model
                    opts = ['--mode', args.visage_mode, '--steps', str(args.steps),
                            '--out-dir', out / name]
                else:
                    family, name = model.split('/')
                    if family not in ('llm_vlm_ssm', 'vision_audio') or not re.fullmatch(r'\w+', name):
                        raise ValueError('invalid model directory')
                    opts = ['--model', name]
                receipt = out / (name + '.json')
                call(sys.executable, '-B', '-m', f'opennpu.board.{family}', '--runner-bin', worker,
                     '--backend', 'zcu102', '--exec-mode', 'resident', '--out-json', receipt, *opts, *flags, env=env)
                rows.append((name, receipt))
        print('Model | Mode | Power (W) | Energy (mJ) | Receipt')
        for name, receipt in rows:
            result = json.loads(receipt.read_bytes())
            if result.get('passed') is not True or result.get('mock') is not (not args.hardware):
                raise ValueError(f'failed or wrong-mode receipt for {name}')
            power = energy = None
            if result.get('power_qualified') is True:
                power = result.get('avg_power_w', result.get('power_w'))
                energy = result.get('total_energy_mj', result.get('energy_mj'))
            print(name, mode, power or 'N/R', energy or 'N/R', receipt, sep=' | ')
    finally:
        if started:
            call(scripts / 'board_down.sh', '--execute' if args.hardware else '--dry-run')


def add_fetch_arguments(parser):
    parser.add_argument('--packs-dir', type=Path, default=ROOT / 'scratch/packs')
    parser.add_argument('--pack', required=True, choices=sorted(set(PACKS) - {'offline', 'visage-image'}))
    parser.add_argument('--source', required=True, choices=['local', 'github', 'hf', 'hf-mirror'])
    parser.add_argument('--local-dir', type=Path)
    parser.add_argument('--sums', type=Path, help='independently trusted SHA-256 list')
    parser.add_argument('--repo')
    parser.add_argument('--repo-type', choices=('dataset', 'model'), default='dataset')
    parser.add_argument('--revision', default='v1.0.0')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    fetch_parser = sub.add_parser('fetch')
    add_fetch_arguments(fetch_parser)
    fetch_parser.set_defaults(action=fetch)
    cmd = sub.add_parser('run')
    cmd.set_defaults(action=run)
    cmd.add_argument('--packs-dir', type=Path, default=ROOT / 'scratch/packs')
    cmd.add_argument('--pack', default='offline', choices=sorted(PACKS))
    mode = cmd.add_mutually_exclusive_group()
    mode.add_argument('--mock', action='store_true')
    mode.add_argument('--hardware', action='store_true')
    cmd.add_argument('--owner')
    cmd.add_argument('--runner-bin', type=Path)
    cmd.add_argument('--out-dir', type=Path, default=ROOT / 'scratch' / f'demo-{time.time_ns()}')
    cmd.add_argument('--visage-mode', choices=('all-77-chain', 'full'), default='full')
    cmd.add_argument('--steps', type=int, default=20)
    cmd.add_argument('--pin', action='append', default=[], metavar='NAME=SHA256')
    args = p.parse_args()
    args.action(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        sys.exit(str(exc))
