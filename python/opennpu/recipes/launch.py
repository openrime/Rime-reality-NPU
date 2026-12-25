"""Run only the approved WholeNet source after comparing every freshly built image."""
import json
import os
from pathlib import Path
import subprocess
import sys

from opennpu import manifest
from .registry import plan


def launch(args, doc, pinned):
    from opennpu.board.portable_models import SOURCE_SHA256, load_pack
    if not args.approved_source:
        raise ValueError('Provide --approved-source WHOLENET_DIR to compare all images before replay')
    if args.ports != 6:
        raise ValueError('WholeNet launch requires six ports')
    approved=args.approved_source.resolve()
    pack = approved / 'PACK_MANIFEST.json'
    if pack.exists():
        pin = os.getenv('OPENNPU_PACK_SHA256')
        if not args.mock and not pin:
            raise ValueError('provide the independent OPENNPU_PACK_SHA256 for live pack replay')
        index = load_pack(approved, pin)
    else:
        integrity = approved / 'BUNDLE_INTEGRITY_MANIFEST.json'
        if integrity.is_symlink() or manifest.digest(integrity) != SOURCE_SHA256:
            raise ValueError('expected the approved WholeNet manifest')
        index = json.loads(integrity.read_text())
    for stage in doc['stages']:
        key=stage.removeprefix('stages/')
        expected=index['stages'][key]['image_sha256']
        if pinned[str(Path(stage).with_name('image.bin'))]!=expected:
            raise ValueError(f'Rebuilt image differs from approved {key}. Check weights and calibration.')
    row=plan(doc['recipe'])
    family=row['family']
    out=args.out_dir.resolve()
    for tree in [args.bundle.resolve(),approved]:
        if tree==out or tree in out.parents:
            raise ValueError('output overlaps input')
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'receipt.json'
    if receipt.exists() or receipt.is_symlink():
        raise ValueError('choose a fresh output directory')
    launcher='visage' if family=='visage_image' else family
    from opennpu.board.runners import runner_path
    chain = runner_path('chain', args.runner_bin)
    cmd=[sys.executable,'-B','-m',f'opennpu.board.{launcher}',
         '--backend','zcu102','--exec-mode',args.mode,'--expected-ports','6',
         '--chain-bin',chain,'--expected-chain-sha256',manifest.digest(chain),
         '--max-resident-mb',str(args.max_resident_mb),'--uio',args.uio,
         '--clock-mhz',str(args.freq_mhz),'--out-json',receipt]
    if family=='visage_image':
        if args.input:
            raise ValueError('Visage requires the approved prompt and noise trajectory')
        cmd.extend(['--out-dir',out,'--mode','full','--steps',str(args.steps)])
    else:
        cmd.extend(['--model',row['model_key']])
        if args.input:
            cmd.extend(['--input',args.input.resolve()])
    if args.mock:
        cmd.append('--mock')
    if args.power is not None:
        cmd.append('--power' if args.power else '--no-power')
    env=dict(os.environ,OPENNPU_WHOLENET_ROOT=str(approved))
    env.setdefault('OPENNPU_TMPDIR',str(out/'.work'))
    print(f"All {len(doc['stages'])} image digests match. Running the verified WholeNet inputs.",flush=True)
    subprocess.run(cmd,env=env,check=True)
    return json.loads(receipt.read_text())
