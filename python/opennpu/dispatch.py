"""Drive the chain runner. Execute each stage once, without ambiguous retries."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from opennpu import manifest as metadata
from .frontend.reference import NumericalMismatch, Reference
from opennpu.bundle import output_stages, unpack
from .frontend.importer import arrays


def _resident_plan(root, doc, native, budget):
    """Account for 16 MiB Seg-MMU slots across the complete live range."""
    last_use = {}
    if native:
        for i, entry in enumerate(doc['bindings']):
            for src in entry['sources'].values():
                if src:
                    last_use[src] = i
    live = {}
    pins = []
    minimum = 16
    for i, (entry, path) in enumerate(zip(doc['bindings'], doc['stages'])):
        live = {key: mb for key, mb in live.items() if last_use[key] >= i}
        pins.append(sorted(live))
        size = metadata.read_doc(root / path)['image_bytes']
        mb = ((size + (1 << 24) - 1) >> 24) * 16
        minimum = max(minimum, sum(live.values()) + mb)
        sid = entry['stage_id']
        if sid in last_use:
            live[sid] = mb
    if not minimum <= budget <= 2688:
        raise ValueError(f'live stage working set requires --max-resident-mb of at least '
                         f'{minimum} MiB (worker limit 2688 MiB, given {budget})')
    return pins


def _clock(args):
    override = getattr(args, 'clock_override', args.freq_mhz != 139.986)
    source = getattr(args, 'clock_source', 'user_override' if override else 'opennpu_v1')
    return dict(clock_mhz=args.freq_mhz,
                clock_source=source,
                clock_override_unverified=override)


def run(args, doc, pinned, *, policy=Reference()):
    from opennpu.board.runtime import atomic_write_and_sync
    root = args.bundle.resolve()
    out = args.out_dir.resolve()
    if root == out or root in out.parents or not 1 <= args.freq_mhz <= 1000:
        raise ValueError('invalid run directory or frequency')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'receipt.json').exists() or any(out.glob('output*.npy')):
        raise ValueError('select a fresh --out-dir')
    records = []
    try:
        return _dispatch(args, doc, pinned, policy, root, out, records)
    except (Exception, KeyboardInterrupt) as exc:
        failure = dict(passed=False, exec_mode=args.mode, mock=args.mock,
                       error=type(exc).__name__, detail=str(exc),
                       steps=records, completed_steps=len(records), **_clock(args))
        if isinstance(exc, NumericalMismatch):
            failure['measurement'] = exc.measurement
        atomic_write_and_sync(out / 'receipt.json', json.dumps(failure, indent=2)+'\n')
        raise


def _dispatch(args, doc, pinned, policy, root, out, records):
    from .board.resident_worker import ResidentWorker
    from opennpu.board.runtime import (pack_input_for_slot, save_npy, atomic_write_and_sync,
                                     stage_power_fields, power_summary)

    from .board.runners import runner_path
    chain = runner_path("chain", args.runner_bin)
    names = {bytes.fromhex(k).decode(): v for k,v in doc['input_names'].items()}
    external = {names[k]:v for k,v in arrays(args.input, names).items()}
    start = time.monotonic()
    power = args.power if args.power is not None else not args.mock
    options = ['--uio', args.uio, '--ports', str(args.ports), '--power' if power else '--no-power']
    if args.mock:
        options.append('--mock')
    worker = None
    native = root / 'chain_plan.json'
    results = {}
    outputs = output_stages(doc)
    offline = False
    if args.mode == 'resident':
        pins = _resident_plan(root, doc, native.is_file(), args.max_resident_mb)
        command = [str(chain), 'serve-resident', *options,
                   '--max-resident-mb', str(args.max_resident_mb),
                   '--freq-mhz', str(args.freq_mhz)]
        if args.mock and not args.runner_bin and not chain.is_file():
            from .mock import OfflineWorker
            worker = OfflineWorker(command, 300, root=root)
            offline = True
        else:
            worker = ResidentWorker(command, 300)
    try:
        with tempfile.TemporaryDirectory(dir=out) as directory:
            work = Path(directory)
            for index, (entry, path) in enumerate(zip(doc['bindings'], doc['stages'])):
                sid = entry['stage_id']
                task = metadata.read_doc(root / path)
                stage = (root / path).parent
                patches = []
                for inp in task['inputs']:
                    name = inp['name']
                    src = entry['sources'][name]
                    if not src and name not in external:
                        continue
                    for slot in inp.get('slots',[inp]):
                        if src and worker and native.is_file():
                            patch = dict(from_stage=src, from_offset=0)
                        else:
                            array = results[src] if src else external[name]
                            raw = pack_input_for_slot(array, inp['logical_shape'], slot)
                            file = work / f'patch-{len(patches)}.bin'
                            file.write_bytes(raw)
                            patch = dict(path=str(file))
                        patches.extend(dict(offset=off, bytes=slot['bytes'], **patch)
                                       for off in slot['addresses'])
                need_host = (
                    (not worker)
                    or (not native.is_file())
                    or (sid in outputs)
                    or (not args.mock and not external)
                )
                output = work / f'{sid}.bin'
                if worker:
                    loaded = worker.request('load_stage', stage_id=sid, pinned_stages=pins[index],
                        task_json=str(root / path), image_path=str(stage / 'image.bin'),
                        expected_task_sha256=pinned[path], expected_image_sha256=task['image_sha256'])
                    if loaded['sha256'] != task['image_sha256'] or loaded['image_bytes'] != task['image_bytes']:
                        raise ValueError('worker loaded a different image')
                    req = dict(stage_id=sid, patches=patches, tag=task['task_tag'],
                               power=power, hash_output=need_host)
                    if need_host:
                        req['output_path'] = str(output)
                    rec = worker.request('run_stage', **req)
                    if (rec['done_tag'] != task['task_tag'] or not rec['quiescent']
                            or rec.get('done_status') != '0x00000000'
                            or rec.get('first_err_diag') != '0x00000000'
                            or rec.get('mmu_fault_status') != '0x00000000'):
                        raise ValueError('bad DONE, hardware error CSR, or outstanding DMA')
                else:
                    details = work / f'{sid}.json'
                    cmd = [chain, 'run-task', '--image', stage / 'image.bin',
                           '--task-json', root / path, '--expected-task-sha256', pinned[path],
                           '--dump-out', output, '--json-out', details, *options]
                    for patch in patches:
                        cmd.extend(['--patch-in', f"{patch['offset']}:{patch['path']}"])
                    subprocess.run(cmd, check=True)
                    rec = json.loads(details.read_text())
                    if rec['passed'] is not True:
                        raise ValueError('audit failed')
                if rec['mock'] != args.mock or rec['n_ports'] != args.ports:
                    raise ValueError('port count or mock mode mismatch')
                if need_host:
                    sha = metadata.digest(output)
                    if sha != rec.get('output_sha256', rec.get('sha256')):
                        raise ValueError('output digest mismatch')
                    data = output.read_bytes()
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError('output changed after dispatch')
                    results[sid] = unpack(data, task)
                    if not args.mock and not external:
                        ref = (stage / 'expected.bin').read_bytes()
                        if hashlib.sha256(ref).hexdigest() != task['expected_sha256']:
                            raise ValueError('stale compiler reference')
                        report = policy.compare(results[sid], unpack(ref, task), exact=(data == ref))
                        rec['reference'] = dict(expected_sha256=task['expected_sha256'], **report)
                        if not report['passed']:
                            raise NumericalMismatch(sid, dict(stage=sid, output=sha, **rec['reference']))
                # Audit mode returns raw sampler fields. Preserve a worker's
                # explicit rejection of an incomplete measured interval.
                rec.update(stage_power_fields(rec, enabled=power and rec.get('power_qualified', True) is True,
                                              live=not args.mock))
                records.append(rec)
                for old in list(results):
                    if old not in outputs and not any(old in e['sources'].values() for e in doc['bindings'][index+1:]):
                        del results[old]
    finally:
        if worker:
            worker.close()
    files = []
    for i, stage_id in enumerate(outputs):
        name = 'output.npy' if i == 0 else f'output_{i}.npy'
        arr = results[stage_id]
        save_npy(out / name, arr)
        files.append(dict(output=name, output_shape=list(arr.shape), stage_id=stage_id))
    cycles = sum(r.get('cycles',r.get('task_cycles')) for r in records)
    receipt = dict(passed=True, exec_mode=args.mode, mock=args.mock, steps=records,
                   silicon_qualified=False, **power_summary(records, enabled=power, live=not args.mock),
                   dispatches=len(records), subprocess_spawns=0 if offline else (1 if worker else len(records)),
                   backend='offline_mock' if offline else 'c_runner', **_clock(args),
                   output='output.npy', output_shape=files[0]['output_shape'],
                   reference_checked=not args.mock and not external,
                   total_hw_ms=None if args.mock else cycles/(1000*args.freq_mhz),
                   total_wall_ms=(time.monotonic()-start)*1000)
    if len(files) > 1:
        receipt['outputs'] = files
    atomic_write_and_sync(out / 'receipt.json', json.dumps(receipt, indent=2)+'\n')
    return receipt
