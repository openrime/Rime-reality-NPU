"""Additional checks for dynamic stage sets. Prebuilt model pins are never relaxed."""
import json
import re

from opennpu import manifest as metadata


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')


def unpack(data, task):
    from opennpu.board.runtime import unpack_output_bytes
    return unpack_output_bytes(data, task)


def verify_stage(folder):
    from opennpu.verifier.symmem import verify_package_dir
    return verify_package_dir(folder)


def check_stage(folder, task, report):
    image = folder / 'image.bin'
    reference = folder / 'expected.bin'
    metadata.check_task(task, image)
    if (task['image_sha256'] != metadata.digest(image)
            or report['image_sha256'] != task['image_sha256']
            or task['expected_sha256'] != metadata.digest(reference)
            or reference.stat().st_size != task['output_bytes']
            or report['total_records'] != task['records']
            or report['pages'] != task['pages']
            or report['compiler_imports'] != 0
            or not all(report[k] is True for k in
                       ('passed','non_circular','sram_bounds_ok','output_ddr_100pct_written'))):
        raise ValueError('stage image, reference or symbolic memory mismatch')


def output_stages(doc):
    """Ordered result bindings. Older bundles export the last stage."""
    ids = [entry['stage_id'] for entry in doc['bindings']]
    outputs = doc.get('output_stages', ids[-1:])
    if not isinstance(outputs, list) or not outputs or any(sid not in ids for sid in outputs):
        raise ValueError('invalid graph outputs')
    return outputs


def make_plan(root, doc):
    """Native from_stage is a byte copy. Never reinterpret FP32 bytes as BF16."""
    stages, steps, tasks, plans = [], [], {}, {}
    external = set(doc['input_names'].values())
    used = set()
    for i, entry in enumerate(doc['bindings']):
        sid = 'main' if len(doc['bindings']) == 1 else f'stage_{i:03d}'
        if entry['stage_id'] != sid or doc['stages'][i] != f'stages/{sid}/task.json':
            raise ValueError('invalid stage order or path')
        rel = f'stages/{sid}/'
        task = metadata.read_doc(root / rel / 'task.json')
        stages.append(dict(stage_id=sid, image_path=rel+'image.bin', task_json=rel+'task.json',
                           expected_task_sha256=metadata.digest(root / rel / 'task.json'),
                           expected_image_sha256=task['image_sha256']))
        if set(entry['sources']) != {t['name'] for t in task['inputs']}:
            raise ValueError('unbound stage input')
        patches = []
        for inp in task['inputs']:
            src = entry['sources'][inp['name']]
            if src is None:
                if inp['name'] not in external:
                    raise ValueError('unknown external input')
                continue
            if src not in tasks or tasks[src]['logical_output_shape'] != inp['logical_shape']:
                raise ValueError('invalid producer, order or shape')
            prev = tasks[src]
            used.add(src)
            for slot in inp.get('slots', [inp]):
                matching = ('spatial_output_shape' not in prev
                            and prev['output_dtype'] == slot['dtype']
                            and prev['physical_output_shape'] == slot['physical_shape']
                            and prev['output_bytes'] == slot['bytes'])
                if not matching:
                    plans['repack'] = True
                for offset in slot['addresses']:
                    patches.append(dict(offset=offset, bytes=slot['bytes'], from_stage=src, from_offset=0))
        steps.append(dict(stage_id=sid, patches=patches))
        tasks[sid] = task
    if not stages or len(stages) != len(doc['stages']) or used | set(output_stages(doc)) != set(tasks):
        raise ValueError('unused stage or missing result')
    if plans or any(len(s['patches']) > 64 for s in steps):
        # Host must dispatch these separately after converting the preceding output.
        return {f"run_{s['stage_id']}.json": dict(stages=[s], steps=[dict(stage_id=s['stage_id'])])
                for s in stages}
    return {'chain_plan.json': dict(stages=stages, steps=steps)}


def verify(root):
    sums = root / 'SHA256SUMS'
    if sums.is_symlink():
        raise ValueError('unsafe checksums')
    actual = dict(metadata.files(root))
    pinned = {}
    for line in sums.read_text(encoding='utf-8').splitlines():
        sha, sep, name = line.partition('  ')
        if not sep or not re.fullmatch('[0-9a-f]{64}', sha) or name in pinned:
            raise ValueError('bad checksum format')
        pinned[name] = sha
    if set(actual) != set(pinned):
        raise ValueError('unexpected bundle member or missing file')
    for name, path in actual.items():
        if metadata.digest(path) != pinned[name]:
            raise ValueError(f'checksum mismatch {name}')
        if path.suffix == '.json':
            metadata.read_doc(path)
    doc = metadata.read_doc(root / metadata.MANIFEST)
    if (doc['schema'], metadata.normalize_profile(doc['target']), doc['model']) != (metadata.SCHEMA,'opennpu_v1','onnx'):
        raise ValueError('unknown developer bundle')
    if sorted(doc['stages']) != sorted(n for n in actual if n.endswith('/task.json')):
        raise ValueError('unbound tasks')
    expected = make_plan(root, doc)
    if set(expected) != {n for n in actual if re.fullmatch(r'(chain_plan|run_stage_[0-9]+)\.json', n)}:
        raise ValueError('unexpected native plans')
    for name, plan in expected.items():
        if metadata.read_doc(root / name) != plan:
            raise ValueError('chain plan mismatch')
    for name in doc['stages']:
        task = metadata.read_doc(root / name)
        folder = (root / name).parent
        report = verify_stage(folder)
        if json.loads(json.dumps(report)) != metadata.read_doc(folder / 'symmem.json'):
            raise ValueError('stale symbolic memory report')
        check_stage(folder, task, report)
    return doc, pinned
