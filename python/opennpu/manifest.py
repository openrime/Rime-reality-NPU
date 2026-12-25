"""Portable file inventories and task bounds shared by all bundle types."""
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re

from .isa.profile import normalize_profile, DEFAULT_PROFILE

SCHEMA = 'opennpu.bundle.v1'
MANIFEST = 'bundle_manifest.json'
ALIASES = {'resnet-18': 'resnet18', 'qwen3-0.6b-w4': 'qwen3_0p6b_w4', 'visage': 'visage_image'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('duplicate JSON key')
    return result


def portable(value):
    if isinstance(value, dict):
        for k, v in value.items():
            portable(k)
            portable(v)
    elif isinstance(value, list):
        for v in value:
            portable(v)
    elif isinstance(value, str):
        path = PureWindowsPath(value)
        if path.root or path.drive or '..' in path.parts or '\x00' in value:
            raise ValueError(f'nonportable value {value!r}')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('invalid numeric value')


def read_doc(path):
    doc = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    portable(doc)
    return doc


def files(root):
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError(f'non-regular bundle member {p}')
        if p.is_file() and p != root / 'SHA256SUMS':
            name = p.relative_to(root).as_posix()
            if not re.fullmatch(r'[a-zA-Z0-9._+/@-]+', name):
                raise ValueError(f'invalid bundle path {name}')
            yield name, p


def check_task(task, image):
    if normalize_profile(task['hw_profile']) != DEFAULT_PROFILE or task['passed'] is not True:
        raise ValueError('expected a successful fold task')
    size = task['image_bytes']
    if (type(size) is not int or not 0 < size <= 512 << 20 or image.stat().st_size != size
            or not re.fullmatch('[0-9a-f]{64}', task['image_sha256'])):
        raise ValueError('image length or identity mismatch')
    for key in ('table', 'pages', 'output', 'output_bytes', 'task_tag'):
        if type(task[key]) is not int or task[key] < 0:
            raise ValueError(f'invalid task field {key}')
    if (not task['pages'] or task['table'] % 64 or task['table'] + task['pages'] * 128 > size
            or not task['output_bytes'] or task['output'] + task['output_bytes'] > size
            or task['task_tag'] > 65535):
        raise ValueError('invalid task bounds')
    for inp in task['inputs']:
        for slot in inp.get('slots', [inp]):
            if slot['bytes'] <= 0 or any(not 0 <= off <= size - slot['bytes']
                                         for off in slot['addresses']):
                raise ValueError('input out of bounds')


def verify(root, *, dispatch=False):
    """During launch the C loader verifies each full image before allocation."""
    from .board.portable_models import MODEL_DIRS, PORTABLE_SHA256
    sums = root / 'SHA256SUMS'
    if sums.is_symlink() or not sums.is_file():
        raise ValueError('missing or unsafe SHA256SUMS')
    pinned = {}
    for line in sums.read_text(encoding='utf-8').splitlines():
        sha, sep, rel = line.partition('  ')
        if not sep or not re.fullmatch('[0-9a-f]{64}', sha) or rel in pinned:
            raise ValueError('invalid SHA256SUMS')
        pinned[rel] = sha
    paths = dict(files(root))
    if pinned.keys() != paths.keys():
        raise ValueError('missing or unexpected bundle file')
    for rel, path in paths.items():
        if dispatch and path.name == 'image.bin':
            continue
        if digest(path) != pinned[rel]:
            raise ValueError(f'checksum mismatch {rel}')
        if path.suffix == '.json':
            read_doc(path)
    doc = read_doc(paths[MANIFEST])
    if doc['schema'] != SCHEMA or normalize_profile(doc['target']) != DEFAULT_PROFILE:
        raise ValueError('unrecognized format or target')
    model = doc['model']
    if model in MODEL_DIRS:
        ref = 'stages/BUNDLE_INTEGRITY_MANIFEST.json'
        if pinned[ref] != PORTABLE_SHA256[model]:
            raise ValueError('unknown model profile')
        profile = read_doc(paths[ref])
        stages = sorted('stages/' + name for name in profile['stages'])
        for name, row in profile['stages'].items():
            image_name = Path('stages/' + name).with_name('image.bin').as_posix()
            if pinned['stages/' + name] != row['task_sha256']:
                raise ValueError('task differs from model profile')
            if pinned.get(image_name) != row['image_sha256']:
                raise ValueError('image differs from model profile')
        for name, sha in profile['reference_files_sha256'].items():
            if pinned['stages/' + name] != sha:
                raise ValueError('reference differs from profile')
    elif model == 'onnx':
        stages = ['stages/main/task.json']
    else:
        raise ValueError('unknown model')
    if not stages or stages != doc['stages'] or stages != sorted(
            name for name in paths if name.endswith('/task.json')):
        raise ValueError('unbound stages')
    for name in stages:
        task = read_doc(paths[name])
        image = Path(name).with_name('image.bin').as_posix()
        check_task(task, paths[image])
        if task['image_sha256'] != pinned[image]:
            raise ValueError('task/image binding mismatch')
    return doc, pinned
