"""Create a portable, independently pinned view of a whole-network package.

A profile fixes task/image bytes, reference tensors and sanitized display metadata.
It deliberately omits development host paths, unrelated models, source build
metadata and ELF bindings. Supply the target executable digest at launch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PACK_SCHEMA = "opennpu.prebuilt_pack.v1"
BUNDLE_SCHEMA = "opennpu.bundle_integrity.v1"
# Sealed third-party manifests retain their original schema identifiers.
# Match exact opaque wire tags by digest, before interpreting any fields.
_SEALED_SCHEMAS = {
    "524aa8bdc7441922da70a5f679fe80737bec9aa41af705b68b3dbfa192872227": PACK_SCHEMA,
    "675b88ca2de9bde894d62dd938020246321607878a7041b5cab2dca626a9f00d": BUNDLE_SCHEMA,
}


def schema_id(value):
    if not isinstance(value, str):
        raise ValueError("manifest schema must be a string")
    return _SEALED_SCHEMAS.get(hashlib.sha256(value.encode()).hexdigest(), value)


SOURCE_SHA256 = '31ee04e371356f54abb4b43d5e35783cae666db87707a8ee4d3cdd7606a873d2'
MODEL_DIRS = {
    'resnet18': 'vision_audio/resnet18',
    'qwen3_0p6b_w4': 'llm_vlm_ssm/qwen3_0p6b_w4',
    'visage_image': 'visage_image',
}
PORTABLE_SHA256 = {
    'resnet18': '6784c2888a6f2772e01f5503801db41bd644ab8e482b904a66e29b2473c09c66',
    'qwen3_0p6b_w4': '796b7cacc3b6d0cb2617921bea1114d84c2959cf7a87e929ef1c0ddd820516d9',
    'visage_image': 'de8d4e81791d0e6a8930b651cd910b667a2cd0b81695671122e7f47bbdcf362c',
}


def _json_bytes(doc: dict[str, Any]) -> bytes:
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _verify(raw: bytes, expected: str, name: str) -> bytes:
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'{name}: SHA-256 mismatch')
    return raw


def _trajectory(root: Path) -> Path:
    for candidate in (
        root / 'external/visage_TRAJECTORY.npz',
        root / 'visage_image/TRAJECTORY.npz',
        root.parent / 'external/visage_TRAJECTORY.npz',
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Missing external/visage_TRAJECTORY.npz')


def _profile(root: Path, model: str) -> tuple[bytes, dict[str, bytes]]:
    prefix = MODEL_DIRS[model] + '/'
    path = root / 'BUNDLE_INTEGRITY_MANIFEST.json'
    source = json.loads(_verify(path.read_bytes(), SOURCE_SHA256, path.name))
    doc = {key: source[key] for key in (
        'schema', 'deployment_profile', 'layout_abi', 'expected_ports', 'expected_pa_w',
    )}
    stages = {k: v for k, v in source['stages'].items() if k.startswith(prefix + 'stages/')}
    refs, clean = {}, {}
    for rel, digest in source['reference_files_sha256'].items():
        if rel == 'external/visage_TRAJECTORY.npz' and model == 'visage_image':
            refs[rel] = digest
        if not rel.startswith(prefix) or rel in {
            prefix + 'stage_inputs.npz', 'visage_image/stage_sample_inputs.npz',
        }:
            continue
        if rel.endswith('.json'):
            meta = json.loads(_verify((root / rel).read_bytes(), digest, rel))
            for key in ('checkpoint_dir', 'input_image'):
                meta.pop(key, None)
            clean[rel] = _json_bytes(meta)
            digest = hashlib.sha256(clean[rel]).hexdigest()
        refs[rel] = digest
    doc.update(portable_model=model, original_manifest_sha256=SOURCE_SHA256, stages=stages,
               stage_count=len(stages), reference_files_sha256=refs)
    return _json_bytes(doc), clean


def export_model(root: Path, dest: Path, model: str) -> None:
    """Copy only the selected model into a fresh destination, without links."""
    root, dest = Path(root).resolve(), Path(dest).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Model package root is missing: {root}')
    if dest == root or root in dest.parents:
        raise ValueError('Output must be outside the source package')
    encoded, clean = _profile(root, model)
    _verify(encoded, PORTABLE_SHA256[model], model)
    doc = json.loads(encoded)
    files = dict(doc['reference_files_sha256'])
    for rel, entry in doc['stages'].items():
        files[rel] = entry['task_sha256']
        files[str(Path(rel).with_name('image.bin'))] = entry['image_sha256']
    for rel, digest in files.items():
        target = dest / rel
        if dest not in target.resolve().parents:
            raise ValueError(f'Invalid output path for {rel}')
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = clean.get(rel)
        if raw is None:
            path = _trajectory(root) if rel == 'external/visage_TRAJECTORY.npz' else root / rel
            raw = path.read_bytes()
        _verify(raw, digest, rel)
        with target.open('xb') as stream:
            stream.write(raw)
        del raw
    with (dest / 'BUNDLE_INTEGRITY_MANIFEST.json').open('xb') as stream:
        stream.write(encoded)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate pack manifest key")
    return result


def load_pack(root: Path, expected: str | None = None) -> dict[str, Any]:
    """Read an exact, self-contained file set. A trusted external pin binds its origin."""
    import re
    root = Path(root)
    path = root / "PACK_MANIFEST.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 16 << 20:
        raise ValueError("missing or unsafe PACK_MANIFEST.json")
    raw = path.read_bytes()
    if expected is not None:
        _verify(raw, expected, path.name)
    doc = json.loads(raw, object_pairs_hook=_unique)
    if schema_id(doc.get("schema", PACK_SCHEMA)) not in (PACK_SCHEMA, BUNDLE_SCHEMA):
        raise ValueError("unsupported pack schema")
    if doc.get("pack") not in ("hardware", "7bin", "4wave", "vision-audio", "qwen3", "qwen3-0p6b-w4", "all", "full"):
        raise ValueError("unknown pack")
    files = doc.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("nonempty pack files map required")
    seen = set()
    for member in root.rglob("*"):
        if member.is_symlink() or not (member.is_dir() or member.is_file()):
            raise ValueError(f"unexpected link or special member {member.name}")
        if member.is_dir() or member == path:
            continue
        key = member.relative_to(root).as_posix()
        if not re.fullmatch(r"[0-9a-f]{64}", files.get(key, "")):
            raise ValueError(f"unlisted pack member {key}")
        h = hashlib.sha256()
        with member.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
        if h.hexdigest() != files[key]:
            raise ValueError(f"pack SHA-256 mismatch for {key}")
        seen.add(key)
    if set(files) != seen:
        raise ValueError("missing or invalid pack paths")
    for task, row in doc.get("stages", {}).items():
        if (not task.endswith("/task.json") or files.get(task) != row["task_sha256"] or task not in files
                or files.get(task[:-9] + "image.bin") != row["image_sha256"] or task[:-9] + "image.bin" not in files):
            raise ValueError(f"unbound pack stage {task}")
    for key, sha in doc.get("reference_files_sha256", {}).items():
        if key not in files or files[key] != sha:
            raise ValueError(f"unbound pack reference {key}")
    return doc


def export_pack(root: Path, dest: Path, name: str, prefixes: list[str]) -> None:
    """Make a private subset of a pinned WholeNet tree, preserving stage/reference identities."""
    import shutil
    src = root / 'BUNDLE_INTEGRITY_MANIFEST.json'
    doc = json.loads(_verify(src.read_bytes(), SOURCE_SHA256, src.name))
    if not prefixes or any(not key or key.startswith('/') or '..' in key.split('/') for key in prefixes):
        raise ValueError('select relative WholeNet model directories')
    folders = tuple(k.rstrip('/') + '/' for k in prefixes)
    stages = {k: v for k, v in doc['stages'].items() if k.startswith(folders)}
    if any(not any(k.startswith(prefix) for k in stages) for prefix in folders):
        raise ValueError('missing model stages')
    refs = {k: v for k, v in doc['reference_files_sha256'].items() if k.startswith(folders)}
    if 'visage_image' in prefixes:
        key = 'external/visage_TRAJECTORY.npz'
        refs[key] = doc['reference_files_sha256'][key]
    files = dict(refs)
    for key, row in stages.items():
        files[key] = row['task_sha256']
        files[str(Path(key).with_name('image.bin'))] = row['image_sha256']
    dest.mkdir(parents=True, exist_ok=False)
    for key in files:
        target = dest / key
        if dest.resolve() not in target.resolve().parents or root.resolve() not in (root / key).resolve().parents:
            raise ValueError('invalid source member')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / key, target)
    subset = {k: doc[k] for k in ('schema', 'deployment_profile', 'layout_abi', 'expected_ports', 'expected_pa_w')}
    subset.update(schema=PACK_SCHEMA, pack=name, models=prefixes, stages=stages, stage_count=len(stages),
                  files=files, reference_files_sha256=refs)
    (dest / 'PACK_MANIFEST.json').write_bytes(_json_bytes(subset))
    load_pack(dest)
