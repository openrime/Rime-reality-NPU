#!/usr/bin/env python3
"""Detached SHA-256 provenance and offline Ed25519 signing for OpenNPU releases."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

EXCLUDE_NAMES = {"SHA256SUMS", "SHA256SUMS.sig", "RELEASE_KEY.pub.der"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_checksums(args: argparse.Namespace) -> int:
    root = args.dir.resolve()
    out = args.out.resolve() if args.out else root / "SHA256SUMS"
    rows: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in EXCLUDE_NAMES or rel.endswith(".sig") or path.resolve() == out:
            continue
        rows.append(f"{sha256_file(path)}  {rel}")
    out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"Wrote {len(rows)} SHA-256 entries to {out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = args.dir.resolve()
    sums = args.sums.resolve() if args.sums else root / "SHA256SUMS"
    if not sums.is_file():
        sys.exit(f"Missing checksum manifest: {sums}")
    count = 0
    for lineno, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or not re.fullmatch(r"[0-9a-f]{64}", digest):
            sys.exit(f"Malformed checksum line {lineno}: {line}")
        target = (root / rel).resolve()
        if root not in target.parents or not target.is_file():
            sys.exit(f"Missing or invalid artifact: {rel}")
        actual = sha256_file(target)
        if actual != digest:
            sys.exit(f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}")
        count += 1
    if args.sig:
        if not args.pubkey:
            sys.exit("--sig requires --pubkey")
        subprocess.run(
            [
                "openssl", "pkeyutl", "-verify",
                "-pubin", "-inkey", str(args.pubkey),
                "-rawin", "-in", str(sums), "-sigfile", str(args.sig),
            ],
            check=True,
        )
        der = subprocess.check_output(
            ["openssl", "pkey", "-pubin", "-in", str(args.pubkey), "-outform", "DER"]
        )
        fp = hashlib.sha256(der).hexdigest()
        print(f"Verified Ed25519 signature (DER pubkey SHA-256: {fp})")
    print(f"PASS: verified {count} artifacts against {sums.name}")
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    sums = args.sums.resolve()
    sig = args.sig.resolve() if args.sig else sums.with_name(sums.name + ".sig")
    subprocess.run(
        [
            "openssl", "pkeyutl", "-sign",
            "-inkey", str(args.key),
            "-rawin", "-in", str(sums), "-out", str(sig),
        ],
        check=True,
    )
    der = subprocess.check_output(
        ["openssl", "pkey", "-in", str(args.key), "-pubout", "-outform", "DER"]
    )
    fp = hashlib.sha256(der).hexdigest()
    print(f"Signed {sums.name} -> {sig.name} (DER pubkey SHA-256: {fp})")
    return 0


def cmd_source_manifest(args: argparse.Namespace) -> int:
    import json

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "python"))
    from opennpu.board import contract

    binding = contract.source_binding()
    files = []
    for name, digest_hex in sorted(binding["sources"].items()):
        rel = name if name.startswith("python/") else f"runtime/{name}"
        files.append({"path": rel, "sha256": digest_hex})
    doc = {
        "schema": "opennpu.source_manifest.v1",
        "files": files,
    }
    out = args.out.resolve() if args.out else repo / "release" / "SOURCE_MANIFEST.json"
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(files)} runtime source hashes to {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("checksums", help="generate detached SHA256SUMS")
    p_sum.add_argument("--dir", type=Path, required=True)
    p_sum.add_argument("--out", type=Path)
    p_sum.set_defaults(fn=cmd_checksums)

    p_ver = sub.add_parser("verify", help="verify SHA256SUMS and optional Ed25519 signature")
    p_ver.add_argument("--dir", type=Path, required=True)
    p_ver.add_argument("--sums", type=Path)
    p_ver.add_argument("--sig", type=Path)
    p_ver.add_argument("--pubkey", type=Path)
    p_ver.set_defaults(fn=cmd_verify)

    p_sign = sub.add_parser("sign", help="sign SHA256SUMS offline with an Ed25519 private key")
    p_sign.add_argument("--sums", type=Path, required=True)
    p_sign.add_argument("--key", type=Path, required=True)
    p_sign.add_argument("--sig", type=Path)
    p_sign.set_defaults(fn=cmd_sign)

    p_src = sub.add_parser("source-manifest", help="generate release/SOURCE_MANIFEST.json for live board binding")
    p_src.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p_src.add_argument("--out", type=Path)
    p_src.set_defaults(fn=cmd_source_manifest)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
