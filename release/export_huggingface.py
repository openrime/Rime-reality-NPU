#!/usr/bin/env python3
"""Export a clean OpenNPU v1.0 HuggingFace prebuilt model dataset staging kit."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASET_CARD = """---
license: apache-2.0
pretty_name: OpenNPU v1.0 Prebuilt ZCU102 Model Packs
tags:
  - fpga
  - npu
  - zcu102
  - hardware-accelerator
  - quantized-models
---

# OpenNPU v1.0 — Prebuilt ZCU102 Hardware & Model Packs

Jointly developed by **VIPLAB (Fudan University) & StarSilicon** (Lead Author: [Yanxi Lin](https://github.com/yanxi-lin)).

This dataset hosts the silicon-verified prebuilt model packs and FPGA bitstream bundle for **OpenNPU v1.0** on the Xilinx ZCU102 (`XCZU9EG`, 139.986 MHz shell / 279.972 MHz matrix, 6x 128-bit 40-bit AXI4 ports). Total unpacked payload: **5.11 GB (4.76 GiB)** across 7 packs.

## Packs Included (Exact Verified Inventory)

| Pack | Verified Contents | Unpacked Directory Size |
| --- | --- | ---: |
| `packs/hardware/` | Pinned 140/280 MHz ZCU102 `.bit.bin`, 6-port `.dtsi`, high-DDR smoke image | 44.1 MiB (46.3 MB) |
| `packs/7bin/` | 42 W4-g32 LLM/VLM decode benchmark tasks (Qwen3-0.6B, SmolVLM2-256M) | 42.8 MiB (44.9 MB) |
| `packs/4wave/` | 13 architectural micro-benchmark tasks across 8 operator families | 57.1 MiB (59.9 MB) |
| `packs/vision-audio/` | 4 whole networks (55 stages): ResNet-18, ResNet-50, TinyCLIP ViT-8M, Whisper-Tiny | 327.2 MiB (343.1 MB) |
| `packs/qwen3/` | 1 whole network (29 stages): Qwen3-0.6B W4-g32 | 324.3 MiB (340.0 MB) |
| `packs/llm-open/` | 4 whole networks (293 stages): Qwen3-1.7B W4, SmolVLM2-256M, Mamba-2-370M, Gated-DeltaNet-340M | 1.80 GiB (1.93 GB) |
| `packs/visage-image/` | 1 whole network (77 stages): Visage-Image diffusion pipeline (Text + DiT + VAE) | 2.18 GiB (2.34 GB) |

> **License Compliance Note**: MobileNetV2 and ConvNeXt V2 Tiny are intentionally omitted from redistributed prebuilt packs due to upstream checkpoint terms and can be compiled locally from upstream weights via `opennpu compile --recipe`. See `THIRD_PARTY_LICENSES.md`.

## Quick Fetch & Verify

Download `SHA256SUMS` from this dataset repository (`main` revision) and verify packs locally:

```sh
opennpu fetch --pack hardware --source hf --repo yanxi-lin/OpenNPU-v1.0-prebuilt --revision main --sums SHA256SUMS --packs-dir ./prebuilt_packs
opennpu fetch --pack vision-audio --source hf --repo yanxi-lin/OpenNPU-v1.0-prebuilt --revision main --sums SHA256SUMS --packs-dir ./prebuilt_packs
```

Run fetched packs on ZCU102 (or offline `--mock`) via the pack runner:

```sh
python3 -m opennpu.board.prebuilt run --packs-dir ./prebuilt_packs --pack vision-audio --mock
```

All upstream model weights remain subject to their respective third-party licenses (see `THIRD_PARTY_LICENSES.md`).
"""

UPLOAD_PS1 = r"""param(
    [Parameter(Mandatory=$true)][string]$Repo,
    [switch]$Execute
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $true
}

function Invoke-Checked {
    param([Parameter(Mandatory=$true)][string]$Exe, [string[]]$Args)
    & $Exe @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($Args -join ' ')"
    }
}

Write-Host "[1/2] Checking SHA256SUMS and verifying no unlisted files exist..."
$pyCheck = @'
import hashlib, pathlib, re, sys

root = pathlib.Path(sys.argv[1]).resolve()
sums = root / "SHA256SUMS"
if not sums.is_file():
    raise SystemExit("Missing SHA256SUMS")
pinned = {}
for lineno, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    h, sep, rel = line.partition("  ")
    if not sep or not re.fullmatch(r"[0-9a-f]{64}", h) or rel in pinned:
        raise SystemExit(f"Malformed SHA256SUMS line {lineno}")
    pinned[rel] = h
if not pinned:
    raise SystemExit("Empty SHA256SUMS")

ignored = {"SHA256SUMS", "upload_to_huggingface.ps1", "upload_to_huggingface.sh"}
actual_files = {
    p.relative_to(root).as_posix()
    for p in root.rglob("*")
    if p.is_file() and p.relative_to(root).as_posix() not in ignored
}
extra = sorted(actual_files - set(pinned))
missing = sorted(set(pinned) - actual_files)
if extra or missing:
    raise SystemExit(f"File inventory mismatch: extra={extra[:5]}, missing={missing[:5]}")

for rel, expected in pinned.items():
    digest = hashlib.sha256()
    with (root / rel).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
print(f"Verified {len(pinned)} files OK (0 extra, 0 missing)")
'@
Invoke-Checked -Exe "python" -Args @("-B", "-c", $pyCheck, $PSScriptRoot)

if (-not $Execute) {
    Write-Host "Dry-run passed. Re-run with -Execute to upload to https://huggingface.co/datasets/$Repo (main revision)"
    exit 0
}
Write-Host "[2/2] Uploading verified kit to HuggingFace Hub dataset $Repo (main revision)..."
Invoke-Checked -Exe "hf" -Args @("upload", $Repo, $PSScriptRoot, ".", "--repo-type", "dataset", "--exclude", "upload_to_huggingface.*")
Write-Host "Uploaded verified kit to https://huggingface.co/datasets/$Repo"
"""

UPLOAD_SH = """#!/usr/bin/env bash
set -euo pipefail
REPO="${1:?Usage: upload_to_huggingface.sh OWNER/OpenNPU-v1.0-prebuilt [--execute]}"
EXEC="${2:-}"
DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
(cd "$DIR" && sha256sum -c SHA256SUMS >/dev/null)
python3 -B - "$DIR" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
pinned = {l.split("  ", 1)[1] for l in (root / "SHA256SUMS").read_text().splitlines() if l.strip()}
ignored = {"SHA256SUMS", "upload_to_huggingface.ps1", "upload_to_huggingface.sh"}
actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.relative_to(root).as_posix() not in ignored}
if actual != pinned:
    sys.exit(f"Inventory mismatch: extra={sorted(actual - pinned)[:5]} missing={sorted(pinned - actual)[:5]}")
print(f"SHA256SUMS and exact inventory verified OK ({len(pinned)} files).")
PY
if [[ "$EXEC" != "--execute" ]]; then
    echo "Dry-run passed. Re-run with --execute to upload to https://huggingface.co/datasets/$REPO (main revision)"
    exit 0
fi
hf upload "$REPO" "$DIR" . --repo-type dataset --exclude "upload_to_huggingface.*"
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-packs", type=Path, required=True, help="source packs/ directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    src_packs = args.source_packs.resolve()
    out_dir = args.out_dir.resolve()
    if REPO_ROOT in out_dir.parents or out_dir == REPO_ROOT:
        sys.exit("--out-dir must be outside the source repository")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    (out_dir / "README.md").write_text(DATASET_CARD, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "LICENSE", out_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "NOTICE", out_dir / "NOTICE")
    shutil.copy2(REPO_ROOT / "docs" / "third_party_licenses.md", out_dir / "THIRD_PARTY_LICENSES.md")

    expected_packs = ("hardware", "7bin", "4wave", "vision-audio", "qwen3", "llm-open", "visage-image")
    file_count = 0
    for pack in expected_packs:
        pdir = src_packs / pack
        if not pdir.is_dir():
            sys.exit(f"Missing required pack directory: {pdir}")
        for item in sorted(pdir.rglob("*")):
            if item.is_file() and not item.is_symlink():
                rel = item.relative_to(src_packs)
                link_or_copy(item, out_dir / "packs" / rel)
                file_count += 1

    ps1 = out_dir / "upload_to_huggingface.ps1"
    sh = out_dir / "upload_to_huggingface.sh"
    ps1.write_text(UPLOAD_PS1, encoding="utf-8")
    sh.write_text(UPLOAD_SH, encoding="utf-8")
    sh.chmod(0o755)

    rows: list[str] = []
    for item in sorted(out_dir.rglob("*")):
        if not item.is_file() or item.is_symlink():
            continue
        rel = item.relative_to(out_dir).as_posix()
        if rel in {"SHA256SUMS", "upload_to_huggingface.ps1", "upload_to_huggingface.sh"}:
            continue
        rows.append(f"{sha256_file(item)}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Exported OpenNPU v1.0 HuggingFace kit ({file_count} pack files, {len(rows)} checksummed) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
