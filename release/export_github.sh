#!/usr/bin/env bash
# Export a clean OpenNPU v1.0 Git bundle, SHA-256 verified ZCU102 release assets,
# detached SHA256SUMS, and Windows/POSIX publish scripts into an external staging directory.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
PYTHON="${PYTHON:-python3}"
VERSION="${VERSION:-v1.0.0}"
AUTHOR_NAME="${AUTHOR_NAME:-Yanxi Lin}"
AUTHOR_EMAIL="${AUTHOR_EMAIL:-yanxi-lin@users.noreply.github.com}"
OUT_DIR=""
ASSETS_DIR=""

while (($#)); do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --assets-dir) ASSETS_DIR="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: export_github.sh --out-dir DIR [--assets-dir DIR] [--version v1.0.0]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$OUT_DIR" ]] || { echo "--out-dir is required" >&2; exit 2; }
OUT_DIR="$(mkdir -p "$OUT_DIR" && cd "$OUT_DIR" && pwd -P)"
[[ "$OUT_DIR" != "$REPO_ROOT" && "$OUT_DIR" != "$REPO_ROOT/"* ]] || { echo "--out-dir must be outside the source repository" >&2; exit 2; }

rm -rf "$OUT_DIR/release_assets" "$OUT_DIR/.git_stage"
mkdir -p "$OUT_DIR/release_assets" "$OUT_DIR/.git_stage"

echo "[1/4] Refreshing runtime SOURCE_MANIFEST.json and staging clean source tree..."
"$PYTHON" -B "$REPO_ROOT/release/provenance.py" source-manifest --repo "$REPO_ROOT"

tar -C "$REPO_ROOT" \
    --exclude='.git' \
    --exclude='build' \
    --exclude='runtime/build' \
    --exclude='rtl/sim/build' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='*.pyc' \
    --exclude='*.o' \
    --exclude='*.a' \
    --exclude='*.ko' \
    -cf - . | tar -C "$OUT_DIR/.git_stage" -xf -

echo "[2/4] Creating single-commit Git bundle ($VERSION)..."
(
    cd "$OUT_DIR/.git_stage"
    git init -q -b main
    git config gc.auto 0
    git config user.name "$AUTHOR_NAME"
    git config user.email "$AUTHOR_EMAIL"
    git add -A
    GIT_COMMITTER_NAME="$AUTHOR_NAME" GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL" \
    GIT_AUTHOR_NAME="$AUTHOR_NAME" GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL" \
    git commit -q -m "OpenNPU $VERSION: initial public release (VIPLAB Fudan University & StarSilicon)"
    git tag -a "$VERSION" -m "OpenNPU $VERSION"
    git bundle create "$OUT_DIR/opennpu-$VERSION.bundle" HEAD main "$VERSION"
    git rev-parse HEAD > "$OUT_DIR/RELEASE_COMMIT.txt"
)
rm -rf "$OUT_DIR/.git_stage"

echo "[3/4] Staging silicon-verified ZCU102 release assets by pinned SHA-256..."
cp "$REPO_ROOT/fpga/zcu102/dts/opennpu-zcu102-6port.dtsi" "$OUT_DIR/release_assets/opennpu-zcu102-6port.dtsi"

if [[ -n "$ASSETS_DIR" ]]; then
    "$PYTHON" -B - "$ASSETS_DIR" "$OUT_DIR/release_assets" <<'PY'
import hashlib, os, shutil, sys
from pathlib import Path

src_dir = Path(sys.argv[1]).resolve()
dst_dir = Path(sys.argv[2]).resolve()

PINNED = {
    "09096be36c10609753163b61666f8b7bc81cadc5b293ece2e9da381edf6a51d0": "opennpu-zcu102-140m.bit.bin",
    "170d5df43a9c561533e0cf27d8050ced18b408ef58d44fa7b8aaa49ab7a14a04": "opennpu-smoke-highddr.bin",
    "b31a4578447121889f3ec17d03c078564aac1078830ab3b058fb74e42f39fcab": "opennpu-v1.0-7bin-w4-decode-pack.tar.gz",
    "bf3d27c729b3530e90d6a633bda684befa52bb1c609141bc5ebc3dff60267e94": "opennpu-v1.0-4wave-arch-pack.tar.gz",
    "9e81baeadc7418a2872db8f975f44ba58bae2d1dd897c858b37f9dcb902f0ba5": "opennpu-v1.0-wholenet-vision-audio-4models.tar.gz",
    "ba96060c6877cd8aab82b8f4b2566ca18a6e0ae017ebeed52895551772191dad": "opennpu-v1.0-wholenet-qwen3-0p6b-w4.tar.gz",
}

def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

found = {}
for p in sorted(src_dir.iterdir()):
    if p.is_file() and not p.is_symlink():
        h = digest(p)
        if h in PINNED:
            found[h] = p

missing = [name for h, name in PINNED.items() if h not in found]
if missing:
    sys.exit(f"Missing pinned release assets in {src_dir}: {missing}")

for h, clean_name in PINNED.items():
    target = dst_dir / clean_name
    try:
        os.link(found[h], target)
    except OSError:
        shutil.copy2(found[h], target)
    print(f"  staged {clean_name} ({h[:12]}...)")
PY
fi

echo "[4/4] Generating detached release SHA256SUMS, export checksums, and publish scripts..."
"$PYTHON" -B "$REPO_ROOT/release/provenance.py" checksums --dir "$OUT_DIR/release_assets" --out "$OUT_DIR/release_assets/SHA256SUMS"
"$PYTHON" -B "$REPO_ROOT/release/provenance.py" verify --dir "$OUT_DIR/release_assets" --sums "$OUT_DIR/release_assets/SHA256SUMS"

cat > "$OUT_DIR/publish_to_github.ps1" <<'PS1'
param(
    [Parameter(Mandatory=$true)][string]$Repo,
    [string]$Version = "v1.0.0",
    [string]$Ed25519Key = "",
    [switch]$Sign,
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

function Test-ChecksumManifest {
    param([Parameter(Mandatory=$true)][string]$BaseDir, [Parameter(Mandatory=$true)][string]$ManifestPath, [int]$MinEntries = 1)
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Missing checksum manifest: $ManifestPath"
    }
    $entries = @()
    $lineno = 0
    foreach ($line in Get-Content -LiteralPath $ManifestPath) {
        $lineno++
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        if ($line -notmatch '^([0-9a-f]{64})  ([^\r\n]+)$') {
            throw "Malformed checksum line $lineno in ${ManifestPath}: $line"
        }
        $expected = $Matches[1]
        $rel = $Matches[2]
        if ($rel.StartsWith("/") -or $rel.Contains("..")) {
            throw "Unsafe path in ${ManifestPath}: $rel"
        }
        $full = Join-Path $BaseDir $rel
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            throw "Missing file listed in ${ManifestPath}: $rel"
        }
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $full).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            throw "SHA-256 mismatch on $rel (expected $expected, got $actual)"
        }
        $entries += $rel
    }
    if ($entries.Count -lt $MinEntries) {
        throw "Expected at least $MinEntries entries in $ManifestPath, got $($entries.Count)"
    }
    return $entries
}

$Bundle = Join-Path $PSScriptRoot "opennpu-$Version.bundle"
$AssetsDir = Join-Path $PSScriptRoot "release_assets"
$ExportSums = Join-Path $PSScriptRoot "EXPORT_SHA256SUMS"
$ReleaseSums = Join-Path $AssetsDir "SHA256SUMS"
$CommitFile = Join-Path $PSScriptRoot "RELEASE_COMMIT.txt"

Write-Host "[1/4] Strictly verifying EXPORT_SHA256SUMS and release_assets/SHA256SUMS..."
$exportEntries = Test-ChecksumManifest -BaseDir $PSScriptRoot -ManifestPath $ExportSums -MinEntries 5
$releaseEntries = Test-ChecksumManifest -BaseDir $AssetsDir -ManifestPath $ReleaseSums -MinEntries 1
if ($exportEntries -notcontains "opennpu-$Version.bundle") {
    throw "Requested version $Version bundle is not covered by EXPORT_SHA256SUMS"
}
$expectedCommit = (Get-Content -LiteralPath $CommitFile -Raw).Trim()
$heads = & git bundle list-heads $Bundle
if ($LASTEXITCODE -ne 0) { throw "git bundle list-heads failed" }
if (-not ($heads -match "^$expectedCommit\s+HEAD$") -or -not ($heads -match "^$expectedCommit\s+refs/heads/main$") -or -not ($heads -match "refs/tags/$Version$")) {
    throw "Bundle refs do not match RELEASE_COMMIT.txt ($expectedCommit) and tag $Version"
}
Write-Host "  Verified $($exportEntries.Count) export entries, $($releaseEntries.Count) release assets, and bundle commit $expectedCommit."

if ($Sign) {
    if ([string]::IsNullOrWhiteSpace($Ed25519Key)) {
        throw "-Sign requires -Ed25519Key PATH"
    }
    Write-Host "[2/4] Signing release_assets/SHA256SUMS offline with Ed25519 key..."
    Invoke-Checked -Exe "openssl" -Args @("pkeyutl", "-sign", "-inkey", $Ed25519Key, "-rawin", "-in", $ReleaseSums, "-out", "$ReleaseSums.sig")
    $pubDer = Join-Path $AssetsDir "RELEASE_KEY.pub.der"
    Invoke-Checked -Exe "openssl" -Args @("pkey", "-in", $Ed25519Key, "-pubout", "-outform", "DER", "-out", $pubDer)
    $fp = (Get-FileHash -Algorithm SHA256 -LiteralPath $pubDer).Hash.ToLowerInvariant()
    Write-Host "  Signed release_assets/SHA256SUMS.sig (DER pubkey SHA-256: $fp)"
} elseif (-not [string]::IsNullOrWhiteSpace($Ed25519Key)) {
    Write-Host "[2/4] Dry-run mode: pass -Sign to write release_assets/SHA256SUMS.sig."
}

if (-not $Execute) {
    Write-Host "Dry-run complete. Re-run with -Execute to push $Version to https://github.com/$Repo"
    exit 0
}

$Work = Join-Path $PSScriptRoot ("push_work_" + [guid]::NewGuid().ToString("N"))
Write-Host "[3/4] Cloning verified bundle and pushing main + $Version to $Repo..."
Invoke-Checked -Exe "git" -Args @("clone", $Bundle, $Work)
try {
    Invoke-Checked -Exe "git" -Args @("-C", $Work, "remote", "set-url", "origin", "https://github.com/$Repo.git")
    Invoke-Checked -Exe "git" -Args @("-C", $Work, "push", "origin", "main")
    Invoke-Checked -Exe "git" -Args @("-C", $Work, "push", "origin", $Version)
} finally {
    if (Test-Path -LiteralPath $Work) { Remove-Item -Recurse -Force -LiteralPath $Work }
}

Write-Host "[4/4] Creating GitHub Release $Version with explicit verified asset list..."
$uploadFiles = @()
foreach ($rel in $releaseEntries) { $uploadFiles += (Join-Path $AssetsDir $rel) }
$uploadFiles += $ReleaseSums
if (Test-Path -LiteralPath "$ReleaseSums.sig" -PathType Leaf) { $uploadFiles += "$ReleaseSums.sig" }
if (Test-Path -LiteralPath (Join-Path $AssetsDir "RELEASE_KEY.pub.der") -PathType Leaf) { $uploadFiles += (Join-Path $AssetsDir "RELEASE_KEY.pub.der") }

$ghArgs = @("release", "create", $Version) + $uploadFiles + @(
    "--repo", $Repo,
    "--title", "OpenNPU $Version",
    "--notes", "OpenNPU $Version (VIPLAB Fudan University & StarSilicon): ZCU102 140/280 MHz 6-port silicon-verified RTL, compiler, C11 runtime, and prebuilt packs."
)
Invoke-Checked -Exe "gh" -Args $ghArgs
Write-Host "Published OpenNPU $Version to https://github.com/$Repo/releases/tag/$Version"
PS1

cat > "$OUT_DIR/publish_to_github.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
REPO="${1:?Usage: publish_to_github.sh OWNER/REPO [--execute]}"
EXEC="${2:-}"
VERSION="${VERSION:-v1.0.0}"
DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
BUNDLE="$DIR/opennpu-$VERSION.bundle"
EXPECTED_COMMIT="$(tr -d '[:space:]' < "$DIR/RELEASE_COMMIT.txt")"

(cd "$DIR" && sha256sum -c EXPORT_SHA256SUMS)
(cd "$DIR/release_assets" && sha256sum -c SHA256SUMS)
grep -q "  opennpu-$VERSION.bundle$" "$DIR/EXPORT_SHA256SUMS"
HEADS="$(git bundle list-heads "$BUNDLE")"
grep -q "^$EXPECTED_COMMIT HEAD$" <<<"$HEADS"
grep -q "^$EXPECTED_COMMIT refs/heads/main$" <<<"$HEADS"
grep -q " refs/tags/$VERSION$" <<<"$HEADS"

if [[ "$EXEC" != "--execute" ]]; then
    echo "Dry-run passed (commit $EXPECTED_COMMIT, tag $VERSION). Re-run with --execute to push to https://github.com/$REPO"
    exit 0
fi

WORK="$(mktemp -d "$DIR/push_work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
git clone "$BUNDLE" "$WORK"
git -C "$WORK" remote set-url origin "https://github.com/$REPO.git"
git -C "$WORK" push origin main
git -C "$WORK" push origin "$VERSION"

ASSETS=()
while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    rel="${line#*  }"
    ASSETS+=("$DIR/release_assets/$rel")
done < "$DIR/release_assets/SHA256SUMS"
ASSETS+=("$DIR/release_assets/SHA256SUMS")
[[ -f "$DIR/release_assets/SHA256SUMS.sig" ]] && ASSETS+=("$DIR/release_assets/SHA256SUMS.sig")
[[ -f "$DIR/release_assets/RELEASE_KEY.pub.der" ]] && ASSETS+=("$DIR/release_assets/RELEASE_KEY.pub.der")

gh release create "$VERSION" "${ASSETS[@]}" --repo "$REPO" --title "OpenNPU $VERSION" \
    --notes "OpenNPU $VERSION (VIPLAB Fudan University & StarSilicon)"
SH
chmod +x "$OUT_DIR/publish_to_github.sh"

"$PYTHON" -B "$REPO_ROOT/release/provenance.py" checksums --dir "$OUT_DIR" --out "$OUT_DIR/EXPORT_SHA256SUMS"
"$PYTHON" -B "$REPO_ROOT/release/provenance.py" verify --dir "$OUT_DIR" --sums "$OUT_DIR/EXPORT_SHA256SUMS"
echo "OpenNPU $VERSION GitHub export ready at: $OUT_DIR"
