#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd -P)"
PYTHON="${PYTHON:-python3}"
WORK="${1:-$ROOT/build/quickstart}"

rm -rf "$WORK"
mkdir -p "$WORK"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENNPU_ROOT="$ROOT"

echo "[1/3] Compiling PyTorch quickstart model..."
"$PYTHON" -B -m opennpu.cli compile \
    --torch "$ROOT/examples/quickstart/model.py:build_model" \
    --input-shape 1,64 \
    --quant bf16 \
    --out "$WORK/bundle"

echo "[2/3] Running strict binary & symbolic-memory verification..."
"$PYTHON" -B -m opennpu.cli verify "$WORK/bundle" --strict

echo "[3/3] Dispatching bundle in resident mock mode..."
"$PYTHON" -B -m opennpu.cli run "$WORK/bundle" \
    --mode resident \
    --backend mock \
    --out-dir "$WORK/run"

echo "Quickstart completed: $WORK/run/receipt.json"
