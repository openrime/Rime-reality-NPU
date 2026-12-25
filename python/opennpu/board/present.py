"""Dispatch through the installed runner and present its outputs, or postprocess an offline result."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .io import describe_tensor, describe_tokens, metrics, persist, preprocess_image, save_visage, top5


def _dispatch(args, out):
    command = [args.runner, "run", str(args.bundle.resolve()), "--mode", args.mode, "--out-dir", str(out)]
    command.extend(["--backend", "mock" if args.mock else "zcu102"])
    if args.power is not None:
        command.append("--power" if args.power else "--no-power")
    if args.input:
        path = args.input.resolve()
        if args.kind == "classify":
            pixels = preprocess_image(path, args.size, args.resize, args.mean, args.std)
            path = out / "input.npy"
            np.save(path, pixels, allow_pickle=False)
        command.extend(["--input", str(path)])
    subprocess.run(command, check=True, stdout=sys.stderr)
    return json.loads((out / "receipt.json").read_text(encoding="utf-8"))


def _text(receipt, path, tokenizer, elapsed):
    if path and path.is_file():
        return describe_tokens(np.load(path, allow_pickle=False), tokenizer, elapsed)
    prediction = receipt.get("result", receipt).get("prediction")
    if prediction:
        return describe_tokens([prediction["token_id"]], tokenizer, elapsed, prediction.get("text"))
    scores = receipt.get("next_token_eval")
    if scores:
        return describe_tokens([scores["hw_top1_id"]], tokenizer, elapsed, scores.get("hw_top1_text"))
    raise ValueError("need a sequence of token IDs or the runner's next-token prediction")


def run(args):
    out = args.out_dir.resolve()
    if args.bundle and args.bundle.resolve() in (out, *out.parents):
        raise ValueError("output directory must be outside the immutable bundle")
    if args.bundle and args.elapsed_ms is not None:
        raise ValueError("live timings come from the run receipt")
    if not args.bundle and (args.mock or args.power is not None):
        raise ValueError("board options require --bundle")
    if not args.input and not args.bundle:
        raise ValueError("supply --input or --bundle")
    if args.bundle and args.kind in ("tensor", "classify") and not args.input:
        raise ValueError("supply --input for a custom tensor or photograph")
    if not args.bundle and args.kind == "tensor":
        raise ValueError("tensor dispatch requires --bundle")
    out.mkdir(parents=True, exist_ok=False)  # never interpret stale files as the current output
    receipt = _dispatch(args, out) if args.bundle else {}
    summary = dict(adapter=args.kind, source="run" if args.bundle else "offline")
    if args.bundle:
        summary.update(metrics(receipt))
    path = out / "output.npy" if args.bundle else args.input
    if args.kind == "tensor":
        summary.update(describe_tensor(path))
    elif args.kind == "classify":
        if receipt.get("top5"):
            if args.labels:
                raise ValueError("the built-in classifier already has class names")
            summary["top5"] = receipt["top5"]
        else:
            summary["top5"] = top5(np.load(path, allow_pickle=False), args.labels)
    elif args.kind == "text":
        elapsed = summary.get("latency_ms", args.elapsed_ms)
        if summary.get("mock"):
            elapsed = None
        summary.update(_text(receipt, path, args.tokenizer, elapsed))
    else:
        if args.bundle and (out / "vae_rgb_hw.npy").is_file():
            path = out / "vae_rgb_hw.npy"
        summary.update(save_visage(np.load(path, allow_pickle=False), out / "visage_image.png"))
    result = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    persist(out / "summary.json", (result + "\n").encode())
    print(result)


def main():
    parser = argparse.ArgumentParser(prog="python -m opennpu.board.present", description=__doc__)
    parser.add_argument("kind", choices=["tensor", "classify", "text", "visage_image"])
    parser.add_argument("--bundle", type=Path, help="run a bundle. Without this flag, --input is a result .npy")
    parser.add_argument("--input", type=Path, help="data file for the runner, or offline output tensor")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory outside the bundle")
    parser.add_argument("--runner", default="opennpu")
    parser.add_argument("--mode", choices=["resident", "audit"], default="resident")
    parser.add_argument("--mock", action="store_true", help="transport only, no hardware performance claim")
    parser.add_argument("--power", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json for token ID decoding")
    parser.add_argument("--elapsed-ms", type=float, help="measured elapsed interval for offline token IDs")
    parser.add_argument("--labels", help="JSON string list, index map, or 'imagenet' for ImageNet-1K")
    parser.add_argument("--size", type=int, default=224, help="square crop side")
    parser.add_argument("--resize", type=int, default=256, help="shorter side before center crop")
    parser.add_argument("--mean", nargs=3, type=float, default=(0.485, 0.456, 0.406))
    parser.add_argument("--std", nargs=3, type=float, default=(0.229, 0.224, 0.225))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, TypeError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
