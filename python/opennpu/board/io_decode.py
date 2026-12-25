"""Decode supported tokenizer.json *outputs*. No prompt encoder or generation loop."""
from __future__ import annotations

import json
import re
from pathlib import Path


def _byte_map():
    # GPT-2 / ByteLevel maps nonprinting bytes to codepoints above Latin-1.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [i for i in range(256) if i not in visible]
    return {**{chr(i): i for i in visible}, **{chr(i + 256): v for i, v in enumerate(hidden)}}


def _apply(parts, spec):
    kind = spec["type"]
    if kind == "Sequence":
        for child in spec["decoders"]:
            parts = _apply(parts, child)
        return parts
    if kind == "ByteLevel":
        table = _byte_map()
        raw = bytearray()
        for part in parts:
            if all(ch in table for ch in part):
                raw.extend(table[ch] for ch in part)
            else:
                raw.extend(part.encode("utf-8"))
        return [raw.decode("utf-8", errors="replace")]
    if kind == "Metaspace":
        text = "".join(parts).replace(spec.get("replacement", "▁"), " ")
        skip = spec.get("prepend_scheme", "always") != "never" and spec.get("add_prefix_space", True)
        return [text.removeprefix(" ") if skip else text]
    if kind == "WordPiece":
        prefix = spec.get("prefix", "##")
        sentence = "".join(part if not i else part[len(prefix):] if part.startswith(prefix) else " " + part
                           for i, part in enumerate(parts))
        if spec.get("cleanup", True):
            for suffix in (".", "?", "!", ",", "'", "n't", "'m", "'s", "'ve", "'re"):
                sentence = sentence.replace(" " + suffix, suffix)
        return [sentence]
    if kind == "Replace" and "String" in spec["pattern"]:
        return [part.replace(spec["pattern"]["String"], spec["content"]) for part in parts]
    if kind == "ByteFallback":
        result, pending = [], bytearray()
        for part in [*parts, ""]:
            if re.fullmatch(r"<0x[\da-fA-F]{2}>", part):
                pending.append(int(part[3:5], 16))
                continue
            if pending:
                result.append(pending.decode("utf-8", errors="replace"))
                pending.clear()
            if part:
                result.append(part)
        return result
    if kind == "Fuse":
        return ["".join(parts)]
    if kind == "Strip" and len(spec["content"]) == 1:
        def strip(part):
            for _ in range(spec["start"]):
                part = part.removeprefix(spec["content"])
            for _ in range(spec["stop"]):
                part = part.removesuffix(spec["content"])
            return part
        return [strip(part) for part in parts]
    raise ValueError(f"unsupported tokenizer.json decoder {kind!r} or parameters")


def decode(token_ids, tokenizer):
    """Map ordered token IDs to text. Strip explicitly marked special tokens."""
    spec = json.loads(Path(tokenizer).read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    if isinstance(vocab, list):  # SentencePiece Unigram index -> [piece, score]
        inverse = {i: pair[0] for i, pair in enumerate(vocab)}
    else:
        inverse = {v: k for k, v in vocab.items()}
    special = set()
    for item in spec.get("added_tokens", []):
        inverse[item["id"]] = item["content"]
        if item.get("special"):
            special.add(item["id"])
    try:
        pieces = [inverse[i] for i in token_ids if i not in special]
    except KeyError as exc:
        raise ValueError(f"token ID {exc.args[0]} absent from tokenizer.json") from exc
    return "".join(_apply(pieces, spec["decoder"])) if spec.get("decoder") else " ".join(pieces)
