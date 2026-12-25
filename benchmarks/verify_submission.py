#!/usr/bin/env python3
"""Anti-spoofing verifier for OpenNPU ZCU102 Pareto Benchmark submissions."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ZCU102_LIMITS = {"lut": 274080, "bram36": 912.0, "dsp": 2520}
VALID_TIERS = {"Tier-1", "Tier-2", "Tier-3", "Tier-4"}
VALID_FAMILIES = {"LLM W4", "LLM INT8", "CNN", "ViT/Audio", "VLM", "SSM W4", "Diffusion", "Multi-Family"}
VALID_UNITS = {"tok/s", "nodes/s", "FPS", "img/min"}
VALID_SCOPES = {"whole_network_silicon", "kernel_layer_projection", "published_literature"}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,64}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def verify_submission(path: Path) -> dict:
    errors: list[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Submission root must be a JSON object")

    if data.get("schema_version") != "opennpu.benchmark.v1":
        errors.append("schema_version must be 'opennpu.benchmark.v1'")
    sid = data.get("id")
    if not isinstance(sid, str) or not ID_RE.match(sid):
        errors.append(f"invalid id: {sid!r}")
    tier = data.get("evidence_tier")
    if tier not in VALID_TIERS:
        errors.append(f"invalid evidence_tier: {tier!r}")
    if data.get("family") not in VALID_FAMILIES:
        errors.append(f"invalid family: {data.get('family')!r}")
    if data.get("throughput_unit") not in VALID_UNITS:
        errors.append(f"invalid throughput_unit: {data.get('throughput_unit')!r}")
    if data.get("scope_type") not in VALID_SCOPES:
        errors.append(f"invalid scope_type: {data.get('scope_type')!r}")
    if not isinstance(data.get("single_bitstream_general"), bool):
        errors.append("single_bitstream_general must be boolean")
    fam_n = data.get("model_families_supported")
    if not _is_int(fam_n) or not (1 <= fam_n <= 32):
        errors.append("model_families_supported must be int in [1, 32]")

    for k in ("clock_mhz", "throughput_value", "latency_ms"):
        v = data.get(k)
        if not _is_num(v) or float(v) <= 0:
            errors.append(f"{k} must be a positive finite number")
    if _is_num(data.get("clock_mhz")) and float(data["clock_mhz"]) > 1000.0:
        errors.append("clock_mhz exceeds plausible FPGA range (>1000 MHz)")

    pwr = data.get("board_power_w")
    if pwr is not None and (not _is_num(pwr) or not (0 < float(pwr) <= 500.0)):
        errors.append("board_power_w must be null or finite in (0, 500]")

    res = data.get("resources")
    if not isinstance(res, dict):
        errors.append("resources must be an object")
    else:
        lut, bram, dsp = res.get("lut"), res.get("bram36"), res.get("dsp")
        if not _is_int(lut) or not (1 <= lut <= ZCU102_LIMITS["lut"]):
            errors.append(f"resources.lut out of ZCU102 range: {lut!r}")
        if not _is_num(bram) or not (0 <= float(bram) <= ZCU102_LIMITS["bram36"]):
            errors.append(f"resources.bram36 out of ZCU102 range: {bram!r}")
        if not _is_int(dsp) or not (0 <= dsp <= ZCU102_LIMITS["dsp"]):
            errors.append(f"resources.dsp out of ZCU102 range: {dsp!r}")

    # Anti-spoofing receipt verification & deterministic recomputation for Tier-1 / Tier-2
    if tier in {"Tier-1", "Tier-2"}:
        rpath_s = data.get("receipt_path")
        rsha = data.get("receipt_sha256")
        if not isinstance(rpath_s, str) or not rpath_s or ".." in rpath_s:
            errors.append(f"{tier} requires a clean relative receipt_path under benchmarks/receipts/")
        elif not isinstance(rsha, str) or not SHA_RE.match(rsha):
            errors.append(f"{tier} requires a valid 64-hex receipt_sha256")
        else:
            rfile = (BENCH_DIR / rpath_s).resolve()
            if not str(rfile).startswith(str((BENCH_DIR / "receipts").resolve())) or not rfile.is_file():
                errors.append(f"receipt_path not found inside benchmarks/receipts/: {rpath_s}")
            else:
                actual_sha = hashlib.sha256(rfile.read_bytes()).hexdigest()
                if actual_sha != rsha:
                    errors.append(f"receipt_sha256 mismatch: expected {rsha}, got {actual_sha}")
                receipt = json.loads(rfile.read_text(encoding="utf-8"))
                recomp = data.get("receipt_recompute") or {}
                if not isinstance(recomp, dict) or "mode" not in recomp:
                    errors.append(f"{tier} requires receipt_recompute binding to prevent metric tampering")
                else:
                    mode = recomp["mode"]
                    clk_hz = float(data["clock_mhz"]) * 1e6
                    if mode == "wholenet_cycles":
                        raw_cyc = int(receipt.get("total_cycles") or 0)
                        if raw_cyc <= 0:
                            errors.append("receipt lacks positive total_cycles")
                        else:
                            calc_ms = raw_cyc / clk_hz * 1000.0
                            if abs(calc_ms - float(data["latency_ms"])) / calc_ms > 0.005:
                                errors.append(f"latency_ms {data['latency_ms']} diverges from receipt cycles {raw_cyc} ({calc_ms:.3f} ms)")
                            if data["throughput_unit"] == "FPS":
                                calc_fps = 1000.0 / calc_ms
                                if abs(calc_fps - float(data["throughput_value"])) / calc_fps > 0.005:
                                    errors.append(f"FPS {data['throughput_value']} diverges from receipt ({calc_fps:.3f})")
                            elif data["throughput_unit"] == "img/min":
                                calc_ipm = 60000.0 / calc_ms
                                if abs(calc_ipm - float(data["throughput_value"])) / calc_ipm > 0.005:
                                    errors.append(f"img/min {data['throughput_value']} diverges from receipt ({calc_ipm:.3f})")
                    elif mode == "7bin_layer_projection":
                        model_key = recomp.get("model_key")
                        variant = recomp.get("variant")
                        batch = int(recomp.get("batch", 1))
                        mrec = (receipt.get("models") or {}).get(model_key) if isinstance(receipt.get("models"), dict) else None
                        if not isinstance(mrec, dict) or not mrec.get("passed"):
                            errors.append(f"7bin receipt lacks passed model={model_key}")
                        else:
                            layers = int(mrec.get("layers", 0))
                            layer_cyc = int((mrec.get("layer_cycles") or {}).get(variant, 0))
                            total_cyc = layer_cyc * layers
                            if total_cyc <= 0 or batch <= 0:
                                errors.append(f"7bin recomputed cycles invalid for {model_key}/{variant}")
                            else:
                                calc_rate = (batch * clk_hz) / total_cyc
                                calc_ms = total_cyc / clk_hz * 1000.0
                                if abs(calc_rate - float(data["throughput_value"])) / calc_rate > 0.01:
                                    errors.append(f"throughput {data['throughput_value']} diverges from 7bin receipt ({calc_rate:.3f})")
                                if abs(calc_ms - float(data["latency_ms"])) / calc_ms > 0.01:
                                    errors.append(f"latency_ms {data['latency_ms']} diverges from 7bin receipt ({calc_ms:.3f} ms)")
                    else:
                        errors.append(f"unknown receipt_recompute.mode: {mode!r}")

    citation = data.get("citation")
    if tier in {"Tier-3", "Tier-4"} and (not isinstance(citation, str) or not citation.strip()):
        errors.append(f"{tier} requires an evidence citation")

    if tier == "Tier-1":
        if not data.get("source_url") or not data.get("repro_command"):
            errors.append("Tier-1 requires both source_url and repro_command")

    if errors:
        raise ValueError(f"{path.name}: " + "; ".join(errors))

    lut_pct = round(100.0 * data["resources"]["lut"] / ZCU102_LIMITS["lut"], 2)
    bram_pct = round(100.0 * float(data["resources"]["bram36"]) / ZCU102_LIMITS["bram36"], 2)
    dsp_pct = round(100.0 * data["resources"]["dsp"] / ZCU102_LIMITS["dsp"], 2)
    eff_per_w = round(float(data["throughput_value"]) / float(pwr), 3) if pwr else None
    out = dict(data)
    out["derived"] = {
        "lut_pct": lut_pct,
        "bram_pct": bram_pct,
        "dsp_pct": dsp_pct,
        "throughput_per_w": eff_per_w,
    }
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: verify_submission.py <submission.json> [...]", file=sys.stderr)
        return 2
    for arg in argv[1:]:
        p = Path(arg)
        res = verify_submission(p)
        print(f"PASS {res['id']} ({res['evidence_tier']} · {res['throughput_value']} {res['throughput_unit']} · LUT {res['derived']['lut_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
