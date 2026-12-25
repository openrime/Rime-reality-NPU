#!/usr/bin/env python3
"""Independent read-only OpenNPU ZCU102 Full-Board Signoff Audit CLI (Hardened).

Matches OpenNPU board acceptance gates (fail-closed, pure stdlib):
  - Post-route timing: single authoritative 12-column Design Timing Summary;
    WNS >= 0, TNS >= 0, WHS >= 0, THS >= 0, WPWS >= 0, TPWS >= 0, 0 failing endpoints
  - CDC: authoritative CDC Summary Critical == 0
  - Bus skew: all 10 distinct Gray-bus groups for OpenNPU v1.0 and 8 for legacy profiles,
    zero VIOLATED status, all slack >= 0
  - Route status: 0 unrouted nets, 0 routing errors, mandatory Blackboxes == 0
  - DRC & Vivado log (MANDATORY): 0 DRC errors, 0 CRITICAL WARNING, 0 Synth 8-4445
  - Utilization: exact Decimal Used/Available ratio <= limit + reported Util% consistency
  - Bitstream .bit.bin: streaming SHA-256 (unique resolved SHA256SUMS match if provided)
    + 4-byte-aligned Xilinx 66 55 99 AA sync word + non-empty payload
  - Device Tree Overlay (*-nofclk.dtsi): stateful lexer (string/comment-aware),
    zero duplicate /fclk0, low-DDR (< 2 GiB) 4 KiB-aligned reserved-memory/alloc-ranges,
    and authoritative xlnx,afi-fpga config-afi covering regids 4..11 & 14 (no duplicates)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

XILINX_SWAPPED_SYNC_WORD = b"\x66\x55\x99\xaa"
LOW_DDR_LIMIT_BYTES = 0x80000000  # 2 GiB low DDR_LOW aperture on ZCU102
REQUIRED_AFI_REGIDS = frozenset({4, 5, 6, 7, 8, 9, 10, 11, 14})
REQUIRED_AFI_REGIDS_6PORT = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14})
EXPECTED_MORPH_FE_FIFOS = (
    "u_slot_cmd_fifo",
    "u_a_wr_fifo",
    "u_b_wr_fifo",
    "u_res_fifo",
)
EXPECTED_MORPH_FE_FIFOS_6PORT = (
    "u_slot_cmd_fifo",
    "u_slot_done_fifo",
    "u_a_wr_fifo",
    "u_b_wr_fifo",
    "u_res_fifo",
)
EXPECTED_SKEW_DIRS = ("wr_to_rd", "rd_to_wr")


def read_utf8_strict(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="strict")


def parse_timing_report(path: Path) -> Dict[str, Any]:
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading timing report: {exc}"}

    lines = text.splitlines()
    matches: List[Dict[str, Any]] = []
    hdr_re = re.compile(
        r"^\s*WNS\(ns\)\s+TNS\(ns\)\s+TNS Failing Endpoints\s+TNS Total Endpoints\s+"
        r"WHS\(ns\)\s+THS\(ns\)\s+THS Failing Endpoints\s+THS Total Endpoints\s+"
        r"WPWS\(ns\)\s+TPWS\(ns\)\s+TPWS Failing Endpoints\s+TPWS Total Endpoints\s*$"
    )
    row_re = re.compile(
        r"^\s*"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s*$"
    )
    for i, line in enumerate(lines):
        if hdr_re.search(line) and i + 2 < len(lines) and re.search(r"-{4,}", lines[i + 1]):
            m = row_re.match(lines[i + 2])
            if not m:
                return {"parsed": False, "error": "Malformed Design Timing Summary numeric row"}
            vals = {
                "wns_ns": float(m.group(1)),
                "tns_ns": float(m.group(2)),
                "tns_failing_endpoints": int(m.group(3)),
                "tns_total_endpoints": int(m.group(4)),
                "whs_ns": float(m.group(5)),
                "ths_ns": float(m.group(6)),
                "ths_failing_endpoints": int(m.group(7)),
                "ths_total_endpoints": int(m.group(8)),
                "wpws_ns": float(m.group(9)),
                "tpws_ns": float(m.group(10)),
                "tpws_failing_endpoints": int(m.group(11)),
                "tpws_total_endpoints": int(m.group(12)),
            }
            if not all(math.isfinite(vals[k]) for k in ("wns_ns", "tns_ns", "whs_ns", "ths_ns", "wpws_ns", "tpws_ns")):
                return {"parsed": False, "error": "Non-finite timing values"}
            matches.append(vals)

    if len(matches) != 1:
        return {"parsed": False, "error": f"Expected exactly 1 Design Timing Summary table, found {len(matches)}"}
    res = matches[0]

    # Parse Intra Clock Table (reject duplicate headers; do not silently stop at blank lines inside section)
    intra_rows: List[Dict[str, Any]] = []
    intra_hdr_re = re.compile(
        r"^\s*Clock\s+WNS\(ns\)\s+TNS\(ns\)\s+TNS Failing Endpoints\s+TNS Total Endpoints\s+"
        r"WHS\(ns\)\s+THS\(ns\)\s+THS Failing Endpoints\s+THS Total Endpoints\s+"
        r"WPWS\(ns\)\s+TPWS\(ns\)\s+TPWS Failing Endpoints\s+TPWS Total Endpoints\s*$"
    )
    intra_full_re = re.compile(
        r"^\s*(\S+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s*$"
    )
    intra_pw_only_re = re.compile(
        r"^\s*(\S+)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s*$"
    )
    section_banner_re = re.compile(r"^\s*(?:-{20,}|\|\s*[A-Z])")
    intra_tables_found = 0
    for i, line in enumerate(lines):
        if intra_hdr_re.search(line) and i + 1 < len(lines) and re.search(r"-{4,}", lines[i + 1]):
            intra_tables_found += 1
            if intra_tables_found > 1:
                return {"parsed": False, "error": "Duplicate Intra Clock Table headers detected"}
            j = i + 2
            while j < len(lines):
                s = lines[j]
                if not s.strip():
                    j += 1
                    continue
                if section_banner_re.match(s) or re.match(r"^\s*From\s+Clock\s+To\s+Clock\b", s):
                    break
                mf = intra_full_re.match(s)
                mp = intra_pw_only_re.match(s)
                if mf:
                    row = {
                        "clock": mf.group(1),
                        "wns_ns": float(mf.group(2)),
                        "tns_ns": float(mf.group(3)),
                        "tns_failing_endpoints": int(mf.group(4)),
                        "tns_total_endpoints": int(mf.group(5)),
                        "whs_ns": float(mf.group(6)),
                        "ths_ns": float(mf.group(7)),
                        "ths_failing_endpoints": int(mf.group(8)),
                        "ths_total_endpoints": int(mf.group(9)),
                        "wpws_ns": float(mf.group(10)),
                        "tpws_ns": float(mf.group(11)),
                        "tpws_failing_endpoints": int(mf.group(12)),
                        "tpws_total_endpoints": int(mf.group(13)),
                    }
                    if not all(math.isfinite(row[k]) for k in ("wns_ns", "tns_ns", "whs_ns", "ths_ns", "wpws_ns", "tpws_ns")):
                        return {"parsed": False, "error": f"Non-finite Intra Clock values for {row['clock']}"}
                    intra_rows.append(row)
                elif mp:
                    row = {
                        "clock": mp.group(1),
                        "wns_ns": None,
                        "tns_ns": None,
                        "tns_failing_endpoints": None,
                        "tns_total_endpoints": None,
                        "whs_ns": None,
                        "ths_ns": None,
                        "ths_failing_endpoints": None,
                        "ths_total_endpoints": None,
                        "wpws_ns": float(mp.group(2)),
                        "tpws_ns": float(mp.group(3)),
                        "tpws_failing_endpoints": int(mp.group(4)),
                        "tpws_total_endpoints": int(mp.group(5)),
                    }
                    if not all(math.isfinite(row[k]) for k in ("wpws_ns", "tpws_ns")):
                        return {"parsed": False, "error": f"Non-finite Intra Clock PW values for {row['clock']}"}
                    intra_rows.append(row)
                else:
                    return {"parsed": False, "error": f"Malformed Intra Clock Table row: {s.strip()!r}"}
                j += 1
    intra_found = intra_tables_found == 1

    # Parse Inter Clock Table (reject duplicate headers or unrecognized Inter Clock section)
    inter_rows: List[Dict[str, Any]] = []
    inter_banner_present = bool(re.search(r"^\s*\|\s*Inter\s+Clock\s+Table\s*$", text, re.M))
    inter_hdr_re = re.compile(
        r"^\s*From Clock\s+To Clock\s+WNS\(ns\)\s+TNS\(ns\)\s+TNS Failing Endpoints\s+TNS Total Endpoints\s+"
        r"WHS\(ns\)\s+THS\(ns\)\s+THS Failing Endpoints\s+THS Total Endpoints\s*$"
    )
    inter_full_re = re.compile(
        r"^\s*(\S+)\s+(\S+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+"
        r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s*$"
    )
    inter_setup_only_re = re.compile(
        r"^\s*(\S+)\s+(\S+)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s*$"
    )
    inter_tables_found = 0
    for i, line in enumerate(lines):
        if inter_hdr_re.search(line) and i + 1 < len(lines) and re.search(r"-{4,}", lines[i + 1]):
            inter_tables_found += 1
            if inter_tables_found > 1:
                return {"parsed": False, "error": "Duplicate Inter Clock Table headers detected"}
            j = i + 2
            while j < len(lines):
                s = lines[j]
                if not s.strip():
                    j += 1
                    continue
                if section_banner_re.match(s) or re.match(r"^\s*Path\s+Group\s+From\s+Clock\b", s):
                    break
                mf = inter_full_re.match(s)
                ms = inter_setup_only_re.match(s)
                if mf:
                    row = {
                        "from_clock": mf.group(1),
                        "to_clock": mf.group(2),
                        "wns_ns": float(mf.group(3)),
                        "tns_ns": float(mf.group(4)),
                        "tns_failing_endpoints": int(mf.group(5)),
                        "tns_total_endpoints": int(mf.group(6)),
                        "whs_ns": float(mf.group(7)),
                        "ths_ns": float(mf.group(8)),
                        "ths_failing_endpoints": int(mf.group(9)),
                        "ths_total_endpoints": int(mf.group(10)),
                    }
                    if not all(math.isfinite(row[k]) for k in ("wns_ns", "tns_ns", "whs_ns", "ths_ns")):
                        return {"parsed": False, "error": f"Non-finite Inter Clock values for {row['from_clock']}->{row['to_clock']}"}
                    inter_rows.append(row)
                elif ms:
                    row = {
                        "from_clock": ms.group(1),
                        "to_clock": ms.group(2),
                        "wns_ns": float(ms.group(3)),
                        "tns_ns": float(ms.group(4)),
                        "tns_failing_endpoints": int(ms.group(5)),
                        "tns_total_endpoints": int(ms.group(6)),
                        "whs_ns": None,
                        "ths_ns": None,
                        "ths_failing_endpoints": None,
                        "ths_total_endpoints": None,
                    }
                    if not all(math.isfinite(row[k]) for k in ("wns_ns", "tns_ns")):
                        return {"parsed": False, "error": f"Non-finite Inter Clock setup values for {row['from_clock']}->{row['to_clock']}"}
                    inter_rows.append(row)
                else:
                    return {"parsed": False, "error": f"Malformed Inter Clock Table row: {s.strip()!r}"}
                j += 1
    if inter_banner_present and inter_tables_found == 0:
        return {"parsed": False, "error": "Inter Clock Table banner present without recognized table header"}

    # Extract worst Setup (Max Delay) and Hold (Min Delay) path endpoints & clock uncertainty
    worst_setup: Optional[Dict[str, Any]] = None
    worst_hold: Optional[Dict[str, Any]] = None
    slack_re = re.compile(r"^\s*Slack\s*\((?:MET|VIOLATED)\)\s*:\s*([+-]?\d+(?:\.\d+)?)ns\b")
    for i, line in enumerate(lines):
        sm = slack_re.match(line)
        if not sm:
            continue
        slack_val = float(sm.group(1))
        src = dst = pgroup = ptype = None
        unc_ns: Optional[float] = None
        for k in range(i + 1, min(i + 40, len(lines))):
            lk = lines[k]
            if slack_re.match(lk):
                break
            m_src = re.match(r"^\s*Source:\s+(\S+)", lk)
            if m_src and src is None:
                src = m_src.group(1)
            m_dst = re.match(r"^\s*Destination:\s+(\S+)", lk)
            if m_dst and dst is None:
                dst = m_dst.group(1)
            m_pg = re.match(r"^\s*Path Group:\s+(\S+)", lk)
            if m_pg and pgroup is None:
                pgroup = m_pg.group(1)
            m_pt = re.match(r"^\s*Path Type:\s+(.+?)\s*$", lk)
            if m_pt and ptype is None:
                ptype = m_pt.group(1)
            m_unc = re.match(r"^\s*Clock Uncertainty:\s+([+-]?\d+(?:\.\d+)?)ns\b", lk)
            if m_unc and unc_ns is None:
                unc_ns = float(m_unc.group(1))
        if ptype is None:
            continue
        entry = {
            "slack_ns": slack_val,
            "source": src,
            "destination": dst,
            "path_group": pgroup,
            "path_type": ptype,
            "clock_uncertainty_ns": unc_ns,
        }
        pt_lo = ptype.lower()
        if "setup" in pt_lo:
            if worst_setup is None or slack_val < worst_setup["slack_ns"]:
                worst_setup = entry
        elif "hold" in pt_lo:
            if worst_hold is None or slack_val < worst_hold["slack_ns"]:
                worst_hold = entry

    res["intra_clock_table_found"] = intra_found
    res["intra_clock_table"] = intra_rows
    res["inter_clock_table"] = inter_rows
    res["worst_setup_path"] = worst_setup
    res["worst_hold_path"] = worst_hold
    res["parsed"] = True
    return res


def parse_cdc_report(path: Path) -> Dict[str, Any]:
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading CDC report: {exc}"}

    crit_vals = [
        int(m.group(1) if m.group(1) is not None else m.group(2))
        for m in re.finditer(r"(?:^\s*\|\s*Critical\s*\|\s*(\d+)\s*\|\s*$|^\s*Critical\s*[:=]\s*(\d+)\s*$)", text, re.M | re.I)
    ]
    warn_vals = [
        int(m.group(1) if m.group(1) is not None else m.group(2))
        for m in re.finditer(r"(?:^\s*\|\s*Warning\s*\|\s*(\d+)\s*\|\s*$|^\s*Warning\s*[:=]\s*(\d+)\s*$)", text, re.M | re.I)
    ]

    cdc11_vals = [
        int(m.group(1))
        for m in re.finditer(r"^\s*CDC-11\s*[:=]\s*(\d+)\s*$", text, re.M | re.I)
    ]
    waiver_vals = [
        int(m.group(1))
        for m in re.finditer(r"^\s*Waivers?\s*[:=]\s*(\d+)\s*$", text, re.M | re.I)
    ]

    # Native Vivado 2019.1 `report_cdc -details` format (`CDC Report` / `ID Severity Count Description`)
    has_native_hdr = bool(
        re.search(r"^\s*CDC\s+Report\s*$", text, re.M)
        or re.search(r"^\s*ID\s+Severity\s+Count\s+Description\b", text, re.M)
    )
    native_crit = 0
    native_warn = 0
    native_cdc11 = 0
    if has_native_hdr:
        for m in re.finditer(r"^\s*(CDC-\d+)\s+(Critical|Warning|Info)\s+(\d+)(?:\s|$)", text, re.M | re.I):
            cid = m.group(1).upper()
            sev = m.group(2).lower()
            cnt = int(m.group(3))
            if sev == "critical":
                native_crit += cnt
            elif sev == "warning":
                native_warn += cnt
            if cid == "CDC-11" and sev in ("critical", "warning"):
                native_cdc11 += cnt
        # Defense-in-depth: any Critical detail row forces non-zero even if summary row was omitted
        detail_crit = len(re.findall(r"^\s*\d+\s+CDC-\d+\s+Critical(?:\s|$)", text, re.M | re.I))
        if detail_crit > native_crit:
            native_crit = detail_crit
        detail_cdc11 = len(re.findall(r"^\s*\d+\s+CDC-11\s+(?:Critical|Warning)(?:\s|$)", text, re.M | re.I))
        if detail_cdc11 > native_cdc11:
            native_cdc11 = detail_cdc11

    if crit_vals:
        if len(set(crit_vals)) != 1:
            return {"parsed": False, "error": "Conflicting explicit CDC Critical counts"}
        if has_native_hdr and crit_vals[0] != native_crit:
            return {
                "parsed": False,
                "error": f"Conflicting CDC Critical counts: explicit={crit_vals[0]} vs native={native_crit}",
            }
        eff_crit = crit_vals[0]
        eff_warn = warn_vals[0] if len(set(warn_vals)) == 1 else (native_warn if has_native_hdr else None)
    elif has_native_hdr:
        eff_crit = native_crit
        eff_warn = native_warn
    else:
        return {"parsed": False, "error": "Missing or conflicting CDC Critical count"}

    if cdc11_vals:
        if len(set(cdc11_vals)) != 1:
            return {"parsed": False, "error": "Conflicting explicit CDC-11 counts"}
        if has_native_hdr and cdc11_vals[0] != native_cdc11:
            return {"parsed": False, "error": f"Conflicting CDC-11 counts: explicit={cdc11_vals[0]} vs native={native_cdc11}"}
        eff_cdc11 = cdc11_vals[0]
    elif has_native_hdr:
        eff_cdc11 = native_cdc11
    else:
        eff_cdc11 = None

    eff_waivers: Optional[int] = None
    if waiver_vals:
        if len(set(waiver_vals)) != 1:
            return {"parsed": False, "error": "Conflicting explicit CDC waiver counts"}
        eff_waivers = waiver_vals[0]
    waiver_file = path.parent / "cdc_waivers.rpt"
    waiver_file_checked = False
    if waiver_file.is_file():
        waiver_file_checked = True
        wtxt = read_utf8_strict(waiver_file)
        file_w_hits = len(re.findall(r"\bCDC-\d+\b", wtxt))
        if eff_waivers is None:
            eff_waivers = file_w_hits
        elif eff_waivers != file_w_hits:
            return {"parsed": False, "error": f"Conflicting CDC waivers: cdc.rpt={eff_waivers} vs cdc_waivers.rpt={file_w_hits}"}

    return {
        "parsed": True,
        "critical_cdc": eff_crit,
        "warning_cdc": eff_warn,
        "cdc11_hits": eff_cdc11,
        "waivers": eff_waivers,
        "waiver_file_checked": waiver_file_checked,
    }


def parse_bus_skew_report(path: Path) -> Dict[str, Any]:
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading bus_skew report: {exc}"}

    rows: List[Dict[str, Any]] = []
    observed_pairs: Set[Tuple[str, str]] = set()
    line_re = re.compile(
        r"\b(" + "|".join(EXPECTED_MORPH_FE_FIFOS_6PORT) + r")\b.*?\b(wr_to_rd|rd_to_wr)\b.*?"
        r"Slack\s*\((MET|VIOLATED)\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*ns",
        re.I,
    )
    for line in text.splitlines():
        m = line_re.search(line)
        if m:
            fifo = m.group(1)
            direction = m.group(2).lower()
            status = m.group(3).upper()
            slack = float(m.group(4))
            rows.append({"fifo": fifo, "direction": direction, "status": status, "slack_ns": slack})
            observed_pairs.add((fifo, direction))

    # Also scan ALL Slack (MET|VIOLATED) records globally so multiline/extra violations cannot be missed
    all_violated = bool(re.search(r"Slack\s*\(\s*VIOLATED\s*\)", text, re.I))
    all_slacks = [float(x) for x in re.findall(r"Slack\s*\((?:MET|VIOLATED)\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*ns", text, re.I)]
    if not rows:
        return {"parsed": False, "error": "Could not parse morph_fe Gray bus_skew entries", "group_count": 0}
    return {
        "parsed": True,
        "group_count": len(observed_pairs),
        "total_rows": len(rows),
        "min_slack_ns": min(all_slacks) if all_slacks else min(r["slack_ns"] for r in rows),
        "any_violated": all_violated or any(r["status"] == "VIOLATED" for r in rows),
        "observed_pairs": sorted([f"{f}:{d}" for f, d in observed_pairs]),
    }


def parse_route_status_report(path: Path) -> Dict[str, Any]:
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading route_status report: {exc}"}

    unrouted = [int(m.group(1)) for m in re.finditer(r"^\s*#\s*of\s+unrouted\s+nets[\.\s]*:\s*(\d+)\s*(?::\s*)?$", text, re.M | re.I)]
    routable = [int(m.group(1)) for m in re.finditer(r"^\s*#\s*of\s+routable\s+nets[\.\s]*:\s*(\d+)\s*(?::\s*)?$", text, re.M | re.I)]
    fully_routed = [int(m.group(1)) for m in re.finditer(r"^\s*#\s*of\s+fully\s+routed\s+nets[\.\s]*:\s*(\d+)\s*(?::\s*)?$", text, re.M | re.I)]
    errors = [int(m.group(1)) for m in re.finditer(r"^\s*#\s*of\s+nets\s+with\s+routing\s+errors[\.\s]*:\s*(\d+)\s*(?::\s*)?$", text, re.M | re.I)]
    blackboxes = [int(m.group(1)) for m in re.finditer(r"^\s*(?:#\s*of\s+blackboxes|Blackboxes)[\.\s]*:\s*(\d+)\s*(?::\s*)?$", text, re.M | re.I)]

    derived_unrouted: Optional[int] = None
    if len(routable) == 1 and len(fully_routed) == 1:
        if fully_routed[0] > routable[0]:
            return {
                "parsed": False,
                "error": f"Inconsistent route_status: fully_routed={fully_routed[0]} > routable={routable[0]}",
            }
        derived_unrouted = routable[0] - fully_routed[0]

    if len(unrouted) == 1:
        unrouted_val = unrouted[0]
        if derived_unrouted is not None and unrouted_val != derived_unrouted:
            return {
                "parsed": False,
                "error": f"Conflicting unrouted_nets: explicit={unrouted_val} vs derived={derived_unrouted}",
            }
    elif len(unrouted) == 0 and derived_unrouted is not None:
        unrouted_val = derived_unrouted
    else:
        return {
            "parsed": False,
            "error": f"Expected unique unrouted/routing_errors/blackboxes lines (got {len(unrouted)}/{len(errors)}/{len(blackboxes)})",
        }

    if len(errors) != 1 or len(blackboxes) != 1:
        return {
            "parsed": False,
            "error": f"Expected unique unrouted/routing_errors/blackboxes lines (got {len(unrouted)}/{len(errors)}/{len(blackboxes)})",
        }
    return {
        "parsed": True,
        "unrouted_nets": unrouted_val,
        "routing_errors": errors[0],
        "blackboxes": blackboxes[0],
    }


def parse_utilization_report(path: Path) -> Dict[str, Any]:
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading utilization report: {exc}"}

    def parse_row(pattern: str) -> Optional[Tuple[Decimal, Decimal, Decimal]]:
        matches = list(re.finditer(pattern, text, re.M))
        if len(matches) != 1:
            return None
        m = matches[0]
        try:
            used = Decimal(m.group(1))
            avail = Decimal(m.group(2))
            pct = Decimal(m.group(3))
        except InvalidOperation:
            return None
        if avail <= 0 or used < 0 or pct < 0:
            return None
        calc_pct = (Decimal(100) * used) / avail
        if abs(calc_pct - pct) > Decimal("0.05"):
            return None
        return used, avail, pct

    lut = parse_row(r"^\s*\|\s*CLB\s+LUTs\*?\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*$")
    bram = parse_row(r"^\s*\|\s*Block\s+RAM\s+Tile\s*\|\s*(\d+(?:\.[05])?)\s*\|\s*\d+\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*$")
    dsp = parse_row(r"^\s*\|\s*DSPs\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*$")
    if lut is None or bram is None:
        return {"parsed": False, "error": "Missing or internally inconsistent CLB LUTs / Block RAM Tile rows"}
    out: Dict[str, Any] = {
        "parsed": True,
        "clb_luts": int(lut[0]),
        "clb_luts_avail": int(lut[1]),
        "clb_lut_pct": float(lut[2]),
        "bram36": float(bram[0]),
        "bram36_avail": int(bram[1]),
        "bram36_pct": float(bram[2]),
        "dsp_used": (int(dsp[0]) if dsp is not None else None),
        "dsp_avail": (int(dsp[1]) if dsp is not None else None),
        "dsp_pct": (float(dsp[2]) if dsp is not None else None),
        "_lut_dec": lut,
        "_bram_dec": bram,
    }
    return out


def parse_drc_and_log(drc_path: Path, log_path: Path) -> Dict[str, Any]:
    try:
        drc_text = read_utf8_strict(drc_path)
        log_text = read_utf8_strict(log_path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading DRC/log: {exc}"}

    err_vals = [
        int(m.group(1) if m.group(1) is not None else m.group(2))
        for m in re.finditer(
            r"(?:^\s*Total\s+DRC\s+Errors\s*:\s*(\d+)\s*$|^\s*\|\s*Error\s*\|\s*(\d+)\s*\|\s*$)",
            drc_text,
            re.M | re.I,
        )
    ]
    if not err_vals or len(set(err_vals)) != 1:
        return {"parsed": False, "error": "Missing or conflicting authoritative DRC error total"}

    if not log_text.strip():
        return {"parsed": False, "error": "Vivado log is empty"}

    cw_count = len(re.findall(r"\bCRITICAL WARNING:", log_text))
    synth_4445 = len(re.findall(r"\[Synth 8-4445\]|\bSynth 8-4445\b", log_text))
    return {
        "parsed": True,
        "drc_errors": err_vals[0],
        "critical_warnings": cw_count,
        "synth_8_4445": synth_4445,
        "log_checked": True,
    }


def check_bitbin(bitbin_path: Path, sha256sums_path: Optional[Path]) -> Dict[str, Any]:
    try:
        h = hashlib.sha256()
        prefix = bytearray()
        total_size = 0
        with bitbin_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
                total_size += len(chunk)
                if len(prefix) < 4096:
                    need = 4096 - len(prefix)
                    prefix.extend(chunk[:need])
        actual_sha = h.hexdigest()
    except OSError as exc:
        return {"parsed": False, "error": f"Failed reading bitbin: {exc}"}

    sync_idx = -1
    for off in range(0, max(0, len(prefix) - 3), 4):
        if prefix[off : off + 4] == XILINX_SWAPPED_SYNC_WORD:
            sync_idx = off
            break
    sync_ok = (sync_idx >= 0) and (total_size > sync_idx + 16)

    sha_matched: Optional[bool] = None
    expected_sha: Optional[str] = None
    sha_error: Optional[str] = None

    if sha256sums_path is not None:
        if not sha256sums_path.is_file():
            sha_error = f"MISSING_SHA256SUMS:{sha256sums_path}"
        else:
            try:
                sums_text = read_utf8_strict(sha256sums_path)
            except (OSError, UnicodeError) as exc:
                sha_error = f"READ_SHA256SUMS_ERR:{exc}"
            else:
                target_resolved = bitbin_path.resolve()
                matched_digests: List[str] = []
                for raw_line in sums_text.splitlines():
                    line = raw_line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    m = re.fullmatch(r"([0-9A-Fa-f]{64}) [ *](.+)", line)
                    if not m:
                        sha_error = "MALFORMED_SHA256SUMS_LINE"
                        break
                    cand_path = (sha256sums_path.parent / m.group(2)).resolve()
                    if cand_path == target_resolved:
                        matched_digests.append(m.group(1).lower())
                if sha_error is None:
                    if len(matched_digests) != 1:
                        sha_error = f"AMBIGUOUS_OR_MISSING_SHA256SUMS_ENTRY:count={len(matched_digests)}"
                    else:
                        expected_sha = matched_digests[0]
                        sha_matched = (expected_sha == actual_sha)

    return {
        "parsed": True,
        "size_bytes": total_size,
        "sha256": actual_sha,
        "sync_word_offset": sync_idx,
        "sync_word_ok": sync_ok,
        "expected_sha256": expected_sha,
        "sha256sums_matched": sha_matched,
        "sha_error": sha_error,
    }


def strip_dtsi_comments_strict(text: str) -> str:
    """Stateful lexer stripping /* */ and // while preserving quoted strings."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"':
            out.append(c)
            i += 1
            closed = False
            while i < n:
                ch = text[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif ch == '"':
                    closed = True
                    break
            if not closed:
                raise ValueError("Unterminated string literal in DTSI")
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            closed = False
            while i + 1 < n:
                if text[i] == "*" and text[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("Unterminated block comment in DTSI")
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _valid_low_ddr_region(base: int, length: int) -> bool:
    return (
        0 <= base < LOW_DDR_LIMIT_BYTES
        and length > 0
        and (base % 4096) == 0
        and (length % 4096) == 0
        and length <= LOW_DDR_LIMIT_BYTES - base
    )


def _extract_brace_block(text: str, open_idx: int) -> Tuple[str, int]:
    depth = 0
    for j in range(open_idx, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : j], j + 1
    raise ValueError("Unbalanced braces in DTSI")


def _parse_u32_cells(prop_rhs: str) -> List[int]:
    cells: List[int] = []
    groups = re.findall(r"<([^<>]*)>", prop_rhs)
    if not groups:
        raise ValueError("Empty angle-bracket cell list")
    for grp in groups:
        for tok in grp.split():
            v = int(tok, 0)
            if not (0 <= v <= 0xFFFFFFFF):
                raise ValueError(f"Cell value out of 32-bit range: {tok}")
            cells.append(v)
    return cells


def parse_dtsi(dtsi_path: Path) -> Dict[str, Any]:
    try:
        raw = read_utf8_strict(dtsi_path)
        cleaned = strip_dtsi_comments_strict(raw)
    except (OSError, UnicodeError, ValueError) as exc:
        return {"parsed": False, "error": f"DTSI lexical/read error: {exc}"}

    # Check duplicate /fclk0 in node headers or compatible properties
    has_dup_fclk = bool(
        re.search(r"(?:^|[;\s{}])(?:clocking0\s*:|fclk0\s*[:@{])", cleaned)
        or re.search(r'compatible\s*=\s*"[^"]*\bxlnx,fclk\b[^"]*"', cleaned)
    )

    # Find authoritative xlnx,afi-fpga node
    afi_reg_map: Dict[int, int] = {}
    afi_nodes_found = 0
    for m in re.finditer(r"\{", cleaned):
        try:
            body, _ = _extract_brace_block(cleaned, m.start())
        except ValueError as exc:
            return {"parsed": False, "error": str(exc)}
        # Only inspect leaf-ish nodes (no nested braces) containing compatible = "xlnx,afi-fpga"
        if "{" not in body and re.search(r'compatible\s*=\s*"[^"]*xlnx,afi-fpga[^"]*"', body):
            afi_nodes_found += 1
            m_cfg = re.search(r"\bconfig-afi\s*=\s*([^;]+);", body, re.S)
            if not m_cfg:
                return {"parsed": False, "error": "xlnx,afi-fpga node missing config-afi"}
            try:
                cells = _parse_u32_cells(m_cfg.group(1))
            except ValueError as exc:
                return {"parsed": False, "error": f"Invalid config-afi cells: {exc}"}
            if len(cells) == 0 or (len(cells) % 2) != 0:
                return {"parsed": False, "error": "config-afi must contain an even number of 32-bit cells"}
            for rid, val in zip(cells[::2], cells[1::2]):
                if rid in afi_reg_map:
                    return {"parsed": False, "error": f"Duplicate AFI regid {rid}"}
                afi_reg_map[rid] = val

    afi_missing = sorted(REQUIRED_AFI_REGIDS - set(afi_reg_map.keys()))

    # Find ALL u-dma-buf / reserved-memory nodes and validate low-DDR (< 2 GiB) placement consistently
    udma_size: Optional[int] = None
    udma_nodes = 0
    range_ok = True
    for m in re.finditer(r"\{", cleaned):
        try:
            body, _ = _extract_brace_block(cleaned, m.start())
        except ValueError as exc:
            return {"parsed": False, "error": str(exc)}
        if "{" not in body and re.search(r'compatible\s*=\s*"[^"]*u-dma-buf[^"]*"', body):
            udma_nodes += 1
            node_size: Optional[int] = None
            node_ok = False
            try:
                m_size = re.search(r"\bsize\s*=\s*([^;]+);", body, re.S)
                if m_size:
                    cells = _parse_u32_cells(m_size.group(1))
                    if len(cells) == 2:
                        node_size = (cells[0] << 32) | cells[1]
                    elif len(cells) == 1:
                        node_size = cells[0]
                    else:
                        return {"parsed": False, "error": "Invalid u-dma-buf size cell count"}
                m_reg = re.search(r"\breg\s*=\s*([^;]+);", body, re.S)
                m_alloc = re.search(r"\balloc-ranges\s*=\s*([^;]+);", body, re.S)
                if m_reg:
                    rc = _parse_u32_cells(m_reg.group(1))
                    if len(rc) == 4:
                        base = (rc[0] << 32) | rc[1]
                        rlen = (rc[2] << 32) | rc[3]
                        if node_size is None:
                            node_size = rlen
                        node_ok = (
                            _valid_low_ddr_region(base, rlen)
                            and node_size > 0
                            and (node_size % 4096) == 0
                            and node_size <= rlen
                        )
                elif m_alloc and node_size is not None:
                    ac = _parse_u32_cells(m_alloc.group(1))
                    if len(ac) == 4:
                        abase = (ac[0] << 32) | ac[1]
                        alen = (ac[2] << 32) | ac[3]
                        node_ok = (
                            _valid_low_ddr_region(abase, alen)
                            and node_size > 0
                            and (node_size % 4096) == 0
                            and node_size <= alen
                        )
            except ValueError as exc:
                return {"parsed": False, "error": f"Invalid u-dma-buf cells: {exc}"}
            udma_size = node_size
            range_ok = range_ok and node_ok
    if udma_nodes == 0:
        range_ok = False

    # Check 40-bit dma-ranges = <0x0 0x0 0x0 0x0 0x100 0x0> (or >= 1 TiB 1:1 window)
    dma_ranges_40bit_ok = False
    for m_dr in re.finditer(r"\bdma-ranges\s*=\s*([^;]+);", cleaned, re.S):
        try:
            drc = _parse_u32_cells(m_dr.group(1))
        except ValueError:
            continue
        if len(drc) >= 6 and (len(drc) % 6) == 0:
            for k in range(0, len(drc), 6):
                c_base = (drc[k] << 32) | drc[k + 1]
                p_base = (drc[k + 2] << 32) | drc[k + 3]
                d_size = (drc[k + 4] << 32) | drc[k + 5]
                if c_base == 0 and p_base == 0 and d_size >= (1 << 40):
                    dma_ranges_40bit_ok = True

    fw_matches = re.findall(r'\bfirmware-name\s*=\s*"([^"]+)"\s*;', cleaned)
    firmware_name = fw_matches[0] if len(fw_matches) == 1 else None
    dtsi_sha = hashlib.sha256(dtsi_path.read_bytes()).hexdigest()

    return {
        "parsed": True,
        "sha256": dtsi_sha,
        "firmware_name": firmware_name,
        "firmware_name_count": len(fw_matches),
        "duplicate_fclk0_detected": has_dup_fclk,
        "reserved_size_bytes": udma_size,
        "reserved_range_ok": range_ok,
        "dma_ranges_40bit_ok": dma_ranges_40bit_ok,
        "afi_nodes_found": afi_nodes_found,
        "afi_regids_present": sorted(afi_reg_map.keys()),
        "afi_regids_missing": afi_missing,
        "afi_6port_missing": sorted(REQUIRED_AFI_REGIDS_6PORT - set(afi_reg_map.keys())),
        "afi_6port_config_ok": afi_reg_map == dict.fromkeys(REQUIRED_AFI_REGIDS_6PORT, 0),
    }


def parse_addr_map_40bit(path: Path) -> Dict[str, Any]:
    """Verify Vivado BD address map exposes High DDR (PSU_DDR_1 / 0x08_0000_0000+) and exact 6-port mappings."""
    try:
        text = read_utf8_strict(path)
    except (OSError, UnicodeError) as exc:
        return {"parsed": False, "error": f"Failed reading address map: {exc}"}
    has_ddr_high_sym = bool(re.search(r"\b(?:PSU_DDR_1|HP\d+_DDR_HIGH|DDR_HIGH)\b", text, re.I))
    has_ddr_high_addr = bool(re.search(r"0x0*8_?0000_?0000\b", text, re.I))
    required_six_port_patterns = {
        "SEG_opennpu_shell_reg0": r"/ps/Data/SEG_opennpu_shell_reg0\s+OFFSET=0x0*A0000000\s+RANGE=0x0*1000\b",
        "HP0_DDR_LOW": r"/opennpu_shell/M_AXI/SEG_HP0_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HP0_DDR_HIGH": r"/opennpu_shell/M_AXI/SEG_HP0_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
        "HP1_DDR_LOW": r"/opennpu_shell/M_AXI_HP1/SEG_HP1_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HP1_DDR_HIGH": r"/opennpu_shell/M_AXI_HP1/SEG_HP1_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
        "HP2_DDR_LOW": r"/opennpu_shell/M_AXI_HP2/SEG_HP2_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HP2_DDR_HIGH": r"/opennpu_shell/M_AXI_HP2/SEG_HP2_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
        "HP3_DDR_LOW": r"/opennpu_shell/M_AXI_HP3/SEG_HP3_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HP3_DDR_HIGH": r"/opennpu_shell/M_AXI_HP3/SEG_HP3_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
        "HPC0_DDR_LOW": r"/opennpu_shell/M_AXI_HPC0/SEG_HPC0_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HPC0_DDR_HIGH": r"/opennpu_shell/M_AXI_HPC0/SEG_HPC0_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
        "HPC1_DDR_LOW": r"/opennpu_shell/M_AXI_HPC1/SEG_HPC1_DDR_LOW\s+OFFSET=0x0+\s+RANGE=0x0*80000000\b",
        "HPC1_DDR_HIGH": r"/opennpu_shell/M_AXI_HPC1/SEG_HPC1_DDR_HIGH\s+OFFSET=0x0*800000000\s+RANGE=0x0*800000000\b",
    }
    missing_six_port = [
        name for name, pat in required_six_port_patterns.items()
        if len(re.findall(r"^" + pat + r"[ \t]*$", text, re.I | re.M)) != 1
    ]
    return {
        "parsed": True,
        "has_ddr_high_sym": has_ddr_high_sym,
        "has_ddr_high_addr": has_ddr_high_addr,
        "ddr_high_ok": has_ddr_high_sym and has_ddr_high_addr,
        "six_port_map_ok": len(missing_six_port) == 0,
        "missing_six_port_segments": missing_six_port,
    }


def audit_bundle(
    timing_path: Path,
    cdc_path: Path,
    bus_skew_path: Path,
    route_status_path: Path,
    util_path: Path,
    drc_path: Path,
    log_path: Path,
    bitbin_path: Path,
    dtsi_path: Path,
    sha256sums_path: Optional[Path] = None,
    addr_map_path: Optional[Path] = None,
    require_40bit: bool = False,
    require_6port_afi: bool = False,
    expected_dsp: Optional[int] = None,
    max_lut_pct: float = 76.0,
    max_bram_pct: float = 75.0,
    min_bus_skew_groups: int = 8,
    min_wns_ns: float = 0.150,
    min_whs_ns: float = 0.035,
    min_shell_whs_ns: float = 0.050,
    min_wpws_ns: float = 0.500,
) -> Dict[str, Any]:
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0.0 <= x <= 100.0 for x in (max_lut_pct, max_bram_pct)):
        raise ValueError("max_lut_pct and max_bram_pct must be finite floats in [0, 100]")
    if type(min_bus_skew_groups) is not int or min_bus_skew_groups < 8:
        raise ValueError("min_bus_skew_groups must be an integer >= 8")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0.0 for x in (min_wns_ns, min_whs_ns, min_shell_whs_ns, min_wpws_ns)):
        raise ValueError("min_wns_ns, min_whs_ns, min_shell_whs_ns, and min_wpws_ns must be finite floats >= 0.0")

    if require_6port_afi:
        require_40bit = True
        if expected_dsp is None:
            expected_dsp = 342
        if (expected_dsp != 342 or max_lut_pct > 76.5 or max_bram_pct > 75.0
                or min_wns_ns < 0.030 or min_whs_ns < 0.025
                or min_shell_whs_ns < 0.035 or min_wpws_ns < 0.500):
            raise ValueError("Six-port audit thresholds do not satisfy C-14-Practical")

    failures: List[str] = []
    required_files = {
        "timing": timing_path,
        "cdc": cdc_path,
        "bus_skew": bus_skew_path,
        "route_status": route_status_path,
        "utilization": util_path,
        "drc": drc_path,
        "vivado_log": log_path,
        "bitbin": bitbin_path,
        "dtsi": dtsi_path,
    }
    for label, p in required_files.items():
        if p is None or not p.is_file():
            failures.append(f"MISSING_FILE:{label}:{p}")

    if failures:
        return {"passed": False, "failure_count": len(failures), "failures": failures}

    timing = parse_timing_report(timing_path)
    if not timing["parsed"]:
        failures.append(f"TIMING_PARSE_FAIL:{timing['error']}")
    else:
        if timing["wns_ns"] < min_wns_ns:
            failures.append(f"TIMING_WNS_FLOOR_FAIL:summary={timing['wns_ns']:.3f}<min={min_wns_ns:.3f}")
        if timing["tns_ns"] < 0.0 or timing["tns_failing_endpoints"] != 0 or timing["tns_total_endpoints"] <= 0:
            failures.append(
                f"TIMING_TNS_FAIL:tns={timing['tns_ns']},fail_eps={timing['tns_failing_endpoints']},total_eps={timing['tns_total_endpoints']}"
            )
        if timing["whs_ns"] < min_whs_ns:
            failures.append(f"TIMING_WHS_FLOOR_FAIL:summary={timing['whs_ns']:.3f}<min={min_whs_ns:.3f}")
        if timing["ths_ns"] < 0.0 or timing["ths_failing_endpoints"] != 0 or timing["ths_total_endpoints"] <= 0:
            failures.append(
                f"TIMING_THS_FAIL:ths={timing['ths_ns']},fail_eps={timing['ths_failing_endpoints']},total_eps={timing['ths_total_endpoints']}"
            )
        if timing["wpws_ns"] < min_wpws_ns or timing["tpws_ns"] < 0.0 or timing["tpws_failing_endpoints"] != 0 or timing["tpws_total_endpoints"] <= 0:
            failures.append(
                f"TIMING_PW_FLOOR_FAIL:wpws={timing['wpws_ns']:.3f}<min={min_wpws_ns:.3f},"
                f"tpws={timing['tpws_ns']},fail_eps={timing['tpws_failing_endpoints']},total_eps={timing['tpws_total_endpoints']}"
            )
        # C-14 per-clock enforcement across Intra Clock Table and Inter Clock Table
        if not timing.get("intra_clock_table_found") or not timing.get("intra_clock_table"):
            failures.append("TIMING_INTRA_CLOCK_TABLE_MISSING")
        else:
            shell_clk_wns_seen = False
            shell_clk_whs_seen = False
            fast_clk_wns_seen = False
            fast_clk_whs_seen = False
            for row in timing["intra_clock_table"]:
                clk = row["clock"]
                if require_6port_afi and clk in ("opennpu_clocks_shell_clk", "fast_raw", "opennpu_clocks_matrix_clk"):
                    if any(not row.get(k) or row[k] < 0 for k in ("tns_total_endpoints", "ths_total_endpoints")):
                        failures.append(f"TIMING_NO_ENDPOINTS:{clk}")
                if row["wns_ns"] is not None:
                    if row["wns_ns"] < min_wns_ns:
                        failures.append(f"TIMING_INTRA_WNS_FLOOR_FAIL:{clk}={row['wns_ns']:.3f}<min={min_wns_ns:.3f}")
                    if clk == "opennpu_clocks_shell_clk":
                        shell_clk_wns_seen = True
                    if clk in ("fast_raw", "opennpu_clocks_matrix_clk"):
                        fast_clk_wns_seen = True
                    if row["tns_ns"] < 0.0 or row["tns_failing_endpoints"] != 0:
                        failures.append(f"TIMING_INTRA_TNS_FAIL:{clk}:tns={row['tns_ns']},eps={row['tns_failing_endpoints']}")
                if row["whs_ns"] is not None:
                    if row["whs_ns"] < min_whs_ns:
                        failures.append(f"TIMING_INTRA_WHS_FLOOR_FAIL:{clk}={row['whs_ns']:.3f}<min={min_whs_ns:.3f}")
                    if clk == "opennpu_clocks_shell_clk":
                        shell_clk_whs_seen = True
                        if row["whs_ns"] < min_shell_whs_ns:
                            failures.append(
                                f"TIMING_SHELL_WHS_FLOOR_FAIL:{clk}={row['whs_ns']:.3f}<min_shell={min_shell_whs_ns:.3f}"
                            )
                    if clk in ("fast_raw", "opennpu_clocks_matrix_clk"):
                        fast_clk_whs_seen = True
                    if row["ths_ns"] < 0.0 or row["ths_failing_endpoints"] != 0:
                        failures.append(f"TIMING_INTRA_THS_FAIL:{clk}:ths={row['ths_ns']},eps={row['ths_failing_endpoints']}")
                if row["wpws_ns"] is not None:
                    if row["wpws_ns"] < min_wpws_ns or row["tpws_ns"] < 0.0 or row["tpws_failing_endpoints"] != 0:
                        failures.append(
                            f"TIMING_INTRA_PW_FLOOR_FAIL:{clk}:wpws={row['wpws_ns']:.3f}<min={min_wpws_ns:.3f},"
                            f"tpws={row['tpws_ns']},eps={row['tpws_failing_endpoints']}"
                        )
            if min_shell_whs_ns > 0.0 and not shell_clk_whs_seen:
                failures.append("TIMING_SHELL_CLK_WHS_MISSING:opennpu_clocks_shell_clk")
            if require_6port_afi and not shell_clk_wns_seen:
                failures.append("TIMING_SHELL_CLK_WNS_MISSING:opennpu_clocks_shell_clk")
            if (require_40bit or require_6port_afi) and not fast_clk_whs_seen:
                failures.append("TIMING_FAST_CLK_WHS_MISSING:fast_raw")
            if require_6port_afi and not fast_clk_wns_seen:
                failures.append("TIMING_FAST_CLK_WNS_MISSING:fast_raw")
        for row in timing.get("inter_clock_table", []):
            pair = f"{row['from_clock']}->{row['to_clock']}"
            if row["wns_ns"] is not None:
                if row["wns_ns"] < min_wns_ns:
                    failures.append(f"TIMING_INTER_WNS_FLOOR_FAIL:{pair}={row['wns_ns']:.3f}<min={min_wns_ns:.3f}")
                if row["tns_ns"] < 0.0 or row["tns_failing_endpoints"] != 0:
                    failures.append(f"TIMING_INTER_TNS_FAIL:{pair}:tns={row['tns_ns']},eps={row['tns_failing_endpoints']}")
            if row["whs_ns"] is not None:
                if row["whs_ns"] < min_whs_ns:
                    failures.append(f"TIMING_INTER_WHS_FLOOR_FAIL:{pair}={row['whs_ns']:.3f}<min={min_whs_ns:.3f}")
                if row["ths_ns"] < 0.0 or row["ths_failing_endpoints"] != 0:
                    failures.append(f"TIMING_INTER_THS_FAIL:{pair}:ths={row['ths_ns']},eps={row['ths_failing_endpoints']}")

    cdc = parse_cdc_report(cdc_path)
    if not cdc["parsed"]:
        failures.append(f"CDC_PARSE_FAIL:{cdc['error']}")
    else:
        if cdc["critical_cdc"] > 0:
            failures.append(f"CDC_CRITICAL_FAIL:{cdc['critical_cdc']}")
        if cdc.get("cdc11_hits") is not None and cdc["cdc11_hits"] > 0:
            failures.append(f"CDC_11_FAIL:{cdc['cdc11_hits']}")
        if cdc.get("waivers") is not None and cdc["waivers"] > 0:
            failures.append(f"CDC_WAIVERS_FAIL:{cdc['waivers']}")
        if require_6port_afi:
            if cdc.get("cdc11_hits") is None:
                failures.append("CDC_11_EVIDENCE_MISSING")
            if cdc.get("waivers") is None:
                failures.append("CDC_WAIVER_EVIDENCE_MISSING")

    bus_skew = parse_bus_skew_report(bus_skew_path)
    if not bus_skew["parsed"]:
        failures.append(f"BUS_SKEW_PARSE_FAIL:{bus_skew['error']}")
    else:
        eff_min_skew = max(min_bus_skew_groups, 10) if require_6port_afi else min_bus_skew_groups
        req_fifos = EXPECTED_MORPH_FE_FIFOS_6PORT if eff_min_skew >= 10 else EXPECTED_MORPH_FE_FIFOS
        required_pairs = {f"{f}:{d}" for f in req_fifos for d in EXPECTED_SKEW_DIRS}
        missing_pairs = sorted(required_pairs - set(bus_skew["observed_pairs"]))
        if missing_pairs:
            failures.append(f"BUS_SKEW_MISSING_GROUPS:{','.join(missing_pairs)}")
        if bus_skew["group_count"] < eff_min_skew:
            failures.append(f"BUS_SKEW_GROUP_COUNT_FAIL:found={bus_skew['group_count']}<required={eff_min_skew}")
        if bus_skew["any_violated"] or bus_skew["min_slack_ns"] < 0.0:
            failures.append(f"BUS_SKEW_SLACK_FAIL:min={bus_skew['min_slack_ns']},violated={bus_skew['any_violated']}")

    route = parse_route_status_report(route_status_path)
    if not route["parsed"]:
        failures.append(f"ROUTE_STATUS_PARSE_FAIL:{route['error']}")
    else:
        if route["unrouted_nets"] > 0:
            failures.append(f"UNROUTED_NETS_FAIL:{route['unrouted_nets']}")
        if route["routing_errors"] > 0:
            failures.append(f"ROUTING_ERRORS_FAIL:{route['routing_errors']}")
        if route["blackboxes"] > 0:
            failures.append(f"BLACKBOX_FAIL:{route['blackboxes']}")

    util = parse_utilization_report(util_path)
    if not util["parsed"]:
        failures.append(f"UTIL_PARSE_FAIL:{util['error']}")
    else:
        lut_used, lut_avail, _ = util.pop("_lut_dec")
        bram_used, bram_avail, _ = util.pop("_bram_dec")
        if Fraction(100) * Fraction(lut_used) > Fraction(str(max_lut_pct)) * Fraction(lut_avail):
            failures.append(f"LUT_PCT_FAIL:{util['clb_lut_pct']}>{max_lut_pct}")
        if Fraction(100) * Fraction(bram_used) > Fraction(str(max_bram_pct)) * Fraction(bram_avail):
            failures.append(f"BRAM_PCT_FAIL:{util['bram36_pct']}>{max_bram_pct}")
        if require_6port_afi and (lut_avail != 274080 or bram_avail != 912):
            failures.append("DEVICE_CAPACITY_FAIL:expected XCZU9EG")
        if expected_dsp is not None:
            if util.get("dsp_used") != expected_dsp:
                failures.append(f"DSP_COUNT_FAIL:found={util.get('dsp_used')}!=expected={expected_dsp}")

    drc = parse_drc_and_log(drc_path, log_path)
    if not drc["parsed"]:
        failures.append(f"DRC_PARSE_FAIL:{drc['error']}")
    else:
        if drc["drc_errors"] > 0:
            failures.append(f"DRC_ERRORS_FAIL:{drc['drc_errors']}")
        if drc["critical_warnings"] > 0:
            failures.append(f"CRITICAL_WARNINGS_FAIL:{drc['critical_warnings']}")
        if drc["synth_8_4445"] > 0:
            failures.append(f"SYNTH_8_4445_FAIL:{drc['synth_8_4445']}")

    bitbin = check_bitbin(bitbin_path, sha256sums_path)
    if not bitbin["parsed"]:
        failures.append(f"BITBIN_READ_FAIL:{bitbin['error']}")
    else:
        if not bitbin["sync_word_ok"]:
            failures.append("BITBIN_SYNC_WORD_MISSING")
        if bitbin["sha_error"] is not None:
            failures.append(bitbin["sha_error"])
        elif sha256sums_path is not None and bitbin["sha256sums_matched"] is not True:
            failures.append(f"BITBIN_SHA256_MISMATCH:expected={bitbin['expected_sha256']},actual={bitbin['sha256']}")

    dtsi = parse_dtsi(dtsi_path)
    if not dtsi["parsed"]:
        failures.append(f"DTSI_PARSE_FAIL:{dtsi['error']}")
    else:
        if dtsi["duplicate_fclk0_detected"]:
            failures.append("DTSI_DUPLICATE_FCLK0")
        if not dtsi["reserved_range_ok"]:
            failures.append(f"DTSI_RESERVED_MEMORY_INVALID:size={dtsi['reserved_size_bytes']}")
        if dtsi["afi_nodes_found"] != 1 or dtsi["afi_regids_missing"]:
            failures.append(f"DTSI_AFI_INVALID:nodes={dtsi['afi_nodes_found']},missing={dtsi['afi_regids_missing']}")
        if require_6port_afi and dtsi.get("afi_6port_config_ok") is not True:
            failures.append("DTSI_AFI_CONFIGURATION_FAIL:expected exactly regids 0..11 and 14 with zero values")
        if require_6port_afi and dtsi.get("afi_6port_missing"):
            failures.append(f"DTSI_6PORT_AFI_MISSING:{dtsi['afi_6port_missing']}")
        if require_6port_afi and (dtsi.get("firmware_name_count") != 1 or dtsi.get("firmware_name") != bitbin_path.name):
            failures.append(f"DTSI_FIRMWARE_NAME_MISMATCH:dtsi={dtsi.get('firmware_name')}!=bitbin={bitbin_path.name}")
        if require_40bit and not dtsi["dma_ranges_40bit_ok"]:
            failures.append("DTSI_40BIT_DMA_RANGES_MISSING")

    addr_map: Optional[Dict[str, Any]] = None
    if addr_map_path is not None:
        if not addr_map_path.is_file():
            failures.append(f"MISSING_FILE:addr_map:{addr_map_path}")
        else:
            addr_map = parse_addr_map_40bit(addr_map_path)
            if not addr_map["parsed"]:
                failures.append(f"ADDR_MAP_PARSE_FAIL:{addr_map['error']}")
            elif require_40bit and not addr_map["ddr_high_ok"]:
                failures.append("ADDR_MAP_DDR_HIGH_MISSING")
            if require_6port_afi and not addr_map.get("six_port_map_ok"):
                failures.append(f"ADDR_MAP_6PORT_MISSING:{','.join(addr_map.get('missing_six_port_segments', []))}")
    elif require_40bit or require_6port_afi:
        failures.append("MISSING_FILE:addr_map:required_for_40bit")

    return {
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "c14_margin_floors": {
            "min_wns_ns": min_wns_ns,
            "min_whs_ns": min_whs_ns,
            "min_shell_whs_ns": min_shell_whs_ns,
            "min_wpws_ns": min_wpws_ns,
        },
        "gate_config": {
            "require_40bit": require_40bit,
            "require_6port_afi": require_6port_afi,
            "expected_dsp": expected_dsp,
            "max_lut_pct": max_lut_pct,
            "max_bram_pct": max_bram_pct,
            "min_bus_skew_groups": max(min_bus_skew_groups, 10) if require_6port_afi else min_bus_skew_groups,
        },
        "timing": timing,
        "cdc": cdc,
        "bus_skew": bus_skew,
        "route_status": route,
        "utilization": util,
        "drc": drc,
        "bitbin": bitbin,
        "dtsi": dtsi,
        "addr_map": addr_map,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OpenNPU ZCU102 Full-Board Signoff Independent Audit CLI")
    ap.add_argument("--bundle-dir", type=Path)
    ap.add_argument("--timing", type=Path)
    ap.add_argument("--cdc", type=Path)
    ap.add_argument("--bus-skew", type=Path)
    ap.add_argument("--route-status", type=Path)
    ap.add_argument("--utilization", type=Path)
    ap.add_argument("--drc", type=Path)
    ap.add_argument("--vivado-log", type=Path)
    ap.add_argument("--bitbin", type=Path)
    ap.add_argument("--sha256sums", type=Path)
    ap.add_argument("--dtsi", type=Path)
    ap.add_argument("--addr-map", type=Path)
    ap.add_argument("--require-40bit", action="store_true")
    ap.add_argument("--require-6port-afi", action="store_true",
                    help="Enforce OpenNPU v1.0 6-port AFI (0..11,14), 6-port address map, exact firmware-name, 10 Gray pairs, and explicit CDC-11/waiver evidence")
    ap.add_argument("--expected-dsp", type=int, default=None,
                    help="Require exact DSP48E2 count in utilization.rpt (e.g., 342 for OpenNPU v1.0)")
    ap.add_argument("--max-lut-pct", type=float, default=76.0)
    ap.add_argument("--max-bram-pct", type=float, default=75.0)
    ap.add_argument("--min-bus-skew-groups", type=int, default=8)
    ap.add_argument("--min-wns-ns", type=float, default=0.150)
    ap.add_argument("--min-whs-ns", type=float, default=0.035)
    ap.add_argument("--min-shell-whs-ns", type=float, default=0.050)
    ap.add_argument("--min-wpws-ns", type=float, default=0.500)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    def resolve(explicit: Optional[Path], default_name: str) -> Optional[Path]:
        if explicit is not None:
            return explicit
        if args.bundle_dir is not None:
            return args.bundle_dir / default_name
        return None

    timing = resolve(args.timing, "timing_summary.rpt")
    cdc = resolve(args.cdc, "cdc.rpt")
    bus_skew = resolve(args.bus_skew, "bus_skew.rpt")
    route_status = resolve(args.route_status, "route_status.rpt")
    util = resolve(args.utilization, "utilization.rpt")
    drc = resolve(args.drc, "drc.rpt")
    log_p = resolve(args.vivado_log, "vivado.log")
    bitbin = resolve(args.bitbin, "opennpu-zcu102-140m.bit.bin")
    dtsi = resolve(args.dtsi, "opennpu-zcu102-6port.dtsi")
    sums_p = args.sha256sums
    if sums_p is None and args.bundle_dir is not None:
        cand = args.bundle_dir / "SHA256SUMS"
        if cand.exists():
            sums_p = cand

    all_inputs = [timing, cdc, bus_skew, route_status, util, drc, log_p, bitbin, dtsi]
    if any(p is None for p in all_inputs):
        ap.error("Missing required report paths (or pass --bundle-dir)")

    if args.json_out is not None:
        out_res = args.json_out.resolve()
        for inp in all_inputs + ([sums_p] if sums_p is not None else []):
            if inp is not None:
                same = (inp.resolve() == out_res)
                if not same and inp.exists() and args.json_out.exists():
                    same = os.path.samefile(inp, args.json_out)
                if same:
                    ap.error("--json-out must not alias any audited input artifact")

    result = audit_bundle(
        timing_path=timing,
        cdc_path=cdc,
        bus_skew_path=bus_skew,
        route_status_path=route_status,
        util_path=util,
        drc_path=drc,
        log_path=log_p,
        bitbin_path=bitbin,
        dtsi_path=dtsi,
        sha256sums_path=sums_p,
        addr_map_path=args.addr_map,
        require_40bit=args.require_40bit,
        require_6port_afi=args.require_6port_afi,
        expected_dsp=args.expected_dsp,
        max_lut_pct=args.max_lut_pct,
        max_bram_pct=args.max_bram_pct,
        min_bus_skew_groups=args.min_bus_skew_groups,
        min_wns_ns=args.min_wns_ns,
        min_whs_ns=args.min_whs_ns,
        min_shell_whs_ns=args.min_shell_whs_ns,
        min_wpws_ns=args.min_wpws_ns,
    )
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.json_out:
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
