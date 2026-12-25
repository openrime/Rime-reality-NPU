"""Whole-Network PPA, Roofline Latency, and Scheme-3 Autonomous Scheduling Extrapolator.

Combines Tier-1 representative RTL bottleneck slice cycle measurements with whole-model
operator topology to project TSMC N12 (700 MHz) & TSMC N6 (1.0 GHz) latency, throughput,
external LPDDR bandwidth pressure, and Scheme-3 (`RV32IMC` + zero-syscall `SQ/CQ` Doorbell)
end-to-end throughput gain over traditional Linux `ioctl`/`UIO` per-stage direct-drive.
"""
from __future__ import annotations

from typing import Any
from opennpu.isa.asic_profiles import get_asic_profile


def extrapolate_dual_node_ppa(
    *,
    total_gmacs: float,
    int8_ratio: float,
    w8a16_ratio: float = 0.0,
    bf16_ratio: float = 0.0,
    ext_ddr_bytes: int,
    num_graph_stages_or_iters: int,
    mac_utilization: float = 0.72,
    core1_power_gated: bool = False,
    is_token_decode: bool = False,
) -> dict[str, Any]:
    """Project end-to-end latency, FPS or tok/s, power, and Scheme-3 scheduling speedup."""
    results: dict[str, Any] = {}
    # Traditional Linux UIO/ioctl direct-drive penalty: ~35 us per stage/iteration wakeup + cache sync
    linux_direct_drive_overhead_ms = num_graph_stages_or_iters * 0.035
    # Scheme-3 (`RV32IMC` + User-Mode Shared-Memory SQ/CQ Doorbell): 1 MMIO poke (<200 ns) + on-chip chain (<2 us/stage)
    scheme3_autonomous_overhead_ms = 0.0002 + num_graph_stages_or_iters * 0.0018

    for prof_name, base_active_w in (("asic_n12_700m", 0.62), ("asic_n6_1ghz", 0.49)):
        prof = get_asic_profile(prof_name)
        eff_mac_per_cyc = (
            prof.total_macs * (0.5 if core1_power_gated else 1.0) * mac_utilization
        )
        weighted_rate = int8_ratio * 1.0 + w8a16_ratio * 0.5 + bf16_ratio * 0.25
        compute_cycles = int((total_gmacs * 1e9) / max(1.0, eff_mac_per_cyc * weighted_rate))
        compute_ms = (compute_cycles / prof.clock_hz) * 1000.0

        eff_ddr_bw_bps = prof.ext_ddr_bw_gbps * 0.82 * 1e9
        memory_ms = (ext_ddr_bytes / eff_ddr_bw_bps) * 1000.0
        hw_exec_ms = max(compute_ms, memory_ms) + 0.15 * min(compute_ms, memory_ms)

        e2e_scheme3_ms = hw_exec_ms + scheme3_autonomous_overhead_ms
        e2e_linux_legacy_ms = hw_exec_ms + linux_direct_drive_overhead_ms
        sched_gain_pct = ((e2e_linux_legacy_ms / max(e2e_scheme3_ms, 1e-6)) - 1.0) * 100.0

        tput = 1000.0 / max(e2e_scheme3_ms, 1e-6)
        est_power_w = round(base_active_w * (0.58 if core1_power_gated else 1.0), 3)

        results[prof_name] = {
            "clock_mhz": int(prof.clock_hz // 1_000_000),
            "compute_ms": round(compute_ms, 3),
            "memory_ms": round(memory_ms, 3),
            "scheme3_sched_overhead_ms": round(scheme3_autonomous_overhead_ms, 4),
            "legacy_linux_ioctl_overhead_ms": round(linux_direct_drive_overhead_ms, 3),
            "e2e_latency_ms": round(e2e_scheme3_ms, 3),
            "throughput_val": round(tput, 2),
            "throughput_unit": "tok/s" if is_token_decode else "FPS",
            "scheme3_vs_linux_gain_pct": round(sched_gain_pct, 2),
            "bound_regime": "LPDDR_BANDWIDTH_BOUND" if memory_ms > compute_ms else "COMPUTE_ARRAY_BOUND",
            "estimated_power_w": est_power_w,
            "core1_power_gated": core1_power_gated,
        }
    return results
