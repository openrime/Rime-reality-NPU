"""Scalable 12nm / 6nm Perception & Multimodal ASIC Hardware Profiles for Rime-reality-NPU."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AsicHardwareProfile:
    name: str
    process_node: str
    clock_mhz: float
    boost_clock_mhz: float
    nominal_voltage_v: float
    num_cores: int
    clusters_per_core: int
    macs_per_cluster: int
    vpu_lanes_per_core: int
    l1_bytes_per_core: int
    l2_shared_bytes: int
    axi_data_bits: int
    address_bits: int
    ext_ddr_bw_gbps: float
    has_gridsample_2d: bool
    has_unfold_3x3: bool
    has_w8a16: bool
    has_native_bf16: bool
    has_hw_cmd_queue: bool
    has_core1_power_gating: bool
    est_area_mm2: float
    est_power_w_50pct: float
    has_pano_projector: bool = True

    @property
    def total_macs(self) -> int:
        return self.num_cores * self.clusters_per_core * self.macs_per_cluster

    @property
    def clock_hz(self) -> int:
        return int(round(self.clock_mhz * 1_000_000))

    @property
    def total_vpu_lanes(self) -> int:
        return self.num_cores * self.vpu_lanes_per_core

    @property
    def total_sram_bytes(self) -> int:
        return self.num_cores * self.l1_bytes_per_core + self.l2_shared_bytes

    @property
    def peak_int8_tops(self) -> float:
        return (2.0 * self.total_macs * self.clock_mhz) / 1e6

    @property
    def peak_w8a16_tops(self) -> float:
        return 0.5 * self.peak_int8_tops

    @property
    def peak_bf16_tops(self) -> float:
        return 0.25 * self.peak_int8_tops

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            total_macs=self.total_macs,
            total_vpu_lanes=self.total_vpu_lanes,
            total_sram_bytes=self.total_sram_bytes,
            peak_int8_tops=round(self.peak_int8_tops, 4),
            peak_w8a16_tops=round(self.peak_w8a16_tops, 4),
            peak_bf16_tops=round(self.peak_bf16_tops, 4),
        )
        return d


ASIC_PROFILES: dict[str, AsicHardwareProfile] = {
    # Phase-1 Golden Single-Cluster 256-PE ASIC Equivalency Profile
    "asic_1x256": AsicHardwareProfile(
        name="asic_1x256",
        process_node="TSMC_N12_12FFC_PLUS",
        clock_mhz=700.0,
        boost_clock_mhz=800.0,
        nominal_voltage_v=0.75,
        num_cores=1,
        clusters_per_core=1,
        macs_per_cluster=256,
        vpu_lanes_per_core=8,
        l1_bytes_per_core=512 * 1024,
        l2_shared_bytes=512 * 1024,
        axi_data_bits=128,
        address_bits=40,
        ext_ddr_bw_gbps=16.0,
        has_gridsample_2d=True,
        has_unfold_3x3=True,
        has_w8a16=True,
        has_native_bf16=True,
        has_hw_cmd_queue=True,
        has_core1_power_gating=False,
        est_area_mm2=1.85,
        est_power_w_50pct=0.11,
    ),
    # Compact Single-Core 1024-MAC Edge Vision Profile
    "asic_1x1024": AsicHardwareProfile(
        name="asic_1x1024",
        process_node="TSMC_N12_12FFC_PLUS",
        clock_mhz=700.0,
        boost_clock_mhz=800.0,
        nominal_voltage_v=0.75,
        num_cores=1,
        clusters_per_core=4,
        macs_per_cluster=256,
        vpu_lanes_per_core=32,
        l1_bytes_per_core=1024 * 1024,
        l2_shared_bytes=2 * 1024 * 1024,
        axi_data_bits=256,
        address_bits=40,
        ext_ddr_bw_gbps=25.6,
        has_gridsample_2d=True,
        has_unfold_3x3=True,
        has_w8a16=True,
        has_native_bf16=True,
        has_hw_cmd_queue=True,
        has_core1_power_gating=False,
        est_area_mm2=4.80,
        est_power_w_50pct=0.33,
    ),
    # Recommended Sweet-Spot Production Baseline: TSMC N12 @ 700 MHz (2x1024 MAC, 6 MB SRAM)
    "asic_n12_700m": AsicHardwareProfile(
        name="asic_n12_700m",
        process_node="TSMC_N12_12FFC_PLUS",
        clock_mhz=700.0,
        boost_clock_mhz=800.0,
        nominal_voltage_v=0.75,
        num_cores=2,
        clusters_per_core=4,
        macs_per_cluster=256,
        vpu_lanes_per_core=32,
        l1_bytes_per_core=1024 * 1024,
        l2_shared_bytes=4 * 1024 * 1024,
        axi_data_bits=256,
        address_bits=40,
        ext_ddr_bw_gbps=32.0,
        has_gridsample_2d=True,
        has_unfold_3x3=True,
        has_w8a16=True,
        has_native_bf16=True,
        has_hw_cmd_queue=True,
        has_core1_power_gating=True,
        est_area_mm2=9.10,
        est_power_w_50pct=0.62,
    ),
    # High-Efficiency Flagship Baseline: TSMC N6 @ 1.0 GHz (2x1024 MAC, 6 MB SRAM, 0.49 W)
    "asic_n6_1ghz": AsicHardwareProfile(
        name="asic_n6_1ghz",
        process_node="TSMC_N6",
        clock_mhz=1000.0,
        boost_clock_mhz=1050.0,
        nominal_voltage_v=0.75,
        num_cores=2,
        clusters_per_core=4,
        macs_per_cluster=256,
        vpu_lanes_per_core=32,
        l1_bytes_per_core=1024 * 1024,
        l2_shared_bytes=4 * 1024 * 1024,
        axi_data_bits=256,
        address_bits=40,
        ext_ddr_bw_gbps=32.0,
        has_gridsample_2d=True,
        has_unfold_3x3=True,
        has_w8a16=True,
        has_native_bf16=True,
        has_hw_cmd_queue=True,
        has_core1_power_gating=True,
        est_area_mm2=4.20,
        est_power_w_50pct=0.49,
    ),
    # Scale-Out Quad-Core 4x1024 MAC Variant (High-Throughput Robotics / Low-Voltage 0.5 GHz Wearable)
    "asic_4x1024": AsicHardwareProfile(
        name="asic_4x1024",
        process_node="TSMC_N6",
        clock_mhz=1000.0,
        boost_clock_mhz=1000.0,
        nominal_voltage_v=0.75,
        num_cores=4,
        clusters_per_core=4,
        macs_per_cluster=256,
        vpu_lanes_per_core=32,
        l1_bytes_per_core=1024 * 1024,
        l2_shared_bytes=8 * 1024 * 1024,
        axi_data_bits=256,
        address_bits=40,
        ext_ddr_bw_gbps=64.0,
        has_gridsample_2d=True,
        has_unfold_3x3=True,
        has_w8a16=True,
        has_native_bf16=True,
        has_hw_cmd_queue=True,
        has_core1_power_gating=True,
        est_area_mm2=8.10,
        est_power_w_50pct=0.92,
    ),
}
ASIC_PROFILES["asic_2x1024"] = ASIC_PROFILES["asic_n12_700m"]

# Official Rime-reality-NPU (`rrnpu_*`) first-class hardware profile aliases (100% dual-track compatible)
RRNPU_PROFILE_ALIASES: dict[str, str] = {
    "rrnpu_1x256": "asic_1x256",
    "rrnpu_1x1024": "asic_1x1024",
    "rrnpu_2x1024": "asic_2x1024",
    "rrnpu_n12_700m": "asic_n12_700m",
    "rrnpu_n6_1ghz": "asic_n6_1ghz",
    "rrnpu_4x1024": "asic_4x1024",
}
for _alias, _canonical in RRNPU_PROFILE_ALIASES.items():
    ASIC_PROFILES[_alias] = ASIC_PROFILES[_canonical]


def is_asic_profile(name: str | None) -> bool:
    return bool(name and name in ASIC_PROFILES)


def get_asic_profile(name: str) -> AsicHardwareProfile:
    if name not in ASIC_PROFILES:
        raise ValueError(f"Unknown ASIC hardware profile {name!r}; valid: {sorted(ASIC_PROFILES)}")
    return ASIC_PROFILES[name]


def estimate_roofline_latency_ms(
    profile: AsicHardwareProfile,
    *,
    total_gmacs: float,
    int8_ratio: float = 1.0,
    w8a16_ratio: float = 0.0,
    bf16_ratio: float = 0.0,
    ext_ddr_bytes: int = 0,
    mac_utilization: float = 0.55,
    ddr_efficiency: float = 0.82,
    cmdq_dispatch_ms: float = 0.35,
    single_core_decode: bool = False,
) -> dict[str, float]:
    """Analytical roofline estimator matching the RR-NPU TSMC N12/N6 architecture specification (docs/architecture.md)."""
    ratio_sum = int8_ratio + w8a16_ratio + bf16_ratio
    if abs(ratio_sum - 1.0) > 1e-4:
        raise ValueError(f"Precision ratios must sum to 1.0, got {ratio_sum}")
    active_cores_scale = (1.0 / profile.num_cores) if (single_core_decode and profile.num_cores > 1) else 1.0
    eff_peak_tops = profile.peak_int8_tops * active_cores_scale
    # Time dilation under mixed precision: 1.0x INT8, 0.5x W8A16 (2x cyc), 0.25x BF16 (4x cyc)
    weighted_slowdown = int8_ratio * 1.0 + w8a16_ratio * 2.0 + bf16_ratio * 4.0
    total_ops_tops = (2.0 * total_gmacs) / 1000.0
    compute_ms = (total_ops_tops * weighted_slowdown / (eff_peak_tops * mac_utilization)) * 1000.0
    eff_bw_gbps = profile.ext_ddr_bw_gbps * ddr_efficiency
    memory_ms = ((ext_ddr_bytes / 1e9) / eff_bw_gbps) * 1000.0 if ext_ddr_bytes > 0 else 0.0
    # 3-Engine Overlap (`DMA || PE || VPU`): roofline bound + non-overlapped tail + Command Queue overhead
    e2e_ms = max(compute_ms, memory_ms) + 0.15 * min(compute_ms, memory_ms) + cmdq_dispatch_ms
    return {
        "compute_ms": round(compute_ms, 3),
        "memory_ms": round(memory_ms, 3),
        "estimated_latency_ms": round(e2e_ms, 3),
        "estimated_fps_or_tps": round(1000.0 / e2e_ms, 2) if e2e_ms > 0 else 0.0,
        "weighted_precision_slowdown": round(weighted_slowdown, 3),
    }
