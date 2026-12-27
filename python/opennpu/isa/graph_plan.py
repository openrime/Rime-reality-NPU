"""Whole-Graph Autonomous Schedule Binary (`graph_plan.bin`) & User-Mode 64B SQE Exporter.

Matches the C11 / RTL ABI in `runtime/firmware/opennpu_fw_abi.h`,
`runtime/hal/opennpu_umq.h`, and `rtl/control/opennpu_rv32imc_sched_uc.sv` byte-for-byte.
Eliminates Linux per-stage direct-drive `ioctl` / `UIO` round-trips by allowing the
on-chip RV32IMC micro-controller to chain multi-stage Vision graphs, RAFT dynamic
ConvGRU loops, and Gemma 4 PLE multi-token decode autonomously from a single 64B SQE.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable
import zlib

GRAPH_PLAN_MAGIC = 0x47525048  # "GRPH" little-endian
GRAPH_PLAN_VERSION = 1

JOB_STATIC_VISION = 1
JOB_RAFT_FLOW = 2
JOB_GEMMA_PLE_DECODE = 3
JOB_PANO_VISION = 4

PRIO_ISP_HARD_RT = 0
PRIO_VISION_RT = 1
PRIO_VLM_BG = 2

_HDR_STRUCT = struct.Struct("<IHBBBBHHHIIQIHHI I I 3I")
_STAGE_STRUCT = struct.Struct("<BBBBHHIIQII")
_SQE_STRUCT = struct.Struct("<16I")

assert _HDR_STRUCT.size == 64
assert _STAGE_STRUCT.size == 32
assert _SQE_STRUCT.size == 64


@dataclass(frozen=True)
class GraphStageDescriptor:
    core_mask: int = 0x3
    dma_async_opcode: int = 0
    dma_mcast_mode: int = 2
    barrier_after: int = 1
    pages: int = 1
    loop_iters: int = 1
    c0_va: int = 0
    c1_va: int = 0
    dma_ext_pa: int = 0
    dma_l1_dst: int = 0
    dma_len_or_queries: int = 0

    def pack(self) -> bytes:
        return _STAGE_STRUCT.pack(
            self.core_mask & 0xFF,
            self.dma_async_opcode & 0xFF,
            self.dma_mcast_mode & 0xFF,
            self.barrier_after & 0xFF,
            self.pages & 0xFFFF,
            self.loop_iters & 0xFFFF,
            self.c0_va & 0xFFFFFFFF,
            self.c1_va & 0xFFFFFFFF,
            self.dma_ext_pa & 0xFFFFFFFFFF,
            self.dma_l1_dst & 0x00FFFFFF,
            self.dma_len_or_queries & 0xFFFFFFFF,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> GraphStageDescriptor:
        fields = _STAGE_STRUCT.unpack(raw)
        return cls(*fields)


def build_autonomous_graph_plan_bytes(
    *,
    job_type: int = JOB_STATIC_VISION,
    prio_class: int = PRIO_VISION_RT,
    core1_pg_sleep: bool = False,
    mmu_ctx_default: int = 0,
    num_stages: int = 1,
    iters_or_tokens: int = 1,
    pages_per_stage: int = 1,
    c0_table_base_va: int = 0x00001000,
    c1_table_base_va: int = 0x00101000,
    ext_base_pa: int = 0,
    ple_layer_stride: int = 0,
    ple_row_bytes: int = 0,
    l1_sram_offset: int = 0,
    stages: Iterable[GraphStageDescriptor] = (),
) -> bytes:
    """Serialize a complete `graph_plan.bin` binary for RV32IMC autonomous scheduling."""
    stage_list = list(stages)
    stage_blob = b"".join(s.pack() for s in stage_list)
    crc = zlib.crc32(stage_blob) & 0xFFFFFFFF
    hdr = _HDR_STRUCT.pack(
        GRAPH_PLAN_MAGIC,
        GRAPH_PLAN_VERSION,
        job_type & 0xFF,
        prio_class & 0xFF,
        1 if core1_pg_sleep else 0,
        mmu_ctx_default & 0x3,
        max(1, num_stages) & 0xFFFF,
        max(1, iters_or_tokens) & 0xFFFF,
        max(1, pages_per_stage) & 0xFFFF,
        c0_table_base_va & 0xFFFFFFFF,
        c1_table_base_va & 0xFFFFFFFF,
        ext_base_pa & 0xFFFFFFFFFF,
        ple_layer_stride & 0xFFFFFFFF,
        ple_row_bytes & 0xFFFF,
        0,
        l1_sram_offset & 0x00FFFFFF,
        len(stage_list),
        crc,
        0,
        0,
        0,
    )
    return hdr + stage_blob


def parse_autonomous_graph_plan_bytes(blob: bytes) -> dict[str, object]:
    """Validate and deserialize `graph_plan.bin` bytes."""
    if len(blob) < _HDR_STRUCT.size:
        raise ValueError("graph_plan.bin shorter than 64-byte header")
    unpacked = _HDR_STRUCT.unpack(blob[: _HDR_STRUCT.size])
    (
        magic,
        version,
        job_type,
        prio_class,
        core1_pg_sleep,
        mmu_ctx_default,
        num_stages,
        iters_or_tokens,
        pages_per_stage,
        c0_table_base_va,
        c1_table_base_va,
        ext_base_pa,
        ple_layer_stride,
        ple_row_bytes,
        _res0,
        l1_sram_offset,
        stage_desc_count,
        plan_crc32,
        *_res1,
    ) = unpacked
    if magic != GRAPH_PLAN_MAGIC or version != GRAPH_PLAN_VERSION:
        raise ValueError(f"Invalid graph_plan.bin magic/version: {(hex(magic), version)}")
    expected_len = _HDR_STRUCT.size + stage_desc_count * _STAGE_STRUCT.size
    if len(blob) != expected_len:
        raise ValueError(f"graph_plan.bin size mismatch: got {len(blob)}, expected {expected_len}")
    stage_blob = blob[_HDR_STRUCT.size :]
    if (zlib.crc32(stage_blob) & 0xFFFFFFFF) != plan_crc32:
        raise ValueError("graph_plan.bin CRC32 integrity mismatch")
    stages = [
        GraphStageDescriptor.unpack(stage_blob[i * 32 : (i + 1) * 32])
        for i in range(stage_desc_count)
    ]
    return {
        "magic": hex(magic),
        "version": version,
        "job_type": job_type,
        "prio_class": prio_class,
        "core1_pg_sleep": bool(core1_pg_sleep),
        "mmu_ctx_default": mmu_ctx_default,
        "num_stages": num_stages,
        "iters_or_tokens": iters_or_tokens,
        "pages_per_stage": pages_per_stage,
        "c0_table_base_va": c0_table_base_va,
        "c1_table_base_va": c1_table_base_va,
        "ext_base_pa": ext_base_pa,
        "ple_layer_stride": ple_layer_stride,
        "ple_row_bytes": ple_row_bytes,
        "l1_sram_offset": l1_sram_offset,
        "stages": stages,
    }


def encode_umq_sqe_from_graph_plan(
    plan_blob: bytes,
    *,
    job_tag: int = 1,
    mmu_ctx: int | None = None,
    initial_token_id: int = 0,
) -> bytes:
    """Pack a 64-byte Lock-Free User-Mode SQE (`opennpu_umq_sqe_t`) from `graph_plan.bin`."""
    parsed = parse_autonomous_graph_plan_bytes(plan_blob)
    ctx = (int(parsed["mmu_ctx_default"]) if mmu_ctx is None else mmu_ctx) & 0x3
    ext_pa = int(parsed["ext_base_pa"]) & 0xFFFFFFFFFF
    l1_off = int(parsed["l1_sram_offset"]) & 0x00FFFFFF
    w = [0] * 16
    w[0] = (
        (int(parsed["job_type"]) & 0xFF)
        | ((int(parsed["prio_class"]) & 0xFF) << 8)
        | ((job_tag & 0xFFFF) << 16)
    )
    w[1] = (
        ctx
        | ((int(parsed["num_stages"]) & 0xFF) << 8)
        | ((int(parsed["iters_or_tokens"]) & 0xFFFF) << 16)
    )
    w[2] = int(parsed["c0_table_base_va"]) & 0xFFFFFFFF
    w[3] = int(parsed["c1_table_base_va"]) & 0xFFFFFFFF
    w[4] = ext_pa & 0xFFFFFFFF
    w[5] = ((ext_pa >> 32) & 0xFF) | (l1_off << 8)
    w[6] = int(parsed["ple_layer_stride"]) & 0xFFFFFFFF
    w[7] = (int(parsed["pages_per_stage"]) & 0xFFFF) | ((int(parsed["ple_row_bytes"]) & 0xFFFF) << 16)
    w[8] = initial_token_id & 0xFFFFFFFF
    return _SQE_STRUCT.pack(*w)


def encode_pano_umq_sqe(
    *,
    job_tag: int = 1,
    prio_class: int = PRIO_VISION_RT,
    mmu_ctx: int = 0,
    pano_cfg16: int,
    num_vision_stages: int = 1,
    num_views: int = 1,
    src_nv12_ddr_pa: int,
    src_w: int,
    src_h: int,
    dst_onchip_sram: int = 0,
    dst_nv12_ddr_pa: int = 0,
    dst_w: int,
    dst_h: int,
    imu_quat_wxyz_q14: tuple[int, int, int, int] = (16384, 0, 0, 0),
    c0_base_va: int = 0x00001000,
    c1_base_va: int = 0x00101000,
    pages_per_stage: int = 1,
    sphere_dist_q14: int = 8192,
    calib_or_mesh_ddr_pa: int = 0,
    dst_nv12_pitch: int = 0,
    src_nv12_pitch: int = 0,
    route_override: int = 0,
) -> bytes:
    """Pack a 64-byte Lock-Free User-Mode Panoramic Vision SQE (`OPENNPU_JOB_PANO_VISION = 4`).

    Matches `opennpu_umq_build_pano_vision_sqe` + `opennpu_umq_set_pano_calib_ext` in
    `runtime/hal/opennpu_umq.c` and `rtl/control/opennpu_rv32imc_sched_uc.sv` byte-for-byte.
    """
    qw, qx, qy, qz = (int(v) & 0xFFFF for v in imu_quat_wxyz_q14)
    src_pa = src_nv12_ddr_pa & 0xFFFFFFFFFF
    dst_pa = dst_nv12_ddr_pa & 0xFFFFFFFFFF
    cal_pa = calib_or_mesh_ddr_pa & 0xFFFFFFFFFF
    w = [0] * 16
    w[0] = (JOB_PANO_VISION & 0xFF) | ((prio_class & 0xFF) << 8) | ((job_tag & 0xFFFF) << 16)
    w[1] = (mmu_ctx & 0x3) | ((num_vision_stages & 0xFF) << 8) | ((pano_cfg16 & 0xFFFF) << 16)
    w[2] = c0_base_va & 0xFFFFFFFF
    w[3] = c1_base_va & 0xFFFFFFFF
    w[4] = src_pa & 0xFFFFFFFF
    w[5] = ((src_pa >> 32) & 0xFF) | ((dst_onchip_sram & 0x00FFFFFF) << 8)
    w[6] = (dst_w & 0xFFFF) | ((dst_h & 0xFFFF) << 16)
    w[7] = (pages_per_stage & 0xFFFF) | ((num_views & 0xF) << 16)
    w[8] = dst_pa & 0xFFFFFFFF
    w[9] = ((dst_pa >> 32) & 0xFF) | ((src_w & 0xFFFF) << 8)
    w[10] = (src_h & 0xFFFF) | (qw << 16)
    w[11] = qx | (qy << 16)
    w[12] = qz | ((sphere_dist_q14 & 0xFFFF) << 16)
    w[13] = cal_pa & 0xFFFFFFFF
    w[14] = ((cal_pa >> 32) & 0xFF) | ((dst_nv12_pitch & 0xFFFF) << 8) | ((route_override & 0x3) << 24)
    w[15] = src_nv12_pitch & 0x000FFFFF
    return _SQE_STRUCT.pack(*w)


def decode_pano_umq_sqe(sqe_bytes: bytes) -> dict[str, int | tuple[int, int, int, int]]:
    """Decode a 64-byte Panoramic Vision SQE (`OPENNPU_JOB_PANO_VISION = 4`)."""
    if len(sqe_bytes) != 64:
        raise ValueError(f"Expected 64-byte SQE, got {len(sqe_bytes)} bytes")
    w = _SQE_STRUCT.unpack(sqe_bytes)
    def _s16(v: int) -> int:
        v &= 0xFFFF
        return v - 0x10000 if (v & 0x8000) else v

    src_pa = w[4] | ((w[5] & 0xFF) << 32)
    dst_pa = w[8] | ((w[9] & 0xFF) << 32)
    cal_pa = w[13] | ((w[14] & 0xFF) << 32)
    return {
        "job_type": w[0] & 0xFF,
        "prio_class": (w[0] >> 8) & 0xFF,
        "job_tag": (w[0] >> 16) & 0xFFFF,
        "mmu_ctx": w[1] & 0x3,
        "num_vision_stages": (w[1] >> 8) & 0xFF,
        "pano_cfg16": (w[1] >> 16) & 0xFFFF,
        "src_nv12_ddr_pa": src_pa,
        "dst_onchip_sram": (w[5] >> 8) & 0x00FFFFFF,
        "dst_w": w[6] & 0xFFFF,
        "dst_h": (w[6] >> 16) & 0xFFFF,
        "pages_per_stage": w[7] & 0xFFFF,
        "num_views": (w[7] >> 16) & 0xF,
        "dst_nv12_ddr_pa": dst_pa,
        "src_w": (w[9] >> 8) & 0xFFFF,
        "src_h": w[10] & 0xFFFF,
        "imu_quat_wxyz_q14": (_s16(w[10] >> 16), _s16(w[11]), _s16(w[11] >> 16), _s16(w[12])),
        "sphere_dist_q14": _s16(w[12] >> 16),
        "calib_or_mesh_ddr_pa": cal_pa,
        "dst_nv12_pitch": (w[14] >> 8) & 0xFFFF,
        "route_override": (w[14] >> 24) & 0x3,
        "src_nv12_pitch": w[15] & 0x000FFFFF,
    }
