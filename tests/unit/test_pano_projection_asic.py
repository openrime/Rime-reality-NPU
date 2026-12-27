# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the RR-NPU Panoramic Projection Transformer (`OP22`), Phase-Aligned RGB8 Resampling & Extensibility."""
from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest

import numpy as np

from opennpu import api, recipes
from opennpu.isa.asic_profiles import get_asic_profile
from opennpu.isa.contract import (
    OP18_GS_FLAG_WRAP_X,
    OP_DMA_PANO_PROJECT,
    PANO_LENS_EQUIDISTANT,
    PANO_LENS_ERP,
    PANO_LENS_EXT_SLOT,
    PANO_LENS_MEI,
    PANO_LENS_OMNI_RADTAN_PRO,
    PANO_LENS_PINHOLE_RADTAN,
    PANO_ONCHIP_NORM_INT8,
    PANO_ONCHIP_NORM_Q88,
    PANO_ONCHIP_RGB8,
    PANO_SRC_NV12_BT601,
    PANO_SRC_NV12_BT709,
    PANO_TGT_COARSE_MESH,
    PANO_TGT_ERP,
    PANO_TGT_PINHOLE,
    PANO_TGT_UNIFIED_SPHERE,
    decode_op18_dma_gridsample,
    decode_op22_dma_pano_project,
    encode_cmdq_descriptor_128b,
    encode_op18_dma_gridsample,
    encode_op19_dma_unfold3x3,
    encode_op22_dma_pano_project,
    pack_pano_cfg16,
)
from opennpu.isa.graph_plan import (
    JOB_PANO_VISION,
    PRIO_VISION_RT,
    decode_pano_umq_sqe,
    encode_pano_umq_sqe,
)
from opennpu.lowering.panoramic_asic import (
    build_jepa360_panoramic_erp_schedule,
    build_pano_post_silicon_bringup_plan,
    build_pano_surround_6view_schedule,
    compute_pano_macro_tile_rgb8_crc32,
    conv3x3_circular_wrap_x,
    evaluate_coarse_mesh_16x16,
    generate_target_rays,
    lower_custom_lens_to_coarse_mesh_16x16,
    nv12_to_phase_aligned_rgb8_plane,
    pack_pano_calibration_blob,
    project_rays_through_lens,
    quat_float_to_q14,
    register_custom_lens_model,
    rgb8_to_nv12,
    sample_rgb8_bilinear_q16,
    simulate_naive_unaligned_nv12_warp,
    simulate_pano_projection_pipeline,
)
from opennpu.verifier.symmem import FormalVerificationError, verify_binary_program


def _build_single_op22_image(
    *,
    hw_profile: str = "asic_n12_700m",
    flags: int,
    args12: tuple[int, ...],
    rg: int = 0,
    wg: int = 0,
    out_off: int = 0x20000,
    out_bytes: int = 6144,
    img_bytes: int = 0x40000,
) -> tuple[bytes, dict]:
    img = bytearray(img_bytes)
    table_off = 0x1000
    cmd_off = 0x2000
    struct.pack_into("<4I", img, table_off, 0x4E315047, 2, cmd_off, 1)
    struct.pack_into("<4H", img, table_off + 16, 0, 0, 1, 0)
    ctl = (2 << 56) | ((rg & 0xF) << 48) | ((wg & 0xF) << 52)
    struct.pack_into("<QII12I", img, cmd_off, ctl, OP_DMA_PANO_PROJECT, flags, *args12)
    task = {
        "hw_profile": hw_profile,
        "table": table_off,
        "pages": 1,
        "records": 1,
        "output": out_off,
        "output_bytes": out_bytes,
    }
    return bytes(img), task


class PanoramicProjectionAsicTests(unittest.TestCase):
    def test_profiles_op18_wrapx_and_op22_isa_contract(self) -> None:
        for prof_name in ("asic_1x256", "asic_n12_700m", "asic_n6_1ghz", "rrnpu_n12_700m", "rrnpu_n6_1ghz"):
            self.assertTrue(get_asic_profile(prof_name).has_pano_projector)

        p18 = encode_op18_dma_gridsample(
            dst_group="X0",
            feat_base_byte=0x1000,
            grid_base_byte=0x2000,
            dst_sram_byte=0x0100,
            in_h=32,
            in_w=64,
            num_queries=128,
            feat_row_pitch=1024,
            wrap_x=True,
        )
        self.assertTrue(decode_op18_dma_gridsample(p18)["wrap_x"])

        p19 = encode_op19_dma_unfold3x3(
            dst_group="X1",
            feat_base_byte=0x4000,
            dst_sram_byte=0x0200,
            in_h=16,
            in_w=32,
            feat_row_pitch=512,
            clamp_border=True,
            wrap_x=True,
        )
        self.assertTrue(bool(p19[1] & OP18_GS_FLAG_WRAP_X))

        # Verify all hardened lens models (excluding DoubleSphere slot 2 unless lowered to COARSE_MESH)
        quat_q14 = quat_float_to_q14((0.98, 0.05, -0.10, 0.15))
        for lens in (
            PANO_LENS_ERP,
            PANO_LENS_EQUIDISTANT,
            PANO_LENS_MEI,
            PANO_LENS_PINHOLE_RADTAN,
            PANO_LENS_OMNI_RADTAN_PRO,
        ):
            p22 = encode_op22_dma_pano_project(
                dst_group="X0",
                src_nv12_base_byte=0x4000,
                dst_sram_byte=0x0200,
                dst_nv12_ddr_byte=0x18000,
                src_h=128,
                src_w=256,
                dst_h=64,
                dst_w=64,
                src_row_pitch=256,
                target_model=PANO_TGT_PINHOLE,
                lens_model=lens,
                src_fmt=PANO_SRC_NV12_BT709,
                onchip_fmt=PANO_ONCHIP_NORM_Q88,
                write_onchip=True,
                write_ddr_nv12=True,
                num_views=6,
                mcast_both=True,
                imu_quat_wxyz_q14=quat_q14,
            )
            dec = decode_op22_dma_pano_project(p22)
            self.assertEqual(dec["lens_model"], lens)
            self.assertEqual(dec["num_views"], 6)
            self.assertEqual(dec["imu_quat_wxyz_q14"], quat_q14)

        # Reject non-NV12 external format & unlowered DoubleSphere slot 2
        with self.assertRaises(ValueError):
            pack_pano_cfg16(src_fmt=2)
        with self.assertRaises(ValueError):
            pack_pano_cfg16(target_model=PANO_TGT_ERP, lens_model=PANO_LENS_EXT_SLOT)

        pkt = encode_cmdq_descriptor_128b("DISPATCH_PANO_DMA", pages=18, iter_count=2, tag=0x6041)
        self.assertEqual(len(pkt), 16)
        w0, _, w2, w3 = struct.unpack("<4I", pkt)
        self.assertEqual(((w0 >> 18) & 0x3FFF) | ((w2 & 0x3) << 14), 18)
        self.assertEqual((w3 >> 16) & 0xFFFF, 2)

        # Verify 18x2 tightly packed NV12 & high-res 4096x2048 coordinates + 64B/128B calibration packer
        p18x2 = encode_op22_dma_pano_project(
            dst_group="X0",
            src_nv12_base_byte=0x4000,
            dst_sram_byte=0x0200,
            dst_nv12_ddr_byte=0x20000,
            src_h=2048,
            src_w=4096,
            dst_h=2,
            dst_w=18,
            src_row_pitch=4096,
            target_model=PANO_TGT_ERP,
            lens_model=PANO_LENS_ERP,
            onchip_fmt=PANO_ONCHIP_NORM_Q88,
            write_onchip=True,
            write_ddr_nv12=True,
        )
        dec18 = decode_op22_dma_pano_project(p18x2)
        self.assertEqual((dec18["dst_w"], dec18["dst_h"]), (18, 2))
        # 18 px * 8 B/px = 144 -> 32B-aligned raster row pitch = 160 B -> 2 rows = 320 B
        self.assertEqual(dec18["onchip_out_bytes"], 320)
        # Exact definitely-written NV12 byte count = 54 B vs 16B-aligned allocation footprint = 64 B!
        self.assertEqual(dec18["nv12_ddr_out_bytes"], 54)
        self.assertEqual(dec18["nv12_ddr_alloc_bytes"], 64)

        cal1 = pack_pano_calibration_blob(
            {"fx": 320.0, "fy": 320.0, "cx": 639.5, "cy": 359.5, "xi": 0.85, "k1": -0.05},
            sphere_dist=0.0,
        )
        cal2 = pack_pano_calibration_blob({"fx": 320.0}, {"fx": 318.0, "cx": 1919.5}, fov_deg=110.0)
        self.assertEqual(len(cal1), 64)
        self.assertEqual(len(cal2), 128)
        # Verify explicit w15[16] presence bit for UnifiedSphere dewarp xi = 0.0
        cal1_words = struct.unpack("<14i2I", cal1)
        self.assertEqual(cal1_words[15], 0x00010000)

        # High-resolution 4096x2048 forward ray coordinate check
        fwd_ray = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float64)
        u4k, v4k = project_rays_through_lens(fwd_ray, lens_model=PANO_LENS_ERP, src_h=2048, src_w=4096)
        self.assertAlmostEqual(float(u4k[0, 0]), 2047.5, places=4)
        self.assertAlmostEqual(float(v4k[0, 0]), 1023.5, places=4)

        # 4-sample 2x2 UV box average check (left col U=0, right col U=200 => average 100)
        rgb_2x2 = np.zeros((2, 2, 3), dtype=np.uint8)
        rgb_2x2[:, 0, :] = [220, 40, 20]   # low Cb
        rgb_2x2[:, 1, :] = [20, 40, 220]   # high Cb
        _, uv_box = rgb8_to_nv12(rgb_2x2, subsample_mode="box2x2")
        _, uv_left = rgb8_to_nv12(np.repeat(rgb_2x2[:, 0:1, :], 2, axis=1), subsample_mode="box2x2")
        _, uv_right = rgb8_to_nv12(np.repeat(rgb_2x2[:, 1:2, :], 2, axis=1), subsample_mode="box2x2")
        expected_u = (int(uv_left[0, 0]) + int(uv_right[0, 0]) + 1) // 2
        self.assertLessEqual(abs(int(uv_box[0, 0]) - expected_u), 1)

    def test_symmem_formal_verifier_op22_positive_and_negative_guards(self) -> None:
        # 1. Positive: Standalone Post-Silicon Bring-Up / Display Engine NV12 DDR Writeback (0 PE/VPU stages)
        bringup = build_pano_post_silicon_bringup_plan(src_h=64, src_w=128, dst_h=64, dst_w=128)
        self.assertTrue(bringup["symmem_report"]["passed"])
        self.assertTrue(bringup["symmem_report"]["output_ddr_100pct_written"])
        self.assertEqual(bringup["symmem_report"]["op_histogram"]["op22_pano"], 1)

        # 2. Reject OP22 under legacy `opennpu_v1` profile
        with self.assertRaises(FormalVerificationError) as ctx_leg:
            verify_binary_program(bringup["image_bytes"], {**bringup["task"], "hw_profile": "opennpu_v1"})
        self.assertEqual(ctx_leg.exception.code, "ILLEGAL_DMA_OPCODE")

        # 3. Reject forged non-NV12 external input format (`sfmt = 3`) in raw Wire-ABI binary!
        bad_cfg_sfmt = (0) | (1 << 3) | (3 << 6) | (1 << 14)
        img_sfmt, task_sfmt = _build_single_op22_image(
            flags=(bad_cfg_sfmt << 2) | (1 << 18),
            args12=(0x4000, 0, 0x20000, (64 << 16) | 64, (64 << 16) | 64, 64, 0, 16384, 0, 0, 0, 0),
        )
        with self.assertRaises(FormalVerificationError) as ctx_sfmt:
            verify_binary_program(img_sfmt, task_sfmt)
        self.assertEqual(ctx_sfmt.exception.code, "ILLEGAL_PANO_SRC_FMT")

        # 4. Reject forged unlowered DoubleSphere (`lens=2`, `target=0 != COARSE_MESH`)
        bad_cfg_ds = (0) | (2 << 3) | (0 << 6) | (1 << 14)
        img_ds, task_ds = _build_single_op22_image(
            flags=(bad_cfg_ds << 2) | (1 << 18),
            args12=(0x4000, 0, 0x20000, (64 << 16) | 64, (64 << 16) | 64, 64, 0, 16384, 0, 0, 0, 0),
        )
        with self.assertRaises(FormalVerificationError) as ctx_ds:
            verify_binary_program(img_ds, task_ds)
        self.assertEqual(ctx_ds.exception.code, "UNLOWERED_PANO_EXT_LENS")

        # 5. Reject NV12 DDR source/destination overlap (`PANO_DDR_ALIAS`)
        ok_cfg = pack_pano_cfg16(write_onchip=False, write_ddr_nv12=True)
        img_alias, task_alias = _build_single_op22_image(
            flags=(ok_cfg << 2) | (1 << 18),
            args12=(0x4000, 0, 0x4800, (64 << 16) | 64, (64 << 16) | 64, 64, 0, 16384, 0, 0, 0, 0),
            out_off=0x4800,
        )
        with self.assertRaises(FormalVerificationError) as ctx_al:
            verify_binary_program(img_alias, task_alias)
        self.assertEqual(ctx_al.exception.code, "PANO_DDR_ALIAS")

        # 6. Accept DoubleSphere when lowered to `PANO_TGT_COARSE_MESH (3)` with 2048B mesh LUT!
        p_mesh = encode_op22_dma_pano_project(
            dst_group="W0",
            src_nv12_base_byte=0x4000,
            dst_sram_byte=0,
            dst_nv12_ddr_byte=0x20000,
            src_h=64,
            src_w=64,
            dst_h=64,
            dst_w=64,
            src_row_pitch=64,
            target_model=PANO_TGT_COARSE_MESH,
            lens_model=PANO_LENS_EXT_SLOT,
            write_onchip=False,
            write_ddr_nv12=True,
            calib_or_mesh_ddr_byte=0x10000,
        )
        img_m, task_m = _build_single_op22_image(
            flags=p_mesh[1],
            args12=p_mesh[2:],
            out_off=0x20000,
            out_bytes=6144,
        )
        rep_m = verify_binary_program(img_m, task_m)
        self.assertTrue(rep_m["passed"])

        # 7. Exact NV12 `must_writes` byte granularity on non-16B-aligned `18x2` (`54` B exact, NOT rounded to `64` B!)
        p_18x2_ddr = encode_op22_dma_pano_project(
            dst_group="W0",
            src_nv12_base_byte=0x4000,
            dst_sram_byte=0,
            dst_nv12_ddr_byte=0x20000,
            src_h=4,
            src_w=36,
            dst_h=2,
            dst_w=18,
            src_row_pitch=48,
            write_onchip=False,
            write_ddr_nv12=True,
        )
        img_54, task_54 = _build_single_op22_image(
            flags=p_18x2_ddr[1],
            args12=p_18x2_ddr[2:],
            out_off=0x20000,
            out_bytes=54,
        )
        rep_54 = verify_binary_program(img_54, task_54)
        self.assertTrue(rep_54["passed"])
        self.assertTrue(rep_54["output_ddr_100pct_written"])

        _, task_64 = _build_single_op22_image(
            flags=p_18x2_ddr[1],
            args12=p_18x2_ddr[2:],
            out_off=0x20000,
            out_bytes=64,
        )
        with self.assertRaises(FormalVerificationError) as ctx_64:
            verify_binary_program(img_54, task_64)
        self.assertEqual(ctx_64.exception.code, "UNWRITTEN_OUTPUT_DDR")

        # 8. Standalone `UnifiedSphere` `dewarp` (`xi = 0.0`, `fov = 95 deg`) bring-up plan certification
        #    and exact parameter parity between Wire-ABI `image_bytes` and `umq_bringup_sqe_64b_hex`!
        bringup_dewarp = build_pano_post_silicon_bringup_plan(
            src_h=64,
            src_w=128,
            dst_h=2,
            dst_w=18,
            target_model=PANO_TGT_UNIFIED_SPHERE,
            lens_model=PANO_LENS_EQUIDISTANT,
            unified_preset="dewarp",
        )
        self.assertEqual(bringup_dewarp["nv12_out_bytes"], 54)
        self.assertEqual(bringup_dewarp["nv12_output_ddr_bytes"], 54)
        self.assertEqual(bringup_dewarp["nv12_alloc_bytes"], 64)
        self.assertEqual(bringup_dewarp["sphere_dist_q14"], 0)
        self.assertAlmostEqual(bringup_dewarp["fov_deg"], 95.0, places=4)
        self.assertTrue(bringup_dewarp["symmem_report"]["output_ddr_100pct_written"])

        wire_op22 = struct.unpack_from("<14I", bringup_dewarp["image_bytes"], 0x2008)
        dec_wire = decode_op22_dma_pano_project(wire_op22)
        dec_sqe = decode_pano_umq_sqe(bytes.fromhex(bringup_dewarp["umq_bringup_sqe_64b_hex"]))
        self.assertEqual(dec_wire["sphere_dist_q14"], 0)
        self.assertTrue(dec_wire["sphere_dist_present"])
        self.assertEqual(dec_sqe["sphere_dist_q14"], 0)
        self.assertEqual(dec_wire["calib_or_mesh_ddr_byte"], bringup_dewarp["calib_ddr_byte"])
        self.assertEqual(dec_sqe["calib_or_mesh_ddr_pa"], bringup_dewarp["calib_ddr_byte"])
        cal_w14, cal_w15 = struct.unpack_from("<ii", bringup_dewarp["image_bytes"], bringup_dewarp["calib_ddr_byte"] + 56)
        self.assertEqual(cal_w14, bringup_dewarp["fov_tan_half_q14"])
        self.assertEqual(cal_w15 & 0x1FFFF, 0x00010000)

        # 9. Reject per-eye calibration `eye_src_offset_byte` causing `DDR_OOB` or `PANO_DDR_ALIAS`!
        p_cal_chk = encode_op22_dma_pano_project(
            dst_group="W0",
            src_nv12_base_byte=0x4000,
            dst_sram_byte=0,
            dst_nv12_ddr_byte=0x20000,
            src_h=64,
            src_w=64,
            dst_h=64,
            dst_w=64,
            src_row_pitch=64,
            calib_or_mesh_ddr_byte=0x3000,
            target_model=PANO_TGT_PINHOLE,
            lens_model=PANO_LENS_PINHOLE_RADTAN,
            write_onchip=False,
            write_ddr_nv12=True,
        )
        raw_oob, task_oob = _build_single_op22_image(flags=p_cal_chk[1], args12=p_cal_chk[2:], out_off=0x20000, out_bytes=6144)
        img_cal_oob = bytearray(raw_oob)
        img_cal_oob[0x3000 : 0x3040] = pack_pano_calibration_blob({"fx": 32.0, "eye_src_offset_byte": 0x80000000})
        with self.assertRaises(FormalVerificationError) as ctx_coob:
            verify_binary_program(bytes(img_cal_oob), task_oob)
        self.assertEqual(ctx_coob.exception.code, "DDR_OOB")

        img_cal_alias = bytearray(raw_oob)
        img_cal_alias[0x3000 : 0x3040] = pack_pano_calibration_blob({"fx": 32.0, "eye_src_offset_byte": 0x1C000})
        with self.assertRaises(FormalVerificationError) as ctx_calias:
            verify_binary_program(bytes(img_cal_alias), task_oob)
        self.assertEqual(ctx_calias.exception.code, "PANO_DDR_ALIAS")

    def test_rgb8_to_nv12_and_phase_aligned_rgb8_resampling_eliminates_chroma_shift(self) -> None:
        # Static RGB8 panorama -> rgb8_to_nv12 -> Phase-Aligned RGB8 internal resampling vs Naive NV12 warp
        h, w = 64, 128
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        chk = (((xx + yy) // 2) % 2).astype(np.uint8)
        rgb_static = np.stack([
            np.where(chk == 1, 240, 25),
            np.where(((xx // 2) % 2) == 1, 215, 40),
            np.where(chk == 1, 30, 235),
        ], axis=-1).astype(np.uint8)

        for bt709 in (False, True):
            y_nv12, uv_nv12 = rgb8_to_nv12(rgb_static, bt709=bt709, wrap_x=True)
            self.assertEqual(y_nv12.shape, (h, w))
            self.assertEqual(uv_nv12.shape, (h // 2, w))

            u_grid = (xx.astype(np.float64) + 0.7 + 1.2 * np.cos(2.0 * np.pi * yy / h)) % w
            v_grid = np.clip(yy.astype(np.float64) + 0.4, 0.0, h - 1.0)

            ref_rgb = sample_rgb8_bilinear_q16(rgb_static, u_grid, v_grid, wrap_x=True)
            aligned_src = nv12_to_phase_aligned_rgb8_plane(y_nv12, uv_nv12, bt709=bt709, wrap_x=True)
            phase_aligned_out = sample_rgb8_bilinear_q16(aligned_src, u_grid, v_grid, wrap_x=True)
            naive_nv12_out = simulate_naive_unaligned_nv12_warp(
                y_nv12, uv_nv12, u_grid, v_grid, bt709=bt709, wrap_x=True
            )

            mse_aligned = float(np.mean((ref_rgb.astype(np.float64) - phase_aligned_out.astype(np.float64)) ** 2))
            mse_naive = float(np.mean((ref_rgb.astype(np.float64) - naive_nv12_out.astype(np.float64)) ** 2))
            psnr_aligned = 10.0 * np.log10((255.0 ** 2) / max(mse_aligned, 1e-9))
            psnr_naive = 10.0 * np.log10((255.0 ** 2) / max(mse_naive, 1e-9))
            self.assertGreater(psnr_aligned - psnr_naive, 3.5)

    def test_all_projection_modes_dual_branch_nv12_writeback_and_extensibility(self) -> None:
        yy, xx = np.meshgrid(np.arange(64), np.arange(128), indexing="ij")
        rgb_src = np.stack([
            ((xx * 255) // 127).astype(np.uint8),
            ((yy * 255) // 63).astype(np.uint8),
            128 * np.ones_like(xx, dtype=np.uint8),
        ], axis=-1)
        y_in, uv_in = rgb8_to_nv12(rgb_src, bt709=True, wrap_x=True)

        # 1. Dual-eye 13-param OmniRadtanPro -> ERP + INT8 Normalized L2 + NV12 DDR Display Writeback
        res_erp = simulate_pano_projection_pipeline(
            y_in,
            uv_in,
            dst_h=32,
            dst_w=64,
            target_model=PANO_TGT_ERP,
            lens_model=PANO_LENS_OMNI_RADTAN_PRO,
            src_fmt=PANO_SRC_NV12_BT709,
            onchip_fmt=PANO_ONCHIP_NORM_INT8,
            dual_eye=True,
            wrap_x=True,
            write_onchip=True,
            write_ddr_nv12=True,
        )
        self.assertEqual(res_erp["phase_aligned_rgb8_views"].shape, (1, 32, 64, 3))
        self.assertEqual(res_erp["onchip_tensor"].shape, (1, 3, 32, 64))
        self.assertEqual(res_erp["onchip_tensor"].dtype, np.int8)
        self.assertEqual(len(res_erp["ddr_nv12_bytes"]), (32 * 64 * 3) // 2)
        self.assertIsInstance(res_erp["out_crc32_sig"], int)

        # 2. All 4 UnifiedSphere presets (`dewarp`, `wide`, `ultrawide`, `little_planet`)
        for preset in ("dewarp", "wide", "ultrawide", "little_planet"):
            res_us = simulate_pano_projection_pipeline(
                y_in,
                uv_in,
                dst_h=32,
                dst_w=32,
                target_model=PANO_TGT_UNIFIED_SPHERE,
                lens_model=PANO_LENS_EQUIDISTANT,
                src_fmt=PANO_SRC_NV12_BT601,
                onchip_fmt=PANO_ONCHIP_NORM_Q88,
                unified_preset=preset,
            )
            self.assertEqual(res_us["phase_aligned_rgb8_views"].shape, (1, 32, 32, 3))

        # 3. Custom lens plugin registration & DoubleSphere 16x16 Coarse Control-Mesh execution
        register_custom_lens_model(
            "custom_stereographic_test",
            lambda rays, sh, sw, p: (
                0.3 * sw * (rays[..., 0] / np.maximum(0.1, 1.0 + rays[..., 2])) + sw * 0.5,
                0.3 * sh * (-rays[..., 1] / np.maximum(0.1, 1.0 + rays[..., 2])) + sh * 0.5,
            ),
        )
        for plugin in ("double_sphere", "custom_stereographic_test"):
            mesh_blob, _ = lower_custom_lens_to_coarse_mesh_16x16(plugin, src_h=64, src_w=128)
            self.assertEqual(len(mesh_blob), 2048)
            u_m, v_m = evaluate_coarse_mesh_16x16(mesh_blob, dst_h=32, dst_w=32)
            self.assertEqual(u_m.shape, (32, 32))
            self.assertEqual(v_m.shape, (32, 32))
            res_cm = simulate_pano_projection_pipeline(
                y_in,
                uv_in,
                dst_h=32,
                dst_w=32,
                target_model=PANO_TGT_COARSE_MESH,
                lens_model=PANO_LENS_EXT_SLOT,
                coarse_mesh_bytes=mesh_blob,
            )
            self.assertEqual(res_cm["phase_aligned_rgb8_views"].shape, (1, 32, 32, 3))

        # 4. Circular horizontal Wrap-X 3x3 convolution seam equivariance
        rng = np.random.default_rng(99)
        feat = rng.standard_normal((1, 4, 12, 24), dtype=np.float32)
        ker = rng.standard_normal((4, 4, 3, 3), dtype=np.float32)
        out0 = conv3x3_circular_wrap_x(feat, ker)
        out_shift = conv3x3_circular_wrap_x(np.roll(feat, 7, axis=3), ker)
        np.testing.assert_allclose(np.roll(out0, 7, axis=3), out_shift, rtol=1e-5, atol=1e-5)

    def test_panoramic_schedules_umq_sqe_and_model_zoo_recipes(self) -> None:
        jplan = build_jepa360_panoramic_erp_schedule()
        self.assertTrue(jplan.l2_fits_without_ddr_spill)
        self.assertEqual(jplan.l2_erp_rgb8_bytes, 524_288)
        self.assertEqual(len(bytes.fromhex(jplan.umq_pano_sqe_64b_hex)), 64)
        w = struct.unpack("<16I", bytes.fromhex(jplan.umq_pano_sqe_64b_hex))
        self.assertEqual(w[0] & 0xFF, JOB_PANO_VISION)
        self.assertEqual((w[0] >> 8) & 0xFF, PRIO_VISION_RT)

        pplan = build_pano_surround_6view_schedule()
        dec_pplan = decode_op22_dma_pano_project(tuple(pplan.op22_pano_payload))
        self.assertEqual((dec_pplan["dst_h"], dec_pplan["dst_w"]), pplan.view_hw)
        self.assertEqual(pplan.l2_all_views_rgb8_bytes, 3_538_944)
        self.assertTrue(pplan.l2_fits_without_ddr_spill)
        self.assertLessEqual(pplan.precision_contract["bf16_ratio"], 0.10)

        pplan_8v = build_pano_surround_6view_schedule(num_views=8)
        self.assertEqual(pplan_8v.l2_all_views_rgb8_bytes, 4_718_592)
        self.assertFalse(pplan_8v.l2_fits_without_ddr_spill)

        sqe = encode_pano_umq_sqe(
            job_tag=0x55AA,
            pano_cfg16=jplan.pano_cfg16,
            num_vision_stages=0,
            src_nv12_ddr_pa=0x10_0000_0000,
            src_w=2560,
            src_h=1280,
            dst_nv12_ddr_pa=0x20_0000_0000,
            dst_w=512,
            dst_h=256,
        )
        self.assertEqual(len(sqe), 64)

        for rec in ("jepa360_vits16_erp", "vggt_pano_6view"):
            self.assertIn(rec, recipes.names())
            dry = api.compile_model(recipe=rec, hw_profile="rrnpu_n12_700m", dry_run=True)
            self.assertEqual(dry["target_asic_profile"]["total_macs"], 2048)
            self.assertIn("asic_schedule_template", dry)
            if importlib.util.find_spec("onnx") is not None:
                with tempfile.TemporaryDirectory() as td:
                    tiny_req = recipes.build(rec, tiny=True, work_dir=td)
                    self.assertTrue(tiny_req["onnx"].endswith("_fragment.onnx"))

    def test_vertical_chroma_phase_wide_fov_aspect_affine_mesh_and_exact_crc32(self) -> None:
        # 1. Exact vertical `[3, 1]/4` chroma phase reconstruction + cross-stack `0x2D8C54C2` CRC-32!
        y_8x8 = np.full((8, 8), 128, dtype=np.uint8)
        uv_4x8 = np.empty((4, 8), dtype=np.uint8)
        uv_4x8[:, 1::2] = 128
        uv_4x8[0, 0::2] = 112
        uv_4x8[1, 0::2] = 144
        uv_4x8[2, 0::2] = 144
        uv_4x8[3, 0::2] = 112

        aligned_8x8 = nv12_to_phase_aligned_rgb8_plane(y_8x8, uv_4x8, bt709=False, wrap_x=False)
        # Row y=2 sits between cy=1 (U=144, weight 3/4) and cy=0 (U=112, weight 1/4) -> U_al=136 -> B=147!
        self.assertEqual(tuple(int(v) for v in aligned_8x8[:4, 0, 2]), (98, 114, 147, 163))
        self.assertEqual(compute_pano_macro_tile_rgb8_crc32(aligned_8x8[None, ...]), 0x2D8C54C2)

        node_lut = [-128, 9, 145, 282, 418, 555, 691, 828, 964, 1101, 1237, 1374, 1510, 1647, 1783, 1920]
        mesh_8x8 = bytearray(2048)
        for my_i in range(16):
            for mx_i in range(16):
                struct.pack_into("<2i", mesh_8x8, (my_i * 16 + mx_i) * 8, node_lut[mx_i], node_lut[my_i])
        sim_8x8 = simulate_pano_projection_pipeline(
            y_8x8,
            uv_4x8,
            dst_h=8,
            dst_w=8,
            target_model=PANO_TGT_COARSE_MESH,
            lens_model=PANO_LENS_EXT_SLOT,
            src_fmt=PANO_SRC_NV12_BT601,
            onchip_fmt=PANO_ONCHIP_RGB8,
            coarse_mesh_bytes=bytes(mesh_8x8),
        )
        self.assertEqual(sim_8x8["out_crc32_sig"], 0x2D8C54C2)
        self.assertEqual(tuple(int(v) for v in sim_8x8["phase_aligned_rgb8_views"][0, :4, 0, 2]), (98, 114, 147, 163))

        # 2. Registered zero-distortion affine pinhole (`640x640` and non-square `640x320`, 90 deg FOV)
        register_custom_lens_model(
            "zero_dist_pinhole_test",
            lambda rays, sh, sw, p: (
                float(p.get("fx", sw * 0.5)) * (rays[..., 0] / np.maximum(1e-6, rays[..., 2])) + (sw - 1.0) * 0.5,
                float(p.get("fy", sh * 0.5)) * (-rays[..., 1] / np.maximum(1e-6, rays[..., 2])) + (sh - 1.0) * 0.5,
            ),
        )
        mesh_640, _ = lower_custom_lens_to_coarse_mesh_16x16(
            "zero_dist_pinhole_test",
            src_h=640,
            src_w=640,
            dst_h=640,
            dst_w=640,
            fov_deg=90.0,
            lens_params={"fx": 320.0, "fy": 320.0},
        )
        u_640, v_640 = evaluate_coarse_mesh_16x16(mesh_640, dst_h=640, dst_w=640)
        self.assertAlmostEqual(float(u_640[0, 0]), 0.0, delta=0.01)
        self.assertAlmostEqual(float(u_640[0, 639]), 639.0, delta=0.01)
        self.assertAlmostEqual(float(v_640[0, 0]), 0.0, delta=0.01)
        self.assertAlmostEqual(float(v_640[639, 0]), 639.0, delta=0.01)

        mesh_nsq, _ = lower_custom_lens_to_coarse_mesh_16x16(
            "zero_dist_pinhole_test",
            src_h=320,
            src_w=640,
            dst_h=320,
            dst_w=640,
            fov_deg=90.0,
            lens_params={"fx": 160.0, "fy": 160.0},
        )
        u_nsq, v_nsq = evaluate_coarse_mesh_16x16(mesh_nsq, dst_h=320, dst_w=640)
        self.assertAlmostEqual(float(u_nsq[0, 0]), 0.0, delta=0.01)
        self.assertAlmostEqual(float(u_nsq[0, 639]), 639.0, delta=0.01)
        self.assertAlmostEqual(float(v_nsq[319, 0]), 319.0, delta=0.01)

        # 3. Non-square `384x128` (3:1) and wide-FOV `150 deg` perspective rays stay monotonic (`x` never wraps negative!)
        rays_3to1 = generate_target_rays(dst_h=128, dst_w=384, target_model=PANO_TGT_PINHOLE, fov_deg=90.0)
        self.assertLess(float(rays_3to1[0, 64, 0, 0]), -0.90)
        self.assertGreater(float(rays_3to1[0, 64, 383, 0]), 0.90)
        rays_150 = generate_target_rays(dst_h=128, dst_w=128, target_model=PANO_TGT_PINHOLE, fov_deg=150.0)
        self.assertLess(float(rays_150[0, 64, 0, 0]), -0.95)
        self.assertGreater(float(rays_150[0, 64, 127, 0]), 0.95)


if __name__ == "__main__":
    unittest.main()
