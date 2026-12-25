"""Comprehensive unit tests for 12nm/6nm ASIC profiles, Perception/VLM ISA, symmem verifier, and 9 target model families."""
from __future__ import annotations

import struct
import unittest

import numpy as np

from opennpu import api, recipes
from opennpu.isa.asic_profiles import ASIC_PROFILES, estimate_roofline_latency_ms, get_asic_profile, is_asic_profile
from opennpu.isa.contract import (
    OP2_FLAG_ASIC_NATIVE_BF16,
    OP2_FLAG_ASIC_TP2_REDUCE,
    OP2_FLAG_ASIC_W8A16,
    OP_DMA_GRIDSAMPLE,
    OP_DMA_UNFOLD3X3,
    decode_op18_dma_gridsample,
    encode_asic_op2_flags,
    encode_cmdq_descriptor_128b,
    encode_op18_dma_gridsample,
    encode_op19_dma_unfold3x3,
)
from opennpu.isa.graph_plan import (
    GraphStageDescriptor,
    JOB_GEMMA_PLE_DECODE,
    JOB_RAFT_FLOW,
    JOB_STATIC_VISION,
    PRIO_VISION_RT,
    PRIO_VLM_BG,
    build_autonomous_graph_plan_bytes,
    encode_umq_sqe_from_graph_plan,
    parse_autonomous_graph_plan_bytes,
)
from opennpu.lowering.perception_vlm_asic import (
    audit_mixed_precision_contract,
    build_flash_attention_l1_schedule,
    build_gemma_vlm_decode_schedule,
    build_raft_tiled_correlation_and_gru_schedule,
    fold_conv_bn_weights,
    fold_reparam_conv_branches,
)
from opennpu.verifier.symmem import FormalVerificationError, verify_binary_program


def _build_single_page_gridsample_program(hw_profile: str) -> tuple[bytes, dict]:
    """Construct a minimal Program v2 binary image testing Engine.DMA OP18 (2D GridSample) -> OP5 DDR Store."""
    img = bytearray(0x20000)
    table_off = 0x1000
    cmd_off = 0x2000
    feat_off = 0x4000
    grid_off = 0x8000
    out_off = 0xC000
    num_queries = 16
    out_bytes = num_queries * 16

    # Page header: magic='N1PG' (0x4E315047), ver=2, prog_addr=cmd_off, n_recs=2 (0 PE, 0 COMP, 2 DMA)
    struct.pack_into("<4I", img, table_off, 0x4E315047, 2, cmd_off, 2)
    struct.pack_into("<4H", img, table_off + 16, 0, 0, 2, 0)

    # Record 0: Engine.DMA (2) OP18 (2D GridSample) writing into X0 [0 .. 256) (wg = 0b0100 = 4)
    p18 = encode_op18_dma_gridsample(
        dst_group="X0",
        feat_base_byte=feat_off,
        grid_base_byte=grid_off,
        dst_sram_byte=0,
        in_h=8,
        in_w=8,
        num_queries=num_queries,
        feat_row_pitch=128,
        clamp_border=False,
        mcast_both=True,
    )
    ctl0 = (2 << 56) | (0b0100 << 52)
    struct.pack_into("<Q14I", img, cmd_off, ctl0, *p18)

    # Record 1: Engine.DMA (2) OP5 Store reading X0 [0 .. 256) (rg = 0b0100 = 4) -> DDR out_off
    ctl1 = (2 << 56) | (0b0100 << 48)
    struct.pack_into("<Q14I", img, cmd_off + 64, ctl1, 5, 2, out_off, 0, out_bytes, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    task = {
        "hw_profile": hw_profile,
        "table": table_off,
        "pages": 1,
        "records": 2,
        "output": out_off,
        "output_bytes": out_bytes,
    }
    return bytes(img), task


class AsicPerceptionVlmTests(unittest.TestCase):
    def test_scalable_asic_profiles_1x256_to_4x1024(self) -> None:
        for name in ("asic_1x256", "asic_1x1024", "asic_n12_700m", "asic_n6_1ghz", "asic_2x1024", "asic_4x1024"):
            self.assertTrue(is_asic_profile(name))
            prof = get_asic_profile(name)
            self.assertGreater(prof.total_macs, 0)
            self.assertAlmostEqual(prof.peak_w8a16_tops, 0.5 * prof.peak_int8_tops)
            self.assertAlmostEqual(prof.peak_bf16_tops, 0.25 * prof.peak_int8_tops)

        n12 = get_asic_profile("asic_n12_700m")
        n6 = get_asic_profile("asic_n6_1ghz")
        self.assertEqual(n12.total_macs, 2048)
        self.assertEqual(n12.total_vpu_lanes, 64)
        self.assertEqual(n12.total_sram_bytes, 6 * 1024 * 1024)
        self.assertAlmostEqual(n12.peak_int8_tops, 2.8672, places=3)
        self.assertAlmostEqual(n6.peak_int8_tops, 4.0960, places=3)

        est = estimate_roofline_latency_ms(n12, total_gmacs=4.1, int8_ratio=1.0, ext_ddr_bytes=25_000_000)
        self.assertLess(est["estimated_latency_ms"], 8.0)

    def test_gridsample_op18_unfold_op19_and_symmem_profile_isolation(self) -> None:
        p18 = encode_op18_dma_gridsample(
            dst_group="X0", feat_base_byte=0x1000, grid_base_byte=0x2000, dst_sram_byte=0x0100,
            in_h=48, in_w=64, num_queries=256, feat_row_pitch=1024, mcast_both=True,
        )
        self.assertEqual(p18[0], OP_DMA_GRIDSAMPLE)
        d18 = decode_op18_dma_gridsample(p18)
        self.assertEqual((d18["in_h"], d18["in_w"], d18["num_queries"]), (48, 64, 256))
        self.assertTrue(d18["mcast_both"])

        p19 = encode_op19_dma_unfold3x3(
            dst_group="X1", feat_base_byte=0x4000, dst_sram_byte=0x0200,
            in_h=16, in_w=16, feat_row_pitch=256, clamp_border=True,
        )
        self.assertEqual(p19[0], OP_DMA_UNFOLD3X3)

        # Verify symmem accepts OP18 under ASIC profiles and strictly rejects it under legacy opennpu_v1!
        img_asic, task_asic = _build_single_page_gridsample_program("asic_n12_700m")
        rep = verify_binary_program(img_asic, task_asic)
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["output_ddr_100pct_written"])

        img_leg, task_leg = _build_single_page_gridsample_program("opennpu_v1")
        with self.assertRaises(FormalVerificationError):
            verify_binary_program(img_leg, task_leg)

    def test_op2_w8a16_bf16_tp2_flags_and_cmdq_descriptors(self) -> None:
        fl_w8a16 = encode_asic_op2_flags(0, morph_mode=1, precision="w8a16", tp2_all_reduce=True)
        self.assertTrue(bool(fl_w8a16 & OP2_FLAG_ASIC_W8A16))
        self.assertTrue(bool(fl_w8a16 & OP2_FLAG_ASIC_TP2_REDUCE))

        fl_bf16 = encode_asic_op2_flags(0, morph_mode=0, precision="bf16")
        self.assertTrue(bool(fl_bf16 & OP2_FLAG_ASIC_NATIVE_BF16))

        for kind in ("LOOP_BEGIN", "DISPATCH_CORES", "HW_BARRIER", "LOOP_END", "SET_CORE1_PG"):
            pkt = encode_cmdq_descriptor_128b(kind, iter_count=8, sleep_core1=True)
            self.assertEqual(len(pkt), 16)

    def test_reparameterization_branch_folding_numerical_equivalence(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 4, 6, 6), dtype=np.float32)
        w3_raw = rng.standard_normal((4, 4, 3, 3), dtype=np.float32)
        w3, b3 = fold_conv_bn_weights(
            w3_raw, None,
            running_mean=np.zeros(4, np.float32), running_var=np.ones(4, np.float32),
            gamma=np.full(4, 0.5, np.float32), beta=np.full(4, 0.1, np.float32), eps=0.0,
        )
        w1 = rng.standard_normal((4, 4, 1, 1), dtype=np.float32)
        b1 = rng.standard_normal(4, dtype=np.float32)
        id_sc = np.full(4, 0.25, dtype=np.float32)
        id_bi = np.full(4, -0.05, dtype=np.float32)

        wf, bf = fold_reparam_conv_branches(
            conv3x3_wb=(w3, b3), conv1x1_wb=(w1, b1), identity_bn_wb=(id_sc, id_bi)
        )
        # Check center pixel equivalence between multi-branch sum and single folded 3x3 conv
        patch = x[0, :, 1:4, 1:4]
        center = x[0, :, 2, 2]
        y_folded = np.einsum("oihw,ihw->o", wf, patch) + bf
        y_ref = (np.einsum("oihw,ihw->o", w3, patch) + b3
                 + np.einsum("oi,i->o", w1[:, :, 0, 0], center) + b1
                 + id_sc * center + id_bi)
        np.testing.assert_allclose(y_folded, y_ref, rtol=1e-5, atol=1e-5)

    def test_raft_l2_correlation_tiling_and_vggt_bf16_contract(self) -> None:
        raft_plan = build_raft_tiled_correlation_and_gru_schedule(variant="raft_small", hw_profile="asic_n12_700m")
        self.assertTrue(raft_plan.l2_fits_without_ddr_spill)
        self.assertGreater(raft_plan.full_4d_corr_fp16_bytes, 15 * 1024 * 1024)
        self.assertLessEqual(raft_plan.tiled_l2_corr_bytes, 4 * 1024 * 1024)
        self.assertEqual(raft_plan.gru_iters, 8)

        fa = build_flash_attention_l1_schedule(seq_len=576, num_heads=12, cross_view_frames=4)
        self.assertTrue(fa["fits_in_1mb_private_l1"])
        self.assertTrue(fa["kv_cached_in_4mb_shared_l2"])

        ok_audit = audit_mixed_precision_contract("vggt_mobile", int8_gmacs=24.5, w8a16_gmacs=7.0, bf16_gmacs=3.5)
        self.assertTrue(ok_audit["contract_passed"])
        with self.assertRaises(ValueError):
            audit_mixed_precision_contract("vggt_mobile", int8_gmacs=20.0, w8a16_gmacs=5.0, bf16_gmacs=10.0)

    def test_gemma_ple_and_all_nine_target_model_recipes(self) -> None:
        e2b = build_gemma_vlm_decode_schedule(variant="gemma4_e2b", hw_profile="asic_n12_700m")
        self.assertTrue(e2b["ple_async_dma_op17_enabled"])
        self.assertTrue(e2b["core1_power_gated_in_decode"])
        self.assertGreaterEqual(e2b["decode_tok_per_s"], 15.0)

        g4b = build_gemma_vlm_decode_schedule(variant="gemma4_4b", hw_profile="asic_n6_1ghz")
        self.assertFalse(g4b["ple_async_dma_op17_enabled"])
        self.assertTrue(g4b["core1_power_gated_in_decode"])

        target_recipes = (
            "resnet50",
            "raft_small",
            "raft_large",
            "mobileclip_s1",
            "mobileclip_s2",
            "zipdepth",
            "dinov3_vits16",
            "dinov3_vitb16",
            "vggt_mobile",
            "gemma_1p5b_w4",
            "gemma4_e2b_w4",
            "gemma_4b_w4",
        )
        registered = set(recipes.names())
        for rec in target_recipes:
            self.assertIn(rec, registered)
            plan = api.compile_model(recipe=rec, hw_profile="asic_n12_700m", dry_run=True)
            self.assertEqual(plan["target_asic_profile"]["total_macs"], 2048)

    def test_autonomous_graph_plan_binary_and_zero_syscall_sqe_packing(self) -> None:
        # 1. Multi-stage Vision graph_plan.bin round-trip + 64B SQE ABI verification
        stages = [
            GraphStageDescriptor(core_mask=0x3, barrier_after=1, pages=2, c0_va=0x1000, c1_va=0x2000),
            GraphStageDescriptor(core_mask=0x3, barrier_after=1, pages=2, c0_va=0x3000, c1_va=0x4000),
        ]
        blob = build_autonomous_graph_plan_bytes(
            job_type=JOB_STATIC_VISION,
            prio_class=PRIO_VISION_RT,
            num_stages=2,
            pages_per_stage=2,
            c0_table_base_va=0x1000,
            c1_table_base_va=0x2000,
            stages=stages,
        )
        self.assertEqual(len(blob), 64 + 2 * 32)
        parsed = parse_autonomous_graph_plan_bytes(blob)
        self.assertEqual(parsed["job_type"], JOB_STATIC_VISION)
        self.assertEqual(parsed["prio_class"], PRIO_VISION_RT)
        self.assertEqual(len(parsed["stages"]), 2)

        sqe = encode_umq_sqe_from_graph_plan(blob, job_tag=0x1234, mmu_ctx=2)
        self.assertEqual(len(sqe), 64)
        w = struct.unpack("<16I", sqe)
        self.assertEqual(w[0] & 0xFF, JOB_STATIC_VISION)
        self.assertEqual((w[0] >> 8) & 0xFF, PRIO_VISION_RT)
        self.assertEqual((w[0] >> 16) & 0xFFFF, 0x1234)
        self.assertEqual(w[1] & 0x3, 2)

        # 2. Verify RAFT & Gemma 4 E2B PLE plans export valid 64B zero-syscall SQEs
        raft = build_raft_tiled_correlation_and_gru_schedule(variant="raft_small")
        raft_parsed = parse_autonomous_graph_plan_bytes(raft.autonomous_graph_plan_bytes)
        self.assertEqual(raft_parsed["job_type"], JOB_RAFT_FLOW)
        self.assertEqual(len(bytes.fromhex(raft.umq_sqe_64b_hex)), 64)

        gemma = build_gemma_vlm_decode_schedule(variant="gemma4_e2b")
        self.assertEqual(gemma["autonomous_graph_plan_bytes_len"], 64)
        gemma_w = struct.unpack("<16I", bytes.fromhex(gemma["umq_sqe_64b_hex"]))
        self.assertEqual(gemma_w[0] & 0xFF, JOB_GEMMA_PLE_DECODE)
        self.assertEqual((gemma_w[0] >> 8) & 0xFF, PRIO_VLM_BG)
        self.assertEqual(gemma_w[8], 42)

    def test_scheme_a_rrnpu_dual_track_sdk_cli_and_profiles(self) -> None:
        import rrnpu
        from rrnpu.cli import parser as rrnpu_parser

        self.assertEqual(rrnpu.DEFAULT_RRNPU_N12_PROFILE, "rrnpu_n12_700m")
        self.assertEqual(rrnpu.DEFAULT_RRNPU_N6_PROFILE, "rrnpu_n6_1ghz")
        for alias in ("rrnpu_1x256", "rrnpu_1x1024", "rrnpu_2x1024", "rrnpu_n12_700m", "rrnpu_n6_1ghz", "rrnpu_4x1024"):
            self.assertTrue(rrnpu.is_asic_profile(alias))
            self.assertGreater(rrnpu.get_asic_profile(alias).total_macs, 0)

        p = rrnpu_parser()
        self.assertEqual(p.prog, "rrnpu")
        parsed = p.parse_args(["compile", "--recipe", "raft_small", "--hw-profile", "rrnpu_n12_700m", "--dry-run"])
        self.assertEqual(parsed.hw_profile, "rrnpu_n12_700m")

        img_rr, task_rr = _build_single_page_gridsample_program("rrnpu_n6_1ghz")
        rep_rr = verify_binary_program(img_rr, task_rr)
        self.assertTrue(rep_rr["passed"])


if __name__ == "__main__":
    unittest.main()
