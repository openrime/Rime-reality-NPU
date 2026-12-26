/* SPDX-License-Identifier: Apache-2.0
 *
 * Unit tests for Zero-Syscall Lock-Free User-Mode SQ/CQ Doorbell & On-Chip RV32IMC Firmware.
 */
#include "opennpu_umq.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    opennpu_umq_ring_t ring;
    assert(opennpu_umq_init(&ring, 32u, NULL, 0ULL, NULL, 0ULL, NULL, 1u, 1) == 0);

    /* 1. Multi-stage Static Vision Whole-Graph Submission (12-stage DINOv3 ViT-B/16, 1 Doorbell!) */
    opennpu_umq_sqe_t vis_sqe;
    opennpu_umq_build_vision_sqe(&vis_sqe, 0x101u, OPENNPU_PRIO_VISION_RT, 1u,
                                 12u, 0x00100000u, 0x00200000u, 2u);
    assert(opennpu_umq_enqueue_sqe(&ring, &vis_sqe, 1) == 0);
    assert(ring.doorbell_writes == 1ULL);

    opennpu_umq_cqe_t cqe;
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x101u);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_OK);
    assert(((cqe.w[0] >> 24) & 0xFFu) == 1u); /* Seg-MMU context 1 */
    assert(cqe.w[1] == 12u);                  /* All 12 stages chained on-chip! */

    /* 2. Priority Arbitration & Gemma 4 E2B PLE Multi-Token Preemption:
     *    Batch a Low-Priority 8-token Gemma 4 E2B PLE job AND a High-Priority RAFT-Small job
     *    into the SQ before ringing ONE doorbell -> High-Priority RAFT runs FIRST, and VLM yields cleanly! */
    opennpu_umq_sqe_t gemma_sqe, raft_sqe;
    opennpu_umq_build_gemma_ple_sqe(&gemma_sqe, 0x202u, 2u, 32u, 8u,
                                    0x00400000u, 1u, 0x0000000240000000ULL,
                                    0x00200000u, 9216u, 0x00040000u, 42u);
    opennpu_umq_build_raft_sqe(&raft_sqe, 0x303u, 0u, 8u,
                               0x00300000u, 0x00310000u, 2u,
                               0x0000000180000000ULL, 0x00004000u, 768u);

    assert(opennpu_umq_enqueue_sqe(&ring, &gemma_sqe, 0) == 0);
    assert(opennpu_umq_enqueue_sqe(&ring, &raft_sqe, 1) == 0);
    assert(ring.doorbell_writes == 2ULL); /* Single doorbell poke for both batched SQEs! */

    /* First CQE MUST be High-Priority RAFT-Small (`0x303`) due to dual-queue strict priority! */
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x303u);
    assert(cqe.w[1] == 8u); /* 8 RAFT ConvGRU iterations executed on-chip */

    /* Second CQE is Gemma 4 E2B (`0x202`), demonstrating token-boundary preemption & PLE fetches */
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x202u);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_PREEMPTED_YIELD);
    assert(cqe.w[1] == 1u);   /* Yielded cleanly after 1 token (32 PLE gathers)! */
    assert(cqe.w[4] == 32u);  /* 32 layers of dynamic 40-bit PLE gathers executed on-chip */

    /* 3. Camera ISP Hardware Frame-Sync Direct Trigger (0 Host Doorbell Writes!) */
    opennpu_umq_sqe_t isp_sqe;
    opennpu_umq_build_vision_sqe(&isp_sqe, 0x404u, OPENNPU_PRIO_ISP_HARD_RT, 0u,
                                 6u, 0x00080000u, 0x00090000u, 1u);
    assert(opennpu_umq_bind_isp_trigger(&ring, &isp_sqe) == 0);
    uint64_t db_before = ring.doorbell_writes;
    assert(opennpu_umq_mock_fire_isp_trigger(&ring) == 0);
    assert(ring.doorbell_writes == db_before); /* Zero Host CPU doorbell writes! */
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x404u);
    assert(cqe.w[1] == 6u);

    /* 4. Direct `graph_plan.bin` -> 64B SQE Hydration Test */
    opennpu_graph_plan_hdr_t plan_hdr;
    memset(&plan_hdr, 0, sizeof(plan_hdr));
    plan_hdr.magic            = OPENNPU_GRAPH_PLAN_MAGIC;
    plan_hdr.version          = OPENNPU_GRAPH_PLAN_VERSION;
    plan_hdr.job_type         = OPENNPU_JOB_STATIC_VISION;
    plan_hdr.prio_class       = OPENNPU_PRIO_VISION_RT;
    plan_hdr.num_stages       = 16u;
    plan_hdr.iters_or_tokens  = 1u;
    plan_hdr.pages_per_stage  = 2u;
    plan_hdr.c0_table_base_va = 0x00500000u;
    plan_hdr.c1_table_base_va = 0x00600000u;
    plan_hdr.stage_desc_count = 0u;

    opennpu_umq_sqe_t plan_sqe;
    assert(opennpu_umq_sqe_from_graph_plan(&plan_hdr, sizeof(plan_hdr), 0x505u, 3u, 0u, &plan_sqe) == 0);
    assert(opennpu_umq_enqueue_sqe(&ring, &plan_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x505u);
    assert(cqe.w[1] == 16u);

    /* 5. Panoramic Projection (`OPENNPU_JOB_PANO_VISION = 4`, `OP22`):
     *    (a) Standalone Post-Silicon Bring-Up: NV12 -> Phase-Aligned RGB8 Resample -> Dual-Plane NV12 DDR Writeback
     *    (b) End-to-End 6-View Surround Pinhole Slicing + 12-Stage Multi-View Vision Graph
     *    (c) Fail-closed rejection of non-NV12 input or unlowered DoubleSphere extension slot */
    const int16_t imu_q[4] = {16324, 1400, -320, 0};
    uint16_t bringup_cfg = OPENNPU_PANO_PACK_CFG16(
        OPENNPU_PANO_TGT_ERP,
        OPENNPU_PANO_LENS_OMNI_RADTAN_PRO,
        OPENNPU_PANO_SRC_NV12_BT709,
        OPENNPU_PANO_ONCHIP_RGB8,
        OPENNPU_PANO_CFG_DUAL_EYE | OPENNPU_PANO_CFG_WRITE_ONCHIP |
        OPENNPU_PANO_CFG_WRITE_DDR_NV12 | OPENNPU_PANO_CFG_WRAP_X);
    opennpu_umq_sqe_t pano_bringup_sqe;
    opennpu_umq_build_pano_vision_sqe(&pano_bringup_sqe, 0x606u, OPENNPU_PRIO_VISION_RT, 1u,
                                      bringup_cfg, 0u, 1u,
                                      0x0000000110000000ULL, 2880u, 2880u,
                                      0x00010000u, 0x0000000120000000ULL,
                                      512u, 256u, imu_q, 0u, 0u, 1u);
    assert(opennpu_umq_enqueue_sqe(&ring, &pano_bringup_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x606u);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_OK);
    assert(cqe.w[1] == 1u);
    assert(cqe.w[6] != 0u); /* Deterministic post-silicon bring-up CRC32 signature! */

    uint16_t surround_cfg = OPENNPU_PANO_PACK_CFG16(
        OPENNPU_PANO_TGT_PINHOLE,
        OPENNPU_PANO_LENS_MEI,
        OPENNPU_PANO_SRC_NV12_BT601,
        OPENNPU_PANO_ONCHIP_NORM_INT8,
        OPENNPU_PANO_CFG_DUAL_EYE | OPENNPU_PANO_CFG_WRITE_ONCHIP | OPENNPU_PANO_CFG_WRITE_DDR_NV12);
    opennpu_umq_sqe_t pano_6v_sqe;
    opennpu_umq_build_pano_vision_sqe(&pano_6v_sqe, 0x607u, OPENNPU_PRIO_VISION_RT, 1u,
                                      surround_cfg, 12u, 6u,
                                      0x0000000110000000ULL, 2880u, 2880u,
                                      0x00020000u, 0x0000000130000000ULL,
                                      384u, 384u, imu_q, 0x00700000u, 0x00800000u, 2u);
    assert(opennpu_umq_enqueue_sqe(&ring, &pano_6v_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert((cqe.w[0] & 0xFFFFu) == 0x607u);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_OK);
    assert(cqe.w[1] == 12u);

    uint16_t bad_non_nv12_cfg = OPENNPU_PANO_PACK_CFG16(
        OPENNPU_PANO_TGT_ERP, OPENNPU_PANO_LENS_MEI, 3u, OPENNPU_PANO_ONCHIP_RGB8,
        OPENNPU_PANO_CFG_WRITE_ONCHIP);
    opennpu_umq_sqe_t bad_pano_sqe;
    opennpu_umq_build_pano_vision_sqe(&bad_pano_sqe, 0x608u, OPENNPU_PRIO_VISION_RT, 0u,
                                      bad_non_nv12_cfg, 0u, 1u,
                                      0x0000000110000000ULL, 640u, 320u,
                                      0x00010000u, 0ULL, 512u, 256u, NULL, 0u, 0u, 1u);
    assert(opennpu_umq_enqueue_sqe(&ring, &bad_pano_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_ERR_BAD_PLAN);

    /* Coarse-Mesh DoubleSphere extension fails closed without calib/mesh PA and passes when attached */
    uint16_t ds_mesh_cfg = OPENNPU_PANO_PACK_CFG16(
        OPENNPU_PANO_TGT_COARSE_MESH, OPENNPU_PANO_LENS_EXT_SLOT,
        OPENNPU_PANO_SRC_NV12_BT601, OPENNPU_PANO_ONCHIP_NORM_Q88,
        OPENNPU_PANO_CFG_WRITE_ONCHIP | OPENNPU_PANO_CFG_WRITE_DDR_NV12);
    opennpu_umq_sqe_t ds_sqe;
    opennpu_umq_build_pano_vision_sqe(&ds_sqe, 0x609u, OPENNPU_PRIO_VISION_RT, 0u,
                                      ds_mesh_cfg, 0u, 1u,
                                      0x0000000110000000ULL, 640u, 480u,
                                      0x00010000u, 0x0000000120000000ULL,
                                      18u, 2u, NULL, 0u, 0u, 1u);
    assert(opennpu_umq_enqueue_sqe(&ring, &ds_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_ERR_BAD_PLAN);

    opennpu_umq_set_pano_calib_ext(&ds_sqe, 0x0000000130000000ULL, 32u, 640u, 0u);
    assert(opennpu_umq_enqueue_sqe(&ring, &ds_sqe, 1) == 0);
    assert(opennpu_umq_poll_cq(&ring, &cqe) == 1);
    assert(((cqe.w[0] >> 16) & 0xFFu) == OPENNPU_CQE_STATUS_OK);

    opennpu_umq_destroy(&ring);
    printf("test_opennpu_umq: PASS (0-syscall SQ/CQ Doorbell, RV32 FW, Preemption & ISP Trigger)\n");
    return 0;
}
