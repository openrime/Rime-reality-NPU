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

    opennpu_umq_destroy(&ring);
    printf("test_opennpu_umq: PASS (0-syscall SQ/CQ Doorbell, RV32 FW, Preemption & ISP Trigger)\n");
    return 0;
}
