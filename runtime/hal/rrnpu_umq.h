/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU (`RR-NPU`) First-Class Branded C11 User-Mode SQ/CQ HAL Header.
 *
 * Exposes `rrnpu_umq_*` types and lock-free user-mode Doorbell functions as zero-overhead
 * aliases over `opennpu_umq.h` (Scheme-A dual-track brand + OpenNPU ABI compatibility).
 */
#ifndef RRNPU_UMQ_H
#define RRNPU_UMQ_H

#include "opennpu_umq.h"

typedef opennpu_umq_sqe_t         rrnpu_umq_sqe_t;
typedef opennpu_umq_cqe_t         rrnpu_umq_cqe_t;
typedef opennpu_umq_ring_t        rrnpu_umq_ring_t;
typedef opennpu_graph_plan_hdr_t  rrnpu_graph_plan_hdr_t;
typedef opennpu_graph_stage_desc_t rrnpu_graph_stage_desc_t;

#define RRNPU_GRAPH_PLAN_MAGIC    OPENNPU_GRAPH_PLAN_MAGIC
#define RRNPU_PRIO_ISP_HARD_RT    OPENNPU_PRIO_ISP_HARD_RT
#define RRNPU_PRIO_VISION_RT      OPENNPU_PRIO_VISION_RT
#define RRNPU_PRIO_VLM_BG         OPENNPU_PRIO_VLM_BG

#define rrnpu_umq_init                opennpu_umq_init
#define rrnpu_umq_destroy             opennpu_umq_destroy
#define rrnpu_umq_sqe_from_graph_plan opennpu_umq_sqe_from_graph_plan
#define rrnpu_umq_build_vision_sqe      opennpu_umq_build_vision_sqe
#define rrnpu_umq_build_raft_sqe        opennpu_umq_build_raft_sqe
#define rrnpu_umq_build_gemma_ple_sqe   opennpu_umq_build_gemma_ple_sqe
#define rrnpu_umq_build_pano_vision_sqe opennpu_umq_build_pano_vision_sqe
#define rrnpu_umq_set_pano_calib_ext    opennpu_umq_set_pano_calib_ext
#define rrnpu_umq_set_pano_sphere_dist  opennpu_umq_set_pano_sphere_dist
#define rrnpu_umq_bind_mock_ddr         opennpu_umq_bind_mock_ddr
#define rrnpu_umq_enqueue_sqe         opennpu_umq_enqueue_sqe
#define rrnpu_umq_ring_doorbell       opennpu_umq_ring_doorbell
#define rrnpu_umq_bind_isp_trigger    opennpu_umq_bind_isp_trigger
#define rrnpu_umq_poll_cq             opennpu_umq_poll_cq

#endif /* RRNPU_UMQ_H */
