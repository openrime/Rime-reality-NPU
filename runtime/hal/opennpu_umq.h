/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU Lock-Free User-Mode Shared-Memory SQ/CQ Doorbell HAL (`opennpu_umq`).
 *
 * Eliminates Linux kernel direct-drive (`ioctl` / `/dev/uioX` per-stage interrupts)
 * and removes all `GPL-2.0-only` kernel dependencies:
 *   - Application writes a 64-byte SQE directly into user-mapped shared memory
 *     (`CARVEOUT`, `IO_COHERENT`, or mainline `DMA_HEAP`) and executes ONE 32-bit
 *     user-space MMIO Doorbell store (`< 200 ns` CPU cost, 0 syscalls!).
 *   - On-chip RV32IMC micro-controller (`opennpu_rv32imc_sched_uc`) + dual-priority
 *     Doorbell (`opennpu_doorbell_sqcq`) execute the entire multi-stage Vision graph,
 *     RAFT iterative loop, or Gemma 4 multi-token PLE decode autonomously.
 *   - Supports Priority Preemption (`ISP/Vision` preempts `VLM` at token boundary)
 *     and Direct Camera ISP Frame-Ready Hardware Trigger (`0` Host CPU wakeups).
 */
#ifndef OPENNPU_UMQ_H
#define OPENNPU_UMQ_H

#include <stddef.h>
#include <stdint.h>
#include "opennpu_fw_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPENNPU_UMQ_DEFAULT_CAPACITY 256u /* Must be power of two */

typedef struct opennpu_umq_ring {
    opennpu_umq_sqe_t *sq;               /* Shared-memory Submission Queue array (64B aligned) */
    opennpu_umq_cqe_t *cq;               /* Shared-memory Completion Queue array (32B aligned) */
    uint64_t           sq_phys_pa;       /* 40-bit physical address of `sq` */
    uint64_t           cq_phys_pa;       /* 40-bit physical address of `cq` */
    volatile uint32_t *doorbell_mmio;    /* User-mapped Doorbell CSR page (or mock register block) */
    uint16_t           capacity;         /* Ring entry count (power of 2) */
    uint16_t           ring_mask;        /* `capacity - 1` */
    uint16_t           sq_tail;          /* Host producer index */
    uint16_t           cq_head;          /* Host consumer index */
    uint8_t            irq_coalesce;     /* Coalesce N completions per MSI/IRQ */
    uint8_t            mock_mode;        /* 1 = Execute via deterministic in-process RV32 FW model */
    uint8_t            owns_backing_mem; /* 1 = Allocated internally via aligned heap for mock/test */
    uint8_t            isp_trigger_bound;
    opennpu_umq_sqe_t  isp_preset_sqe;   /* Pre-configured SQE fired by Camera ISP hardware pulse */
    uint8_t           *mock_ddr_va;      /* Optional bound mock LPDDR image window for OP22 verification */
    uint64_t           mock_ddr_pa;      /* 40-bit base physical address of `mock_ddr_va` */
    size_t             mock_ddr_bytes;   /* Byte length of `mock_ddr_va` */
    /* Statistics */
    uint64_t           doorbell_writes;  /* Total MMIO doorbell pokes (0 syscalls!) */
    uint64_t           sqes_submitted;
    uint64_t           cqes_reaped;
    uint64_t           preemptions_seen;
} opennpu_umq_ring_t;

/* Initialize a lock-free User-Mode SQ/CQ ring over caller-provided shared memory or mock memory */
int opennpu_umq_init(opennpu_umq_ring_t *ring,
                     uint16_t capacity,
                     void *sq_shared_va, uint64_t sq_phys_pa,
                     void *cq_shared_va, uint64_t cq_phys_pa,
                     volatile uint32_t *doorbell_mmio,
                     uint8_t irq_coalesce,
                     int mock_mode);

void opennpu_umq_destroy(opennpu_umq_ring_t *ring);

/* Pack a 64B SQE directly from a compiled `graph_plan.bin` header */
int opennpu_umq_sqe_from_graph_plan(const void *graph_plan_bytes,
                                    size_t graph_plan_len,
                                    uint16_t job_tag,
                                    uint8_t mmu_ctx,
                                    uint32_t initial_token_id,
                                    opennpu_umq_sqe_t *out_sqe);

/* Helper builders for Vision, RAFT Optical Flow, and Gemma 4 PLE Multi-Token Decode SQEs */
void opennpu_umq_build_vision_sqe(opennpu_umq_sqe_t *sqe,
                                  uint16_t job_tag,
                                  uint8_t prio_class,
                                  uint8_t mmu_ctx,
                                  uint8_t num_stages,
                                  uint32_t c0_base_va,
                                  uint32_t c1_base_va,
                                  uint16_t pages_per_stage);

void opennpu_umq_build_raft_sqe(opennpu_umq_sqe_t *sqe,
                                uint16_t job_tag,
                                uint8_t mmu_ctx,
                                uint16_t gru_iters,
                                uint32_t c0_gru_va,
                                uint32_t c1_gru_va,
                                uint16_t pages,
                                uint64_t corr_pyramid_pa,
                                uint32_t l1_warp_dst,
                                uint16_t num_queries);

void opennpu_umq_build_gemma_ple_sqe(opennpu_umq_sqe_t *sqe,
                                     uint16_t job_tag,
                                     uint8_t mmu_ctx,
                                     uint8_t num_layers,
                                     uint16_t max_tokens_batch,
                                     uint32_t c0_decode_va,
                                     uint16_t pages_per_layer,
                                     uint64_t ple_table_pa,
                                     uint32_t ple_layer_stride,
                                     uint16_t ple_row_bytes,
                                     uint32_t l1_ping_sram,
                                     uint32_t initial_token_id);

/* Build a Panoramic Projection (`OP22`) + Optional Multi-Stage Vision or Standalone Bring-Up SQE */
void opennpu_umq_build_pano_vision_sqe(opennpu_umq_sqe_t *sqe,
                                       uint16_t job_tag,
                                       uint8_t prio_class,
                                       uint8_t mmu_ctx,
                                       uint16_t pano_cfg16,
                                       uint8_t num_vision_stages,
                                       uint8_t num_views,
                                       uint64_t src_nv12_ddr_pa,
                                       uint16_t src_w,
                                       uint16_t src_h,
                                       uint32_t dst_onchip_sram,
                                       uint64_t dst_nv12_ddr_pa,
                                       uint16_t dst_w,
                                       uint16_t dst_h,
                                       const int16_t imu_quat_wxyz_q14[4],
                                       uint32_t c0_base_va,
                                       uint32_t c1_base_va,
                                       uint16_t pages_per_stage);

/* Attach optional 64B/128B lens calibration or 2048B 16x16 Coarse Control-Mesh DDR PA & row pitches */
void opennpu_umq_set_pano_calib_ext(opennpu_umq_sqe_t *sqe,
                                    uint64_t calib_or_mesh_ddr_pa,
                                    uint16_t dst_nv12_pitch,
                                    uint32_t src_nv12_pitch,
                                    uint8_t route_override);

/* Set UnifiedSphere target distance `xi_t` in signed Q2.14 (supports exact `0` for `dewarp` preset) */
void opennpu_umq_set_pano_sphere_dist(opennpu_umq_sqe_t *sqe, int16_t sphere_dist_q14);

/* Bind a mock LPDDR memory window in `mock_mode=1` so `OP22` executes bit-exact image projection & CRC32 */
int opennpu_umq_bind_mock_ddr(opennpu_umq_ring_t *ring,
                              void *ddr_va,
                              uint64_t ddr_base_pa,
                              size_t ddr_bytes);

/* Zero-syscall enqueue into shared-memory SQ; set `ring_doorbell_now=1` to poke MMIO tail */
int opennpu_umq_enqueue_sqe(opennpu_umq_ring_t *ring,
                            const opennpu_umq_sqe_t *sqe,
                            int ring_doorbell_now);

/* Explicitly ring the user-space MMIO doorbell after batching multiple SQEs */
void opennpu_umq_ring_doorbell(opennpu_umq_ring_t *ring);

/* Bind a pre-built perception SQE to the Camera ISP Frame-Sync Hardware Trigger (0 CPU wakeups) */
int opennpu_umq_bind_isp_trigger(opennpu_umq_ring_t *ring, const opennpu_umq_sqe_t *preset_sqe);

/* Simulate a Camera ISP hardware frame-sync pulse in mock verification mode */
int opennpu_umq_mock_fire_isp_trigger(opennpu_umq_ring_t *ring);

/* Non-blocking lock-free poll of the shared-memory Completion Queue (`1` = reaped 1 CQE, `0` = empty) */
int opennpu_umq_poll_cq(opennpu_umq_ring_t *ring, opennpu_umq_cqe_t *out_cqe);

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_UMQ_H */
