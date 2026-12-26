/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU Lock-Free User-Mode Shared-Memory SQ/CQ Doorbell Implementation.
 */
#include "opennpu_umq.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* Reference RV32IMC firmware processor from `runtime/firmware/opennpu_rv32_fw.c` for mock loopback */
typedef struct opennpu_fw_hw_ops {
    void     (*set_mmu_ctx)(void *hw, uint8_t ctx_id);
    void     (*push_cmdq_128b)(void *hw, const uint32_t desc[4]);
    void     (*wait_cmdq_barrier)(void *hw);
    int      (*high_prio_sqe_pending)(void *hw);
    uint32_t (*sample_next_token)(void *hw, uint32_t prev_tok);
    uint64_t (*read_cycle_counter)(void *hw);
} opennpu_fw_hw_ops_t;

extern void opennpu_rv32_fw_process_sqe(const opennpu_umq_sqe_t *sqe,
                                        opennpu_umq_cqe_t *cqe,
                                        const opennpu_fw_hw_ops_t *ops,
                                        void *hw);

typedef struct mock_uc_ctx {
    uint64_t sim_cycles;
    uint32_t cmdq_pushed;
    uint8_t  active_mmu_ctx;
    int      hi_prio_waiting;
} mock_uc_ctx_t;

static void mock_set_mmu_ctx(void *hw, uint8_t ctx_id)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    m->active_mmu_ctx = ctx_id;
    m->sim_cycles += 2ULL;
}

static void mock_push_cmdq(void *hw, const uint32_t desc[4])
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    (void)desc;
    m->cmdq_pushed++;
    m->sim_cycles += 16ULL;
}

static void mock_wait_barrier(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    m->sim_cycles += 32ULL;
}

static int mock_hi_pending(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    return m->hi_prio_waiting;
}

static uint64_t mock_read_cycles(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    return m->sim_cycles;
}

static int is_power_of_two_u16(uint16_t v)
{
    return (v >= 4u) && ((v & (uint16_t)(v - 1u)) == 0u);
}

static inline void mmio_wr32(volatile uint32_t *base, uint32_t byte_off, uint32_t val)
{
    if (base != NULL) {
        base[byte_off >> 2] = val;
    }
}

static inline uint32_t mmio_rd32(volatile uint32_t *base, uint32_t byte_off)
{
    return (base != NULL) ? base[byte_off >> 2] : 0u;
}

int opennpu_umq_init(opennpu_umq_ring_t *ring,
                     uint16_t capacity,
                     void *sq_shared_va, uint64_t sq_phys_pa,
                     void *cq_shared_va, uint64_t cq_phys_pa,
                     volatile uint32_t *doorbell_mmio,
                     uint8_t irq_coalesce,
                     int mock_mode)
{
    if (ring == NULL) return -1;
    if (capacity == 0u) capacity = OPENNPU_UMQ_DEFAULT_CAPACITY;
    if (!is_power_of_two_u16(capacity)) return -1;

    memset(ring, 0, sizeof(*ring));
    ring->capacity     = capacity;
    ring->ring_mask    = (uint16_t)(capacity - 1u);
    ring->irq_coalesce = (irq_coalesce == 0u) ? 1u : irq_coalesce;
    ring->mock_mode    = (uint8_t)(mock_mode ? 1u : 0u);

    if (sq_shared_va == NULL || cq_shared_va == NULL) {
        if (!mock_mode) return -1;
        ring->sq = (opennpu_umq_sqe_t *)calloc(capacity, sizeof(opennpu_umq_sqe_t));
        ring->cq = (opennpu_umq_cqe_t *)calloc(capacity, sizeof(opennpu_umq_cqe_t));
        volatile uint32_t *regs = (volatile uint32_t *)calloc(16u, sizeof(uint32_t));
        if (ring->sq == NULL || ring->cq == NULL || regs == NULL) {
            free(ring->sq);
            free(ring->cq);
            free((void *)regs);
            return -1;
        }
        ring->doorbell_mmio    = regs;
        ring->sq_phys_pa       = 0x0000000100000000ULL;
        ring->cq_phys_pa       = 0x0000000100010000ULL;
        ring->owns_backing_mem = 1u;
    } else {
        ring->sq            = (opennpu_umq_sqe_t *)sq_shared_va;
        ring->cq            = (opennpu_umq_cqe_t *)cq_shared_va;
        ring->sq_phys_pa    = sq_phys_pa;
        ring->cq_phys_pa    = cq_phys_pa;
        ring->doorbell_mmio = doorbell_mmio;
    }

    /* Program Doorbell CSRs once at setup time (zero runtime syscalls thereafter!) */
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_BASE_LO, (uint32_t)(ring->sq_phys_pa & 0xFFFFFFFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_BASE_HI, (uint32_t)((ring->sq_phys_pa >> 32) & 0xFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_BASE_LO, (uint32_t)(ring->cq_phys_pa & 0xFFFFFFFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_BASE_HI, (uint32_t)((ring->cq_phys_pa >> 32) & 0xFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_RING_MASK,  ring->ring_mask);
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_IRQ_COALESCE, ring->irq_coalesce);
    return 0;
}

void opennpu_umq_destroy(opennpu_umq_ring_t *ring)
{
    if (ring == NULL) return;
    if (ring->owns_backing_mem) {
        free(ring->sq);
        free(ring->cq);
        free((void *)ring->doorbell_mmio);
    }
    memset(ring, 0, sizeof(*ring));
}

void opennpu_umq_build_vision_sqe(opennpu_umq_sqe_t *sqe,
                                  uint16_t job_tag,
                                  uint8_t prio_class,
                                  uint8_t mmu_ctx,
                                  uint8_t num_stages,
                                  uint32_t c0_base_va,
                                  uint32_t c1_base_va,
                                  uint16_t pages_per_stage)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_STATIC_VISION
              | ((uint32_t)prio_class << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | ((uint32_t)num_stages << 8)
              | (1u << 16);
    sqe->w[2] = c0_base_va;
    sqe->w[3] = c1_base_va;
    sqe->w[7] = (uint32_t)pages_per_stage;
}

void opennpu_umq_build_raft_sqe(opennpu_umq_sqe_t *sqe,
                                uint16_t job_tag,
                                uint8_t mmu_ctx,
                                uint16_t gru_iters,
                                uint32_t c0_gru_va,
                                uint32_t c1_gru_va,
                                uint16_t pages,
                                uint64_t corr_pyramid_pa,
                                uint32_t l1_warp_dst,
                                uint16_t num_queries)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_RAFT_FLOW
              | ((uint32_t)OPENNPU_PRIO_VISION_RT << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | (1u << 8)
              | ((uint32_t)gru_iters << 16);
    sqe->w[2] = c0_gru_va;
    sqe->w[3] = c1_gru_va;
    sqe->w[4] = (uint32_t)(corr_pyramid_pa & 0xFFFFFFFFULL);
    sqe->w[5] = (uint32_t)((corr_pyramid_pa >> 32) & 0xFFULL)
              | ((l1_warp_dst & 0x00FFFFFFu) << 8);
    sqe->w[6] = (uint32_t)num_queries;
    sqe->w[7] = (uint32_t)pages;
}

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
                                     uint32_t initial_token_id)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_GEMMA_PLE_DECODE
              | ((uint32_t)OPENNPU_PRIO_VLM_BG << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | ((uint32_t)num_layers << 8)
              | ((uint32_t)max_tokens_batch << 16);
    sqe->w[2] = c0_decode_va;
    sqe->w[4] = (uint32_t)(ple_table_pa & 0xFFFFFFFFULL);
    sqe->w[5] = (uint32_t)((ple_table_pa >> 32) & 0xFFULL)
              | ((l1_ping_sram & 0x00FFFFFFu) << 8);
    sqe->w[6] = ple_layer_stride;
    sqe->w[7] = (uint32_t)pages_per_layer | ((uint32_t)ple_row_bytes << 16);
    sqe->w[8] = initial_token_id;
}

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
                                       uint16_t pages_per_stage)
{
    int16_t qw = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[0] : (int16_t)16384;
    int16_t qx = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[1] : (int16_t)0;
    int16_t qy = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[2] : (int16_t)0;
    int16_t qz = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[3] : (int16_t)0;

    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0]  = (uint32_t)OPENNPU_JOB_PANO_VISION
               | ((uint32_t)prio_class << 8)
               | ((uint32_t)job_tag << 16);
    sqe->w[1]  = (uint32_t)(mmu_ctx & 0x3u)
               | ((uint32_t)num_vision_stages << 8)
               | ((uint32_t)pano_cfg16 << 16);
    sqe->w[2]  = c0_base_va;
    sqe->w[3]  = c1_base_va;
    sqe->w[4]  = (uint32_t)(src_nv12_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[5]  = (uint32_t)((src_nv12_ddr_pa >> 32) & 0xFFULL)
               | ((dst_onchip_sram & 0x00FFFFFFu) << 8);
    sqe->w[6]  = (uint32_t)dst_w | ((uint32_t)dst_h << 16);
    sqe->w[7]  = (uint32_t)pages_per_stage | (((uint32_t)(num_views & 0xFu)) << 16);
    sqe->w[8]  = (uint32_t)(dst_nv12_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[9]  = (uint32_t)((dst_nv12_ddr_pa >> 32) & 0xFFULL)
               | ((uint32_t)src_w << 8);
    sqe->w[10] = (uint32_t)src_h | (((uint32_t)(uint16_t)qw) << 16);
    sqe->w[11] = ((uint32_t)(uint16_t)qx) | (((uint32_t)(uint16_t)qy) << 16);
    sqe->w[12] = ((uint32_t)(uint16_t)qz) | (8192u << 16);
}

void opennpu_umq_set_pano_calib_ext(opennpu_umq_sqe_t *sqe,
                                    uint64_t calib_or_mesh_ddr_pa,
                                    uint16_t dst_nv12_pitch,
                                    uint32_t src_nv12_pitch,
                                    uint8_t route_override)
{
    if (sqe == NULL) return;
    sqe->w[13] = (uint32_t)(calib_or_mesh_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[14] = (uint32_t)((calib_or_mesh_ddr_pa >> 32) & 0xFFULL)
               | ((uint32_t)dst_nv12_pitch << 8)
               | (((uint32_t)(route_override & 0x3u)) << 24);
    sqe->w[15] = src_nv12_pitch & 0x000FFFFFu;
}

int opennpu_umq_sqe_from_graph_plan(const void *graph_plan_bytes,
                                    size_t graph_plan_len,
                                    uint16_t job_tag,
                                    uint8_t mmu_ctx,
                                    uint32_t initial_token_id,
                                    opennpu_umq_sqe_t *out_sqe)
{
    if (graph_plan_bytes == NULL || out_sqe == NULL ||
        graph_plan_len < sizeof(opennpu_graph_plan_hdr_t)) {
        return -1;
    }
    opennpu_graph_plan_hdr_t hdr;
    memcpy(&hdr, graph_plan_bytes, sizeof(hdr));
    if (hdr.magic != OPENNPU_GRAPH_PLAN_MAGIC || hdr.version != OPENNPU_GRAPH_PLAN_VERSION) {
        return -1;
    }
    size_t expected_min = sizeof(hdr) + (size_t)hdr.stage_desc_count * sizeof(opennpu_graph_stage_desc_t);
    if (graph_plan_len < expected_min) {
        return -1;
    }

    memset(out_sqe, 0, sizeof(*out_sqe));
    out_sqe->w[0] = (uint32_t)hdr.job_type
                  | ((uint32_t)hdr.prio_class << 8)
                  | ((uint32_t)job_tag << 16);
    out_sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
                  | ((uint32_t)(hdr.num_stages & 0xFFu) << 8)
                  | ((uint32_t)hdr.iters_or_tokens << 16);
    out_sqe->w[2] = hdr.c0_table_base_va;
    out_sqe->w[3] = hdr.c1_table_base_va;
    out_sqe->w[4] = (uint32_t)(hdr.ext_base_pa & 0xFFFFFFFFULL);
    out_sqe->w[5] = (uint32_t)((hdr.ext_base_pa >> 32) & 0xFFULL)
                  | ((hdr.l1_sram_offset & 0x00FFFFFFu) << 8);
    out_sqe->w[6] = hdr.ple_layer_stride;
    out_sqe->w[7] = (uint32_t)hdr.pages_per_stage | ((uint32_t)hdr.ple_row_bytes << 16);
    out_sqe->w[8] = initial_token_id;
    return 0;
}

static void mock_drain_doorbell(opennpu_umq_ring_t *ring)
{
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t sq_head = (uint16_t)(status & 0xFFFFu);
    uint16_t cq_tail = (uint16_t)((status >> 16) & 0xFFFFu);

    /* Separate pending entries into High-Priority (<=1) and Low-Priority (>=2),
     * reproducing the hardware dual-queue preemption behavior of `opennpu_doorbell_sqcq.sv`! */
    uint16_t pending = (uint16_t)((ring->sq_tail - sq_head) & ring->ring_mask);
    if (pending == 0u) return;

    opennpu_fw_hw_ops_t ops;
    ops.set_mmu_ctx           = mock_set_mmu_ctx;
    ops.push_cmdq_128b        = mock_push_cmdq;
    ops.wait_cmdq_barrier     = mock_wait_barrier;
    ops.high_prio_sqe_pending = mock_hi_pending;
    ops.sample_next_token     = NULL;
    ops.read_cycle_counter    = mock_read_cycles;

    mock_uc_ctx_t uc;
    memset(&uc, 0, sizeof(uc));

    /* Check if any High-Priority Vision/ISP SQE is queued alongside a Low-Priority VLM SQE */
    int has_hi = 0;
    for (uint16_t i = 0u; i < pending; ++i) {
        const opennpu_umq_sqe_t *cand = &ring->sq[(sq_head + i) & ring->ring_mask];
        uint8_t prio = (uint8_t)((cand->w[0] >> 8) & 0xFFu);
        if (prio <= OPENNPU_PRIO_VISION_RT) {
            has_hi = 1;
        }
    }

    /* Pass 1: If a VLM SQE is at the head while a High-Priority SQE arrived right behind it,
     * test/simulate token-boundary preemption (`uc.hi_prio_waiting = 1`) or strict priority pop.
     * In hardware, if VLM started first and Vision arrived mid-flight, VLM yields after token 1,
     * then Vision runs immediately! If both were batched before doorbell, Vision pops first! */
    for (int pass = 0; pass < 2; ++pass) {
        for (uint16_t i = 0u; i < pending; ++i) {
            const opennpu_umq_sqe_t *s = &ring->sq[(sq_head + i) & ring->ring_mask];
            uint8_t prio = (uint8_t)((s->w[0] >> 8) & 0xFFu);
            int is_hi = (prio <= OPENNPU_PRIO_VISION_RT);
            if ((pass == 0 && !is_hi) || (pass == 1 && is_hi)) {
                continue;
            }
            uc.hi_prio_waiting = (!is_hi && has_hi) ? 1 : 0;
            opennpu_umq_cqe_t cqe;
            opennpu_rv32_fw_process_sqe(s, &cqe, &ops, &uc);
            ring->cq[cq_tail & ring->ring_mask] = cqe;
            cq_tail = (uint16_t)((cq_tail + 1u) & ring->ring_mask);
        }
    }
    sq_head = ring->sq_tail;
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS,
              ((uint32_t)cq_tail << 16) | (uint32_t)sq_head);
}

int opennpu_umq_enqueue_sqe(opennpu_umq_ring_t *ring,
                            const opennpu_umq_sqe_t *sqe,
                            int ring_doorbell_now)
{
    if (ring == NULL || sqe == NULL) return -1;
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t sq_head = (uint16_t)(status & 0xFFFFu);
    uint16_t next_tail = (uint16_t)((ring->sq_tail + 1u) & ring->ring_mask);
    if (next_tail == sq_head) {
        return -1; /* Ring full */
    }

    ring->sq[ring->sq_tail] = *sqe;
    atomic_thread_fence(memory_order_release);
    ring->sq_tail = next_tail;
    ring->sqes_submitted++;

    if (ring_doorbell_now) {
        opennpu_umq_ring_doorbell(ring);
    }
    return 0;
}

void opennpu_umq_ring_doorbell(opennpu_umq_ring_t *ring)
{
    if (ring == NULL) return;
    atomic_thread_fence(memory_order_release);
    /* Single 32-bit user-space MMIO store - ZERO kernel syscalls! */
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_TAIL_DOORBELL, ring->sq_tail);
    ring->doorbell_writes++;
    if (ring->mock_mode) {
        mock_drain_doorbell(ring);
    }
}

int opennpu_umq_bind_isp_trigger(opennpu_umq_ring_t *ring, const opennpu_umq_sqe_t *preset_sqe)
{
    if (ring == NULL || preset_sqe == NULL) return -1;
    ring->isp_preset_sqe = *preset_sqe;
    /* Force ISP trigger SQE to hard-real-time priority 0 */
    ring->isp_preset_sqe.w[0] = (ring->isp_preset_sqe.w[0] & 0xFFFF00FFu)
                              | ((uint32_t)OPENNPU_PRIO_ISP_HARD_RT << 8);
    ring->isp_trigger_bound = 1u;
    return 0;
}

int opennpu_umq_mock_fire_isp_trigger(opennpu_umq_ring_t *ring)
{
    if (ring == NULL || !ring->mock_mode || !ring->isp_trigger_bound) return -1;
    /* Direct hardware ISP pulse: enqueues & executes without any Host `doorbell_writes` increment! */
    uint64_t saved_db = ring->doorbell_writes;
    int rc = opennpu_umq_enqueue_sqe(ring, &ring->isp_preset_sqe, 1);
    ring->doorbell_writes = saved_db;
    return rc;
}

int opennpu_umq_poll_cq(opennpu_umq_ring_t *ring, opennpu_umq_cqe_t *out_cqe)
{
    if (ring == NULL || out_cqe == NULL) return -1;
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t cq_tail = (uint16_t)((status >> 16) & 0xFFFFu);
    if (ring->cq_head == cq_tail) {
        return 0; /* Empty */
    }
    atomic_thread_fence(memory_order_acquire);
    *out_cqe = ring->cq[ring->cq_head];
    ring->cq_head = (uint16_t)((ring->cq_head + 1u) & ring->ring_mask);
    ring->cqes_reaped++;
    uint8_t cqe_status = (uint8_t)((out_cqe->w[0] >> 16) & 0xFFu);
    if (cqe_status == OPENNPU_CQE_STATUS_PREEMPTED_YIELD) {
        ring->preemptions_seen++;
    }
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_HEAD_ACK, ring->cq_head);
    return 1;
}
