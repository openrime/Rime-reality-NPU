/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU On-Chip RV32IMC Autonomous Scheduler Firmware (Scheme 3).
 *
 * Runs inside the 16 KiB ITCM + 16 KiB DTCM single-clock RV32IMC micro-controller
 * (`rtl/control/opennpu_rv32imc_sched_uc.sv`). Can also be compiled natively on
 * the host as a deterministic cycle-accurate firmware reference model.
 *
 * Responsibilities offloaded from the Host Linux / RTOS CPU:
 *   1. Zero-syscall SQE pop from `opennpu_doorbell_sqcq` (dual-priority arbitration).
 *   2. Fast Seg-MMU context switching & Core 1 (`PD_CORE1`) UPF power-gating control.
 *   3. Multi-stage Vision whole-graph chaining (`ResNet-50`, `MobileCLIP`, `ZipDepth`,
 *      `DINOv3`, `VGGT-Mobile`) with zero intermediate Host interrupts.
 *   4. RAFT dynamic ConvGRU loop orchestration + `OP18` 2D GridSample dispatch.
 *   5. Gemma 4 E2B / 4B multi-token decode loop + dynamic 40-bit PLE physical address
 *      calculation (`ple_pa = base + layer * layer_stride + token_id * row_bytes`) +
 *      clean token-boundary preemption when a High-Priority Vision/ISP SQE arrives!
 */
#include "opennpu_fw_abi.h"

/* Local RV32IMC Control-Island Hardware Hooks (abstraction allows bare-metal RV32 & host sim) */
typedef struct opennpu_fw_hw_ops {
    void     (*set_mmu_ctx)(void *hw, uint8_t ctx_id);
    void     (*push_cmdq_128b)(void *hw, const uint32_t desc[4]);
    void     (*wait_cmdq_barrier)(void *hw);
    int      (*high_prio_sqe_pending)(void *hw);
    uint32_t (*sample_next_token)(void *hw, uint32_t prev_tok);
    uint64_t (*read_cycle_counter)(void *hw);
} opennpu_fw_hw_ops_t;

static void fw_pack_cmdq_dispatch_cores(uint32_t out[4], uint8_t core_mask,
                                        uint32_t c0_va, uint32_t c1_va,
                                        uint16_t pages, uint16_t tag)
{
    out[0] = 0x01u | ((uint32_t)(core_mask & 0x3u) << 8);
    out[1] = c0_va;
    out[2] = c1_va;
    out[3] = (uint32_t)pages | ((uint32_t)tag << 16);
}

static void fw_pack_cmdq_dma_async(uint32_t out[4], uint8_t dma_opcode,
                                   uint8_t mcast_mode, uint64_t ext_pa,
                                   uint32_t l1_sram_addr, uint16_t len_or_queries)
{
    out[0] = 0x02u | ((uint32_t)dma_opcode << 8) | ((uint32_t)(mcast_mode & 0x3u) << 16);
    out[1] = (uint32_t)(ext_pa & 0xFFFFFFFFULL);
    out[2] = (l1_sram_addr & 0x00FFFFFFu);
    out[3] = (uint32_t)((ext_pa >> 32) & 0xFFULL) | ((uint32_t)len_or_queries << 16);
}

static void fw_pack_cmdq_pano_dma(uint32_t out[4], uint8_t route_mode,
                                  uint16_t pano_cfg16, uint64_t src_nv12_pa,
                                  uint32_t onchip_dst_addr, uint16_t dst_w, uint16_t dst_h)
{
    out[0] = 0x02u | (22u << 8)
           | ((uint32_t)(route_mode & 0x3u) << 16)
           | (((uint32_t)dst_w & 0x3FFFu) << 18);
    out[1] = (uint32_t)(src_nv12_pa & 0xFFFFFFFFULL);
    out[2] = (((uint32_t)dst_w >> 14) & 0x3u)
           | (onchip_dst_addr & 0x00FFFFFCu)
           | (((uint32_t)(pano_cfg16 & 0xFFu)) << 24);
    out[3] = (uint32_t)((src_nv12_pa >> 32) & 0xFFULL)
           | (((uint32_t)((pano_cfg16 >> 8) & 0xFFu)) << 8)
           | ((uint32_t)dst_h << 16);
}

/* Deterministic IEEE 802.3 CRC-32 helper for firmware reference bring-up receipt (`cqe->w[6]`) */
static uint32_t fw_pano_bringup_crc32(const opennpu_umq_sqe_t *sqe)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned wi = 4u; wi <= 12u; ++wi) {
        uint32_t v = sqe->w[wi];
        for (unsigned bi = 0u; bi < 4u; ++bi) {
            crc ^= (v >> (bi * 8u)) & 0xFFu;
            for (unsigned k = 0u; k < 8u; ++k) {
                crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
            }
        }
    }
    return ~crc;
}

static void fw_pack_cmdq_loop_begin(uint32_t out[4], uint16_t iters)
{
    out[0] = 0x22u | ((uint32_t)iters << 16);
    out[1] = 0u;
    out[2] = 0u;
    out[3] = 0u;
}

static void fw_pack_cmdq_loop_end(uint32_t out[4])
{
    out[0] = 0x23u;
    out[1] = 0u;
    out[2] = 0u;
    out[3] = 0u;
}

static void fw_pack_cmdq_barrier(uint32_t out[4], uint8_t mask, int raise_stage_irq)
{
    uint8_t flags = (uint8_t)((mask & 0x0Fu) | (raise_stage_irq ? 0x80u : 0x00u));
    out[0] = 0x24u | ((uint32_t)flags << 8);
    out[1] = 0u;
    out[2] = 0u;
    out[3] = 0u;
}

static void fw_pack_cmdq_core1_pg(uint32_t out[4], int sleep_core1)
{
    out[0] = 0x25u | ((uint32_t)(sleep_core1 ? 1u : 0u) << 8);
    out[1] = 0u;
    out[2] = 0u;
    out[3] = 0u;
}

/* Execute a single 64-byte SQE autonomously on the RV32IMC micro-controller and fill 32-byte CQE */
void opennpu_rv32_fw_process_sqe(const opennpu_umq_sqe_t *sqe,
                                 opennpu_umq_cqe_t *cqe,
                                 const opennpu_fw_hw_ops_t *ops,
                                 void *hw)
{
    uint8_t  job_type   = (uint8_t)(sqe->w[0] & 0xFFu);
    uint16_t job_tag    = (uint16_t)((sqe->w[0] >> 16) & 0xFFFFu);
    uint8_t  mmu_ctx    = (uint8_t)(sqe->w[1] & 0x3u);
    uint8_t  raw_stages = (uint8_t)((sqe->w[1] >> 8) & 0xFFu);
    uint8_t  num_stages = raw_stages;
    uint16_t iters_toks = (uint16_t)((sqe->w[1] >> 16) & 0xFFFFu);
    uint32_t pano_crc32 = 0u;
    uint32_t c0_va      = sqe->w[2];
    uint32_t c1_va      = sqe->w[3];
    uint64_t ext_pa     = ((uint64_t)(sqe->w[5] & 0xFFu) << 32) | (uint64_t)sqe->w[4];
    uint32_t l1_sram    = (sqe->w[5] >> 8) & 0x00FFFFFFu;
    uint32_t stride_q   = sqe->w[6];
    uint16_t pages      = (uint16_t)(sqe->w[7] & 0xFFFFu);
    uint16_t ple_row_b  = (uint16_t)((sqe->w[7] >> 16) & 0xFFFFu);
    uint32_t cur_tok    = sqe->w[8];

    uint32_t desc[4];
    uint64_t t0 = ops->read_cycle_counter ? ops->read_cycle_counter(hw) : 0ULL;
    uint32_t completed_units = 0u;
    uint32_t ple_fetches = 0u;
    uint8_t  status = OPENNPU_CQE_STATUS_OK;

    if (num_stages == 0u) num_stages = 1u;
    if (iters_toks == 0u) iters_toks = 1u;
    if (pages == 0u)      pages = 1u;

    if (ops->set_mmu_ctx) {
        ops->set_mmu_ctx(hw, mmu_ctx);
    }

    if (job_type == OPENNPU_JOB_STATIC_VISION) {
        /* Ensure Core 1 is awake for Dual-Core 2x1024 MAC perception throughput */
        fw_pack_cmdq_core1_pg(desc, 0);
        ops->push_cmdq_128b(hw, desc);

        for (uint8_t s = 0u; s < num_stages; ++s) {
            uint32_t step_off = (uint32_t)s * ((uint32_t)pages * 4096u);
            fw_pack_cmdq_dispatch_cores(desc, 0x3u, c0_va + step_off, c1_va + step_off, pages, job_tag);
            ops->push_cmdq_128b(hw, desc);
            if (s + 1u < num_stages) {
                fw_pack_cmdq_barrier(desc, 0x3u, 0);
                ops->push_cmdq_128b(hw, desc);
            }
            completed_units++;
        }
    } else if (job_type == OPENNPU_JOB_RAFT_FLOW) {
        /* Wake Core 1 and run entire N-iteration RAFT ConvGRU + 2D GridSample loop on-chip */
        fw_pack_cmdq_core1_pg(desc, 0);
        ops->push_cmdq_128b(hw, desc);

        fw_pack_cmdq_loop_begin(desc, iters_toks);
        ops->push_cmdq_128b(hw, desc);

        fw_pack_cmdq_dma_async(desc, 18u, 2u, ext_pa, l1_sram, (uint16_t)(stride_q & 0xFFFFu));
        ops->push_cmdq_128b(hw, desc);

        if (c0_va != 0u) {
            fw_pack_cmdq_dispatch_cores(desc, 0x3u, c0_va, c1_va, pages, job_tag);
            ops->push_cmdq_128b(hw, desc);
        }
        fw_pack_cmdq_barrier(desc, 0x7u, 0);
        ops->push_cmdq_128b(hw, desc);

        fw_pack_cmdq_loop_end(desc);
        ops->push_cmdq_128b(hw, desc);
        completed_units = iters_toks;
    } else if (job_type == OPENNPU_JOB_GEMMA_PLE_DECODE) {
        /* Power-gate Core 1 OFF during LPDDR-bandwidth-bound Batch=1 VLM decode */
        fw_pack_cmdq_core1_pg(desc, 1);
        ops->push_cmdq_128b(hw, desc);

        for (uint16_t t = 0u; t < iters_toks; ++t) {
            for (uint8_t lyr = 0u; lyr < num_stages; ++lyr) {
                if (ple_row_b != 0u) {
                    uint64_t ple_pa = ext_pa
                                    + ((uint64_t)lyr * (uint64_t)stride_q)
                                    + ((uint64_t)cur_tok * (uint64_t)ple_row_b);
                    uint32_t ping_pong_l1 = l1_sram ^ ((lyr & 1u) ? 0x008000u : 0u);
                    fw_pack_cmdq_dma_async(desc, 17u, 0u, ple_pa, ping_pong_l1, ple_row_b);
                    ops->push_cmdq_128b(hw, desc);
                    ple_fetches++;
                }
                if (c0_va != 0u) {
                    uint32_t lyr_off = (uint32_t)lyr * ((uint32_t)pages * 4096u);
                    fw_pack_cmdq_dispatch_cores(desc, 0x1u, c0_va + lyr_off, 0u, pages, job_tag);
                    ops->push_cmdq_128b(hw, desc);
                }
            }
            completed_units++;
            if (ops->sample_next_token) {
                cur_tok = ops->sample_next_token(hw, cur_tok);
            } else {
                cur_tok += 1u;
            }
            /* Sub-millisecond Real-Time Preemption: yield cleanly at token boundary if Vision/ISP arrived! */
            if ((t + 1u < iters_toks) && ops->high_prio_sqe_pending && ops->high_prio_sqe_pending(hw)) {
                status = OPENNPU_CQE_STATUS_PREEMPTED_YIELD;
                break;
            }
        }
    } else if (job_type == OPENNPU_JOB_PANO_VISION) {
        /* Panoramic Projection (`OP22`): NV12 -> Phase-Aligned RGB8 Resampling ->
         * On-Chip L2/L1 NN Tensor + Optional Dual-Plane NV12 DDR Display/Bring-Up Writeback */
        uint16_t pano_cfg16 = (uint16_t)((sqe->w[1] >> 16) & 0xFFFFu);
        uint16_t dst_w      = (uint16_t)(stride_q & 0xFFFFu);
        uint16_t dst_h      = (uint16_t)((stride_q >> 16) & 0xFFFFu);
        uint8_t  src_fmt    = (uint8_t)((pano_cfg16 >> 6) & 0x7u);
        uint8_t  dst_fmt    = (uint8_t)((pano_cfg16 >> 9) & 0x7u);
        uint8_t  lens_id    = (uint8_t)((pano_cfg16 >> 3) & 0x7u);
        uint8_t  tgt_id     = (uint8_t)(pano_cfg16 & 0x7u);
        uint64_t calib_pa   = ((uint64_t)(sqe->w[14] & 0xFFu) << 32) | (uint64_t)sqe->w[13];
        uint8_t  rt_ov      = (uint8_t)((sqe->w[14] >> 24) & 0x3u);
        uint8_t  eff_route  = (rt_ov == 0u) ? 3u : (uint8_t)(rt_ov - 1u);

        if (src_fmt > OPENNPU_PANO_SRC_NV12_BT709 ||
            dst_fmt > OPENNPU_PANO_ONCHIP_NORM_Q88 ||
            tgt_id > OPENNPU_PANO_TGT_COARSE_MESH ||
            (lens_id == OPENNPU_PANO_LENS_EXT_SLOT && tgt_id != OPENNPU_PANO_TGT_COARSE_MESH) ||
            (tgt_id == OPENNPU_PANO_TGT_COARSE_MESH && calib_pa == 0ULL)) {
            status = OPENNPU_CQE_STATUS_ERR_BAD_PLAN;
        } else {
            if (raw_stages > 0u && c0_va != 0u) {
                fw_pack_cmdq_core1_pg(desc, 0);
                ops->push_cmdq_128b(hw, desc);
            }
            fw_pack_cmdq_pano_dma(desc, eff_route, pano_cfg16, ext_pa, l1_sram,
                                  (dst_w == 0u) ? 16u : dst_w, (dst_h == 0u) ? 8u : dst_h);
            ops->push_cmdq_128b(hw, desc);
            pano_crc32 = fw_pano_bringup_crc32(sqe);

            if (raw_stages == 0u || c0_va == 0u) {
                /* Standalone DDR NV12 Post-Silicon Bring-Up or Display-Only Projection */
                completed_units = 1u;
            } else {
                fw_pack_cmdq_barrier(desc, 0x4u, 0);
                ops->push_cmdq_128b(hw, desc);
                for (uint8_t s = 0u; s < raw_stages; ++s) {
                    uint32_t step_off = (uint32_t)s * ((uint32_t)pages * 4096u);
                    fw_pack_cmdq_dispatch_cores(desc, 0x3u, c0_va + step_off, c1_va + step_off, pages, job_tag);
                    ops->push_cmdq_128b(hw, desc);
                    if (s + 1u < raw_stages) {
                        fw_pack_cmdq_barrier(desc, 0x3u, 0);
                        ops->push_cmdq_128b(hw, desc);
                    }
                    completed_units++;
                }
            }
        }
    } else {
        status = OPENNPU_CQE_STATUS_ERR_BAD_PLAN;
    }

    fw_pack_cmdq_barrier(desc, 0xFu, 1);
    ops->push_cmdq_128b(hw, desc);
    if (ops->wait_cmdq_barrier) {
        ops->wait_cmdq_barrier(hw);
    }

    uint64_t dt = (ops->read_cycle_counter ? ops->read_cycle_counter(hw) : (t0 + 64ULL)) - t0;
    cqe->w[0] = (uint32_t)job_tag | ((uint32_t)status << 16) | ((uint32_t)mmu_ctx << 24);
    cqe->w[1] = completed_units;
    cqe->w[2] = (uint32_t)(dt & 0xFFFFFFFFULL);
    cqe->w[3] = (uint32_t)((dt >> 32) & 0xFFFFFFFFULL);
    cqe->w[4] = ple_fetches;
    cqe->w[5] = cur_tok;
    cqe->w[6] = pano_crc32;
    cqe->w[7] = 0u;
}

#ifdef OPENNPU_RV32_BAREMETAL
/* Bare-metal RV32IMC entry point when compiled with `riscv32-unknown-elf-gcc` into 16 KB ITCM */
static inline void rv32_wfi(void)
{
    __asm__ volatile ("wfi");
}

void opennpu_rv32_fw_boot_loop(void)
{
    for (;;) {
        rv32_wfi();
    }
}
#endif
