#ifndef OPENNPU_ASIC_CMDQ_H
#define OPENNPU_ASIC_CMDQ_H

/* ============================================================================
 * Rime-reality-NPU (12nm/6nm ASIC) C11 Hardware Command Queue & PLE Prefetch HAL
 *   - Drives `rtl/control/opennpu_cmd_queue.sv` 128-bit ring descriptors:
 *       * Autonomous on-chip RAFT ConvGRU loops (`6..12` iterations, 0 Host IRQ)
 *       * 2D GridSample (`OP18`) & 3x3 Spatial Unfold (`OP19`) DMA kickoffs
 *       * Gemma 4 E2B Async Per-Layer Embedding (PLE) DDR->L1 Prefetch (`OP17`)
 *       * Core 1 Power-Gating (`PD_CORE1` collapse/wake) for Batch=1 Decode
 * ============================================================================ */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPENNPU_ASIC_HW_ID_CORE   0x4E325041U /* "N2PA" 2x1024 ASIC Core ID */
#define OPENNPU_ASIC_CMDQ_MAX_CAP 128U

typedef enum {
    OPENNPU_CMDQ_OP_DISPATCH_CORES = 0x01U,
    OPENNPU_CMDQ_OP_DISPATCH_DMA   = 0x02U,
    OPENNPU_CMDQ_OP_LOOP_BEGIN     = 0x22U,
    OPENNPU_CMDQ_OP_LOOP_END       = 0x23U,
    OPENNPU_CMDQ_OP_HW_BARRIER     = 0x24U,
    OPENNPU_CMDQ_OP_SET_CORE1_PG   = 0x25U,
    OPENNPU_CMDQ_OP_SET_PANO_EXT   = 0x26U
} opennpu_cmdq_op_t;

typedef enum {
    OPENNPU_XBAR_ROUTE_C0    = 0U,
    OPENNPU_XBAR_ROUTE_C1    = 1U,
    OPENNPU_XBAR_ROUTE_BCAST = 2U,
    OPENNPU_XBAR_ROUTE_L2    = 3U
} opennpu_xbar_route_t;

/* Exact 128-bit (4 x uint32_t) hardware command queue descriptor */
typedef struct {
    uint32_t w[4];
} opennpu_cmdq_desc_t;

typedef struct {
    opennpu_cmdq_desc_t entries[OPENNPU_ASIC_CMDQ_MAX_CAP];
    size_t count;
    int active_loop_depth;
    bool core1_asleep;
} opennpu_cmdq_ring_t;

/* Gemma 4 E2B Per-Layer Embedding (PLE) Async Prefetch Context (~2.8B Q4 in DDR) */
typedef struct {
    uint64_t ple_ddr_base_pa;    /* 40-bit LPDDR physical base of Q4 PLE table */
    uint32_t num_layers;         /* e.g., 32 layers */
    uint32_t vocab_size;         /* e.g., 262144 */
    uint32_t embed_bytes_per_tok;/* 16B-aligned Q4+scale row bytes per layer/token */
    uint32_t l1_ping_sram_addr;  /* Ping buffer in Core 0 L1 X0 */
    uint32_t l1_pong_sram_addr;  /* Pong buffer in Core 0 L1 X1 */
} opennpu_ple_async_cfg_t;

void opennpu_cmdq_init(opennpu_cmdq_ring_t *ring);
int opennpu_cmdq_push_cores(opennpu_cmdq_ring_t *ring, uint8_t core_mask,
                            uint32_t c0_table_va, uint32_t c1_table_va,
                            uint16_t pages, uint16_t tag);
int opennpu_cmdq_push_dma(opennpu_cmdq_ring_t *ring, uint8_t dma_opcode,
                          opennpu_xbar_route_t route, uint64_t ddr_pa,
                          uint32_t onchip_addr, uint32_t byte_len_or_queries);
int opennpu_cmdq_push_pano_project(opennpu_cmdq_ring_t *ring,
                                   opennpu_xbar_route_t route,
                                   uint16_t pano_cfg16,
                                   uint64_t src_nv12_pa,
                                   uint32_t onchip_dst_addr,
                                   uint16_t dst_w,
                                   uint16_t dst_h);
int opennpu_cmdq_push_pano_ext(opennpu_cmdq_ring_t *ring,
                               bool enable_override,
                               uint8_t num_views,
                               uint16_t src_w,
                               uint16_t src_h,
                               uint64_t dst_nv12_ddr_pa,
                               uint64_t calib_or_mesh_ddr_pa);
int opennpu_cmdq_push_loop_begin(opennpu_cmdq_ring_t *ring, uint16_t iter_count);
int opennpu_cmdq_push_loop_end(opennpu_cmdq_ring_t *ring);
int opennpu_cmdq_push_barrier(opennpu_cmdq_ring_t *ring, uint8_t wait_mask, bool raise_irq);
int opennpu_cmdq_push_core1_power_gate(opennpu_cmdq_ring_t *ring, bool sleep_core1);

/* High-level turnkey builders for RAFT iterative ConvGRU & Gemma 4 E2B PLE Decode */
int opennpu_cmdq_build_raft_iters(opennpu_cmdq_ring_t *ring, uint16_t gru_iters,
                                  uint64_t l2_corr_base, uint32_t l1_dst_addr,
                                  uint16_t queries_per_iter,
                                  uint32_t gru_c0_table_va, uint32_t gru_c1_table_va,
                                  uint16_t gru_pages);
int opennpu_cmdq_enqueue_gemma4_ple_token(opennpu_cmdq_ring_t *ring,
                                          const opennpu_ple_async_cfg_t *ple,
                                          uint32_t token_id,
                                          const uint32_t *layer_table_vas);

#ifdef __cplusplus
}
#endif
#endif
