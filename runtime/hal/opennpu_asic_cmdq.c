#include "opennpu_asic_cmdq.h"
#include <string.h>

enum {
    CMDQ_OK = 0,
    CMDQ_ERR_ARG = -1,
    CMDQ_ERR_FULL = -2,
    CMDQ_ERR_LOOP = -3,
    CMDQ_ERR_PG_CONFLICT = -4
};

void opennpu_cmdq_init(opennpu_cmdq_ring_t *ring) {
    if (!ring) return;
    memset(ring, 0, sizeof(*ring));
}

static int push_raw(opennpu_cmdq_ring_t *ring, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    if (!ring) return CMDQ_ERR_ARG;
    if (ring->count >= OPENNPU_ASIC_CMDQ_MAX_CAP) return CMDQ_ERR_FULL;
    ring->entries[ring->count].w[0] = w0;
    ring->entries[ring->count].w[1] = w1;
    ring->entries[ring->count].w[2] = w2;
    ring->entries[ring->count].w[3] = w3;
    ring->count += 1U;
    return CMDQ_OK;
}

int opennpu_cmdq_push_cores(opennpu_cmdq_ring_t *ring, uint8_t core_mask,
                            uint32_t c0_table_va, uint32_t c1_table_va,
                            uint16_t pages, uint16_t tag) {
    if (!ring || (core_mask & 0x3U) == 0U || pages == 0U) return CMDQ_ERR_ARG;
    if (((c0_table_va | c1_table_va) & 0x3FU) != 0U) return CMDQ_ERR_ARG;
    /* Refuse dispatching onto Core 1 while PD_CORE1 is power-gated asleep! */
    if ((core_mask & 0x2U) != 0U && ring->core1_asleep) return CMDQ_ERR_PG_CONFLICT;
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_DISPATCH_CORES | (((uint32_t)core_mask & 0x3U) << 8);
    uint32_t w3 = ((uint32_t)tag << 16) | (uint32_t)pages;
    return push_raw(ring, w0, c0_table_va, c1_table_va, w3);
}

int opennpu_cmdq_push_dma(opennpu_cmdq_ring_t *ring, uint8_t dma_opcode,
                          opennpu_xbar_route_t route, uint64_t ddr_pa,
                          uint32_t onchip_addr, uint32_t byte_len_or_queries) {
    if (!ring || (ddr_pa >> 40) != 0ULL || (onchip_addr >> 24) != 0U) return CMDQ_ERR_ARG;
    if (((ddr_pa | onchip_addr) & 0xFU) != 0U) return CMDQ_ERR_ARG;
    /* Match rtl/control/opennpu_cmd_queue.sv bitfields:
     *   [15:8]=opcode, [17:16]=route, [63:32]=ddr_lo, [87:64]=onchip, [103:96]=ddr_hi */
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_DISPATCH_DMA
                | ((uint32_t)dma_opcode << 8)
                | (((uint32_t)route & 0x3U) << 16);
    uint32_t w1 = (uint32_t)(ddr_pa & 0xFFFFFFFFULL);
    uint32_t w2 = onchip_addr & 0x00FFFFFFU;
    uint32_t w3 = ((byte_len_or_queries & 0xFFFFU) << 16) | ((uint32_t)((ddr_pa >> 32) & 0xFFULL));
    return push_raw(ring, w0, w1, w2, w3);
}

int opennpu_cmdq_push_pano_project(opennpu_cmdq_ring_t *ring,
                                   opennpu_xbar_route_t route,
                                   uint16_t pano_cfg16,
                                   uint64_t src_nv12_pa,
                                   uint32_t onchip_dst_addr,
                                   uint16_t dst_w,
                                   uint16_t dst_h) {
    uint8_t src_fmt = (uint8_t)((pano_cfg16 >> 6) & 0x7U);
    uint8_t dst_fmt = (uint8_t)((pano_cfg16 >> 9) & 0x7U);
    uint8_t lens_id = (uint8_t)((pano_cfg16 >> 3) & 0x7U);
    uint8_t tgt_id  = (uint8_t)(pano_cfg16 & 0x7U);
    if (!ring || dst_w == 0U || dst_h == 0U || (dst_w & 1U) != 0U || (dst_h & 1U) != 0U) return CMDQ_ERR_ARG;
    if ((src_nv12_pa >> 40) != 0ULL || (onchip_dst_addr >> 24) != 0U) return CMDQ_ERR_ARG;
    if (((src_nv12_pa | onchip_dst_addr) & 0xFU) != 0U) return CMDQ_ERR_ARG;
    /* Projector input is strictly NV12 (YUV420); lens slot 2 requires Coarse-Mesh lowering */
    if (src_fmt > 1U || dst_fmt > 2U || (lens_id == 2U && tgt_id != 3U)) return CMDQ_ERR_ARG;
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_DISPATCH_DMA
                | (22U << 8)
                | (((uint32_t)route & 0x3U) << 16)
                | (((uint32_t)dst_w & 0x3FFFU) << 18);
    uint32_t w1 = (uint32_t)(src_nv12_pa & 0xFFFFFFFFULL);
    uint32_t w2 = (((uint32_t)dst_w >> 14) & 0x3U)
                | (onchip_dst_addr & 0x00FFFFFCU)
                | (((uint32_t)(pano_cfg16 & 0xFFU)) << 24);
    uint32_t w3 = ((uint32_t)((src_nv12_pa >> 32) & 0xFFULL))
                | (((uint32_t)((pano_cfg16 >> 8) & 0xFFU)) << 8)
                | ((uint32_t)dst_h << 16);
    return push_raw(ring, w0, w1, w2, w3);
}

int opennpu_cmdq_push_pano_ext(opennpu_cmdq_ring_t *ring,
                               bool enable_override,
                               uint8_t num_views,
                               uint16_t src_w,
                               uint16_t src_h,
                               uint64_t dst_nv12_ddr_pa,
                               uint64_t calib_or_mesh_ddr_pa) {
    if (!ring || (dst_nv12_ddr_pa >> 40) != 0ULL || (calib_or_mesh_ddr_pa >> 40) != 0ULL) return CMDQ_ERR_ARG;
    if ((calib_or_mesh_ddr_pa & 0xFU) != 0ULL) return CMDQ_ERR_ARG;
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_SET_PANO_EXT
                | (enable_override ? (1U << 8) : 0U)
                | (((uint32_t)(num_views & 0xFU)) << 12)
                | ((uint32_t)src_w << 16);
    uint32_t w1 = (uint32_t)(dst_nv12_ddr_pa & 0xFFFFFFFFULL);
    uint32_t w2 = (uint32_t)(calib_or_mesh_ddr_pa & 0xFFFFFFFFULL);
    uint32_t w3 = (uint32_t)src_h
                | ((uint32_t)((dst_nv12_ddr_pa >> 32) & 0xFFULL) << 16)
                | ((uint32_t)((calib_or_mesh_ddr_pa >> 32) & 0xFFULL) << 24);
    return push_raw(ring, w0, w1, w2, w3);
}

int opennpu_cmdq_push_loop_begin(opennpu_cmdq_ring_t *ring, uint16_t iter_count) {
    if (!ring || iter_count == 0U) return CMDQ_ERR_ARG;
    if (ring->active_loop_depth != 0) return CMDQ_ERR_LOOP; /* Single-level HW loop in RTL */
    int rc = push_raw(ring, (uint32_t)OPENNPU_CMDQ_OP_LOOP_BEGIN | ((uint32_t)iter_count << 16), 0U, 0U, 0U);
    if (rc == CMDQ_OK) ring->active_loop_depth = 1;
    return rc;
}

int opennpu_cmdq_push_loop_end(opennpu_cmdq_ring_t *ring) {
    if (!ring || ring->active_loop_depth != 1) return CMDQ_ERR_LOOP;
    int rc = push_raw(ring, (uint32_t)OPENNPU_CMDQ_OP_LOOP_END, 0U, 0U, 0U);
    if (rc == CMDQ_OK) ring->active_loop_depth = 0;
    return rc;
}

int opennpu_cmdq_push_barrier(opennpu_cmdq_ring_t *ring, uint8_t wait_mask, bool raise_irq) {
    if (!ring) return CMDQ_ERR_ARG;
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_HW_BARRIER
                | (((uint32_t)wait_mask & 0xFU) << 8)
                | (raise_irq ? (1U << 15) : 0U);
    return push_raw(ring, w0, 0U, 0U, 0U);
}

int opennpu_cmdq_push_core1_power_gate(opennpu_cmdq_ring_t *ring, bool sleep_core1) {
    if (!ring) return CMDQ_ERR_ARG;
    uint32_t w0 = (uint32_t)OPENNPU_CMDQ_OP_SET_CORE1_PG | (sleep_core1 ? (1U << 8) : 0U);
    int rc = push_raw(ring, w0, 0U, 0U, 0U);
    if (rc == CMDQ_OK) ring->core1_asleep = sleep_core1;
    return rc;
}

int opennpu_cmdq_build_raft_iters(opennpu_cmdq_ring_t *ring, uint16_t gru_iters,
                                  uint64_t l2_corr_base, uint32_t l1_dst_addr,
                                  uint16_t queries_per_iter,
                                  uint32_t gru_c0_table_va, uint32_t gru_c1_table_va,
                                  uint16_t gru_pages) {
    int rc = opennpu_cmdq_push_loop_begin(ring, gru_iters);
    if (rc != CMDQ_OK) return rc;
    /* Step 1: 2D GridSample (OP18) lookup on L2 Correlation Pyramid -> 1-to-2 Broadcast to C0/C1 L1 */
    rc = opennpu_cmdq_push_dma(ring, 18U, OPENNPU_XBAR_ROUTE_BCAST, l2_corr_base, l1_dst_addr, queries_per_iter);
    if (rc != CMDQ_OK) return rc;
    rc = opennpu_cmdq_push_barrier(ring, 0x4U, false); /* Wait GridSample DMA complete */
    if (rc != CMDQ_OK) return rc;
    /* Step 2: Dual-Core W8A16 ConvGRU + SFU Sigmoid/Tanh Flow Residual Update */
    rc = opennpu_cmdq_push_cores(ring, 0x3U, gru_c0_table_va, gru_c1_table_va, gru_pages, 0x10U);
    if (rc != CMDQ_OK) return rc;
    rc = opennpu_cmdq_push_barrier(ring, 0x3U, false); /* Wait Core 0 & Core 1 */
    if (rc != CMDQ_OK) return rc;
    rc = opennpu_cmdq_push_loop_end(ring);
    if (rc != CMDQ_OK) return rc;
    /* Step 3: 3x3 Spatial Unfold (OP19) for Convex 8x Upsampling + Final Completion IRQ */
    rc = opennpu_cmdq_push_dma(ring, 19U, OPENNPU_XBAR_ROUTE_BCAST, l2_corr_base, l1_dst_addr, queries_per_iter);
    if (rc != CMDQ_OK) return rc;
    return opennpu_cmdq_push_barrier(ring, 0x7U, true);
}

int opennpu_cmdq_enqueue_gemma4_ple_token(opennpu_cmdq_ring_t *ring,
                                          const opennpu_ple_async_cfg_t *ple,
                                          uint32_t token_id,
                                          const uint32_t *layer_table_vas) {
    if (!ring || !ple || !layer_table_vas || ple->num_layers == 0U) return CMDQ_ERR_ARG;
    if (token_id >= ple->vocab_size || (ple->embed_bytes_per_tok & 0xFU) != 0U) return CMDQ_ERR_ARG;
    if ((ple->num_layers * 2U + 4U) > (OPENNPU_ASIC_CMDQ_MAX_CAP - ring->count)) return CMDQ_ERR_FULL;

    /* Shut down Core 1 (`PD_CORE1`) to save leakage during DDR-bandwidth-bound Batch=1 Decode */
    int rc = opennpu_cmdq_push_core1_power_gate(ring, true);
    if (rc != CMDQ_OK) return rc;

    uint64_t layer_table_stride = (uint64_t)ple->vocab_size * (uint64_t)ple->embed_bytes_per_tok;

    /* Double-buffered PLE async gather (`OP17`) overlapped with Core 0 W4-g32 matrix decode! */
    for (uint32_t l = 0; l < ple->num_layers; ++l) {
        uint64_t tok_pa = ple->ple_ddr_base_pa
                        + ((uint64_t)l * layer_table_stride)
                        + ((uint64_t)token_id * (uint64_t)ple->embed_bytes_per_tok);
        uint32_t dst_l1 = (l & 1U) ? ple->l1_pong_sram_addr : ple->l1_ping_sram_addr;
        rc = opennpu_cmdq_push_dma(ring, 17U, OPENNPU_XBAR_ROUTE_C0, tok_pa, dst_l1, ple->embed_bytes_per_tok);
        if (rc != CMDQ_OK) return rc;
        rc = opennpu_cmdq_push_barrier(ring, 0x8U, false); /* Wait PLE prefetch ready before layer consumer */
        if (rc != CMDQ_OK) return rc;
        rc = opennpu_cmdq_push_cores(ring, 0x1U, layer_table_vas[l], 0U, 1U, (uint16_t)(l + 1U));
        if (rc != CMDQ_OK) return rc;
    }
    return opennpu_cmdq_push_barrier(ring, 0x9U, true);
}
