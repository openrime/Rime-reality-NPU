/* SPDX-License-Identifier: Apache-2.0 */
#include "opennpu_mem_abi.h"
#include <string.h>

static bool bit_is_set(const uint64_t bm[4], uint32_t idx) {
    return ((bm[idx >> 6] >> (idx & 63U)) & 1ULL) != 0ULL;
}

static void bit_set(uint64_t bm[4], uint32_t idx) {
    bm[idx >> 6] |= (1ULL << (idx & 63U));
}

static void bit_clr(uint64_t bm[4], uint32_t idx) {
    bm[idx >> 6] &= ~(1ULL << (idx & 63U));
}

int opennpu_carveout_init(opennpu_carveout_pool_t *pool, opennpu_alloc_mode_t mode,
                          uint64_t base_pa, uint8_t *virt_base,
                          uint32_t num_segments, uint32_t pa_w) {
    if (!pool || num_segments == 0U || num_segments > OPENNPU_MAX_SLOTS) return -1;
    if ((base_pa & OPENNPU_SEG_MASK) != 0ULL || pa_w < 32U || pa_w > 48U) return -1;
    uint64_t end_pa = base_pa + ((uint64_t)num_segments << OPENNPU_SEG_SHIFT);
    if (end_pa > (1ULL << pa_w)) return -1;

    memset(pool, 0, sizeof(*pool));
    pool->mode           = mode;
    pool->base_phys_addr = base_pa;
    pool->cpu_virt_base  = virt_base;
    pool->total_segments = num_segments;
    pool->pa_w           = pa_w;
    return 0;
}

int opennpu_carveout_alloc_table(opennpu_carveout_pool_t *pool, uint32_t num_slots,
                                 uint32_t ro_slots, struct opennpu_slot_table *out_tbl) {
    if (!pool || !out_tbl || num_slots == 0U || num_slots > pool->total_segments || ro_slots > num_slots)
        return -1;

    memset(out_tbl, 0, sizeof(*out_tbl));
    out_tbl->pa_w = pool->pa_w;

    uint32_t grabbed = 0U;
    uint32_t chosen[OPENNPU_MAX_SLOTS];
    for (uint32_t s = 0U; s < pool->total_segments && grabbed < num_slots; ++s) {
        if (!bit_is_set(pool->bitmap, s)) {
            chosen[grabbed++] = s;
        }
    }
    if (grabbed < num_slots) return -2; /* Out of 16 MiB physical segments */

    bool coherent = (pool->mode == OPENNPU_ALLOC_MODE_IO_COHERENT);
    uint32_t pool_tag = coherent ? OPENNPU_POOL_IO_COHERENT
                      : (pool->mode == OPENNPU_ALLOC_MODE_DMA_HEAP ? OPENNPU_POOL_DMA_HEAP
                                                                   : OPENNPU_POOL_RTOS_CARVEOUT);

    for (uint32_t i = 0U; i < num_slots; ++i) {
        uint32_t seg = chosen[i];
        uint64_t pa  = pool->base_phys_addr + ((uint64_t)seg << OPENNPU_SEG_SHIFT);
        int is_ro    = (i < ro_slots) ? 1 : 0;
        uint32_t mmu = 0U;
        if (opennpu_encode_mmu_entry(pa, is_ro, pool->pa_w, &mmu) != 0) return -3;

        bit_set(pool->bitmap, seg);
        out_tbl->slots[i].phys_addr = pa;
        out_tbl->slots[i].dma_addr  = pa;
        out_tbl->slots[i].slot_idx  = i;
        out_tbl->slots[i].pool_kind = pool_tag;
        out_tbl->slots[i].flags     = (is_ro ? OPENNPU_SLOT_FLAG_RO : 0U)
                                    | (coherent ? OPENNPU_SLOT_FLAG_COHERENT : 0U);
        out_tbl->slots[i].mmu_entry = mmu;
    }
    out_tbl->count = num_slots;
    return 0;
}

int opennpu_carveout_free_table(opennpu_carveout_pool_t *pool,
                                const struct opennpu_slot_table *tbl) {
    if (!pool || !tbl) return -1;
    for (uint32_t i = 0U; i < tbl->count; ++i) {
        uint64_t pa = tbl->slots[i].phys_addr;
        if (pa < pool->base_phys_addr) return -1;
        uint64_t idx = (pa - pool->base_phys_addr) >> OPENNPU_SEG_SHIFT;
        if (idx >= pool->total_segments) return -1;
        bit_clr(pool->bitmap, (uint32_t)idx);
    }
    return 0;
}

int opennpu_carveout_sync_frame(opennpu_carveout_pool_t *pool,
                                const struct opennpu_slot_table *tbl,
                                uint32_t dir) {
    if (!pool || !tbl || (dir != OPENNPU_SYNC_TO_DEVICE && dir != OPENNPU_SYNC_TO_CPU))
        return -1;
    if (pool->mode == OPENNPU_ALLOC_MODE_IO_COHERENT) {
        /* Hardware ACE-Lite / SoC SLC snoops cache lines automatically -> 0 CPU cycle flush! */
        pool->sync_elided_count += 1ULL;
        return 0;
    }
#if defined(__GNUC__) || defined(__clang__)
    __sync_synchronize();
#endif
    return 0;
}
