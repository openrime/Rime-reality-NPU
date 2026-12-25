/* SPDX-License-Identifier: Apache-2.0 */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "opennpu_mem_abi.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    opennpu_carveout_pool_t pool;
    struct opennpu_slot_table tbl;

    /* 1. Initialize 1 GiB (64 x 16 MiB) IO-Coherent RTOS/SoC Carveout @ 0x8000_0000 */
    assert(opennpu_carveout_init(&pool, OPENNPU_ALLOC_MODE_IO_COHERENT,
                                 0x80000000ULL, NULL, 64U, 40U) == 0);

    /* 2. Allocate 8 segments (4 RO weight segments + 4 RW activation/KV segments) */
    assert(opennpu_carveout_alloc_table(&pool, 8U, 4U, &tbl) == 0);
    assert(tbl.count == 8U);
    assert((tbl.slots[0].flags & OPENNPU_SLOT_FLAG_RO) != 0U);
    assert((tbl.slots[0].flags & OPENNPU_SLOT_FLAG_COHERENT) != 0U);
    assert((tbl.slots[4].flags & OPENNPU_SLOT_FLAG_RO) == 0U);
    assert(tbl.slots[0].mmu_entry == ((1U << 31) | (1U << 30) | 0x80U));

    /* 3. Verify IO-coherent frame sync elides CPU cache flush syscalls */
    assert(opennpu_carveout_sync_frame(&pool, &tbl, OPENNPU_SYNC_TO_DEVICE) == 0);
    assert(pool.sync_elided_count == 1ULL);

    /* 4. Free segments and confirm re-allocation starts cleanly at base */
    assert(opennpu_carveout_free_table(&pool, &tbl) == 0);
    assert(opennpu_carveout_alloc_table(&pool, 2U, 1U, &tbl) == 0);
    assert(tbl.slots[0].phys_addr == 0x80000000ULL);

    printf("[PASS] test_opennpu_allocator (Pure Apache-2.0 Carveout & IO-Coherent Segment Pool)\n");
    return 0;
}
