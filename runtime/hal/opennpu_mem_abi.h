/* SPDX-License-Identifier: Apache-2.0 */
#ifndef OPENNPU_MEM_ABI_H
#define OPENNPU_MEM_ABI_H

/* ============================================================================
 * Rime-reality-NPU Pure Apache-2.0 Cross-OS Physical Segment & Pluggable Memory ABI
 *   - Replaces legacy FPGA out-of-tree GPL-2.0 Linux kernel module (`opennpu_mem.ko`).
 *   - Defines 16 MiB hardware Segment-MMU descriptors (`opennpu_seg_mmu.sv`) and
 *     an OS-agnostic pluggable physical memory allocator supporting:
 *       1. Bare-Metal / FreeRTOS / Zephyr / QNX Static Carveout (`0` syscalls)
 *       2. Mainline Linux / Android GKI `/dev/dma_heap` (`0` out-of-tree `.ko`)
 *       3. Hardware IO-Coherent SoC ACE-Lite / CHI / SLC pools (`0` cache flushes)
 * ============================================================================ */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__linux__)
#include <linux/types.h>
#include <sys/ioctl.h>
#else
typedef uint32_t __u32;
typedef uint64_t __u64;
#ifndef _IO
#define _IO(type, nr)             (((uint32_t)(type) << 8) | (uint32_t)(nr))
#define _IOR(type, nr, datatype)  _IO(type, nr)
#define _IOW(type, nr, datatype)  _IO(type, nr)
#define _IOWR(type, nr, datatype) _IO(type, nr)
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Hardware 40/48-bit Segment-MMU Geometry (matches `opennpu_seg_mmu.sv`) */
#define OPENNPU_SEG_SHIFT          24U
#define OPENNPU_SEG_SIZE           (1ULL << OPENNPU_SEG_SHIFT) /* 16 MiB per segment */
#define OPENNPU_SEG_MASK           (OPENNPU_SEG_SIZE - 1ULL)
#define OPENNPU_MAX_SLOTS          256U                        /* 256 x 16 MiB = 4 GiB VA/ctx */
#define OPENNPU_OS_MIN_AVAIL_BYTES (512ULL * 1024ULL * 1024ULL)

#define OPENNPU_PA_W_ZCU102        40U
#define OPENNPU_PA_W_ASIC_DEFAULT  40U
#define OPENNPU_PA_W_VU13P         48U

/* Segment pool provenance tags */
#define OPENNPU_POOL_NONE          0U
#define OPENNPU_POOL_LOW_CMA       1U
#define OPENNPU_POOL_LOW_PAGE      2U
#define OPENNPU_POOL_HIGH_DDR      3U
#define OPENNPU_POOL_RTOS_CARVEOUT 4U /* Bare-metal / RTOS static DDR carveout */
#define OPENNPU_POOL_DMA_HEAP      5U /* Mainline Linux /dev/dma_heap */
#define OPENNPU_POOL_IO_COHERENT   6U /* SoC ACE-Lite / SLC hardware coherent */

/* Segment protection flags */
#define OPENNPU_SLOT_FLAG_RO       (1U << 0)
#define OPENNPU_SLOT_FLAG_COHERENT (1U << 1)

/* Cache ownership transition directions (no-op when OPENNPU_SLOT_FLAG_COHERENT is set) */
#define OPENNPU_SYNC_TO_DEVICE     0U
#define OPENNPU_SYNC_TO_CPU        1U

struct opennpu_alloc_req {
    __u32 num_slots;
    __u32 ro_slots;
    __u32 pa_w;
    __u32 flags;
    __u32 allocated_slots;
};

struct opennpu_slot_info {
    __u64 phys_addr;
    __u64 dma_addr;
    __u32 slot_idx;
    __u32 pool_kind;
    __u32 flags;
    __u32 mmu_entry;
};

struct opennpu_slot_table {
    __u32 count;
    __u32 pa_w;
    struct opennpu_slot_info slots[OPENNPU_MAX_SLOTS];
};

struct opennpu_sync_req {
    __u32 slot_idx;
    __u32 dir;
    __u32 offset;
    __u32 size;
};

/* Legacy transport ioctl numbers retained purely for ABI compatibility */
#define OPENNPU_MEM_IOC_MAGIC      'T'
#define OPENNPU_MEM_IOC_ALLOC      _IOWR(OPENNPU_MEM_IOC_MAGIC, 0x01, struct opennpu_alloc_req)
#define OPENNPU_MEM_IOC_GET_SLOTS  _IOR(OPENNPU_MEM_IOC_MAGIC,  0x02, struct opennpu_slot_table)
#define OPENNPU_MEM_IOC_SYNC       _IOW(OPENNPU_MEM_IOC_MAGIC,  0x03, struct opennpu_sync_req)
#define OPENNPU_MEM_IOC_FREE       _IO(OPENNPU_MEM_IOC_MAGIC,   0x04)
#define OPENNPU_MEM_IOC_DMA_BEGIN  _IO(OPENNPU_MEM_IOC_MAGIC,   0x05)
#define OPENNPU_MEM_IOC_DMA_END    _IO(OPENNPU_MEM_IOC_MAGIC,   0x06)

static inline int opennpu_encode_mmu_entry(
    __u64 phys_addr,
    int read_only,
    __u32 pa_w,
    __u32 *out_entry
) {
    __u64 pa_limit;
    __u64 base_hi;
    if (!out_entry || pa_w < 32U || pa_w > 48U) {
        return -1;
    }
    if ((phys_addr & OPENNPU_SEG_MASK) != 0ULL) {
        return -1;
    }
    pa_limit = (1ULL << pa_w);
    if (phys_addr >= pa_limit) {
        return -1;
    }
    base_hi = phys_addr >> OPENNPU_SEG_SHIFT;
    if ((base_hi & ~0xFFFFFFULL) != 0ULL) {
        return -1;
    }
    *out_entry = (1U << 31) | ((read_only ? 1U : 0U) << 30) | (__u32)base_hi;
    return 0;
}

static inline int opennpu_has_os_headroom(
    __u64 avail_pages,
    __u64 req_pages,
    __u64 min_avail_pages
) {
    if (avail_pages < min_avail_pages) {
        return 0;
    }
    return ((avail_pages - min_avail_pages) >= req_pages) ? 1 : 0;
}

/* ============================================================================
 * 2. Pure Apache-2.0 Pluggable Carveout / IO-Coherent Segment Allocator
 *    Enables zero-driver RTOS / QNX / Bare-Metal & Linux DMA-Heap operation!
 * ============================================================================ */
typedef enum {
    OPENNPU_ALLOC_MODE_CARVEOUT    = 0, /* Static 16 MiB-aligned physical DDR region */
    OPENNPU_ALLOC_MODE_IO_COHERENT = 1, /* Hardware ACE-Lite / SLC coherent carveout */
    OPENNPU_ALLOC_MODE_DMA_HEAP    = 2  /* Mainline Linux /dev/dma_heap (0 custom .ko) */
} opennpu_alloc_mode_t;

typedef struct {
    opennpu_alloc_mode_t mode;
    uint64_t base_phys_addr;      /* Must be 16 MiB aligned */
    uint8_t *cpu_virt_base;       /* Direct mapped CPU pointer (RTOS / mmap) */
    uint32_t total_segments;      /* 1..OPENNPU_MAX_SLOTS */
    uint32_t pa_w;                /* 40-bit default on 12nm/6nm ASIC */
    uint64_t bitmap[4];           /* 256-bit free/used segment bitmap */
    uint64_t sync_elided_count;   /* Telemetry: cache flushes elided by IO coherency */
} opennpu_carveout_pool_t;

int opennpu_carveout_init(opennpu_carveout_pool_t *pool, opennpu_alloc_mode_t mode,
                          uint64_t base_pa, uint8_t *virt_base,
                          uint32_t num_segments, uint32_t pa_w);

int opennpu_carveout_alloc_table(opennpu_carveout_pool_t *pool, uint32_t num_slots,
                                 uint32_t ro_slots, struct opennpu_slot_table *out_tbl);

int opennpu_carveout_free_table(opennpu_carveout_pool_t *pool,
                                const struct opennpu_slot_table *tbl);

/* Zero-syscall cache boundary helper: no-op on IO-coherent ACE-Lite/SLC pools */
int opennpu_carveout_sync_frame(opennpu_carveout_pool_t *pool,
                                const struct opennpu_slot_table *tbl,
                                uint32_t dir);

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_MEM_ABI_H */
