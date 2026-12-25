#ifndef OPENNPU_RUNNER_H
#define OPENNPU_RUNNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "opennpu_hal.h"
#include "opennpu_power.h"
#include "opennpu_mem_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* core Core CSR offsets (0x000..0x0FF) */
#define OPENNPU_CORE_REG_CTRL        0x000U
#define OPENNPU_CORE_REG_STATUS      0x004U
#define OPENNPU_CORE_REG_DONE_TAG    0x008U
#define OPENNPU_CORE_REG_DONE_STATUS 0x00CU
#define OPENNPU_CORE_REG_FATAL       0x010U
#define OPENNPU_CORE_REG_MAGIC       0x014U
#define OPENNPU_CORE_REG_TABLE_ADDR  0x030U
#define OPENNPU_CORE_REG_PAGE_COUNT  0x034U
#define OPENNPU_CORE_REG_TASK_TAG    0x038U
#define OPENNPU_CORE_REG_CYCLES_LO      0x080U
#define OPENNPU_CORE_REG_CYCLES_HI      0x084U
#define OPENNPU_CORE_REG_FIRST_ERR_DIAG 0x098U /* Sticky first-error diagnostic CSR (read-only) */

#define OPENNPU_CORE_STAT_BUSY       (1U << 0)
#define OPENNPU_CORE_STAT_DONE       (1U << 1)
#define OPENNPU_CORE_STAT_FATAL      (1U << 2)
#define OPENNPU_CORE_STAT_REJECTED   (1U << 3)

/* MMU Hardware Segment MMU CSR offsets (0x100..0x7FF, matches opennpu_axi4_seg_mmu.sv) */
#define OPENNPU_MMU_REG_ID          0x100U
#define OPENNPU_MMU_REG_CAP         0x104U
#define OPENNPU_MMU_REG_CTRL        0x108U
#define OPENNPU_MMU_REG_STATUS      0x10CU
#define OPENNPU_MMU_REG_FAULT_VA    0x110U
#define OPENNPU_MMU_TBL_BASE        0x400U

#define OPENNPU_MMU_STAT_FAULT      (1U << 0)
#define OPENNPU_MMU_STAT_CORE_BUSY  (1U << 1)
#define OPENNPU_MMU_STAT_INFLIGHT   (1U << 2)
#define OPENNPU_MMU_STAT_INIT_DONE  (1U << 10)

typedef enum {
    OPENNPU_MEM_BACKEND_UDMABUF     = 0, /* Legacy 160M/560M single-CMA, seg_enable=0 bypass */
    OPENNPU_MEM_BACKEND_DRIVER = 1  /* 40/48-bit 3-pool 16 MiB Segment MMU */
} opennpu_mem_backend_t;

typedef enum {
    OPENNPU_RUN_OK             = 0,
    OPENNPU_RUN_ERR_ARG        = -1,
    OPENNPU_RUN_ERR_IO         = -2,
    OPENNPU_RUN_ERR_ALIGN      = -3,
    OPENNPU_RUN_ERR_PA_RANGE   = -4,
    OPENNPU_RUN_ERR_MMU_INIT   = -5,
    OPENNPU_RUN_ERR_MMU_FAULT  = -6,
    OPENNPU_RUN_ERR_CORE_FATAL  = -7,
    OPENNPU_RUN_ERR_TIMEOUT     = -8,
    OPENNPU_RUN_ERR_BUF_SMALL   = -9,
    OPENNPU_RUN_ERR_CORE_STATUS = -10
} opennpu_run_status_t;

/* Abstract register + memory transport (board UIO/ioctl or deterministic host mock) */
typedef struct opennpu_ops {
    uint32_t (*reg_read)(void *user, uint32_t offset);
    int      (*reg_write)(void *user, uint32_t offset, uint32_t val);
    int      (*sync_slot)(void *user, uint32_t slot_idx, uint32_t dir, uint32_t off, uint32_t sz);
    void    *user;
    /* Driver-level DMA quarantine hooks (mandatory for OPENNPU_MEM_BACKEND_DRIVER) */
    int      (*dma_begin)(void *user);
    int      (*dma_end)(void *user);
} opennpu_ops_t;

typedef struct {
    opennpu_mem_backend_t            backend;
    uint32_t                    pa_w;          /* 40 (ZCU102) or 48 (VU13P) */
    uint32_t                    active_ctx;    /* 0..3 */
    uint32_t                    decode_steps;  /* Number of token decode dispatches */
    double                      total_gops;    /* For gops_per_w calculation */
    const char                 *hwmon_root;    /* NULL -> "/sys/class/hwmon" */
    struct opennpu_slot_table   slots;         /* Populated from opennpu_mem.ko or mock */
    uint32_t                    udmabuf_phys;  /* Used when backend == UDMABUF */
    uint32_t                    udmabuf_size;
    const uint8_t              *output_bytes;  /* Output buffer to hash for sha256 receipt */
    size_t                      output_len;
} opennpu_run_cfg_t;

typedef struct {
    opennpu_run_status_t status;
    opennpu_mem_backend_t backend;
    uint32_t        pa_w;
    uint32_t        active_ctx;
    uint32_t        slot_count;
    uint32_t        ro_slot_count;
    uint64_t        cycles;
    double          wall_ms;
    double          tok_s;
    char            sha256[65];
    uint32_t        mmu_faults;
    uint32_t        mmu_fault_va;
    uint32_t        done_status;
    uint32_t        first_err_diag;
    uint64_t        weight_sync_calls;
    uint64_t        decode_weight_sync_calls;
    uint64_t        act_sync_calls;
    double          power_w;
    double          energy_mj;
    double          gops_per_w;
    double          tok_per_w;
    bool            power_degraded;
} opennpu_run_result_t;

/* Parse --mem-backend CLI value ("opennpu_mem" or "udmabuf") */
opennpu_run_status_t opennpu_parse_backend(const char *name, opennpu_mem_backend_t *out);

/* Program Segment MMU context table (validates alignment, PA_W, init_done) */
opennpu_run_status_t opennpu_program_mmu(
    const opennpu_ops_t             *ops,
    const struct opennpu_slot_table *slots,
    uint32_t                       ctx_id,
    uint32_t                       pa_w,
    bool                           enable_now
);

/* Switch active context (0..3) while core is idle */
opennpu_run_status_t opennpu_switch_ctx(const opennpu_ops_t *ops, uint32_t ctx_id);

/* Execute full resident load + decode loop with integrated INA226 power & SHA-256 receipt */
opennpu_run_status_t opennpu_execute(
    const opennpu_ops_t     *ops,
    const opennpu_run_cfg_t *cfg,
    opennpu_run_result_t    *out
);

/* Format unified JSON receipt */
opennpu_run_status_t opennpu_format_json(
    const opennpu_run_result_t *res,
    char                     *buf,
    size_t                    buf_sz,
    size_t                   *out_len
);

/* Pure C11 FIPS 180-4 SHA-256 hex digest helper */
void opennpu_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]);

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_RUNNER_H */
