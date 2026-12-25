#ifndef OPENNPU_HAL_H
#define OPENNPU_HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* OpenNPU v1.0 Wire-ABI hardware constants */
#define OPENNPU_WIRE_MAGIC     0x4E315047U
#define OPENNPU_HW_ID_CORE     0x4E315042U
#define OPENNPU_HW_ID_MMU      0x4E324D55U
#define OPENNPU_CAP_6PORT_40BIT 0x64280100U
#define OPENNPU_HAL_UIO_SIZE 4096U
struct opennpu_slot_table;

/* Zero initialise and bind callbacks. One instance per exclusively locked UIO.
 * Serialize calls. Keep the instance across dispatches to reuse active tables. */
typedef struct {
    void *user;
    uint32_t (*reg_read)(void *, uint32_t);
    int (*reg_write)(void *, uint32_t, uint32_t);
    int (*dma_begin)(void *);
    int (*dma_end)(void *);
    void (*poll_hook)(void *);
    bool no_mmu;             /* explicit legacy UDMABUF only */
    bool no_dma;             /* explicit legacy UDMABUF only */
    bool quarantined;        /* lost ownership or lease, never auto-recover */
    uint32_t recovery_diag, recovery_tag, pending_tag;
    bool poison_pending, late_done, late_drain;
    bool unstable_counter;
    uint32_t poison_va, poison_diag, poison_status;
    bool cached;
    bool mmu_was_enabled;
    bool mmu_reset_seen;
    uint32_t cached_ctx, cached_entries[256];
    uint64_t slot_table_hash;
    bool ctx_valid[4];
    uint64_t ctx_hash[4];
    uint32_t ctx_entries[4][256];
    void (*trace_phase)(void *user, const char *phase);
} opennpu_hal_t;

typedef struct {
    uint32_t table_addr, page_count, tag;
    uint32_t timeout_ms;     /* 0 -> 30 seconds per phase */
    uint64_t poll_limit;     /* 0 -> default */
    bool expect_fault;       /* only for intentional RO poison self-test */
} opennpu_hal_task_t;

typedef struct {
    uint32_t status, mmu_status, done_tag, done_status, first_err_diag;
    uint32_t mmu_fault_status, mmu_fault_va, late_diag, post_status, post_mmu_status;
    uint64_t cycles, fetch_bytes;
    bool armed, started, acked, drained, quiescent, timed_out;
} opennpu_hal_result_t;

/* All integer calls return 0 for success and negative on failure.
 * open_uio returns locked fd and mapping via out-parameters. Caller owns
 * munmap(regs, OPENNPU_HAL_UIO_SIZE) + close(fd). Mock resolution never opens UIO. */
int opennpu_hal_resolve_uio(const char *arg, bool mock, char out_dev[64]);
int opennpu_hal_open_uio(const char *arg, int *fd, volatile uint32_t **regs);
uint32_t opennpu_hal_read32(volatile uint32_t *regs, uint32_t off);
int opennpu_hal_write32(volatile uint32_t *regs, uint32_t off, uint32_t val);
int opennpu_hal_verify_identity(opennpu_hal_t *h, uint32_t ports, uint32_t pa_w);
int opennpu_hal_check_clean_idle(opennpu_hal_t *h);
int opennpu_hal_check_recovery_idle(opennpu_hal_t *h);
bool opennpu_hal_valid_poison_diag(uint32_t done_status, uint32_t first_err_diag);
int opennpu_hal_program_mmu_ctx(opennpu_hal_t *h, const struct opennpu_slot_table *slots,
                             uint32_t ctx, uint32_t pa_w, bool enable_now);
int opennpu_hal_switch_ctx(opennpu_hal_t *h, uint32_t ctx);
int opennpu_hal_disable_mmu(opennpu_hal_t *h);
int opennpu_hal_clear_expected_fault(opennpu_hal_t *h, const opennpu_hal_result_t *r);
/* Authorize ONE subsequent known-clean smoke task to clear sticky FIRST_ERR_DIAG (0x098)
 * after a quiescent task-level core error (STATUS==0, MMU_STATUS==0x400, !quarantined). */
int opennpu_hal_arm_sticky_diag_recovery(opennpu_hal_t *h, const opennpu_hal_result_t *r);
int opennpu_hal_arm_sticky_diag_recovery_from_csr(opennpu_hal_t *h, uint32_t *out_diag,
                                                  uint32_t *out_done_status, uint32_t *out_done_tag);
int opennpu_hal_dispatch_once(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r);
/* Explicit retry of polling only after a timeout. Keep original h/task/r. */
int opennpu_hal_recover_once(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r);
int opennpu_hal_validate_uio_fd(int fd, const char *dev);

#define OPENNPU_HAL_LOG_SIZE 2048U
typedef struct {
    char kind;   /* R read, W write, B begin, E end */
    uint32_t off, val;
    int rc;
} opennpu_hal_tx_t;

typedef struct {
    uint32_t magic, id, cap, status, tag, done_tag, done_status, first_err_diag;
    uint32_t mmu_ctrl, mmu_status, fault_va, tbl[4][256];
    uint32_t table_addr, page_count;
    uint64_t cycles, fetch_bytes;
    bool dma_active, fail_begin, fail_end, fail_start, fail_ack;
    bool timeout, fatal, rejected, wrong_tag, fault, late_fault;
    bool check_write;
    uint32_t write_va, inject_done, inject_diag, late_diag;
    uint32_t ack_delay, late_inflight, ack_left, inflight_left;
    size_t log_count;
    uint64_t dropped;
    opennpu_hal_tx_t log[OPENNPU_HAL_LOG_SIZE];
} opennpu_hal_mock_state_t;

void opennpu_hal_mock_init(opennpu_hal_mock_state_t *m, uint32_t ports, uint32_t pa_w);
uint32_t opennpu_hal_mock_read(void *user, uint32_t off);
int opennpu_hal_mock_write(void *user, uint32_t off, uint32_t val);
int opennpu_hal_mock_begin(void *user);
int opennpu_hal_mock_end(void *user);
opennpu_hal_t opennpu_hal_mock_bind(opennpu_hal_mock_state_t *m);

#ifdef __cplusplus
}
#endif
#endif
