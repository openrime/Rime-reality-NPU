#define _POSIX_C_SOURCE 200809L

#include "opennpu_hal.h"
#include "opennpu_lifecycle.h"
#include "opennpu_mem_abi.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

/* Keep return values compatible with opennpu_run_status_t without linking a runner. */
enum {
    ARG = -1, IO = -2, ALIGN = -3, RANGE = -4, INIT = -5, MMU_FAULT = -6,
    CORE_FATAL = -7, TIMEOUT = -8, CORE_STATUS = -10
};
enum {
    CTRL = 0x000, STATUS = 0x004, DONE_TAG = 0x008, DONE_STATUS = 0x00c,
    FATAL = 0x010, MAGIC = 0x014, TABLE = 0x030, PAGES = 0x034, TAG = 0x038,
    CYCLES = 0x080, FETCH = 0x090, DIAG = 0x098,
    ID = 0x100, CAP = 0x104, MMU_CTRL = 0x108, MMU_STATUS = 0x10c,
    FAULT_VA = 0x110, WINDOW = 0x400,
    BUSY = 1, DONE = 2, FATAL_BIT = 4, REJECTED = 8, ACK_PENDING = 16,
    INIT_DONE = 0x400, FAULT = 1, CORE_BUSY = 2, INFLIGHT = 4,
    RO_WRITE_FAULT = 0x31, FAULT_CLEAR = 8
};

static const char uio_root[] = "/sys/class/uio";

/* OpenNPU v1.0 Wire-ABI hardware constant. The prebuilt image also
 * exposes the compatibility name. Count both names for uniqueness. */
static const char *const OPENNPU_UIO_COMPAT_NAMES[] = {"opennpu", "n1pb"};

static bool matches_uio_name(const char *name) {
    for (size_t i = 0; i < sizeof(OPENNPU_UIO_COMPAT_NAMES) / sizeof(OPENNPU_UIO_COMPAT_NAMES[0]); ++i)
        if (!strcmp(name, OPENNPU_UIO_COMPAT_NAMES[i])) return true;
    return false;
}

static bool valid_dev(const char *dev) {
    if (!dev || strncmp(dev, "/dev/uio", 8) || !dev[8] || strlen(dev) >= 64U) return false;
    return strspn(dev + 8, "0123456789") == strlen(dev + 8);
}

/* Count reserved indices during discovery too. A second match anywhere
 * makes the mapping ambiguous, including for an explicit request. */
static bool usable_dev(const char *dev) {
    return valid_dev(dev) && dev[8] != '0' && (dev[9] || dev[8] >= '4');
}

/* Read one bounded sysfs attribute. Reject truncated values and embedded NUL. */
static int attr(const char *root, const char *dev, const char *key, char value[64]) {
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%s/%s/%s", root, dev + 5, key);
    if (n < 0 || (size_t)n >= sizeof(path)) return IO;
    FILE *fp = fopen(path, "rb");
    if (!fp) return IO;
    size_t len = fread(value, 1, 64, fp);
    bool ok = !ferror(fp) && len && len < 64 && !memchr(value, 0, len);
    if (fclose(fp) || !ok) return IO;
    if (value[len - 1] == '\n') --len;
    value[len] = 0;
    return len ? 0 : IO;
}

int opennpu_hal_resolve_uio(const char *arg, bool mock, char out_dev[64]) {
    if (!arg || !out_dev) return ARG;
    bool automatic = !strcmp(arg, "auto");
    if (!automatic && !usable_dev(arg)) return ARG;
    const char *root = mock ? getenv("OPENNPU_UIO_SYSFS_ROOT") : uio_root;
    if (!root || !*root) {
        strcpy(out_dev, automatic ? "/dev/uio_mock_opennpu" : arg);
        return 0;
    }
    char name[64];
    char selected[64] = {0};
    DIR *d = opendir(root);
    if (!d) return IO;
    unsigned found = 0;
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(d);
        if (!e) break;
        char dev[64];
        int n = snprintf(dev, sizeof(dev), "/dev/%s", e->d_name);
        if (n <= 0 || (size_t)n >= sizeof(dev) || !valid_dev(dev)) continue;
        if (attr(root, dev, "name", name)) {
            (void)closedir(d);
            return IO;
        }
        if (matches_uio_name(name)) {
            ++found;
            strcpy(selected, dev);
        }
    }
    int err = errno;
    if (closedir(d) || err) return IO;
    if (found != 1) {
        fprintf(stderr, "opennpu: %u %sUIO devices\n", found, found ? "ambiguous " : "");
        return IO;
    }
    if (!usable_dev(selected) || (!automatic && strcmp(arg, selected))) {
        fprintf(stderr, "REFUSING %s (unique OpenNPU device is %s, indices 0..3 reserved)\n", arg, selected);
        return IO;
    }
    strcpy(out_dev, selected);
    return 0;
}

static int map_value(const char *dev, const char *key, uint64_t *out) {
    char text[64], *end;
    if (attr(uio_root, dev, key, text) || !strchr("0123456789", text[0])) return IO;
    errno = 0;
    *out = strtoull(text, &end, 0);
    return errno || *end ? IO : 0;
}

static bool same_device(const struct stat *st, const char *dev) {
    char value[64], expected[64];
    uint64_t addr, size, offset;
    snprintf(expected, sizeof(expected), "%u:%u", major(st->st_rdev), minor(st->st_rdev));
    return S_ISCHR(st->st_mode) &&
           !attr(uio_root, dev, "name", value) && matches_uio_name(value) &&
           !attr(uio_root, dev, "dev", value) && !strcmp(value, expected) &&
           !map_value(dev, "maps/map0/addr", &addr) && addr == UINT64_C(0xa0000000) &&
           !map_value(dev, "maps/map0/size", &size) && size == OPENNPU_HAL_UIO_SIZE &&
           !map_value(dev, "maps/map0/offset", &offset) && !offset;
}

int opennpu_hal_validate_uio_fd(int fd, const char *dev) {
    struct stat st;
    if (!usable_dev(dev) || fd < 0 || fstat(fd, &st) || !same_device(&st, dev)) return IO;
    return flock(fd, LOCK_EX | LOCK_NB) ? IO : 0;
}

static int map_uio_locked(const char *arg, int *fd, volatile uint32_t **regs) {
    if (!fd || !regs) return ARG;
    *fd = -1;
    *regs = NULL;
    char dev[64];
    struct stat st;
    if (opennpu_hal_resolve_uio(arg, false, dev) ||
        lstat(dev, &st) || !same_device(&st, dev)) return IO;
    int f = open(dev, O_RDWR | O_SYNC | O_CLOEXEC | O_NOFOLLOW);
    if (f < 0) return IO;
    if (!opennpu_hal_validate_uio_fd(f, dev)) {
        void *p = mmap(NULL, OPENNPU_HAL_UIO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
        if (p != MAP_FAILED) {
            *regs = p;
            *fd = f;
            return 0;
        }
    }
    close(f);
    return IO;
}

/* Serialize new opens against board teardown, including the gap between
 * dropping its UIO fd and removing the overlay. Once mapped, the exclusive
 * UIO flock itself excludes the board_down guard for the client lifetime. */
static int begin_uio_open(const char *state_dir) {
    int dir = open(state_dir, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY);
    if (dir >= 0 && flock(dir, LOCK_SH | LOCK_NB)) {
        close(dir);
        return -1;
    }
    return dir;
}

int opennpu_hal_open_uio(const char *arg, int *fd, volatile uint32_t **regs) {
    if (!fd || !regs) return ARG;
    *fd = -1;
    *regs = NULL;
    int dir = begin_uio_open(opennpu_state_dir());
    if (dir < 0) return IO;
    int rc = map_uio_locked(arg, fd, regs);
    close(dir);
    return rc;
}

static inline void device_barrier(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    atomic_thread_fence(memory_order_seq_cst);
#endif
}

uint32_t opennpu_hal_read32(volatile uint32_t *regs, uint32_t off) {
    if (!regs || off >= OPENNPU_HAL_UIO_SIZE || (off & 3)) return UINT32_MAX;
    device_barrier();
    uint32_t value = regs[off / 4];
    device_barrier();
    return value;
}

int opennpu_hal_write32(volatile uint32_t *regs, uint32_t off, uint32_t val) {
    if (!regs || off >= OPENNPU_HAL_UIO_SIZE || (off & 3)) return ARG;
    device_barrier();
    regs[off / 4] = val;
    device_barrier();
    return 0;
}

static uint32_t rd(opennpu_hal_t *h, uint32_t reg) {
    return h->reg_read(h->user, reg);
}

static int wr(opennpu_hal_t *h, uint32_t reg, uint32_t val) {
    return h->reg_write(h->user, reg, val) ? IO : 0;
}

static uint32_t capability(uint32_t ports, uint32_t pa_w) {
    return (ports << 28) | (4U << 24) | (pa_w << 16) | 256U;
}

int opennpu_hal_verify_identity(opennpu_hal_t *h, uint32_t ports, uint32_t pa_w) {
    if (!h || !h->reg_read || (ports && ports != 4 && ports != 6) ||
        (pa_w != 40 && pa_w != 48)) return ARG;
    if (rd(h, MAGIC) != OPENNPU_HW_ID_CORE || rd(h, ID) != OPENNPU_HW_ID_MMU ||
        !(rd(h, MMU_STATUS) & INIT_DONE)) return INIT;
    uint32_t cap = rd(h, CAP);
    if (!ports) ports = cap >> 28;
    if ((ports != 4 && ports != 6) || cap != capability(ports, pa_w)) return RANGE;
    return 0;
}

static uint32_t mmu_status(opennpu_hal_t *h) {
    return h->no_mmu ? INIT_DONE : rd(h, MMU_STATUS);
}

static int idle_gate(opennpu_hal_t *h, uint32_t status, uint32_t mst,
                     uint32_t diag, bool allow_recovery) {
    if (h->quarantined || h->poison_pending) return IO;
    if (mst & FAULT) return MMU_FAULT;
    if ((status & 0x1fU) || (mst & 0x407U) != INIT_DONE) return IO;
    /* A validated RO self-test leaves the old DMA write diagnostic sticky
     * until the next START. This exception is local to that one owner. */
    if (allow_recovery && h->recovery_diag)
        return diag == h->recovery_diag && rd(h, DONE_TAG) == h->recovery_tag ? 0 : IO;
    return diag ? CORE_STATUS : 0;
}

static int check_idle(opennpu_hal_t *h, bool allow_recovery) {
    if (!h || !h->reg_read) return ARG;
    uint32_t st = rd(h, STATUS);
    uint32_t mst = mmu_status(h);
    return idle_gate(h, st, mst, rd(h, DIAG), allow_recovery);
}

int opennpu_hal_check_clean_idle(opennpu_hal_t *h) {
    return check_idle(h, false);
}

int opennpu_hal_check_recovery_idle(opennpu_hal_t *h) {
    return check_idle(h, true);
}

static int checked_write(opennpu_hal_t *h, uint32_t reg, uint32_t value) {
    if (wr(h, reg, value) || rd(h, reg) != value) return IO;
    return 0;
}

static uint32_t active_ctrl(uint32_t ctx) {
    return (ctx << 4) | (ctx << 1) | 1U;
}

int opennpu_hal_switch_ctx(opennpu_hal_t *h, uint32_t ctx) {
    if (!h || !h->reg_read || !h->reg_write || h->no_mmu || ctx > 3) return ARG;
    int rc = check_idle(h, true);
    if (rc) return rc;
    uint32_t ctrl = rd(h, MMU_CTRL);
    if (h->mmu_reset_seen || (h->mmu_was_enabled && !(ctrl & 1U))) {
        /* Unexpected loss of MMU enable (external PL reset cleared all 4 HW banks).
         * Latch mmu_reset_seen until a full program_mmu_ctx() reprograms and verifies a bank. */
        h->cached = false;
        h->mmu_was_enabled = false;
        h->mmu_reset_seen = true;
        memset(h->ctx_valid, 0, sizeof(h->ctx_valid));
        return IO;
    }
    h->cached = false;
    rc = checked_write(h, MMU_CTRL, active_ctrl(ctx));
    if (rc) return rc;
    h->mmu_was_enabled = true;
    if (h->ctx_valid[ctx]) {
        h->cached_ctx = ctx;
        h->slot_table_hash = h->ctx_hash[ctx];
        memcpy(h->cached_entries, h->ctx_entries[ctx], sizeof(h->cached_entries));
        h->cached = true;
    }
    return 0;
}

int opennpu_hal_disable_mmu(opennpu_hal_t *h) {
    if (!h || !h->reg_read || !h->reg_write || h->no_mmu) return ARG;
    int rc = opennpu_hal_check_clean_idle(h);
    if (rc) return rc;
    h->cached = false;
    h->mmu_was_enabled = false;
    /* Preserve mmu_reset_seen if latched: disable_mmu() does not verify a fresh 256-entry bank. */
    memset(h->ctx_valid, 0, sizeof(h->ctx_valid));
    return checked_write(h, MMU_CTRL, 0);
}

int opennpu_hal_program_mmu_ctx(opennpu_hal_t *h, const struct opennpu_slot_table *slots,
                             uint32_t ctx, uint32_t pa_w, bool enable_now) {
    if (!h || !h->reg_read || !h->reg_write || h->no_mmu || !slots || ctx > 3 ||
        !slots->count || slots->count > 256 || (pa_w != 40 && pa_w != 48)) return ARG;
    if (slots->pa_w && slots->pa_w != pa_w) return RANGE;
    /* Validate all entries before exposing even a partial change to hardware.
     * Include permissions. A hash hit still needs an exact comparison. */
    uint32_t entries[256] = {0};
    uint64_t hash = UINT64_C(14695981039346656037);
    for (uint32_t i = 0; i < slots->count; ++i) {
        uint64_t pa = slots->slots[i].phys_addr;
        if (pa & OPENNPU_SEG_MASK) return ALIGN;
        int ro = !!(slots->slots[i].flags & OPENNPU_SLOT_FLAG_RO);
        if (opennpu_encode_mmu_entry(pa, ro, pa_w, &entries[i])) return RANGE;
        hash = (hash ^ entries[i]) * UINT64_C(1099511628211);
    }
    int rc = opennpu_hal_verify_identity(h, 0, pa_w);
    if (rc) return rc;
    rc = check_idle(h, true);
    if (rc) return rc;
    uint32_t ctrl = rd(h, MMU_CTRL);
    /*
     * Never trust cached HW context tables when translation is unexpectedly
     * disabled (MMU_CTRL[0]==0): an external PL reset clears MMU_CTRL and all
     * four Seg-MMU SRAM banks in RTL (opennpu_seg_mmu.sv), so invalidate all
     * cached contexts and force a full 256-entry readback-verified reprogram.
     */
    if (!(ctrl & 1U)) {
        if (h->mmu_was_enabled) h->mmu_reset_seen = true;
        h->cached = false;
        h->mmu_was_enabled = false;
        memset(h->ctx_valid, 0, sizeof(h->ctx_valid));
    }
    bool ctx_match = h->ctx_valid[ctx] && hash == h->ctx_hash[ctx] &&
                     !memcmp(h->ctx_entries[ctx], entries, sizeof(entries));
    if (ctx_match) {
        if (enable_now) {
            if (ctrl == active_ctrl(ctx)) {
                h->cached_ctx = ctx;
                h->slot_table_hash = hash;
                memcpy(h->cached_entries, entries, sizeof(entries));
                h->cached = true;
                return 0;
            }
            /* Warm context switch: table is already verified in HW ctx, switch via 1 CSR write. */
            return opennpu_hal_switch_ctx(h, ctx);
        }
        h->cached = false;
        if (((ctrl >> 4) & 3U) != ctx) {
            if (checked_write(h, MMU_CTRL, (ctrl & 7U) | (ctx << 4))) return IO;
        }
        return 0;
    }

    h->cached = false;
    h->ctx_valid[ctx] = false;
    if (checked_write(h, MMU_CTRL, (ctrl & 7U) | (ctx << 4))) return IO;
    /* Also invalidate and verify every trailing entry of a shorter image. */
    for (unsigned i = 0; i < 256; ++i)
        if (checked_write(h, WINDOW + 4U*i, entries[i])) return IO;
    h->ctx_hash[ctx] = hash;
    memcpy(h->ctx_entries[ctx], entries, sizeof(entries));
    h->ctx_valid[ctx] = true;
    if (enable_now) {
        h->mmu_reset_seen = false;
        rc = opennpu_hal_switch_ctx(h, ctx);
        if (rc) return rc;
    }
    return 0;
}

static bool valid_task(uint32_t addr, uint32_t count, uint32_t tag) {
    /* Task table geometry: 128 B per page, table aligned to 64 B. */
    return count && !(addr & 63U) && tag <= UINT16_MAX &&
           addr + (uint64_t)count * 128U <= (UINT64_C(1) << 32);
}

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return UINT64_MAX;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static uint64_t deadline(const opennpu_hal_task_t *task) {
    uint64_t ms = task->timeout_ms ? task->timeout_ms : 30000;
    uint64_t start = now_ns();
    return start == UINT64_MAX ? 0 : start + ms * 1000000U;
}

static uint64_t poll_budget(const opennpu_hal_task_t *task) {
    return task->poll_limit ? task->poll_limit : UINT64_C(100000000);
}

static uint32_t sample_mmu(opennpu_hal_t *h, opennpu_hal_result_t *r) {
    uint32_t mst = mmu_status(h);
    if ((mst & FAULT) && !r->mmu_fault_status) {
        r->mmu_fault_status = mst;
        r->mmu_fault_va = rd(h, FAULT_VA);
    }
    return mst;
}

static uint64_t read_counter(opennpu_hal_t *h, uint32_t low_reg) {
    uint32_t hi = rd(h, low_reg + 4);
    uint32_t lo = rd(h, low_reg);
    if (rd(h, low_reg + 4) != hi) h->unstable_counter = true;
    return ((uint64_t)hi << 32) | lo;
}

static void trace(opennpu_hal_t *h, const char *phase) {
    if (h->trace_phase) h->trace_phase(h->user, phase);
}

static void snapshot(opennpu_hal_t *h, opennpu_hal_result_t *r) {
    r->mmu_status = sample_mmu(h, r);
    r->done_tag = rd(h, DONE_TAG);
    r->done_status = rd(h, DONE_STATUS);
    r->first_err_diag = rd(h, DIAG);
    r->cycles = read_counter(h, CYCLES);
    r->fetch_bytes = read_counter(h, FETCH);
    trace(h, "snapshot");
}

static int await_completion(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r) {
    uint64_t until = deadline(task);
    bool seen = false;
    for (uint64_t left = poll_budget(task); left; --left) {
        r->status = rd(h, STATUS);
        if (r->status & (DONE | FATAL_BIT | REJECTED)) {
            seen = true;
            break;
        }
        if (now_ns() >= until) break;
        if (h->poll_hook) h->poll_hook(h->user);
    }
    snapshot(h, r);
    if (!seen) {
        r->timed_out = true;
        h->late_done = !(r->status & (FATAL_BIT | REJECTED | ACK_PENDING)) &&
                       !r->mmu_fault_status && (r->mmu_status & INIT_DONE);
        return r->mmu_fault_status ? MMU_FAULT : TIMEOUT;
    }
    /* DONE belongs to us only after a successful START and a matching tag.
     * BUSY remains high until the single ACK handshake on grouped tasks.
     * A task-level error still requires the ACK. Never retry a failed store. */
    if (!r->started || r->done_tag != task->tag || r->status != (BUSY | DONE) ||
        !(r->mmu_status & INIT_DONE))
        return r->mmu_fault_status ? MMU_FAULT : CORE_FATAL;
    if (wr(h, CTRL, 2)) return IO;
    r->acked = true;
    trace(h, "ack_submitted");
    return 0;
}

bool opennpu_hal_valid_poison_diag(uint32_t status, uint32_t diag) {
    if (!status) return !diag;
    uint32_t flags = (diag >> 8) & 255U;
    return status == 0x1001 && (diag & 0xfeff0000U) == 0xa0000000U &&
           !(flags & 0xccU) && (flags & 0x32U);
}

static int await_drain(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r) {
    uint64_t until = deadline(task);
    for (uint64_t left = poll_budget(task); left; --left) {
        r->post_status = rd(h, STATUS);
        r->post_mmu_status = sample_mmu(h, r);
        uint32_t diag = rd(h, DIAG);
        if (diag) r->late_diag = diag;
        if ((r->post_status & (FATAL_BIT | REJECTED)) ||
            !(r->post_mmu_status & INIT_DONE)) return CORE_FATAL;
        if (!(r->post_status & 0x1fU) &&
            (r->post_mmu_status & 0x406U) == INIT_DONE) {
            /* Read again after the last outstanding AXI response. */
            r->post_mmu_status = sample_mmu(h, r);
            diag = rd(h, DIAG);
            if (diag) r->late_diag = diag;
            if ((r->post_mmu_status & 0x406U) == INIT_DONE) {
                r->drained = true;
                break;
            }
            if (!(r->post_mmu_status & INIT_DONE)) return INIT;
        }
        if (now_ns() >= until) break;
        if (h->poll_hook) h->poll_hook(h->user);
    }
    if (!r->drained) {
        r->timed_out = true;
        h->late_drain = !r->mmu_fault_status;
        return r->mmu_fault_status ? MMU_FAULT : TIMEOUT;
    }
    if (r->mmu_fault_status) {
        /* The only releasable fault is an intentional, owned RO write test.
         * Never turn it into a successful inference or clear it implicitly. */
        if (!task->expect_fault || (r->mmu_status & RO_WRITE_FAULT) != RO_WRITE_FAULT ||
            (r->post_mmu_status & RO_WRITE_FAULT) != RO_WRITE_FAULT ||
            r->late_diag != r->first_err_diag ||
            !opennpu_hal_valid_poison_diag(r->done_status, r->first_err_diag)) return MMU_FAULT;
    }
    trace(h, "drained");
    if (!h->no_dma && h->dma_end(h->user)) return IO;
    trace(h, "dma_end");
    r->quiescent = true;
    h->quarantined = false;
    if (r->mmu_fault_status) {
        h->poison_pending = true;
        h->poison_va = r->mmu_fault_va;
        h->poison_diag = r->first_err_diag;
        h->poison_status = r->done_status;
        return MMU_FAULT;
    }
    if (h->unstable_counter) return CORE_FATAL;
    return r->done_status || r->first_err_diag || r->late_diag ? CORE_STATUS : 0;
}

int opennpu_hal_dispatch_once(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r) {
    if (!r) return ARG;
    memset(r, 0, sizeof(*r));
    if (!h || !task || !h->reg_read || !h->reg_write ||
        (!h->no_dma && (!h->dma_begin || !h->dma_end)) ||
        !valid_task(task->table_addr, task->page_count, task->tag)) return ARG;
    if (h->quarantined) return IO;
    /* This request has no DMA lease until BEGIN succeeds. A pre-arm refusal
     * must not retire another owner's completion or change its mappings. */
    r->quiescent = true;
    r->status = rd(h, STATUS);
    r->mmu_status = sample_mmu(h, r);
    r->first_err_diag = rd(h, DIAG);
    if (idle_gate(h, r->status, r->mmu_status, r->first_err_diag, true)) return IO;
    /* Re-verify live MMU enable and active context right before arming DMA/START so an
     * external PL reset between program_mmu_ctx and dispatch_once can NEVER issue
     * untranslated pass-through DMA outside allocated slots (including across retries!). */
    if (!h->no_mmu && (h->mmu_reset_seen || h->mmu_was_enabled || h->cached)) {
        uint32_t mctrl = rd(h, MMU_CTRL);
        if (h->mmu_reset_seen || !(mctrl & 1U) ||
            (h->cached && (((mctrl >> 1) & 3U) != h->cached_ctx ||
                           !h->ctx_valid[h->cached_ctx]))) {
            h->cached = false;
            h->mmu_was_enabled = false;
            h->mmu_reset_seen = true;
            memset(h->ctx_valid, 0, sizeof(h->ctx_valid));
            return IO;
        }
    }
    if (!h->no_dma && h->dma_begin(h->user)) return IO;
    r->armed = true;
    r->quiescent = false;
    h->quarantined = true;
    h->pending_tag = task->tag;
    h->late_done = h->late_drain = h->unstable_counter = false;
    h->recovery_diag = 0;
    trace(h, "dma_begin");
    if (wr(h, TABLE, task->table_addr) || wr(h, PAGES, task->page_count) ||
        wr(h, TAG, task->tag)) return IO;
    trace(h, "table_count_tag_submitted");
    if (wr(h, CTRL, 1)) {
        r->status = rd(h, STATUS);
        snapshot(h, r);
        return IO;
    }
    r->started = true;
    trace(h, "start_submitted");
    int rc = await_completion(h, task, r);
    return rc ? rc : await_drain(h, task, r);
}

int opennpu_hal_recover_once(opennpu_hal_t *h, const opennpu_hal_task_t *task, opennpu_hal_result_t *r) {
    if (!h || !task || !r || !h->reg_read || !h->reg_write ||
        (!h->no_dma && !h->dma_end) || !h->quarantined || !r->timed_out ||
        !r->started || task->tag != h->pending_tag || task->expect_fault ||
        r->mmu_fault_status || (!h->late_done && !h->late_drain) ||
        r->acked != h->late_drain) return ARG;
    /* Resume at the incomplete poll, never at a previous write or DMA_BEGIN.
     * A second timeout still does not permit replay of an ACK. */
    h->late_done = h->late_drain = false;
    r->timed_out = false;
    if (!r->acked) {
        h->unstable_counter = false;
        int rc = await_completion(h, task, r);
        if (rc) return rc;
    }
    return await_drain(h, task, r);
}

int opennpu_hal_clear_expected_fault(opennpu_hal_t *h, const opennpu_hal_result_t *r) {
    if (!h || !h->reg_read || !h->reg_write || !r || !h->poison_pending ||
        !r->acked || !r->quiescent || h->quarantined || r->done_tag != h->pending_tag ||
        r->mmu_fault_va != h->poison_va || r->first_err_diag != h->poison_diag ||
        r->done_status != h->poison_status) return ARG;
    if ((rd(h, STATUS) & 0x1fU) ||
        (rd(h, MMU_STATUS) & 0x437U) != (INIT_DONE | RO_WRITE_FAULT) ||
        rd(h, FAULT_VA) != h->poison_va || rd(h, DIAG) != h->poison_diag ||
        rd(h, DONE_TAG) != h->pending_tag) return IO;
    h->poison_pending = h->cached = false;
    memset(h->ctx_valid, 0, sizeof(h->ctx_valid));
    h->quarantined = true;
    uint32_t ctrl = rd(h, MMU_CTRL);
    if (wr(h, MMU_CTRL, ctrl | FAULT_CLEAR) || (rd(h, MMU_STATUS) & 0x407U) != INIT_DONE)
        return IO;
    h->recovery_diag = h->poison_diag;
    h->recovery_tag = h->pending_tag;
    h->quarantined = false;
    return 0;
}

int opennpu_hal_arm_sticky_diag_recovery(opennpu_hal_t *h, const opennpu_hal_result_t *r) {
    if (!h || !h->reg_read || !r || h->quarantined || h->poison_pending ||
        h->late_done || h->late_drain) return ARG;
    if (!r->quiescent || !r->acked || !r->drained || r->timed_out || r->mmu_fault_status)
        return IO;
    uint32_t st = rd(h, STATUS);
    uint32_t mst = mmu_status(h);
    if ((st & 0x1fU) || (mst & 0x407U) != INIT_DONE) return IO;
    uint32_t diag = rd(h, DIAG);
    uint32_t dtag = rd(h, DONE_TAG);
    if (!diag) return 0;
    uint32_t exp_diag = r->first_err_diag ? r->first_err_diag : r->late_diag;
    if (dtag != r->done_tag || (exp_diag && diag != exp_diag)) return IO;
    h->recovery_diag = diag;
    h->recovery_tag = dtag;
    return 0;
}

int opennpu_hal_arm_sticky_diag_recovery_from_csr(opennpu_hal_t *h, uint32_t *out_diag,
                                                  uint32_t *out_done_status, uint32_t *out_done_tag) {
    if (!h || !h->reg_read || h->quarantined || h->poison_pending ||
        h->late_done || h->late_drain) return ARG;
    uint32_t st = rd(h, STATUS);
    uint32_t mst = mmu_status(h);
    /* Strictly require clean idle core (no BUSY/DONE/FATAL/REJECTED/ACK_PEND) and
     * clean initialized MMU (no FAULT, no INFLIGHT, INIT_DONE set). */
    if ((st & 0x1fU) || (mst & 0x407U) != INIT_DONE) return IO;
    uint32_t diag = rd(h, DIAG);
    uint32_t dstat = rd(h, DONE_STATUS);
    uint32_t dtag = rd(h, DONE_TAG);
    if (out_diag) *out_diag = diag;
    if (out_done_status) *out_done_status = dstat;
    if (out_done_tag) *out_done_tag = dtag;
    if (diag) {
        h->recovery_diag = diag;
        h->recovery_tag = dtag;
    }
    return 0;
}

/* Deterministic RTL contract model. No UIO, drivers, sleeping or tensors.
 * Advance delayed signals only on reads of their corresponding status CSR. */
void opennpu_hal_mock_init(opennpu_hal_mock_state_t *m, uint32_t ports, uint32_t pa_w) {
    memset(m, 0, sizeof(*m));
    m->magic = OPENNPU_HW_ID_CORE;
    m->id = OPENNPU_HW_ID_MMU;
    m->cap = capability(ports, pa_w);
    m->mmu_status = INIT_DONE;
    m->cycles = 120000;
    m->fetch_bytes = 65536;
}

static int record(opennpu_hal_mock_state_t *m, char kind, uint32_t off, uint32_t val, int rc) {
    if (m->log_count < OPENNPU_HAL_LOG_SIZE)
        m->log[m->log_count++] = (opennpu_hal_tx_t){kind, off, val, rc};
    else
        ++m->dropped;
    return rc;
}

static void raise_fault(opennpu_hal_mock_state_t *m, uint32_t bits) {
    if (m->mmu_status & FAULT) return;
    m->mmu_status |= bits | FAULT | (((m->mmu_ctrl >> 1) & 3U) << 6);
    m->fault_va = m->write_va;
}

static void release_done(opennpu_hal_mock_state_t *m) {
    m->status &= REJECTED;
    m->inflight_left = m->late_inflight;
    if (m->inflight_left) m->mmu_status |= INFLIGHT;
    if (m->late_fault) raise_fault(m, 0x30U);
    if (!m->first_err_diag) m->first_err_diag = m->late_diag;
}

static uint32_t mock_read_reg(opennpu_hal_mock_state_t *m, uint32_t off) {
    switch (off) {
    case STATUS: {
        uint32_t value = m->status;
        if (m->ack_left && !--m->ack_left) release_done(m);
        return value;
    }
    case FATAL: return !!(m->status & FATAL_BIT);
    case DONE_TAG: return m->done_tag;
    case DONE_STATUS: return m->done_status;
    case MAGIC: return m->magic;
    case TABLE: return m->table_addr;
    case PAGES: return m->page_count;
    case TAG: return m->tag;
    case CYCLES: return (uint32_t)m->cycles;
    case CYCLES + 4: return (uint32_t)(m->cycles >> 32);
    case FETCH: return (uint32_t)m->fetch_bytes;
    case FETCH + 4: return (uint32_t)(m->fetch_bytes >> 32);
    case DIAG: return m->first_err_diag;
    case ID: return m->id;
    case CAP: return m->cap;
    case MMU_CTRL: return m->mmu_ctrl;
    case MMU_STATUS: {
        uint32_t value = m->mmu_status;
        if (m->inflight_left && !--m->inflight_left) m->mmu_status &= ~INFLIGHT;
        return value;
    }
    case FAULT_VA: return m->fault_va;
    default:
        if (off >= WINDOW && off < WINDOW + 1024 && !(off & 3))
            return m->tbl[(m->mmu_ctrl >> 4) & 3U][(off - WINDOW) / 4];
        return 0;
    }
}

uint32_t opennpu_hal_mock_read(void *user, uint32_t off) {
    opennpu_hal_mock_state_t *m = user;
    uint32_t value = mock_read_reg(m, off);
    record(m, 'R', off, value, 0);
    return value;
}

static void start_task(opennpu_hal_mock_state_t *m) {
    m->done_status = 0;
    m->first_err_diag = 0;
    if (m->timeout) {
        m->status = BUSY;
        m->mmu_status |= CORE_BUSY;
        return;
    }
    m->done_tag = m->tag ^ (uint32_t)m->wrong_tag;
    m->status = m->rejected ? REJECTED : m->fatal ? FATAL_BIT : (BUSY | DONE);
    if (m->fault) raise_fault(m, 0x30U);
    if (m->check_write && (m->mmu_ctrl & 1U)) {
        uint32_t entry = m->tbl[(m->mmu_ctrl >> 1) & 3U][m->write_va >> 24];
        if ((entry >> 30) != 2U) {
            raise_fault(m, (entry >> 31) ? 0x30U : 0x28U);
            m->done_status = 0x1001;
            m->first_err_diag = 0xa0000200U;
        }
    }
    if (m->inject_done || m->inject_diag) {
        m->done_status = m->inject_done;
        m->first_err_diag = m->inject_diag;
    }
}

static int mock_store(opennpu_hal_mock_state_t *m, uint32_t off, uint32_t val) {
    bool busy = (m->mmu_status & (CORE_BUSY | INFLIGHT)) != 0;
    bool init = (m->mmu_status & INIT_DONE) != 0;
    bool locked = (m->status & (BUSY | DONE | FATAL_BIT | ACK_PENDING)) != 0;
    if (off == MMU_CTRL) {
        if ((!init && (val & 1U)) || (busy && ((m->mmu_ctrl ^ val) & 7U))) return -1;
        if (val & FAULT_CLEAR) {
            m->mmu_status &= INIT_DONE | CORE_BUSY | INFLIGHT;
            m->fault_va = 0;
        }
        m->mmu_ctrl = val & 0x37U;
        return 0;
    }
    if (off >= WINDOW && off < WINDOW + 1024 && !(off & 3)) {
        uint32_t ctx = (m->mmu_ctrl >> 4) & 3U;
        uint32_t mask = ((m->cap >> 16) & 255U) == 40 ? 0x3fff0000U : 0x3f000000U;
        if (!init || (val & mask) ||
            (busy && (m->mmu_ctrl & 1U) && ((m->mmu_ctrl >> 1) & 3U) == ctx))
            return -1;
        m->tbl[ctx][(off - WINDOW) / 4] = val;
        return 0;
    }
    if (off == CTRL) {
        if (!val) return 0;
        if (val == 1 && !locked && valid_task(m->table_addr, m->page_count, m->tag)) {
            /* A failed MMIO submission may still have reached the device. */
            start_task(m);
            return m->fail_start ? -1 : 0;
        }
        if (val == 2 && (m->status & (DONE | FATAL_BIT | ACK_PENDING)) == DONE) {
            m->status = (m->status & ~REJECTED) | ACK_PENDING;
            m->ack_left = m->ack_delay;
            if (!m->ack_left) release_done(m);
            return m->fail_ack ? -1 : 0;
        }
    } else if (!locked) {
        if (off == TABLE) { m->table_addr = val; return 0; }
        if (off == PAGES) { m->page_count = val; return 0; }
        if (off == TAG && val <= UINT16_MAX) { m->tag = val; return 0; }
    }
    m->status |= REJECTED;
    return -1;
}

int opennpu_hal_mock_write(void *user, uint32_t off, uint32_t val) {
    opennpu_hal_mock_state_t *m = user;
    int rc = mock_store(m, off, val);
    return record(m, 'W', off, val, rc);
}

int opennpu_hal_mock_begin(void *user) {
    opennpu_hal_mock_state_t *m = user;
    int rc = (m->fail_begin || m->dma_active) ? -1 : 0;
    if (!rc) m->dma_active = true;
    return record(m, 'B', 0, 0, rc);
}

int opennpu_hal_mock_end(void *user) {
    opennpu_hal_mock_state_t *m = user;
    int rc = (m->fail_end || !m->dma_active || (m->status & 31U) ||
              (m->mmu_status & 0x406U) != INIT_DONE) ? -1 : 0;
    if (!rc) m->dma_active = false;
    return record(m, 'E', 0, 0, rc);
}

opennpu_hal_t opennpu_hal_mock_bind(opennpu_hal_mock_state_t *m) {
    return (opennpu_hal_t){
        .user = m,
        .reg_read = opennpu_hal_mock_read, .reg_write = opennpu_hal_mock_write,
        .dma_begin = opennpu_hal_mock_begin, .dma_end = opennpu_hal_mock_end
    };
}
