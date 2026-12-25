#define _POSIX_C_SOURCE 200809L
#include "opennpu_hal.h"
#include "opennpu_mem_abi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)

static opennpu_hal_mock_state_t m;
static opennpu_hal_t h;
static opennpu_hal_task_t task;
static opennpu_hal_result_t result;
static struct opennpu_slot_table table;

static void reset(void) {
    opennpu_hal_mock_init(&m, 6, 40);
    h = opennpu_hal_mock_bind(&m);
    task = (opennpu_hal_task_t){
        .table_addr = 0x4000, .page_count = 4, .tag = 0x3245, .poll_limit = 8
    };
    memset(&table, 0, sizeof(table));
    table.count = 2;
    table.pa_w = 40;
    table.slots[0].phys_addr = UINT64_C(0x800000000);
    table.slots[0].flags = OPENNPU_SLOT_FLAG_RO;
    table.slots[1].phys_addr = UINT64_C(0x801000000);
    table.slots[1].slot_idx = 1;
}

static size_t tx_count(char kind, uint32_t off, uint32_t val) {
    size_t n = 0;
    for (size_t i = 0; i < m.log_count; ++i) {
        opennpu_hal_tx_t *t = &m.log[i];
        if (t->kind == kind && t->off == off && t->val == val) ++n;
    }
    return n;
}

static size_t writes(void) {
    size_t n = 0;
    for (size_t i = 0; i < m.log_count; ++i) n += m.log[i].kind != 'R';
    return n;
}

static void fake_uio(const char *dir, const char *name) {
    char path[48];
    CHECK(!mkdir(dir, 0700));
    CHECK(snprintf(path, sizeof(path), "%s/name", dir) < (int)sizeof(path));
    FILE *fp = fopen(path, "w");
    CHECK(fp && fprintf(fp, "%s\n", name) > 0 && !fclose(fp));
}

static void test_uio(void) {
    char base[4096], cwd[4096], dev[64];
    const char *scratch = getenv("TMPDIR");
    CHECK(getcwd(cwd, sizeof(cwd)));
    int n = snprintf(base, sizeof(base), "%s/.hal-test-XXXXXX", scratch ? scratch : cwd);
    CHECK(n > 0 && (size_t)n < sizeof(base) && mkdtemp(base));
    CHECK(!chdir(base) && !setenv("OPENNPU_UIO_SYSFS_ROOT", ".", 1));
    fake_uio("uio0", "axi-pmon");
    CHECK(opennpu_hal_resolve_uio("auto", true, dev));
    CHECK(opennpu_hal_resolve_uio("/dev/uio0", true, dev));
    CHECK(!unlink("uio0/name") && !rmdir("uio0"));
    for (char n = '0'; n <= '3'; ++n) {
        char reserved[] = "/dev/uio0", path[] = "uio0/name";
        reserved[8] = path[3] = n;
        fake_uio(reserved + 5, "n1pb");
        CHECK(opennpu_hal_resolve_uio("auto", true, dev));
        CHECK(opennpu_hal_resolve_uio(reserved, true, dev));
        CHECK(!unlink(path) && !rmdir(reserved + 5));
    }
    /* OpenNPU v1.0 Wire-ABI hardware constant for the prebuilt image. */
    fake_uio("uio4", "n1pb");
    CHECK(!opennpu_hal_resolve_uio("auto", true, dev));
    CHECK(!strcmp(dev, "/dev/uio4"));
    CHECK(!unlink("uio4/name") && !rmdir("uio4"));
    fake_uio("uio4", "opennpu");
    CHECK(!opennpu_hal_resolve_uio("auto", true, dev));
    CHECK(!strcmp(dev, "/dev/uio4"));
    CHECK(!opennpu_hal_resolve_uio("/dev/uio4", true, dev));
    CHECK(opennpu_hal_resolve_uio("/dev/uio5", true, dev));
    CHECK(opennpu_hal_resolve_uio("/dev/uio4/", true, dev));
    CHECK(opennpu_hal_resolve_uio("/dev/uio", true, dev));
    CHECK(opennpu_hal_resolve_uio("uio4", true, dev));
    CHECK(opennpu_hal_validate_uio_fd(-1, "/dev/uio4"));
    fake_uio("uio5", "n1pb");
    CHECK(opennpu_hal_resolve_uio("auto", true, dev));
    CHECK(opennpu_hal_resolve_uio("/dev/uio4", true, dev));
    CHECK(!unlink("uio4/name") && !rmdir("uio4"));
    CHECK(!unlink("uio5/name") && !rmdir("uio5"));
    CHECK(!unsetenv("OPENNPU_UIO_SYSFS_ROOT") && !chdir(cwd) && !rmdir(base));
    volatile uint32_t aperture[OPENNPU_HAL_UIO_SIZE / 4] = {0};
    CHECK(!opennpu_hal_write32(aperture, 0x30, 0x1234));
    CHECK(opennpu_hal_read32(aperture, 0x30) == 0x1234);
    CHECK(opennpu_hal_write32(aperture, 1, 0));
    CHECK(opennpu_hal_write32(aperture, OPENNPU_HAL_UIO_SIZE, 0));
    puts("PASS UIO discovery, ambiguity, foreign name, bounds");
}

static void test_identity(void) {
    reset();
    CHECK(!opennpu_hal_verify_identity(&h, 6, 40));
    CHECK(!opennpu_hal_verify_identity(&h, 0, 40));
    CHECK(opennpu_hal_verify_identity(&h, 4, 40));
    CHECK(opennpu_hal_verify_identity(&h, 6, 48));
    CHECK(opennpu_hal_verify_identity(&h, 6, 32));
    m.magic ^= 1;
    CHECK(opennpu_hal_verify_identity(&h, 6, 40));
    m.magic ^= 1;
    m.id ^= 1;
    CHECK(opennpu_hal_verify_identity(&h, 6, 40));
    m.id ^= 1;
    for (unsigned i = 0; i < 32; ++i) {
        m.cap ^= 1U << i;
        CHECK(opennpu_hal_verify_identity(&h, 6, 40));
        m.cap ^= 1U << i;
    }
    opennpu_hal_mock_init(&m, 4, 48);
    CHECK(!opennpu_hal_verify_identity(&h, 4, 48));
    m.mmu_status = 0;
    CHECK(opennpu_hal_verify_identity(&h, 4, 48));
    CHECK(!writes());
    puts("PASS core, MMU, all CAP bits, INIT");
}

static uint32_t corrupt_read(void *user, uint32_t off) {
    return opennpu_hal_mock_read(user, off) ^ (uint32_t)(off == 0x7fc);
}

static void test_mmu(void) {
    reset();
    for (unsigned ctx = 0; ctx < 4; ++ctx) {
        m.tbl[ctx][255] = 0xffffffffU;
        m.log_count = 0;
        CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, ctx, 40, true));
        CHECK(m.mmu_ctrl == (ctx << 4 | ctx << 1 | 1U));
        CHECK(m.tbl[ctx][0] == 0xc0000800U && m.tbl[ctx][1] == 0x80000801U);
        CHECK(!m.tbl[ctx][255] && writes() == 258);
        size_t n = writes();
        CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, ctx, 40, true));
        CHECK(writes() == n);
        m.status = 3;
        CHECK(opennpu_hal_program_mmu_ctx(&h, &table, ctx, 40, true));
        CHECK(writes() == n);
        m.status = 0;
    }
    table.slots[0].flags = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, 3, 40, true));
    CHECK(m.tbl[3][0] == 0x80000800U);
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, 2, 40, false));
    CHECK(m.mmu_ctrl == 0x27 && !h.cached);
    CHECK(!opennpu_hal_switch_ctx(&h, 2) && m.mmu_ctrl == 0x25);
    m.status = 3;
    CHECK(opennpu_hal_disable_mmu(&h) && m.mmu_ctrl == 0x25);
    m.status = 0;
    CHECK(!opennpu_hal_disable_mmu(&h) && !m.mmu_ctrl);
    CHECK(!opennpu_hal_switch_ctx(&h, 2));
    h.reg_read = corrupt_read;
    CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 1, 40, true));
    CHECK((m.mmu_ctrl & 7) == 5 && !h.cached);
    reset();
    CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 4, 40, true));
    table.slots[1].phys_addr++;
    CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 0, 40, true) == -3);
    table.slots[1].phys_addr = UINT64_C(1) << 40;
    CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 0, 40, true) == -4);
    table.count = 257;
    CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 0, 40, true));
    CHECK(!writes());
    puts("PASS four contexts, table cache, readback, stale slots, invalid addresses");
}

static void test_locked(void) {
    reset();
    CHECK(opennpu_hal_mock_write(&m, 0, 2) == -1 && (m.status & 8));
    reset();
    CHECK(opennpu_hal_mock_write(&m, 0, 1) == -1 && (m.status & 8));
    reset();
    CHECK(opennpu_hal_mock_write(&m, 0x38, 65536) == -1 && (m.status & 8));
    reset();
    CHECK(!opennpu_hal_mock_write(&m, 0x34, 1));
    CHECK(!opennpu_hal_mock_write(&m, 0, 1) && m.status == 3);
    CHECK(opennpu_hal_mock_write(&m, 0x30, 64) == -1 && (m.status & 8));
    CHECK(!opennpu_hal_mock_write(&m, 0, 2));
    CHECK(opennpu_hal_mock_write(&m, 0, 2) == -1 && (m.status & 8));
    reset();
    m.status = 3;
    m.ack_delay = 1;
    CHECK(!opennpu_hal_mock_write(&m, 0, 2));
    CHECK(opennpu_hal_mock_write(&m, 0, 2) == -1 && (m.status & 8));
    CHECK(opennpu_hal_mock_read(&m, 4) == 0x1b && (m.status & 8));
    m.mmu_ctrl = 1;
    m.mmu_status |= 4;
    CHECK(opennpu_hal_mock_write(&m, 0x400, 0) == -1);
    CHECK(opennpu_hal_mock_write(&m, 0x108, 3) == -1);
    puts("PASS mock idle ACK, locked config, double ACK, invalid START and MMU writes");
}

static void test_gate(void) {
    for (unsigned mask = 1; mask < 32; ++mask) {
        reset();
        m.status = mask;
        CHECK(opennpu_hal_check_clean_idle(&h));
        CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
        CHECK(result.quiescent && !result.armed && !writes());
    }
    for (unsigned i = 0; i < 5; ++i) {
        reset();
        if (i == 4) m.first_err_diag = 1;
        else if (i == 3) m.mmu_status = 0;
        else m.mmu_status |= 1U << i;
        CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
        CHECK(result.quiescent && !writes());
    }
    reset();
    task.table_addr++;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
    task.table_addr = 0xffffffc0U;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
    task.table_addr = 0;
    task.page_count = 0;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
    task.page_count = 1;
    task.tag = 0x10000;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
    CHECK(!writes());
    puts("PASS all 31 dirty core states, dirty MMU and diagnostic, task bounds");
}

static unsigned phase_count;
static void check_phase(void *user, const char *phase) {
    const char *names[] = {"dma_begin", "table_count_tag_submitted", "start_submitted",
                           "snapshot", "ack_submitted", "drained", "dma_end"};
    CHECK(user == &m && phase_count < 7 && !strcmp(phase, names[phase_count]));
    ++phase_count;
}

static void test_order(void) {
    reset();
    h.trace_phase = check_phase;
    m.ack_delay = 2;
    m.late_inflight = 3;
    m.cycles = UINT64_C(0x100000007);
    m.fetch_bytes = UINT64_C(0x200000013);
    CHECK(!opennpu_hal_dispatch_once(&h, &task, &result));
    CHECK(result.quiescent && result.drained && result.acked && !m.dma_active);
    CHECK(result.status == 3 && result.done_tag == task.tag && result.post_status == 0);
    CHECK(result.cycles == m.cycles && result.fetch_bytes == m.fetch_bytes);
    CHECK(tx_count('R', 4, 0x13) == 2 && tx_count('R', 0x10c, 0x404) == 3);
    opennpu_hal_tx_t expected[] = {
        {'B', 0, 0, 0}, {'W', 0x30, task.table_addr, 0}, {'W', 0x34, task.page_count, 0},
        {'W', 0x38, task.tag, 0}, {'W', 0, 1, 0}, {'W', 0, 2, 0}, {'E', 0, 0, 0}
    };
    const uint32_t snapshot[] = {4, 0x10c, 8, 12, 0x98, 0x80, 0x84, 0x90, 0x94};
    size_t n = 0;
    unsigned mask = 0;
    for (size_t i = 0; i < m.log_count; ++i) {
        opennpu_hal_tx_t t = m.log[i];
        if (t.kind == 'R') {
            if (n == 5)
                for (unsigned j = 0; j < sizeof(snapshot)/sizeof(snapshot[0]); ++j)
                    if (snapshot[j] == t.off) mask |= 1U << j;
            continue;
        }
        CHECK(n < 7 && t.kind == expected[n].kind && t.off == expected[n].off &&
              t.val == expected[n].val && !t.rc);
        ++n;
    }
    CHECK(n == 7 && mask == 511 && !m.dropped && phase_count == 7);
    h.trace_phase = NULL;
    CHECK(!opennpu_hal_dispatch_once(&h, &task, &result));
    CHECK(tx_count('W', 0, 2) == 2);
    puts("PASS DMA order, complete pre-ACK snapshot, 0x03, delayed 0x13 and late inflight");
}

static void test_quarantine(void) {
    reset();
    m.fail_begin = true;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -2);
    CHECK(!result.armed && result.quiescent && writes() == 1);
    for (unsigned i = 0; i < 9; ++i) {
        reset();
        switch (i) {
        case 0: m.wrong_tag = true; break;
        case 1: m.fatal = true; break;
        case 2: m.rejected = true; break;
        case 3: m.fail_start = true; break;
        case 4: m.fail_ack = true; break;
        case 5: m.fault = true; break;
        case 6: m.late_fault = true; break;
        case 7: m.fail_end = true; break;
        default: m.timeout = true; break;
        }
        CHECK(opennpu_hal_dispatch_once(&h, &task, &result));
        CHECK(!result.quiescent && h.quarantined && m.dma_active);
        CHECK(tx_count('W', 0, 2) == (i >= 4 && i <= 7));
        CHECK(tx_count('E', 0, 0) == (i == 7));
        CHECK((result.mmu_fault_status != 0) == (i == 5 || i == 6));
        size_t count = writes();
        opennpu_hal_result_t second;
        CHECK(opennpu_hal_dispatch_once(&h, &task, &second));
        CHECK(opennpu_hal_program_mmu_ctx(&h, &table, 0, 40, true));
        CHECK(opennpu_hal_recover_once(&h, &task, &result));
        CHECK(writes() == count && m.dma_active);
    }
    for (unsigned i = 0; i < 3; ++i) {
        reset();
        if (!i) m.inject_done = 0x1001;
        else if (i == 1) m.inject_diag = 0xa0000200;
        else m.late_diag = 7;
        CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -10);
        CHECK(result.quiescent && !m.dma_active && result.acked);
        CHECK(result.done_status == m.inject_done && result.first_err_diag == m.inject_diag);
        if (i == 2) CHECK(result.late_diag == m.late_diag);
    }
    puts("PASS ownership, BEGIN/START/ACK/END failures, diagnostics, quarantine");
}

/* Substitute only the first pre-ACK completion read. The underlying mock
 * still has the matching tag and would accept an erroneous ACK. */
static uint32_t completion_status;
static bool completion_read;
static uint32_t inject_completion(void *user, uint32_t off) {
    uint32_t value = opennpu_hal_mock_read(user, off);
    if (!completion_read && off == 4 && value == 0x03U) {
        completion_read = true;
        return completion_status;
    }
    return value;
}

static void test_exact_completion(void) {
    const uint32_t states[] = {0x03, 0x02, 0x23, 0x13, 0x07, 0x0b, 0x80000003U};
    for (int late = 0; late < 2; ++late) {
        for (size_t i = 0; i < sizeof(states) / sizeof(states[0]); ++i) {
            reset();
            completion_status = states[i];
            completion_read = false;
            h.reg_read = inject_completion;
            m.timeout = late != 0;
            int rc = opennpu_hal_dispatch_once(&h, &task, &result);
            if (late) {
                CHECK(rc == -8 && h.late_done && !completion_read && !result.acked);
                m.status = 3;
                m.done_tag = task.tag;
                m.mmu_status = 0x400;
                rc = opennpu_hal_recover_once(&h, &task, &result);
            }
            bool valid = states[i] == 0x03;
            CHECK(completion_read && result.status == states[i] && result.done_tag == task.tag);
            CHECK(rc == (valid ? 0 : -7));
            CHECK(result.acked == valid && result.quiescent == valid);
            CHECK(h.quarantined == !valid && m.dma_active == !valid);
            CHECK(tx_count('B', 0, 0) == 1 && tx_count('W', 0, 1) == 1);
            CHECK(tx_count('W', 0, 2) == valid && tx_count('E', 0, 0) == valid);
            size_t count = writes();
            CHECK(opennpu_hal_recover_once(&h, &task, &result));
            CHECK(writes() == count && !m.dropped);
        }
    }
    puts("PASS exact STATUS before ACK, 7 normal and 7 late completions including 0x02/0x23 quarantine without ACK or DMA_END");
}

static void test_recovery(void) {
    reset();
    m.timeout = true;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -8);
    CHECK(h.late_done && result.timed_out && !result.acked);
    m.status = 3;
    m.done_tag = task.tag;
    m.mmu_status = 0x400;
    CHECK(!opennpu_hal_recover_once(&h, &task, &result));
    CHECK(result.quiescent && tx_count('W', 0, 2) == 1);
    reset();
    m.ack_delay = 11;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -8);
    CHECK(h.late_drain && result.acked && !result.quiescent && m.dma_active);
    CHECK(!opennpu_hal_recover_once(&h, &task, &result));
    CHECK(result.quiescent && tx_count('W', 0, 2) == 1);
    CHECK(opennpu_hal_recover_once(&h, &task, &result));
    CHECK(tx_count('E', 0, 0) == 1 && tx_count('W', 0, 1) == 1);
    puts("PASS late DONE and delayed drain recovery without replaying stores");
}

static void test_poison(void) {
    reset();
    m.check_write = true;
    m.write_va = 0x1000;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, 1, 40, true));
    task.expect_fault = true;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -6);
    CHECK(result.quiescent && result.mmu_fault_va == m.write_va);
    CHECK(result.first_err_diag == 0xa0000200U && result.done_status == 0x1001);
    CHECK(opennpu_hal_check_clean_idle(&h));
    CHECK(!opennpu_hal_clear_expected_fault(&h, &result));
    CHECK(opennpu_hal_clear_expected_fault(&h, &result));
    CHECK(!(m.mmu_status & 1) && m.first_err_diag == 0xa0000200U);
    CHECK(opennpu_hal_check_clean_idle(&h));
    task.expect_fault = false;
    table.slots[0].flags = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &table, 1, 40, true));
    ++task.tag;
    CHECK(!opennpu_hal_dispatch_once(&h, &task, &result));
    CHECK(!m.first_err_diag && !opennpu_hal_check_clean_idle(&h));
    m.write_va = 0x02000000;
    task.expect_fault = true;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -6);
    CHECK(h.quarantined && m.dma_active && (m.mmu_status & 8U));
    CHECK(opennpu_hal_clear_expected_fault(&h, &result));
    puts("PASS expected RO poison, sticky diagnostic recovery, unmapped quarantine");
}

static void test_mmu_4ctx_cache(void) {
    struct opennpu_slot_table t[4];
    reset();
    for (unsigned ctx = 0; ctx < 4; ++ctx) {
        memset(&t[ctx], 0, sizeof(t[ctx]));
        t[ctx].count = 2;
        t[ctx].pa_w = 40;
        t[ctx].slots[0].phys_addr = UINT64_C(0x800000000) + ((uint64_t)ctx << 25);
        t[ctx].slots[0].flags = OPENNPU_SLOT_FLAG_RO;
        t[ctx].slots[1].phys_addr = UINT64_C(0x801000000) + ((uint64_t)ctx << 25);
        t[ctx].slots[1].slot_idx = 1;
        m.log_count = 0;
        CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[ctx], ctx, 40, true));
        CHECK(writes() == 258);
    }
    /* Active ctx 3 hit -> 0 CSR writes */
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[3], 3, 40, true));
    CHECK(writes() == 0);
    /* Warm switch back to ctx 0, 1, 2 -> exactly 1 MMU_CTRL write each (no 256-entry rewrite) */
    for (unsigned ctx = 0; ctx < 3; ++ctx) {
        m.log_count = 0;
        CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[ctx], ctx, 40, true));
        CHECK(writes() == 1);
        CHECK(m.mmu_ctrl == ((ctx << 4) | (ctx << 1) | 1U));
    }
    /* Mutating a single entry in ctx 1 forces full 258-write reprogram */
    t[1].slots[1].phys_addr += OPENNPU_SEG_SIZE;
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[1], 1, 40, true));
    CHECK(writes() == 258);
    /* disable_mmu invalidates all 4 cached contexts */
    CHECK(!opennpu_hal_disable_mmu(&h));
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true));
    CHECK(writes() == 258);
    /* Simulate unexpected external PL reset (MMU_CTRL -> 0, all 4 HW tables zeroed):
     * HAL must detect !(MMU_CTRL & 1), invalidate all cached contexts, and perform a
     * full 258-write readback-verified reprogram instead of a 1-write warm switch! */
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[1], 1, 40, true));
    m.mmu_ctrl = 0;
    memset(m.tbl, 0, sizeof(m.tbl));
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true));
    CHECK(writes() == 258);
    CHECK(m.tbl[0][0] == 0xc0000800U && m.tbl[0][1] == 0x80000801U);
    CHECK(m.mmu_ctrl == 0x01U);
    /* Verify ctx 1 was ALSO invalidated by the PL reset detection */
    m.log_count = 0;
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[1], 1, 40, true));
    CHECK(writes() == 258);
    CHECK(m.tbl[1][0] == 0xc0000802U);
    /* PL reset right BEFORE switch_ctx OR dispatch_once MUST be rejected with 0 writes
     * BOTH on first attempt AND on repeated retries until full program_mmu_ctx reprograms! */
    m.mmu_ctrl = 0;
    memset(m.tbl, 0, sizeof(m.tbl));
    m.log_count = 0;
    CHECK(opennpu_hal_switch_ctx(&h, 1) == -2);
    CHECK(opennpu_hal_switch_ctx(&h, 1) == -2);
    CHECK(writes() == 0 && !m.mmu_ctrl);
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true));
    m.mmu_ctrl = 0;
    memset(m.tbl, 0, sizeof(m.tbl));
    m.log_count = 0;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -2);
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -2);
    CHECK(opennpu_hal_switch_ctx(&h, 0) == -2);
    CHECK(writes() == 0 && !result.armed && !m.dma_active && !m.mmu_ctrl);
    /* Alternate bypass checks:
     * (a) Reset -> program_mmu_ctx fails readback -> dispatch_once MUST stay blocked with 0 writes.
     * (b) Reset -> disable_mmu() MUST NOT clear mmu_reset_seen; dispatch_once & switch_ctx stay blocked. */
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true));
    m.mmu_ctrl = 0;
    memset(m.tbl, 0, sizeof(m.tbl));
    h.reg_read = corrupt_read;
    CHECK(opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true) == -2);
    h.reg_read = opennpu_hal_mock_read;
    m.log_count = 0;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -2);
    CHECK(writes() == 0 && !result.armed && !m.dma_active);
    CHECK(!opennpu_hal_disable_mmu(&h));
    m.log_count = 0;
    CHECK(opennpu_hal_switch_ctx(&h, 0) == -2);
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -2);
    CHECK(writes() == 0 && !result.armed && !m.dma_active);
    /* Full clean program_mmu_ctx clears mmu_reset_seen and restores verified translation */
    CHECK(!opennpu_hal_program_mmu_ctx(&h, &t[0], 0, 40, true));
    CHECK(m.mmu_ctrl == 0x01U && m.tbl[0][0] == 0xc0000800U);
    puts("PASS 4-context Seg-MMU cache hit, warm switch, mutation, disable, and PL-reset invalidation");
}

static void test_sticky_diag_recovery(void) {
    reset();
    /* 1. Task-level quiescent CORE_STATUS fault leaves FIRST_ERR_DIAG sticky after ACK & drain */
    m.inject_done = 0x1001U;
    m.inject_diag = 0xa0000200U;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &result) == -10);
    CHECK(result.quiescent && result.acked && result.drained && !h.quarantined && !m.dma_active);
    CHECK(m.first_err_diag == 0xa0000200U && m.done_status == 0x1001U);
    /* Ordinary clean-idle check and unrecovered dispatch MUST fail while 0x098 is sticky */
    CHECK(opennpu_hal_check_clean_idle(&h) == -10);
    opennpu_hal_result_t blocked;
    CHECK(opennpu_hal_dispatch_once(&h, &task, &blocked) == -2);
    /* 2. Explicit same-owner sticky-diag recovery authorizes ONE clean smoke dispatch */
    CHECK(!opennpu_hal_arm_sticky_diag_recovery(&h, &result));
    m.inject_done = 0;
    m.inject_diag = 0;
    opennpu_hal_task_t smoke = task;
    smoke.tag = 0x1234U;
    CHECK(!opennpu_hal_dispatch_once(&h, &smoke, &result));
    CHECK(result.quiescent && result.done_status == 0 && result.first_err_diag == 0);
    CHECK(!opennpu_hal_check_clean_idle(&h));
    /* 3. Cross-owner CSR sticky-diag recovery clears sticky 0x098 on clean idle hardware */
    m.first_err_diag = 0xa0000300U;
    m.done_status = 0x2002U;
    m.done_tag = 0x4567U;
    uint32_t pre_diag = 0, pre_done = 0, pre_tag = 0;
    CHECK(!opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, &pre_diag, &pre_done, &pre_tag));
    CHECK(pre_diag == 0xa0000300U && pre_done == 0x2002U && pre_tag == 0x4567U);
    CHECK(!opennpu_hal_dispatch_once(&h, &smoke, &result));
    CHECK(!opennpu_hal_check_clean_idle(&h));
    /* 4. Negative controls: MUST refuse recovery if core is BUSY/FATAL or MMU is faulted/inflight */
    m.first_err_diag = 0xa0000400U;
    m.status = 0x01U;
    CHECK(opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, NULL, NULL, NULL) == -2);
    m.status = 0x04U;
    CHECK(opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, NULL, NULL, NULL) == -2);
    m.status = 0x00U;
    m.mmu_status = 0x431U;
    CHECK(opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, NULL, NULL, NULL) == -2);
    m.mmu_status = 0x404U;
    CHECK(opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, NULL, NULL, NULL) == -2);
    m.mmu_status = 0x400U;
    h.quarantined = true;
    CHECK(opennpu_hal_arm_sticky_diag_recovery_from_csr(&h, NULL, NULL, NULL) == -1);
    puts("PASS sticky FIRST_ERR_DIAG (0x098) clean-smoke recovery and busy/fault refusal");
}

int main(void) {
    test_uio();
    test_identity();
    test_mmu();
    test_mmu_4ctx_cache();
    test_sticky_diag_recovery();
    test_locked();
    test_gate();
    test_order();
    test_quarantine();
    test_exact_completion();
    test_recovery();
    test_poison();
    return 0;
}
