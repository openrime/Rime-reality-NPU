#define _POSIX_C_SOURCE 200809L

#ifdef NDEBUG
#error "test_opennpu_runner requires assertions enabled"
#endif

#include "opennpu_runner.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static int g_pass = 0;

/* Mock core + 4-Context MMU Hardware Model */
typedef struct {
    uint32_t core_status;
    uint32_t core_cycles;
    uint32_t core_tag;
    uint32_t core_done_status;
    uint32_t inject_done_status;
    uint32_t mmu_ctrl;
    uint32_t mmu_status;
    uint32_t mmu_fault_va;
    uint32_t mmu_cap_pa_w;
    uint32_t mmu_tbl[4][256];
    bool     inject_ro_fault;
    uint32_t ro_slots;
    uint64_t sync_ro_calls;
    uint64_t sync_rw_calls;
} mock_hw_t;

static uint32_t mock_reg_read(void *u, uint32_t off) {
    mock_hw_t *hw = (mock_hw_t *)u;
    if (off == OPENNPU_CORE_REG_MAGIC) return OPENNPU_HW_ID_CORE;
    if (off == OPENNPU_CORE_REG_STATUS) return hw->core_status;
    if (off == OPENNPU_CORE_REG_DONE_TAG) return hw->core_tag;
    if (off == OPENNPU_CORE_REG_DONE_STATUS) return hw->core_done_status;
    if (off == OPENNPU_CORE_REG_CYCLES_LO) return hw->core_cycles;
    if (off == OPENNPU_CORE_REG_CYCLES_HI) return 0U;
    if (off == OPENNPU_MMU_REG_ID) return OPENNPU_HW_ID_MMU;
    if (off == OPENNPU_MMU_REG_CAP) return (4U << 28) | (4U << 24) | ((hw->mmu_cap_pa_w & 0xFFU) << 16) | 256U;
    if (off == OPENNPU_MMU_REG_CTRL) return hw->mmu_ctrl;
    if (off == OPENNPU_MMU_REG_STATUS) return hw->mmu_status;
    if (off == OPENNPU_MMU_REG_FAULT_VA) return hw->mmu_fault_va;
    if (off >= OPENNPU_MMU_TBL_BASE && off < OPENNPU_MMU_TBL_BASE + 1024U) {
        uint32_t ctx = (hw->mmu_ctrl >> 4) & 0x3U;
        uint32_t slot = (off - OPENNPU_MMU_TBL_BASE) >> 2;
        return hw->mmu_tbl[ctx][slot];
    }
    return 0U;
}

static int mock_reg_write(void *u, uint32_t off, uint32_t val) {
    mock_hw_t *hw = (mock_hw_t *)u;
    if (off == OPENNPU_CORE_REG_TASK_TAG) {
        hw->core_tag = val & 0xFFFFU;
        return 0;
    }
    if (off == OPENNPU_CORE_REG_CTRL) {
        if (val == 1U) {
            struct timespec req = { .tv_sec = 0, .tv_nsec = 2000000L };
            nanosleep(&req, NULL);
            hw->core_cycles = 150000U;
            hw->core_status = OPENNPU_CORE_STAT_BUSY | OPENNPU_CORE_STAT_DONE; /* Held until ACK. */
            hw->core_done_status = hw->inject_done_status;
            if (hw->inject_ro_fault) {
                hw->mmu_status |= OPENNPU_MMU_STAT_FAULT | (1U << 4) | (1U << 5);
                hw->mmu_fault_va = 0x01000DE0U;
            }
        } else if (val == 2U) {
            if ((hw->core_status & (OPENNPU_CORE_STAT_DONE | OPENNPU_CORE_STAT_FATAL | (1U << 4))) != OPENNPU_CORE_STAT_DONE) {
                hw->core_status |= OPENNPU_CORE_STAT_REJECTED;
                return -1;
            }
            hw->core_status = 0U;
            hw->core_done_status = 0U; /* Cleared on ACK: forces read-before-ACK proof! */
        }
        return 0;
    }
    if (off == OPENNPU_MMU_REG_CTRL) {
        if ((val & (1U << 3)) != 0U) {
            hw->mmu_status &= ~OPENNPU_MMU_STAT_FAULT;
            hw->mmu_fault_va = 0U;
        }
        hw->mmu_ctrl = val & ~(1U << 3);
        return 0;
    }
    if (off >= OPENNPU_MMU_TBL_BASE && off < OPENNPU_MMU_TBL_BASE + 1024U) {
        uint32_t ctx = (hw->mmu_ctrl >> 4) & 0x3U;
        uint32_t slot = (off - OPENNPU_MMU_TBL_BASE) >> 2;
        hw->mmu_tbl[ctx][slot] = val;
        return 0;
    }
    return 0;
}

static int mock_sync_slot(void *u, uint32_t slot_idx, uint32_t dir, uint32_t off, uint32_t sz) {
    mock_hw_t *hw = (mock_hw_t *)u;
    (void)dir;
    if (sz == 0U || (uint64_t)off + (uint64_t)sz > OPENNPU_SEG_SIZE) {
        return -1;
    }
    if (slot_idx < hw->ro_slots) {
        hw->sync_ro_calls++;
    } else {
        hw->sync_rw_calls++;
    }
    return 0;
}

static int mock_dma_begin(void *u) { (void)u; return 0; }
static int mock_dma_end(void *u)   { (void)u; return 0; }

static void write_str(const char *path, const char *s) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(s, 1, strlen(s), fp) == strlen(s));
    CHECK(fclose(fp) == 0);
}

static void create_mock_zcu102_hwmon(const char *root) {
    char d[600], p[640];
    CHECK(mkdir(root, 0700) == 0);
    for (int i = 0; i < 2; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i);
        CHECK(mkdir(d, 0700) == 0);
        snprintf(p, sizeof(p), "%s/name", d); write_str(p, "max20751\n");
        snprintf(p, sizeof(p), "%s/power1_input", d); write_str(p, "99000000\n");
    }
    for (int i = 0; i < 18; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i + 2);
        CHECK(mkdir(d, 0700) == 0);
        char nm[32];
        snprintf(nm, sizeof(nm), "ina226_u%d\n", 76 + i);
        snprintf(p, sizeof(p), "%s/name", d); write_str(p, nm);
        snprintf(p, sizeof(p), "%s/in1_input", d); write_str(p, "3\n");
        snprintf(p, sizeof(p), "%s/in2_input", d); write_str(p, "845\n");
        snprintf(p, sizeof(p), "%s/curr1_input", d); write_str(p, "650\n");
        snprintf(p, sizeof(p), "%s/power1_input", d);
        write_str(p, (i == 0) ? "1500000\n" : "500000\n");
    }
}

static void cleanup_mock_hwmon(const char *root) {
    char d[600], p[640];
    for (int i = 0; i < 2; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i);
        snprintf(p, sizeof(p), "%s/name", d); unlink(p);
        snprintf(p, sizeof(p), "%s/power1_input", d); unlink(p);
        rmdir(d);
    }
    for (int i = 0; i < 18; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i + 2);
        snprintf(p, sizeof(p), "%s/name", d); unlink(p);
        snprintf(p, sizeof(p), "%s/in1_input", d); unlink(p);
        snprintf(p, sizeof(p), "%s/in2_input", d); unlink(p);
        snprintf(p, sizeof(p), "%s/curr1_input", d); unlink(p);
        snprintf(p, sizeof(p), "%s/power1_input", d); unlink(p);
        rmdir(d);
    }
    rmdir(root);
}

static void populate_3pool_150_slots(struct opennpu_slot_table *tbl, uint32_t ro_cnt) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->pa_w = OPENNPU_PA_W_ZCU102;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < 112U; ++i) {
        tbl->slots[idx].phys_addr = 0x800000000ULL + ((uint64_t)i << 24);
        tbl->slots[idx].pool_kind = OPENNPU_POOL_HIGH_DDR;
        tbl->slots[idx].flags = (idx < ro_cnt) ? OPENNPU_SLOT_FLAG_RO : 0U;
        idx++;
    }
    for (uint32_t i = 0; i < 22U; ++i) {
        tbl->slots[idx].phys_addr = 0x20000000ULL + ((uint64_t)i << 24);
        tbl->slots[idx].pool_kind = OPENNPU_POOL_LOW_PAGE;
        tbl->slots[idx].flags = (idx < ro_cnt) ? OPENNPU_SLOT_FLAG_RO : 0U;
        idx++;
    }
    for (uint32_t i = 0; i < 16U; ++i) {
        tbl->slots[idx].phys_addr = 0x37000000ULL + ((uint64_t)i << 24);
        tbl->slots[idx].pool_kind = OPENNPU_POOL_LOW_CMA;
        tbl->slots[idx].flags = (idx < ro_cnt) ? OPENNPU_SLOT_FLAG_RO : 0U;
        idx++;
    }
    tbl->count = idx;
}

static void test_sha256_kat_and_cli_parser(void) {
    char hex[65];
    opennpu_sha256_hex((const uint8_t *)"abc", 3U, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    opennpu_sha256_hex((const uint8_t *)"", 0U, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);

    opennpu_mem_backend_t be;
    CHECK(opennpu_parse_backend("opennpu_mem", &be) == OPENNPU_RUN_OK && be == OPENNPU_MEM_BACKEND_DRIVER);
    CHECK(opennpu_parse_backend("udmabuf", &be) == OPENNPU_RUN_OK && be == OPENNPU_MEM_BACKEND_UDMABUF);
    CHECK(opennpu_parse_backend("invalid", &be) == OPENNPU_RUN_ERR_ARG);
    g_pass++;
}

static void test_opennpu_mem_3pool_and_4ctx(const char *hwmon_root) {
    mock_hw_t hw;
    memset(&hw, 0, sizeof(hw));
    hw.mmu_status = OPENNPU_MMU_STAT_INIT_DONE;
    hw.mmu_cap_pa_w = 40U;
    hw.ro_slots = 96U;
    /* Pre-seed stale trailing slot 200 to verify reprogram invalidates it! */
    hw.mmu_tbl[0][200] = 0x80000001U;

    opennpu_ops_t ops = {
        .reg_read = mock_reg_read, .reg_write = mock_reg_write, .sync_slot = mock_sync_slot,
        .user = &hw, .dma_begin = mock_dma_begin, .dma_end = mock_dma_end
    };
    opennpu_run_cfg_t *cfg = (opennpu_run_cfg_t *)calloc(1, sizeof(*cfg));
    CHECK(cfg != NULL);
    cfg->backend = OPENNPU_MEM_BACKEND_DRIVER;
    cfg->pa_w = 40U;
    cfg->active_ctx = 0U;
    cfg->decode_steps = 8U;
    cfg->total_gops = 12.0;
    cfg->hwmon_root = hwmon_root;
    static const uint8_t payload[] = "OPENNPU_NEXT_Q3_06B_BF16_OUTPUT";
    cfg->output_bytes = payload;
    cfg->output_len = sizeof(payload) - 1U;
    populate_3pool_150_slots(&cfg->slots, 96U);

    opennpu_run_result_t res;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_OK);
    CHECK(res.slot_count == 150U && res.ro_slot_count == 96U);
    CHECK(hw.mmu_tbl[0][0] == 0xC0000800U);   /* valid=1, RO=1, High DDR 0x8_0000_0000 */
    CHECK(hw.mmu_tbl[0][96] == 0x80000860U);  /* valid=1, RO=0, RW slot */
    CHECK(hw.mmu_tbl[0][200] == 0U);          /* Trailing stale slot wiped! */
    CHECK(res.cycles == 8ULL * 150000ULL);
    CHECK(res.mmu_faults == 0U);
    CHECK(res.weight_sync_calls == 96ULL);
    CHECK(res.decode_weight_sync_calls == 0ULL);
    CHECK(hw.sync_ro_calls == 96ULL);
    CHECK(res.act_sync_calls == 16ULL);
    CHECK(!res.power_degraded);
    CHECK(fabs(res.power_w - 10.0) < 0.05);
    CHECK(res.gops_per_w > 0.0 && res.tok_per_w > 0.0);

    /* 4-context switch + isolation check */
    CHECK(opennpu_switch_ctx(&ops, 3U) == OPENNPU_RUN_OK);
    CHECK(((hw.mmu_ctrl >> 1) & 0x3U) == 3U);
    CHECK(hw.mmu_tbl[3][0] == 0U);

    char json[1024];
    size_t jlen = 0;
    CHECK(opennpu_format_json(&res, json, sizeof(json), &jlen) == OPENNPU_RUN_OK);
    CHECK(strstr(json, "\"backend\":\"opennpu_mem\"") != NULL);
    CHECK(strstr(json, "\"mmu_faults\":0") != NULL);
    CHECK(strstr(json, "\"power_w\":10.0000") != NULL);

    res.power_degraded = true;
    CHECK(opennpu_format_json(&res, json, sizeof(json), &jlen) == OPENNPU_RUN_OK);
    CHECK(strstr(json, "\"power_w\":null,\"energy_mj\":null,\"gops_per_w\":null,\"tok_per_w\":null") != NULL);
    free(cfg);
    g_pass++;
}

static void test_udmabuf_backward_compat(const char *hwmon_root) {
    mock_hw_t hw;
    memset(&hw, 0, sizeof(hw));
    hw.mmu_status = OPENNPU_MMU_STAT_INIT_DONE;
    hw.mmu_cap_pa_w = 40U;
    hw.mmu_ctrl = 1U;

    opennpu_ops_t ops = { .reg_read = mock_reg_read, .reg_write = mock_reg_write, .sync_slot = NULL, .user = &hw };
    opennpu_run_cfg_t *cfg = (opennpu_run_cfg_t *)calloc(1, sizeof(*cfg));
    CHECK(cfg != NULL);
    cfg->backend = OPENNPU_MEM_BACKEND_UDMABUF;
    cfg->pa_w = 40U;
    cfg->decode_steps = 4U;
    cfg->udmabuf_phys = 0x36400000U;
    cfg->udmabuf_size = 0x23000000U;
    cfg->hwmon_root = hwmon_root;
    static const uint8_t payload[] = "UDMABUF_COMPAT";
    cfg->output_bytes = payload;
    cfg->output_len = sizeof(payload) - 1U;

    opennpu_run_result_t res;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_OK);
    CHECK((hw.mmu_ctrl & 1U) == 0U);
    CHECK(res.cycles == 4ULL * 150000ULL);
    free(cfg);
    g_pass++;
}

static void test_fault_and_negative_controls(const char *hwmon_root) {
    mock_hw_t hw;
    memset(&hw, 0, sizeof(hw));
    hw.mmu_status = OPENNPU_MMU_STAT_INIT_DONE;
    hw.mmu_cap_pa_w = 40U;
    hw.inject_ro_fault = true;

    opennpu_ops_t ops = {
        .reg_read = mock_reg_read, .reg_write = mock_reg_write, .sync_slot = mock_sync_slot,
        .user = &hw, .dma_begin = mock_dma_begin, .dma_end = mock_dma_end
    };
    opennpu_run_cfg_t *cfg = (opennpu_run_cfg_t *)calloc(1, sizeof(*cfg));
    CHECK(cfg != NULL);
    cfg->backend = OPENNPU_MEM_BACKEND_DRIVER;
    cfg->pa_w = 40U;
    cfg->decode_steps = 4U;
    cfg->total_gops = 10.0;
    cfg->hwmon_root = hwmon_root;
    populate_3pool_150_slots(&cfg->slots, 96U);

    /* 1. RO=1 fault -> fail closed, ACK DONE cleared, 0 gops_per_w, empty sha256 */
    opennpu_run_result_t res;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_MMU_FAULT);
    CHECK(res.mmu_faults == 1U && res.mmu_fault_va == 0x01000DE0U);
    CHECK(hw.core_status == 0U);
    CHECK(res.gops_per_w == 0.0 && res.sha256[0] == '\0');

    /* 2. Misaligned CMA PA (0x3640_0000) -> OPENNPU_RUN_ERR_ALIGN */
    hw.inject_ro_fault = false;
    cfg->slots.slots[0].phys_addr = 0x36400000ULL;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_ALIGN);

    /* 3. Out-of-PA_W=40 PA (0x100_0000_0000) -> OPENNPU_RUN_ERR_PA_RANGE */
    cfg->slots.slots[0].phys_addr = 0x10000000000ULL;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_PA_RANGE);

    /* 4. All-RO table (0 RW slots) -> OPENNPU_RUN_ERR_ARG */
    populate_3pool_150_slots(&cfg->slots, 150U);
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_ARG);

    /* 5. NULL output_bytes with output_len > 0 -> OPENNPU_RUN_ERR_ARG */
    populate_3pool_150_slots(&cfg->slots, 96U);
    cfg->output_bytes = NULL;
    cfg->output_len = 64U;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_ARG);

    /* 5b. Missing DMA quarantine callbacks for OPENNPU_MEM -> OPENNPU_RUN_ERR_ARG */
    opennpu_ops_t no_quar_ops = ops;
    no_quar_ops.dma_begin = NULL;
    cfg->output_len = 0U;
    CHECK(opennpu_execute(&no_quar_ops, cfg, &res) == OPENNPU_RUN_ERR_ARG);

    /* 6. PA_W=48 accepted when HW CAP reports PA_W=48 */
    /* Step 1 leaves an unexpected MMU fault quarantined. Simulate reset before reuse. */
    CHECK((hw.mmu_status & OPENNPU_MMU_STAT_FAULT) != 0);
    hw.mmu_status = OPENNPU_MMU_STAT_INIT_DONE;
    hw.mmu_cap_pa_w = 48U;
    cfg->pa_w = 48U;
    cfg->slots.pa_w = 48U;
    cfg->slots.slots[0].phys_addr = 0xFFFFFF000000ULL;
    cfg->output_len = 0U;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_OK);
    CHECK(res.done_status == 0U);
    CHECK(hw.mmu_tbl[0][0] == 0xC0FFFFFFU);

    /* 7. C-14 Negative Control: DONE=1, FATAL=0, MMU=0, DONE_STATUS=0x00001001 -> MUST FAIL CLOSED! */
    hw.inject_done_status = 0x00001001U;
    CHECK(opennpu_execute(&ops, cfg, &res) == OPENNPU_RUN_ERR_CORE_STATUS);
    CHECK(res.status == OPENNPU_RUN_ERR_CORE_STATUS);
    CHECK(res.done_status == 0x00001001U);
    {
        char jbuf[1024];
        size_t jlen = 0U;
        CHECK(opennpu_format_json(&res, jbuf, sizeof(jbuf), &jlen) == OPENNPU_RUN_OK);
        CHECK(strstr(jbuf, "\"done_status\":\"0x00001001\"") != NULL);
    }
    hw.inject_done_status = 0U;

    /* 8. RTL-faithful mock rejects idle CTRL=2 (ACK without DONE) with REJECTED */
    CHECK(hw.core_status == 0U);
    CHECK(mock_reg_write(&hw, OPENNPU_CORE_REG_CTRL, 2U) == -1);
    CHECK((hw.core_status & OPENNPU_CORE_STAT_REJECTED) != 0U);
    hw.core_status = 0U;

    free(cfg);
    g_pass++;
}

int main(int argc, char **argv) {
    CHECK(argc > 1 && argv[1][0] != '\0');
    char tmpl[512];
    CHECK(snprintf(tmpl, sizeof(tmpl), "%s/opennpu_runner_hwmon_XXXXXX", argv[1]) < (int)sizeof(tmpl));
    char *created = mkdtemp(tmpl);
    CHECK(created != NULL);

    char hwmon_dir[544];
    CHECK(snprintf(hwmon_dir, sizeof(hwmon_dir), "%s/hwmon", created) < (int)sizeof(hwmon_dir));
    create_mock_zcu102_hwmon(hwmon_dir);

    test_sha256_kat_and_cli_parser();
    test_opennpu_mem_3pool_and_4ctx(hwmon_dir);
    test_udmabuf_backward_compat(hwmon_dir);
    test_fault_and_negative_controls(hwmon_dir);

    cleanup_mock_hwmon(hwmon_dir);
    rmdir(created);
    printf("test_opennpu_runner: %d/4 PASS\n", g_pass);
    return 0;
}
