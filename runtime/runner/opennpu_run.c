#define _POSIX_C_SOURCE 200809L

#include "opennpu_runner.h"
#include "opennpu_receipt.h"

#include <ctype.h>
#include <dirent.h>
#include <sys/sysmacros.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define OPENNPU_CORE_REG_FETCH_LO   0x090U
#define OPENNPU_CORE_REG_FETCH_HI   0x094U
#define OPENNPU_MMU_STAT_FAULT_RO  (1U << 4)
#define OPENNPU_MMU_STAT_FAULT_WR  (1U << 5)
#define UIO_MAP_SIZE        4096U
#define UDMABUF_MAX_BYTES   0x23000000ULL /* 560 MiB */
#define LOW_DDR_LIMIT       0x80000000ULL /* 2 GiB */
#define HIGH_DDR_BASE       0x800000000ULL /* ZCU102 High DDR 32 GiB */
#define PAGE_DESC_BYTES     128ULL        /* Page descriptor size in the control interface */
#define MAX_JSON_FILE_BYTES (1048576ULL)  /* 1 MiB cap for task.json */
#define MAX_IMG_FILE_BYTES  (512ULL * 1024ULL * 1024ULL) /* 512 MiB userspace read cap */
#define MAX_SELFTEST_BUDGET (256ULL * 1024ULL * 1024ULL) /* 256 MiB aggregate userspace selftest budget */

#include "opennpu_hal.h"
#include "opennpu_lifecycle.h"

/* =========================================================================
 * Bounded File & Sysfs Streaming Readers (No fseek on sysfs!)
 * ========================================================================= */
static bool read_entire_file_bounded(const char *path, size_t max_bytes, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > (uint64_t)max_bytes) {
        (void)fclose(fp);
        return false;
    }
    size_t ulen = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(ulen > 0 ? ulen : 1U);
    if (!buf) { (void)fclose(fp); return false; }
    if (ulen > 0 && fread(buf, 1, ulen, fp) != ulen) {
        free(buf);
        (void)fclose(fp);
        return false;
    }
    if (fclose(fp) != 0) {
        free(buf);
        return false;
    }
    *out_buf = buf;
    *out_len = ulen;
    return true;
}

static bool read_sysfs_text(const char *path, char *buf, size_t buf_sz) {
    if (!path || !buf || buf_sz < 2U) return false;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    size_t total = 0;
    while (total + 1U < buf_sz) {
        ssize_t r = read(fd, buf + total, buf_sz - 1U - total);
        if (r < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return false;
        }
        if (r == 0) break;
        total += (size_t)r;
    }
    /* Reject truncated sysfs files if unread bytes remain */
    if (total + 1U == buf_sz) {
        char extra = 0;
        ssize_t r;
        do { r = read(fd, &extra, 1); } while (r < 0 && errno == EINTR);
        if (r != 0) {
            (void)close(fd);
            return false;
        }
    }
    if (close(fd) != 0 || total == 0U) return false;
    if (memchr(buf, '\0', total) != NULL) return false;
    buf[total] = '\0';
    while (total > 0U && isspace((unsigned char)buf[total - 1U])) {
        buf[--total] = '\0';
    }
    return total > 0U;
}

static bool parse_u64_strict(const char *s, uint64_t *out, int base) {
    if (!s || *s == '\0' || (base != 10 && base != 16)) return false;
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '\0' || *s == '+' || *s == '-') return false;
    if (base == 16 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
        if (*s == '\0') return false;
    }
    /* Strict digit-grammar check before strtoull (rejects 0x+40, 0x0x40, signs) */
    const char *d = s;
    size_t ndigits = 0;
    while (*d && !isspace((unsigned char)*d)) {
        bool ok = (base == 16) ? (isxdigit((unsigned char)*d) != 0) : (isdigit((unsigned char)*d) != 0);
        if (!ok) return false;
        ndigits++;
        d++;
    }
    if (ndigits == 0U) return false;
    while (*d && isspace((unsigned char)*d)) d++;
    if (*d != '\0') return false;

    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, base);
    if (errno != 0 || end != s + ndigits) return false;
    *out = (uint64_t)v;
    return true;
}

/* =========================================================================
 * Strict Top-Level JSON Object Parser for task.json (Unique Keys, Complete Tokens)
 * ========================================================================= */
typedef struct {
    uint64_t table_off;
    uint64_t pages;
    uint64_t task_tag;
    uint64_t image_bytes;
    uint64_t output_off;
    uint64_t output_bytes;
    char     image_sha256[65];
} task_meta_t;

static void skip_ws(const char **p) {
    /* Strict RFC 8259 JSON whitespace only: space, tab, LF, CR */
    while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}

static bool parse_json_string(const char **p, char *out, size_t out_sz) {
    if (**p != '"') return false;
    (*p)++;
    size_t i = 0;
    while (**p && **p != '"') {
        unsigned char ch = (unsigned char)**p;
        if (ch < 0x20U) return false; /* Reject unescaped control chars */
        char decoded = (char)ch;
        if (ch == '\\') {
            (*p)++;
            switch (**p) {
                case '"':  decoded = '"';  break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/';  break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                default:   return false;
            }
        }
        if (out) {
            if (i + 1U >= out_sz) return false;
            out[i++] = decoded;
        }
        (*p)++;
    }
    if (**p != '"') return false;
    (*p)++;
    if (out) out[i] = '\0';
    return true;
}

static bool skip_json_number(const char **p) {
    const char *s = *p;
    if (*s == '-') s++;
    if (*s == '0') {
        s++;
        if (isdigit((unsigned char)*s)) return false; /* Reject leading zeros */
    } else if (*s >= '1' && *s <= '9') {
        while (isdigit((unsigned char)*s)) s++;
    } else {
        return false;
    }
    if (*s == '.') {
        s++;
        if (!isdigit((unsigned char)*s)) return false;
        while (isdigit((unsigned char)*s)) s++;
    }
    if (*s == 'e' || *s == 'E') {
        s++;
        if (*s == '+' || *s == '-') s++;
        if (!isdigit((unsigned char)*s)) return false;
        while (isdigit((unsigned char)*s)) s++;
    }
    *p = s;
    return true;
}

static bool skip_json_value(const char **p, int depth) {
    if (depth > 8) return false;
    skip_ws(p);
    if (**p == '"') return parse_json_string(p, NULL, 0);
    if (**p == '{' || **p == '[') {
        char open_c = **p;
        char close_c = (open_c == '{') ? '}' : ']';
        (*p)++;
        skip_ws(p);
        if (**p == close_c) { (*p)++; return true; }
        for (;;) {
            skip_ws(p);
            if (open_c == '{') {
                if (!parse_json_string(p, NULL, 0)) return false;
                skip_ws(p);
                if (**p != ':') return false;
                (*p)++;
            }
            if (!skip_json_value(p, depth + 1)) return false;
            skip_ws(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == close_c) { (*p)++; return true; }
            return false;
        }
    }
    if (strncmp(*p, "true", 4) == 0)  { *p += 4; return true; }
    if (strncmp(*p, "false", 5) == 0) { *p += 5; return true; }
    if (strncmp(*p, "null", 4) == 0)  { *p += 4; return true; }
    if (**p == '-' || isdigit((unsigned char)**p)) {
        return skip_json_number(p);
    }
    return false;
}

static bool parse_json_u64_token(const char **p, uint64_t *out) {
    skip_ws(p);
    if (!isdigit((unsigned char)**p)) return false;
    if ((*p)[0] == '0' && isdigit((unsigned char)(*p)[1])) return false; /* Reject JSON leading zeros */
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(*p, &end, 10);
    if (errno != 0 || end == *p) return false;
    if (*end != '\0' && *end != ',' && *end != '}' && !isspace((unsigned char)*end)) return false;
    *p = end;
    *out = (uint64_t)v;
    return true;
}

static bool is_valid_sha256_hex(const char *s) {
    if (!s || strlen(s) != 64U) return false;
    for (size_t i = 0; i < 64U; ++i) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return true;
}

static bool parse_task_json(const char *path, task_meta_t *m) {
    memset(m, 0, sizeof(*m));
    uint8_t *raw = NULL;
    size_t len = 0;
    if (!read_entire_file_bounded(path, (size_t)MAX_JSON_FILE_BYTES, &raw, &len) || len == 0 ||
        memchr(raw, '\0', len) != NULL) {
        free(raw);
        return false;
    }
    char *txt = (char *)malloc(len + 1U);
    if (!txt) { free(raw); return false; }
    memcpy(txt, raw, len);
    txt[len] = '\0';
    free(raw);

    const char *p = txt;
    skip_ws(&p);
    if (*p != '{') { free(txt); return false; }
    p++;

    uint32_t seen_mask = 0U;
    char seen_keys[64][64];
    size_t seen_count = 0;
    bool parse_ok = true;
    skip_ws(&p);
    if (*p == '}') {
        parse_ok = false;
    } else {
        for (;;) {
            skip_ws(&p);
            char key[64];
            if (!parse_json_string(&p, key, sizeof(key))) { parse_ok = false; break; }
            for (size_t k = 0; k < seen_count; ++k) {
                if (strcmp(seen_keys[k], key) == 0) { parse_ok = false; break; }
            }
            if (!parse_ok || seen_count >= 64U) { parse_ok = false; break; }
            memcpy(seen_keys[seen_count++], key, sizeof(key));
            skip_ws(&p);
            if (*p != ':') { parse_ok = false; break; }
            p++;
            skip_ws(&p);

            if (strcmp(key, "table") == 0) {
                if ((seen_mask & (1U << 0)) || !parse_json_u64_token(&p, &m->table_off)) { parse_ok = false; break; }
                seen_mask |= (1U << 0);
            } else if (strcmp(key, "pages") == 0) {
                if ((seen_mask & (1U << 1)) || !parse_json_u64_token(&p, &m->pages)) { parse_ok = false; break; }
                seen_mask |= (1U << 1);
            } else if (strcmp(key, "task_tag") == 0) {
                if ((seen_mask & (1U << 2)) || !parse_json_u64_token(&p, &m->task_tag)) { parse_ok = false; break; }
                seen_mask |= (1U << 2);
            } else if (strcmp(key, "image_bytes") == 0) {
                if ((seen_mask & (1U << 3)) || !parse_json_u64_token(&p, &m->image_bytes)) { parse_ok = false; break; }
                seen_mask |= (1U << 3);
            } else if (strcmp(key, "output") == 0) {
                if ((seen_mask & (1U << 4)) || !parse_json_u64_token(&p, &m->output_off)) { parse_ok = false; break; }
                seen_mask |= (1U << 4);
            } else if (strcmp(key, "output_bytes") == 0) {
                if ((seen_mask & (1U << 5)) || !parse_json_u64_token(&p, &m->output_bytes)) { parse_ok = false; break; }
                seen_mask |= (1U << 5);
            } else if (strcmp(key, "image_sha256") == 0) {
                if ((seen_mask & (1U << 6)) || !parse_json_string(&p, m->image_sha256, sizeof(m->image_sha256))) {
                    parse_ok = false;
                    break;
                }
                seen_mask |= (1U << 6);
            } else {
                if (!skip_json_value(&p, 1)) { parse_ok = false; break; }
            }

            skip_ws(&p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') { p++; break; }
            parse_ok = false;
            break;
        }
    }
    if (parse_ok) {
        skip_ws(&p);
        if (*p != '\0') parse_ok = false;
    }
    free(txt);

    /* All 7 required keys (including 64-hex image_sha256) MUST be present & valid */
    if (!parse_ok || seen_mask != 0x7FU || !is_valid_sha256_hex(m->image_sha256)) return false;
    if (m->pages == 0ULL || m->pages > 0xFFFFFFFFULL || m->task_tag > 0xFFFFULL) return false;
    if (m->image_bytes == 0ULL || m->image_bytes > 0x100000000ULL || m->output_bytes == 0ULL) return false;
    if ((m->table_off & 0x3FULL) != 0ULL) return false;
    /* Checked table extent: table_off + pages * 128 <= image_bytes */
    if (m->pages > (m->image_bytes / PAGE_DESC_BYTES)) return false;
    uint64_t tbl_bytes = m->pages * PAGE_DESC_BYTES;
    if (m->table_off > m->image_bytes || tbl_bytes > m->image_bytes - m->table_off) return false;
    if (m->output_off > m->image_bytes || m->output_bytes > m->image_bytes - m->output_off) return false;
    return true;
}

/* =========================================================================
 * Real Linux Hardware Backend (UIO + opennpu_mem.ko / u-dma-buf) & Mock
 * ========================================================================= */
typedef struct {
    bool                 mock;
    opennpu_mem_backend_t     backend;
    bool                 dma_quiescent;
    /* Real UIO */
    int                  uio_fd;
    volatile uint32_t   *uio_regs;
    /* Real opennpu_mem.ko */
    int                  mem_fd;
    bool                 mem_allocated;
    struct opennpu_slot_table slots;
    uint8_t             *slot_maps[OPENNPU_MAX_SLOTS];
    /* Real udmabuf */
    int                  udma_fd;
    uint8_t             *udma_map;
    size_t               udma_map_sz;
    uint64_t             udma_phys;
    opennpu_hal_t           hal;
    opennpu_hal_mock_state_t mock_hw;
    uint32_t             m_first_err_diag;
    uint32_t             mock_ports;
    uint32_t             mock_done;
    uint32_t             mock_diag;
    uint8_t             *m_arena;
    size_t               m_arena_sz;
    uint64_t             m_output_off;
    uint64_t             m_output_bytes;
    bool                 ro_poison_en;
    bool                 selftest_loopback;
    /* Count only successful HAL ownership transitions, including mock leases. */
    uint64_t             dma_begin_count;
    uint64_t             dma_end_count;
    uint64_t             weight_sync_calls;
    uint64_t             decode_weight_sync_calls;
    uint64_t             act_sync_calls;
    bool                 in_decode_loop;
} hw_ctx_t;

static uint32_t hw_reg_read(void *u, uint32_t off) {
    hw_ctx_t *h = u;
    if (!h->mock) return opennpu_hal_read32(h->uio_regs, off);
    return opennpu_hal_mock_read(&h->mock_hw, off);
}

static int hw_reg_write(void *u, uint32_t off, uint32_t val) {
    hw_ctx_t *h = u;
    return h->mock ? opennpu_hal_mock_write(&h->mock_hw, off, val)
                   : opennpu_hal_write32(h->uio_regs, off, val);
}

static int hw_dma_begin(void *u) {
    hw_ctx_t *h = u;
    int rc = h->mock ? opennpu_hal_mock_begin(&h->mock_hw) : ioctl(h->mem_fd, OPENNPU_MEM_IOC_DMA_BEGIN);
    if (rc == 0) ++h->dma_begin_count;
    return rc;
}

static int hw_dma_end(void *u) {
    hw_ctx_t *h = u;
    int rc = h->mock ? opennpu_hal_mock_end(&h->mock_hw) : ioctl(h->mem_fd, OPENNPU_MEM_IOC_DMA_END);
    if (rc == 0) ++h->dma_end_count;
    return rc;
}

/* Only tensor effects are simulated here. CSR transitions belong to HAL. */
static void mock_loopback(hw_ctx_t *h) {
    if (h->selftest_loopback && h->m_arena && h->m_output_bytes > 0ULL &&
               h->m_output_off <= h->m_arena_sz &&
               h->m_output_bytes <= h->m_arena_sz - h->m_output_off &&
               h->m_output_bytes <= OPENNPU_SEG_SIZE) {
        /* Translate source VA 0 and output VA through active Context-0 MMU entries */
        uint32_t act_ctx = (h->mock_hw.mmu_ctrl >> 1) & 0x3U;
        bool seg_en = (h->mock_hw.mmu_ctrl & 1U) != 0U;
        uint32_t ent0 = h->mock_hw.tbl[act_ctx][0];
        uint32_t out_sl = (uint32_t)(h->m_output_off >> OPENNPU_SEG_SHIFT);
        uint32_t ent_out = (out_sl < 256U) ? h->mock_hw.tbl[act_ctx][out_sl] : 0U;
        uint64_t src_pa = ((uint64_t)(ent0 & 0xFFFFFFU)) << OPENNPU_SEG_SHIFT;
        uint64_t dst_pa = ((uint64_t)(ent_out & 0xFFFFFFU)) << OPENNPU_SEG_SHIFT;
        bool mmu_ok = seg_en && ((ent0 & (1U << 31)) != 0U) && (src_pa >= HIGH_DDR_BASE) &&
                      ((ent_out & (1U << 31)) != 0U) && ((ent_out & (1U << 30)) == 0U);
        if (mmu_ok) {
            /* Resolve physical backing slots in h->slots by translated PA */
            uint32_t src_idx = OPENNPU_MAX_SLOTS, dst_idx = OPENNPU_MAX_SLOTS;
            for (uint32_t k = 0; k < h->slots.count; ++k) {
                if (h->slots.slots[k].phys_addr == src_pa) src_idx = k;
                if (h->slots.slots[k].phys_addr == dst_pa) dst_idx = k;
            }
            size_t dst_off_in_sl = (size_t)(h->m_output_off & OPENNPU_SEG_MASK);
            if (src_idx < h->slots.count && dst_idx < h->slots.count &&
                dst_off_in_sl + (size_t)h->m_output_bytes <= OPENNPU_SEG_SIZE) {
                const uint8_t *sptr = h->m_arena + (size_t)src_idx * (size_t)OPENNPU_SEG_SIZE;
                uint8_t *dptr = h->m_arena + (size_t)dst_idx * (size_t)OPENNPU_SEG_SIZE + dst_off_in_sl;
                for (size_t b = 0; b < (size_t)h->m_output_bytes; ++b) {
                    dptr[b] = (uint8_t)(sptr[b] ^ 0x5AU);
                }
            }
        }
    }
}

static bool hw_dispatch(hw_ctx_t *h, uint32_t table_addr, uint32_t pages, uint32_t tag,
                        bool poison, opennpu_hal_result_t *result) {
    if (h->mock) {
        h->mock_hw.check_write = poison;
        h->mock_hw.write_va = (uint32_t)h->m_output_off;
        h->mock_hw.inject_done = h->mock_done;
        h->mock_hw.inject_diag = h->mock_diag;
    }
    const opennpu_hal_task_t task = {
        .table_addr = table_addr, .page_count = pages, .tag = tag, .expect_fault = poison
    };
    h->hal.no_dma = (h->backend == OPENNPU_MEM_BACKEND_UDMABUF);
    h->dma_quiescent = false;
    int rc = opennpu_hal_dispatch_once(&h->hal, &task, result);
    h->dma_quiescent = result->quiescent;
    if (h->mock && rc == 0 && h->selftest_loopback) mock_loopback(h);
    return h->dma_quiescent && rc == (poison ? OPENNPU_RUN_ERR_MMU_FAULT : OPENNPU_RUN_OK);
}

static int hw_sync_slot(void *u, uint32_t slot_idx, uint32_t dir, uint32_t off, uint32_t sz) {
    hw_ctx_t *h = (hw_ctx_t *)u;
    if (slot_idx >= h->slots.count || sz == 0U || (uint64_t)off + (uint64_t)sz > OPENNPU_SEG_SIZE) {
        return -1;
    }
    bool is_ro = (h->slots.slots[slot_idx].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
    if (!h->mock) {
        struct opennpu_sync_req req = { .slot_idx = slot_idx, .dir = dir, .offset = off, .size = sz };
        if (ioctl(h->mem_fd, OPENNPU_MEM_IOC_SYNC, &req) != 0) {
            return -1;
        }
    }
    if (is_ro) {
        if (h->in_decode_loop) h->decode_weight_sync_calls++;
        else h->weight_sync_calls++;
    } else {
        h->act_sync_calls++;
    }
    return 0;
}

static bool hw_verify_idle(hw_ctx_t *h, bool mmu_present) {
    uint32_t cst = hw_reg_read(h, OPENNPU_CORE_REG_STATUS);
    if ((cst & (OPENNPU_CORE_STAT_BUSY | OPENNPU_CORE_STAT_DONE | OPENNPU_CORE_STAT_FATAL)) != 0U) {
        return false;
    }
    if (mmu_present) {
        uint32_t mst = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
        if ((mst & (OPENNPU_MMU_STAT_CORE_BUSY | OPENNPU_MMU_STAT_INFLIGHT)) != 0U) {
            return false;
        }
    }
    return true;
}

static bool hw_verify_idle_and_clean(hw_ctx_t *h, bool mmu_present) {
    return mmu_present && opennpu_hal_check_clean_idle(&h->hal) == 0;
}

/* Confirm final MMU enable + active_ctx + tbl_wr_ctx by hardware register readback,
 * accounting for self-clearing FAULT_CLR bit 3. */
static bool hw_confirm_mmu_active(hw_ctx_t *h, uint32_t expected_ctx, uint32_t *out_active_ctx) {
    uint32_t rb = hw_reg_read(h, OPENNPU_MMU_REG_CTRL);
    uint32_t got_ctx = (rb >> 1) & 0x3U;
    if (out_active_ctx) *out_active_ctx = got_ctx;
    return ((rb & 1U) == 1U) && (got_ctx == expected_ctx) && (((rb >> 4) & 0x3U) == expected_ctx);
}

/* RTL poison completion diagnostic contract
 *   - If done_status == 0x0000 (clean sink): first_err_diag MUST be 0x00000000.
 *   - If done_status == 0x1001 (child_done_error from AXI write SLVERR): because
 *     `diag_task_err = done_valid && (done_status != 0)` guarantees latching in RTL,
 *     first_err_diag MUST be NON-ZERO and match a DMA write/SLVERR event:
 *       bit[31]=1, engine_id[30:28]=2 (DMA), bad_wait[27:25]=0,
 *       complete_error[24:22] has PE(0)=0 & COMP(1)=0 (only DMA bit 2 allowed),
 *       vpu_st[21:18]=0, pe_st[17:16]=0,
 *       dma_flags[15:8] has NO read/op20/indexed bits (0xCC == 0) and >=1 write/berr bit
 *       (store_pipe_error=0x20 | store_error=0x10 | axi_berr=0x02 -> (dma_fl & 0x32) != 0;
 *        standalone engine_fatal[2]=0x01 without write/berr is strictly rejected!). */
static bool poison_completion_diag_valid(uint32_t done_status, uint32_t first_err_diag) {
    if (done_status == 0U) {
        return (first_err_diag == 0U);
    }
    if (done_status != 0x1001U || first_err_diag == 0U) return false;
    uint32_t valid    = (first_err_diag >> 31) & 1U;
    uint32_t eng_id   = (first_err_diag >> 28) & 7U;
    uint32_t bad_wait = (first_err_diag >> 25) & 7U;
    uint32_t comp_err = (first_err_diag >> 22) & 7U;
    uint32_t vpu_st   = (first_err_diag >> 18) & 0xFU;
    uint32_t pe_st    = (first_err_diag >> 16) & 3U;
    uint32_t dma_fl   = (first_err_diag >> 8) & 0xFFU;
    if (valid != 1U || eng_id != 2U || bad_wait != 0U || (comp_err & 3U) != 0U || vpu_st != 0U || pe_st != 0U) {
        return false;
    }
    if ((dma_fl & 0xCCU) != 0U || (dma_fl & 0x32U) == 0U) return false;
    return true;
}

static bool hw_close(hw_ctx_t *h) {
    if (!h) return true;
    bool ok = true;
    if (!h->mock && !h->dma_quiescent) {
        /* OPENNPU_MEM_IOC_DMA_BEGIN already armed kernel quarantine before CTRL=1;
         * skip IOC_FREE so opennpu_release() retains backing DMA buffers until unload/reset. */
        fprintf(stderr, "CRITICAL: DMA not confirmed quiescent; driver quarantine remains armed until reset!\n");
        ok = false;
    } else {
        for (uint32_t i = 0; i < OPENNPU_MAX_SLOTS; ++i) {
            if (h->slot_maps[i] && h->slot_maps[i] != MAP_FAILED) {
                if (munmap(h->slot_maps[i], OPENNPU_SEG_SIZE) != 0) ok = false;
                h->slot_maps[i] = NULL;
            }
        }
        if (h->mem_fd >= 0) {
            if (h->mem_allocated && ioctl(h->mem_fd, OPENNPU_MEM_IOC_FREE) != 0) ok = false;
            if (close(h->mem_fd) != 0) ok = false;
            h->mem_fd = -1;
        }
        if (h->udma_map && h->udma_map != MAP_FAILED) {
            if (munmap(h->udma_map, h->udma_map_sz) != 0) ok = false;
            h->udma_map = NULL;
        }
        if (h->udma_fd >= 0) {
            if (close(h->udma_fd) != 0) ok = false;
            h->udma_fd = -1;
        }
    }
    if (h->uio_regs && h->uio_regs != MAP_FAILED) {
        if (munmap((void *)h->uio_regs, UIO_MAP_SIZE) != 0) ok = false;
        h->uio_regs = NULL;
    }
    if (h->uio_fd >= 0) {
        if (close(h->uio_fd) != 0) ok = false;
        h->uio_fd = -1;
    }
    free(h->m_arena);
    h->m_arena = NULL;
    return ok;
}

static bool hw_open_uio(hw_ctx_t *h, const char *uio_path) {
    h->hal = (opennpu_hal_t) {
        .user = h, .reg_read = hw_reg_read, .reg_write = hw_reg_write,
        .dma_begin = hw_dma_begin, .dma_end = hw_dma_end
    };
    if (h->mock) {
        char dev[64];
        if (opennpu_hal_resolve_uio(uio_path, true, dev) != 0) return false;
        opennpu_hal_mock_init(&h->mock_hw, h->mock_ports ? h->mock_ports : 6U, 40U);
        h->mock_hw.first_err_diag = h->m_first_err_diag;
        h->mock_hw.cycles = 120000U;
        h->mock_hw.fetch_bytes = 65536U;
        return true;
    }
    return opennpu_hal_open_uio(uio_path, &h->uio_fd, &h->uio_regs) == 0;
}

static double ts_ms_diff_local(const struct timespec *a, const struct timespec *b) {
    double dt = (double)(b->tv_sec - a->tv_sec) * 1000.0 + (double)(b->tv_nsec - a->tv_nsec) * 1e-6;
    return (isfinite(dt) && dt > 0.0) ? dt : 0.0;
}

static bool write_json_output(const char *path, const char *json) {
    opennpu_receipt_t out;
    if (!opennpu_receipt_open(&out, path)) return false;
    int n = fprintf(out.stream, "%s\n", json);
    return opennpu_receipt_finish(&out) && n >= 0;

}

/* =========================================================================
 * Submode 1: verify-mmu-id (1-second silicon register handshake check)
 * ========================================================================= */
static int cmd_verify_mmu_id(const char *uio_path, bool mock, const char *json_out,
                             uint32_t expected_ports, uint32_t mock_ports, uint32_t pa_w) {
    hw_ctx_t *h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) return 1;
    h->mock = mock;
    h->mock_ports = mock_ports;
    h->dma_quiescent = true;
    h->uio_fd = h->mem_fd = h->udma_fd = -1;

    if (!hw_open_uio(h, uio_path)) {
        fprintf(stderr, "ERROR: failed to open UIO device %s\n", uio_path);
        (void)hw_close(h);
        free(h);
        return 1;
    }

    uint32_t core_magic = hw_reg_read(h, OPENNPU_CORE_REG_MAGIC);
    uint32_t mmu_id    = hw_reg_read(h, OPENNPU_MMU_REG_ID);
    uint32_t mmu_cap   = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
    uint32_t mmu_stat  = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
    bool pass = opennpu_hal_verify_identity(&h->hal, expected_ports, pa_w) == 0;

    char jbuf[512];
    int n = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"verify-mmu-id\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,"
        "\"core_magic\":\"0x%08x\",\"mmu_id\":\"0x%08x\","
        "\"mmu_cap\":\"0x%08x\",\"n_ports\":%u,\"expected_ports\":%u,\"n_ctx\":%u,\"pa_w\":%u,\"n_tbl\":%u,"
        "\"mmu_status\":\"0x%08x\",\"init_done\":%s}",
        mock ? "mock_simulation" : "zcu102_real_silicon",
        mock ? "true" : "false", pass ? "true" : "false",
        core_magic, mmu_id, mmu_cap,
        (mmu_cap >> 28) & 0xFU, expected_ports, (mmu_cap >> 24) & 0xFU, (mmu_cap >> 16) & 0xFFU, mmu_cap & 0xffffU,
        mmu_stat, ((mmu_stat & OPENNPU_MMU_STAT_INIT_DONE) != 0U) ? "true" : "false"
    );
    bool wok = (n > 0 && (size_t)n < sizeof(jbuf)) && write_json_output(json_out, jbuf);
    bool cok = hw_close(h);
    free(h);
    return (pass && wok && cok) ? 0 : 1;
}

/* =========================================================================
 * Submode 2: run-task (Turnkey ZCU102 Silicon / Mock Execution)
 * ========================================================================= */
typedef struct {
    const char      *image_path;
    const char      *task_json_path;
    const char      *expected_out_path;
    const char      *poison_image_path;
    const char      *poison_task_json_path;
    const char      *uio_path;
    const char      *mem_dev_path;
    const char      *udmabuf_path;
    const char      *udmabuf_phys_file;
    const char      *udmabuf_size_file;
    const char      *ina226_root;
    const char      *json_out;
    opennpu_mem_backend_t backend;
    uint32_t         ctx_id;
    uint32_t         pa_w;
    uint32_t         repeat;
    uint32_t         expected_ports;
    uint32_t         mock_ports;
    uint32_t         mock_done;
    uint32_t         mock_diag;
    uint32_t         mock_initial_diag;
    uint32_t         ro_slots;
    bool             ro_slots_set;
    bool             ro_poison_en;
    uint32_t         ro_poison_va;
    bool             no_power;
    bool             mock;
    double           total_gops;
    uint64_t         tokens;
} run_opts_t;

static bool check_clean_entry(hw_ctx_t *h, const run_opts_t *o) {
    uint32_t cap = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
    if (opennpu_hal_verify_identity(&h->hal, o->expected_ports, o->pa_w) != 0 ||
        !hw_verify_idle_and_clean(h, true)) {
        fprintf(stderr, "ERROR: device identity, exact geometry or clean-entry check failed (cap=0x%08x)\n", cap);
        return false;
    }
    return true;
}

static bool write_arena_range(hw_ctx_t *h, uint64_t va, const uint8_t *src, size_t len) {
    if (h->mock) {
        if (va > h->m_arena_sz || len > h->m_arena_sz - va) return false;
        memcpy(h->m_arena + va, src, len);
        return true;
    }
    size_t written = 0U;
    while (written < len) {
        uint64_t cur = va + written;
        uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
        size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
        if (sl >= h->slots.count || !h->slot_maps[sl]) return false;
        size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
        if (chunk > len - written) chunk = len - written;
        memcpy(h->slot_maps[sl] + soff, src + written, chunk);
        written += chunk;
    }
    return true;
}

static bool read_arena_range(hw_ctx_t *h, uint64_t va, uint8_t *dst, size_t len) {
    if (h->mock) {
        if (va > h->m_arena_sz || len > h->m_arena_sz - va) return false;
        memcpy(dst, h->m_arena + va, len);
        return true;
    }
    size_t copied = 0U;
    while (copied < len) {
        uint64_t cur = va + copied;
        uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
        size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
        if (sl >= h->slots.count || !h->slot_maps[sl]) return false;
        size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
        if (chunk > len - copied) chunk = len - copied;
        memcpy(dst + copied, h->slot_maps[sl] + soff, chunk);
        copied += chunk;
    }
    return true;
}

/* Issue exactly one clean task on the original allocation. Only the RO test paths can
 * reach this transition. The previous command must be acknowledged, quiescent,
 * and its MMU fault cleared. A new accepted START clears FIRST_ERR_DIAG. */
static bool recover_clean_task(hw_ctx_t *h, const run_opts_t *o,
                               const task_meta_t *task, const uint8_t *image, size_t len,
                               bool loopback, uint8_t *out, uint32_t *done_code, uint32_t *diag) {
    if (!h->dma_quiescent || !hw_verify_idle(h, true) ||
        (hw_reg_read(h, OPENNPU_MMU_REG_STATUS) & OPENNPU_MMU_STAT_FAULT) ||
        task->table_off > UINT32_MAX || task->output_bytes > SIZE_MAX) return false;
    for (uint32_t i = 0; i < h->slots.count; ++i) {
        if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_CPU, 0U, OPENNPU_SEG_SIZE) != 0) return false;
    }
    if (!write_arena_range(h, 0U, image, len)) return false;
    if (loopback) {
        memset(out, 0xA5, (size_t)task->output_bytes);
        if (!write_arena_range(h, task->output_off, out, (size_t)task->output_bytes)) return false;
    }
    for (uint32_t i = 0; i < h->slots.count; ++i) {
        if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_DEVICE, 0U, OPENNPU_SEG_SIZE) != 0) return false;
    }
    if (opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, o->ctx_id, o->pa_w, true) != OPENNPU_RUN_OK ||
        !hw_confirm_mmu_active(h, o->ctx_id, NULL)) return false;
    h->ro_poison_en = false;
    h->mock_done = h->mock_diag = 0U;
    h->selftest_loopback = loopback && h->mock;
    h->m_output_off = task->output_off;
    h->m_output_bytes = task->output_bytes;
    uint32_t tag = (uint32_t)(task->task_tag & 0xffffU);
    opennpu_hal_result_t result = {0};
    bool ok = hw_dispatch(h, (uint32_t)task->table_off, (uint32_t)task->pages, tag, false, &result);
    *done_code = result.done_status;
    *diag = result.first_err_diag;
    if (!ok) return false;
    const uint32_t low = (uint32_t)(task->output_off >> OPENNPU_SEG_SHIFT);
    const uint32_t high = (uint32_t)((task->output_off + task->output_bytes - 1U) >> OPENNPU_SEG_SHIFT);
    for (uint32_t i = low; i <= high; ++i) {
        if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_CPU, 0U, OPENNPU_SEG_SIZE) != 0) return false;
    }
    return read_arena_range(h, task->output_off, out, (size_t)task->output_bytes) &&
           hw_verify_idle_and_clean(h, true);
}

static int cmd_run_task(const run_opts_t *o) {
    if (!o->image_path || !o->task_json_path || o->repeat == 0U || o->ctx_id >= 4U ||
        (o->pa_w != OPENNPU_PA_W_ZCU102 && o->pa_w != OPENNPU_PA_W_VU13P)) {
        fprintf(stderr, "ERROR: invalid required options (--image/--task-json/--repeat/--ctx/--pa-w)\n");
        return 1;
    }
    if (o->ro_poison_en && (o->repeat != 1U || (!o->mock && !o->expected_out_path))) {
        fprintf(stderr, "ERROR: RO test requires repeat 1 and expected recovery output on hardware\n");
        return 1;
    }
    if (o->ro_poison_en && o->backend != OPENNPU_MEM_BACKEND_DRIVER) {
        fprintf(stderr, "ERROR: --ro-poison-va requires --mem-backend opennpu_mem\n");
        return 1;
    }

    task_meta_t meta;
    if (!parse_task_json(o->task_json_path, &meta)) {
        fprintf(stderr, "ERROR: invalid/incomplete task.json: %s\n", o->task_json_path);
        return 1;
    }

    uint8_t *img = NULL;
    size_t img_len = 0;
    if (!read_entire_file_bounded(o->image_path, (size_t)MAX_IMG_FILE_BYTES, &img, &img_len)) {
        fprintf(stderr, "ERROR: failed reading image: %s\n", o->image_path);
        return 1;
    }
    if ((uint64_t)img_len != meta.image_bytes) {
        fprintf(stderr, "ERROR: image size mismatch (%zu != %" PRIu64 ")\n", img_len, meta.image_bytes);
        free(img);
        return 1;
    }
    /* Mandatory SHA-256 verification of image.bin */
    {
        char got_img_sha[65];
        opennpu_sha256_hex(img, img_len, got_img_sha);
        if (strcmp(got_img_sha, meta.image_sha256) != 0) {
            fprintf(stderr, "ERROR: image SHA-256 mismatch (%s != %s)\n", got_img_sha, meta.image_sha256);
            free(img);
            return 1;
        }
    }

    uint8_t *exp_out = NULL;
    size_t exp_len = 0;
    if (o->expected_out_path) {
        if (!read_entire_file_bounded(o->expected_out_path, (size_t)MAX_IMG_FILE_BYTES, &exp_out, &exp_len) ||
            (uint64_t)exp_len != meta.output_bytes) {
            fprintf(stderr, "ERROR: expected-out read/size mismatch\n");
            free(img);
            free(exp_out);
            return 1;
        }
    }

    hw_ctx_t *h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) { free(img); free(exp_out); return 1; }
    h->mock = o->mock;
    h->mock_ports = o->mock_ports;
    h->m_first_err_diag = o->mock_initial_diag;
    h->backend = o->backend;
    h->dma_quiescent = true;
    h->uio_fd = h->mem_fd = h->udma_fd = -1;
    h->m_output_off = meta.output_off;
    h->m_output_bytes = meta.output_bytes;
    h->ro_poison_en = o->ro_poison_en;

    int exit_rc = 1;
    uint8_t *out_copy = (uint8_t *)malloc((size_t)meta.output_bytes);
    if (!out_copy) goto cleanup;

    if (!hw_open_uio(h, o->uio_path)) {
        fprintf(stderr, "ERROR: failed opening UIO %s\n", o->uio_path);
        goto cleanup;
    }
    if (!check_clean_entry(h, o)) goto cleanup;
    const bool mmu_present = true;
    h->mock_done = o->mock_done;
    h->mock_diag = o->mock_diag;


    uint32_t num_slots = (uint32_t)((meta.image_bytes + OPENNPU_SEG_SIZE - 1ULL) / OPENNPU_SEG_SIZE);
    if (num_slots == 0U || num_slots > OPENNPU_MAX_SLOTS) {
        fprintf(stderr, "ERROR: image requires %u slots (> 256)\n", num_slots);
        goto cleanup;
    }
    uint32_t out_slot_lo = (uint32_t)(meta.output_off >> OPENNPU_SEG_SHIFT);
    uint32_t out_slot_hi = (uint32_t)((meta.output_off + meta.output_bytes - 1ULL) >> OPENNPU_SEG_SHIFT);
    uint32_t ro_slots = o->ro_slots_set ? o->ro_slots : (out_slot_lo > 0U ? out_slot_lo : 0U);
    if (ro_slots > num_slots || (!o->ro_poison_en && ro_slots > out_slot_lo)) {
        fprintf(stderr, "ERROR: ro_slots (%u) overlaps output slot (%u)\n", ro_slots, out_slot_lo);
        goto cleanup;
    }
    if (o->ro_poison_en && ((o->ro_poison_va >> OPENNPU_SEG_SHIFT) >= ro_slots)) {
        fprintf(stderr, "ERROR: --ro-poison-va 0x%08x does not target an RO slot (< %u)\n",
                o->ro_poison_va, ro_slots);
        goto cleanup;
    }

    /* Allocate the normal prefix. The temporary test mapping adds only the
     * requested RO output slot. Recovery always uses the original table. */
    uint32_t original_ro = ro_slots;
    if (o->ro_poison_en) {
        uint32_t target = (uint32_t)(o->ro_poison_va >> OPENNPU_SEG_SHIFT);
        if (target != out_slot_lo || ro_slots != target + 1U || target != out_slot_hi) {
            fprintf(stderr, "ERROR: RO test must target the single output slot\n");
            goto cleanup;
        }
        original_ro = target;
    }

    if (o->backend == OPENNPU_MEM_BACKEND_DRIVER) {
        if (o->mock) {
            h->m_arena_sz = (size_t)num_slots * (size_t)OPENNPU_SEG_SIZE;
            h->m_arena = (uint8_t *)calloc(1, h->m_arena_sz);
            if (!h->m_arena) goto cleanup;
            memcpy(h->m_arena, img, img_len);
            h->slots.count = num_slots;
            h->slots.pa_w  = o->pa_w;
            for (uint32_t i = 0; i < num_slots; ++i) {
                uint64_t pa = (i < original_ro || num_slots == 1U)
                                  ? (0x800000000ULL + ((uint64_t)i << OPENNPU_SEG_SHIFT))
                                  : (0x37000000ULL + ((uint64_t)(i - original_ro) << OPENNPU_SEG_SHIFT));
                h->slots.slots[i].phys_addr = pa;
                h->slots.slots[i].dma_addr  = pa;
                h->slots.slots[i].slot_idx  = i;
                h->slots.slots[i].pool_kind = (pa >= 0x800000000ULL) ? OPENNPU_POOL_HIGH_DDR : OPENNPU_POOL_LOW_CMA;
                h->slots.slots[i].flags     = (i < original_ro) ? OPENNPU_SLOT_FLAG_RO : 0U;
            }
        } else {
            h->mem_fd = open(o->mem_dev_path, O_RDWR);
            if (h->mem_fd < 0) {
                fprintf(stderr, "ERROR: failed opening %s: %s\n", o->mem_dev_path, strerror(errno));
                goto cleanup;
            }
            struct opennpu_alloc_req areq = {
                .num_slots = num_slots, .ro_slots = original_ro, .pa_w = o->pa_w, .flags = 0U, .allocated_slots = 0U
            };
            if (ioctl(h->mem_fd, OPENNPU_MEM_IOC_ALLOC, &areq) != 0 || areq.allocated_slots != num_slots) {
                fprintf(stderr, "ERROR: OPENNPU_MEM_IOC_ALLOC failed (got %u/%u slots)\n", areq.allocated_slots, num_slots);
                goto cleanup;
            }
            h->mem_allocated = true;
            if (ioctl(h->mem_fd, OPENNPU_MEM_IOC_GET_SLOTS, &h->slots) != 0 ||
                h->slots.count != num_slots || h->slots.pa_w != o->pa_w) {
                fprintf(stderr, "ERROR: OPENNPU_MEM_IOC_GET_SLOTS metadata mismatch\n");
                goto cleanup;
            }
            for (uint32_t i = 0; i < num_slots; ++i) {
                bool exp_ro = (i < original_ro);
                bool got_ro = (h->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
                if (h->slots.slots[i].slot_idx != i || got_ro != exp_ro ||
                    (h->slots.slots[i].phys_addr & OPENNPU_SEG_MASK) != 0ULL ||
                    h->slots.slots[i].phys_addr >= (1ULL << o->pa_w)) {
                    fprintf(stderr, "ERROR: invalid slot %u metadata/alignment\n", i);
                    goto cleanup;
                }
                void *m = mmap(NULL, OPENNPU_SEG_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                               h->mem_fd, (off_t)((uint64_t)i << OPENNPU_SEG_SHIFT));
                if (m == MAP_FAILED) {
                    fprintf(stderr, "ERROR: mmap slot %u failed\n", i);
                    goto cleanup;
                }
                h->slot_maps[i] = (uint8_t *)m;
                size_t seg_off = (size_t)i * (size_t)OPENNPU_SEG_SIZE;
                size_t to_copy = (img_len > seg_off) ? (img_len - seg_off) : 0U;
                if (to_copy > OPENNPU_SEG_SIZE) to_copy = OPENNPU_SEG_SIZE;
                if (to_copy > 0U) memcpy(h->slot_maps[i], img + seg_off, to_copy);
            }
        }

        uint32_t saved_flags = h->slots.slots[out_slot_lo].flags;
        if (o->ro_poison_en) h->slots.slots[out_slot_lo].flags |= OPENNPU_SLOT_FLAG_RO;
        opennpu_run_status_t programmed = opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, o->ctx_id, o->pa_w, true);
        h->slots.slots[out_slot_lo].flags = saved_flags;
        if (programmed != OPENNPU_RUN_OK || !hw_confirm_mmu_active(h, o->ctx_id, NULL)) {
            fprintf(stderr, "ERROR: opennpu_program_mmu failed\n");
            goto cleanup;
        }
        /* One-time RO=1 weight sync before hot loop (0 weight syncs during --repeat!) */
        h->in_decode_loop = false;
        for (uint32_t i = 0; i < ro_slots; ++i) {
            if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                fprintf(stderr, "ERROR: initial weight sync failed on slot %u\n", i);
                goto cleanup;
            }
        }
    } else {
        /* Legacy udmabuf backend (<= 560 MiB low DDR, seg_enable=0 bypass) */
        if (meta.image_bytes > UDMABUF_MAX_BYTES) {
            fprintf(stderr, "ERROR: image %" PRIu64 " exceeds 560 MiB udmabuf limit\n", meta.image_bytes);
            goto cleanup;
        }
        if (o->mock) {
            h->udma_phys = 0x36400000ULL;
            h->m_arena_sz = img_len;
            h->m_arena = (uint8_t *)malloc(img_len);
            if (!h->m_arena) goto cleanup;
            memcpy(h->m_arena, img, img_len);
        } else {
            char pbuf[64], sbuf[64];
            uint64_t udma_cap = 0ULL;
            if (!read_sysfs_text(o->udmabuf_phys_file, pbuf, sizeof(pbuf)) ||
                !parse_u64_strict(pbuf, &h->udma_phys, 16) ||
                h->udma_phys >= LOW_DDR_LIMIT || (h->udma_phys & 0x3FULL) != 0ULL ||
                meta.image_bytes > LOW_DDR_LIMIT - h->udma_phys) {
                fprintf(stderr, "ERROR: invalid base-16 udmabuf phys_addr from %s\n", o->udmabuf_phys_file);
                goto cleanup;
            }
            if (!o->udmabuf_size_file || !read_sysfs_text(o->udmabuf_size_file, sbuf, sizeof(sbuf)) ||
                !parse_u64_strict(sbuf, &udma_cap, 10) || udma_cap < meta.image_bytes) {
                fprintf(stderr, "ERROR: udmabuf capacity check failed (file=%s, cap=%" PRIu64 ", img=%" PRIu64 ")\n",
                        o->udmabuf_size_file ? o->udmabuf_size_file : "(null)", udma_cap, meta.image_bytes);
                goto cleanup;
            }
            h->udma_fd = open(o->udmabuf_path, O_RDWR | O_SYNC);
            if (h->udma_fd < 0) {
                fprintf(stderr, "ERROR: failed opening %s\n", o->udmabuf_path);
                goto cleanup;
            }
            h->udma_map_sz = (size_t)((meta.image_bytes + 4095ULL) & ~4095ULL);
            void *m = mmap(NULL, h->udma_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED, h->udma_fd, 0);
            if (m == MAP_FAILED) goto cleanup;
            h->udma_map = (uint8_t *)m;
            memcpy(h->udma_map, img, img_len);
        }
        if (mmu_present && opennpu_hal_disable_mmu(&h->hal) != 0) {
            fprintf(stderr, "ERROR: failed setting MMU bypass\n");
            goto cleanup;
        }
    }

    /* Require clean pre-launch MMU fault baseline BEFORE starting power monitor */
    if (!hw_verify_idle_and_clean(h, mmu_present)) {
        fprintf(stderr, "ERROR: dirty status before dispatch\n");
        goto cleanup;
    }

    /* Optional calibrated 18-rail ZCU102 INA226 power window */
    opennpu_pwr_ctx_t *pctx = NULL;
    bool pwr_started = false;
    bool power_degraded = true;
    uint64_t power_sample_count = 0U;
    uint64_t power_missing_samples = 0U;
    double power_duration_s = 0.0;
    size_t power_rail_count = 0U;
    double power_w = 0.0, energy_mj = 0.0, gops_per_w = 0.0, tok_per_w = 0.0;
    if (!o->no_power && (!o->mock || strcmp(o->ina226_root, "/sys/class/hwmon") != 0)) {
        opennpu_pwr_config_t pcfg = {
            .sysfs_root = o->ina226_root,
            .sample_interval_us = 2000U,
            .allow_empty_rails = true
        };
        if (opennpu_pwr_create(&pcfg, &pctx) == OPENNPU_PWR_OK && pctx != NULL &&
            opennpu_pwr_start(pctx) == OPENNPU_PWR_OK) {
            pwr_started = true;
        }
    }

    struct timespec t0 = {0, 0}, t1 = {0, 0};
    bool clk_ok = (clock_gettime(CLOCK_MONOTONIC, &t0) == 0);

    uint64_t total_cycles = 0ULL;
    uint64_t total_fetch  = 0ULL;
    uint32_t mmu_fault_status = 0U;
    uint32_t mmu_fault_va     = 0U;
    uint32_t last_done_status = 0U;
    uint32_t last_first_err_diag = 0U;
    bool     ro_poison_caught = false;
    bool     clean_recovery = false;
    bool     run_ok = clk_ok;

    h->in_decode_loop = true;
    for (uint32_t rep = 0; run_ok && rep < o->repeat; ++rep) {
        if (o->backend == OPENNPU_MEM_BACKEND_DRIVER) {
            for (uint32_t s = ro_slots; s < num_slots; ++s) {
                if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    run_ok = false;
                    break;
                }
            }
            if (!run_ok) break;
        }

        uint64_t table_va64 = (o->backend == OPENNPU_MEM_BACKEND_DRIVER)
                                  ? meta.table_off
                                  : (h->udma_phys + meta.table_off);
        if (table_va64 > 0xFFFFFFFFULL) {
            run_ok = false;
            break;
        }
        uint32_t tag = (uint32_t)(meta.task_tag & 0xFFFFU);
        opennpu_hal_result_t result = {0};
        bool clean_done = hw_dispatch(h, (uint32_t)table_va64, (uint32_t)meta.pages,
                                      tag, o->ro_poison_en, &result);
        uint32_t done_status = result.done_status;
        uint32_t first_err_diag = result.first_err_diag;
        last_done_status = done_status;
        last_first_err_diag = first_err_diag;
        mmu_fault_status = result.mmu_fault_status;
        mmu_fault_va = result.mmu_fault_va;
        if (!h->dma_quiescent) {
            run_ok = false;
            break;
        }

        if (mmu_fault_status != 0U) {
            bool ro_wr_fault = ((mmu_fault_status & (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR)) ==
                                (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR));
            if (o->ro_poison_en && clean_done && ro_wr_fault && mmu_fault_va == o->ro_poison_va &&
                poison_completion_diag_valid(done_status, first_err_diag) &&
                hw_reg_read(h, OPENNPU_CORE_REG_FIRST_ERR_DIAG) == first_err_diag) {
                if (opennpu_hal_clear_expected_fault(&h->hal, &result) == 0) {
                    ro_poison_caught = true;
                    uint32_t rec_status = UINT32_MAX, rec_diag = UINT32_MAX;
                    h->in_decode_loop = false;
                    clean_recovery = hw_reg_read(h, OPENNPU_CORE_REG_FIRST_ERR_DIAG) == first_err_diag &&
                        hw_sync_slot(h, out_slot_lo, OPENNPU_SYNC_TO_CPU, 0U, OPENNPU_SEG_SIZE) == 0 &&
                        read_arena_range(h, meta.output_off, out_copy, (size_t)meta.output_bytes) &&
                        memcmp(out_copy, img + meta.output_off, (size_t)meta.output_bytes) == 0 &&
                        recover_clean_task(h, o, &meta, img, img_len, false,
                                           out_copy, &rec_status, &rec_diag) &&
                        memcmp(out_copy, o->mock ? img + meta.output_off : exp_out,
                               (size_t)meta.output_bytes) == 0;
                    run_ok = clean_recovery;
                } else {
                    run_ok = false;
                }
                break;
            }
            run_ok = false;
            break;
        }
        if (!clean_done || first_err_diag != 0U || done_status != 0U ||
            !hw_verify_idle_and_clean(h, mmu_present)) {
            run_ok = false;
            break;
        }

        uint64_t cyc = result.cycles;
        uint64_t fby = result.fetch_bytes;
        if (cyc > UINT64_MAX - total_cycles || fby > UINT64_MAX - total_fetch) {
            run_ok = false;
            break;
        }
        total_cycles += cyc;
        total_fetch  += fby;

        if (o->backend == OPENNPU_MEM_BACKEND_DRIVER) {
            for (uint32_t s = out_slot_lo; s <= out_slot_hi; ++s) {
                if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    run_ok = false;
                    break;
                }
            }
        }
    }
    h->in_decode_loop = false;

    double wall_ms = 0.0;
    if (clk_ok && clock_gettime(CLOCK_MONOTONIC, &t1) == 0) {
        wall_ms = ts_ms_diff_local(&t0, &t1);
    } else {
        run_ok = false;
    }

    if (pwr_started && pctx != NULL) {
        opennpu_pwr_result_t pres;
        if (opennpu_pwr_stop(pctx, &pres) == OPENNPU_PWR_OK) {
            power_w = pres.avg_mw / 1000.0;
            energy_mj = pres.energy_mj;
            power_degraded = pres.degraded;
            power_sample_count = pres.sample_count;
            power_missing_samples = pres.failed_reads;
            power_duration_s = pres.covered_s;
            power_rail_count = pres.rail_count;
            if (run_ok && !o->ro_poison_en && power_w > 0.0 && wall_ms > 0.0) {
                double wall_s = wall_ms / 1000.0;
                if (o->total_gops > 0.0) gops_per_w = (o->total_gops / wall_s) / power_w;
                if (o->tokens > 0ULL)    tok_per_w  = ((double)o->tokens / wall_s) / power_w;
            }
        }
    }
    if (pctx != NULL) (void)opennpu_pwr_close(pctx);

    /* Extract output bytes & compute SHA-256 + byte_exact_match */
    char out_sha[65] = "";
    bool byte_exact = false;
    bool has_expected = (exp_out != NULL);

    if (run_ok && !o->ro_poison_en) {
        if (o->mock) {
            memcpy(out_copy, h->m_arena + meta.output_off, (size_t)meta.output_bytes);
        } else if (o->backend == OPENNPU_MEM_BACKEND_DRIVER) {
            size_t copied = 0;
            while (copied < (size_t)meta.output_bytes) {
                uint64_t va = meta.output_off + copied;
                uint32_t sl = (uint32_t)(va >> OPENNPU_SEG_SHIFT);
                size_t soff = (size_t)(va & OPENNPU_SEG_MASK);
                size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
                if (chunk > (size_t)meta.output_bytes - copied) chunk = (size_t)meta.output_bytes - copied;
                memcpy(out_copy + copied, h->slot_maps[sl] + soff, chunk);
                copied += chunk;
            }
        } else {
            memcpy(out_copy, h->udma_map + meta.output_off, (size_t)meta.output_bytes);
        }
        opennpu_sha256_hex(out_copy, (size_t)meta.output_bytes, out_sha);
        if (has_expected && !o->mock) {
            byte_exact = (memcmp(out_copy, exp_out, (size_t)meta.output_bytes) == 0);
            if (!byte_exact) run_ok = false;
        }
    }
    if (o->ro_poison_en && !ro_poison_caught) {
        run_ok = false;
    }

    if (!isfinite(power_duration_s) || !isfinite(wall_ms) || !isfinite(power_w) || !isfinite(energy_mj) ||
        !isfinite(gops_per_w) || !isfinite(tok_per_w)) {
        run_ok = false;
        wall_ms = power_w = energy_mj = gops_per_w = tok_per_w = power_duration_s = 0.0;
    }

    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (c_loc == (locale_t)0) {
        fprintf(stderr, "ERROR: failed creating C numeric locale\n");
        goto cleanup;
    }
    locale_t prev_loc = uselocale(c_loc);
    if (prev_loc == (locale_t)0) {
        freelocale(c_loc);
        fprintf(stderr, "ERROR: failed switching to C numeric locale\n");
        goto cleanup;
    }

    bool power_ok = !o->mock && !power_degraded && power_sample_count >= 2 &&
                    power_missing_samples == 0 && power_rail_count == 18 &&
                    power_duration_s > 0.0 && power_w > 0.0 && energy_mj > 0.0;
    char watts[64], energy[64], gops[64], tokens[64];
    char jbuf[2048];
    int jn = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"run-task\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,\"backend\":\"%s\","
        "\"pa_w\":%u,\"active_ctx\":%u,\"slots\":%u,\"ro_slots\":%u,\"repeat\":%u,"
        "\"task_cycles\":%" PRIu64 ",\"total_cycles\":%" PRIu64 ",\"cycles_per_run\":%.3f,"
        "\"fetch_bytes\":%" PRIu64 ",\"fetch_bytes_per_run\":%.3f,\"wall_ms\":%.3f,"
        "\"post_selftest_clean_entry_ready\":%s,\"p2_first_err_diag\":\"0x%08x\","
        "\"sha256\":\"%s\",\"byte_exact_match\":%s,"
        "\"mmu_fault_status\":\"0x%08x\",\"mmu_fault_va\":\"0x%08x\",\"done_status\":\"0x%08x\",\"first_err_diag\":\"0x%08x\",\"ro_poison_caught\":%s,"
        "\"dma_begin_count\":%" PRIu64 ",\"dma_end_count\":%" PRIu64 ","
        "\"weight_sync_calls\":%" PRIu64 ",\"decode_weight_sync_calls\":%" PRIu64 ",\"act_sync_calls\":%" PRIu64 ","
        "\"power_w\":%s,\"energy_mj\":%s,\"gops_per_w\":%s,\"tok_per_w\":%s,\"power_degraded\":%s,"
        "\"power_sample_count\":%" PRIu64 ",\"power_missing_samples\":%" PRIu64 ","
        "\"power_duration_s\":%.6f,\"power_rail_count\":%zu}",
        o->mock ? "mock_simulation" : "zcu102_real_silicon",
        o->mock ? "true" : "false",
        run_ok ? "true" : "false",
        (o->backend == OPENNPU_MEM_BACKEND_DRIVER) ? "opennpu_mem" : "udmabuf",
        o->pa_w, o->ctx_id, num_slots, ro_slots, o->repeat,
        total_cycles, total_cycles, (double)total_cycles / o->repeat,
        total_fetch, (double)total_fetch / o->repeat, wall_ms,
        o->ro_poison_en ? (clean_recovery ? "true" : "false") : "null",
        o->ro_poison_en ? last_first_err_diag : 0U,
        out_sha,
        (has_expected && !o->mock) ? (byte_exact ? "true" : "false") : "null",
        mmu_fault_status, mmu_fault_va, last_done_status, last_first_err_diag, ro_poison_caught ? "true" : "false",
        h->dma_begin_count, h->dma_end_count,
        h->weight_sync_calls, h->decode_weight_sync_calls, h->act_sync_calls,
        opennpu_power_metric(watts, power_ok, power_w, 4),
        opennpu_power_metric(energy, power_ok, energy_mj, 4),
        opennpu_power_metric(gops, power_ok, gops_per_w, 3),
        opennpu_power_metric(tokens, power_ok, tok_per_w, 3),
        power_ok ? "false" : "true",
        power_sample_count, power_missing_samples, power_duration_s, power_rail_count
    );
    if (uselocale(prev_loc) == (locale_t)0) {
        fprintf(stderr, "ERROR: failed restoring locale (skipping freelocale while active)\n");
        goto cleanup;
    }
    freelocale(c_loc);

    if (jn > 0 && (size_t)jn < sizeof(jbuf) && write_json_output(o->json_out, jbuf) && run_ok) {
        exit_rc = 0;
    }

cleanup:
    free(out_copy);
    if (!hw_close(h)) exit_rc = 1;
    free(h);
    free(img);
    free(exp_out);
    return exit_rc;
}

/* =========================================================================
 * Submode 3: selftest-segmmu (Push-Button High-DDR Loopback + RO=1 SLVERR)
 * ========================================================================= */
static bool load_task_and_image(
    const char *img_path,
    const char *json_path,
    size_t max_img_bytes,
    task_meta_t *out_meta,
    uint8_t **out_img,
    size_t *out_len
) {
    *out_img = NULL;
    *out_len = 0U;
    if (!parse_task_json(json_path, out_meta)) {
        fprintf(stderr, "ERROR: invalid/incomplete task.json: %s\n", json_path);
        return false;
    }
    if (out_meta->image_bytes > (uint64_t)max_img_bytes) {
        fprintf(stderr, "ERROR: task.json image_bytes (%" PRIu64 ") exceeds remaining budget (%zu)\n",
                out_meta->image_bytes, max_img_bytes);
        return false;
    }
    if (!read_entire_file_bounded(img_path, max_img_bytes, out_img, out_len)) {
        fprintf(stderr, "ERROR: failed reading image: %s\n", img_path);
        return false;
    }
    if ((uint64_t)(*out_len) != out_meta->image_bytes) {
        fprintf(stderr, "ERROR: image size mismatch (%zu != %" PRIu64 ")\n", *out_len, out_meta->image_bytes);
        free(*out_img);
        *out_img = NULL;
        *out_len = 0U;
        return false;
    }
    char got_sha[65];
    opennpu_sha256_hex(*out_img, *out_len, got_sha);
    if (strcmp(got_sha, out_meta->image_sha256) != 0) {
        fprintf(stderr, "ERROR: image SHA-256 mismatch (%s != %s)\n", got_sha, out_meta->image_sha256);
        free(*out_img);
        *out_img = NULL;
        *out_len = 0U;
        return false;
    }
    return true;
}

static int cmd_selftest_segmmu(const run_opts_t *o) {
    if (o->backend != OPENNPU_MEM_BACKEND_DRIVER) {
        fprintf(stderr, "ERROR: selftest-segmmu requires --mem-backend opennpu_mem\n");
        return 1;
    }
    if (o->ctx_id != 0U || (o->pa_w != OPENNPU_PA_W_ZCU102 && o->pa_w != OPENNPU_PA_W_VU13P)) {
        fprintf(stderr, "ERROR: selftest-segmmu requires Context 0 (--ctx 0) and --pa-w 40|48\n");
        return 1;
    }
    bool has_p1_files = (o->image_path != NULL || o->task_json_path != NULL);
    if (has_p1_files && (!o->image_path || !o->task_json_path)) {
        fprintf(stderr, "ERROR: selftest-segmmu requires both --image and --task-json together\n");
        return 1;
    }
    if (!o->mock && (!has_p1_files || !o->expected_out_path)) {
        fprintf(stderr, "ERROR: real-silicon selftest-segmmu requires --image, --task-json, and --expected-out\n");
        return 1;
    }
    if (o->mock && o->expected_out_path) {
        fprintf(stderr, "ERROR: --expected-out is only for real silicon; --mock verifies independent MMU-translated XOR-0x5A loopback\n");
        return 1;
    }
    bool has_p2_files = (o->poison_image_path != NULL || o->poison_task_json_path != NULL);
    if (has_p2_files && (!o->poison_image_path || !o->poison_task_json_path)) {
        fprintf(stderr, "ERROR: --poison-image and --poison-task-json must be provided together\n");
        return 1;
    }

    task_meta_t p1_meta;
    memset(&p1_meta, 0, sizeof(p1_meta));
    uint8_t *p1_img = NULL;
    size_t p1_img_len = 0U;
    uint8_t *exp_out = NULL;
    size_t exp_len = 0U;

    task_meta_t p2_meta;
    memset(&p2_meta, 0, sizeof(p2_meta));
    uint8_t *p2_img = NULL;
    size_t p2_img_len = 0U;

    uint8_t *poison_pat = NULL;
    uint8_t *out_copy = NULL;
    uint8_t *synth_golden = NULL;
    hw_ctx_t *h = NULL;
    int exit_rc = 1;

    uint64_t user_budget_used = 0ULL;
    if (has_p1_files) {
        if (!load_task_and_image(o->image_path, o->task_json_path,
                                 (size_t)(MAX_SELFTEST_BUDGET - user_budget_used),
                                 &p1_meta, &p1_img, &p1_img_len)) {
            goto cleanup;
        }
        user_budget_used += (uint64_t)p1_img_len;
        if (o->expected_out_path) {
            if (!read_entire_file_bounded(o->expected_out_path,
                                          (size_t)(MAX_SELFTEST_BUDGET - user_budget_used),
                                          &exp_out, &exp_len) ||
                (uint64_t)exp_len != p1_meta.output_bytes) {
                fprintf(stderr, "ERROR: expected-out read/size mismatch or budget exceeded\n");
                goto cleanup;
            }
            user_budget_used += (uint64_t)exp_len;
        }
    } else {
        /* Standalone --mock push-button synthetic 2-slot High-DDR (slot 0) -> RW (slot 1) loopback */
        p1_meta.table_off    = 0x1000ULL;
        p1_meta.pages        = 1ULL;
        p1_meta.task_tag     = 0x5E1FU;
        p1_meta.image_bytes  = OPENNPU_SEG_SIZE + 4096ULL;
        p1_meta.output_off   = OPENNPU_SEG_SIZE;
        p1_meta.output_bytes = 256ULL;
        synth_golden = (uint8_t *)malloc((size_t)p1_meta.output_bytes);
        if (!synth_golden) goto cleanup;
        user_budget_used += p1_meta.output_bytes;
        for (size_t i = 0; i < (size_t)p1_meta.output_bytes; ++i) {
            synth_golden[i] = (uint8_t)((i * 37U + 0x5AU) & 0xFFU);
        }
    }

    if (has_p2_files) {
        if (!load_task_and_image(o->poison_image_path, o->poison_task_json_path,
                                 (size_t)(MAX_SELFTEST_BUDGET - user_budget_used),
                                 &p2_meta, &p2_img, &p2_img_len)) {
            goto cleanup;
        }
        user_budget_used += (uint64_t)p2_img_len;
    } else {
        p2_meta = p1_meta;
    }

    /* Require COMPLETE Phase-1 page table extent inside High-DDR slot 0 */
    uint64_t p1_tbl_bytes = p1_meta.pages * PAGE_DESC_BYTES;
    if (p1_meta.table_off >= OPENNPU_SEG_SIZE || p1_tbl_bytes > OPENNPU_SEG_SIZE - p1_meta.table_off) {
        fprintf(stderr, "ERROR: selftest Phase-1 page table [0x%" PRIx64 ", +%" PRIu64 ") crosses out of High-DDR slot 0\n",
                p1_meta.table_off, p1_tbl_bytes);
        goto cleanup;
    }
    uint64_t p2_snap_bytes = p2_meta.output_bytes;
    if (p1_meta.output_bytes * 2ULL > MAX_SELFTEST_BUDGET - user_budget_used ||
        p2_snap_bytes > MAX_SELFTEST_BUDGET - user_budget_used - p1_meta.output_bytes * 2ULL) {
        fprintf(stderr, "ERROR: selftest work buffers exceed aggregate userspace budget\n");
        goto cleanup;
    }
    user_budget_used += p1_meta.output_bytes * 2ULL + p2_snap_bytes;

    uint64_t max_img_bytes = p1_meta.image_bytes;
    if (p2_meta.image_bytes > max_img_bytes) max_img_bytes = p2_meta.image_bytes;
    uint32_t num_slots = (uint32_t)((max_img_bytes + OPENNPU_SEG_SIZE - 1ULL) / OPENNPU_SEG_SIZE);
    if (num_slots < 2U) num_slots = 2U; /* Require >= 1 High-DDR slot + >= 1 RW slot */
    if (num_slots > OPENNPU_MAX_SLOTS) {
        fprintf(stderr, "ERROR: selftest image requires %u slots (> 256)\n", num_slots);
        goto cleanup;
    }

    uint32_t p1_out_slot_lo = (uint32_t)(p1_meta.output_off >> OPENNPU_SEG_SHIFT);
    uint32_t p1_out_slot_hi = (uint32_t)((p1_meta.output_off + p1_meta.output_bytes - 1ULL) >> OPENNPU_SEG_SHIFT);
    uint32_t p1_ro_slots = o->ro_slots_set ? o->ro_slots : p1_out_slot_lo;
    if (p1_ro_slots >= num_slots || p1_ro_slots > p1_out_slot_lo) {
        fprintf(stderr, "ERROR: selftest Phase-1 ro_slots (%u) must leave >=1 RW output slot (out_slot_lo=%u, num_slots=%u)\n",
                p1_ro_slots, p1_out_slot_lo, num_slots);
        goto cleanup;
    }

    uint64_t expected_poison_va64 = o->ro_poison_en ? (uint64_t)o->ro_poison_va : p2_meta.output_off;
    if (expected_poison_va64 > 0xFFFFFFFFULL ||
        (expected_poison_va64 >> OPENNPU_SEG_SHIFT) >= num_slots ||
        expected_poison_va64 < p2_meta.output_off ||
        expected_poison_va64 >= p2_meta.output_off + p2_meta.output_bytes) {
        fprintf(stderr, "ERROR: selftest poison VA 0x%" PRIx64 " outside Phase-2 output extent\n", expected_poison_va64);
        goto cleanup;
    }
    uint32_t expected_poison_va = (uint32_t)expected_poison_va64;

    h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) goto cleanup;
    /* Initialize fd sentinels immediately before any further allocation can fail */
    h->uio_fd = h->mem_fd = h->udma_fd = -1;
    h->dma_quiescent = true;

    poison_pat = (uint8_t *)malloc((size_t)p1_meta.output_bytes);
    out_copy   = (uint8_t *)malloc((size_t)p1_meta.output_bytes);
    if (!poison_pat || !out_copy) goto cleanup;

    for (size_t i = 0; i < (size_t)p1_meta.output_bytes; ++i) {
        poison_pat[i] = (uint8_t)(0xA5U ^ (uint8_t)(i & 0xFFU));
    }

    h->mock = o->mock;
    h->mock_ports = o->mock_ports;
    h->m_first_err_diag = o->mock_initial_diag;
    h->backend = OPENNPU_MEM_BACKEND_DRIVER;
    h->m_output_off = p1_meta.output_off;
    h->m_output_bytes = p1_meta.output_bytes;
    h->selftest_loopback = o->mock;

    if (!hw_open_uio(h, o->uio_path)) {
        fprintf(stderr, "ERROR: failed opening UIO %s\n", o->uio_path);
        goto cleanup;
    }
    if (!check_clean_entry(h, o)) goto cleanup;
    if (o->mock) {
        uint64_t arena_bytes = (uint64_t)num_slots * OPENNPU_SEG_SIZE;
        if (arena_bytes > MAX_SELFTEST_BUDGET - user_budget_used) {
            fprintf(stderr, "ERROR: mock arena exceeds aggregate userspace budget\n");
            goto cleanup;
        }
        h->m_arena_sz = (size_t)arena_bytes;
        h->m_arena = (uint8_t *)calloc(1, h->m_arena_sz);
        if (!h->m_arena) goto cleanup;
        h->slots.count = num_slots;
        h->slots.pa_w  = o->pa_w;
        for (uint32_t i = 0; i < num_slots; ++i) {
            uint64_t pa = (i == 0U || i < p1_ro_slots)
                              ? (HIGH_DDR_BASE + ((uint64_t)i << OPENNPU_SEG_SHIFT))
                              : (0x37000000ULL + ((uint64_t)(i - (p1_ro_slots > 0U ? p1_ro_slots : 1U)) << OPENNPU_SEG_SHIFT));
            h->slots.slots[i].phys_addr = pa;
            h->slots.slots[i].dma_addr  = pa;
            h->slots.slots[i].slot_idx  = i;
            h->slots.slots[i].pool_kind = (pa >= HIGH_DDR_BASE) ? OPENNPU_POOL_HIGH_DDR : OPENNPU_POOL_LOW_CMA;
            h->slots.slots[i].flags     = (i < p1_ro_slots) ? OPENNPU_SLOT_FLAG_RO : 0U;
        }
    } else {
        h->mem_fd = open(o->mem_dev_path, O_RDWR);
        if (h->mem_fd < 0) {
            fprintf(stderr, "ERROR: failed opening %s: %s\n", o->mem_dev_path, strerror(errno));
            goto cleanup;
        }
        struct opennpu_alloc_req areq = {
            .num_slots = num_slots, .ro_slots = p1_ro_slots, .pa_w = o->pa_w, .flags = 0U, .allocated_slots = 0U
        };
        if (ioctl(h->mem_fd, OPENNPU_MEM_IOC_ALLOC, &areq) != 0 || areq.allocated_slots != num_slots) {
            fprintf(stderr, "ERROR: OPENNPU_MEM_IOC_ALLOC failed (got %u/%u slots)\n", areq.allocated_slots, num_slots);
            goto cleanup;
        }
        h->mem_allocated = true;
        if (ioctl(h->mem_fd, OPENNPU_MEM_IOC_GET_SLOTS, &h->slots) != 0 ||
            h->slots.count != num_slots || h->slots.pa_w != o->pa_w) {
            fprintf(stderr, "ERROR: OPENNPU_MEM_IOC_GET_SLOTS metadata mismatch\n");
            goto cleanup;
        }
        for (uint32_t i = 0; i < num_slots; ++i) {
            void *m = mmap(NULL, OPENNPU_SEG_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                           h->mem_fd, (off_t)((uint64_t)i << OPENNPU_SEG_SHIFT));
            if (m == MAP_FAILED) {
                fprintf(stderr, "ERROR: mmap slot %u failed\n", i);
                goto cleanup;
            }
            h->slot_maps[i] = (uint8_t *)m;
        }
    }

    /* Strictly verify >= 1 High-DDR (PA >= 0x8_0000_0000, 16 MiB-aligned) slot + >= 1 RW slot */
    uint32_t high_ddr_slots = 0U;
    uint32_t rw_slots = 0U;
    uint64_t high_ddr_pa0 = 0ULL;
    uint64_t rw_pa0 = 0ULL;
    for (uint32_t i = 0; i < num_slots; ++i) {
        uint64_t pa = h->slots.slots[i].phys_addr;
        bool is_ro = (h->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
        if (h->slots.slots[i].slot_idx != i ||
            (pa & OPENNPU_SEG_MASK) != 0ULL || pa >= (1ULL << o->pa_w)) {
            fprintf(stderr, "ERROR: slot %u failed 16 MiB alignment or PA_W=%u bound\n", i, o->pa_w);
            goto cleanup;
        }
        if (pa >= HIGH_DDR_BASE) {
            if (high_ddr_slots == 0U) high_ddr_pa0 = pa;
            high_ddr_slots++;
        }
        if (!is_ro) {
            if (rw_slots == 0U) rw_pa0 = pa;
            rw_slots++;
        }
    }
    if (high_ddr_slots == 0U || rw_slots == 0U ||
        h->slots.slots[0].phys_addr < HIGH_DDR_BASE ||
        (h->slots.slots[p1_out_slot_lo].flags & OPENNPU_SLOT_FLAG_RO) != 0U) {
        fprintf(stderr, "ERROR: selftest requires slot 0 in High-DDR (PA=0x%" PRIx64 ") and RW output slot %u\n",
                (uint64_t)h->slots.slots[0].phys_addr, p1_out_slot_lo);
        goto cleanup;
    }


    /* Load Phase-1 image (or synthetic golden into High-DDR slot 0) + deterministic output poison */
    if (has_p1_files) {
        if (!write_arena_range(h, 0ULL, p1_img, p1_img_len)) goto cleanup;
    } else {
        if (!write_arena_range(h, 0ULL, synth_golden, (size_t)p1_meta.output_bytes)) goto cleanup;
    }
    if (!write_arena_range(h, p1_meta.output_off, poison_pat, (size_t)p1_meta.output_bytes)) goto cleanup;

    if (opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, 0U, o->pa_w, true) != OPENNPU_RUN_OK) {
        fprintf(stderr, "ERROR: Phase-1 opennpu_program_mmu(ctx=0) failed\n");
        goto cleanup;
    }
    for (uint32_t i = 0; i < num_slots; ++i) {
        if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) goto cleanup;
    }

    struct timespec t0 = {0, 0}, t1 = {0, 0};
    bool clk_ok = (clock_gettime(CLOCK_MONOTONIC, &t0) == 0);

    /* Phase 1: High-DDR Loopback Dispatch */
    bool loopback_passed = false;
    bool loopback_byte_exact = false;
    uint64_t p1_cycles = 0ULL;
    uint32_t p1_done_status = 0U;
    uint32_t p2_done_status = 0U;
    uint32_t p2_first_err_diag = 0U;
    uint32_t p2_diag_after_ack = UINT32_MAX;
    uint32_t p2_diag_after_fault_clear = UINT32_MAX;
    char p1_sha[65] = "";

    if (clk_ok && p1_meta.table_off <= 0xFFFFFFFFULL) {
        uint32_t tag = (uint32_t)(p1_meta.task_tag & 0xFFFFU);
        opennpu_hal_result_t r1 = {0};
        if (hw_dispatch(h, (uint32_t)p1_meta.table_off, (uint32_t)p1_meta.pages, tag, false, &r1)) {
            p1_done_status = r1.done_status;
            p1_cycles = r1.cycles;
            bool sync_ok = true;
            for (uint32_t s = p1_out_slot_lo; s <= p1_out_slot_hi; ++s) {
                if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    sync_ok = false;
                    break;
                }
            }
            if (sync_ok && read_arena_range(h, p1_meta.output_off, out_copy, (size_t)p1_meta.output_bytes)) {
                opennpu_sha256_hex(out_copy, (size_t)p1_meta.output_bytes, p1_sha);
                if (o->mock) {
                    /* Independently compute expected XOR-0x5A transform of slot-0 source bytes (non-circular) */
                    const uint8_t *src_ref = has_p1_files ? p1_img : synth_golden;
                    bool match = (src_ref != NULL) &&
                                 (!has_p1_files || p1_img_len >= (size_t)p1_meta.output_bytes);
                    for (size_t b = 0; match && b < (size_t)p1_meta.output_bytes; ++b) {
                        if (out_copy[b] != (uint8_t)(src_ref[b] ^ 0x5AU)) match = false;
                    }
                    loopback_byte_exact = match;
                    loopback_passed = match;
                } else if (exp_out) {
                    loopback_byte_exact = (memcmp(out_copy, exp_out, (size_t)p1_meta.output_bytes) == 0);
                    loopback_passed = loopback_byte_exact;
                }
            }
        }
    }

    /* Phase 2: RO=1 Write-Protection SLVERR Capture + Fault Clear & Recovery */
    bool ro_fault_caught = false;
    bool ro_fault_cleared = false;
    uint32_t mmu_fault_status = 0U;
    uint32_t mmu_fault_va = 0U;

    if (loopback_passed && h->dma_quiescent && p2_meta.table_off <= 0xFFFFFFFFULL &&
        (hw_reg_read(h, OPENNPU_MMU_REG_STATUS) & OPENNPU_MMU_STAT_FAULT) == 0U && hw_verify_idle(h, true)) {
        uint32_t p2_out_sl_lo = (uint32_t)(p2_meta.output_off >> OPENNPU_SEG_SHIFT);
        uint32_t p2_out_sl_hi = (uint32_t)((p2_meta.output_off + p2_meta.output_bytes - 1ULL) >> OPENNPU_SEG_SHIFT);
        uint8_t *ro_snap_buf = (uint8_t *)malloc((size_t)p2_meta.output_bytes);
        if (!ro_snap_buf) goto cleanup;
        char pre_ro_sha[65] = "";
        char post_ro_sha[65] = "";
        bool snap_ok = false;

        if (has_p2_files) {
            /* Explicit CPU ownership transition before overwriting streaming DMA slots */
            for (uint32_t i = 0; i < num_slots; ++i) {
                if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    free(ro_snap_buf);
                    goto cleanup;
                }
            }
            if (!write_arena_range(h, 0ULL, p2_img, p2_img_len)) {
                free(ro_snap_buf);
                goto cleanup;
            }
            /* Hash full protected Phase-2 output range WHILE CPU-owned */
            snap_ok = read_arena_range(h, p2_meta.output_off, ro_snap_buf, (size_t)p2_meta.output_bytes);
            if (snap_ok) opennpu_sha256_hex(ro_snap_buf, (size_t)p2_meta.output_bytes, pre_ro_sha);
            for (uint32_t i = 0; i < num_slots; ++i) {
                if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    free(ro_snap_buf);
                    goto cleanup;
                }
            }
        } else {
            /* Phase-2 reuse: p1 output slots are already CPU-owned; hash BEFORE returning to device */
            snap_ok = read_arena_range(h, p2_meta.output_off, ro_snap_buf, (size_t)p2_meta.output_bytes);
            if (snap_ok) opennpu_sha256_hex(ro_snap_buf, (size_t)p2_meta.output_bytes, pre_ro_sha);
            for (uint32_t s = p1_out_slot_lo; s <= p1_out_slot_hi; ++s) {
                if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                    free(ro_snap_buf);
                    goto cleanup;
                }
            }
        }

        struct opennpu_slot_table *ro_tbl = (struct opennpu_slot_table *)calloc(1, sizeof(*ro_tbl));
        if (!ro_tbl) { free(ro_snap_buf); goto cleanup; }
        *ro_tbl = h->slots;
        bool ro_enc_ok = true;
        for (uint32_t i = 0; i < ro_tbl->count; ++i) {
            ro_tbl->slots[i].flags |= OPENNPU_SLOT_FLAG_RO;
            if (opennpu_encode_mmu_entry(ro_tbl->slots[i].phys_addr, 1, o->pa_w,
                                         &ro_tbl->slots[i].mmu_entry) != 0) {
                ro_enc_ok = false;
                break;
            }
        }
        bool p2_prog_ok = snap_ok && ro_enc_ok && (opennpu_hal_program_mmu_ctx(&h->hal, ro_tbl, 0U, o->pa_w, true) == OPENNPU_RUN_OK);
        uint32_t target_sl = (uint32_t)(expected_poison_va >> OPENNPU_SEG_SHIFT);
        if (p2_prog_ok) {
            /* Confirm Context-0 target slot has valid=1, RO=1 AND clean fault baseline right before dispatch */
            uint32_t rd_ent = hw_reg_read(h, OPENNPU_MMU_TBL_BASE + target_sl * 4U);
            uint32_t pre_st = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
            if (rd_ent != ro_tbl->slots[target_sl].mmu_entry ||
                (pre_st & OPENNPU_MMU_STAT_FAULT) != 0U || !hw_verify_idle(h, true)) {
                p2_prog_ok = false;
            }
        }
        free(ro_tbl);

        if (p2_prog_ok) {
            h->selftest_loopback = false;
            h->ro_poison_en = true;
            h->mock_diag = o->mock_diag;
            h->mock_done = o->mock_done;
            h->m_output_off = p2_meta.output_off;
            uint32_t tag = (uint32_t)(p2_meta.task_tag & 0xFFFFU);
            opennpu_hal_result_t r2 = {0};
            if (hw_dispatch(h, (uint32_t)p2_meta.table_off, (uint32_t)p2_meta.pages, tag, true, &r2)) {
                p2_done_status = r2.done_status;
                p2_first_err_diag = r2.first_err_diag;
                mmu_fault_status = r2.mmu_fault_status;
                mmu_fault_va = r2.mmu_fault_va;
                p2_diag_after_ack = r2.late_diag;
                bool p2_clean_done = poison_completion_diag_valid(p2_done_status, p2_first_err_diag) &&
                                     p2_diag_after_ack == p2_first_err_diag;
                bool ro_wr_bits = ((mmu_fault_status & (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR)) ==
                                   (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR));
                bool va_match = o->ro_poison_en
                                    ? (mmu_fault_va == expected_poison_va)
                                    : ((uint64_t)mmu_fault_va >= p2_meta.output_off &&
                                       (uint64_t)mmu_fault_va < p2_meta.output_off + p2_meta.output_bytes);
                /* Only sync back to CPU and hash AFTER confirmed quiescence */
                if (h->dma_quiescent && p2_clean_done && ro_wr_bits && va_match) {
                    bool sync_ok = true;
                    for (uint32_t s = p2_out_sl_lo; s <= p2_out_sl_hi; ++s) {
                        if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                            sync_ok = false;
                            break;
                        }
                    }
                    bool ro_data_intact = sync_ok &&
                                          read_arena_range(h, p2_meta.output_off, ro_snap_buf, (size_t)p2_meta.output_bytes);
                    if (ro_data_intact) {
                        opennpu_sha256_hex(ro_snap_buf, (size_t)p2_meta.output_bytes, post_ro_sha);
                        ro_data_intact = (strcmp(pre_ro_sha, post_ro_sha) == 0);
                    }
                    if (ro_data_intact) {
                        ro_fault_caught = true;
                        if (opennpu_hal_clear_expected_fault(&h->hal, &r2) == 0 &&
                            opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, 0U, o->pa_w, true) == OPENNPU_RUN_OK &&
                            hw_verify_idle(h, true)) {
                            uint32_t rest_ctrl = hw_reg_read(h, OPENNPU_MMU_REG_CTRL);
                            uint32_t rest_ent  = hw_reg_read(h, OPENNPU_MMU_TBL_BASE + p1_out_slot_lo * 4U);
                            if ((rest_ctrl & 1U) == 1U && ((rest_ctrl >> 1) & 0x3U) == 0U &&
                                (rest_ent & (1U << 31)) != 0U && (rest_ent & (1U << 30)) == 0U) {
                                p2_diag_after_fault_clear = hw_reg_read(h, OPENNPU_CORE_REG_FIRST_ERR_DIAG);
                                ro_fault_cleared = p2_diag_after_fault_clear == p2_first_err_diag;
                            }
                        }
                    }
                }
            }
        }
        free(ro_snap_buf);
    }

    uint32_t p3_done_status = UINT32_MAX, p3_first_err_diag = UINT32_MAX;
    char p3_sha[65] = "";
    bool p3_recovery_passed = false;
    if (loopback_passed && ro_fault_caught && ro_fault_cleared &&
        recover_clean_task(h, o, &p1_meta, has_p1_files ? p1_img : synth_golden,
                           has_p1_files ? p1_img_len : (size_t)p1_meta.output_bytes, true,
                           out_copy, &p3_done_status, &p3_first_err_diag)) {
        opennpu_sha256_hex(out_copy, (size_t)p1_meta.output_bytes, p3_sha);
        p3_recovery_passed = strcmp(p1_sha, p3_sha) == 0 &&
            (o->mock || (exp_out && !memcmp(out_copy, exp_out, (size_t)p1_meta.output_bytes)));
    }
    bool post_selftest_clean_entry_ready = p3_recovery_passed && hw_verify_idle_and_clean(h, true);
    double wall_ms = 0.0;
    if (clk_ok && clock_gettime(CLOCK_MONOTONIC, &t1) == 0) {
        wall_ms = ts_ms_diff_local(&t0, &t1);
    } else {
        loopback_passed = false;
    }

    bool all_passed = loopback_passed && post_selftest_clean_entry_ready && h->dma_quiescent;

    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (c_loc == (locale_t)0) goto cleanup;
    locale_t prev_loc = uselocale(c_loc);
    if (prev_loc == (locale_t)0) { freelocale(c_loc); goto cleanup; }

    char jbuf[2048];
    int jn = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"selftest-segmmu\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,"
        "\"pa_w\":%u,\"active_ctx\":0,\"slots\":%u,\"high_ddr_slots\":%u,\"rw_slots\":%u,"
        "\"high_ddr_pa0\":\"0x%" PRIx64 "\",\"rw_pa0\":\"0x%" PRIx64 "\","
        "\"dma_begin_count\":%" PRIu64 ",\"dma_end_count\":%" PRIu64 ","
        "\"loopback_passed\":%s,\"loopback_byte_exact\":%s,\"loopback_sha256\":\"%s\","
        "\"ro_fault_caught\":%s,\"ro_fault_cleared\":%s,"
        "\"mmu_fault_status\":\"0x%08x\",\"mmu_fault_va\":\"0x%08x\",\"expected_poison_va\":\"0x%08x\","
        "\"p2_diag_after_ack\":\"0x%08x\",\"p2_diag_after_fault_clear\":\"0x%08x\","
        "\"p3_recovery_passed\":%s,\"p3_done_status\":\"0x%08x\",\"p3_first_err_diag\":\"0x%08x\","
        "\"p3_sha256\":\"%s\",\"post_selftest_clean_entry_ready\":%s,"
        "\"done_status\":\"0x%08x\",\"p2_done_status\":\"0x%08x\",\"p2_first_err_diag\":\"0x%08x\","
        "\"task_cycles\":%" PRIu64 ",\"wall_ms\":%.3f}",
        o->mock ? "mock_simulation" : "zcu102_real_silicon",
        o->mock ? "true" : "false",
        all_passed ? "true" : "false",
        o->pa_w, num_slots, high_ddr_slots, rw_slots,
        high_ddr_pa0, rw_pa0,
        h->dma_begin_count, h->dma_end_count,
        loopback_passed ? "true" : "false",
        loopback_byte_exact ? "true" : "false",
        p1_sha,
        ro_fault_caught ? "true" : "false",
        ro_fault_cleared ? "true" : "false",
        mmu_fault_status, mmu_fault_va, expected_poison_va,
        p2_diag_after_ack, p2_diag_after_fault_clear,
        p3_recovery_passed ? "true" : "false", p3_done_status, p3_first_err_diag,
        p3_sha, post_selftest_clean_entry_ready ? "true" : "false",
        p1_done_status, p2_done_status, p2_first_err_diag,
        p1_cycles, wall_ms
    );
    if (uselocale(prev_loc) == (locale_t)0) {
        fprintf(stderr, "ERROR: failed restoring locale (skipping freelocale while active)\n");
        goto cleanup;
    }
    freelocale(c_loc);

    if (jn > 0 && (size_t)jn < sizeof(jbuf) && write_json_output(o->json_out, jbuf) && all_passed) {
        exit_rc = 0;
    }

cleanup:
    free(out_copy);
    free(poison_pat);
    free(synth_golden);
    if (h && !hw_close(h)) exit_rc = 1;
    free(h);
    free(p1_img);
    free(p2_img);
    free(exp_out);
    return exit_rc;
}

static bool parse_u32_arg(const char *s, uint32_t *out, int base) {
    uint64_t v = 0ULL;
    if (!parse_u64_strict(s, &v, base) || v > 0xFFFFFFFFULL) return false;
    *out = (uint32_t)v;
    return true;
}

static bool parse_double_arg(const char *s, double *out) {
    if (!s || *s == '\0' || s[0] == '-') return false;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v < 0.0) return false;
    *out = v;
    return true;
}

static const char *take_val(int argc, char **argv, int *idx) {
    if (*idx + 1 >= argc) return NULL;
    const char *v = argv[*idx + 1];
    if (v[0] == '-' && v[1] == '-') return NULL; /* Reject consuming another flag as value */
    (*idx)++;
    return v;
}

static void print_usage(void) {
    fprintf(stderr,
        "Usage:\n"
        "  Shared options: --uio auto|/dev/uioN --expected-ports 4|6 --mock-ports 4|6 (both default 6)\n"
        "  opennpu-run verify-mmu-id [--uio auto] [--mock] [--json-out FILE]\n"
        "  opennpu-run selftest-segmmu [--image BIN --task-json JSON [--expected-out BIN]]\n"
        "      [--poison-image BIN --poison-task-json JSON] [--ro-poison-va HEX]\n"
        "      [--uio auto] [--mem-dev /dev/opennpu_mem] [--pa-w 40|48] [--mock] [--json-out FILE]\n"
        "  opennpu-run run-task --image BIN --task-json JSON [--expected-out BIN]\n"
        "      [--repeat N] [--ro-slots K] [--ro-poison-va HEX] [--ctx 0..3] [--pa-w 40|48]\n"
        "      [--mem-backend opennpu_mem|udmabuf] [--mem-dev /dev/opennpu_mem]\n"
        "      [--udmabuf /dev/udmabuf0] [--udmabuf-phys-file PATH] [--udmabuf-size-file PATH]\n"
        "      [--uio auto] [--ina226-root /sys/class/hwmon] [--no-power]\n"
        "      [--total-gops F] [--tokens N] [--mock] [--json-out FILE]\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const char *subcmd = argv[1];
    run_opts_t o;
    memset(&o, 0, sizeof(o));
    o.uio_path          = "auto";
    o.expected_ports    = 6U;
    o.mock_ports        = 6U;
    o.mem_dev_path      = "/dev/opennpu_mem";
    o.udmabuf_path      = "/dev/udmabuf0";
    o.udmabuf_phys_file = "/sys/class/u-dma-buf/udmabuf0/phys_addr";
    o.udmabuf_size_file = "/sys/class/u-dma-buf/udmabuf0/size";
    o.ina226_root       = "/sys/class/hwmon";
    o.backend           = OPENNPU_MEM_BACKEND_DRIVER;
    o.pa_w              = OPENNPU_PA_W_ZCU102;
    o.repeat            = 1U;

    for (int i = 2; i < argc; ++i) {
        const char *val = NULL;
        if (strcmp(argv[i], "--mock") == 0) {
            o.mock = true;
        } else if (strcmp(argv[i], "--expected-ports") == 0 || strcmp(argv[i], "--mock-ports") == 0) {
            uint32_t *dst = strcmp(argv[i], "--expected-ports") == 0 ? &o.expected_ports : &o.mock_ports;
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, dst, 10) ||
                (*dst != 4U && *dst != 6U)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-err-diag") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_diag, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-done-status") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_done, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-initial-err-diag") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_initial_diag, 16)) return 2;
        } else if (strcmp(argv[i], "--no-power") == 0) {
            o.no_power = true;
        } else if (strcmp(argv[i], "--image") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.image_path = val;
        } else if (strcmp(argv[i], "--task-json") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.task_json_path = val;
        } else if (strcmp(argv[i], "--expected-out") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.expected_out_path = val;
        } else if (strcmp(argv[i], "--poison-image") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.poison_image_path = val;
        } else if (strcmp(argv[i], "--poison-task-json") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.poison_task_json_path = val;
        } else if (strcmp(argv[i], "--uio") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.uio_path = val;
        } else if (strcmp(argv[i], "--mem-dev") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.mem_dev_path = val;
        } else if (strcmp(argv[i], "--udmabuf") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.udmabuf_path = val;
        } else if (strcmp(argv[i], "--udmabuf-phys-file") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.udmabuf_phys_file = val;
        } else if (strcmp(argv[i], "--udmabuf-size-file") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.udmabuf_size_file = val;
        } else if (strcmp(argv[i], "--ina226-root") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.ina226_root = val;
        } else if (strcmp(argv[i], "--json-out") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.json_out = val;
        } else if (strcmp(argv[i], "--mem-backend") == 0) {
            if (!(val = take_val(argc, argv, &i)) || opennpu_parse_backend(val, &o.backend) != OPENNPU_RUN_OK) return 2;
        } else if (strcmp(argv[i], "--repeat") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.repeat, 10) || o.repeat == 0U) return 2;
        } else if (strcmp(argv[i], "--ctx") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.ctx_id, 10) || o.ctx_id >= 4U) return 2;
        } else if (strcmp(argv[i], "--pa-w") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.pa_w, 10) ||
                (o.pa_w != OPENNPU_PA_W_ZCU102 && o.pa_w != OPENNPU_PA_W_VU13P)) return 2;
        } else if (strcmp(argv[i], "--ro-slots") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.ro_slots, 10)) return 2;
            o.ro_slots_set = true;
        } else if (strcmp(argv[i], "--ro-poison-va") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.ro_poison_va, 16)) return 2;
            o.ro_poison_en = true;
        } else if (strcmp(argv[i], "--total-gops") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_double_arg(val, &o.total_gops)) return 2;
        } else if (strcmp(argv[i], "--tokens") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u64_strict(val, &o.tokens, 10)) return 2;
        } else {
            fprintf(stderr, "ERROR: unknown/incomplete option: %s\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    if (!o.mock && (o.mock_diag || o.mock_done || o.mock_initial_diag)) return 2;
    /* Acquired before device access, released only after command cleanup. */
    /* Fleet/add-on callers retain hw.lock and own the persistent
     * markers/dma_uncertain.json record across child failure or timeout.
     * A standalone invocation checks existing markers but does not publish
     * one. With opennpu_mem, DMA_BEGIN arms driver quarantine until DMA_END.
     * Never retry a failed standalone launch until quiescence is confirmed. */
    int lifecycle = o.mock ? -1 : opennpu_lifecycle_acquire(NULL, false);
    if (!o.mock && lifecycle < 0) return 1;
    int rc;
    if (strcmp(subcmd, "verify-mmu-id") == 0) {
        rc = cmd_verify_mmu_id(o.uio_path, o.mock, o.json_out, o.expected_ports, o.mock_ports, o.pa_w);
    } else if (strcmp(subcmd, "selftest-segmmu") == 0 || strcmp(subcmd, "--selftest-segmmu") == 0) {
        rc = cmd_selftest_segmmu(&o);
    } else if (strcmp(subcmd, "run-task") == 0) {
        rc = cmd_run_task(&o);
    } else {
        print_usage();
        rc = 2;
    }
    if (lifecycle >= 0) (void)close(lifecycle);
    return rc;
}
