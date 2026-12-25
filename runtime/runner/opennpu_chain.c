#define _XOPEN_SOURCE 700

#include "opennpu_runner.h"
#include "opennpu_receipt.h"

#include <ctype.h>
#include <dirent.h>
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
#include <sys/sysmacros.h>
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
#define MAX_JSON_FILE_BYTES         (1048576ULL)             /* 1 MiB cap for task.json */
#define MAX_IMG_FILE_BYTES          (512ULL * 1024ULL * 1024ULL) /* 512 MiB userspace read cap */
#define MAX_SELFTEST_BUDGET         (256ULL * 1024ULL * 1024ULL) /* 256 MiB aggregate userspace selftest budget */
#define OPENNPU_ZCU102_MAX_SLOTS    168U                     /* 168 x 16 MiB = 2,688 MiB physical cap */
#define OPENNPU_MIN_OS_RESERVE_B    (512ULL * 1024ULL * 1024ULL) /* >= 512 MiB OS safety watermark */
#define OPENNPU_USERSPACE_HEADROOM  (64ULL * 1024ULL * 1024ULL)  /* Conservative C userspace buffer margin */
#define MAX_INPUT_ALLOWLIST         64U
#define MAX_OUT_COV_SPANS           65536U                   /* 1 MiB hard cap on output-coverage interval table */
#define DEFAULT_STATE_DIR           opennpu_state_dir()
static char DEFAULT_QUARANTINE_PATH[PATH_MAX];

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
    uint64_t addr;
    uint64_t bytes;
} input_span_t;

typedef struct {
    uint64_t     table_off;
    uint64_t     pages;
    uint64_t     task_tag;
    uint64_t     image_bytes;
    uint64_t     output_off;
    uint64_t     output_bytes;
    char         image_sha256[65];
    input_span_t allowed_inputs[MAX_INPUT_ALLOWLIST];
    uint32_t     num_allowed_inputs;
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
    if (*end != '\0' && *end != ',' && *end != '}' && *end != ']' && !isspace((unsigned char)*end)) return false;
    *p = end;
    *out = (uint64_t)v;
    return true;
}

static bool add_allowed_input_span(task_meta_t *m, uint64_t addr, uint64_t bytes) {
    if (bytes == 0ULL || m->num_allowed_inputs >= MAX_INPUT_ALLOWLIST) return false;
    m->allowed_inputs[m->num_allowed_inputs].addr = addr;
    m->allowed_inputs[m->num_allowed_inputs].bytes = bytes;
    m->num_allowed_inputs++;
    return true;
}

static bool parse_slot_obj(const char **p, task_meta_t *m) {
    skip_ws(p);
    if (**p != '{') return false;
    (*p)++;
    uint64_t addrs[16];
    uint32_t n_addrs = 0;
    bool has_single_addr = false;
    uint64_t single_addr = 0ULL;
    bool has_bytes = false;
    uint64_t slot_bytes = 0ULL;
    bool has_addrs_arr = false;
    char seen_keys[32][64];
    size_t seen_count = 0;

    skip_ws(p);
    if (**p == '}') { (*p)++; return false; }
    for (;;) {
        skip_ws(p);
        char key[64];
        if (!parse_json_string(p, key, sizeof(key))) return false;
        for (size_t k = 0; k < seen_count; ++k) {
            if (strcmp(seen_keys[k], key) == 0) return false; /* Reject duplicate keys */
        }
        if (seen_count >= 32U) return false;
        memcpy(seen_keys[seen_count++], key, sizeof(key));
        skip_ws(p);
        if (**p != ':') return false;
        (*p)++;
        skip_ws(p);
        if (strcmp(key, "bytes") == 0) {
            if (has_bytes || !parse_json_u64_token(p, &slot_bytes)) return false;
            has_bytes = true;
        } else if (strcmp(key, "address") == 0) {
            if (has_single_addr || !parse_json_u64_token(p, &single_addr)) return false;
            has_single_addr = true;
        } else if (strcmp(key, "addresses") == 0) {
            if (has_addrs_arr || **p != '[') return false;
            has_addrs_arr = true;
            (*p)++;
            skip_ws(p);
            if (**p == ']') { (*p)++; return false; } /* Reject empty addresses list */
            for (;;) {
                uint64_t a = 0ULL;
                if (n_addrs >= 16U || !parse_json_u64_token(p, &a)) return false;
                addrs[n_addrs++] = a;
                skip_ws(p);
                if (**p == ',') { (*p)++; continue; }
                if (**p == ']') { (*p)++; break; }
                return false;
            }
        } else {
            if (!skip_json_value(p, 2)) return false;
        }
        skip_ws(p);
        if (**p == ',') { (*p)++; continue; }
        if (**p == '}') { (*p)++; break; }
        return false;
    }
    if (!has_bytes || slot_bytes == 0ULL) return false;
    if (n_addrs > 0U) {
        for (uint32_t i = 0; i < n_addrs; ++i) {
            if (!add_allowed_input_span(m, addrs[i], slot_bytes)) return false;
        }
        return true;
    }
    if (has_single_addr) {
        return add_allowed_input_span(m, single_addr, slot_bytes);
    }
    return false;
}

static bool parse_inputs_array(const char **p, task_meta_t *m) {
    skip_ws(p);
    if (**p != '[') return false;
    (*p)++;
    skip_ws(p);
    if (**p == ']') { (*p)++; return true; }
    for (;;) {
        skip_ws(p);
        if (**p != '{') return false;
        (*p)++;
        bool saw_slots = false;
        bool has_single_addr = false;
        uint64_t single_addr = 0ULL;
        bool has_bytes = false;
        uint64_t top_bytes = 0ULL;
        uint64_t top_addrs[16];
        uint32_t n_top_addrs = 0;
        bool has_top_addrs = false;
        char seen_keys[32][64];
        size_t seen_count = 0;
        skip_ws(p);
        if (**p == '}') { (*p)++; return false; }
        for (;;) {
            skip_ws(p);
            char key[64];
            if (!parse_json_string(p, key, sizeof(key))) return false;
            for (size_t k = 0; k < seen_count; ++k) {
                if (strcmp(seen_keys[k], key) == 0) return false; /* Reject duplicate keys */
            }
            if (seen_count >= 32U) return false;
            memcpy(seen_keys[seen_count++], key, sizeof(key));
            skip_ws(p);
            if (**p != ':') return false;
            (*p)++;
            skip_ws(p);
            if (strcmp(key, "slots") == 0) {
                if (saw_slots || **p != '[') return false;
                (*p)++;
                skip_ws(p);
                if (**p == ']') { (*p)++; return false; }
                for (;;) {
                    if (!parse_slot_obj(p, m)) return false;
                    skip_ws(p);
                    if (**p == ',') { (*p)++; continue; }
                    if (**p == ']') { (*p)++; break; }
                    return false;
                }
                saw_slots = true;
            } else if (strcmp(key, "bytes") == 0) {
                if (has_bytes || !parse_json_u64_token(p, &top_bytes)) return false;
                has_bytes = true;
            } else if (strcmp(key, "address") == 0) {
                if (has_single_addr || !parse_json_u64_token(p, &single_addr)) return false;
                has_single_addr = true;
            } else if (strcmp(key, "addresses") == 0) {
                if (has_top_addrs || **p != '[') return false;
                has_top_addrs = true;
                (*p)++;
                skip_ws(p);
                if (**p == ']') { (*p)++; return false; }
                for (;;) {
                    uint64_t a = 0ULL;
                    if (n_top_addrs >= 16U || !parse_json_u64_token(p, &a)) return false;
                    top_addrs[n_top_addrs++] = a;
                    skip_ws(p);
                    if (**p == ',') { (*p)++; continue; }
                    if (**p == ']') { (*p)++; break; }
                    return false;
                }
            } else {
                if (!skip_json_value(p, 2)) return false;
            }
            skip_ws(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == '}') { (*p)++; break; }
            return false;
        }
        if (!saw_slots && has_bytes && top_bytes > 0ULL) {
            if (n_top_addrs > 0U) {
                for (uint32_t i = 0; i < n_top_addrs; ++i) {
                    if (!add_allowed_input_span(m, top_addrs[i], top_bytes)) return false;
                }
            } else if (has_single_addr) {
                if (!add_allowed_input_span(m, single_addr, top_bytes)) return false;
            } else {
                return false;
            }
        }
        skip_ws(p);
        if (**p == ',') { (*p)++; continue; }
        if (**p == ']') { (*p)++; break; }
        return false;
    }
    return true;
}

static bool is_valid_sha256_hex(const char *s) {
    if (!s || strlen(s) != 64U) return false;
    for (size_t i = 0; i < 64U; ++i) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return true;
}

static bool parse_task_json_verified(const char *path, const char *expected_task_sha256, task_meta_t *m) {
    memset(m, 0, sizeof(*m));
    if (expected_task_sha256 != NULL && !is_valid_sha256_hex(expected_task_sha256)) {
        fprintf(stderr, "ERROR: invalid --expected-task-sha256 format\n");
        return false;
    }
    uint8_t *raw = NULL;
    size_t len = 0;
    if (!read_entire_file_bounded(path, (size_t)MAX_JSON_FILE_BYTES, &raw, &len) || len == 0 ||
        memchr(raw, '\0', len) != NULL) {
        free(raw);
        return false;
    }
    if (expected_task_sha256 != NULL) {
        char got_task_sha[65];
        opennpu_sha256_hex(raw, len, got_task_sha);
        if (strcmp(got_task_sha, expected_task_sha256) != 0) {
            fprintf(stderr, "ERROR: task.json SHA-256 mismatch (%s != %s)\n", got_task_sha, expected_task_sha256);
            free(raw);
            return false;
        }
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
            } else if (strcmp(key, "inputs") == 0) {
                if (!parse_inputs_array(&p, m)) { parse_ok = false; break; }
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

static bool parse_task_json(const char *path, task_meta_t *m) {
    return parse_task_json_verified(path, NULL, m);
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
    bool                 mock_inject_en;
    uint32_t             mock_inject_done;
    uint32_t             mock_inject_diag;
    uint32_t             mock_ports;
    bool                 mock_override_mmu_ctrl_en;
    uint32_t             mock_override_mmu_ctrl;
    uint8_t             *m_arena;
    size_t               m_arena_sz;
    uint64_t             m_output_off;
    uint64_t             m_output_bytes;
    uint64_t             m_poison_write_va;
    bool                 m_has_poison_write_va;
    bool                 ro_poison_en;
    bool                 selftest_loopback;
    /* Counters */
    uint64_t             weight_sync_calls;
    uint64_t             decode_weight_sync_calls;
    uint64_t             act_sync_calls;
    bool                 in_decode_loop;
} hw_ctx_t;

static uint32_t hw_reg_read(void *u, uint32_t off) {
    hw_ctx_t *h = u;
    if (!h->mock) return opennpu_hal_read32(h->uio_regs, off);
    if (off == OPENNPU_MMU_REG_CTRL && h->mock_override_mmu_ctrl_en) return h->mock_override_mmu_ctrl;
    return opennpu_hal_mock_read(&h->mock_hw, off);
}

static int hw_reg_write(void *u, uint32_t off, uint32_t val) {
    hw_ctx_t *h = u;
    return h->mock ? opennpu_hal_mock_write(&h->mock_hw, off, val)
                   : opennpu_hal_write32(h->uio_regs, off, val);
}

static int hw_dma_begin(void *u) {
    hw_ctx_t *h = u;
    return h->mock ? opennpu_hal_mock_begin(&h->mock_hw) : ioctl(h->mem_fd, OPENNPU_MEM_IOC_DMA_BEGIN);
}

static int hw_dma_end(void *u) {
    hw_ctx_t *h = u;
    return h->mock ? opennpu_hal_mock_end(&h->mock_hw) : ioctl(h->mem_fd, OPENNPU_MEM_IOC_DMA_END);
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
        h->mock_hw.write_va = (uint32_t)(h->m_has_poison_write_va ? h->m_poison_write_va : h->m_output_off);
        h->mock_hw.inject_done = h->mock_inject_en ? h->mock_inject_done : 0U;
        h->mock_hw.inject_diag = h->mock_inject_en ? h->mock_inject_diag : 0U;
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

/* Opt-in mock trace from the actual transfer boundaries and HAL callbacks.
 * Keep the worker's stdout JSON protocol independent of test diagnostics. */
static void mock_dma_trace(void *user, const char *phase) {
    (void)user;
    fprintf(stderr, "mock_dma %s\n", phase);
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
    } else if (getenv("OPENNPU_MOCK_SYNC_TRACE")) {
        uint64_t va = ((uint64_t)slot_idx << OPENNPU_SEG_SHIFT) + off;
        fprintf(stderr, "mock_dma %s %" PRIu64 " %u\n",
                dir == OPENNPU_SYNC_TO_CPU ? "to_cpu" : "to_device", va, sz);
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

/* Stack-only incremental SHA-256 (0 heap allocation) for bounded program command hashing */
typedef struct {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;
} s256_ctx_t;

static inline uint32_t s256_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

static void s256_compress(s256_ctx_t *ctx, const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
               ((uint32_t)block[i*4+2] << 8) | (uint32_t)block[i*4+3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = s256_rotr(w[i-15], 7) ^ s256_rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = s256_rotr(w[i-2], 17) ^ s256_rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = s256_rotr(e, 6) ^ s256_rotr(e, 11) ^ s256_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = s256_rotr(a, 2) ^ s256_rotr(a, 13) ^ s256_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void s256_init(s256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
    ctx->total_len = 0ULL;
    ctx->buf_len = 0U;
}

static void s256_update(s256_ctx_t *ctx, const uint8_t *data, size_t len) {
    ctx->total_len += (uint64_t)len;
    size_t i = 0U;
    if (ctx->buf_len > 0U) {
        size_t take = 64U - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        i += take;
        if (ctx->buf_len == 64U) {
            s256_compress(ctx, ctx->buf);
            ctx->buf_len = 0U;
        }
    }
    while (i + 64U <= len) {
        s256_compress(ctx, data + i);
        i += 64U;
    }
    if (i < len) {
        ctx->buf_len = len - i;
        memcpy(ctx->buf, data + i, ctx->buf_len);
    }
}

static void s256_final_hex(s256_ctx_t *ctx, char out_hex[65]) {
    uint64_t bit_len = ctx->total_len * 8ULL;
    uint8_t pad = 0x80U;
    s256_update(ctx, &pad, 1U);
    uint8_t zero = 0x00U;
    while (ctx->buf_len != 56U) s256_update(ctx, &zero, 1U);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t)((bit_len >> ((7 - i) * 8)) & 0xFFU);
    s256_update(ctx, len_be, 8U);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        uint32_t v = ctx->state[i];
        for (int j = 0; j < 8; ++j) {
            out_hex[i * 8 + j] = hex[(v >> ((7 - j) * 4)) & 0xFU];
        }
    }
    out_hex[64] = '\0';
}

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static bool read_mem_available_bytes(const char *meminfo_path, uint64_t *out_bytes) {
    *out_bytes = 0ULL;
    const char *path = (meminfo_path && meminfo_path[0] != '\0') ? meminfo_path : "/proc/meminfo";
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char line[256];
    bool found = false;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            const char *q = line + 13;
            while (*q == ' ' || *q == '\t') q++;
            errno = 0;
            char *end = NULL;
            unsigned long long kb = strtoull(q, &end, 10);
            if (errno == 0 && end != q && kb <= (ULLONG_MAX / 1024ULL)) {
                *out_bytes = (uint64_t)kb * 1024ULL;
                found = true;
            }
            break;
        }
    }
    (void)fclose(fp);
    return found;
}

static bool check_os_mem_watermark(
    uint32_t num_slots,
    uint64_t user_working_bytes,
    const char *meminfo_path,
    bool mock
) {
    if (num_slots == 0U || num_slots > OPENNPU_ZCU102_MAX_SLOTS) {
        fprintf(stderr, "ERROR: stage requires %u slots (> ZCU102 ceiling %u)\n",
                num_slots, OPENNPU_ZCU102_MAX_SLOTS);
        return false;
    }
    if (!mock && meminfo_path != NULL && meminfo_path[0] != '\0') {
        fprintf(stderr, "ERROR: --meminfo-file override is forbidden in real hardware mode\n");
        return false;
    }
    if (mock && (!meminfo_path || meminfo_path[0] == '\0')) {
        return true;
    }
    uint64_t avail_b = 0ULL;
    if (!read_mem_available_bytes(meminfo_path, &avail_b)) {
        fprintf(stderr, "ERROR: failed reading MemAvailable from %s\n",
                (meminfo_path && meminfo_path[0] != '\0') ? meminfo_path : "/proc/meminfo");
        return false;
    }
    uint64_t dma_b = (uint64_t)num_slots * OPENNPU_SEG_SIZE;
    uint64_t req_b = dma_b + user_working_bytes + OPENNPU_USERSPACE_HEADROOM + OPENNPU_MIN_OS_RESERVE_B;
    if (avail_b < req_b) {
        fprintf(stderr, "ERROR: OS memory watermark violation (MemAvailable=%" PRIu64 " MiB < required %" PRIu64 " MiB incl. 512 MiB reserve)\n",
                avail_b >> 20, req_b >> 20);
        return false;
    }
    return true;
}

static int board_lock_acquire(const char *lock_path) {
    return opennpu_lifecycle_acquire(lock_path, true);
}

static void board_lock_release(int fd) {
    if (fd >= 0) {
        (void)close(fd);
    }
}

/* Fail-closed marker check: only ENOENT proves absence; any other stat() error is treated as uncertain */
static bool quarantine_marker_blocks_dispatch(const char *qpath) {
    const char *p = (qpath && qpath[0] != '\0') ? qpath : DEFAULT_QUARANTINE_PATH;
    struct stat st;
    if (stat(p, &st) == 0) return true;
    return (errno != ENOENT);
}

/* Strict isolation — mock mode MUST NEVER touch production state under /run/opennpu */
static bool path_touches_prod_state(const char *p) {
    if (!p || p[0] == '\0') return true;
    if (strncmp(p, DEFAULT_STATE_DIR, strlen(DEFAULT_STATE_DIR)) == 0) {
        char next = p[strlen(DEFAULT_STATE_DIR)];
        if (next == '\0' || next == '/') return true;
    }
    if (strstr(p, "/run/opennpu") || strstr(p, "/run/lock/opennpu")) return true;
    char resolved[PATH_MAX];
    if (realpath(p, resolved) != NULL) {
        if (strstr(resolved, "/run/opennpu") || strstr(resolved, "/run/lock/opennpu")) return true;
        if (strncmp(resolved, DEFAULT_STATE_DIR, strlen(DEFAULT_STATE_DIR)) == 0) {
            char next = resolved[strlen(DEFAULT_STATE_DIR)];
            if (next == '\0' || next == '/') return true;
        }
    }
    return false;
}

static bool is_valid_boot_id(const char *s) {
    if (!s) return false;
    size_t n = strlen(s);
    if (n < 8U || n > 63U) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!isalnum((unsigned char)s[i]) && s[i] != '-') return false;
    }
    return true;
}

static bool read_kernel_boot_id(bool mock, const char *mock_boot_id, char out_id[64]) {
    out_id[0] = '\0';
    if (mock) {
        const char *id = (mock_boot_id && mock_boot_id[0] != '\0') ? mock_boot_id : "00000000-0000-4000-8000-000000000001";
        if (!is_valid_boot_id(id)) return false;
        snprintf(out_id, 64U, "%s", id);
        return true;
    }
    if (!read_sysfs_text("/proc/sys/kernel/random/boot_id", out_id, 64U)) return false;
    return is_valid_boot_id(out_id);
}

static bool read_driver_refcnt_zero(bool mock, uint32_t mock_refcnt) {
    if (mock) return (mock_refcnt == 0U);
    char buf[32];
    if (!read_sysfs_text("/sys/module/opennpu_mem/refcnt", buf, sizeof(buf))) return false;
    uint64_t v = 0ULL;
    return parse_u64_strict(buf, &v, 10) && v == 0ULL;
}

static bool write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0U;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool fsync_parent_dir(const char *path) {
    char dirbuf[PATH_MAX];
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(dirbuf, sizeof(dirbuf), ".");
    } else if (slash == path) {
        snprintf(dirbuf, sizeof(dirbuf), "/");
    } else {
        size_t dlen = (size_t)(slash - path);
        if (dlen >= sizeof(dirbuf)) return false;
        memcpy(dirbuf, path, dlen);
        dirbuf[dlen] = '\0';
    }
    int dfd = open(dirbuf, O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return false;
    bool ok = (fsync(dfd) == 0);
    if (close(dfd) != 0) ok = false;
    return ok;
}

/* Truly crash-consistent atomic quarantine marker persistence:
 * write complete self-delimited V2 record via write_all_fd() to sibling temp file,
 * fsync(tmp), close(tmp), atomic rename(tmp, target), and fsync(parent_dir). */
static bool write_quarantine_marker_atomic(const char *qpath, const char *state, const char *boot_id, const char *img_path) {
    const char *p = (qpath && qpath[0] != '\0') ? qpath : DEFAULT_QUARANTINE_PATH;
    if (!state || !boot_id || !is_valid_boot_id(boot_id)) return false;
    const char *safe_img = (img_path && img_path[0] != '\0') ? img_path : "(unknown)";
    if (strchr(safe_img, '\n') != NULL || strchr(safe_img, '\r') != NULL) return false;

    char tmp_path[PATH_MAX];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", p, (long)getpid());
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return false;
    (void)unlink(tmp_path);

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) return false;
    char msg[768];
    int n = snprintf(msg, sizeof(msg),
                     "state=%s\nboot_id=%s\npid=%ld\nimage=%s\nend=OPENNPU_QUARANTINE_V2\n",
                     state, boot_id, (long)getpid(), safe_img);
    bool ok = (n > 0 && (size_t)n < sizeof(msg) && write_all_fd(fd, msg, (size_t)n));
    if (ok && fsync(fd) != 0) ok = false;
    if (close(fd) != 0) ok = false;
    if (ok && rename(tmp_path, p) != 0) ok = false;
    if (!ok) {
        (void)unlink(tmp_path);
        return false;
    }
    return fsync_parent_dir(p);
}

static bool quarantine_marker_arm(const char *qpath, const char *img_path, const char *boot_id) {
    return write_quarantine_marker_atomic(qpath, "ARMED_UNCERTAIN", boot_id, img_path);
}

/* 100% fail-closed complete V2 marker parser — requires exact state=, valid boot_id=,
 * valid pid=, non-empty image=, and terminal end=OPENNPU_QUARANTINE_V2 with NO duplicate/unknown lines.
 * Missing, truncated, interrupted, or malformed markers ALWAYS return false! */
static bool quarantine_marker_read_strict(const char *qpath, char out_state[64], char out_boot_id[64]) {
    out_state[0] = '\0';
    out_boot_id[0] = '\0';
    const char *p = (qpath && qpath[0] != '\0') ? qpath : DEFAULT_QUARANTINE_PATH;
    uint8_t *raw = NULL;
    size_t len = 0U;
    if (!read_entire_file_bounded(p, 4096U, &raw, &len) || len == 0U || memchr(raw, '\0', len) != NULL) {
        free(raw);
        return false;
    }
    if (raw[len - 1U] != '\n') {
        free(raw);
        return false;
    }
    char *txt = (char *)malloc(len + 1U);
    if (!txt) { free(raw); return false; }
    memcpy(txt, raw, len);
    txt[len] = '\0';
    free(raw);

    bool got_state = false, got_boot = false, got_pid = false, got_img = false, got_end = false;
    bool parse_err = false;
    char *cur = txt;
    while (cur && *cur != '\0') {
        char *nl = strchr(cur, '\n');
        if (nl) *nl = '\0';
        if (got_end) {
            parse_err = true; /* Reject trailing garbage after terminal marker */
            break;
        }
        if (strncmp(cur, "state=", 6) == 0) {
            if (got_state || cur[6] == '\0') { parse_err = true; break; }
            snprintf(out_state, 64U, "%s", cur + 6);
            got_state = true;
        } else if (strncmp(cur, "boot_id=", 8) == 0) {
            if (got_boot || cur[8] == '\0') { parse_err = true; break; }
            snprintf(out_boot_id, 64U, "%s", cur + 8);
            got_boot = true;
        } else if (strncmp(cur, "pid=", 4) == 0) {
            uint64_t pid_v = 0ULL;
            if (got_pid || !parse_u64_strict(cur + 4, &pid_v, 10) || pid_v == 0ULL) { parse_err = true; break; }
            got_pid = true;
        } else if (strncmp(cur, "image=", 6) == 0) {
            if (got_img || cur[6] == '\0') { parse_err = true; break; }
            got_img = true;
        } else if (strcmp(cur, "end=OPENNPU_QUARANTINE_V2") == 0) {
            got_end = true;
        } else {
            parse_err = true;
            break;
        }
        cur = nl ? (nl + 1) : NULL;
    }
    free(txt);
    if (parse_err || !got_state || !got_boot || !got_pid || !got_img || !got_end || !is_valid_boot_id(out_boot_id)) {
        return false;
    }
    return (strcmp(out_state, "ARMED_UNCERTAIN") == 0 ||
            strcmp(out_state, "QUIESCENT_AWAITING_REBOOT") == 0);
}

static bool quarantine_marker_clear(const char *qpath) {
    const char *p = (qpath && qpath[0] != '\0') ? qpath : DEFAULT_QUARANTINE_PATH;
    if (unlink(p) != 0 && errno != ENOENT) return false;
    return fsync_parent_dir(p);
}

typedef struct {
    uint64_t start;
    uint64_t end;
} u64_span_t;

static int cmp_u64_span(const void *a, const void *b) {
    const u64_span_t *sa = (const u64_span_t *)a;
    const u64_span_t *sb = (const u64_span_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

static size_t coalesce_u64_spans(u64_span_t *spans, size_t cnt) {
    if (cnt <= 1U) return cnt;
    qsort(spans, cnt, sizeof(*spans), cmp_u64_span);
    size_t w = 0U;
    for (size_t i = 0U; i < cnt; ++i) {
        if (w == 0U || spans[i].start > spans[w - 1U].end) {
            spans[w++] = spans[i];
        } else if (spans[i].end > spans[w - 1U].end) {
            spans[w - 1U].end = spans[i].end;
        }
    }
    return w;
}

static bool append_out_cov_span(u64_span_t **arr, size_t *cnt, size_t *cap, uint64_t s0, uint64_t e0) {
    if (s0 >= e0) return true;
    if (*cnt >= *cap) {
        *cnt = coalesce_u64_spans(*arr, *cnt);
        if (*cnt >= *cap) {
            if (*cap >= MAX_OUT_COV_SPANS) {
                fprintf(stderr, "ERROR: output coverage interval table exceeded bounded cap (%u spans)\n", MAX_OUT_COV_SPANS);
                return false;
            }
            size_t next_cap = (*cap) * 2U;
            if (next_cap > MAX_OUT_COV_SPANS) next_cap = MAX_OUT_COV_SPANS;
            u64_span_t *tmp = (u64_span_t *)realloc(*arr, next_cap * sizeof(**arr));
            if (!tmp) return false;
            *arr = tmp;
            *cap = next_cap;
        }
    }
    (*arr)[*cnt].start = s0;
    (*arr)[*cnt].end   = e0;
    (*cnt)++;
    return true;
}

static bool span_intersects_any(uint64_t s0, uint64_t e0, const u64_span_t *spans, uint32_t n_spans) {
    for (uint32_t ci = 0; ci < n_spans; ++ci) {
        if (s0 < spans[ci].end && spans[ci].start < e0) return true;
    }
    return false;
}

/* Program header version 2. The upper count bit selects 16-byte
 * micro-loop beats. Physical extents, never expanded lengths, define the
 * bytes protected against patching, DDR stores and command hash changes. */
enum { OPENNPU_MAX_RECORDS = 256 };
typedef struct { uint32_t w[16]; } program_record_t;

static bool program_extent(const uint8_t *hdr, uint64_t *bytes) {
    uint32_t field = rd_le32(hdr + 12), count = field & 0x7fffffffU;
    uint32_t ab = rd_le32(hdr + 16), cp = rd_le32(hdr + 20);
    uint32_t beats = cp >> 16;
    if (rd_le32(hdr) != OPENNPU_WIRE_MAGIC || rd_le32(hdr + 4) != 2U ||
        (rd_le32(hdr + 8) & 15U) || !count || count > OPENNPU_MAX_RECORDS ||
        count != (ab & 65535U) + (ab >> 16) + (cp & 65535U)) return false;
    if (field >> 31) {
        if (!beats || beats >= count * 4U) return false;
        *bytes = beats * 16U;
    } else {
        if (beats) return false;
        *bytes = count * 64U;
    }
    return true;
}

/* Edit indices occupy successive nibbles. Duplicate active edits are illegal
 * even on a dimension with no remaining iterations. */
typedef struct { uint32_t edits, indices, stride[3]; } program_step_t;

static bool program_step_ok(const program_step_t *s) {
    uint32_t seen = 0;
    for (uint32_t i = 0; i < s->edits; ++i) {
        uint32_t bit = 1U << ((s->indices >> (4U * i)) & 15U);
        if (seen & bit) return false;
        seen |= bit;
    }
    return true;
}

/* Expand the compact records in hardware issue order.
 * Bound decompression to one hardware page. Every emitted record, including
 * loop-generated OP5s, goes through the same write and poison checks below. */
static bool program_decode(const uint8_t *src, uint32_t beats, uint32_t count,
                        program_record_t decoded[OPENNPU_MAX_RECORDS]) {
    uint32_t used = 0;
    bool compact = beats != count * 4U;
    while (beats) {
        uint32_t ctrl = rd_le32(src + 4);
        uint32_t tag = ctrl >> 26;
        if (used >= count) return false;
        if (!compact || tag < 4U) {
            uint32_t len = compact ? tag + 1U : 4U;
            if (len > beats) return false;
            program_record_t *literal = &decoded[used++];
            memset(literal, 0, sizeof(*literal));
            for (uint32_t i = 0; i < 4U * len; ++i)
                literal->w[i] = rd_le32(src + 4U * i);
            if (compact) literal->w[1] &= 0x03ffffffU;
            src += 16U * len;
            beats -= len;
            continue;
        }
        if (!used || (ctrl & 0x03000000U)) return false;
        uint32_t inner = (ctrl >> 16) & 255U, outer = 0;
        program_step_t x = {0, 0, {rd_le32(src), rd_le32(src + 8), rd_le32(src + 12)}};
        program_step_t y = {0};
        bool pingpong = false;
        src += 16;
        --beats;
        if (tag == 32U) {
            if (ctrl & 0xc000U) return false;
            x.edits = (ctrl >> 12) & 3U;
            x.indices = ctrl & 0xfffU;
            ++inner;  /* 1D emits count+1 records beyond the template */
        } else if (tag == 33U && beats) {
            uint32_t ext = rd_le32(src);
            outer = (ctrl >> 8) & 255U;
            if ((!inner && !outer) || (ext >> 21)) return false;
            x.edits = (ctrl >> 6) & 3U;
            x.indices = (ctrl & 15U) | ((ext & 255U) << 4);
            y.edits = (ctrl >> 4) & 3U;
            y.indices = (ext >> 8) & 0xfffU;
            for (uint32_t i = 0; i < 3; ++i) y.stride[i] = rd_le32(src + 4U * (i + 1U));
            pingpong = ((ext >> 20) & 1U) != 0;
            src += 16;
            --beats;
        } else return false;

        uint32_t extra = (inner + 1U) * (outer + 1U) - 1U;
        if (extra > count - used || !program_step_ok(&x) || !program_step_ok(&y)) return false;
        uint32_t row = used - 1U;
        for (uint32_t i = 1; i <= extra; ++i) {
            bool next_row = i % (inner + 1U) == 0;
            const program_step_t *step = next_row ? &y : &x;
            program_record_t *dst = &decoded[used];
            *dst = decoded[next_row ? row : used - 1U];
            for (uint32_t j = 0; j < step->edits; ++j) {
                uint32_t k = (step->indices >> (4U * j)) & 15U;
                dst->w[k] += step->stride[j];  /* modular 32-bit addition */
            }
            if (pingpong) {
                uint32_t prev = decoded[used - 1U].w[1];
                dst->w[1] = (dst->w[1] & ~0x00ff0000U) |
                            ((prev & 0x00330000U) << 2) | ((prev & 0x00cc0000U) >> 2);
            }
            if (next_row) row = used;
            ++used;
        }
    }
    return used == count;
}

/* Inspect program v2 binary pages:
 *   1. Verify page/record bounds & reject overlapping/duplicate command spans;
 *   2. Derive exact min_writable_slot across ALL OP5 DDR stores and declared output;
 *   3. Reject ANY OP5 DDR store that intersects any page-table or command-record span;
 *   4. Verify OP5 DDR stores cover the declared output span [output_off, output_off+output_bytes);
 *   5. Optionally verify that expected_poison_va lies inside an actual decoded OP5 store span;
 *   6. Incrementally hash all page headers + command records with 0 heap bytes. */
static bool analyze_program_binary(
    const uint8_t *img,
    size_t img_len,
    const task_meta_t *meta,
    uint32_t *out_min_writable_slot,
    u64_span_t *cmd_spans,
    uint32_t max_cmd_spans,
    uint32_t *out_num_cmd_spans,
    char cmd_sha_hex[65],
    bool check_poison_va,
    uint64_t expected_poison_va,
    uint64_t *out_matched_poison_va
) {
    uint32_t min_wr_slot = (uint32_t)(meta->output_off >> OPENNPU_SEG_SHIFT);
    uint32_t n_spans = 0;
    uint64_t tbl_start = meta->table_off;
    uint64_t tbl_end = meta->table_off + meta->pages * PAGE_DESC_BYTES;
    if (tbl_end > (uint64_t)img_len) return false;
    if (n_spans >= max_cmd_spans) return false;
    cmd_spans[n_spans].start = tbl_start;
    cmd_spans[n_spans].end = tbl_end;
    n_spans++;

    /* Pass 1: collect and validate all command spans (reject overlaps/duplicates) */
    for (uint64_t pg = 0; pg < meta->pages; ++pg) {
        uint64_t h_off = meta->table_off + pg * PAGE_DESC_BYTES;
        uint32_t cmd_a = rd_le32(img + h_off + 8);
        uint64_t cmd_b;
        if (!program_extent(img + h_off, &cmd_b)) return false;
        if ((uint64_t)cmd_a > (uint64_t)img_len || cmd_b > (uint64_t)img_len - (uint64_t)cmd_a) return false;
        uint64_t c_start = (uint64_t)cmd_a;
        uint64_t c_end   = c_start + cmd_b;
        for (uint32_t prev = 0; prev < n_spans; ++prev) {
            if (c_start < cmd_spans[prev].end && cmd_spans[prev].start < c_end) {
                fprintf(stderr, "ERROR: overlapping/duplicate program command/table span at 0x%" PRIx64 "\n", c_start);
                return false;
            }
        }
        if (n_spans >= max_cmd_spans) return false;
        cmd_spans[n_spans].start = c_start;
        cmd_spans[n_spans].end   = c_end;
        n_spans++;
    }

    /* Pass 2: validate all records, check OP5 disjoint from cmd_spans, verify output coverage & optional poison VA */
    uint64_t out_lo = meta->output_off;
    uint64_t out_hi = meta->output_off + meta->output_bytes;
    size_t out_cov_cap = 256U;
    size_t out_cov_cnt = 0U;
    u64_span_t *out_cov = (u64_span_t *)malloc(out_cov_cap * sizeof(*out_cov));
    if (!out_cov) return false;
    uint64_t op5_count = 0ULL;
    bool poison_va_hit = false;
    uint64_t matched_poison_va = 0ULL;

    for (uint64_t pg = 0; pg < meta->pages; ++pg) {
        uint64_t h_off = meta->table_off + pg * PAGE_DESC_BYTES;
        uint32_t cmd_a = rd_le32(img + h_off + 8);
        uint32_t total = rd_le32(img + h_off + 12) & 0x7fffffffU;
        const u64_span_t *span = &cmd_spans[pg + 1U];
        uint32_t beats = (uint32_t)((span->end - span->start) / 16U);
        program_record_t records[OPENNPU_MAX_RECORDS];
        uint32_t engines[3] = {0};
        if (!program_decode(img + cmd_a, beats, total, records)) {
            fprintf(stderr, "ERROR: invalid or truncated program page %" PRIu64 "\n", pg);
            free(out_cov);
            return false;
        }
        for (uint32_t r = 0; r < total; ++r) {
            const uint32_t *rec = records[r].w;
            uint32_t op = rec[2];
            uint32_t eng = (rec[1] >> 24) & 3U;
            if (eng < 3U) ++engines[eng];
            if (eng == 2U && op == 5U) {
                uint64_t ddr_addr = rec[4], rb = rec[6], rows = rec[7], dp = rec[8];
                uint64_t eff_rows = (rows == 0ULL) ? 1ULL : rows;
                if (rb == 0ULL) { free(out_cov); return false; }
                if (eff_rows > 1ULL && (dp < rb || (eff_rows - 1ULL) > ((uint64_t)img_len / dp))) {
                    free(out_cov);
                    return false;
                }
                uint64_t span = (eff_rows - 1ULL) * dp + rb;
                if (ddr_addr > (uint64_t)img_len || span > (uint64_t)img_len - ddr_addr) {
                    free(out_cov);
                    return false;
                }
                uint64_t ddr_end = ddr_addr + span;
                /* Check actual written OP5 row spans against program command/table spans (no false pitch-gap rejection) */
                if (eff_rows == 1ULL || dp == rb) {
                    if (span_intersects_any(ddr_addr, ddr_end, cmd_spans, n_spans)) {
                        fprintf(stderr, "ERROR: OP5 DDR write [0x%" PRIx64 ", 0x%" PRIx64 ") intersects program command region\n",
                                ddr_addr, ddr_end);
                        free(out_cov);
                        return false;
                    }
                    if (check_poison_va && !poison_va_hit && expected_poison_va >= ddr_addr && expected_poison_va < ddr_end) {
                        poison_va_hit = true;
                        matched_poison_va = expected_poison_va;
                    }
                } else {
                    for (uint64_t row = 0; row < eff_rows; ++row) {
                        uint64_t rs = ddr_addr + row * dp;
                        uint64_t re = rs + rb;
                        if (span_intersects_any(rs, re, cmd_spans, n_spans)) {
                            fprintf(stderr, "ERROR: strided OP5 row [0x%" PRIx64 ", 0x%" PRIx64 ") intersects program command region\n",
                                    rs, re);
                            free(out_cov);
                            return false;
                        }
                        if (check_poison_va && !poison_va_hit && expected_poison_va >= rs && expected_poison_va < re) {
                            poison_va_hit = true;
                            matched_poison_va = expected_poison_va;
                        }
                    }
                }
                uint32_t wr_slot = (uint32_t)(ddr_addr >> OPENNPU_SEG_SHIFT);
                if (wr_slot < min_wr_slot) min_wr_slot = wr_slot;
                op5_count++;

                /* Track exact OP5 write intervals intersecting declared output [out_lo, out_hi) with bounded memory */
                if (ddr_addr < out_hi && out_lo < ddr_end) {
                    if (eff_rows == 1ULL || dp == rb) {
                        uint64_t s0 = (ddr_addr > out_lo) ? ddr_addr : out_lo;
                        uint64_t e0 = (ddr_end < out_hi) ? ddr_end : out_hi;
                        if (!append_out_cov_span(&out_cov, &out_cov_cnt, &out_cov_cap, s0, e0)) {
                            free(out_cov);
                            return false;
                        }
                    } else {
                        for (uint64_t row = 0; row < eff_rows; ++row) {
                            uint64_t rs = ddr_addr + row * dp;
                            uint64_t re = rs + rb;
                            if (re <= out_lo || rs >= out_hi) continue;
                            uint64_t s0 = (rs > out_lo) ? rs : out_lo;
                            uint64_t e0 = (re < out_hi) ? re : out_hi;
                            if (!append_out_cov_span(&out_cov, &out_cov_cnt, &out_cov_cap, s0, e0)) {
                                free(out_cov);
                                return false;
                            }
                        }
                    }
                }
            } else if ((eng == 0U && op == 2U) ||
                       (eng == 1U && (op == 18U || op == 21U)) ||
                       (eng == 2U && (op == 4U || op == 17U || op == 20U))) {
                /* Known non-DDR-writing program v2 opcodes */
            } else {
                fprintf(stderr, "ERROR: unrecognized/unsupported program v2 opcode eng=%u op=%u\n", eng, op);
                free(out_cov);
                return false;
            }
        }
        for (unsigned eng = 0; eng < 3; ++eng) {
            uint32_t expected = rd_le32(img + h_off + 16U + 2U * eng) & 65535U;
            if (engines[eng] != expected) {
                fprintf(stderr, "ERROR: program engine count mismatch on page %" PRIu64 "\n", pg);
                free(out_cov);
                return false;
            }
        }
    }

    /* Prove declared output [out_lo, out_hi) is written by OP5 stores */
    bool output_covered = false;
    if (op5_count > 0ULL && out_cov_cnt > 0U) {
        qsort(out_cov, out_cov_cnt, sizeof(*out_cov), cmp_u64_span);
        uint64_t cursor = out_lo;
        for (size_t i = 0; i < out_cov_cnt; ++i) {
            if (out_cov[i].start > cursor) break;
            if (out_cov[i].end > cursor) cursor = out_cov[i].end;
            if (cursor >= out_hi) {
                output_covered = true;
                break;
            }
        }
    }
    free(out_cov);
    if (!output_covered) {
        fprintf(stderr, "ERROR: program OP5 stores do not cover declared output [0x%" PRIx64 ", 0x%" PRIx64 ")\n",
                out_lo, out_hi);
        return false;
    }
    if (check_poison_va && !poison_va_hit) {
        fprintf(stderr, "ERROR: expected poison VA 0x%" PRIx64 " is not written by any decoded OP5 store\n",
                expected_poison_va);
        return false;
    }

    /* Stack-only streaming SHA-256 over page table + command pages (0 heap bytes!) */
    s256_ctx_t sctx;
    s256_init(&sctx);
    for (uint32_t i = 0; i < n_spans; ++i) {
        size_t sz = (size_t)(cmd_spans[i].end - cmd_spans[i].start);
        s256_update(&sctx, img + cmd_spans[i].start, sz);
    }
    s256_final_hex(&sctx, cmd_sha_hex);
    *out_min_writable_slot = min_wr_slot;
    *out_num_cmd_spans = n_spans;
    if (out_matched_poison_va) *out_matched_poison_va = matched_poison_va;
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

/* Resolve `--uio auto` or verify explicit `/dev/uioN` against sysfs
 * `/sys/class/uio/uioN/name matches the supported UIO list` BEFORE any open()/mmap()! Never touch ZCU102 `axi-pmon`
 * or foreign UIO devices. In mock mode, validates against `OPENNPU_UIO_SYSFS_ROOT` when set. */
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
    if (!opennpu_receipt_open(&out,path)) return false;
    int n=fprintf(out.stream,"%s\n",json);
    return opennpu_receipt_finish(&out) && n>=0;

}

#define MAX_PATCH_INPUTS    16U

typedef struct {
    uint64_t    addr;
    const char *file_path;
} input_patch_t;

typedef struct {
    const char      *image_path;
    const char      *task_json_path;
    const char      *expected_out_path;
    const char      *dump_out_path;
    const char      *poison_image_path;
    const char      *poison_task_json_path;
    const char      *uio_path;
    const char      *mem_dev_path;
    const char      *udmabuf_path;
    const char      *udmabuf_phys_file;
    const char      *udmabuf_size_file;
    const char      *ina226_root;
    const char      *json_out;
    const char      *lock_path;
    const char      *quarantine_path;
    const char      *meminfo_path;
    const char      *expected_task_sha256;
    const char      *recover_phase;
    const char      *mock_boot_id;
    opennpu_mem_backend_t backend;
    uint32_t         ctx_id;
    bool             ctx_id_set;
    uint32_t         pa_w;
    uint32_t         expected_ports;
    uint32_t         mock_ports;
    uint32_t         mock_inject_err_diag;
    uint32_t         mock_inject_done_status;
    uint32_t         mock_inject_core_status;
    uint32_t         mock_inject_mmu_status;
    bool             mock_inject_mmu_ctrl_en;
    uint32_t         mock_inject_mmu_ctrl;
    uint32_t         mock_driver_refcnt;
    uint32_t         repeat;
    uint32_t         ro_slots;
    bool             ro_slots_set;
    bool             ro_poison_en;
    uint32_t         ro_poison_va;
    bool             no_power;
    bool             mock;
    bool             recover_sticky_diag;
    double           total_gops;
    uint64_t         tokens;
    input_patch_t    patches[MAX_PATCH_INPUTS];
    uint32_t         num_patches;
} run_opts_t;

/* =========================================================================
 * Submode 1: verify-mmu-id (1-second silicon register handshake check)
 * ========================================================================= */
static int cmd_verify_mmu_id(const run_opts_t *o) {
    /* Bind real ZCU102 deployment strictly to 6 ports & 40-bit PA */
    if (!o->mock && (o->expected_ports != 6U || o->pa_w != OPENNPU_PA_W_ZCU102)) {
        fprintf(stderr, "ERROR: ZCU102 silicon deployment requires --expected-ports 6 and --pa-w 40\n");
        return 1;
    }
    hw_ctx_t *h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) return 1;
    h->mock = o->mock;
    h->mock_ports = o->mock_ports;
    h->dma_quiescent = true;
    h->uio_fd = h->mem_fd = h->udma_fd = -1;

    if (!hw_open_uio(h, o->uio_path)) {
        fprintf(stderr, "ERROR: failed to open UIO device %s\n", o->uio_path);
        (void)hw_close(h);
        free(h);
        return 1;
    }

    uint32_t core_magic = hw_reg_read(h, OPENNPU_CORE_REG_MAGIC);
    uint32_t mmu_id    = hw_reg_read(h, OPENNPU_MMU_REG_ID);
    uint32_t mmu_cap   = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
    uint32_t mmu_stat  = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
    bool pass = opennpu_hal_verify_identity(&h->hal, o->expected_ports, o->pa_w) == 0;

    char jbuf[640];
    int n = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"verify-mmu-id\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,"
        "\"core_magic\":\"0x%08x\",\"mmu_id\":\"0x%08x\","
        "\"mmu_cap\":\"0x%08x\",\"n_ports\":%u,\"expected_ports\":%u,\"n_ctx\":%u,\"pa_w\":%u,\"n_tbl\":%u,"
        "\"mmu_status\":\"0x%08x\",\"init_done\":%s}",
        o->mock ? "mock_simulation" : "zcu102_real_silicon",
        o->mock ? "true" : "false", pass ? "true" : "false",
        core_magic, mmu_id, mmu_cap,
        (mmu_cap >> 28) & 0xFU, o->expected_ports, (mmu_cap >> 24) & 0xFU,
        (mmu_cap >> 16) & 0xFFU, mmu_cap & 0xFFFFU,
        mmu_stat, ((mmu_stat & OPENNPU_MMU_STAT_INIT_DONE) != 0U) ? "true" : "false"
    );
    bool wok = (n > 0 && (size_t)n < sizeof(jbuf)) && write_json_output(o->json_out, jbuf);
    bool cok = hw_close(h);
    free(h);
    return (pass && wok && cok) ? 0 : 1;
}

static int cmd_recover_quarantine(const run_opts_t *o) {
    /* Strict two-phase coordinated recovery guaranteeing BOTH quiescence-before-reclaim
     * ordering AND authoritative kernel boot-cycle reclamation of opennpu_mem quarantined slots:
     *   Phase 1 (`--phase verify-quiescent`): confirms 6-port MMU CAP, idle/fault-free hardware,
     *     and /sys/module/opennpu_mem/refcnt == 0, then durably records
     *     `state=QUIESCENT_AWAITING_REBOOT` + current `/proc/sys/kernel/random/boot_id` (`B0`).
     *     Does NOT clear the marker.
     *   Phase 2 (`--phase finalize`): requires marker `state=QUIESCENT_AWAITING_REBOOT` with valid
     *     `boot_id=B0`, authoritative current `/proc/sys/kernel/random/boot_id` `B1 != B0` (proving
     *     a full kernel+PL reboot occurred AFTER Phase 1 quiescence, reclaiming all kernel quarantine
     *     lists), `refcnt == 0`, and clean 6-port hardware — ONLY THEN unlinks the marker!
     * Fail-closed on any malformed/incomplete marker; mock mode strictly isolated outside /run/opennpu. */
    const char *phase = o->recover_phase;
    bool is_p1 = (phase != NULL && strcmp(phase, "verify-quiescent") == 0);
    bool is_p2 = (phase != NULL && strcmp(phase, "finalize") == 0);
    if (!is_p1 && !is_p2) {
        fprintf(stderr, "ERROR: recover-quarantine requires --phase verify-quiescent or --phase finalize\n");
        return 1;
    }
    if (!o->mock) {
        if (o->lock_path != NULL || o->quarantine_path != NULL || o->expected_ports != 6U ||
            o->pa_w != OPENNPU_PA_W_ZCU102 || o->mock_inject_err_diag != 0U ||
            o->mock_inject_done_status != 0U || o->mock_inject_core_status != 0U ||
            o->mock_inject_mmu_status != 0U || o->mock_inject_mmu_ctrl_en ||
            o->mock_boot_id != NULL || o->mock_driver_refcnt != 0U) {
            fprintf(stderr, "ERROR: recover-quarantine requires default paths, --expected-ports 6, --pa-w 40 and no mock flags in hardware mode\n");
            return 1;
        }
    } else {
        if (!o->lock_path || !o->quarantine_path ||
            path_touches_prod_state(o->lock_path) || path_touches_prod_state(o->quarantine_path)) {
            fprintf(stderr, "ERROR: recover-quarantine --mock requires explicit --lock-file and --quarantine-file outside %s\n",
                    DEFAULT_STATE_DIR);
            return 1;
        }
    }
    int lock_fd = board_lock_acquire(o->lock_path);
    if (lock_fd < 0) return 1;

    char cur_boot_id[64] = "";
    if (!read_kernel_boot_id(o->mock, o->mock_boot_id, cur_boot_id)) {
        fprintf(stderr, "ERROR: failed reading authoritative kernel boot_id\n");
        board_lock_release(lock_fd);
        return 1;
    }

    hw_ctx_t *h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) { board_lock_release(lock_fd); return 1; }
    h->mock = o->mock;
    h->mock_ports = o->mock_ports;
    h->dma_quiescent = true;
    h->uio_fd = h->mem_fd = h->udma_fd = -1;

    bool hw_quiescent = false;
    bool refcnt_zero = false;
    bool boot_reclaimed = false;
    bool marker_cleared = false;
    bool phase_ok = false;

    if (hw_open_uio(h, o->uio_path)) {
        if (o->mock) {
            h->mock_hw.status |= o->mock_inject_core_status;
            h->mock_hw.mmu_status |= o->mock_inject_mmu_status;
            h->mock_hw.first_err_diag = o->mock_inject_err_diag;
        }
        if (opennpu_hal_verify_identity(&h->hal, o->expected_ports, o->pa_w) == 0 &&
            hw_verify_idle_and_clean(h, true)) {
            hw_quiescent = true;
            refcnt_zero = read_driver_refcnt_zero(o->mock, o->mock_driver_refcnt);
            if (refcnt_zero) {
                char m_state[64] = "";
                char m_boot[64] = "";
                bool m_valid = quarantine_marker_read_strict(o->quarantine_path, m_state, m_boot);
                if (is_p1) {
                    /* Fail-closed — Phase 1 REQUIRES a complete, valid V2 quarantine marker
                     * (ARMED_UNCERTAIN or idempotent QUIESCENT_AWAITING_REBOOT); malformed/truncated
                     * markers are NEVER silently overwritten! */
                    if (!m_valid) {
                        fprintf(stderr, "ERROR: verify-quiescent requires a valid, complete V2 quarantine marker (missing/truncated/malformed marker refused)\n");
                    } else {
                        phase_ok = write_quarantine_marker_atomic(
                            o->quarantine_path, "QUIESCENT_AWAITING_REBOOT", cur_boot_id, "verified-quiescent"
                        );
                    }
                } else if (is_p2) {
                    /* Phase 2: fail-closed — MUST have valid QUIESCENT_AWAITING_REBOOT AND cur_boot_id != m_boot! */
                    if (!m_valid || strcmp(m_state, "QUIESCENT_AWAITING_REBOOT") != 0) {
                        fprintf(stderr, "ERROR: finalize requires marker state=QUIESCENT_AWAITING_REBOOT (run --phase verify-quiescent BEFORE reboot)\n");
                    } else if (strcmp(cur_boot_id, m_boot) == 0) {
                        fprintf(stderr, "ERROR: kernel boot_id unchanged (%s); reboot required after quiescence to reclaim quarantined driver slots\n",
                                cur_boot_id);
                    } else {
                        boot_reclaimed = true;
                        marker_cleared = quarantine_marker_clear(o->quarantine_path);
                        phase_ok = marker_cleared;
                    }
                }
            } else {
                fprintf(stderr, "ERROR: opennpu_mem module refcnt != 0; active driver handles remain open\n");
            }
        }
    }
    bool cok = hw_close(h);
    free(h);
    board_lock_release(lock_fd);

    char jbuf[448];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"mode\":\"recover-quarantine\",\"phase\":\"%s\",\"mock\":%s,\"passed\":%s,"
                     "\"hw_quiescent\":%s,\"driver_refcnt_zero\":%s,\"boot_reclaimed\":%s,\"marker_cleared\":%s}",
                     phase, o->mock ? "true" : "false", (phase_ok && cok) ? "true" : "false",
                     hw_quiescent ? "true" : "false",
                     refcnt_zero ? "true" : "false",
                     boot_reclaimed ? "true" : "false",
                     marker_cleared ? "true" : "false");
    bool wok = (n > 0 && (size_t)n < sizeof(jbuf)) && write_json_output(o->json_out, jbuf);
    return (phase_ok && cok && wok) ? 0 : 1;
}

/* =========================================================================
 * Submode 2: run-task (Turnkey ZCU102 Silicon / Mock Execution)
 * ========================================================================= */
static int cmd_run_task(const run_opts_t *o) {
    if (!o->image_path || !o->task_json_path || o->repeat == 0U || o->ctx_id >= 4U ||
        o->pa_w != OPENNPU_PA_W_ZCU102) {
        fprintf(stderr, "ERROR: invalid required options (--image/--task-json/--repeat/--ctx/--pa-w 40)\n");
        return 1;
    }
    /* Restrict ZCU102 deployment strictly to opennpu_mem (SegMMU + IOC_SYNC + DMA quarantine) */
    if (o->backend != OPENNPU_MEM_BACKEND_DRIVER) {
        fprintf(stderr, "ERROR: ZCU102 deployment requires --mem-backend opennpu_mem (udmabuf disabled)\n");
        return 1;
    }
    if (o->expected_ports != 4U && o->expected_ports != 6U) {
        fprintf(stderr, "ERROR: --expected-ports must be 4 or 6 (got %u)\n", o->expected_ports);
        return 1;
    }
    /* Reject mock/test-only overrides in real hardware mode; isolate mock paths from production state */
    if (!o->mock) {
        if (o->mock_inject_err_diag != 0U || o->mock_inject_done_status != 0U ||
            o->mock_inject_core_status != 0U || o->mock_inject_mmu_status != 0U ||
            o->mock_inject_mmu_ctrl_en || o->mock_boot_id != NULL || o->mock_driver_refcnt != 0U ||
            o->meminfo_path != NULL || o->lock_path != NULL || o->quarantine_path != NULL) {
            fprintf(stderr, "ERROR: mock/test override flags are forbidden in real hardware mode\n");
            return 1;
        }
        if (o->expected_ports != 6U) {
            fprintf(stderr, "ERROR: ZCU102 silicon deployment requires 6-port MMU (--expected-ports 6)\n");
            return 1;
        }
    } else {
        if ((o->lock_path != NULL && path_touches_prod_state(o->lock_path)) ||
            (o->quarantine_path != NULL && path_touches_prod_state(o->quarantine_path))) {
            fprintf(stderr, "ERROR: mock mode cannot target production state under %s\n", DEFAULT_STATE_DIR);
            return 1;
        }
    }

    task_meta_t meta;
    if (!parse_task_json_verified(o->task_json_path, o->expected_task_sha256, &meta)) {
        fprintf(stderr, "ERROR: invalid/incomplete/unverified task.json: %s\n", o->task_json_path);
        return 1;
    }

    uint32_t num_slots = (uint32_t)((meta.image_bytes + OPENNPU_SEG_SIZE - 1ULL) / OPENNPU_SEG_SIZE);
    /* Budget peak simultaneous userspace buffers (img + out_copy + optional exp_out; streaming SHA uses 0 heap) + DMA + 512 MiB reserve */
    uint64_t peak_user_b = meta.image_bytes + meta.output_bytes * (o->expected_out_path ? 2ULL : 1ULL);
    if (!check_os_mem_watermark(num_slots, peak_user_b, o->meminfo_path, o->mock)) {
        return 1;
    }

    /* Acquire board-wide exclusive lock & refuse dispatch if persistent DMA uncertainty marker blocks */
    bool use_board_guards = (!o->mock) || (o->lock_path != NULL) || (o->quarantine_path != NULL);
    int lock_fd = -1;
    char boot_id[64] = "";
    if (use_board_guards) {
        if (o->mock && (!o->lock_path || !o->quarantine_path)) {
            fprintf(stderr, "ERROR: mock mode board guards require both --lock-file and --quarantine-file outside %s\n",
                    DEFAULT_STATE_DIR);
            return 1;
        }
        lock_fd = board_lock_acquire(o->lock_path);
        if (lock_fd < 0) return 1;
        if (quarantine_marker_blocks_dispatch(o->quarantine_path)) {
            fprintf(stderr, "ERROR: persistent DMA uncertainty marker blocks dispatch (%s); confirm safe recovery\n",
                    o->quarantine_path ? o->quarantine_path : DEFAULT_QUARANTINE_PATH);
            board_lock_release(lock_fd);
            return 1;
        }
        if (!read_kernel_boot_id(o->mock, o->mock_boot_id, boot_id)) {
            fprintf(stderr, "ERROR: failed reading kernel boot_id for quarantine lifecycle binding\n");
            board_lock_release(lock_fd);
            return 1;
        }
    }

    uint8_t *img = NULL;
    size_t img_len = 0;
    /* Bound image read strictly by task-specific meta.image_bytes (capped at MAX_IMG_FILE_BYTES) */
    if (meta.image_bytes > MAX_IMG_FILE_BYTES ||
        !read_entire_file_bounded(o->image_path, (size_t)meta.image_bytes, &img, &img_len)) {
        fprintf(stderr, "ERROR: failed reading image within declared task image_bytes: %s\n", o->image_path);
        board_lock_release(lock_fd);
        return 1;
    }
    if ((uint64_t)img_len != meta.image_bytes) {
        fprintf(stderr, "ERROR: image size mismatch (%zu != %" PRIu64 ")\n", img_len, meta.image_bytes);
        free(img);
        board_lock_release(lock_fd);
        return 1;
    }
    /* Mandatory SHA-256 verification of unpatched base image.bin */
    {
        char got_img_sha[65];
        opennpu_sha256_hex(img, img_len, got_img_sha);
        if (strcmp(got_img_sha, meta.image_sha256) != 0) {
            fprintf(stderr, "ERROR: image SHA-256 mismatch (%s != %s)\n", got_img_sha, meta.image_sha256);
            free(img);
            board_lock_release(lock_fd);
            return 1;
        }
    }

    /* Parse program v2 binary pages -> derive exact min_writable_slot across ALL OP5 writes + output,
     * collect command-region spans, and capture pre-patch command-region SHA-256. */
    uint32_t min_writable_slot = 0U;
    u64_span_t cmd_spans[512];
    uint32_t num_cmd_spans = 0U;
    char pre_patch_cmd_sha[65] = "";
    uint64_t matched_poison_va = 0ULL;
    if (!analyze_program_binary(img, img_len, &meta, &min_writable_slot, cmd_spans, 512U, &num_cmd_spans,
                             pre_patch_cmd_sha, o->ro_poison_en, (uint64_t)o->ro_poison_va, &matched_poison_va)) {
        fprintf(stderr, "ERROR: program v2 binary footprint/header/poison-target verification failed\n");
        free(img);
        board_lock_release(lock_fd);
        return 1;
    }

    /* Verified runtime input patching (--patch-in ADDR:FILE):
     *   1. Must match allowlisted (addr, bytes) entry from task.json['inputs'];
     *   2. Must not overlap any other patch;
     *   3. Must not overlap program page table or any command page;
     *   4. Post-patch command-region SHA-256 must match pre-patch SHA-256 bit-for-bit. */
    u64_span_t applied_patches[MAX_PATCH_INPUTS];
    for (uint32_t pi = 0; pi < o->num_patches; ++pi) {
        uint64_t paddr = o->patches[pi].addr;
        uint64_t allow_bytes = 0ULL;
        bool allow_addr_ok = false;
        for (uint32_t ai = 0; ai < meta.num_allowed_inputs; ++ai) {
            if (meta.allowed_inputs[ai].addr == paddr) {
                allow_addr_ok = true;
                allow_bytes = meta.allowed_inputs[ai].bytes;
                break;
            }
        }
        if (!allow_addr_ok || allow_bytes == 0ULL || allow_bytes > meta.image_bytes) {
            fprintf(stderr, "ERROR: --patch-in addr=0x%" PRIx64 " not in task.json inputs allowlist\n", paddr);
            free(img);
            board_lock_release(lock_fd);
            return 1;
        }
        /* Bound patch read strictly by allowlisted slot bytes before allocation */
        uint8_t *pbuf = NULL;
        size_t plen = 0;
        if (!read_entire_file_bounded(o->patches[pi].file_path, (size_t)allow_bytes, &pbuf, &plen) ||
            (uint64_t)plen != allow_bytes) {
            fprintf(stderr, "ERROR: --patch-in file size mismatch vs allowlisted %" PRIu64 " bytes: %s\n",
                    allow_bytes, o->patches[pi].file_path);
            free(pbuf);
            free(img);
            board_lock_release(lock_fd);
            return 1;
        }
        uint64_t pend = paddr + (uint64_t)plen;
        if (paddr > (uint64_t)img_len || (uint64_t)plen > (uint64_t)img_len - paddr) {
            fprintf(stderr, "ERROR: --patch-in out of bounds (addr=0x%" PRIx64 ", len=%zu, img=%zu)\n",
                    paddr, plen, img_len);
            free(pbuf);
            free(img);
            board_lock_release(lock_fd);
            return 1;
        }
        for (uint32_t prev = 0; prev < pi; ++prev) {
            if (paddr < applied_patches[prev].end && applied_patches[prev].start < pend) {
                fprintf(stderr, "ERROR: overlapping --patch-in spans at 0x%" PRIx64 "\n", paddr);
                free(pbuf);
                free(img);
                board_lock_release(lock_fd);
                return 1;
            }
        }
        for (uint32_t ci = 0; ci < num_cmd_spans; ++ci) {
            if (paddr < cmd_spans[ci].end && cmd_spans[ci].start < pend) {
                fprintf(stderr, "ERROR: --patch-in at 0x%" PRIx64 " overlaps program command/table region\n", paddr);
                free(pbuf);
                free(img);
                board_lock_release(lock_fd);
                return 1;
            }
        }
        applied_patches[pi].start = paddr;
        applied_patches[pi].end   = pend;
        memcpy(img + paddr, pbuf, plen);
        free(pbuf);
    }
    if (o->num_patches > 0U) {
        uint32_t post_min_wr = 0U;
        u64_span_t post_spans[512];
        uint32_t post_n_spans = 0U;
        char post_patch_cmd_sha[65] = "";
        if (!analyze_program_binary(img, img_len, &meta, &post_min_wr, post_spans, 512U, &post_n_spans,
                                 post_patch_cmd_sha, o->ro_poison_en, (uint64_t)o->ro_poison_va, NULL) ||
            strcmp(pre_patch_cmd_sha, post_patch_cmd_sha) != 0) {
            fprintf(stderr, "ERROR: post-patch program command-region integrity mismatch!\n");
            free(img);
            board_lock_release(lock_fd);
            return 1;
        }
    }

    uint8_t *exp_out = NULL;
    size_t exp_len = 0;
    if (o->expected_out_path) {
        if (meta.output_bytes > MAX_IMG_FILE_BYTES ||
            !read_entire_file_bounded(o->expected_out_path, (size_t)meta.output_bytes, &exp_out, &exp_len) ||
            (uint64_t)exp_len != meta.output_bytes) {
            fprintf(stderr, "ERROR: expected-out read/size mismatch\n");
            free(img);
            free(exp_out);
            board_lock_release(lock_fd);
            return 1;
        }
    }

    hw_ctx_t *h = (hw_ctx_t *)calloc(1, sizeof(*h));
    if (!h) { free(img); free(exp_out); board_lock_release(lock_fd); return 1; }
    h->mock = o->mock;
    h->mock_ports = o->mock_ports;
    h->m_first_err_diag = 0U;
    h->mock_override_mmu_ctrl_en = o->mock_inject_mmu_ctrl_en;
    h->mock_override_mmu_ctrl = o->mock_inject_mmu_ctrl;
    h->backend = o->backend;
    h->dma_quiescent = true;
    h->uio_fd = h->mem_fd = h->udma_fd = -1;
    h->m_output_off = meta.output_off;
    h->m_output_bytes = meta.output_bytes;
    h->ro_poison_en = o->ro_poison_en;
    h->m_poison_write_va = matched_poison_va;
    h->m_has_poison_write_va = o->ro_poison_en;

    int exit_rc = 1;
    uint8_t *out_copy = (uint8_t *)malloc((size_t)meta.output_bytes);
    if (!out_copy) goto cleanup;

    if (!hw_open_uio(h, o->uio_path)) {
        fprintf(stderr, "ERROR: failed opening UIO %s\n", o->uio_path);
        goto cleanup;
    }

    /* Enforce full hardware identity & capability contract (magic, ID, INIT_DONE, exact 40b PA, 4|6 & expected ports, 4 ctx, >=256 tbl) */
    uint32_t hw_magic    = hw_reg_read(h, OPENNPU_CORE_REG_MAGIC);
    uint32_t hw_mmu_id   = hw_reg_read(h, OPENNPU_MMU_REG_ID);
    uint32_t hw_mmu_cap  = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
    uint32_t hw_mmu_stat = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
    if (opennpu_hal_verify_identity(&h->hal, o->expected_ports, o->pa_w) != 0) {
        fprintf(stderr,
                "ERROR: NPU/MMU capability validation failed (magic=0x%08x id=0x%08x cap=0x%08x stat=0x%08x expected_ports=%u pa_w=%u)\n",
                hw_magic, hw_mmu_id, hw_mmu_cap, hw_mmu_stat, o->expected_ports, o->pa_w);
        goto cleanup;
    }
    uint32_t hw_n_ports = (hw_mmu_cap >> 28) & 0xFU;
    uint32_t hw_n_ctx   = (hw_mmu_cap >> 24) & 0xFU;
    bool mmu_present = true;

    /* Confirm hardware is completely idle AND fault-free BEFORE allocating or writing DMA memory.
     * In explicit recover-sticky-diag mode, permit ONLY quiescent sticky FIRST_ERR_DIAG (0x098)
     * recovery (STATUS==0x00, MMU_STATUS==0x400, !quarantined) via one verified clean smoke task. */
    uint32_t rec_pre_diag = 0U, rec_pre_done = 0U, rec_pre_tag = 0U;
    if (o->recover_sticky_diag) {
        if (o->mock) {
            h->mock_hw.first_err_diag = o->mock_inject_err_diag;
            h->mock_hw.done_status    = o->mock_inject_done_status;
            if (o->mock_inject_core_status) h->mock_hw.status = o->mock_inject_core_status;
            if (o->mock_inject_mmu_status)  h->mock_hw.mmu_status = o->mock_inject_mmu_status;
        }
        if (opennpu_hal_arm_sticky_diag_recovery_from_csr(&h->hal, &rec_pre_diag, &rec_pre_done, &rec_pre_tag) != 0) {
            fprintf(stderr, "ERROR: recover-sticky-diag refused (hardware is busy, fatal, or MMU-faulted)\n");
            goto cleanup;
        }
    } else if (!hw_verify_idle_and_clean(h, mmu_present)) {
        fprintf(stderr, "ERROR: NPU/MMU is not idle/fault-free before buffer setup; aborting\n");
        goto cleanup;
    }


    uint32_t out_slot_lo = (uint32_t)(meta.output_off >> OPENNPU_SEG_SHIFT);
    uint32_t out_slot_hi = (uint32_t)((meta.output_off + meta.output_bytes - 1ULL) >> OPENNPU_SEG_SHIFT);
    /* Derive RO prefix strictly from verified whole-stage program OP5 DDR write footprints + output extent;
     * enforce exact match (reject BOTH overprotection and underprotection on ordinary dispatches!) */
    uint32_t ro_slots = o->ro_slots_set ? o->ro_slots : min_writable_slot;
    if (ro_slots > num_slots || (!o->ro_poison_en && ro_slots != min_writable_slot)) {
        fprintf(stderr, "ERROR: ro_slots (%u) must equal verified min_writable_slot (%u, out_slot_lo=%u) to prevent over/under-protection\n",
                ro_slots, min_writable_slot, out_slot_lo);
        goto cleanup;
    }
    if (o->ro_poison_en && ((o->ro_poison_va >> OPENNPU_SEG_SHIFT) >= ro_slots)) {
        fprintf(stderr, "ERROR: --ro-poison-va 0x%08x does not target an RO slot (< %u)\n",
                o->ro_poison_va, ro_slots);
        goto cleanup;
    }

    uint32_t confirmed_active_ctx = o->ctx_id;
    if (o->backend == OPENNPU_MEM_BACKEND_DRIVER) {
        if (!mmu_present) {
            fprintf(stderr, "ERROR: MMU not detected for opennpu_mem backend\n");
            goto cleanup;
        }
        uint32_t cap = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
        uint32_t hw_pa_w = (cap >> 16) & 0xFFU;
        if (o->pa_w > hw_pa_w) {
            fprintf(stderr, "ERROR: requested pa_w=%u exceeds hardware CAP pa_w=%u\n", o->pa_w, hw_pa_w);
            goto cleanup;
        }

        if (o->mock) {
            h->m_arena_sz = (size_t)num_slots * (size_t)OPENNPU_SEG_SIZE;
            h->m_arena = (uint8_t *)calloc(1, h->m_arena_sz);
            if (!h->m_arena) goto cleanup;
            memcpy(h->m_arena, img, img_len);
            h->slots.count = num_slots;
            h->slots.pa_w  = o->pa_w;
            for (uint32_t i = 0; i < num_slots; ++i) {
                uint64_t pa = (i < ro_slots || num_slots == 1U)
                                  ? (0x800000000ULL + ((uint64_t)i << OPENNPU_SEG_SHIFT))
                                  : (0x37000000ULL + ((uint64_t)(i - ro_slots) << OPENNPU_SEG_SHIFT));
                h->slots.slots[i].phys_addr = pa;
                h->slots.slots[i].dma_addr  = pa;
                h->slots.slots[i].slot_idx  = i;
                h->slots.slots[i].pool_kind = (pa >= 0x800000000ULL) ? OPENNPU_POOL_HIGH_DDR : OPENNPU_POOL_LOW_CMA;
                h->slots.slots[i].flags     = (i < ro_slots) ? OPENNPU_SLOT_FLAG_RO : 0U;
            }
        } else {
            h->mem_fd = open(o->mem_dev_path, O_RDWR);
            if (h->mem_fd < 0) {
                fprintf(stderr, "ERROR: failed opening %s: %s\n", o->mem_dev_path, strerror(errno));
                goto cleanup;
            }
            struct opennpu_alloc_req areq = {
                .num_slots = num_slots, .ro_slots = ro_slots, .pa_w = o->pa_w, .flags = 0U, .allocated_slots = 0U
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
                bool exp_ro = (i < ro_slots);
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

        if (opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, o->ctx_id, o->pa_w, true) != OPENNPU_RUN_OK) {
            fprintf(stderr, "ERROR: opennpu_program_mmu failed\n");
            goto cleanup;
        }
        /* Confirm final MMU enable + active_ctx by register readback before launch */
        if (!hw_confirm_mmu_active(h, o->ctx_id, &confirmed_active_ctx)) {
            fprintf(stderr, "ERROR: OPENNPU_MMU_REG_CTRL activation readback mismatch (expected ctx=%u, enable=1)\n", o->ctx_id);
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
    if (mmu_present && (hw_reg_read(h, OPENNPU_MMU_REG_STATUS) & OPENNPU_MMU_STAT_FAULT) != 0U) {
        fprintf(stderr, "ERROR: pre-existing sticky MMU fault before dispatch\n");
        goto cleanup;
    }

    /* Optional calibrated 18-rail ZCU102 INA226 power window */
    opennpu_pwr_ctx_t *pctx = NULL;
    bool pwr_started = false;
    bool power_degraded = true;
    uint64_t power_sample_count = 0ULL;
    uint64_t power_missing_samples = 0ULL;
    double power_duration_s = 0.0;
    size_t power_rail_count = 0U;
    double power_w = 0.0, energy_mj = 0.0, gops_per_w = 0.0, tok_per_w = 0.0;
    if (!o->no_power && !o->mock) {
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
        /* Persist DMA uncertainty marker BEFORE issuing CTRL=1 (survives SIGKILL/timeout!) */
        if (use_board_guards && !quarantine_marker_arm(o->quarantine_path, o->image_path, boot_id)) {
            fprintf(stderr, "ERROR: failed arming persistent DMA quarantine marker\n");
            run_ok = false;
            break;
        }
        if (o->mock && !o->recover_sticky_diag) {
            h->mock_inject_en   = (o->mock_inject_done_status != 0U || o->mock_inject_err_diag != 0U);
            h->mock_inject_done = o->mock_inject_done_status;
            h->mock_inject_diag = o->mock_inject_err_diag;
        } else if (o->mock) {
            h->mock_inject_en   = false;
            h->mock_inject_done = 0U;
            h->mock_inject_diag = 0U;
        }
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
        if (use_board_guards && !quarantine_marker_clear(o->quarantine_path)) {
            fprintf(stderr, "ERROR: failed clearing DMA quarantine marker\n");
            run_ok = false;
            break;
        }


        if (mmu_fault_status != 0U) {
            bool ro_wr_fault = ((mmu_fault_status & (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR)) ==
                                (OPENNPU_MMU_STAT_FAULT | OPENNPU_MMU_STAT_FAULT_RO | OPENNPU_MMU_STAT_FAULT_WR));
            bool diag_ok = poison_completion_diag_valid(done_status, first_err_diag);
            if (o->ro_poison_en && clean_done && diag_ok && ro_wr_fault && mmu_fault_va == o->ro_poison_va) {
                if (opennpu_hal_clear_expected_fault(&h->hal, &result) == 0) {
                    ro_poison_caught = true;
                } else {
                    run_ok = false;
                }
                break;
            }
            run_ok = false;
            break;
        }
        /* Strictly enforce BOTH done_status == 0 AND first_err_diag == 0! */
        if (!clean_done || done_status != 0U || first_err_diag != 0U) {
            run_ok = false;
            break;
        }
        if (o->recover_sticky_diag && opennpu_hal_check_clean_idle(&h->hal) != 0) {
            fprintf(stderr, "ERROR: recover-sticky-diag clean smoke did not restore clean idle CSRs\n");
            run_ok = false;
            break;
        }

        uint64_t cyc = result.cycles, fby = result.fetch_bytes;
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
        if (o->dump_out_path) {
            /* Separate fwrite and fclose so stream is always explicitly closed */
            FILE *dfp = fopen(o->dump_out_path, "wb");
            if (!dfp) {
                fprintf(stderr, "ERROR: failed opening --dump-out %s\n", o->dump_out_path);
                run_ok = false;
            } else {
                bool write_ok = (meta.output_bytes == 0ULL) ||
                                (fwrite(out_copy, 1, (size_t)meta.output_bytes, dfp) == (size_t)meta.output_bytes);
                bool close_ok = (fclose(dfp) == 0);
                if (!write_ok || !close_ok) {
                    fprintf(stderr, "ERROR: failed writing/closing --dump-out %s\n", o->dump_out_path);
                    run_ok = false;
                }
            }
        }
        if (has_expected && !o->mock) {
            byte_exact = (memcmp(out_copy, exp_out, (size_t)meta.output_bytes) == 0);
            if (!byte_exact) run_ok = false;
        }
    }
    if (o->ro_poison_en && !ro_poison_caught) {
        run_ok = false;
    }

    double cycles_per_run = (o->repeat > 0U) ? ((double)total_cycles / (double)o->repeat) : 0.0;
    double fetch_bytes_per_run = (o->repeat > 0U) ? ((double)total_fetch / (double)o->repeat) : 0.0;
    if (!isfinite(wall_ms) || !isfinite(power_w) || !isfinite(energy_mj) ||
        !isfinite(gops_per_w) || !isfinite(tok_per_w) || !isfinite(power_duration_s) ||
        !isfinite(cycles_per_run) || !isfinite(fetch_bytes_per_run)) {
        run_ok = false;
        wall_ms = power_w = energy_mj = gops_per_w = tok_per_w = power_duration_s = 0.0;
        cycles_per_run = fetch_bytes_per_run = 0.0;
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
    char jbuf[2560];
    int jn = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"%s\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,\"backend\":\"%s\","
        "\"pa_w\":%u,\"n_ports\":%u,\"expected_ports\":%u,\"n_ctx\":%u,"
        "\"active_ctx\":%u,\"slots\":%u,\"ro_slots\":%u,\"min_writable_slot\":%u,\"repeat\":%u,"
        "\"task_cycles\":%" PRIu64 ",\"total_cycles\":%" PRIu64 ",\"cycles_per_run\":%.3f,"
        "\"fetch_bytes\":%" PRIu64 ",\"fetch_bytes_per_run\":%.3f,\"wall_ms\":%.3f,"
        "\"sha256\":\"%s\",\"byte_exact_match\":%s,"
        "\"mmu_fault_status\":\"0x%08x\",\"mmu_fault_va\":\"0x%08x\",\"done_status\":\"0x%08x\",\"first_err_diag\":\"0x%08x\",\"ro_poison_caught\":%s,"
        "\"pre_diag\":\"0x%08x\",\"pre_done_status\":\"0x%08x\",\"post_diag\":\"0x%08x\",\"post_done_status\":\"0x%08x\",\"quiescent\":%s,"
        "\"weight_sync_calls\":%" PRIu64 ",\"decode_weight_sync_calls\":%" PRIu64 ",\"act_sync_calls\":%" PRIu64 ","
        "\"power_w\":%s,\"energy_mj\":%s,\"gops_per_w\":%s,\"tok_per_w\":%s,"
        "\"power_degraded\":%s,\"power_sample_count\":%" PRIu64 ",\"power_missing_samples\":%" PRIu64 ","
        "\"power_duration_s\":%.6f,\"power_rail_count\":%zu}",
        o->recover_sticky_diag ? "recover-sticky-diag" : "run-task",
        o->mock ? "mock_simulation" : "zcu102_real_silicon",
        o->mock ? "true" : "false",
        run_ok ? "true" : "false",
        (o->backend == OPENNPU_MEM_BACKEND_DRIVER) ? "opennpu_mem" : "udmabuf",
        o->pa_w, hw_n_ports, o->expected_ports, hw_n_ctx,
        confirmed_active_ctx, num_slots, ro_slots, min_writable_slot, o->repeat,
        total_cycles, total_cycles, cycles_per_run,
        total_fetch, fetch_bytes_per_run, wall_ms,
        out_sha,
        (has_expected && !o->mock) ? (byte_exact ? "true" : "false") : "null",
        mmu_fault_status, mmu_fault_va, last_done_status, last_first_err_diag, ro_poison_caught ? "true" : "false",
        rec_pre_diag, rec_pre_done, last_first_err_diag, last_done_status, h->dma_quiescent ? "true" : "false",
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
    board_lock_release(lock_fd);
    return exit_rc;
}

/* =========================================================================
 * Submode 3: selftest-segmmu (Push-Button High-DDR Loopback + RO=1 SLVERR)
 * ========================================================================= */
/* Load image strictly bounded by the ALREADY-ADMITTED meta->image_bytes and remaining aggregate budget
 * without reparsing task.json (rejects oversized files at fstat() BEFORE allocating a single byte!). */
static bool load_admitted_image(
    const char *img_path,
    const task_meta_t *meta,
    size_t max_remaining_budget,
    uint8_t **out_img,
    size_t *out_len
) {
    *out_img = NULL;
    *out_len = 0U;
    if (meta->image_bytes > (uint64_t)max_remaining_budget) {
        fprintf(stderr, "ERROR: declared task.json image_bytes (%" PRIu64 ") exceeds remaining budget (%zu)\n",
                meta->image_bytes, max_remaining_budget);
        return false;
    }
    size_t read_cap = (size_t)meta->image_bytes;
    if (!read_entire_file_bounded(img_path, read_cap, out_img, out_len)) {
        fprintf(stderr, "ERROR: image read failed or file size exceeds declared image_bytes (%" PRIu64 "): %s\n",
                meta->image_bytes, img_path);
        return false;
    }
    if ((uint64_t)(*out_len) != meta->image_bytes) {
        fprintf(stderr, "ERROR: image size mismatch (%zu != %" PRIu64 ")\n", *out_len, meta->image_bytes);
        free(*out_img);
        *out_img = NULL;
        *out_len = 0U;
        return false;
    }
    char got_sha[65];
    opennpu_sha256_hex(*out_img, *out_len, got_sha);
    if (strcmp(got_sha, meta->image_sha256) != 0) {
        fprintf(stderr, "ERROR: image SHA-256 mismatch (%s != %s)\n", got_sha, meta->image_sha256);
        free(*out_img);
        *out_img = NULL;
        *out_len = 0U;
        return false;
    }
    return true;
}

static bool write_arena_range(hw_ctx_t *h, uint64_t va, const uint8_t *src, size_t len) {
    if (h->mock) {
        if (va > h->m_arena_sz || len > h->m_arena_sz - va) return false;
        memcpy(h->m_arena + va, src, len);
        if (getenv("OPENNPU_MOCK_SYNC_TRACE"))
            fprintf(stderr, "mock_dma memcpy %" PRIu64 " %zu\n", va, len);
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

static int cmd_selftest_segmmu(const run_opts_t *o) {
    if (o->backend != OPENNPU_MEM_BACKEND_DRIVER) {
        fprintf(stderr, "ERROR: selftest-segmmu requires --mem-backend opennpu_mem\n");
        return 1;
    }
    if (o->ctx_id != 0U || o->pa_w != OPENNPU_PA_W_ZCU102) {
        fprintf(stderr, "ERROR: selftest-segmmu requires Context 0 (--ctx 0) and --pa-w 40\n");
        return 1;
    }
    if (!o->mock) {
        if (o->mock_inject_err_diag != 0U || o->mock_inject_done_status != 0U ||
            o->mock_inject_core_status != 0U || o->mock_inject_mmu_status != 0U ||
            o->mock_inject_mmu_ctrl_en || o->mock_boot_id != NULL || o->mock_driver_refcnt != 0U ||
            o->meminfo_path != NULL || o->lock_path != NULL || o->quarantine_path != NULL) {
            fprintf(stderr, "ERROR: mock/test override flags are forbidden in real hardware mode\n");
            return 1;
        }
        if (o->expected_ports != 6U) {
            fprintf(stderr, "ERROR: ZCU102 silicon deployment requires --expected-ports 6\n");
            return 1;
        }
    } else {
        if ((o->lock_path != NULL && path_touches_prod_state(o->lock_path)) ||
            (o->quarantine_path != NULL && path_touches_prod_state(o->quarantine_path))) {
            fprintf(stderr, "ERROR: mock mode cannot target production state under %s\n", DEFAULT_STATE_DIR);
            return 1;
        }
    }
    bool use_board_guards = (!o->mock) || (o->lock_path != NULL) || (o->quarantine_path != NULL);
    int lock_fd = -1;
    char st_boot_id[64] = "";
    if (use_board_guards) {
        if (o->mock && (!o->lock_path || !o->quarantine_path)) {
            fprintf(stderr, "ERROR: mock mode board guards require both --lock-file and --quarantine-file outside %s\n",
                    DEFAULT_STATE_DIR);
            return 1;
        }
        lock_fd = board_lock_acquire(o->lock_path);
        if (lock_fd < 0) return 1;
        if (quarantine_marker_blocks_dispatch(o->quarantine_path)) {
            fprintf(stderr, "ERROR: persistent DMA uncertainty marker blocks selftest-segmmu (%s)\n",
                    o->quarantine_path ? o->quarantine_path : DEFAULT_QUARANTINE_PATH);
            board_lock_release(lock_fd);
            return 1;
        }
        if (!read_kernel_boot_id(o->mock, o->mock_boot_id, st_boot_id)) {
            fprintf(stderr, "ERROR: failed reading kernel boot_id for selftest quarantine lifecycle binding\n");
            board_lock_release(lock_fd);
            return 1;
        }
    }
    bool has_p1_files = (o->image_path != NULL || o->task_json_path != NULL);
    if (has_p1_files && (!o->image_path || !o->task_json_path)) {
        fprintf(stderr, "ERROR: selftest-segmmu requires both --image and --task-json together\n");
        board_lock_release(lock_fd);
        return 1;
    }
    if (!o->mock && (!has_p1_files || !o->expected_out_path)) {
        fprintf(stderr, "ERROR: real-silicon selftest-segmmu requires --image, --task-json, and --expected-out\n");
        board_lock_release(lock_fd);
        return 1;
    }
    if (o->mock && o->expected_out_path) {
        fprintf(stderr, "ERROR: --expected-out is only for real silicon; --mock verifies independent MMU-translated XOR-0x5A loopback\n");
        board_lock_release(lock_fd);
        return 1;
    }
    bool has_p2_files = (o->poison_image_path != NULL || o->poison_task_json_path != NULL);
    if (has_p2_files && (!o->poison_image_path || !o->poison_task_json_path)) {
        fprintf(stderr, "ERROR: --poison-image and --poison-task-json must be provided together\n");
        board_lock_release(lock_fd);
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

    /* Parse tiny task JSONs and enforce OS memory watermark BEFORE reading large image/expected-out binaries! */
    if (has_p1_files) {
        if (!parse_task_json(o->task_json_path, &p1_meta)) {
            fprintf(stderr, "ERROR: invalid Phase-1 task.json: %s\n", o->task_json_path);
            goto cleanup;
        }
    } else {
        p1_meta.table_off    = 0x1000ULL;
        p1_meta.pages        = 1ULL;
        p1_meta.task_tag     = 0x5E1FU;
        p1_meta.image_bytes  = OPENNPU_SEG_SIZE + 4096ULL;
        p1_meta.output_off   = OPENNPU_SEG_SIZE;
        p1_meta.output_bytes = 256ULL;
    }
    if (has_p2_files) {
        if (!parse_task_json(o->poison_task_json_path, &p2_meta)) {
            fprintf(stderr, "ERROR: invalid Phase-2 task.json: %s\n", o->poison_task_json_path);
            goto cleanup;
        }
    } else {
        p2_meta = p1_meta;
    }

    uint64_t max_img_bytes = (p2_meta.image_bytes > p1_meta.image_bytes) ? p2_meta.image_bytes : p1_meta.image_bytes;
    uint32_t num_slots = (uint32_t)((max_img_bytes + OPENNPU_SEG_SIZE - 1ULL) / OPENNPU_SEG_SIZE);
    if (num_slots < 2U) num_slots = 2U; /* Require >= 1 High-DDR slot + >= 1 RW slot */
    /* Streaming SHA uses 0 heap bytes; account for exact admitted images + expected_out + work buffers */
    uint64_t pre_peak_user = (has_p1_files ? p1_meta.image_bytes : p1_meta.output_bytes)
                             + (has_p2_files ? p2_meta.image_bytes : 0ULL)
                             + (o->expected_out_path ? p1_meta.output_bytes : 0ULL)
                             + p1_meta.output_bytes * 2ULL
                             + p2_meta.output_bytes;
    if (!check_os_mem_watermark(num_slots, pre_peak_user, o->meminfo_path, o->mock)) {
        goto cleanup;
    }

    uint64_t user_budget_used = 0ULL;
    if (has_p1_files) {
        if (!load_admitted_image(o->image_path, &p1_meta,
                                 (size_t)(MAX_SELFTEST_BUDGET - user_budget_used),
                                 &p1_img, &p1_img_len)) {
            goto cleanup;
        }
        user_budget_used += (uint64_t)p1_img_len;
        if (o->expected_out_path) {
            size_t exp_cap = (size_t)((p1_meta.output_bytes < (MAX_SELFTEST_BUDGET - user_budget_used))
                                      ? p1_meta.output_bytes
                                      : (MAX_SELFTEST_BUDGET - user_budget_used));
            if (!read_entire_file_bounded(o->expected_out_path, exp_cap, &exp_out, &exp_len) ||
                (uint64_t)exp_len != p1_meta.output_bytes) {
                fprintf(stderr, "ERROR: expected-out read/size mismatch or budget exceeded\n");
                goto cleanup;
            }
            user_budget_used += (uint64_t)exp_len;
        }
    } else {
        synth_golden = (uint8_t *)malloc((size_t)p1_meta.output_bytes);
        if (!synth_golden) goto cleanup;
        user_budget_used += p1_meta.output_bytes;
        for (size_t i = 0; i < (size_t)p1_meta.output_bytes; ++i) {
            synth_golden[i] = (uint8_t)((i * 37U + 0x5AU) & 0xFFU);
        }
    }

    if (has_p2_files) {
        if (!load_admitted_image(o->poison_image_path, &p2_meta,
                                 (size_t)(MAX_SELFTEST_BUDGET - user_budget_used),
                                 &p2_img, &p2_img_len)) {
            goto cleanup;
        }
        user_budget_used += (uint64_t)p2_img_len;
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

    uint32_t p1_out_slot_lo = (uint32_t)(p1_meta.output_off >> OPENNPU_SEG_SHIFT);
    uint32_t p1_out_slot_hi = (uint32_t)((p1_meta.output_off + p1_meta.output_bytes - 1ULL) >> OPENNPU_SEG_SHIFT);
    uint32_t p1_min_wr_slot = p1_out_slot_lo;
    uint64_t p2_matched_poison_va = 0ULL;
    bool p2_has_verified_op5_target = false;
    uint64_t expected_poison_va64 = o->ro_poison_en ? (uint64_t)o->ro_poison_va : p2_meta.output_off;
    if (expected_poison_va64 > 0xFFFFFFFFULL ||
        (expected_poison_va64 >> OPENNPU_SEG_SHIFT) >= num_slots ||
        expected_poison_va64 < p2_meta.output_off ||
        expected_poison_va64 >= p2_meta.output_off + p2_meta.output_bytes) {
        fprintf(stderr, "ERROR: selftest poison VA 0x%" PRIx64 " outside Phase-2 output extent\n", expected_poison_va64);
        goto cleanup;
    }
    uint32_t expected_poison_va = (uint32_t)expected_poison_va64;

    if (has_p1_files) {
        u64_span_t p1_spans[512];
        uint32_t p1_n_spans = 0U;
        char p1_cmd_sha[65] = "";
        bool check_p1_as_p2 = !has_p2_files;
        if (!analyze_program_binary(p1_img, p1_img_len, &p1_meta, &p1_min_wr_slot, p1_spans, 512U, &p1_n_spans,
                                 p1_cmd_sha, check_p1_as_p2, expected_poison_va64, &p2_matched_poison_va)) {
            fprintf(stderr, "ERROR: selftest Phase-1 program binary write-footprint verification failed\n");
            goto cleanup;
        }
        if (check_p1_as_p2) p2_has_verified_op5_target = true;
    }
    /* Structurally verify explicit Phase-2 poison program binary AND confirm expected_poison_va
     * belongs to an actual decoded OP5 store BEFORE dispatch! */
    if (has_p2_files) {
        uint32_t p2_min_wr_slot = 0U;
        u64_span_t p2_spans[512];
        uint32_t p2_n_spans = 0U;
        char p2_cmd_sha[65] = "";
        if (!analyze_program_binary(p2_img, p2_img_len, &p2_meta, &p2_min_wr_slot, p2_spans, 512U, &p2_n_spans,
                                 p2_cmd_sha, true, expected_poison_va64, &p2_matched_poison_va)) {
            fprintf(stderr, "ERROR: selftest Phase-2 poison program binary verification failed\n");
            goto cleanup;
        }
        p2_has_verified_op5_target = true;
    }
    uint32_t p1_ro_slots = o->ro_slots_set ? o->ro_slots : p1_min_wr_slot;
    if (p1_ro_slots >= num_slots || p1_ro_slots != p1_min_wr_slot) {
        fprintf(stderr, "ERROR: selftest Phase-1 ro_slots (%u) must equal verified min_writable_slot (%u, num_slots=%u)\n",
                p1_ro_slots, p1_min_wr_slot, num_slots);
        goto cleanup;
    }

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
    h->m_first_err_diag = 0U;
    h->mock_override_mmu_ctrl_en = o->mock_inject_mmu_ctrl_en;
    h->mock_override_mmu_ctrl = o->mock_inject_mmu_ctrl;
    h->backend = OPENNPU_MEM_BACKEND_DRIVER;
    h->m_output_off = p1_meta.output_off;
    h->m_output_bytes = p1_meta.output_bytes;
    h->m_poison_write_va = p2_matched_poison_va;
    h->m_has_poison_write_va = p2_has_verified_op5_target;
    h->selftest_loopback = o->mock;

    if (!hw_open_uio(h, o->uio_path)) {
        fprintf(stderr, "ERROR: failed opening UIO %s\n", o->uio_path);
        goto cleanup;
    }
    /* Reuse complete capability validator in selftest-segmmu */
    uint32_t st_cap   = hw_reg_read(h, OPENNPU_MMU_REG_CAP);
    uint32_t st_stat  = hw_reg_read(h, OPENNPU_MMU_REG_STATUS);
    if (opennpu_hal_verify_identity(&h->hal, o->expected_ports, o->pa_w) != 0) {
        fprintf(stderr, "ERROR: selftest NPU/MMU capability check failed (cap=0x%08x stat=0x%08x expected_ports=%u pa_w=%u)\n",
                st_cap, st_stat, o->expected_ports, o->pa_w);
        goto cleanup;
    }
    if (!hw_verify_idle_and_clean(h, true)) {
        fprintf(stderr, "ERROR: NPU/MMU not idle/fault-free before selftest\n");
        goto cleanup;
    }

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
        bool exp_ro = (i < p1_ro_slots);
        /* Enforce exact per-slot RO classification correspondence across EVERY returned slot */
        if (h->slots.slots[i].slot_idx != i || is_ro != exp_ro ||
            (pa & OPENNPU_SEG_MASK) != 0ULL || pa >= (1ULL << o->pa_w)) {
            fprintf(stderr, "ERROR: selftest slot %u failed RO/alignment/PA_W=%u validation\n", i, o->pa_w);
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

    uint32_t st_confirmed_ctx = 0U;
    if (opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, 0U, o->pa_w, true) != OPENNPU_RUN_OK ||
        !hw_confirm_mmu_active(h, 0U, &st_confirmed_ctx)) {
        fprintf(stderr, "ERROR: Phase-1 opennpu_program_mmu(ctx=0) or CTRL readback confirmation failed\n");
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
    bool p1_marker_ok = true;
    bool p2_marker_ok = true;
    uint64_t p1_cycles = 0ULL;
    uint32_t p1_done_status = 0U;
    uint32_t p2_done_status = 0U;
    uint32_t p2_first_err_diag = 0U;
    uint32_t p2_diag_after_ack = UINT32_MAX;
    uint32_t p2_diag_after_fault_clear = UINT32_MAX;
    char p1_sha[65] = "";

    if (clk_ok && p1_meta.table_off <= 0xFFFFFFFFULL) {
        uint32_t tag = (uint32_t)(p1_meta.task_tag & 0xFFFFU);
        bool q_ok = (!use_board_guards) || quarantine_marker_arm(o->quarantine_path, o->image_path ? o->image_path : "selftest-p1", st_boot_id);
        opennpu_hal_result_t r1 = {0};
        if (q_ok && hw_dispatch(h, (uint32_t)p1_meta.table_off, (uint32_t)p1_meta.pages, tag, false, &r1)) {
            p1_done_status = r1.done_status;
            if (h->dma_quiescent && use_board_guards && !quarantine_marker_clear(o->quarantine_path)) {
                fprintf(stderr, "ERROR: Phase-1 DMA quiescent & ended, but quarantine marker removal failed\n");
                p1_marker_ok = false;
            }
            if (p1_marker_ok) {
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
        bool p2_prog_ok = snap_ok && ro_enc_ok &&
                          (opennpu_hal_program_mmu_ctx(&h->hal, ro_tbl, 0U, o->pa_w, true) == OPENNPU_RUN_OK) &&
                          hw_confirm_mmu_active(h, 0U, &st_confirmed_ctx);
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
            h->m_output_off = p2_meta.output_off;
            if (o->mock) {
                h->mock_inject_en   = (o->mock_inject_done_status != 0U || o->mock_inject_err_diag != 0U);
                h->mock_inject_done = o->mock_inject_done_status;
                h->mock_inject_diag = o->mock_inject_err_diag;
            }
            uint32_t tag = (uint32_t)(p2_meta.task_tag & 0xFFFFU);
            bool p2_q_ok = (!use_board_guards) || quarantine_marker_arm(o->quarantine_path, o->poison_image_path ? o->poison_image_path : "selftest-p2", st_boot_id);
            opennpu_hal_result_t r2 = {0};
            if (p2_q_ok && hw_dispatch(h, (uint32_t)p2_meta.table_off, (uint32_t)p2_meta.pages, tag, true, &r2)) {
                p2_done_status = r2.done_status;
                p2_first_err_diag = r2.first_err_diag;
                mmu_fault_status = r2.mmu_fault_status;
                mmu_fault_va = r2.mmu_fault_va;
                if (h->dma_quiescent && use_board_guards && !quarantine_marker_clear(o->quarantine_path)) {
                    fprintf(stderr, "ERROR: Phase-2 DMA quiescent & ended, but quarantine marker removal failed\n");
                    p2_marker_ok = false;
                }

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

    /* Phase 3 (H1 P0 closure): Bounded clean recovery dispatch under the same device ownership!
     * RTL clears 0x098 FIRST_ERR_DIAG only on reset or the next accepted CTRL=START (not on ACK / FAULT_CLR).
     * Re-run Phase-1 clean task after RW restoration to clear 0x098, verify 0x00C==0, 0x098==0, MMU_FAULT==0,
     * byte-exact output, and confirm hw_verify_idle_and_clean() returns true for independent normal starts! */
    bool p3_recovery_passed = false;
    bool p3_marker_ok = true;
    uint32_t p3_done_status = 0xFFFFFFFFU;
    uint32_t p3_first_err_diag = 0xFFFFFFFFU;
    char p3_sha[65] = "";
    bool post_selftest_clean_entry_ready = false;

    if (loopback_passed && ro_fault_caught && ro_fault_cleared && p1_marker_ok && p2_marker_ok &&
        h->dma_quiescent &&
        hw_verify_idle(h, true) && (hw_reg_read(h, OPENNPU_MMU_REG_STATUS) & OPENNPU_MMU_STAT_FAULT) == 0U) {
        bool p3_prep_ok = true;
        for (uint32_t i = 0; i < num_slots; ++i) {
            if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                p3_prep_ok = false;
                break;
            }
        }
        if (p3_prep_ok) {
            if (has_p1_files) {
                p3_prep_ok = write_arena_range(h, 0ULL, p1_img, p1_img_len);
            } else {
                p3_prep_ok = write_arena_range(h, 0ULL, synth_golden, (size_t)p1_meta.output_bytes);
            }
        }
        if (p3_prep_ok) {
            p3_prep_ok = write_arena_range(h, p1_meta.output_off, poison_pat, (size_t)p1_meta.output_bytes);
        }
        for (uint32_t i = 0; p3_prep_ok && i < num_slots; ++i) {
            if (hw_sync_slot(h, i, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                p3_prep_ok = false;
            }
        }
        if (p3_prep_ok &&
            opennpu_hal_program_mmu_ctx(&h->hal, &h->slots, 0U, o->pa_w, true) == OPENNPU_RUN_OK &&
            hw_confirm_mmu_active(h, 0U, &st_confirmed_ctx)) {
            h->ro_poison_en      = false;
            h->mock_inject_en    = false;
            h->selftest_loopback = o->mock;
            h->m_output_off      = p1_meta.output_off;
            h->m_output_bytes    = p1_meta.output_bytes;
            uint32_t p3_tag = (uint32_t)(p1_meta.task_tag & 0xFFFFU);
            bool p3_q_ok = (!use_board_guards) || quarantine_marker_arm(o->quarantine_path, o->image_path ? o->image_path : "selftest-p3-recovery", st_boot_id);
            opennpu_hal_result_t r3 = {0};
            if (p3_q_ok && hw_dispatch(h, (uint32_t)p1_meta.table_off, (uint32_t)p1_meta.pages, p3_tag, false, &r3)) {
                p3_done_status = r3.done_status;
                p3_first_err_diag = r3.first_err_diag;
                if (h->dma_quiescent && use_board_guards && !quarantine_marker_clear(o->quarantine_path)) {
                    fprintf(stderr, "ERROR: Phase-3 recovery DMA quiescent & ended, but quarantine marker removal failed\n");
                    p3_marker_ok = false;
                }
                if (p3_marker_ok) {
                    bool sync_ok = true;
                    for (uint32_t s = p1_out_slot_lo; s <= p1_out_slot_hi; ++s) {
                        if (hw_sync_slot(h, s, OPENNPU_SYNC_TO_CPU, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                            sync_ok = false;
                            break;
                        }
                    }
                    if (sync_ok && read_arena_range(h, p1_meta.output_off, out_copy, (size_t)p1_meta.output_bytes)) {
                        opennpu_sha256_hex(out_copy, (size_t)p1_meta.output_bytes, p3_sha);
                        bool out_ok = (strcmp(p3_sha, p1_sha) == 0);
                        if (out_ok && !o->mock && exp_out) {
                            out_ok = (memcmp(out_copy, exp_out, (size_t)p1_meta.output_bytes) == 0);
                        }
                        post_selftest_clean_entry_ready = hw_verify_idle_and_clean(h, true);
                        p3_recovery_passed = out_ok && post_selftest_clean_entry_ready;
                    }
                }
            }
        }
    }

    double wall_ms = 0.0;
    if (clk_ok && clock_gettime(CLOCK_MONOTONIC, &t1) == 0) {
        wall_ms = ts_ms_diff_local(&t0, &t1);
    } else {
        loopback_passed = false;
    }

    bool all_passed = loopback_passed && ro_fault_caught && ro_fault_cleared &&
                      p3_recovery_passed && post_selftest_clean_entry_ready &&
                      h->dma_quiescent && p1_marker_ok && p2_marker_ok && p3_marker_ok;

    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (c_loc == (locale_t)0) goto cleanup;
    locale_t prev_loc = uselocale(c_loc);
    if (prev_loc == (locale_t)0) { freelocale(c_loc); goto cleanup; }

    char jbuf[2048];
    int jn = snprintf(
        jbuf, sizeof(jbuf),
        "{\"mode\":\"selftest-segmmu\",\"provenance\":\"%s\",\"mock\":%s,\"passed\":%s,"
        "\"pa_w\":%u,\"active_ctx\":%u,\"slots\":%u,\"high_ddr_slots\":%u,\"rw_slots\":%u,"
        "\"high_ddr_pa0\":\"0x%" PRIx64 "\",\"rw_pa0\":\"0x%" PRIx64 "\","
        "\"loopback_passed\":%s,\"loopback_byte_exact\":%s,\"loopback_sha256\":\"%s\","
        "\"ro_fault_caught\":%s,\"ro_fault_cleared\":%s,"
        "\"p2_diag_after_ack\":\"0x%08x\",\"p2_diag_after_fault_clear\":\"0x%08x\","
        "\"p3_recovery_passed\":%s,\"p3_done_status\":\"0x%08x\",\"p3_first_err_diag\":\"0x%08x\","
        "\"p3_sha256\":\"%s\",\"post_selftest_clean_entry_ready\":%s,"
        "\"mmu_fault_status\":\"0x%08x\",\"mmu_fault_va\":\"0x%08x\",\"expected_poison_va\":\"0x%08x\","
        "\"done_status\":\"0x%08x\",\"p2_done_status\":\"0x%08x\",\"p2_first_err_diag\":\"0x%08x\","
        "\"task_cycles\":%" PRIu64 ",\"wall_ms\":%.3f}",
        o->mock ? "mock_simulation" : "zcu102_real_silicon",
        o->mock ? "true" : "false",
        all_passed ? "true" : "false",
        o->pa_w, st_confirmed_ctx, num_slots, high_ddr_slots, rw_slots,
        high_ddr_pa0, rw_pa0,
        loopback_passed ? "true" : "false",
        loopback_byte_exact ? "true" : "false",
        p1_sha,
        ro_fault_caught ? "true" : "false",
        ro_fault_cleared ? "true" : "false",
        p2_diag_after_ack, p2_diag_after_fault_clear,
        p3_recovery_passed ? "true" : "false",
        p3_done_status, p3_first_err_diag,
        p3_sha,
        post_selftest_clean_entry_ready ? "true" : "false",
        mmu_fault_status, mmu_fault_va, expected_poison_va,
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
    board_lock_release(lock_fd);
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

#include "resident.inc"

static void print_usage(void) {
    fprintf(stderr,"  serve-resident | run-chain --plan FILE --json-out FILE"
            " [--max-resident-mb 1800] [--ports 6] [--freq-mhz 139.986] [--power|--no-power] [--mock]\n");
    fprintf(stderr,
        "Usage (ZCU102 6-port / 40-bit PA / opennpu_mem only):\n"
        "  opennpu-chain verify-mmu-id [--uio auto|/dev/uioN] [--expected-ports 6] [--pa-w 40]\n"
        "      [--mock [--mock-ports 4|6]] [--json-out FILE]\n"
        "  opennpu-chain recover-quarantine --phase verify-quiescent|finalize [--uio auto|/dev/uioN] [--expected-ports 6] [--pa-w 40]\n"
        "      [--mock --lock-file P --quarantine-file P [--mock-boot-id ID] [--mock-ports 4|6]] [--json-out FILE]\n"
        "  opennpu-chain recover-sticky-diag --image BIN --task-json JSON [--expected-task-sha256 SHA256]\n"
        "      [--uio auto|/dev/uioN] [--mem-dev /dev/opennpu_mem] [--expected-ports 6] [--pa-w 40] [--json-out FILE]\n"
        "  opennpu-chain selftest-segmmu --image BIN --task-json JSON --expected-out BIN\n"
        "      [--poison-image BIN --poison-task-json JSON] [--ro-poison-va HEX]\n"
        "      [--uio auto|/dev/uioN] [--mem-dev /dev/opennpu_mem] [--expected-ports 6] [--pa-w 40] [--json-out FILE]\n"
        "  opennpu-chain selftest-segmmu --mock [--image BIN --task-json JSON]\n"
        "      [--poison-image BIN --poison-task-json JSON] [--ro-poison-va HEX]\n"
        "      [--mock-ports 4|6] [--lock-file P] [--quarantine-file P] [--meminfo-file P] [--json-out FILE]\n"
        "  opennpu-chain run-task --image BIN --task-json JSON [--expected-out BIN]\n"
        "      [--patch-in ADDR:FILE ...] [--dump-out FILE]\n"
        "      [--repeat N] [--ro-slots K] [--ro-poison-va HEX] [--ctx 0..3] [--pa-w 40]\n"
        "      [--mem-backend opennpu_mem] [--mem-dev /dev/opennpu_mem] [--expected-ports 6]\n"
        "      [--uio auto|/dev/uioN] [--ina226-root /sys/class/hwmon] [--no-power]\n"
        "      [--total-gops F] [--tokens N]\n"
        "      [--mock [--mock-ports 4|6] [--mock-inject-err-diag HEX] [--lock-file P] [--quarantine-file P] [--meminfo-file P]]\n"
        "      [--json-out FILE]\n");
}

int main(int argc, char **argv) {
    if (!opennpu_state_path(DEFAULT_QUARANTINE_PATH, "markers/dma_uncertain.marker")) return 1;
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const char *subcmd = argv[1];
    run_opts_t o;
    memset(&o, 0, sizeof(o));
    o.uio_path          = "auto";
    o.mem_dev_path      = "/dev/opennpu_mem";
    o.udmabuf_path      = "/dev/udmabuf0";
    o.udmabuf_phys_file = "/sys/class/u-dma-buf/udmabuf0/phys_addr";
    o.udmabuf_size_file = "/sys/class/u-dma-buf/udmabuf0/size";
    o.ina226_root       = "/sys/class/hwmon";
    o.backend           = OPENNPU_MEM_BACKEND_DRIVER;
    o.pa_w              = OPENNPU_PA_W_ZCU102;
    o.expected_ports    = 6U;
    o.mock_ports        = 6U;
    o.repeat            = 1U;
    const char *plan=NULL;
    uint32_t max_mb=1800;
    double mhz=139.986;
    bool serving=!strcmp(subcmd,"serve-resident"), native=!strcmp(subcmd,"run-chain");
    if (serving || native) o.no_power=true;

    for (int i = 2; i < argc; ++i) {
        const char *val = NULL;
        if (!strcmp(argv[i],"--plan") && native) {
            if (!(plan=take_val(argc,argv,&i))) return 2;
        } else if (!strcmp(argv[i],"--freq-mhz")) {
            if (!(val=take_val(argc,argv,&i)) || !parse_double_arg(val,&mhz)) return 2;
        } else if (!strcmp(argv[i],"--max-resident-mb")) {
            if (!(val=take_val(argc,argv,&i)) || !parse_u32_arg(val,&max_mb,10)) return 2;
        } else if (!strcmp(argv[i],"--ports")) {
            if (!(val=take_val(argc,argv,&i)) || !parse_u32_arg(val,&o.expected_ports,10)) return 2;
            o.mock_ports=o.expected_ports;
        } else if (!strcmp(argv[i],"--power")) {
            o.no_power=false;
        } else if (strcmp(argv[i], "--mock") == 0) {
            o.mock = true;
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
        } else if (strcmp(argv[i], "--dump-out") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.dump_out_path = val;
        } else if (strcmp(argv[i], "--patch-in") == 0) {
            if (!(val = take_val(argc, argv, &i)) || o.num_patches >= MAX_PATCH_INPUTS) return 2;
            const char *colon = strchr(val, ':');
            if (!colon || colon == val || colon[1] == '\0') return 2;
            char abuf[64];
            size_t alen = (size_t)(colon - val);
            if (alen >= sizeof(abuf)) return 2;
            memcpy(abuf, val, alen);
            abuf[alen] = '\0';
            uint64_t paddr = 0ULL;
            int base = (alen > 2U && abuf[0] == '0' && (abuf[1] == 'x' || abuf[1] == 'X')) ? 16 : 10;
            if (!parse_u64_strict(abuf, &paddr, base)) return 2;
            o.patches[o.num_patches].addr = paddr;
            o.patches[o.num_patches].file_path = colon + 1;
            o.num_patches++;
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
            o.ctx_id_set = true;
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
        } else if (strcmp(argv[i], "--expected-ports") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.expected_ports, 10) ||
                (o.expected_ports != 4U && o.expected_ports != 6U)) return 2;
        } else if (strcmp(argv[i], "--mock-ports") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_ports, 10) ||
                (o.mock_ports != 4U && o.mock_ports != 6U)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-err-diag") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_inject_err_diag, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-done-status") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_inject_done_status, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-core-status") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_inject_core_status, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-mmu-status") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_inject_mmu_status, 16)) return 2;
        } else if (strcmp(argv[i], "--mock-inject-mmu-ctrl") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_inject_mmu_ctrl, 16)) return 2;
            o.mock_inject_mmu_ctrl_en = true;
        } else if (strcmp(argv[i], "--phase") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.recover_phase = val;
        } else if (strcmp(argv[i], "--mock-boot-id") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.mock_boot_id = val;
        } else if (strcmp(argv[i], "--mock-driver-refcnt") == 0) {
            if (!(val = take_val(argc, argv, &i)) || !parse_u32_arg(val, &o.mock_driver_refcnt, 10)) return 2;
        } else if (strcmp(argv[i], "--expected-task-sha256") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.expected_task_sha256 = val;
        } else if (strcmp(argv[i], "--lock-file") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.lock_path = val;
        } else if (strcmp(argv[i], "--quarantine-file") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.quarantine_path = val;
        } else if (strcmp(argv[i], "--meminfo-file") == 0) {
            if (!(val = take_val(argc, argv, &i))) return 2;
            o.meminfo_path = val;
        } else {
            fprintf(stderr, "ERROR: unknown/incomplete option: %s\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    if (native && !plan) return 2;
    if (native || serving) return resident_cli(&o,plan,mhz,max_mb);

    if (strcmp(subcmd, "verify-mmu-id") == 0) {
        int lifecycle = o.mock ? -1 : opennpu_lifecycle_acquire(NULL, false);
        if (!o.mock && lifecycle < 0) return 1;
        int rc = cmd_verify_mmu_id(&o);
        board_lock_release(lifecycle);
        return rc;
    }
    if (strcmp(subcmd, "recover-quarantine") == 0) {
        return cmd_recover_quarantine(&o);
    }
    if (strcmp(subcmd, "recover-sticky-diag") == 0) {
        if (o.num_patches > 0U || o.ro_poison_en) return 2;
        if (!o.mock && (!o.expected_task_sha256 || !is_valid_sha256_hex(o.expected_task_sha256))) {
            fprintf(stderr, "ERROR: real-hardware recover-sticky-diag requires --expected-task-sha256\n");
            return 2;
        }
        o.recover_sticky_diag = true;
        o.no_power = true;
        o.repeat = 1U;
        return cmd_run_task(&o);
    }
    if (strcmp(subcmd, "selftest-segmmu") == 0 || strcmp(subcmd, "--selftest-segmmu") == 0) {
        return cmd_selftest_segmmu(&o);
    }
    if (strcmp(subcmd, "run-task") == 0) {
        return cmd_run_task(&o);
    }
    print_usage();
    return 2;
}
