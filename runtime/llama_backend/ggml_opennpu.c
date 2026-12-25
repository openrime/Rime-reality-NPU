#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "ggml_opennpu.h"
#include "opennpu_gguf_q4_repack.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

/* =========================================================================
 * Constants & Platform Helpers
 * ========================================================================= */
#define OPENNPU_TENSOR_ALIGN     64U
#include "opennpu_hal.h"
#include "opennpu_lifecycle.h"
#define OPENNPU_UDMABUF_MAX      0x23000000ULL /* 560 MiB legacy CMA ceiling */
#define OPENNPU_LOW_DDR_LIMIT    0x80000000ULL /* 2 GiB ZCU102 DDR_LOW */
#define OPENNPU_HIGH_DDR_BASE    0x800000000ULL/* 32 GiB ZCU102 DDR_HIGH (40-bit PA) */
#define OPENNPU_LOW_CMA_BASE     0x37000000ULL /* 16 MiB-aligned Low CMA pool (16 slots: 0x37..0x46) */
#define OPENNPU_LOW_PAGE_BASE    0x20000000ULL /* 16 MiB-aligned Low Page pool (22 slots: 0x20..0x35) */
#define OPENNPU_MOCK_LOW_CMA_SLOTS  16U
#define OPENNPU_MOCK_LOW_PAGE_SLOTS 22U        /* 0x20..0x35 strictly below 0x37000000 */
#define OPENNPU_PAGE_DESC_BYTES  128ULL        /* page descriptor stride */
#define OPENNPU_DEFAULT_FREQ_MHZ 139.986        /* ZCU102 core_clk */
#define OPENNPU_DEV_TOTAL_MEM    (2400ULL * 1024ULL * 1024ULL) /* ~2.4 GiB 3-pool usable */
#define OPENNPU_MAX_JSON_BYTES   (1024U * 1024U)
#define OPENNPU_MAX_JSON_KEYS    128U
#define OPENNPU_MAX_FIXTURE_BYTES (512ULL * 1024ULL * 1024ULL)
#define OPENNPU_PATH_MAX_LEN     256U

_Static_assert(GGML_BACKEND_API_VERSION == 3, "OpenNPU requires ggml backend ABI v3");
_Static_assert(sizeof(ggml_guid) == 16U, "ggml_guid must be 16 bytes");


static bool checked_mul_sz(size_t a, size_t b, size_t *out) {
    if (!out) return false;
    if (a == 0U || b == 0U) {
        *out = 0U;
        return true;
    }
    if (a > SIZE_MAX / b) return false;
    *out = a * b;
    return true;
}

static bool checked_add_sz(size_t a, size_t b, size_t *out) {
    if (!out) return false;
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static bool align_up_sz(size_t v, size_t align, size_t *out) {
    if (!out || align == 0U || (align & (align - 1U)) != 0U) return false;
    size_t mask = align - 1U;
    if (v > SIZE_MAX - mask) return false;
    *out = (v + mask) & ~mask;
    return true;
}

static bool tensor_nbytes_checked(const struct ggml_tensor *t, size_t *out) {
    if (!t || !out) return false;
    int64_t blck = ggml_blck_size(t->type);
    size_t  tsz  = ggml_type_size(t->type);
    if (blck <= 0 || tsz == 0U) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0) return false;
    }
    if ((t->ne[0] % blck) != 0) return false;
    size_t acc = 0U;
    if (!checked_mul_sz((size_t)(t->ne[0] / blck), tsz, &acc)) return false;
    if (!checked_mul_sz(acc, (size_t)t->ne[1], &acc)) return false;
    if (!checked_mul_sz(acc, (size_t)t->ne[2], &acc)) return false;
    if (!checked_mul_sz(acc, (size_t)t->ne[3], &acc)) return false;
    *out = acc;
    return true;
}

static bool tensor_storage_extent_checked(const struct ggml_tensor *t, size_t *out) {
    size_t dense = 0U;
    if (!tensor_nbytes_checked(t, &dense)) return false;
    /* Account for stride-dependent storage extents per active dimension (even if higher nb[] is 0) */
    size_t extent = dense;
    int64_t blck = ggml_blck_size(t->type);
    size_t  tsz  = ggml_type_size(t->type);
    if (t->nb[0] != 0U && t->nb[0] < tsz) {
        return false;
    }
    if (t->nb[0] >= tsz) {
        size_t span = tsz;
        size_t n0_blk = (size_t)(t->ne[0] / blck);
        size_t s0 = 0U, s1 = 0U, s2 = 0U, s3 = 0U;
        if (!checked_mul_sz(n0_blk - 1U, t->nb[0], &s0) || !checked_add_sz(span, s0, &span)) {
            return false;
        }
        if (t->ne[1] > 1) {
            if (t->nb[1] == 0U ||
                !checked_mul_sz((size_t)(t->ne[1] - 1), t->nb[1], &s1) ||
                !checked_add_sz(span, s1, &span)) {
                return false;
            }
        }
        if (t->ne[2] > 1) {
            if (t->nb[2] == 0U ||
                !checked_mul_sz((size_t)(t->ne[2] - 1), t->nb[2], &s2) ||
                !checked_add_sz(span, s2, &span)) {
                return false;
            }
        }
        if (t->ne[3] > 1) {
            if (t->nb[3] == 0U ||
                !checked_mul_sz((size_t)(t->ne[3] - 1), t->nb[3], &s3) ||
                !checked_add_sz(span, s3, &span)) {
                return false;
            }
        }
        if (span > extent) extent = span;
    }
    *out = extent;
    return true;
}

static bool tensor_is_contiguous_strict(const struct ggml_tensor *t) {
    if (!t) return false;
    int64_t blck = ggml_blck_size(t->type);
    size_t  tsz  = ggml_type_size(t->type);
    if (blck <= 0 || tsz == 0U) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0) return false;
    }
    if ((t->ne[0] % blck) != 0) return false;
    if (t->nb[0] != tsz) return false;
    size_t r1 = 0U, r2 = 0U, r3 = 0U, total = 0U;
    if (!checked_mul_sz((size_t)(t->ne[0] / blck), tsz, &r1)) return false;
    if (t->nb[1] != r1) return false;
    if (!checked_mul_sz(r1, (size_t)t->ne[1], &r2)) return false;
    if (t->nb[2] != r2) return false;
    if (!checked_mul_sz(r2, (size_t)t->ne[2], &r3)) return false;
    if (t->nb[3] != r3) return false;
    return checked_mul_sz(r3, (size_t)t->ne[3], &total);
}

static float read_op_param_f32(const struct ggml_tensor *t, int idx) {
    float f = 0.0f;
    if (t && idx >= 0 && idx < (int)(GGML_MAX_OP_PARAMS / sizeof(int32_t))) {
        memcpy(&f, &t->op_params[idx], sizeof(f));
    }
    return f;
}

/* Exact IEEE-754 RNE BF16 -> FP16 (used when reading back repacked Q4_0 weights via get_tensor) */
static uint16_t bf16_to_fp16_rne(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    uint32_t sign = (u >> 31) & 1U;
    uint32_t exp  = (u >> 23) & 0xFFU;
    uint32_t mant = u & 0x7FFFFFU; /* Only top 7 bits can be non-zero */

    if (exp == 0xFFU) {
        if (mant != 0U) {
            return (uint16_t)((sign << 15) | 0x7E00U | ((mant >> 13) & 0x3FFU));
        }
        return (uint16_t)((sign << 15) | 0x7C00U);
    }
    if (exp == 0U) {
        return (uint16_t)(sign << 15);
    }
    int unb = (int)exp - 127;
    if (unb > 15) {
        return (uint16_t)((sign << 15) | 0x7C00U); /* Inf */
    }
    if (unb >= -14) {
        uint32_t h_exp = (uint32_t)(unb + 15);
        uint32_t h_mant = mant >> 13; /* Exact: BF16 has 7 mant bits, FP16 has 10 */
        return (uint16_t)((sign << 15) | (h_exp << 10) | h_mant);
    }
    if (unb >= -24) {
        /* Subnormal FP16 with exact RNE rounding */
        uint32_t sig = 0x80U | (mant >> 16); /* 8-bit significand (1.xxxxxxx) */
        int lshift = 17 + unb; /* -7 .. +3 */
        uint32_t h_mant = 0U;
        if (lshift >= 0) {
            h_mant = sig << (unsigned)lshift;
        } else {
            unsigned rshift = (unsigned)(-lshift); /* 1..7 */
            uint32_t q = sig >> rshift;
            uint32_t rem = sig & ((1U << rshift) - 1U);
            uint32_t half = 1U << (rshift - 1U);
            if (rem > half || (rem == half && (q & 1U) != 0U)) {
                q += 1U;
            }
            h_mant = q;
        }
        if (h_mant >= 0x400U) {
            return (uint16_t)((sign << 15) | (1U << 10));
        }
        return (uint16_t)((sign << 15) | h_mant);
    }
    if (unb == -25) {
        /* Halfway to smallest FP16 subnormal (2^-24): exact tie (mant==0) rounds to even (0),
         * any nonzero mantissa (> 2^-25) rounds up to 0x0001. */
        if (mant != 0U) {
            return (uint16_t)((sign << 15) | 1U);
        }
    }
    return (uint16_t)(sign << 15);
}

/* Inverse repack: OpenNPU W4-g32 -> GGUF Q4_0 (exact 4-bit nibble involution + BF16->FP16 scale) */
static int unpack_w4_g32_to_q4_0(
    const uint8_t *src_w4,
    size_t         src_bytes,
    size_t         n_rows,
    size_t         k_cols,
    uint8_t       *dst_q4,
    size_t         dst_bytes
) {
    if (!src_w4 || !dst_q4) return OPENNPU_REPACK_ERR_NULL;
    size_t req_w4 = 0U, req_q4 = 0U;
    int rc = opennpu_w4_g32_bytes(n_rows, k_cols, &req_w4);
    if (rc != OPENNPU_REPACK_OK) return rc;
    rc = opennpu_q4_0_bytes(n_rows, k_cols, &req_q4);
    if (rc != OPENNPU_REPACK_OK) return rc;
    if (src_bytes < req_w4 || dst_bytes < req_q4) return OPENNPU_REPACK_ERR_BUF_SIZE;
    if (opennpu_ranges_overlap(src_w4, req_w4, dst_q4, req_q4)) return OPENNPU_REPACK_ERR_OVERLAP;

    const size_t panels = n_rows / OPENNPU_W4_PANEL_COLS;
    const size_t groups = k_cols / OPENNPU_W4_PANEL_K_STEP;
    const size_t row_stride = groups * OPENNPU_Q4_0_BLOCK_BYTES;

    for (size_t p = 0U; p < panels; ++p) {
        const size_t n_base = p * OPENNPU_W4_PANEL_COLS;
        for (size_t g = 0U; g < groups; ++g) {
            const uint8_t *blk = src_w4 + (p * groups + g) * OPENNPU_W4_BLOCK_BYTES;
            const uint8_t *sc  = blk;
            const uint8_t *nib = blk + OPENNPU_W4_SCALE_BYTES;
            const size_t g_off = g * OPENNPU_Q4_0_BLOCK_BYTES;

            for (size_t c = 0U; c < OPENNPU_W4_PANEL_COLS; ++c) {
                uint8_t *qblk = dst_q4 + (n_base + c) * row_stride + g_off;
                uint16_t d_bf16 = opennpu_load_le16(sc + 2U * c);
                opennpu_store_le16(qblk, bf16_to_fp16_rne(d_bf16));
                uint8_t *qs = qblk + 2U;
                const size_t byte_col = c >> 1;
                const unsigned shift = (unsigned)((c & 1U) * 4U);
                for (size_t j = 0U; j < 16U; ++j) {
                    uint8_t u0 = (uint8_t)(((nib[j * 16U + byte_col] >> shift) & 0x0FU) ^ 0x08U);
                    uint8_t u1 = (uint8_t)(((nib[(j + 16U) * 16U + byte_col] >> shift) & 0x0FU) ^ 0x08U);
                    qs[j] = (uint8_t)(u0 | (uint8_t)(u1 << 4));
                }
            }
        }
    }
    return OPENNPU_REPACK_OK;
}

/* =========================================================================
 * Bounded File, Sysfs & Strict ASCII-Subset JSON Helpers (No fseek on sysfs!)
 * ========================================================================= */
static bool read_entire_file(
    const char *path,
    uint64_t    max_bytes,
    uint8_t   **out_buf,
    size_t     *out_len
) {
    if (!path || !out_buf || !out_len || max_bytes == 0ULL) return false;
    *out_buf = NULL;
    *out_len = 0U;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)fclose(fp);
        return false;
    }
    uint64_t fsz = (uint64_t)st.st_size;
    if (fsz > max_bytes || fsz > (uint64_t)SIZE_MAX) {
        (void)fclose(fp);
        return false;
    }
    size_t ulen = (size_t)fsz;
    uint8_t *buf = (uint8_t *)malloc(ulen > 0U ? ulen : 1U);
    if (!buf) {
        (void)fclose(fp);
        return false;
    }
    if (ulen > 0U && fread(buf, 1, ulen, fp) != ulen) {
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
    size_t total = 0U;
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
    if (!s || !out || *s == '\0' || (base != 10 && base != 16)) return false;
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '\0' || *s == '+' || *s == '-') return false;
    if (base == 16 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
        if (*s == '\0') return false;
    }
    const char *d = s;
    size_t ndigits = 0U;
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

typedef struct {
    uint64_t table_off;
    uint64_t pages;
    uint64_t task_tag;
    uint64_t image_bytes;
    uint64_t output_off;
    uint64_t output_bytes;
    uint64_t sim_cycles;
    uint64_t ro_slots;
    bool     has_ro_slots;
    bool     vector_fold_op2_flags7;
    char     image_sha256[65];
    char     expected_sha256[65];
    bool     has_expected_sha;
    char     expected_out_sha256[65];
    bool     has_expected_out_sha;
} fixture_meta_t;

static void json_skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}

static bool json_parse_string(const char **p, char *out, size_t out_sz) {
    if (**p != '"') return false;
    (*p)++;
    size_t i = 0U;
    while (**p && **p != '"') {
        unsigned char ch = (unsigned char)**p;
        /* Strict 7-bit ASCII printable subset */
        if (ch < 0x20U || ch >= 0x80U) return false;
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

static bool json_skip_number(const char **p) {
    const char *s = *p;
    if (*s == '-') s++;
    if (*s == '0') {
        s++;
        if (isdigit((unsigned char)*s)) return false;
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

static bool json_skip_value(const char **p, int depth) {
    if (depth > 16) return false;
    json_skip_ws(p);
    if (**p == '"') return json_parse_string(p, NULL, 0U);
    if (**p == '{' || **p == '[') {
        char open_c = **p;
        char close_c = (open_c == '{') ? '}' : ']';
        (*p)++;
        json_skip_ws(p);
        if (**p == close_c) { (*p)++; return true; }
        char seen_keys[OPENNPU_MAX_JSON_KEYS][64];
        size_t seen_count = 0U;
        for (;;) {
            json_skip_ws(p);
            if (open_c == '{') {
                char key[64];
                if (!json_parse_string(p, key, sizeof(key))) return false;
                for (size_t k = 0U; k < seen_count; ++k) {
                    if (strcmp(seen_keys[k], key) == 0) return false;
                }
                if (seen_count >= OPENNPU_MAX_JSON_KEYS) return false;
                memcpy(seen_keys[seen_count++], key, sizeof(key));
                json_skip_ws(p);
                if (**p != ':') return false;
                (*p)++;
            }
            if (!json_skip_value(p, depth + 1)) return false;
            json_skip_ws(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == close_c) { (*p)++; return true; }
            return false;
        }
    }
    if (strncmp(*p, "true", 4) == 0)  { *p += 4; return true; }
    if (strncmp(*p, "false", 5) == 0) { *p += 5; return true; }
    if (strncmp(*p, "null", 4) == 0)  { *p += 4; return true; }
    if (**p == '-' || isdigit((unsigned char)**p)) return json_skip_number(p);
    return false;
}

static bool json_parse_u64_token(const char **p, uint64_t *out) {
    json_skip_ws(p);
    if (!isdigit((unsigned char)**p)) return false;
    if ((*p)[0] == '0' && isdigit((unsigned char)(*p)[1])) return false;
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
    for (size_t i = 0U; i < 64U; ++i) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return true;
}

static bool parse_fixture_task_json(const char *path, fixture_meta_t *m) {
    if (!path || !m) return false;
    memset(m, 0, sizeof(*m));
    uint8_t *raw = NULL;
    size_t len = 0U;
    if (!read_entire_file(path, OPENNPU_MAX_JSON_BYTES, &raw, &len) || len == 0U ||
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
    json_skip_ws(&p);
    if (*p != '{') { free(txt); return false; }
    p++;

    uint32_t seen_mask = 0U;
    char seen_keys[OPENNPU_MAX_JSON_KEYS][64];
    size_t seen_count = 0U;
    bool ok = true;
    json_skip_ws(&p);
    if (*p == '}') {
        ok = false;
    } else {
        for (;;) {
            json_skip_ws(&p);
            char key[64];
            if (!json_parse_string(&p, key, sizeof(key))) { ok = false; break; }
            for (size_t k = 0U; k < seen_count; ++k) {
                if (strcmp(seen_keys[k], key) == 0) { ok = false; break; }
            }
            if (!ok || seen_count >= OPENNPU_MAX_JSON_KEYS) { ok = false; break; }
            memcpy(seen_keys[seen_count++], key, sizeof(key));
            json_skip_ws(&p);
            if (*p != ':') { ok = false; break; }
            p++;
            json_skip_ws(&p);

            if (strcmp(key, "table") == 0) {
                if ((seen_mask & (1U << 0)) || !json_parse_u64_token(&p, &m->table_off)) { ok = false; break; }
                seen_mask |= (1U << 0);
            } else if (strcmp(key, "pages") == 0) {
                if ((seen_mask & (1U << 1)) || !json_parse_u64_token(&p, &m->pages)) { ok = false; break; }
                seen_mask |= (1U << 1);
            } else if (strcmp(key, "task_tag") == 0) {
                if ((seen_mask & (1U << 2)) || !json_parse_u64_token(&p, &m->task_tag)) { ok = false; break; }
                seen_mask |= (1U << 2);
            } else if (strcmp(key, "image_bytes") == 0) {
                if ((seen_mask & (1U << 3)) || !json_parse_u64_token(&p, &m->image_bytes)) { ok = false; break; }
                seen_mask |= (1U << 3);
            } else if (strcmp(key, "output") == 0) {
                if ((seen_mask & (1U << 4)) || !json_parse_u64_token(&p, &m->output_off)) { ok = false; break; }
                seen_mask |= (1U << 4);
            } else if (strcmp(key, "output_bytes") == 0) {
                if ((seen_mask & (1U << 5)) || !json_parse_u64_token(&p, &m->output_bytes)) { ok = false; break; }
                seen_mask |= (1U << 5);
            } else if (strcmp(key, "image_sha256") == 0) {
                if ((seen_mask & (1U << 6)) || !json_parse_string(&p, m->image_sha256, sizeof(m->image_sha256))) {
                    ok = false; break;
                }
                seen_mask |= (1U << 6);
            } else if (strcmp(key, "expected_sha256") == 0) {
                if ((seen_mask & (1U << 7)) ||
                    !json_parse_string(&p, m->expected_sha256, sizeof(m->expected_sha256)) ||
                    !is_valid_sha256_hex(m->expected_sha256)) {
                    ok = false; break;
                }
                seen_mask |= (1U << 7);
                m->has_expected_sha = true;
            } else if (strcmp(key, "expected_out_sha256") == 0) {
                if ((seen_mask & (1U << 10)) ||
                    !json_parse_string(&p, m->expected_out_sha256, sizeof(m->expected_out_sha256)) ||
                    !is_valid_sha256_hex(m->expected_out_sha256)) {
                    ok = false; break;
                }
                seen_mask |= (1U << 10);
                m->has_expected_out_sha = true;
            } else if (strcmp(key, "ro_slots") == 0) {
                if ((seen_mask & (1U << 9)) || !json_parse_u64_token(&p, &m->ro_slots)) { ok = false; break; }
                seen_mask |= (1U << 9);
                m->has_ro_slots = true;
            } else if (strcmp(key, "vector_fold_op2_flags7") == 0) {
                if ((seen_mask & (1U << 11)) != 0U) { ok = false; break; }
                if (strncmp(p, "true", 4) == 0) {
                    m->vector_fold_op2_flags7 = true;
                    p += 4;
                } else if (strncmp(p, "false", 5) == 0) {
                    m->vector_fold_op2_flags7 = false;
                    p += 5;
                } else {
                    ok = false; break;
                }
                seen_mask |= (1U << 11);
            } else if (strcmp(key, "sim_cycles") == 0 || strcmp(key, "cycles") == 0) {
                if ((seen_mask & (1U << 8)) || !json_parse_u64_token(&p, &m->sim_cycles)) { ok = false; break; }
                seen_mask |= (1U << 8);
            } else {
                if (!json_skip_value(&p, 1)) { ok = false; break; }
            }

            json_skip_ws(&p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') { p++; break; }
            ok = false;
            break;
        }
    }
    if (ok) {
        json_skip_ws(&p);
        if (*p != '\0') ok = false;
    }
    free(txt);

    if (!ok || (seen_mask & 0x7FU) != 0x7FU || !is_valid_sha256_hex(m->image_sha256)) return false;
    if (m->pages == 0ULL || m->pages > 0xFFFFFFFFULL || m->task_tag > 0xFFFFULL) return false;
    if (m->image_bytes == 0ULL || m->image_bytes > OPENNPU_MAX_FIXTURE_BYTES || m->output_bytes == 0ULL) return false;
    if ((m->table_off & 0x3FULL) != 0ULL) return false;
    if (m->pages > (m->image_bytes / OPENNPU_PAGE_DESC_BYTES)) return false;
    uint64_t tbl_bytes = m->pages * OPENNPU_PAGE_DESC_BYTES;
    if (m->table_off > m->image_bytes || tbl_bytes > m->image_bytes - m->table_off) return false;
    if (m->output_off > m->image_bytes || m->output_bytes > m->image_bytes - m->output_off) return false;
    return true;
}

/* Strict parser for sim_receipt.json: extracts sim.cycles & sim.out_sha256 */
static bool parse_sim_receipt_json(
    const char *path,
    uint64_t   *out_cycles,
    char        out_sha256[65],
    bool       *has_out_sha
) {
    if (!path || !out_cycles || !out_sha256 || !has_out_sha) return false;
    *out_cycles = 0ULL;
    out_sha256[0] = '\0';
    *has_out_sha = false;
    uint8_t *raw = NULL;
    size_t len = 0U;
    if (!read_entire_file(path, OPENNPU_MAX_JSON_BYTES, &raw, &len) || len == 0U ||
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
    json_skip_ws(&p);
    if (*p != '{') { free(txt); return false; }
    p++;
    char top_keys[OPENNPU_MAX_JSON_KEYS][64];
    size_t top_count = 0U;
    bool ok = true;
    bool got_cycles = false;
    json_skip_ws(&p);
    if (*p == '}') {
        ok = false;
    } else {
        for (;;) {
            json_skip_ws(&p);
            char key[64];
            if (!json_parse_string(&p, key, sizeof(key))) { ok = false; break; }
            for (size_t k = 0U; k < top_count; ++k) {
                if (strcmp(top_keys[k], key) == 0) { ok = false; break; }
            }
            if (!ok || top_count >= OPENNPU_MAX_JSON_KEYS) { ok = false; break; }
            memcpy(top_keys[top_count++], key, sizeof(key));
            json_skip_ws(&p);
            if (*p != ':') { ok = false; break; }
            p++;
            json_skip_ws(&p);
            if (strcmp(key, "sim") == 0) {
                if (*p != '{') { ok = false; break; }
                p++;
                char sim_keys[OPENNPU_MAX_JSON_KEYS][64];
                size_t sim_count = 0U;
                json_skip_ws(&p);
                if (*p != '}') {
                    for (;;) {
                        json_skip_ws(&p);
                        char sk[64];
                        if (!json_parse_string(&p, sk, sizeof(sk))) { ok = false; break; }
                        for (size_t k = 0U; k < sim_count; ++k) {
                            if (strcmp(sim_keys[k], sk) == 0) { ok = false; break; }
                        }
                        if (!ok || sim_count >= OPENNPU_MAX_JSON_KEYS) { ok = false; break; }
                        memcpy(sim_keys[sim_count++], sk, sizeof(sk));
                        json_skip_ws(&p);
                        if (*p != ':') { ok = false; break; }
                        p++;
                        json_skip_ws(&p);
                        if (strcmp(sk, "cycles") == 0) {
                            if (got_cycles || !json_parse_u64_token(&p, out_cycles)) { ok = false; break; }
                            got_cycles = true;
                        } else if (strcmp(sk, "out_sha256") == 0) {
                            if (*has_out_sha || !json_parse_string(&p, out_sha256, 65U) ||
                                !is_valid_sha256_hex(out_sha256)) {
                                ok = false; break;
                            }
                            *has_out_sha = true;
                        } else {
                            if (!json_skip_value(&p, 2)) { ok = false; break; }
                        }
                        json_skip_ws(&p);
                        if (*p == ',') { p++; continue; }
                        if (*p == '}') { p++; break; }
                        ok = false;
                        break;
                    }
                } else {
                    p++;
                }
                if (!ok) break;
            } else {
                if (!json_skip_value(&p, 1)) { ok = false; break; }
            }
            json_skip_ws(&p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') { p++; break; }
            ok = false;
            break;
        }
    }
    if (ok) {
        json_skip_ws(&p);
        if (*p != '\0') ok = false;
    }
    free(txt);
    return ok && got_cycles && (*out_cycles > 0ULL) && (*has_out_sha);
}

/* =========================================================================
 * Internal Data Structures
 * ========================================================================= */
typedef struct {
    size_t   base_offset;
    size_t   n_rows;
    size_t   k_cols;
    size_t   n_slices;
    size_t   w4_bytes;
    size_t   total_panels;
    uint8_t *panel_mask; /* Bitset of uploaded 32-row panels (when n_slices == 1) */
    bool     complete;
} opennpu_repack_entry_t;

typedef struct {
    char uio_path[OPENNPU_PATH_MAX_LEN];
    char mem_dev_path[OPENNPU_PATH_MAX_LEN];
    char udmabuf_path[OPENNPU_PATH_MAX_LEN];
    char udmabuf_phys_file[OPENNPU_PATH_MAX_LEN];
    char udmabuf_size_file[OPENNPU_PATH_MAX_LEN];
    char ina226_hwmon_root[OPENNPU_PATH_MAX_LEN];
} opennpu_owned_paths_t;

typedef struct {
    ggml_opennpu_config_t cfg;
    opennpu_owned_paths_t paths;
    bool                  is_weight_buft;
} opennpu_buft_ctx_t;

typedef struct {
    opennpu_mem_backend_t          mem_backend;
    bool                      mock_mode;
    uint32_t                  pa_w;
    bool                      is_weight_buffer;
    bool                      ro_locked;
    bool                      dma_quiescent;
    bool                      owns_udma_lock;
    size_t                    logical_size;
    size_t                    backing_size;
    uint8_t                  *base;
    int                       mem_fd;
    bool                      mem_allocated;
    int                       udma_fd;
    uint64_t                  udma_phys;
    struct opennpu_slot_table slots;
    bool                      slot_dirty[OPENNPU_MAX_SLOTS];
    uint32_t                  dirty_lo[OPENNPU_MAX_SLOTS];
    uint32_t                  dirty_hi[OPENNPU_MAX_SLOTS];
    uint64_t                  load_sync_calls;
    uint64_t                  decode_sync_calls;
    uint64_t                  ro_write_rejects;
    uint64_t                  repacked_q4_tensors;
    ggml_opennpu_err_t        last_error;
    opennpu_repack_entry_t   *repack_entries;
    size_t                    repack_count;
    size_t                    repack_cap;
} opennpu_buf_ctx_t;

typedef struct {
    bool                  bound;
    uint64_t              bound_graph_uid;
    char                  bound_graph_sig[65]; /* Structural SHA-256 of bound cgraph topology */
    fixture_meta_t        meta;
    uint8_t              *image;
    size_t                image_len;
    uint8_t              *expected_out;
    size_t                expected_len;
    ggml_backend_buffer_t resident_buf; /* Allocated once at bind time */
    uint32_t              ro_slots;
    uint32_t              decode_steps;
    double                total_gops;
    char                  expected_sha256[65];
} opennpu_fixture_t;

typedef struct {
    bool                 mock;
    opennpu_mem_backend_t     backend;
    uint32_t             pa_w;
    uint32_t             n_ports;
    int                  uio_fd;
    pid_t                owner_pid;
    char                 uio_dev[64];
    int                  lifecycle_fd;
    opennpu_hal_t           hal;
    opennpu_hal_mock_state_t mock_hw;
    struct opennpu_backend_ctx *owner;
    uint64_t             csr_writes, start_writes, ack_writes;
    volatile uint32_t   *uio_regs;
    ggml_opennpu_mmio_t *mock_log;
    size_t               mock_log_count;
    const ggml_opennpu_config_t *mock_cfg; /* Backend-owned snapshot */
    /* Live slot tracking for current execution */
    const struct opennpu_slot_table *active_slots;
    int                  active_mem_fd;
    bool                 in_decode_loop;
    bool                 mock_inject_sync_fail;
    bool                 mock_corrupt_output;
    uint64_t             decode_weight_syncs;
    uint64_t             load_weight_syncs;
    uint64_t             act_syncs;
    /* Mock output capture */
    const uint8_t       *mock_expected_out;
    size_t               mock_expected_len;
    uint8_t             *mock_actual_out;
    uint64_t             mock_step_cycles;
} opennpu_hw_t;


typedef struct opennpu_backend_ctx {
    ggml_opennpu_config_t    cfg;
    opennpu_owned_paths_t    paths;
    opennpu_hw_t             hw;
    opennpu_fixture_t        fixture;
    ggml_backend_buffer_t    quarantined_buf; /* Retained on non-quiescent fault until recover_quiescence() */
    bool                     hw_faulted;
    opennpu_hal_task_t          task;
    opennpu_hal_result_t        result;
    struct opennpu_backend_ctx *quarantine_next;
    ggml_opennpu_telemetry_t telemetry;
} opennpu_backend_ctx_t;

typedef struct {
    const struct ggml_cgraph *cgraph;
    size_t                    n_nodes;
    bool                      validated;
} opennpu_graph_plan_t;

/* Thread-safe singletons, device-wide dispatch lock & resource accounting */
static struct ggml_backend_reg         g_opennpu_reg;
static struct ggml_backend_device      g_opennpu_dev;
static struct ggml_backend_buffer_type g_opennpu_buft;
static struct ggml_backend_buffer_type g_opennpu_weight_buft;
static opennpu_buft_ctx_t              g_opennpu_buft_ctx;
static opennpu_buft_ctx_t              g_opennpu_weight_buft_ctx;
static pthread_once_t                  g_singletons_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t                 g_udma_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t                 g_hw_dispatch_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool                            g_udma_in_use = false;
static _Atomic size_t                  g_active_opennpu_mem_bytes = 0U;
static _Atomic size_t                  g_active_udma_bytes = 0U;
static _Atomic uint64_t                g_mock_udma_cursor = 0x36400000ULL;
static _Atomic uint32_t                g_mock_high_ddr_slot = 0U;
static _Atomic uint32_t                g_mock_low_cma_slot = 0U;
static _Atomic uint32_t                g_mock_low_page_slot = 0U;

/* The dispatch mutex precedes g_udma_mutex. A destroyed faulted owner keeps
 * its UIO lock, mappings and lease. No new backend may adopt it by pathname. */
static opennpu_backend_ctx_t          *g_global_quarantine_head = NULL;

static ggml_guid g_opennpu_guid = {
    0x0d, 0x51, 0x07, 0xc5, 0xc4, 0xf3, 0x4b, 0x07,
    0x83, 0xce, 0xaf, 0x10, 0x11, 0xce, 0xbf, 0x13
};

static bool copy_owned_path(const char *src, char dst[OPENNPU_PATH_MAX_LEN], const char **out_ptr) {
    if (!src || src[0] == '\0') {
        dst[0] = '\0';
        *out_ptr = NULL;
        return true;
    }
    size_t len = strlen(src);
    if (len >= OPENNPU_PATH_MAX_LEN) return false;
    memcpy(dst, src, len + 1U);
    *out_ptr = dst;
    return true;
}

static bool clone_config_owned(
    const ggml_opennpu_config_t *src,
    ggml_opennpu_config_t       *dst,
    opennpu_owned_paths_t       *paths
) {
    if (!src || !dst || !paths) return false;
    *dst = *src;
    memset(paths, 0, sizeof(*paths));
    return copy_owned_path(src->uio_path, paths->uio_path, &dst->uio_path) &&
           copy_owned_path(src->mem_dev_path, paths->mem_dev_path, &dst->mem_dev_path) &&
           copy_owned_path(src->udmabuf_path, paths->udmabuf_path, &dst->udmabuf_path) &&
           copy_owned_path(src->udmabuf_phys_file, paths->udmabuf_phys_file, &dst->udmabuf_phys_file) &&
           copy_owned_path(src->udmabuf_size_file, paths->udmabuf_size_file, &dst->udmabuf_size_file) &&
           copy_owned_path(src->ina226_hwmon_root, paths->ina226_hwmon_root, &dst->ina226_hwmon_root);
}


/* =========================================================================
 * Default Configuration
 * ========================================================================= */
void ggml_backend_opennpu_config_default(ggml_opennpu_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mem_backend       = OPENNPU_MEM_BACKEND_DRIVER;
    cfg->mock_mode         = true;
    cfg->pa_w              = OPENNPU_PA_W_ZCU102;
    cfg->ctx_id            = 0U;
    cfg->uio_path          = "auto";
    cfg->mem_dev_path      = "/dev/opennpu_mem";
    cfg->udmabuf_path      = "/dev/udmabuf0";
    cfg->udmabuf_phys_file = "/sys/class/u-dma-buf/udmabuf0/phys_addr";
    cfg->udmabuf_size_file = "/sys/class/u-dma-buf/udmabuf0/size";
    cfg->ina226_hwmon_root = NULL;
    cfg->enable_ina226     = false;
    cfg->core_freq_mhz     = OPENNPU_DEFAULT_FREQ_MHZ;
    cfg->strict_ro_lock    = true;
    cfg->expected_n_ports  = 0U;
    cfg->enable_vector_fold = true;

    /* Respect optional environment overrides */
    const char *env_mock = getenv("OPENNPU_MOCK");
    if (env_mock != NULL) {
        if (strcmp(env_mock, "0") == 0) {
            cfg->mock_mode = false;
        } else if (strcmp(env_mock, "1") == 0) {
            cfg->mock_mode = true;
        }
    } else {
#if defined(__aarch64__)
        /* On ZCU102 ARM64, auto-detect hardware ONLY via verified unique UIO identity and map */
        char detected_uio[64] = "";
        if (!opennpu_hal_resolve_uio("auto", false, detected_uio) &&
            access(detected_uio, R_OK | W_OK) == 0 &&
            (access("/dev/opennpu_mem", R_OK | W_OK) == 0 ||
             access("/dev/udmabuf0", R_OK | W_OK) == 0)) {
            cfg->mock_mode = false;
        }
#endif
    }

    const char *env_be = getenv("OPENNPU_MEM_BACKEND");
    if (env_be != NULL) {
        opennpu_mem_backend_t parsed = OPENNPU_MEM_BACKEND_DRIVER;
        if (opennpu_parse_backend(env_be, &parsed) == OPENNPU_RUN_OK) {
            cfg->mem_backend = parsed;
        }
    }
    const char *env_uio = getenv("OPENNPU_UIO");
    if (env_uio != NULL && env_uio[0] != '\0') {
        cfg->uio_path = env_uio;
    }
    const char *env_hwmon = getenv("OPENNPU_INA226_ROOT");
    if (env_hwmon != NULL && env_hwmon[0] != '\0') {
        cfg->ina226_hwmon_root = env_hwmon;
        cfg->enable_ina226 = true;
    }
}

static bool validate_config(const ggml_opennpu_config_t *cfg) {
    if (!cfg) return false;
    if (cfg->mem_backend != OPENNPU_MEM_BACKEND_DRIVER &&
        cfg->mem_backend != OPENNPU_MEM_BACKEND_UDMABUF) {
        return false;
    }
    if (cfg->pa_w != OPENNPU_PA_W_ZCU102 && cfg->pa_w != OPENNPU_PA_W_VU13P) {
        return false;
    }
    if (cfg->ctx_id >= 4U) return false;
    if (cfg->expected_n_ports != 0U &&
        cfg->expected_n_ports != 4U &&
        cfg->expected_n_ports != 6U) {
        return false;
    }
    if (cfg->mock_hw_n_ports != 0U &&
        cfg->mock_hw_n_ports != 4U &&
        cfg->mock_hw_n_ports != 6U) {
        return false;
    }
    if (!isfinite(cfg->core_freq_mhz) || cfg->core_freq_mhz <= 0.0) return false;
    if (!cfg->mock_mode) {
        if (!cfg->uio_path || cfg->uio_path[0] == '\0') return false;
        if (cfg->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
            if (!cfg->mem_dev_path || cfg->mem_dev_path[0] == '\0') return false;
        } else {
            if (!cfg->udmabuf_path || !cfg->udmabuf_phys_file || !cfg->udmabuf_size_file) {
                return false;
            }
        }
    }
    return true;
}

/* =========================================================================
 * Hardware / Mock Register & Slot Sync Operations (for opennpu_runner)
 * ========================================================================= */
/* The transaction recorder keeps the start of a trace even on a long timeout. */
static void mock_record(opennpu_hw_t *h, bool write, uint32_t off, uint32_t val, int rc) {
    if (h->mock_log_count < GGML_OPENNPU_MOCK_LOG_CAP) {
        h->mock_log[h->mock_log_count] = (ggml_opennpu_mmio_t){off, val, rc, write};
    }
    if (h->mock_log_count != SIZE_MAX) ++h->mock_log_count;
}

static int mock_read_logged(opennpu_hw_t *h, uint32_t off, uint32_t *val) {
    if ((off & 3U) || off >= OPENNPU_HAL_UIO_SIZE) return -1;
    *val = opennpu_hal_mock_read(&h->mock_hw, off);
    mock_record(h, false, off, *val, 0);
    return 0;
}

static uint32_t hw_reg_read(void *user, uint32_t off) {
    opennpu_hw_t *h = (opennpu_hw_t *)user;
    if (!h) return 0U;
    if (h->mock) {
        uint32_t val;
        (void)mock_read_logged(h, off, &val);
        return val;
    }
    return opennpu_hal_read32(h->uio_regs, off);
}

static int hw_reg_write(void *user, uint32_t off, uint32_t val) {
    opennpu_hw_t *h = (opennpu_hw_t *)user;
    if (!h) return -1;
    h->csr_writes++;
    if (off == OPENNPU_CORE_REG_CTRL && val == 1U) h->start_writes++;
    if (off == OPENNPU_CORE_REG_CTRL && val == 2U) h->ack_writes++;
    if (!h->mock) return opennpu_hal_write32(h->uio_regs, off, val);
    if (off == OPENNPU_CORE_REG_CTRL && val == 1U) {
        h->mock_hw.cycles = h->mock_cfg->mock_cycles_override ? h->mock_cfg->mock_cycles_override :
                            (h->mock_step_cycles ? h->mock_step_cycles : 120000U);
    }
    int rc = opennpu_hal_mock_write(&h->mock_hw, off, val);
    mock_record(h, true, off, val, rc);
    return rc;
}

static opennpu_hw_t *mock_hw_locked(ggml_backend_t backend) {
    if (!ggml_backend_is_opennpu(backend) || !backend->context) return NULL;
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    return bctx->cfg.mock_mode && bctx->hw.mock ? &bctx->hw : NULL;
}

int ggml_backend_opennpu_mock_complete(ggml_backend_t backend) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_hw_t *h = mock_hw_locked(backend);
    int rc = -1;
    opennpu_hal_mock_state_t *m = h ? &h->mock_hw : NULL;
    if (m && m->timeout && m->status == OPENNPU_CORE_STAT_BUSY && (m->mmu_status & OPENNPU_MMU_STAT_CORE_BUSY)) {
        /* Late IRQ. No new START and no access to the quarantined output. */
        m->timeout = false;
        m->mmu_status &= ~OPENNPU_MMU_STAT_CORE_BUSY;
        m->status |= OPENNPU_CORE_STAT_DONE;
        m->done_tag = m->tag ^ (uint32_t)m->wrong_tag;
        rc = 0;
    }
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return rc;
}

int ggml_backend_opennpu_mock_write(ggml_backend_t backend, uint32_t off, uint32_t val) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_hw_t *h = mock_hw_locked(backend);
    /* Standalone CSR probes have no live output buffer. */
    if (h) h->mock_expected_len = 0U;
    int rc = h ? hw_reg_write(h, off, val) : -1;
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return rc;
}

int ggml_backend_opennpu_mock_read(ggml_backend_t backend, uint32_t off, uint32_t *out) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_hw_t *h = mock_hw_locked(backend);
    int rc = (h && out) ? mock_read_logged(h, off, out) : -1;
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return rc;
}

size_t ggml_backend_opennpu_mock_log(ggml_backend_t backend, ggml_opennpu_mmio_t *out, size_t capacity) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_hw_t *h = mock_hw_locked(backend);
    size_t total = h ? h->mock_log_count : 0U;
    size_t count = total < capacity ? total : capacity;
    if (count > GGML_OPENNPU_MOCK_LOG_CAP) count = GGML_OPENNPU_MOCK_LOG_CAP;
    if (out && count) memcpy(out, h->mock_log, count * sizeof(*out));
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return total;
}

static int hw_sync_slot(void *user, uint32_t slot_idx, uint32_t dir, uint32_t off, uint32_t sz) {
    opennpu_hw_t *h = (opennpu_hw_t *)user;
    if (!h || (!h->mock && h->active_mem_fd < 0) || !h->active_slots || slot_idx >= h->active_slots->count ||
        sz == 0U || off > OPENNPU_SEG_SIZE || sz > OPENNPU_SEG_SIZE - off) {
        return -1;
    }
    if (h->mock && (h->mock_inject_sync_fail || h->mock_hw.dma_active)) {
        return -1;
    }
    bool is_ro = (h->active_slots->slots[slot_idx].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
    if (is_ro && h->in_decode_loop) {
        /* Hard enforcement: 0 weight DMA syncs allowed during decode! */
        h->decode_weight_syncs++;
        return -1;
    }
    if (!h->mock && h->active_mem_fd >= 0) {
        struct opennpu_sync_req req = {
            .slot_idx = slot_idx, .dir = dir, .offset = off, .size = sz
        };
        if (ioctl(h->active_mem_fd, OPENNPU_MEM_IOC_SYNC, &req) != 0) {
            return -1;
        }
    }
    if (is_ro) {
        h->load_weight_syncs++;
    } else {
        h->act_syncs++;
    }
    return 0;
}

static int hw_dma_begin(void *user) {
    opennpu_hw_t *h = (opennpu_hw_t *)user;
    if (!h) return -1;
    if (h->backend != OPENNPU_MEM_BACKEND_DRIVER) return 0;
    int rc = h->mock ? opennpu_hal_mock_begin(&h->mock_hw) :
             (h->active_mem_fd < 0 ? -1 : ioctl(h->active_mem_fd, OPENNPU_MEM_IOC_DMA_BEGIN));
    if (rc == 0) {
        h->owner->telemetry.dma_begins++;
        h->owner->telemetry.dma_lease_held = true;
    }
    return rc;
}

static int hw_dma_end(void *user) {
    opennpu_hw_t *h = (opennpu_hw_t *)user;
    if (!h) return -1;
    if (h->backend != OPENNPU_MEM_BACKEND_DRIVER) return 0;
    h->owner->telemetry.dma_end_attempts++;
    int rc = h->mock ? opennpu_hal_mock_end(&h->mock_hw) :
             (h->active_mem_fd < 0 ? -1 : ioctl(h->active_mem_fd, OPENNPU_MEM_IOC_DMA_END));
    if (rc == 0) {
        h->owner->telemetry.dma_ends++;
        h->owner->telemetry.dma_lease_held = false;
    }
    return rc;
}

static bool same_uio_owner(const opennpu_hw_t *h) {
    if (h->mock) return true;
    return getpid() == h->owner_pid && !opennpu_hal_validate_uio_fd(h->uio_fd, h->uio_dev);
}

static void trace_hal_phase(void *user, const char *phase);
static void hw_close(opennpu_hw_t *h);

static bool hw_open(opennpu_hw_t *h, opennpu_backend_ctx_t *owner, const ggml_opennpu_config_t *cfg) {
    memset(h, 0, sizeof(*h));
    h->owner                 = owner;
    h->mock                  = cfg->mock_mode;
    h->backend               = cfg->mem_backend;
    h->pa_w                  = cfg->pa_w;
    h->lifecycle_fd          = -1;
    h->uio_fd                = -1;
    h->active_mem_fd         = -1;
    h->hal = (opennpu_hal_t){
        .user = h, .reg_read = hw_reg_read, .reg_write = hw_reg_write,
        .dma_begin = hw_dma_begin, .dma_end = hw_dma_end,
        .trace_phase = trace_hal_phase, .no_dma = h->backend == OPENNPU_MEM_BACKEND_UDMABUF
    };
    if (h->mock) {
        uint32_t hw_np = (cfg->mock_hw_n_ports != 0U) ? cfg->mock_hw_n_ports : 6U;
        if (cfg->expected_n_ports != 0U && hw_np != cfg->expected_n_ports) {
            return false;
        }
        h->mock_log = calloc(GGML_OPENNPU_MOCK_LOG_CAP, sizeof(*h->mock_log));
        if (!h->mock_log) return false;
        h->mock_cfg = cfg;
        h->n_ports = hw_np;
        opennpu_hal_mock_state_t *m = &h->mock_hw;
        opennpu_hal_mock_init(m, hw_np, h->pa_w);
        m->status = cfg->mock_initial_status;
        if (cfg->mock_missing_init) m->mmu_status = 0;
        if (cfg->mock_mmu_busy) m->mmu_status |= OPENNPU_MMU_STAT_CORE_BUSY;
        m->timeout = cfg->mock_inject_timeout;
        m->ack_delay = cfg->mock_ack_delay_reads;
        m->late_inflight = cfg->mock_inflight_reads;
        m->fail_begin = cfg->mock_inject_dma_begin_fail;
        m->fail_end = cfg->mock_inject_dma_end_fail;
        m->fail_start = cfg->mock_inject_start_fail;
        m->fail_ack = cfg->mock_inject_ack_fail;
        m->wrong_tag = cfg->mock_inject_wrong_tag;
        m->rejected = cfg->mock_inject_rejected;
        m->fatal = cfg->mock_inject_fatal || cfg->mock_inject_mmu_fault;
        m->fault = cfg->mock_inject_mmu_fault || cfg->mock_inject_pre_ack_mmu_fault;
        m->late_fault = cfg->mock_inject_late_mmu_fault;
        m->write_va = m->late_fault ? 0x2000U : 0x1000U;
        m->inject_done = m->fatal ? 0x1001U : cfg->mock_inject_done_status;
        m->inject_diag = m->fatal ? 0xA0000200U : cfg->mock_inject_first_err_diag;
        m->late_diag = cfg->mock_inject_late_diag;
        h->mock_inject_sync_fail = cfg->mock_inject_sync_fail;
        h->mock_corrupt_output = cfg->mock_corrupt_output;
        return true;
    }
    h->lifecycle_fd = opennpu_lifecycle_acquire(NULL, false);
    if (h->lifecycle_fd < 0 || opennpu_hal_resolve_uio(cfg->uio_path, false, h->uio_dev)) goto fail;
    h->owner_pid = getpid();
    h->n_ports = cfg->expected_n_ports ? cfg->expected_n_ports : 6U;
    if (opennpu_hal_open_uio(h->uio_dev, &h->uio_fd, &h->uio_regs) || !same_uio_owner(h) ||
        opennpu_hal_verify_identity(&h->hal, h->n_ports, h->pa_w) || opennpu_hal_check_clean_idle(&h->hal))
        goto fail;
    return true;
fail:
    hw_close(h);
    return false;
}

static void hw_close(opennpu_hw_t *h) {
    if (!h) return;
    free(h->mock_log);
    h->mock_log = NULL;
    if (h->uio_regs && h->uio_regs != MAP_FAILED) {
        (void)munmap((void *)h->uio_regs, OPENNPU_HAL_UIO_SIZE);
        h->uio_regs = NULL;
    }
    if (h->uio_fd >= 0) {
        (void)close(h->uio_fd);
        h->uio_fd = -1;
    }
    if (h->lifecycle_fd >= 0) {
        (void)close(h->lifecycle_fd);
        h->lifecycle_fd = -1;
    }
}

/* =========================================================================
 * Zero-Copy 40-bit 3-Pool Buffer Type & Buffer Implementation
 * ========================================================================= */
static bool is_opennpu_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->buft || !buffer->context) return false;
    return (buffer->buft == &g_opennpu_buft || buffer->buft == &g_opennpu_weight_buft);
}

static int buf_sync_range(
    opennpu_buf_ctx_t *ctx,
    size_t             byte_off,
    size_t             byte_len,
    uint32_t           dir,
    bool               is_decode
) {
    if (!ctx || byte_len == 0U) return 0;
    if (byte_off > ctx->backing_size || byte_len > ctx->backing_size - byte_off) return -1;
    if (ctx->mem_backend != OPENNPU_MEM_BACKEND_DRIVER) {
        if (ctx->is_weight_buffer && is_decode) {
            ctx->decode_sync_calls++;
            return -1;
        }
        if (ctx->is_weight_buffer) ctx->load_sync_calls++;
        if (dir == OPENNPU_SYNC_TO_DEVICE && ctx->slot_dirty[0]) {
            if (byte_off <= (size_t)ctx->dirty_lo[0] &&
                byte_off + byte_len >= (size_t)ctx->dirty_hi[0]) {
                ctx->slot_dirty[0] = false;
                ctx->dirty_lo[0] = 0U;
                ctx->dirty_hi[0] = 0U;
            }
        }
        return 0;
    }
    size_t s0 = byte_off >> OPENNPU_SEG_SHIFT;
    size_t s1 = (byte_off + byte_len - 1U) >> OPENNPU_SEG_SHIFT;
    if (s1 >= ctx->slots.count) return -1;
    for (size_t s = s0; s <= s1; ++s) {
        size_t seg_start = s << OPENNPU_SEG_SHIFT;
        size_t lo = (byte_off > seg_start) ? (byte_off - seg_start) : 0U;
        size_t seg_end = seg_start + (size_t)OPENNPU_SEG_SIZE;
        size_t hi_abs = byte_off + byte_len;
        size_t hi = (hi_abs < seg_end) ? (hi_abs - seg_start) : (size_t)OPENNPU_SEG_SIZE;
        uint32_t sz = (uint32_t)(hi - lo);
        bool is_ro = (ctx->slots.slots[s].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
        if (is_ro && is_decode) {
            ctx->decode_sync_calls++;
            return -1;
        }
        if (!ctx->mock_mode && ctx->mem_fd >= 0) {
            struct opennpu_sync_req req = {
                .slot_idx = (uint32_t)s,
                .dir      = dir,
                .offset   = (uint32_t)lo,
                .size     = sz
            };
            if (ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_SYNC, &req) != 0) {
                return -1;
            }
        }
        if (is_ro) {
            ctx->load_sync_calls++;
        }
        /* Only clear dirty flag when a TO_DEVICE sync covers the full dirty span */
        if (dir == OPENNPU_SYNC_TO_DEVICE && ctx->slot_dirty[s]) {
            if ((uint32_t)lo <= ctx->dirty_lo[s] && (uint32_t)hi >= ctx->dirty_hi[s]) {
                ctx->slot_dirty[s] = false;
                ctx->dirty_lo[s] = 0U;
                ctx->dirty_hi[s] = 0U;
            }
        }
    }
    return 0;
}

static bool buf_mark_dirty(opennpu_buf_ctx_t *ctx, size_t byte_off, size_t byte_len) {
    if (!ctx || byte_len == 0U) return true;
    if (byte_off > ctx->backing_size || byte_len > ctx->backing_size - byte_off) return false;
    if (ctx->mem_backend != OPENNPU_MEM_BACKEND_DRIVER) {
        uint32_t lo = (uint32_t)byte_off;
        uint32_t hi = (uint32_t)(byte_off + byte_len);
        if (!ctx->slot_dirty[0]) {
            ctx->slot_dirty[0] = true;
            ctx->dirty_lo[0] = lo;
            ctx->dirty_hi[0] = hi;
        } else {
            if (lo < ctx->dirty_lo[0]) ctx->dirty_lo[0] = lo;
            if (hi > ctx->dirty_hi[0]) ctx->dirty_hi[0] = hi;
        }
        return true;
    }
    size_t s0 = byte_off >> OPENNPU_SEG_SHIFT;
    size_t s1 = (byte_off + byte_len - 1U) >> OPENNPU_SEG_SHIFT;
    if (s1 >= ctx->slots.count) return false;
    for (size_t s = s0; s <= s1; ++s) {
        size_t seg_start = s << OPENNPU_SEG_SHIFT;
        uint32_t lo = (uint32_t)((byte_off > seg_start) ? (byte_off - seg_start) : 0U);
        size_t seg_end = seg_start + (size_t)OPENNPU_SEG_SIZE;
        size_t hi_abs = byte_off + byte_len;
        uint32_t hi = (uint32_t)((hi_abs < seg_end) ? (hi_abs - seg_start) : (size_t)OPENNPU_SEG_SIZE);
        if (!ctx->slot_dirty[s]) {
            ctx->slot_dirty[s] = true;
            ctx->dirty_lo[s] = lo;
            ctx->dirty_hi[s] = hi;
        } else {
            if (lo < ctx->dirty_lo[s]) ctx->dirty_lo[s] = lo;
            if (hi > ctx->dirty_hi[s]) ctx->dirty_hi[s] = hi;
        }
    }
    return true;
}

static void buf_free_repack_entries(opennpu_buf_ctx_t *ctx) {
    if (!ctx) return;
    for (size_t i = 0U; i < ctx->repack_count; ++i) {
        free(ctx->repack_entries[i].panel_mask);
        ctx->repack_entries[i].panel_mask = NULL;
    }
    free(ctx->repack_entries);
    ctx->repack_entries = NULL;
    ctx->repack_count = 0U;
    ctx->repack_cap = 0U;
    ctx->repacked_q4_tensors = 0U;
}

static opennpu_repack_entry_t *buf_find_repack_by_offset(
    opennpu_buf_ctx_t *ctx,
    size_t             base_offset
) {
    if (!ctx) return NULL;
    for (size_t i = 0U; i < ctx->repack_count; ++i) {
        if (ctx->repack_entries[i].base_offset == base_offset) {
            return &ctx->repack_entries[i];
        }
    }
    return NULL;
}

static opennpu_repack_entry_t *buf_find_repack_for_tensor(
    opennpu_buf_ctx_t        *ctx,
    const struct ggml_tensor *tensor
) {
    if (!ctx || !ctx->base || !tensor || !tensor->data) return NULL;
    uintptr_t b_ptr = (uintptr_t)ctx->base;
    uintptr_t t_ptr = (uintptr_t)tensor->data;
    if (t_ptr < b_ptr) return NULL;
    size_t t_off = (size_t)(t_ptr - b_ptr);
    opennpu_repack_entry_t *re = buf_find_repack_by_offset(ctx, t_off);
    if (!re) return NULL;
    /* Verify geometry matches tensor descriptor to prevent alias/view confusion */
    size_t n_slices = 0U;
    if (tensor->ne[0] <= 0 || tensor->ne[1] <= 0 ||
        tensor->ne[2] <= 0 || tensor->ne[3] <= 0 ||
        !checked_mul_sz((size_t)tensor->ne[2], (size_t)tensor->ne[3], &n_slices)) {
        return NULL;
    }
    if (re->k_cols != (size_t)tensor->ne[0] ||
        re->n_rows != (size_t)tensor->ne[1] ||
        re->n_slices != n_slices) {
        return NULL;
    }
    return re;
}

/* Transactional preparation: allocate/validate metadata slot BEFORE mutating ctx->base */
static opennpu_repack_entry_t *buf_prepare_repack(
    opennpu_buf_ctx_t *ctx,
    size_t             base_offset,
    size_t             n_rows,
    size_t             k_cols,
    size_t             n_slices,
    size_t             w4_bytes,
    size_t             total_panels
) {
    opennpu_repack_entry_t *ex = buf_find_repack_by_offset(ctx, base_offset);
    if (ex) {
        if (ex->n_rows == n_rows && ex->k_cols == k_cols &&
            ex->n_slices == n_slices && ex->w4_bytes == w4_bytes &&
            ex->total_panels == total_panels) {
            return ex;
        }
        /* Re-uploading a different geometry at same offset: allocate new mask first */
        size_t mask_bytes = (total_panels + 7U) / 8U;
        uint8_t *nm = (mask_bytes > 0U) ? (uint8_t *)calloc(1U, mask_bytes) : NULL;
        if (mask_bytes > 0U && !nm) return NULL;
        if (ex->complete && ctx->repacked_q4_tensors > 0U) {
            ctx->repacked_q4_tensors--;
        }
        free(ex->panel_mask);
        ex->n_rows       = n_rows;
        ex->k_cols       = k_cols;
        ex->n_slices     = n_slices;
        ex->w4_bytes     = w4_bytes;
        ex->total_panels = total_panels;
        ex->panel_mask   = nm;
        ex->complete     = false;
        return ex;
    }
    if (ctx->repack_count == ctx->repack_cap) {
        size_t new_cap = (ctx->repack_cap == 0U) ? 16U : (ctx->repack_cap * 2U);
        if (new_cap < ctx->repack_cap || new_cap > SIZE_MAX / sizeof(opennpu_repack_entry_t)) {
            return NULL;
        }
        opennpu_repack_entry_t *nptr = (opennpu_repack_entry_t *)realloc(
            ctx->repack_entries, new_cap * sizeof(opennpu_repack_entry_t)
        );
        if (!nptr) return NULL;
        ctx->repack_entries = nptr;
        ctx->repack_cap = new_cap;
    }
    size_t mask_bytes = (total_panels + 7U) / 8U;
    uint8_t *nm = (mask_bytes > 0U) ? (uint8_t *)calloc(1U, mask_bytes) : NULL;
    if (mask_bytes > 0U && !nm) return NULL;
    opennpu_repack_entry_t *e = &ctx->repack_entries[ctx->repack_count++];
    e->base_offset  = base_offset;
    e->n_rows       = n_rows;
    e->k_cols       = k_cols;
    e->n_slices     = n_slices;
    e->w4_bytes     = w4_bytes;
    e->total_panels = total_panels;
    e->panel_mask   = nm;
    e->complete     = false;
    return e;
}

static bool buf_repack_mark_panels(opennpu_repack_entry_t *re, size_t p_start, size_t p_count) {
    if (!re || p_start > re->total_panels || p_count > re->total_panels - p_start) return false;
    for (size_t p = p_start; p < p_start + p_count; ++p) {
        re->panel_mask[p >> 3] |= (uint8_t)(1U << (p & 7U));
    }
    bool all = true;
    for (size_t p = 0U; p < re->total_panels; ++p) {
        if ((re->panel_mask[p >> 3] & (uint8_t)(1U << (p & 7U))) == 0U) {
            all = false;
            break;
        }
    }
    re->complete = all;
    return all;
}

static void buf_invalidate_overlapping_repacks_except(
    opennpu_buf_ctx_t            *ctx,
    size_t                        off,
    size_t                        len,
    const opennpu_repack_entry_t *skip_entry
) {
    if (!ctx || len == 0U) return;
    size_t w_end = off + len;
    for (size_t i = 0U; i < ctx->repack_count; ++i) {
        opennpu_repack_entry_t *e = &ctx->repack_entries[i];
        if (e == skip_entry) continue;
        size_t e_end = e->base_offset + e->w4_bytes;
        if (off < e_end && e->base_offset < w_end) {
            if (e->complete && ctx->repacked_q4_tensors > 0U) {
                ctx->repacked_q4_tensors--;
            }
            e->complete = false;
            if (e->panel_mask && e->total_panels > 0U) {
                memset(e->panel_mask, 0, (e->total_panels + 7U) / 8U);
            }
        }
    }
}

static void buf_invalidate_overlapping_repacks(opennpu_buf_ctx_t *ctx, size_t off, size_t len) {
    buf_invalidate_overlapping_repacks_except(ctx, off, len, NULL);
}

static bool buf_has_overlapping_repack(const opennpu_buf_ctx_t *ctx, size_t off, size_t len) {
    if (!ctx || len == 0U) return false;
    size_t q_end = off + len;
    for (size_t i = 0U; i < ctx->repack_count; ++i) {
        const opennpu_repack_entry_t *e = &ctx->repack_entries[i];
        size_t e_end = e->base_offset + e->w4_bytes;
        if (off < e_end && e->base_offset < q_end) {
            return true;
        }
    }
    return false;
}

static bool buf_promote_weight_slots(opennpu_buf_ctx_t *ctx) {
    if (!ctx) return false;
    ctx->is_weight_buffer = true;
    if (ctx->mem_backend != OPENNPU_MEM_BACKEND_DRIVER) {
        if (ctx->slots.count > 0U) {
            ctx->slots.slots[0].flags |= OPENNPU_SLOT_FLAG_RO;
        }
        return true;
    }
    for (uint32_t i = 0U; i < ctx->slots.count; ++i) {
        ctx->slots.slots[i].flags |= OPENNPU_SLOT_FLAG_RO;
        uint32_t ent = 0U;
        if (opennpu_encode_mmu_entry(ctx->slots.slots[i].phys_addr, 1, ctx->pa_w, &ent) != 0) {
            return false;
        }
        ctx->slots.slots[i].mmu_entry = ent;
    }
    return true;
}

static void opennpu_buf_free_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->context) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;

    bool released_backing = false;
    if (!ctx->mock_mode && !ctx->dma_quiescent) {
        fprintf(stderr, "ggml-opennpu: CRITICAL DMA not quiescent; retaining backing allocation\n");
    } else if (ctx->mock_mode) {
        free(ctx->base);
        ctx->base = NULL;
        released_backing = true;
    } else if (ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        if (ctx->base && ctx->base != MAP_FAILED) {
            (void)munmap(ctx->base, ctx->backing_size);
            ctx->base = NULL;
        }
        if (ctx->mem_fd >= 0) {
            if (ctx->mem_allocated) {
                (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
            }
            (void)close(ctx->mem_fd);
            ctx->mem_fd = -1;
        }
        released_backing = true;
    } else {
        if (ctx->base && ctx->base != MAP_FAILED) {
            (void)munmap(ctx->base, ctx->backing_size);
            ctx->base = NULL;
        }
        if (ctx->udma_fd >= 0) {
            (void)close(ctx->udma_fd);
            ctx->udma_fd = -1;
        }
        if (ctx->owns_udma_lock) {
            pthread_mutex_lock(&g_udma_mutex);
            g_udma_in_use = false;
            pthread_mutex_unlock(&g_udma_mutex);
            ctx->owns_udma_lock = false;
        }
        released_backing = true;
    }

    if (released_backing && ctx->backing_size > 0U) {
        if (ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
            atomic_fetch_sub(&g_active_opennpu_mem_bytes, ctx->backing_size);
        } else {
            atomic_fetch_sub(&g_active_udma_bytes, ctx->backing_size);
        }
    }

    buf_free_repack_entries(ctx);
    free(ctx);
    buffer->context = NULL;
}

static void *opennpu_buf_get_base(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->context) return NULL;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    return (void *)ctx->base;
}

static enum ggml_status opennpu_buf_init_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor
) {
    if (!is_opennpu_buffer(buffer) || !tensor) {
        return GGML_STATUS_FAILED;
    }
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !ctx->is_weight_buffer) {
        if (!buf_promote_weight_slots(ctx)) {
            ctx->last_error = GGML_OPENNPU_ERR_PA_RANGE;
            return GGML_STATUS_FAILED;
        }
    }
    if (tensor->data != NULL) {
        uintptr_t b_ptr = (uintptr_t)ctx->base;
        uintptr_t t_ptr = (uintptr_t)tensor->data;
        if (t_ptr < b_ptr) {
            ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
            return GGML_STATUS_FAILED;
        }
        size_t off = (size_t)(t_ptr - b_ptr);
        size_t extent = 0U;
        if (!tensor_storage_extent_checked(tensor, &extent) ||
            off > ctx->logical_size || extent > ctx->logical_size - off) {
            ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
            return GGML_STATUS_FAILED;
        }
    }
    ctx->last_error = GGML_OPENNPU_OK;
    return GGML_STATUS_SUCCESS;
}

static bool buf_tensor_span(
    opennpu_buf_ctx_t        *ctx,
    const struct ggml_tensor *tensor,
    size_t                    offset,
    size_t                    size,
    size_t                   *out_tensor_off
) {
    if (!ctx || !ctx->base || !tensor || !tensor->data || !out_tensor_off) return false;
    size_t t_extent = 0U;
    if (!tensor_storage_extent_checked(tensor, &t_extent)) return false;
    if (offset > t_extent || size > t_extent - offset) return false;
    uintptr_t b_ptr = (uintptr_t)ctx->base;
    uintptr_t t_ptr = (uintptr_t)tensor->data;
    if (t_ptr < b_ptr) return false;
    size_t t_off = (size_t)(t_ptr - b_ptr);
    if (t_off > ctx->logical_size) return false;
    if (t_extent > ctx->logical_size - t_off) return false;
    if (offset > ctx->logical_size - t_off) return false;
    if (size > ctx->logical_size - t_off - offset) return false;
    *out_tensor_off = t_off;
    return true;
}

static void opennpu_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    uint8_t               value,
    size_t                offset,
    size_t                size
) {
    if (!is_opennpu_buffer(buffer)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (ctx->ro_locked) {
        ctx->ro_write_rejects++;
        ctx->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
        return;
    }
    size_t t_off = 0U;
    if (!buf_tensor_span(ctx, tensor, offset, size, &t_off)) {
        ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
        return;
    }
    if (size > 0U) {
        buf_invalidate_overlapping_repacks(ctx, t_off + offset, size);
        memset(ctx->base + t_off + offset, value, size);
        (void)buf_mark_dirty(ctx, t_off + offset, size);
    }
    ctx->last_error = GGML_OPENNPU_OK;
}

static void opennpu_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor,
    const void           *data,
    size_t                offset,
    size_t                size
) {
    if (!is_opennpu_buffer(buffer)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;

    if (ctx->ro_locked) {
        ctx->ro_write_rejects++;
        ctx->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
        return;
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !ctx->is_weight_buffer) {
        if (!buf_promote_weight_slots(ctx)) {
            ctx->last_error = GGML_OPENNPU_ERR_PA_RANGE;
            return;
        }
    }
    if (size > 0U && !data) {
        ctx->last_error = GGML_OPENNPU_ERR_ARG;
        return;
    }

    size_t t_off = 0U;
    if (!buf_tensor_span(ctx, tensor, offset, size, &t_off)) {
        ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
        return;
    }
    if (size == 0U) {
        ctx->last_error = GGML_OPENNPU_OK;
        return;
    }

    /*
     * GGUF Q4_0 (group=32) -> OpenNPU W4-g32 native repack directly on weight load
     * via opennpu_gguf_q4_repack.h (0-bit 4-bit nibble loss; FP16->BF16 RNE scale).
     */
    if (tensor->type == GGML_TYPE_Q4_0) {
        if (tensor->ne[0] <= 0 || tensor->ne[1] <= 0 ||
            tensor->ne[2] <= 0 || tensor->ne[3] <= 0 ||
            (tensor->ne[0] % (int64_t)OPENNPU_W4_PANEL_K_STEP) != 0 ||
            (tensor->ne[1] % (int64_t)OPENNPU_W4_PANEL_COLS) != 0) {
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return;
        }
        size_t k_cols = (size_t)tensor->ne[0];
        size_t n_rows = (size_t)tensor->ne[1];
        size_t n_slices = 0U;
        if (!checked_mul_sz((size_t)tensor->ne[2], (size_t)tensor->ne[3], &n_slices)) {
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return;
        }
        size_t slice_q4 = 0U, slice_w4 = 0U, total_q4 = 0U, total_w4 = 0U;
        if (opennpu_q4_0_bytes(n_rows, k_cols, &slice_q4) != OPENNPU_REPACK_OK ||
            opennpu_w4_g32_bytes(n_rows, k_cols, &slice_w4) != OPENNPU_REPACK_OK ||
            slice_q4 != slice_w4 ||
            !checked_mul_sz(slice_q4, n_slices, &total_q4) ||
            !checked_mul_sz(slice_w4, n_slices, &total_w4)) {
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return;
        }
        if (total_w4 > ctx->logical_size - t_off ||
            offset > total_q4 || size > total_q4 - offset) {
            ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
            return;
        }

        size_t total_panels = (n_slices == 1U) ? (n_rows / OPENNPU_W4_PANEL_COLS) : 1U;
        size_t p_start = 0U, p_count = 0U;
        size_t panel_bytes = 0U;
        if (offset == 0U && size == total_q4) {
            p_start = 0U;
            p_count = total_panels;
        } else if (n_slices == 1U) {
            if (opennpu_q4_0_bytes(OPENNPU_W4_PANEL_COLS, k_cols, &panel_bytes) != OPENNPU_REPACK_OK ||
                panel_bytes == 0U || (offset % panel_bytes) != 0U || (size % panel_bytes) != 0U) {
                ctx->last_error = GGML_OPENNPU_ERR_REPACK;
                return;
            }
            p_start = offset / panel_bytes;
            p_count = size / panel_bytes;
            if (p_start > total_panels || p_count > total_panels - p_start) {
                ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
                return;
            }
        } else {
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return;
        }

        /* Transactional preparation: allocate repack metadata & invalidate prior state BEFORE mutating ctx->base */
        opennpu_repack_entry_t *re = buf_prepare_repack(
            ctx, t_off, n_rows, k_cols, n_slices, total_w4, total_panels
        );
        if (!re) {
            ctx->last_error = GGML_OPENNPU_ERR_NOMEM;
            return;
        }
        if (re->complete && ctx->repacked_q4_tensors > 0U) {
            ctx->repacked_q4_tensors--;
        }
        re->complete = false;
        for (size_t p = p_start; p < p_start + p_count; ++p) {
            re->panel_mask[p >> 3] &= (uint8_t)~(1U << (p & 7U));
        }
        /* Invalidate any OTHER overlapping repack entry before writing bytes */
        buf_invalidate_overlapping_repacks_except(ctx, t_off + offset, size, re);

        const uint8_t *src_u8 = (const uint8_t *)data;
        if (offset == 0U && size == total_q4) {
            for (size_t s = 0U; s < n_slices; ++s) {
                int rc = opennpu_repack_q4_0_to_w4_g32(
                    src_u8 + s * slice_q4, slice_q4,
                    n_rows, k_cols,
                    ctx->base + t_off + s * slice_w4, slice_w4
                );
                if (rc != OPENNPU_REPACK_OK) {
                    ctx->last_error = GGML_OPENNPU_ERR_REPACK;
                    return;
                }
            }
        } else {
            size_t chunk_rows = p_count * OPENNPU_W4_PANEL_COLS;
            int rc = opennpu_repack_q4_0_to_w4_g32(
                src_u8, size, chunk_rows, k_cols,
                ctx->base + t_off + offset, size
            );
            if (rc != OPENNPU_REPACK_OK) {
                ctx->last_error = GGML_OPENNPU_ERR_REPACK;
                return;
            }
        }

        (void)buf_mark_dirty(ctx, t_off + offset, size);
        /* Weight tensors loaded into a weight buffer: sync ONCE at load time */
        if (ctx->is_weight_buffer) {
            if (buf_sync_range(ctx, t_off + offset, size, OPENNPU_SYNC_TO_DEVICE, false) != 0) {
                ctx->last_error = GGML_OPENNPU_ERR_IO;
                return;
            }
        }
        if (buf_repack_mark_panels(re, p_start, p_count)) {
            ctx->repacked_q4_tensors++;
        }
        ctx->last_error = GGML_OPENNPU_OK;
        return;
    }

    /* Non-Q4_0 tensors (Q8_0, BF16, F32, I32): invalidate any overlapping repack metadata first */
    buf_invalidate_overlapping_repacks(ctx, t_off + offset, size);
    memmove(ctx->base + t_off + offset, data, size);
    (void)buf_mark_dirty(ctx, t_off + offset, size);
    if (ctx->is_weight_buffer) {
        if (buf_sync_range(ctx, t_off + offset, size, OPENNPU_SYNC_TO_DEVICE, false) != 0) {
            ctx->last_error = GGML_OPENNPU_ERR_IO;
            return;
        }
    }
    ctx->last_error = GGML_OPENNPU_OK;
}

static void opennpu_buf_get_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *tensor,
    void                     *data,
    size_t                    offset,
    size_t                    size
) {
    if (!is_opennpu_buffer(buffer)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (size > 0U && !data) {
        ctx->last_error = GGML_OPENNPU_ERR_ARG;
        return;
    }
    size_t t_off = 0U;
    if (!buf_tensor_span(ctx, tensor, offset, size, &t_off)) {
        ctx->last_error = GGML_OPENNPU_ERR_BOUNDS;
        return;
    }
    if (size == 0U) {
        ctx->last_error = GGML_OPENNPU_OK;
        return;
    }

    /* If tensor is Q4_0 and overlaps ANY repacked W4 region, require exact geometry + complete upload */
    if (tensor->type == GGML_TYPE_Q4_0) {
        const opennpu_repack_entry_t *re = buf_find_repack_for_tensor(ctx, tensor);
        if (re != NULL) {
            if (!re->complete || offset != 0U || size != re->w4_bytes || re->n_slices == 0U) {
                ctx->last_error = GGML_OPENNPU_ERR_REPACK;
                return;
            }
            size_t slice_bytes = re->w4_bytes / re->n_slices;
            /* Invalidate the complete repacked region before CPU unpack, as
             * for a raw read of mutable device-written storage. */
            if (!ctx->is_weight_buffer && !ctx->mock_mode &&
                ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER &&
                buf_sync_range(ctx, re->base_offset, re->w4_bytes, OPENNPU_SYNC_TO_CPU, false) != 0) {
                ctx->last_error = GGML_OPENNPU_ERR_IO;
                return;
            }
            uint8_t *dst_u8 = (uint8_t *)data;
            for (size_t s = 0U; s < re->n_slices; ++s) {
                int rc = unpack_w4_g32_to_q4_0(
                    ctx->base + re->base_offset + s * slice_bytes, slice_bytes,
                    re->n_rows, re->k_cols,
                    dst_u8 + s * slice_bytes, slice_bytes
                );
                if (rc != OPENNPU_REPACK_OK) {
                    ctx->last_error = GGML_OPENNPU_ERR_REPACK;
                    return;
                }
            }
            ctx->last_error = GGML_OPENNPU_OK;
            return;
        }
        if (buf_has_overlapping_repack(ctx, t_off + offset, size)) {
            /* Fail closed: geometry-mismatched Q4 alias must not read raw W4 bytes */
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return;
        }
    }

    if (!ctx->is_weight_buffer && !ctx->mock_mode && ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        if (buf_sync_range(ctx, t_off + offset, size, OPENNPU_SYNC_TO_CPU, false) != 0) {
            ctx->last_error = GGML_OPENNPU_ERR_IO;
            return;
        }
    }
    memcpy(data, ctx->base + t_off + offset, size);
    ctx->last_error = GGML_OPENNPU_OK;
}

static bool resolve_tensor_buffer(
    const struct ggml_tensor *t,
    ggml_backend_buffer_t    *out_buf
);

static bool opennpu_buf_cpy_tensor(
    ggml_backend_buffer_t     buffer,
    const struct ggml_tensor *src,
    struct ggml_tensor       *dst
) {
    if (!is_opennpu_buffer(buffer) || !src || !dst || src->type != dst->type) return false;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (ctx->ro_locked) {
        ctx->ro_write_rejects++;
        ctx->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
        return false;
    }
    if (!tensor_is_contiguous_strict(src) || !tensor_is_contiguous_strict(dst)) {
        return false;
    }
    size_t n_src = 0U, n_dst = 0U;
    if (!tensor_nbytes_checked(src, &n_src) || !tensor_nbytes_checked(dst, &n_dst) ||
        n_src != n_dst) {
        return false;
    }
    if (!src->data || !dst->data) return false;
    if (src->type == GGML_TYPE_Q4_0) {
        return false;
    }
    /* Use resolve_tensor_buffer() so parent-view containment & cycles are enforced consistently */
    ggml_backend_buffer_t src_buf = NULL;
    if (!resolve_tensor_buffer(src, &src_buf)) {
        return false;
    }
    if (src_buf != NULL) {
        if (is_opennpu_buffer(src_buf)) {
            opennpu_buf_ctx_t *sctx = (opennpu_buf_ctx_t *)src_buf->context;
            size_t s_off = 0U;
            if (!buf_tensor_span(sctx, src, 0U, n_src, &s_off)) {
                return false;
            }
            if (!sctx->is_weight_buffer && !sctx->mock_mode &&
                sctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
                if (buf_sync_range(sctx, s_off, n_src, OPENNPU_SYNC_TO_CPU, false) != 0) {
                    return false;
                }
            }
        } else if (!src_buf->buft || !ggml_backend_buft_is_host(src_buf->buft)) {
            return false;
        }
    }
    opennpu_buf_set_tensor(buffer, dst, src->data, 0U, n_dst);
    return ctx->last_error == GGML_OPENNPU_OK;
}

static void opennpu_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (!is_opennpu_buffer(buffer)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (ctx->ro_locked) {
        ctx->ro_write_rejects++;
        ctx->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
        return;
    }
    buf_free_repack_entries(ctx);
    if (ctx->base && ctx->logical_size > 0U) {
        memset(ctx->base, value, ctx->logical_size);
        (void)buf_mark_dirty(ctx, 0U, ctx->logical_size);
    }
    ctx->last_error = GGML_OPENNPU_OK;
}

static void opennpu_buf_reset(ggml_backend_buffer_t buffer) {
    if (!is_opennpu_buffer(buffer)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (ctx->ro_locked) {
        ctx->ro_write_rejects++;
        ctx->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
        return;
    }
    buf_free_repack_entries(ctx);
    ctx->last_error = GGML_OPENNPU_OK;
}

static const struct ggml_backend_buffer_i g_opennpu_buffer_i = {
    /* .free_buffer   = */ opennpu_buf_free_buffer,
    /* .get_base      = */ opennpu_buf_get_base,
    /* .init_tensor   = */ opennpu_buf_init_tensor,
    /* .memset_tensor = */ opennpu_buf_memset_tensor,
    /* .set_tensor    = */ opennpu_buf_set_tensor,
    /* .get_tensor    = */ opennpu_buf_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ opennpu_buf_cpy_tensor,
    /* .clear         = */ opennpu_buf_clear,
    /* .reset         = */ opennpu_buf_reset,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL
};

/* Core zero-copy buffer allocator supporting 40/48-bit 3-pool, udmabuf, and mock */
static ggml_backend_buffer_t alloc_opennpu_buffer_ex(
    ggml_backend_buffer_type_t   buft,
    const ggml_opennpu_config_t *cfg,
    size_t                       size,
    bool                         is_weight,
    uint32_t                     explicit_ro_slots
) {
    if (!buft || !cfg || !validate_config(cfg) || size == 0U) return NULL;
    size_t max_sz = (cfg->mem_backend == OPENNPU_MEM_BACKEND_DRIVER)
                        ? (size_t)((uint64_t)OPENNPU_MAX_SLOTS * OPENNPU_SEG_SIZE)
                        : (size_t)OPENNPU_UDMABUF_MAX;
    if (size > max_sz) return NULL;

    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)calloc(1U, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->mem_backend      = cfg->mem_backend;
    ctx->mock_mode        = cfg->mock_mode;
    ctx->pa_w             = cfg->pa_w;
    ctx->is_weight_buffer = is_weight;
    ctx->ro_locked        = false;
    ctx->dma_quiescent    = true;
    ctx->owns_udma_lock   = false;
    ctx->logical_size     = size;
    ctx->mem_fd           = -1;
    ctx->udma_fd          = -1;
    ctx->last_error       = GGML_OPENNPU_OK;

    if (cfg->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        uint64_t slots64 = ((uint64_t)size + OPENNPU_SEG_SIZE - 1ULL) >> OPENNPU_SEG_SHIFT;
        if (slots64 == 0ULL || slots64 > OPENNPU_MAX_SLOTS) {
            free(ctx);
            return NULL;
        }
        uint32_t num_slots = (uint32_t)slots64;
        uint32_t ro_slots  = is_weight ? num_slots
                                       : ((explicit_ro_slots <= num_slots) ? explicit_ro_slots : num_slots);

        if (cfg->mock_mode) {
            size_t bsz = 0U;
            if (!align_up_sz(size, 4096U, &bsz)) {
                free(ctx);
                return NULL;
            }
            void *ptr = NULL;
            if (posix_memalign(&ptr, 4096U, bsz) != 0 || !ptr) {
                free(ctx);
                return NULL;
            }
            memset(ptr, 0, bsz);
            ctx->base = (uint8_t *)ptr;
            ctx->backing_size = bsz;
            ctx->slots.count = num_slots;
            ctx->slots.pa_w  = cfg->pa_w;
            for (uint32_t i = 0U; i < num_slots; ++i) {
                /*
                 * Disjoint 40-bit 3-pool geometry across concurrent allocations (zero PA collisions):
                 *   - RO slots -> Pool 3 High DDR (>= 0x8_0000_0000)
                 *   - RW slots -> Pool 1 Low CMA (0x37..0x46), Pool 2 Low Page (0x20..0x35),
                 *                 overflow -> Pool 3 High DDR (>= 0x8_0000_0000)
                 */
                bool slot_ro = (i < ro_slots);
                uint64_t pa = 0ULL;
                uint32_t pk = OPENNPU_POOL_LOW_CMA;
                if (slot_ro) {
                    uint32_t hi_idx = atomic_fetch_add(&g_mock_high_ddr_slot, 1U);
                    pa = OPENNPU_HIGH_DDR_BASE + ((uint64_t)hi_idx << OPENNPU_SEG_SHIFT);
                    pk = OPENNPU_POOL_HIGH_DDR;
                } else {
                    uint32_t cma_idx = atomic_load(&g_mock_low_cma_slot);
                    uint32_t lp_idx  = atomic_load(&g_mock_low_page_slot);
                    if (cma_idx < OPENNPU_MOCK_LOW_CMA_SLOTS &&
                        atomic_compare_exchange_strong(&g_mock_low_cma_slot, &cma_idx, cma_idx + 1U)) {
                        pa = OPENNPU_LOW_CMA_BASE + ((uint64_t)cma_idx << OPENNPU_SEG_SHIFT);
                        pk = OPENNPU_POOL_LOW_CMA;
                    } else if (lp_idx < OPENNPU_MOCK_LOW_PAGE_SLOTS &&
                               atomic_compare_exchange_strong(&g_mock_low_page_slot, &lp_idx, lp_idx + 1U)) {
                        pa = OPENNPU_LOW_PAGE_BASE + ((uint64_t)lp_idx << OPENNPU_SEG_SHIFT);
                        pk = OPENNPU_POOL_LOW_PAGE;
                    } else {
                        uint32_t hi_idx = atomic_fetch_add(&g_mock_high_ddr_slot, 1U);
                        pa = OPENNPU_HIGH_DDR_BASE + ((uint64_t)hi_idx << OPENNPU_SEG_SHIFT);
                        pk = OPENNPU_POOL_HIGH_DDR;
                    }
                }
                uint32_t ent = 0U;
                if ((pa & OPENNPU_SEG_MASK) != 0ULL ||
                    opennpu_encode_mmu_entry(pa, slot_ro ? 1 : 0, cfg->pa_w, &ent) != 0) {
                    free(ctx->base);
                    free(ctx);
                    return NULL;
                }
                ctx->slots.slots[i].phys_addr = pa;
                ctx->slots.slots[i].dma_addr  = pa;
                ctx->slots.slots[i].slot_idx  = i;
                ctx->slots.slots[i].pool_kind = pk;
                ctx->slots.slots[i].flags     = slot_ro ? OPENNPU_SLOT_FLAG_RO : 0U;
                ctx->slots.slots[i].mmu_entry = ent;
            }
        } else {
            /* Real Linux /dev/opennpu_mem 40/48-bit 3-pool zero-copy contiguous VA mapping */
            ctx->mem_fd = open(cfg->mem_dev_path, O_RDWR | O_CLOEXEC);
            if (ctx->mem_fd < 0) {
                free(ctx);
                return NULL;
            }
            struct opennpu_alloc_req areq = {
                .num_slots = num_slots,
                .ro_slots  = ro_slots,
                .pa_w      = cfg->pa_w,
                .flags     = 0U,
                .allocated_slots = 0U
            };
            if (ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_ALLOC, &areq) != 0 ||
                areq.allocated_slots != num_slots) {
                (void)close(ctx->mem_fd);
                free(ctx);
                return NULL;
            }
            ctx->mem_allocated = true;
            if (ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_GET_SLOTS, &ctx->slots) != 0 ||
                ctx->slots.count != num_slots || ctx->slots.pa_w != cfg->pa_w) {
                (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                (void)close(ctx->mem_fd);
                free(ctx);
                return NULL;
            }
            /* Validate EVERY returned slot PA alignment, pool-specific address range, uniqueness & PA_W */
            for (uint32_t i = 0U; i < num_slots; ++i) {
                uint64_t pa = ctx->slots.slots[i].phys_addr;
                uint32_t pk = ctx->slots.slots[i].pool_kind;
                uint32_t ent = 0U;
                bool exp_ro = (i < ro_slots);
                bool got_ro = (ctx->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U;
                bool pk_ok = false;
                if (pk == OPENNPU_POOL_LOW_CMA || pk == OPENNPU_POOL_LOW_PAGE) {
                    pk_ok = (pa < OPENNPU_LOW_DDR_LIMIT);
                } else if (pk == OPENNPU_POOL_HIGH_DDR) {
                    pk_ok = (pa >= OPENNPU_HIGH_DDR_BASE);
                }
                bool unique_ok = true;
                for (uint32_t j = 0U; j < i; ++j) {
                    if (ctx->slots.slots[j].phys_addr == pa) {
                        unique_ok = false;
                        break;
                    }
                }
                if (ctx->slots.slots[i].slot_idx != i || got_ro != exp_ro || !pk_ok || !unique_ok ||
                    (pa & OPENNPU_SEG_MASK) != 0ULL ||
                    opennpu_encode_mmu_entry(pa, exp_ro ? 1 : 0, cfg->pa_w, &ent) != 0) {
                    (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                    (void)close(ctx->mem_fd);
                    free(ctx);
                    return NULL;
                }
                ctx->slots.slots[i].mmu_entry = ent;
            }
            size_t total_map = 0U;
            if (!checked_mul_sz((size_t)num_slots, (size_t)OPENNPU_SEG_SIZE, &total_map)) {
                (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                (void)close(ctx->mem_fd);
                free(ctx);
                return NULL;
            }
            void *va = NULL;
            if (num_slots == 1U) {
                /* Single-slot buffer (compute, KV, fixture): direct mmap without PROT_NONE/MAP_FIXED */
                va = mmap(NULL, (size_t)OPENNPU_SEG_SIZE, PROT_READ | PROT_WRITE,
                          MAP_SHARED, ctx->mem_fd, 0);
                if (va == MAP_FAILED) {
                    (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                    (void)close(ctx->mem_fd);
                    free(ctx);
                    return NULL;
                }
            } else {
                va = mmap(NULL, total_map, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (va == MAP_FAILED) {
                    (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                    (void)close(ctx->mem_fd);
                    free(ctx);
                    return NULL;
                }
                for (uint32_t i = 0U; i < num_slots; ++i) {
                    void *dst_va = (uint8_t *)va + (size_t)i * (size_t)OPENNPU_SEG_SIZE;
                    void *sm = mmap(dst_va, (size_t)OPENNPU_SEG_SIZE, PROT_READ | PROT_WRITE,
                                    MAP_SHARED | MAP_FIXED, ctx->mem_fd,
                                    (off_t)((uint64_t)i << OPENNPU_SEG_SHIFT));
                    if (sm == MAP_FAILED || sm != dst_va) {
                        (void)munmap(va, total_map);
                        (void)ioctl(ctx->mem_fd, OPENNPU_MEM_IOC_FREE);
                        (void)close(ctx->mem_fd);
                        free(ctx);
                        return NULL;
                    }
                }
            }
            ctx->base = (uint8_t *)va;
            ctx->backing_size = total_map;
        }
    } else {
        /* Legacy udmabuf backend (<= 560 MiB low DDR < 0x80000000); exclusive ownership on real HW */
        size_t bsz = 0U;
        if (!align_up_sz(size, 4096U, &bsz) || bsz > OPENNPU_UDMABUF_MAX) {
            free(ctx);
            return NULL;
        }
        if (cfg->mock_mode) {
            void *ptr = NULL;
            if (posix_memalign(&ptr, 4096U, bsz) != 0 || !ptr) {
                free(ctx);
                return NULL;
            }
            memset(ptr, 0, bsz);
            ctx->base = (uint8_t *)ptr;
            ctx->backing_size = bsz;
            uint64_t step = (bsz + 0xFFFULL) & ~0xFFFULL;
            uint64_t pa = atomic_fetch_add(&g_mock_udma_cursor, step);
            if (pa >= OPENNPU_LOW_DDR_LIMIT || step > OPENNPU_LOW_DDR_LIMIT - pa) {
                atomic_store(&g_mock_udma_cursor, 0x36400000ULL + step);
                pa = 0x36400000ULL;
            }
            ctx->udma_phys = pa;
        } else {
            pthread_mutex_lock(&g_udma_mutex);
            if (g_udma_in_use) {
                pthread_mutex_unlock(&g_udma_mutex);
                free(ctx);
                return NULL;
            }
            g_udma_in_use = true;
            pthread_mutex_unlock(&g_udma_mutex);
            ctx->owns_udma_lock = true;

            char pbuf[64], sbuf[64];
            uint64_t phys = 0ULL, cap = 0ULL;
            if (!read_sysfs_text(cfg->udmabuf_phys_file, pbuf, sizeof(pbuf)) ||
                !parse_u64_strict(pbuf, &phys, 16) ||
                phys >= OPENNPU_LOW_DDR_LIMIT || (phys & 0xFFFU) != 0ULL ||
                (uint64_t)bsz > OPENNPU_LOW_DDR_LIMIT - phys) {
                pthread_mutex_lock(&g_udma_mutex);
                g_udma_in_use = false;
                pthread_mutex_unlock(&g_udma_mutex);
                free(ctx);
                return NULL;
            }
            if (!read_sysfs_text(cfg->udmabuf_size_file, sbuf, sizeof(sbuf)) ||
                !parse_u64_strict(sbuf, &cap, 10) || cap < (uint64_t)bsz) {
                pthread_mutex_lock(&g_udma_mutex);
                g_udma_in_use = false;
                pthread_mutex_unlock(&g_udma_mutex);
                free(ctx);
                return NULL;
            }
            ctx->udma_fd = open(cfg->udmabuf_path, O_RDWR | O_SYNC);
            if (ctx->udma_fd < 0) {
                pthread_mutex_lock(&g_udma_mutex);
                g_udma_in_use = false;
                pthread_mutex_unlock(&g_udma_mutex);
                free(ctx);
                return NULL;
            }
            void *m = mmap(NULL, bsz, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->udma_fd, 0);
            if (m == MAP_FAILED) {
                (void)close(ctx->udma_fd);
                pthread_mutex_lock(&g_udma_mutex);
                g_udma_in_use = false;
                pthread_mutex_unlock(&g_udma_mutex);
                free(ctx);
                return NULL;
            }
            ctx->base = (uint8_t *)m;
            ctx->backing_size = bsz;
            ctx->udma_phys = phys;
        }
        ctx->slots.count = 1U;
        ctx->slots.pa_w  = 32U;
        ctx->slots.slots[0].phys_addr = ctx->udma_phys;
        ctx->slots.slots[0].dma_addr  = ctx->udma_phys;
        ctx->slots.slots[0].slot_idx  = 0U;
        ctx->slots.slots[0].pool_kind = OPENNPU_POOL_LOW_CMA;
        ctx->slots.slots[0].flags     = is_weight ? OPENNPU_SLOT_FLAG_RO : 0U;
    }

    if (ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        atomic_fetch_add(&g_active_opennpu_mem_bytes, ctx->backing_size);
    } else {
        atomic_fetch_add(&g_active_udma_bytes, ctx->backing_size);
    }

    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, g_opennpu_buffer_i, ctx, size);
    if (!buf) {
        struct ggml_backend_buffer dummy;
        memset(&dummy, 0, sizeof(dummy));
        dummy.context = ctx;
        opennpu_buf_free_buffer(&dummy);
        return NULL;
    }
    if (is_weight) {
        buf->usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    }
    return buf;
}

static ggml_backend_buffer_t alloc_opennpu_buffer_impl(
    ggml_backend_buffer_type_t   buft,
    const ggml_opennpu_config_t *cfg,
    size_t                       size,
    bool                         is_weight
) {
    return alloc_opennpu_buffer_ex(buft, cfg, size, is_weight, 0U);
}

static const char *opennpu_buft_get_name(ggml_backend_buffer_type_t buft) {
    if (!buft || !buft->context) return "OpenNPU";
    const opennpu_buft_ctx_t *bc = (const opennpu_buft_ctx_t *)buft->context;
    return bc->is_weight_buft ? "OpenNPU-RO-Weights" : "OpenNPU";
}

static ggml_backend_buffer_t opennpu_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft,
    size_t                     size
) {
    if (!buft || !buft->context) return NULL;
    const opennpu_buft_ctx_t *bc = (const opennpu_buft_ctx_t *)buft->context;
    return alloc_opennpu_buffer_impl(buft, &bc->cfg, size, bc->is_weight_buft);
}

static size_t opennpu_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return OPENNPU_TENSOR_ALIGN;
}

static size_t opennpu_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    if (!buft || !buft->context) return (size_t)OPENNPU_UDMABUF_MAX;
    const opennpu_buft_ctx_t *bc = (const opennpu_buft_ctx_t *)buft->context;
    if (bc->cfg.mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        uint64_t cap = (uint64_t)OPENNPU_MAX_SLOTS * OPENNPU_SEG_SIZE;
        return (cap > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)cap;
    }
    return (size_t)OPENNPU_UDMABUF_MAX;
}

static size_t opennpu_buft_get_alloc_size(
    ggml_backend_buffer_type_t buft,
    const struct ggml_tensor  *tensor
) {
    (void)buft;
    if (!tensor) return 0U;
    size_t nb = 0U;
    if (!tensor_storage_extent_checked(tensor, &nb)) return 0U;
    if (tensor->type == GGML_TYPE_Q4_0 &&
        tensor->ne[0] > 0 && tensor->ne[1] > 0 &&
        (tensor->ne[0] % (int64_t)OPENNPU_W4_PANEL_K_STEP) == 0 &&
        (tensor->ne[1] % (int64_t)OPENNPU_W4_PANEL_COLS) == 0) {
        size_t slice_w4 = 0U, n_slices = 0U, total_w4 = 0U;
        if (opennpu_w4_g32_bytes((size_t)tensor->ne[1], (size_t)tensor->ne[0], &slice_w4) == OPENNPU_REPACK_OK &&
            checked_mul_sz((size_t)tensor->ne[2], (size_t)tensor->ne[3], &n_slices) &&
            checked_mul_sz(slice_w4, n_slices, &total_w4)) {
            if (total_w4 > nb) nb = total_w4;
        }
    }
    size_t aligned = 0U;
    return align_up_sz(nb, OPENNPU_TENSOR_ALIGN, &aligned) ? aligned : 0U;
}

static bool opennpu_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void)buft;
    /* Dedicated NPU DMA segments with W4-g32 repacked layout: NOT standard CPU host layout */
    return false;
}

static const struct ggml_backend_buffer_type_i g_opennpu_buft_i = {
    /* .get_name         = */ opennpu_buft_get_name,
    /* .alloc_buffer     = */ opennpu_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ opennpu_buft_get_alignment,
    /* .get_max_size     = */ opennpu_buft_get_max_size,
    /* .get_alloc_size   = */ opennpu_buft_get_alloc_size,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ opennpu_buft_is_host
};

/* =========================================================================
 * Honest supports_op() Dispatch Table (Zero Silent Corruption)
 * ========================================================================= */
static bool is_f32_or_bf16(enum ggml_type t) {
    return (t == GGML_TYPE_F32 || t == GGML_TYPE_BF16);
}

static bool shapes_equal(const struct ggml_tensor *a, const struct ggml_tensor *b) {
    if (!a || !b) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d]) return false;
    }
    return true;
}

static bool opennpu_device_supports_op(
    ggml_backend_dev_t        dev,
    const struct ggml_tensor *op
) {
    (void)dev;
    if (!op) return false;

    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (op->ne[d] <= 0) return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor *w = op->src[0];
            const struct ggml_tensor *x = op->src[1];
            if (!w || !x) return false;
            if (!tensor_is_contiguous_strict(w) ||
                !tensor_is_contiguous_strict(x) ||
                !tensor_is_contiguous_strict(op)) {
                return false;
            }
            if (!(w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q8_0 ||
                  w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32)) {
                return false;
            }
            if (!is_f32_or_bf16(x->type) || !is_f32_or_bf16(op->type)) {
                return false;
            }
            /* Shape contract: W[K, N, b02, b03], X[K, M, b12, b13] -> Y[N, M, b12, b13] */
            if (w->ne[0] != x->ne[0] ||
                op->ne[0] != w->ne[1] ||
                op->ne[1] != x->ne[1] ||
                op->ne[2] != x->ne[2] ||
                op->ne[3] != x->ne[3]) {
                return false;
            }
            if (x->ne[2] % w->ne[2] != 0 || x->ne[3] % w->ne[3] != 0) {
                return false;
            }
            /* Hardware tile geometry for quantized weights */
            if (w->type == GGML_TYPE_Q4_0) {
                if (w->ne[0] < (int64_t)OPENNPU_W4_PANEL_K_STEP ||
                    (w->ne[0] % (int64_t)OPENNPU_W4_PANEL_K_STEP) != 0 ||
                    w->ne[1] < (int64_t)OPENNPU_W4_PANEL_COLS ||
                    (w->ne[1] % (int64_t)OPENNPU_W4_PANEL_COLS) != 0) {
                    return false;
                }
            } else if (w->type == GGML_TYPE_Q8_0) {
                if (w->ne[0] < (int64_t)OPENNPU_Q8_0_GROUP_SIZE ||
                    (w->ne[0] % (int64_t)OPENNPU_Q8_0_GROUP_SIZE) != 0) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor *x = op->src[0];
            if (!x) return false;
            if (!is_f32_or_bf16(x->type) || !is_f32_or_bf16(op->type)) return false;
            if (!shapes_equal(x, op) ||
                !tensor_is_contiguous_strict(x) ||
                !tensor_is_contiguous_strict(op)) {
                return false;
            }
            float eps = read_op_param_f32(op, 0);
            return isfinite(eps) && eps >= 0.0f;
        }

        case GGML_OP_ROPE: {
            const struct ggml_tensor *x   = op->src[0];
            const struct ggml_tensor *pos = op->src[1];
            const struct ggml_tensor *ff  = op->src[2];
            if (!x || !pos) return false;
            if (!is_f32_or_bf16(x->type) || !is_f32_or_bf16(op->type) ||
                pos->type != GGML_TYPE_I32) {
                return false;
            }
            if (!shapes_equal(x, op) ||
                !tensor_is_contiguous_strict(x) ||
                !tensor_is_contiguous_strict(pos) ||
                !tensor_is_contiguous_strict(op)) {
                return false;
            }
            if (pos->ne[0] < x->ne[2]) return false;
            int32_t n_dims = op->op_params[1];
            int32_t mode   = op->op_params[2];
            if (n_dims <= 0 || (n_dims & 1) != 0 || (int64_t)n_dims > x->ne[0]) {
                return false;
            }
            /* Standard Normal (0) and NeoX (2) rotary modes only */
            if (mode != 0 && mode != 2) return false;
            float freq_base  = read_op_param_f32(op, 4);
            float freq_scale = read_op_param_f32(op, 5);
            if (!isfinite(freq_base) || (freq_base != 0.0f && freq_base <= 0.0f)) return false;
            if (!isfinite(freq_scale) || (freq_scale != 0.0f && freq_scale <= 0.0f)) return false;
            /* Reject unimplemented YaRN / extended-context rotation parameters */
            for (int p_i = 6; p_i <= 10; ++p_i) {
                if (op->op_params[p_i] != 0) return false;
            }
            if (ff != NULL) {
                if (ff->type != GGML_TYPE_F32 ||
                    !tensor_is_contiguous_strict(ff) ||
                    ff->ne[0] < (int64_t)(n_dims / 2) ||
                    ff->ne[1] != 1 || ff->ne[2] != 1 || ff->ne[3] != 1) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor *x     = op->src[0];
            const struct ggml_tensor *mask  = op->src[1];
            const struct ggml_tensor *sinks = op->src[2];
            if (!x || sinks != NULL) return false;
            if (!is_f32_or_bf16(x->type) || !is_f32_or_bf16(op->type)) return false;
            if (!shapes_equal(x, op) ||
                !tensor_is_contiguous_strict(x) ||
                !tensor_is_contiguous_strict(op)) {
                return false;
            }
            if (mask != NULL) {
                if (!is_f32_or_bf16(mask->type) || !tensor_is_contiguous_strict(mask)) {
                    return false;
                }
                if (mask->ne[0] != x->ne[0] || mask->ne[1] < x->ne[1] ||
                    (mask->ne[2] != 1 && mask->ne[2] != x->ne[2]) ||
                    (mask->ne[3] != 1 && mask->ne[3] != x->ne[3])) {
                    return false;
                }
            }
            float scale = read_op_param_f32(op, 0);
            float max_bias = read_op_param_f32(op, 1);
            if (!isfinite(scale) || scale <= 0.0f || !isfinite(max_bias) || max_bias != 0.0f) {
                return false;
            }
            return true;
        }

        case GGML_OP_UNARY: {
            const struct ggml_tensor *x = op->src[0];
            if (!x) return false;
            enum ggml_unary_op uop = ggml_get_unary_op(op);
            if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_GELU) {
                return false;
            }
            if (!is_f32_or_bf16(x->type) || !is_f32_or_bf16(op->type)) return false;
            return shapes_equal(x, op) &&
                   tensor_is_contiguous_strict(x) &&
                   tensor_is_contiguous_strict(op);
        }

        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const struct ggml_tensor *a = op->src[0];
            const struct ggml_tensor *b = op->src[1];
            if (!a || !b) return false;
            if (!is_f32_or_bf16(a->type) || !is_f32_or_bf16(b->type) || !is_f32_or_bf16(op->type)) {
                return false;
            }
            if (!shapes_equal(a, op) ||
                !tensor_is_contiguous_strict(a) ||
                !tensor_is_contiguous_strict(b) ||
                !tensor_is_contiguous_strict(op)) {
                return false;
            }
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                if (b->ne[d] <= 0 || (a->ne[d] % b->ne[d]) != 0) return false;
            }
            if (op->data) {
                size_t ob = 0U, ab = 0U, bb = 0U;
                if (!tensor_nbytes_checked(op, &ob) || !tensor_nbytes_checked(a, &ab) ||
                    !tensor_nbytes_checked(b, &bb)) {
                    return false;
                }
                if (a->data && opennpu_ranges_overlap(a->data, ab, op->data, ob) &&
                    !(a->data == op->data && a->type == op->type)) {
                    return false;
                }
                if (b->data && opennpu_ranges_overlap(b->data, bb, op->data, ob)) {
                    if (!shapes_equal(b, op) || !(b->data == op->data && b->type == op->type)) {
                        return false;
                    }
                }
            }
            return true;
        }

        case GGML_OP_CPY: {
            const struct ggml_tensor *src = op->src[0];
            if (!src) return false;
            if (!is_f32_or_bf16(src->type) || !is_f32_or_bf16(op->type)) return false;
            if (!tensor_is_contiguous_strict(src) || !tensor_is_contiguous_strict(op)) {
                return false;
            }
            if (ggml_nelements(src) <= 0 || ggml_nelements(src) != ggml_nelements(op)) {
                return false;
            }
            if (src->data && op->data) {
                size_t sb = 0U, db = 0U;
                if (!tensor_nbytes_checked(src, &sb) || !tensor_nbytes_checked(op, &db)) {
                    return false;
                }
                if (opennpu_ranges_overlap(src->data, sb, op->data, db) &&
                    !(src->data == op->data && src->type == op->type)) {
                    return false;
                }
            }
            return true;
        }

        default:
            return false;
    }
}

/* =========================================================================
 * Deterministic Mock Reference Kernels (Consumes Real Repacked W4-g32!)
 * ========================================================================= */
static float load_elem_f32(const struct ggml_tensor *t, size_t idx) {
    const uint8_t *p = (const uint8_t *)t->data;
    if (t->type == GGML_TYPE_F32) {
        float v = 0.0f;
        memcpy(&v, p + idx * 4U, sizeof(v));
        return v;
    }
    uint16_t b = opennpu_load_le16(p + idx * 2U);
    return opennpu_bf16_to_fp32(b);
}

static void store_elem_f32(struct ggml_tensor *t, size_t idx, float v) {
    uint8_t *p = (uint8_t *)t->data;
    if (t->type == GGML_TYPE_F32) {
        memcpy(p + idx * 4U, &v, sizeof(v));
        return;
    }
    uint16_t b = opennpu_fp32_to_bf16_rne(v);
    opennpu_store_le16(p + idx * 2U, b);
}

static bool resolve_tensor_buffer(
    const struct ggml_tensor *t,
    ggml_backend_buffer_t    *out_buf
) {
    if (!t || !out_buf) return false;
    *out_buf = NULL;
    const struct ggml_tensor *cur = t;
    for (int hop = 0; hop < 16 && cur != NULL; ++hop) {
        if (cur->view_src != NULL) {
            const struct ggml_tensor *parent = cur->view_src;
            size_t cur_ext = 0U, par_ext = 0U;
            if (!cur->data || !parent->data ||
                !tensor_storage_extent_checked(cur, &cur_ext) ||
                !tensor_storage_extent_checked(parent, &par_ext) ||
                cur->view_offs > par_ext || cur_ext > par_ext - cur->view_offs ||
                (uintptr_t)cur->data != (uintptr_t)parent->data + cur->view_offs) {
                return false;
            }
        }
        if (*out_buf == NULL && cur->buffer != NULL) {
            *out_buf = cur->buffer;
        }
        cur = cur->view_src;
    }
    return (cur == NULL); /* False on cycle or >16 view depth */
}

static bool tensor_backing_valid(const struct ggml_tensor *t) {
    if (!t || !t->data) return false;
    size_t nb = 0U;
    if (!tensor_storage_extent_checked(t, &nb)) return false;
    ggml_backend_buffer_t buf = NULL;
    if (!resolve_tensor_buffer(t, &buf)) return false;
    if (buf != NULL) {
        if (is_opennpu_buffer(buf)) {
            opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buf->context;
            size_t off = 0U;
            if (!buf_tensor_span(ctx, t, 0U, nb, &off)) return false;
        } else {
            /* Foreign device buffers MUST be host-accessible before direct CPU reads */
            if (!buf->buft || !ggml_backend_buft_is_host(buf->buft)) {
                return false;
            }
        }
    }
    return true;
}

static void invalidate_repacks_for_tensor_dst(const struct ggml_tensor *dst) {
    if (!dst || !dst->data) return;
    ggml_backend_buffer_t buf = NULL;
    if (!resolve_tensor_buffer(dst, &buf) || !buf || !is_opennpu_buffer(buf)) return;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buf->context;
    size_t nb = 0U, off = 0U;
    if (tensor_storage_extent_checked(dst, &nb) && buf_tensor_span(ctx, dst, 0U, nb, &off)) {
        buf_invalidate_overlapping_repacks(ctx, off, nb);
    }
}

static bool eval_mock_node(struct ggml_tensor *op) {
    if (!op) return false;
    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE ||
        op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE ||
        op->op == GGML_OP_TRANSPOSE) {
        return true;
    }
    if (!tensor_backing_valid(op)) return false;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (op->src[s] != NULL && !tensor_backing_valid(op->src[s])) {
            return false;
        }
    }
    invalidate_repacks_for_tensor_dst(op);

    switch (op->op) {
        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor *w = op->src[0];
            const struct ggml_tensor *x = op->src[1];
            if (!w || !x || !w->data || !x->data) return false;
            const size_t K = (size_t)w->ne[0];
            const size_t N = (size_t)w->ne[1];
            const size_t M = (size_t)x->ne[1];
            const size_t b02 = (size_t)w->ne[2], b03 = (size_t)w->ne[3];
            const size_t b12 = (size_t)x->ne[2], b13 = (size_t)x->ne[3];
            const size_t r2 = b12 / b02;
            const size_t r3 = b13 / b03;

            size_t w_slice_elems = 0U;
            if (!checked_mul_sz(N, K, &w_slice_elems)) return false;

            float *w_deq = NULL;
            const uint8_t *w_repacked = NULL;
            size_t w_repacked_bytes = 0U;
            bool is_repacked_w4 = false;

            size_t q_slice_bytes = 0U, w_slices = 0U, total_w_bytes = 0U;
            if (!checked_mul_sz(b02, b03, &w_slices)) return false;
            if (w->type == GGML_TYPE_Q4_0) {
                if (opennpu_q4_0_bytes(N, K, &q_slice_bytes) != OPENNPU_REPACK_OK ||
                    !checked_mul_sz(q_slice_bytes, w_slices, &total_w_bytes)) {
                    return false;
                }
                ggml_backend_buffer_t w_buf = NULL;
                if (!resolve_tensor_buffer(w, &w_buf)) return false;
                if (w_buf && is_opennpu_buffer(w_buf)) {
                    if (!ggml_backend_opennpu_buffer_get_repacked_w4(
                            w_buf, w, &w_repacked, &w_repacked_bytes) ||
                        w_repacked_bytes != total_w_bytes) {
                        /* Fail closed if Q4_0 tensor in OpenNPU buffer is incomplete or geometry mismatches */
                        return false;
                    }
                    is_repacked_w4 = true;
                }
                size_t alloc_b = 0U;
                if (!checked_mul_sz(w_slice_elems, sizeof(float), &alloc_b)) return false;
                w_deq = (float *)malloc(alloc_b);
                if (!w_deq) return false;
            } else if (w->type == GGML_TYPE_Q8_0) {
                size_t blk_cnt = 0U, alloc_b = 0U;
                if (!checked_mul_sz(N, K / OPENNPU_Q8_0_GROUP_SIZE, &blk_cnt) ||
                    !checked_mul_sz(blk_cnt, OPENNPU_Q8_0_BLOCK_BYTES, &q_slice_bytes) ||
                    !checked_mul_sz(w_slice_elems, sizeof(float), &alloc_b)) {
                    return false;
                }
                w_deq = (float *)malloc(alloc_b);
                if (!w_deq) return false;
            }

            size_t last_ws = SIZE_MAX;
            for (size_t i3 = 0U; i3 < b13; ++i3) {
                for (size_t i2 = 0U; i2 < b12; ++i2) {
                    size_t ws = (i3 / r3) * b02 + (i2 / r2);
                    size_t xs = i3 * b12 + i2;
                    if (w_deq && ws != last_ws) {
                        size_t slice_off = 0U;
                        if (!checked_mul_sz(ws, q_slice_bytes, &slice_off)) {
                            free(w_deq);
                            return false;
                        }
                        int rc = OPENNPU_REPACK_ERR_SHAPE;
                        if (w->type == GGML_TYPE_Q4_0) {
                            if (is_repacked_w4) {
                                rc = opennpu_dequant_w4_g32_to_fp32(
                                    w_repacked + slice_off, q_slice_bytes,
                                    N, K, w_deq, w_slice_elems
                                );
                            } else {
                                rc = opennpu_dequant_q4_0_to_fp32(
                                    (const uint8_t *)w->data + slice_off, q_slice_bytes,
                                    N, K, w_deq, w_slice_elems
                                );
                            }
                        } else if (w->type == GGML_TYPE_Q8_0) {
                            rc = opennpu_dequant_q8_0_to_fp32(
                                (const uint8_t *)w->data + slice_off, q_slice_bytes,
                                N, K, w_deq, w_slice_elems
                            );
                        }
                        if (rc != OPENNPU_REPACK_OK) {
                            free(w_deq);
                            return false;
                        }
                        last_ws = ws;
                    }

                    for (size_t m = 0U; m < M; ++m) {
                        size_t x_row = 0U, y_row = 0U, xm = 0U;
                        if (!checked_mul_sz(xs, M, &xm) || !checked_add_sz(xm, m, &xm) ||
                            !checked_mul_sz(xm, K, &x_row) || !checked_mul_sz(xm, N, &y_row)) {
                            free(w_deq);
                            return false;
                        }
                        for (size_t n = 0U; n < N; ++n) {
                            double acc = 0.0;
                            size_t w_base = 0U;
                            if (!w_deq) {
                                size_t wn = 0U;
                                if (!checked_mul_sz(ws, N, &wn) || !checked_add_sz(wn, n, &wn) ||
                                    !checked_mul_sz(wn, K, &w_base)) {
                                    free(w_deq);
                                    return false;
                                }
                            }
                            for (size_t k = 0U; k < K; ++k) {
                                float wv = w_deq ? w_deq[n * K + k]
                                                 : load_elem_f32(w, w_base + k);
                                float xv = load_elem_f32(x, x_row + k);
                                acc += (double)wv * (double)xv;
                            }
                            store_elem_f32(op, y_row + n, (float)acc);
                        }
                    }
                }
            }
            free(w_deq);
            return true;
        }

        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor *x = op->src[0];
            if (!x || !x->data) return false;
            float eps = read_op_param_f32(op, 0);
            size_t cols = (size_t)x->ne[0];
            size_t rows = 0U;
            if (!checked_mul_sz((size_t)x->ne[1], (size_t)x->ne[2], &rows) ||
                !checked_mul_sz(rows, (size_t)x->ne[3], &rows)) {
                return false;
            }
            for (size_t r = 0U; r < rows; ++r) {
                size_t r_base = 0U;
                if (!checked_mul_sz(r, cols, &r_base)) return false;
                double sq = 0.0;
                for (size_t c = 0U; c < cols; ++c) {
                    double v = (double)load_elem_f32(x, r_base + c);
                    sq += v * v;
                }
                double inv = 1.0 / sqrt(sq / (double)cols + (double)eps);
                for (size_t c = 0U; c < cols; ++c) {
                    float v = load_elem_f32(x, r_base + c);
                    store_elem_f32(op, r_base + c, (float)((double)v * inv));
                }
            }
            return true;
        }

        case GGML_OP_ROPE: {
            const struct ggml_tensor *x   = op->src[0];
            const struct ggml_tensor *pos = op->src[1];
            const struct ggml_tensor *ff  = op->src[2];
            if (!x || !pos || !x->data || !pos->data) return false;
            if (ff != NULL && !ff->data) return false;
            int32_t n_dims = op->op_params[1];
            int32_t mode   = op->op_params[2];
            float freq_base  = read_op_param_f32(op, 4);
            float freq_scale = read_op_param_f32(op, 5);
            if (freq_base == 0.0f)  freq_base  = 10000.0f;
            if (freq_scale == 0.0f) freq_scale = 1.0f;
            const uint8_t *pos_u8 = (const uint8_t *)pos->data;
            const uint8_t *ff_u8  = ff ? (const uint8_t *)ff->data : NULL;
            size_t ne0 = (size_t)x->ne[0], ne1 = (size_t)x->ne[1];
            size_t ne2 = (size_t)x->ne[2], ne3 = (size_t)x->ne[3];
            size_t half = (size_t)(n_dims / 2);

            for (size_t i3 = 0U; i3 < ne3; ++i3) {
                for (size_t i2 = 0U; i2 < ne2; ++i2) {
                    int32_t p_i32 = 0;
                    memcpy(&p_i32, pos_u8 + i2 * sizeof(int32_t), sizeof(int32_t));
                    double p_val = (double)p_i32 * (double)freq_scale;
                    for (size_t i1 = 0U; i1 < ne1; ++i1) {
                        size_t base = ((i3 * ne2 + i2) * ne1 + i1) * ne0;
                        for (size_t k = 0U; k < half; ++k) {
                            double inv_freq = pow((double)freq_base, -2.0 * (double)k / (double)n_dims);
                            if (ff_u8) {
                                float ff_val = 0.0f;
                                memcpy(&ff_val, ff_u8 + k * sizeof(float), sizeof(float));
                                if (!isfinite(ff_val) || ff_val <= 0.0f) {
                                    return false;
                                }
                                inv_freq /= (double)ff_val;
                            }
                            double theta = p_val * inv_freq;
                            double ct = cos(theta), st = sin(theta);
                            size_t idx0 = (mode == 2) ? (base + k)        : (base + 2U * k);
                            size_t idx1 = (mode == 2) ? (base + k + half) : (base + 2U * k + 1U);
                            double x0 = (double)load_elem_f32(x, idx0);
                            double x1 = (double)load_elem_f32(x, idx1);
                            store_elem_f32(op, idx0, (float)(x0 * ct - x1 * st));
                            store_elem_f32(op, idx1, (float)(x0 * st + x1 * ct));
                        }
                        for (size_t c = (size_t)n_dims; c < ne0; ++c) {
                            store_elem_f32(op, base + c, load_elem_f32(x, base + c));
                        }
                    }
                }
            }
            return true;
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor *x    = op->src[0];
            const struct ggml_tensor *mask = op->src[1];
            if (!x || !x->data) return false;
            if (mask != NULL && !mask->data) return false;
            float scale = read_op_param_f32(op, 0);
            if (!isfinite(scale) || scale <= 0.0f) return false;
            size_t cols = (size_t)x->ne[0];
            size_t ne1  = (size_t)x->ne[1];
            size_t ne2  = (size_t)x->ne[2];
            size_t ne3  = (size_t)x->ne[3];
            size_t tmp_bytes = 0U;
            if (!checked_mul_sz(cols, sizeof(double), &tmp_bytes)) return false;
            double *tmp = (double *)malloc(tmp_bytes);
            if (!tmp) return false;
            size_t m1 = mask ? (size_t)mask->ne[1] : 1U;
            size_t m2 = mask ? (size_t)mask->ne[2] : 1U;
            size_t m3 = mask ? (size_t)mask->ne[3] : 1U;
            for (size_t i3 = 0U; i3 < ne3; ++i3) {
                for (size_t i2 = 0U; i2 < ne2; ++i2) {
                    for (size_t i1 = 0U; i1 < ne1; ++i1) {
                        size_t r = (i3 * ne2 + i2) * ne1 + i1;
                        size_t r_base = r * cols;
                        size_t mr_base = 0U;
                        if (mask) {
                            size_t mr = ((i3 % m3) * m2 + (i2 % m2)) * m1 + i1;
                            mr_base = mr * cols;
                        }
                        double mx = -INFINITY;
                        for (size_t c = 0U; c < cols; ++c) {
                            double v = (double)load_elem_f32(x, r_base + c) * (double)scale;
                            if (mask) {
                                v += (double)load_elem_f32(mask, mr_base + c);
                            }
                            tmp[c] = v;
                            if (v > mx) mx = v;
                        }
                        if (!isfinite(mx)) {
                            free(tmp);
                            return false;
                        }
                        double sum = 0.0;
                        for (size_t c = 0U; c < cols; ++c) {
                            tmp[c] = exp(tmp[c] - mx);
                            sum += tmp[c];
                        }
                        double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
                        for (size_t c = 0U; c < cols; ++c) {
                            store_elem_f32(op, r_base + c, (float)(tmp[c] * inv));
                        }
                    }
                }
            }
            free(tmp);
            return true;
        }

        case GGML_OP_UNARY: {
            const struct ggml_tensor *x = op->src[0];
            if (!x || !x->data) return false;
            enum ggml_unary_op uop = ggml_get_unary_op(op);
            size_t n = (size_t)ggml_nelements(op);
            const double k_sqrt_2_over_pi = 0.7978845608028654;
            for (size_t i = 0U; i < n; ++i) {
                double v = (double)load_elem_f32(x, i);
                double y = 0.0;
                if (uop == GGML_UNARY_OP_SILU) {
                    y = v / (1.0 + exp(-v));
                } else {
                    /* GELU (tanh approximation matching ggml) */
                    y = 0.5 * v * (1.0 + tanh(k_sqrt_2_over_pi * (v + 0.044715 * v * v * v)));
                }
                store_elem_f32(op, i, (float)y);
            }
            return true;
        }

        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const struct ggml_tensor *a = op->src[0];
            const struct ggml_tensor *b = op->src[1];
            if (!a || !b || !a->data || !b->data) return false;
            size_t a0 = (size_t)a->ne[0], a1 = (size_t)a->ne[1], a2 = (size_t)a->ne[2], a3 = (size_t)a->ne[3];
            size_t b0 = (size_t)b->ne[0], b1 = (size_t)b->ne[1], b2 = (size_t)b->ne[2], b3 = (size_t)b->ne[3];
            for (size_t i3 = 0U; i3 < a3; ++i3) {
                for (size_t i2 = 0U; i2 < a2; ++i2) {
                    for (size_t i1 = 0U; i1 < a1; ++i1) {
                        for (size_t i0 = 0U; i0 < a0; ++i0) {
                            size_t ia = ((i3 * a2 + i2) * a1 + i1) * a0 + i0;
                            size_t ib = (((i3 % b3) * b2 + (i2 % b2)) * b1 + (i1 % b1)) * b0 + (i0 % b0);
                            float va = load_elem_f32(a, ia);
                            float vb = load_elem_f32(b, ib);
                            store_elem_f32(op, ia, (op->op == GGML_OP_ADD) ? (va + vb) : (va * vb));
                        }
                    }
                }
            }
            return true;
        }

        case GGML_OP_CPY: {
            const struct ggml_tensor *src = op->src[0];
            if (!src || !src->data) return false;
            size_t n = (size_t)ggml_nelements(op);
            for (size_t i = 0U; i < n; ++i) {
                store_elem_f32(op, i, load_elem_f32(src, i));
            }
            return true;
        }

        default:
            return false;
    }
}

/* =========================================================================
 * Backend Execution Interface (graph_compute + graph_plan_*)
 * ========================================================================= */
static ggml_opennpu_err_t autolock_tensor_weight_buf(
    const struct ggml_tensor *t,
    opennpu_backend_ctx_t    *bctx
) {
    if (!t || !t->buffer || !is_opennpu_buffer(t->buffer)) return GGML_OPENNPU_OK;
    opennpu_buf_ctx_t *bc = (opennpu_buf_ctx_t *)t->buffer->context;
    if ((t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || bc->is_weight_buffer) &&
        !bc->ro_locked && bctx->cfg.strict_ro_lock) {
        uint64_t before = bc->load_sync_calls;
        ggml_opennpu_err_t rc = ggml_backend_opennpu_buffer_lock_ro(t->buffer);
        bctx->telemetry.weight_load_sync_calls += (bc->load_sync_calls - before);
        return rc;
    }
    return GGML_OPENNPU_OK;
}

static bool tensor_dest_is_mutable(const struct ggml_tensor *node, bool allow_host_dst) {
    if (!node || !node->data) return false;
    size_t extent = 0U;
    if (!tensor_storage_extent_checked(node, &extent)) return false;

    ggml_backend_buffer_t root_buf = NULL;
    if (!resolve_tensor_buffer(node, &root_buf) || root_buf == NULL) {
        return false;
    }
    if (!is_opennpu_buffer(root_buf)) {
        if (!allow_host_dst || !root_buf->buft || !ggml_backend_buft_is_host(root_buf->buft)) {
            return false;
        }
        if (root_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        void *hbase = ggml_backend_buffer_get_base(root_buf);
        size_t hsz  = ggml_backend_buffer_get_size(root_buf);
        if (!hbase || (uintptr_t)node->data < (uintptr_t)hbase) {
            return false;
        }
        size_t hoff = (size_t)((uintptr_t)node->data - (uintptr_t)hbase);
        return (hoff <= hsz && extent <= hsz - hoff);
    }

    /* Validate node address & extent against owning OpenNPU buffer and walk view_src chain */
    const struct ggml_tensor *cur = node;
    for (int hop = 0; hop < 16 && cur != NULL; ++hop) {
        if (cur->buffer != NULL) {
            if (!is_opennpu_buffer(cur->buffer)) return false;
            opennpu_buf_ctx_t *bc = (opennpu_buf_ctx_t *)cur->buffer->context;
            if (bc->ro_locked || bc->is_weight_buffer ||
                cur->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                bc->ro_write_rejects++;
                bc->last_error = GGML_OPENNPU_ERR_RO_LOCKED;
                return false;
            }
            size_t cur_ext = 0U, cur_off = 0U;
            if (!tensor_storage_extent_checked(cur, &cur_ext) ||
                !buf_tensor_span(bc, cur, 0U, cur_ext, &cur_off)) {
                return false;
            }
        }
        cur = cur->view_src;
    }
    if (cur != NULL) return false;
    opennpu_buf_ctx_t *rbc = (opennpu_buf_ctx_t *)root_buf->context;
    size_t roff = 0U;
    return buf_tensor_span(rbc, node, 0U, extent, &roff);
}

static bool cgraph_counts_valid(const struct ggml_cgraph *cgraph) {
    if (!cgraph) return false;
    if (cgraph->size < 0 || cgraph->n_nodes < 0 || cgraph->n_leafs < 0) return false;
    if (cgraph->n_nodes > cgraph->size || cgraph->n_leafs > cgraph->size) return false;
    if (cgraph->n_nodes > 0 && !cgraph->nodes) return false;
    if (cgraph->n_leafs > 0 && !cgraph->leafs) return false;
    return true;
}

static bool compute_cgraph_signature(
    const struct ggml_cgraph *cgraph,
    char                      out_hex[65]
) {
    if (!cgraph_counts_valid(cgraph) || !out_hex) return false;
    /* Serialize full topology: uid, n_nodes, per-node op/type/ne[4]/op_params + ALL src edges & shapes */
    const size_t per_src_bytes  = 4U + 4U + sizeof(int64_t) * 4U; /* producer_idx + type + ne[4] */
    const size_t per_node_bytes = 8U + sizeof(int64_t) * 4U + GGML_MAX_OP_PARAMS +
                                  (size_t)GGML_MAX_SRC * per_src_bytes;
    size_t nodes_bytes = 0U, cap = 0U;
    if (!checked_mul_sz((size_t)cgraph->n_nodes, per_node_bytes, &nodes_bytes) ||
        !checked_add_sz(64U, nodes_bytes, &cap)) {
        return false;
    }
    uint8_t *buf = (uint8_t *)calloc(1U, cap);
    if (!buf) return false;
    size_t max_leaves = (size_t)cgraph->n_nodes * (size_t)GGML_MAX_SRC;
    const struct ggml_tensor **seen_leaves = (max_leaves > 0U)
        ? (const struct ggml_tensor **)calloc(max_leaves, sizeof(const struct ggml_tensor *))
        : NULL;
    if (max_leaves > 0U && !seen_leaves) {
        free(buf);
        return false;
    }
    size_t seen_leaf_count = 0U;

    size_t pos = 0U;
    memcpy(buf + pos, &cgraph->uid, sizeof(cgraph->uid)); pos += sizeof(cgraph->uid);
    int32_t nn = (int32_t)cgraph->n_nodes;
    memcpy(buf + pos, &nn, sizeof(nn)); pos += sizeof(nn);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor *n = cgraph->nodes[i];
        if (!n) { free(seen_leaves); free(buf); return false; }
        int32_t op_i = (int32_t)n->op;
        int32_t ty_i = (int32_t)n->type;
        memcpy(buf + pos, &op_i, 4U); pos += 4U;
        memcpy(buf + pos, &ty_i, 4U); pos += 4U;
        memcpy(buf + pos, n->ne, sizeof(n->ne)); pos += sizeof(n->ne);
        memcpy(buf + pos, n->op_params, GGML_MAX_OP_PARAMS); pos += GGML_MAX_OP_PARAMS;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            int32_t prod_idx = -1; /* -1 = NULL, >=0 = node index, <=-2 = distinct external leaf ID */
            int32_t st = -1;
            int64_t sne[4] = {0, 0, 0, 0};
            if (n->src[s]) {
                st = (int32_t)n->src[s]->type;
                memcpy(sne, n->src[s]->ne, sizeof(sne));
                for (int j = 0; j < i; ++j) {
                    if (cgraph->nodes[j] == n->src[s]) {
                        prod_idx = j;
                        break;
                    }
                }
                if (prod_idx == -1) {
                    size_t lid = seen_leaf_count;
                    for (size_t k = 0U; k < seen_leaf_count; ++k) {
                        if (seen_leaves[k] == n->src[s]) {
                            lid = k;
                            break;
                        }
                    }
                    if (lid == seen_leaf_count) {
                        seen_leaves[seen_leaf_count++] = n->src[s];
                    }
                    prod_idx = -2 - (int32_t)lid;
                }
            }
            memcpy(buf + pos, &prod_idx, 4U); pos += 4U;
            memcpy(buf + pos, &st, 4U); pos += 4U;
            memcpy(buf + pos, sne, sizeof(sne)); pos += sizeof(sne);
        }
    }
    opennpu_sha256_hex(buf, pos, out_hex);
    free(seen_leaves);
    free(buf);
    return true;
}

static void collect_slot_table_for_unbound_mock(
    opennpu_backend_ctx_t     *bctx,
    const struct ggml_cgraph  *cgraph,
    struct opennpu_slot_table *out_slots
) {
    memset(out_slots, 0, sizeof(*out_slots));
    out_slots->pa_w = bctx->cfg.pa_w;
    const opennpu_buf_ctx_t *rw_primary = NULL;
    uint32_t ro_cnt = 0U;
    uint32_t rw_cnt = 1U;
    if (cgraph) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor *n = cgraph->nodes[i];
            if (!n) continue;
            if (!rw_primary && n->buffer && is_opennpu_buffer(n->buffer)) {
                const opennpu_buf_ctx_t *nbc = (const opennpu_buf_ctx_t *)n->buffer->context;
                if (!nbc->is_weight_buffer && nbc->slots.count > 0U) {
                    rw_primary = nbc;
                }
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const struct ggml_tensor *src = n->src[s];
                if (!src || !src->buffer || !is_opennpu_buffer(src->buffer)) continue;
                const opennpu_buf_ctx_t *bc = (const opennpu_buf_ctx_t *)src->buffer->context;
                if (bc->is_weight_buffer && bc->slots.count > ro_cnt && bc->slots.count < 128U) {
                    ro_cnt = bc->slots.count;
                } else if (!rw_primary && !bc->is_weight_buffer && bc->slots.count > 0U) {
                    rw_primary = bc;
                }
            }
        }
    }
    if (ro_cnt == 0U && rw_primary != NULL) {
        /* Program the actual RW buffer's exact physical slots into SegMMU entries 0..count-1 */
        uint32_t cnt = rw_primary->slots.count;
        if (cnt > OPENNPU_MAX_SLOTS) cnt = OPENNPU_MAX_SLOTS;
        for (uint32_t i = 0U; i < cnt; ++i) {
            out_slots->slots[i] = rw_primary->slots.slots[i];
            out_slots->slots[i].slot_idx = i;
        }
        out_slots->count = cnt;
        return;
    }
    if (ro_cnt == 0U) ro_cnt = 1U;
    if (ro_cnt + rw_cnt > OPENNPU_MAX_SLOTS) {
        rw_cnt = OPENNPU_MAX_SLOTS - ro_cnt;
    }
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < ro_cnt; ++i) {
        uint64_t pa = OPENNPU_HIGH_DDR_BASE + ((uint64_t)i << OPENNPU_SEG_SHIFT);
        uint32_t ent = 0U;
        (void)opennpu_encode_mmu_entry(pa, 1, bctx->cfg.pa_w, &ent);
        out_slots->slots[idx].phys_addr = pa;
        out_slots->slots[idx].dma_addr  = pa;
        out_slots->slots[idx].slot_idx  = idx;
        out_slots->slots[idx].pool_kind = OPENNPU_POOL_HIGH_DDR;
        out_slots->slots[idx].flags     = OPENNPU_SLOT_FLAG_RO;
        out_slots->slots[idx].mmu_entry = ent;
        idx++;
    }
    for (uint32_t i = 0U; i < rw_cnt; ++i) {
        uint64_t pa = OPENNPU_LOW_CMA_BASE + ((uint64_t)i << OPENNPU_SEG_SHIFT);
        uint32_t ent = 0U;
        (void)opennpu_encode_mmu_entry(pa, 0, bctx->cfg.pa_w, &ent);
        out_slots->slots[idx].phys_addr = pa;
        out_slots->slots[idx].dma_addr  = pa;
        out_slots->slots[idx].slot_idx  = idx;
        out_slots->slots[idx].pool_kind = OPENNPU_POOL_LOW_CMA;
        out_slots->slots[idx].flags     = 0U;
        out_slots->slots[idx].mmu_entry = ent;
        idx++;
    }
    out_slots->count = idx;
}

static double monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

/* All helpers below run under g_hw_dispatch_mutex. An ACK is a one-shot
 * transfer of ownership. An uncertain store must never be replayed. */
/* Trace errors must not interrupt an owned ACK/drain or strand a lease. */
static void dispatch_phase(opennpu_backend_ctx_t *b, const char *name) {
    if (b->cfg.trace_phases &&
        (fprintf(stderr, "[OpenNPU] phase=%s\n", name) < 0 || fflush(stderr) != 0))
        b->telemetry.trace_failed = true;
}

static void trace_hal_phase(void *user, const char *phase) {
    opennpu_hw_t *h = user;
    dispatch_phase(h->owner, phase);
}

static bool device_matches(opennpu_hw_t *h) {
    bool ok = same_uio_owner(h) && opennpu_hal_verify_identity(&h->hal, h->n_ports, h->pa_w) == 0;
    if (!ok) h->owner->telemetry.hw_mmio_errors++;
    return ok;
}

static bool clean_before_arm(opennpu_backend_ctx_t *b, opennpu_run_result_t *res) {
    if (!device_matches(&b->hw)) return false;
    if (!opennpu_hal_check_clean_idle(&b->hw.hal)) return true;
    b->telemetry.hw_mmio_errors++;
    /* Diagnostic snapshot only. Do not take ownership of an old DONE. */
    ggml_opennpu_telemetry_t *t = &b->telemetry;
    t->last_core_status = hw_reg_read(&b->hw, OPENNPU_CORE_REG_STATUS);
    t->last_mmu_status = hw_reg_read(&b->hw, OPENNPU_MMU_REG_STATUS);
    res->first_err_diag = hw_reg_read(&b->hw, OPENNPU_CORE_REG_FIRST_ERR_DIAG);
    if (t->last_mmu_status & OPENNPU_MMU_STAT_FAULT) {
        res->mmu_faults = 1U;
        res->mmu_fault_va = hw_reg_read(&b->hw, OPENNPU_MMU_REG_FAULT_VA);
        t->last_fault_mmu_status = t->last_mmu_status;
    }
    return false;
}

static opennpu_run_status_t run_hal(opennpu_backend_ctx_t *b, opennpu_run_result_t *res, bool recover) {
    opennpu_hal_result_t *r = &b->result;
    int rc = recover ? opennpu_hal_recover_once(&b->hw.hal, &b->task, r)
                     : opennpu_hal_dispatch_once(&b->hw.hal, &b->task, r);
    ggml_opennpu_telemetry_t *t = &b->telemetry;
    /* Count one failing dispatch, including failed bus writes and late
     * completion checks, independent of whether a mock trace is available. */
    t->hal_dispatch_calls++;
    if (rc || r->done_status || r->first_err_diag || r->late_diag || r->mmu_fault_status)
        t->hw_mmio_errors++;
    t->last_core_status = r->status;
    t->last_mmu_status = r->mmu_status;
    t->last_done_tag = r->done_tag;
    t->last_step_cycles = r->cycles;
    t->last_post_core_status = r->post_status;
    t->last_post_mmu_status = r->post_mmu_status;
    t->last_late_diag = r->late_diag;
    t->dma_quiescent = r->quiescent;
    res->first_err_diag = r->first_err_diag;
    res->done_status = r->done_status;
    if (r->mmu_fault_status) {
        res->mmu_faults = 1U;
        res->mmu_fault_va = r->mmu_fault_va;
        t->last_fault_mmu_status = r->mmu_fault_status;
    }
    if (rc) return (opennpu_run_status_t)rc;
    if (r->cycles > UINT64_MAX - res->cycles ||
        res->cycles + r->cycles > UINT64_MAX - t->total_cycles) return OPENNPU_RUN_ERR_CORE_FATAL;
    res->cycles += r->cycles;
    return OPENNPU_RUN_OK;
}

/* The backend owns binding, output publication, parity and power.
 * The HAL owns all MMU, DMA lease and completion transitions. */
static opennpu_run_status_t dispatch_compiled_plan(
    opennpu_backend_ctx_t *bctx,
    const opennpu_ops_t     *ops,
    opennpu_buf_ctx_t     *fbc,
    const uint8_t         *out_ptr,
    size_t                 out_len,
    bool                  *out_quiescent,
    opennpu_run_result_t    *res
) {
    memset(res, 0, sizeof(*res));
    if (out_quiescent) *out_quiescent = true;
    res->backend    = bctx->cfg.mem_backend;
    res->pa_w       = bctx->cfg.pa_w;
    res->active_ctx = bctx->cfg.ctx_id;
    res->slot_count = fbc->slots.count;
    for (uint32_t i = 0U; i < fbc->slots.count; ++i) {
        if ((fbc->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U) {
            res->ro_slot_count++;
        }
    }

    ggml_opennpu_telemetry_t *t = &bctx->telemetry;
    const fixture_meta_t *meta = &bctx->fixture.meta;
    bool leased_backend = bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_DRIVER;
    uint64_t base = leased_backend ? 0U : fbc->udma_phys;
    if (!bctx->fixture.decode_steps || !meta->pages || meta->pages > UINT32_MAX ||
        meta->task_tag > UINT16_MAX || base > UINT32_MAX || meta->table_off > UINT32_MAX - base ||
        ((base + meta->table_off) & 63U) || meta->image_bytes > fbc->backing_size ||
        meta->image_bytes > (1ULL << 32) - base || meta->table_off > meta->image_bytes ||
        meta->pages > (meta->image_bytes - meta->table_off) / OPENNPU_PAGE_DESC_BYTES ||
        !out_ptr || !out_len || out_len != meta->output_bytes || meta->output_off > meta->image_bytes ||
        out_len > meta->image_bytes - meta->output_off) return res->status = OPENNPU_RUN_ERR_ARG;
    if (leased_backend && (!ops->dma_begin || !ops->dma_end || !ops->sync_slot ||
        (!bctx->hw.mock && fbc->mem_fd < 0))) return res->status = OPENNPU_RUN_ERR_IO;
    t->last_post_core_status = t->last_post_mmu_status = t->last_late_diag = 0U;
    t->last_step_cycles = t->last_done_tag = 0U;
    if (!clean_before_arm(bctx, res)) {
        bctx->hw_faulted = true; /* No lease was acquired. Keep the fixture separate. */
        return res->status = OPENNPU_RUN_ERR_IO;
    }
    if (bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        dispatch_phase(bctx, "preflight_clean");
        opennpu_run_status_t mrc = (opennpu_run_status_t)opennpu_hal_program_mmu_ctx(
            &bctx->hw.hal, &fbc->slots, bctx->cfg.ctx_id, bctx->cfg.pa_w, true
        );
        if (mrc != OPENNPU_RUN_OK) {
            bctx->telemetry.hw_mmio_errors++;
            (void)clean_before_arm(bctx, res); /* Read-only failure snapshot. */
            bctx->hw_faulted = true;
            res->status = mrc;
            return mrc;
        }
        dispatch_phase(bctx, "mmu_readback");
    } else {
        /* Legacy udmabuf bypass: seg_enable=0 */
        if (opennpu_hal_disable_mmu(&bctx->hw.hal) != 0) {
            bctx->telemetry.hw_mmio_errors++;
            res->status = OPENNPU_RUN_ERR_IO;
            return OPENNPU_RUN_ERR_IO;
        }
    }

    opennpu_pwr_config_t pcfg = {
        .sysfs_root         = bctx->cfg.ina226_hwmon_root,
        .sample_interval_us = 2000U,
        .allow_empty_rails  = true
    };
    opennpu_pwr_ctx_t *pwr = NULL;
    bool pwr_started = false;
    if (bctx->cfg.enable_ina226 && opennpu_pwr_create(&pcfg, &pwr) == OPENNPU_PWR_OK && pwr != NULL) {
        if (opennpu_pwr_start(pwr) == OPENNPU_PWR_OK) {
            pwr_started = true;
        }
    }
    double t0 = monotonic_ms();

    /* Enter decode loop: RO=1 weight slots MUST NOT be synced during decode! */
    bctx->hw.in_decode_loop = true;

    uint32_t table_addr = (uint32_t)(base + meta->table_off);
    uint32_t pages = (uint32_t)meta->pages;
    uint32_t task_tag = (uint32_t)meta->task_tag;
    opennpu_run_status_t status = OPENNPU_RUN_OK;
    bool quiescent = true;
    for (uint32_t step = 0U; step < bctx->fixture.decode_steps; ++step) {
        /* Sync ONLY RW activation/output slots across actual image extent (never RO=1!) */
        if (bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
            size_t sync_limit = (meta->image_bytes < fbc->backing_size)
                                    ? (size_t)meta->image_bytes
                                    : fbc->backing_size;
            for (uint32_t s = 0U; s < fbc->slots.count; ++s) {
                if ((fbc->slots.slots[s].flags & OPENNPU_SLOT_FLAG_RO) == 0U) {
                    size_t seg_start = (size_t)s << OPENNPU_SEG_SHIFT;
                    size_t seg_len = (sync_limit > seg_start)
                                         ? (sync_limit - seg_start)
                                         : 0U;
                    if (seg_len > OPENNPU_SEG_SIZE) seg_len = (size_t)OPENNPU_SEG_SIZE;
                    if (seg_len > 0U &&
                        ops->sync_slot(ops->user, s, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)seg_len) != 0) {
                        status = OPENNPU_RUN_ERR_IO;
                        break;
                    }
                }
            }
            if (status != OPENNPU_RUN_OK) break;
        }

        if (!clean_before_arm(bctx, res)) {
            bctx->hw_faulted = true;
            status = OPENNPU_RUN_ERR_IO;
            break;
        }
        dispatch_phase(bctx, "rw_sync_complete");
        bctx->task = (opennpu_hal_task_t) {
            .table_addr = table_addr, .page_count = pages, .tag = (task_tag + step) & 0xFFFFU,
            .timeout_ms = 10000U, .poll_limit = bctx->hw.mock ? 64U : 10000000U
        };
        status = run_hal(bctx, res, false);
        if (!status && bctx->hw.mock && bctx->hw.mock_expected_len &&
            bctx->hw.mock_actual_out && bctx->hw.mock_expected_out) {
            memcpy(bctx->hw.mock_actual_out, bctx->hw.mock_expected_out, bctx->hw.mock_expected_len);
            if (bctx->hw.mock_corrupt_output) bctx->hw.mock_actual_out[0] ^= 0x5AU;
        }
        quiescent = fbc->dma_quiescent = t->dma_quiescent;
        if (status != OPENNPU_RUN_OK) break;
        if (bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
            uint64_t out_lo = bctx->fixture.meta.output_off;
            uint64_t out_hi = out_lo + bctx->fixture.meta.output_bytes;
            uint32_t out_s0 = (uint32_t)(out_lo >> OPENNPU_SEG_SHIFT);
            uint32_t out_s1 = (uint32_t)((out_hi - 1ULL) >> OPENNPU_SEG_SHIFT);
            for (uint32_t s = out_s0; s <= out_s1 && s < fbc->slots.count; ++s) {
                if ((fbc->slots.slots[s].flags & OPENNPU_SLOT_FLAG_RO) == 0U) {
                    uint64_t seg_start = (uint64_t)s << OPENNPU_SEG_SHIFT;
                    uint64_t seg_end   = seg_start + OPENNPU_SEG_SIZE;
                    uint64_t lo = (out_lo > seg_start) ? (out_lo - seg_start) : 0ULL;
                    uint64_t hi = (out_hi < seg_end)   ? (out_hi - seg_start) : OPENNPU_SEG_SIZE;
                    if (hi > lo &&
                        ops->sync_slot(ops->user, s, OPENNPU_SYNC_TO_CPU,
                                       (uint32_t)lo, (uint32_t)(hi - lo)) != 0) {
                        status = OPENNPU_RUN_ERR_IO;
                        break;
                    }
                }
            }
            if (status != OPENNPU_RUN_OK) break;
            dispatch_phase(bctx, "output_sync_complete");
        }
    }

    bctx->hw.in_decode_loop = false;

    double wall_ms = monotonic_ms() - t0;
    if (wall_ms < 1e-6) wall_ms = 1e-6;
    res->wall_ms = wall_ms;
    res->tok_s   = (double)bctx->fixture.decode_steps / (wall_ms / 1000.0);

    opennpu_pwr_result_t psum;
    memset(&psum, 0, sizeof(psum));
    res->power_degraded = true;
    if (pwr_started && opennpu_pwr_stop(pwr, &psum) == OPENNPU_PWR_OK) {
        res->power_w        = psum.avg_mw / 1000.0;
        res->energy_mj      = psum.energy_mj;
        res->power_degraded = psum.degraded || (psum.rail_count == 0U) || (res->power_w <= 0.0);
        if (!res->power_degraded && res->power_w > 0.0) {
            res->tok_per_w  = res->tok_s / res->power_w;
            res->gops_per_w = (bctx->fixture.total_gops / (wall_ms / 1000.0)) / res->power_w;
        }
    }
    if (pwr) {
        opennpu_pwr_destroy(pwr);
        pwr = NULL;
    }

    res->weight_sync_calls        = bctx->hw.load_weight_syncs;
    res->decode_weight_sync_calls = bctx->hw.decode_weight_syncs;
    res->act_sync_calls           = bctx->hw.act_syncs;

    if (status == OPENNPU_RUN_OK && out_ptr && out_len > 0U) {
        opennpu_sha256_hex(out_ptr, out_len, res->sha256);
    }
    if (out_quiescent) *out_quiescent = quiescent;
    res->status = status;
    return status;
}

static void unbind_fixture_locked(ggml_backend_t backend);

static enum ggml_status graph_compute_locked(
    ggml_backend_t      backend,
    struct ggml_cgraph *cgraph
) {
    if (!backend || !backend->context) {
        return GGML_STATUS_FAILED;
    }
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    bctx->telemetry.last_error = GGML_OPENNPU_OK;
    bctx->telemetry.last_fixture_parity_ok = false;
    bctx->telemetry.last_output_sha256[0] = '\0';

    if (!cgraph_counts_valid(cgraph)) {
        bctx->telemetry.last_error = GGML_OPENNPU_ERR_ARG;
        return GGML_STATUS_FAILED;
    }

    if (bctx->hw_faulted) {
        bctx->telemetry.last_error = GGML_OPENNPU_ERR_EXEC;
        return GGML_STATUS_FAILED;
    }

    /* 1. Validate EVERY node against supports_op(), lock weights, and guard RO destinations */
    bool allow_host_dst = (bctx->fixture.bound && bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_UDMABUF);
    struct ggml_tensor *last_compute_node = NULL;
    uint64_t compute_nodes = 0ULL;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor *node = cgraph->nodes[i];
        if (!node || !opennpu_device_supports_op(backend->device, node)) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_UNSUPPORTED;
            return GGML_STATUS_FAILED;
        }
        if (node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW &&
            node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE &&
            node->op != GGML_OP_TRANSPOSE) {
            if (!tensor_dest_is_mutable(node, allow_host_dst)) {
                bctx->telemetry.last_error = GGML_OPENNPU_ERR_RO_LOCKED;
                return GGML_STATUS_FAILED;
            }
            last_compute_node = node;
            compute_nodes++;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_opennpu_err_t lrc = autolock_tensor_weight_buf(node->src[s], bctx);
            if (lrc != GGML_OPENNPU_OK) {
                bctx->telemetry.last_error = lrc;
                return GGML_STATUS_FAILED;
            }
        }
    }
    if (cgraph->leafs) {
        for (int i = 0; i < cgraph->n_leafs; ++i) {
            ggml_opennpu_err_t lrc = autolock_tensor_weight_buf(cgraph->leafs[i], bctx);
            if (lrc != GGML_OPENNPU_OK) {
                bctx->telemetry.last_error = lrc;
                return GGML_STATUS_FAILED;
            }
        }
    }

    /* On real silicon, refuse uncompiled graphs cleanly */
    if (!bctx->cfg.mock_mode && !bctx->fixture.bound) {
        bctx->telemetry.last_error = GGML_OPENNPU_ERR_FIXTURE;
        return GGML_STATUS_FAILED;
    }

    opennpu_ops_t ops = {
        .reg_read  = hw_reg_read,
        .reg_write = hw_reg_write,
        .sync_slot = hw_sync_slot,
        .user      = &bctx->hw,
        .dma_begin = hw_dma_begin,
        .dma_end   = hw_dma_end
    };

    opennpu_run_result_t rres;
    memset(&rres, 0, sizeof(rres));
    opennpu_run_status_t rrc = OPENNPU_RUN_OK;

    if (bctx->fixture.bound) {
        /* Strict graph-to-plan binding: UID + structural topology SHA-256 + writable output */
        char got_sig[65];
        memset(got_sig, 0, sizeof(got_sig));
        if (cgraph->uid == 0ULL || cgraph->uid != bctx->fixture.bound_graph_uid ||
            !compute_cgraph_signature(cgraph, got_sig) ||
            strcmp(got_sig, bctx->fixture.bound_graph_sig) != 0) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_FIXTURE;
            return GGML_STATUS_FAILED;
        }
        if (!last_compute_node || !last_compute_node->data ||
            !tensor_dest_is_mutable(last_compute_node, allow_host_dst)) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_BOUNDS;
            return GGML_STATUS_FAILED;
        }
        size_t dst_nb = 0U;
        if (!tensor_nbytes_checked(last_compute_node, &dst_nb) ||
            (uint64_t)dst_nb != bctx->fixture.meta.output_bytes) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_BOUNDS;
            return GGML_STATUS_FAILED;
        }
        if (!bctx->fixture.resident_buf || !bctx->fixture.resident_buf->context) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_FIXTURE;
            return GGML_STATUS_FAILED;
        }

        opennpu_buf_ctx_t *fbc = (opennpu_buf_ctx_t *)bctx->fixture.resident_buf->context;
        size_t actual_out_len = (size_t)bctx->fixture.meta.output_bytes;
        uint8_t *actual_out = (uint8_t *)calloc(1U, actual_out_len > 0U ? actual_out_len : 1U);
        if (!actual_out) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_NOMEM;
            return GGML_STATUS_ALLOC_FAILED;
        }

        bctx->hw.active_slots        = &fbc->slots;
        bctx->hw.active_mem_fd       = fbc->mem_fd;
        bctx->hw.in_decode_loop      = false;
        bctx->hw.decode_weight_syncs = 0ULL;
        bctx->hw.load_weight_syncs   = 0ULL;
        bctx->hw.act_syncs           = 0ULL;
        if (bctx->cfg.mock_mode) {
            bctx->hw.mock_expected_out = bctx->fixture.expected_out;
            bctx->hw.mock_expected_len = bctx->fixture.expected_len;
            bctx->hw.mock_actual_out   = actual_out;
        } else {
            bctx->hw.mock_expected_out = NULL;
            bctx->hw.mock_expected_len = 0U;
            bctx->hw.mock_actual_out   = NULL;
        }
        bctx->hw.mock_step_cycles = (bctx->fixture.meta.sim_cycles > 0ULL)
                                        ? bctx->fixture.meta.sim_cycles
                                        : 120000ULL;

        const uint8_t *hw_out_view = bctx->cfg.mock_mode
                                         ? actual_out
                                         : (fbc->base + bctx->fixture.meta.output_off);

        bool quiescent = true;
        rrc = dispatch_compiled_plan(bctx, &ops, fbc, hw_out_view, actual_out_len, &quiescent, &rres);

        bctx->telemetry.last_run_status = rrc;
        bctx->hw.mock_expected_out = NULL;
        bctx->hw.mock_actual_out = NULL;
        bctx->hw.mock_expected_len = 0U;
        bctx->hw.active_slots  = NULL;
        bctx->hw.active_mem_fd = -1;
        bctx->hw.in_decode_loop = false;

        /* Accumulate counters BEFORE any error return */
        bctx->telemetry.weight_load_sync_calls   += rres.weight_sync_calls;
        bctx->telemetry.decode_weight_sync_calls += rres.decode_weight_sync_calls;
        bctx->telemetry.act_sync_calls           += rres.act_sync_calls;
        bctx->telemetry.mmu_faults               += rres.mmu_faults;
        bctx->telemetry.last_done_status          = rres.done_status;
        bctx->telemetry.last_first_err_diag       = rres.first_err_diag;
        if (rres.mmu_faults > 0U) {
            bctx->telemetry.mmu_fault_va = rres.mmu_fault_va;
        }

        if (!quiescent) {
            /* Quarantine resident DMA buffer on ANY non-quiescent exit (timeout, MMU fault, fatal) */
            fbc->dma_quiescent = false;
            bctx->quarantined_buf = bctx->fixture.resident_buf;
            bctx->fixture.resident_buf = NULL;
            bctx->hw_faulted = true;
            unbind_fixture_locked(backend);
            free(actual_out);
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_EXEC;
            return GGML_STATUS_FAILED;
        }

        if (rrc != OPENNPU_RUN_OK || rres.decode_weight_sync_calls != 0ULL || rres.mmu_faults != 0U ||
            rres.done_status != 0U || rres.first_err_diag != 0U) {
            free(actual_out);
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_EXEC;
            return GGML_STATUS_FAILED;
        }

        if (!bctx->cfg.mock_mode) {
            memcpy(actual_out, fbc->base + bctx->fixture.meta.output_off, actual_out_len);
        }

        if (bctx->fixture.expected_out != NULL) {
            bool exact = (actual_out_len == bctx->fixture.expected_len) &&
                         (memcmp(actual_out, bctx->fixture.expected_out, actual_out_len) == 0) &&
                         (strcmp(rres.sha256, bctx->fixture.expected_sha256) == 0);
            if (!exact) {
                free(actual_out);
                bctx->telemetry.last_fixture_parity_ok = false;
                bctx->telemetry.last_error = GGML_OPENNPU_ERR_PARITY;
                return GGML_STATUS_FAILED;
            }
            bctx->telemetry.last_fixture_parity_ok = true;
            dispatch_phase(bctx, "parity_verified");
        }

        invalidate_repacks_for_tensor_dst(last_compute_node);
        memcpy(last_compute_node->data, actual_out, actual_out_len);
        free(actual_out);
    } else {
        /* Unbound host-mock mode: evaluate graph nodes using real repacked W4-g32 bytes */
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (!eval_mock_node(cgraph->nodes[i])) {
                bctx->telemetry.last_error = GGML_OPENNPU_ERR_EXEC;
                return GGML_STATUS_FAILED;
            }
        }

        opennpu_run_cfg_t rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.backend      = bctx->cfg.mem_backend;
        rcfg.pa_w         = bctx->cfg.pa_w;
        rcfg.active_ctx   = bctx->cfg.ctx_id;
        rcfg.decode_steps = 1U;
        rcfg.total_gops   = 0.0;
        rcfg.hwmon_root   = bctx->cfg.enable_ina226
                                ? bctx->cfg.ina226_hwmon_root
                                : ""; /* Explicitly disable the mock runner sampler. */
        rcfg.udmabuf_phys = 0x36400000U;
        rcfg.udmabuf_size = 160U * 1024U * 1024U;
        collect_slot_table_for_unbound_mock(bctx, cgraph, &rcfg.slots);
        if (last_compute_node && last_compute_node->data) {
            size_t nb = 0U;
            if (tensor_nbytes_checked(last_compute_node, &nb)) {
                rcfg.output_bytes = (const uint8_t *)last_compute_node->data;
                rcfg.output_len   = nb;
            }
        }

        bctx->hw.active_slots        = &rcfg.slots;
        bctx->hw.active_mem_fd       = -1;
        bctx->hw.in_decode_loop      = false;
        bctx->hw.decode_weight_syncs = 0ULL;
        bctx->hw.load_weight_syncs   = 0ULL;
        bctx->hw.act_syncs           = 0ULL;
        bctx->hw.mock_expected_out   = NULL;
        bctx->hw.mock_expected_len   = 0U;
        bctx->hw.mock_actual_out     = NULL;
        bctx->hw.mock_step_cycles    = 64000ULL * (compute_nodes > 0ULL ? compute_nodes : 1ULL);

        rrc = opennpu_execute(&ops, &rcfg, &rres);
        bctx->hw.active_slots   = NULL;
        bctx->hw.in_decode_loop = false;

        bctx->telemetry.weight_load_sync_calls   += rres.weight_sync_calls;
        bctx->telemetry.decode_weight_sync_calls += rres.decode_weight_sync_calls + bctx->hw.decode_weight_syncs;
        bctx->telemetry.act_sync_calls           += rres.act_sync_calls;
        bctx->telemetry.mmu_faults               += rres.mmu_faults;
        bctx->telemetry.last_done_status          = rres.done_status;
        bctx->telemetry.last_first_err_diag       = rres.first_err_diag;
        if (rres.mmu_faults > 0U) {
            bctx->telemetry.mmu_fault_va = rres.mmu_fault_va;
        }
        if (rrc != OPENNPU_RUN_OK || rres.decode_weight_sync_calls != 0ULL ||
            bctx->hw.decode_weight_syncs != 0ULL || rres.mmu_faults != 0U ||
            rres.done_status != 0U || rres.first_err_diag != 0U) {
            bctx->telemetry.last_error = GGML_OPENNPU_ERR_EXEC;
            return GGML_STATUS_FAILED;
        }
    }

    /* Update telemetry (saturating 64-bit cycle accumulation to prevent wrap) */
    bctx->telemetry.graphs_computed++;
    bctx->telemetry.nodes_dispatched         += compute_nodes;
    /* Vector-fold telemetry derives strictly from compiled fixture descriptor metadata, never shape inference */
    bool used_vector_fold = bctx->fixture.bound &&
                            bctx->cfg.enable_vector_fold &&
                            bctx->fixture.meta.vector_fold_op2_flags7;
    bctx->telemetry.last_vector_fold          = used_vector_fold;
    if (used_vector_fold) {
        bctx->telemetry.vector_fold_dispatches++;
    }
    if (rres.cycles > UINT64_MAX - bctx->telemetry.total_cycles) {
        bctx->telemetry.total_cycles = UINT64_MAX;
    } else {
        bctx->telemetry.total_cycles += rres.cycles;
    }
    bctx->telemetry.last_wall_ms              = rres.wall_ms;
    bctx->telemetry.last_hw_ms                = (double)rres.cycles / (bctx->cfg.core_freq_mhz * 1000.0);
    bctx->telemetry.last_tok_s                = rres.tok_s;
    bctx->telemetry.last_power_w              = rres.power_w;
    bctx->telemetry.last_energy_mj            = rres.energy_mj;
    bctx->telemetry.last_tok_per_w            = rres.tok_per_w;
    bctx->telemetry.last_gops_per_w           = rres.gops_per_w;
    bctx->telemetry.last_power_degraded       = rres.power_degraded;
    memcpy(bctx->telemetry.last_output_sha256, rres.sha256, sizeof(bctx->telemetry.last_output_sha256));
    bctx->telemetry.last_error = GGML_OPENNPU_OK;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status opennpu_backend_graph_compute(
    ggml_backend_t backend, struct ggml_cgraph *cgraph
) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    enum ggml_status status = graph_compute_locked(backend, cgraph);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return status;
}

static ggml_backend_graph_plan_t opennpu_graph_plan_create(
    ggml_backend_t            backend,
    const struct ggml_cgraph *cgraph
) {
    if (!backend || !cgraph_counts_valid(cgraph)) return NULL;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!cgraph->nodes[i] ||
            !opennpu_device_supports_op(backend->device, cgraph->nodes[i])) {
            return NULL;
        }
    }
    opennpu_graph_plan_t *plan = (opennpu_graph_plan_t *)calloc(1U, sizeof(*plan));
    if (!plan) return NULL;
    plan->cgraph    = cgraph;
    plan->n_nodes   = (size_t)cgraph->n_nodes;
    plan->validated = true;
    return (ggml_backend_graph_plan_t)plan;
}

static void opennpu_graph_plan_free(
    ggml_backend_t            backend,
    ggml_backend_graph_plan_t plan
) {
    (void)backend;
    free(plan);
}

static void opennpu_graph_plan_update(
    ggml_backend_t            backend,
    ggml_backend_graph_plan_t plan_ptr,
    const struct ggml_cgraph *cgraph
) {
    opennpu_graph_plan_t *plan = (opennpu_graph_plan_t *)plan_ptr;
    if (!plan || !backend || !cgraph_counts_valid(cgraph)) {
        if (plan) plan->validated = false;
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!cgraph->nodes[i] ||
            !opennpu_device_supports_op(backend->device, cgraph->nodes[i])) {
            plan->validated = false;
            return;
        }
    }
    plan->cgraph    = cgraph;
    plan->n_nodes   = (size_t)cgraph->n_nodes;
    plan->validated = true;
}

static enum ggml_status opennpu_graph_plan_compute(
    ggml_backend_t            backend,
    ggml_backend_graph_plan_t plan_ptr
) {
    opennpu_graph_plan_t *plan = (opennpu_graph_plan_t *)plan_ptr;
    if (!plan || !plan->validated || !plan->cgraph) {
        return GGML_STATUS_FAILED;
    }
    struct ggml_cgraph copy = *plan->cgraph;
    return opennpu_backend_graph_compute(backend, &copy);
}

static const char *opennpu_backend_get_name(ggml_backend_t backend) {
    (void)backend;
    return "OpenNPU";
}

static void opennpu_backend_free(ggml_backend_t backend) {
    if (!backend) return;
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    if (bctx) {
        unbind_fixture_locked(backend);
        if (bctx->quarantined_buf && !bctx->cfg.mock_mode) {
            /* Preserve the UIO lock and lease together. Recovery belongs to
             * the original live backend only, never another 'auto' open. */
            bctx->quarantine_next = g_global_quarantine_head;
            g_global_quarantine_head = bctx;
        } else {
            if (bctx->quarantined_buf) ggml_backend_buffer_free(bctx->quarantined_buf);
            hw_close(&bctx->hw);
            free(bctx);
        }
    }
    free(backend);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
}

static void opennpu_backend_synchronize(ggml_backend_t backend) {
    /* Synchronous MMIO polling in the shared HAL ensures hardware quiescence before return */
    (void)backend;
}

static const struct ggml_backend_i g_opennpu_backend_i = {
    /* .get_name            = */ opennpu_backend_get_name,
    /* .free                = */ opennpu_backend_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ opennpu_backend_synchronize,
    /* .graph_plan_create   = */ opennpu_graph_plan_create,
    /* .graph_plan_free     = */ opennpu_graph_plan_free,
    /* .graph_plan_update   = */ opennpu_graph_plan_update,
    /* .graph_plan_compute  = */ opennpu_graph_plan_compute,
    /* .graph_compute       = */ opennpu_backend_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL
};

/* =========================================================================
 * Device & Registry Interfaces (Thread-Safe pthread_once Singleton Init)
 * ========================================================================= */
static const struct ggml_backend_device_i g_opennpu_device_i;
static const struct ggml_backend_reg_i    g_opennpu_reg_i;

static void init_singletons_once(void) {
    ggml_opennpu_config_t dcfg;
    ggml_backend_opennpu_config_default(&dcfg);

    if (!clone_config_owned(&dcfg, &g_opennpu_buft_ctx.cfg, &g_opennpu_buft_ctx.paths)) {
        memset(&g_opennpu_buft_ctx, 0, sizeof(g_opennpu_buft_ctx));
        g_opennpu_buft_ctx.cfg.mem_backend = OPENNPU_MEM_BACKEND_DRIVER;
        g_opennpu_buft_ctx.cfg.mock_mode   = true;
        g_opennpu_buft_ctx.cfg.pa_w        = OPENNPU_PA_W_ZCU102;
        g_opennpu_buft_ctx.cfg.core_freq_mhz = OPENNPU_DEFAULT_FREQ_MHZ;
    }
    g_opennpu_buft_ctx.is_weight_buft = false;

    if (!clone_config_owned(&dcfg, &g_opennpu_weight_buft_ctx.cfg, &g_opennpu_weight_buft_ctx.paths)) {
        memset(&g_opennpu_weight_buft_ctx, 0, sizeof(g_opennpu_weight_buft_ctx));
        g_opennpu_weight_buft_ctx.cfg.mem_backend = OPENNPU_MEM_BACKEND_DRIVER;
        g_opennpu_weight_buft_ctx.cfg.mock_mode   = true;
        g_opennpu_weight_buft_ctx.cfg.pa_w        = OPENNPU_PA_W_ZCU102;
        g_opennpu_weight_buft_ctx.cfg.core_freq_mhz = OPENNPU_DEFAULT_FREQ_MHZ;
    }
    g_opennpu_weight_buft_ctx.is_weight_buft = true;

    g_opennpu_buft.iface   = g_opennpu_buft_i;
    g_opennpu_buft.device  = &g_opennpu_dev;
    g_opennpu_buft.context = &g_opennpu_buft_ctx;

    g_opennpu_weight_buft.iface   = g_opennpu_buft_i;
    g_opennpu_weight_buft.device  = &g_opennpu_dev;
    g_opennpu_weight_buft.context = &g_opennpu_weight_buft_ctx;

    g_opennpu_reg.api_version = GGML_BACKEND_API_VERSION;
    g_opennpu_reg.iface       = g_opennpu_reg_i;
    g_opennpu_reg.context     = NULL;

    g_opennpu_dev.iface   = g_opennpu_device_i;
    g_opennpu_dev.reg     = &g_opennpu_reg;
    g_opennpu_dev.context = NULL;
}

static void ensure_singletons_init(void) {
    (void)pthread_once(&g_singletons_once, init_singletons_once);
}

static const char *opennpu_dev_get_name(ggml_backend_dev_t dev) {
    (void)dev;
    return "OpenNPU";
}

static const char *opennpu_dev_get_description(ggml_backend_dev_t dev) {
    (void)dev;
    return "OpenNPU ZCU102 NPU (40-bit 3-Pool 16MiB Seg-MMU, W4-g32)";
}

static void opennpu_dev_get_memory(
    ggml_backend_dev_t dev,
    size_t            *free_bytes,
    size_t            *total_bytes
) {
    (void)dev;
    ensure_singletons_init();
    bool is_udma = (g_opennpu_buft_ctx.cfg.mem_backend == OPENNPU_MEM_BACKEND_UDMABUF);
    uint64_t cap64 = is_udma ? OPENNPU_UDMABUF_MAX : OPENNPU_DEV_TOTAL_MEM;
    size_t total = (cap64 > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)cap64;
    size_t used  = is_udma ? atomic_load(&g_active_udma_bytes)
                           : atomic_load(&g_active_opennpu_mem_bytes);
    size_t avail = (used < total) ? (total - used) : 0U;
    if (is_udma) {
        pthread_mutex_lock(&g_udma_mutex);
        bool busy = g_udma_in_use;
        pthread_mutex_unlock(&g_udma_mutex);
        if (busy) avail = 0U;
    }
    if (free_bytes)  *free_bytes  = avail;
    if (total_bytes) *total_bytes = total;
}

static enum ggml_backend_dev_type opennpu_dev_get_type(ggml_backend_dev_t dev) {
    (void)dev;
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void opennpu_dev_get_props(
    ggml_backend_dev_t             dev,
    struct ggml_backend_dev_props *props
) {
    if (!props) return;
    memset(props, 0, sizeof(*props));
    props->name        = opennpu_dev_get_name(dev);
    props->description = opennpu_dev_get_description(dev);
    opennpu_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type        = opennpu_dev_get_type(dev);
    props->device_id   = "zcu102:opennpu";
    props->caps.async                 = false;
    props->caps.host_buffer           = false;
    props->caps.buffer_from_host_ptr  = false;
    props->caps.events                = false;
    props->caps.mmap_support          = true;
    props->caps.fast_async_host_input = false;
}

static bool parse_device_params(const char *params, ggml_opennpu_config_t *cfg) {
    if (!params || params[0] == '\0') return true;
    const char *p = params;
    while (*p != '\0') {
        while (*p == ',' || isspace((unsigned char)*p)) p++;
        if (*p == '\0') break;
        const char *tok_start = p;
        while (*p != '\0' && *p != ',') p++;
        size_t len = (size_t)(p - tok_start);
        while (len > 0U && isspace((unsigned char)tok_start[len - 1U])) len--;
        if (len == 0U) continue;

        if (len == 4U && strncmp(tok_start, "mock", 4) == 0) {
            cfg->mock_mode = true;
        } else if (len > 8U && strncmp(tok_start, "backend=", 8) == 0) {
            char val[32];
            size_t vlen = len - 8U;
            if (vlen >= sizeof(val)) return false;
            memcpy(val, tok_start + 8, vlen);
            val[vlen] = '\0';
            if (opennpu_parse_backend(val, &cfg->mem_backend) != OPENNPU_RUN_OK) return false;
        } else if (len > 5U && strncmp(tok_start, "pa_w=", 5) == 0) {
            char val[16];
            size_t vlen = len - 5U;
            if (vlen >= sizeof(val)) return false;
            memcpy(val, tok_start + 5, vlen);
            val[vlen] = '\0';
            uint64_t pw = 0ULL;
            if (!parse_u64_strict(val, &pw, 10) ||
                (pw != OPENNPU_PA_W_ZCU102 && pw != OPENNPU_PA_W_VU13P)) {
                return false;
            }
            cfg->pa_w = (uint32_t)pw;
        } else if (len > 4U && strncmp(tok_start, "ctx=", 4) == 0) {
            char val[16];
            size_t vlen = len - 4U;
            if (vlen >= sizeof(val)) return false;
            memcpy(val, tok_start + 4, vlen);
            val[vlen] = '\0';
            uint64_t cid = 0ULL;
            if (!parse_u64_strict(val, &cid, 10) || cid >= 4ULL) return false;
            cfg->ctx_id = (uint32_t)cid;
        } else {
            return false;
        }
    }
    return true;
}

static ggml_backend_t opennpu_dev_init_backend(
    ggml_backend_dev_t dev,
    const char        *params
) {
    (void)dev;
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    if (!parse_device_params(params, &cfg)) {
        return NULL;
    }
    return ggml_backend_opennpu_init_with_config(&cfg);
}

static ggml_backend_buffer_type_t opennpu_dev_get_buffer_type(ggml_backend_dev_t dev) {
    (void)dev;
    return ggml_backend_opennpu_buffer_type();
}

static bool opennpu_dev_supports_buft(
    ggml_backend_dev_t         dev,
    ggml_backend_buffer_type_t buft
) {
    ensure_singletons_init();
    if (!dev || !buft || dev != &g_opennpu_dev) return false;
    return (buft == &g_opennpu_buft || buft == &g_opennpu_weight_buft);
}

static const struct ggml_backend_device_i g_opennpu_device_i = {
    /* .get_name             = */ opennpu_dev_get_name,
    /* .get_description      = */ opennpu_dev_get_description,
    /* .get_memory           = */ opennpu_dev_get_memory,
    /* .get_type             = */ opennpu_dev_get_type,
    /* .get_props            = */ opennpu_dev_get_props,
    /* .init_backend         = */ opennpu_dev_init_backend,
    /* .get_buffer_type      = */ opennpu_dev_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ opennpu_device_supports_op,
    /* .supports_buft        = */ opennpu_dev_supports_buft,
    /* .offload_op           = */ NULL, /* Honest explicit scheduling; compiled plans required on silicon */
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL
};

static const char *opennpu_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg;
    return "OpenNPU";
}

static size_t opennpu_reg_get_device_count(ggml_backend_reg_t reg) {
    (void)reg;
    return 1U;
}

static ggml_backend_dev_t opennpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (!reg || index != 0U) return NULL;
    ensure_singletons_init();
    return &g_opennpu_dev;
}

static void *opennpu_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    (void)reg;
    (void)name;
    return NULL;
}

static const struct ggml_backend_reg_i g_opennpu_reg_i = {
    /* .get_name         = */ opennpu_reg_get_name,
    /* .get_device_count = */ opennpu_reg_get_device_count,
    /* .get_device       = */ opennpu_reg_get_device,
    /* .get_proc_address = */ opennpu_reg_get_proc_address
};

/* =========================================================================
 * Public API Implementation
 * ========================================================================= */
ggml_backend_reg_t ggml_backend_opennpu_reg(void) {
    ensure_singletons_init();
    return &g_opennpu_reg;
}

ggml_backend_buffer_type_t ggml_backend_opennpu_buffer_type(void) {
    ensure_singletons_init();
    return &g_opennpu_buft;
}

ggml_backend_buffer_type_t ggml_backend_opennpu_weight_buffer_type(void) {
    ensure_singletons_init();
    return &g_opennpu_weight_buft;
}

ggml_backend_t ggml_backend_opennpu_init_with_config(const ggml_opennpu_config_t *cfg) {
    if (!validate_config(cfg)) return NULL;
    ggml_backend_reg_t reg = ggml_backend_opennpu_reg();
    ggml_backend_dev_t dev = opennpu_reg_get_device(reg, 0U);

    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)calloc(1U, sizeof(*bctx));
    if (!bctx) return NULL;
    if (!clone_config_owned(cfg, &bctx->cfg, &bctx->paths)) {
        free(bctx);
        return NULL;
    }
    bctx->telemetry.last_power_degraded = true;
    bctx->telemetry.last_error = GGML_OPENNPU_OK;

    bctx->telemetry.dma_quiescent = true;
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    bool opened = hw_open(&bctx->hw, bctx, &bctx->cfg);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    if (!opened) {
        free(bctx);
        return NULL;
    }
    bctx->telemetry.n_ports = bctx->hw.n_ports;

    ggml_backend_t be = (ggml_backend_t)calloc(1U, sizeof(*be));
    if (!be) {
        hw_close(&bctx->hw);
        free(bctx);
        return NULL;
    }
    be->guid    = &g_opennpu_guid;
    be->iface   = g_opennpu_backend_i;
    be->device  = dev;
    be->context = bctx;
    return be;
}

ggml_backend_t ggml_backend_opennpu_init(void) {
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    return ggml_backend_opennpu_init_with_config(&cfg);
}

bool ggml_backend_is_opennpu(ggml_backend_t backend) {
    if (!backend || !backend->guid) return false;
    return memcmp(backend->guid, &g_opennpu_guid, sizeof(ggml_guid)) == 0;
}

ggml_backend_buffer_t ggml_backend_opennpu_alloc_buffer(
    ggml_backend_t                 backend,
    size_t                         size,
    enum ggml_backend_buffer_usage usage
) {
    if (!ggml_backend_is_opennpu(backend) || !backend->context) return NULL;
    const opennpu_backend_ctx_t *bctx = (const opennpu_backend_ctx_t *)backend->context;
    bool is_weight = (usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_type_t buft = is_weight
                                          ? ggml_backend_opennpu_weight_buffer_type()
                                          : ggml_backend_opennpu_buffer_type();
    ggml_backend_buffer_t buf = alloc_opennpu_buffer_impl(buft, &bctx->cfg, size, is_weight);
    if (buf) {
        buf->usage = usage;
    }
    return buf;
}

ggml_opennpu_err_t ggml_backend_opennpu_buffer_lock_ro(ggml_backend_buffer_t buffer) {
    if (!is_opennpu_buffer(buffer)) return GGML_OPENNPU_ERR_ARG;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    if (ctx->ro_locked) {
        return GGML_OPENNPU_OK;
    }
    /* Refuse sealing if any Q4_0 tensor upload in this buffer is incomplete */
    for (size_t i = 0U; i < ctx->repack_count; ++i) {
        if (!ctx->repack_entries[i].complete) {
            ctx->last_error = GGML_OPENNPU_ERR_REPACK;
            return GGML_OPENNPU_ERR_REPACK;
        }
    }
    if (!buf_promote_weight_slots(ctx)) {
        ctx->last_error = GGML_OPENNPU_ERR_PA_RANGE;
        return GGML_OPENNPU_ERR_PA_RANGE;
    }
    /* One-time sync covering full dirty span for any dirty weight slots before sealing RO=1 */
    if (ctx->mem_backend == OPENNPU_MEM_BACKEND_DRIVER) {
        for (uint32_t s = 0U; s < ctx->slots.count; ++s) {
            if (ctx->slot_dirty[s]) {
                size_t seg_off = ((size_t)s << OPENNPU_SEG_SHIFT) + (size_t)ctx->dirty_lo[s];
                size_t seg_len = (size_t)(ctx->dirty_hi[s] - ctx->dirty_lo[s]);
                if (seg_len > 0U &&
                    buf_sync_range(ctx, seg_off, seg_len, OPENNPU_SYNC_TO_DEVICE, false) != 0) {
                    ctx->last_error = GGML_OPENNPU_ERR_IO;
                    return GGML_OPENNPU_ERR_IO;
                }
            }
        }
    } else if (ctx->slot_dirty[0]) {
        size_t seg_off = (size_t)ctx->dirty_lo[0];
        size_t seg_len = (size_t)(ctx->dirty_hi[0] - ctx->dirty_lo[0]);
        if (seg_len > 0U &&
            buf_sync_range(ctx, seg_off, seg_len, OPENNPU_SYNC_TO_DEVICE, false) != 0) {
            ctx->last_error = GGML_OPENNPU_ERR_IO;
            return GGML_OPENNPU_ERR_IO;
        }
    }
    ctx->ro_locked = true;
    buffer->usage  = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ctx->last_error = GGML_OPENNPU_OK;
    return GGML_OPENNPU_OK;
}

bool ggml_backend_opennpu_buffer_get_info(
    ggml_backend_buffer_t       buffer,
    ggml_opennpu_buffer_info_t *out
) {
    if (!is_opennpu_buffer(buffer) || !out) return false;
    const opennpu_buf_ctx_t *ctx = (const opennpu_buf_ctx_t *)buffer->context;
    memset(out, 0, sizeof(*out));
    out->mem_backend         = ctx->mem_backend;
    out->mock_mode           = ctx->mock_mode;
    out->num_slots           = ctx->slots.count;
    out->slots               = ctx->slots;
    out->pa_w                = ctx->pa_w;
    out->is_weight_buffer    = ctx->is_weight_buffer;
    out->ro_locked           = ctx->ro_locked;
    out->load_sync_calls     = ctx->load_sync_calls;
    out->decode_sync_calls   = ctx->decode_sync_calls;
    out->ro_write_rejects    = ctx->ro_write_rejects;
    out->repacked_q4_tensors = ctx->repacked_q4_tensors;
    out->logical_size        = ctx->logical_size;
    out->backing_size        = ctx->backing_size;
    out->last_error          = ctx->last_error;
    for (uint32_t i = 0U; i < ctx->slots.count; ++i) {
        if ((ctx->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U) {
            out->ro_slots++;
        }
    }
    if (ctx->slots.count > 0U) {
        out->first_slot_pa        = ctx->slots.slots[0].phys_addr;
        out->first_slot_pool_kind = ctx->slots.slots[0].pool_kind;
        out->first_slot_mmu_entry = ctx->slots.slots[0].mmu_entry;
    }
    return true;
}

ggml_opennpu_err_t ggml_backend_opennpu_buffer_last_error(ggml_backend_buffer_t buffer) {
    if (!is_opennpu_buffer(buffer)) return GGML_OPENNPU_ERR_ARG;
    const opennpu_buf_ctx_t *ctx = (const opennpu_buf_ctx_t *)buffer->context;
    return ctx->last_error;
}

bool ggml_backend_opennpu_buffer_get_repacked_w4(
    ggml_backend_buffer_t      buffer,
    const struct ggml_tensor  *tensor,
    const uint8_t            **out_ptr,
    size_t                    *out_bytes
) {
    if (!is_opennpu_buffer(buffer) || !tensor || !out_ptr || !out_bytes) return false;
    opennpu_buf_ctx_t *ctx = (opennpu_buf_ctx_t *)buffer->context;
    const opennpu_repack_entry_t *re = buf_find_repack_for_tensor(ctx, tensor);
    if (!re || !re->complete || re->base_offset > ctx->logical_size ||
        re->w4_bytes > ctx->logical_size - re->base_offset) {
        return false;
    }
    *out_ptr   = ctx->base + re->base_offset;
    *out_bytes = re->w4_bytes;
    return true;
}

/* Distinguish genuine absence (ENOENT) from access/IO errors */
static int path_exists_regular(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0) {
        return S_ISREG(st.st_mode) ? 1 : -1;
    }
    return (errno == ENOENT) ? 0 : -1;
}

static uint32_t fixture_word(const uint8_t *p) {
    return (uint32_t)opennpu_load_le16(p) | ((uint32_t)opennpu_load_le16(p + 2) << 16);
}

/* Compact program header v2. Track just the expanded opcode and flags (words 2 and 3).
 * A compact packet is a 1..4 beat literal or an OP32 delta loop. Never
 * interpret packet control bits as flags or count packets as records. */
static bool fixture_fold(const fixture_meta_t *meta, const uint8_t *image, size_t len, bool *fold) {
    bool found = false;
    for (uint64_t p = 0; p < meta->pages; ++p) {
        const uint8_t *hdr = image + meta->table_off + p * OPENNPU_PAGE_DESC_BYTES;
        if (fixture_word(hdr) != OPENNPU_WIRE_MAGIC || fixture_word(hdr + 4) != 2U) return false;
        uint32_t base = fixture_word(hdr + 8);
        uint32_t desc = fixture_word(hdr + 12);
        bool compact = (desc >> 31) != 0U;
        uint32_t count = desc & 0x7FFFFFFFU;
        if (!count || count > 256U || (base & 15U) || base > len) return false;
        uint32_t beats = compact ? (opennpu_load_le16(hdr + 22) & 0x7FFU) : 4U * count;
        if (!beats || beats > (len - base) / 16U) return false;
        uint32_t op = 0U, flags = 0U, emitted = 0U;
        for (uint32_t pos = 0; pos < beats;) {
            const uint8_t *packet = image + base + pos * 16U;
            uint32_t ctrl = fixture_word(packet + 4);
            uint32_t kind = compact ? ctrl >> 26 : 3U;
            if (kind < 4U) {
                pos += kind + 1U;
                if (pos > beats || ++emitted > count) return false;
                op = fixture_word(packet + 8);
                flags = fixture_word(packet + 12);
                found |= op == 2U && (flags & 128U) != 0U;
            } else {
                if (kind != 32U || !emitted || (ctrl & 0x0300C000U)) return false;
                uint32_t repeats = ((ctrl >> 16) & 255U) + 1U;
                if (repeats > count - emitted) return false;
                uint32_t delta_op = 0U, delta_flags = 0U, mask = 0U;
                const uint32_t offsets[] = {0U, 8U, 12U};
                for (uint32_t i = 0; i < ((ctrl >> 12) & 3U); ++i) {
                    uint32_t index = (ctrl >> (4U * i)) & 15U;
                    if (mask & (1U << index)) return false;
                    mask |= 1U << index;
                    if (index == 2U) delta_op = fixture_word(packet + offsets[i]);
                    if (index == 3U) delta_flags = fixture_word(packet + offsets[i]);
                }
                for (uint32_t i = 0; i < repeats; ++i) {
                    op += delta_op;
                    flags += delta_flags;
                    found |= op == 2U && (flags & 128U) != 0U;
                }
                emitted += repeats;
                ++pos;
            }
        }
        if (emitted != count) return false;
    }
    *fold = found;
    return true;
}

static ggml_opennpu_err_t bind_fixture_locked(
    ggml_backend_t            backend,
    const char               *fixture_dir,
    const struct ggml_cgraph *cgraph,
    uint32_t                  decode_steps,
    double                    total_gops
) {
    if (!ggml_backend_is_opennpu(backend) || !backend->context ||
        !fixture_dir || fixture_dir[0] == '\0' || !cgraph_counts_valid(cgraph) ||
        cgraph->uid == 0ULL || decode_steps == 0U ||
        !isfinite(total_gops) || total_gops < 0.0) {
        return GGML_OPENNPU_ERR_ARG;
    }

    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    if (bctx->hw_faulted) return GGML_OPENNPU_ERR_EXEC;

    char graph_sig[65];
    memset(graph_sig, 0, sizeof(graph_sig));
    if (!compute_cgraph_signature(cgraph, graph_sig)) {
        return GGML_OPENNPU_ERR_ARG;
    }

    /* Find terminal compute node in cgraph to validate output shape at bind time */
    const struct ggml_tensor *last_node = NULL;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor *n = cgraph->nodes[i];
        if (!n) return GGML_OPENNPU_ERR_ARG;
        if (n->op != GGML_OP_NONE && n->op != GGML_OP_VIEW &&
            n->op != GGML_OP_RESHAPE && n->op != GGML_OP_PERMUTE &&
            n->op != GGML_OP_TRANSPOSE) {
            last_node = n;
        }
    }
    size_t last_node_bytes = 0U;
    if (!last_node || !tensor_nbytes_checked(last_node, &last_node_bytes)) {
        return GGML_OPENNPU_ERR_ARG;
    }

    char task_path[1024], img_path[1024], exp_out_path[1024], exp_bin_path[1024], sim_path[1024];
    int n1 = snprintf(task_path,    sizeof(task_path),    "%s/task.json",        fixture_dir);
    int n2 = snprintf(img_path,     sizeof(img_path),     "%s/image.bin",        fixture_dir);
    int n3 = snprintf(exp_out_path, sizeof(exp_out_path), "%s/expected_out.bin", fixture_dir);
    int n4 = snprintf(exp_bin_path, sizeof(exp_bin_path), "%s/expected.bin",     fixture_dir);
    int n5 = snprintf(sim_path,     sizeof(sim_path),     "%s/sim_receipt.json", fixture_dir);
    if (n1 <= 0 || (size_t)n1 >= sizeof(task_path) ||
        n2 <= 0 || (size_t)n2 >= sizeof(img_path) ||
        n3 <= 0 || (size_t)n3 >= sizeof(exp_out_path) ||
        n4 <= 0 || (size_t)n4 >= sizeof(exp_bin_path) ||
        n5 <= 0 || (size_t)n5 >= sizeof(sim_path)) {
        return GGML_OPENNPU_ERR_ARG;
    }

    fixture_meta_t meta;
    if (!parse_fixture_task_json(task_path, &meta)) {
        return GGML_OPENNPU_ERR_FIXTURE;
    }
    if ((uint64_t)last_node_bytes != meta.output_bytes) {
        return GGML_OPENNPU_ERR_BOUNDS;
    }

    int sim_ex = path_exists_regular(sim_path);
    if (sim_ex < 0) return GGML_OPENNPU_ERR_FIXTURE;

    uint64_t sim_cycles = 0ULL;
    char     sim_out_sha[65];
    memset(sim_out_sha, 0, sizeof(sim_out_sha));
    bool     has_sim_receipt = false;
    if (sim_ex == 1) {
        if (!parse_sim_receipt_json(sim_path, &sim_cycles, sim_out_sha, &has_sim_receipt)) {
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        meta.sim_cycles = sim_cycles;
    }

    uint8_t *img = NULL;
    size_t img_len = 0U;
    if (!read_entire_file(img_path, meta.image_bytes, &img, &img_len) ||
        (uint64_t)img_len != meta.image_bytes) {
        free(img);
        return GGML_OPENNPU_ERR_FIXTURE;
    }

    char got_img_sha[65];
    memset(got_img_sha, 0, sizeof(got_img_sha));
    opennpu_sha256_hex(img, img_len, got_img_sha);
    if (strcmp(got_img_sha, meta.image_sha256) != 0) {
        free(img);
        return GGML_OPENNPU_ERR_FIXTURE;
    }

    bool bin_has_op2_flags7 = false;
    bool fold_known = fixture_fold(&meta, img, img_len, &bin_has_op2_flags7);
    if (meta.vector_fold_op2_flags7 && !bin_has_op2_flags7) {
        free(img);
        return GGML_OPENNPU_ERR_FIXTURE;
    }
    meta.vector_fold_op2_flags7 = bin_has_op2_flags7;

    int eo_ex = path_exists_regular(exp_out_path);
    int eb_ex = path_exists_regular(exp_bin_path);
    if (eo_ex < 0 || eb_ex < 0) {
        free(img);
        return GGML_OPENNPU_ERR_FIXTURE;
    }

    uint8_t *exp = NULL;
    size_t exp_len = 0U;
    char exp_sha[65];
    memset(exp_sha, 0, sizeof(exp_sha));

    if (eo_ex == 1) {
        if (!read_entire_file(exp_out_path, meta.output_bytes, &exp, &exp_len) ||
            (uint64_t)exp_len != meta.output_bytes) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        opennpu_sha256_hex(exp, exp_len, exp_sha);
        if (has_sim_receipt && strcmp(exp_sha, sim_out_sha) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        if (meta.has_expected_out_sha && strcmp(exp_sha, meta.expected_out_sha256) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        if (!has_sim_receipt && meta.has_expected_sha && strcmp(exp_sha, meta.expected_sha256) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        if (eb_ex == 1 && meta.has_expected_sha) {
            uint8_t *eb = NULL;
            size_t eb_len = 0U;
            char eb_sha[65];
            memset(eb_sha, 0, sizeof(eb_sha));
            if (!read_entire_file(exp_bin_path, meta.output_bytes, &eb, &eb_len) ||
                (uint64_t)eb_len != meta.output_bytes) {
                free(eb);
                free(img);
                free(exp);
                return GGML_OPENNPU_ERR_FIXTURE;
            }
            opennpu_sha256_hex(eb, eb_len, eb_sha);
            free(eb);
            if (strcmp(eb_sha, meta.expected_sha256) != 0) {
                free(img);
                free(exp);
                return GGML_OPENNPU_ERR_FIXTURE;
            }
        }
    } else if (eb_ex == 1) {
        if (!read_entire_file(exp_bin_path, meta.output_bytes, &exp, &exp_len) ||
            (uint64_t)exp_len != meta.output_bytes) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        opennpu_sha256_hex(exp, exp_len, exp_sha);
        if (meta.has_expected_sha && strcmp(exp_sha, meta.expected_sha256) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        if (meta.has_expected_out_sha && strcmp(exp_sha, meta.expected_out_sha256) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        if (has_sim_receipt && strcmp(exp_sha, sim_out_sha) != 0) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
    } else {
        if (has_sim_receipt || meta.has_expected_sha || meta.has_expected_out_sha) {
            free(img);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
    }

    /* Never allow reference-free bound mock execution that would silently return zeros */
    if (bctx->cfg.mock_mode && exp == NULL) {
        free(img);
        return GGML_OPENNPU_ERR_FIXTURE;
    }

    /* Use ONLY explicit task.json ro_slots (never guess RO slots from output_off alone) */
    uint32_t img_slots = (uint32_t)((meta.image_bytes + OPENNPU_SEG_SIZE - 1ULL) >> OPENNPU_SEG_SHIFT);
    uint32_t ro_slots = 0U;
    if (meta.has_ro_slots) {
        uint32_t out_slot_lo = (uint32_t)(meta.output_off >> OPENNPU_SEG_SHIFT);
        if (meta.ro_slots > (uint64_t)img_slots || meta.ro_slots > (uint64_t)out_slot_lo) {
            free(img);
            free(exp);
            return GGML_OPENNPU_ERR_FIXTURE;
        }
        ro_slots = (uint32_t)meta.ro_slots;
    }

    /* For exclusive legacy udmabuf, release previous resident_buf AFTER validations & BEFORE new alloc */
    if (bctx->cfg.mem_backend == OPENNPU_MEM_BACKEND_UDMABUF && bctx->fixture.bound) {
        unbind_fixture_locked(backend);
    }

    ggml_backend_buffer_t rbuf = alloc_opennpu_buffer_ex(
        ggml_backend_opennpu_buffer_type(), &bctx->cfg, img_len, false, ro_slots
    );
    if (!rbuf || !rbuf->context) {
        free(img);
        free(exp);
        return GGML_OPENNPU_ERR_NOMEM;
    }
    opennpu_buf_ctx_t *fbc = (opennpu_buf_ctx_t *)rbuf->context;
    memcpy(fbc->base, img, img_len);
    (void)buf_mark_dirty(fbc, 0U, img_len);
    if (buf_sync_range(fbc, 0U, img_len, OPENNPU_SYNC_TO_DEVICE, false) != 0) {
        ggml_backend_buffer_free(rbuf);
        free(img);
        free(exp);
        return GGML_OPENNPU_ERR_IO;
    }

    /* Commit new fixture ONLY after all reads, SHA-256 checks & resident staging pass */
    unbind_fixture_locked(backend);
    bctx->fixture.bound           = true;
    bctx->fixture.bound_graph_uid = cgraph->uid;
    memcpy(bctx->fixture.bound_graph_sig, graph_sig, sizeof(bctx->fixture.bound_graph_sig));
    bctx->fixture.meta            = meta;
    bctx->telemetry.vector_fold_available = fold_known;
    bctx->fixture.image           = img;
    bctx->fixture.image_len       = img_len;
    bctx->fixture.expected_out    = exp;
    bctx->fixture.expected_len    = exp_len;
    bctx->fixture.resident_buf    = rbuf;
    bctx->fixture.ro_slots        = ro_slots;
    bctx->fixture.decode_steps    = decode_steps;
    bctx->fixture.total_gops      = total_gops;
    memcpy(bctx->fixture.expected_sha256, exp_sha, sizeof(bctx->fixture.expected_sha256));

    bctx->telemetry.fixture_bound = true;
    bctx->telemetry.last_fixture_parity_ok = false;
    bctx->telemetry.last_output_sha256[0] = '\0';
    bctx->telemetry.weight_load_sync_calls += fbc->load_sync_calls;
    memcpy(bctx->telemetry.last_image_sha256, got_img_sha, sizeof(bctx->telemetry.last_image_sha256));
    memcpy(bctx->telemetry.last_expected_sha256, exp_sha, sizeof(bctx->telemetry.last_expected_sha256));
    return GGML_OPENNPU_OK;
}

ggml_opennpu_err_t ggml_backend_opennpu_bind_fixture_for_graph(
    ggml_backend_t backend, const char *fixture_dir, const struct ggml_cgraph *cgraph,
    uint32_t decode_steps, double total_gops
) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    ggml_opennpu_err_t rc = bind_fixture_locked(backend, fixture_dir, cgraph, decode_steps, total_gops);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return rc;
}

bool ggml_backend_opennpu_fixture_buffer_info(ggml_backend_t backend, ggml_opennpu_buffer_info_t *out) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_backend_ctx_t *b = ggml_backend_is_opennpu(backend) ? backend->context : NULL;
    bool ok = b && b->fixture.bound &&
              ggml_backend_opennpu_buffer_get_info(b->fixture.resident_buf, out);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return ok;
}

static void unbind_fixture_locked(ggml_backend_t backend) {
    if (!ggml_backend_is_opennpu(backend) || !backend->context) return;
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    if (bctx->fixture.resident_buf) {
        ggml_backend_buffer_free(bctx->fixture.resident_buf);
        bctx->fixture.resident_buf = NULL;
    }
    free(bctx->fixture.image);
    free(bctx->fixture.expected_out);
    memset(&bctx->fixture, 0, sizeof(bctx->fixture));
    bctx->telemetry.fixture_bound = false;
    bctx->telemetry.vector_fold_available = false;
    bctx->telemetry.last_vector_fold = false;
    bctx->telemetry.last_fixture_parity_ok = false;
    bctx->telemetry.last_image_sha256[0] = '\0';
    bctx->telemetry.last_output_sha256[0] = '\0';
    bctx->telemetry.last_expected_sha256[0] = '\0';
}

void ggml_backend_opennpu_unbind_fixture(ggml_backend_t backend) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    unbind_fixture_locked(backend);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
}

static ggml_opennpu_err_t recover_locked(opennpu_backend_ctx_t *b) {
    opennpu_run_result_t res = {0};
    ggml_opennpu_telemetry_t *t = &b->telemetry;
    if (!b->quarantined_buf) {
        /* A dirty pre-arm check acquired no DMA lease. Never clear a stale DONE. */
        if (b->hw.hal.quarantined || t->dma_lease_held) return GGML_OPENNPU_ERR_EXEC;
        if (!clean_before_arm(b, &res)) {
            t->last_first_err_diag = res.first_err_diag;
            if (res.mmu_faults) {
                if (!b->hw_faulted || !t->mmu_faults) t->mmu_faults++;
                t->mmu_fault_va = res.mmu_fault_va;
            }
            b->hw_faulted = true;
            return GGML_OPENNPU_ERR_EXEC;
        }
        b->hw_faulted = false;
        return GGML_OPENNPU_OK;
    }

    opennpu_buf_ctx_t *q = b->quarantined_buf->context;
    if (!q || q->dma_quiescent || !device_matches(&b->hw) ||
        !b->result.timed_out ||
        (q->mem_backend == OPENNPU_MEM_BACKEND_DRIVER &&
         (!t->dma_lease_held || (!q->mock_mode && q->mem_fd < 0)))) return GGML_OPENNPU_ERR_EXEC;

    b->hw.active_mem_fd = q->mem_fd;
    opennpu_run_status_t rc = run_hal(b, &res, true);
    b->hw.active_mem_fd = -1;
    t->last_done_status = res.done_status;
    t->last_first_err_diag = res.first_err_diag;
    if (res.mmu_faults) {
        t->mmu_faults++;
        t->mmu_fault_va = res.mmu_fault_va;
    }
    if (!t->dma_quiescent) return rc == OPENNPU_RUN_ERR_IO ? GGML_OPENNPU_ERR_IO : GGML_OPENNPU_ERR_EXEC;
    q->dma_quiescent = true;
    ggml_backend_buffer_free(b->quarantined_buf);
    b->quarantined_buf = NULL;
    b->hw_faulted = false;
    /* Never publish the quarantined output, even after a late completion. */
    return rc == OPENNPU_RUN_OK ? GGML_OPENNPU_OK : GGML_OPENNPU_ERR_EXEC;
}

ggml_opennpu_err_t ggml_backend_opennpu_recover_quiescence(ggml_backend_t backend) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_backend_ctx_t *b = ggml_backend_is_opennpu(backend) ? backend->context : NULL;
    ggml_opennpu_err_t rc = b ? recover_locked(b) : GGML_OPENNPU_ERR_ARG;
    if (b) b->telemetry.last_error = rc;
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return rc;
}

bool ggml_backend_opennpu_get_telemetry(
    ggml_backend_t backend, ggml_opennpu_telemetry_t *out
) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    opennpu_backend_ctx_t *b = ggml_backend_is_opennpu(backend) ? backend->context : NULL;
    bool ok = b && out;
    if (ok) {
        *out = b->telemetry;
        out->hw_faulted = b->hw_faulted;
        out->csr_writes = b->hw.csr_writes;
        out->start_writes = b->hw.start_writes;
        out->ack_writes = b->hw.ack_writes;
    }
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return ok;
}

/* =========================================================================
 * Zero-Copy 4 KiB Head-Major KV-Cache Paging Pool Implementation
 * ========================================================================= */
typedef struct {
    bool     allocated;
    bool     bound;
    uint32_t generation;
    uint32_t slot_idx;
    uint32_t page_in_slot;
    uint64_t dev_va;
    uint64_t phys_addr;
    uint32_t bytes_used;
    uint32_t layer;
    bool     is_v;
    uint32_t head;
    uint32_t logical_page;
} opennpu_kv_page_entry_t;

struct ggml_opennpu_kv_page_pool {
    opennpu_backend_ctx_t   *bctx;
    ggml_backend_buffer_t    rw_buffer;
    uint32_t                 max_pages;
    uint32_t                 live_count;
    uint32_t                 next_scan;
    opennpu_kv_page_entry_t *entries;
};

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_create(
    ggml_backend_t                backend,
    ggml_backend_buffer_t         rw_buffer,
    uint32_t                      max_pages,
    ggml_opennpu_kv_page_pool_t **out_pool
) {
    if (!out_pool) return GGML_OPENNPU_ERR_ARG;
    *out_pool = NULL;
    if (!ggml_backend_is_opennpu(backend) || !backend->context ||
        !is_opennpu_buffer(rw_buffer) || max_pages == 0U) {
        return GGML_OPENNPU_ERR_ARG;
    }
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    opennpu_buf_ctx_t     *bufc = (opennpu_buf_ctx_t *)rw_buffer->context;

    /* Enforce RW-only 3-pool segment buffer (RO/weight buffers are strictly rejected) */
    if (bufc->is_weight_buffer || bufc->ro_locked) {
        return GGML_OPENNPU_ERR_RO_LOCKED;
    }
    if (bufc->mem_backend != OPENNPU_MEM_BACKEND_DRIVER || bufc->slots.count == 0U) {
        return GGML_OPENNPU_ERR_UNSUPPORTED;
    }
    const uint64_t pages_per_slot = (uint64_t)(OPENNPU_SEG_SIZE / GGML_OPENNPU_KV_PAGE_BYTES);
    uint64_t max_from_slots = (uint64_t)bufc->slots.count * pages_per_slot;
    uint64_t max_from_bytes = (uint64_t)bufc->backing_size / (uint64_t)GGML_OPENNPU_KV_PAGE_BYTES;
    uint64_t cap_pages      = (max_from_slots < max_from_bytes) ? max_from_slots : max_from_bytes;
    if ((uint64_t)max_pages > cap_pages) {
        return GGML_OPENNPU_ERR_BOUNDS;
    }

    /* Validate all covered slots are RW and 16 MiB aligned */
    uint32_t needed_slots = (uint32_t)(((uint64_t)max_pages + pages_per_slot - 1ULL) / pages_per_slot);
    if (needed_slots > bufc->slots.count) {
        return GGML_OPENNPU_ERR_BOUNDS;
    }
    for (uint32_t s = 0U; s < needed_slots; ++s) {
        if ((bufc->slots.slots[s].flags & OPENNPU_SLOT_FLAG_RO) != 0U) {
            return GGML_OPENNPU_ERR_RO_LOCKED;
        }
        if ((bufc->slots.slots[s].phys_addr & (OPENNPU_SEG_SIZE - 1ULL)) != 0ULL) {
            return GGML_OPENNPU_ERR_ALIGN;
        }
    }

    ggml_opennpu_kv_page_pool_t *pool =
        (ggml_opennpu_kv_page_pool_t *)calloc(1U, sizeof(*pool));
    if (!pool) return GGML_OPENNPU_ERR_NOMEM;

    pool->entries = (opennpu_kv_page_entry_t *)calloc((size_t)max_pages, sizeof(*pool->entries));
    if (!pool->entries) {
        free(pool);
        return GGML_OPENNPU_ERR_NOMEM;
    }

    pool->bctx       = bctx;
    pool->rw_buffer  = rw_buffer;
    pool->max_pages  = max_pages;
    pool->live_count = 0U;
    pool->next_scan  = 0U;

    for (uint32_t i = 0U; i < max_pages; ++i) {
        uint32_t s_idx = (uint32_t)((uint64_t)i / pages_per_slot);
        uint32_t p_in  = (uint32_t)((uint64_t)i % pages_per_slot);
        uint64_t off   = (uint64_t)p_in * (uint64_t)GGML_OPENNPU_KV_PAGE_BYTES;
        pool->entries[i].allocated    = false;
        pool->entries[i].bound        = false;
        pool->entries[i].generation   = 1U;
        pool->entries[i].slot_idx     = s_idx;
        pool->entries[i].page_in_slot = p_in;
        pool->entries[i].dev_va       = ((uint64_t)s_idx << OPENNPU_SEG_SHIFT) + off;
        pool->entries[i].phys_addr    = bufc->slots.slots[s_idx].phys_addr + off;
        pool->entries[i].bytes_used   = 0U;
    }

    *out_pool = pool;
    return GGML_OPENNPU_OK;
}

void ggml_backend_opennpu_kv_page_pool_destroy(ggml_opennpu_kv_page_pool_t *pool) {
    if (!pool) return;
    if (pool->bctx) {
        pthread_mutex_lock(&g_hw_dispatch_mutex);
        if (pool->bctx->telemetry.kv_pages_live >= (uint64_t)pool->live_count) {
            pool->bctx->telemetry.kv_pages_live -= (uint64_t)pool->live_count;
        } else {
            pool->bctx->telemetry.kv_pages_live = 0ULL;
        }
        pthread_mutex_unlock(&g_hw_dispatch_mutex);
    }
    free(pool->entries);
    free(pool);
}

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_alloc(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *out_page
) {
    if (!pool || !out_page || !pool->entries) return GGML_OPENNPU_ERR_ARG;
    if (pool->live_count >= pool->max_pages) return GGML_OPENNPU_ERR_NOMEM;

    for (uint32_t step = 0U; step < pool->max_pages; ++step) {
        uint32_t idx = (pool->next_scan + step) % pool->max_pages;
        opennpu_kv_page_entry_t *e = &pool->entries[idx];
        if (!e->allocated) {
            e->allocated  = true;
            e->bound      = false;
            e->bytes_used = 0U;
            pool->live_count++;
            pool->next_scan = (idx + 1U) % pool->max_pages;
            if (pool->bctx) {
                pthread_mutex_lock(&g_hw_dispatch_mutex);
                pool->bctx->telemetry.kv_pages_live++;
                pthread_mutex_unlock(&g_hw_dispatch_mutex);
            }
            out_page->slot_idx       = e->slot_idx;
            out_page->mmu_entry      = e->slot_idx;
            out_page->page_idx       = idx;
            out_page->generation     = e->generation;
            out_page->dev_va         = e->dev_va;
            out_page->phys_addr      = e->phys_addr;
            out_page->bytes_used     = 0U;
            out_page->capacity_bytes = GGML_OPENNPU_KV_PAGE_BYTES;
            return GGML_OPENNPU_OK;
        }
    }
    return GGML_OPENNPU_ERR_NOMEM;
}

static opennpu_kv_page_entry_t *kv_pool_validate_handle(
    ggml_opennpu_kv_page_pool_t  *pool,
    const ggml_opennpu_kv_page_t *page
) {
    if (!pool || !page || !pool->entries) return NULL;
    if (page->page_idx >= pool->max_pages) return NULL;
    opennpu_kv_page_entry_t *e = &pool->entries[page->page_idx];
    if (!e->allocated || page->generation == 0U || e->generation != page->generation) {
        return NULL;
    }
    if (e->slot_idx != page->slot_idx || e->dev_va != page->dev_va || e->phys_addr != page->phys_addr) {
        return NULL;
    }
    return e;
}

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_bind(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page,
    uint32_t                     layer,
    bool                         is_v,
    uint32_t                     head,
    uint32_t                     logical_page
) {
    opennpu_kv_page_entry_t *e = kv_pool_validate_handle(pool, page);
    if (!e) return GGML_OPENNPU_ERR_ARG;

    /* Enforce unique (layer, is_v, head, logical_page) ownership across live bound pages */
    for (uint32_t i = 0U; i < pool->max_pages; ++i) {
        if (i == page->page_idx) continue;
        const opennpu_kv_page_entry_t *other = &pool->entries[i];
        if (other->allocated && other->bound &&
            other->layer == layer &&
            other->is_v == is_v &&
            other->head == head &&
            other->logical_page == logical_page) {
            return GGML_OPENNPU_ERR_ARG;
        }
    }
    e->bound        = true;
    e->layer        = layer;
    e->is_v         = is_v;
    e->head         = head;
    e->logical_page = logical_page;
    return GGML_OPENNPU_OK;
}

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_lookup(
    const ggml_opennpu_kv_page_pool_t *pool,
    uint32_t                           layer,
    bool                               is_v,
    uint32_t                           head,
    uint32_t                           logical_page,
    ggml_opennpu_kv_page_t            *out_page
) {
    if (!pool || !pool->entries || !out_page || !is_opennpu_buffer(pool->rw_buffer)) {
        return GGML_OPENNPU_ERR_ARG;
    }
    const opennpu_buf_ctx_t *bufc = (const opennpu_buf_ctx_t *)pool->rw_buffer->context;
    for (uint32_t i = 0U; i < pool->max_pages; ++i) {
        const opennpu_kv_page_entry_t *e = &pool->entries[i];
        if (e->allocated && e->bound &&
            e->layer == layer && e->is_v == is_v &&
            e->head == head && e->logical_page == logical_page) {
            if (e->slot_idx >= bufc->slots.count) {
                return GGML_OPENNPU_ERR_BOUNDS;
            }
            uint64_t expected_pa = bufc->slots.slots[e->slot_idx].phys_addr +
                                   (uint64_t)e->page_in_slot * (uint64_t)GGML_OPENNPU_KV_PAGE_BYTES;
            if (expected_pa != e->phys_addr) {
                return GGML_OPENNPU_ERR_PA_RANGE;
            }
            out_page->slot_idx       = e->slot_idx;
            out_page->mmu_entry      = e->slot_idx;
            out_page->page_idx       = i;
            out_page->generation     = e->generation;
            out_page->dev_va         = e->dev_va;
            out_page->phys_addr      = e->phys_addr;
            out_page->bytes_used     = e->bytes_used;
            out_page->capacity_bytes = GGML_OPENNPU_KV_PAGE_BYTES;
            return GGML_OPENNPU_OK;
        }
    }
    return GGML_OPENNPU_ERR_BOUNDS;
}

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_advance(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page,
    uint32_t                     add_bytes
) {
    opennpu_kv_page_entry_t *e = kv_pool_validate_handle(pool, page);
    if (!e || !e->bound) return GGML_OPENNPU_ERR_ARG;
    if (add_bytes > GGML_OPENNPU_KV_PAGE_BYTES - e->bytes_used) {
        return GGML_OPENNPU_ERR_BOUNDS;
    }
    e->bytes_used   += add_bytes;
    page->bytes_used = e->bytes_used;
    return GGML_OPENNPU_OK;
}

ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_evict(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page
) {
    opennpu_kv_page_entry_t *e = kv_pool_validate_handle(pool, page);
    if (!e) return GGML_OPENNPU_ERR_ARG;
    e->allocated  = false;
    e->bound      = false;
    e->bytes_used = 0U;
    e->generation++;
    if (e->generation == 0U) e->generation = 1U;
    if (pool->live_count > 0U) pool->live_count--;
    if (pool->bctx) {
        pthread_mutex_lock(&g_hw_dispatch_mutex);
        if (pool->bctx->telemetry.kv_pages_live > 0ULL) pool->bctx->telemetry.kv_pages_live--;
        pthread_mutex_unlock(&g_hw_dispatch_mutex);
    }
    page->generation = 0U;
    page->bytes_used = 0U;
    return GGML_OPENNPU_OK;
}

static bool translate_va_locked(
    ggml_backend_t backend,
    uint64_t       dev_va,
    uint64_t      *out_phys_addr
) {
    if (!ggml_backend_is_opennpu(backend) || !backend->context || !out_phys_addr) {
        return false;
    }
    opennpu_backend_ctx_t *bctx = (opennpu_backend_ctx_t *)backend->context;
    uint64_t slot = dev_va >> OPENNPU_SEG_SHIFT;
    if (slot >= 256ULL || bctx->hw_faulted || !device_matches(&bctx->hw) ||
        (hw_reg_read(&bctx->hw, OPENNPU_MMU_REG_STATUS) & 0x407U) != OPENNPU_MMU_STAT_INIT_DONE)
        return false;
    uint32_t ctrl = hw_reg_read(&bctx->hw, OPENNPU_MMU_REG_CTRL);
    if ((ctrl & 0x37U) != ((bctx->cfg.ctx_id << 4) | (bctx->cfg.ctx_id << 1) | 1U)) return false;
    uint32_t entry = hw_reg_read(&bctx->hw, OPENNPU_MMU_TBL_BASE + (uint32_t)slot * 4U);
    if ((entry & (1U << 31)) == 0U) return false; /* Valid bit [31] not set */
    uint64_t pa_base = ((uint64_t)(entry & 0xFFFFFFU)) << OPENNPU_SEG_SHIFT;
    *out_phys_addr = pa_base + (dev_va & (OPENNPU_SEG_SIZE - 1ULL));
    return true;
}

bool ggml_backend_opennpu_mmu_translate_va(
    ggml_backend_t backend, uint64_t dev_va, uint64_t *out_phys_addr
) {
    pthread_mutex_lock(&g_hw_dispatch_mutex);
    bool ok = translate_va_locked(backend, dev_va, out_phys_addr);
    pthread_mutex_unlock(&g_hw_dispatch_mutex);
    return ok;
}

GGML_BACKEND_DL_IMPL(ggml_backend_opennpu_reg)

/* =========================================================================
 * Standalone ggml Backend Runtime Wrappers (!OPENNPU_USE_UPSTREAM_GGML)
 * ========================================================================= */
#ifndef OPENNPU_USE_UPSTREAM_GGML

ggml_backend_buffer_t ggml_backend_buffer_init(
    ggml_backend_buffer_type_t   buft,
    struct ggml_backend_buffer_i iface,
    void                        *context,
    size_t                       size
) {
    ggml_backend_buffer_t buf = (ggml_backend_buffer_t)calloc(1U, sizeof(*buf));
    if (!buf) return NULL;
    buf->iface   = iface;
    buf->buft    = buft;
    buf->context = context;
    buf->size    = size;
    buf->usage   = GGML_BACKEND_BUFFER_USAGE_ANY;
    return buf;
}

const char *ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    return (buft && buft->iface.get_name) ? buft->iface.get_name(buft) : NULL;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return (buft && buft->iface.alloc_buffer) ? buft->iface.alloc_buffer(buft, size) : NULL;
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return (buft && buft->iface.get_alignment) ? buft->iface.get_alignment(buft) : 1U;
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    return (buft && buft->iface.get_max_size) ? buft->iface.get_max_size(buft) : SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor *tensor) {
    if (!buft || !tensor) return 0U;
    if (buft->iface.get_alloc_size) return buft->iface.get_alloc_size(buft, tensor);
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    return (buft && buft->iface.is_host) ? buft->iface.is_host(buft) : false;
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    if (buffer->iface.free_buffer) {
        buffer->iface.free_buffer(buffer);
    }
    free(buffer);
}

void *ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    return (buffer && buffer->iface.get_base) ? buffer->iface.get_base(buffer) : NULL;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    return buffer ? buffer->size : 0U;
}

enum ggml_status ggml_backend_buffer_init_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor   *tensor
) {
    if (!buffer || !tensor) return GGML_STATUS_FAILED;
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (buffer && buffer->iface.clear) buffer->iface.clear(buffer, value);
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    if (buffer && buffer->iface.reset) buffer->iface.reset(buffer);
}

void ggml_backend_buffer_set_usage(
    ggml_backend_buffer_t          buffer,
    enum ggml_backend_buffer_usage usage
) {
    if (buffer) buffer->usage = usage;
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    return buffer ? buffer->usage : GGML_BACKEND_BUFFER_USAGE_ANY;
}

void ggml_backend_tensor_set(
    struct ggml_tensor *tensor,
    const void         *data,
    size_t              offset,
    size_t              size
) {
    if (!tensor || !tensor->buffer || !tensor->buffer->iface.set_tensor) return;
    tensor->buffer->iface.set_tensor(tensor->buffer, tensor, data, offset, size);
}

void ggml_backend_tensor_get(
    const struct ggml_tensor *tensor,
    void                     *data,
    size_t                    offset,
    size_t                    size
) {
    if (!tensor || !tensor->buffer || !tensor->buffer->iface.get_tensor) return;
    tensor->buffer->iface.get_tensor(tensor->buffer, tensor, data, offset, size);
}

const char *ggml_backend_name(ggml_backend_t backend) {
    return (backend && backend->iface.get_name) ? backend->iface.get_name(backend) : NULL;
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend && backend->iface.free) backend->iface.free(backend);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    if (backend && backend->iface.synchronize) backend->iface.synchronize(backend);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph *cgraph) {
    if (!backend || !backend->iface.graph_compute) return GGML_STATUS_FAILED;
    return backend->iface.graph_compute(backend, cgraph);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    return backend ? backend->device : NULL;
}

const char *ggml_backend_dev_name(ggml_backend_dev_t device) {
    return (device && device->iface.get_name) ? device->iface.get_name(device) : NULL;
}

const char *ggml_backend_dev_description(ggml_backend_dev_t device) {
    return (device && device->iface.get_description) ? device->iface.get_description(device) : NULL;
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t *free_bytes, size_t *total_bytes) {
    if (device && device->iface.get_memory) {
        device->iface.get_memory(device, free_bytes, total_bytes);
    }
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    return (device && device->iface.get_type)
               ? device->iface.get_type(device)
               : GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props *props) {
    if (device && device->iface.get_props) device->iface.get_props(device, props);
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char *params) {
    return (device && device->iface.init_backend) ? device->iface.init_backend(device, params) : NULL;
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    return (device && device->iface.get_buffer_type) ? device->iface.get_buffer_type(device) : NULL;
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor *op) {
    return (device && device->iface.supports_op) ? device->iface.supports_op(device, op) : false;
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return (device && device->iface.supports_buft) ? device->iface.supports_buft(device, buft) : false;
}

const char *ggml_backend_reg_name(ggml_backend_reg_t reg) {
    return (reg && reg->iface.get_name) ? reg->iface.get_name(reg) : NULL;
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    return (reg && reg->iface.get_device_count) ? reg->iface.get_device_count(reg) : 0U;
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    return (reg && reg->iface.get_device) ? reg->iface.get_device(reg, index) : NULL;
}

void *ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    return (reg && reg->iface.get_proc_address) ? reg->iface.get_proc_address(reg, name) : NULL;
}

#endif /* !OPENNPU_USE_UPSTREAM_GGML */
