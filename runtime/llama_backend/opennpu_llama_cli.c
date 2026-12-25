#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

/*
 * opennpu-llama replays compiled fixtures and records telemetry.
 *
 * Links ggml_opennpu (6-port OPENNPU_MMU_REG_CAP 4|6, 139.986 MHz, pre-ACK 0x00C + 0x098
 * FIRST_ERR_DIAG fail-closed capture, 40-bit multi-slot RO=1 resident weights,
 * zero-copy 4 KiB head-major KV-cache paging pool lifecycle, and 18-rail INA226).
 *
 * Supports deterministic --mock CI/Valgrind mode AND --hardware ZCU102 silicon mode.
 * Streaming diagnostics go to stderr; stdout (or --json-out) emits strict RFC-8259 JSON.
 */

#include "ggml_opennpu.h"
#include "opennpu_receipt.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef struct {
    const char *model_name;
    const char *fixture_dir;
    const char *uio_path;
    const char *ina226_root;
    const char *json_out_path;
    uint32_t    prompt_tokens;
    uint32_t    decode_steps;
    uint32_t    kv_pages;
    uint32_t    expected_ports;
    uint32_t    mock_hw_ports;
    uint32_t    mock_inject_done_status;
    uint32_t    mock_inject_first_err_diag;
    bool        seen_mock_hw_ports;
    bool        seen_inject_done;
    bool        seen_inject_diag;
    double      core_freq_mhz;
    bool        mock_mode;
    bool        quiet;
    bool        bind_only;
    bool        once;
} cli_opts_t;

typedef struct {
    const char *name;
    uint32_t    weight_slots_16m;
    uint32_t    num_layers;
    uint32_t    num_kv_heads;
    double      gops_per_step;
} model_profile_t;

static const model_profile_t k_models[] = {
    { "qwen3-0.6b", 2U, 28U, 8U, 1.20 },
    { "qwen3-1.7b", 4U, 28U, 8U, 3.40 },
};

static const model_profile_t *find_model_profile(const char *name) {
    if (!name) return NULL;
    for (size_t i = 0U; i < sizeof(k_models) / sizeof(k_models[0]); ++i) {
        if (strcmp(k_models[i].name, name) == 0) {
            return &k_models[i];
        }
    }
    return NULL;
}

static bool now_ms_checked(double *out_ms) {
    struct timespec ts;
    if (!out_ms || clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return false;
    *out_ms = (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
    return isfinite(*out_ms);
}

/* Strict unsigned 32-bit parser: decimal or 0x-hex only, no leading whitespace or octal */
static bool parse_u32_strict(const char *s, uint32_t *out) {
    if (!s || !out || *s == '\0') return false;
    if (isspace((unsigned char)*s) || *s == '+' || *s == '-') return false;
    int base = 10;
    const char *p = s;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        base = 16;
        p += 2;
        if (*p == '\0') return false;
        for (const char *q = p; *q; ++q) {
            if (!isxdigit((unsigned char)*q)) return false;
        }
    } else {
        if (p[0] == '0' && p[1] != '\0') return false; /* Reject implicit octal */
        for (const char *q = p; *q; ++q) {
            if (!isdigit((unsigned char)*q)) return false;
        }
    }
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(p, &end, base);
    if (errno != 0 || !end || *end != '\0' || v > 0xFFFFFFFFUL) return false;
    *out = (uint32_t)v;
    return true;
}

static bool parse_f64_strict(const char *s, double *out) {
    if (!s || !out || *s == '\0' || isspace((unsigned char)*s)) return false;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v) || v <= 0.0) return false;
    *out = v;
    return true;
}

static bool is_valid_port_choice(uint32_t p) {
    return (p == 0U || p == 4U || p == 6U);
}

static bool telemetry_is_clean(const ggml_opennpu_telemetry_t *t) {
    return t != NULL &&
           t->last_done_status == 0U &&
           t->last_first_err_diag == 0U &&
           t->mmu_faults == 0U &&
           t->decode_weight_sync_calls == 0ULL &&
           t->kv_host_copy_bytes == 0ULL;
}

static bool init_tensor_2d(
    struct ggml_tensor   *t,
    enum ggml_type        type,
    int64_t               ne0,
    int64_t               ne1,
    ggml_backend_buffer_t buf,
    size_t                byte_offset
) {
    memset(t, 0, sizeof(*t));
    t->type = type;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = 1;
    t->ne[3] = 1;
    size_t blck = (size_t)ggml_blck_size(type);
    size_t tsz  = ggml_type_size(type);
    ggml_opennpu_buffer_info_t info;
    if (!ggml_backend_opennpu_buffer_get_info(buf, &info) ||
        byte_offset > info.logical_size || ne0 <= 0 || ne1 <= 0 ||
        blck == 0U || tsz == 0U || (size_t)ne0 % blck != 0U ||
        (size_t)ne0 / blck > SIZE_MAX / tsz) return false;
    t->nb[0] = tsz;
    t->nb[1] = ((size_t)ne0 / blck) * tsz;
    if ((size_t)ne1 > (info.logical_size - byte_offset) / t->nb[1]) return false;
    t->nb[2] = t->nb[1] * (size_t)ne1;
    t->nb[3] = t->nb[2];
    t->buffer = buf;
    uint8_t *base = (uint8_t *)ggml_backend_buffer_get_base(buf);
    if (!base) return false;
    t->data = base + byte_offset;
    return true;
}

static void json_write_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            if (*p == '"')       fputs("\\\"", fp);
            else if (*p == '\\') fputs("\\\\", fp);
            else if (*p == '\b') fputs("\\b", fp);
            else if (*p == '\f') fputs("\\f", fp);
            else if (*p == '\n') fputs("\\n", fp);
            else if (*p == '\r') fputs("\\r", fp);
            else if (*p == '\t') fputs("\\t", fp);
            else if (*p < 0x20U) fprintf(fp, "\\u%04x", (unsigned)*p);
            else if (*p < 0x7FU) fputc((int)*p, fp);
        }
    }
    fputc('"', fp);
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <qwen3-0.6b|qwen3-1.7b>  Simulated model footprint profile (default: qwen3-0.6b)\n"
        "  --fixture <dir>                  Compiled fixture dir (required)\n"
        "  --prompt-tokens <N>              Prompt metadata label (default: 8)\n"
        "  --tokens <N>                     Decode fixture replay steps (default: 8, max: 256)\n"
        "  --kv-pages <N>                   4 KiB KV page pool capacity (default: 32)\n"
        "  --ports <0|4|6>                  Expected MMU port count (default: 6)\n"
        "  --uio <auto|/dev/uioN>           UIO device path or 'auto' (default: auto)\n"
        "  --mock-hw-ports <0|4|6>          Mock-only: simulated HW port count (default: 6)\n"
        "  --freq-mhz <F>                   Configured core clock MHz (default: 139.986)\n"
        "  --mock | --hardware              Execution mode (default: --mock)\n"
        "  --bind-only                      Verify allocations and binding without CSR writes\n"
        "  --once                           Run only the first graph (one hardware task)\n"
        "  --ina226-root <dir>              Optional 18-rail INA226 hwmon root\n"
        "  --json-out <path>                Write JSON telemetry receipt to file\n"
        "  --inject-done-status <u32>       Mock-only negative control: inject 0x00C\n"
        "  --inject-first-err-diag <u32>    Mock-only negative control: inject 0x098\n"
        "  --quiet                          Suppress stderr streaming trace\n",
        prog);
}

static bool parse_args(int argc, char **argv, cli_opts_t *o) {
    memset(o, 0, sizeof(*o));
    o->model_name     = "qwen3-0.6b";
    o->uio_path       = "auto";
    o->prompt_tokens  = 8U;
    o->decode_steps   = 8U;
    o->kv_pages       = 32U;
    o->expected_ports = 6U;
    o->mock_hw_ports  = 6U;
    o->core_freq_mhz  = 139.986;
    o->mock_mode      = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            o->model_name = argv[++i];
        } else if (strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) {
            o->fixture_dir = argv[++i];
        } else if (strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], &o->prompt_tokens) || o->prompt_tokens == 0U || o->prompt_tokens > 4096U) return false;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], &o->decode_steps) || o->decode_steps == 0U || o->decode_steps > 256U) return false;
        } else if (strcmp(argv[i], "--kv-pages") == 0 && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], &o->kv_pages) || o->kv_pages == 0U || o->kv_pages > 4096U) return false;
        } else if (strcmp(argv[i], "--ports") == 0 && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], &o->expected_ports) || !is_valid_port_choice(o->expected_ports)) return false;
        } else if (strcmp(argv[i], "--uio") == 0 && i + 1 < argc) {
            o->uio_path = argv[++i];
        } else if (strcmp(argv[i], "--mock-hw-ports") == 0 && i + 1 < argc) {
            o->seen_mock_hw_ports = true;
            if (!parse_u32_strict(argv[++i], &o->mock_hw_ports) || !is_valid_port_choice(o->mock_hw_ports)) return false;
        } else if (strcmp(argv[i], "--freq-mhz") == 0 && i + 1 < argc) {
            if (!parse_f64_strict(argv[++i], &o->core_freq_mhz)) return false;
        } else if (strcmp(argv[i], "--mock") == 0) {
            o->mock_mode = true;
        } else if (strcmp(argv[i], "--hardware") == 0) {
            o->mock_mode = false;
        } else if (strcmp(argv[i], "--ina226-root") == 0 && i + 1 < argc) {
            o->ina226_root = argv[++i];
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            o->json_out_path = argv[++i];
        } else if (strcmp(argv[i], "--inject-done-status") == 0 && i + 1 < argc) {
            o->seen_inject_done = true;
            if (!parse_u32_strict(argv[++i], &o->mock_inject_done_status)) return false;
        } else if (strcmp(argv[i], "--inject-first-err-diag") == 0 && i + 1 < argc) {
            o->seen_inject_diag = true;
            if (!parse_u32_strict(argv[++i], &o->mock_inject_first_err_diag)) return false;
        } else if (strcmp(argv[i], "--bind-only") == 0) {
            o->bind_only = true;
        } else if (strcmp(argv[i], "--once") == 0) {
            o->once = true;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            o->quiet = true;
        } else {
            return false;
        }
    }
    if (!o->fixture_dir || o->fixture_dir[0] == '\0') return false;
    if (!find_model_profile(o->model_name)) return false;
    if (!o->mock_mode && (o->seen_mock_hw_ports || o->seen_inject_done || o->seen_inject_diag)) {
        return false; /* Reject ALL mock-only flags by presence in hardware mode */
    }
    if (o->bind_only && o->once) return false;
    if (o->kv_pages < o->decode_steps) return false;
    return true;
}

/* Read only the bounded geometry needed to form the tensors. The backend
 * separately validates the complete task and image at bind time. */
#define COMPUTE_BYTES (64U * 1024U)

static const char *skip_space(const char *s) {
    while (isspace((unsigned char)*s)) ++s;
    return s;
}

static const char *field_value(const char *s, const char *key) {
    const char *p = strstr(s, key);
    if (!p) return NULL;
    p = skip_space(p + strlen(key));
    return *p == ':' ? skip_space(p + 1) : NULL;
}

static bool read_dimension(const char **p, uint32_t *out) {
    if (!*p || !isdigit((unsigned char)**p) || **p == '0') return false;
    errno = 0;
    char *end;
    unsigned long v = strtoul(*p, &end, 10);
    if (errno || v == 0UL || v > COMPUTE_BYTES) return false;
    *p = skip_space(end);
    *out = (uint32_t)v;
    return true;
}

static bool parse_fixture_geometry(
    const char *fixture_dir,
    int64_t *out_m, int64_t *out_n, int64_t *out_k, uint64_t *out_bytes
) {
    char path[1024], buf[65536];
    int len = snprintf(path, sizeof(path), "%s/task.json", fixture_dir);
    if (len <= 0 || (size_t)len >= sizeof(path)) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    size_t nr = fread(buf, 1, sizeof(buf), fp);
    bool ok = !ferror(fp) && nr < sizeof(buf) && !memchr(buf, 0, nr);
    if (fclose(fp) != 0 || !ok) return false;
    buf[nr] = '\0';

    uint32_t m, n, k, bytes;
    const char *p = field_value(buf, "\"output_bytes\"");
    if (!read_dimension(&p, &bytes) || (*p != ',' && *p != '}')) return false;
    p = field_value(buf, "\"logical_output_shape\"");
    if (!p || *p != '[') return false;
    p = skip_space(p + 1);
    if (!read_dimension(&p, &m) || *p != ',') return false;
    p = skip_space(p + 1);
    if (!read_dimension(&p, &n) || *p != ']' || (uint64_t)m * n * sizeof(float) != bytes)
        return false;

    /* Legacy fixtures omit input_k. Their input is one dense M x K F32 file. */
    if (strstr(buf, "\"input_k\"")) {
        p = field_value(buf, "\"input_k\"");
        if (!read_dimension(&p, &k) || (*p != ',' && *p != '}')) return false;
    } else {
        len = snprintf(path, sizeof(path), "%s/x_in_f32.bin", fixture_dir);
        struct stat st;
        size_t stride = (size_t)m * sizeof(float);
        if (len <= 0 || (size_t)len >= sizeof(path) || stat(path, &st) != 0 ||
            !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > COMPUTE_BYTES ||
            (size_t)st.st_size % stride != 0U) return false;
        k = (uint32_t)((size_t)st.st_size / stride);
    }
    if (k == 0U || k % 32U != 0U || (uint64_t)m * k * sizeof(float) > COMPUTE_BYTES) return false;
    *out_m = m;
    *out_n = n;
    *out_k = k;
    *out_bytes = bytes;
    return true;
}

enum { WEIGHTS, COMPUTE, KV, FIXTURE, BUFFER_COUNT };

/* Each slot spans exactly 16 MiB in PA space even for a smaller mock heap
 * allocation. Compare every aligned base across all four independent FDs. */
static bool check_layout(const ggml_opennpu_buffer_info_t *buffers, bool mock_mode) {
    uint64_t bases[BUFFER_COUNT * OPENNPU_MAX_SLOTS];
    size_t used = 0U;
    for (unsigned i = 0U; i < BUFFER_COUNT; ++i) {
        const ggml_opennpu_buffer_info_t *b = &buffers[i];
        if (b->mem_backend != OPENNPU_MEM_BACKEND_DRIVER || b->mock_mode != mock_mode ||
            b->last_error != GGML_OPENNPU_OK || b->logical_size == 0U ||
            b->logical_size > b->backing_size || b->num_slots == 0U ||
            b->num_slots > OPENNPU_MAX_SLOTS || b->slots.count != b->num_slots ||
            b->pa_w != OPENNPU_PA_W_ZCU102 || b->slots.pa_w != b->pa_w ||
            (b->logical_size - 1U) / OPENNPU_SEG_SIZE + 1U != b->num_slots ||
            (!mock_mode && b->backing_size != b->num_slots * OPENNPU_SEG_SIZE)) return false;
        for (uint32_t j = 0U; j < b->num_slots; ++j) {
            const struct opennpu_slot_info *s = &b->slots.slots[j];
            uint64_t pa = s->phys_addr;
            bool low = s->pool_kind == OPENNPU_POOL_LOW_CMA || s->pool_kind == OPENNPU_POOL_LOW_PAGE;
            bool high = s->pool_kind == OPENNPU_POOL_HIGH_DDR;
            if (s->slot_idx != j || pa != s->dma_addr || (pa & OPENNPU_SEG_MASK) ||
                !((low && pa < 0x80000000ULL) ||
                  (high && pa >= 0x800000000ULL && pa < 0x880000000ULL))) return false;
            for (size_t k = 0U; k < used; ++k)
                if (bases[k] == pa) return false;
            bases[used++] = pa;
        }
    }
    return true;
}

static void write_layout(FILE *fp, const ggml_opennpu_buffer_info_t *buffers) {
    static const char *const names[] = { "weights", "compute", "kv", "fixture" };
    fprintf(fp, "  \"buffers\": [");
    for (unsigned i = 0U; i < BUFFER_COUNT; ++i) {
        const ggml_opennpu_buffer_info_t *b = &buffers[i];
        fprintf(fp, "%s{\"role\":\"%s\",\"logical_bytes\":%zu,\"backing_bytes\":%zu,\"slots\":[",
                i ? "," : "", names[i], b->logical_size, b->backing_size);
        for (uint32_t j = 0U; j < b->num_slots && j < OPENNPU_MAX_SLOTS; ++j) {
            const struct opennpu_slot_info *s = &b->slots.slots[j];
            fprintf(fp, "%s{\"pa\":\"0x%010llx\",\"pool_kind\":%u}",
                    j ? "," : "", (unsigned long long)s->phys_addr, s->pool_kind);
        }
        fprintf(fp, "]}");
    }
    fprintf(fp, "],\n");
}

/* Count attempted writes, including rejected ones. A truncated log cannot
 * establish absence of writes, so never present a partial count as complete. */
typedef struct {
    bool complete;
    size_t writes, starts, acks, errors;
} mock_counts_t;

static mock_counts_t count_mock_writes(ggml_backend_t be) {
    ggml_opennpu_mmio_t log[GGML_OPENNPU_MOCK_LOG_CAP];
    size_t n = ggml_backend_opennpu_mock_log(be, log, GGML_OPENNPU_MOCK_LOG_CAP);
    mock_counts_t c = {0};
    if (n > GGML_OPENNPU_MOCK_LOG_CAP) return c;
    c.complete = true;
    for (size_t i = 0U; i < n; ++i) {
        if (log[i].rc != 0) ++c.errors;
        if (!log[i].write) continue;
        ++c.writes;
        if (log[i].off == OPENNPU_CORE_REG_CTRL && log[i].val == 1U) ++c.starts;
        if (log[i].off == OPENNPU_CORE_REG_CTRL && log[i].val == 2U) ++c.acks;
    }
    return c;
}

static bool phase(const cli_opts_t *opts, const char *name) {
    return opts->quiet ||
           (fprintf(stderr, "[OpenNPU] phase=%s\n", name) >= 0 && fflush(stderr) == 0);
}

static bool output_verified(const ggml_opennpu_telemetry_t *tel) {
    return telemetry_is_clean(tel) && tel->last_fixture_parity_ok &&
           strlen(tel->last_output_sha256) == 64U &&
           strcmp(tel->last_output_sha256, tel->last_expected_sha256) == 0;
}

int main(int argc, char **argv) {
    cli_opts_t opts;
    if (!parse_args(argc, argv, &opts)) {
        usage(argv[0]);
        return 2;
    }
    const model_profile_t *mp = find_model_profile(opts.model_name);

    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode                  = opts.mock_mode;
    cfg.trace_phases               = opts.once && !opts.quiet;
    cfg.uio_path                   = opts.uio_path;
    cfg.core_freq_mhz              = opts.core_freq_mhz;
    cfg.expected_n_ports           = opts.expected_ports;
    cfg.mock_hw_n_ports            = opts.mock_mode ? opts.mock_hw_ports : 0U;
    cfg.strict_ro_lock             = true;
    cfg.enable_vector_fold         = true;
    cfg.mock_inject_done_status    = opts.mock_inject_done_status;
    cfg.mock_inject_first_err_diag = opts.mock_inject_first_err_diag;
    if (opts.ina226_root && opts.ina226_root[0] != '\0') {
        cfg.ina226_hwmon_root = opts.ina226_root;
        cfg.enable_ina226     = true;
    } else {
        cfg.ina226_hwmon_root = NULL;
        cfg.enable_ina226     = false;
    }

    bool run_ok = false, cleanup_ok = true, bound = false;
    bool slots_verified = false, telemetry_valid = false;
    mock_counts_t mmio = {0};
    uint32_t completed_steps = 0U;
    double sum_decode_ms = 0.0, first_dispatch_ms = 0.0;
    double alloc_start = 0.0, alloc_end = 0.0, sync_end = 0.0, bind_start = 0.0, bind_end = 0.0;
    ggml_opennpu_buffer_info_t buffers[BUFFER_COUNT] = {0};
    ggml_opennpu_telemetry_t tel = {0};
    int64_t fix_m = 0, fix_n = 0, fix_k = 0;
    uint64_t fix_output_bytes = 0ULL;
    ggml_backend_t               be     = NULL;
    ggml_backend_buffer_t        wb     = NULL;
    ggml_backend_buffer_t        cb     = NULL;
    ggml_backend_buffer_t        kvb    = NULL;
    ggml_opennpu_kv_page_pool_t *kvpool = NULL;
    ggml_opennpu_kv_page_t      *pages  = NULL;
    double                      *tok_ms = NULL;
    uint32_t                     alloc_pages = 0U;

    if (!parse_fixture_geometry(opts.fixture_dir, &fix_m, &fix_n, &fix_k, &fix_output_bytes)) {
        fprintf(stderr, "[ERROR] Invalid fixture geometry in '%s'\n", opts.fixture_dir);
        goto cleanup;
    }
    if (!phase(&opts, "preflight")) goto cleanup;
    be = ggml_backend_opennpu_init_with_config(&cfg);
    if (!be) {
        fprintf(stderr, "[ERROR] Failed to initialize OpenNPU backend (ports=%u, mock=%d)\n",
                opts.expected_ports, opts.mock_mode ? 1 : 0);
        goto cleanup;
    }

    if (!phase(&opts, "device_ready")) goto cleanup;
    if (!phase(&opts, "allocate_weights") || !now_ms_checked(&alloc_start)) goto cleanup;
    size_t w_bytes = (size_t)mp->weight_slots_16m * 16U * 1024U * 1024U;
    wb  = ggml_backend_opennpu_alloc_buffer(be, w_bytes, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (!wb || !phase(&opts, "allocate_compute")) goto cleanup;
    cb  = ggml_backend_opennpu_alloc_buffer(be, COMPUTE_BYTES, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (!cb || !phase(&opts, "allocate_kv")) goto cleanup;
    kvb = ggml_backend_opennpu_alloc_buffer(be, 16U * 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (!kvb || !now_ms_checked(&alloc_end)) {
        fprintf(stderr, "[ERROR] Buffer allocation failed\n");
        goto cleanup;
    }

    if (!phase(&opts, "sync_weights") ||
        ggml_backend_opennpu_buffer_lock_ro(wb) != GGML_OPENNPU_OK || !now_ms_checked(&sync_end)) {
        fprintf(stderr, "[ERROR] Failed to lock weight buffer RO=1\n");
        goto cleanup;
    }
    if (!ggml_backend_opennpu_buffer_get_info(wb, &buffers[WEIGHTS]) || !buffers[WEIGHTS].ro_locked ||
        buffers[WEIGHTS].ro_slots != mp->weight_slots_16m || buffers[WEIGHTS].mock_mode != opts.mock_mode) {
        fprintf(stderr, "[ERROR] Weight RO=1 / effective execution mode verification failed\n");
        goto cleanup;
    }

    if (ggml_backend_opennpu_kv_page_pool_create(be, kvb, opts.kv_pages, &kvpool) != GGML_OPENNPU_OK) {
        fprintf(stderr, "[ERROR] KV page pool creation failed\n");
        goto cleanup;
    }

    pages  = (ggml_opennpu_kv_page_t *)calloc(opts.decode_steps, sizeof(*pages));
    tok_ms = (double *)calloc(opts.decode_steps, sizeof(*tok_ms));
    if (!pages || !tok_ms) {
        fprintf(stderr, "[ERROR] Host telemetry buffer allocation failed\n");
        goto cleanup;
    }

    size_t tx_bytes = (size_t)fix_k * (size_t)fix_m * sizeof(float);
    size_t ty_off   = (tx_bytes + 4095U) & ~(size_t)4095U;
    if (ty_off < 16384U) ty_off = 16384U;

    struct ggml_tensor tw, tx, ty;
    if (!init_tensor_2d(&tw, GGML_TYPE_Q4_0, fix_k, fix_n, wb, 0U) ||
        !init_tensor_2d(&tx, GGML_TYPE_F32,  fix_k, fix_m, cb, 0U) ||
        !init_tensor_2d(&ty, GGML_TYPE_F32,  fix_n, fix_m, cb, ty_off)) {
        fprintf(stderr, "[ERROR] Fixture tensors exceed buffer bounds\n");
        goto cleanup;
    }
    ty.op = GGML_OP_MUL_MAT;
    ty.src[0] = &tw;
    ty.src[1] = &tx;
    struct ggml_tensor *nodes[1] = { &ty };
    struct ggml_cgraph g;
    memset(&g, 0, sizeof(g));
    g.size = 1;
    g.n_nodes = 1;
    g.nodes = nodes;
    g.uid = 0x544F4D450001ULL;

    /* M belongs to the graph shape. It never multiplies the number of launches. */
    if (!phase(&opts, "allocate_and_bind_fixture") || !now_ms_checked(&bind_start)) goto cleanup;
    if (ggml_backend_opennpu_bind_fixture_for_graph(be, opts.fixture_dir, &g, 1U, mp->gops_per_step) != GGML_OPENNPU_OK) {
        fprintf(stderr, "[ERROR] Failed to bind fixture dir '%s' (M=%lld N=%lld K=%lld out=%lluB)\n",
                opts.fixture_dir, (long long)fix_m, (long long)fix_n, (long long)fix_k,
                (unsigned long long)fix_output_bytes);
        goto cleanup;
    }

    bound = true;
    if (!now_ms_checked(&bind_end) || !phase(&opts, "bound")) goto cleanup;
    slots_verified = ggml_backend_opennpu_buffer_get_info(cb, &buffers[COMPUTE]) &&
                     ggml_backend_opennpu_buffer_get_info(kvb, &buffers[KV]) &&
                     ggml_backend_opennpu_fixture_buffer_info(be, &buffers[FIXTURE]) &&
                     check_layout(buffers, opts.mock_mode);
    if (!slots_verified || !phase(&opts, "layout_verified")) {
        fprintf(stderr, "[ERROR] Cannot verify four disjoint buffer allocations\n");
        goto cleanup;
    }
    if (opts.bind_only) {
        run_ok = true;
        goto cleanup;
    }

    /* 3. Initial dispatch (TTFT proxy under compiled fixture replay) */
    double t_first0 = 0.0, t_first1 = 0.0;
    if (!phase(&opts, "graph_compute") || !now_ms_checked(&t_first0)) goto cleanup;
    enum ggml_status st = ggml_backend_graph_compute(be, &g);
    bool clk_ok = now_ms_checked(&t_first1) && phase(&opts, "graph_returned");
    first_dispatch_ms = (clk_ok && t_first1 >= t_first0) ? (t_first1 - t_first0) : 0.0;

    bool tel_ok = ggml_backend_opennpu_get_telemetry(be, &tel);

    run_ok = clk_ok && tel_ok && st == GGML_STATUS_SUCCESS && output_verified(&tel);
    if (opts.once) {
        if (!opts.quiet && (fprintf(stderr,
                "[OpenNPU] pre_ack=0x%02x mmu=0x%03x tag=0x%04x done_status=0x%08x "
                "diag=0x%08x cycles=%llu post_ack=0x%02x post_mmu=0x%03x "
                "late_diag=0x%08x dma_begins=%llu dma_ends=%llu lease_held=%d output_sha256=%s\n",
                tel.last_core_status, tel.last_mmu_status, tel.last_done_tag, tel.last_done_status,
                tel.last_first_err_diag, (unsigned long long)tel.last_step_cycles,
                tel.last_post_core_status, tel.last_post_mmu_status, tel.last_late_diag,
                (unsigned long long)tel.dma_begins, (unsigned long long)tel.dma_ends,
                (int)tel.dma_lease_held, tel.last_fixture_parity_ok ? tel.last_output_sha256 : "unverified")
                < 0 || fflush(stderr) != 0)) run_ok = false;
        goto cleanup;
    }

    /* 4. Multi-step fixture replay with 4 KiB KV page-pool lifecycle verification */
    if (run_ok) {
        if (!opts.quiet) {
            fprintf(stderr, "[OpenNPU %s] mode=%s ports=%u cfg_freq=%.2fMHz ro_slots=%u first_dispatch=%.3fms\n",
                    mp->name, buffers[WEIGHTS].mock_mode ? "mock_simulation" : "zcu102_real_silicon",
                    tel.n_ports, opts.core_freq_mhz, buffers[WEIGHTS].ro_slots, first_dispatch_ms);
        }
        for (uint32_t step = 0U; step < opts.decode_steps; ++step) {
            if (ggml_backend_opennpu_kv_page_pool_alloc(kvpool, &pages[step]) != GGML_OPENNPU_OK) {
                run_ok = false;
                break;
            }
            alloc_pages++; /* Account immediately so bind/advance errors still evict cleanly */
            if (ggml_backend_opennpu_kv_page_pool_bind(
                    kvpool, &pages[step], step % mp->num_layers, false, step % mp->num_kv_heads, step) != GGML_OPENNPU_OK ||
                ggml_backend_opennpu_kv_page_pool_advance(kvpool, &pages[step], 256U) != GGML_OPENNPU_OK) {
                run_ok = false;
                break;
            }

            ggml_opennpu_kv_page_t verified_pg;
            if (ggml_backend_opennpu_kv_page_pool_lookup(
                    kvpool, step % mp->num_layers, false, step % mp->num_kv_heads, step, &verified_pg) != GGML_OPENNPU_OK ||
                verified_pg.dev_va != pages[step].dev_va) {
                run_ok = false;
                break;
            }

            double t0 = 0.0, t1 = 0.0;
            bool step_clk = now_ms_checked(&t0);
            enum ggml_status dst = ggml_backend_graph_compute(be, &g);
            step_clk = step_clk && now_ms_checked(&t1);
            bool step_tel = ggml_backend_opennpu_get_telemetry(be, &tel);

            if (!step_clk || !step_tel || t1 < t0 ||
                dst != GGML_STATUS_SUCCESS || !output_verified(&tel)) {
                run_ok = false;
                break;
            }
            double dt = t1 - t0;
            tok_ms[completed_steps] = dt;
            sum_decode_ms += dt;
            completed_steps++;
            if (!opts.quiet) {
                fprintf(stderr, "  step[%03u] dt=%.3fms kv_va=0x%08llx done=0x%08x diag=0x%08x\n",
                        step, dt, (unsigned long long)verified_pg.dev_va,
                        tel.last_done_status, tel.last_first_err_diag);
            }
        }
    }

cleanup:
    if (!phase(&opts, "cleanup")) cleanup_ok = false;
    for (uint32_t i = 0U; i < alloc_pages; ++i) {
        if (ggml_backend_opennpu_kv_page_pool_evict(kvpool, &pages[i]) != GGML_OPENNPU_OK) {
            cleanup_ok = false;
        }
    }
    if (be) {
        telemetry_valid = ggml_backend_opennpu_get_telemetry(be, &tel);
        if (!telemetry_valid || !telemetry_is_clean(&tel) || tel.hw_mmio_errors ||
            tel.hal_dispatch_calls != tel.graphs_computed ||
            tel.kv_pages_live != 0ULL || !tel.fixture_bound || tel.hw_faulted ||
            tel.trace_failed || tel.start_writes != tel.graphs_computed ||
            tel.ack_writes != tel.start_writes || (opts.bind_only && tel.csr_writes != 0U) ||
            tel.dma_lease_held || tel.dma_begins != tel.dma_ends ||
            tel.dma_begins != tel.graphs_computed ||
            tel.graphs_computed != (opts.bind_only ? 0ULL : 1ULL + completed_steps)) run_ok = false;
        if (tel.dma_lease_held) cleanup_ok = false;
        if (bound && !tel.dma_lease_held) {
            ggml_opennpu_telemetry_t after;
            ggml_backend_opennpu_unbind_fixture(be);
            if (!ggml_backend_opennpu_get_telemetry(be, &after) || after.fixture_bound)
                cleanup_ok = false;
        }
    }
    free(pages);
    ggml_backend_opennpu_kv_page_pool_destroy(kvpool);
    ggml_backend_buffer_free(kvb);
    ggml_backend_buffer_free(cb);
    ggml_backend_buffer_free(wb);
    if (be && opts.mock_mode) {
        mmio = count_mock_writes(be);
        if ((!mmio.complete && (opts.bind_only || opts.once)) ||
            (mmio.complete && (mmio.errors || mmio.starts != tel.graphs_computed ||
                               mmio.acks != mmio.starts || (opts.bind_only && mmio.writes))))
            run_ok = false;
    }
    ggml_backend_free(be);
    if (!phase(&opts, "cleanup_finished")) cleanup_ok = false;
    run_ok = run_ok && cleanup_ok;
    if (alloc_end < alloc_start) alloc_end = alloc_start;
    if (sync_end < alloc_end) sync_end = alloc_end;
    if (bind_end < bind_start) bind_end = bind_start;

    double mean_dispatch_ms = (completed_steps > 0U) ? (sum_decode_ms / (double)completed_steps) : 0.0;
    double steady_dispatches_s = (mean_dispatch_ms > 0.0) ? (1000.0 / mean_dispatch_ms) : 0.0;
    if (!isfinite(first_dispatch_ms) || !isfinite(mean_dispatch_ms) || !isfinite(steady_dispatches_s) ||
        !isfinite(tel.last_power_w) || !isfinite(tel.last_energy_mj) || !isfinite(tel.last_tok_per_w)) {
        run_ok = false;
        first_dispatch_ms = isfinite(first_dispatch_ms) ? first_dispatch_ms : 0.0;
        mean_dispatch_ms  = isfinite(mean_dispatch_ms)  ? mean_dispatch_ms  : 0.0;
        steady_dispatches_s = isfinite(steady_dispatches_s) ? steady_dispatches_s : 0.0;
    }
    bool power_ok = run_ok && !opts.mock_mode && !tel.last_power_degraded &&
                    tel.last_power_w > 0.0 && tel.last_energy_mj > 0.0;
    char metric[64];

    /* 5. Emit strict RFC-8259 JSON telemetry receipt (checked for write & close errors) */
    opennpu_receipt_t receipt;
    if (!opennpu_receipt_open(&receipt, opts.json_out_path)) {
        fprintf(stderr, "[ERROR] Cannot open telemetry destination\n");
        free(tok_ms);
        return 1;
    }
    FILE *jfp = receipt.stream;

    fprintf(jfp, "{\n");
    fprintf(jfp, "  \"schema\": \"opennpu_demo_telemetry_v1\",\n");
    fprintf(jfp, "  \"provenance\": \"%s\",\n", opts.mock_mode ? "mock_simulation" : "zcu102_real_silicon");
    fprintf(jfp, "  \"mode\": \"%s\",\n", opts.bind_only ? "bind-only" : opts.once ? "once" : "replay");
    fprintf(jfp, "  \"execution_scope\": \"%s\",\n", opts.bind_only ? "fixture_binding" :
            opts.once ? "compiled_fixture_once" : "compiled_fixture_replay_with_kv_pool_lifecycle");
    fprintf(jfp, "  \"kv_pool_mode\": \"%s\",\n",
            opts.bind_only || opts.once ? "no_decode" : "page_pool_lifecycle_verified");
    fprintf(jfp, "  \"cleanup_ok\": %s,\n", cleanup_ok ? "true" : "false");
    fprintf(jfp, "  \"layout_verified\": %s,\n", slots_verified ? "true" : "false");
    write_layout(jfp, buffers);
    fprintf(jfp, "  \"csr_writes\": %llu,\n", (unsigned long long)tel.csr_writes);
    fprintf(jfp, "  \"start_writes\": %llu,\n", (unsigned long long)tel.start_writes);
    fprintf(jfp, "  \"ack_writes\": %llu,\n", (unsigned long long)tel.ack_writes);
    fprintf(jfp, "  \"fixture_image_sha256\": "); json_write_escaped(jfp, tel.last_image_sha256); fprintf(jfp, ",\n");
    fprintf(jfp, "  \"fixture_expected_sha256\": "); json_write_escaped(jfp, tel.last_expected_sha256); fprintf(jfp, ",\n");
    fprintf(jfp, "  \"hal_dispatch_calls\": %llu,\n", (unsigned long long)tel.hal_dispatch_calls);
    /* The same HAL accounting runs for real and simulated devices. A mock
     * trace is an additional check, never the source of hardware evidence. */
    if (telemetry_valid) {
        fprintf(jfp, "  \"hw_mmio_errors\": %llu,\n", (unsigned long long)tel.hw_mmio_errors);
        fprintf(jfp, "  \"mmio_errors\": %llu,\n", (unsigned long long)tel.hw_mmio_errors);
    } else {
        fputs("  \"hw_mmio_errors\": null,\n  \"mmio_errors\": null,\n", jfp);
    }
    fprintf(jfp, "  \"last_run_status\": %d,\n", (int)tel.last_run_status);
    fprintf(jfp, "  \"last_step_cycles\": %llu,\n", (unsigned long long)tel.last_step_cycles);
    fprintf(jfp, "  \"dma_quiescent\": %s,\n", tel.dma_quiescent ? "true" : "false");
    fprintf(jfp, "  \"allocation_ms\": %.4f,\n", alloc_end - alloc_start);
    fprintf(jfp, "  \"weight_sync_ms\": %.4f,\n", sync_end - alloc_end);
    fprintf(jfp, "  \"fixture_bind_and_sync_ms\": %.4f,\n", bind_end - bind_start);
    fprintf(jfp, "  \"graphs_computed\": %llu,\n", (unsigned long long)tel.graphs_computed);
    fprintf(jfp, "  \"dma_begins\": %llu,\n", (unsigned long long)tel.dma_begins);
    fprintf(jfp, "  \"dma_ends\": %llu,\n", (unsigned long long)tel.dma_ends);
    fprintf(jfp, "  \"dma_lease_held\": %s,\n", tel.dma_lease_held ? "true" : "false");
    fprintf(jfp, "  \"hw_faulted\": %s,\n", tel.hw_faulted ? "true" : "false");
    fprintf(jfp, "  \"core_status\": %u,\n", tel.last_core_status);
    fprintf(jfp, "  \"mmu_status\": %u,\n", tel.last_mmu_status);
    fprintf(jfp, "  \"done_tag\": %u,\n", tel.last_done_tag);
    fprintf(jfp, "  \"post_core_status\": %u,\n", tel.last_post_core_status);
    fprintf(jfp, "  \"post_mmu_status\": %u,\n", tel.last_post_mmu_status);
    fprintf(jfp, "  \"late_diag\": %u,\n", tel.last_late_diag);
    fprintf(jfp, "  \"fault_mmu_status\": %u,\n", tel.last_fault_mmu_status);
    fprintf(jfp, "  \"fault_va\": %u,\n", tel.mmu_fault_va);
    fprintf(jfp, "  \"output_sha256\": ");
    if (tel.last_fixture_parity_ok) json_write_escaped(jfp, tel.last_output_sha256);
    else fputs("null", jfp);
    fprintf(jfp, ",\n");
    fprintf(jfp, "  \"model_profile\": "); json_write_escaped(jfp, mp->name); fprintf(jfp, ",\n");
    fprintf(jfp, "  \"passed\": %s,\n", run_ok ? "true" : "false");
    fprintf(jfp, "  \"n_ports\": %u,\n", tel.n_ports);
    fprintf(jfp, "  \"configured_core_freq_mhz\": %.3f,\n", opts.core_freq_mhz);
    fprintf(jfp, "  \"ro_weight_slots\": %u,\n", buffers[WEIGHTS].ro_slots);
    fprintf(jfp, "  \"prompt_tokens_meta\": %u,\n", opts.prompt_tokens);
    fprintf(jfp, "  \"fixture_shape_m\": %lld,\n", (long long)fix_m);
    fprintf(jfp, "  \"fixture_shape_n\": %lld,\n", (long long)fix_n);
    fprintf(jfp, "  \"fixture_shape_k\": %lld,\n", (long long)fix_k);
    fprintf(jfp, "  \"vector_fold_available\": %s,\n", tel.vector_fold_available ? "true" : "false");
    fprintf(jfp, "  \"last_vector_fold\": %s,\n",
            tel.graphs_computed && tel.vector_fold_available ? (tel.last_vector_fold ? "true" : "false") : "null");
    fprintf(jfp, "  \"fixture_output_bytes\": %llu,\n", (unsigned long long)fix_output_bytes);
    fprintf(jfp, "  \"completed_decode_dispatches\": %u,\n", completed_steps);
    fprintf(jfp, "  \"first_dispatch_ms\": %.4f,\n", first_dispatch_ms);
    fprintf(jfp, "  \"mean_dispatch_ms\": %.4f,\n", mean_dispatch_ms);
    fprintf(jfp, "  \"fixture_dispatches_per_sec\": %.3f,\n", steady_dispatches_s);
    fprintf(jfp, "  \"steady_state_dispatches_per_s\": %.3f,\n", steady_dispatches_s);
    fprintf(jfp, "  \"model_tok_per_s\": null,\n");
    fprintf(jfp, "  \"per_dispatch_ms\": [");
    for (uint32_t i = 0U; i < completed_steps; ++i) {
        fprintf(jfp, "%s%.4f", (i > 0U) ? ", " : "", tok_ms[i]);
    }
    fprintf(jfp, "],\n");
    fprintf(jfp, "  \"total_cycles\": %llu,\n", (unsigned long long)tel.total_cycles);
    fprintf(jfp, "  \"done_status\": %u,\n", tel.last_done_status);
    fprintf(jfp, "  \"first_err_diag\": %u,\n", tel.last_first_err_diag);
    fprintf(jfp, "  \"mmu_faults\": %u,\n", tel.mmu_faults);
    fprintf(jfp, "  \"decode_weight_sync_calls\": %llu,\n", (unsigned long long)tel.decode_weight_sync_calls);
    fprintf(jfp, "  \"kv_pages_allocated\": %u,\n", alloc_pages);
    fprintf(jfp, "  \"kv_pages_live_end\": %llu,\n", (unsigned long long)tel.kv_pages_live);
    fprintf(jfp, "  \"kv_host_copy_bytes\": %llu,\n", (unsigned long long)tel.kv_host_copy_bytes);
    fprintf(jfp, "  \"last_dispatch_power_w\": %s,\n", opennpu_power_metric(metric, power_ok, tel.last_power_w, 4));
    fprintf(jfp, "  \"last_dispatch_energy_mj\": %s,\n", opennpu_power_metric(metric, power_ok, tel.last_energy_mj, 4));
    fprintf(jfp, "  \"last_dispatch_tok_per_w\": %s,\n", opennpu_power_metric(metric, power_ok, tel.last_tok_per_w, 4));
    fprintf(jfp, "  \"power_degraded\": %s\n", power_ok ? "false" : "true");
    fprintf(jfp, "}\n");

    if (!opennpu_receipt_finish(&receipt)) {
        fprintf(stderr, "[ERROR] Failed to flush/close JSON telemetry output\n");
        run_ok = false;
    }
    free(tok_ms);
    return run_ok ? 0 : 1;
}
