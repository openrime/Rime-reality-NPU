#define _POSIX_C_SOURCE 200809L

#include "opennpu_power.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    char             name[OPENNPU_INA226_NAME_MAX];
    char             hwmon_dir[OPENNPU_INA226_NAME_MAX];
    char             power_path[OPENNPU_INA226_PATH_MAX];
    char             volt_path[OPENNPU_INA226_PATH_MAX];
    char             curr_path[OPENNPU_INA226_PATH_MAX];
    bool             has_power_file;
    bool             has_vi_files;
    opennpu_rail_kind_t kind;

    /* Per-window running accumulators (protected by ctx->mu) */
    double           min_mw;
    double           max_mw;
    double           energy_mj;
    double           covered_s;
    double           last_mw;
    struct timespec  last_valid_ts;
    bool             has_last;
    uint64_t         sample_count;
    uint64_t         failed_reads;
} rail_internal_t;

struct opennpu_pwr_ctx {
    char                sysfs_root[OPENNPU_INA226_PATH_MAX];
    uint32_t            sample_interval_us;
    bool                allow_empty_rails;

    size_t              rail_count;
    rail_internal_t     rails[OPENNPU_INA226_MAX_RAILS];
    opennpu_pwr_agg_mode_t agg_mode;
    bool                discovery_degraded;

    pthread_mutex_t     mu;
    pthread_cond_t      cv;
    bool                sync_init;
    pthread_t           worker;
    bool                running;
    bool                stop_requested;
    opennpu_pwr_status_t   worker_error;

    struct timespec     first_ts;
    struct timespec     end_ts;
    struct timespec     last_agg_ts;
    bool                has_last_agg;
    uint64_t            last_agg_mask;
    double              last_agg_mw;

    double              agg_min_mw;
    double              agg_max_mw;
    double              agg_energy_mj;
    double              agg_covered_s;
    uint64_t            agg_samples;
    uint64_t            agg_failed_reads;
};

static bool read_text_file(const char *path, char *buf, size_t buf_sz, bool allow_trailing_nul, int *out_errno) {
    if (out_errno) *out_errno = 0;
    if (!path || !buf || buf_sz < 2) {
        if (out_errno) *out_errno = EINVAL;
        return false;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (out_errno) *out_errno = errno;
        return false;
    }
    size_t n = fread(buf, 1, buf_sz - 1, fp);
    int extra = fgetc(fp);
    int f_err = ferror(fp);
    int saved_err = f_err ? errno : 0;
    fclose(fp);
    if (f_err || n == 0 || extra != EOF) {
        if (out_errno) *out_errno = saved_err ? saved_err : EIO;
        return false;
    }
    if (allow_trailing_nul) {
        while (n > 0 && buf[n - 1] == '\0') {
            --n;
        }
    }
    if (memchr(buf, '\0', n) != NULL) {
        if (out_errno) *out_errno = EILSEQ;
        return false;
    }
    buf[n] = '\0';
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t')) {
        buf[--n] = '\0';
    }
    if (n == 0) {
        if (out_errno) *out_errno = EIO;
        return false;
    }
    return true;
}

static bool read_int64_file(const char *path, int64_t *out_val) {
    char buf[64];
    if (!read_text_file(path, buf, sizeof(buf), false, NULL)) {
        return false;
    }
    errno = 0;
    char *end = NULL;
    intmax_t v = strtoimax(buf, &end, 10);
    if (errno != 0 || end == buf || (end && *end != '\0')) {
        return false;
    }
    if (v < INT64_MIN || v > INT64_MAX) {
        return false;
    }
    *out_val = (int64_t)v;
    return true;
}

static bool file_exists_readable(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return false;
    }
    fclose(fp);
    return true;
}

static void str_to_upper_copy(const char *src, char *dst, size_t dst_sz) {
    if (!dst || dst_sz == 0) {
        return;
    }
    size_t i = 0;
    if (src) {
        for (; src[i] != '\0' && i + 1 < dst_sz; ++i) {
            dst[i] = (char)toupper((unsigned char)src[i]);
        }
    }
    dst[i] = '\0';
}

static bool contains_icase(const char *haystack, const char *needle) {
    if (!haystack || !needle || *needle == '\0') {
        return false;
    }
    char h[128];
    char n[64];
    str_to_upper_copy(haystack, h, sizeof(h));
    str_to_upper_copy(needle, n, sizeof(n));
    return strstr(h, n) != NULL;
}

static bool eq_icase(const char *a, const char *b) {
    if (!a || !b) {
        return false;
    }
    char ua[128];
    char ub[128];
    str_to_upper_copy(a, ua, sizeof(ua));
    str_to_upper_copy(b, ub, sizeof(ub));
    return strcmp(ua, ub) == 0;
}

static bool starts_with_icase(const char *s, const char *prefix) {
    if (!s || !prefix) {
        return false;
    }
    while (*prefix) {
        if (*s == '\0') {
            return false;
        }
        if (toupper((unsigned char)*s) != toupper((unsigned char)*prefix)) {
            return false;
        }
        ++s;
        ++prefix;
    }
    return true;
}

/* Single-channel INA2xx devices, including ZCU102 DT-named ina226_uXX / ina2xx_uXX */
static bool is_supported_ina_driver(const char *drv_name) {
    if (!drv_name || drv_name[0] == '\0') {
        return false;
    }
    return eq_icase(drv_name, "ina226") ||
           eq_icase(drv_name, "ina2xx") ||
           eq_icase(drv_name, "ina219") ||
           eq_icase(drv_name, "ina260") ||
           starts_with_icase(drv_name, "ina226_") ||
           starts_with_icase(drv_name, "ina2xx_");
}

/* Explicit allowlist for whole-board total rail to prevent double counting */
static bool is_board_total_label(const char *label) {
    return eq_icase(label, "BOARD_TOTAL") ||
           eq_icase(label, "BOARD TOTAL") ||
           eq_icase(label, "ZCU102_BOARD_TOTAL") ||
           eq_icase(label, "12V_IN") ||
           eq_icase(label, "SYS_12V") ||
           eq_icase(label, "UTIL_12V");
}

static bool has_token_icase(const char *haystack, const char *token) {
    if (!haystack || !token || *token == '\0') {
        return false;
    }
    char h[128];
    char t[32];
    str_to_upper_copy(haystack, h, sizeof(h));
    str_to_upper_copy(token, t, sizeof(t));
    size_t tlen = strlen(t);
    const char *p = h;
    while ((p = strstr(p, t)) != NULL) {
        bool left_ok = (p == h) || !isalnum((unsigned char)p[-1]);
        bool right_ok = (p[tlen] == '\0') || !isalnum((unsigned char)p[tlen]);
        if (left_ok && right_ok) {
            return true;
        }
        p += tlen;
    }
    return false;
}

static opennpu_rail_kind_t classify_rail(const char *label) {
    if (!label || label[0] == '\0') {
        return OPENNPU_RAIL_OTHER;
    }
    if (is_board_total_label(label)) {
        return OPENNPU_RAIL_BOARD_TOTAL;
    }
    if (contains_icase(label, "VCCBRAM") || contains_icase(label, "BRAM")) {
        return OPENNPU_RAIL_VCCBRAM;
    }
    if (contains_icase(label, "VCCINT")) {
        return OPENNPU_RAIL_VCCINT;
    }
    if (contains_icase(label, "VCCAUX")) {
        return OPENNPU_RAIL_VCCAUX;
    }
    if (contains_icase(label, "MGT")) {
        return OPENNPU_RAIL_MGT;
    }
    if (contains_icase(label, "DDR")) {
        return OPENNPU_RAIL_DDR;
    }
    /* Real ZCU102 UG1182 INA226 reference designator fallback (e.g. ina226_u79) */
    if (has_token_icase(label, "U79")) {
        return OPENNPU_RAIL_VCCINT;
    }
    if (has_token_icase(label, "U81")) {
        return OPENNPU_RAIL_VCCBRAM;
    }
    if (has_token_icase(label, "U87")) {
        return OPENNPU_RAIL_VCCAUX;
    }
    if (has_token_icase(label, "U77")) {
        return OPENNPU_RAIL_MGT;
    }
    if (has_token_icase(label, "U80")) {
        return OPENNPU_RAIL_DDR;
    }
    return OPENNPU_RAIL_OTHER;
}

static int cmp_rails(const void *a, const void *b) {
    const rail_internal_t *ra = (const rail_internal_t *)a;
    const rail_internal_t *rb = (const rail_internal_t *)b;
    int c = strcmp(ra->hwmon_dir, rb->hwmon_dir);
    if (c != 0) {
        return c;
    }
    return strcmp(ra->name, rb->name);
}

static opennpu_pwr_status_t discover_rails(opennpu_pwr_ctx_t *ctx) {
    ctx->rail_count = 0;
    ctx->agg_mode = OPENNPU_AGG_NONE;

    DIR *dir = opendir(ctx->sysfs_root);
    if (!dir) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return ctx->allow_empty_rails ? OPENNPU_PWR_OK : OPENNPU_PWR_ERR_NO_RAILS;
        }
        return OPENNPU_PWR_ERR_IO;
    }

    size_t board_total_count = 0;
    for (;;) {
        errno = 0;
        struct dirent *ent = readdir(dir);
        if (!ent) {
            if (errno != 0) {
                closedir(dir);
                return OPENNPU_PWR_ERR_IO;
            }
            break;
        }
        if (strncmp(ent->d_name, "hwmon", 5) != 0) {
            continue;
        }

        char name_path[OPENNPU_INA226_PATH_MAX];
        char label_path[OPENNPU_INA226_PATH_MAX];
        char of_path[OPENNPU_INA226_PATH_MAX];
        char pwr_path[OPENNPU_INA226_PATH_MAX];
        char volt_path[OPENNPU_INA226_PATH_MAX];
        char curr_path[OPENNPU_INA226_PATH_MAX];

        int n1 = snprintf(name_path, sizeof(name_path), "%s/%s/name", ctx->sysfs_root, ent->d_name);
        int n2 = snprintf(label_path, sizeof(label_path), "%s/%s/power1_label", ctx->sysfs_root, ent->d_name);
        int n3 = snprintf(of_path, sizeof(of_path), "%s/%s/device/of_node/name", ctx->sysfs_root, ent->d_name);
        int n4 = snprintf(pwr_path, sizeof(pwr_path), "%s/%s/power1_input", ctx->sysfs_root, ent->d_name);
        /* Real ZCU102 INA226 hwmon layout: in1_input is shunt voltage (1-6 mV), in2_input is bus voltage (mV) */
        int n5 = snprintf(volt_path, sizeof(volt_path), "%s/%s/in2_input", ctx->sysfs_root, ent->d_name);
        int n6 = snprintf(curr_path, sizeof(curr_path), "%s/%s/curr1_input", ctx->sysfs_root, ent->d_name);

        if (n1 < 0 || (size_t)n1 >= sizeof(name_path) ||
            n2 < 0 || (size_t)n2 >= sizeof(label_path) ||
            n3 < 0 || (size_t)n3 >= sizeof(of_path) ||
            n4 < 0 || (size_t)n4 >= sizeof(pwr_path) ||
            n5 < 0 || (size_t)n5 >= sizeof(volt_path) ||
            n6 < 0 || (size_t)n6 >= sizeof(curr_path)) {
            closedir(dir);
            return OPENNPU_PWR_ERR_INVALID_ARG;
        }

        char drv_name[OPENNPU_INA226_NAME_MAX] = {0};
        int drv_err = 0;
        if (!read_text_file(name_path, drv_name, sizeof(drv_name), false, &drv_err)) {
            if (drv_err != ENOENT) {
                ctx->discovery_degraded = true;
            }
            continue;
        }
        if (!is_supported_ina_driver(drv_name)) {
            continue;
        }

        bool has_pwr = file_exists_readable(pwr_path);
        bool has_vi = file_exists_readable(volt_path) && file_exists_readable(curr_path);
        if (!has_pwr && !has_vi) {
            ctx->discovery_degraded = true;
            continue;
        }

        if (ctx->rail_count >= OPENNPU_INA226_MAX_RAILS) {
            closedir(dir);
            return OPENNPU_PWR_ERR_CAPACITY;
        }

        char label[OPENNPU_INA226_NAME_MAX] = {0};
        int lbl_err = 0;
        if (!read_text_file(label_path, label, sizeof(label), false, &lbl_err)) {
            if (lbl_err != ENOENT) {
                ctx->discovery_degraded = true;
            }
            int of_err = 0;
            if (!read_text_file(of_path, label, sizeof(label), true, &of_err)) {
                if (of_err != ENOENT) {
                    ctx->discovery_degraded = true;
                }
                snprintf(label, sizeof(label), "%.30s_%.30s", drv_name, ent->d_name);
            }
        }

        rail_internal_t *r = &ctx->rails[ctx->rail_count++];
        memset(r, 0, sizeof(*r));
        snprintf(r->name, sizeof(r->name), "%.63s", label);
        snprintf(r->hwmon_dir, sizeof(r->hwmon_dir), "%.63s", ent->d_name);
        snprintf(r->power_path, sizeof(r->power_path), "%s", pwr_path);
        snprintf(r->volt_path, sizeof(r->volt_path), "%s", volt_path);
        snprintf(r->curr_path, sizeof(r->curr_path), "%s", curr_path);
        r->has_power_file = has_pwr;
        r->has_vi_files = has_vi;
        r->kind = classify_rail(label);
        if (r->kind == OPENNPU_RAIL_OTHER) {
            r->kind = classify_rail(drv_name);
        }
        if (r->kind == OPENNPU_RAIL_BOARD_TOTAL) {
            board_total_count++;
        }
    }

    closedir(dir);

    if (board_total_count > 1) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }

    if (ctx->rail_count > 1) {
        qsort(ctx->rails, ctx->rail_count, sizeof(rail_internal_t), cmp_rails);
    }

    if (ctx->rail_count == 0) {
        return ctx->allow_empty_rails ? OPENNPU_PWR_OK : OPENNPU_PWR_ERR_NO_RAILS;
    }
    ctx->agg_mode = (board_total_count == 1)
                        ? OPENNPU_AGG_BOARD_TOTAL_RAIL
                        : OPENNPU_AGG_SUM_SUBSYSTEM_RAILS;
    return OPENNPU_PWR_OK;
}

static bool sample_rail_mw(const rail_internal_t *r, double *out_mw) {
    if (r->has_power_file) {
        int64_t uw = 0;
        if (read_int64_file(r->power_path, &uw) && uw >= 0) {
            *out_mw = (double)uw / 1000.0;
            return true;
        }
    }
    if (r->has_vi_files) {
        int64_t mv = 0;
        int64_t ma = 0;
        if (read_int64_file(r->volt_path, &mv) && read_int64_file(r->curr_path, &ma) &&
            mv >= 0 && ma >= 0) {
            *out_mw = ((double)mv * (double)ma) / 1000.0;
            return true;
        }
    }
    return false;
}

static double ts_diff_sec(const struct timespec *a, const struct timespec *b) {
    double ds = (double)(b->tv_sec - a->tv_sec);
    double dns = (double)(b->tv_nsec - a->tv_nsec) * 1e-9;
    double dt = ds + dns;
    return (isfinite(dt) && dt > 0.0) ? dt : 0.0;
}

static bool ts_add_us(struct timespec ts, uint32_t us, struct timespec *out_ts) {
    uint64_t add_ns = (uint64_t)us * 1000ULL;
    uint64_t total_ns = (uint64_t)ts.tv_nsec + add_ns;
    uint64_t add_sec = total_ns / 1000000000ULL;
    if (ts.tv_sec < 0 || add_sec > (uint64_t)INT64_MAX - (uint64_t)ts.tv_sec) {
        return false;
    }
    out_ts->tv_sec = ts.tv_sec + (time_t)add_sec;
    out_ts->tv_nsec = (long)(total_ns % 1000000000ULL);
    return true;
}

typedef struct {
    bool   ok[OPENNPU_INA226_MAX_RAILS];
    double mw[OPENNPU_INA226_MAX_RAILS];
} rail_sweep_t;

/* Perform slow sysfs/I2C rail reads WITHOUT holding ctx->mu (rail metadata is immutable after create). */
static void sample_all_rails_unlocked(const opennpu_pwr_ctx_t *ctx, rail_sweep_t *out) {
    for (size_t i = 0; i < ctx->rail_count; ++i) {
        double mw = 0.0;
        bool ok = sample_rail_mw(&ctx->rails[i], &mw) && isfinite(mw);
        out->ok[i] = ok;
        out->mw[i] = ok ? mw : 0.0;
    }
}

static void record_sweep_locked(opennpu_pwr_ctx_t *ctx, const rail_sweep_t *sw, const struct timespec *now) {
    double agg_mw = 0.0;
    uint64_t agg_mask = 0;
    bool agg_complete = true;
    size_t agg_expected = 0;

    for (size_t i = 0; i < ctx->rail_count; ++i) {
        rail_internal_t *r = &ctx->rails[i];
        bool include = (ctx->agg_mode == OPENNPU_AGG_BOARD_TOTAL_RAIL)
                           ? (r->kind == OPENNPU_RAIL_BOARD_TOTAL)
                           : (r->kind != OPENNPU_RAIL_BOARD_TOTAL);
        if (include) {
            agg_expected++;
        }

        if (sw->ok[i]) {
            double mw = sw->mw[i];
            if (r->sample_count == 0) {
                r->min_mw = mw;
                r->max_mw = mw;
            } else {
                if (mw < r->min_mw) r->min_mw = mw;
                if (mw > r->max_mw) r->max_mw = mw;
            }
            if (r->has_last) {
                double r_dt = ts_diff_sec(&r->last_valid_ts, now);
                if (r_dt > 0.0) {
                    r->energy_mj += 0.5 * (r->last_mw + mw) * r_dt;
                    r->covered_s += r_dt;
                }
            }
            r->last_mw = mw;
            r->last_valid_ts = *now;
            r->has_last = true;
            r->sample_count++;

            if (include) {
                agg_mw += mw;
                agg_mask |= (1ULL << i);
            }
        } else {
            r->failed_reads++;
            r->has_last = false; /* Clear continuity across failed reads */
            ctx->agg_failed_reads++;
            if (include) {
                agg_complete = false;
            }
        }
    }

    if (agg_expected > 0 && agg_mask != 0 && agg_complete) {
        if (ctx->agg_samples == 0) {
            ctx->agg_min_mw = agg_mw;
            ctx->agg_max_mw = agg_mw;
        } else {
            if (agg_mw < ctx->agg_min_mw) ctx->agg_min_mw = agg_mw;
            if (agg_mw > ctx->agg_max_mw) ctx->agg_max_mw = agg_mw;
        }
        if (ctx->has_last_agg && ctx->last_agg_mask == agg_mask) {
            double dt = ts_diff_sec(&ctx->last_agg_ts, now);
            if (dt > 0.0) {
                ctx->agg_energy_mj += 0.5 * (ctx->last_agg_mw + agg_mw) * dt;
                ctx->agg_covered_s += dt;
            }
        }
        ctx->last_agg_mw = agg_mw;
        ctx->last_agg_ts = *now;
        ctx->last_agg_mask = agg_mask;
        ctx->has_last_agg = true;
        ctx->agg_samples++;
    } else if (agg_expected > 0) {
        ctx->has_last_agg = false;
    }
    ctx->end_ts = *now;
}

static void record_sample_locked(opennpu_pwr_ctx_t *ctx, const struct timespec *now) {
    rail_sweep_t sw;
    sample_all_rails_unlocked(ctx, &sw);
    record_sweep_locked(ctx, &sw, now);
}

static void *sampler_thread_fn(void *arg) {
    opennpu_pwr_ctx_t *ctx = (opennpu_pwr_ctx_t *)arg;

    pthread_mutex_lock(&ctx->mu);
    struct timespec base = ctx->first_ts;

    while (!ctx->stop_requested) {
        struct timespec wake;
        if (!ts_add_us(base, ctx->sample_interval_us, &wake)) {
            ctx->worker_error = OPENNPU_PWR_ERR_THREAD;
            break;
        }
        while (!ctx->stop_requested) {
            int rc = pthread_cond_timedwait(&ctx->cv, &ctx->mu, &wake);
            if (rc == ETIMEDOUT) {
                break;
            }
            if (rc == 0 || rc == EINTR) {
                continue;
            }
            ctx->worker_error = OPENNPU_PWR_ERR_THREAD;
            goto done;
        }
        if (ctx->stop_requested) {
            break;
        }
        /* Release ctx->mu across slow I2C sysfs reads so stop_requested is never blocked */
        pthread_mutex_unlock(&ctx->mu);
        rail_sweep_t sw;
        sample_all_rails_unlocked(ctx, &sw);
        struct timespec now;
        int clk_rc = clock_gettime(CLOCK_MONOTONIC, &now);
        pthread_mutex_lock(&ctx->mu);
        if (clk_rc != 0) {
            ctx->worker_error = OPENNPU_PWR_ERR_THREAD;
            goto done;
        }
        record_sweep_locked(ctx, &sw, &now);
        /* Anchor next deadline AFTER the I2C sweep completes so slow buses never spin past-due */
        base = now;
    }

    /* Take closing sample on normal stop (also outside ctx->mu for consistency) */
    {
        pthread_mutex_unlock(&ctx->mu);
        rail_sweep_t sw;
        sample_all_rails_unlocked(ctx, &sw);
        struct timespec end_now;
        int clk_rc = clock_gettime(CLOCK_MONOTONIC, &end_now);
        pthread_mutex_lock(&ctx->mu);
        if (clk_rc != 0) {
            ctx->worker_error = OPENNPU_PWR_ERR_THREAD;
        } else {
            record_sweep_locked(ctx, &sw, &end_now);
        }
    }

done:
    pthread_mutex_unlock(&ctx->mu);
    return NULL;
}

opennpu_pwr_status_t opennpu_pwr_create(const opennpu_pwr_config_t *cfg, opennpu_pwr_ctx_t **out_ctx) {
    if (!out_ctx) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    opennpu_pwr_ctx_t *ctx = (opennpu_pwr_ctx_t *)calloc(1, sizeof(opennpu_pwr_ctx_t));
    if (!ctx) {
        return OPENNPU_PWR_ERR_NOMEM;
    }

    const char *root = (cfg && cfg->sysfs_root && cfg->sysfs_root[0] != '\0')
                           ? cfg->sysfs_root
                           : "/sys/class/hwmon";
    int n = snprintf(ctx->sysfs_root, sizeof(ctx->sysfs_root), "%s", root);
    if (n < 0 || (size_t)n >= sizeof(ctx->sysfs_root)) {
        free(ctx);
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    ctx->sample_interval_us = (cfg && cfg->sample_interval_us > 0)
                                  ? cfg->sample_interval_us
                                  : OPENNPU_INA226_DEFAULT_US;
    ctx->allow_empty_rails = cfg ? cfg->allow_empty_rails : true;

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        free(ctx);
        return OPENNPU_PWR_ERR_THREAD;
    }
    if (pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC) != 0) {
        pthread_condattr_destroy(&cattr);
        free(ctx);
        return OPENNPU_PWR_ERR_THREAD;
    }
    if (pthread_mutex_init(&ctx->mu, NULL) != 0) {
        pthread_condattr_destroy(&cattr);
        free(ctx);
        return OPENNPU_PWR_ERR_THREAD;
    }
    if (pthread_cond_init(&ctx->cv, &cattr) != 0) {
        pthread_mutex_destroy(&ctx->mu);
        pthread_condattr_destroy(&cattr);
        free(ctx);
        return OPENNPU_PWR_ERR_THREAD;
    }
    pthread_condattr_destroy(&cattr);
    ctx->sync_init = true;

    opennpu_pwr_status_t drc = discover_rails(ctx);
    if (drc != OPENNPU_PWR_OK) {
        (void)opennpu_pwr_close(ctx);
        return drc;
    }

    *out_ctx = ctx;
    return OPENNPU_PWR_OK;
}

opennpu_pwr_status_t opennpu_pwr_close(opennpu_pwr_ctx_t *ctx) {
    if (!ctx) {
        return OPENNPU_PWR_OK;
    }
    if (ctx->sync_init) {
        pthread_mutex_lock(&ctx->mu);
        bool need_stop = ctx->running;
        pthread_mutex_unlock(&ctx->mu);
        if (need_stop) {
            opennpu_pwr_result_t dummy;
            opennpu_pwr_status_t st = opennpu_pwr_stop(ctx, &dummy);
            pthread_mutex_lock(&ctx->mu);
            bool still_running = ctx->running;
            pthread_mutex_unlock(&ctx->mu);
            if (still_running) {
                /* Retain ctx only if thread join itself failed */
                return st;
            }
        }
        pthread_cond_destroy(&ctx->cv);
        pthread_mutex_destroy(&ctx->mu);
        ctx->sync_init = false;
    }
    free(ctx);
    return OPENNPU_PWR_OK;
}

void opennpu_pwr_destroy(opennpu_pwr_ctx_t *ctx) {
    (void)opennpu_pwr_close(ctx);
}

opennpu_pwr_status_t opennpu_pwr_start(opennpu_pwr_ctx_t *ctx) {
    if (!ctx) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&ctx->mu);
    if (ctx->running) {
        pthread_mutex_unlock(&ctx->mu);
        return OPENNPU_PWR_ERR_STATE;
    }
    if (ctx->rail_count == 0 && !ctx->allow_empty_rails) {
        pthread_mutex_unlock(&ctx->mu);
        return OPENNPU_PWR_ERR_NO_RAILS;
    }

    struct timespec start_now;
    if (clock_gettime(CLOCK_MONOTONIC, &start_now) != 0) {
        pthread_mutex_unlock(&ctx->mu);
        return OPENNPU_PWR_ERR_THREAD;
    }

    ctx->stop_requested = false;
    ctx->worker_error = OPENNPU_PWR_OK;
    ctx->has_last_agg = false;
    ctx->last_agg_mask = 0;
    ctx->last_agg_mw = 0.0;
    ctx->agg_min_mw = 0.0;
    ctx->agg_max_mw = 0.0;
    ctx->agg_energy_mj = 0.0;
    ctx->agg_covered_s = 0.0;
    ctx->agg_samples = 0;
    ctx->agg_failed_reads = 0;

    for (size_t i = 0; i < ctx->rail_count; ++i) {
        ctx->rails[i].min_mw = 0.0;
        ctx->rails[i].max_mw = 0.0;
        ctx->rails[i].energy_mj = 0.0;
        ctx->rails[i].covered_s = 0.0;
        ctx->rails[i].last_mw = 0.0;
        ctx->rails[i].has_last = false;
        ctx->rails[i].sample_count = 0;
        ctx->rails[i].failed_reads = 0;
    }

    ctx->first_ts = start_now;
    ctx->end_ts = start_now;
    /* Take initial synchronous sample before spawning worker */
    record_sample_locked(ctx, &start_now);
    ctx->running = true;

    int rc = pthread_create(&ctx->worker, NULL, sampler_thread_fn, ctx);
    if (rc != 0) {
        ctx->running = false;
        pthread_mutex_unlock(&ctx->mu);
        return OPENNPU_PWR_ERR_THREAD;
    }
    pthread_mutex_unlock(&ctx->mu);
    return OPENNPU_PWR_OK;
}

opennpu_pwr_status_t opennpu_pwr_stop(opennpu_pwr_ctx_t *ctx, opennpu_pwr_result_t *out_result) {
    if (!ctx || !out_result) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&ctx->mu);
    if (!ctx->running || ctx->stop_requested) {
        pthread_mutex_unlock(&ctx->mu);
        return OPENNPU_PWR_ERR_STATE;
    }
    ctx->stop_requested = true;
    pthread_t worker = ctx->worker;
    pthread_cond_signal(&ctx->cv);
    pthread_mutex_unlock(&ctx->mu);

    int jrc = pthread_join(worker, NULL);
    if (jrc != 0) {
        return OPENNPU_PWR_ERR_THREAD;
    }

    pthread_mutex_lock(&ctx->mu);
    opennpu_pwr_status_t werr = ctx->worker_error;
    ctx->running = false;
    ctx->stop_requested = false;

    memset(out_result, 0, sizeof(*out_result));
    out_result->agg_mode = ctx->agg_mode;
    out_result->elapsed_ms = ts_diff_sec(&ctx->first_ts, &ctx->end_ts) * 1000.0;
    out_result->covered_s = ctx->agg_covered_s;
    out_result->sample_count = ctx->agg_samples;
    out_result->failed_reads = ctx->agg_failed_reads;
    out_result->rail_count = ctx->rail_count;
    out_result->degraded = ctx->discovery_degraded ||
                           (ctx->rail_count == 0) ||
                           (ctx->agg_failed_reads > 0) ||
                           (ctx->agg_samples < 2) ||
                           (ctx->agg_covered_s <= 0.0);

    if (ctx->agg_samples > 0) {
        out_result->min_mw = ctx->agg_min_mw;
        out_result->peak_mw = ctx->agg_max_mw;
        out_result->energy_mj = ctx->agg_energy_mj;
        out_result->avg_mw = (ctx->agg_covered_s > 0.0)
                                 ? (ctx->agg_energy_mj / ctx->agg_covered_s)
                                 : ctx->last_agg_mw;
    }

    for (size_t i = 0; i < ctx->rail_count; ++i) {
        const rail_internal_t *src = &ctx->rails[i];
        opennpu_pwr_rail_stats_t *dst = &out_result->rails[i];
        snprintf(dst->name, sizeof(dst->name), "%.63s", src->name);
        snprintf(dst->hwmon_dir, sizeof(dst->hwmon_dir), "%.63s", src->hwmon_dir);
        dst->kind = src->kind;
        dst->available = (src->sample_count > 0);
        dst->sample_count = src->sample_count;
        dst->failed_reads = src->failed_reads;
        dst->covered_s = src->covered_s;
        if (src->sample_count > 0) {
            dst->min_mw = src->min_mw;
            dst->peak_mw = src->max_mw;
            dst->energy_mj = src->energy_mj;
            dst->avg_mw = (src->covered_s > 0.0)
                              ? (src->energy_mj / src->covered_s)
                              : src->last_mw;
        }
    }

    pthread_mutex_unlock(&ctx->mu);
    return werr;
}

const char *opennpu_rail_kind_str(opennpu_rail_kind_t kind) {
    switch (kind) {
        case OPENNPU_RAIL_VCCINT:      return "VCCINT";
        case OPENNPU_RAIL_VCCBRAM:     return "VCCBRAM";
        case OPENNPU_RAIL_VCCAUX:      return "VCCAUX";
        case OPENNPU_RAIL_MGT:         return "MGT";
        case OPENNPU_RAIL_DDR:         return "DDR";
        case OPENNPU_RAIL_BOARD_TOTAL: return "BOARD_TOTAL";
        case OPENNPU_RAIL_OTHER:       return "OTHER";
        default:                    return "UNKNOWN";
    }
}

const char *opennpu_agg_mode_str(opennpu_pwr_agg_mode_t mode) {
    switch (mode) {
        case OPENNPU_AGG_BOARD_TOTAL_RAIL:    return "board_total_rail";
        case OPENNPU_AGG_SUM_SUBSYSTEM_RAILS: return "sum_subsystem_rails";
        default:                           return "none";
    }
}

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
    bool   overflow;
    bool   format_error;
} json_writer_t;

static void jw_append_char(json_writer_t *jw, char c) {
    if (jw->format_error) {
        return;
    }
    if (jw->pos >= SIZE_MAX - 2) {
        jw->format_error = true;
        return;
    }
    if (jw->buf && jw->pos + 1 < jw->cap) {
        jw->buf[jw->pos] = c;
    } else {
        jw->overflow = true;
    }
    jw->pos++;
}

static void jw_append_raw(json_writer_t *jw, const char *s) {
    while (*s && !jw->format_error) {
        jw_append_char(jw, *s++);
    }
}

static void jw_append_escaped_str(json_writer_t *jw, const char *s) {
    jw_append_char(jw, '"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p && !jw->format_error; ++p) {
            switch (*p) {
                case '"':  jw_append_raw(jw, "\\\""); break;
                case '\\': jw_append_raw(jw, "\\\\"); break;
                case '\b': jw_append_raw(jw, "\\b"); break;
                case '\f': jw_append_raw(jw, "\\f"); break;
                case '\n': jw_append_raw(jw, "\\n"); break;
                case '\r': jw_append_raw(jw, "\\r"); break;
                case '\t': jw_append_raw(jw, "\\t"); break;
                default:
                    if (*p < 0x20 || *p >= 0x7f) {
                        char esc[8];
                        snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
                        jw_append_raw(jw, esc);
                    } else {
                        jw_append_char(jw, (char)*p);
                    }
                    break;
            }
        }
    }
    jw_append_char(jw, '"');
}

static void jw_append_fmt(json_writer_t *jw, const char *fmt, ...) {
    if (jw->format_error) {
        return;
    }
    size_t room = (jw->buf && jw->pos < jw->cap) ? (jw->cap - jw->pos) : 0;
    char *dst = (room > 0) ? (jw->buf + jw->pos) : NULL;

    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(dst, room, fmt, ap);
    va_end(ap);

    if (n < 0 || (size_t)n >= SIZE_MAX - jw->pos - 1) {
        jw->format_error = true;
        return;
    }
    if ((size_t)n >= room) {
        jw->overflow = true;
    }
    jw->pos += (size_t)n;
}

static bool validate_result_struct(const opennpu_pwr_result_t *res) {
    if (res->rail_count > OPENNPU_INA226_MAX_RAILS) {
        return false;
    }
    if (!isfinite(res->elapsed_ms) || !isfinite(res->covered_s) ||
        !isfinite(res->min_mw) || !isfinite(res->avg_mw) ||
        !isfinite(res->peak_mw) || !isfinite(res->energy_mj)) {
        return false;
    }
    for (size_t i = 0; i < res->rail_count; ++i) {
        const opennpu_pwr_rail_stats_t *r = &res->rails[i];
        if (!memchr(r->name, '\0', sizeof(r->name)) ||
            !memchr(r->hwmon_dir, '\0', sizeof(r->hwmon_dir))) {
            return false;
        }
        if (!isfinite(r->min_mw) || !isfinite(r->avg_mw) ||
            !isfinite(r->peak_mw) || !isfinite(r->energy_mj) ||
            !isfinite(r->covered_s)) {
            return false;
        }
    }
    return true;
}

/* A missing measurement must stay distinguishable from a measured zero. */
static void jw_power(json_writer_t *jw, uint64_t samples, double min_mw,
                     double avg_mw, double peak_mw, double energy_mj) {
    if (!samples) {
        jw_append_raw(jw, ",\"min_mw\":null,\"avg_mw\":null,\"peak_mw\":null,\"energy_mj\":null");
        return;
    }
    jw_append_fmt(jw, ",\"min_mw\":%.3f,\"avg_mw\":%.3f,\"peak_mw\":%.3f,\"energy_mj\":%.4f",
                  min_mw, avg_mw, peak_mw, energy_mj);
}

opennpu_pwr_status_t opennpu_pwr_format_json(
    const opennpu_pwr_result_t *res,
    double                   total_gops,
    double                   total_tokens,
    char                    *buf,
    size_t                   buf_size,
    size_t                  *out_len
) {
    if (!res || (buf_size > 0 && !buf)) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    if (!validate_result_struct(res)) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    if (!isfinite(total_gops) || !isfinite(total_tokens)) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }

    double gops_per_w = 0.0;
    double tok_per_w = 0.0;
    double energy_j = res->energy_mj / 1000.0;
    if (!res->degraded && energy_j > 0.0 && res->covered_s > 0.0) {
        if (total_gops > 0.0) {
            double v = total_gops / energy_j;
            if (!isfinite(v)) return OPENNPU_PWR_ERR_INVALID_ARG;
            gops_per_w = v;
        }
        if (total_tokens > 0.0) {
            double v = total_tokens / energy_j;
            if (!isfinite(v)) return OPENNPU_PWR_ERR_INVALID_ARG;
            tok_per_w = v;
        }
    }

    /* Enforce POSIX C numeric locale thread-locally so decimals always use '.' */
    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (c_loc == (locale_t)0) {
        return OPENNPU_PWR_ERR_IO;
    }
    locale_t prev_loc = uselocale(c_loc);
    if (prev_loc == (locale_t)0) {
        freelocale(c_loc);
        return OPENNPU_PWR_ERR_IO;
    }

    json_writer_t jw;
    jw.buf = buf;
    jw.cap = buf_size;
    jw.pos = 0;
    jw.overflow = (buf_size == 0);
    jw.format_error = false;

    jw_append_raw(&jw, "{\"aggregation_mode\":");
    jw_append_escaped_str(&jw, opennpu_agg_mode_str(res->agg_mode));
    jw_append_fmt(&jw, ",\"degraded\":%s,\"elapsed_ms\":%.3f,\"covered_s\":%.6f",
                  res->degraded || !res->sample_count ? "true" : "false",
                  res->elapsed_ms, res->covered_s);
    jw_power(&jw, res->sample_count, res->min_mw, res->avg_mw, res->peak_mw, res->energy_mj);
    jw_append_fmt(&jw, ",\"sample_count\":%llu,\"failed_reads\":%llu",
                  (unsigned long long)res->sample_count, (unsigned long long)res->failed_reads);
    if (res->sample_count) {
        jw_append_fmt(&jw, ",\"gops_per_w\":%.4f,\"tok_per_w\":%.4f", gops_per_w, tok_per_w);
    } else {
        jw_append_raw(&jw, ",\"gops_per_w\":null,\"tok_per_w\":null");
    }
    jw_append_raw(&jw, ",\"rails\":[");

    for (size_t i = 0; i < res->rail_count; ++i) {
        const opennpu_pwr_rail_stats_t *r = &res->rails[i];
        if (i > 0) {
            jw_append_char(&jw, ',');
        }
        jw_append_raw(&jw, "{\"name\":");
        jw_append_escaped_str(&jw, r->name);
        jw_append_raw(&jw, ",\"hwmon\":");
        jw_append_escaped_str(&jw, r->hwmon_dir);
        jw_append_raw(&jw, ",\"kind\":");
        jw_append_escaped_str(&jw, opennpu_rail_kind_str(r->kind));
        jw_append_fmt(&jw, ",\"available\":%s", r->available && r->sample_count ? "true" : "false");
        jw_power(&jw, r->sample_count, r->min_mw, r->avg_mw, r->peak_mw, r->energy_mj);
        jw_append_fmt(&jw, ",\"covered_s\":%.6f,\"sample_count\":%llu,\"failed_reads\":%llu}",
                      r->covered_s, (unsigned long long)r->sample_count,
                      (unsigned long long)r->failed_reads);
    }
    jw_append_raw(&jw, "]}");

    if (uselocale(prev_loc) == (locale_t)0) {
        freelocale(c_loc);
        return OPENNPU_PWR_ERR_IO;
    }
    freelocale(c_loc);

    if (jw.format_error) {
        return OPENNPU_PWR_ERR_INVALID_ARG;
    }
    if (buf && buf_size > 0) {
        size_t term = (jw.pos < buf_size) ? jw.pos : (buf_size - 1);
        buf[term] = '\0';
    }
    if (out_len) {
        *out_len = jw.pos + 1;
    }
    return jw.overflow ? OPENNPU_PWR_ERR_BUF_TOO_SMALL : OPENNPU_PWR_OK;
}
