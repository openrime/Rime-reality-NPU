#define _POSIX_C_SOURCE 200809L

#include "opennpu_runner.h"
#include "opennpu_receipt.h"
#include "opennpu_hal.h"

#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * Pure C11 FIPS 180-4 SHA-256 (Zero external dependencies)
 * ========================================================================= */
static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void opennpu_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    uint32_t st[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint8_t blk[64];
    size_t off = 0;
    if (data == NULL) {
        len = 0;
    }
    while (len - off >= 64U) {
        sha256_transform(st, data + off);
        off += 64U;
    }
    size_t rem = len - off;
    memset(blk, 0, sizeof(blk));
    if (rem > 0) {
        memcpy(blk, data + off, rem);
    }
    blk[rem] = 0x80U;
    if (rem >= 56U) {
        sha256_transform(st, blk);
        memset(blk, 0, sizeof(blk));
    }
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) {
        blk[63 - i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFU);
    }
    sha256_transform(st, blk);
    for (int i = 0; i < 8; ++i) {
        snprintf(out_hex + i * 8, 9, "%08x", st[i]);
    }
    out_hex[64] = '\0';
}

opennpu_run_status_t opennpu_parse_backend(const char *name, opennpu_mem_backend_t *out) {
    if (!name || !out) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (strcmp(name, "opennpu_mem") == 0) {
        *out = OPENNPU_MEM_BACKEND_DRIVER;
        return OPENNPU_RUN_OK;
    }
    if (strcmp(name, "udmabuf") == 0) {
        *out = OPENNPU_MEM_BACKEND_UDMABUF;
        return OPENNPU_RUN_OK;
    }
    return OPENNPU_RUN_ERR_ARG;
}

/* =========================================================================
 * Segment MMU Programming & Context Switching
 * ========================================================================= */
static opennpu_hal_t bind_ops(const opennpu_ops_t *ops) {
    return (opennpu_hal_t) {
        .user = ops->user, .reg_read = ops->reg_read, .reg_write = ops->reg_write,
        .dma_begin = ops->dma_begin, .dma_end = ops->dma_end
    };
}

opennpu_run_status_t opennpu_program_mmu(const opennpu_ops_t *ops,
                                 const struct opennpu_slot_table *slots,
                                 uint32_t ctx_id, uint32_t pa_w, bool enable_now) {
    if (!ops) return OPENNPU_RUN_ERR_ARG;
    opennpu_hal_t hal = bind_ops(ops);
    return (opennpu_run_status_t)opennpu_hal_program_mmu_ctx(&hal, slots, ctx_id, pa_w, enable_now);
}

opennpu_run_status_t opennpu_switch_ctx(const opennpu_ops_t *ops, uint32_t ctx_id) {
    if (!ops) return OPENNPU_RUN_ERR_ARG;
    opennpu_hal_t hal = bind_ops(ops);
    return (opennpu_run_status_t)opennpu_hal_switch_ctx(&hal, ctx_id);
}

static double ts_ms_diff(const struct timespec *a, const struct timespec *b) {
    double ds = (double)(b->tv_sec - a->tv_sec) * 1000.0;
    double dn = (double)(b->tv_nsec - a->tv_nsec) * 1e-6;
    double dt = ds + dn;
    return (isfinite(dt) && dt > 0.0) ? dt : 0.0;
}

opennpu_run_status_t opennpu_execute(
    const opennpu_ops_t     *ops,
    const opennpu_run_cfg_t *cfg,
    opennpu_run_result_t    *out
) {
    if (!ops || !ops->reg_read || !ops->reg_write || !cfg || !out) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (cfg->decode_steps == 0U) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (cfg->output_bytes == NULL && cfg->output_len > 0U) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (cfg->backend != OPENNPU_MEM_BACKEND_DRIVER &&
        cfg->backend != OPENNPU_MEM_BACKEND_UDMABUF) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (cfg->backend == OPENNPU_MEM_BACKEND_DRIVER && (!ops->dma_begin || !ops->dma_end)) {
        return OPENNPU_RUN_ERR_ARG;
    }

    memset(out, 0, sizeof(*out));
    out->backend        = cfg->backend;
    out->pa_w           = cfg->pa_w;
    out->active_ctx     = cfg->active_ctx;
    out->power_degraded = true; /* Remains true unless INA226 window completes cleanly */

    opennpu_hal_t hal = bind_ops(ops);
    hal.no_dma = cfg->backend == OPENNPU_MEM_BACKEND_UDMABUF;
    opennpu_run_status_t identity = (opennpu_run_status_t)opennpu_hal_verify_identity(&hal, 0, cfg->pa_w);
    if (identity) return out->status = identity;

    bool has_rw_slot = false;
    uint32_t first_rw_slot = 0U;
    if (cfg->backend == OPENNPU_MEM_BACKEND_DRIVER) {
        /* Require at least one RW slot for activations/KV so decode never syncs RO weights */
        for (uint32_t i = 0; i < cfg->slots.count && i < OPENNPU_MAX_SLOTS; ++i) {
            if ((cfg->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) == 0U) {
                has_rw_slot = true;
                first_rw_slot = i;
                break;
            }
        }
        if (!has_rw_slot) {
            out->status = OPENNPU_RUN_ERR_ARG;
            return out->status;
        }

        opennpu_run_status_t mrc = (opennpu_run_status_t)opennpu_hal_program_mmu_ctx(&hal, &cfg->slots, cfg->active_ctx, cfg->pa_w, true);
        if (mrc != OPENNPU_RUN_OK) {
            out->status = mrc;
            return mrc;
        }
        out->slot_count = cfg->slots.count;
        for (uint32_t i = 0; i < cfg->slots.count; ++i) {
            if ((cfg->slots.slots[i].flags & OPENNPU_SLOT_FLAG_RO) != 0U) {
                out->ro_slot_count++;
                /* Sync RO=1 resident weights ONCE at load time, 0 syncs during decode! */
                if (ops->sync_slot) {
                    if (ops->sync_slot(ops->user, i, OPENNPU_SYNC_TO_DEVICE, 0U, (uint32_t)OPENNPU_SEG_SIZE) != 0) {
                        out->status = OPENNPU_RUN_ERR_IO;
                        return out->status;
                    }
                    out->weight_sync_calls++;
                }
            }
        }
    } else {
        /* Backward-compatible udmabuf mode: validate 4 KiB-aligned CMA aperture & enforce bypass */
        if (cfg->udmabuf_size == 0U || cfg->udmabuf_size > 0x23000000U ||
            (cfg->udmabuf_size & 0xFFFU) != 0U || (cfg->udmabuf_phys & 0x3FU) != 0U) {
            out->status = OPENNPU_RUN_ERR_ARG;
            return out->status;
        }
        if (opennpu_hal_disable_mmu(&hal)) return out->status = OPENNPU_RUN_ERR_IO;
        out->slot_count = 1U;
    }

    /* 3. Start calibrated ZCU102 INA226 power measurement window */
    opennpu_pwr_config_t pcfg = {
        .sysfs_root        = cfg->hwmon_root,
        .sample_interval_us = 2000U,
        .allow_empty_rails = true
    };
    opennpu_pwr_ctx_t *pctx = NULL;
    bool pwr_started = false;
    if (opennpu_pwr_create(&pcfg, &pctx) == OPENNPU_PWR_OK && pctx != NULL) {
        if (opennpu_pwr_start(pctx) == OPENNPU_PWR_OK) {
            pwr_started = true;
        }
    }

    struct timespec t0 = {0, 0}, t1 = {0, 0};
    bool clk_ok = (clock_gettime(CLOCK_MONOTONIC, &t0) == 0);

    /* 4. Dispatch decode steps (0 weight syncs during decode!) */
    opennpu_run_status_t run_rc = clk_ok ? OPENNPU_RUN_OK : OPENNPU_RUN_ERR_IO;
    for (uint32_t step = 0; run_rc == OPENNPU_RUN_OK && step < cfg->decode_steps; ++step) {
        uint32_t expected_tag = (step + 1U) & 0xFFFFU;

        if (cfg->backend == OPENNPU_MEM_BACKEND_DRIVER && ops->sync_slot) {
            if (ops->sync_slot(ops->user, first_rw_slot, OPENNPU_SYNC_TO_DEVICE, 0U, 4096U) != 0) {
                run_rc = OPENNPU_RUN_ERR_IO;
                break;
            }
            out->act_sync_calls++;
        }

        uint32_t table_va = (cfg->backend == OPENNPU_MEM_BACKEND_DRIVER)
                                ? (first_rw_slot << OPENNPU_SEG_SHIFT)
                                : cfg->udmabuf_phys;
        opennpu_hal_task_t task = { .table_addr = table_va, .page_count = 1U, .tag = expected_tag };
        opennpu_hal_result_t result = {0};
        run_rc = (opennpu_run_status_t)opennpu_hal_dispatch_once(&hal, &task, &result);
        out->done_status = result.done_status;
        out->first_err_diag = result.first_err_diag;
        if (result.mmu_fault_status) {
            out->mmu_faults++;
            out->mmu_fault_va = result.mmu_fault_va;
        }
        if (run_rc != OPENNPU_RUN_OK) break;
        out->cycles += result.cycles;

        if (cfg->backend == OPENNPU_MEM_BACKEND_DRIVER && ops->sync_slot) {
            if (ops->sync_slot(ops->user, first_rw_slot, OPENNPU_SYNC_TO_CPU, 0U, 4096U) != 0) {
                run_rc = OPENNPU_RUN_ERR_IO;
                break;
            }
            out->act_sync_calls++;
        }
    }

    if (clk_ok && clock_gettime(CLOCK_MONOTONIC, &t1) == 0) {
        out->wall_ms = ts_ms_diff(&t0, &t1);
    } else if (run_rc == OPENNPU_RUN_OK) {
        run_rc = OPENNPU_RUN_ERR_IO;
    }

    if (out->wall_ms > 0.0 && run_rc == OPENNPU_RUN_OK) {
        out->tok_s = ((double)cfg->decode_steps * 1000.0) / out->wall_ms;
    }

    /* 5. Stop power window & compute efficiency metrics ONLY on clean PASS */
    if (pwr_started && pctx != NULL) {
        opennpu_pwr_result_t pres;
        if (opennpu_pwr_stop(pctx, &pres) == OPENNPU_PWR_OK) {
            out->power_w = pres.avg_mw / 1000.0;
            out->energy_mj = pres.energy_mj;
            out->power_degraded = pres.degraded || pres.sample_count == 0 || pres.failed_reads != 0;
            if (run_rc == OPENNPU_RUN_OK && out->power_w > 0.0) {
                if (cfg->total_gops > 0.0 && out->wall_ms > 0.0) {
                    double gops_s = cfg->total_gops / (out->wall_ms / 1000.0);
                    out->gops_per_w = gops_s / out->power_w;
                }
                if (out->tok_s > 0.0) {
                    out->tok_per_w = out->tok_s / out->power_w;
                }
            }
        }
    }
    if (pctx != NULL) {
        (void)opennpu_pwr_close(pctx);
    }

    /* 6. Compute SHA-256 output receipt ONLY when execution succeeded */
    if (run_rc == OPENNPU_RUN_OK) {
        opennpu_sha256_hex(cfg->output_bytes, cfg->output_len, out->sha256);
    } else {
        out->sha256[0] = '\0';
    }

    out->status = run_rc;
    return run_rc;
}

opennpu_run_status_t opennpu_format_json(
    const opennpu_run_result_t *res,
    char                     *buf,
    size_t                    buf_sz,
    size_t                   *out_len
) {
    if (!res || (!buf && buf_sz > 0)) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (!isfinite(res->wall_ms) || !isfinite(res->tok_s) || !isfinite(res->power_w) ||
        !isfinite(res->energy_mj) || !isfinite(res->gops_per_w) || !isfinite(res->tok_per_w)) {
        return OPENNPU_RUN_ERR_ARG;
    }

    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    locale_t prev_loc = (locale_t)0;
    if (c_loc != (locale_t)0) {
        prev_loc = uselocale(c_loc);
    }

    bool power_ok = !res->power_degraded && res->power_w > 0.0 && res->energy_mj > 0.0;
    char watts[64], energy[64], gops[64], tokens[64];
    const char *be = (res->backend == OPENNPU_MEM_BACKEND_DRIVER) ? "opennpu_mem" : "udmabuf";
    int n = snprintf(
        buf, buf_sz,
        "{\"status\":%d,\"backend\":\"%s\",\"pa_w\":%u,\"active_ctx\":%u,"
        "\"slots\":%u,\"ro_slots\":%u,\"cycles\":%llu,\"wall_ms\":%.3f,"
        "\"tok_s\":%.3f,\"sha256\":\"%s\",\"mmu_faults\":%u,\"mmu_fault_va\":\"0x%08x\","
        "\"done_status\":\"0x%08x\","
        "\"weight_sync_calls\":%llu,\"decode_weight_sync_calls\":%llu,\"act_sync_calls\":%llu,"
        "\"power_w\":%s,\"energy_mj\":%s,\"gops_per_w\":%s,\"tok_per_w\":%s,"
        "\"power_degraded\":%s}",
        (int)res->status, be, res->pa_w, res->active_ctx,
        res->slot_count, res->ro_slot_count,
        (unsigned long long)res->cycles, res->wall_ms, res->tok_s,
        res->sha256, res->mmu_faults, res->mmu_fault_va,
        res->done_status,
        (unsigned long long)res->weight_sync_calls,
        (unsigned long long)res->decode_weight_sync_calls,
        (unsigned long long)res->act_sync_calls,
        opennpu_power_metric(watts, power_ok, res->power_w, 4),
        opennpu_power_metric(energy, power_ok, res->energy_mj, 4),
        opennpu_power_metric(gops, power_ok, res->gops_per_w, 3),
        opennpu_power_metric(tokens, power_ok, res->tok_per_w, 3),
        power_ok ? "false" : "true"
    );

    if (c_loc != (locale_t)0) {
        if (prev_loc != (locale_t)0) {
            if (uselocale(prev_loc) != (locale_t)0) {
                freelocale(c_loc);
            } else {
                return OPENNPU_RUN_ERR_ARG;
            }
        } else {
            freelocale(c_loc);
        }
    }

    if (n < 0) {
        return OPENNPU_RUN_ERR_ARG;
    }
    if (out_len) {
        *out_len = (size_t)n + 1U;
    }
    if ((size_t)n >= buf_sz) {
        return OPENNPU_RUN_ERR_BUF_SMALL;
    }
    return OPENNPU_RUN_OK;
}
