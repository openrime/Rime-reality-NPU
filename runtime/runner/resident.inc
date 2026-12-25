/* Shared implementation for NDJSON and native plans. Included by opennpu_chain.c
 * to reuse the exact audit parser, program verifier, memory ABI and board guards. */
#include "opennpu_hal.h"
#include <signal.h>
#ifdef OPENNPU_USE_EVP
#include <openssl/evp.h>
#endif

#define RES_MAX_LINE (1024U * 1024U)
#define RES_MAX_PLAN (16U * 1024U * 1024U)
#define RES_ID 192
#define RES_MAX_RUNS 1000000U
#define JSON_BOOL(x) ((x) ? "true" : "false")

/* Defer cancellation until the current bounded HAL transaction has returned.
 * Never let a default-terminating signal abandon an armed DMA. */
static volatile sig_atomic_t resident_stop_requested;

static void resident_request_stop(int signo) {
    (void)signo;
    resident_stop_requested = 1;
}

typedef struct {
    char keys[20][48];
    const char *val[20];
    size_t n;
} object_t;

/* Validate complete tokens before consuming any effects. Never match fields
 * by substring (e.g. a nested tag must not override the outer tag). */
static const char *field(const object_t *obj, const char *key) {
    for (size_t i=0; i<obj->n; i++)
        if (!strcmp(obj->keys[i],key)) return obj->val[i];
    return NULL;
}

static bool object(const char **cursor, object_t *obj) {
    const char *p=*cursor;
    skip_ws(&p);
    if (*p++!='{') return false;
    obj->n=0;
    for (;;) {
        skip_ws(&p);
        size_t n=obj->n;
        if (n==20 || !parse_json_string(&p,obj->keys[n],sizeof obj->keys[n]) ||
            field(obj,obj->keys[n])) return false;
        skip_ws(&p);
        if (*p++!=':') return false;
        skip_ws(&p);
        obj->val[obj->n++]=p;
        if (!skip_json_value(&p,1)) return false;
        skip_ws(&p);
        if (*p=='}') break;
        if (*p++!=',') return false;
    }
    *cursor=p+1;
    return true;
}

static bool document(const char *p, object_t *obj) {
    if (!object(&p,obj)) return false;
    skip_ws(&p);
    return !*p;
}

static bool string_field(const object_t *j,const char *key,char *dst,size_t cap) {
    const char *v=field(j,key);
    return v && parse_json_string(&v,dst,cap) && dst[0];
}

static bool number(const object_t *j,const char *key,uint64_t fallback,
                   uint64_t max,uint64_t *out) {
    const char *v=field(j,key);
    *out=fallback;
    return (!v || parse_json_u64_token(&v,out)) && *out<=max;
}

static bool boolean(const object_t *j,const char *key,bool fallback,bool *out) {
    const char *v=field(j,key);
    if (!v) *out=fallback;
    else if (!strncmp(v,"true",4)) *out=true;
    else if (!strncmp(v,"false",5)) *out=false;
    else return false;
    return true;
}

static const char *array_field(const object_t *j,const char *key) {
    const char *p=field(j,key);
    if (!p || *p++!='[') return NULL;
    skip_ws(&p);
    return p;
}

static bool array_next(const char **p, object_t *item) {
    if (!object(p,item)) return false;
    skip_ws(p);
    if (**p==',') { (*p)++; skip_ws(p); }
    return true;
}

static bool stage_name(const object_t *obj,char id[RES_ID]) {
    return string_field(obj,"stage_id",id,RES_ID) &&
           strspn(id,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/:@+")==strlen(id);
}

static double now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)!=0) return 0;
    return t.tv_sec*1000.0+t.tv_nsec/1e6;
}

static bool resident_hash(const uint8_t *data,size_t n,char hex[65]) {
#ifdef OPENNPU_USE_EVP
    uint8_t buf[EVP_MAX_MD_SIZE];
    unsigned len=0;
    if (!EVP_Digest(data,n,buf,&len,EVP_sha256(),NULL) || len!=32) return false;
    for (unsigned i=0;i<len;i++) snprintf(hex+i*2,3,"%02x",buf[i]);
#else
    opennpu_sha256_hex(data,n,hex);
#endif
    return true;
}

typedef struct resident_stage {
    char id[RES_ID], task_sha[65], image[PATH_MAX], task[PATH_MAX];
    task_meta_t meta;
    u64_span_t cmd[512];
    uint32_t ncmd, ro;
    hw_ctx_t mem; /* owns a private mem fd and slot mappings, never owns UIO */
    uint64_t generation, touch, runs, run_id;
    bool output_valid;
    bool pinned; /* outputs needed by this or a later consumer */
    /* ARM64 streaming DMA ownership state for [meta.output_off, +output_bytes):
     * - After allocate_stage(): whole image was synced TO_DEVICE -> output owned by device.
     * - After dispatch completes: PL wrote output -> output owned by device.
     * - When CPU reads output (full or slice via from_stage): synced TO_CPU -> CPU owns
     *   [output_cpu_lo, output_cpu_hi) and output_needs_dev_sync becomes true.
     * - Before re-dispatch: if output_needs_dev_sync is true, ONLY [output_cpu_lo, output_cpu_hi)
     *   is returned to device via OPENNPU_SYNC_TO_DEVICE (prevents dirty-line eviction corrupting
     *   DMA writes on non-coherent ARM64 Cortex-A53 while avoiding redundant first-run syncs). */
    bool output_cpu_synced;
    bool output_needs_dev_sync;
    bool output_cpu_contiguous;
    uint64_t output_cpu_lo, output_cpu_hi;
    struct resident_stage *next;
} stage_t;

typedef struct {
    bool valid;
    char stage_id[RES_ID];
    uint64_t generation;
    uint64_t lru_tick;
} mmu_ctx_slot_t;

typedef struct {
    const run_opts_t *opt;
    hw_ctx_t board;
    char boot_id[64], base[PATH_MAX];
    int lock;
    bool stopped, poisoned, planned;
    stage_t *stages;
    double mhz;
    uint64_t generation_seq, run_seq;
    mmu_ctx_slot_t mmu_ctx[4];
    uint32_t active_mmu_ctx;
    bool active_mmu_valid;
    uint64_t used, peak, budget, clock, hits, misses, evictions, cycles, loads, runs;
    uint64_t upload, dirty, download, unloads;
    uint64_t sync_to_device, sync_to_cpu;
    uint64_t mmu_ctx_hits, mmu_ctx_switches, mmu_ctx_reprograms;
    uint64_t stage_copies, stage_copy_bytes;
    uint64_t skipped_output_hashes, skipped_pre_output_syncs, deferred_output_syncs;
    /* Structured fault receipt for fail-soft skip-on-fail batch harnesses */
    bool     has_err;
    char     err_stage[RES_ID];
    char     err_reason[128];
    int      err_rc;
    uint32_t err_status, err_done_status, err_first_err_diag;
    uint32_t err_mmu_status, err_mmu_fault_status, err_mmu_fault_va;
    bool     err_quiescent, err_timed_out, err_needs_diag_clear, err_needs_board_reset;
} cache_t;

static void clear_last_err(cache_t *c) {
    c->has_err = false;
    c->err_stage[0] = '\0';
    c->err_reason[0] = '\0';
    c->err_rc = 0;
    c->err_status = c->err_done_status = c->err_first_err_diag = 0U;
    c->err_mmu_status = c->err_mmu_fault_status = c->err_mmu_fault_va = 0U;
    c->err_quiescent = true;
    c->err_timed_out = false;
    c->err_needs_diag_clear = false;
    c->err_needs_board_reset = false;
}

static void record_dispatch_err(
    cache_t *c,
    const char *stage_id,
    const char *reason,
    int rc,
    const opennpu_hal_result_t *r
) {
    clear_last_err(c);
    c->has_err = true;
    if (stage_id) snprintf(c->err_stage, sizeof c->err_stage, "%s", stage_id);
    if (reason) snprintf(c->err_reason, sizeof c->err_reason, "%s", reason);
    c->err_rc = rc;
    uint32_t eff_status = 0U;
    uint32_t eff_mmu = OPENNPU_MMU_STAT_INIT_DONE;
    if (r) {
        c->err_status = r->status;
        c->err_done_status = r->done_status;
        c->err_first_err_diag = r->first_err_diag ? r->first_err_diag : r->late_diag;
        c->err_mmu_status = r->post_mmu_status ? r->post_mmu_status : r->mmu_status;
        c->err_mmu_fault_status = r->mmu_fault_status;
        c->err_mmu_fault_va = r->mmu_fault_va;
        c->err_timed_out = r->timed_out;
        eff_status = r->drained ? r->post_status : r->status;
        eff_mmu = c->err_mmu_status;
        bool csr_idle = !(eff_status & 0x1FU) &&
                        ((eff_mmu & 0x407U) == OPENNPU_MMU_STAT_INIT_DONE);
        c->err_quiescent = r->quiescent && (r->armed ? true : csr_idle);
    } else {
        c->err_quiescent = !c->poisoned;
    }
    c->err_needs_board_reset = c->poisoned || !c->err_quiescent ||
                               (c->err_mmu_fault_status != 0U) ||
                               c->board.hal.quarantined;
    c->err_needs_diag_clear = !c->err_needs_board_reset &&
                              !(eff_status & 0x1FU) &&
                              ((eff_mmu & 0x407U) == OPENNPU_MMU_STAT_INIT_DONE) &&
                              (c->err_first_err_diag != 0U || c->err_done_status != 0U);
}

static void json_put_escaped(FILE *out, const char *s) {
    fputc('"', out);
    for (; s && *s; ++s) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') {
            fputc('\\', out);
            fputc((int)ch, out);
        } else if (ch == '\n') {
            fputs("\\n", out);
        } else if (ch == '\r') {
            fputs("\\r", out);
        } else if (ch == '\t') {
            fputs("\\t", out);
        } else if (ch < 0x20U) {
            fprintf(out, "\\u%04x", (unsigned)ch);
        } else {
            fputc((int)ch, out);
        }
    }
    fputc('"', out);
}

static void write_err_fields(const cache_t *c, FILE *out) {
    const char *msg = c->has_err && c->err_reason[0]
                          ? c->err_reason
                          : (c->poisoned ? "DMA or cache state uncertain, worker quarantined"
                                         : "invalid request, unavailable stage or failed verification/dispatch");
    fputs("\"error\":", out);
    json_put_escaped(out, msg);
    if (c->has_err) {
        fputs(",\"stage_id\":", out);
        json_put_escaped(out, c->err_stage);
        fprintf(out, ",\"rc\":%d,\"status\":\"0x%08x\","
                "\"done_status\":\"0x%08x\",\"first_err_diag\":\"0x%08x\","
                "\"mmu_status\":\"0x%08x\",\"mmu_fault_status\":\"0x%08x\","
                "\"mmu_fault_va\":\"0x%08x\",\"quiescent\":%s,\"timed_out\":%s,"
                "\"quarantined\":%s,\"needs_diag_clear\":%s,\"needs_board_reset\":%s",
                c->err_rc, c->err_status, c->err_done_status,
                c->err_first_err_diag, c->err_mmu_status, c->err_mmu_fault_status,
                c->err_mmu_fault_va, JSON_BOOL(c->err_quiescent), JSON_BOOL(c->err_timed_out),
                JSON_BOOL(c->poisoned), JSON_BOOL(c->err_needs_diag_clear),
                JSON_BOOL(c->err_needs_board_reset));
    } else {
        fprintf(out, ",\"quarantined\":%s,\"needs_diag_clear\":false,\"needs_board_reset\":%s",
                JSON_BOOL(c->poisoned), JSON_BOOL(c->poisoned));
    }
}

static void invalidate_mmu_ctx_all(cache_t *c) {
    memset(c->mmu_ctx, 0, sizeof c->mmu_ctx);
    c->active_mmu_valid = false;
    c->board.hal.cached = false;
    memset(c->board.hal.ctx_valid, 0, sizeof c->board.hal.ctx_valid);
}

static void sync_mmu_cache_with_hw(cache_t *c) {
    bool any_valid = c->active_mmu_valid || c->mmu_ctx[0].valid || c->mmu_ctx[1].valid ||
                     c->mmu_ctx[2].valid || c->mmu_ctx[3].valid;
    if (any_valid && !(c->board.hal.reg_read(c->board.hal.user, OPENNPU_MMU_REG_CTRL) & 1U))
        invalidate_mmu_ctx_all(c);
}

static void unlink_stale_receipt(const char *path) {
    if (unlink(path) != 0 && errno != ENOENT)
        fprintf(stderr, "CRITICAL: failed unlinking stale receipt %s (errno=%d)\n", path, errno);
}

static void invalidate_mmu_ctx_stage(cache_t *c, const stage_t *s) {
    for (uint32_t k = 0; k < 4U; k++) {
        if (c->mmu_ctx[k].valid && c->mmu_ctx[k].generation == s->generation &&
            !strcmp(c->mmu_ctx[k].stage_id, s->id)) {
            c->mmu_ctx[k].valid = false;
            c->board.hal.ctx_valid[k] = false;
            if (c->active_mmu_valid && c->active_mmu_ctx == k) {
                c->active_mmu_valid = false;
                c->board.hal.cached = false;
            }
        }
    }
}

static uint32_t select_mmu_ctx(cache_t *c, const stage_t *s, int *out_kind) {
    if (c->opt->ctx_id_set) {
        uint32_t ctx = c->opt->ctx_id;
        bool match = c->mmu_ctx[ctx].valid && c->mmu_ctx[ctx].generation == s->generation &&
                     !strcmp(c->mmu_ctx[ctx].stage_id, s->id);
        if (match && c->active_mmu_valid && c->active_mmu_ctx == ctx) *out_kind = 0;
        else if (match) *out_kind = 1;
        else *out_kind = 2;
        return ctx;
    }
    for (uint32_t k = 0; k < 4U; k++) {
        if (c->mmu_ctx[k].valid && c->mmu_ctx[k].generation == s->generation &&
            !strcmp(c->mmu_ctx[k].stage_id, s->id)) {
            *out_kind = (c->active_mmu_valid && c->active_mmu_ctx == k) ? 0 : 1;
            return k;
        }
    }
    uint32_t victim = 0;
    for (uint32_t k = 0; k < 4U; k++) {
        if (!c->mmu_ctx[k].valid) {
            *out_kind = 2;
            return k;
        }
        if (c->mmu_ctx[k].lru_tick < c->mmu_ctx[victim].lru_tick) victim = k;
    }
    *out_kind = 2;
    return victim;
}

static void mark_output_cpu_range(stage_t *s, uint64_t lo, uint64_t hi) {
    if (hi <= lo) return;
    if (!s->output_needs_dev_sync) {
        s->output_cpu_lo = lo;
        s->output_cpu_hi = hi;
        s->output_needs_dev_sync = true;
        s->output_cpu_contiguous = true;
        return;
    }
    if (hi < s->output_cpu_lo || lo > s->output_cpu_hi) s->output_cpu_contiguous = false;
    if (lo < s->output_cpu_lo) s->output_cpu_lo = lo;
    if (hi > s->output_cpu_hi) s->output_cpu_hi = hi;
}

static bool stage_output_slice_synced(const stage_t *s, uint64_t lo, uint64_t hi) {
    if (s->output_cpu_synced) return true;
    return s->output_needs_dev_sync && s->output_cpu_contiguous &&
           lo >= s->output_cpu_lo && hi <= s->output_cpu_hi;
}

static bool copy_arena_range(hw_ctx_t *dst, uint64_t dst_va,
                             const hw_ctx_t *src, uint64_t src_va, size_t len) {
    if (!len) return true;
    if (dst->mock != src->mock) return false;
    if (dst->mock) {
        if (dst_va > dst->m_arena_sz || len > dst->m_arena_sz - dst_va ||
            src_va > src->m_arena_sz || len > src->m_arena_sz - src_va) return false;
        if (dst == src) memmove(dst->m_arena + dst_va, src->m_arena + src_va, len);
        else memcpy(dst->m_arena + dst_va, src->m_arena + src_va, len);
        if (getenv("OPENNPU_MOCK_SYNC_TRACE"))
            fprintf(stderr, "mock_dma memcpy %" PRIu64 " %zu\n", dst_va, len);
        return true;
    }
    if (dst == src && dst_va > src_va && dst_va - src_va < (uint64_t)len) {
        size_t rem = len;
        while (rem) {
            uint64_t d_end = dst_va + rem;
            uint64_t s_end = src_va + rem;
            uint32_t d_sl = (uint32_t)((d_end - 1ULL) >> OPENNPU_SEG_SHIFT);
            uint32_t s_sl = (uint32_t)((s_end - 1ULL) >> OPENNPU_SEG_SHIFT);
            if (d_sl >= dst->slots.count || !dst->slot_maps[d_sl] ||
                s_sl >= src->slots.count || !src->slot_maps[s_sl]) return false;
            size_t d_avail = (size_t)((d_end - 1ULL) & OPENNPU_SEG_MASK) + 1U;
            size_t s_avail = (size_t)((s_end - 1ULL) & OPENNPU_SEG_MASK) + 1U;
            size_t chunk = rem;
            if (chunk > d_avail) chunk = d_avail;
            if (chunk > s_avail) chunk = s_avail;
            size_t d_off = (size_t)((d_end - chunk) & OPENNPU_SEG_MASK);
            size_t s_off = (size_t)((s_end - chunk) & OPENNPU_SEG_MASK);
            memmove(dst->slot_maps[d_sl] + d_off, src->slot_maps[s_sl] + s_off, chunk);
            rem -= chunk;
        }
        return true;
    }
    size_t copied = 0U;
    while (copied < len) {
        uint64_t d_cur = dst_va + copied;
        uint64_t s_cur = src_va + copied;
        uint32_t d_sl = (uint32_t)(d_cur >> OPENNPU_SEG_SHIFT);
        uint32_t s_sl = (uint32_t)(s_cur >> OPENNPU_SEG_SHIFT);
        if (d_sl >= dst->slots.count || !dst->slot_maps[d_sl] ||
            s_sl >= src->slots.count || !src->slot_maps[s_sl]) return false;
        size_t d_off = (size_t)(d_cur & OPENNPU_SEG_MASK);
        size_t s_off = (size_t)(s_cur & OPENNPU_SEG_MASK);
        size_t chunk = len - copied;
        size_t d_rem = (size_t)OPENNPU_SEG_SIZE - d_off;
        size_t s_rem = (size_t)OPENNPU_SEG_SIZE - s_off;
        if (chunk > d_rem) chunk = d_rem;
        if (chunk > s_rem) chunk = s_rem;
        if (dst == src && d_sl == s_sl) memmove(dst->slot_maps[d_sl] + d_off, src->slot_maps[s_sl] + s_off, chunk);
        else memcpy(dst->slot_maps[d_sl] + d_off, src->slot_maps[s_sl] + s_off, chunk);
        copied += chunk;
    }
    return true;
}

static bool hash_arena_range(const hw_ctx_t *h, uint64_t va, size_t len, char hex[65]) {
    if (h->mock) {
        if (va > h->m_arena_sz || len > h->m_arena_sz - va) return false;
        return resident_hash(h->m_arena + va, len, hex);
    }
#ifdef OPENNPU_USE_EVP
    EVP_MD_CTX *md = EVP_MD_CTX_new();
    if (!md) return false;
    bool ok = EVP_DigestInit_ex(md, EVP_sha256(), NULL) == 1;
    size_t done = 0U;
    while (ok && done < len) {
        uint64_t cur = va + done;
        uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
        size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
        if (sl >= h->slots.count || !h->slot_maps[sl]) { ok = false; break; }
        size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
        if (chunk > len - done) chunk = len - done;
        ok = EVP_DigestUpdate(md, h->slot_maps[sl] + soff, chunk) == 1;
        done += chunk;
    }
    uint8_t digest[EVP_MAX_MD_SIZE];
    unsigned dlen = 0U;
    ok = ok && EVP_DigestFinal_ex(md, digest, &dlen) == 1 && dlen == 32U;
    EVP_MD_CTX_free(md);
    if (!ok) return false;
    for (unsigned i = 0; i < dlen; i++) snprintf(hex + i * 2, 3, "%02x", digest[i]);
    hex[64] = '\0';
    return true;
#else
    s256_ctx_t ctx;
    s256_init(&ctx);
    size_t done = 0U;
    while (done < len) {
        uint64_t cur = va + done;
        uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
        size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
        if (sl >= h->slots.count || !h->slot_maps[sl]) return false;
        size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
        if (chunk > len - done) chunk = len - done;
        s256_update(&ctx, h->slot_maps[sl] + soff, chunk);
        done += chunk;
    }
    s256_final_hex(&ctx, hex);
    return true;
#endif
}

static bool save_arena_range(const char *path, const hw_ctx_t *h, uint64_t va, size_t len, bool durable) {
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof tmp, "%s.part.XXXXXX", path);
    if (n < 0 || (size_t)n >= sizeof tmp) return false;
    int fd = mkstemp(tmp);
    if (fd < 0) return false;
    bool ok = true;
    if (h->mock) {
        ok = (va <= h->m_arena_sz && len <= h->m_arena_sz - va) &&
             write_all_fd(fd, h->m_arena + va, len);
    } else {
        size_t done = 0U;
        while (ok && done < len) {
            uint64_t cur = va + done;
            uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
            size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
            if (sl >= h->slots.count || !h->slot_maps[sl]) { ok = false; break; }
            size_t chunk = (size_t)OPENNPU_SEG_SIZE - soff;
            if (chunk > len - done) chunk = len - done;
            ok = write_all_fd(fd, h->slot_maps[sl] + soff, chunk);
            done += chunk;
        }
    }
    ok = ok && (!durable || !fsync(fd));
    if (close(fd)) ok = false;
    if (!ok || rename(tmp, path)) { unlink(tmp); return false; }
    return !durable || fsync_parent_dir(path);
}

static bool write_arena_hex(FILE *out, const hw_ctx_t *h, uint64_t va, size_t len) {
    static const char hex[] = "0123456789abcdef";
    char buf[512];
    size_t done = 0U;
    while (done < len) {
        const uint8_t *src = NULL;
        size_t chunk = len - done;
        if (h->mock) {
            if (va > h->m_arena_sz || len > h->m_arena_sz - va) return false;
            src = h->m_arena + va + done;
        } else {
            uint64_t cur = va + done;
            uint32_t sl = (uint32_t)(cur >> OPENNPU_SEG_SHIFT);
            size_t soff = (size_t)(cur & OPENNPU_SEG_MASK);
            if (sl >= h->slots.count || !h->slot_maps[sl]) return false;
            size_t srem = (size_t)OPENNPU_SEG_SIZE - soff;
            if (chunk > srem) chunk = srem;
            src = h->slot_maps[sl] + soff;
        }
        if (chunk > 256U) chunk = 256U;
        for (size_t i = 0; i < chunk; i++) {
            uint8_t b = src[i];
            buf[i * 2U] = hex[b >> 4];
            buf[i * 2U + 1U] = hex[b & 0x0FU];
        }
        if (fwrite(buf, 1, chunk * 2U, out) != chunk * 2U) return false;
        done += chunk;
    }
    return true;
}

static bool path_field(cache_t *c,const object_t *j,const char *key,char out[PATH_MAX]) {
    char s[PATH_MAX];
    if (!string_field(j,key,s,sizeof s) || strpbrk(s,"\r\n")) return false;
    int n=snprintf(out,PATH_MAX,"%s%s",s[0]=='/' ? "" : c->base,s);
    return n>0 && n<PATH_MAX;
}

static stage_t *lookup(cache_t *c,const char *id) {
    for (stage_t *s=c->stages;s;s=s->next)
        if (!strcmp(s->id,id)) return s;
    return NULL;
}

static bool release_stage(cache_t *c,stage_t *s) {
    if (!s || !s->mem.dma_quiescent || c->poisoned) return false;
    stage_t **p=&c->stages;
    while (*p && *p!=s) p=&(*p)->next;
    if (!*p) return false;
    invalidate_mmu_ctx_stage(c,s);
    *p=s->next;
    c->used-=s->mem.slots.count*OPENNPU_SEG_SIZE;
    bool ok=hw_close(&s->mem);
    free(s);
    if (!ok) {
        c->poisoned=true;
        invalidate_mmu_ctx_all(c);
    }
    return ok;
}

static bool unload_all(cache_t *c) {
    while (c->stages)
        if (!release_stage(c,c->stages)) return false;
    return true;
}

/* The client knows the remaining graph. Recompute the pin set on each
 * load and validate its cost before any destructive eviction. */
static bool pin_producers(cache_t *c,const object_t *req,uint64_t bytes) {
    for (stage_t *s=c->stages;s;s=s->next) s->pinned=c->planned;
    if (field(req,"pinned_stages")) {
        const char *p=array_field(req,"pinned_stages");
        if (!p) return false;
        while (*p!=']') {
            char id[RES_ID];
            if (!parse_json_string(&p,id,sizeof id)) return false;
            stage_t *s=lookup(c,id);
            if (!s || !s->output_valid || !s->runs) return false;
            s->pinned=true;
            skip_ws(&p);
            if (*p==',') {
                p++;
                skip_ws(&p);
            } else if (*p!=']') return false;
        }
    }
    for (stage_t *s=c->stages;s;s=s->next)
        if (s->pinned) bytes+=s->mem.slots.count*OPENNPU_SEG_SIZE;
    if (bytes<=c->budget) return true;
    fprintf(stderr,"live stages require --max-resident-mb of at least %" PRIu64 " MiB\n",bytes>>20);
    return false;
}

static bool make_room(cache_t *c,uint64_t bytes) {
    while (c->used+bytes>c->budget) {
        if (c->planned) return false; /* native plan pins all dependencies */
        stage_t *old=NULL;
        for (stage_t *s=c->stages;s;s=s->next)
            if (!s->pinned && (!old || s->touch<old->touch)) old=s;
        if (!release_stage(c,old)) return false;
        c->evictions++;
    }
    return true;
}

static bool sync_range(cache_t *c,hw_ctx_t *mem,uint64_t addr,uint64_t bytes,uint32_t dir) {
    while (bytes) {
        uint32_t off=addr&OPENNPU_SEG_MASK;
        uint32_t len=(uint32_t)(OPENNPU_SEG_SIZE-off);
        if (len>bytes) len=(uint32_t)bytes;
        if (hw_sync_slot(mem,(uint32_t)(addr>>OPENNPU_SEG_SHIFT),dir,off,len)) return false;
        if (dir==OPENNPU_SYNC_TO_DEVICE) c->sync_to_device++;
        else if (dir==OPENNPU_SYNC_TO_CPU) c->sync_to_cpu++;
        else return false;
        addr+=len;
        bytes-=len;
    }
    return true;
}

static bool allocate_stage(cache_t *c,stage_t *s,uint32_t count,uint8_t **image) {
    hw_ctx_t *h=&s->mem;
    struct opennpu_alloc_req req={.num_slots=count,.ro_slots=s->ro,.pa_w=c->opt->pa_w};
    if (h->mock) {
        /* In mock mode the verified input buffer is itself the backing store.
         * The final slot's unused padding is never addressable by a patch. */
        h->m_arena_sz=s->meta.image_bytes;
        h->m_arena=*image;
        *image=NULL;
        h->slots.count=count;
        h->slots.pa_w=req.pa_w;
    } else {
        h->mem_fd=open(c->opt->mem_dev_path,O_RDWR|O_CLOEXEC);
        if (h->mem_fd<0 || ioctl(h->mem_fd,OPENNPU_MEM_IOC_ALLOC,&req)) return false;
        h->mem_allocated=true;
        if (req.allocated_slots!=count || ioctl(h->mem_fd,OPENNPU_MEM_IOC_GET_SLOTS,&h->slots) ||
            h->slots.count!=count || h->slots.pa_w!=req.pa_w) return false;
    }
    for (uint32_t i=0;i<count;i++) {
        struct opennpu_slot_info *slot=&h->slots.slots[i];
        if (h->mock) {
            slot->phys_addr=HIGH_DDR_BASE+((c->loads%128)*256+i)*OPENNPU_SEG_SIZE;
            slot->slot_idx=i;
            slot->flags=(i<s->ro) ? OPENNPU_SLOT_FLAG_RO : 0;
            slot->dma_addr=slot->phys_addr;
            slot->pool_kind=OPENNPU_POOL_HIGH_DDR;
        } else {
            h->slot_maps[i]=mmap(NULL,OPENNPU_SEG_SIZE,PROT_READ|PROT_WRITE,MAP_SHARED,
                                 h->mem_fd,(off_t)(i*OPENNPU_SEG_SIZE));
            if (h->slot_maps[i]==MAP_FAILED) return false;
        }
        if (slot->slot_idx!=i || !!(slot->flags&OPENNPU_SLOT_FLAG_RO)!=(i<s->ro) ||
            (slot->phys_addr&OPENNPU_SEG_MASK) || slot->phys_addr>=(1ULL<<req.pa_w)) return false;
    }
    return (h->mock || write_arena_range(h,0,*image,s->meta.image_bytes)) &&
           sync_range(c,h,0,s->meta.image_bytes,OPENNPU_SYNC_TO_DEVICE);
}

static bool load_stage(cache_t *c,const object_t *req,FILE *out) {
    double start=now_ms();
    char id[RES_ID], sha[65], task_sha[65]="", image[PATH_MAX], task[PATH_MAX];
    uint64_t ro;
    if (!stage_name(req,id) || !path_field(c,req,"image_path",image) ||
        !path_field(c,req,"task_json",task) ||
        !string_field(req,"expected_image_sha256",sha,sizeof sha) || !is_valid_sha256_hex(sha) ||
        (field(req,"expected_task_sha256") &&
         (!string_field(req,"expected_task_sha256",task_sha,sizeof task_sha) ||
          !is_valid_sha256_hex(task_sha))) ||
        !number(req,"ro_slots",0,OPENNPU_MAX_SLOTS,&ro)) return false;
    stage_t *s=lookup(c,id);
    bool hit=s!=NULL;
    if (hit) {
        if (strcmp(s->meta.image_sha256,sha) || strcmp(task_sha,s->task_sha) || (field(req,"ro_slots") && s->ro!=ro) ||
            strcmp(image,s->image) || strcmp(task,s->task)) return false;
        if (!pin_producers(c,req,0)) return false;
        c->hits++;
    } else {
        c->misses++;
        s=calloc(1,sizeof *s);
        if (!s) return false;
        strcpy(s->id,id);
        strcpy(s->image,image);
        strcpy(s->task,task);
        strcpy(s->task_sha,task_sha);
        s->ro=(uint32_t)ro;
        s->mem.mock=c->opt->mock;
        s->mem.backend=OPENNPU_MEM_BACKEND_DRIVER;
        s->mem.uio_fd=s->mem.udma_fd=s->mem.mem_fd=-1;
        s->mem.dma_quiescent=true;
        uint8_t *buf=NULL;
        size_t len=0;
        char got[65], cmd_hash[65];
        uint32_t limit=0;
        uint64_t poison=0;
        task_meta_t *m=&s->meta;
        bool ok=parse_task_json_verified(task,*task_sha ? task_sha : NULL,m) &&
                !strcmp(sha,m->image_sha256) && m->image_bytes<=MAX_IMG_FILE_BYTES;
        uint32_t count=(uint32_t)((m->image_bytes+OPENNPU_SEG_MASK)>>OPENNPU_SEG_SHIFT);
        uint64_t bytes=count*OPENNPU_SEG_SIZE;
        ok=ok && pin_producers(c,req,bytes) &&
           check_os_mem_watermark(1,m->image_bytes,NULL,c->opt->mock) &&
           read_entire_file_bounded(image,m->image_bytes,&buf,&len) && len==m->image_bytes &&
           resident_hash(buf,len,got) && !strcmp(sha,got) &&
           analyze_program_binary(buf,len,m,&limit,s->cmd,512,&s->ncmd,cmd_hash,false,0,&poison) &&
           (!field(req,"ro_slots") || ro==limit) && make_room(c,bytes) &&
           check_os_mem_watermark(count,0,NULL,c->opt->mock);
        s->ro=limit;
        if (ok) ok=allocate_stage(c,s,count,&buf);
        free(buf);
        if (!ok) {
            if (!hw_close(&s->mem)) {
                c->poisoned=true;
                invalidate_mmu_ctx_all(c);
            }
            free(s);
            return false;
        }
        /* allocate_stage synced [0, image_bytes) TO_DEVICE, so output is already device-owned. */
        s->generation=++c->generation_seq;
        s->run_id=0;
        s->output_valid=false;
        s->output_cpu_synced=false;
        s->output_needs_dev_sync=false;
        s->output_cpu_contiguous=false;
        s->output_cpu_lo=0;
        s->output_cpu_hi=0;
        s->next=c->stages;
        c->stages=s;
        c->loads++;
        c->used+=bytes;
        c->upload+=len;
        if (c->used>c->peak) c->peak=c->used;
    }
    s->touch=++c->clock;
    if (out) fprintf(out,"{\"ok\":true,\"stage_id\":\"%s\",\"already_loaded\":%s,"
        "\"slots\":%u,\"image_bytes\":%" PRIu64 ",\"sha256\":\"%s\",\"load_ms\":%.4f}",
        id,JSON_BOOL(hit),s->mem.slots.count,s->meta.image_bytes,sha,now_ms()-start);
    return true;
}

/* A plan or resident request may consume a slice of an earlier stage's live output
 * via `from_stage` or `copy_from_stage` directly inside C11 mapped DMA buffers (zero
 * disk temp files, zero heap round-trip). Files and stage-to-stage edges share exact
 * bounds, allowlist, overlap, and command-span validation. */
static bool apply_patches(cache_t *c,stage_t *s,const object_t *j) {
    if (!field(j,"patches")) return true;
    const char *a=array_field(j,"patches");
    if (!a) return false;
    u64_span_t spans[MAX_INPUT_ALLOWLIST];
    uint8_t *data[MAX_INPUT_ALLOWLIST]={0};
    stage_t *src_stages[MAX_INPUT_ALLOWLIST]={0};
    uint64_t src_vas[MAX_INPUT_ALLOWLIST]={0};
    bool ok=false;
    uint32_t cnt=0;
    while (*a!=']') {
        object_t item;
        uint64_t off,n;
        if (cnt>=MAX_INPUT_ALLOWLIST || !array_next(&a,&item) ||
            !number(&item,"offset",UINT64_MAX,s->meta.image_bytes,&off) ||
            !number(&item,"bytes",0,s->meta.image_bytes-off,&n) || !n ||
            span_intersects_any(off,off+n,s->cmd,s->ncmd) ||
            span_intersects_any(off,off+n,spans,cnt)) goto done;
        /* CPU patch destinations are strictly bounded by task.json's SHA-256-verified
         * allowed_inputs (never weights or command/table spans). Note s->ro (Seg-MMU
         * min_writable_slot) is the PL AXI write-protection boundary: inputs read by PL
         * legitimately reside in RO slots below min_writable_slot while written by PS CPU. */
        bool allowed=false;
        for (uint32_t i=0;i<s->meta.num_allowed_inputs;i++) {
            input_span_t x=s->meta.allowed_inputs[i];
            if (x.addr<=off && n<=x.bytes && off-x.addr<=x.bytes-n) allowed=true;
        }
        if (!allowed) goto done;
        spans[cnt]=(u64_span_t){off,off+n};
        bool has_from=field(&item,"from_stage")!=NULL;
        bool has_copy=field(&item,"copy_from_stage")!=NULL;
        if (has_from && has_copy) goto done;
        if (has_from || has_copy) {
            const char *skey=has_from ? "from_stage" : "copy_from_stage";
            char id[RES_ID];
            bool has_fo=field(&item,"from_offset")!=NULL;
            bool has_so=field(&item,"src_offset")!=NULL;
            bool has_fr=field(&item,"from_run")!=NULL;
            bool has_sr=field(&item,"src_run")!=NULL;
            if (field(&item,"path") || (has_fo && has_so) || (has_fr && has_sr) ||
                !string_field(&item,skey,id,sizeof id)) goto done;
            stage_t *src=lookup(c,id);
            uint64_t at=0, want_run=0;
            const char *okey=has_so ? "src_offset" : "from_offset";
            const char *rkey=has_sr ? "src_run" : "from_run";
            if (!src || !src->output_valid || !src->runs ||
                !number(&item,okey,0,src->meta.output_bytes,&at) ||
                n>src->meta.output_bytes-at) goto done;
            if (has_fr || has_sr) {
                if (!number(&item,rkey,0,UINT64_MAX,&want_run) || want_run==0 || want_run!=src->run_id)
                    goto done;
            }
            src_stages[cnt]=src;
            src_vas[cnt]=src->meta.output_off+at;
        } else {
            char path[PATH_MAX];
            size_t got=0;
            if (field(&item,"from_offset") || field(&item,"src_offset") ||
                field(&item,"from_run") || field(&item,"src_run") ||
                !path_field(c,&item,"path",path) ||
                !read_entire_file_bounded(path,n,&data[cnt],&got) || got!=n) goto done;
        }
        cnt++;
    }
    /* Snapshot any self-copy whose source intersects another destination span in this batch. */
    for (uint32_t i=0;i<cnt;i++) {
        stage_t *src=src_stages[i];
        if (src==s) {
            uint64_t sva=src_vas[i], n=spans[i].end-spans[i].start;
            if (span_intersects_any(sva,sva+n,spans,cnt)) {
                if (!stage_output_slice_synced(src,sva,sva+n)) {
                    if (!sync_range(c,&src->mem,sva,n,OPENNPU_SYNC_TO_CPU)) {
                        c->poisoned=true;
                        invalidate_mmu_ctx_all(c);
                        goto done;
                    }
                    mark_output_cpu_range(src,sva,sva+n);
                }
                data[i]=malloc(n);
                if (!data[i] || !read_arena_range(&src->mem,sva,data[i],n)) goto done;
            }
        }
    }
    /* Do not leave a half-patched stage usable after a failed sync. */
    for (uint32_t i=0;i<cnt;i++) {
        uint64_t off=spans[i].start,n=spans[i].end-off;
        stage_t *src=src_stages[i];
        if (src && !data[i]) {
            uint64_t sva=src_vas[i];
            if (!stage_output_slice_synced(src,sva,sva+n)) {
                if (!sync_range(c,&src->mem,sva,n,OPENNPU_SYNC_TO_CPU)) {
                    c->poisoned=true;
                    invalidate_mmu_ctx_all(c);
                    goto done;
                }
                mark_output_cpu_range(src,sva,sva+n);
            }
            if (!sync_range(c,&s->mem,off,n,OPENNPU_SYNC_TO_CPU) ||
                !copy_arena_range(&s->mem,off,&src->mem,sva,n) ||
                !sync_range(c,&s->mem,off,n,OPENNPU_SYNC_TO_DEVICE)) {
                c->poisoned=true;
                invalidate_mmu_ctx_all(c);
                goto done;
            }
            c->stage_copies++;
            c->stage_copy_bytes+=n;
        } else {
            /* Initial upload and each earlier dispatch leave inputs owned by
             * the device. Reclaim the whole patch (including split slots) before
             * touching it and publish the same range before DMA_BEGIN. */
            if (!sync_range(c,&s->mem,off,n,OPENNPU_SYNC_TO_CPU) ||
                !write_arena_range(&s->mem,off,data[i],n) ||
                !sync_range(c,&s->mem,off,n,OPENNPU_SYNC_TO_DEVICE)) {
                c->poisoned=true;
                invalidate_mmu_ctx_all(c);
                goto done;
            }
            if (src) {
                c->stage_copies++;
                c->stage_copy_bytes+=n;
            }
        }
        c->dirty+=n;
    }
    ok=true;
done:
    for (uint32_t i=0;i<MAX_INPUT_ALLOWLIST;i++) free(data[i]);
    return ok;
}

static bool run_stage(cache_t *c,const object_t *req,FILE *out,bool default_hash_output) {
    double start=now_ms();
    char id[RES_ID],path[PATH_MAX]="";
    if (!stage_name(req,id)) return false;
    stage_t *s=lookup(c,id);
    if (!s) return false;
    const task_meta_t *m=&s->meta;
    uint64_t tag, timeout_ms;
    bool power,send_inline,hash_output;
    clear_last_err(c);
    if (resident_stop_requested ||
        !number(req,"tag",m->task_tag,UINT16_MAX,&tag) ||
        !number(req,"timeout_ms",30000,300000,&timeout_ms) || !timeout_ms ||
        !boolean(req,"power",!c->opt->no_power,&power) ||
        !boolean(req,"inline",false,&send_inline) ||
        !boolean(req,"hash_output",default_hash_output,&hash_output) ||
        (send_inline && m->output_bytes>RES_MAX_LINE) ||
        (field(req,"output_path") && !path_field(c,req,"output_path",path))) {
        record_dispatch_err(c,s->id,"invalid run_stage request parameters",-1,NULL);
        return false;
    }
    int idle_rc=opennpu_hal_check_clean_idle(&c->board.hal);
    if (idle_rc) {
        opennpu_hal_result_t snap={0};
        snap.status=c->board.hal.reg_read(c->board.hal.user,OPENNPU_CORE_REG_STATUS);
        snap.first_err_diag=c->board.hal.reg_read(c->board.hal.user,OPENNPU_CORE_REG_FIRST_ERR_DIAG);
        snap.mmu_status=c->board.hal.reg_read(c->board.hal.user,OPENNPU_MMU_REG_STATUS);
        if (snap.mmu_status & OPENNPU_MMU_STAT_FAULT) {
            snap.mmu_fault_status=snap.mmu_status;
            snap.mmu_fault_va=c->board.hal.reg_read(c->board.hal.user,OPENNPU_MMU_REG_FAULT_VA);
        }
        /* Derive quiescence from live CSRs (BUSY/DONE/FATAL/REJECTED/ACK_PEND or
         * MMU FAULT/INFLIGHT/uninitialized means hardware is NOT quiescent). */
        snap.quiescent=!c->board.hal.quarantined &&
                       !(snap.status & 0x1FU) &&
                       ((snap.mmu_status & 0x407U) == OPENNPU_MMU_STAT_INIT_DONE);
        record_dispatch_err(c,s->id,"hardware not clean idle before dispatch",idle_rc,&snap);
        return false;
    }
    if (!apply_patches(c,s,req)) {
        record_dispatch_err(c,s->id,"input patch validation or DMA sync failed",-1,NULL);
        return false;
    }

    /* ARM64 Cortex-A53 non-coherent DMA safety: return the output span to device
     * ownership ONLY when CPU previously synced/touched it (skips redundant TO_DEVICE
     * on first dispatch after load_stage and after deferred-sync intermediate steps).
     * Do this before arming the persistent quarantine marker (no DMA lease exists yet). */
    if (s->output_needs_dev_sync) {
        uint64_t lo=s->output_cpu_lo, hi=s->output_cpu_hi;
        if (hi>lo && !sync_range(c,&s->mem,lo,hi-lo,OPENNPU_SYNC_TO_DEVICE))
            return false;
        s->output_needs_dev_sync=false;
        s->output_cpu_synced=false;
        s->output_cpu_contiguous=false;
        s->output_cpu_lo=0;
        s->output_cpu_hi=0;
    } else {
        c->skipped_pre_output_syncs++;
    }

    /* Reflect actual hardware MMU state before selecting context: an external PL reset
     * drops MMU_CTRL[0] and clears all 4 HW banks, so invalidate all 4 software slots. */
    sync_mmu_cache_with_hw(c);
    int ctx_kind=2;
    uint32_t chosen_ctx=select_mmu_ctx(c,s,&ctx_kind);
    c->board.mem_fd=s->mem.mem_fd;
    if (opennpu_hal_program_mmu_ctx(&c->board.hal,&s->mem.slots,chosen_ctx,c->opt->pa_w,true)) {
        c->board.mem_fd=-1;
        invalidate_mmu_ctx_all(c);
        return false;
    }
    c->board.mem_fd=-1;
    c->mmu_ctx[chosen_ctx].valid=true;
    strcpy(c->mmu_ctx[chosen_ctx].stage_id,s->id);
    c->mmu_ctx[chosen_ctx].generation=s->generation;
    c->mmu_ctx[chosen_ctx].lru_tick=++c->clock;
    c->active_mmu_ctx=chosen_ctx;
    c->active_mmu_valid=true;
    if (ctx_kind==0) c->mmu_ctx_hits++;
    else if (ctx_kind==1) c->mmu_ctx_switches++;
    else c->mmu_ctx_reprograms++;

    if (!c->opt->mock && !quarantine_marker_arm(NULL,s->image,c->boot_id)) return false;

    sigset_t dispatch_signals, old_signals;
    sigemptyset(&dispatch_signals);
    sigaddset(&dispatch_signals,SIGINT);
    sigaddset(&dispatch_signals,SIGTERM);
    sigaddset(&dispatch_signals,SIGHUP);
    sigaddset(&dispatch_signals,SIGQUIT);
    if (sigprocmask(SIG_BLOCK,&dispatch_signals,&old_signals)) {
        c->board.mem_fd=-1;
        if (!c->opt->mock && !quarantine_marker_clear(NULL)) {
            c->poisoned=true;
            invalidate_mmu_ctx_all(c);
        }
        return false;
    }
    sigset_t pending;
    bool cancelled=resident_stop_requested || sigpending(&pending)!=0 ||
                   sigismember(&pending,SIGINT) || sigismember(&pending,SIGTERM) ||
                   sigismember(&pending,SIGHUP) || sigismember(&pending,SIGQUIT);
    if (cancelled) {
        (void)sigprocmask(SIG_SETMASK,&old_signals,NULL);
        if (!c->opt->mock && !quarantine_marker_clear(NULL)) {
            c->poisoned=true;
            invalidate_mmu_ctx_all(c);
        }
        return false;
    }
    /* Create the optional sampler only after blocking termination signals so
     * its thread inherits the same mask. Otherwise process-directed TERM may
     * land on the sampler and bypass this worker's cooperative drain. */
    opennpu_pwr_ctx_t *sampler=NULL;
    opennpu_pwr_config_t cfg={.sysfs_root=c->opt->ina226_root,.sample_interval_us=2000U,
                           .allow_empty_rails=true};
    bool measuring=power && !c->opt->mock && opennpu_pwr_create(&cfg,&sampler)==OPENNPU_PWR_OK &&
                   sampler && opennpu_pwr_start(sampler)==OPENNPU_PWR_OK;
    opennpu_hal_task_t task={.table_addr=(uint32_t)m->table_off,.page_count=(uint32_t)m->pages,
                          .tag=(uint32_t)tag,.timeout_ms=(uint32_t)timeout_ms};
    opennpu_hal_result_t r={0};
    c->board.mem_fd=s->mem.mem_fd;
    int rc=opennpu_hal_dispatch_once(&c->board.hal,&task,&r);
    c->board.mem_fd=-1;
    s->mem.dma_quiescent=r.quiescent;
    opennpu_pwr_result_t pr={0};
    bool measured=measuring && opennpu_pwr_stop(sampler,&pr)==OPENNPU_PWR_OK;
    if (sampler) (void)opennpu_pwr_close(sampler);
    int restore_signals=sigprocmask(SIG_SETMASK,&old_signals,NULL);
    if (restore_signals) {
        if (!r.quiescent || c->board.hal.quarantined ||
            (!c->opt->mock && !quarantine_marker_clear(NULL))) {
            c->poisoned=true;
            invalidate_mmu_ctx_all(c);
        }
        return false;
    }
    if (!measured || !isfinite(pr.avg_mw) || !isfinite(pr.energy_mj) || !isfinite(pr.covered_s))
        memset(&pr,0,sizeof pr);
    bool qualified=!c->opt->mock && measured && !pr.degraded && pr.rail_count==18 && pr.sample_count>=2 &&
                   !pr.failed_reads && pr.covered_s>0 && pr.avg_mw>0 && pr.energy_mj>0;
    if (!r.quiescent || c->board.hal.quarantined ||
        (!c->opt->mock && !quarantine_marker_clear(NULL))) {
        c->poisoned=true;
        invalidate_mmu_ctx_all(c);
        record_dispatch_err(c,s->id,
                            r.timed_out ? "hardware task timeout; DMA quarantined"
                                        : "non-quiescent hardware fault; DMA quarantined",
                            rc ? rc : -2,&r);
        return false;
    }
    s->output_valid=false;
    s->runs=0;
    if (rc || UINT64_MAX-c->cycles<r.cycles || r.done_tag!=tag || r.done_status || r.first_err_diag || r.mmu_fault_status) {
        fprintf(stderr,"dispatch %s rc=%d status=%08x diag=%08x fault=%08x\n",
                s->id,rc,r.status,r.first_err_diag,r.mmu_fault_status);
        record_dispatch_err(c,s->id,
                            r.mmu_fault_status ? "seg-mmu fault (drained)"
                                               : "hardware task returned error CSR status (drained cleanly)",
                            rc ? rc : -10,&r);
        return false;
    }
    if (s->mem.mock) memset(s->mem.m_arena+m->output_off,0,m->output_bytes);
    s->output_cpu_synced=false;
    s->output_needs_dev_sync=false;
    s->output_cpu_contiguous=false;
    s->output_cpu_lo=0;
    s->output_cpu_hi=0;

    char sha[65]="";
    bool need_cpu=hash_output || *path || send_inline;
    if (need_cpu) {
        if (!sync_range(c,&s->mem,m->output_off,m->output_bytes,OPENNPU_SYNC_TO_CPU)) {
            c->poisoned=true;
            invalidate_mmu_ctx_all(c);
            record_dispatch_err(c,s->id,"output DMA TO_CPU sync failed; worker quarantined",-2,NULL);
            return false;
        }
        s->output_cpu_synced=true;
        mark_output_cpu_range(s,m->output_off,m->output_off+m->output_bytes);
        c->download+=m->output_bytes;
        if (hash_output) {
            if (!hash_arena_range(&s->mem,m->output_off,m->output_bytes,sha)) return false;
        } else {
            c->skipped_output_hashes++;
        }
        if (*path && !save_arena_range(path,&s->mem,m->output_off,m->output_bytes,c->planned))
            return false;
    } else {
        c->skipped_output_hashes++;
        c->deferred_output_syncs++;
    }
    s->touch=++c->clock;
    s->runs++;
    s->run_id=++c->run_seq;
    s->output_valid=true;
    c->runs++;
    c->cycles+=r.cycles;
    char watts[32]="null", energy[32]="null";
    if (qualified) {
        snprintf(watts,sizeof watts,"%.12g",pr.avg_mw/1000);
        snprintf(energy,sizeof energy,"%.12g",pr.energy_mj);
    }
    fprintf(out,"{\"ok\":true,\"stage_id\":\"%s\",\"run_id\":%" PRIu64 ",\"mock\":%s,\"n_ports\":%u,\"n_ctx\":4,"
        "\"ctx_id\":%u,\"pa_w\":%u,\"quiescent\":true,\"done_tag\":%u,\"cycles\":%" PRIu64 ","
        "\"fetch_bytes\":%" PRIu64 ",\"done_status\":\"0x%08x\",\"first_err_diag\":\"0x%08x\","
        "\"mmu_fault_status\":\"0x%08x\",\"output_sha256\":",
        s->id,s->run_id,JSON_BOOL(c->opt->mock),c->opt->expected_ports,chosen_ctx,c->opt->pa_w,r.done_tag,
        r.cycles,r.fetch_bytes,r.done_status,r.first_err_diag,r.mmu_fault_status);
    if (hash_output) fprintf(out,"\"%s\"",sha);
    else fputs("null",out);
    fprintf(out,",\"output_bytes\":%" PRIu64 ","
        "\"hw_ms\":%.6f,\"dispatch_wall_ms\":%.6f,\"power_w\":%s,\"energy_mj\":%s,"
        "\"power_qualified\":%s,\"power_degraded\":%s,\"power_sample_count\":%" PRIu64 ","
        "\"power_missing_samples\":%" PRIu64 ",\"power_duration_s\":%.6f,\"power_rail_count\":%zu",
        m->output_bytes,r.cycles/(c->mhz*1000.0),now_ms()-start,watts,energy,
        JSON_BOOL(qualified),JSON_BOOL(!qualified),(uint64_t)pr.sample_count,
        (uint64_t)pr.failed_reads,pr.covered_s,(size_t)pr.rail_count);
    if (send_inline) {
        fputs(",\"output_hex\":\"",out);
        if (!write_arena_hex(out,&s->mem,m->output_off,m->output_bytes)) return false;
        fputc('"',out);
    }
    fputc('}',out);
    return !ferror(out);
}

static void stats(cache_t *c,FILE *out) {
    fprintf(out,"{\"ok\":true,\"hits\":%" PRIu64 ",\"misses\":%" PRIu64
            ",\"loads\":%" PRIu64 ",\"evictions\":%" PRIu64 ",\"dispatches\":%" PRIu64
            ",\"total_cycles\":%" PRIu64 ",\"resident_bytes\":%" PRIu64
            ",\"peak_resident_bytes\":%" PRIu64 ",\"upload_bytes\":%" PRIu64
            ",\"dirty_bytes\":%" PRIu64 ",\"download_bytes\":%" PRIu64
            ",\"unload_all_count\":%" PRIu64 ",\"sync_to_device_calls\":%" PRIu64
            ",\"sync_to_cpu_calls\":%" PRIu64
            ",\"mmu_ctx_hits\":%" PRIu64 ",\"mmu_ctx_switches\":%" PRIu64
            ",\"mmu_ctx_reprograms\":%" PRIu64 ",\"stage_copies\":%" PRIu64
            ",\"stage_copy_bytes\":%" PRIu64 ",\"skipped_output_hashes\":%" PRIu64
            ",\"skipped_pre_output_syncs\":%" PRIu64 ",\"deferred_output_syncs\":%" PRIu64
            ",\"quarantined\":%s}",
            c->hits,c->misses,c->loads,c->evictions,c->runs,c->cycles,c->used,c->peak,
            c->upload,c->dirty,c->download,c->unloads,c->sync_to_device,c->sync_to_cpu,
            c->mmu_ctx_hits,c->mmu_ctx_switches,c->mmu_ctx_reprograms,
            c->stage_copies,c->stage_copy_bytes,c->skipped_output_hashes,
            c->skipped_pre_output_syncs,c->deferred_output_syncs,
            JSON_BOOL(c->poisoned));
}

/* Explicit Fail-Soft recovery for sticky FIRST_ERR_DIAG (0x098) after a quiescent
 * task-level CORE_STATUS fault (STATUS==0, MMU_STATUS==0x400, !quarantined). Dispatches
 * ONE pre-verified clean smoke stage to clear the hardware sticky latches back to zero. */
static bool recover_sticky_diag_stage(cache_t *c,const object_t *req,FILE *out) {
    char id[RES_ID];
    uint64_t timeout_ms=30000;
    clear_last_err(c);
    if (resident_stop_requested || !stage_name(req,id) ||
        !number(req,"timeout_ms",30000,300000,&timeout_ms) || !timeout_ms) {
        record_dispatch_err(c,"","invalid recover_sticky_diag request",-1,NULL);
        return false;
    }
    stage_t *s=lookup(c,id);
    if (!s) {
        record_dispatch_err(c,id,"clean smoke stage not loaded for sticky-diag recovery",-1,NULL);
        return false;
    }
    if (s->pinned) {
        record_dispatch_err(c,s->id,"refused using pinned live producer stage as sticky-diag smoke",-1,NULL);
        return false;
    }
    /* Retire any prior producer output/run_id BEFORE recovery dispatch so no stale
     * StageRef/src_run can ever consume a recovery-overwritten output buffer. */
    s->output_valid=false;
    s->runs=0;
    s->run_id=0;
    uint32_t pre_diag=0U, pre_done=0U, pre_tag=0U;
    int arm_rc=opennpu_hal_arm_sticky_diag_recovery_from_csr(&c->board.hal,&pre_diag,&pre_done,&pre_tag);
    if (arm_rc!=0) {
        opennpu_hal_result_t snap={0};
        snap.status=c->board.hal.reg_read(c->board.hal.user,OPENNPU_CORE_REG_STATUS);
        snap.first_err_diag=c->board.hal.reg_read(c->board.hal.user,OPENNPU_CORE_REG_FIRST_ERR_DIAG);
        snap.mmu_status=c->board.hal.reg_read(c->board.hal.user,OPENNPU_MMU_REG_STATUS);
        if (snap.mmu_status & OPENNPU_MMU_STAT_FAULT) {
            snap.mmu_fault_status=snap.mmu_status;
            snap.mmu_fault_va=c->board.hal.reg_read(c->board.hal.user,OPENNPU_MMU_REG_FAULT_VA);
        }
        snap.quiescent=!c->board.hal.quarantined && !(snap.status & 0x1FU) &&
                       ((snap.mmu_status & 0x407U) == OPENNPU_MMU_STAT_INIT_DONE);
        record_dispatch_err(c,s->id,"refused sticky-diag recovery on non-idle or faulted hardware",arm_rc,&snap);
        return false;
    }
    if (s->output_needs_dev_sync) {
        uint64_t lo=s->output_cpu_lo, hi=s->output_cpu_hi;
        if (hi>lo && !sync_range(c,&s->mem,lo,hi-lo,OPENNPU_SYNC_TO_DEVICE)) return false;
        s->output_needs_dev_sync=false;
        s->output_cpu_synced=false;
        s->output_cpu_contiguous=false;
        s->output_cpu_lo=0;
        s->output_cpu_hi=0;
    }
    /* Reflect actual hardware MMU state before selecting context: an external PL reset
     * drops MMU_CTRL[0] and clears all 4 HW banks, so invalidate all 4 software slots. */
    if (c->active_mmu_valid && !(c->board.hal.reg_read(c->board.hal.user,OPENNPU_MMU_REG_CTRL) & 1U))
        invalidate_mmu_ctx_all(c);
    sync_mmu_cache_with_hw(c);
    int ctx_kind=2;
    uint32_t chosen_ctx=select_mmu_ctx(c,s,&ctx_kind);
    c->board.mem_fd=s->mem.mem_fd;
    if (opennpu_hal_program_mmu_ctx(&c->board.hal,&s->mem.slots,chosen_ctx,c->opt->pa_w,true)) {
        c->board.mem_fd=-1;
        invalidate_mmu_ctx_all(c);
        record_dispatch_err(c,s->id,"seg-mmu programming failed during sticky-diag recovery",-2,NULL);
        return false;
    }
    c->board.mem_fd=-1;
    c->mmu_ctx[chosen_ctx].valid=true;
    strcpy(c->mmu_ctx[chosen_ctx].stage_id,s->id);
    c->mmu_ctx[chosen_ctx].generation=s->generation;
    c->mmu_ctx[chosen_ctx].lru_tick=++c->clock;
    c->active_mmu_ctx=chosen_ctx;
    c->active_mmu_valid=true;
    if (!c->opt->mock && !quarantine_marker_arm(NULL,s->image,c->boot_id)) return false;
    if (c->opt->mock) {
        /* Recovery runs a known-clean smoke task, clearing prior fault injection. */
        c->board.mock_hw.inject_done=0U;
        c->board.mock_hw.inject_diag=0U;
    }
    sigset_t dispatch_signals, old_signals;
    sigemptyset(&dispatch_signals);
    sigaddset(&dispatch_signals,SIGINT);
    sigaddset(&dispatch_signals,SIGTERM);
    sigaddset(&dispatch_signals,SIGHUP);
    sigaddset(&dispatch_signals,SIGQUIT);
    if (sigprocmask(SIG_BLOCK,&dispatch_signals,&old_signals)) {
        if (!c->opt->mock && !quarantine_marker_clear(NULL)) {
            c->poisoned=true;
            invalidate_mmu_ctx_all(c);
        }
        return false;
    }
    const task_meta_t *m=&s->meta;
    opennpu_hal_task_t task={.table_addr=(uint32_t)m->table_off,.page_count=(uint32_t)m->pages,
                             .tag=(uint32_t)(m->task_tag & 0xFFFFU),.timeout_ms=(uint32_t)timeout_ms};
    opennpu_hal_result_t r={0};
    c->board.mem_fd=s->mem.mem_fd;
    int rc=opennpu_hal_dispatch_once(&c->board.hal,&task,&r);
    c->board.mem_fd=-1;
    s->mem.dma_quiescent=r.quiescent;
    int restore_signals=sigprocmask(SIG_SETMASK,&old_signals,NULL);
    if (restore_signals || !r.quiescent || c->board.hal.quarantined ||
        (!c->opt->mock && !quarantine_marker_clear(NULL))) {
        c->poisoned=true;
        invalidate_mmu_ctx_all(c);
        record_dispatch_err(c,s->id,"sticky-diag recovery did not reach quiescent idle",rc ? rc : -2,&r);
        return false;
    }
    if (rc || r.done_status || r.first_err_diag || r.mmu_fault_status ||
        opennpu_hal_check_clean_idle(&c->board.hal)!=0) {
        record_dispatch_err(c,s->id,"clean smoke task failed to clear sticky FIRST_ERR_DIAG",rc ? rc : -10,&r);
        return false;
    }
    s->output_cpu_synced=false;
    s->output_needs_dev_sync=false;
    s->output_cpu_contiguous=false;
    s->output_cpu_lo=0;
    s->output_cpu_hi=0;
    s->touch=++c->clock;
    fprintf(out,"{\"ok\":true,\"stage_id\":\"%s\",\"recovered\":true,"
            "\"pre_diag\":\"0x%08x\",\"pre_done_status\":\"0x%08x\",\"pre_done_tag\":%u,"
            "\"post_diag\":\"0x00000000\",\"post_done_status\":\"0x00000000\","
            "\"cycles\":%" PRIu64 ",\"quiescent\":true}",
            s->id,pre_diag,pre_done,pre_tag,r.cycles);
    return !ferror(out);
}

static bool command(cache_t *c,const char *line) {
    object_t req;
    char op[32],id[RES_ID];
    if (!document(line,&req) || !string_field(&req,"cmd",op,sizeof op)) return false;
    if (!strcmp(op,"stats")) { stats(c,stdout); return true; }
    if (!strcmp(op,"quit")) c->stopped=true;
    if (c->poisoned) return false;
    if (!strcmp(op,"load_stage")) return load_stage(c,&req,stdout);
    if (!strcmp(op,"run_stage")) return run_stage(c,&req,stdout,true);
    if (!strcmp(op,"recover_sticky_diag")) return recover_sticky_diag_stage(c,&req,stdout);
    if (!strcmp(op,"unload_stage")) {
        if (!stage_name(&req,id) || !release_stage(c,lookup(c,id))) return false;
    } else if (c->stopped || !strcmp(op,"unload_all")) {
        if (!unload_all(c)) return false;
        c->unloads++;
    } else return false;
    fputs("{\"ok\":true}",stdout);
    return true;
}

static bool serve(cache_t *c) {
    char *line=malloc(RES_MAX_LINE+1);
    if (!line) return false;
    while (!c->stopped && !resident_stop_requested) {
        size_t n=0;
        bool bad=false;
        int ch;
        while ((ch=fgetc(stdin))!=EOF && ch!='\n') {
            if (!ch || n==RES_MAX_LINE) bad=true;
            else line[n++]=(char)ch;
        }
        if (resident_stop_requested) {
            clearerr(stdin);
            break;
        }
        if (ch==EOF && !n && !bad) break;
        line[n]=0;
        clear_last_err(c);
        if (bad || !command(c,line)) {
            fputs("{\"ok\":false,",stdout);
            write_err_fields(c,stdout);
            fputc('}',stdout);
        }
        fputc('\n',stdout);
        if (fflush(stdout)) break;
    }
    free(line);
    return !ferror(stdin) && !ferror(stdout) && !c->poisoned;
}

/* Native schema: stages[] are load_stage bodies. Repeat steps[] in order,
 * resolving all relative files against the plan, never against the caller. */
static bool run_plan(cache_t *c,const char *path,FILE *out) {
    uint8_t *raw=NULL;
    size_t len=0;
    if (!read_entire_file_bounded(path,RES_MAX_PLAN,&raw,&len)) return false;
    char *text=malloc(len+1);
    if (!text) { free(raw); return false; }
    memcpy(text,raw,len);
    text[len]=0;
    free(raw);
    bool ok=false;
    object_t plan;
    uint64_t loops;
    bool has_plan_hash=false, plan_hash=false;
    const char *slash=strrchr(path,'/');
    if (slash) {
        size_t size=(size_t)(slash-path)+1;
        if (size>=sizeof c->base) goto done;
        memcpy(c->base,path,size);
        c->base[size]=0;
    }
    if (strlen(text)!=len || !document(text,&plan) ||
        !number(&plan,"repeat",1,RES_MAX_RUNS,&loops) || !loops) goto done;
    if (field(&plan,"hash_outputs")) {
        if (!boolean(&plan,"hash_outputs",false,&plan_hash)) goto done;
        has_plan_hash=true;
    }
    const char *stages=array_field(&plan,"stages"), *steps=array_field(&plan,"steps");
    if (!stages || !steps || *stages==']' || *steps==']') goto done;
    while (*stages!=']') {
        object_t stage;
        if (!array_next(&stages,&stage) || !load_stage(c,&stage,NULL)) goto done;
    }
    fprintf(out,"{\"mode\":\"run-chain\",\"mock\":%s,\"freq_mhz\":%.6f,\"steps\":[",
            JSON_BOOL(c->opt->mock),c->mhz);
    for (uint64_t i=0;i<loops;i++) {
        const char *at=steps;
        while (*at!=']') {
            object_t step;
            uint64_t repeat;
            if (!array_next(&at,&step) ||
                !number(&step,"repeat",1,RES_MAX_RUNS-c->runs,&repeat) || !repeat) goto done;
            bool last_entry=(i+1==loops && *at==']');
            bool wants_io=(field(&step,"output_path")!=NULL || field(&step,"inline")!=NULL);
            while (repeat--) {
                bool is_final=(last_entry && repeat==0);
                bool def_hash=has_plan_hash ? plan_hash : (is_final || wants_io);
                if (c->runs) fputc(',',out);
                if (!run_stage(c,&step,out,def_hash)) goto done;
            }
        }
    }
    fputs("],\"stats\":",out);
    stats(c,out);
    fputs(",\"ok\":true}\n",out);
    ok=!ferror(out);
done:
    free(text);
    return ok;
}

static bool publish_fail_receipt(cache_t *c, const char *path) {
    if (!path) return false;
    char tmp[PATH_MAX];
    int n=snprintf(tmp,sizeof tmp,"%s.part.XXXXXX",path);
    if (n<0 || (size_t)n>=sizeof tmp) {
        unlink_stale_receipt(path);
        fprintf(stderr,"ERROR: failed formatting FAIL receipt temp path for %s\n",path);
        return false;
    }
    int fd=mkstemp(tmp);
    if (fd<0) {
        unlink_stale_receipt(path);
        fprintf(stderr,"ERROR: failed creating FAIL receipt temp file for %s\n",path);
        return false;
    }
    FILE *out=fdopen(fd,"w");
    if (!out) {
        close(fd);
        unlink(tmp);
        unlink_stale_receipt(path);
        fprintf(stderr,"ERROR: failed opening FAIL receipt stream for %s\n",path);
        return false;
    }
    fprintf(out,"{\"mode\":\"run-chain\",\"mock\":%s,\"freq_mhz\":%.6f,\"ok\":false,\"passed\":false,",
            JSON_BOOL(c->opt->mock),c->mhz);
    write_err_fields(c,out);
    fputs(",\"stats\":",out);
    stats(c,out);
    fputs("}\n",out);
    bool ok = !ferror(out) && (fflush(out) == 0) && (fsync(fd) == 0);
    if (fclose(out) != 0) ok = false;
    if (!ok || rename(tmp, path) != 0) {
        unlink(tmp);
        unlink_stale_receipt(path);
        fprintf(stderr,"ERROR: failed publishing FAIL receipt %s\n",path);
        return false;
    }
    if (!fsync_parent_dir(path)) {
        fprintf(stderr,"WARNING: fsync_parent_dir failed on FAIL receipt %s\n",path);
        return false;
    }
    return true;
}

static bool plan_receipt(cache_t *c,const char *plan,const char *path) {
    char tmp[PATH_MAX];
    int n=snprintf(tmp,sizeof tmp,"%s.part.XXXXXX",path);
    if (n<0 || (size_t)n>=sizeof tmp) return false;
    int fd=mkstemp(tmp);
    if (fd<0) return false;
    FILE *out=fdopen(fd,"w");
    if (!out) { close(fd); unlink(tmp); return false; }
    bool ran=run_plan(c,plan,out);
    bool unloaded=unload_all(c);
    bool ok=ran && unloaded;
    if (!ok) {
        /* Emit a clean structured FAIL receipt so batch harnesses can skip-on-fail safely.
         * Publish via rename ONLY if seek, truncate, write, flush, fsync, and close succeed. */
        bool fail_ok = (fseek(out, 0, SEEK_SET) == 0) && (ftruncate(fd, 0) == 0);
        if (fail_ok) {
            clearerr(out);
            fprintf(out,"{\"mode\":\"run-chain\",\"mock\":%s,\"freq_mhz\":%.6f,\"ok\":false,\"passed\":false,",
                    JSON_BOOL(c->opt->mock),c->mhz);
            write_err_fields(c,out);
            fputs(",\"stats\":",out);
            stats(c,out);
            fputs("}\n",out);
            fail_ok = !ferror(out) && (fflush(out) == 0) && (fsync(fd) == 0);
        }
        if (fclose(out) != 0) fail_ok = false;
        if (!fail_ok || rename(tmp,path) != 0) {
            unlink(tmp);
            unlink_stale_receipt(path);
            fprintf(stderr,"ERROR: failed publishing plan FAIL receipt %s\n",path);
        } else if (!fsync_parent_dir(path)) {
            fprintf(stderr,"WARNING: fsync_parent_dir failed on FAIL receipt %s\n",path);
        }
        return false;
    }
    ok=ok && !fflush(out) && !fsync(fd);
    if (fclose(out)) ok=false;
    if (!ok || rename(tmp,path)) { unlink(tmp); return false; }
    return fsync_parent_dir(path);
}

static int resident_cli(const run_opts_t *o,const char *plan,double mhz,uint32_t mb) {
    if (mb<16 || mb>2688 || mhz<1 || mhz>1000 || (plan && !o->json_out) ||
        o->backend!=OPENNPU_MEM_BACKEND_DRIVER || o->pa_w!=40 ||
        (o->expected_ports!=4 && o->expected_ports!=6) ||
        (!o->mock && (o->quarantine_path || o->lock_path || o->meminfo_path)) ||
        (!o->mock && (o->expected_ports!=6 || o->mock_inject_done_status ||
         o->mock_inject_err_diag || o->mock_inject_mmu_status || o->mock_inject_core_status)))
        return 2;
    cache_t *c=calloc(1,sizeof *c);
    if (!c) return 1;
    c->opt=o;
    c->lock=-1;
    c->planned=plan!=NULL;
    c->mhz=mhz;
    c->budget=(uint64_t)mb<<20;
    resident_stop_requested=0;
    struct sigaction action, old_int, old_term, old_hup, ignore_pipe, old_pipe;
    memset(&action,0,sizeof action);
    action.sa_handler=resident_request_stop;
    sigemptyset(&action.sa_mask);
    sigaddset(&action.sa_mask,SIGQUIT);
    memset(&ignore_pipe,0,sizeof ignore_pipe);
    ignore_pipe.sa_handler=SIG_IGN;
    sigemptyset(&ignore_pipe.sa_mask);
    if (sigaction(SIGINT,&action,&old_int)) { free(c); return 1; }
    if (sigaction(SIGTERM,&action,&old_term)) {
        (void)sigaction(SIGINT,&old_int,NULL); free(c); return 1;
    }
    if (sigaction(SIGHUP,&action,&old_hup)) {
        (void)sigaction(SIGTERM,&old_term,NULL);
        (void)sigaction(SIGINT,&old_int,NULL); free(c); return 1;
    }
    struct sigaction old_quit;
    if (sigaction(SIGQUIT,&action,&old_quit)) {
        (void)sigaction(SIGHUP,&old_hup,NULL);
        (void)sigaction(SIGTERM,&old_term,NULL);
        (void)sigaction(SIGINT,&old_int,NULL); free(c); return 1;
    }
    if (sigaction(SIGPIPE,&ignore_pipe,&old_pipe)) {
        (void)sigaction(SIGQUIT,&old_quit,NULL);
        (void)sigaction(SIGHUP,&old_hup,NULL);
        (void)sigaction(SIGTERM,&old_term,NULL);
        (void)sigaction(SIGINT,&old_int,NULL); free(c); return 1;
    }
    hw_ctx_t *h=&c->board;
    h->mock=o->mock;
    h->mock_ports=o->mock_ports;
    h->backend=o->backend;
    h->dma_quiescent=true;
    h->uio_fd=h->udma_fd=h->mem_fd=-1;
    bool ok=false;
    if (!o->mock) {
        c->lock=board_lock_acquire(NULL);
        if (c->lock<0 || quarantine_marker_blocks_dispatch(NULL) ||
            !read_kernel_boot_id(false,NULL,c->boot_id)) {
            c->poisoned=true;
            record_dispatch_err(c,"","board lock or persistent DMA quarantine blocked startup",-2,NULL);
            if (plan && !publish_fail_receipt(c,o->json_out))
                fprintf(stderr,"ERROR: startup FAIL receipt durability error for %s\n",o->json_out);
            goto done;
        }
    }
    if (!hw_open_uio(h,o->uio_path) ||
        opennpu_hal_verify_identity(&h->hal,o->expected_ports,o->pa_w)) {
        c->poisoned=true;
        record_dispatch_err(c,"","UIO open or hardware identity verification failed at startup",-2,NULL);
        if (plan && !publish_fail_receipt(c,o->json_out))
            fprintf(stderr,"ERROR: startup FAIL receipt durability error for %s\n",o->json_out);
        goto done;
    }
    {
        int idle_rc=opennpu_hal_check_clean_idle(&h->hal);
        if (idle_rc) {
            opennpu_hal_result_t snap={0};
            snap.status=h->hal.reg_read(h->hal.user,OPENNPU_CORE_REG_STATUS);
            snap.first_err_diag=h->hal.reg_read(h->hal.user,OPENNPU_CORE_REG_FIRST_ERR_DIAG);
            snap.done_status=h->hal.reg_read(h->hal.user,OPENNPU_CORE_REG_DONE_STATUS);
            snap.mmu_status=h->hal.reg_read(h->hal.user,OPENNPU_MMU_REG_STATUS);
            if (snap.mmu_status & OPENNPU_MMU_STAT_FAULT) {
                snap.mmu_fault_status=snap.mmu_status;
                snap.mmu_fault_va=h->hal.reg_read(h->hal.user,OPENNPU_MMU_REG_FAULT_VA);
            }
            snap.quiescent=!h->hal.quarantined && !(snap.status & 0x1FU) &&
                           ((snap.mmu_status & 0x407U) == OPENNPU_MMU_STAT_INIT_DONE);
            record_dispatch_err(c,"","hardware not clean idle at startup",idle_rc,&snap);
            if (plan && !publish_fail_receipt(c,o->json_out))
                fprintf(stderr,"ERROR: startup FAIL receipt durability error for %s\n",o->json_out);
            goto done;
        }
    }
    if (o->mock) {
        if (getenv("OPENNPU_MOCK_SYNC_TRACE")) h->hal.trace_phase=mock_dma_trace;
        h->mock_hw.inject_done=o->mock_inject_done_status;
        h->mock_hw.inject_diag=o->mock_inject_err_diag;
        if (o->mock_inject_core_status) h->mock_hw.status=o->mock_inject_core_status;
        if (o->mock_inject_mmu_status) h->mock_hw.mmu_status=o->mock_inject_mmu_status;
    }
    ok=plan ? plan_receipt(c,plan,o->json_out) : serve(c);
done:
    /* On an uncertain dispatch leave the armed mem fd to the driver's
     * quarantine-on-release path. Never issue FREE or disarm on exit. */
    if (!unload_all(c)) {
        ok=false;
        while (c->stages) {
            stage_t *s=c->stages;
            c->stages=s->next;
            (void)hw_close(&s->mem);
            free(s);
        }
    }
    if (!hw_close(h)) ok=false;
    board_lock_release(c->lock);
    free(c);
    (void)sigaction(SIGINT,&old_int,NULL);
    (void)sigaction(SIGTERM,&old_term,NULL);
    (void)sigaction(SIGHUP,&old_hup,NULL);
    (void)sigaction(SIGQUIT,&old_quit,NULL);
    (void)sigaction(SIGPIPE,&old_pipe,NULL);
    return ok ? 0 : 1;
}
