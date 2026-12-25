#define _POSIX_C_SOURCE 200809L

#include "ggml_opennpu.h"
#include "opennpu_gguf_q4_repack.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static int g_tests_passed = 0;

static ggml_backend_t init_mock_backend(opennpu_mem_backend_t mb) {
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode         = true;
    cfg.mem_backend       = mb;
    cfg.pa_w              = OPENNPU_PA_W_ZCU102;
    cfg.enable_ina226     = false;
    cfg.ina226_hwmon_root = NULL;
    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CHECK(be != NULL);
    return be;
}

static uint8_t *load_file_exact(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    CHECK(fp != NULL);
    struct stat st;
    CHECK(fstat(fileno(fp), &st) == 0 && st.st_size >= 0);
    size_t len = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(len > 0U ? len : 1U);
    CHECK(buf != NULL);
    if (len > 0U) {
        CHECK(fread(buf, 1U, len, fp) == len);
    }
    CHECK(fclose(fp) == 0);
    *out_len = len;
    return buf;
}

static void init_tensor_2d(
    struct ggml_tensor   *t,
    enum ggml_type        type,
    int64_t               ne0,
    int64_t               ne1,
    ggml_backend_buffer_t buf,
    size_t                byte_off
) {
    memset(t, 0, sizeof(*t));
    t->type   = type;
    t->buffer = buf;
    t->ne[0]  = ne0;
    t->ne[1]  = ne1;
    t->ne[2]  = 1;
    t->ne[3]  = 1;
    int64_t blck = ggml_blck_size(type);
    size_t  tsz  = ggml_type_size(type);
    CHECK(blck > 0 && tsz > 0U && (ne0 % blck) == 0);
    t->nb[0] = tsz;
    t->nb[1] = tsz * (size_t)(ne0 / blck);
    t->nb[2] = t->nb[1] * (size_t)ne1;
    t->nb[3] = t->nb[2];
    t->op    = GGML_OP_NONE;
    if (buf) {
        uint8_t *base = (uint8_t *)ggml_backend_buffer_get_base(buf);
        CHECK(base != NULL);
        t->data = base + byte_off;
        CHECK(ggml_backend_buffer_init_tensor(buf, t) == GGML_STATUS_SUCCESS);
    }
}

typedef struct {
    double cos_sim;
    double rel_l2;
    double max_abs;
    double ref_norm;
} f32_metrics_t;

static f32_metrics_t compare_f32_strict(const float *got, const float *ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_a = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        CHECK(isfinite(got[i]) && isfinite(ref[i]));
        double g = (double)got[i];
        double r = (double)ref[i];
        double d = fabs(g - r);
        dot   += g * r;
        ng    += g * g;
        nr    += r * r;
        diff2 += d * d;
        if (d > max_a) max_a = d;
    }
    f32_metrics_t m;
    m.ref_norm = sqrt(nr);
    m.cos_sim  = (ng > 0.0 && nr > 0.0) ? (dot / (sqrt(ng) * sqrt(nr))) : 0.0;
    m.rel_l2   = (nr > 0.0) ? (sqrt(diff2) / sqrt(nr)) : INFINITY;
    m.max_abs  = max_a;
    return m;
}

static void write_str(const char *path, const char *s) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    CHECK(fwrite(s, 1U, strlen(s), fp) == strlen(s));
    CHECK(fclose(fp) == 0);
}

static void make_test_dir(char *path, size_t size) {
    const char *dir = getenv("TMPDIR");
    int n = snprintf(path, size, "%s/opennpu-XXXXXX", dir && *dir ? dir : ".");
    CHECK(n > 0 && (size_t)n < size && mkdtemp(path) != NULL);
}

static void create_mock_ina226_hwmon(const char *root) {
    char d[600], p[640];
    for (int i = 0; i < 18; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i);
        CHECK(mkdir(d, 0700) == 0);
        char nm[32];
        snprintf(nm, sizeof(nm), "ina226_u%d\n", 76 + i);
        snprintf(p, sizeof(p), "%s/name", d);         write_str(p, nm);
        snprintf(p, sizeof(p), "%s/in1_input", d);    write_str(p, "3\n");
        snprintf(p, sizeof(p), "%s/iopennpu_input", d);    write_str(p, "850\n");
        snprintf(p, sizeof(p), "%s/curr1_input", d);  write_str(p, "600\n");
        snprintf(p, sizeof(p), "%s/power1_input", d); write_str(p, (i == 0) ? "1500000\n" : "450000\n");
    }
}

static void cleanup_mock_ina226_hwmon(const char *root) {
    char d[600], p[640];
    for (int i = 0; i < 18; ++i) {
        snprintf(d, sizeof(d), "%s/hwmon%d", root, i);
        snprintf(p, sizeof(p), "%s/name", d);         (void)unlink(p);
        snprintf(p, sizeof(p), "%s/in1_input", d);    (void)unlink(p);
        snprintf(p, sizeof(p), "%s/iopennpu_input", d);    (void)unlink(p);
        snprintf(p, sizeof(p), "%s/curr1_input", d);  (void)unlink(p);
        snprintf(p, sizeof(p), "%s/power1_input", d); (void)unlink(p);
        (void)rmdir(d);
    }
    (void)rmdir(root);
}

/* =========================================================================
 * Test 1: Backend Registration, Device Discovery & Config Validation
 * ========================================================================= */
static void test_registration_and_discovery(void) {
    ggml_backend_reg_t reg = ggml_backend_opennpu_reg();
    CHECK(reg != NULL);
    CHECK(reg->api_version == GGML_BACKEND_API_VERSION);
    CHECK(strcmp(ggml_backend_reg_name(reg), "OpenNPU") == 0);
    CHECK(ggml_backend_reg_dev_count(reg) == 1U);
    CHECK(ggml_backend_reg_dev_get(reg, 1U) == NULL);

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0U);
    CHECK(dev != NULL);
    CHECK(strcmp(ggml_backend_dev_name(dev), "OpenNPU") == 0);
    CHECK(strstr(ggml_backend_dev_description(dev), "ZCU102") != NULL);
    CHECK(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL);

    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    CHECK(strcmp(props.name, "OpenNPU") == 0);
    CHECK(props.memory_total > 0U && props.memory_free == props.memory_total);
    CHECK(props.caps.mmap_support == true);
    CHECK(dev->iface.offload_op == NULL);

    ggml_backend_buffer_type_t buft   = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t w_buft = ggml_backend_opennpu_weight_buffer_type();
    CHECK(buft != NULL && w_buft != NULL);
    CHECK(ggml_backend_dev_supports_buft(dev, buft));
    CHECK(ggml_backend_dev_supports_buft(dev, w_buft));
    CHECK(!ggml_backend_dev_supports_buft(dev, NULL));
    CHECK(!ggml_backend_buft_is_host(buft));
    CHECK(ggml_backend_buft_get_alignment(buft) == 64U);

    ggml_backend_t be = init_mock_backend(OPENNPU_MEM_BACKEND_DRIVER);
    CHECK(ggml_backend_is_opennpu(be));
    CHECK(strcmp(ggml_backend_name(be), "OpenNPU") == 0);
    CHECK(ggml_backend_get_device(be) == dev);
    /* Verify dev_get_memory() tracks active allocations & restores on free */
    size_t f0 = 0U, t0 = 0U, f1 = 0U, t1 = 0U, f2 = 0U, t2 = 0U;
    ggml_backend_dev_memory(dev, &f0, &t0);
    ggml_backend_buffer_t tmp_b = ggml_backend_opennpu_alloc_buffer(
        be, 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
    );
    CHECK(tmp_b != NULL);
    ggml_backend_dev_memory(dev, &f1, &t1);
    CHECK(t1 == t0 && f1 < f0);
    ggml_backend_buffer_free(tmp_b);
    ggml_backend_dev_memory(dev, &f2, &t2);
    CHECK(f2 == f0);

    ggml_backend_synchronize(be);
    ggml_backend_free(be);

    /* Device param parsing (positive & negative) */
    ggml_backend_t be_udma = ggml_backend_dev_init(dev, "mock,backend=udmabuf,ctx=1");
    CHECK(be_udma != NULL && ggml_backend_is_opennpu(be_udma));
    ggml_backend_free(be_udma);

    ggml_backend_t be_vu13p = ggml_backend_dev_init(dev, "mock,backend=opennpu_mem,pa_w=48,ctx=3");
    CHECK(be_vu13p != NULL && ggml_backend_is_opennpu(be_vu13p));
    ggml_backend_free(be_vu13p);

    CHECK(ggml_backend_dev_init(dev, "backend=invalid") == NULL);
    CHECK(ggml_backend_dev_init(dev, "pa_w=33") == NULL);
    CHECK(ggml_backend_dev_init(dev, "ctx=4") == NULL);
    CHECK(ggml_backend_dev_init(dev, "unknown=1") == NULL);

    g_tests_passed++;
    printf("[PASS] test_registration_and_discovery\n");
}

/* =========================================================================
 * Test 2: Zero-Copy 40-bit 3-Pool Allocation, Q4_0->W4-g32 Repack & RO=1 Lock
 * ========================================================================= */
static void test_q4_0_load_repack_and_ro_lock(const char *fixtures_root) {
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode = true;
    cfg.mem_backend = OPENNPU_MEM_BACKEND_DRIVER;
    cfg.pa_w = OPENNPU_PA_W_ZCU102;
    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CHECK(be != NULL);

    /* Allocate a 2-slot (32 MiB) RO=1 weight buffer in 40-bit High DDR pool */
    size_t w_buf_sz = 20U * 1024U * 1024U; /* Spans 2 x 16 MiB slots */
    ggml_backend_buffer_t w_buf = ggml_backend_opennpu_alloc_buffer(
        be, w_buf_sz, GGML_BACKEND_BUFFER_USAGE_WEIGHTS
    );
    CHECK(w_buf != NULL);

    ggml_opennpu_buffer_info_t info;
    CHECK(ggml_backend_opennpu_buffer_get_info(w_buf, &info));
    CHECK(info.num_slots == 2U && info.ro_slots == 2U);
    CHECK(info.pa_w == 40U && info.is_weight_buffer && !info.ro_locked);
    CHECK((info.first_slot_pa & OPENNPU_SEG_MASK) == 0ULL);
    CHECK(info.first_slot_pa == 0x800000000ULL);
    CHECK(info.first_slot_pool_kind == OPENNPU_POOL_HIGH_DDR);
    CHECK((info.first_slot_mmu_entry & (1U << 31)) != 0U); /* Valid */
    CHECK((info.first_slot_mmu_entry & (1U << 30)) != 0U); /* RO=1 */

    /* Load REAL q4_0_gemv_t1 Q4_0 weights -> verify 100% bit-exact W4-g32 repack */
    char p_q4[512], p_w4[512], p_img[512];
    snprintf(p_q4,  sizeof(p_q4),  "%s/q4_0_gemv_t1/q4_0_raw.bin", fixtures_root);
    snprintf(p_w4,  sizeof(p_w4),  "%s/q4_0_gemv_t1/w4_repacked_golden.bin", fixtures_root);
    snprintf(p_img, sizeof(p_img), "%s/q4_0_gemv_t1/image.bin", fixtures_root);

    size_t q4_len = 0U, w4_gold_len = 0U, img_len = 0U;
    uint8_t *q4_raw  = load_file_exact(p_q4,  &q4_len);
    uint8_t *w4_gold = load_file_exact(p_w4,  &w4_gold_len);
    uint8_t *img_raw = load_file_exact(p_img, &img_len);
    CHECK(q4_len == 73728U && w4_gold_len == 73728U && img_len >= 263168U + 73728U);

    struct ggml_tensor t_w;
    init_tensor_2d(&t_w, GGML_TYPE_Q4_0, 512, 256, w_buf, 0U);
    CHECK(ggml_backend_buft_get_alloc_size(ggml_backend_opennpu_weight_buffer_type(), &t_w) == 73728U);

    ggml_backend_tensor_set(&t_w, q4_raw, 0U, q4_len);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_OK);

    const uint8_t *rep_ptr = NULL;
    size_t rep_bytes = 0U;
    CHECK(ggml_backend_opennpu_buffer_get_repacked_w4(w_buf, &t_w, &rep_ptr, &rep_bytes));
    CHECK(rep_bytes == w4_gold_len);
    CHECK(memcmp(rep_ptr, w4_gold, w4_gold_len) == 0);
    /* Also verify verbatim match against the compiled image.bin weight chunk! */
    CHECK(memcmp(rep_ptr, img_raw + 263168U, w4_gold_len) == 0);

    /* Verify get_tensor unpacks back to valid Q4_0 with 100% exact 4-bit nibbles */
    uint8_t *q4_back = (uint8_t *)calloc(1U, q4_len);
    CHECK(q4_back != NULL);
    ggml_backend_tensor_get(&t_w, q4_back, 0U, q4_len);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_OK);
    for (size_t blk = 0U; blk < q4_len / 18U; ++blk) {
        CHECK(memcmp(q4_back + blk * 18U + 2U, q4_raw + blk * 18U + 2U, 16U) == 0);
    }
    free(q4_back);

    /* Also load wq_q4_0_raw.bin from q4_0_decode_block_t1 at offset 128 KiB */
    char p_wq_q4[512], p_wq_w4[512];
    snprintf(p_wq_q4, sizeof(p_wq_q4), "%s/q4_0_decode_block_t1/wq_q4_0_raw.bin", fixtures_root);
    snprintf(p_wq_w4, sizeof(p_wq_w4), "%s/q4_0_decode_block_t1/wq_w4_repacked_golden.bin", fixtures_root);
    size_t wq_q4_len = 0U, wq_w4_len = 0U;
    uint8_t *wq_q4 = load_file_exact(p_wq_q4, &wq_q4_len);
    uint8_t *wq_w4 = load_file_exact(p_wq_w4, &wq_w4_len);
    CHECK(wq_q4_len == 36864U && wq_w4_len == 36864U);

    struct ggml_tensor t_wq;
    init_tensor_2d(&t_wq, GGML_TYPE_Q4_0, 256, 256, w_buf, 131072U);
    ggml_backend_tensor_set(&t_wq, wq_q4, 0U, wq_q4_len);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_OK);
    const uint8_t *wq_rep_ptr = NULL;
    size_t wq_rep_bytes = 0U;
    CHECK(ggml_backend_opennpu_buffer_get_repacked_w4(w_buf, &t_wq, &wq_rep_ptr, &wq_rep_bytes));
    CHECK(wq_rep_bytes == wq_w4_len && memcmp(wq_rep_ptr, wq_w4, wq_w4_len) == 0);

    /* Seal RO=1 lock & verify mutation rejection (set_tensor, memset_tensor, clear, reset) */
    CHECK(ggml_backend_opennpu_buffer_lock_ro(w_buf) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_buffer_get_info(w_buf, &info));
    CHECK(info.ro_locked && info.load_sync_calls >= 2U && info.decode_sync_calls == 0U);
    CHECK(info.repacked_q4_tensors == 2U);

    uint8_t poison[73728];
    memset(poison, 0xAA, sizeof(poison));
    ggml_backend_tensor_set(&t_w, poison, 0U, sizeof(poison));
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_ERR_RO_LOCKED);
    w_buf->iface.memset_tensor(w_buf, &t_w, 0x33, 0U, 64U);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_ERR_RO_LOCKED);
    ggml_backend_buffer_clear(w_buf, 0x55);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_ERR_RO_LOCKED);
    ggml_backend_buffer_reset(w_buf);
    CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_ERR_RO_LOCKED);
    CHECK(ggml_backend_opennpu_buffer_get_info(w_buf, &info));
    CHECK(info.ro_write_rejects == 4U);
    /* Bytes and repack metadata MUST remain intact */
    CHECK(ggml_backend_opennpu_buffer_get_repacked_w4(w_buf, &t_w, &rep_ptr, &rep_bytes));
    CHECK(memcmp(rep_ptr, w4_gold, w4_gold_len) == 0);

    /* Negative test: incomplete chunked Q4_0 upload MUST NOT become sealable or readable */
    ggml_backend_buffer_t inc_buf = ggml_backend_opennpu_alloc_buffer(
        be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS
    );
    CHECK(inc_buf != NULL);
    struct ggml_tensor t_inc;
    init_tensor_2d(&t_inc, GGML_TYPE_Q4_0, 512, 64, inc_buf, 0U); /* 2 panels of 32 rows */
    size_t one_panel = 0U;
    CHECK(opennpu_q4_0_bytes(32U, 512U, &one_panel) == OPENNPU_REPACK_OK);
    ggml_backend_tensor_set(&t_inc, q4_raw, 0U, one_panel); /* Only panel 0 uploaded! */
    CHECK(ggml_backend_opennpu_buffer_last_error(inc_buf) == GGML_OPENNPU_OK);
    const uint8_t *inc_ptr = NULL;
    size_t inc_b = 0U;
    CHECK(!ggml_backend_opennpu_buffer_get_repacked_w4(inc_buf, &t_inc, &inc_ptr, &inc_b));
    CHECK(ggml_backend_opennpu_buffer_lock_ro(inc_buf) == GGML_OPENNPU_ERR_REPACK);
    /* Complete panel 1 -> now valid & sealable */
    ggml_backend_tensor_set(&t_inc, q4_raw + one_panel, one_panel, one_panel);
    CHECK(ggml_backend_opennpu_buffer_last_error(inc_buf) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_buffer_get_repacked_w4(inc_buf, &t_inc, &inc_ptr, &inc_b));
    CHECK(ggml_backend_opennpu_buffer_lock_ro(inc_buf) == GGML_OPENNPU_OK);
    ggml_backend_buffer_free(inc_buf);

    /* Verify BF16->FP16 underflow rounding boundary (unb==-25: 0x3340->0x0001, 0x3300->0x0000) */
    ggml_backend_buffer_t bf_buf = ggml_backend_opennpu_alloc_buffer(
        be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
    );
    CHECK(bf_buf != NULL);
    struct ggml_tensor t_bf;
    init_tensor_2d(&t_bf, GGML_TYPE_Q4_0, 32, 32, bf_buf, 0U);
    uint8_t tiny_q4[576], tiny_back[576];
    memset(tiny_q4, 0, sizeof(tiny_q4));
    ggml_backend_tensor_set(&t_bf, tiny_q4, 0U, sizeof(tiny_q4));
    CHECK(ggml_backend_opennpu_buffer_last_error(bf_buf) == GGML_OPENNPU_OK);
    /* Inject BF16 0x3340 (row 0) and 0x3300 (row 1) directly into repacked W4 scale table */
    uint8_t *bf_base = (uint8_t *)ggml_backend_buffer_get_base(bf_buf);
    opennpu_store_le16(bf_base + 0U, 0x3340U);
    opennpu_store_le16(bf_base + 2U, 0x3300U);
    ggml_backend_tensor_get(&t_bf, tiny_back, 0U, sizeof(tiny_back));
    CHECK(ggml_backend_opennpu_buffer_last_error(bf_buf) == GGML_OPENNPU_OK);
    CHECK(opennpu_load_le16(tiny_back + 0U)  == 0x0001U);
    CHECK(opennpu_load_le16(tiny_back + 18U) == 0x0000U);
    ggml_backend_buffer_free(bf_buf);

    free(q4_raw);
    free(w4_gold);
    free(img_raw);
    free(wq_q4);
    free(wq_w4);
    ggml_backend_buffer_free(w_buf);
    ggml_backend_free(be);

    g_tests_passed++;
    printf("[PASS] test_q4_0_load_repack_and_ro_lock (gemv_t1 + decode_block wq + RO + chunk + bf16_rne)\n");
}

/* =========================================================================
 * Test 3: Honest supports_op() Positive & Negative CPU Fallback Checks
 * ========================================================================= */
static void test_supports_op_dispatch_table(void) {
    ggml_backend_reg_t reg = ggml_backend_opennpu_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0U);
    ggml_backend_t     be  = init_mock_backend(OPENNPU_MEM_BACKEND_DRIVER);
    CHECK(dev != NULL && be != NULL);

    struct ggml_tensor w, x, y, pos, mask;
    /* 1. MUL_MAT positive: Q4_0, Q8_0, BF16, F32 */
    enum ggml_type w_types[4] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F32 };
    for (int i = 0; i < 4; ++i) {
        init_tensor_2d(&w, w_types[i], 64, 32, NULL, 0U);
        init_tensor_2d(&x, GGML_TYPE_F32, 64, 1, NULL, 0U);
        init_tensor_2d(&y, GGML_TYPE_F32, 32, 1, NULL, 0U);
        y.op = GGML_OP_MUL_MAT;
        y.src[0] = &w;
        y.src[1] = &x;
        CHECK(ggml_backend_dev_supports_op(dev, &y));
    }

    /* MUL_MAT negative: unsupported quant types (Q4_K, F16), unaligned Q4_0, non-contiguous */
    init_tensor_2d(&w, GGML_TYPE_F16, 64, 32, NULL, 0U);
    init_tensor_2d(&x, GGML_TYPE_F32, 64, 1, NULL, 0U);
    init_tensor_2d(&y, GGML_TYPE_F32, 32, 1, NULL, 0U);
    y.op = GGML_OP_MUL_MAT; y.src[0] = &w; y.src[1] = &x;
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    init_tensor_2d(&w, GGML_TYPE_Q4_0, 64, 48, NULL, 0U); /* N=48 not %32 */
    init_tensor_2d(&y, GGML_TYPE_F32, 48, 1, NULL, 0U);
    y.op = GGML_OP_MUL_MAT; y.src[0] = &w; y.src[1] = &x;
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    init_tensor_2d(&w, GGML_TYPE_F32, 64, 32, NULL, 0U);
    w.nb[1] += 64U; /* Non-contiguous */
    init_tensor_2d(&y, GGML_TYPE_F32, 32, 1, NULL, 0U);
    y.op = GGML_OP_MUL_MAT; y.src[0] = &w; y.src[1] = &x;
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    /* 2. RMS_NORM, ROPE (mode 0 & 2), SOFT_MAX, UNARY (SILU & GELU), ADD, MUL, CPY */
    init_tensor_2d(&x, GGML_TYPE_F32, 64, 4, NULL, 0U);
    init_tensor_2d(&y, GGML_TYPE_F32, 64, 4, NULL, 0U);
    float eps = 1e-5f;
    y.op = GGML_OP_RMS_NORM; y.src[0] = &x;
    memcpy(&y.op_params[0], &eps, sizeof(eps));
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    float neg_eps = -1.0f;
    memcpy(&y.op_params[0], &neg_eps, sizeof(neg_eps));
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    init_tensor_2d(&pos, GGML_TYPE_I32, 4, 1, NULL, 0U);
    y.op = GGML_OP_ROPE; y.src[0] = &x; y.src[1] = &pos;
    y.op_params[1] = 64; y.op_params[2] = 0; /* Normal RoPE */
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op_params[2] = 2; /* NeoX RoPE */
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op_params[2] = 99; /* Unsupported RoPE mode */
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    init_tensor_2d(&mask, GGML_TYPE_F32, 64, 4, NULL, 0U);
    y.op = GGML_OP_SOFT_MAX; y.src[0] = &x; y.src[1] = &mask; y.src[2] = NULL;
    float sm_scale = 0.125f, zero = 0.0f;
    memcpy(&y.op_params[0], &sm_scale, sizeof(sm_scale));
    memcpy(&y.op_params[1], &zero, sizeof(zero));
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.src[2] = &mask; /* Sinks unsupported -> honest false */
    CHECK(!ggml_backend_dev_supports_op(dev, &y));
    y.src[2] = NULL;

    y.op = GGML_OP_UNARY; y.src[0] = &x; y.src[1] = NULL;
    y.op_params[0] = (int32_t)GGML_UNARY_OP_SILU;
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op_params[0] = (int32_t)GGML_UNARY_OP_GELU;
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op_params[0] = (int32_t)GGML_UNARY_OP_XIELU; /* Unsupported unary */
    CHECK(!ggml_backend_dev_supports_op(dev, &y));
    y.op_params[0] = (int32_t)GGML_UNARY_OP_ABS;
    CHECK(!ggml_backend_dev_supports_op(dev, &y));

    y.op = GGML_OP_ADD; y.src[0] = &x; y.src[1] = &mask;
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op = GGML_OP_MUL;
    CHECK(ggml_backend_dev_supports_op(dev, &y));
    y.op = GGML_OP_CPY; y.src[1] = NULL;
    CHECK(ggml_backend_dev_supports_op(dev, &y));

    /* 3. Unsupported ops MUST return false for clean CPU fallback */
    enum ggml_op unsup[6] = {
        GGML_OP_CONV_2D, GGML_OP_FLASH_ATTN_EXT, GGML_OP_GET_ROWS,
        GGML_OP_MUL_MAT_ID, GGML_OP_TOP_K, GGML_OP_CROSS_ENTROPY_LOSS
    };
    for (int i = 0; i < 6; ++i) {
        y.op = unsup[i];
        CHECK(!ggml_backend_dev_supports_op(dev, &y));
    }

    /* graph_compute MUST fail cleanly on unsupported node */
    struct ggml_tensor *bad_nodes[1] = { &y };
    struct ggml_cgraph bad_g;
    memset(&bad_g, 0, sizeof(bad_g));
    bad_g.size = 1; bad_g.n_nodes = 1; bad_g.nodes = bad_nodes;
    CHECK(ggml_backend_graph_compute(be, &bad_g) == GGML_STATUS_FAILED);
    ggml_opennpu_telemetry_t tel;
    CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
    CHECK(tel.last_error == GGML_OPENNPU_ERR_UNSUPPORTED);

    ggml_backend_free(be);
    g_tests_passed++;
    printf("[PASS] test_supports_op_dispatch_table\n");
}

/* =========================================================================
 * Test 4: Unbound Mock graph_compute Consuming Real Repacked W4-g32 Bytes
 * ========================================================================= */
static void test_unbound_mock_w4_gemv_and_micro_ops(const char *fixtures_root) {
    ggml_backend_t be = init_mock_backend(OPENNPU_MEM_BACKEND_DRIVER);

    /* Run both q4_0_gemv_t1 (M=1) and q4_0_gemv_t4 (M=4) directly from repacked W4-g32 */
    const char *names[2] = { "q4_0_gemv_t1", "q4_0_gemv_t4" };
    const int64_t ms[2]  = { 1, 4 };
    for (int f = 0; f < 2; ++f) {
        char p_q4[512], p_x[512], p_exp[512];
        snprintf(p_q4,  sizeof(p_q4),  "%s/%s/q4_0_raw.bin",     fixtures_root, names[f]);
        snprintf(p_x,   sizeof(p_x),   "%s/%s/x_in_f32.bin",     fixtures_root, names[f]);
        snprintf(p_exp, sizeof(p_exp), "%s/%s/expected_out.bin", fixtures_root, names[f]);

        size_t q4_len = 0U, x_len = 0U, exp_len = 0U;
        uint8_t *q4_raw  = load_file_exact(p_q4,  &q4_len);
        uint8_t *x_raw   = load_file_exact(p_x,   &x_len);
        uint8_t *exp_raw = load_file_exact(p_exp, &exp_len);
        CHECK(q4_len == 73728U);
        CHECK(x_len == (size_t)(512 * ms[f]) * sizeof(float));
        CHECK(exp_len == (size_t)(256 * ms[f]) * sizeof(float));

        ggml_backend_buffer_t w_buf = ggml_backend_opennpu_alloc_buffer(
            be, 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS
        );
        ggml_backend_buffer_t a_buf = ggml_backend_opennpu_alloc_buffer(
            be, 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
        );
        CHECK(w_buf != NULL && a_buf != NULL);

        struct ggml_tensor t_w, t_x, t_y;
        init_tensor_2d(&t_w, GGML_TYPE_Q4_0, 512, 256,   w_buf, 0U);
        init_tensor_2d(&t_x, GGML_TYPE_F32,  512, ms[f], a_buf, 0U);
        init_tensor_2d(&t_y, GGML_TYPE_F32,  256, ms[f], a_buf, 65536U);
        t_y.op = GGML_OP_MUL_MAT;
        t_y.src[0] = &t_w;
        t_y.src[1] = &t_x;

        ggml_backend_tensor_set(&t_w, q4_raw, 0U, q4_len);
        CHECK(ggml_backend_opennpu_buffer_last_error(w_buf) == GGML_OPENNPU_OK);
        ggml_backend_tensor_set(&t_x, x_raw,  0U, x_len);
        CHECK(ggml_backend_opennpu_buffer_last_error(a_buf) == GGML_OPENNPU_OK);

        struct ggml_tensor *nodes[1] = { &t_y };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes;

        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);

        /* Weight buffer MUST have been auto-locked RO=1 before decode */
        ggml_opennpu_buffer_info_t winfo;
        CHECK(ggml_backend_opennpu_buffer_get_info(w_buf, &winfo));
        CHECK(winfo.ro_locked && winfo.decode_sync_calls == 0U);

        float *got_f32 = (float *)malloc(exp_len);
        CHECK(got_f32 != NULL);
        ggml_backend_tensor_get(&t_y, got_f32, 0U, exp_len);
        CHECK(ggml_backend_opennpu_buffer_last_error(a_buf) == GGML_OPENNPU_OK);
        f32_metrics_t met = compare_f32_strict(got_f32, (const float *)exp_raw, exp_len / sizeof(float));
        CHECK(met.ref_norm > 1.0);
        CHECK(met.cos_sim >= 0.99999);
        CHECK(met.rel_l2 <= 0.005);
        CHECK(met.max_abs <= 0.05);
        printf("  [OK] %s unbound W4-g32 vs Verilator: cos=%.6f rel_l2=%.6f max_abs=%.5f\n",
               names[f], met.cos_sim, met.rel_l2, met.max_abs);

        /* Negative control: graph writing into RO-locked weight buffer MUST fail closed */
        struct ggml_tensor t_bad_dst;
        init_tensor_2d(&t_bad_dst, GGML_TYPE_F32, 512, ms[f], w_buf, 131072U);
        t_bad_dst.op = GGML_OP_CPY;
        t_bad_dst.src[0] = &t_x;
        struct ggml_tensor *bnodes[1] = { &t_bad_dst };
        struct ggml_cgraph bg;
        memset(&bg, 0, sizeof(bg));
        bg.size = 1; bg.n_nodes = 1; bg.nodes = bnodes;
        CHECK(ggml_backend_graph_compute(be, &bg) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t btel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &btel));
        CHECK(btel.last_error == GGML_OPENNPU_ERR_RO_LOCKED);

        free(got_f32);
        free(q4_raw);
        free(x_raw);
        free(exp_raw);
        ggml_backend_buffer_free(a_buf);
        ggml_backend_buffer_free(w_buf);
    }

    /* Multi-op graph plan test: RMS_NORM -> SILU -> ADD -> SOFT_MAX -> CPY(BF16) */
    ggml_backend_buffer_t c_buf = ggml_backend_opennpu_alloc_buffer(
        be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
    );
    CHECK(c_buf != NULL);
    struct ggml_tensor tx, trms, tsilu, tadd, tsm, tcpy;
    init_tensor_2d(&tx,    GGML_TYPE_F32, 32, 2, c_buf, 0U);
    init_tensor_2d(&trms,  GGML_TYPE_F32, 32, 2, c_buf, 4096U);
    init_tensor_2d(&tsilu, GGML_TYPE_F32, 32, 2, c_buf, 8192U);
    init_tensor_2d(&tadd,  GGML_TYPE_F32, 32, 2, c_buf, 12288U);
    init_tensor_2d(&tsm,   GGML_TYPE_F32, 32, 2, c_buf, 16384U);
    init_tensor_2d(&tcpy,  GGML_TYPE_BF16, 32, 2, c_buf, 20480U);

    float in_vals[64];
    for (int i = 0; i < 64; ++i) in_vals[i] = 0.1f * (float)(i - 32);
    ggml_backend_tensor_set(&tx, in_vals, 0U, sizeof(in_vals));

    float eps = 1e-5f, sm_scale = 1.0f, zero = 0.0f;
    trms.op = GGML_OP_RMS_NORM; trms.src[0] = &tx;
    memcpy(&trms.op_params[0], &eps, sizeof(eps));
    tsilu.op = GGML_OP_UNARY; tsilu.src[0] = &trms;
    tsilu.op_params[0] = (int32_t)GGML_UNARY_OP_SILU;
    tadd.op = GGML_OP_ADD; tadd.src[0] = &tsilu; tadd.src[1] = &tx;
    tsm.op = GGML_OP_SOFT_MAX; tsm.src[0] = &tadd;
    memcpy(&tsm.op_params[0], &sm_scale, sizeof(sm_scale));
    memcpy(&tsm.op_params[1], &zero, sizeof(zero));
    tcpy.op = GGML_OP_CPY; tcpy.src[0] = &tsm;

    struct ggml_tensor *mnodes[5] = { &trms, &tsilu, &tadd, &tsm, &tcpy };
    struct ggml_cgraph mg;
    memset(&mg, 0, sizeof(mg));
    mg.size = 5; mg.n_nodes = 5; mg.nodes = mnodes;

    ggml_backend_graph_plan_t plan = be->iface.graph_plan_create(be, &mg);
    CHECK(plan != NULL);
    CHECK(be->iface.graph_plan_compute(be, plan) == GGML_STATUS_SUCCESS);
    be->iface.graph_plan_free(be, plan);

    /* Check BOTH softmax rows & final BF16 CPY against independent analytical FP64 reference */
    double ref_sm[64];
    for (int r = 0; r < 2; ++r) {
        double sq = 0.0;
        for (int c = 0; c < 32; ++c) {
            double v = (double)in_vals[r * 32 + c];
            sq += v * v;
        }
        double inv = 1.0 / sqrt(sq / 32.0 + (double)eps);
        double tmp[32], mx = -INFINITY;
        for (int c = 0; c < 32; ++c) {
            double x = (double)in_vals[r * 32 + c];
            double rn = x * inv;
            double si = rn / (1.0 + exp(-rn));
            double ad = si + x;
            tmp[c] = ad;
            if (ad > mx) mx = ad;
        }
        double sum = 0.0;
        for (int c = 0; c < 32; ++c) { tmp[c] = exp(tmp[c] - mx); sum += tmp[c]; }
        for (int c = 0; c < 32; ++c) ref_sm[r * 32 + c] = tmp[c] / sum;
    }

    float sm_out[64];
    uint16_t bf_out[64];
    ggml_backend_tensor_get(&tsm, sm_out, 0U, sizeof(sm_out));
    ggml_backend_tensor_get(&tcpy, bf_out, 0U, sizeof(bf_out));
    for (int r = 0; r < 2; ++r) {
        double rsum = 0.0;
        for (int c = 0; c < 32; ++c) {
            float v = sm_out[r * 32 + c];
            double ref_v = ref_sm[r * 32 + c];
            CHECK(isfinite(v) && fabs((double)v - ref_v) <= 1e-5);
            rsum += (double)v;
            float bf_v = opennpu_bf16_to_fp32(bf_out[r * 32 + c]);
            CHECK(fabs((double)bf_v - ref_v) <= 0.005);
        }
        CHECK(fabs(rsum - 1.0) < 1e-5);
    }

    ggml_backend_buffer_free(c_buf);
    ggml_backend_free(be);

    g_tests_passed++;
    printf("[PASS] test_unbound_mock_w4_gemv_and_micro_ops\n");
}

/* =========================================================================
 * Test 5: Bound Fixtures + Graph Topology Binding + Exact INA226
 * ========================================================================= */
static void test_e2e_fixtures_and_ina226(const char *fixtures_root) {
    char hwmon_dir[512];
    make_test_dir(hwmon_dir, sizeof(hwmon_dir));
    create_mock_ina226_hwmon(hwmon_dir);

    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode         = true;
    cfg.mem_backend       = OPENNPU_MEM_BACKEND_DRIVER;
    cfg.pa_w              = OPENNPU_PA_W_ZCU102;
    cfg.enable_ina226     = true;
    cfg.ina226_hwmon_root = hwmon_dir;

    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CHECK(be != NULL);

    const char *fnames[3] = { "q4_0_gemv_t1", "q4_0_gemv_t4", "q4_0_decode_block_t1" };
    const uint64_t exp_cyc[3] = { 2858ULL, 2955ULL, 15312ULL };
    const int64_t in_k[3]  = { 512, 512, 256 };
    const int64_t out_n[3] = { 256, 256, 256 };
    const int64_t out_m[3] = { 1, 4, 1 };

    /* Exact mock INA226 total: 1 rail * 1.500 W + 17 rails * 0.450 W = 9.150 W */
    const double expected_power_w = 1.500 + 17.0 * 0.450;

    for (int i = 0; i < 3; ++i) {
        char fdir[512], p_exp[560];
        snprintf(fdir,  sizeof(fdir),  "%s/%s", fixtures_root, fnames[i]);
        snprintf(p_exp, sizeof(p_exp), "%s/expected_out.bin", fdir);

        size_t exp_len = 0U;
        uint8_t *exp_bytes = load_file_exact(p_exp, &exp_len);
        char exp_sha[65];
        opennpu_sha256_hex(exp_bytes, exp_len, exp_sha);

        ggml_backend_buffer_t w_buf = ggml_backend_opennpu_alloc_buffer(
            be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS
        );
        ggml_backend_buffer_t c_buf = ggml_backend_opennpu_alloc_buffer(
            be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
        );
        CHECK(w_buf != NULL && c_buf != NULL);

        /* Real MUL_MAT graph topology matching fixture geometry (no placeholder CPY!) */
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, in_k[i],  out_n[i], w_buf, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  in_k[i],  out_m[i], c_buf, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  out_n[i], out_m[i], c_buf, 16384U);
        ty.op = GGML_OP_MUL_MAT;
        ty.src[0] = &tw;
        ty.src[1] = &tx;

        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes;

        /* Negative bind checks: uid==0 and nonexistent dir */
        g.uid = 0ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 4U, 0.25) == GGML_OPENNPU_ERR_ARG);
        uint64_t uid = 1000ULL + (uint64_t)i;
        g.uid = uid;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, hwmon_dir, &g, 1U, 0.1)
              == GGML_OPENNPU_ERR_FIXTURE);

        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 4U, 0.25) == GGML_OPENNPU_OK);

        /* Mismatched graph UID MUST fail closed */
        g.uid = uid + 999ULL;
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_error == GGML_OPENNPU_ERR_FIXTURE);

        /* Substituted topology with SAME UID (CPY instead of MUL_MAT) MUST fail closed! */
        g.uid = uid;
        struct ggml_tensor t_sub_x, t_sub_y;
        init_tensor_2d(&t_sub_x, GGML_TYPE_F32, out_n[i], out_m[i], c_buf, 32768U);
        init_tensor_2d(&t_sub_y, GGML_TYPE_F32, out_n[i], out_m[i], c_buf, 49152U);
        t_sub_y.op = GGML_OP_CPY; t_sub_y.src[0] = &t_sub_x;
        struct ggml_tensor *sub_nodes[1] = { &t_sub_y };
        struct ggml_cgraph sub_g = g;
        sub_g.nodes = sub_nodes;
        CHECK(ggml_backend_graph_compute(be, &sub_g) == GGML_STATUS_FAILED);
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_error == GGML_OPENNPU_ERR_FIXTURE);

        /* Exact matching UID + topology succeeds */
        uint64_t cyc_before = tel.total_cycles;
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);

        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_fixture_parity_ok == true);
        CHECK(strcmp(tel.last_output_sha256, exp_sha) == 0);
        CHECK(tel.decode_weight_sync_calls == 0ULL);
        CHECK(tel.mmu_faults == 0U);
        CHECK(tel.total_cycles - cyc_before == exp_cyc[i] * 4ULL);
        CHECK(!tel.last_power_degraded);
        CHECK(fabs(tel.last_power_w - expected_power_w) < 1e-3);
        /* Two-sided energy_mj consistency vs power_w * wall_ms (opennpu_ina226 integrates covered_s) */
        CHECK(tel.last_energy_mj >= tel.last_power_w * tel.last_wall_ms * 0.5 &&
              tel.last_energy_mj <= tel.last_power_w * (tel.last_wall_ms + 50.0));
        CHECK(fabs(tel.last_tok_per_w - (tel.last_tok_s / tel.last_power_w)) / tel.last_tok_per_w < 1e-6);
        double exp_gops_w = (0.25 / (tel.last_wall_ms / 1000.0)) / tel.last_power_w;
        CHECK(fabs(tel.last_gops_per_w - exp_gops_w) / exp_gops_w < 1e-6);

        uint8_t *got_out = (uint8_t *)malloc(exp_len);
        CHECK(got_out != NULL);
        ggml_backend_tensor_get(&ty, got_out, 0U, exp_len);
        CHECK(memcmp(got_out, exp_bytes, exp_len) == 0);

        printf("  [OK] fixture %-22s | cyc=%llu (x4) | sha=%.16s... | P=%.3fW | dec_w_sync=0\n",
               fnames[i], (unsigned long long)(tel.total_cycles - cyc_before),
               tel.last_output_sha256, tel.last_power_w);

        free(got_out);
        free(exp_bytes);
        ggml_backend_buffer_free(c_buf);
        ggml_backend_buffer_free(w_buf);
    }

    ggml_backend_opennpu_unbind_fixture(be);
    ggml_opennpu_telemetry_t utel;
    CHECK(ggml_backend_opennpu_get_telemetry(be, &utel));
    CHECK(!utel.fixture_bound && !utel.last_fixture_parity_ok &&
          utel.last_output_sha256[0] == '\0' && utel.last_expected_sha256[0] == '\0');

    ggml_backend_free(be);
    cleanup_mock_ina226_hwmon(hwmon_dir);

    /* Degraded INA226 control: missing/empty hwmon root MUST report last_power_degraded == true */
    {
        ggml_opennpu_config_t dcfg;
        ggml_backend_opennpu_config_default(&dcfg);
        dcfg.mock_mode = true;
        dcfg.enable_ina226 = true;
        dcfg.ina226_hwmon_root = hwmon_dir /* already removed */;
        ggml_backend_t dbe = ggml_backend_opennpu_init_with_config(&dcfg);
        CHECK(dbe != NULL);
        char fdir[512];
        snprintf(fdir, sizeof(fdir), "%s/q4_0_gemv_t1", fixtures_root);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(dbe, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(dbe, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 16384U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 2001ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(dbe, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(dbe, &g) == GGML_STATUS_SUCCESS);
        ggml_opennpu_telemetry_t dtel;
        CHECK(ggml_backend_opennpu_get_telemetry(dbe, &dtel));
        CHECK(dtel.last_power_degraded == true && dtel.last_power_w == 0.0);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(dbe);
    }

    /* Malformed/partial-rail INA226 control: 1 valid rail + 1 malformed rail -> degrades cleanly */
    {
        char bad_hwmon[512], d0[560], d1[560], p[600];
        make_test_dir(bad_hwmon, sizeof(bad_hwmon));
        snprintf(d0, sizeof(d0), "%s/hwmon0", bad_hwmon); CHECK(mkdir(d0, 0700) == 0);
        snprintf(p, sizeof(p), "%s/name", d0);         write_str(p, "ina226_u76\n");
        snprintf(p, sizeof(p), "%s/power1_input", d0); write_str(p, "1000000\n");
        snprintf(d1, sizeof(d1), "%s/hwmon1", bad_hwmon); CHECK(mkdir(d1, 0700) == 0);
        snprintf(p, sizeof(p), "%s/name", d1);         write_str(p, "ina226_u77\n");
        snprintf(p, sizeof(p), "%s/power1_input", d1); write_str(p, "not_a_number\n");

        ggml_opennpu_config_t mcfg;
        ggml_backend_opennpu_config_default(&mcfg);
        mcfg.mock_mode = true;
        mcfg.enable_ina226 = true;
        mcfg.ina226_hwmon_root = bad_hwmon;
        ggml_backend_t mbe = ggml_backend_opennpu_init_with_config(&mcfg);
        CHECK(mbe != NULL);
        char fdir[512];
        snprintf(fdir, sizeof(fdir), "%s/q4_0_gemv_t1", fixtures_root);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(mbe, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(mbe, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 16384U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 2002ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(mbe, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(mbe, &g) == GGML_STATUS_SUCCESS);
        ggml_opennpu_telemetry_t mtel;
        CHECK(ggml_backend_opennpu_get_telemetry(mbe, &mtel));
        CHECK(mtel.last_power_degraded == true && isfinite(mtel.last_power_w));
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(mbe);

        snprintf(p, sizeof(p), "%s/name", d0);         (void)unlink(p);
        snprintf(p, sizeof(p), "%s/power1_input", d0); (void)unlink(p);
        (void)rmdir(d0);
        snprintf(p, sizeof(p), "%s/name", d1);         (void)unlink(p);
        snprintf(p, sizeof(p), "%s/power1_input", d1); (void)unlink(p);
        (void)rmdir(d1);
        (void)rmdir(bad_hwmon);
    }

    g_tests_passed++;
    printf("[PASS] test_e2e_fixtures_and_ina226 (3/3 fixtures + topology + 9.150W + degraded)\n");
}

/* A single real GEMV fixture, with an independently visible output sentinel. */
struct mock_gemv {
    ggml_backend_t be;
    ggml_backend_buffer_t weights, compute;
    struct ggml_tensor w, x, y, *nodes[1];
    struct ggml_cgraph graph;
    char dir[512];
};

static void open_mock_gemv(struct mock_gemv *m, const char *root, const ggml_opennpu_config_t *cfg) {
    memset(m, 0, sizeof(*m));
    CHECK(cfg->mock_mode && !cfg->enable_ina226);
    m->be = ggml_backend_opennpu_init_with_config(cfg);
    CHECK(m->be != NULL);
    m->weights = ggml_backend_opennpu_alloc_buffer(m->be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    m->compute = ggml_backend_opennpu_alloc_buffer(m->be,  64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    CHECK(m->weights && m->compute);
    init_tensor_2d(&m->w, GGML_TYPE_Q4_0, 512, 256, m->weights, 0U);
    init_tensor_2d(&m->x, GGML_TYPE_F32,  512, 1,   m->compute, 0U);
    init_tensor_2d(&m->y, GGML_TYPE_F32,  256, 1,   m->compute, 4096U);
    m->y.op = GGML_OP_MUL_MAT;
    m->y.src[0] = &m->w;
    m->y.src[1] = &m->x;
    memset(m->y.data, 0xA5, 256U * sizeof(float));
    m->nodes[0] = &m->y;
    m->graph.nodes = m->nodes;
    m->graph.size = m->graph.n_nodes = 1;
    m->graph.uid = 99ULL;
    int n = snprintf(m->dir, sizeof(m->dir), "%s/q4_0_gemv_t1", root);
    CHECK(n > 0 && (size_t)n < sizeof(m->dir));
    CHECK(ggml_backend_opennpu_bind_fixture_for_graph(m->be, m->dir, &m->graph, 1U, 0.1) == GGML_OPENNPU_OK);
}

static void close_mock_gemv(struct mock_gemv *m) {
    ggml_backend_buffer_free(m->compute);
    ggml_backend_buffer_free(m->weights);
    ggml_backend_free(m->be);
}

/* =========================================================================
 * Test 6: Negative Controls (Corrupt Parity, MMU Fault, Sync Fail, Timeout)
 * ========================================================================= */
static void test_fault_injection_and_quarantine_recovery(const char *fixtures_root) {
    char fdir[512];
    snprintf(fdir, sizeof(fdir), "%s/q4_0_gemv_t1", fixtures_root);

    /* 6a. Forced output corruption MUST fail with GGML_OPENNPU_ERR_PARITY */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.ina226_hwmon_root = NULL;
        cfg.mock_corrupt_output = true;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 77ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_error == GGML_OPENNPU_ERR_PARITY && !tel.last_fixture_parity_ok);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    /* 6b. Injected MMU RO SLVERR fault MUST report mmu_faults > 0 & fault_va */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.ina226_hwmon_root = NULL;
        cfg.mock_inject_mmu_fault = true;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 88ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.mmu_faults == 1U && tel.mmu_fault_va == 0x00001000U);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    /* 6c. Injected DMA sync failure MUST fail closed cleanly */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.ina226_hwmon_root = NULL;
        cfg.mock_inject_sync_fail = true;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 95ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_error == GGML_OPENNPU_ERR_EXEC);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    /* 6d. Injected timeout quarantines DMA buffer, unbinds cleanly, blocks dispatch, then recovers */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.ina226_hwmon_root = NULL;
        cfg.mock_inject_timeout = true;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 99ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t ftel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &ftel));
        CHECK(!ftel.fixture_bound && ftel.hw_faulted && ftel.dma_lease_held);
        CHECK(ftel.last_run_status == OPENNPU_RUN_ERR_TIMEOUT && ftel.dma_begins == 1U && ftel.dma_ends == 0U);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        CHECK(ggml_backend_opennpu_recover_quiescence(be) != GGML_OPENNPU_OK);
        CHECK(ggml_backend_opennpu_mock_complete(be) == 0);
        CHECK(ggml_backend_opennpu_recover_quiescence(be) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_opennpu_get_telemetry(be, &ftel));
        CHECK(!ftel.hw_faulted && !ftel.dma_lease_held && ftel.dma_quiescent && ftel.dma_ends == 1U);
        ggml_opennpu_mmio_t log[GGML_OPENNPU_MOCK_LOG_CAP];
        size_t n = ggml_backend_opennpu_mock_log(be, log, GGML_OPENNPU_MOCK_LOG_CAP);
        CHECK(n <= GGML_OPENNPU_MOCK_LOG_CAP);
        size_t controls = 0U;
        for (size_t i = 0; i < n; ++i) {
            CHECK(log[i].rc == 0);
            if (log[i].write && log[i].off == OPENNPU_CORE_REG_CTRL) {
                ++controls;
                CHECK(log[i].val == controls);
            }
        }
        CHECK(controls == 2U);
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    /* 6e. Negative control: DONE=1, FATAL=0, MMU=0, DONE_STATUS=0x00001001 -> MUST FAIL CLOSED! */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.ina226_hwmon_root = NULL;
        cfg.mock_inject_done_status = 0x00001001U;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 101ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t dtel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &dtel));
        CHECK(dtel.last_error == GGML_OPENNPU_ERR_EXEC);
        CHECK(dtel.last_done_status == 0x00001001U);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    g_tests_passed++;
    printf("[PASS] test_fault_injection_and_quarantine_recovery (parity + MMU fault + sync fail + timeout + DONE_STATUS=0x1001)\n");
}

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
    if (!path || !out_len) return NULL;
    *out_len = 0U;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { (void)fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { (void)fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { (void)fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        (void)fclose(fp);
        return NULL;
    }
    (void)fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

/* =========================================================================
 * Test 7: 6-Port OPENNPU_MMU_REG_CAP, 139.986 MHz, 0x098 FIRST_ERR_DIAG & Vector Fold
 * ========================================================================= */
static void test_6port_cap_and_first_err_diag(const char *fixtures_root) {
    char fdir[512];
    snprintf(fdir, sizeof(fdir), "%s/q4_0_gemv_t1", fixtures_root);

    /* 7a. Default config uses 139.986 MHz and 6-port OPENNPU_MMU_REG_CAP; invalid port count rejected */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        CHECK(fabs(cfg.core_freq_mhz - 139.986) < 1e-6);
        CHECK(cfg.expected_n_ports == 0U);
        CHECK(cfg.enable_vector_fold == true);

        cfg.mock_mode = true;
        cfg.expected_n_ports = 5U; /* Invalid */
        CHECK(ggml_backend_opennpu_init_with_config(&cfg) == NULL);

        /* HW capability is independent of expected_n_ports; mismatches MUST fail closed */
        cfg.mock_hw_n_ports  = 4U;
        cfg.expected_n_ports = 6U;
        CHECK(ggml_backend_opennpu_init_with_config(&cfg) == NULL);

        cfg.mock_hw_n_ports  = 6U;
        cfg.expected_n_ports = 4U;
        CHECK(ggml_backend_opennpu_init_with_config(&cfg) == NULL);

        cfg.mock_hw_n_ports  = 4U;
        cfg.expected_n_ports = 4U;
        ggml_backend_t be4 = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be4 != NULL);
        ggml_opennpu_telemetry_t tel4;
        CHECK(ggml_backend_opennpu_get_telemetry(be4, &tel4));
        CHECK(tel4.n_ports == 4U);
        ggml_backend_free(be4);

        cfg.mock_hw_n_ports  = 6U;
        cfg.expected_n_ports = 6U;
        ggml_backend_t be6 = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be6 != NULL);
        ggml_opennpu_telemetry_t tel6;
        CHECK(ggml_backend_opennpu_get_telemetry(be6, &tel6));
        CHECK(tel6.n_ports == 6U);
        ggml_backend_free(be6);
    }

    /* 7b-unbound: Unbound-mock DONE-only, DIAG-only, and combined pre-ACK fail-closed */
    {
        const uint32_t cases[3][2] = {
            { 0x00001001U, 0x00000000U }, /* DONE-only */
            { 0x00000000U, 0xCAFE0098U }, /* DIAG-only */
            { 0x00001001U, 0xCAFE0098U }  /* Combined  */
        };
        for (int c = 0; c < 3; ++c) {
            ggml_opennpu_config_t cfg;
            ggml_backend_opennpu_config_default(&cfg);
            cfg.mock_mode = true;
            cfg.enable_ina226 = false;
            cfg.mock_inject_done_status    = cases[c][0];
            cfg.mock_inject_first_err_diag = cases[c][1];
            ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
            CHECK(be != NULL);
            ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            struct ggml_tensor ta, tb, tc;
            init_tensor_2d(&ta, GGML_TYPE_F32, 64, 1, cb, 0U);
            init_tensor_2d(&tb, GGML_TYPE_F32, 64, 1, cb, 1024U);
            init_tensor_2d(&tc, GGML_TYPE_F32, 64, 1, cb, 2048U);
            tc.op = GGML_OP_ADD; tc.src[0] = &ta; tc.src[1] = &tb;
            struct ggml_tensor *nodes[1] = { &tc };
            struct ggml_cgraph g;
            memset(&g, 0, sizeof(g));
            g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 250ULL + (uint64_t)c;
            CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
            ggml_opennpu_telemetry_t tel;
            CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
            CHECK(tel.last_error == GGML_OPENNPU_ERR_EXEC);
            CHECK(tel.last_done_status == cases[c][0]);
            CHECK(tel.last_first_err_diag == cases[c][1]);
            ggml_backend_buffer_free(cb);
            ggml_backend_free(be);
        }
    }

    /* 7b. Pre-ACK 0x098 FIRST_ERR_DIAG fail-closed capture on bound fixture */
    {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.expected_n_ports = 6U;
        cfg.mock_inject_first_err_diag = 0xCAFE0098U;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 201ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.last_error == GGML_OPENNPU_ERR_EXEC);
        CHECK(tel.last_done_status == 0U);
        CHECK(tel.last_first_err_diag == 0xCAFE0098U);
        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    /* 7c. Identical graph: bit-7-cleared fixture -> false, genuine binary OP2 flags[7] fixture -> true */
    {
        /* Pass 0: original bit-7-cleared fixture -> MUST report false */
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.enable_vector_fold = true;
        ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL);
        ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(be, 256U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        struct ggml_tensor tw, tx, ty;
        init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
        init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
        init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
        ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
        struct ggml_tensor *nodes[1] = { &ty };
        struct ggml_cgraph g;
        memset(&g, 0, sizeof(g));
        g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 202ULL;
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);
        ggml_opennpu_telemetry_t tel;
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.n_ports == 6U);
        CHECK(tel.last_first_err_diag == 0U);
        CHECK(tel.vector_fold_available && !tel.last_vector_fold);
        CHECK(tel.vector_fold_dispatches == 0ULL);

        /* Pass 1: genuine binary OP2 flags[7] (bit 0x8000 in rec[1].w1) fixture on IDENTICAL graph */
        char vfold_dir[512];
        make_test_dir(vfold_dir, sizeof(vfold_dir));
        char src_img_p[600], dst_img_p[600], src_exp_p[600], dst_exp_p[600], dst_task_p[600];
        snprintf(src_img_p, sizeof(src_img_p), "%s/image.bin", fdir);
        snprintf(dst_img_p, sizeof(dst_img_p), "%s/image.bin", vfold_dir);
        snprintf(src_exp_p, sizeof(src_exp_p), "%s/expected_out.bin", fdir);
        snprintf(dst_exp_p, sizeof(dst_exp_p), "%s/expected_out.bin", vfold_dir);
        snprintf(dst_task_p, sizeof(dst_task_p), "%s/task.json", vfold_dir);

        size_t ilen = 0U, elen = 0U;
        uint8_t *ibuf = read_file_bytes(src_img_p, &ilen);
        uint8_t *ebuf = read_file_bytes(src_exp_p, &elen);
        CHECK(ibuf != NULL && ilen > 0x608CU && ebuf != NULL && elen > 0U);
        /* Two 2-beat literals precede OP2. Flags are in word 3. */
        CHECK(ibuf[0x6088U] == 2U);
        ibuf[0x608CU] |= 0x80U;
        char new_sha[65];
        opennpu_sha256_hex(ibuf, ilen, new_sha);
        FILE *f_img = fopen(dst_img_p, "wb");
        CHECK(f_img != NULL && fwrite(ibuf, 1, ilen, f_img) == ilen && fclose(f_img) == 0);
        FILE *f_exp = fopen(dst_exp_p, "wb");
        CHECK(f_exp != NULL && fwrite(ebuf, 1, elen, f_exp) == elen && fclose(f_exp) == 0);
        FILE *f_tsk = fopen(dst_task_p, "wb");
        CHECK(f_tsk != NULL);
        fprintf(f_tsk,
            "{\"table\":24512,\"pages\":1,\"task_tag\":1,\"image_bytes\":%zu,"
            "\"output\":28672,\"output_bytes\":%zu,\"image_sha256\":\"%s\","
            "\"vector_fold_op2_flags7\":true}\n",
            ilen, elen, new_sha);
        CHECK(fclose(f_tsk) == 0);
        free(ibuf);
        free(ebuf);

        ggml_backend_opennpu_unbind_fixture(be);
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, vfold_dir, &g, 1U, 0.1) == GGML_OPENNPU_OK);
        CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);
        CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
        CHECK(tel.vector_fold_available && tel.last_vector_fold);
        CHECK(tel.vector_fold_dispatches == 1ULL);

        /* Clean up temporary fixture files */
        (void)remove(dst_task_p);
        (void)remove(dst_exp_p);
        (void)remove(dst_img_p);
        (void)rmdir(vfold_dir);

        ggml_backend_buffer_free(cb);
        ggml_backend_buffer_free(wb);
        ggml_backend_free(be);
    }

    g_tests_passed++;
    printf("[PASS] test_6port_cap_and_first_err_diag (6-port CAP + 139.986MHz + 0x098 fail-closed + vector_fold)\n");
}

/* =========================================================================
 * Test 8: Multi-Slot 40-bit Resident RO=1 Weights (Qwen3-0.6B/1.7B)
 * ========================================================================= */
static void test_multislot_ro_weights_qwen3(const char *fixtures_root) {
    char fdir[512];
    snprintf(fdir, sizeof(fdir), "%s/q4_0_gemv_t1", fixtures_root);

    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode = true;
    cfg.enable_ina226 = false;
    cfg.expected_n_ports = 6U;
    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CHECK(be != NULL);

    /* Allocate 32 MiB (2 x 16 MiB 40-bit DDR_HIGH slots) resident weight buffer */
    ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(
        be, 32U * 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    CHECK(wb != NULL);
    ggml_backend_buffer_t cb = ggml_backend_opennpu_alloc_buffer(
        be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    CHECK(cb != NULL);

    /* Seal multi-slot weight buffer RO=1 */
    CHECK(ggml_backend_opennpu_buffer_lock_ro(wb) == GGML_OPENNPU_OK);
    ggml_opennpu_buffer_info_t binfo;
    CHECK(ggml_backend_opennpu_buffer_get_info(wb, &binfo));
    CHECK(binfo.num_slots == 2U);
    CHECK(binfo.ro_slots == 2U);
    CHECK(binfo.ro_locked == true);
    CHECK(binfo.pa_w == 40U);
    CHECK((binfo.first_slot_pa & (OPENNPU_SEG_SIZE - 1ULL)) == 0ULL);

    /* Post-lock mutation attempt MUST be rejected */
    struct ggml_tensor tw, tx, ty;
    init_tensor_2d(&tw, GGML_TYPE_Q4_0, 512, 256, wb, 0U);
    init_tensor_2d(&tx, GGML_TYPE_F32,  512, 1,   cb, 0U);
    init_tensor_2d(&ty, GGML_TYPE_F32,  256, 1,   cb, 4096U);
    uint8_t dummy[16] = { 0 };
    ggml_backend_tensor_set(&tw, dummy, 0U, sizeof(dummy));
    CHECK(ggml_backend_opennpu_buffer_get_info(wb, &binfo));
    CHECK(binfo.ro_write_rejects >= 1ULL);

    /* Dispatch 4 decode steps: decode_weight_sync_calls MUST remain 0 */
    ty.op = GGML_OP_MUL_MAT; ty.src[0] = &tw; ty.src[1] = &tx;
    struct ggml_tensor *nodes[1] = { &ty };
    struct ggml_cgraph g;
    memset(&g, 0, sizeof(g));
    g.size = 1; g.n_nodes = 1; g.nodes = nodes; g.uid = 301ULL;
    CHECK(ggml_backend_opennpu_bind_fixture_for_graph(be, fdir, &g, 4U, 0.4) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_graph_compute(be, &g) == GGML_STATUS_SUCCESS);

    ggml_opennpu_telemetry_t tel;
    CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
    CHECK(tel.decode_weight_sync_calls == 0ULL);
    CHECK(tel.last_fixture_parity_ok == true);

    ggml_backend_buffer_free(cb);
    ggml_backend_buffer_free(wb);
    ggml_backend_free(be);

    g_tests_passed++;
    printf("[PASS] test_multislot_ro_weights_qwen3 (32 MiB 2-slot 40-bit RO=1 + 0 decode weight syncs)\n");
}

/* =========================================================================
 * Test 9: Zero-Copy 4 KiB Head-Major KV-Cache Paging Pool
 * ========================================================================= */
static void test_zero_copy_kv_page_pool(void) {
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode = true;
    cfg.enable_ina226 = false;
    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CHECK(be != NULL);

    ggml_backend_buffer_t wb = ggml_backend_opennpu_alloc_buffer(
        be, 16U * 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t kvb = ggml_backend_opennpu_alloc_buffer(
        be, 16U * 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    CHECK(wb != NULL && kvb != NULL);

    /* Negative control 1: RO/weight buffer rejected */
    ggml_opennpu_kv_page_pool_t *bad_pool = NULL;
    CHECK(ggml_backend_opennpu_kv_page_pool_create(be, wb, 8U, &bad_pool) == GGML_OPENNPU_ERR_RO_LOCKED);
    CHECK(bad_pool == NULL);

    /* Negative control 2: oversized max_pages (> 4096 pages in 16 MiB) rejected */
    CHECK(ggml_backend_opennpu_kv_page_pool_create(be, kvb, 4097U, &bad_pool) == GGML_OPENNPU_ERR_BOUNDS);
    CHECK(bad_pool == NULL);

    /* Create valid 4-page pool for exhaustion & eviction testing */
    ggml_opennpu_kv_page_pool_t *pool = NULL;
    CHECK(ggml_backend_opennpu_kv_page_pool_create(be, kvb, 4U, &pool) == GGML_OPENNPU_OK);
    CHECK(pool != NULL);

    ggml_opennpu_kv_page_t p0, p1, p2, p3, p4;
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p0) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p1) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p2) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p3) == GGML_OPENNPU_OK);
    /* Pool exhaustion returns NOMEM */
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p4) == GGML_OPENNPU_ERR_NOMEM);

    CHECK(p0.capacity_bytes == GGML_OPENNPU_KV_PAGE_BYTES);
    CHECK((p0.dev_va & 0xFFFULL) == 0ULL && (p0.phys_addr & 0xFFFULL) == 0ULL);
    CHECK(p1.dev_va == p0.dev_va + 4096ULL);

    /* Advance before bind MUST fail closed */
    CHECK(ggml_backend_opennpu_kv_page_pool_advance(pool, &p0, 64U) == GGML_OPENNPU_ERR_ARG);

    /* Bind unique (layer, is_v, head, logical_page); duplicate rejected */
    CHECK(ggml_backend_opennpu_kv_page_pool_bind(pool, &p0, 0U, false, 0U, 0U) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_kv_page_pool_bind(pool, &p1, 0U, false, 0U, 0U) == GGML_OPENNPU_ERR_ARG);
    CHECK(ggml_backend_opennpu_kv_page_pool_bind(pool, &p1, 0U, true,  0U, 0U) == GGML_OPENNPU_OK);

    /* Head-major lookup returns verified slot_idx, dev_va, and phys_addr */
    ggml_opennpu_kv_page_t found;
    CHECK(ggml_backend_opennpu_kv_page_pool_lookup(pool, 0U, false, 0U, 0U, &found) == GGML_OPENNPU_OK);
    CHECK(found.page_idx == p0.page_idx && found.dev_va == p0.dev_va && found.phys_addr == p0.phys_addr);
    CHECK(ggml_backend_opennpu_kv_page_pool_lookup(pool, 9U, false, 0U, 0U, &found) == GGML_OPENNPU_ERR_BOUNDS);

    /* Advance bytes_used up to 4096; +1 overflow rejected */
    CHECK(ggml_backend_opennpu_kv_page_pool_advance(pool, &p0, 2048U) == GGML_OPENNPU_OK);
    CHECK(p0.bytes_used == 2048U);
    CHECK(ggml_backend_opennpu_kv_page_pool_advance(pool, &p0, 2048U) == GGML_OPENNPU_OK);
    CHECK(p0.bytes_used == 4096U);
    CHECK(ggml_backend_opennpu_kv_page_pool_advance(pool, &p0, 1U) == GGML_OPENNPU_ERR_BOUNDS);

    /* Check telemetry invariants: kv_pages_live == 4, kv_host_copy_bytes == 0 */
    ggml_opennpu_telemetry_t tel;
    CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
    CHECK(tel.kv_pages_live == 4ULL);
    CHECK(tel.kv_host_copy_bytes == 0ULL);

    /* Save stale copy of p0, evict p0, verify double-evict & stale-handle rejected */
    ggml_opennpu_kv_page_t p0_stale = p0;
    CHECK(ggml_backend_opennpu_kv_page_pool_evict(pool, &p0) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_opennpu_kv_page_pool_evict(pool, &p0) == GGML_OPENNPU_ERR_ARG);
    CHECK(ggml_backend_opennpu_kv_page_pool_evict(pool, &p0_stale) == GGML_OPENNPU_ERR_ARG);
    CHECK(ggml_backend_opennpu_kv_page_pool_advance(pool, &p0_stale, 64U) == GGML_OPENNPU_ERR_ARG);

    /* Re-allocate freed slot: generation must increment */
    CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool, &p4) == GGML_OPENNPU_OK);
    CHECK(p4.page_idx == p0_stale.page_idx);
    CHECK(p4.generation == p0_stale.generation + 1U);

    /* Multi-slot (32 MiB = 2 slots) KV pool + SegMMU entry correspondence + graph consumption */
    ggml_backend_buffer_t kvb2 = ggml_backend_opennpu_alloc_buffer(
        be, 32U * 1024U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    CHECK(kvb2 != NULL);
    ggml_opennpu_kv_page_pool_t *pool2 = NULL;
    CHECK(ggml_backend_opennpu_kv_page_pool_create(be, kvb2, 4098U, &pool2) == GGML_OPENNPU_OK);
    ggml_opennpu_kv_page_t last_pg;
    memset(&last_pg, 0, sizeof(last_pg));
    for (uint32_t i = 0U; i < 4098U; ++i) {
        CHECK(ggml_backend_opennpu_kv_page_pool_alloc(pool2, &last_pg) == GGML_OPENNPU_OK);
    }
    /* Page 4097 resides in slot 1 (mmu_entry == 1 == dev_va >> 24) */
    CHECK(last_pg.slot_idx == 1U && last_pg.mmu_entry == 1U);
    CHECK((last_pg.dev_va >> OPENNPU_SEG_SHIFT) == 1ULL);
    CHECK(ggml_backend_opennpu_kv_page_pool_bind(pool2, &last_pg, 2U, true, 3U, 1U) == GGML_OPENNPU_OK);
    ggml_opennpu_kv_page_t looked;
    CHECK(ggml_backend_opennpu_kv_page_pool_lookup(pool2, 2U, true, 3U, 1U, &looked) == GGML_OPENNPU_OK);
    CHECK(looked.slot_idx == 1U && looked.mmu_entry == 1U && looked.dev_va == last_pg.dev_va);

    /* Consume bound KV page directly inside ggml_backend_graph_compute with distinguishable values */
    struct ggml_tensor tkv_in, tkv_b, tkv_out;
    init_tensor_2d(&tkv_in,  GGML_TYPE_F32, 64, 1, kvb2, (size_t)looked.dev_va);
    init_tensor_2d(&tkv_b,   GGML_TYPE_F32, 64, 1, kvb2, 0U);
    init_tensor_2d(&tkv_out, GGML_TYPE_F32, 64, 1, kvb2, 4096U);
    float in_vals[64], b_vals[64], out_vals[64];
    for (int i = 0; i < 64; ++i) {
        in_vals[i] = 10.5f + (float)i;
        b_vals[i]  = 2.25f;
    }
    ggml_backend_tensor_set(&tkv_in, in_vals, 0U, sizeof(in_vals));
    ggml_backend_tensor_set(&tkv_b,  b_vals,  0U, sizeof(b_vals));
    tkv_out.op = GGML_OP_ADD; tkv_out.src[0] = &tkv_in; tkv_out.src[1] = &tkv_b;
    struct ggml_tensor *knodes[1] = { &tkv_out };
    struct ggml_cgraph kg;
    memset(&kg, 0, sizeof(kg));
    kg.size = 1; kg.n_nodes = 1; kg.nodes = knodes; kg.uid = 909ULL;
    CHECK(ggml_backend_graph_compute(be, &kg) == GGML_STATUS_SUCCESS);

    /* Independently verify programmed SegMMU table translates looked.dev_va (0x01001000) -> slot1 PA + 0x1000 */
    CHECK(looked.dev_va == 0x01001000ULL);
    uint64_t slot1_base_pa = 0ULL;
    uint64_t translated_pa = 0ULL;
    CHECK(ggml_backend_opennpu_mmu_translate_va(be, 0x01000000ULL, &slot1_base_pa));
    CHECK((slot1_base_pa & (OPENNPU_SEG_SIZE - 1ULL)) == 0ULL);
    CHECK(ggml_backend_opennpu_mmu_translate_va(be, looked.dev_va, &translated_pa));
    CHECK(translated_pa == slot1_base_pa + 0x1000ULL);
    CHECK(translated_pa == looked.phys_addr);

    /* Verify exact computed ADD output from slot 1 + slot 0 tensors */
    ggml_backend_tensor_get(&tkv_out, out_vals, 0U, sizeof(out_vals));
    for (int i = 0; i < 64; ++i) {
        CHECK(fabsf(out_vals[i] - (12.75f + (float)i)) < 1e-5f);
    }
    CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
    CHECK(tel.kv_host_copy_bytes == 0ULL);

    ggml_backend_opennpu_kv_page_pool_destroy(pool2);
    ggml_backend_buffer_free(kvb2);

    ggml_backend_opennpu_kv_page_pool_destroy(pool);
    CHECK(ggml_backend_opennpu_get_telemetry(be, &tel));
    CHECK(tel.kv_pages_live == 0ULL);
    CHECK(tel.kv_host_copy_bytes == 0ULL);

    ggml_backend_buffer_free(kvb);
    ggml_backend_buffer_free(wb);
    ggml_backend_free(be);

    g_tests_passed++;
    printf("[PASS] test_zero_copy_kv_page_pool (4KiB RW-only + unique bind + bounds + gen-checked evict + 0 host copies)\n");
}

/* Test 10. Illegal transactions must be attempted only through mock-only APIs. */
static void mock_owned_done(ggml_backend_t be) {
    uint32_t status;
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_TABLE_ADDR, 0x1000U) == 0);
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_PAGE_COUNT, 1U) == 0);
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_TASK_TAG, 7U) == 0);
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 1U) == 0);
    CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_STATUS, &status) == 0 && status == 3U);
    CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_DONE_TAG, &status) == 0 && status == 7U);
}

static void test_mock_register_guards(void) {
    ggml_backend_t be = init_mock_backend(OPENNPU_MEM_BACKEND_DRIVER);
    uint32_t status;
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 2U) == -1);
    CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_STATUS, &status) == 0);
    CHECK((status & OPENNPU_CORE_STAT_REJECTED) != 0U);
    CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_STATUS, 0U) == -1);
    CHECK(ggml_backend_opennpu_mock_write(be, 0x0FCU, 0U) == -1);
    ggml_opennpu_mmio_t first;
    CHECK(ggml_backend_opennpu_mock_log(be, &first, 1U) >= 4U);
    CHECK(first.write && first.off == OPENNPU_CORE_REG_CTRL && first.val == 2U && first.rc == -1);
    ggml_backend_free(be);

    for (int locked = 0; locked < 2; ++locked) {
        be = init_mock_backend(OPENNPU_MEM_BACKEND_DRIVER);
        mock_owned_done(be);
        if (locked) {
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_TABLE_ADDR, 0x2000U) == -1);
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_PAGE_COUNT, 2U) == -1);
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_TASK_TAG, 8U) == -1);
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 1U) == -1);
        } else {
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 2U) == 0);
            CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_STATUS, &status) == 0 && status == 0U);
            CHECK(ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 2U) == -1);
        }
        CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_STATUS, &status) == 0);
        CHECK((status & OPENNPU_CORE_STAT_REJECTED) != 0U);
        ggml_backend_free(be);
    }
    const uint32_t forbidden_ack[] = {0x07U, 0x13U}; /* fatal or ACK still pending */
    for (size_t i = 0; i < sizeof(forbidden_ack) / sizeof(forbidden_ack[0]); ++i) {
        ggml_opennpu_config_t cfg;
        ggml_backend_opennpu_config_default(&cfg);
        cfg.mock_mode = true;
        cfg.enable_ina226 = false;
        cfg.mock_initial_status = forbidden_ack[i];
        be = ggml_backend_opennpu_init_with_config(&cfg);
        CHECK(be != NULL && ggml_backend_opennpu_mock_write(be, OPENNPU_CORE_REG_CTRL, 2U) == -1);
        CHECK(ggml_backend_opennpu_mock_read(be, OPENNPU_CORE_REG_STATUS, &status) == 0);
        CHECK(status == (forbidden_ack[i] | OPENNPU_CORE_STAT_REJECTED));
        ggml_backend_free(be);
    }
    g_tests_passed++;
    printf("[PASS] test_mock_register_guards (idle/double ACK, locked writes, RO and unmapped)\n");
}

static uint32_t read_in_range(const ggml_opennpu_mmio_t *log, size_t begin, size_t end, uint32_t off) {
    for (size_t i = begin; i < end; ++i) {
        if (!log[i].write && log[i].off == off) return log[i].val;
    }
    fprintf(stderr, "Missing mock CSR read 0x%03x in [%zu, %zu)\n", (unsigned)off, begin, end);
    exit(1);
}

static void check_clean_gate(const ggml_opennpu_mmio_t *log, size_t begin, size_t end) {
    CHECK((read_in_range(log, begin, end, OPENNPU_CORE_REG_STATUS) & 0x1FU) == 0U);
    CHECK((read_in_range(log, begin, end, OPENNPU_MMU_REG_STATUS) & 0x407U) == 0x400U);
    CHECK(read_in_range(log, begin, end, OPENNPU_CORE_REG_FIRST_ERR_DIAG) == 0U);
}

/* Check each graph independently, including every failed/retried write. */
static size_t check_dispatch_trace(ggml_backend_t be, size_t begin, bool start, bool ack, bool reuse,
                                   const ggml_opennpu_config_t *cfg,
                                   const ggml_opennpu_telemetry_t *tel) {
    ggml_opennpu_mmio_t log[GGML_OPENNPU_MOCK_LOG_CAP];
    size_t n = ggml_backend_opennpu_mock_log(be, log, GGML_OPENNPU_MOCK_LOG_CAP);
    CHECK(n > begin && n <= GGML_OPENNPU_MOCK_LOG_CAP);
    const uint32_t order[] = {OPENNPU_CORE_REG_TABLE_ADDR, OPENNPU_CORE_REG_PAGE_COUNT, OPENNPU_CORE_REG_TASK_TAG,
                              OPENNPU_CORE_REG_CTRL, OPENNPU_CORE_REG_CTRL};
    /* q4_0_gemv_t1/task.json, followed by START and the sole permitted ACK. */
    const uint32_t values[] = {24512U, 1U, 17921U, 1U, 2U};
    size_t first_mmu = n, last_mmu = n, core[5] = {0}, count = 0U;
    for (size_t i = begin; i < n; ++i) {
        bool injected_failure = log[i].write && log[i].off == OPENNPU_CORE_REG_CTRL &&
            ((cfg->mock_inject_start_fail && log[i].val == 1U) ||
             (cfg->mock_inject_ack_fail && log[i].val == 2U));
        CHECK(log[i].rc == (injected_failure ? -1 : 0));
        if (!log[i].write) continue;
        if (log[i].off >= OPENNPU_MMU_REG_ID) {
            CHECK(count == 0U);
            if (log[i].off == OPENNPU_MMU_REG_CTRL) CHECK((log[i].val & 8U) == 0U);
            if (first_mmu == n) first_mmu = i;
            last_mmu = i;
        } else {
            CHECK(count < 5U && log[i].off == order[count] && log[i].val == values[count]);
            core[count++] = i;
        }
    }
    CHECK(count == (start ? (ack ? 5U : 4U) : 0U));
    if (!start) {
        if (cfg->mock_inject_dma_begin_fail) {
            CHECK(first_mmu < n);
            check_clean_gate(log, begin, first_mmu);
        } else {
            CHECK(first_mmu == n);
        }
        return n;
    }
    if (reuse) {
        /* HAL must skip identical tables, while still gating every START. */
        CHECK(first_mmu == n && last_mmu == n);
        check_clean_gate(log, begin, core[0]);
    } else {
        CHECK(first_mmu < n && last_mmu < core[0]);
        check_clean_gate(log, begin, first_mmu);
        check_clean_gate(log, last_mmu + 1U, core[0]);
    }

    size_t pre = core[3] + 1U;
    size_t limit = ack ? core[4] : n;
    CHECK(read_in_range(log, pre, limit, OPENNPU_CORE_REG_STATUS) == tel->last_core_status);
    CHECK(read_in_range(log, pre, limit, OPENNPU_MMU_REG_STATUS) == tel->last_mmu_status);
    CHECK(read_in_range(log, pre, limit, OPENNPU_CORE_REG_DONE_TAG) == tel->last_done_tag);
    CHECK(read_in_range(log, pre, limit, OPENNPU_CORE_REG_DONE_STATUS) == tel->last_done_status);
    CHECK(read_in_range(log, pre, limit, OPENNPU_CORE_REG_FIRST_ERR_DIAG) == tel->last_first_err_diag);
    uint32_t lo = read_in_range(log, pre, limit, OPENNPU_CORE_REG_CYCLES_LO);
    uint32_t hi = read_in_range(log, pre, limit, OPENNPU_CORE_REG_CYCLES_HI);
    CHECK((((uint64_t)hi << 32) | lo) == tel->last_step_cycles);
    if (tel->last_mmu_status & OPENNPU_MMU_STAT_FAULT) {
        CHECK(read_in_range(log, pre, limit, OPENNPU_MMU_REG_FAULT_VA) == 0x1000U);
    }
    if (!ack) return n;

    CHECK(tel->last_core_status == 0x03U && tel->last_done_tag == values[2]);
    if (cfg->mock_inject_ack_fail) return n;
    size_t post = core[4] + 1U;
    uint32_t pending = 0U, inflight = 0U;
    bool idle = false, drained = false;
    for (size_t i = post; i < n; ++i) {
        if (log[i].off == OPENNPU_CORE_REG_STATUS) {
            if (log[i].val == 0x13U) ++pending;
            else if (log[i].val == 0U) idle = true;
            else CHECK(false);
        }
        if (log[i].off == OPENNPU_MMU_REG_STATUS) {
            if (log[i].val & OPENNPU_MMU_STAT_INFLIGHT) ++inflight;
            if (idle && (log[i].val & 0x407U) == 0x400U) drained = true;
        }
    }
    if (cfg->mock_ack_delay_reads) CHECK(pending > 0U);
    if (cfg->mock_inflight_reads) CHECK(inflight > 0U);
    if (cfg->mock_inject_late_mmu_fault) {
        CHECK(read_in_range(log, post, n, OPENNPU_MMU_REG_FAULT_VA) == 0x2000U);
    }
    if (tel->dma_quiescent || cfg->mock_inject_dma_end_fail) {
        CHECK(idle && drained && (tel->last_post_core_status & 0x1FU) == 0U);
        CHECK((tel->last_post_mmu_status & 0x407U) == 0x400U);
        (void)read_in_range(log, post, n, OPENNPU_CORE_REG_FIRST_ERR_DIAG);
    }
    return n;
}

enum dispatch_result {
    PRE_ARM_REFUSED, BEGIN_FAILED, NO_ACK, DRAIN_FAILED, END_FAILED, TASK_FAILED, TASK_OK
};

static void check_no_writes(ggml_backend_t be, size_t begin) {
    ggml_opennpu_mmio_t log[GGML_OPENNPU_MOCK_LOG_CAP];
    size_t n = ggml_backend_opennpu_mock_log(be, log, GGML_OPENNPU_MOCK_LOG_CAP);
    CHECK(n >= begin && n <= GGML_OPENNPU_MOCK_LOG_CAP);
    for (size_t i = begin; i < n; ++i) CHECK(!log[i].write);
}

static void exercise_dispatch(const char *root, ggml_opennpu_config_t cfg, enum dispatch_result result) {
    struct mock_gemv m;
    open_mock_gemv(&m, root, &cfg);
    check_no_writes(m.be, 0U);
    bool ok = result == TASK_OK;
    bool started = result != PRE_ARM_REFUSED && result != BEGIN_FAILED;
    bool ack = started && result != NO_ACK;
    bool lease_held = result == NO_ACK || result == DRAIN_FAILED || result == END_FAILED;
    size_t pos = ggml_backend_opennpu_mock_log(m.be, NULL, 0U);
    ggml_opennpu_telemetry_t t = {0};
    for (unsigned i = 1; i <= (ok ? 2U : 1U); ++i) {
        CHECK(ggml_backend_graph_compute(m.be, &m.graph) == (ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED));
        CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t));
        pos = check_dispatch_trace(m.be, pos, started, ack, i > 1U, &cfg, &t);
        CHECK(t.dma_begins == (started ? i : 0U));
        CHECK(t.dma_ends == ((ok || result == TASK_FAILED) ? i : 0U));
        CHECK(t.dma_lease_held == lease_held && t.dma_quiescent == !lease_held);
        CHECK(t.last_fixture_parity_ok == ok);
        if (ok) {
            CHECK(!t.hw_faulted && t.fixture_bound && t.last_run_status == OPENNPU_RUN_OK);
            CHECK(t.graphs_computed == i && t.total_cycles == i * t.last_step_cycles);
            CHECK(t.last_step_cycles > 0U && strlen(t.last_output_sha256) == 64U);
            char hash[65];
            opennpu_sha256_hex(m.y.data, 256U * sizeof(float), hash);
            CHECK(strcmp(hash, t.last_output_sha256) == 0 && strcmp(hash, t.last_expected_sha256) == 0);
        } else {
            CHECK(t.last_error == GGML_OPENNPU_ERR_EXEC && t.last_run_status != OPENNPU_RUN_OK);
            CHECK(t.last_output_sha256[0] == '\0' && t.graphs_computed == 0U);
            for (size_t j = 0; j < 256U * sizeof(float); ++j) CHECK(((uint8_t *)m.y.data)[j] == 0xA5U);
        }
    }
    if (!started || result == END_FAILED || cfg.mock_inject_start_fail || cfg.mock_inject_ack_fail)
        CHECK(t.last_run_status == OPENNPU_RUN_ERR_IO);
    if (result == PRE_ARM_REFUSED) {
        CHECK(t.last_core_status == cfg.mock_initial_status && t.hw_faulted);
        CHECK(ggml_backend_opennpu_recover_quiescence(m.be) != GGML_OPENNPU_OK);
        check_no_writes(m.be, pos);
    }
    if (cfg.mock_inject_wrong_tag && !cfg.mock_inject_timeout) CHECK(t.last_done_tag != 17921U);
    if (cfg.mock_inject_rejected) CHECK((t.last_core_status & OPENNPU_CORE_STAT_REJECTED) != 0U);
    if (cfg.mock_inject_fatal) CHECK((t.last_core_status & OPENNPU_CORE_STAT_FATAL) != 0U);
    if (cfg.mock_inject_pre_ack_mmu_fault || cfg.mock_inject_late_mmu_fault) {
        uint32_t raw = cfg.mock_inject_late_mmu_fault ? t.last_post_mmu_status : t.last_mmu_status;
        CHECK((raw & OPENNPU_MMU_STAT_FAULT) != 0U && ((raw >> 3) & 0x3FU) > 1U);
        CHECK(t.mmu_faults == 1U && t.last_fault_mmu_status == raw);
        CHECK(t.mmu_fault_va == (cfg.mock_inject_late_mmu_fault ? 0x2000U : 0x1000U));
    }
    if (result == TASK_FAILED) {
        CHECK(!t.hw_faulted && t.fixture_bound);
        CHECK(t.last_done_status == cfg.mock_inject_done_status);
        CHECK(t.last_first_err_diag == cfg.mock_inject_first_err_diag);
        if (cfg.mock_inject_late_diag) CHECK(t.last_late_diag == cfg.mock_inject_late_diag);
        CHECK(t.last_run_status == OPENNPU_RUN_ERR_CORE_STATUS || t.last_run_status == OPENNPU_RUN_ERR_CORE_FATAL);
        if (t.last_late_diag) {
            /* A sticky diagnostic defeats the *next* pre-arm gate without any CSR write. */
            CHECK(ggml_backend_graph_compute(m.be, &m.graph) == GGML_STATUS_FAILED);
            CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t));
            CHECK(t.last_run_status == OPENNPU_RUN_ERR_IO && !t.dma_lease_held && t.dma_begins == 1U);
            check_no_writes(m.be, pos);
        }
    }
    if (lease_held) {
        CHECK(t.hw_faulted && !t.fixture_bound);
        CHECK(ggml_backend_graph_compute(m.be, &m.graph) == GGML_STATUS_FAILED);
        ggml_backend_opennpu_unbind_fixture(m.be);
        CHECK(ggml_backend_opennpu_bind_fixture_for_graph(m.be, m.dir, &m.graph, 1U, 0.1) != GGML_OPENNPU_OK);
        if (cfg.mock_inject_timeout) CHECK(ggml_backend_opennpu_mock_complete(m.be) == 0);
        CHECK(ggml_backend_opennpu_recover_quiescence(m.be) != GGML_OPENNPU_OK);
        check_no_writes(m.be, pos);
        CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t));
        CHECK(t.hw_faulted && t.dma_lease_held && t.dma_ends == 0U);
        CHECK(t.dma_end_attempts == (result == END_FAILED ? 1U : 0U));
    }
    close_mock_gemv(&m);
}

static void test_rtl_dispatch(const char *root) {
    ggml_opennpu_config_t clean, cfg;
    ggml_backend_opennpu_config_default(&clean);
    clean.mock_mode = true;
    clean.mem_backend = OPENNPU_MEM_BACKEND_DRIVER;
    clean.enable_ina226 = false;
    /* An unrelated mock device with a stale DONE must not be ACKed or
     * drained when another independent backend completes two good graphs. */
    struct mock_gemv stale;
    cfg = clean;
    cfg.mock_initial_status = 0x03U;
    open_mock_gemv(&stale, root, &cfg);
    CHECK(ggml_backend_graph_compute(stale.be, &stale.graph) == GGML_STATUS_FAILED);
    exercise_dispatch(root, clean, TASK_OK);
    uint32_t status;
    CHECK(ggml_backend_opennpu_mock_read(stale.be, OPENNPU_CORE_REG_STATUS, &status) == 0 && status == 0x03U);
    check_no_writes(stale.be, 0U);
    close_mock_gemv(&stale);

    cfg = clean;
    cfg.mock_ack_delay_reads = 3U;
    cfg.mock_inflight_reads = 2U;
    exercise_dispatch(root, cfg, TASK_OK);

    /* Simulate a previous owner whose ACK retired core, leaving an
     * independent MMU fault or outstanding transaction. */
    for (int fault = 0; fault < 2; ++fault) {
        cfg = clean;
        cfg.mock_inject_pre_ack_mmu_fault = fault != 0;
        cfg.mock_inflight_reads = fault ? 0U : UINT32_MAX;
        open_mock_gemv(&stale, root, &cfg);
        mock_owned_done(stale.be);
        CHECK(ggml_backend_opennpu_mock_write(stale.be, OPENNPU_CORE_REG_CTRL, 2U) == 0);
        size_t pos = ggml_backend_opennpu_mock_log(stale.be, NULL, 0U);
        CHECK(ggml_backend_graph_compute(stale.be, &stale.graph) == GGML_STATUS_FAILED);
        ggml_opennpu_telemetry_t t;
        CHECK(ggml_backend_opennpu_get_telemetry(stale.be, &t));
        CHECK(t.last_run_status == OPENNPU_RUN_ERR_IO && t.last_core_status == 0U);
        CHECK(t.last_mmu_status & (fault ? OPENNPU_MMU_STAT_FAULT : OPENNPU_MMU_STAT_INFLIGHT));
        CHECK(t.dma_begins == 0U && t.dma_ends == 0U && !t.dma_lease_held);
        check_no_writes(stale.be, pos);
        close_mock_gemv(&stale);
    }

    const uint32_t dirty[] = {0x01U, 0x02U, 0x03U, 0x04U, 0x08U, 0x10U, 0x13U};
    for (size_t i = 0; i < sizeof(dirty) / sizeof(dirty[0]); ++i) {
        cfg = clean;
        cfg.mock_initial_status = dirty[i];
        exercise_dispatch(root, cfg, PRE_ARM_REFUSED);
    }
    cfg = clean;
    cfg.mock_missing_init = true;
    exercise_dispatch(root, cfg, PRE_ARM_REFUSED);
    cfg = clean;
    cfg.mock_mmu_busy = true;
    exercise_dispatch(root, cfg, PRE_ARM_REFUSED);
    cfg = clean;
    cfg.mock_inject_done_status = 0x1001U;
    exercise_dispatch(root, cfg, TASK_FAILED);
    cfg = clean;
    cfg.mock_inject_first_err_diag = 0xCAFE0098U;
    exercise_dispatch(root, cfg, TASK_FAILED);
    cfg = clean;
    cfg.mock_inject_late_diag = 0xBADC0098U;
    exercise_dispatch(root, cfg, TASK_FAILED);
    cfg = clean;
    cfg.mock_inject_dma_begin_fail = true;
    exercise_dispatch(root, cfg, BEGIN_FAILED);
    cfg = clean;
    cfg.mock_inject_dma_end_fail = true;
    exercise_dispatch(root, cfg, END_FAILED);
    cfg = clean;
    cfg.mock_inject_start_fail = true;
    exercise_dispatch(root, cfg, NO_ACK);
    cfg = clean;
    cfg.mock_inject_ack_fail = true;
    exercise_dispatch(root, cfg, DRAIN_FAILED);
    cfg = clean;
    cfg.mock_inject_rejected = true;
    exercise_dispatch(root, cfg, NO_ACK);
    cfg = clean;
    cfg.mock_inject_wrong_tag = true;
    exercise_dispatch(root, cfg, NO_ACK);
    cfg.mock_inject_timeout = true;
    exercise_dispatch(root, cfg, NO_ACK); /* Late DONE also has the wrong tag. */
    cfg = clean;
    cfg.mock_inject_fatal = true;
    exercise_dispatch(root, cfg, NO_ACK);
    cfg = clean;
    cfg.mock_inject_pre_ack_mmu_fault = true;
    exercise_dispatch(root, cfg, DRAIN_FAILED);
    cfg = clean;
    cfg.mock_inject_late_mmu_fault = true;
    exercise_dispatch(root, cfg, DRAIN_FAILED);
    cfg = clean;
    cfg.mock_ack_delay_reads = UINT32_MAX;
    exercise_dispatch(root, cfg, DRAIN_FAILED);
    cfg = clean;
    cfg.mock_inflight_reads = UINT32_MAX;
    exercise_dispatch(root, cfg, DRAIN_FAILED);

    g_tests_passed++;
    printf("[PASS] test_rtl_dispatch (clean gates, BUSY|DONE, delayed ACK/inflight, consecutive graphs, "
           "DMA/START/ACK failures, wrong tag, rejected, fatal, early/late diagnostics and MMU faults, drain timeout)\n");
}

static void *compute_twice(void *arg) {
    struct mock_gemv *m = arg;
    for (unsigned i = 0; i < 2; ++i)
        CHECK(ggml_backend_graph_compute(m->be, &m->graph) == GGML_STATUS_SUCCESS);
    return NULL;
}

static void test_serialization_and_recovery(const char *root) {
    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode = true;
    cfg.enable_ina226 = false;
    struct mock_gemv m;
    ggml_opennpu_telemetry_t t;
    open_mock_gemv(&m, root, &cfg);
    pthread_t workers[2];
    for (unsigned i = 0; i < 2; ++i)
        CHECK(pthread_create(&workers[i], NULL, compute_twice, &m) == 0);
    for (unsigned i = 0; i < 2; ++i) CHECK(pthread_join(workers[i], NULL) == 0);
    CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t));
    CHECK(t.graphs_computed == 4U && t.dma_begins == 4U && t.dma_ends == 4U);
    CHECK(t.last_fixture_parity_ok && !t.hw_faulted && !t.dma_lease_held);
    char hash[65];
    opennpu_sha256_hex(m.y.data, 1024U, hash);
    CHECK(strcmp(hash, t.last_expected_sha256) == 0);
    close_mock_gemv(&m);

    /* END is safe only when the pending drain eventually finishes. Recovery
     * has no authority to repeat the ACK or to publish the late output. */
    cfg.mock_ack_delay_reads = 65U;
    open_mock_gemv(&m, root, &cfg);
    CHECK(ggml_backend_graph_compute(m.be, &m.graph) == GGML_STATUS_FAILED);
    size_t pos = ggml_backend_opennpu_mock_log(m.be, NULL, 0U);
    CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t) && t.dma_end_attempts == 0U);
    CHECK(t.last_post_core_status == 0x13U && t.dma_lease_held);
    CHECK(ggml_backend_opennpu_recover_quiescence(m.be) == GGML_OPENNPU_OK);
    check_no_writes(m.be, pos);
    CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t) && t.dma_ends == 1U);
    CHECK(!t.hw_faulted && !t.fixture_bound && !t.last_output_sha256[0]);
    close_mock_gemv(&m);

    cfg.mock_ack_delay_reads = 0U;
    cfg.mock_cycles_override = UINT64_MAX;
    open_mock_gemv(&m, root, &cfg);
    CHECK(ggml_backend_opennpu_bind_fixture_for_graph(m.be, m.dir, &m.graph, 2U, 0.1) == GGML_OPENNPU_OK);
    CHECK(ggml_backend_graph_compute(m.be, &m.graph) == GGML_STATUS_FAILED);
    CHECK(ggml_backend_opennpu_get_telemetry(m.be, &t));
    CHECK(t.last_run_status == OPENNPU_RUN_ERR_CORE_FATAL && t.dma_quiescent && !t.hw_faulted);
    CHECK(t.dma_ends == 2U && t.dma_end_attempts == 2U && t.total_cycles == 0U);
    CHECK(t.last_done_tag == 17922U && !t.last_output_sha256[0] && t.last_step_cycles == UINT64_MAX);
    close_mock_gemv(&m);
    g_tests_passed++;
    printf("[PASS] test_serialization_and_recovery (same-backend calls, delayed drain, overflow)\n");
}

int main(int argc, char **argv) {
    const char *fixtures_root = (argc > 1 && argv[1] && argv[1][0] != '\0') ? argv[1] : "fixtures";
    test_registration_and_discovery();
    test_q4_0_load_repack_and_ro_lock(fixtures_root);
    test_supports_op_dispatch_table();
    test_unbound_mock_w4_gemv_and_micro_ops(fixtures_root);
    test_e2e_fixtures_and_ina226(fixtures_root);
    test_fault_injection_and_quarantine_recovery(fixtures_root);
    test_6port_cap_and_first_err_diag(fixtures_root);
    test_multislot_ro_weights_qwen3(fixtures_root);
    test_zero_copy_kv_page_pool();
    test_mock_register_guards();
    test_rtl_dispatch(fixtures_root);
    test_serialization_and_recovery(fixtures_root);
    printf("\nALL %d/12 ggml-opennpu TESTS PASSED (0 errors)\n", g_tests_passed);
    return 0;
}
