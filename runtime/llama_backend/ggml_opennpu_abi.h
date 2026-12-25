#ifndef GGML_OPENNPU_ABI_H
#define GGML_OPENNPU_ABI_H

/*
 * Self-contained ggml backend interface ABI shim for OpenNPU (ZCU102 NPU).
 *
 * Matches upstream llama.cpp ggml (GGML_BACKEND_API_VERSION 3):
 *   - ggml/include/ggml.h
 *   - ggml/include/ggml-backend.h
 *   - ggml/src/ggml-backend-impl.h
 *
 * Build modes:
 *   1. Standalone (default): defines exact ABI-compatible structs, enums, and
 *      dispatch wrappers with zero external submodule dependencies.
 *   2. Upstream llama.cpp (-DOPENNPU_USE_UPSTREAM_GGML): includes real upstream
 *      ggml headers directly for drop-in ggml/src/ggml-opennpu/ integration.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef OPENNPU_USE_UPSTREAM_GGML

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#else /* !OPENNPU_USE_UPSTREAM_GGML */

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define GGML_API
#define GGML_BACKEND_API extern
#else
#define GGML_API
#define GGML_BACKEND_API extern
#endif

#define GGML_MAX_DIMS            4
#define GGML_MAX_SRC             10
#define GGML_MAX_OP_PARAMS       64
#define GGML_MAX_NAME            64
#define GGML_BACKEND_API_VERSION 3

typedef uint8_t ggml_guid[16];
typedef ggml_guid *ggml_guid_t;
typedef uint16_t ggml_fp16_t;

enum ggml_status {
    GGML_STATUS_ALLOC_FAILED = -2,
    GGML_STATUS_FAILED       = -1,
    GGML_STATUS_SUCCESS      = 0,
    GGML_STATUS_ABORTED      = 1
};

enum ggml_type {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
    GGML_TYPE_MXFP4   = 39,
    GGML_TYPE_NVFP4   = 40,
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_Q2_0    = 42,
    GGML_TYPE_F8_E4M3 = 43,
    GGML_TYPE_COUNT   = 44
};

enum ggml_op {
    GGML_OP_NONE = 0,

    GGML_OP_DUP,
    GGML_OP_ADD,
    GGML_OP_ADD_ID,
    GGML_OP_ACC,
    GGML_OP_SUB,
    GGML_OP_MUL,
    GGML_OP_DIV,
    GGML_OP_SQR,
    GGML_OP_SQRT,
    GGML_OP_LOG,
    GGML_OP_SIN,
    GGML_OP_COS,
    GGML_OP_SUM,
    GGML_OP_SUM_ROWS,
    GGML_OP_CUMSUM,
    GGML_OP_MEAN,
    GGML_OP_ARGMAX,
    GGML_OP_COUNT_EQUAL,
    GGML_OP_REPEAT,
    GGML_OP_REPEAT_BACK,
    GGML_OP_CONCAT,
    GGML_OP_SILU_BACK,
    GGML_OP_NORM,
    GGML_OP_RMS_NORM,
    GGML_OP_RMS_NORM_BACK,
    GGML_OP_GROUP_NORM,
    GGML_OP_L2_NORM,

    GGML_OP_MUL_MAT,
    GGML_OP_MUL_MAT_ID,
    GGML_OP_OUT_PROD,

    GGML_OP_SCALE,
    GGML_OP_SET,
    GGML_OP_CPY,
    GGML_OP_CONT,
    GGML_OP_RESHAPE,
    GGML_OP_VIEW,
    GGML_OP_PERMUTE,
    GGML_OP_TRANSPOSE,
    GGML_OP_GET_ROWS,
    GGML_OP_GET_ROWS_BACK,
    GGML_OP_SET_ROWS,
    GGML_OP_DIAG,
    GGML_OP_SOFT_MAX,
    GGML_OP_SOFT_MAX_BACK,
    GGML_OP_ROPE,
    GGML_OP_ROPE_BACK,
    GGML_OP_CLAMP,
    GGML_OP_CONV_TRANSPOSE_1D,
    GGML_OP_IM2COL,
    GGML_OP_IM2COL_BACK,
    GGML_OP_IM2COL_3D,
    GGML_OP_COL2IM_1D,
    GGML_OP_CONV_2D,
    GGML_OP_CONV_3D,
    GGML_OP_CONV_2D_DW,
    GGML_OP_CONV_TRANSPOSE_2D,
    GGML_OP_POOL_1D,
    GGML_OP_POOL_2D,
    GGML_OP_POOL_2D_BACK,
    GGML_OP_UPSCALE,
    GGML_OP_PAD,
    GGML_OP_PAD_REFLECT_1D,
    GGML_OP_ROLL,
    GGML_OP_ARANGE,
    GGML_OP_TIMESTEP_EMBEDDING,
    GGML_OP_ARGSORT,
    GGML_OP_TOP_K,
    GGML_OP_LEAKY_RELU,
    GGML_OP_TRI,
    GGML_OP_FILL,

    GGML_OP_FLASH_ATTN_EXT,
    GGML_OP_FLASH_ATTN_BACK,
    GGML_OP_SSM_CONV,
    GGML_OP_SSM_SCAN,
    GGML_OP_WIN_PART,
    GGML_OP_WIN_UNPART,
    GGML_OP_GET_REL_POS,
    GGML_OP_ADD_REL_POS,
    GGML_OP_RWKV_WKV6,
    GGML_OP_GATED_LINEAR_ATTN,
    GGML_OP_RWKV_WKV7,
    GGML_OP_SOLVE_TRI,
    GGML_OP_GATED_DELTA_NET,
    GGML_OP_LIGHTNING_INDEXER,
    GGML_OP_DSV4_HC_COMB,
    GGML_OP_DSV4_HC_PRE,
    GGML_OP_DSV4_HC_POST,
    GGML_OP_TOP_K_MASK,

    GGML_OP_UNARY,

    GGML_OP_MAP_CUSTOM1,
    GGML_OP_MAP_CUSTOM2,
    GGML_OP_MAP_CUSTOM3,
    GGML_OP_CUSTOM,

    GGML_OP_CROSS_ENTROPY_LOSS,
    GGML_OP_CROSS_ENTROPY_LOSS_BACK,
    GGML_OP_OPT_STEP_ADAMW,
    GGML_OP_OPT_STEP_SGD,

    GGML_OP_GLU,
    GGML_OP_SLEEP,
    GGML_OP_SIGMOID_BACK,

    GGML_OP_COUNT
};

enum ggml_unary_op {
    GGML_UNARY_OP_ABS = 0,
    GGML_UNARY_OP_SGN,
    GGML_UNARY_OP_NEG,
    GGML_UNARY_OP_STEP,
    GGML_UNARY_OP_TANH,
    GGML_UNARY_OP_ELU,
    GGML_UNARY_OP_RELU,
    GGML_UNARY_OP_SIGMOID,
    GGML_UNARY_OP_GELU,
    GGML_UNARY_OP_GELU_QUICK,
    GGML_UNARY_OP_SILU,
    GGML_UNARY_OP_HARDSWISH,
    GGML_UNARY_OP_HARDSIGMOID,
    GGML_UNARY_OP_EXP,
    GGML_UNARY_OP_EXPM1,
    GGML_UNARY_OP_SOFTPLUS,
    GGML_UNARY_OP_GELU_ERF,
    GGML_UNARY_OP_XIELU,
    GGML_UNARY_OP_FLOOR,
    GGML_UNARY_OP_CEIL,
    GGML_UNARY_OP_ROUND,
    GGML_UNARY_OP_TRUNC,

    GGML_UNARY_OP_COUNT
};

enum ggml_backend_buffer_usage {
    GGML_BACKEND_BUFFER_USAGE_ANY     = 0,
    GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
    GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2
};

enum ggml_backend_dev_type {
    GGML_BACKEND_DEVICE_TYPE_CPU   = 0,
    GGML_BACKEND_DEVICE_TYPE_GPU   = 1,
    GGML_BACKEND_DEVICE_TYPE_IGPU  = 2,
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3,
    GGML_BACKEND_DEVICE_TYPE_META  = 4
};

struct ggml_backend_buffer_type;
struct ggml_backend_buffer;
struct ggml_backend_event;
struct ggml_backend;
struct ggml_backend_reg;
struct ggml_backend_device;
struct ggml_tensor;
struct ggml_cgraph;

typedef struct ggml_backend_buffer_type *ggml_backend_buffer_type_t;
typedef struct ggml_backend_buffer      *ggml_backend_buffer_t;
typedef struct ggml_backend_event       *ggml_backend_event_t;
typedef struct ggml_backend             *ggml_backend_t;
typedef void                            *ggml_backend_graph_plan_t;
typedef struct ggml_backend_reg         *ggml_backend_reg_t;
typedef struct ggml_backend_device      *ggml_backend_dev_t;

struct ggml_tensor {
    enum ggml_type type;

    struct ggml_backend_buffer *buffer;

    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];

    enum ggml_op op;
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t flags;

    struct ggml_tensor *src[GGML_MAX_SRC];

    struct ggml_tensor *view_src;
    size_t              view_offs;

    void *data;

    char name[GGML_MAX_NAME];
    void *extra;
    char padding[8];
};

struct ggml_cgraph {
    int size;
    int n_nodes;
    int n_leafs;

    struct ggml_tensor **nodes;
    struct ggml_tensor **grads;
    struct ggml_tensor **grad_accs;
    struct ggml_tensor **leafs;
    int32_t             *use_counts;

    uint64_t uid;
};

struct ggml_backend_dev_caps {
    bool async;
    bool host_buffer;
    bool buffer_from_host_ptr;
    bool events;
    bool mmap_support;
    bool fast_async_host_input;
};

struct ggml_backend_dev_props {
    const char                 *name;
    const char                 *description;
    size_t                      memory_free;
    size_t                      memory_total;
    enum ggml_backend_dev_type  type;
    const char                 *device_id;
    struct ggml_backend_dev_caps caps;
};

struct ggml_backend_buffer_type_i {
    const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
    ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
    ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor **tensors, int n_tensors);
    size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
    size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
    size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor *tensor);
    size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor **tensors, int n_tensors);
    bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
};

struct ggml_backend_buffer_type {
    struct ggml_backend_buffer_type_i iface;
    ggml_backend_dev_t                device;
    void                             *context;
};

struct ggml_backend_buffer_i {
    void             (*free_buffer)  (ggml_backend_buffer_t buffer);
    void *           (*get_base)     (ggml_backend_buffer_t buffer);
    enum ggml_status (*init_tensor)  (ggml_backend_buffer_t buffer, struct ggml_tensor *tensor);
    void             (*memset_tensor)(ggml_backend_buffer_t buffer, struct ggml_tensor *tensor, uint8_t value, size_t offset, size_t size);
    void             (*set_tensor)   (ggml_backend_buffer_t buffer, struct ggml_tensor *tensor, const void *data, size_t offset, size_t size);
    void             (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor *tensor, void *data, size_t offset, size_t size);
    void             (*set_tensor_2d)(ggml_backend_buffer_t buffer, struct ggml_tensor *tensor, const void *data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    void             (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor *tensor, void *data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    bool             (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor *src, struct ggml_tensor *dst);
    void             (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
    void             (*reset)        (ggml_backend_buffer_t buffer);
    void             (*set_tensor_n) (ggml_backend_buffer_t buffer, struct ggml_tensor *const *tensors, const void *const *data, const size_t *offsets, const size_t *sizes, size_t n_tensors);
    void             (*get_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor *const *tensors, void *const *data, const size_t *offsets, const size_t *sizes, size_t n_tensors);
    bool             (*cpy_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor *const *srcs, struct ggml_tensor *const *dsts, size_t n_tensors);
};

struct ggml_backend_buffer {
    struct ggml_backend_buffer_i   iface;
    ggml_backend_buffer_type_t     buft;
    void                          *context;
    size_t                         size;
    enum ggml_backend_buffer_usage usage;
};

struct ggml_backend_graph_optimize_params {
    void (*add_alloc_dep)(void *user_data, struct ggml_tensor *tensor, struct ggml_tensor *until);
    struct ggml_tensor *(*add_scratch)(void *user_data, size_t nbytes, struct ggml_tensor *first, struct ggml_tensor *last);
    void *user_data;
};

struct ggml_backend_i {
    const char *(*get_name)(ggml_backend_t backend);
    void        (*free)(ggml_backend_t backend);

    void (*set_tensor_async)   (ggml_backend_t backend, struct ggml_tensor *tensor, const void *data, size_t offset, size_t size);
    void (*get_tensor_async)   (ggml_backend_t backend, const struct ggml_tensor *tensor, void *data, size_t offset, size_t size);
    void (*set_tensor_2d_async)(ggml_backend_t backend, struct ggml_tensor *tensor, const void *data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    void (*get_tensor_2d_async)(ggml_backend_t backend, const struct ggml_tensor *tensor, void *data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    bool (*cpy_tensor_async)   (ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor *src, struct ggml_tensor *dst);

    void (*synchronize)(ggml_backend_t backend);

    ggml_backend_graph_plan_t (*graph_plan_create) (ggml_backend_t backend, const struct ggml_cgraph *cgraph);
    void                      (*graph_plan_free)   (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    void                      (*graph_plan_update) (ggml_backend_t backend, ggml_backend_graph_plan_t plan, const struct ggml_cgraph *cgraph);
    enum ggml_status          (*graph_plan_compute)(ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    enum ggml_status          (*graph_compute)     (ggml_backend_t backend, struct ggml_cgraph *cgraph);

    void (*event_record)(ggml_backend_t backend, ggml_backend_event_t event);
    void (*event_wait)  (ggml_backend_t backend, ggml_backend_event_t event);

    void (*graph_optimize)(ggml_backend_t backend, struct ggml_cgraph *cgraph, struct ggml_backend_graph_optimize_params *params);
};

struct ggml_backend {
    ggml_guid_t           guid;
    struct ggml_backend_i iface;
    ggml_backend_dev_t    device;
    void                 *context;
};

struct ggml_backend_event {
    struct ggml_backend_device *device;
    void                       *context;
};

struct ggml_backend_device_i {
    const char *(*get_name)       (ggml_backend_dev_t dev);
    const char *(*get_description)(ggml_backend_dev_t dev);
    void        (*get_memory)     (ggml_backend_dev_t dev, size_t *free_bytes, size_t *total_bytes);
    enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);
    void        (*get_props)      (ggml_backend_dev_t dev, struct ggml_backend_dev_props *props);
    ggml_backend_t             (*init_backend)        (ggml_backend_dev_t dev, const char *params);
    ggml_backend_buffer_type_t (*get_buffer_type)     (ggml_backend_dev_t dev);
    ggml_backend_buffer_type_t (*get_host_buffer_type)(ggml_backend_dev_t dev);
    ggml_backend_buffer_t      (*buffer_from_host_ptr)(ggml_backend_dev_t dev, void *ptr, size_t size, size_t max_tensor_size);
    bool (*supports_op)  (ggml_backend_dev_t dev, const struct ggml_tensor *op);
    bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);
    bool (*offload_op)   (ggml_backend_dev_t dev, const struct ggml_tensor *op);
    ggml_backend_event_t (*event_new)        (ggml_backend_dev_t dev);
    void                 (*event_free)       (ggml_backend_dev_t dev, ggml_backend_event_t event);
    void                 (*event_synchronize)(ggml_backend_dev_t dev, ggml_backend_event_t event);
};

struct ggml_backend_device {
    struct ggml_backend_device_i iface;
    ggml_backend_reg_t           reg;
    void                        *context;
};

struct ggml_backend_reg_i {
    const char *       (*get_name)        (ggml_backend_reg_t reg);
    size_t             (*get_device_count)(ggml_backend_reg_t reg);
    ggml_backend_dev_t (*get_device)      (ggml_backend_reg_t reg, size_t index);
    void *             (*get_proc_address)(ggml_backend_reg_t reg, const char *name);
};

struct ggml_backend_reg {
    int                       api_version;
    struct ggml_backend_reg_i iface;
    void                     *context;
};

#ifdef GGML_BACKEND_DL
#define GGML_BACKEND_DL_IMPL(reg_fn)                             \
    GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void); \
    ggml_backend_reg_t ggml_backend_init(void) {                 \
        return reg_fn();                                         \
    }
#else
#define GGML_BACKEND_DL_IMPL(reg_fn)
#endif

/* =========================================================================
 * Inline ggml Geometry Helpers (Standalone Mode)
 * ========================================================================= */
static inline int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
            return 32;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
            return 256;
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
            return 1;
        default:
            return 0;
    }
}

static inline size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 4U;
        case GGML_TYPE_F16:  return 2U;
        case GGML_TYPE_BF16: return 2U;
        case GGML_TYPE_Q4_0: return 18U; /* 2B fp16 d + 16B packed nibbles = 32 weights */
        case GGML_TYPE_Q4_1: return 20U;
        case GGML_TYPE_Q5_0: return 22U;
        case GGML_TYPE_Q5_1: return 24U;
        case GGML_TYPE_Q8_0: return 34U; /* 2B fp16 d + 32B int8 = 32 weights */
        case GGML_TYPE_Q8_1: return 36U;
        case GGML_TYPE_I8:   return 1U;
        case GGML_TYPE_I16:  return 2U;
        case GGML_TYPE_I32:  return 4U;
        case GGML_TYPE_I64:  return 8U;
        case GGML_TYPE_F64:  return 8U;
        default:             return 0U;
    }
}

static inline enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor *tensor) {
    if (!tensor) {
        return GGML_UNARY_OP_COUNT;
    }
    return (enum ggml_unary_op)tensor->op_params[0];
}

static inline bool ggml_opennpu_checked_mul_sz(size_t a, size_t b, size_t *out) {
    if (!out) return false;
    if (a == 0U || b == 0U) {
        *out = 0U;
        return true;
    }
    if (a > SIZE_MAX / b) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline bool ggml_opennpu_tensor_nbytes_checked(const struct ggml_tensor *t, size_t *out) {
    if (!t || !out) return false;
    int64_t blck = ggml_blck_size(t->type);
    size_t  tsz  = ggml_type_size(t->type);
    if (blck <= 0 || tsz == 0U) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0) return false;
    }
    if ((t->ne[0] % blck) != 0) return false;
    size_t blocks_per_row = (size_t)(t->ne[0] / blck);
    size_t acc = 0U;
    if (!ggml_opennpu_checked_mul_sz(blocks_per_row, tsz, &acc)) return false;
    if (!ggml_opennpu_checked_mul_sz(acc, (size_t)t->ne[1], &acc)) return false;
    if (!ggml_opennpu_checked_mul_sz(acc, (size_t)t->ne[2], &acc)) return false;
    if (!ggml_opennpu_checked_mul_sz(acc, (size_t)t->ne[3], &acc)) return false;
    *out = acc;
    return true;
}

static inline size_t ggml_nbytes(const struct ggml_tensor *tensor) {
    size_t dense = 0U;
    if (!ggml_opennpu_tensor_nbytes_checked(tensor, &dense)) {
        return 0U;
    }
    int64_t blck = ggml_blck_size(tensor->type);
    size_t  tsz  = ggml_type_size(tensor->type);
    if (tensor->nb[0] != 0U && tensor->nb[0] < tsz) {
        return 0U;
    }
    size_t extent = dense;
    if (tensor->nb[0] >= tsz) {
        size_t span = tsz;
        size_t s0 = 0U, s1 = 0U, s2 = 0U, s3 = 0U;
        if (!ggml_opennpu_checked_mul_sz((size_t)(tensor->ne[0] / blck) - 1U, tensor->nb[0], &s0) ||
            span > SIZE_MAX - s0) {
            return 0U;
        }
        span += s0;
        if (tensor->ne[1] > 1) {
            if (tensor->nb[1] == 0U ||
                !ggml_opennpu_checked_mul_sz((size_t)(tensor->ne[1] - 1), tensor->nb[1], &s1) ||
                span > SIZE_MAX - s1) {
                return 0U;
            }
            span += s1;
        }
        if (tensor->ne[2] > 1) {
            if (tensor->nb[2] == 0U ||
                !ggml_opennpu_checked_mul_sz((size_t)(tensor->ne[2] - 1), tensor->nb[2], &s2) ||
                span > SIZE_MAX - s2) {
                return 0U;
            }
            span += s2;
        }
        if (tensor->ne[3] > 1) {
            if (tensor->nb[3] == 0U ||
                !ggml_opennpu_checked_mul_sz((size_t)(tensor->ne[3] - 1), tensor->nb[3], &s3) ||
                span > SIZE_MAX - s3) {
                return 0U;
            }
            span += s3;
        }
        if (span > extent) extent = span;
    }
    return extent;
}

static inline int64_t ggml_nelements(const struct ggml_tensor *tensor) {
    if (!tensor) return 0;
    size_t acc = 1U;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (tensor->ne[d] <= 0) return 0;
        if (!ggml_opennpu_checked_mul_sz(acc, (size_t)tensor->ne[d], &acc)) return 0;
    }
    if (acc > (size_t)INT64_MAX) return 0;
    return (int64_t)acc;
}

static inline bool ggml_is_contiguous(const struct ggml_tensor *tensor) {
    if (!tensor) return false;
    int64_t blck = ggml_blck_size(tensor->type);
    size_t  tsz  = ggml_type_size(tensor->type);
    if (blck <= 0 || tsz == 0U) return false;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (tensor->ne[d] <= 0) return false;
    }
    if ((tensor->ne[0] % blck) != 0) return false;
    if (tensor->nb[0] != tsz) return false;
    size_t row_bytes = 0U;
    if (!ggml_opennpu_checked_mul_sz((size_t)(tensor->ne[0] / blck), tsz, &row_bytes)) return false;
    if (tensor->nb[1] != row_bytes) return false;
    size_t plane_bytes = 0U;
    if (!ggml_opennpu_checked_mul_sz(row_bytes, (size_t)tensor->ne[1], &plane_bytes)) return false;
    if (tensor->nb[2] != plane_bytes) return false;
    size_t cube_bytes = 0U, total_bytes = 0U;
    if (!ggml_opennpu_checked_mul_sz(plane_bytes, (size_t)tensor->ne[2], &cube_bytes)) return false;
    if (tensor->nb[3] != cube_bytes) return false;
    return ggml_opennpu_checked_mul_sz(cube_bytes, (size_t)tensor->ne[3], &total_bytes);
}

/* Standalone backend runtime dispatch API (linked from ggml_opennpu.c when standalone) */
GGML_API ggml_backend_buffer_t ggml_backend_buffer_init(
    ggml_backend_buffer_type_t     buft,
    struct ggml_backend_buffer_i   iface,
    void                          *context,
    size_t                         size
);

GGML_API const char *          ggml_backend_buft_name          (ggml_backend_buffer_type_t buft);
GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer  (ggml_backend_buffer_type_t buft, size_t size);
GGML_API size_t                ggml_backend_buft_get_alignment (ggml_backend_buffer_type_t buft);
GGML_API size_t                ggml_backend_buft_get_max_size  (ggml_backend_buffer_type_t buft);
GGML_API size_t                ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor *tensor);
GGML_API bool                  ggml_backend_buft_is_host       (ggml_backend_buffer_type_t buft);

GGML_API void                           ggml_backend_buffer_free     (ggml_backend_buffer_t buffer);
GGML_API void *                         ggml_backend_buffer_get_base (ggml_backend_buffer_t buffer);
GGML_API size_t                         ggml_backend_buffer_get_size (ggml_backend_buffer_t buffer);
GGML_API enum ggml_status               ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor *tensor);
GGML_API void                           ggml_backend_buffer_clear    (ggml_backend_buffer_t buffer, uint8_t value);
GGML_API void                           ggml_backend_buffer_reset    (ggml_backend_buffer_t buffer);
GGML_API void                           ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer);
GGML_API void                           ggml_backend_tensor_set      (struct ggml_tensor *tensor, const void *data, size_t offset, size_t size);
GGML_API void                           ggml_backend_tensor_get      (const struct ggml_tensor *tensor, void *data, size_t offset, size_t size);

GGML_API const char *        ggml_backend_name         (ggml_backend_t backend);
GGML_API void                ggml_backend_free         (ggml_backend_t backend);
GGML_API void                ggml_backend_synchronize  (ggml_backend_t backend);
GGML_API enum ggml_status    ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph *cgraph);
GGML_API ggml_backend_dev_t  ggml_backend_get_device   (ggml_backend_t backend);

GGML_API const char *               ggml_backend_dev_name       (ggml_backend_dev_t device);
GGML_API const char *               ggml_backend_dev_description(ggml_backend_dev_t device);
GGML_API void                       ggml_backend_dev_memory     (ggml_backend_dev_t device, size_t *free_bytes, size_t *total_bytes);
GGML_API enum ggml_backend_dev_type ggml_backend_dev_type       (ggml_backend_dev_t device);
GGML_API void                       ggml_backend_dev_get_props  (ggml_backend_dev_t device, struct ggml_backend_dev_props *props);
GGML_API ggml_backend_t             ggml_backend_dev_init       (ggml_backend_dev_t device, const char *params);
GGML_API ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
GGML_API bool                       ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor *op);
GGML_API bool                       ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);

GGML_API const char *       ggml_backend_reg_name       (ggml_backend_reg_t reg);
GGML_API size_t             ggml_backend_reg_dev_count  (ggml_backend_reg_t reg);
GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get    (ggml_backend_reg_t reg, size_t index);
GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char *name);

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_USE_UPSTREAM_GGML */

#endif /* GGML_OPENNPU_ABI_H */
