#ifndef GGML_OPENNPU_H
#define GGML_OPENNPU_H

/*
 * OpenNPU backend for llama.cpp and ggml.
 *
 * ZCU102 (XCZU9EG) with a 40-bit, three-pool, 16 MiB
 * Segment MMU + W4-g32 zero-DSP dequant PE + VSTREAM VPU + 18-rail INA226.
 *
 * Also supports legacy u-dma-buf bypass mode and deterministic host --mock
 * execution for CI / Valgrind 0-leak verification.
 */

#include "ggml_opennpu_abi.h"
#include "opennpu_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GGML_OPENNPU_OK               = 0,
    GGML_OPENNPU_ERR_ARG          = -1,
    GGML_OPENNPU_ERR_NOMEM        = -2,
    GGML_OPENNPU_ERR_IO           = -3,
    GGML_OPENNPU_ERR_ALIGN        = -4,
    GGML_OPENNPU_ERR_PA_RANGE     = -5,
    GGML_OPENNPU_ERR_RO_LOCKED    = -6,
    GGML_OPENNPU_ERR_BOUNDS       = -7,
    GGML_OPENNPU_ERR_REPACK       = -8,
    GGML_OPENNPU_ERR_UNSUPPORTED  = -9,
    GGML_OPENNPU_ERR_FIXTURE      = -10,
    GGML_OPENNPU_ERR_EXEC         = -11,
    GGML_OPENNPU_ERR_PARITY       = -12
} ggml_opennpu_err_t;

typedef struct ggml_opennpu_config {
    opennpu_mem_backend_t mem_backend;       /* OPENNPU_MEM_BACKEND_DRIVER (default) or UDMABUF */
    bool             mock_mode;         /* Deterministic host mock (no /dev/uio or /dev/opennpu_mem) */
    uint32_t         pa_w;              /* 40 (ZCU102, default) or 48 (VU13P) */
    uint32_t         ctx_id;            /* Segment MMU context ID 0..3 */
    const char      *uio_path;          /* Default: "auto" */
    const char      *mem_dev_path;      /* Default: "/dev/opennpu_mem" */
    const char      *udmabuf_path;      /* Default: "/dev/udmabuf0" */
    const char      *udmabuf_phys_file; /* Default: "/sys/class/u-dma-buf/udmabuf0/phys_addr" */
    const char      *udmabuf_size_file; /* Default: "/sys/class/u-dma-buf/udmabuf0/size" */
    const char      *ina226_hwmon_root; /* NULL -> "/sys/class/hwmon" */
    bool             enable_ina226;     /* Enable optional 18-rail INA226 tok/s/W telemetry */
    double           core_freq_mhz;     /* Default: 139.986 (ZCU102) */
    bool             strict_ro_lock;    /* Enforce RO=1 weight lock & 0 decode weight syncs */
    bool             mock_inject_mmu_fault;  /* Mock-only: inject RO SLVERR fault for negative-control test */
    bool             mock_inject_timeout;    /* Mock-only: inject core timeout for quarantine/recovery test */
    uint32_t         mock_inject_done_status; /* Mock-only: inject non-zero DONE_STATUS (0x00C) */
    bool             mock_corrupt_output;    /* Mock-only: flip 1 output byte for parity-failure test */
    bool             mock_inject_sync_fail;  /* Mock-only: inject DMA sync failure for negative-control test */
    uint32_t         expected_n_ports;       /* 0 (auto), 4 or 6 */
    uint32_t         mock_hw_n_ports;        /* Mock-only: simulated HW OPENNPU_MMU_REG_CAP n_ports (0->6, 4, or 6) */
    uint32_t         mock_inject_first_err_diag; /* Mock-only: inject OPENNPU_CORE_REG_FIRST_ERR_DIAG (0x098) */
    bool             enable_vector_fold;     /* enable M=1 W4-g32 OP2 flags[7] telemetry */
    bool             trace_phases; /* Flush diagnostic dispatch markers to stderr */
    /* Mock-only controls for the completion and drain handshake. */
    uint32_t         mock_initial_status;    /* Inject a dirty core on entry */
    uint32_t         mock_ack_delay_reads;   /* STATUS reads with ACK_PENDING */
    uint32_t         mock_inflight_reads;    /* MMU inflight reads after core drain */
    uint32_t         mock_inject_late_diag;
    bool             mock_missing_init;
    bool             mock_mmu_busy;
    uint64_t         mock_cycles_override;
    bool             mock_inject_dma_begin_fail;
    bool             mock_inject_dma_end_fail;
    bool             mock_inject_start_fail;
    bool             mock_inject_ack_fail;
    bool             mock_inject_rejected;
    bool             mock_inject_wrong_tag;
    bool             mock_inject_fatal;
    bool             mock_inject_pre_ack_mmu_fault; /* DONE with MMU fault, no FATAL */
    bool             mock_inject_late_mmu_fault;
} ggml_opennpu_config_t;

#define GGML_OPENNPU_MOCK_LOG_CAP 4096U
typedef struct ggml_opennpu_mmio {
    uint32_t off;
    uint32_t val;
    int      rc;
    bool     write;
} ggml_opennpu_mmio_t;

typedef struct ggml_opennpu_buffer_info {
    opennpu_mem_backend_t mem_backend;
    bool             mock_mode;
    uint32_t         num_slots;
    uint32_t         ro_slots;
    uint32_t         pa_w;
    bool             is_weight_buffer;
    bool             ro_locked;
    uint64_t         load_sync_calls;
    uint64_t         decode_sync_calls;
    uint64_t         ro_write_rejects;
    uint64_t         repacked_q4_tensors;
    uint64_t         first_slot_pa;
    uint32_t         first_slot_pool_kind;
    uint32_t         first_slot_mmu_entry;
    size_t           logical_size;
    size_t           backing_size;
    ggml_opennpu_err_t last_error;
    struct opennpu_slot_table slots; /* All allocated slots, including noncontiguous weights */
} ggml_opennpu_buffer_info_t;

typedef struct ggml_opennpu_telemetry {
    uint64_t         graphs_computed;
    uint64_t         nodes_dispatched;
    uint64_t         total_cycles;
    double           last_wall_ms;
    double           last_hw_ms;
    double           last_tok_s;
    double           last_power_w;
    double           last_energy_mj;
    double           last_tok_per_w;
    double           last_gops_per_w;
    bool             last_power_degraded;
    uint64_t         weight_load_sync_calls;
    uint64_t         decode_weight_sync_calls; /* Must be 0 during token decode! */
    uint64_t         act_sync_calls;
    uint32_t         mmu_faults;
    uint32_t         mmu_fault_va;
    bool             fixture_bound;
    bool             last_fixture_parity_ok;
    char             last_image_sha256[65];
    char             last_output_sha256[65];
    char             last_expected_sha256[65];
    ggml_opennpu_err_t last_error;
    uint32_t         n_ports;                /* decoded from OPENNPU_MMU_REG_CAP[31:28] (4 or 6; 0 = unverified) */
    uint32_t         last_done_status;       /* Pre-ACK OPENNPU_CORE_REG_DONE_STATUS (0x00C) */
    uint32_t         last_first_err_diag;    /* Pre-ACK OPENNPU_CORE_REG_FIRST_ERR_DIAG (0x098) */
    uint64_t         vector_fold_dispatches; /* Count of M=1 W4-g32 OP2 flags[7] graph dispatches */
    uint64_t         kv_pages_live;          /* Currently allocated 4 KiB KV-cache pages */
    uint64_t         kv_host_copy_bytes;     /* Must remain 0 (zero-copy KV paging invariant) */
    bool             last_vector_fold;       /* True if last graph used M=1 vector fold */
    /* Last compiled task. Keep pre-ACK evidence distinct from drain samples. */
    uint32_t         last_core_status;
    uint32_t         last_mmu_status;
    uint32_t         last_done_tag;
    uint64_t         last_step_cycles;
    uint32_t         last_post_core_status;
    uint32_t         last_post_mmu_status;
    uint32_t         last_late_diag;
    uint32_t         last_fault_mmu_status;
    opennpu_run_status_t  last_run_status;
    uint64_t         dma_begins; /* Successful lease transitions */
    uint64_t         csr_writes; /* Attempted submissions, independent of bus response */
    uint64_t         start_writes;
    uint64_t         ack_writes;
    bool             trace_failed;
    uint64_t         dma_end_attempts;
    uint64_t         dma_ends;
    bool             dma_lease_held;
    bool             dma_quiescent;
    bool             hw_faulted;
    bool             vector_fold_available; /* All bound record encodings decoded */
    uint64_t         hal_dispatch_calls; /* Includes late-completion attempts */
    uint64_t         hw_mmio_errors; /* Failed HAL checks, MMU or dispatch operations */
} ggml_opennpu_telemetry_t;

/* =========================================================================
 * Zero-Copy 4 KiB Head-Major KV-Cache Paging API
 * Ownership & teardown order: destroy pool -> free rw_buffer -> free backend.
 * ========================================================================= */
#define GGML_OPENNPU_KV_PAGE_BYTES 4096U

typedef struct ggml_opennpu_kv_page_pool ggml_opennpu_kv_page_pool_t;

typedef struct ggml_opennpu_kv_page {
    uint32_t slot_idx;
    uint32_t mmu_entry;
    uint32_t page_idx;
    uint32_t generation;
    uint64_t dev_va;
    uint64_t phys_addr;
    uint32_t bytes_used;
    uint32_t capacity_bytes;
} ggml_opennpu_kv_page_t;

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_create(
    ggml_backend_t                backend,
    ggml_backend_buffer_t         rw_buffer,
    uint32_t                      max_pages,
    ggml_opennpu_kv_page_pool_t **out_pool
);

GGML_BACKEND_API void ggml_backend_opennpu_kv_page_pool_destroy(
    ggml_opennpu_kv_page_pool_t *pool
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_alloc(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *out_page
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_bind(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page,
    uint32_t                     layer,
    bool                         is_v,
    uint32_t                     head,
    uint32_t                     logical_page
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_lookup(
    const ggml_opennpu_kv_page_pool_t *pool,
    uint32_t                           layer,
    bool                               is_v,
    uint32_t                           head,
    uint32_t                           logical_page,
    ggml_opennpu_kv_page_t            *out_page
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_advance(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page,
    uint32_t                     add_bytes
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_kv_page_pool_evict(
    ggml_opennpu_kv_page_pool_t *pool,
    ggml_opennpu_kv_page_t      *page
);

/* Query live programmed SegMMU table entry for active context: dev_va -> 40/48-bit PA */
GGML_BACKEND_API bool ggml_backend_opennpu_mmu_translate_va(
    ggml_backend_t backend,
    uint64_t       dev_va,
    uint64_t      *out_phys_addr
);

/* =========================================================================
 * Standard llama.cpp / ggml Backend Registration & Discovery API
 * ========================================================================= */
GGML_BACKEND_API ggml_backend_reg_t         ggml_backend_opennpu_reg(void);
GGML_BACKEND_API ggml_backend_t             ggml_backend_opennpu_init(void);
GGML_BACKEND_API bool                       ggml_backend_is_opennpu(ggml_backend_t backend);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opennpu_buffer_type(void);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opennpu_weight_buffer_type(void);

/* =========================================================================
 * OpenNPU Configuration, Plan Binding, Buffer Control & Telemetry API
 * ========================================================================= */
GGML_BACKEND_API void ggml_backend_opennpu_config_default(ggml_opennpu_config_t *cfg);
GGML_BACKEND_API ggml_backend_t ggml_backend_opennpu_init_with_config(
    const ggml_opennpu_config_t *cfg
);

/* Allocate a zero-copy 40-bit 3-pool (or udmabuf) buffer using a backend's active config */
GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_opennpu_alloc_buffer(
    ggml_backend_t                  backend,
    size_t                          size,
    enum ggml_backend_buffer_usage  usage
);

/*
 * Seal a weight buffer as RO=1:
 *  - Marks all allocated segment slots OPENNPU_SLOT_FLAG_RO and validates 16 MiB PA alignment
 *  - Issues one-time OPENNPU_SYNC_TO_DEVICE for weight segments (0 weight syncs during decode)
 *  - Rejects any subsequent set_tensor() / memset_tensor() / clear() mutations on the buffer
 */
GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_buffer_lock_ro(
    ggml_backend_buffer_t buffer
);

GGML_BACKEND_API bool ggml_backend_opennpu_buffer_get_info(
    ggml_backend_buffer_t       buffer,
    ggml_opennpu_buffer_info_t *out
);

GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_buffer_last_error(
    ggml_backend_buffer_t buffer
);

/* Retrieve repacked W4-g32 hardware panel pointer & byte length for a loaded Q4_0 tensor */
GGML_BACKEND_API bool ggml_backend_opennpu_buffer_get_repacked_w4(
    ggml_backend_buffer_t      buffer,
    const struct ggml_tensor  *tensor,
    const uint8_t            **out_ptr,
    size_t                    *out_bytes
);

/*
 * Bind a compiled fixture/plan directory to a specific cgraph topology & UID:
 *   - image.bin
 *   - task.json (verified table, pages, task_tag, image_bytes, output, output_bytes, image_sha256)
 *   - sim_receipt.json + expected_out.bin (and/or expected.bin)
 * Binds both cgraph->uid (must be non-zero) AND a SHA-256 structural fingerprint of the
 * graph topology (node ops, types, shapes, source shapes, and terminal output shape/type).
 * Allocates the resident DMA buffer once at bind time.
 */
GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_bind_fixture_for_graph(
    ggml_backend_t            backend,
    const char               *fixture_dir,
    const struct ggml_cgraph *cgraph,
    uint32_t                  decode_steps,
    double                    total_gops
);

/* Simulation only. These helpers refuse all real-device backends. */
/* Deliver the outstanding timeout's matching completion without an MMIO access. */
GGML_BACKEND_API int ggml_backend_opennpu_mock_complete(ggml_backend_t backend);
GGML_BACKEND_API int ggml_backend_opennpu_mock_write(ggml_backend_t backend, uint32_t off, uint32_t val);
GGML_BACKEND_API int ggml_backend_opennpu_mock_read(ggml_backend_t backend, uint32_t off, uint32_t *out);
/* Copy the first min(capacity, LOG_CAP, total) entries and return total attempts,
 * including transactions omitted once the log was full. Pass NULL to count only. */
GGML_BACKEND_API size_t ggml_backend_opennpu_mock_log(
    ggml_backend_t backend, ggml_opennpu_mmio_t *out, size_t capacity
);

GGML_BACKEND_API bool ggml_backend_opennpu_fixture_buffer_info(
    ggml_backend_t backend, ggml_opennpu_buffer_info_t *out
);

GGML_BACKEND_API void ggml_backend_opennpu_unbind_fixture(ggml_backend_t backend);

/*
 * On the original backend only, finish an owned late DONE or a pending drain.
 * Ambiguous stores, failed END and unowned completions require external recovery.
 * As with other ggml objects, stop callers before destroying a backend.
 */
GGML_BACKEND_API ggml_opennpu_err_t ggml_backend_opennpu_recover_quiescence(
    ggml_backend_t backend
);

GGML_BACKEND_API bool ggml_backend_opennpu_get_telemetry(
    ggml_backend_t            backend,
    ggml_opennpu_telemetry_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* GGML_OPENNPU_H */
