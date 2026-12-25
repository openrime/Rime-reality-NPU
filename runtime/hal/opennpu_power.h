#ifndef OPENNPU_POWER_H
#define OPENNPU_POWER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPENNPU_INA226_MAX_RAILS     32
#define OPENNPU_INA226_NAME_MAX      64
#define OPENNPU_INA226_PATH_MAX      512
#define OPENNPU_INA226_DEFAULT_US    5000u

typedef enum {
    OPENNPU_PWR_OK                = 0,
    OPENNPU_PWR_ERR_INVALID_ARG   = -1,
    OPENNPU_PWR_ERR_STATE         = -2,
    OPENNPU_PWR_ERR_NO_RAILS      = -3,
    OPENNPU_PWR_ERR_THREAD        = -4,
    OPENNPU_PWR_ERR_BUF_TOO_SMALL = -5,
    OPENNPU_PWR_ERR_NOMEM         = -6,
    OPENNPU_PWR_ERR_CAPACITY      = -7,
    OPENNPU_PWR_ERR_IO            = -8
} opennpu_pwr_status_t;

typedef enum {
    OPENNPU_RAIL_UNKNOWN     = 0,
    OPENNPU_RAIL_VCCINT      = 1,
    OPENNPU_RAIL_VCCBRAM     = 2,
    OPENNPU_RAIL_VCCAUX      = 3,
    OPENNPU_RAIL_MGT         = 4,
    OPENNPU_RAIL_DDR         = 5,
    OPENNPU_RAIL_BOARD_TOTAL = 6,
    OPENNPU_RAIL_OTHER       = 7
} opennpu_rail_kind_t;

typedef enum {
    OPENNPU_AGG_NONE                = 0,
    OPENNPU_AGG_BOARD_TOTAL_RAIL    = 1,
    OPENNPU_AGG_SUM_SUBSYSTEM_RAILS = 2
} opennpu_pwr_agg_mode_t;

typedef struct {
    const char *sysfs_root;        /* NULL -> "/sys/class/hwmon" */
    uint32_t    sample_interval_us;/* 0 -> OPENNPU_INA226_DEFAULT_US (5000 us) */
    bool        allow_empty_rails; /* If true, start/stop succeed with 0 rails (degraded) */
} opennpu_pwr_config_t;

typedef struct {
    char             name[OPENNPU_INA226_NAME_MAX];
    char             hwmon_dir[OPENNPU_INA226_NAME_MAX];
    opennpu_rail_kind_t kind;
    bool             available;
    double           min_mw;
    double           avg_mw;      /* Time-weighted average: energy_mj / covered_s */
    double           peak_mw;
    double           energy_mj;
    double           covered_s;
    uint64_t         sample_count;
    uint64_t         failed_reads;
} opennpu_pwr_rail_stats_t;

typedef struct {
    opennpu_pwr_agg_mode_t   agg_mode;
    double                elapsed_ms;
    double                covered_s;
    double                min_mw;
    double                avg_mw;  /* Time-weighted average: energy_mj / covered_s */
    double                peak_mw;
    double                energy_mj;
    uint64_t              sample_count;
    uint64_t              failed_reads;
    size_t                rail_count;
    bool                  degraded;
    opennpu_pwr_rail_stats_t rails[OPENNPU_INA226_MAX_RAILS];
} opennpu_pwr_result_t;

typedef struct opennpu_pwr_ctx opennpu_pwr_ctx_t;

/*
 * Lifecycle:
 * - Passing cfg == NULL uses default "/sys/class/hwmon", 5000 us, allow_empty_rails=true.
 * - opennpu_pwr_close() / opennpu_pwr_destroy() require exclusive external ownership of ctx
 *   (no concurrent start/stop callers may be entering or executing on ctx).
 */
opennpu_pwr_status_t opennpu_pwr_create(const opennpu_pwr_config_t *cfg, opennpu_pwr_ctx_t **out_ctx);
opennpu_pwr_status_t opennpu_pwr_close(opennpu_pwr_ctx_t *ctx);
void              opennpu_pwr_destroy(opennpu_pwr_ctx_t *ctx);

/* Window control */
opennpu_pwr_status_t opennpu_pwr_start(opennpu_pwr_ctx_t *ctx);
opennpu_pwr_status_t opennpu_pwr_stop(opennpu_pwr_ctx_t *ctx, opennpu_pwr_result_t *out_result);

/* Utilities */
const char       *opennpu_rail_kind_str(opennpu_rail_kind_t kind);
const char       *opennpu_agg_mode_str(opennpu_pwr_agg_mode_t mode);

/*
 * Format result as a self-contained JSON object (using POSIX C numeric locale).
 * Unsampled power and energy fields (aggregate or per rail) are JSON null.
 * Validates all strings are NUL-terminated within fixed bounds and all floats are finite.
 * Returns OPENNPU_PWR_OK on success, OPENNPU_PWR_ERR_BUF_TOO_SMALL if truncated
 * (out_len receives required bytes including NUL), or OPENNPU_PWR_ERR_INVALID_ARG.
 */
opennpu_pwr_status_t opennpu_pwr_format_json(
    const opennpu_pwr_result_t *res,
    double                   total_gops,
    double                   total_tokens,
    char                    *buf,
    size_t                   buf_size,
    size_t                  *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_POWER_H */
