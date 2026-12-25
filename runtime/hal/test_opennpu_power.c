#define _POSIX_C_SOURCE 200809L

#ifdef NDEBUG
#error "test_opennpu_power requires assertions enabled"
#endif

#include "opennpu_power.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static int g_pass = 0;

static void write_file_str(const char *path, const char *content) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL);
    size_t len = strlen(content);
    CHECK(fwrite(content, 1, len, fp) == len);
    CHECK(fclose(fp) == 0);
}

static void sleep_ms(long ms) {
    struct timespec req;
    struct timespec rem;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&req, &rem) == -1 && errno == EINTR) {
        req = rem;
    }
}

static void make_hwmon_rail_full(
    const char *root,
    const char *hwmon_name,
    const char *driver,
    const char *label,
    const char *power_uw,
    const char *in1_shunt_mv,
    const char *in2_bus_mv,
    const char *curr1_ma
) {
    char dir[512];
    char p[576];
    CHECK(snprintf(dir, sizeof(dir), "%s/%s", root, hwmon_name) < (int)sizeof(dir));
    CHECK(mkdir(dir, 0700) == 0);
    CHECK(snprintf(p, sizeof(p), "%s/name", dir) < (int)sizeof(p));
    write_file_str(p, driver);
    if (label) {
        CHECK(snprintf(p, sizeof(p), "%s/power1_label", dir) < (int)sizeof(p));
        write_file_str(p, label);
    }
    if (power_uw) {
        CHECK(snprintf(p, sizeof(p), "%s/power1_input", dir) < (int)sizeof(p));
        write_file_str(p, power_uw);
    }
    if (in1_shunt_mv) {
        CHECK(snprintf(p, sizeof(p), "%s/in1_input", dir) < (int)sizeof(p));
        write_file_str(p, in1_shunt_mv);
    }
    if (in2_bus_mv) {
        CHECK(snprintf(p, sizeof(p), "%s/in2_input", dir) < (int)sizeof(p));
        write_file_str(p, in2_bus_mv);
    }
    if (curr1_ma) {
        CHECK(snprintf(p, sizeof(p), "%s/curr1_input", dir) < (int)sizeof(p));
        write_file_str(p, curr1_ma);
    }
}

static void make_hwmon_rail(
    const char *root,
    const char *hwmon_name,
    const char *driver,
    const char *label,
    const char *power_uw,
    const char *in2_bus_mv,
    const char *curr1_ma
) {
    make_hwmon_rail_full(root, hwmon_name, driver, label, power_uw, NULL, in2_bus_mv, curr1_ma);
}

static void rm_tree_best_effort(const char *root) {
    char cmd[600];
    if (snprintf(cmd, sizeof(cmd), "rm -rf '%s'", root) < (int)sizeof(cmd)) {
        int rc = system(cmd);
        (void)rc;
    }
}

static void test_multi_rail_subsystem_aggregation(const char *base_tmp) {
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_subsys", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);

    make_hwmon_rail(root, "hwmon0", "ina226\n", "VCCINT\n", "4200000\n", NULL, NULL);
    make_hwmon_rail(root, "hwmon1", "ina2xx\n", "VCCBRAM\n", "800000\n", NULL, NULL);
    make_hwmon_rail(root, "hwmon2", "ina226\n", "VCCPSDDR\n", NULL, "1200\n", "1500\n");
    make_hwmon_rail(root, "hwmon3", "xadc\n", "TEMP\n", "9999999\n", NULL, NULL);

    opennpu_pwr_config_t cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_OK);
    CHECK(ctx != NULL);

    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_ERR_STATE);
    sleep_ms(30);

    opennpu_pwr_result_t res;
    CHECK(opennpu_pwr_stop(ctx, &res) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_stop(ctx, &res) == OPENNPU_PWR_ERR_STATE);

    CHECK(res.agg_mode == OPENNPU_AGG_SUM_SUBSYSTEM_RAILS);
    CHECK(res.rail_count == 3);
    CHECK(!res.degraded);
    CHECK(res.sample_count >= 2);
    CHECK(res.covered_s > 0.01);
    CHECK(fabs(res.avg_mw - 6800.0) < 1e-2);
    CHECK(fabs(res.avg_mw - (res.energy_mj / res.covered_s)) < 1e-3);

    /* Restart after stop must reset accumulators cleanly */
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(10);
    opennpu_pwr_result_t res2;
    CHECK(opennpu_pwr_stop(ctx, &res2) == OPENNPU_PWR_OK);
    CHECK(!res2.degraded);
    CHECK(res2.energy_mj < res.energy_mj);

    /* Exact-fit and 1-byte-short JSON buffer tests */
    char json[4096];
    size_t req_len = 0;
    CHECK(opennpu_pwr_format_json(&res, 100.0, 20.0, json, sizeof(json), &req_len) == OPENNPU_PWR_OK);
    CHECK(req_len > 50 && req_len <= sizeof(json));
    CHECK(strstr(json, "\"aggregation_mode\":\"sum_subsystem_rails\"") != NULL);
    CHECK(strstr(json, "\"gops_per_w\":") != NULL);

    char *exact = (char *)malloc(req_len);
    CHECK(exact != NULL);
    size_t out2 = 0;
    CHECK(opennpu_pwr_format_json(&res, 100.0, 20.0, exact, req_len, &out2) == OPENNPU_PWR_OK);
    CHECK(out2 == req_len);
    CHECK(opennpu_pwr_format_json(&res, 100.0, 20.0, exact, req_len - 1, &out2) == OPENNPU_PWR_ERR_BUF_TOO_SMALL);
    CHECK(out2 == req_len);
    free(exact);

    CHECK(opennpu_pwr_close(ctx) == OPENNPU_PWR_OK);
    rm_tree_best_effort(root);
    g_pass++;
}

static void test_board_total_and_ambiguity_rejection(const char *base_tmp) {
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_board_total", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);

    make_hwmon_rail(root, "hwmon0", "ina226\n", "VCCINT\n", "4000000\n", NULL, NULL);
    make_hwmon_rail(root, "hwmon1", "ina226\n", "BOARD_TOTAL\n", "12500000\n", NULL, NULL);

    opennpu_pwr_config_t cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(15);
    opennpu_pwr_result_t res;
    CHECK(opennpu_pwr_stop(ctx, &res) == OPENNPU_PWR_OK);
    CHECK(res.agg_mode == OPENNPU_AGG_BOARD_TOTAL_RAIL);
    CHECK(fabs(res.avg_mw - 12500.0) < 1e-2);
    CHECK(opennpu_pwr_close(ctx) == OPENNPU_PWR_OK);

    /* Adding a second BOARD_TOTAL rail must fail closed */
    make_hwmon_rail(root, "hwmon2", "ina226\n", "12V_IN\n", "12500000\n", NULL, NULL);
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_ERR_INVALID_ARG);
    CHECK(ctx == NULL);

    rm_tree_best_effort(root);
    g_pass++;
}

typedef struct {
    opennpu_pwr_ctx_t *ctx;
    opennpu_pwr_status_t rc;
    opennpu_pwr_result_t res;
} stop_race_arg_t;

static void *stop_race_fn(void *arg) {
    stop_race_arg_t *a = (stop_race_arg_t *)arg;
    a->rc = opennpu_pwr_stop(a->ctx, &a->res);
    return NULL;
}

static void test_concurrent_stop_and_immediate_stop(const char *base_tmp) {
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_race", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);
    make_hwmon_rail(root, "hwmon0", "ina226\n", "VCCINT\n", "3000000\n", NULL, NULL);

    opennpu_pwr_config_t cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_OK);

    /* Immediate stop right after start must still have >= 2 samples */
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    opennpu_pwr_result_t imm;
    CHECK(opennpu_pwr_stop(ctx, &imm) == OPENNPU_PWR_OK);
    CHECK(imm.sample_count >= 2);

    /* Two threads calling stop concurrently: exactly one OK, one ERR_STATE */
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(10);
    stop_race_arg_t a1 = { .ctx = ctx };
    stop_race_arg_t a2 = { .ctx = ctx };
    pthread_t t1, t2;
    CHECK(pthread_create(&t1, NULL, stop_race_fn, &a1) == 0);
    CHECK(pthread_create(&t2, NULL, stop_race_fn, &a2) == 0);
    CHECK(pthread_join(t1, NULL) == 0);
    CHECK(pthread_join(t2, NULL) == 0);
    int ok_cnt = (a1.rc == OPENNPU_PWR_OK) + (a2.rc == OPENNPU_PWR_OK);
    int st_cnt = (a1.rc == OPENNPU_PWR_ERR_STATE) + (a2.rc == OPENNPU_PWR_ERR_STATE);
    CHECK(ok_cnt == 1 && st_cnt == 1);

    CHECK(opennpu_pwr_close(ctx) == OPENNPU_PWR_OK);
    rm_tree_best_effort(root);
    g_pass++;
}

static void test_capacity_and_json_validation(const char *base_tmp) {
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_cap", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);

    for (int i = 0; i < OPENNPU_INA226_MAX_RAILS + 1; ++i) {
        char hn[32];
        snprintf(hn, sizeof(hn), "hwmon%02d", i);
        make_hwmon_rail(root, hn, "ina226\n", "VCCINT\n", "1000000\n", NULL, NULL);
    }
    opennpu_pwr_config_t cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_ERR_CAPACITY);

    /* Unterminated string & NaN rejection in JSON formatter */
    opennpu_pwr_result_t bad;
    memset(&bad, 0, sizeof(bad));
    bad.rail_count = 1;
    memset(bad.rails[0].name, 'A', sizeof(bad.rails[0].name));
    char buf[256];
    CHECK(opennpu_pwr_format_json(&bad, 1.0, 1.0, buf, sizeof(buf), NULL) == OPENNPU_PWR_ERR_INVALID_ARG);

    memset(&bad, 0, sizeof(bad));
    bad.avg_mw = NAN;
    CHECK(opennpu_pwr_format_json(&bad, 1.0, 1.0, buf, sizeof(buf), NULL) == OPENNPU_PWR_ERR_INVALID_ARG);

    rm_tree_best_effort(root);
    g_pass++;
}

static void test_graceful_degrade_and_destroy_running(const char *base_tmp) {
    char missing[512];
    CHECK(snprintf(missing, sizeof(missing), "%s/does_not_exist", base_tmp) < (int)sizeof(missing));
    opennpu_pwr_config_t strict_cfg = { .sysfs_root = missing, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&strict_cfg, &ctx) == OPENNPU_PWR_ERR_NO_RAILS);

    opennpu_pwr_config_t deg_cfg = { .sysfs_root = missing, .sample_interval_us = 2000, .allow_empty_rails = true };
    CHECK(opennpu_pwr_create(&deg_cfg, &ctx) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(10);
    opennpu_pwr_result_t res;
    CHECK(opennpu_pwr_stop(ctx, &res) == OPENNPU_PWR_OK);
    CHECK(res.degraded && res.rail_count == 0 && res.sample_count == 0);
    char json[2048];
    CHECK(opennpu_pwr_format_json(&res, 1, 1, json, sizeof(json), NULL) == OPENNPU_PWR_OK);
    CHECK(strstr(json, "\"min_mw\":null,\"avg_mw\":null,\"peak_mw\":null,\"energy_mj\":null"));
    CHECK(strstr(json, "\"gops_per_w\":null,\"tok_per_w\":null"));
    puts(json);
    res.rail_count = 1;
    CHECK(opennpu_pwr_format_json(&res, 1, 1, json, sizeof(json), NULL) == OPENNPU_PWR_OK);
    const char *rails = strstr(json, "\"rails\":[{");
    CHECK(rails && strstr(rails, "\"available\":false,\"min_mw\":null,\"avg_mw\":null"));
    puts(json);
    res.rails[0].available = true;
    res.rails[0].sample_count = 1;
    CHECK(opennpu_pwr_format_json(&res, 1, 1, json, sizeof(json), NULL) == OPENNPU_PWR_OK);
    CHECK(strstr(json, "\"available\":true,\"min_mw\":0.000,\"avg_mw\":0.000"));
    CHECK(opennpu_pwr_close(ctx) == OPENNPU_PWR_OK);

    /* Destroy while running */
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_run_close", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);
    make_hwmon_rail(root, "hwmon0", "ina226\n", "MGTAVCC\n", "1100000\n", NULL, NULL);
    opennpu_pwr_config_t run_cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    CHECK(opennpu_pwr_create(&run_cfg, &ctx) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(10);
    opennpu_pwr_destroy(ctx);
    rm_tree_best_effort(root);
    g_pass++;
}

static void test_real_zcu102_18_rail_hwmon(const char *base_tmp) {
    char root[512];
    CHECK(snprintf(root, sizeof(root), "%s/mock_zcu102_real", base_tmp) < (int)sizeof(root));
    CHECK(mkdir(root, 0700) == 0);

    /* hwmon0..1: max20751 regulators (MUST be ignored!) */
    make_hwmon_rail_full(root, "hwmon0", "max20751\n", NULL, "99000000\n", "3\n", "850\n", "5000\n");
    make_hwmon_rail_full(root, "hwmon1", "max20751\n", NULL, "88000000\n", "2\n", "850\n", "4000\n");

    /* hwmon2..19: 18 real ZCU102 ina226_uXX rails (in1=shunt 3mV, in2=bus 845mV) */
    const char *zcu_names[18] = {
        "ina226_u79\n", "ina226_u76\n", "ina226_u80\n", "ina226_u77\n",
        "ina226_u81\n", "ina226_u87\n", "ina226_u78\n", "ina226_u82\n",
        "ina226_u83\n", "ina226_u84\n", "ina226_u85\n", "ina226_u86\n",
        "ina226_u88\n", "ina226_u89\n", "ina226_u90\n", "ina226_u91\n",
        "ina226_u92\n", "ina226_u93\n"
    };
    /* Rail 0 (u79) uses V*I fallback (no power1_input) to verify in2_input (845 mV) * 2000 mA = 1690 mW,
       NOT in1_input (3 mV) * 2000 mA = 6 mW! Remaining 17 rails use power1_input = 500000 uW (500 mW each). */
    make_hwmon_rail_full(root, "hwmon2", zcu_names[0], NULL, NULL, "3\n", "845\n", "2000\n");
    for (int i = 1; i < 18; ++i) {
        char hn[32];
        CHECK(snprintf(hn, sizeof(hn), "hwmon%d", i + 2) < (int)sizeof(hn));
        make_hwmon_rail_full(root, hn, zcu_names[i], NULL, "500000\n", "3\n", "845\n", "600\n");
    }

    opennpu_pwr_config_t cfg = { .sysfs_root = root, .sample_interval_us = 2000, .allow_empty_rails = false };
    opennpu_pwr_ctx_t *ctx = NULL;
    CHECK(opennpu_pwr_create(&cfg, &ctx) == OPENNPU_PWR_OK);
    CHECK(opennpu_pwr_start(ctx) == OPENNPU_PWR_OK);
    sleep_ms(20);
    opennpu_pwr_result_t res;
    CHECK(opennpu_pwr_stop(ctx, &res) == OPENNPU_PWR_OK);

    CHECK(res.rail_count == 18);
    CHECK(res.agg_mode == OPENNPU_AGG_SUM_SUBSYSTEM_RAILS);
    CHECK(!res.degraded);
    /* Expected total: 1690 mW (u79 via in2_input*curr1_input) + 17 * 500 mW = 10190 mW */
    CHECK(fabs(res.avg_mw - 10190.0) < 1e-2);

    bool saw_vccint = false, saw_ddr = false, saw_mgt = false, saw_vccbram = false, saw_vccaux = false;
    for (size_t i = 0; i < res.rail_count; ++i) {
        if (strstr(res.rails[i].name, "u79") != NULL) {
            CHECK(res.rails[i].kind == OPENNPU_RAIL_VCCINT);
            CHECK(fabs(res.rails[i].avg_mw - 1690.0) < 1e-2);
            saw_vccint = true;
        } else if (strstr(res.rails[i].name, "u80") != NULL) {
            CHECK(res.rails[i].kind == OPENNPU_RAIL_DDR);
            saw_ddr = true;
        } else if (strstr(res.rails[i].name, "u77") != NULL) {
            CHECK(res.rails[i].kind == OPENNPU_RAIL_MGT);
            saw_mgt = true;
        } else if (strstr(res.rails[i].name, "u81") != NULL) {
            CHECK(res.rails[i].kind == OPENNPU_RAIL_VCCBRAM);
            saw_vccbram = true;
        } else if (strstr(res.rails[i].name, "u87") != NULL) {
            CHECK(res.rails[i].kind == OPENNPU_RAIL_VCCAUX);
            saw_vccaux = true;
        }
    }
    CHECK(saw_vccint && saw_ddr && saw_mgt && saw_vccbram && saw_vccaux);

    CHECK(opennpu_pwr_close(ctx) == OPENNPU_PWR_OK);
    rm_tree_best_effort(root);
    g_pass++;
}

int main(int argc, char **argv) {
    const char *base = (argc > 1 && argv[1][0] != '\0') ? argv[1] : getenv("TMPDIR");
    if (!base || base[0] == '\0') {
        base = ".";
    }
    char tmpl[512];
    CHECK(snprintf(tmpl, sizeof(tmpl), "%s/ina226_test_XXXXXX", base) < (int)sizeof(tmpl));
    char *created = mkdtemp(tmpl);
    CHECK(created != NULL);

    test_multi_rail_subsystem_aggregation(created);
    test_board_total_and_ambiguity_rejection(created);
    test_concurrent_stop_and_immediate_stop(created);
    test_capacity_and_json_validation(created);
    test_graceful_degrade_and_destroy_running(created);
    test_real_zcu102_18_rail_hwmon(created);

    rm_tree_best_effort(created);
    printf("test_opennpu_power: %d/6 PASS\n", g_pass);
    return 0;
}
