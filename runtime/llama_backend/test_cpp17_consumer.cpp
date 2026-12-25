#include "ggml_opennpu.h"
#include "opennpu_gguf_q4_repack.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CPP_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CPP_CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

int main() {
    ggml_backend_reg_t reg = ggml_backend_opennpu_reg();
    CPP_CHECK(reg != nullptr);
    CPP_CHECK(reg->api_version == GGML_BACKEND_API_VERSION);
    CPP_CHECK(std::strcmp(ggml_backend_reg_name(reg), "OpenNPU") == 0);
    CPP_CHECK(ggml_backend_reg_dev_count(reg) == 1U);

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0U);
    CPP_CHECK(dev != nullptr);
    CPP_CHECK(dev->iface.offload_op == nullptr);

    ggml_opennpu_config_t cfg;
    ggml_backend_opennpu_config_default(&cfg);
    cfg.mock_mode = true;
    ggml_backend_t be = ggml_backend_opennpu_init_with_config(&cfg);
    CPP_CHECK(be != nullptr);
    CPP_CHECK(ggml_backend_is_opennpu(be));

    ggml_backend_buffer_t buf = ggml_backend_opennpu_alloc_buffer(
        be, 64U * 1024U, GGML_BACKEND_BUFFER_USAGE_COMPUTE
    );
    CPP_CHECK(buf != nullptr);

    /* Verify C++17 linkage to bridge helper */
    size_t w4_b = 0U;
    CPP_CHECK(opennpu_w4_g32_bytes(32U, 32U, &w4_b) == OPENNPU_REPACK_OK);
    CPP_CHECK(w4_b == 576U);

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    std::printf("[PASS] test_cpp17_consumer (linked C++17 ABI v3 runtime)\n");
    return 0;
}
