#include "opennpu_asic_cmdq.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    opennpu_cmdq_ring_t ring;
    opennpu_cmdq_init(&ring);

    /* 1. Test RAFT-Small 8-iteration hardware loop + OP18 GridSample + OP19 Unfold3x3 */
    int rc = opennpu_cmdq_build_raft_iters(&ring, 8U, 0x00100000ULL, 0x00004000U,
                                           3072U, 0x00002000U, 0x00004000U, 2U);
    assert(rc == 0);
    assert(ring.count == 8U);
    assert(ring.active_loop_depth == 0);

    /* 2. Test Gemma 4 E2B Core 1 Power-Gating + Async PLE Prefetch (`OP17`) */
    opennpu_cmdq_init(&ring);
    uint32_t layer_vas[4] = {0x1000U, 0x2000U, 0x3000U, 0x4000U};
    opennpu_ple_async_cfg_t ple = {
        .ple_ddr_base_pa = 0x80000000ULL,
        .num_layers = 4U,
        .vocab_size = 262144U,
        .embed_bytes_per_tok = 512U,
        .l1_ping_sram_addr = 0x00010000U,
        .l1_pong_sram_addr = 0x00018000U
    };
    rc = opennpu_cmdq_enqueue_gemma4_ple_token(&ring, &ple, 42U, layer_vas);
    assert(rc == 0);
    assert(ring.core1_asleep == true);
    /* Verify Core 1 dispatch while power-gated is strictly rejected */
    assert(opennpu_cmdq_push_cores(&ring, 0x3U, 0x1000U, 0x2000U, 1U, 99U) < 0);

    /* 3. Test OP22 Panoramic Projection (strictly NV12 input + Coarse-Mesh Extensibility check) */
    opennpu_cmdq_init(&ring);
    uint16_t ok_pano_cfg = (uint16_t)(0U | (3U << 3) | (1U << 6) | (1U << 9) | (0xFU << 12));
    assert(opennpu_cmdq_push_pano_project(&ring, OPENNPU_XBAR_ROUTE_L2, ok_pano_cfg,
                                          0x0000000110000000ULL, 0x00010000U, 512U, 256U) == 0);
    /* Non-NV12 source format (>1) must be rejected */
    uint16_t bad_fmt_cfg = (uint16_t)(0U | (3U << 3) | (2U << 6));
    assert(opennpu_cmdq_push_pano_project(&ring, OPENNPU_XBAR_ROUTE_L2, bad_fmt_cfg,
                                          0x0000000110000000ULL, 0x00010000U, 512U, 256U) < 0);
    /* Unhardened lens slot 2 (DoubleSphere) rejected unless lowered to Coarse-Mesh target (3) */
    uint16_t raw_dsph_cfg = (uint16_t)(0U | (2U << 3) | (0U << 6));
    assert(opennpu_cmdq_push_pano_project(&ring, OPENNPU_XBAR_ROUTE_L2, raw_dsph_cfg,
                                          0x0000000110000000ULL, 0x00010000U, 512U, 256U) < 0);
    uint16_t mesh_dsph_cfg = (uint16_t)(3U | (2U << 3) | (0U << 6));
    assert(opennpu_cmdq_push_pano_ext(&ring, true, 1U, 640U, 480U,
                                      0x0000000120000000ULL, 0x0000000130000000ULL) == 0);
    assert(opennpu_cmdq_push_pano_project(&ring, OPENNPU_XBAR_ROUTE_L2, mesh_dsph_cfg,
                                          0x0000000110000000ULL, 0x00010000U, 18U, 2U) == 0);
    /* Verify lossless 16-bit dst_w=18 & route=3 decode from 128-bit descriptor */
    const opennpu_cmdq_desc_t *pd = &ring.entries[ring.count - 1U];
    uint16_t dec_w = (uint16_t)(((pd->w[0] >> 18) & 0x3FFFU) | ((pd->w[2] & 0x3U) << 14));
    uint8_t  dec_r = (uint8_t)((pd->w[0] >> 16) & 0x3U);
    assert(dec_w == 18U);
    assert(dec_r == (uint8_t)OPENNPU_XBAR_ROUTE_L2);

    printf("[PASS] test_opennpu_asic_cmdq (RAFT 8-iter loop + Gemma 4 PLE + Core 1 PG + OP22 Pano)\n");
    return 0;
}
