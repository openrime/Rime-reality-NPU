/* SPDX-License-Identifier: Apache-2.0
 *
 * Rime-reality-NPU Lock-Free User-Mode Shared-Memory SQ/CQ Doorbell Implementation.
 */
#include "opennpu_umq.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* Reference RV32IMC firmware processor from `runtime/firmware/opennpu_rv32_fw.c` for mock loopback */
typedef struct opennpu_fw_hw_ops {
    void     (*set_mmu_ctx)(void *hw, uint8_t ctx_id);
    void     (*push_cmdq_128b)(void *hw, const uint32_t desc[4]);
    void     (*wait_cmdq_barrier)(void *hw);
    int      (*high_prio_sqe_pending)(void *hw);
    uint32_t (*sample_next_token)(void *hw, uint32_t prev_tok);
    uint64_t (*read_cycle_counter)(void *hw);
    uint32_t (*read_pano_crc32)(void *hw);
} opennpu_fw_hw_ops_t;

extern void opennpu_rv32_fw_process_sqe(const opennpu_umq_sqe_t *sqe,
                                        opennpu_umq_cqe_t *cqe,
                                        const opennpu_fw_hw_ops_t *ops,
                                        void *hw);

typedef struct mock_uc_ctx {
    opennpu_umq_ring_t      *ring;
    const opennpu_umq_sqe_t *active_sqe;
    uint64_t                 sim_cycles;
    uint32_t                 cmdq_pushed;
    uint32_t                 last_pano_crc32;
    uint8_t                  active_mmu_ctx;
    int                      hi_prio_waiting;
} mock_uc_ctx_t;

static uint8_t mock_ddr_rd_u8(const opennpu_umq_ring_t *ring, uint64_t pa, int is_uv)
{
    if (ring != NULL && ring->mock_ddr_va != NULL &&
        pa >= ring->mock_ddr_pa && (pa - ring->mock_ddr_pa) < (uint64_t)ring->mock_ddr_bytes) {
        return ring->mock_ddr_va[(size_t)(pa - ring->mock_ddr_pa)];
    }
    return is_uv ? 128u : 16u;
}

static int32_t mock_ddr_rd_i32(const opennpu_umq_ring_t *ring, uint64_t pa)
{
    uint32_t b0 = (uint32_t)mock_ddr_rd_u8(ring, pa + 0ULL, 0);
    uint32_t b1 = (uint32_t)mock_ddr_rd_u8(ring, pa + 1ULL, 0);
    uint32_t b2 = (uint32_t)mock_ddr_rd_u8(ring, pa + 2ULL, 0);
    uint32_t b3 = (uint32_t)mock_ddr_rd_u8(ring, pa + 3ULL, 0);
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

static void mock_ddr_wr_u8(opennpu_umq_ring_t *ring, uint64_t pa, uint8_t val)
{
    if (ring != NULL && ring->mock_ddr_va != NULL &&
        pa >= ring->mock_ddr_pa && (pa - ring->mock_ddr_pa) < (uint64_t)ring->mock_ddr_bytes) {
        ring->mock_ddr_va[(size_t)(pa - ring->mock_ddr_pa)] = val;
    }
}

static uint32_t mock_isqrt_u64(uint64_t val)
{
    uint64_t rem = val;
    uint64_t res = 0ULL;
    uint64_t bit_m = 0x4000000000000000ULL;
    for (int b = 0; b < 32; ++b) {
        if (rem >= (res + bit_m)) {
            rem -= (res + bit_m);
            res = (res >> 1) + bit_m;
        } else {
            res >>= 1;
        }
        bit_m >>= 2;
    }
    return (uint32_t)res;
}

static int16_t mock_cordic_atan_lut(int stg)
{
    static const int16_t lut[11] = {12868, 7596, 4014, 2037, 1023, 512, 256, 128, 64, 32, 16};
    return (stg >= 0 && stg < 11) ? lut[stg] : (int16_t)8;
}

static void mock_cordic_sincos_q14(int32_t ang_q14, int16_t *out_cos, int16_t *out_sin)
{
    int32_t x, y = 0, z;
    if (ang_q14 > 25736) {
        x = -9949;
        z = ang_q14 - 51472;
    } else if (ang_q14 < -25736) {
        x = -9949;
        z = ang_q14 + 51472;
    } else {
        x = 9949;
        z = ang_q14;
    }
    for (int k = 0; k < 11; ++k) {
        int32_t xn, yn;
        if (z >= 0) {
            xn = x - (y >> k);
            yn = y + (x >> k);
            z -= (int32_t)mock_cordic_atan_lut(k);
        } else {
            xn = x + (y >> k);
            yn = y - (x >> k);
            z += (int32_t)mock_cordic_atan_lut(k);
        }
        x = xn;
        y = yn;
    }
    *out_cos = (int16_t)x;
    *out_sin = (int16_t)y;
}

static void mock_cordic_atan2_hypot_q14(int32_t yin, int32_t xin, uint16_t *out_hyp, int32_t *out_ang)
{
    if (xin == 0 && yin == 0) {
        *out_hyp = 0u;
        *out_ang = 0;
        return;
    }
    int32_t x, y, z;
    if (xin < 0) {
        x = -xin;
        y = -yin;
        z = (yin >= 0) ? 51472 : -51472;
    } else {
        x = xin;
        y = yin;
        z = 0;
    }
    for (int k = 0; k < 11; ++k) {
        int32_t xn, yn;
        if (y < 0) {
            xn = x - (y >> k);
            yn = y + (x >> k);
            z -= (int32_t)mock_cordic_atan_lut(k);
        } else {
            xn = x + (y >> k);
            yn = y - (x >> k);
            z += (int32_t)mock_cordic_atan_lut(k);
        }
        x = xn;
        y = yn;
    }
    *out_hyp = (uint16_t)((x * 9949) >> 14);
    *out_ang = z;
}

static int32_t mock_sat_q16_8(int64_t val)
{
    if (val > 8388607LL) return 8388607;
    if (val < -8388608LL) return -8388608;
    return (int32_t)val;
}

static void mock_yuv_to_rgb888(uint8_t y_u8, uint8_t u_u8, uint8_t v_u8, int is_bt709,
                               uint8_t *r_o, uint8_t *g_o, uint8_t *b_o)
{
    int32_t c_y = (y_u8 > 16u) ? (((int32_t)y_u8 - 16) * 298) : 0;
    int32_t d_u = (int32_t)u_u8 - 128;
    int32_t e_v = (int32_t)v_u8 - 128;
    int32_t r_s, g_s, b_s;
    if (is_bt709) {
        r_s = (c_y + 459 * e_v + 128) >> 8;
        g_s = (c_y - 55 * d_u - 136 * e_v + 128) >> 8;
        b_s = (c_y + 541 * d_u + 128) >> 8;
    } else {
        r_s = (c_y + 409 * e_v + 128) >> 8;
        g_s = (c_y - 100 * d_u - 208 * e_v + 128) >> 8;
        b_s = (c_y + 516 * d_u + 128) >> 8;
    }
    *r_o = (uint8_t)((r_s < 0) ? 0 : ((r_s > 255) ? 255 : r_s));
    *g_o = (uint8_t)((g_s < 0) ? 0 : ((g_s > 255) ? 255 : g_s));
    *b_o = (uint8_t)((b_s < 0) ? 0 : ((b_s > 255) ? 255 : b_s));
}

static void mock_rgb_to_yuv888(uint8_t r_u8, uint8_t g_u8, uint8_t b_u8, int is_bt709,
                               uint8_t *y_o, uint8_t *u_o, uint8_t *v_o)
{
    int32_t r_i = (int32_t)r_u8, g_i = (int32_t)g_u8, b_i = (int32_t)b_u8;
    int32_t y_s, u_s, v_s;
    if (is_bt709) {
        y_s = ((47 * r_i + 157 * g_i + 16 * b_i + 128) >> 8) + 16;
        u_s = ((-26 * r_i - 87 * g_i + 112 * b_i + 128) >> 8) + 128;
        v_s = ((112 * r_i - 102 * g_i - 10 * b_i + 128) >> 8) + 128;
    } else {
        y_s = ((66 * r_i + 129 * g_i + 25 * b_i + 128) >> 8) + 16;
        u_s = ((-38 * r_i - 74 * g_i + 112 * b_i + 128) >> 8) + 128;
        v_s = ((112 * r_i - 94 * g_i - 18 * b_i + 128) >> 8) + 128;
    }
    *y_o = (uint8_t)y_s;
    *u_o = (uint8_t)u_s;
    *v_o = (uint8_t)v_s;
}

static uint32_t mock_crc32_step_triple(uint32_t crc_in, uint8_t b0, uint8_t b1, uint8_t b2)
{
    uint32_t c = crc_in;
    uint8_t bytes[3];
    bytes[0] = b0;
    bytes[1] = b1;
    bytes[2] = b2;
    for (int bi = 0; bi < 3; ++bi) {
        c ^= (uint32_t)bytes[bi];
        for (int bit_i = 0; bit_i < 8; ++bit_i) {
            c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        }
    }
    return c;
}

/* Bit-exact C11 execution of `rtl/dma/opennpu_pano_proj_2d.sv` for `mock_mode=1` */
static uint32_t mock_exec_op22_from_sqe(opennpu_umq_ring_t *ring, const opennpu_umq_sqe_t *sqe)
{
    uint16_t cfg16    = (uint16_t)((sqe->w[1] >> 16) & 0xFFFFu);
    uint8_t  tgt      = (uint8_t)(cfg16 & 0x7u);
    uint8_t  lens     = (uint8_t)((cfg16 >> 3) & 0x7u);
    uint8_t  sfmt     = (uint8_t)((cfg16 >> 6) & 0x7u);
    int      dual_eye = (cfg16 & OPENNPU_PANO_CFG_DUAL_EYE) != 0u;
    int      wr_ddr   = (cfg16 & OPENNPU_PANO_CFG_WRITE_DDR_NV12) != 0u;
    int      wrap_x   = (cfg16 & OPENNPU_PANO_CFG_WRAP_X) != 0u;
    uint64_t src_pa   = ((uint64_t)(sqe->w[5] & 0xFFu) << 32) | (uint64_t)sqe->w[4];
    uint16_t dst_w    = (uint16_t)(sqe->w[6] & 0xFFFFu);
    uint16_t dst_h    = (uint16_t)((sqe->w[6] >> 16) & 0xFFFFu);
    uint8_t  views    = (uint8_t)((sqe->w[7] >> 16) & 0xFu);
    uint64_t dst_pa   = ((uint64_t)(sqe->w[9] & 0xFFu) << 32) | (uint64_t)sqe->w[8];
    uint16_t src_w    = (uint16_t)((sqe->w[9] >> 8) & 0xFFFFu);
    uint16_t src_h    = (uint16_t)(sqe->w[10] & 0xFFFFu);
    int16_t  qw       = (int16_t)((sqe->w[10] >> 16) & 0xFFFFu);
    int16_t  qx       = (int16_t)(sqe->w[11] & 0xFFFFu);
    int16_t  qy       = (int16_t)((sqe->w[11] >> 16) & 0xFFFFu);
    int16_t  qz       = (int16_t)(sqe->w[12] & 0xFFFFu);
    int16_t  dist_e   = (int16_t)((sqe->w[12] >> 16) & 0xFFFFu);
    uint64_t calib_pa = ((uint64_t)(sqe->w[14] & 0xFFu) << 32) | (uint64_t)sqe->w[13];
    uint32_t dpitch   = (uint32_t)((sqe->w[14] >> 8) & 0xFFFFu);
    uint32_t spitch   = sqe->w[15] & 0x000FFFFFu;

    if (dst_w == 0u || dst_h == 0u) return 0u;
    /* If no mock DDR window is bound and frame exceeds quick bring-up size, cap only when unbound */
    if (ring == NULL || ring->mock_ddr_va == NULL) {
        if (dst_w > 64u) dst_w = 64u;
        if (dst_h > 64u) dst_h = 64u;
    }
    if (src_h == 0u) src_h = 32u;
    if (src_w == 0u) src_w = 64u;
    if (views == 0u) views = 1u;
    if (spitch == 0u) spitch = src_w;
    if (dpitch == 0u) dpitch = dst_w;

    uint16_t eye_w = dual_eye ? (uint16_t)(src_w >> 1) : src_w;
    int32_t cal_fx[2], cal_fy[2], cal_cx[2], cal_cy[2], cal_xi[2];
    int32_t cal_k1[2], cal_k2[2], cal_k3[2], cal_k4[2], cal_p1[2], cal_p2[2], cal_s1[2], cal_s2[2];
    uint32_t cal_off[2];
    int32_t tan_fov_q14 = 16384;
    for (int e = 0; e < 2; ++e) {
        cal_fx[e] = (int32_t)eye_w << 7;
        cal_fy[e] = (int32_t)src_h << 7;
        cal_cx[e] = (e == 0) ? ((((int32_t)eye_w << 8) - 256) >> 1)
                             : (((int32_t)eye_w << 8) + ((((int32_t)eye_w << 8) - 256) >> 1));
        cal_cy[e] = (((int32_t)src_h << 8) - 256) >> 1;
        cal_xi[e] = (lens == 3u || lens == 6u) ? 12288 : 0;
        cal_k1[e] = 0; cal_k2[e] = 0; cal_k3[e] = 0; cal_k4[e] = 0;
        cal_p1[e] = 0; cal_p2[e] = 0; cal_s1[e] = 0; cal_s2[e] = 0;
        cal_off[e] = 0u;
    }
    if (tgt != 3u && calib_pa != 0ULL && ring != NULL && ring->mock_ddr_va != NULL) {
        int eyes_to_load = dual_eye ? 2 : 1;
        for (int e = 0; e < eyes_to_load; ++e) {
            uint64_t eb = calib_pa + (uint64_t)(e * 64);
            cal_fx[e]  = mock_ddr_rd_i32(ring, eb + 0ULL);
            cal_fy[e]  = mock_ddr_rd_i32(ring, eb + 4ULL);
            cal_cx[e]  = mock_ddr_rd_i32(ring, eb + 8ULL);
            cal_cy[e]  = mock_ddr_rd_i32(ring, eb + 12ULL);
            cal_xi[e]  = mock_ddr_rd_i32(ring, eb + 16ULL);
            cal_k1[e]  = mock_ddr_rd_i32(ring, eb + 20ULL);
            cal_k2[e]  = mock_ddr_rd_i32(ring, eb + 24ULL);
            cal_k3[e]  = mock_ddr_rd_i32(ring, eb + 28ULL);
            cal_k4[e]  = mock_ddr_rd_i32(ring, eb + 32ULL);
            cal_p1[e]  = mock_ddr_rd_i32(ring, eb + 36ULL);
            cal_p2[e]  = mock_ddr_rd_i32(ring, eb + 40ULL);
            cal_s1[e]  = mock_ddr_rd_i32(ring, eb + 44ULL);
            cal_s2[e]  = mock_ddr_rd_i32(ring, eb + 48ULL);
            cal_off[e] = (uint32_t)mock_ddr_rd_i32(ring, eb + 52ULL);
            if (e == 0) {
                int32_t tf = mock_ddr_rd_i32(ring, eb + 56ULL);
                uint32_t w15 = (uint32_t)mock_ddr_rd_i32(ring, eb + 60ULL);
                if (tf != 0) tan_fov_q14 = tf;
                if ((w15 & (1u << 16)) != 0u) dist_e = (int16_t)(w15 & 0xFFFFu);
            }
        }
    }

    if (qw == 0 && qx == 0 && qy == 0 && qz == 0) qw = 16384;
    int32_t qxx = ((int32_t)qx * (int32_t)qx) >> 13;
    int32_t qyy = ((int32_t)qy * (int32_t)qy) >> 13;
    int32_t qzz = ((int32_t)qz * (int32_t)qz) >> 13;
    int32_t qxy = ((int32_t)qx * (int32_t)qy) >> 13;
    int32_t qxz = ((int32_t)qx * (int32_t)qz) >> 13;
    int32_t qyz = ((int32_t)qy * (int32_t)qz) >> 13;
    int32_t qwx = ((int32_t)qw * (int32_t)qx) >> 13;
    int32_t qwy = ((int32_t)qw * (int32_t)qy) >> 13;
    int32_t qwz = ((int32_t)qw * (int32_t)qz) >> 13;
    int16_t r00 = (int16_t)(16384 - qyy - qzz), r01 = (int16_t)(qxy - qwz), r02 = (int16_t)(qxz + qwy);
    int16_t r10 = (int16_t)(qxy + qwz), r11 = (int16_t)(16384 - qxx - qzz), r12 = (int16_t)(qyz - qwx);
    int16_t r20 = (int16_t)(qxz - qwy), r21 = (int16_t)(qyz + qwx), r22 = (int16_t)(16384 - qxx - qyy);

    uint32_t crc = 0xFFFFFFFFu;
    uint64_t view_luma_b = (uint64_t)dst_h * (uint64_t)dpitch;
    uint64_t view_nv12_b = view_luma_b + (view_luma_b >> 1);

    for (uint8_t v_idx = 0u; v_idx < views; ++v_idx) {
        for (uint32_t ty0 = 0u; ty0 < (uint32_t)dst_h; ty0 += 16u) {
            for (uint32_t tx0 = 0u; tx0 < (uint32_t)dst_w; tx0 += 16u) {
                uint16_t tile_uv_hsum_u[8] = {0}, tile_uv_hsum_v[8] = {0};
                for (uint32_t ly = 0u; ly < 16u && (ty0 + ly) < (uint32_t)dst_h; ++ly) {
                    uint8_t  even_u = 128u, even_v = 128u;
                    uint32_t cur_y = ty0 + ly;
                    for (uint32_t lx = 0u; lx < 16u && (tx0 + lx) < (uint32_t)dst_w; ++lx) {
                        uint32_t cur_x = tx0 + lx;
                        int      end_row = (lx == 15u) || ((cur_x + 1u) >= (uint32_t)dst_w);
                        int64_t  nx_q14 = ((((int64_t)cur_x * 2LL + 1LL) * 16384LL) / (int64_t)dst_w) - 16384LL;
                        int64_t  ny_q14 = 16384LL - ((((int64_t)cur_y * 2LL + 1LL) * 16384LL) / (int64_t)dst_h);
                        int64_t  mx_q14 = (nx_q14 * (int64_t)tan_fov_q14 * (int64_t)dst_w) / (16384LL * (int64_t)dst_h);
                        int64_t  my_q14 = (ny_q14 * (int64_t)tan_fov_q14) >> 14;
                        int16_t  lx_q14 = 0, ly_q14 = 0, lz_q14 = 16384;

                        if (tgt == 0u) {
                            int32_t lon_q14 = (int32_t)((nx_q14 * 51472LL) >> 14);
                            int32_t lat_q14 = (int32_t)((ny_q14 * 25736LL) >> 14);
                            int16_t c_lon, s_lon, c_lat, s_lat;
                            mock_cordic_sincos_q14(lon_q14, &c_lon, &s_lon);
                            mock_cordic_sincos_q14(lat_q14, &c_lat, &s_lat);
                            lx_q14 = (int16_t)(((int32_t)s_lon * (int32_t)c_lat) >> 14);
                            ly_q14 = s_lat;
                            lz_q14 = (int16_t)(((int32_t)c_lon * (int32_t)c_lat) >> 14);
                        } else if (tgt == 2u) {
                            int64_t r2 = (mx_q14 * mx_q14 + my_q14 * my_q14) >> 14;
                            int64_t disc = 16384LL + (((16384LL - (((int64_t)dist_e * (int64_t)dist_e) >> 14)) * r2) >> 14);
                            uint32_t sq = (disc <= 0LL) ? 0u : mock_isqrt_u64(((uint64_t)disc) << 14);
                            int64_t eta = (((int64_t)dist_e + (int64_t)sq) << 14) / (16384LL + r2);
                            int64_t prx = (eta * mx_q14) >> 14;
                            int64_t pry = (eta * my_q14) >> 14;
                            int64_t prz = eta - (int64_t)dist_e;
                            uint32_t pn = mock_isqrt_u64((uint64_t)(prx * prx + pry * pry + prz * prz));
                            if (pn > 0u) {
                                lx_q14 = (int16_t)((prx << 14) / (int64_t)pn);
                                ly_q14 = (int16_t)((pry << 14) / (int64_t)pn);
                                lz_q14 = (int16_t)((prz << 14) / (int64_t)pn);
                            }
                        } else {
                            uint32_t pn = mock_isqrt_u64(268435456ULL + (uint64_t)(mx_q14 * mx_q14) + (uint64_t)(my_q14 * my_q14));
                            lx_q14 = (int16_t)((mx_q14 << 14) / (int64_t)pn);
                            ly_q14 = (int16_t)((my_q14 << 14) / (int64_t)pn);
                            lz_q14 = (int16_t)(268435456LL / (int64_t)pn);
                        }

                        if (views > 1u) {
                            int32_t vyaw = (int32_t)(((int64_t)v_idx * 102944LL) / (int64_t)views);
                            if (vyaw > 51472) vyaw -= 102944;
                            int16_t cvy, svy;
                            mock_cordic_sincos_q14(vyaw, &cvy, &svy);
                            int32_t vxr = ((int32_t)lx_q14 * (int32_t)cvy + (int32_t)lz_q14 * (int32_t)svy) >> 14;
                            int32_t vzr = (-(int32_t)lx_q14 * (int32_t)svy + (int32_t)lz_q14 * (int32_t)cvy) >> 14;
                            lx_q14 = (int16_t)vxr;
                            lz_q14 = (int16_t)vzr;
                        }

                        int16_t wx_r = (int16_t)(((int64_t)r00 * lx_q14 + (int64_t)r01 * ly_q14 + (int64_t)r02 * lz_q14) >> 14);
                        int16_t wy_r = (int16_t)(((int64_t)r10 * lx_q14 + (int64_t)r11 * ly_q14 + (int64_t)r12 * lz_q14) >> 14);
                        int16_t wz_r = (int16_t)(((int64_t)r20 * lx_q14 + (int64_t)r21 * ly_q14 + (int64_t)r22 * lz_q14) >> 14);

                        uint16_t f_alpha = 256u;
                        if (dual_eye) {
                            if (wz_r >= 1966) f_alpha = 256u;
                            else if (wz_r <= -1966) f_alpha = 0u;
                            else {
                                int64_t t_q8 = (((int64_t)wz_r + 1966LL) * 256LL) / 3932LL;
                                f_alpha = (uint16_t)((t_q8 * t_q8 * (768LL - 2LL * t_q8) + 32768LL) >> 16);
                            }
                        }

                        int need_both = (tgt != 3u) && dual_eye && (f_alpha != 0u) && (f_alpha != 256u);
                        int start_eye = ((tgt != 3u) && dual_eye && (f_alpha == 0u)) ? 1 : 0;
                        int end_eye   = need_both ? 1 : start_eye;
                        uint8_t front_rgb[3] = {0u, 0u, 0u}, eye_rgb[3] = {0u, 0u, 0u};
                        int front_v = 0, sample_v = 1;

                        for (int ep = start_eye; ep <= end_eye; ++ep) {
                            int32_t u_q168 = 0, v_q168 = 0;
                            sample_v = 1;
                            if (tgt == 3u) {
                                uint64_t gx_q12 = ((((uint64_t)cur_x * 2ULL + 1ULL) * 15ULL) << 11) / (uint64_t)dst_w;
                                uint64_t gy_q12 = ((((uint64_t)cur_y * 2ULL + 1ULL) * 15ULL) << 11) / (uint64_t)dst_h;
                                if (gx_q12 > 61440ULL) gx_q12 = 61440ULL;
                                if (gy_q12 > 61440ULL) gy_q12 = 61440ULL;
                                uint32_t mx_i = (uint32_t)(gx_q12 >> 12);
                                uint32_t my_i = (uint32_t)(gy_q12 >> 12);
                                if (mx_i > 14u) mx_i = 14u;
                                if (my_i > 14u) my_i = 14u;
                                int64_t fx_m = (int64_t)(gx_q12 - ((uint64_t)mx_i << 12));
                                int64_t fy_m = (int64_t)(gy_q12 - ((uint64_t)my_i << 12));
                                int32_t mu[4], mv[4];
                                for (int mc = 0; mc < 4; ++mc) {
                                    uint32_t vtx = ((my_i + (uint32_t)((mc >> 1) & 1)) * 16u) + (mx_i + (uint32_t)(mc & 1));
                                    mu[mc] = mock_ddr_rd_i32(ring, calib_pa + (uint64_t)vtx * 8ULL);
                                    mv[mc] = mock_ddr_rd_i32(ring, calib_pa + (uint64_t)vtx * 8ULL + 4ULL);
                                }
                                int64_t mw00 = (4096LL - fx_m) * (4096LL - fy_m);
                                int64_t mw10 = fx_m * (4096LL - fy_m);
                                int64_t mw01 = (4096LL - fx_m) * fy_m;
                                int64_t mw11 = fx_m * fy_m;
                                u_q168 = mock_sat_q16_8((mu[0] * mw00 + mu[1] * mw10 + mu[2] * mw01 + mu[3] * mw11 + 8388608LL) >> 24);
                                v_q168 = mock_sat_q16_8((mv[0] * mw00 + mv[1] * mw10 + mv[2] * mw01 + mv[3] * mw11 + 8388608LL) >> 24);
                            } else {
                                int16_t ex = ep ? (int16_t)(-wx_r) : wx_r;
                                int16_t ey = wy_r;
                                int16_t ez = ep ? (int16_t)(-wz_r) : wz_r;
                                if (lens == 0u) {
                                    uint16_t rho_xz, unused_h;
                                    int32_t az, el;
                                    mock_cordic_atan2_hypot_q14(ex, ez, &rho_xz, &az);
                                    mock_cordic_atan2_hypot_q14(ey, (int32_t)rho_xz, &unused_h, &el);
                                    u_q168 = mock_sat_q16_8(((((int64_t)az + 51472LL) * (int64_t)src_w) << 8) / 102944LL - 128LL);
                                    v_q168 = mock_sat_q16_8((((25736LL - (int64_t)el) * (int64_t)src_h) << 8) / 51472LL - 128LL);
                                } else if (lens == 1u) {
                                    uint16_t rho_xy, unused_h;
                                    int32_t unused_a, theta;
                                    mock_cordic_atan2_hypot_q14(ey, ex, &rho_xy, &unused_a);
                                    mock_cordic_atan2_hypot_q14((int32_t)rho_xy, ez, &unused_h, &theta);
                                    int64_t t2 = ((int64_t)theta * (int64_t)theta) >> 14;
                                    int64_t t4 = (t2 * t2) >> 14;
                                    int64_t t6 = (t4 * t2) >> 14;
                                    int64_t t8 = (t4 * t4) >> 14;
                                    int64_t poly = 16384LL + ((cal_k1[ep] * t2) >> 14) + ((cal_k2[ep] * t4) >> 14)
                                                 + ((cal_k3[ep] * t6) >> 14) + ((cal_k4[ep] * t8) >> 14);
                                    int64_t td = ((int64_t)theta * poly) >> 14;
                                    int64_t xd = (rho_xy > 2u) ? (((int64_t)ex * td) / (int64_t)rho_xy) : 0LL;
                                    int64_t yd = (rho_xy > 2u) ? ((-(int64_t)ey * td) / (int64_t)rho_xy) : 0LL;
                                    u_q168 = mock_sat_q16_8((((int64_t)cal_fx[ep] * xd) >> 14) + cal_cx[ep]);
                                    v_q168 = mock_sat_q16_8((((int64_t)cal_fy[ep] * yd) >> 14) + cal_cy[ep]);
                                } else {
                                    uint16_t rho_xy, rnorm;
                                    int32_t unused_a, unused_b;
                                    mock_cordic_atan2_hypot_q14(ey, ex, &rho_xy, &unused_a);
                                    mock_cordic_atan2_hypot_q14((int32_t)rho_xy, ez, &rnorm, &unused_b);
                                    int64_t denom = (lens == 4u)
                                                  ? (int64_t)ez
                                                  : ((int64_t)ez + (((int64_t)cal_xi[ep] * (int64_t)rnorm) >> 14));
                                    if (denom <= 64LL) {
                                        sample_v = 0;
                                    } else {
                                        int64_t xn = ((int64_t)ex << 14) / denom;
                                        int64_t yn = (-(int64_t)ey << 14) / denom;
                                        int64_t r2 = (xn * xn + yn * yn) >> 14;
                                        int64_t r4 = (r2 * r2) >> 14;
                                        int64_t r6 = (r4 * r2) >> 14;
                                        int64_t r8 = (r4 * r4) >> 14;
                                        int64_t rad = 16384LL + ((cal_k1[ep] * r2) >> 14) + ((cal_k2[ep] * r4) >> 14)
                                                    + ((lens == 3u) ? 0LL : ((cal_k3[ep] * r6) >> 14))
                                                    + ((lens == 6u) ? ((cal_k4[ep] * r8) >> 14) : 0LL);
                                        int64_t xd = ((xn * rad) >> 14)
                                                   + ((2LL * cal_p1[ep] * ((xn * yn) >> 14)) >> 14)
                                                   + ((cal_p2[ep] * (r2 + 2LL * ((xn * xn) >> 14))) >> 14)
                                                   + ((lens == 6u) ? ((cal_s1[ep] * r2) >> 14) : 0LL);
                                        int64_t yd = ((yn * rad) >> 14)
                                                   + ((cal_p1[ep] * (r2 + 2LL * ((yn * yn) >> 14))) >> 14)
                                                   + ((2LL * cal_p2[ep] * ((xn * yn) >> 14)) >> 14)
                                                   + ((lens == 6u) ? ((cal_s2[ep] * r2) >> 14) : 0LL);
                                        u_q168 = mock_sat_q16_8((((int64_t)cal_fx[ep] * xd) >> 14) + cal_cx[ep]);
                                        v_q168 = mock_sat_q16_8((((int64_t)cal_fy[ep] * yd) >> 14) + cal_cy[ep]);
                                    }
                                }
                            }

                            if (!sample_v) {
                                eye_rgb[0] = 0u; eye_rgb[1] = 0u; eye_rgb[2] = 0u;
                            } else {
                                int32_t bx0 = u_q168 >> 8;
                                int32_t by0 = v_q168 >> 8;
                                uint32_t wx8 = (uint32_t)(u_q168 & 0xFF);
                                uint32_t wy8 = (uint32_t)(v_q168 & 0xFF);
                                int sbs = dual_eye && (cal_off[1] == 0u);
                                int32_t h_sw = (int32_t)(src_w >> 1);
                                int32_t exmin = (sbs && ep == 1) ? h_sw : 0;
                                int32_t exmax = sbs ? ((ep == 1) ? ((int32_t)src_w - 1) : (h_sw - 1)) : ((int32_t)src_w - 1);
                                int e_wrap = wrap_x && !dual_eye;
                                uint64_t act_src = src_pa + (uint64_t)cal_off[ep];
                                uint64_t uv_base = act_src + (uint64_t)src_h * (uint64_t)spitch;
                                uint16_t ch_h = (uint16_t)(src_h >> 1);
                                uint8_t cr_r[4], cr_g[4], cr_b[4];

                                for (int ci = 0; ci < 4; ++ci) {
                                    int32_t ccx = bx0 + ((ci & 1) ? 1 : 0);
                                    int32_t ccy = by0 + ((ci & 2) ? 1 : 0);
                                    uint16_t esx;
                                    if (e_wrap) {
                                        int32_t wsx = (ccx < 0) ? (ccx + (int32_t)src_w) : ((ccx >= (int32_t)src_w) ? (ccx - (int32_t)src_w) : ccx);
                                        esx = (uint16_t)((wsx < 0) ? 0 : ((wsx >= (int32_t)src_w) ? ((int32_t)src_w - 1) : wsx));
                                    } else {
                                        esx = (uint16_t)((ccx < exmin) ? exmin : ((ccx > exmax) ? exmax : ccx));
                                    }
                                    uint16_t esy = (uint16_t)((ccy < 0) ? 0 : ((ccy >= (int32_t)src_h) ? ((int32_t)src_h - 1) : ccy));
                                    uint16_t cx0 = (uint16_t)(esx >> 1);
                                    uint16_t cx1 = ((int32_t)(esx + 1u) <= exmax) ? (uint16_t)((esx + 1u) >> 1) : (e_wrap ? 0u : cx0);
                                    uint16_t cy_c = (uint16_t)(esy >> 1);
                                    uint16_t cy_a = ((esy & 1u) == 0u)
                                                  ? ((cy_c == 0u) ? 0u : (uint16_t)(cy_c - 1u))
                                                  : (((uint16_t)(cy_c + 1u) < ch_h) ? (uint16_t)(cy_c + 1u) : cy_c);
                                    uint8_t y_px = mock_ddr_rd_u8(ring, act_src + (uint64_t)esy * spitch + esx, 0);
                                    uint8_t u0_c = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_c * spitch + (uint64_t)cx0 * 2ULL, 1);
                                    uint8_t v0_c = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_c * spitch + (uint64_t)cx0 * 2ULL + 1ULL, 1);
                                    uint8_t u1_c = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_c * spitch + (uint64_t)cx1 * 2ULL, 1);
                                    uint8_t v1_c = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_c * spitch + (uint64_t)cx1 * 2ULL + 1ULL, 1);
                                    uint8_t uh_c = (esx & 1u) ? (uint8_t)(((uint32_t)u0_c + (uint32_t)u1_c + 1u) >> 1) : u0_c;
                                    uint8_t vh_c = (esx & 1u) ? (uint8_t)(((uint32_t)v0_c + (uint32_t)v1_c + 1u) >> 1) : v0_c;
                                    uint8_t u_al = uh_c, v_al = vh_c;
                                    if (cy_a != cy_c) {
                                        uint8_t u0_a = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_a * spitch + (uint64_t)cx0 * 2ULL, 1);
                                        uint8_t v0_a = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_a * spitch + (uint64_t)cx0 * 2ULL + 1ULL, 1);
                                        uint8_t u1_a = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_a * spitch + (uint64_t)cx1 * 2ULL, 1);
                                        uint8_t v1_a = mock_ddr_rd_u8(ring, uv_base + (uint64_t)cy_a * spitch + (uint64_t)cx1 * 2ULL + 1ULL, 1);
                                        uint8_t uh_a = (esx & 1u) ? (uint8_t)(((uint32_t)u0_a + (uint32_t)u1_a + 1u) >> 1) : u0_a;
                                        uint8_t vh_a = (esx & 1u) ? (uint8_t)(((uint32_t)v0_a + (uint32_t)v1_a + 1u) >> 1) : v0_a;
                                        u_al = (uint8_t)((3u * (uint32_t)uh_c + (uint32_t)uh_a + 2u) >> 2);
                                        v_al = (uint8_t)((3u * (uint32_t)vh_c + (uint32_t)vh_a + 2u) >> 2);
                                    }
                                    mock_yuv_to_rgb888(y_px, u_al, v_al, (sfmt & 1u) != 0u, &cr_r[ci], &cr_g[ci], &cr_b[ci]);
                                }
                                uint32_t w00 = (256u - wx8) * (256u - wy8);
                                uint32_t w01 = wx8 * (256u - wy8);
                                uint32_t w10 = (256u - wx8) * wy8;
                                uint32_t w11 = wx8 * wy8;
                                eye_rgb[0] = (uint8_t)((cr_r[0] * w00 + cr_r[1] * w01 + cr_r[2] * w10 + cr_r[3] * w11 + 32768u) >> 16);
                                eye_rgb[1] = (uint8_t)((cr_g[0] * w00 + cr_g[1] * w01 + cr_g[2] * w10 + cr_g[3] * w11 + 32768u) >> 16);
                                eye_rgb[2] = (uint8_t)((cr_b[0] * w00 + cr_b[1] * w01 + cr_b[2] * w10 + cr_b[3] * w11 + 32768u) >> 16);
                            }
                            if (need_both && ep == 0) {
                                front_rgb[0] = eye_rgb[0];
                                front_rgb[1] = eye_rgb[1];
                                front_rgb[2] = eye_rgb[2];
                                front_v = sample_v;
                            }
                        }

                        uint8_t res_r, res_g, res_b;
                        int final_v;
                        if (need_both) {
                            uint32_t r_alpha = 256u - (uint32_t)f_alpha;
                            res_r = (uint8_t)(((uint32_t)front_rgb[0] * f_alpha + (uint32_t)eye_rgb[0] * r_alpha + 128u) >> 8);
                            res_g = (uint8_t)(((uint32_t)front_rgb[1] * f_alpha + (uint32_t)eye_rgb[1] * r_alpha + 128u) >> 8);
                            res_b = (uint8_t)(((uint32_t)front_rgb[2] * f_alpha + (uint32_t)eye_rgb[2] * r_alpha + 128u) >> 8);
                            final_v = front_v || sample_v;
                        } else {
                            res_r = eye_rgb[0];
                            res_g = eye_rgb[1];
                            res_b = eye_rgb[2];
                            final_v = sample_v;
                        }

                        crc = mock_crc32_step_triple(crc, res_r, res_g, res_b);

                        if (wr_ddr && ring != NULL && ring->mock_ddr_va != NULL) {
                            uint8_t out_y = 16u, out_u = 128u, out_v = 128u;
                            if (final_v) {
                                mock_rgb_to_yuv888(res_r, res_g, res_b, (sfmt & 1u) != 0u, &out_y, &out_u, &out_v);
                            }
                            uint64_t v_base = dst_pa + (uint64_t)v_idx * (uint64_t)view_nv12_b;
                            mock_ddr_wr_u8(ring, v_base + (uint64_t)cur_y * dpitch + cur_x, out_y);
                            uint16_t pair_i = (uint16_t)(lx >> 1);
                            if ((lx & 1u) == 0u) {
                                even_u = out_u;
                                even_v = out_v;
                                if (end_row) {
                                    uint16_t hu = (uint16_t)((uint16_t)out_u << 1);
                                    uint16_t hv = (uint16_t)((uint16_t)out_v << 1);
                                    if ((ly & 1u) == 0u) {
                                        tile_uv_hsum_u[pair_i] = hu;
                                        tile_uv_hsum_v[pair_i] = hv;
                                        if ((cur_y + 1u) >= (uint32_t)dst_h) {
                                            uint64_t uv_pa = v_base + view_luma_b + (uint64_t)(cur_y >> 1) * dpitch + tx0 + (uint64_t)pair_i * 2ULL;
                                            mock_ddr_wr_u8(ring, uv_pa, out_u);
                                            mock_ddr_wr_u8(ring, uv_pa + 1ULL, out_v);
                                        }
                                    } else {
                                        uint64_t uv_pa = v_base + view_luma_b + (uint64_t)(cur_y >> 1) * dpitch + tx0 + (uint64_t)pair_i * 2ULL;
                                        mock_ddr_wr_u8(ring, uv_pa, (uint8_t)(((uint32_t)tile_uv_hsum_u[pair_i] + hu + 2u) >> 2));
                                        mock_ddr_wr_u8(ring, uv_pa + 1ULL, (uint8_t)(((uint32_t)tile_uv_hsum_v[pair_i] + hv + 2u) >> 2));
                                    }
                                }
                            } else {
                                uint16_t hu = (uint16_t)((uint16_t)even_u + (uint16_t)out_u);
                                uint16_t hv = (uint16_t)((uint16_t)even_v + (uint16_t)out_v);
                                if ((ly & 1u) == 0u) {
                                    tile_uv_hsum_u[pair_i] = hu;
                                    tile_uv_hsum_v[pair_i] = hv;
                                    if ((cur_y + 1u) >= (uint32_t)dst_h) {
                                        uint64_t uv_pa = v_base + view_luma_b + (uint64_t)(cur_y >> 1) * dpitch + tx0 + (uint64_t)pair_i * 2ULL;
                                        mock_ddr_wr_u8(ring, uv_pa, (uint8_t)((hu + 1u) >> 1));
                                        mock_ddr_wr_u8(ring, uv_pa + 1ULL, (uint8_t)((hv + 1u) >> 1));
                                    }
                                } else {
                                    uint64_t uv_pa = v_base + view_luma_b + (uint64_t)(cur_y >> 1) * dpitch + tx0 + (uint64_t)pair_i * 2ULL;
                                    mock_ddr_wr_u8(ring, uv_pa, (uint8_t)(((uint32_t)tile_uv_hsum_u[pair_i] + hu + 2u) >> 2));
                                    mock_ddr_wr_u8(ring, uv_pa + 1ULL, (uint8_t)(((uint32_t)tile_uv_hsum_v[pair_i] + hv + 2u) >> 2));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return ~crc;
}

static void mock_set_mmu_ctx(void *hw, uint8_t ctx_id)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    m->active_mmu_ctx = ctx_id;
    m->sim_cycles += 2ULL;
}

static void mock_push_cmdq(void *hw, const uint32_t desc[4])
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    m->cmdq_pushed++;
    m->sim_cycles += 16ULL;
    if ((desc[0] & 0xFFu) == 0x02u && ((desc[0] >> 8) & 0xFFu) == 22u && m->active_sqe != NULL) {
        m->last_pano_crc32 = mock_exec_op22_from_sqe(m->ring, m->active_sqe);
    }
}

static uint32_t mock_read_pano_crc32(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    return m->last_pano_crc32;
}

static void mock_wait_barrier(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    m->sim_cycles += 32ULL;
}

static int mock_hi_pending(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    return m->hi_prio_waiting;
}

static uint64_t mock_read_cycles(void *hw)
{
    mock_uc_ctx_t *m = (mock_uc_ctx_t *)hw;
    return m->sim_cycles;
}

static int is_power_of_two_u16(uint16_t v)
{
    return (v >= 4u) && ((v & (uint16_t)(v - 1u)) == 0u);
}

static inline void mmio_wr32(volatile uint32_t *base, uint32_t byte_off, uint32_t val)
{
    if (base != NULL) {
        base[byte_off >> 2] = val;
    }
}

static inline uint32_t mmio_rd32(volatile uint32_t *base, uint32_t byte_off)
{
    return (base != NULL) ? base[byte_off >> 2] : 0u;
}

int opennpu_umq_init(opennpu_umq_ring_t *ring,
                     uint16_t capacity,
                     void *sq_shared_va, uint64_t sq_phys_pa,
                     void *cq_shared_va, uint64_t cq_phys_pa,
                     volatile uint32_t *doorbell_mmio,
                     uint8_t irq_coalesce,
                     int mock_mode)
{
    if (ring == NULL) return -1;
    if (capacity == 0u) capacity = OPENNPU_UMQ_DEFAULT_CAPACITY;
    if (!is_power_of_two_u16(capacity)) return -1;

    memset(ring, 0, sizeof(*ring));
    ring->capacity     = capacity;
    ring->ring_mask    = (uint16_t)(capacity - 1u);
    ring->irq_coalesce = (irq_coalesce == 0u) ? 1u : irq_coalesce;
    ring->mock_mode    = (uint8_t)(mock_mode ? 1u : 0u);

    if (sq_shared_va == NULL || cq_shared_va == NULL) {
        if (!mock_mode) return -1;
        ring->sq = (opennpu_umq_sqe_t *)calloc(capacity, sizeof(opennpu_umq_sqe_t));
        ring->cq = (opennpu_umq_cqe_t *)calloc(capacity, sizeof(opennpu_umq_cqe_t));
        volatile uint32_t *regs = (volatile uint32_t *)calloc(16u, sizeof(uint32_t));
        if (ring->sq == NULL || ring->cq == NULL || regs == NULL) {
            free(ring->sq);
            free(ring->cq);
            free((void *)regs);
            return -1;
        }
        ring->doorbell_mmio    = regs;
        ring->sq_phys_pa       = 0x0000000100000000ULL;
        ring->cq_phys_pa       = 0x0000000100010000ULL;
        ring->owns_backing_mem = 1u;
    } else {
        ring->sq            = (opennpu_umq_sqe_t *)sq_shared_va;
        ring->cq            = (opennpu_umq_cqe_t *)cq_shared_va;
        ring->sq_phys_pa    = sq_phys_pa;
        ring->cq_phys_pa    = cq_phys_pa;
        ring->doorbell_mmio = doorbell_mmio;
    }

    /* Program Doorbell CSRs once at setup time (zero runtime syscalls thereafter!) */
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_BASE_LO, (uint32_t)(ring->sq_phys_pa & 0xFFFFFFFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_BASE_HI, (uint32_t)((ring->sq_phys_pa >> 32) & 0xFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_BASE_LO, (uint32_t)(ring->cq_phys_pa & 0xFFFFFFFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_BASE_HI, (uint32_t)((ring->cq_phys_pa >> 32) & 0xFFULL));
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_RING_MASK,  ring->ring_mask);
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_IRQ_COALESCE, ring->irq_coalesce);
    return 0;
}

void opennpu_umq_destroy(opennpu_umq_ring_t *ring)
{
    if (ring == NULL) return;
    if (ring->owns_backing_mem) {
        free(ring->sq);
        free(ring->cq);
        free((void *)ring->doorbell_mmio);
    }
    memset(ring, 0, sizeof(*ring));
}

void opennpu_umq_build_vision_sqe(opennpu_umq_sqe_t *sqe,
                                  uint16_t job_tag,
                                  uint8_t prio_class,
                                  uint8_t mmu_ctx,
                                  uint8_t num_stages,
                                  uint32_t c0_base_va,
                                  uint32_t c1_base_va,
                                  uint16_t pages_per_stage)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_STATIC_VISION
              | ((uint32_t)prio_class << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | ((uint32_t)num_stages << 8)
              | (1u << 16);
    sqe->w[2] = c0_base_va;
    sqe->w[3] = c1_base_va;
    sqe->w[7] = (uint32_t)pages_per_stage;
}

void opennpu_umq_build_raft_sqe(opennpu_umq_sqe_t *sqe,
                                uint16_t job_tag,
                                uint8_t mmu_ctx,
                                uint16_t gru_iters,
                                uint32_t c0_gru_va,
                                uint32_t c1_gru_va,
                                uint16_t pages,
                                uint64_t corr_pyramid_pa,
                                uint32_t l1_warp_dst,
                                uint16_t num_queries)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_RAFT_FLOW
              | ((uint32_t)OPENNPU_PRIO_VISION_RT << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | (1u << 8)
              | ((uint32_t)gru_iters << 16);
    sqe->w[2] = c0_gru_va;
    sqe->w[3] = c1_gru_va;
    sqe->w[4] = (uint32_t)(corr_pyramid_pa & 0xFFFFFFFFULL);
    sqe->w[5] = (uint32_t)((corr_pyramid_pa >> 32) & 0xFFULL)
              | ((l1_warp_dst & 0x00FFFFFFu) << 8);
    sqe->w[6] = (uint32_t)num_queries;
    sqe->w[7] = (uint32_t)pages;
}

void opennpu_umq_build_gemma_ple_sqe(opennpu_umq_sqe_t *sqe,
                                     uint16_t job_tag,
                                     uint8_t mmu_ctx,
                                     uint8_t num_layers,
                                     uint16_t max_tokens_batch,
                                     uint32_t c0_decode_va,
                                     uint16_t pages_per_layer,
                                     uint64_t ple_table_pa,
                                     uint32_t ple_layer_stride,
                                     uint16_t ple_row_bytes,
                                     uint32_t l1_ping_sram,
                                     uint32_t initial_token_id)
{
    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0] = (uint32_t)OPENNPU_JOB_GEMMA_PLE_DECODE
              | ((uint32_t)OPENNPU_PRIO_VLM_BG << 8)
              | ((uint32_t)job_tag << 16);
    sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
              | ((uint32_t)num_layers << 8)
              | ((uint32_t)max_tokens_batch << 16);
    sqe->w[2] = c0_decode_va;
    sqe->w[4] = (uint32_t)(ple_table_pa & 0xFFFFFFFFULL);
    sqe->w[5] = (uint32_t)((ple_table_pa >> 32) & 0xFFULL)
              | ((l1_ping_sram & 0x00FFFFFFu) << 8);
    sqe->w[6] = ple_layer_stride;
    sqe->w[7] = (uint32_t)pages_per_layer | ((uint32_t)ple_row_bytes << 16);
    sqe->w[8] = initial_token_id;
}

void opennpu_umq_build_pano_vision_sqe(opennpu_umq_sqe_t *sqe,
                                       uint16_t job_tag,
                                       uint8_t prio_class,
                                       uint8_t mmu_ctx,
                                       uint16_t pano_cfg16,
                                       uint8_t num_vision_stages,
                                       uint8_t num_views,
                                       uint64_t src_nv12_ddr_pa,
                                       uint16_t src_w,
                                       uint16_t src_h,
                                       uint32_t dst_onchip_sram,
                                       uint64_t dst_nv12_ddr_pa,
                                       uint16_t dst_w,
                                       uint16_t dst_h,
                                       const int16_t imu_quat_wxyz_q14[4],
                                       uint32_t c0_base_va,
                                       uint32_t c1_base_va,
                                       uint16_t pages_per_stage)
{
    int16_t qw = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[0] : (int16_t)16384;
    int16_t qx = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[1] : (int16_t)0;
    int16_t qy = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[2] : (int16_t)0;
    int16_t qz = (imu_quat_wxyz_q14 != NULL) ? imu_quat_wxyz_q14[3] : (int16_t)0;

    memset(sqe, 0, sizeof(*sqe));
    sqe->w[0]  = (uint32_t)OPENNPU_JOB_PANO_VISION
               | ((uint32_t)prio_class << 8)
               | ((uint32_t)job_tag << 16);
    sqe->w[1]  = (uint32_t)(mmu_ctx & 0x3u)
               | ((uint32_t)num_vision_stages << 8)
               | ((uint32_t)pano_cfg16 << 16);
    sqe->w[2]  = c0_base_va;
    sqe->w[3]  = c1_base_va;
    sqe->w[4]  = (uint32_t)(src_nv12_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[5]  = (uint32_t)((src_nv12_ddr_pa >> 32) & 0xFFULL)
               | ((dst_onchip_sram & 0x00FFFFFFu) << 8);
    sqe->w[6]  = (uint32_t)dst_w | ((uint32_t)dst_h << 16);
    sqe->w[7]  = (uint32_t)pages_per_stage | (((uint32_t)(num_views & 0xFu)) << 16);
    sqe->w[8]  = (uint32_t)(dst_nv12_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[9]  = (uint32_t)((dst_nv12_ddr_pa >> 32) & 0xFFULL)
               | ((uint32_t)src_w << 8);
    sqe->w[10] = (uint32_t)src_h | (((uint32_t)(uint16_t)qw) << 16);
    sqe->w[11] = ((uint32_t)(uint16_t)qx) | (((uint32_t)(uint16_t)qy) << 16);
    sqe->w[12] = ((uint32_t)(uint16_t)qz) | (8192u << 16);
}

void opennpu_umq_set_pano_calib_ext(opennpu_umq_sqe_t *sqe,
                                    uint64_t calib_or_mesh_ddr_pa,
                                    uint16_t dst_nv12_pitch,
                                    uint32_t src_nv12_pitch,
                                    uint8_t route_override)
{
    if (sqe == NULL) return;
    sqe->w[13] = (uint32_t)(calib_or_mesh_ddr_pa & 0xFFFFFFFFULL);
    sqe->w[14] = (uint32_t)((calib_or_mesh_ddr_pa >> 32) & 0xFFULL)
               | ((uint32_t)dst_nv12_pitch << 8)
               | (((uint32_t)(route_override & 0x3u)) << 24);
    sqe->w[15] = src_nv12_pitch & 0x000FFFFFu;
}

void opennpu_umq_set_pano_sphere_dist(opennpu_umq_sqe_t *sqe, int16_t sphere_dist_q14)
{
    if (sqe == NULL) return;
    sqe->w[12] = (sqe->w[12] & 0x0000FFFFu) | (((uint32_t)(uint16_t)sphere_dist_q14) << 16);
}

int opennpu_umq_bind_mock_ddr(opennpu_umq_ring_t *ring,
                              void *ddr_va,
                              uint64_t ddr_base_pa,
                              size_t ddr_bytes)
{
    if (ring == NULL || !ring->mock_mode) return -1;
    ring->mock_ddr_va    = (uint8_t *)ddr_va;
    ring->mock_ddr_pa    = ddr_base_pa;
    ring->mock_ddr_bytes = ddr_bytes;
    return 0;
}

int opennpu_umq_sqe_from_graph_plan(const void *graph_plan_bytes,
                                    size_t graph_plan_len,
                                    uint16_t job_tag,
                                    uint8_t mmu_ctx,
                                    uint32_t initial_token_id,
                                    opennpu_umq_sqe_t *out_sqe)
{
    if (graph_plan_bytes == NULL || out_sqe == NULL ||
        graph_plan_len < sizeof(opennpu_graph_plan_hdr_t)) {
        return -1;
    }
    opennpu_graph_plan_hdr_t hdr;
    memcpy(&hdr, graph_plan_bytes, sizeof(hdr));
    if (hdr.magic != OPENNPU_GRAPH_PLAN_MAGIC || hdr.version != OPENNPU_GRAPH_PLAN_VERSION) {
        return -1;
    }
    size_t expected_min = sizeof(hdr) + (size_t)hdr.stage_desc_count * sizeof(opennpu_graph_stage_desc_t);
    if (graph_plan_len < expected_min) {
        return -1;
    }

    memset(out_sqe, 0, sizeof(*out_sqe));
    out_sqe->w[0] = (uint32_t)hdr.job_type
                  | ((uint32_t)hdr.prio_class << 8)
                  | ((uint32_t)job_tag << 16);
    out_sqe->w[1] = (uint32_t)(mmu_ctx & 0x3u)
                  | ((uint32_t)(hdr.num_stages & 0xFFu) << 8)
                  | ((uint32_t)hdr.iters_or_tokens << 16);
    out_sqe->w[2] = hdr.c0_table_base_va;
    out_sqe->w[3] = hdr.c1_table_base_va;
    out_sqe->w[4] = (uint32_t)(hdr.ext_base_pa & 0xFFFFFFFFULL);
    out_sqe->w[5] = (uint32_t)((hdr.ext_base_pa >> 32) & 0xFFULL)
                  | ((hdr.l1_sram_offset & 0x00FFFFFFu) << 8);
    out_sqe->w[6] = hdr.ple_layer_stride;
    out_sqe->w[7] = (uint32_t)hdr.pages_per_stage | ((uint32_t)hdr.ple_row_bytes << 16);
    out_sqe->w[8] = initial_token_id;
    return 0;
}

static void mock_drain_doorbell(opennpu_umq_ring_t *ring)
{
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t sq_head = (uint16_t)(status & 0xFFFFu);
    uint16_t cq_tail = (uint16_t)((status >> 16) & 0xFFFFu);

    /* Separate pending entries into High-Priority (<=1) and Low-Priority (>=2),
     * reproducing the hardware dual-queue preemption behavior of `opennpu_doorbell_sqcq.sv`! */
    uint16_t pending = (uint16_t)((ring->sq_tail - sq_head) & ring->ring_mask);
    if (pending == 0u) return;

    opennpu_fw_hw_ops_t ops;
    ops.set_mmu_ctx           = mock_set_mmu_ctx;
    ops.push_cmdq_128b        = mock_push_cmdq;
    ops.wait_cmdq_barrier     = mock_wait_barrier;
    ops.high_prio_sqe_pending = mock_hi_pending;
    ops.sample_next_token     = NULL;
    ops.read_cycle_counter    = mock_read_cycles;
    ops.read_pano_crc32       = mock_read_pano_crc32;

    mock_uc_ctx_t uc;
    memset(&uc, 0, sizeof(uc));
    uc.ring = ring;

    /* Check if any High-Priority Vision/ISP SQE is queued alongside a Low-Priority VLM SQE */
    int has_hi = 0;
    for (uint16_t i = 0u; i < pending; ++i) {
        const opennpu_umq_sqe_t *cand = &ring->sq[(sq_head + i) & ring->ring_mask];
        uint8_t prio = (uint8_t)((cand->w[0] >> 8) & 0xFFu);
        if (prio <= OPENNPU_PRIO_VISION_RT) {
            has_hi = 1;
        }
    }

    /* Pass 1: If a VLM SQE is at the head while a High-Priority SQE arrived right behind it,
     * test/simulate token-boundary preemption (`uc.hi_prio_waiting = 1`) or strict priority pop.
     * In hardware, if VLM started first and Vision arrived mid-flight, VLM yields after token 1,
     * then Vision runs immediately! If both were batched before doorbell, Vision pops first! */
    for (int pass = 0; pass < 2; ++pass) {
        for (uint16_t i = 0u; i < pending; ++i) {
            const opennpu_umq_sqe_t *s = &ring->sq[(sq_head + i) & ring->ring_mask];
            uint8_t prio = (uint8_t)((s->w[0] >> 8) & 0xFFu);
            int is_hi = (prio <= OPENNPU_PRIO_VISION_RT);
            if ((pass == 0 && !is_hi) || (pass == 1 && is_hi)) {
                continue;
            }
            uc.hi_prio_waiting = (!is_hi && has_hi) ? 1 : 0;
            uc.active_sqe      = s;
            opennpu_umq_cqe_t cqe;
            opennpu_rv32_fw_process_sqe(s, &cqe, &ops, &uc);
            ring->cq[cq_tail & ring->ring_mask] = cqe;
            cq_tail = (uint16_t)((cq_tail + 1u) & ring->ring_mask);
        }
    }
    sq_head = ring->sq_tail;
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS,
              ((uint32_t)cq_tail << 16) | (uint32_t)sq_head);
}

int opennpu_umq_enqueue_sqe(opennpu_umq_ring_t *ring,
                            const opennpu_umq_sqe_t *sqe,
                            int ring_doorbell_now)
{
    if (ring == NULL || sqe == NULL) return -1;
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t sq_head = (uint16_t)(status & 0xFFFFu);
    uint16_t next_tail = (uint16_t)((ring->sq_tail + 1u) & ring->ring_mask);
    if (next_tail == sq_head) {
        return -1; /* Ring full */
    }

    ring->sq[ring->sq_tail] = *sqe;
    atomic_thread_fence(memory_order_release);
    ring->sq_tail = next_tail;
    ring->sqes_submitted++;

    if (ring_doorbell_now) {
        opennpu_umq_ring_doorbell(ring);
    }
    return 0;
}

void opennpu_umq_ring_doorbell(opennpu_umq_ring_t *ring)
{
    if (ring == NULL) return;
    atomic_thread_fence(memory_order_release);
    /* Single 32-bit user-space MMIO store - ZERO kernel syscalls! */
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_SQ_TAIL_DOORBELL, ring->sq_tail);
    ring->doorbell_writes++;
    if (ring->mock_mode) {
        mock_drain_doorbell(ring);
    }
}

int opennpu_umq_bind_isp_trigger(opennpu_umq_ring_t *ring, const opennpu_umq_sqe_t *preset_sqe)
{
    if (ring == NULL || preset_sqe == NULL) return -1;
    ring->isp_preset_sqe = *preset_sqe;
    /* Force ISP trigger SQE to hard-real-time priority 0 */
    ring->isp_preset_sqe.w[0] = (ring->isp_preset_sqe.w[0] & 0xFFFF00FFu)
                              | ((uint32_t)OPENNPU_PRIO_ISP_HARD_RT << 8);
    ring->isp_trigger_bound = 1u;
    return 0;
}

int opennpu_umq_mock_fire_isp_trigger(opennpu_umq_ring_t *ring)
{
    if (ring == NULL || !ring->mock_mode || !ring->isp_trigger_bound) return -1;
    /* Direct hardware ISP pulse: enqueues & executes without any Host `doorbell_writes` increment! */
    uint64_t saved_db = ring->doorbell_writes;
    int rc = opennpu_umq_enqueue_sqe(ring, &ring->isp_preset_sqe, 1);
    ring->doorbell_writes = saved_db;
    return rc;
}

int opennpu_umq_poll_cq(opennpu_umq_ring_t *ring, opennpu_umq_cqe_t *out_cqe)
{
    if (ring == NULL || out_cqe == NULL) return -1;
    uint32_t status = mmio_rd32(ring->doorbell_mmio, OPENNPU_DB_REG_STATUS);
    uint16_t cq_tail = (uint16_t)((status >> 16) & 0xFFFFu);
    if (ring->cq_head == cq_tail) {
        return 0; /* Empty */
    }
    atomic_thread_fence(memory_order_acquire);
    *out_cqe = ring->cq[ring->cq_head];
    ring->cq_head = (uint16_t)((ring->cq_head + 1u) & ring->ring_mask);
    ring->cqes_reaped++;
    uint8_t cqe_status = (uint8_t)((out_cqe->w[0] >> 16) & 0xFFu);
    if (cqe_status == OPENNPU_CQE_STATUS_PREEMPTED_YIELD) {
        ring->preemptions_seen++;
    }
    mmio_wr32(ring->doorbell_mmio, OPENNPU_DB_REG_CQ_HEAD_ACK, ring->cq_head);
    return 1;
}
