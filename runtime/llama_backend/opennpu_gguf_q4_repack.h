/* SPDX-License-Identifier: Apache-2.0 */
/**
 * @file opennpu_gguf_q4_repack.h
 * @brief Zero-Loss GGUF Q4_0 (group=32) -> OpenNPU W4-g32 Hardware Tile Repacker.
 *
 * Pure header-only C11 / C++17 implementation with zero external dependencies beyond
 * <float.h>, <stddef.h>, <stdint.h>, and <string.h>. Assumes IEEE-754 binary32 `float`
 * (verified at compile time) and little-endian byte order for GGUF / W4-g32 buffers.
 *
 * Exact Bit-Level Contract:
 *   1. Upstream ggml / GGUF Q4_0 layout (`block_q4_0`, 18 bytes per 32 contiguous K weights
 *      for one output row n in [0, N-1], with K % 32 == 0 and N % 32 == 0):
 *        - bytes [0..1]  : IEEE-754 binary16 (FP16) little-endian group scale `d`
 *        - bytes [2..17] : 16 bytes `qs[0..15]` carrying 32 offset-binary 4-bit nibbles:
 *            * k_local = j      (0..15)  : u = (qs[j] & 0x0F),        q = (int)u - 8 in [-8..+7]
 *            * k_local = j + 16 (16..31) : u = ((qs[j] >> 4) & 0x0F), q = (int)u - 8 in [-8..+7]
 *
 *   2. Frozen OpenNPU hardware W4-g32 panel layout:
 *        - Logical matrix shape: [N/32, K/32, 576 bytes] (9 x 64B cache lines per 32x32 block):
 *            * Line 0 (bytes 0..63)   : 32 x IEEE-754 RNE BF16 (uint16_t LE) per-column scales
 *            * Lines 1..8 (64..575)   : 32 K-rows x 16 bytes/row (even column in low nibble [3:0],
 *                                       odd column in high nibble [7:4]), encoded as 4-bit
 *                                       signed two's complement [-8..+7].
 *
 *   3. Zero 4-bit Re-Quantization Loss:
 *        For every weight nibble u in [0..15] representing q = u - 8 in [-8..+7], the 4-bit
 *        two's-complement representation of q is EXACTLY `(u ^ 0x08U) & 0x0FU`!
 *        - u=0  (q=-8) -> 0x8 (-8)
 *        - u=7  (q=-1) -> 0xF (-1)
 *        - u=8  (q= 0) -> 0x0 ( 0)
 *        - u=15 (q=+7) -> 0x7 (+7)
 *        Every 4-bit integer weight is preserved with literally 0-bit loss (1:1 bijection);
 *        only the per-group FP16 scale `d` is converted via exact IEEE-754 RNE FP16->FP32->BF16.
 *        Because N/32 is the outermost dimension, any 32-column-aligned N-chunk slice
 *        [col_start .. col_start + chunk_n) is a zero-copy contiguous byte slice inside the
 *        repacked buffer.
 */
#ifndef OPENNPU_GGUF_Q4_REPACK_H
#define OPENNPU_GGUF_Q4_REPACK_H

#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__cplusplus)
#define OPENNPU_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define OPENNPU_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

OPENNPU_STATIC_ASSERT(sizeof(float) == sizeof(uint32_t),
                      "OpenNPU requires 4-byte IEEE-754 binary32 float");
OPENNPU_STATIC_ASSERT(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && FLT_MIN_EXP == -125,
                      "OpenNPU requires IEEE-754 binary32 float representation");
OPENNPU_STATIC_ASSERT(sizeof(uintptr_t) >= sizeof(const void *),
                      "OpenNPU requires uintptr_t able to represent object pointers");

#ifdef __cplusplus
extern "C" {
#endif

/* Architectural constants (frozen & upstream ggml) */
#define OPENNPU_Q4_0_GROUP_SIZE   32U
#define OPENNPU_Q4_0_BLOCK_BYTES  18U
#define OPENNPU_Q8_0_GROUP_SIZE   32U
#define OPENNPU_Q8_0_BLOCK_BYTES  34U
#define OPENNPU_W4_PANEL_COLS     32U
#define OPENNPU_W4_PANEL_K_STEP   32U
#define OPENNPU_W4_SCALE_BYTES    64U
#define OPENNPU_W4_NIBBLE_BYTES   512U
#define OPENNPU_W4_BLOCK_BYTES    576U /* 9 x 64B cache lines */

typedef enum opennpu_repack_status {
    OPENNPU_REPACK_OK           =  0,
    OPENNPU_REPACK_ERR_NULL     = -1,
    OPENNPU_REPACK_ERR_SHAPE    = -2,
    OPENNPU_REPACK_ERR_OVERFLOW = -3,
    OPENNPU_REPACK_ERR_BUF_SIZE = -4,
    OPENNPU_REPACK_ERR_SLICE    = -5,
    OPENNPU_REPACK_ERR_OVERLAP  = -6
} opennpu_repack_status_t;

/* Little-endian unaligned-safe integer load/store helpers */
static inline uint16_t opennpu_load_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void opennpu_store_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

/* Overflow-safe size_t multiply */
static inline int opennpu_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > (SIZE_MAX / a)) {
        return OPENNPU_REPACK_ERR_OVERFLOW;
    }
    *out = a * b;
    return OPENNPU_REPACK_OK;
}

/* Overflow-free byte-range overlap test using uintptr_t distance arithmetic */
static inline int opennpu_ranges_overlap(
    const void *a_ptr,
    size_t a_len,
    const void *b_ptr,
    size_t b_len
) {
    if (a_len == 0U || b_len == 0U) {
        return 0;
    }
    const uintptr_t a = (uintptr_t)a_ptr;
    const uintptr_t b = (uintptr_t)b_ptr;
    if (a <= b) {
        return (b - a) < a_len;
    }
    return (a - b) < b_len;
}

/**
 * @brief Exact IEEE-754 binary16 (uint16_t) -> binary32 (uint32_t bit pattern).
 * Handles +/-0, subnormals, normals, +/-Inf, and quiet NaN without UB.
 */
static inline uint32_t opennpu_fp16_to_fp32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    const uint32_t exp  = (uint32_t)((h >> 10) & 0x1FU);
    const uint32_t frac = (uint32_t)(h & 0x03FFU);

    if (exp == 0U) {
        if (frac == 0U) {
            return sign; /* +/- 0.0 */
        }
        /* Subnormal FP16 -> normalized FP32 */
        uint32_t f = frac;
        uint32_t e = 127U - 14U;
        while ((f & 0x0400U) == 0U) {
            f <<= 1;
            e -= 1U;
        }
        f &= 0x03FFU;
        return sign | (e << 23) | (f << 13);
    }
    if (exp == 31U) {
        if (frac == 0U) {
            return sign | 0x7F800000U; /* +/- Inf */
        }
        return sign | 0x7FC00000U | (frac << 13); /* Quiet NaN */
    }
    return sign | ((exp + (127U - 15U)) << 23) | (frac << 13);
}

static inline float opennpu_fp16_to_fp32(uint16_t h) {
    const uint32_t bits = opennpu_fp16_to_fp32_bits(h);
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/**
 * @brief Exact IEEE-754 RNE FP32 bit pattern -> BF16 uint16_t matching the RTL & compiler.
 */
static inline uint16_t opennpu_fp32_bits_to_bf16_rne(uint32_t u) {
    if (((u & 0x7F800000U) == 0x7F800000U) && ((u & 0x007FFFFFU) != 0U)) {
        return 0x7FC0U; /* Canonical qNaN */
    }
    const uint32_t lsb = (u >> 16) & 1U;
    const uint32_t rounded = u + 0x7FFFU + lsb;
    return (uint16_t)(rounded >> 16);
}

static inline uint16_t opennpu_fp32_to_bf16_rne(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    return opennpu_fp32_bits_to_bf16_rne(u);
}

static inline uint16_t opennpu_fp16_to_bf16_rne(uint16_t h) {
    return opennpu_fp32_bits_to_bf16_rne(opennpu_fp16_to_fp32_bits(h));
}

static inline float opennpu_bf16_to_fp32(uint16_t b) {
    const uint32_t bits = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/**
 * @brief 0-ULP bit-exact C11 replica of OpenNPU W4-g32 dequantizer (`w4_dequant_exact_u16`).
 * Computes exact RNE BF16 of `(int4 q_s4 in [-8..+7]) * BF16(scale_bf16)`.
 *
 * Hardware-verified RTL semantics:
 *   - BF16 subnormals and signed zeros (`s_exp == 0`, matching RTL `sc_zero = (w4_scale_bf16[14:7] == 8'd0)`)
 *     flush directly to `+0.0` (`0x0000`).
 *   - Zero weight (`q == 0`) produces `+0.0` (`0x0000`) even when `s_exp == 0xFF` (`Inf`/`NaN`),
 *     matching RTL `w4_signed == 0 => w4_prod = 0` (while RTL's sticky `nan_inf_seen` flag independently
 *     latches whenever `w4_scale_bf16[14:7] == 8'hFF`).
 *   - Nonzero `q` with `s_exp == 0xFF` produces canonical qNaN (`0x7FC0`) if `s_mant != 0`, else signed Inf.
 */
static inline uint16_t opennpu_w4_dequant_bf16_exact(int8_t q_s4, uint16_t scale_bf16) {
    const uint32_t q = (uint32_t)((uint8_t)q_s4 & 0x0FU);
    const uint32_t s_sign = ((uint32_t)scale_bf16 >> 15) & 1U;
    const uint32_t s_exp  = ((uint32_t)scale_bf16 >> 7) & 0xFFU;
    const uint32_t s_mant = (uint32_t)scale_bf16 & 0x7FU;
    const uint32_t q_sign = (q >> 3) & 1U;
    const uint32_t o_sign = q_sign ^ s_sign;

    if (q == 0U || s_exp == 0U) {
        return 0U;
    }
    if (s_exp == 0xFFU) {
        return (s_mant != 0U) ? 0x7FC0U : (uint16_t)((o_sign << 15) | (0xFFU << 7));
    }
    const uint32_t mag = q_sign ? ((16U - q) & 0x0FU) : q; /* 1..8 */
    const uint32_t sig_s = 0x80U | s_mant;                 /* 128..255 */
    const uint32_t prod = mag * sig_s;                     /* 128..2040 */

    uint32_t shift = 0U;
    uint32_t mant_raw = prod & 0x7FU;
    uint32_t guard = 0U;
    uint32_t sticky = 0U;

    if ((prod & (1U << 10)) != 0U) {
        shift = 3U;
        mant_raw = (prod >> 3) & 0x7FU;
        guard = (prod >> 2) & 1U;
        sticky = ((prod & 3U) != 0U) ? 1U : 0U;
    } else if ((prod & (1U << 9)) != 0U) {
        shift = 2U;
        mant_raw = (prod >> 2) & 0x7FU;
        guard = (prod >> 1) & 1U;
        sticky = prod & 1U;
    } else if ((prod & (1U << 8)) != 0U) {
        shift = 1U;
        mant_raw = (prod >> 1) & 0x7FU;
        guard = prod & 1U;
        sticky = 0U;
    }

    const uint32_t round_inc = (guard != 0U && (sticky != 0U || (mant_raw & 1U) != 0U)) ? 1U : 0U;
    const uint32_t mant_rnd = mant_raw + round_inc;
    const uint32_t exp_out = s_exp + shift + (mant_rnd >> 7);
    if (exp_out >= 255U) {
        return (uint16_t)((o_sign << 15) | (0xFFU << 7));
    }
    return (uint16_t)((o_sign << 15) | ((exp_out & 0xFFU) << 7) | (mant_rnd & 0x7FU));
}

/**
 * @brief Compute required source bytes for a GGUF Q4_0 [n_rows, k_cols] matrix.
 */
static inline int opennpu_q4_0_bytes(size_t n_rows, size_t k_cols, size_t *out_bytes) {
    if (out_bytes == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    if (n_rows == 0U || k_cols == 0U || (k_cols % OPENNPU_Q4_0_GROUP_SIZE) != 0U) {
        return OPENNPU_REPACK_ERR_SHAPE;
    }
    const size_t groups = k_cols / OPENNPU_Q4_0_GROUP_SIZE;
    size_t blocks = 0U;
    int rc = opennpu_mul_size(n_rows, groups, &blocks);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    return opennpu_mul_size(blocks, OPENNPU_Q4_0_BLOCK_BYTES, out_bytes);
}

/**
 * @brief Compute required destination bytes for an OpenNPU W4-g32 [n_rows, k_cols] matrix.
 */
static inline int opennpu_w4_g32_bytes(size_t n_rows, size_t k_cols, size_t *out_bytes) {
    if (out_bytes == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    if (n_rows == 0U || k_cols == 0U ||
        (n_rows % OPENNPU_W4_PANEL_COLS) != 0U ||
        (k_cols % OPENNPU_W4_PANEL_K_STEP) != 0U) {
        return OPENNPU_REPACK_ERR_SHAPE;
    }
    const size_t panels = n_rows / OPENNPU_W4_PANEL_COLS;
    const size_t groups = k_cols / OPENNPU_W4_PANEL_K_STEP;
    size_t blk_cnt = 0U;
    int rc = opennpu_mul_size(panels, groups, &blk_cnt);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    return opennpu_mul_size(blk_cnt, OPENNPU_W4_BLOCK_BYTES, out_bytes);
}

/**
 * @brief Repack a 32-row-aligned column slice [row_start .. row_start + slice_n) of a GGUF Q4_0
 *        matrix [n_rows, k_cols] directly into OpenNPU W4-g32 panel layout.
 *        Source and destination buffers MUST be disjoint (`OPENNPU_REPACK_ERR_OVERLAP` if overlapping).
 */
static inline int opennpu_repack_q4_0_slice_to_w4_g32(
    const uint8_t *src_q4_0,
    size_t src_bytes,
    size_t total_n_rows,
    size_t k_cols,
    size_t row_start,
    size_t slice_n_rows,
    uint8_t *dst_w4_g32,
    size_t dst_bytes
) {
    if (src_q4_0 == NULL || dst_w4_g32 == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    if (total_n_rows == 0U || k_cols == 0U || slice_n_rows == 0U ||
        (total_n_rows % OPENNPU_W4_PANEL_COLS) != 0U ||
        (k_cols % OPENNPU_W4_PANEL_K_STEP) != 0U ||
        (row_start % OPENNPU_W4_PANEL_COLS) != 0U ||
        (slice_n_rows % OPENNPU_W4_PANEL_COLS) != 0U) {
        return OPENNPU_REPACK_ERR_SHAPE;
    }
    if (row_start > total_n_rows || slice_n_rows > (total_n_rows - row_start)) {
        return OPENNPU_REPACK_ERR_SLICE;
    }

    size_t req_src = 0U;
    size_t req_dst = 0U;
    int rc = opennpu_q4_0_bytes(total_n_rows, k_cols, &req_src);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    rc = opennpu_w4_g32_bytes(slice_n_rows, k_cols, &req_dst);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    if (src_bytes < req_src || dst_bytes < req_dst) {
        return OPENNPU_REPACK_ERR_BUF_SIZE;
    }
    if (opennpu_ranges_overlap(src_q4_0, req_src, dst_w4_g32, req_dst)) {
        return OPENNPU_REPACK_ERR_OVERLAP;
    }

    const size_t groups = k_cols / OPENNPU_W4_PANEL_K_STEP;
    const size_t row_stride_bytes = groups * OPENNPU_Q4_0_BLOCK_BYTES;
    const size_t slice_panels = slice_n_rows / OPENNPU_W4_PANEL_COLS;

    for (size_t sp = 0U; sp < slice_panels; ++sp) {
        const size_t n_base = row_start + sp * OPENNPU_W4_PANEL_COLS;
        for (size_t g = 0U; g < groups; ++g) {
            uint8_t *dst_blk = dst_w4_g32 + (sp * groups + g) * OPENNPU_W4_BLOCK_BYTES;
            uint8_t *dst_sc  = dst_blk;
            uint8_t *dst_nib = dst_blk + OPENNPU_W4_SCALE_BYTES;
            const size_t g_off = g * OPENNPU_Q4_0_BLOCK_BYTES;

            /* Line 0 (64 B): 32 x RNE BF16 per-column group scales */
            for (size_t c = 0U; c < OPENNPU_W4_PANEL_COLS; ++c) {
                const uint8_t *blk = src_q4_0 + (n_base + c) * row_stride_bytes + g_off;
                const uint16_t d_f16 = opennpu_load_le16(blk);
                const uint16_t d_bf16 = opennpu_fp16_to_bf16_rne(d_f16);
                opennpu_store_le16(dst_sc + 2U * c, d_bf16);
            }

            /* Lines 1..8 (512 B): 32 K-rows x 16 bytes/row (zero-loss XOR 0x08 nibble transpose) */
            for (size_t cp = 0U; cp < 16U; ++cp) {
                const uint8_t *qs_even = src_q4_0 + (n_base + 2U * cp)      * row_stride_bytes + g_off + 2U;
                const uint8_t *qs_odd  = src_q4_0 + (n_base + 2U * cp + 1U) * row_stride_bytes + g_off + 2U;
                for (size_t j = 0U; j < 16U; ++j) {
                    const uint8_t be = qs_even[j];
                    const uint8_t bo = qs_odd[j];

                    /* k_local = j (0..15): low nibbles of Q4_0 qs[j] */
                    const uint8_t qe0 = (uint8_t)((be & 0x0FU) ^ 0x08U);
                    const uint8_t qo0 = (uint8_t)((bo & 0x0FU) ^ 0x08U);
                    dst_nib[j * 16U + cp] = (uint8_t)(qe0 | (uint8_t)(qo0 << 4));

                    /* k_local = j + 16 (16..31): high nibbles of Q4_0 qs[j] */
                    const uint8_t qe1 = (uint8_t)(((be >> 4) & 0x0FU) ^ 0x08U);
                    const uint8_t qo1 = (uint8_t)(((bo >> 4) & 0x0FU) ^ 0x08U);
                    dst_nib[(j + 16U) * 16U + cp] = (uint8_t)(qe1 | (uint8_t)(qo1 << 4));
                }
            }
        }
    }
    return OPENNPU_REPACK_OK;
}

/**
 * @brief Repack an entire GGUF Q4_0 [n_rows, k_cols] weight tensor into OpenNPU W4-g32 panels
 *        with ZERO 4-bit re-quantization loss.
 */
static inline int opennpu_repack_q4_0_to_w4_g32(
    const uint8_t *src_q4_0,
    size_t src_bytes,
    size_t n_rows,
    size_t k_cols,
    uint8_t *dst_w4_g32,
    size_t dst_bytes
) {
    return opennpu_repack_q4_0_slice_to_w4_g32(
        src_q4_0, src_bytes, n_rows, k_cols, 0U, n_rows, dst_w4_g32, dst_bytes
    );
}

/**
 * @brief Exact upstream ggml Q4_0 dequantizer (`[n_rows, k_cols]` row-major FP32).
 */
static inline int opennpu_dequant_q4_0_to_fp32(
    const uint8_t *src_q4_0,
    size_t src_bytes,
    size_t n_rows,
    size_t k_cols,
    float *dst_fp32,
    size_t dst_elems
) {
    if (src_q4_0 == NULL || dst_fp32 == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    size_t req_src = 0U;
    size_t req_elems = 0U;
    size_t dst_byte_span = 0U;
    int rc = opennpu_q4_0_bytes(n_rows, k_cols, &req_src);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    rc = opennpu_mul_size(n_rows, k_cols, &req_elems);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    rc = opennpu_mul_size(req_elems, sizeof(float), &dst_byte_span);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    if (src_bytes < req_src || dst_elems < req_elems) {
        return OPENNPU_REPACK_ERR_BUF_SIZE;
    }
    if (opennpu_ranges_overlap(src_q4_0, req_src, dst_fp32, dst_byte_span)) {
        return OPENNPU_REPACK_ERR_OVERLAP;
    }

    const size_t groups = k_cols / OPENNPU_Q4_0_GROUP_SIZE;
    for (size_t n = 0U; n < n_rows; ++n) {
        float *row = dst_fp32 + n * k_cols;
        for (size_t g = 0U; g < groups; ++g) {
            const uint8_t *blk = src_q4_0 + (n * groups + g) * OPENNPU_Q4_0_BLOCK_BYTES;
            const float d = opennpu_fp16_to_fp32(opennpu_load_le16(blk));
            const uint8_t *qs = blk + 2U;
            float *out_g = row + g * OPENNPU_Q4_0_GROUP_SIZE;
            for (size_t j = 0U; j < 16U; ++j) {
                const int q0 = (int)(qs[j] & 0x0FU) - 8;
                const int q1 = (int)((qs[j] >> 4) & 0x0FU) - 8;
                out_g[j]       = d * (float)q0;
                out_g[j + 16U] = d * (float)q1;
            }
        }
    }
    return OPENNPU_REPACK_OK;
}

/**
 * @brief Exact OpenNPU W4-g32 dequantizer (`[n_rows, k_cols]` row-major FP32) matching RTL.
 */
static inline int opennpu_dequant_w4_g32_to_fp32(
    const uint8_t *src_w4_g32,
    size_t src_bytes,
    size_t n_rows,
    size_t k_cols,
    float *dst_fp32,
    size_t dst_elems
) {
    if (src_w4_g32 == NULL || dst_fp32 == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    size_t req_src = 0U;
    size_t req_elems = 0U;
    size_t dst_byte_span = 0U;
    int rc = opennpu_w4_g32_bytes(n_rows, k_cols, &req_src);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    rc = opennpu_mul_size(n_rows, k_cols, &req_elems);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    rc = opennpu_mul_size(req_elems, sizeof(float), &dst_byte_span);
    if (rc != OPENNPU_REPACK_OK) {
        return rc;
    }
    if (src_bytes < req_src || dst_elems < req_elems) {
        return OPENNPU_REPACK_ERR_BUF_SIZE;
    }
    if (opennpu_ranges_overlap(src_w4_g32, req_src, dst_fp32, dst_byte_span)) {
        return OPENNPU_REPACK_ERR_OVERLAP;
    }

    const size_t panels = n_rows / OPENNPU_W4_PANEL_COLS;
    const size_t groups = k_cols / OPENNPU_W4_PANEL_K_STEP;
    for (size_t p = 0U; p < panels; ++p) {
        for (size_t g = 0U; g < groups; ++g) {
            const uint8_t *blk = src_w4_g32 + (p * groups + g) * OPENNPU_W4_BLOCK_BYTES;
            const uint8_t *sc  = blk;
            const uint8_t *nib = blk + OPENNPU_W4_SCALE_BYTES;
            for (size_t c = 0U; c < OPENNPU_W4_PANEL_COLS; ++c) {
                const uint16_t d_bf16 = opennpu_load_le16(sc + 2U * c);
                const size_t n = p * OPENNPU_W4_PANEL_COLS + c;
                const size_t byte_col = c >> 1;
                const unsigned shift = (unsigned)((c & 1U) * 4U);
                float *out_g = dst_fp32 + n * k_cols + g * OPENNPU_W4_PANEL_K_STEP;
                for (size_t kl = 0U; kl < OPENNPU_W4_PANEL_K_STEP; ++kl) {
                    const uint8_t u4 = (uint8_t)((nib[kl * 16U + byte_col] >> shift) & 0x0FU);
                    const int8_t q_s4 = (u4 >= 8U) ? (int8_t)((int)u4 - 16) : (int8_t)u4;
                    out_g[kl] = opennpu_bf16_to_fp32(opennpu_w4_dequant_bf16_exact(q_s4, d_bf16));
                }
            }
        }
    }
    return OPENNPU_REPACK_OK;
}

/**
 * @brief Exact upstream ggml Q8_0 dequantizer (`34 B / 32 weights`: 2B FP16 scale + 32B int8).
 */
static inline int opennpu_dequant_q8_0_to_fp32(
    const uint8_t *src_q8_0,
    size_t src_bytes,
    size_t n_rows,
    size_t k_cols,
    float *dst_fp32,
    size_t dst_elems
) {
    if (src_q8_0 == NULL || dst_fp32 == NULL) {
        return OPENNPU_REPACK_ERR_NULL;
    }
    if (n_rows == 0U || k_cols == 0U || (k_cols % OPENNPU_Q8_0_GROUP_SIZE) != 0U) {
        return OPENNPU_REPACK_ERR_SHAPE;
    }
    const size_t groups = k_cols / OPENNPU_Q8_0_GROUP_SIZE;
    size_t blocks = 0U, req_src = 0U, req_elems = 0U, dst_byte_span = 0U;
    int rc = opennpu_mul_size(n_rows, groups, &blocks);
    if (rc != OPENNPU_REPACK_OK) return rc;
    rc = opennpu_mul_size(blocks, OPENNPU_Q8_0_BLOCK_BYTES, &req_src);
    if (rc != OPENNPU_REPACK_OK) return rc;
    rc = opennpu_mul_size(n_rows, k_cols, &req_elems);
    if (rc != OPENNPU_REPACK_OK) return rc;
    rc = opennpu_mul_size(req_elems, sizeof(float), &dst_byte_span);
    if (rc != OPENNPU_REPACK_OK) return rc;
    if (src_bytes < req_src || dst_elems < req_elems) {
        return OPENNPU_REPACK_ERR_BUF_SIZE;
    }
    if (opennpu_ranges_overlap(src_q8_0, req_src, dst_fp32, dst_byte_span)) {
        return OPENNPU_REPACK_ERR_OVERLAP;
    }

    for (size_t n = 0U; n < n_rows; ++n) {
        float *row = dst_fp32 + n * k_cols;
        for (size_t g = 0U; g < groups; ++g) {
            const uint8_t *blk = src_q8_0 + (n * groups + g) * OPENNPU_Q8_0_BLOCK_BYTES;
            const float d = opennpu_fp16_to_fp32(opennpu_load_le16(blk));
            const uint8_t *qs = blk + 2U;
            float *out_g = row + g * OPENNPU_Q8_0_GROUP_SIZE;
            for (size_t j = 0U; j < OPENNPU_Q8_0_GROUP_SIZE; ++j) {
                const unsigned u8 = (unsigned)qs[j];
                const int q = (u8 >= 128U) ? ((int)u8 - 256) : (int)u8;
                out_g[j] = d * (float)q;
            }
        }
    }
    return OPENNPU_REPACK_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* OPENNPU_GGUF_Q4_REPACK_H */
