// Neptune: MUL_MAT_ID of MXFP4 experts for CPUs whose 256-bit operations are two 128-bit ones (Zen, Zen+).
//
// The stock path calls ggml_vec_dot_mxfp4_q8_0 once per row. On a Threadripper 2990WX it runs at 54 GB/s of weights on 16 cores
// when they are in the caches, the RAM delivers 41 GB/s of scattered experts, but both together reach 22 GB/s: the code waits for
// a load, then computes, then waits again. This version overlaps the two with software prefetches that also cross the end of a
// page and of an expert, where the hardware prefetchers stop.
//
// Arithmetic: with w' = w + 12 (0..24, unsigned) the products need no sign handling:
//   sum(w*y) = sum(w'*y) - 12*sum(y)
// sum(y) of a block of the activations is the same for all rows, it is computed once. All sums within a block are exact integers,
// as in the stock kernel. Only the order in which the blocks are added in fp32 differs.
//
// GGML_NEPTUNE_MXFP4=0 switches this path off, GGML_NEPTUNE_PREFETCH=N sets the prefetch distance in bytes (0: no prefetch).

#include "neptune.h"

#if defined(__AVX2__) && defined(__FMA__)

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include <immintrin.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define NEPTUNE_MAX_BLOCKS 512 // columns of the experts / 32

// -1: not read from the environment yet
static atomic_int g_enabled  = -1;
static atomic_int g_prefetch = -1;

void ggml_neptune_mxfp4_set(int enabled, int prefetch) {
    atomic_store(&g_enabled, enabled);
    atomic_store(&g_prefetch, prefetch);
}

static int neptune_env(atomic_int * v, const char * name, int def) {
    int res = atomic_load_explicit(v, memory_order_relaxed);
    if (res < 0) {
        const char * e = getenv(name);
        res = e != NULL ? atoi(e) : def;
        res = res < 0 ? 0 : res;
        atomic_store_explicit(v, res, memory_order_relaxed);
    }
    return res;
}

bool ggml_neptune_mxfp4_supported(const struct ggml_tensor * src0, const struct ggml_tensor * dst) {
    return src0->type == GGML_TYPE_MXFP4 && dst->type == GGML_TYPE_F32 &&
        src0->ne[0] % (4*QK_MXFP4) == 0 && src0->ne[0]/QK_MXFP4 <= NEPTUNE_MAX_BLOCKS &&
        neptune_env(&g_enabled, "GGML_NEPTUNE_MXFP4", 1) != 0;
}

// a column of activations, split by use
struct neptune_col {
    int8_t  q  [NEPTUNE_MAX_BLOCKS*QK8_0]; // the values
    float   d  [NEPTUNE_MAX_BLOCKS];       // the scale of each block
    int32_t off[NEPTUNE_MAX_BLOCKS];       // 12*sum of the values of each block
};

static void neptune_col_init(struct neptune_col * c, const block_q8_0 * y, int nb) {
    const __m128i one8  = _mm_set1_epi8(1);
    const __m128i one16 = _mm_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const __m128i lo = _mm_loadu_si128((const __m128i *) y[b].qs);
        const __m128i hi = _mm_loadu_si128((const __m128i *) (y[b].qs + 16));
        _mm_store_si128((__m128i *) (c->q + b*QK8_0),      lo);
        _mm_store_si128((__m128i *) (c->q + b*QK8_0 + 16), hi);
        __m128i s = _mm_madd_epi16(_mm_add_epi16(_mm_maddubs_epi16(one8, lo), _mm_maddubs_epi16(one8, hi)), one16);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        c->off[b] = 12*_mm_cvtsi128_si32(s);
        c->d  [b] = GGML_CPU_FP16_TO_FP32(y[b].d);
    }
}

// maddubs of the 32 weights at p with the 32 values at q, both halves added: at most 4*24*128 = 12288 in each of the 8 results
static inline __m128i neptune_block(const uint8_t * p, const int8_t * q, __m128i lut, __m128i m4) {
    const __m128i w = _mm_loadu_si128((const __m128i *) (p + 1));
    const __m128i l = _mm_shuffle_epi8(lut, _mm_and_si128(w, m4));
    const __m128i h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(w, 4), m4));
    return _mm_add_epi16(_mm_maddubs_epi16(l, _mm_load_si128((const __m128i *) q)), _mm_maddubs_epi16(h, _mm_load_si128((const __m128i *) (q + 16))));
}

// one row; pf is the memory to prefetch meanwhile, of the size of a row, or NULL
static inline float neptune_dot(const uint8_t * p, const struct neptune_col * c, int nb, const char * pf) {
    const __m128i lut   = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); // kvalues_mxfp4 + 12
    const __m128i m4    = _mm_set1_epi8(0x0f);
    const __m128i one16 = _mm_set1_epi16(1);
    const __m128i one8  = _mm_set1_epi8(1);

    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < nb; b += 4, p += 4*sizeof(block_mxfp4)) {
        if (pf != NULL) {
            _mm_prefetch(pf, _MM_HINT_T0); // 68 bytes a step: one line in 16 is left to the hardware
            pf += 4*sizeof(block_mxfp4);
        }
        const int8_t * q = c->q + b*QK8_0;
        const __m128i b0 = neptune_block(p,      q,      lut, m4);
        const __m128i b1 = neptune_block(p + 17, q + 32, lut, m4);
        const __m128i b2 = neptune_block(p + 34, q + 64, lut, m4);
        const __m128i b3 = neptune_block(p + 51, q + 96, lut, m4);
        // the sum of each block: hadd adds two of the values above (24576 at most), then in 32 bits
        const __m128i s01 = _mm_madd_epi16(_mm_hadd_epi16(b0, b1), one16);
        const __m128i s23 = _mm_madd_epi16(_mm_hadd_epi16(b2, b3), one16);
        const __m128i s   = _mm_sub_epi32(_mm_hadd_epi32(s01, s23), _mm_loadu_si128((const __m128i *) (c->off + b)));
        // the scales of the weights: half of 2^(e - 127), the tiny ones (e < 2) become 0
        const uint32_t e  = (uint32_t) p[0] | (uint32_t) p[17] << 8 | (uint32_t) p[34] << 16 | (uint32_t) p[51] << 24;
        const __m128i  ev = _mm_slli_epi32(_mm_cvtepu8_epi32(_mm_subs_epu8(_mm_cvtsi32_si128((int) e), one8)), 23);
        acc = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), _mm_castsi128_ps(ev)), _mm_loadu_ps(c->d + b), acc);
    }
    acc = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    acc = _mm_add_ss(acc, _mm_shuffle_ps(acc, acc, 1));
    return _mm_cvtss_f32(acc);
}

void ggml_neptune_mxfp4_mul_mat_id(int ith, int nth, struct ggml_tensor * dst, const char * src1_q8, size_t nb1, size_t nb2,
        const int64_t * row_counts, const struct ggml_neptune_row * rows, int64_t rows_stride) {
    const struct ggml_tensor * src0 = dst->src[0];

    const int64_t n_as = src0->ne[2];
    const int64_t nr   = src0->ne[1];
    const int     nb   = (int) (src0->ne[0]/QK_MXFP4);
    const size_t  rs   = src0->nb[1];
    const int     dist = neptune_env(&g_prefetch, "GGML_NEPTUNE_PREFETCH", 2048);
    // rows to prefetch ahead
    const int64_t ahead = dist > 0 ? (dist + (int64_t) rs - 1)/(int64_t) rs : 0;

    // each thread has the same rows in all experts, in one piece
    const int64_t r0 = nr*ith/nth;
    const int64_t r1 = nr*(ith + 1)/nth;
    if (r0 == r1) {
        return;
    }

    _Alignas(32) struct neptune_col col;

    int64_t a = 0;
    while (a < n_as && row_counts[a] == 0) {
        a++;
    }
    if (a < n_as && dist > 0) {
        // the first lines of the first expert
        const char * p = (const char *) src0->data + a*src0->nb[2] + r0*rs;
        for (int64_t o = 0; o < dist && o < (int64_t) ((r1 - r0)*rs); o += 64) {
            _mm_prefetch(p + o, _MM_HINT_T0);
        }
    }
    while (a < n_as) {
        int64_t next = a + 1;
        while (next < n_as && row_counts[next] == 0) {
            next++;
        }
        const char * w  = (const char *) src0->data + a*src0->nb[2];
        const char * wn = next < n_as ? (const char *) src0->data + next*src0->nb[2] : NULL;
        const int64_t n_cols = row_counts[a];

        // several tokens: blocks of rows that stay in L1 while they are used by all of them
        const int64_t step = n_cols == 1 ? r1 - r0 : MAX(1, 8192/(int64_t) rs);
        for (int64_t rb = r0; rb < r1; rb += step) {
            const int64_t re = MIN(rb + step, r1);
            for (int64_t ic = 0; ic < n_cols; ic++) {
                const struct ggml_neptune_row m = rows[a*rows_stride + ic];
                const block_q8_0 * y = (const block_q8_0 *) (src1_q8 + (m.i1 % dst->src[1]->ne[1])*nb1 + m.i2*nb2);
                neptune_col_init(&col, y, nb);
                float * out = (float *) ((char *) dst->data + m.i1*dst->nb[1] + m.i2*dst->nb[2]);
                for (int64_t r = rb; r < re; r++) {
                    const char * pf = NULL;
                    if (ahead > 0 && ic == 0) {
                        // past the last row of this thread come its first rows of the next expert
                        const int64_t rp = r + ahead;
                        pf = rp < r1 ? w + rp*rs : wn != NULL && rp - r1 < r1 - r0 ? wn + (r0 + rp - r1)*rs : NULL;
                    }
                    out[r] = neptune_dot((const uint8_t *) w + r*rs, &col, nb, pf);
                }
            }
        }
        a = next;
    }
}

#else

void ggml_neptune_mxfp4_set(int enabled, int prefetch) { (void) enabled; (void) prefetch; }

bool ggml_neptune_mxfp4_supported(const struct ggml_tensor * src0, const struct ggml_tensor * dst) { (void) src0; (void) dst; return false; }

void ggml_neptune_mxfp4_mul_mat_id(int ith, int nth, struct ggml_tensor * dst, const char * src1_q8, size_t nb1, size_t nb2,
        const int64_t * row_counts, const struct ggml_neptune_row * rows, int64_t rows_stride) {
    (void) ith; (void) nth; (void) dst; (void) src1_q8; (void) nb1; (void) nb2; (void) row_counts; (void) rows; (void) rows_stride;
}

#endif
