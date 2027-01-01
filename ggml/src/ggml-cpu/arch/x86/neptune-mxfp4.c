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

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "neptune.h"

#if defined(__AVX2__) && defined(__FMA__)

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "simd-mappings.h"

#include <immintrin.h>
#include <math.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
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
    _Alignas(32) int8_t q[NEPTUNE_MAX_BLOCKS*QK8_0]; // the values
    float   d  [NEPTUNE_MAX_BLOCKS];       // the scale of each block
    int32_t off[NEPTUNE_MAX_BLOCKS];       // 12*sum of the values of each block
};

struct neptune_vec {
    int8_t  * q;
    float   * d;
    int32_t * off;
};

static inline struct neptune_vec neptune_vec_of(struct neptune_col * c) {
    return (struct neptune_vec) { c->q, c->d, c->off };
}

static void neptune_vec_init(const struct neptune_vec * c, const block_q8_0 * y, int nb) {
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

static void neptune_col_init(struct neptune_col * c, const block_q8_0 * y, int nb) {
    const struct neptune_vec v = neptune_vec_of(c);
    neptune_vec_init(&v, y, nb);
}

// maddubs of the 32 weights at p with the 32 values at q, both halves added: at most 4*24*128 = 12288 in each of the 8 results
static inline __m128i neptune_block(const uint8_t * p, const int8_t * q, __m128i lut, __m128i m4) {
    const __m128i w = _mm_loadu_si128((const __m128i *) (p + 1));
    const __m128i l = _mm_shuffle_epi8(lut, _mm_and_si128(w, m4));
    const __m128i h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(w, 4), m4));
    return _mm_add_epi16(_mm_maddubs_epi16(l, _mm_load_si128((const __m128i *) q)), _mm_maddubs_epi16(h, _mm_load_si128((const __m128i *) (q + 16))));
}

// one row; pf is the memory to prefetch meanwhile, of the size of a row, or NULL
static inline float neptune_dot(const uint8_t * p, const struct neptune_vec * c, int nb, const char * pf) {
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

// one row with n columns, 1 to 4: neptune_dot of each, but the weights are unpacked once
static inline void neptune_dot_n(const uint8_t * p, const struct neptune_vec * c, int n, int nb, const char * pf, float * out) {
    const __m128i lut   = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); // kvalues_mxfp4 + 12
    const __m128i m4    = _mm_set1_epi8(0x0f);
    const __m128i one16 = _mm_set1_epi16(1);
    const __m128i one8  = _mm_set1_epi8(1);

    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    for (int b = 0; b < nb; b += 4, p += 4*sizeof(block_mxfp4)) {
        if (pf != NULL) {
            _mm_prefetch(pf, _MM_HINT_T0);
            pf += 4*sizeof(block_mxfp4);
        }
        __m128i l[4];
        __m128i h[4];
        for (int i = 0; i < 4; i++) {
            const __m128i w = _mm_loadu_si128((const __m128i *) (p + i*sizeof(block_mxfp4) + 1));
            l[i] = _mm_shuffle_epi8(lut, _mm_and_si128(w, m4));
            h[i] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(w, 4), m4));
        }
        const uint32_t e  = (uint32_t) p[0] | (uint32_t) p[17] << 8 | (uint32_t) p[34] << 16 | (uint32_t) p[51] << 24;
        const __m128   ev = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_subs_epu8(_mm_cvtsi32_si128((int) e), one8)), 23));
        for (int k = 0; k < n; k++) {
            const __m128i * q = (const __m128i *) (c[k].q + b*QK8_0);
            const __m128i b0 = _mm_add_epi16(_mm_maddubs_epi16(l[0], _mm_load_si128(q + 0)), _mm_maddubs_epi16(h[0], _mm_load_si128(q + 1)));
            const __m128i b1 = _mm_add_epi16(_mm_maddubs_epi16(l[1], _mm_load_si128(q + 2)), _mm_maddubs_epi16(h[1], _mm_load_si128(q + 3)));
            const __m128i b2 = _mm_add_epi16(_mm_maddubs_epi16(l[2], _mm_load_si128(q + 4)), _mm_maddubs_epi16(h[2], _mm_load_si128(q + 5)));
            const __m128i b3 = _mm_add_epi16(_mm_maddubs_epi16(l[3], _mm_load_si128(q + 6)), _mm_maddubs_epi16(h[3], _mm_load_si128(q + 7)));
            const __m128i s01 = _mm_madd_epi16(_mm_hadd_epi16(b0, b1), one16);
            const __m128i s23 = _mm_madd_epi16(_mm_hadd_epi16(b2, b3), one16);
            const __m128i s   = _mm_sub_epi32(_mm_hadd_epi32(s01, s23), _mm_loadu_si128((const __m128i *) (c[k].off + b)));
            acc[k] = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), ev), _mm_loadu_ps(c[k].d + b), acc[k]);
        }
    }
    for (int k = 0; k < n; k++) {
        __m128 a = _mm_add_ps(acc[k], _mm_movehl_ps(acc[k], acc[k]));
        a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
        out[k] = _mm_cvtss_f32(a);
    }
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

    struct neptune_col col;
    const struct neptune_vec vec = neptune_vec_of(&col);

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
                    out[r] = neptune_dot((const uint8_t *) w + r*rs, &vec, nb, pf);
                }
            }
        }
        a = next;
    }
}

// a matrix by column

static inline void neptune_transpose_16x16(__m128i * v) {
    __m128i t[16];
    // four times: row i and row i + 8 interleaved
    for (int k = 0; k < 4; k++) {
        for (int i = 0; i < 8; i++) {
            t[2*i]     = _mm_unpacklo_epi8(v[i], v[i + 8]);
            t[2*i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
        }
        memcpy(v, t, sizeof(t));
    }
}

void ggml_neptune_mxfp4_to_columns(uint8_t * dst, const uint8_t * src, int n_ff) {
    const int     nb = n_ff/QK_MXFP4;
    const size_t  rs = nb*sizeof(block_mxfp4);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    uint8_t * cols = dst + (size_t) nb*GGML_NEPTUNE_TILE_ROWS;
    for (int b = 0; b < nb; b++) {
        const uint8_t * w = src + b*sizeof(block_mxfp4);
        for (int r = 0; r < GGML_NEPTUNE_TILE_ROWS; r++) {
            dst[b*GGML_NEPTUNE_TILE_ROWS + r] = w[r*rs];
        }
        for (int r = 0; r < 64; r += 16) {
            __m128i lo[16]; // columns 0 to 15 of the block
            __m128i hi[16];
            for (int i = 0; i < 16; i++) {
                const __m128i x = _mm_loadu_si128((const __m128i *) (w + (r + i)*rs + 1));
                const __m128i y = _mm_loadu_si128((const __m128i *) (w + (r + i + 64)*rs + 1));
                lo[i] = _mm_or_si128(_mm_and_si128(x, m4), _mm_slli_epi16(_mm_and_si128(y, m4), 4));
                hi[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(x, 4), m4), _mm_andnot_si128(m4, y));
            }
            neptune_transpose_16x16(lo);
            neptune_transpose_16x16(hi);
            for (int c = 0; c < 16; c++) {
                _mm_storeu_si128((__m128i *) (cols + (b*32 + c)*64      + r), lo[c]);
                _mm_storeu_si128((__m128i *) (cols + (b*32 + c + 16)*64 + r), hi[c]);
            }
        }
    }
}

// the columns that are not zero, in pairs of the same block. A block with an odd number has its last column twice, the second time with a zero
struct neptune_nonzero {
    int      n;                                     // blocks with such columns
    int      n_pairs;
    uint16_t block[NEPTUNE_MAX_BLOCKS];
    uint16_t end  [NEPTUNE_MAX_BLOCKS];             // the end of its pairs
    uint16_t col  [NEPTUNE_MAX_BLOCKS*QK_MXFP4][2];
    int16_t  val  [NEPTUNE_MAX_BLOCKS*QK_MXFP4];    // both values, as two bytes
};

static void neptune_nonzero_init(struct neptune_nonzero * z, const struct neptune_vec * c, int nb) {
    const __m256i zero = _mm256_setzero_si256();
    int n = 0;
    int k = 0;
    for (int b = 0; b < nb; b++) {
        const int8_t * q = c->q + b*QK_MXFP4;
        uint32_t mask = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i *) q), zero));
        if (mask == 0) {
            continue;
        }
        while (mask != 0) {
            const int i = __builtin_ctz(mask);
            mask &= mask - 1;
            const int j = mask != 0 ? __builtin_ctz(mask) : i;
            z->col[k][0] = (uint16_t) (b*QK_MXFP4 + i);
            z->col[k][1] = (uint16_t) (b*QK_MXFP4 + j);
            z->val[k]    = (int16_t) ((uint8_t) q[i] | (mask != 0 ? (uint8_t) q[j] : 0) << 8);
            mask &= mask - 1;
            k++;
        }
        z->block[n] = (uint16_t) b;
        z->end  [n] = (uint16_t) k;
        n++;
    }
    z->n       = n;
    z->n_pairs = k;
}

// pairs of columns to prefetch ahead
#define NEPTUNE_AHEAD_PAIRS 24

static inline void neptune_prefetch_pair(const uint8_t * cols, const uint16_t * c) {
    _mm_prefetch((const char *) cols + (size_t) c[0]*64, _MM_HINT_T0);
    _mm_prefetch((const char *) cols + (size_t) c[1]*64, _MM_HINT_T0);
}

// 128 rows of a tile, bit by bit the results of neptune_dot. wn, zn: the tile that comes next and its columns, or NULL
static void neptune_dot_tile(const uint8_t * w, const struct neptune_vec * c, const struct neptune_nonzero * z, int nb, float * out,
        const uint8_t * wn, const struct neptune_nonzero * zn) {
    const __m128i lut  = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); // kvalues_mxfp4 + 12
    const __m128i m4   = _mm_set1_epi8(0x0f);
    const __m128i one8 = _mm_set1_epi8(1);
    const uint8_t * cols  = w + (size_t) nb*GGML_NEPTUNE_TILE_ROWS;
    const uint8_t * colsn = wn != NULL ? wn + (size_t) nb*GGML_NEPTUNE_TILE_ROWS : NULL;

    // the blocks take turns in four sums, as in neptune_dot
    _Alignas(64) float acc[4][GGML_NEPTUNE_TILE_ROWS];
    memset(acc, 0, sizeof(acc));

    int k0 = 0;
    for (int i = 0; i < z->n; i++) {
        const int b  = z->block[i];
        const int k1 = z->end[i];
        for (int k = k0; k < k1; k++) {
            const int a = k + NEPTUNE_AHEAD_PAIRS;
            if (a < z->n_pairs) {
                neptune_prefetch_pair(cols, z->col[a]);
            } else if (colsn != NULL && a - z->n_pairs < zn->n_pairs) {
                neptune_prefetch_pair(colsn, zn->col[a - z->n_pairs]);
            }
        }
        if (i + 4 < z->n) {
            const char * e = (const char *) w + (size_t) z->block[i + 4]*GGML_NEPTUNE_TILE_ROWS;
            _mm_prefetch(e,      _MM_HINT_T0);
            _mm_prefetch(e + 64, _MM_HINT_T0);
        }
        const __m128i off = _mm_set1_epi32(c->off[b]);
        const __m128  d   = _mm_set1_ps(c->d[b]);
        for (int j = 0; j < 64; j += 16) {
            // rows j to j + 15 and 64 + j to 64 + j + 15
            __m128i s[8];
            for (int v = 0; v < 8; v++) {
                s[v] = _mm_sub_epi32(_mm_setzero_si128(), off);
            }
            for (int k = k0; k < k1; ) {
                // a result of maddubs is at most 2*24*128 = 6144: five of them fit in 16 bits
                const int ke = MIN(k + 5, k1);
                __m128i a0 = _mm_setzero_si128();
                __m128i a1 = _mm_setzero_si128();
                __m128i a2 = _mm_setzero_si128();
                __m128i a3 = _mm_setzero_si128();
                for (; k < ke; k++) {
                    const __m128i q  = _mm_set1_epi16(z->val[k]);
                    const __m128i w0 = _mm_load_si128((const __m128i *) (cols + (size_t) z->col[k][0]*64 + j));
                    const __m128i w1 = _mm_load_si128((const __m128i *) (cols + (size_t) z->col[k][1]*64 + j));
                    const __m128i l0 = _mm_shuffle_epi8(lut, _mm_and_si128(w0, m4));
                    const __m128i l1 = _mm_shuffle_epi8(lut, _mm_and_si128(w1, m4));
                    const __m128i h0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(w0, 4), m4));
                    const __m128i h1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(w1, 4), m4));
                    a0 = _mm_add_epi16(a0, _mm_maddubs_epi16(_mm_unpacklo_epi8(l0, l1), q));
                    a1 = _mm_add_epi16(a1, _mm_maddubs_epi16(_mm_unpackhi_epi8(l0, l1), q));
                    a2 = _mm_add_epi16(a2, _mm_maddubs_epi16(_mm_unpacklo_epi8(h0, h1), q));
                    a3 = _mm_add_epi16(a3, _mm_maddubs_epi16(_mm_unpackhi_epi8(h0, h1), q));
                }
                const __m128i a[4] = { a0, a1, a2, a3 };
                for (int v = 0; v < 4; v++) {
                    s[2*v]     = _mm_add_epi32(s[2*v],     _mm_cvtepi16_epi32(a[v]));
                    s[2*v + 1] = _mm_add_epi32(s[2*v + 1], _mm_srai_epi32(_mm_unpackhi_epi16(a[v], a[v]), 16));
                }
            }
            for (int h = 0; h < 2; h++) {
                const int r = h*64 + j;
                __m128i e = _mm_subs_epu8(_mm_load_si128((const __m128i *) (w + (size_t) b*GGML_NEPTUNE_TILE_ROWS + r)), one8);
                float * o = acc[b & 3] + r;
                for (int v = 0; v < 4; v++) {
                    const __m128 ev = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(e), 23));
                    _mm_store_ps(o + 4*v, _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s[4*h + v]), ev), d, _mm_load_ps(o + 4*v)));
                    e = _mm_srli_si128(e, 4);
                }
            }
        }
        k0 = k1;
    }
    for (int r = 0; r < GGML_NEPTUNE_TILE_ROWS; r += 4) {
        const __m128 x = _mm_add_ps(_mm_load_ps(acc[0] + r), _mm_load_ps(acc[2] + r));
        const __m128 y = _mm_add_ps(_mm_load_ps(acc[1] + r), _mm_load_ps(acc[3] + r));
        _mm_storeu_ps(out + r, _mm_add_ps(x, y));
    }
}

// the expert chain of a few tokens

// pieces of about 50 KB: small enough to balance the threads, large enough for the prefetch to pay
#define NEPTUNE_UP_PIECE   128 // rows, a multiple of 32
#define NEPTUNE_DOWN_PIECE 24

struct neptune_counter {
    _Alignas(64) atomic_int v;
};

struct ggml_neptune_moe {
    struct neptune_counter next_up  [GGML_NEPTUNE_MAX_NODES];
    struct neptune_counter next_down[GGML_NEPTUNE_MAX_NODES];
    struct neptune_counter left_up; // pieces that are not finished

    const struct ggml_neptune_moe_layer * l;
    float * out;
    int n_used;                        // experts of a token
    int n;                             // different experts to compute
    const int32_t * ids;               // the experts: id, or those of the batch
    int32_t id[GGML_NEPTUNE_MAX_USED];
    int n_col[GGML_NEPTUNE_MAX_USED];  // tokens that use it
    int slot [GGML_NEPTUNE_MAX_USED][GGML_NEPTUNE_MAX_TOKENS]; // its rows of the result

    int  n_nodes;
    bool pin;
    char cpus[GGML_NEPTUNE_MAX_NODES][128];

    struct neptune_col x[GGML_NEPTUNE_MAX_TOKENS];
    struct neptune_col h[GGML_NEPTUNE_MAX_USED]; // by row of the result

    // see ggml_neptune_moe_batch_start
    const struct ggml_neptune_moe_batch * b; // NULL: a call of ggml_neptune_moe_begin
    struct neptune_counter next_x;
    struct neptune_counter left_x;
    struct neptune_counter left_down;
    struct neptune_counter next_sum;
    int32_t * t_first; // [tokens + 1], the rows of each token in t_row
    int32_t * t_row;
    char    * mem;     // the activations of up (n_in values, scales and sums) of each token, those of down (n_ff) and the result (n_in floats) of each row
    size_t    mem_size;
    size_t    vec_in;  // bytes of an activation vector
    size_t    vec_ff;
    size_t    off_h;
    size_t    off_y;

    struct neptune_pool * pool; // see ggml_neptune_moe_compute
};

struct ggml_neptune_moe * ggml_neptune_moe_new(int n_nodes, const void * node_cpus) {
    if (n_nodes < 1 || n_nodes > GGML_NEPTUNE_MAX_NODES) {
        return NULL;
    }
    struct ggml_neptune_moe * m = ggml_aligned_malloc(sizeof(struct ggml_neptune_moe));
    if (m == NULL) {
        return NULL;
    }
    memset(m, 0, sizeof(*m));
    m->n_nodes = n_nodes;
    if (node_cpus != NULL) {
        m->pin = true;
        memcpy(m->cpus, node_cpus, (size_t) n_nodes*128);
    }
    return m;
}

#if defined(__linux__)
// Threads of the expert chain. The pool of ggml sets the CPUs of its threads again for each graph, so they lose their node, and it needs
// 100 us to start. These threads keep their node and wait in a loop for the next call. Without calls they sleep.
#define NEPTUNE_SPIN 30000000ull // cycles of the time stamp counter before a thread sleeps, about 10 ms

struct neptune_worker {
    struct ggml_neptune_moe * m;
    int       ith;
    pthread_t thread;
};

struct neptune_pool {
    _Alignas(64) atomic_int call;     // number of the last call
    _Alignas(64) atomic_int left;     // threads that are not finished
    _Alignas(64) atomic_int sleepers;
    atomic_bool     stop;
    pthread_mutex_t mutex;
    pthread_cond_t  cond;
    int             n_threads;
    struct neptune_worker workers[];
};

static void neptune_batch_run(int ith, int nth, struct ggml_neptune_moe * m);

static void * neptune_worker_main(void * arg) {
    const struct neptune_worker * w = arg;
    struct neptune_pool * pool = w->m->pool;
    for (int seen = 0; ; seen++) {
        for (const uint64_t t0 = __rdtsc(); atomic_load_explicit(&pool->call, memory_order_acquire) == seen && __rdtsc() - t0 < NEPTUNE_SPIN; ) {
            _mm_pause();
        }
        if (atomic_load(&pool->call) == seen) {
            pthread_mutex_lock(&pool->mutex);
            atomic_fetch_add(&pool->sleepers, 1);
            while (atomic_load(&pool->call) == seen) {
                pthread_cond_wait(&pool->cond, &pool->mutex);
            }
            atomic_fetch_sub(&pool->sleepers, 1);
            pthread_mutex_unlock(&pool->mutex);
        }
        if (atomic_load(&pool->stop)) {
            return NULL;
        }
        if (w->m->b != NULL) {
            neptune_batch_run(w->ith, pool->n_threads, w->m);
        } else {
            ggml_neptune_moe_run(NULL, w->ith, pool->n_threads, w->m);
        }
        atomic_fetch_sub_explicit(&pool->left, 1, memory_order_release);
    }
}

static void neptune_pool_call(struct neptune_pool * pool) {
    atomic_fetch_add(&pool->call, 1);
    if (atomic_load(&pool->sleepers) > 0) {
        pthread_mutex_lock(&pool->mutex);
        pthread_cond_broadcast(&pool->cond);
        pthread_mutex_unlock(&pool->mutex);
    }
}

static void neptune_pool_free(struct ggml_neptune_moe * m) {
    struct neptune_pool * pool = m->pool;
    if (pool == NULL) {
        return;
    }
    atomic_store(&pool->stop, true);
    neptune_pool_call(pool);
    for (int i = 0; i < pool->n_threads; i++) {
        pthread_join(pool->workers[i].thread, NULL);
    }
    pthread_mutex_destroy(&pool->mutex);
    pthread_cond_destroy(&pool->cond);
    ggml_aligned_free(pool, sizeof(*pool) + pool->n_threads*sizeof(struct neptune_worker));
    m->pool = NULL;
}

static bool neptune_pool_new(struct ggml_neptune_moe * m, int n_threads) {
    const size_t size = sizeof(struct neptune_pool) + n_threads*sizeof(struct neptune_worker);
    struct neptune_pool * pool = ggml_aligned_malloc(size);
    if (pool == NULL) {
        return false;
    }
    memset(pool, 0, size);
    pthread_mutex_init(&pool->mutex, NULL);
    pthread_cond_init(&pool->cond, NULL);
    m->pool = pool;
    pool->n_threads = n_threads;
    for (int i = 0; i < n_threads; i++) {
        pool->workers[i] = (struct neptune_worker) { .m = m, .ith = i };
    }
    for (int i = 0; i < n_threads; i++) {
        if (pthread_create(&pool->workers[i].thread, NULL, neptune_worker_main, &pool->workers[i]) != 0) {
            pool->n_threads = i;
            neptune_pool_free(m);
            return false;
        }
    }
    return true;
}
#endif

#if defined(__linux__)
static bool neptune_pool_start(struct ggml_neptune_moe * m, int n_threads) {
    if (m->pool != NULL && m->pool->n_threads != n_threads) {
        neptune_pool_free(m);
    }
    if (m->pool == NULL && !neptune_pool_new(m, n_threads)) {
        return false;
    }
    atomic_store(&m->pool->left, n_threads);
    neptune_pool_call(m->pool);
    return true;
}

static void neptune_pool_wait(struct ggml_neptune_moe * m) {
    while (atomic_load_explicit(&m->pool->left, memory_order_acquire) > 0) {
        _mm_pause();
    }
}
#endif

bool ggml_neptune_moe_compute(struct ggml_neptune_moe * m, int n_threads) {
#if defined(__linux__)
    if (!neptune_pool_start(m, n_threads)) {
        return false;
    }
    neptune_pool_wait(m);
    return true;
#else
    (void) m;
    (void) n_threads;
    return false;
#endif
}

void ggml_neptune_moe_free(struct ggml_neptune_moe * m) {
    if (m != NULL) {
#if defined(__linux__)
        neptune_pool_free(m);
#endif
        free(m->t_first);
        free(m->t_row);
        ggml_aligned_free(m->mem, m->mem_size);
        ggml_aligned_free(m, sizeof(struct ggml_neptune_moe));
    }
}

static void neptune_count_pieces(struct ggml_neptune_moe * m) {
    const struct ggml_neptune_moe_layer * l = m->l;
    int up   = 0;
    int down = 0;
    for (int i = 0; i < l->n_nodes; i++) {
        up   += m->n*((l->up_row[i + 1] - l->up_row[i] + NEPTUNE_UP_PIECE - 1)/NEPTUNE_UP_PIECE);
        down += m->n*((l->down_row[i + 1] - l->down_row[i])/GGML_NEPTUNE_TILE_ROWS); // only a batch reads it, its tiles are whole
        atomic_store_explicit(&m->next_up[i].v,   0, memory_order_relaxed);
        atomic_store_explicit(&m->next_down[i].v, 0, memory_order_relaxed);
    }
    atomic_store(&m->left_down.v, down);
    atomic_store(&m->left_up.v, up);
}

void ggml_neptune_moe_begin(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const float * x, const int32_t * ids, int n_used, int n_tokens, float * out) {
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= GGML_NEPTUNE_MAX_TOKENS && n_used*n_tokens <= GGML_NEPTUNE_MAX_USED && l->n_nodes == m->n_nodes);
    for (int i = 0; i < l->n_nodes && l->down_columns; i++) {
        GGML_ASSERT(l->down_row[i + 1] % GGML_NEPTUNE_TILE_ROWS == 0);
    }
    GGML_ASSERT(l->n_in % 128 == 0 && l->n_ff % 128 == 0 && l->n_in/QK8_0 <= NEPTUNE_MAX_BLOCKS && l->n_ff/QK8_0 <= NEPTUNE_MAX_BLOCKS);

    if (m->b != NULL) {
        ggml_neptune_moe_batch_wait(m); // of a graph that was aborted
    }
    block_q8_0 q[NEPTUNE_MAX_BLOCKS];
    for (int t = 0; t < n_tokens; t++) {
        quantize_row_q8_0(x + (size_t) t*l->n_in, q, l->n_in);
        neptune_col_init(&m->x[t], q, l->n_in/QK8_0);
    }

    m->l   = l;
    m->out = out;
    m->n   = 0;
    m->n_used = n_used;
    for (int i = 0; i < n_used*n_tokens; i++) {
        if (ids[i] < 0) {
            continue;
        }
        int k = 0;
        while (k < m->n && m->id[k] != ids[i]) {
            k++;
        }
        if (k == m->n) {
            m->id   [k] = ids[i];
            m->n_col[k] = 0;
            m->n++;
        }
        m->slot[k][m->n_col[k]++] = i;
    }
    m->ids = m->id;
    m->b   = NULL;
    neptune_count_pieces(m);
}

// some rows of an expert on a node
struct neptune_piece {
    int k;    // index of the expert in the call, -1: no piece
    int r0;   // rows of the whole expert
    int r1;
    const uint8_t * w; // weights of row r0
};

static struct neptune_piece neptune_take(struct ggml_neptune_moe * m, bool up, int node) {
    const struct ggml_neptune_moe_layer * l = m->l;
    const int    size = up ? NEPTUNE_UP_PIECE : l->down_columns ? GGML_NEPTUNE_TILE_ROWS : NEPTUNE_DOWN_PIECE;
    const size_t rs   = (size_t) (up ? l->n_in : l->n_ff)/QK_MXFP4*sizeof(block_mxfp4);
    for (int j = 0; j < l->n_nodes; j++) {
        const int   i    = (node + j) % l->n_nodes; // the own node first
        const int * row  = up ? l->up_row : l->down_row;
        const int   rows = row[i + 1] - row[i];
        const int   per  = (rows + size - 1)/size;
        atomic_int * next = up ? &m->next_up[i].v : &m->next_down[i].v;
        if (per == 0 || atomic_load_explicit(next, memory_order_relaxed) >= m->n*per) {
            continue;
        }
        const int c = atomic_fetch_add_explicit(next, 1, memory_order_relaxed);
        if (c < m->n*per) {
            const int k = c/per;
            const int r = (c % per)*size;
            const uint8_t * base = (up ? l->up[i] : l->down[i]) + ((size_t) m->ids[k]*rows + r)*rs;
            return (struct neptune_piece) { k, row[i] + r, row[i] + MIN(r + size, rows), base };
        }
    }
    return (struct neptune_piece) { -1, 0, 0, NULL };
}

// the row to prefetch while row r of p is computed: ahead in the same piece, then in the next piece of this thread
static inline const char * neptune_ahead(const struct neptune_piece * p, const struct neptune_piece * next, int r, int ahead, size_t rs) {
    if (ahead == 0) {
        return NULL;
    }
    const int rp = r + ahead;
    if (rp < p->r1) {
        return (const char *) p->w + (size_t) (rp - p->r0)*rs;
    }
    return next->k >= 0 && rp - p->r1 < next->r1 - next->r0 ? (const char *) next->w + (size_t) (rp - p->r1)*rs : NULL;
}

// the node of a thread, the thread stays on it
static int neptune_node(const struct ggml_neptune_moe * m, int ith, int nth) {
    const int node = ith*m->n_nodes/nth;
#if defined(__linux__)
    static _Thread_local int pinned = -1;
    if (m->pin && pinned != node) {
        sched_setaffinity(0, sizeof(m->cpus[node]), (const cpu_set_t *) m->cpus[node]);
        pinned = node;
    }
#endif
    return node;
}

void ggml_neptune_moe_run(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    struct ggml_neptune_moe * m = userdata;
    const struct ggml_neptune_moe_layer * l = m->l;
    GGML_UNUSED(dst);

    const int node = neptune_node(m, ith, nth);
    const int dist = neptune_env(&g_prefetch, "GGML_NEPTUNE_PREFETCH", 2048);

    {
        const size_t rs    = (size_t) l->n_in/QK_MXFP4*sizeof(block_mxfp4);
        const int    nb    = l->n_in/QK_MXFP4;
        const int    ahead = (int) ((dist + rs - 1)/rs);
        struct neptune_piece p = neptune_take(m, true, node);
        while (p.k >= 0) {
            const struct neptune_piece next = neptune_take(m, true, node);
            const int n_col = m->n_col[p.k];
            for (int r = p.r0; r < p.r1; r += QK8_0) {
                float v[GGML_NEPTUNE_MAX_TOKENS][QK8_0];
                for (int j = 0; j < QK8_0; j++) {
                    // the row is in the cache for the tokens after the first
                    for (int c = 0; c < n_col; c++) {
                        const struct neptune_vec x = neptune_vec_of(&m->x[m->slot[p.k][c]/m->n_used]);
                        const float u = neptune_dot(p.w + (size_t) (r + j - p.r0)*rs, &x, nb,
                                c == 0 ? neptune_ahead(&p, &next, r + j, ahead, rs) : NULL);
                        // relu(scale_out*tanh(scale_in*u))^2 in the order of the ggml ops, a negative u gives 0 in any case
                        const float t = u > 0.0f ? tanhf(u*l->scale_in)*l->scale_out : 0.0f;
                        v[c][j] = t*t;
                    }
                }
                for (int c = 0; c < n_col; c++) {
                    struct neptune_col * h = &m->h[m->slot[p.k][c]];
                    block_q8_0 q;
                    quantize_row_q8_0(v[c], &q, QK8_0);
                    const int b = r/QK8_0;
                    int sum = 0;
                    for (int j = 0; j < QK8_0; j++) {
                        h->q[b*QK8_0 + j] = q.qs[j];
                        sum += q.qs[j];
                    }
                    h->off[b] = 12*sum;
                    h->d  [b] = GGML_CPU_FP16_TO_FP32(q.d);
                }
            }
            atomic_fetch_sub_explicit(&m->left_up.v, 1, memory_order_release);
            p = next;
        }
    }

    // down needs all rows of up
    while (atomic_load_explicit(&m->left_up.v, memory_order_acquire) > 0) {
        _mm_pause();
    }

    if (l->down_columns) {
        const int nb = l->n_ff/QK_MXFP4;
        struct neptune_nonzero   buf[2];
        struct neptune_nonzero * z  = &buf[0];
        struct neptune_nonzero * zn = &buf[1];
        struct neptune_piece p = neptune_take(m, false, node);
        if (p.k >= 0) {
            const struct neptune_vec h = neptune_vec_of(&m->h[m->slot[p.k][0]]);
            neptune_nonzero_init(z, &h, nb);
        }
        while (p.k >= 0) {
            const struct neptune_piece next = neptune_take(m, false, node);
            if (next.k >= 0) {
                const struct neptune_vec h = neptune_vec_of(&m->h[m->slot[next.k][0]]);
                neptune_nonzero_init(zn, &h, nb);
            }
            for (int c = 0; c < m->n_col[p.k]; c++) {
                const int s = m->slot[p.k][c];
                const struct neptune_vec h = neptune_vec_of(&m->h[s]);
                if (c > 0) {
                    neptune_nonzero_init(z, &h, nb);
                }
                const bool last = c + 1 == m->n_col[p.k] && next.k >= 0;
                neptune_dot_tile(p.w, &h, z, nb, m->out + (size_t) s*l->n_in + p.r0, last ? next.w : NULL, zn);
            }
            struct neptune_nonzero * t = z;
            z  = zn;
            zn = t;
            p  = next;
        }
    } else {
        const size_t rs    = (size_t) l->n_ff/QK_MXFP4*sizeof(block_mxfp4);
        const int    nb    = l->n_ff/QK_MXFP4;
        const int    ahead = (int) ((dist + rs - 1)/rs);
        struct neptune_piece p = neptune_take(m, false, node);
        while (p.k >= 0) {
            const struct neptune_piece next = neptune_take(m, false, node);
            const int n_col = m->n_col[p.k];
            for (int r = p.r0; r < p.r1; r++) {
                for (int c = 0; c < n_col; c++) {
                    const int s = m->slot[p.k][c];
                    const struct neptune_vec h = neptune_vec_of(&m->h[s]);
                    m->out[(size_t) s*l->n_in + r] = neptune_dot(p.w + (size_t) (r - p.r0)*rs, &h, nb, c == 0 ? neptune_ahead(&p, &next, r, ahead, rs) : NULL);
                }
            }
            p = next;
        }
    }
}

// a batch

static inline struct neptune_vec neptune_vec_at(char * p, int n) {
    // the values, one scale and one sum for each block of 32
    return (struct neptune_vec) { (int8_t *) p, (float *) (p + n), (int32_t *) (p + n + n/8) };
}

static inline void neptune_wait_zero(struct neptune_counter * c) {
    while (atomic_load_explicit(&c->v, memory_order_acquire) > 0) {
        _mm_pause();
    }
}

#define NEPTUNE_SUM_TOKENS 8 // tokens of a piece without weights

static void neptune_batch_run(int ith, int nth, struct ggml_neptune_moe * m) {
    const struct ggml_neptune_moe_layer * l = m->l;
    const struct ggml_neptune_moe_batch * b = m->b;
    const int node = neptune_node(m, ith, nth);
    const int dist = neptune_env(&g_prefetch, "GGML_NEPTUNE_PREFETCH", 2048);
    char * mem_h = m->mem + m->off_h;
    float * y    = (float *) (m->mem + m->off_y);

    const int n_t = (b->n_tokens + NEPTUNE_SUM_TOKENS - 1)/NEPTUNE_SUM_TOKENS;
    for (int i; (i = atomic_fetch_add_explicit(&m->next_x.v, 1, memory_order_relaxed)) < n_t; ) {
        for (int t = i*NEPTUNE_SUM_TOKENS; t < MIN((i + 1)*NEPTUNE_SUM_TOKENS, b->n_tokens); t++) {
            if (m->t_first[t] == m->t_first[t + 1]) {
                continue;
            }
            block_q8_0 q[NEPTUNE_MAX_BLOCKS];
            const struct neptune_vec v = neptune_vec_at(m->mem + t*m->vec_in, l->n_in);
            quantize_row_q8_0(b->x + (size_t) t*l->n_in, q, l->n_in);
            neptune_vec_init(&v, q, l->n_in/QK8_0);
        }
        atomic_fetch_sub_explicit(&m->left_x.v, 1, memory_order_release);
    }
    neptune_wait_zero(&m->left_x);

    {
        const size_t rs    = (size_t) l->n_in/QK_MXFP4*sizeof(block_mxfp4);
        const int    nb    = l->n_in/QK_MXFP4;
        const int    ahead = (int) ((dist + rs - 1)/rs);
        struct neptune_piece p = neptune_take(m, true, node);
        while (p.k >= 0) {
            const struct neptune_piece next = neptune_take(m, true, node);
            const int c1 = b->first[p.k + 1];
            // 32 rows are 13 KB: they stay in the L1 for all tokens
            for (int r = p.r0; r < p.r1; r += QK8_0) {
                for (int c = b->first[p.k]; c < c1; c += 4) {
                    const int n = MIN(4, c1 - c);
                    struct neptune_vec x[4];
                    for (int i = 0; i < n; i++) {
                        x[i] = neptune_vec_at(m->mem + b->token[c + i]*m->vec_in, l->n_in);
                    }
                    float v[4][QK8_0];
                    for (int j = 0; j < QK8_0; j++) {
                        float u[4];
                        neptune_dot_n(p.w + (size_t) (r + j - p.r0)*rs, x, n, nb, c == b->first[p.k] ? neptune_ahead(&p, &next, r + j, ahead, rs) : NULL, u);
                        for (int i = 0; i < n; i++) {
                            const float t = u[i] > 0.0f ? tanhf(u[i]*l->scale_in)*l->scale_out : 0.0f;
                            v[i][j] = t*t;
                        }
                    }
                    for (int i = 0; i < n; i++) {
                        const struct neptune_vec h = neptune_vec_at(mem_h + (c + i)*m->vec_ff, l->n_ff);
                        block_q8_0 q;
                        quantize_row_q8_0(v[i], &q, QK8_0);
                        const int k = r/QK8_0;
                        int sum = 0;
                        for (int j = 0; j < QK8_0; j++) {
                            h.q[k*QK8_0 + j] = q.qs[j];
                            sum += q.qs[j];
                        }
                        h.off[k] = 12*sum;
                        h.d  [k] = GGML_CPU_FP16_TO_FP32(q.d);
                    }
                }
            }
            atomic_fetch_sub_explicit(&m->left_up.v, 1, memory_order_release);
            p = next;
        }
    }
    neptune_wait_zero(&m->left_up);

    {
        const int nb = l->n_ff/QK_MXFP4;
        struct neptune_nonzero   buf[2];
        struct neptune_nonzero * z  = &buf[0];
        struct neptune_nonzero * zn = &buf[1];
        struct neptune_piece p = neptune_take(m, false, node);
        if (p.k >= 0) {
            const struct neptune_vec h = neptune_vec_at(mem_h + b->first[p.k]*m->vec_ff, l->n_ff);
            neptune_nonzero_init(z, &h, nb);
        }
        while (p.k >= 0) {
            const struct neptune_piece next = neptune_take(m, false, node);
            const int c0 = b->first[p.k];
            const int c1 = b->first[p.k + 1];
            for (int c = c0; c < c1; c++) {
                // the columns of the row after this one: of the same piece, or of the next one
                const bool same = c + 1 < c1;
                const bool more = same || next.k >= 0;
                if (more) {
                    const struct neptune_vec hn = neptune_vec_at(mem_h + (same ? c + 1 : b->first[next.k])*m->vec_ff, l->n_ff);
                    neptune_nonzero_init(zn, &hn, nb);
                }
                const struct neptune_vec h = neptune_vec_at(mem_h + c*m->vec_ff, l->n_ff);
                neptune_dot_tile(p.w, &h, z, nb, y + (size_t) c*l->n_in + p.r0, more ? (same ? p.w : next.w) : NULL, zn);
                struct neptune_nonzero * t = z;
                z  = zn;
                zn = t;
            }
            atomic_fetch_sub_explicit(&m->left_down.v, 1, memory_order_release);
            p = next;
        }
    }
    neptune_wait_zero(&m->left_down);

    for (int i; (i = atomic_fetch_add_explicit(&m->next_sum.v, 1, memory_order_relaxed)) < n_t; ) {
        for (int t = i*NEPTUNE_SUM_TOKENS; t < MIN((i + 1)*NEPTUNE_SUM_TOKENS, b->n_tokens); t++) {
            float * out = b->out + (size_t) t*l->n_in;
            memset(out, 0, l->n_in*sizeof(float));
            for (int k = m->t_first[t]; k < m->t_first[t + 1]; k++) {
                const float * v = y + (size_t) m->t_row[k]*l->n_in;
                const __m256  w = _mm256_set1_ps(b->weight[m->t_row[k]]);
                for (int j = 0; j < l->n_in; j += 8) {
                    _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_loadu_ps(v + j), w, _mm256_loadu_ps(out + j)));
                }
            }
        }
    }
}

bool ggml_neptune_moe_batch_start(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const struct ggml_neptune_moe_batch * b, int n_threads) {
#if defined(__linux__)
    if (!l->down_columns || l->n_nodes != m->n_nodes || l->n_in % 128 != 0 || l->n_ff % 128 != 0 || l->n_in/QK8_0 > NEPTUNE_MAX_BLOCKS || l->n_ff/QK8_0 > NEPTUNE_MAX_BLOCKS) {
        return false;
    }
    if (m->b != NULL) {
        ggml_neptune_moe_batch_wait(m); // of a graph that was aborted
    }
    const int n_rows = b->first[b->n_experts];
    m->vec_in = GGML_PAD((size_t) l->n_in + l->n_in/4, 64);
    m->vec_ff = GGML_PAD((size_t) l->n_ff + l->n_ff/4, 64);
    m->off_h  = b->n_tokens*m->vec_in;
    m->off_y  = m->off_h + n_rows*m->vec_ff;
    const size_t size = m->off_y + (size_t) n_rows*l->n_in*sizeof(float) + 64;
    if (size > m->mem_size) {
        ggml_aligned_free(m->mem, m->mem_size);
        m->mem_size = 0;
        m->mem      = ggml_aligned_malloc(size + size/4);
        if (m->mem == NULL) {
            return false;
        }
        m->mem_size = size + size/4;
    }
    int32_t * t_first = realloc(m->t_first, (b->n_tokens + 2)*sizeof(int32_t));
    m->t_first = t_first != NULL ? t_first : m->t_first;
    int32_t * t_row   = realloc(m->t_row, (n_rows + 1)*sizeof(int32_t));
    m->t_row   = t_row != NULL ? t_row : m->t_row;
    if (t_first == NULL || t_row == NULL) {
        return false;
    }
    // the rows of each token, in the order of the experts
    memset(t_first, 0, (b->n_tokens + 2)*sizeof(int32_t));
    for (int i = 0; i < n_rows; i++) {
        t_first[b->token[i] + 2]++;
    }
    for (int t = 0; t < b->n_tokens; t++) {
        t_first[t + 2] += t_first[t + 1];
    }
    for (int i = 0; i < n_rows; i++) {
        t_row[t_first[b->token[i] + 1]++] = i;
    }

    m->l   = l;
    m->b   = b;
    m->n   = b->n_experts;
    m->ids = b->expert;
    neptune_count_pieces(m);
    atomic_store(&m->next_x.v,   0);
    atomic_store(&m->next_sum.v, 0);
    atomic_store(&m->left_x.v, (b->n_tokens + NEPTUNE_SUM_TOKENS - 1)/NEPTUNE_SUM_TOKENS);
    if (!neptune_pool_start(m, n_threads)) {
        m->b = NULL;
        return false;
    }
    return true;
#else
    (void) m; (void) l; (void) b; (void) n_threads;
    return false;
#endif
}

void ggml_neptune_moe_batch_wait(struct ggml_neptune_moe * m) {
#if defined(__linux__)
    neptune_pool_wait(m);
#endif
    m->b = NULL;
}

#else

void ggml_neptune_mxfp4_set(int enabled, int prefetch) { (void) enabled; (void) prefetch; }

bool ggml_neptune_mxfp4_supported(const struct ggml_tensor * src0, const struct ggml_tensor * dst) { (void) src0; (void) dst; return false; }

void ggml_neptune_mxfp4_mul_mat_id(int ith, int nth, struct ggml_tensor * dst, const char * src1_q8, size_t nb1, size_t nb2,
        const int64_t * row_counts, const struct ggml_neptune_row * rows, int64_t rows_stride) {
    (void) ith; (void) nth; (void) dst; (void) src1_q8; (void) nb1; (void) nb2; (void) row_counts; (void) rows; (void) rows_stride;
}

void ggml_neptune_mxfp4_to_columns(uint8_t * dst, const uint8_t * src, int n_ff) { (void) dst; (void) src; (void) n_ff; }
struct ggml_neptune_moe * ggml_neptune_moe_new(int n_nodes, const void * node_cpus) { (void) n_nodes; (void) node_cpus; return NULL; }
void ggml_neptune_moe_free(struct ggml_neptune_moe * m) { (void) m; }
bool ggml_neptune_moe_compute(struct ggml_neptune_moe * m, int n_threads) { (void) m; (void) n_threads; return false; }
bool ggml_neptune_moe_batch_start(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const struct ggml_neptune_moe_batch * b, int n_threads) {
    (void) m; (void) l; (void) b; (void) n_threads;
    return false;
}
void ggml_neptune_moe_batch_wait(struct ggml_neptune_moe * m) { (void) m; }
void ggml_neptune_moe_begin(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const float * x, const int32_t * ids, int n_used, int n_tokens, float * out) {
    (void) m; (void) l; (void) x; (void) ids; (void) n_used; (void) n_tokens; (void) out;
}
void ggml_neptune_moe_run(struct ggml_tensor * dst, int ith, int nth, void * userdata) { (void) dst; (void) ith; (void) nth; (void) userdata; }

#endif
