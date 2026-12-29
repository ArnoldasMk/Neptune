#pragma once

// Neptune: expert kernels for the Threadripper 2990WX, see arch/x86/neptune-mxfp4.c

#include "ggml-backend.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// one row of activations of an expert: the slot of the expert in ids, and the token
struct ggml_neptune_row {
    int32_t i1;
    int32_t i2;
};

// true if ggml_neptune_mxfp4_mul_mat_id computes this MUL_MAT_ID: MXFP4 weights, F32 result, AVX2, not switched off
bool ggml_neptune_mxfp4_supported(const struct ggml_tensor * src0, const struct ggml_tensor * dst);

// called by all threads. src1_q8 has the activations in Q8_0, with strides nb1 (experts) and nb2 (tokens)
// row_counts [n_as] and rows [n_as][rows_stride] tell which rows of activations go to which expert
void ggml_neptune_mxfp4_mul_mat_id(int ith, int nth, struct ggml_tensor * dst, const char * src1_q8, size_t nb1, size_t nb2,
        const int64_t * row_counts, const struct ggml_neptune_row * rows, int64_t rows_stride);

// for tests: overrides GGML_NEPTUNE_MXFP4 and GGML_NEPTUNE_PREFETCH, -1 reads them from the environment again
GGML_BACKEND_API void ggml_neptune_mxfp4_set(int enabled, int prefetch);

#ifdef __cplusplus
}
#endif
