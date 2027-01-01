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

// the whole expert chain of a few tokens: up, act(v) = max(0, scale_out*tanh(scale_in*v))^2, down
//
// The weights are split by rows over the NUMA nodes, each node has its rows of all experts in one piece. The threads are divided over
// the nodes and take pieces of their own node first, then help the others. Nothing waits for a thread that has no piece.
#define GGML_NEPTUNE_MAX_NODES 4
#define GGML_NEPTUNE_MAX_USED  80 // experts of all tokens
#define GGML_NEPTUNE_MAX_TOKENS 8

struct ggml_neptune_moe_layer {
    int n_in;    // columns of up and rows of down
    int n_ff;    // rows of up and columns of down
    int n_nodes;
    // rows [up_row[i], up_row[i + 1]) of each expert are on node i, up_row in multiples of 32
    int up_row  [GGML_NEPTUNE_MAX_NODES + 1];
    int down_row[GGML_NEPTUNE_MAX_NODES + 1];
    const uint8_t * up  [GGML_NEPTUNE_MAX_NODES]; // MXFP4 [n_in, rows of the node, experts]
    const uint8_t * down[GGML_NEPTUNE_MAX_NODES]; // MXFP4 [n_ff, rows of the node, experts]
    // down is stored in tiles of ggml_neptune_mxfp4_to_columns, down_row in multiples of 128: the columns of zeros are not read.
    // Most activations are zero after the squared relu
    bool down_columns;
    float scale_in;
    float scale_out;
};

// 128 rows of n_ff MXFP4 weights by column, in as many bytes: for each block of 32 columns the 128 exponents, then 64 bytes for each column,
// the rows 0 to 63 in the low halves of the bytes and the rows 64 to 127 in the high ones
#define GGML_NEPTUNE_TILE_ROWS 128
void ggml_neptune_mxfp4_to_columns(uint8_t * dst, const uint8_t * src, int n_ff);

struct ggml_neptune_moe; // state of a call, one call at a time

// node_cpus: a cpu_set_t of 128 bytes for each node, or NULL to leave the threads where they are
struct ggml_neptune_moe * ggml_neptune_moe_new(int n_nodes, const void * node_cpus);
void ggml_neptune_moe_free(struct ggml_neptune_moe * m);

// x: F32 [n_in, n_tokens]. ids: I32 [n_used, n_tokens], -1 for the experts that are not computed.
// out: F32 [n_in, n_used, n_tokens], only the rows of computed experts are written. An expert of several tokens is read once.
void ggml_neptune_moe_begin(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const float * x, const int32_t * ids, int n_used, int n_tokens, float * out);

// called by all threads after begin, has the type of ggml_custom_op_t: userdata is the ggml_neptune_moe
void ggml_neptune_moe_run(struct ggml_tensor * dst, int ith, int nth, void * userdata);

// computes the call of begin with n_threads threads that belong to m. false if it cannot, then ggml_neptune_moe_run must be called by other threads
bool ggml_neptune_moe_compute(struct ggml_neptune_moe * m, int n_threads);

// the same chain for a part of the experts of a batch of any size, and the weighted sum of their results for each token
struct ggml_neptune_moe_batch {
    int n_tokens;
    int n_experts;
    const int32_t * expert; // [n_experts], all different
    const int32_t * first;  // [n_experts + 1], the rows of expert i are first[i] to first[i + 1] - 1
    const int32_t * token;  // [rows], the token of each row, ascending within an expert
    const float   * weight; // [rows]
    const float   * x;      // [n_in, n_tokens], must stay until the end of the call
    float         * out;    // [n_in, n_tokens], zero for the tokens without a row
};

// starts the batch on n_threads threads that belong to m and returns. false if it cannot. The arrays of b must stay until the end of the call
bool ggml_neptune_moe_batch_start(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const struct ggml_neptune_moe_batch * b, int n_threads);
void ggml_neptune_moe_batch_wait (struct ggml_neptune_moe * m);

typedef bool (*ggml_neptune_moe_batch_start_t)(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const struct ggml_neptune_moe_batch * b, int n_threads);
typedef void (*ggml_neptune_moe_batch_wait_t) (struct ggml_neptune_moe * m);
typedef struct ggml_neptune_moe * (*ggml_neptune_moe_new_t)(int n_nodes, const void * node_cpus);
typedef void (*ggml_neptune_moe_free_t)(struct ggml_neptune_moe * m);
typedef void (*ggml_neptune_moe_begin_t)(struct ggml_neptune_moe * m, const struct ggml_neptune_moe_layer * l, const float * x, const int32_t * ids, int n_used, int n_tokens, float * out);
typedef void (*ggml_neptune_mxfp4_to_columns_t)(uint8_t * dst, const uint8_t * src, int n_ff);
typedef bool (*ggml_neptune_moe_compute_t)(struct ggml_neptune_moe * m, int n_threads);

// for tests: overrides GGML_NEPTUNE_MXFP4 and GGML_NEPTUNE_PREFETCH, -1 reads them from the environment again
GGML_BACKEND_API void ggml_neptune_mxfp4_set(int enabled, int prefetch);

#ifdef __cplusplus
}
#endif
