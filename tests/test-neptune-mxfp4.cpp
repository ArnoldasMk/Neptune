// Neptune: the MXFP4 expert kernel (ggml-cpu/arch/x86/neptune-mxfp4.c) against the stock kernel and an exact reference.
// The reference uses the same Q8_0 activations and adds in double precision, so it shows which of the two kernels is closer.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "../ggml/src/ggml-cpu/neptune.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct result {
    double err_stock   = 0; // largest error, relative to the sum of the absolute products
    double err_neptune = 0;
    double diff        = 0;
};

static const int8_t kvalues[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static result run(int n_in, int n_out, int n_as, int n_used, int n_tok, int n_cols, int n_threads, int prefetch, int seed) {
    std::mt19937 rng(seed);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true });

    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_in, n_out, n_as);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, n_cols, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

    std::vector<uint8_t> wd(ggml_nbytes(w));
    for (size_t i = 0; i < wd.size(); i += 17) {
        const uint32_t r = rng() % 1000;
        wd[i] = r == 0 ? 0 : r == 1 ? 1 : r == 2 ? 2 : 110 + rng() % 20; // the smallest exponents have their own code path
        for (int j = 1; j < 17; j++) {
            wd[i + j] = r > 990 ? (rng() & 1 ? 0x77 : 0xff) : (uint8_t) rng(); // some blocks of the largest values only
        }
    }
    ggml_backend_tensor_set(w, wd.data(), 0, wd.size());

    std::vector<float> xd(ggml_nelements(x));
    std::normal_distribution<float> nd;
    for (size_t i = 0; i < xd.size(); i++) {
        xd[i] = (i/32) % 50 == 7 ? 0.0f : (i/32) % 50 == 9 ? 3.0f : nd(rng); // blocks of zeros and of the largest values
    }
    ggml_backend_tensor_set(x, xd.data(), 0, ggml_nbytes(x));

    std::vector<int32_t> id(ggml_nelements(ids));
    for (int t = 0; t < n_tok; t++) {
        std::vector<int32_t> perm(n_as);
        for (int i = 0; i < n_as; i++) { perm[i] = i; }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < n_used; i++) { id[t*n_used + i] = perm[i]; }
    }
    ggml_backend_tensor_set(ids, id.data(), 0, ggml_nbytes(ids));

    std::vector<float> stock(ggml_nelements(out)), nept(stock.size());
    ggml_neptune_mxfp4_set(0, 0);
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_tensor_get(out, stock.data(), 0, ggml_nbytes(out));
    ggml_neptune_mxfp4_set(1, prefetch);
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_tensor_get(out, nept.data(), 0, ggml_nbytes(out));

    result res;
    std::vector<uint8_t> yq(ggml_row_size(GGML_TYPE_Q8_0, n_in));
    for (int t = 0; t < n_tok; t++) {
        for (int u = 0; u < n_used; u++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(&xd[((size_t) t*n_cols + u % n_cols)*n_in], yq.data(), n_in);
            for (int r = 0; r < n_out; r++) {
                const uint8_t * p = &wd[((size_t) id[t*n_used + u]*n_out + r)*(n_in/32)*17];
                double sum = 0, mag = 0;
                for (int b = 0; b < n_in/32; b++, p += 17) {
                    const uint8_t * yb = &yq[b*34];
                    ggml_fp16_t d16;
                    memcpy(&d16, yb, 2);
                    int s = 0, m = 0;
                    for (int j = 0; j < 32; j++) {
                        const int q = kvalues[j < 16 ? p[1 + j] & 15 : p[1 + j - 16] >> 4]*(int8_t) yb[2 + j];
                        s += q;
                        m += std::abs(q);
                    }
                    const double scale = (double) ggml_fp16_to_fp32(d16)*std::ldexp(1.0, p[0] - 128);
                    sum += scale*s;
                    mag += std::fabs(scale)*m;
                }
                const size_t i = ((size_t) t*n_used + u)*n_out + r;
                mag = std::max(mag, 1e-30);
                res.err_stock   = std::max(res.err_stock,   std::fabs(stock[i] - sum)/mag);
                res.err_neptune = std::max(res.err_neptune, std::fabs(nept[i]  - sum)/mag);
                res.diff        = std::max(res.diff,        (double) std::fabs(nept[i] - stock[i])/mag);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return res;
}

// MXFP4 blocks with exponents of 118 to 123
static void fill_random(uint8_t * d, size_t size, std::mt19937 & rng) {
    uint64_t s = rng() | 1;
    for (size_t i = 0; i < size; i += 17) {
        uint64_t v[2];
        for (uint64_t & x : v) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x = s; }
        d[i] = 118 + (v[0] >> 40) % 6;
        memcpy(d + i + 1, v, 16);
    }
}

// the expert chain as one operation, against the same chain of ggml ops: the results must be identical
// columns: down by column. density: share of the activations of down that are not zero, about
static bool run_moe(int n_used, int n_tokens, int n_threads, int n_nodes, double split, int seed, bool columns = false, double density = 0.5) {
    const int n_in = 768, n_ff = 4096, n_as = 24;
    const float L = 3.0f;
    std::mt19937 rng(seed);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*32 + 2*ggml_graph_overhead(), nullptr, true });
    ggml_tensor * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_in, n_ff, n_as);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_ff, n_in, n_as);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * h    = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ggml_mul_mat_id(ctx, up, x, ids), 1.0f/L)), L);
    ggml_tensor * out  = ggml_mul_mat_id(ctx, down, ggml_sqr(ctx, ggml_relu(ctx, h)), ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_neptune_moe * m = ggml_neptune_moe_new(n_nodes, nullptr);
    ggml_tensor * one = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, nullptr, 0, ggml_neptune_moe_run, GGML_N_TASKS_MAX, m);
    ggml_cgraph * g1  = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, one);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

    std::vector<uint8_t> w[2];
    ggml_tensor * ws[2] = { up, down };
    for (int k = 0; k < 2; k++) {
        w[k].resize(ggml_nbytes(ws[k]));
        fill_random(w[k].data(), w[k].size(), rng);
        if (k == 0 && density != 0.5) {
            // the first weight of each row moves the products up or down
            for (size_t i = 0; i < w[k].size(); i += up->nb[1]) { w[k][i] = 122; w[k][i + 1] = (w[k][i + 1] & 0xf0) | (density < 0.5 ? 15 : 7); }
        }
        ggml_backend_tensor_set(ws[k], w[k].data(), 0, w[k].size());
    }
    std::vector<float> xd(n_in*n_tokens);
    std::normal_distribution<float> nd;
    for (auto & v : xd) { v = nd(rng); }
    if (density != 0.5) {
        for (int t = 0; t < n_tokens; t++) { xd[t*n_in] = density == 0.0 || density == 1.0 ? 1000.0f : 13.0f; }
    }
    ggml_backend_tensor_set(x, xd.data(), 0, ggml_nbytes(x));

    // the weights split by rows
    ggml_neptune_moe_layer l = {};
    l.n_in = n_in; l.n_ff = n_ff; l.n_nodes = n_nodes; l.scale_in = 1.0f/L; l.scale_out = L; l.down_columns = columns;
    std::vector<std::vector<uint8_t>> parts;
    for (int i = 0; i <= n_nodes; i++) {
        const double f = i == n_nodes ? 1.0 : i*split;
        l.up_row[i]   = (int) std::lround(f*n_ff/32)*32;
        l.down_row[i] = columns ? (int) std::lround(f*n_in/128)*128 : (int) std::lround(f*n_in);
    }
    for (int i = 0; i < n_nodes; i++) {
        for (int k = 0; k < 2; k++) {
            const int r0 = k ? l.down_row[i] : l.up_row[i], r1 = k ? l.down_row[i + 1] : l.up_row[i + 1];
            const size_t rs = ws[k]->nb[1];
            std::vector<uint8_t> part((r1 - r0)*rs*n_as + 64);
            // the tiles must be aligned, the vector is not
            size_t skip = 0;
            if (k && columns) {
                skip = GGML_PAD((uintptr_t) part.data(), 64) - (uintptr_t) part.data();
                for (int e = 0; e < n_as; e++) {
                    for (int r = r0; r < r1; r += 128) {
                        ggml_neptune_mxfp4_to_columns(part.data() + skip + (e*(r1 - r0) + r - r0)*rs, w[k].data() + e*ws[k]->nb[2] + r*rs, n_ff);
                    }
                }
            }
            for (int e = 0; e < n_as && !(k && columns); e++) {
                memcpy(part.data() + e*(r1 - r0)*rs, w[k].data() + e*ws[k]->nb[2] + r0*rs, (r1 - r0)*rs);
            }
            parts.push_back(std::move(part));
            (k ? l.down : l.up)[i] = parts.back().data() + skip;
        }
    }

    ggml_neptune_mxfp4_set(1, 2048);
    bool ok = true;
    int n_diff = 0;
    int64_t n_zero = 0, n_act = 0;
    ggml_tensor * act = out->src[1];
    for (int t = 0; t < 20; t++) { // several calls with the same state
        std::vector<int32_t> id(n_used*n_tokens); // the tokens share some experts
        for (int i = 0; i < n_used*n_tokens; i++) { id[i] = (t + (i % n_used)*5 + (i/n_used)*(t % 3)) % n_as; if ((t + i) % 4 == 3) { id[i] = -1; } }
        ggml_backend_tensor_set(ids, id.data(), 0, ggml_nbytes(ids));
        ggml_backend_graph_compute(cpu, gf);
        for (int64_t i = 0; i < ggml_nelements(act); i++) { n_zero += ((const float *) act->data)[i] == 0.0f; n_act++; }
        std::vector<float> ref(ggml_nelements(out)), res(ref.size(), -7.0f);
        ggml_backend_tensor_get(out, ref.data(), 0, ggml_nbytes(out));
        ggml_neptune_moe_begin(m, &l, xd.data(), id.data(), n_used, n_tokens, res.data());
        if (t == 7 && n_threads == 5) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30)); // longer than the threads of the state wait in a loop
        }
        // the threads of the state, also with a changed number, and those of the backend
        if (t % 4 == 3 || !ggml_neptune_moe_compute(m, t < 12 ? n_threads : n_threads + 1)) {
            ggml_backend_graph_compute(cpu, g1);
        }
        for (int i = 0; i < n_used*n_tokens; i++) {
            for (int j = 0; j < n_in; j++) {
                const float want = id[i] < 0 ? -7.0f : ref[i*n_in + j]; // rows of other experts are not touched
                n_diff += memcmp(&res[i*n_in + j], &want, 4) != 0;
            }
        }
    }
    ok = n_diff == 0;
    printf("one operation: %2d experts, %d tokens, %2d threads, %d nodes, split %.2f, %s, %3.0f%% zeros: %d of %d values differ: %s\n", n_used, n_tokens, n_threads, n_nodes, split, columns ? "columns" : "rows", 100.0*n_zero/n_act, n_diff, 20*n_used*n_tokens*n_in, ok ? "OK" : "FAIL");
    ggml_neptune_moe_free(m);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return ok;
}

// a batch of any size, against the same chain of ggml ops and the weighted sum of its results
static bool run_batch(int n_tokens, int n_threads, int n_nodes, double split, int n_host, int seed) {
    const int n_in = 768, n_ff = 4096, n_as = 24, n_used = 6;
    const float L = 3.0f;
    std::mt19937 rng(seed);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 16);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_in, n_ff, n_as);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_ff, n_in, n_as);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * h    = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ggml_mul_mat_id(ctx, up, x, ids), 1.0f/L)), L);
    ggml_tensor * out  = ggml_mul_mat_id(ctx, down, ggml_sqr(ctx, ggml_relu(ctx, h)), ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    for (ggml_tensor * w : { up, down }) {
        fill_random((uint8_t *) w->data, ggml_nbytes(w), rng);
    }
    std::normal_distribution<float> nd;
    for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] = nd(rng); }
    std::vector<int> count(n_as, 0);
    for (int t = 0; t < n_tokens; t++) {
        std::vector<int> e(n_as);
        for (int i = 0; i < n_as; i++) { e[i] = i; }
        std::shuffle(e.begin(), e.end(), rng);
        for (int k = 0; k < n_used; k++) { ((int32_t *) ids->data)[t*n_used + k] = e[k]; count[e[k]]++; }
    }
    ggml_backend_graph_compute(cpu, gf);

    ggml_neptune_moe_layer l = {};
    l.n_in = n_in; l.n_ff = n_ff; l.n_nodes = n_nodes; l.scale_in = 1.0f/L; l.scale_out = L; l.down_columns = true;
    std::vector<std::vector<uint8_t>> parts;
    for (int i = 0; i <= n_nodes; i++) {
        const double f = i == n_nodes ? 1.0 : i*split;
        l.up_row[i]   = (int) std::lround(f*n_ff/128)*128;
        l.down_row[i] = (int) std::lround(f*n_in/128)*128;
    }
    for (int i = 0; i < n_nodes; i++) {
        const int nu = l.up_row[i + 1] - l.up_row[i], nd2 = l.down_row[i + 1] - l.down_row[i];
        std::vector<uint8_t> a(nu*up->nb[1]*n_as + 64), b(nd2*down->nb[1]*n_as + 64);
        const size_t skip = GGML_PAD((uintptr_t) b.data(), 64) - (uintptr_t) b.data();
        for (int e = 0; e < n_as; e++) {
            memcpy(a.data() + e*nu*up->nb[1], (const uint8_t *) up->data + e*up->nb[2] + l.up_row[i]*up->nb[1], nu*up->nb[1]);
            for (int r = 0; r < nd2; r += 128) {
                ggml_neptune_mxfp4_to_columns(b.data() + skip + (e*nd2 + r)*down->nb[1], (const uint8_t *) down->data + e*down->nb[2] + (l.down_row[i] + r)*down->nb[1], n_ff);
            }
        }
        parts.push_back(std::move(a)); l.up[i]   = parts.back().data();
        parts.push_back(std::move(b)); l.down[i] = parts.back().data() + skip;
    }

    // every other expert that is used, n_host at most
    std::vector<int32_t> expert, first(1, 0), token;
    std::vector<float> weight, res((size_t) n_in*n_tokens, -7.0f), want(res.size(), 0.0f);
    for (int e = seed % 2; e < n_as && (int) expert.size() < n_host; e += 2) {
        if (count[e] == 0) { continue; }
        expert.push_back(e);
        for (int t = 0; t < n_tokens; t++) {
            for (int k = 0; k < n_used; k++) {
                if (((const int32_t *) ids->data)[t*n_used + k] != e) { continue; }
                token.push_back(t);
                weight.push_back(0.1f + (rng() % 100)*0.01f);
                for (int j = 0; j < n_in; j++) { // the order of the experts is the one of the sum
                    want[(size_t) t*n_in + j] = std::fma(((const float *) out->data)[((size_t) t*n_used + k)*n_in + j], weight.back(), want[(size_t) t*n_in + j]);
                }
            }
        }
        first.push_back(token.size());
    }
    ggml_neptune_moe * m = ggml_neptune_moe_new(n_nodes, nullptr);
    const ggml_neptune_moe_batch b = { n_tokens, (int) expert.size(), expert.data(), first.data(), token.data(), weight.data(), (const float *) x->data, res.data() };
    int n_diff = 0;
    for (int rep = 0; rep < 3; rep++) {
        std::fill(res.begin(), res.end(), -7.0f);
        if (!ggml_neptune_moe_batch_start(m, &l, &b, n_threads)) { n_diff = -1; break; }
        ggml_neptune_moe_batch_wait(m);
        for (size_t i = 0; i < res.size(); i++) { n_diff += res[i] != want[i]; }
    }
    printf("batch: %4d tokens, %2d threads, %d nodes, split %.2f, %2d experts, %5zu rows: %d of %zu values differ: %s\n", n_tokens, n_threads, n_nodes, split, (int) expert.size(), token.size(), n_diff, 3*res.size(), n_diff == 0 ? "OK" : "FAIL");
    ggml_neptune_moe_free(m);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return n_diff == 0;
}

// test-neptune-mxfp4 batch: only the batches
int main(int argc, char ** argv) {
    const bool only_batch = argc > 1 && strcmp(argv[1], "batch") == 0;
    struct { int n_in, n_out, n_as, n_used, n_tok, n_cols; } shapes[] = {
        {  768, 4096, 32, 10,  1,  1 }, // up, one token
        { 4096,  768, 32, 10,  1, 10 }, // down, one token
        {  768, 4096, 12, 10,  7,  1 }, // several tokens share experts
        { 4096,  768, 12, 10,  7, 10 },
        {  128,    5,  4,  2, 40,  1 }, // fewer rows than threads
        { 16384,  3,  2,  1,  2,  1 },  // the largest supported row
    };
    int n_fail = 0, n = 0;
    for (const auto & s : shapes) {
        if (only_batch) { break; }
        for (int n_threads : { 1, 3, 16 }) {
            for (int prefetch : { 0, 1024, 100000 }) {
                const result r = run(s.n_in, s.n_out, s.n_as, s.n_used, s.n_tok, s.n_cols, n_threads, prefetch, ++n);
                // 24-bit mantissa: a few units of 6e-8 are rounding, a wrong product would be far above it
                const bool ok = r.err_neptune < 5e-7 && r.diff < 1e-6;
                n_fail += !ok;
                printf("%5d x %4d, %2d experts, %d used, %2d tokens, %2d threads, prefetch %6d: error stock %.1e neptune %.1e, difference %.1e: %s\n",
                    s.n_in, s.n_out, s.n_as, s.n_used, s.n_tok, n_threads, prefetch, r.err_stock, r.err_neptune, r.diff, ok ? "OK" : "FAIL");
            }
        }
    }
    for (int n_tokens : { 1, 2, 3, 4, 8 }) {
        if (only_batch) { break; }
        for (int n_threads : { 1, 2, 5, 16 }) {
            for (int n_used : { 1, 4, 10 }) {
                n_fail += !run_moe(n_used, n_tokens, n_threads, 1, 1.0, ++n);
                n_fail += !run_moe(n_used, n_tokens, n_threads, 2, 0.42, ++n);
                n_fail += !run_moe(n_used, n_tokens, n_threads, 2, 1.0, ++n); // nothing on the second node
                n_fail += !run_moe(n_used, n_tokens, n_threads, 3, 0.3, ++n);
                for (double density : { 0.0, 0.1, 0.5, 0.9, 1.0 }) {
                    n_fail += !run_moe(n_used, n_tokens, n_threads, 1, 1.0,  ++n, true, density);
                    n_fail += !run_moe(n_used, n_tokens, n_threads, 2, 0.4,  ++n, true, density);
                    n_fail += !run_moe(n_used, n_tokens, n_threads, 3, 0.33, ++n, true, density);
                }
            }
        }
    }
    for (int n_tokens : { 1, 9, 27, 130, 700 }) {
        for (int n_threads : { 1, 5, 16 }) {
            for (int n_host : { 1, 5, 24 }) {
                n_fail += !run_batch(n_tokens, n_threads, 1, 1.0,  n_host, ++n);
                n_fail += !run_batch(n_tokens, n_threads, 2, 0.4,  n_host, ++n);
                n_fail += !run_batch(n_tokens, n_threads, 3, 0.33, n_host, ++n);
            }
        }
    }
    printf("%d of %d failed\n", n_fail, n);
    return n_fail != 0;
}
