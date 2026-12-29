// Neptune: the MXFP4 expert kernel (ggml-cpu/arch/x86/neptune-mxfp4.c) against the stock kernel and an exact reference.
// The reference uses the same Q8_0 activations and adds in double precision, so it shows which of the two kernels is closer.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "../ggml/src/ggml-cpu/neptune.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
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

int main() {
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
    printf("%d of %d failed\n", n_fail, n);
    return n_fail != 0;
}
