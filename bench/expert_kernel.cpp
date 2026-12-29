// Neptune: speed of the CPU expert computation, without a model and without a GPU.
// One "token" is 28 layers of MUL_MAT_ID up (768 -> 4096), squared ReLU, MUL_MAT_ID down (4096 -> 768), 10 of 512 MXFP4 experts.
//   cold: 10 random experts per layer out of 4 layers x 512 (6.8 GB), so the weights come from RAM
//   hot:  always the same 2 experts of one layer (6.4 MB), so the weights stay in the caches: the speed of the kernel alone
// usage: expert_kernel <threads> <cold|hot> <plain|repack> [tokens]       placement and memory policy come from numactl
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: expert_kernel <threads> <cold|hot> <plain|repack> [tokens]\n"); return 1; }
    const int  nt     = atoi(argv[1]);
    const bool hot    = !strcmp(argv[2], "hot");
    const bool repack = !strcmp(argv[3], "repack");
    const int  n_tok  = argc > 4 ? atoi(argv[4]) : 40;
    const int  L = hot ? 1 : 4, E = hot ? 8 : 512, U = hot ? 2 : 10, LAYERS = 28, D = 768, H = 4096;
    if (getenv("NUMA")) ggml_numa_init(GGML_NUMA_STRATEGY_NUMACTL);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nt);
    ggml_threadpool_params tpp = ggml_threadpool_params_default(nt); tpp.poll = 50;
    ggml_threadpool * tp = ggml_threadpool_new(&tpp); ggml_backend_cpu_set_threadpool(cpu, tp);

    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    if (repack) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        auto   fn  = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        buft = nullptr;
        for (auto * b = fn(ggml_backend_get_device(cpu)); b && *b; b++) if (strstr(ggml_backend_buft_name(*b), "REPACK")) buft = *b;
        if (!buft) { printf("no repack buffer type\n"); return 1; }
    }

    ggml_context * wc = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    std::vector<ggml_tensor *> up, down;
    for (int l = 0; l < L; l++) { up.push_back(ggml_new_tensor_3d(wc, GGML_TYPE_MXFP4, D, H, E)); down.push_back(ggml_new_tensor_3d(wc, GGML_TYPE_MXFP4, H, D, E)); }
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(1);
    for (int l = 0; l < L; l++) for (auto * t : { up[l], down[l] }) {   // the values do not matter for the speed, any bytes with a sane exponent do
        std::vector<uint8_t> v(ggml_nbytes(t));
        for (size_t i = 0; i < v.size(); i += 17) { v[i] = 120; uint64_t r[2] = { (uint64_t) rng() << 32 | rng(), (uint64_t) rng() << 32 | rng() }; memcpy(&v[i + 1], r, 16); }
        ggml_backend_tensor_set(t, v.data(), 0, v.size());
    }

    ggml_context * gc = ggml_init({ ggml_tensor_overhead() * 1024 + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph *  g  = ggml_new_graph(gc);
    ggml_tensor * x = ggml_new_tensor_3d(gc, GGML_TYPE_F32, D, 1, 1);
    std::vector<ggml_tensor *> ids;
    for (int i = 0; i < LAYERS; i++) {
        ggml_tensor * id = ggml_new_tensor_2d(gc, GGML_TYPE_I32, U, 1); ids.push_back(id);
        ggml_tensor * h  = ggml_sqr(gc, ggml_relu(gc, ggml_mul_mat_id(gc, up[i % L], x, id)));
        ggml_build_forward_expand(g, ggml_mul_mat_id(gc, down[i % L], h, id));
    }
    ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gc, cpu);
    { std::vector<float> v(D); std::normal_distribution<float> nd; for (auto & f : v) f = nd(rng); ggml_backend_tensor_set(x, v.data(), 0, D * 4); }

    std::vector<double> ms;
    for (int t = 0; t < n_tok; t++) {
        for (auto * id : ids) {
            std::vector<int32_t> v; while ((int) v.size() < U) { int e = hot ? (int) v.size() : (int) (rng() % E); if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e); }
            ggml_backend_tensor_set(id, v.data(), 0, U * 4);
        }
        const double t0 = now(); ggml_backend_graph_compute(cpu, g); ms.push_back(now() - t0);
    }
    std::sort(ms.begin(), ms.end());
    const double bytes = (double) LAYERS * U * 2 * D * H * 17 / 32, m = ms[ms.size() / 2];
    printf("%-4s %-6s threads %2d: %7.2f ms median (p10 %.2f p90 %.2f), %6.1f GB/s of weights%s\n", argv[2], argv[3], nt, m, ms[ms.size() / 10], ms[ms.size() * 9 / 10],
           bytes / m / 1e6, hot ? "" : "  <- one token");
    ggml_backend_buffer_free(gb); ggml_backend_buffer_free(wb); ggml_free(gc); ggml_free(wc); ggml_threadpool_free(tp); ggml_backend_free(cpu);
}
