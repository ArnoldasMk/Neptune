// Speed of the CPU expert kernel (ggml-cpu/arch/x86/neptune-mxfp4.c) without the model: random experts from both memory nodes, as in the server.
// build and run: bench/cpu_moe/run.sh [threads] [gap in us between calls] [split] [1: down by column] [shift of the activations: 0 half are zero, 12 about 90%]
#include "../../ggml/src/ggml-cpu/neptune.h"
#include "ggml-cpu.h"
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const int NODES[2] = { 0, 2 };
static void * arena(size_t n, int node) {
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); unsigned long mask = 1ul << node;
    syscall(SYS_mbind, p, n, 1, &mask, 64, 0); return p;
}
int main(int argc, char ** argv) {
    ggml_cpu_init(); // the table for half floats, without it all activations are zero
    const int nth = argc > 1 ? atoi(argv[1]) : 12, gap = argc > 2 ? atoi(argv[2]) : 400, L = 4, E = 512, IN = 768, FF = 4096; const double split = argc > 3 ? atof(argv[3]) : 0.42; const int calls = 600; const bool columns = argc > 4 && atoi(argv[4]); const float shift = argc > 5 ? atof(argv[5]) : 0;
    ggml_neptune_moe_layer l[L]; size_t sz[2] = { 0, 0 }; const size_t ru = IN/32*17, rd = FF/32*17;
    for (auto & x : l) {
        x.n_in = IN; x.n_ff = FF; x.n_nodes = 2; x.scale_in = 0.1f; x.scale_out = 1.0f; x.up_row[0] = x.down_row[0] = 0; x.up_row[1] = lround(split*FF/128)*128; x.down_row[1] = columns ? lround(split*IN/128)*128 : lround(split*IN/8)*8; x.down_columns = columns; x.up_row[2] = FF; x.down_row[2] = IN;
        for (int i = 0; i < 2; i++) { x.up[i] = (uint8_t *) sz[i]; sz[i] += (x.up_row[i+1] - x.up_row[i])*ru*E; x.down[i] = (uint8_t *) sz[i]; sz[i] += (x.down_row[i+1] - x.down_row[i])*rd*E; }
    }
    uint8_t * mem[2] = { (uint8_t *) arena(sz[0], NODES[0]), (uint8_t *) arena(sz[1], NODES[1]) };
    { std::vector<std::thread> t; for (int i = 0; i < 16; i++) t.emplace_back([&, i] { std::mt19937_64 r(i); for (int n = 0; n < 2; n++) for (size_t o = sz[n]/16*i/4096*4096, e = i == 15 ? sz[n] : sz[n]/16*(i + 1)/4096*4096; o + 8 <= e; o += 8) { uint64_t v = r(); memcpy(mem[n] + o, &v, 8); } }); for (auto & x : t) x.join(); }
    for (auto & x : l) for (int i = 0; i < 2; i++) { x.up[i] = mem[i] + (size_t) x.up[i]; x.down[i] = mem[i] + (size_t) x.down[i]; for (int r = 0; r < (x.up_row[i+1] - x.up_row[i])*E; r++) for (size_t b = 0; b < ru; b += 17) ((uint8_t *) x.up[i])[r*ru + b] = 120; for (int r = 0; r < (x.up_row[i+1] - x.up_row[i])*E; r++) { uint8_t * w = (uint8_t *) x.up[i] + r*ru; w[1] = (w[1] & 0xf0) | 15; }
        if (columns) for (size_t t = 0; t < size_t(x.down_row[i+1] - x.down_row[i])/128*E; t++) memset((uint8_t *) x.down[i] + t*128*rd, 120, FF/32*128);
        else for (int r = 0; r < (x.down_row[i+1] - x.down_row[i])*E; r++) for (size_t b = 0; b < rd; b += 17) ((uint8_t *) x.down[i])[r*rd + b] = 120; }
    cpu_set_t cs[2]; for (int i = 0; i < 2; i++) { CPU_ZERO(&cs[i]); for (int c = 0; c < 8; c++) { CPU_SET(NODES[i]*4 + c, &cs[i]); CPU_SET(NODES[i]*4 + 32 + c, &cs[i]); } }
    ggml_neptune_moe * m = ggml_neptune_moe_new(2, cs);
    std::atomic<int> go{0}, done{0}; std::atomic<int> mode{0}; const ggml_neptune_moe_layer * cur = nullptr; std::vector<int32_t> ids; std::atomic<uint64_t> sink{0}; std::atomic<int> next[2];
    auto work = [&](int ith) {
        if (mode == 0) { ggml_neptune_moe_run(nullptr, ith, nth, m); return; }
        // read only: the same experts in pieces of 48 KB, own node first
        const int me = ith*2/nth; __m256i s = _mm256_setzero_si256();
        for (int j = 0; j < 2; j++) { const int i = (me + j)%2; const size_t su = (cur->up_row[i+1] - cur->up_row[i])*ru, sd = (cur->down_row[i+1] - cur->down_row[i])*rd, P = 49152; const int pu = (su + P - 1)/P, pd = (sd + P - 1)/P;
            for (int c; (c = next[i].fetch_add(1)) < (int) ids.size()*(pu + pd); ) { const int k = c/(pu + pd), q = c%(pu + pd); const uint8_t * b = q < pu ? cur->up[i] + ids[k]*su + q*P : cur->down[i] + ids[k]*sd + (q - pu)*P; const size_t n = std::min(P, q < pu ? su - q*P : sd - (q - pu)*P);
                for (size_t o = 0; o + 64 <= n; o += 64) { _mm_prefetch((const char *) b + o + 1024, _MM_HINT_T0); s = _mm256_xor_si256(s, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b + o)), _mm256_loadu_si256((const __m256i *)(b + o + 32)))); } } }
        sink += _mm256_extract_epi64(s, 0);
    };
    std::vector<std::thread> th; for (int i = 1; i < nth; i++) th.emplace_back([&, i] { if (i*2/nth >= 0) sched_setaffinity(0, sizeof(cpu_set_t), &cs[i*2/nth]); int seen = 0; for (;;) { while (go.load(std::memory_order_acquire) == seen) _mm_pause(); if (go < 0) return; seen++; work(i); done++; } });
    sched_setaffinity(0, sizeof(cpu_set_t), &cs[0]);
    std::mt19937 r(7); std::vector<float> x(IN*8), out(IN*80); for (auto & v : x) v = std::normal_distribution<float>()(r);
    for (int t = 0; t < 8; t++) x[t*IN] = shift;
    printf("%d threads, gap %d us, split %.2f\n%8s %8s %10s %10s %8s\n", nth, gap, split, "tokens", "experts", "mode", "us", "GB/s");
    for (auto [tok, n] : std::vector<std::pair<int, int>> { { 1, 1 }, { 1, 5 }, { 2, 9 }, { 1, 10 } }) for (int md : { 1, 0 }) {
        double us = 0; std::vector<double> v;
        for (int c = 0; c < calls; c++) {
            cur = &l[r()%L]; std::vector<int32_t> u; while ((int) u.size() < n) { int e = r()%E; if (std::find(u.begin(), u.end(), e) == u.end()) u.push_back(e); }
            const double t0 = now(); while (now() - t0 < gap) _mm_pause();
            mode = md; ids = u; next[0] = next[1] = 0; done = 0;
            const double t = now();
            if (md == 0) { std::vector<int32_t> id(10*tok, -1); for (int i = 0; i < n; i++) id[i % (10*tok)] = u[i]; if (tok == 2) for (int i = n; i < std::min(n + 2, 20); i++) id[i] = u[i - n]; ggml_neptune_moe_begin(m, cur, x.data(), id.data(), 10, tok, out.data()); }
            go++; work(0); while (done.load() < nth - 1) _mm_pause();
            v.push_back(now() - t);
        }
        if (md == 0 && n == 10) { // share of the activations of down that are not zero, computed again for the last call
            int64_t nz = 0, all = 0; for (int i = 0; i < 2; i++) for (int r = 0; r < cur->up_row[i+1] - cur->up_row[i]; r++) { const uint8_t * w = cur->up[i] + (size_t(ids[0])*(cur->up_row[i+1] - cur->up_row[i]) + r)*ru; static const int kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 }; float u = 0; for (int b = 0; b < IN/32; b++) for (int j = 0; j < 16; j++) u += kv[w[b*17 + 1 + j] & 15]*x[b*32 + j] + kv[w[b*17 + 1 + j] >> 4]*x[b*32 + 16 + j]; nz += u > 0; all++; }
            int o = 0; for (int j = 0; j < IN; j++) o += out[j] != 0; printf("activations above zero %.1f%%, results not zero %d of %d\n", 100.0*nz/all, o, IN); }
        std::sort(v.begin(), v.end()); us = v[v.size()/2]; printf("%8d %8d %10s %10.0f %8.1f\n", tok, n, md ? "read only" : "kernel", us, n*2.0*855638016/512/us/1e3);
    }
    go = -1000; for (auto & t : th) t.detach(); fflush(stdout); _exit(0);
}
