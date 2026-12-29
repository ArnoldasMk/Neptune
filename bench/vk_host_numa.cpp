// Neptune: on which NUMA node does a ggml Vulkan_Host (pinned) buffer land? Read it from each die and compare.
// usage: vk_host_numa <allocating cpu> [GiB]
#include "ggml-backend.h"
#include <immintrin.h>
#include <sched.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
static volatile long long sink;
static double bw(const char * p, size_t n, int c0, int nt) {
    std::vector<std::thread> t; double t0 = now(); size_t sl = n / nt & ~127ull;
    for (int i = 0; i < nt; i++) t.emplace_back([=] { pin(c0 + i); __m256i a = _mm256_setzero_si256();
        for (size_t o = 0; o < sl; o += 64) { a = _mm256_xor_si256(a, _mm256_load_si256((__m256i *) (p + sl * i + o))); a = _mm256_xor_si256(a, _mm256_load_si256((__m256i *) (p + sl * i + o + 32))); }
        sink += _mm256_extract_epi64(a, 0); });
    for (auto & x : t) x.join();
    return n / (now() - t0) / 1e9;
}
static double lat(const char * p, size_t n, int c) {
    double r = 0; std::thread([&] { pin(c); size_t x = 0, m = n / 4096; double t0 = now(); long long s = 0;
        for (int i = 0; i < 1000000; i++) { x = (x * 6364136223846793005ull + 1442695040888963407ull + (s & 1)); s = *(volatile long long *) (p + (x >> 20) % m * 4096); x += s; }
        r = (now() - t0) / 1e6 * 1e9; sink += s; }).join();
    return r;
}
int main(int argc, char ** argv) {
    pin(atoi(argv[1])); size_t n = (size_t) (argc > 2 ? atoi(argv[2]) : 4) << 30;
    ggml_backend_load_all(); ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (strstr(ggml_backend_dev_description(ggml_backend_dev_get(i)), "Vega")) dev = ggml_backend_dev_get(i);
    if (!dev) return 1;
    auto b = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), n);
    char * p = (char *) ggml_backend_buffer_get_base(b); memset(p, 0, n);
    for (int c : { 0, 8, 16, 24 }) printf("alloc cpu%s: from cpus %d-%d: %.1f GB/s, %.0f ns\n", argv[1], c, c + 5, bw(p, n, c, 6), lat(p, n, c));
    ggml_backend_buffer_free(b);
}
