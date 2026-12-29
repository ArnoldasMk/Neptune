// Neptune: host -> GPU copy bandwidth and small-submit round trip through ggml-vulkan.
// Host memory is a Vulkan pinned buffer (what a non-mmap load mode uses) or plain malloc memory (what mmap looks like).
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        auto * d = ggml_backend_dev_get(i);
        if (strstr(ggml_backend_dev_description(d), "Vega")) dev = d;
    }
    if (!dev) { fprintf(stderr, "no Vega\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    const size_t n = 512ull << 20;
    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n);
    ggml_backend_buffer_t db = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_buffer_t hb = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), n);
    char * pin = (char *) ggml_backend_buffer_get_base(hb);
    char * mal = (char *) aligned_alloc(4096, n);
    memset(pin, 1, n); memset(mal, 2, n);
    const size_t E = 4096ull * 768 * 17 / 32; // one expert tensor
    for (int k = 0; k < 2; k++) {
        const char * src = k ? mal : pin;
        for (size_t chunk : { n, (size_t) 64 << 20, E }) {
            std::vector<double> v;
            for (int r = 0; r < 7; r++) {
                size_t done = 0; double t0 = now();
                for (size_t o = 0; o + chunk <= n; o += chunk) { ggml_backend_tensor_set_async(be, t, src + o, o, chunk); done += chunk; }
                ggml_backend_synchronize(be);
                v.push_back(done / (now() - t0) / 1e9);
            }
            std::sort(v.begin(), v.end());
            printf("upload,%s,chunk %.2f MiB,median %.2f GB/s (min %.2f max %.2f)\n", k ? "malloc" : "pinned", chunk / 1048576.0, v[3], v[0], v[6]);
        }
    }
    std::vector<double> v; char b[4096];
    for (int r = 0; r < 200; r++) { double t0 = now(); ggml_backend_tensor_set_async(be, t, pin, 0, 4096); ggml_backend_synchronize(be); v.push_back((now() - t0) * 1e6); }
    std::sort(v.begin(), v.end()); printf("4 KiB upload + synchronize: median %.1f us (p10 %.1f p90 %.1f)\n", v[100], v[20], v[180]);
    v.clear();
    for (int r = 0; r < 200; r++) { double t0 = now(); ggml_backend_tensor_get(t, b, 0, 4096); v.push_back((now() - t0) * 1e6); }
    std::sort(v.begin(), v.end()); printf("4 KiB readback: median %.1f us (p10 %.1f p90 %.1f)\n", v[100], v[20], v[180]);
    ggml_backend_buffer_free(hb); ggml_backend_buffer_free(db); ggml_free(ctx); ggml_backend_free(be);
}
