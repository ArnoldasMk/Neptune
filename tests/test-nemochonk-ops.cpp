// The fused device ops of NemoChonk (ggml_internal_gdp_step, hc_read, hc_write) against the chains of ggml ops that they replace,
// both on the same device. The states go through several tokens.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

static const int64_t H = 24, D = 128, V = 64, R = 3, CH = H*(D + R*(D + V));

struct runner {
    ggml_backend_t backend;
    std::map<std::string, std::vector<float>> data; // inputs and states by name
    std::vector<float> run(const std::function<ggml_tensor * (ggml_context *, ggml_cgraph *, const std::function<ggml_tensor * (const char *, std::vector<int64_t>)> &)> & build,
            const std::vector<std::string> & states) {
        ggml_init_params params = { 256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_context_ptr ctx_in(ggml_init(params));
        std::map<std::string, ggml_tensor *> in;
        auto input = [&](const char * name, std::vector<int64_t> ne) {
            ggml_tensor * t = ggml_new_tensor(ctx_in.get(), GGML_TYPE_F32, ne.size(), ne.data());
            GGML_ASSERT(data.count(name) && (int64_t) data[name].size() == ggml_nelements(t));
            in[name] = t;
            return t;
        };
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_tensor * out = build(ctx.get(), gf, input);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf_in(ggml_backend_alloc_ctx_tensors(ctx_in.get(), backend));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        for (auto & [name, t] : in) {
            ggml_backend_tensor_set(t, data[name].data(), 0, ggml_nbytes(t));
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            GGML_ASSERT(ggml_backend_supports_op(backend, ggml_graph_node(gf, i)));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        for (const auto & name : states) {
            ggml_backend_tensor_get(in[name], data[name].data(), 0, ggml_nbytes(in[name]));
        }
        return res;
    }
};

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return INFINITY; }
        e += (double) (a[i] - b[i])*(a[i] - b[i]);
        s += (double) a[i]*a[i];
    }
    return s > 0 ? e/s : e;
}

static ggml_tensor * internal_op(ggml_context * ctx, const char * id, int64_t ne0, int64_t ne1, std::vector<ggml_tensor *> args, float eps) {
    ggml_tensor * t = ggml_custom_4d(ctx, GGML_TYPE_F32, ne0, ne1, 1, 1, args.data(), std::min<size_t>(args.size(), GGML_MAX_SRC - 1), nullptr, 1, const_cast<char *>(id));
    if (args.size() == GGML_MAX_SRC) {
        t->src[GGML_MAX_SRC - 1] = args.back();
    }
    memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(eps));
    return t;
}

// up, relu(c*tanh(x/c))^2, down of the experts of many tokens: ggml_internal_expert_mul against the nodes. -1: not supported
static int64_t expert_mul_diff(ggml_backend_t backend, int64_t n_in, int64_t n_ff, int64_t n_as, int64_t n_used, int64_t n_tokens, std::mt19937 & rng) {
    std::vector<float> res[2];
    std::vector<uint8_t> w[2];
    std::vector<float>   x(n_in*n_tokens);
    std::vector<int32_t> ids;
    for (float & v : x) { v = std::normal_distribution<float>()(rng); }
    for (int64_t t = 0; t < n_tokens; ++t) {
        // some experts get many tokens, some none
        std::vector<int32_t> e;
        while ((int64_t) e.size() < n_used) {
            const int32_t v = (int32_t) (std::pow(std::uniform_real_distribution<double>()(rng), 2.0)*n_as);
            if (std::find(e.begin(), e.end(), v) == e.end()) { e.push_back(v); }
        }
        ids.insert(ids.end(), e.begin(), e.end());
    }
    for (int k = 0; k < 2; ++k) {
        w[k].resize(ggml_row_size(GGML_TYPE_MXFP4, k ? n_ff : n_in)*(k ? n_in : n_ff)*n_as);
        for (size_t i = 0; i < w[k].size(); ++i) { w[k][i] = i % 17 == 0 ? 118 + rng() % 5 : (uint8_t) rng(); }
    }
    const float c = 10.0f;
    for (int fused = 0; fused < 2; ++fused) {
        ggml_init_params params = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * up   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, n_in, n_ff, n_as);
        ggml_tensor * down = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, n_ff, n_in, n_as);
        ggml_tensor * inp  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, n_tokens);
        ggml_tensor * sel  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * out;
        if (fused) {
            auto mul = [&](ggml_tensor * a, ggml_tensor * b, ggml_type type, float in, float scale) {
                ggml_tensor * args[] = { a, b, sel };
                ggml_tensor * t = ggml_custom_4d(ctx.get(), type, a->ne[1], n_used, n_tokens, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_expert_mul"));
                memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + 0], &in,    sizeof(in));
                memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + 1], &scale, sizeof(scale));
                return t;
            };
            ggml_tensor * h = mul(up, inp, GGML_TYPE_F16, 1.0f/c, c);
            out = mul(down, h, GGML_TYPE_F32, 0.0f, 0.0f);
            if (!ggml_backend_supports_op(backend, h) || !ggml_backend_supports_op(backend, out)) {
                return -1;
            }
        } else {
            ggml_tensor * h = ggml_mul_mat_id(ctx.get(), up, inp, sel);
            h = ggml_sqr(ctx.get(), ggml_relu(ctx.get(), ggml_scale(ctx.get(), ggml_tanh(ctx.get(), ggml_scale(ctx.get(), h, 1.0f/c)), c)));
            out = ggml_mul_mat_id(ctx.get(), down, h, sel);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        ggml_backend_tensor_set(up,   w[0].data(), 0, w[0].size());
        ggml_backend_tensor_set(down, w[1].data(), 0, w[1].size());
        ggml_backend_tensor_set(inp,  x.data(),    0, ggml_nbytes(inp));
        ggml_backend_tensor_set(sel,  ids.data(),  0, ggml_nbytes(sel));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        res[fused].resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, res[fused].data(), 0, ggml_nbytes(out));
    }
    int64_t n_diff = 0;
    for (size_t i = 0; i < res[0].size(); ++i) {
        n_diff += !std::isfinite(res[1][i]) || res[0][i] != res[1][i];
    }
    return n_diff;
}

int main() {
    ggml_backend_load_all();
    int n_fail = 0, n_test = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        std::mt19937 rng(7);
        auto rnd = [&](int64_t n, float scale, float offs = 0.0f) {
            std::normal_distribution<float> d(offs, scale);
            std::vector<float> v(n);
            for (float & x : v) { x = d(rng); }
            return v;
        };
        const float eps = 1e-5f;
        auto check = [&](const char * name, double err, double limit) {
            n_test++;
            const bool ok = err <= limit;
            n_fail += !ok;
            printf("%s: %-40s nmse %.2e: %s\n", ggml_backend_dev_name(dev), name, err, ok ? "OK" : "FAIL");
        };

        {
            ggml_init_params params = { 16*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            auto t = [&](int64_t n) { return ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n); };
            if (!ggml_backend_supports_op(backend.get(), internal_op(ctx.get(), "ggml_internal_gdp_step", V*H, 1,
                    { t(D*H), t(R*D*H), t(R*V*H), t(R*H), t(H), t(V*H), t(4*CH), t(3*CH), t(D*D*H), t(V*H) }, eps))) {
                printf("%s: not supported\n", ggml_backend_dev_name(dev));
                continue;
            }
        }

        for (const auto & c : std::vector<std::array<int64_t, 5>> { { 768, 4096, 32, 10, 300 }, { 768, 4096, 64, 10, 1000 }, { 256, 512, 8, 3, 65 }, { 128, 256, 16, 2, 257 } }) {
            const int64_t n_diff = expert_mul_diff(backend.get(), c[0], c[1], c[2], c[3], c[4], rng);
            const std::string name = "expert_mul " + std::to_string(c[0]) + "x" + std::to_string(c[1]) + ", " + std::to_string(c[2]) + " experts, " + std::to_string(c[4]) + " tokens";
            if (n_diff >= 0) {
                check(name.c_str(), (double) n_diff, 0.0); // the number of values that differ
            }
        }

        // the states start empty, as for a new sequence
        runner a { backend.get(), {} }, b { backend.get(), {} };
        a.data["conv"]   = rnd(4*CH, 0.5f);
        a.data["norm"]   = rnd(V*H, 0.3f, 1.0f);
        a.data["conv_s"] = std::vector<float>(3*CH, 0.0f);
        a.data["state"]  = std::vector<float>(D*D*H, 0.0f);
        b.data = a.data;
        double err_out = 0, err_conv = 0, err_state = 0;
        for (int step = 0; step < 40; ++step) {
            a.data["q"] = rnd(D*H, 1.0f); a.data["k"] = rnd(R*D*H, 1.0f); a.data["v"] = rnd(R*V*H, 1.0f);
            a.data["beta"] = rnd(R*H, 0.2f, 0.5f); a.data["decay"] = rnd(H, 0.02f, -0.05f); a.data["gate"] = rnd(V*H, 1.0f);
            for (const char * n : { "q", "k", "v", "beta", "decay", "gate" }) { b.data[n] = a.data[n]; }

            const auto want = a.run([&](ggml_context * ctx, ggml_cgraph * gf, const auto & in) {
                // as in llama_model_nemochonk::graph::build_gdp and llm_build_delta_net_base
                ggml_tensor * qkv = ggml_concat(ctx, ggml_concat(ctx, in("q", { D*H }), in("k", { R*D*H }), 0), in("v", { R*V*H }), 0);
                ggml_tensor * conv_s = in("conv_s", { 3, CH });
                ggml_tensor * conv = ggml_concat(ctx, conv_s, ggml_transpose(ctx, ggml_reshape_2d(ctx, qkv, CH, 1)), 0);
                ggml_tensor * mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, conv, in("conv", { 4, CH })));
                ggml_build_forward_expand(gf, mixed);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_2d(ctx, conv, 3, CH, conv->nb[1], 4), conv_s));
                auto part = [&](int64_t offs, int64_t width, int64_t steps) {
                    return ggml_view_3d(ctx, mixed, width, H, steps, width*4, width*H*4, offs*4);
                };
                auto l2 = [&](ggml_tensor * x) { return ggml_scale(ctx, ggml_rms_norm(ctx, x, 1e-6f/D), 1.0f/sqrtf(D)); };
                ggml_tensor * q = ggml_pad_ext(ctx, l2(part(0, D, 1)), 0, 0, 0, 0, R - 1, 0, 0, 0);
                ggml_tensor * k = l2(part(H*D, D, R));
                ggml_tensor * v = ggml_pad(ctx, part(H*D*(1 + R), V, R), D - V, 0, 0, 0);
                ggml_tensor * g = ggml_pad(ctx, ggml_reshape_3d(ctx, in("decay", { H }), H, 1, 1), 0, R - 1, 0, 0);
                ggml_tensor * state = in("state", { D, D, H });
                ggml_tensor * res = ggml_gated_delta_net_ext(ctx, ggml_reshape_4d(ctx, q, D, H, R, 1), ggml_reshape_4d(ctx, k, D, H, R, 1), ggml_reshape_4d(ctx, v, D, H, R, 1),
                        ggml_reshape_4d(ctx, g, 1, H, R, 1), ggml_reshape_4d(ctx, in("beta", { R*H }), 1, H, R, 1), ggml_reshape_4d(ctx, state, D, D, H, 1), nullptr, nullptr, nullptr, nullptr, false);
                ggml_tensor * out = ggml_view_2d(ctx, res, V, H, D*4, 2*D*H*4);
                ggml_build_forward_expand(gf, out);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, res, D*D*H, D*H*R*4), ggml_reshape_1d(ctx, state, D*D*H)));
                out = ggml_mul(ctx, ggml_cont_1d(ctx, out, V*H), in("gate", { V*H }));
                out = ggml_rms_norm(ctx, ggml_reshape_2d(ctx, out, V, H), eps);
                return ggml_mul(ctx, ggml_reshape_1d(ctx, out, V*H), in("norm", { V*H }));
            }, { "conv_s", "state" });

            const auto got = b.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                return internal_op(ctx, "ggml_internal_gdp_step", V*H, 1, { in("q", { D*H }), in("k", { R*D*H }), in("v", { R*V*H }), in("beta", { R*H }), in("decay", { H }),
                    in("gate", { V*H }), in("conv", { 4, CH }), in("conv_s", { 3*CH }), in("state", { D*D*H }), in("norm", { V*H }) }, eps);
            }, { "conv_s", "state" });

            err_out   = std::max(err_out,   nmse(want, got));
            err_conv  = std::max(err_conv,  nmse(a.data["conv_s"], b.data["conv_s"]));
            err_state = std::max(err_state, nmse(a.data["state"], b.data["state"]));
        }
        check("gdp_step, output, 40 tokens", err_out, 1e-9);
        check("gdp_step, convolution state", err_conv, 0.0);
        check("gdp_step, matrix state", err_state, 1e-10);

        // gdp_prep + gdp_scan for several tokens, the states go through all of them
        {
            runner e { backend.get(), {} }, f { backend.get(), {} };
            e.data["conv"]   = a.data["conv"];
            e.data["conv_s"] = std::vector<float>(3*CH, 0.0f);
            e.data["state"]  = std::vector<float>(D*D*H, 0.0f);
            f.data = e.data;
            for (int64_t T : { 1, 2, 3, 5, 8, 9, 64, 300, 1023 }) {
                e.data["q"] = rnd(D*H*T, 1.0f); e.data["k"] = rnd(R*D*H*T, 1.0f); e.data["v"] = rnd(R*V*H*T, 1.0f);
                e.data["beta"] = rnd(R*H*T, 0.2f, 0.5f); e.data["decay"] = rnd(H*T, 0.02f, -0.05f);
                for (const char * n : { "q", "k", "v", "beta", "decay" }) { f.data[n] = e.data[n]; }

                const auto want = e.run([&](ggml_context * ctx, ggml_cgraph * gf, const auto & in) {
                    ggml_tensor * qkv = ggml_concat(ctx, ggml_concat(ctx, in("q", { D*H, T }), in("k", { R*D*H, T }), 0), in("v", { R*V*H, T }), 0);
                    ggml_tensor * conv_s = in("conv_s", { 3, CH });
                    ggml_tensor * conv = ggml_concat(ctx, conv_s, ggml_cont(ctx, ggml_transpose(ctx, qkv)), 0);
                    ggml_tensor * mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, conv, in("conv", { 4, CH })));
                    ggml_build_forward_expand(gf, mixed);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_2d(ctx, conv, 3, CH, conv->nb[1], T*4), conv_s));
                    auto part = [&](int64_t offs, int64_t width, int64_t steps) {
                        return ggml_view_4d(ctx, mixed, width, H, steps, T, width*4, width*H*4, mixed->nb[1], offs*4);
                    };
                    auto l2 = [&](ggml_tensor * x) { return ggml_scale(ctx, ggml_rms_norm(ctx, x, 1e-6f/D), 1.0f/sqrtf(D)); };
                    ggml_tensor * q = ggml_pad_ext(ctx, l2(part(0, D, 1)), 0, 0, 0, 0, R - 1, 0, 0, 0);
                    ggml_tensor * k = l2(part(H*D, D, R));
                    ggml_tensor * v = ggml_pad(ctx, part(H*D*(1 + R), V, R), D - V, 0, 0, 0);
                    ggml_tensor * g = ggml_pad(ctx, ggml_reshape_3d(ctx, in("decay", { H, T }), H, 1, T), 0, R - 1, 0, 0);
                    ggml_tensor * state = in("state", { D, D, H });
                    ggml_tensor * res = ggml_gated_delta_net_ext(ctx, ggml_reshape_4d(ctx, q, D, H, R*T, 1), ggml_reshape_4d(ctx, k, D, H, R*T, 1), ggml_reshape_4d(ctx, v, D, H, R*T, 1),
                            ggml_reshape_4d(ctx, g, 1, H, R*T, 1), ggml_reshape_4d(ctx, in("beta", { R*H, T }), 1, H, R*T, 1), ggml_reshape_4d(ctx, state, D, D, H, 1), nullptr, nullptr, nullptr, nullptr, false);
                    ggml_tensor * out = ggml_view_3d(ctx, res, V, H, T, D*4, R*D*H*4, 2*D*H*4);
                    ggml_build_forward_expand(gf, out);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, res, D*D*H, D*H*R*T*4), ggml_reshape_1d(ctx, state, D*D*H)));
                    return ggml_cont_2d(ctx, out, V*H, T);
                }, { "conv_s", "state" });

                const auto got = f.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                    ggml_tensor * q = in("q", { D*H, T }), * k = in("k", { R*D*H, T }), * v = in("v", { R*V*H, T }), * conv_s = in("conv_s", { 3*CH });
                    ggml_tensor * args[] = { q, k, v, in("conv", { 4, CH }), conv_s };
                    ggml_tensor * mixed = ggml_custom_4d(ctx, GGML_TYPE_F32, CH/H, T, H, 1, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_gdp_prep"));
                    return internal_op(ctx, "ggml_internal_gdp_scan", V*H, T, { mixed, in("beta", { R*H, T }), in("decay", { H, T }), in("state", { D*D*H }), q, k, v, conv_s }, eps);
                }, { "conv_s", "state" });

                const std::string name = "gdp_scan, " + std::to_string(T) + " tokens, ";
                check((name + "output").c_str(),            nmse(want, got), 1e-9);
                check((name + "convolution state").c_str(), nmse(e.data["conv_s"], f.data["conv_s"]), 0.0);
                check((name + "matrix state").c_str(),      nmse(e.data["state"], f.data["state"]), 1e-10);
            }
        }

        for (int64_t n_tokens : { 1, 2, 33 }) {
            const int64_t n_embd = 3072;
            runner c { backend.get(), {} };
            c.data["s"] = rnd(3*n_embd*n_tokens, 2.0f); c.data["w"] = rnd(3, 0.5f); c.data["n"] = rnd(n_embd, 0.3f, 1.0f); c.data["m"] = rnd(9, 0.5f); c.data["u"] = rnd(n_embd*n_tokens, 1.0f);
            const auto r0 = c.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                ggml_tensor * x = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, in("w", { 3 }), in("s", { 3, n_embd*n_tokens })), n_embd, n_tokens);
                return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), in("n", { n_embd }));
            }, {});
            const auto r1 = c.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                return internal_op(ctx, "ggml_internal_hc_read", n_embd, n_tokens, { in("s", { 3, n_embd*n_tokens }), in("w", { 3 }), in("n", { n_embd }) }, eps);
            }, {});
            check(("hc_read, tokens " + std::to_string(n_tokens)).c_str(), nmse(r0, r1), 1e-12);
            const auto w0 = c.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                return ggml_add(ctx, ggml_mul_mat(ctx, in("m", { 3, 3 }), in("s", { 3, n_embd*n_tokens })),
                    ggml_mul_mat(ctx, ggml_reshape_2d(ctx, in("w", { 3 }), 1, 3), ggml_reshape_2d(ctx, in("u", { n_embd*n_tokens }), 1, n_embd*n_tokens)));
            }, {});
            const auto w1 = c.run([&](ggml_context * ctx, ggml_cgraph *, const auto & in) {
                return internal_op(ctx, "ggml_internal_hc_write", 3, n_embd*n_tokens, { in("s", { 3, n_embd*n_tokens }), in("m", { 3, 3 }), in("w", { 3 }), in("u", { n_embd*n_tokens }) }, eps);
            }, {});
            check(("hc_write, tokens " + std::to_string(n_tokens)).c_str(), nmse(w0, w1), 1e-12);
        }
    }
    printf("%d of %d failed\n", n_fail, n_test);
    return n_fail != 0;
}
