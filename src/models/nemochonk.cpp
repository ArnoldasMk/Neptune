#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    const auto nf = nextn_flags(ml);
    // LLAMA_MTP_SHARE_EMBD=1: a file with the MTP head alone uses the embedding and the output matrix of the target model, which must be
    // the same as its own. They are the largest part of the file.
    const char * env_share = getenv("LLAMA_MTP_SHARE_EMBD");
    const int embd_flags = nf.trunk && env_share != nullptr && atoi(env_share) != 0 ? TENSOR_SKIP | TENSOR_NOT_REQUIRED : 0;
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, embd_flags);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, embd_flags);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    ggml_tensor * output = model.output;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_embd != nullptr && "the MTP head needs the output matrix of its target model");
        output = llama_get_model(cparams.ctx_embd)->output;
        GGML_ASSERT(output != nullptr && output->ne[0] == n_embd && output->ne[1] == (int64_t) model.vocab.n_tokens());
    }
    res->t_logits = build_lora_mm(output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    // LLAMA_NEMOCHONK_EARLY_ROUTE=0 keeps the experts behind the mixer
    const char * env_route = getenv("LLAMA_NEMOCHONK_EARLY_ROUTE");
    const bool early_route = env_route == nullptr || atoi(env_route) != 0;

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        if (ggml_tensor * res = build_hc_read(streams, weights, norm)) {
            return res;
        }
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        if (ggml_tensor * res = build_hc_write(streams, mix, weights, update)) {
            streams = res;
            return;
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    build_mask_dev(inp);

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        auto mixer = [&] {
            cur = hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il);
            write(l.hc_attn_mix, l.hc_attn_write, cur);
        };
        if (shortcut && early_route) {
            // the routed experts do not read the mixer: route first, so that the host computes its experts while the device runs the mixer
            ggml_tensor * shared = nullptr;
            moe_overlap = [&] {
                mixer();
                shared = build_shared(read(l.hc_ffn_read, l.ffn_norm, il), il);
                ggml_build_forward_expand(gf, shared);
            };
            auto * routed = build_routed(shortcut, il);
            moe_overlap = nullptr;
            write(l.hc_ffn_mix, l.hc_ffn_write, ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, routed)));
            cb(streams, "l_out", il);
            continue;
        }
        mixer();
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, build_routed(shortcut, il), il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    ggml_tensor * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_embd != nullptr && "the MTP head needs the embedding of its target model");
        tok_embd = llama_get_model(cparams.ctx_embd)->tok_embd;
        GGML_ASSERT(tok_embd != nullptr && tok_embd->ne[0] == n_embd);
    }
    auto * e = ubatch.token ? ggml_get_rows(ctx0, tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    build_mask_dev(inp);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, build_routed(routed, il), il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

// For one sequence the causal mask of a ubatch is one number per cell: the index of the first token of the ubatch that sees the cell,
// -1 for the cells of earlier tokens and INT32_MAX for the cells that no token sees.
class llm_graph_input_cell_order : public llm_graph_input_i {
public:
    llm_graph_input_cell_order(const llama_kv_cache_context * mctx, int64_t n_kv, int64_t n_tokens) : mctx(mctx), n_kv(n_kv), n_tokens(n_tokens) {
        ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        row  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, 1, 1, 1);
        idxs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_tokens);
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (!buf) {
            buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        }
        // the last token sees all cells of the sequence
        llama_ubatch last = *ubatch;
        const uint32_t i = ubatch->n_tokens - 1;
        last.n_tokens = last.n_seq_tokens = last.n_seqs = 1;
        last.pos      += i;
        last.n_seq_id += i;
        last.seq_id   += i;
        llm_attn_mask mask;
        mask.raw  = row;
        mask.n_kv = n_kv;
        mctx->set_input_attn_mask(mask, &last, true);
        mctx->set_input_k_idxs(idxs, ubatch);

        std::vector<int32_t> first(n_kv);
        const ggml_fp16_t * r = (const ggml_fp16_t *) row->data;
        for (int64_t j = 0; j < n_kv; ++j) {
            first[j] = r[j] == 0 ? -1 : INT32_MAX;
        }
        const int64_t * cells = (const int64_t *) idxs->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            GGML_ASSERT(cells[t] >= 0 && cells[t] < n_kv && first[cells[t]] == -1);
            first[cells[t]] = (int32_t) t;
        }
        ggml_backend_tensor_set(order, first.data(), 0, ggml_nbytes(order));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return (int64_t) mctx->get_n_kv() == n_kv && params.ubatch.n_tokens == n_tokens && params.ubatch.n_seqs_unq == 1;
    }

    ggml_tensor * order = nullptr; // I32 [n_kv]

private:
    const llama_kv_cache_context * mctx;
    const int64_t n_kv;
    const int64_t n_tokens;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * row;
    ggml_tensor * idxs;
};

// For a conversation without gaps the cell of the first token is enough: each token sees the cells up to its own
class llm_graph_input_first_cell : public llm_graph_input_i {
public:
    llm_graph_input_first_cell(const llama_kv_cache_context * mctx, int64_t n_kv, int64_t n_tokens) : mctx(mctx), n_kv(n_kv), n_tokens(n_tokens) {
        ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        idxs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_tokens);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    }

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_k_idxs(idxs, ubatch);
        const int64_t * cells = (const int64_t *) idxs->data;
        for (int64_t t = 1; t < n_tokens; ++t) {
            GGML_ASSERT(cells[t] == cells[0] + t);
        }
        const int32_t first = (int32_t) cells[0];
        ggml_backend_tensor_set(cell, &first, 0, sizeof(first));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return (int64_t) mctx->get_n_kv() == n_kv && params.ubatch.n_tokens == n_tokens && params.ubatch.n_seqs_unq == 1 && mctx->is_prefix();
    }

    ggml_tensor * cell = nullptr; // I32 [1]

private:
    const llama_kv_cache_context * mctx;
    const int64_t n_kv;
    const int64_t n_tokens;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * idxs;
};

// LLAMA_NEMOCHONK_ATTN_CHUNK=N: large ubatches read the cache in chunks of N tokens. The scores of all tokens and cells are the largest
// tensor of the graph. Each token reads only the cells that the indexer selects, not the whole cache.
void llama_model_nemochonk::graph::build_mask_dev(llm_graph_input_mem_hybrid * inp) {
    static const char * env = getenv("LLAMA_NEMOCHONK_ATTN_CHUNK");
    attn_chunk = env != nullptr ? atoll(env) : 0;
    // a second number is for the ubatches that hold the experts of the whole graph in the compute buffer
    static const char * env_routed = env != nullptr ? strchr(env, ',') : nullptr;
    if (env_routed != nullptr && moe_cache != nullptr && moe_cache->routes(n_tokens)) {
        attn_chunk = atoll(env_routed + 1);
    }
    const auto * mctx_attn = inp->mctx->get_attn();
    // the scores (F32) and the mask (F16)
    size_attn = (size_t) 6*n_tokens*mctx_attn->get_n_kv();
    // a graph without a memory state (reserve) gets the general form
    const bool prefix = attn_chunk > 0 && ubatch.n_seqs_unq == 1 && !ubatch.is_pos_2d() && cparams.causal_attn && !hparams.use_alibi && mctx_attn->is_prefix();
    if (attn_chunk <= 0 || (n_tokens <= attn_chunk && (!prefix || n_tokens > 8)) || !cparams.flash_attn || !loras->empty() || inp->get_attn()->self_attn_mask.rows != nullptr ||
            inp->get_attn()->self_attn_mask.raw->type != GGML_TYPE_F16 || inp->mctx->get_attn()->get_n_kv() <= 4*hparams.indexer_top_k) {
        return;
    }
    // the memory of an MTP context has only the layer of the head
    const bool draft = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    for (int il = draft ? n_layer : 0; il < (draft ? n_layer + 1 : n_layer); ++il) {
        if (!hparams.is_recr(il)) {
            const auto * mctx = inp->mctx->get_attn();
            if (mctx->get_k(ctx0, il)->ne[3] != 1 || mctx->get_k_scale(il) != nullptr || mctx->get_v_scale(il) != nullptr) {
                return;
            }
        }
    }
    size_attn = (size_t) 6*std::min(n_tokens, attn_chunk)*mctx_attn->get_n_kv();
    if (prefix) {
        auto first = std::make_unique<llm_graph_input_first_cell>(mctx_attn, mctx_attn->get_n_kv(), n_tokens);
        first->cell = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(first->cell);
        cb(first->cell, "first_cell", -1);
        cell_order = first->cell;
        if (build_cell_mask(0, 1) != nullptr) {
            res->add_input(std::move(first));
            return;
        }
        cell_order = nullptr;
    }

    // a mask of all tokens and cells takes 256 KiB per token: make the rows of each chunk on the device
    if (ubatch.n_seqs_unq == 1 && !ubatch.is_pos_2d() && cparams.causal_attn && !hparams.use_alibi) {
        const auto * mctx = inp->mctx->get_attn();
        auto order = std::make_unique<llm_graph_input_cell_order>(mctx, mctx->get_n_kv(), n_tokens);
        order->order = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, mctx->get_n_kv());
        ggml_set_input(order->order);
        cb(order->order, "cell_order", -1);
        cell_order = order->order;
        if (build_cell_mask(0, 1) != nullptr) {
            res->add_input(std::move(order));
            return;
        }
        cell_order = nullptr;
    }

    // the scheduler copies each view of an input to the device, so take the views of one copy
    // at the start of the graph, where no other large tensor is in use
    mask_dev = ggml_cont(ctx0, inp->get_attn()->self_attn_mask.raw);
    cb(mask_dev, "attn_mask_dev", -1);
    ggml_build_forward_expand(gf, mask_dev);
}

// rows [t0, t0 + n) of the mask, nullptr if the device cannot make them
ggml_tensor * llama_model_nemochonk::graph::build_cell_mask(int64_t t0, int64_t n) const {
    ggml_tensor * w = model.output != nullptr ? model.output : cparams.ctx_embd != nullptr ? llama_get_model(cparams.ctx_embd)->output : nullptr;
    if (w == nullptr || w->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
    // the weight keeps the op on its device
    ggml_tensor * args[] = { cell_order, w };
    const int64_t n_kv = static_cast<const llama_memory_hybrid_context *>(mctx)->get_attn()->get_n_kv();
    ggml_tensor * mask = ggml_custom_4d(ctx0, GGML_TYPE_F16, n_kv, n, 1, 1, args, 2, nullptr, 1, const_cast<char *>("ggml_internal_cell_mask"));
    mask->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) t0;
    return dev != nullptr && ggml_backend_dev_supports_op(dev, mask) ? mask : nullptr;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    const float kq_scale = 1.0f/sqrtf(n_embd_head_k);

    auto * attn = inp->get_attn();
    if (mask_dev != nullptr || cell_order != nullptr) {
        // the tokens in chunks, see build_mask_dev
        const auto * mctx_attn = inp->mctx->get_attn();
        const auto * mctx_idx  = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
        // as in build_attn
        if (attn->self_k_rot[il]) {
            q = llama_mul_mat_hadamard(ctx0, q, attn->self_k_rot[il]);
            k = llama_mul_mat_hadamard(ctx0, k, attn->self_k_rot[il]);
        }
        if (attn->self_v_rot[il]) {
            v = llama_mul_mat_hadamard(ctx0, v, attn->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, mctx_attn->cpy_k(ctx0, k, attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_attn->cpy_v(ctx0, v, attn->get_v_idxs(), il));
        const auto idx = build_indexer_query(inp, x, il);
        auto * keys = mctx_idx->get_k(ctx0, il);
        ggml_tensor * out = nullptr;
        for (int64_t i = 0; i < n_tokens; i += attn_chunk) {
            const int64_t n = std::min(attn_chunk, n_tokens - i);
            auto rows_of = [&](ggml_tensor * t, int dim) {
                return dim == 1 ? ggml_view_2d(ctx0, t, t->ne[0], n, t->nb[1], i*t->nb[1]) : ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], i*t->nb[2]);
            };
            auto * scores = ggml_lightning_indexer(ctx0, rows_of(idx.first, 2), keys, rows_of(idx.second, 1), cell_order ? build_cell_mask(i, n) : rows_of(mask_dev, 1));
            cb(scores, "indexer_score", il);
            auto * top_k = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
            if (n <= 8) {
                ggml_top_k_set_ordered(top_k);
            }
            cb(top_k, "indexer_top_k", il);
            auto * rows  = build_rows_in_cell_order(ctx0, top_k, n);
            // the score of a masked cell is -INF: 0 for the others
            auto * sel   = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, scores, 1, scores->ne[0], n), rows);
            sel = ggml_log(ctx0, ggml_step(ctx0, ggml_scale_bias(ctx0, sel, 1.0f, 1e30f)));
            sel = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel, hparams.indexer_top_k, 1, 1, n), GGML_TYPE_F16);
            auto * cur = build_attn_mha(rows_of(q, 2), mctx_attn->get_k(ctx0, il), mctx_attn->get_v(ctx0, il), sel, rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
            // one chunk after the other, so that they use the same memory
            ggml_build_forward_expand(gf, cur);
            out = out == nullptr ? cur : ggml_concat(ctx0, out, cur, 1);
            ggml_build_forward_expand(gf, out);
        }
        cb(out, "kqv_out", il);
        if (attn->self_v_rot[il]) {
            out = llama_mul_mat_hadamard(ctx0, out, attn->self_v_rot[il]);
        }
        return build_lora_mm(l.wo, out);
    }

    auto * top_k = build_indexer_top_k(inp, x, il);
    return build_attn(attn, l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il, nullptr, top_k);
}

ggml_tensor * llama_model_nemochonk::graph::build_routed(ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    return build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_shared(ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    return build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * latent, int il) {
    return ggml_add(ctx0, build_shared(x, il), build_lora_mm(model.layers[il].ffn_latent_up, latent));
}

// stores the keys of the indexer, and gives the queries [dim, heads, tokens] and the weights of the heads [heads, tokens]
std::pair<ggml_tensor *, ggml_tensor *> llama_model_nemochonk::graph::build_indexer_query(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, inp->get_attn()->get_k_idxs(), il));

    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, n_tokens);
    return { q, ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads))) };
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_top_k(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto [q, weights] = build_indexer_query(inp, x, il);
    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    q       = ggml_reshape_4d(ctx0, q, dim, heads, tokens, streams);
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    if (tokens*streams <= 4) {
        // build_attn reads the cells of a few tokens in ascending order
        static const bool ordered = getenv("LLAMA_TOP_K_SORT") == nullptr;
        if (ordered) {
            ggml_top_k_set_ordered(indices);
        }
    }
    cb(indices, "indexer_top_k", il);
    return indices;
}

// ops of the device that replace a chain of small nodes (see ggml_internal_op). nullptr if the device of w does not have it
// LLAMA_NEMOCHONK_FUSED=0 keeps the chains
ggml_tensor * llama_model_nemochonk::graph::build_fused(const char * id, int64_t ne0, int64_t ne1, ggml_tensor ** args, int n_args, const ggml_tensor * w, int64_t ne2) const {
    static const char * env = getenv("LLAMA_NEMOCHONK_FUSED");
    if ((env != nullptr && atoi(env) == 0) || w->buffer == nullptr || !loras->empty()) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
    if (dev == nullptr) {
        return nullptr;
    }
    GGML_ASSERT(n_args <= GGML_MAX_SRC);
    // ggml_custom_4d leaves the last source free
    ggml_tensor * res = ggml_custom_4d(ctx0, GGML_TYPE_F32, ne0, ne1, ne2, 1, args, std::min(n_args, GGML_MAX_SRC - 1), nullptr, 1, const_cast<char *>(id));
    if (n_args == GGML_MAX_SRC) {
        res->src[GGML_MAX_SRC - 1] = args[GGML_MAX_SRC - 1];
    }
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &hparams.f_norm_rms_eps, sizeof(float));
    return ggml_backend_dev_supports_op(dev, res) ? res : nullptr;
}

ggml_tensor * llama_model_nemochonk::graph::build_hc_read(ggml_tensor * streams, ggml_tensor * weights, ggml_tensor * norm) const {
    ggml_tensor * args[] = { streams, weights, norm };
    return build_fused("ggml_internal_hc_read", n_embd, n_tokens, args, 3, norm);
}

ggml_tensor * llama_model_nemochonk::graph::build_hc_write(ggml_tensor * streams, ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) const {
    ggml_tensor * args[] = { streams, mix, weights, update };
    return build_fused("ggml_internal_hc_write", streams->ne[0], streams->ne[1], args, 4, mix);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // one sequence with the only cell: the states are updated in place
    bool in_place = s == 1 && inp->mctx->get_size() == 1 && inp->mctx->get_n_rs() == 1 && inp->mctx->get_rs_z() < 0 &&
            d == 128 && v == 64 && r == 3 && hparams.ssm_decay_min == 0.0f;

    // a memory that can roll back: the kept tokens of the last ubatch are applied first (see TAG_RECURRENT_REPLAY)
    // LLAMA_NEMOCHONK_PAIR=0 keeps the separate nodes
    static const char * env_pair = getenv("LLAMA_NEMOCHONK_PAIR");
    const bool pair = in_place && cparams.rs_replay && (t <= 2 || t > (int64_t) cparams.n_rs_seq + 1) && (env_pair == nullptr || atoi(env_pair) != 0);
    ggml_tensor * pend[6] = {};
    if (pair) {
        auto * hist = inp->mctx->get_r_l(il);
        pend[0] = ggml_reshape_2d(ctx0, hist, channels, ggml_nelements(hist)/channels);
        pend[1] = ggml_view_1d(ctx0, inp->mctx->get_s_l(il), hparams.n_embd_s(), 0);
        pend[2] = inp->mctx->get_spk_l(il);
        pend[3] = inp->mctx->get_spv_l(il);
        pend[4] = inp->mctx->get_spgb_l(il);
        pend[5] = inp->rep_n;
    }
    if (pair && t <= 2) {
        auto * g = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b)), l.ssm_a);
        ggml_tensor * args[] = {
            pend[0], pend[1], pend[2], pend[3], pend[4], pend[5],
            build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), build_lora_mm(l.wv, x), ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x)), g,
            ggml_silu(ctx0, build_lora_mm(l.wg, x)), l.ssm_conv1d, l.ssm_norm,
        };
        if (ggml_tensor * out = build_fused("ggml_internal_gdp_pair", v*h, t, args, 14, l.ssm_norm)) {
            cb(out, "gdp_pair", il);
            // no node reads these inputs
            ggml_build_forward_expand(gf, inp->s_copy);
            ggml_build_forward_expand(gf, inp->rep_cols);
            return build_lora_mm(l.wo, out);
        }
    }
    in_place = in_place && (cparams.n_rs_seq == 0 || (pair && t > 2));
    if (in_place && t == 1) {
        auto * g = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b)), l.ssm_a);
        ggml_tensor * args[] = {
            build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), build_lora_mm(l.wv, x), ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x)), g,
            ggml_silu(ctx0, build_lora_mm(l.wg, x)), l.ssm_conv1d,
            ggml_view_1d(ctx0, inp->mctx->get_r_l(il), hparams.n_embd_r(), 0), ggml_view_1d(ctx0, inp->mctx->get_s_l(il), hparams.n_embd_s(), 0), l.ssm_norm,
        };
        if (ggml_tensor * out = build_fused("ggml_internal_gdp_step", v*h, 1, args, 10, l.ssm_norm)) {
            cb(out, "gdp_step", il);
            // no node reads the index of the cell
            ggml_build_forward_expand(gf, inp->s_copy);
            return build_lora_mm(l.wo, out);
        }
    }

    auto * wq = build_lora_mm(l.wq, x);
    auto * wk = build_lora_mm(l.wk, x);
    auto * wv = build_lora_mm(l.wv, x);
    // LLAMA_NEMOCHONK_SCAN=0 keeps the separate nodes for several tokens
    static const char * env_scan = getenv("LLAMA_NEMOCHONK_SCAN");
    if (in_place && t > 1 && (env_scan == nullptr || atoi(env_scan) != 0)) {
        auto * conv_s = pair ? ggml_view_2d(ctx0, pend[0], channels, 3, pend[0]->nb[1], 0) : ggml_view_1d(ctx0, inp->mctx->get_r_l(il), hparams.n_embd_r(), 0);
        auto * state  = ggml_view_1d(ctx0, inp->mctx->get_s_l(il), hparams.n_embd_s(), 0);
        ggml_tensor * args_prep[] = { wq, wk, wv, l.ssm_conv1d, conv_s };
        ggml_tensor * kept = pair ? build_fused("ggml_internal_gdp_pair", 1, 1, pend, 6, l.ssm_norm) : nullptr;
        ggml_tensor * mixed = pair && kept == nullptr ? nullptr : build_fused("ggml_internal_gdp_prep", d + r*(d + v), t, args_prep, 5, l.ssm_norm, h);
        if (mixed != nullptr) {
            if (kept != nullptr) {
                cb(kept, "gdp_kept", il);
                ggml_build_forward_expand(gf, kept);
                ggml_build_forward_expand(gf, inp->rep_cols);
            }
            auto * g = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b)), l.ssm_a);
            ggml_tensor * args[] = { mixed, ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x)), g, state, wq, wk, wv, conv_s };
            ggml_tensor * out = build_fused("ggml_internal_gdp_scan", v*h, t, args, 8, l.ssm_norm);
            GGML_ASSERT(out != nullptr);
            cb(out, "gdp_scan", il);
            // no node reads the index of the cell
            ggml_build_forward_expand(gf, inp->s_copy);
            out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
            out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, t), hparams.f_norm_rms_eps);
            out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, t), l.ssm_norm);
            return build_lora_mm(l.wo, out);
        }
    }

    auto * qkv = ggml_concat(ctx0, wq, wk, 0);
    qkv = ggml_concat(ctx0, qkv, wv, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
