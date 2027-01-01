// Neptune: test of the rollback of the recurrent state, as speculative decoding uses it, on the real model.
// Reads a prompt, then the rest of the text in random batches of 1 or 2 tokens. After 2 tokens it takes the last one back at random and reads it again.
// Writes the logits after each token that stays. Runs with the same seed can be compared token by token, a run with "0" only has batches of one token.
// usage: rollback <out> <prompt tokens> <n tokens> <pairs: 0|1, 2: nothing else> <text file> -- <llama-server arguments>
//        rollback cmp <a> <b>
#include "common.h"
#include "arg.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

static int compare(const char * fa, const char * fb) {
    FILE * a = fopen(fa, "rb"); FILE * b = fopen(fb, "rb");
    int32_t n = 0, n2 = 0;
    if (!a || !b || fread(&n, 4, 1, a) != 1 || fread(&n2, 4, 1, b) != 1 || n != n2) { fprintf(stderr, "bad files\n"); return 1; }
    std::vector<float> x(n), y(n);
    double kl_sum = 0, kl_max = 0, dmax = 0; int cnt = 0, same = 0, bits = 0;
    int32_t pa = -1, pb = -1;
    auto next = [&](FILE * f, int32_t & p, std::vector<float> & v) { return fread(&p, 4, 1, f) == 1 && fread(v.data(), 4, n, f) == (size_t) n; };
    bool ok = next(a, pa, x) && next(b, pb, y);
    for (; ok; ok = next(a, pa, x) && next(b, pb, y)) {
        // only the tokens that both runs have
        while (ok && pa != pb) { ok = pa < pb ? next(a, pa, x) : next(b, pb, y); }
        if (!ok) { break; }
        bits += memcmp(x.data(), y.data(), 4*(size_t) n) == 0;
        const int ix = std::max_element(x.begin(), x.end()) - x.begin(), iy = std::max_element(y.begin(), y.end()) - y.begin();
        double sx = 0, sy = 0, kl = 0;
        for (int i = 0; i < n; ++i) { sx += exp((double) x[i] - x[ix]); sy += exp((double) y[i] - y[iy]); }
        for (int i = 0; i < n; ++i) {
            const double lx = (double) x[i] - x[ix] - log(sx), ly = (double) y[i] - y[iy] - log(sy);
            kl += exp(lx)*(lx - ly); dmax = std::max(dmax, std::fabs((double) x[i] - y[i]));
        }
        kl_sum += kl; kl_max = std::max(kl_max, kl); same += ix == iy; cnt++;
    }
    printf("%d tokens: mean KL %.2e, max KL %.2e, same first choice %d, largest logit difference %.3f, same bits %d\n", cnt, kl_sum/cnt, kl_max, same, dmax, bits);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 4 && !strcmp(argv[1], "cmp")) { return compare(argv[2], argv[3]); }
    const int n_prompt = atoi(argv[2]), n = atoi(argv[3]); const bool pairs = atoi(argv[4]) != 0, only = atoi(argv[4]) == 2;
    std::ifstream in(argv[5]); std::stringstream ss; ss << in.rdbuf();
    std::vector<char *> args = { argv[0] };
    for (int i = 7; i < argc; ++i) { args.push_back(argv[i]); }
    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_SERVER)) { return 1; }
    common_init();
    llama_backend_init(); llama_numa_init(params.numa);
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context(); const llama_model * model = init->model();
    if (ctx == nullptr) { return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> t = common_tokenize(ctx, ss.str(), true);
    fprintf(stderr, "n_rs_seq %u, %zu tokens\n", llama_n_rs_seq(ctx), t.size());
    FILE * f = fopen(argv[1], "wb"); const int32_t nv = n_vocab; fwrite(&nv, 4, 1, f);

    llama_batch batch = llama_batch_init(params.n_batch, 0, 1);
    auto run = [&](int pos, int cnt) {
        batch.n_tokens = cnt;
        for (int i = 0; i < cnt; ++i) { batch.token[i] = t[pos + i]; batch.pos[i] = pos + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = cnt <= 2 || i == cnt - 1; }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at %d\n", pos); exit(1); }
    };
    auto save = [&](int i, int32_t at) { fwrite(&at, 4, 1, f); fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, f); };
    const int64_t t_prompt = ggml_time_us();
    for (int pos = 0; pos < n_prompt; pos += params.n_batch) { run(pos, std::min(params.n_batch, n_prompt - pos)); }
    llama_synchronize(ctx);
    printf("prompt: %.0f tokens/s\n", n_prompt*1e6/(ggml_time_us() - t_prompt));
    std::mt19937 rng(7);
    int n_two = 0, n_back = 0; int64_t us = 0; int n_runs = 0;
    for (int pos = n_prompt, end = n_prompt + n; pos < end;) {
        const int cnt = pairs && pos + 1 < end && (only || rng() % 4 != 0) ? 2 : 1;
        // a wrong second token that is taken back
        const bool back = !only && cnt == 2 && rng() % 3 == 0;
        const llama_token keep = t[pos + cnt - 1];
        if (back) { t[pos + 1] = (llama_token) (1000 + rng() % 5000); }
        const int64_t t0 = ggml_time_us();
        run(pos, cnt); save(0, pos);
        if (pos > n_prompt + n/2) { us += ggml_time_us() - t0; n_runs++; }
        if (back) {
            t[pos + 1] = keep; n_back++;
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + 1, -1)) { fprintf(stderr, "cannot roll back at %d\n", pos); return 1; }
            pos += 1;
        } else {
            if (cnt == 2) { save(1, pos + 1); }
            pos += cnt;
        }
        n_two += cnt == 2;
        // now and then a longer batch, which starts from a memory with pending tokens
        if (!only && pos/100 != (pos - 2)/100 && pos + 12 < end) { run(pos, 12); save(11, pos + 11); pos += 12; }
    }
    fclose(f);
    printf("%d batches of two tokens, %d rolled back, mean %.2f ms per batch\n", n_two, n_back, us/1000.0/std::max(1, n_runs));
    llama_batch_free(batch);
    return 0;
}
