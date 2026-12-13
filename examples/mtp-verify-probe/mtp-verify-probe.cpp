// Compare a multi-token verify batch against sequential single-token decode of the same tokens.
//   S: prefix (one batch) then K tokens one at a time
//   B: prefix (one batch) then the same K tokens as one batch (logits for all)
//   R: prefix, [t0, junk] as one batch, partial rollback of junk, then t1 alone (speculative reject path)
// Prints per-position logit differences; with --dump-tensors also the first divergent graph tensors.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct cap_t { std::string name; std::vector<int64_t> ne; std::vector<float> v; };
struct cap_state { bool on = false; std::vector<cap_t> caps; };

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (cap_state *) ud;
    if (!st->on) return ask ? false : true;
    if (ask) {
        return t->op != GGML_OP_NONE && t->view_src == nullptr && ggml_nelements(t) < (1 << 22) &&
               (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16);
    }
    cap_t c; c.name = t->name; for (int i = 0; i < 4; i++) c.ne.push_back(t->ne[i]);
    const size_t n = ggml_nelements(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    c.v.resize(n);
    if (t->type == GGML_TYPE_F32) {
        // may be non-contiguous: assume contiguous results for compute nodes
        memcpy(c.v.data(), raw.data(), std::min(raw.size(), n * 4));
    } else {
        for (size_t i = 0; i < n; i++) c.v[i] = ggml_fp16_to_fp32(((const ggml_fp16_t *) raw.data())[i]);
    }
    st->caps.push_back(std::move(c));
    return true;
}

static std::vector<float> logits_of(llama_context * ctx, int idx, int n_vocab) {
    const float * l = llama_get_logits_ith(ctx, idx);
    return std::vector<float>(l, l + n_vocab);
}

static void clear(llama_context * ctx) { llama_memory_clear(llama_get_memory(ctx), true); }

static bool proc(llama_context * ctx, common_batch & b) {
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
}

static void prefill(llama_context * ctx, const std::vector<llama_token> & toks) {
    common_batch b = common_batch_get_one(ctx, toks);
    if (!proc(ctx, b)) { LOG_ERR("prefill failed\n"); exit(1); }
}

static void report(const char * tag, const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0; int ia = 0, ib = 0;
    for (size_t i = 0; i < a.size(); i++) {
        mx = std::max(mx, (double) std::fabs(a[i] - b[i]));
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }
    float s2 = -1e30f; for (size_t i = 0; i < a.size(); i++) if ((int) i != ia && a[i] > s2) s2 = a[i];
    LOG("%-28s max|dlogit| = %.5g  argmax %d vs %d %s  (top1-top2 gap %.4f)\n", tag, mx, ia, ib, ia == ib ? "same" : "DIFFERENT", a[ia] - s2);
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    // extra args: --probe-k N (verify batch size, default 2), --dump-tensors
    int K = 2; bool dump = false; std::string probe_prompt;
    std::vector<char *> av;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--probe-k") && i + 1 < argc) { K = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--dump-tensors")) { dump = true; }
        else if (!strcmp(argv[i], "--probe-prompt") && i + 1 < argc) { probe_prompt = argv[++i]; }
        else av.push_back(argv[i]);
    }
    if (!common_params_parse((int) av.size(), av.data(), params, LLAMA_EXAMPLE_SERVER)) return 1;
    cap_state st;
    params.cb_eval = cb_eval; params.cb_eval_user_data = &st;
    params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model(); auto * ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> all = common_tokenize(ctx, probe_prompt, llama_vocab_get_add_bos(vocab), true);
    if ((int) all.size() < K + 4) { LOG_ERR("prompt too short (%zu tokens)\n", all.size()); return 1; }
    std::vector<llama_token> prefix(all.begin(), all.end() - K), tail(all.end() - K, all.end());
    LOG("prefix %zu tokens, verify batch K=%d, n_rs_seq=%u\n", prefix.size(), K, llama_n_rs_seq(ctx));


    // one prefill, snapshot of the sequence state: every scenario restarts from the SAME bits
    std::vector<uint8_t> snap;
    clear(ctx); prefill(ctx, prefix);
    snap.resize(llama_state_seq_get_size(ctx, 0));
    snap.resize(llama_state_seq_get_data(ctx, snap.data(), snap.size(), 0));
    auto reset_state = [&]() { clear(ctx); if (!llama_state_seq_set_data(ctx, snap.data(), snap.size(), 0)) { LOG_ERR("state restore failed\n"); exit(1); } };
    if (dump) {
        auto cmp_runs = [&](const char * tag, const std::vector<cap_t> & a, const std::vector<cap_t> & b) {
            int shown = 0; size_t nd = 0;
            if (a.size() != b.size()) LOG("%s: capture counts differ %zu vs %zu\n", tag, a.size(), b.size());
            for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
                if (a[i].v.size() != b[i].v.size()) continue;
                double w = 0; for (size_t k = 0; k < a[i].v.size(); k++) w = std::max(w, (double) std::fabs(a[i].v[k] - b[i].v[k]));
                if (w > 0) { nd++; if (shown < 12) { LOG("  %s #%zu %-26s max|d|=%.4g\n", tag, i, a[i].name.c_str(), w); shown++; } }
            }
            LOG("%s: %zu of %zu tensors differ between two identical runs\n", tag, nd, a.size());
        };
        std::vector<cap_t> p1, p2, s1, s2;
        for (int r = 0; r < 2; r++) {
            clear(ctx);
            common_batch pb = common_batch_get_one(ctx, prefix);
            st.on = true; st.caps.clear(); if (!proc(ctx, pb)) return 1; st.on = false;
            (r == 0 ? p1 : p2) = st.caps;
            reset_state();
            common_batch b = common_batch_get_one(ctx, std::vector<llama_token>{tail[0]});
            st.on = true; st.caps.clear(); if (!proc(ctx, b)) return 1; st.on = false;
            (r == 0 ? s1 : s2) = st.caps;
        }
        cmp_runs("PREFILL rerun", p1, p2);
        cmp_runs("DECODE1 rerun", s1, s2);
    }
    // S
    std::vector<std::vector<float>> S, B;
    std::vector<std::vector<cap_t>> capS(K), capB(1);
    reset_state();
    for (int j = 0; j < K; j++) {
        common_batch b = common_batch_get_one(ctx, std::vector<llama_token>{tail[j]});
        st.on = dump; st.caps.clear();
        if (!proc(ctx, b)) return 1;
        st.on = false; capS[j] = st.caps;
        S.push_back(logits_of(ctx, 0, n_vocab));
    }
    // B
    {
        reset_state();
        common_batch b = common_batch_get_one(ctx, tail);
        for (int j = 0; j < K; j++) b.set_output(j, true);
        st.on = dump; st.caps.clear();
        if (!proc(ctx, b)) return 1;
        st.on = false; capB[0] = st.caps;
        for (int j = 0; j < K; j++) B.push_back(logits_of(ctx, j, n_vocab));
    }
    for (int j = 0; j < K; j++) { char t[64]; snprintf(t, sizeof t, "S vs B pos %d", j); report(t, S[j], B[j]); }
    // S again (determinism of single-token path)
    {
        reset_state();
        for (int j = 0; j < K; j++) {
            common_batch b = common_batch_get_one(ctx, std::vector<llama_token>{tail[j]});
            if (!proc(ctx, b)) return 1;
            auto l = logits_of(ctx, 0, n_vocab);
            char t[64]; snprintf(t, sizeof t, "S vs S(rerun) pos %d", j); report(t, S[j], l);
        }
    }
    // B again (determinism of batch path)
    {
        reset_state();
        common_batch b = common_batch_get_one(ctx, tail);
        for (int j = 0; j < K; j++) b.set_output(j, true);
        if (!proc(ctx, b)) return 1;
        for (int j = 0; j < K; j++) { char t[64]; snprintf(t, sizeof t, "B vs B(rerun) pos %d", j); report(t, B[j], logits_of(ctx, j, n_vocab)); }
    }
    // R: batch [tail0, junk...] then reject the junk, then decode tail[1] alone; compare to S[1]
    if (K >= 2) {
        reset_state();
        std::vector<llama_token> bt = tail; bt[1] = (tail[1] + 12345) % n_vocab;
        common_batch b = common_batch_get_one(ctx, std::vector<llama_token>(bt.begin(), bt.begin() + std::min<int>(K, 2)));
        for (int j = 0; j < 2; j++) b.set_output(j, true);
        if (!proc(ctx, b)) return 1;
        const llama_pos p0 = (llama_pos) prefix.size() + 1;
        bool ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, p0, -1);
        LOG("rollback seq_rm(pos>=%d) ok=%d\n", p0, (int) ok);
        common_batch b2 = common_batch_get_one(ctx, std::vector<llama_token>{tail[1]});
        if (!proc(ctx, b2)) return 1;
        report("S[1] vs R(after rollback)", S[1], logits_of(ctx, 0, n_vocab));
        // and the first-position logits of the junk batch vs S[0]
    }

    if (dump) {
        // match by name; token dim = the dim where B has K and S has 1
        std::map<std::string, std::vector<const cap_t *>> mapS[8];
        for (int j = 0; j < K; j++) for (auto & c : capS[j]) mapS[j][c.name].push_back(&c);
        std::map<std::string, int> seen;
        int shown = 0;
        for (auto & cb : capB[0]) {
            int occ = seen[cb.name]++;
            auto it = mapS[0].find(cb.name);
            if (it == mapS[0].end() || (int) it->second.size() <= occ) continue;
            const cap_t * s0 = it->second[occ];
            int td = -1;
            for (int d = 0; d < 4; d++) if (cb.ne[d] != s0->ne[d]) { if (cb.ne[d] == K && s0->ne[d] == 1 && td < 0) td = d; else td = -2; }
            if (td < 0 && td != -1) continue;
            double worst = 0, sc = 0;
            for (int j = 0; j < K; j++) {
                auto it2 = mapS[j].find(cb.name); if (it2 == mapS[j].end() || (int) it2->second.size() <= occ) continue;
                const cap_t * sj = it2->second[occ];
                if (td == -1) { if (j > 0) continue; for (size_t i = 0; i < cb.v.size(); i++) { worst = std::max(worst, (double) std::fabs(cb.v[i] - sj->v[i])); sc = std::max(sc, (double) std::fabs(sj->v[i])); } continue; }
                int64_t inner = 1, outer = 1;
                for (int d = 0; d < td; d++) inner *= cb.ne[d];
                for (int d = td + 1; d < 4; d++) outer *= cb.ne[d];
                for (int64_t o = 0; o < outer; o++) for (int64_t i = 0; i < inner; i++) {
                    float bv = cb.v[(o * K + j) * inner + i], sv = sj->v[o * inner + i];
                    worst = std::max(worst, (double) std::fabs(bv - sv)); sc = std::max(sc, (double) std::fabs(sv));
                }
            }
            if (worst > 0 && shown < 60) {
                LOG("DIV %-28s occ %d  ne=[%lld,%lld,%lld,%lld] tokdim %d  max|d|=%.4g  scale=%.4g rel=%.3g\n", cb.name.c_str(), occ,
                    (long long) cb.ne[0], (long long) cb.ne[1], (long long) cb.ne[2], (long long) cb.ne[3], td, worst, sc, worst / (sc + 1e-30));
                shown++;
            }
        }
        LOG("tensors captured: S %zu B %zu, divergent shown %d\n", capS[0].size(), capB[0].size(), shown);
    }
    llama_backend_free();
    return 0;
}
