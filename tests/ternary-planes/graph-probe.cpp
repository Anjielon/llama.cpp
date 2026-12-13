// Graph probe for the scripts in tests/ternary-planes: loads a GGUF, decodes a fixed token sequence and writes the
// logits and the selected intermediate tensors (names given by the cb() callback of the graph: attn_post_norm-L,
// ffn_moe_out-L, ffn_rexp_out-L, ...), each as 4 x int64 shape + float32 data.
//   test-graph-probe MODEL.gguf OUT_DIR [n_tokens] [prefix1,prefix2,...]
// GRAPH_PROBE_NGL = number of layers on the GPU (default 0); GRAPH_PROBE_SEQ=1 numbers repeated tensor names.
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct probe_state {
    std::vector<std::string>   prefixes;
    std::string                dir;
    bool                       number_names = false;
    std::map<std::string, int> count;
};

static bool is_selected(const probe_state & st, const char * name) {
    for (const auto & p : st.prefixes) {
        if (strncmp(name, p.c_str(), p.size()) == 0) {
            return true;
        }
    }
    return false;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (probe_state *) user_data;
    if (!is_selected(*st, t->name)) {
        return !ask;
    }
    if (ask || t->type != GGML_TYPE_F32) {
        return true;
    }
    // ggml_nbytes and not nelements: a non-contiguous view spans more bytes than its elements; the raw bytes are written
    std::vector<float> buf((ggml_nbytes(t) + sizeof(float) - 1) / sizeof(float));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    // the same name may occur several times in a layer (main and recovery calls of build_moe_ffn)
    std::string name = t->name;
    if (st->number_names) {
        name += "#" + std::to_string(st->count[name]++);
    }
    const std::string path = st->dir + "/" + name + ".f32";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "failed to write %s\n", path.c_str());
        return false;
    }
    const int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    fwrite(ne, sizeof(ne), 1, f);
    fwrite(buf.data(), 1, ggml_nbytes(t), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf OUT_DIR [n_tokens] [prefixes]\n", argv[0]);
        return 2;
    }
    probe_state st;
    st.dir          = argv[2];
    st.number_names = getenv("GRAPH_PROBE_SEQ") != nullptr;
    const int n_tok = argc > 3 ? atoi(argv[3]) : 24;
    const std::string list = argc > 4 ? argv[4] : "attn_post_norm,ffn_moe_out,ffn_rexp_out,ffn_rshexp_out,ffn_rexp_logits";
    for (size_t a = 0; a < list.size();) {
        size_t b = list.find(',', a);
        if (b == std::string::npos) {
            b = list.size();
        }
        st.prefixes.push_back(list.substr(a, b - a));
        a = b + 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    const char * ngl = getenv("GRAPH_PROBE_NGL");
    mp.n_gpu_layers = ngl ? atoi(ngl) : 0;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;   // no mmap: dequant-on-load cannot write into a CPU mmap buffer
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load the model\n");
        return 3;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 4;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch b = llama_batch_init(n_tok, 0, 1);
    for (int i = 0; i < n_tok; ++i) {
        b.token[i] = 100 + (i * 37) % (n_vocab - 200);
        b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    b.n_tokens = n_tok;
    if (llama_decode(ctx, b) != 0) {
        fprintf(stderr, "decode failed\n");
        return 5;
    }
    FILE * f = fopen((st.dir + "/logits.f32").c_str(), "wb");
    if (!f) {
        fprintf(stderr, "failed to write the logits\n");
        return 6;
    }
    const int64_t ne[2] = { n_vocab, n_tok };
    fwrite(ne, sizeof(ne), 1, f);
    fwrite(llama_get_logits(ctx), sizeof(float), (size_t) n_vocab * n_tok, f);
    fclose(f);
    printf("ok: %d tokens, vocab %d\n", n_tok, n_vocab);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
