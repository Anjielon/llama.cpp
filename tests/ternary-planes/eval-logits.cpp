// Minimal evaluator for tests/ternary-planes/test_low_rank.py: loads a GGUF (even without a vocabulary, tokenizer
// "no_vocab"), decodes a fixed token sequence and writes the logits (float32, n_tokens x n_vocab, one row per token).
//   test-eval-logits MODEL.gguf OUT.bin [n_tokens=16] [mode=batch|seq] [ngl=0]
// batch: one llama_decode with all the tokens (mat-mat); seq: one token at a time (mat-vec, the decode case).
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf OUT.bin [n_tokens] [batch|seq] [ngl]\n", argv[0]);
        return 2;
    }
    const char * path = argv[1];
    const char * out  = argv[2];
    const int n_tok   = argc > 3 ? atoi(argv[3]) : 16;
    const bool seq    = argc > 4 && strcmp(argv[4], "seq") == 0;
    const int ngl     = argc > 5 ? atoi(argv[5]) : 0;

    llama_backend_init();
    llama_log_set([](ggml_log_level lvl, const char * txt, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR) {
            fputs(txt, stderr);
        }
    }, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 128;
    cp.n_ubatch        = 128;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token> toks(n_tok);
    for (int i = 0; i < n_tok; i++) {
        toks[i] = (i * 7 + 3) % n_vocab;
    }
    std::vector<float> logits((size_t) n_tok * n_vocab);
    if (!seq) {
        llama_batch b = llama_batch_init(n_tok, 0, 1);
        for (int i = 0; i < n_tok; i++) {
            b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = n_tok;
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        for (int i = 0; i < n_tok; i++) {
            memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(ctx, i), sizeof(float) * n_vocab);
        }
        llama_batch_free(b);
    } else {
        llama_batch b = llama_batch_init(1, 0, 1);
        for (int i = 0; i < n_tok; i++) {
            b.token[0] = toks[i]; b.pos[0] = i; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            b.n_tokens = 1;
            if (llama_decode(ctx, b) != 0) {
                fprintf(stderr, "decode failed at token %d\n", i);
                return 1;
            }
            memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(ctx, 0), sizeof(float) * n_vocab);
        }
        llama_batch_free(b);
    }
    FILE * f = fopen(out, "wb");
    if (!f || fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
        fprintf(stderr, "failed to write %s\n", out);
        return 1;
    }
    fclose(f);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
