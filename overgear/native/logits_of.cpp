// logits_of.cpp: what a small model answers to a fixed list of tokens, on the CPU, to the last bit.
//
//     bash overgear/native/llama_program.sh overgear/native/logits_of.cpp TREE BIN OUT MODEL.gguf
//
// The same 128 tokens are decoded in two ways:
//
//   plain    64 at a time
//   drafts   as a decode with drafts goes: 64 at once, then at each step one token and up to two drafts, which are rejected. The context keeps what it needs to go back (n_rs_seq), and a
//            recurrent layer that replays its last inputs does so here and only here
//
// For each token one line: the way, the position, the likeliest token, its logit (hexadecimal, exact) and a digest of the bits of all the logits. same_logits.sh compares two such lists.
//
// Exit code: 0, or 2 when nothing was measured (the model does not load, a decode fails, a logit is not a number).
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const int TOKENS = 128, UBATCH = 64, DRAFTS = 2;

[[noreturn]] static void nothing(const char * why) {
    fprintf(stderr, "logits_of: %s: nothing was measured\n", why);
    exit(2);
}

static llama_context * context(llama_model * model, int back) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 256;
    params.n_batch         = TOKENS;
    params.n_ubatch        = UBATCH;
    params.n_threads       = 4;
    params.n_threads_batch = 4;
    params.n_rs_seq        = back;
    llama_context * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        nothing("the context was not made");
    }
    return ctx;
}

static void decode(llama_context * ctx, const std::vector<llama_token> & tokens, int first) {
    llama_batch batch = llama_batch_init((int) tokens.size(), 0, 1);
    batch.n_tokens = (int) tokens.size();
    for (int i = 0; i < batch.n_tokens; i++) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = first + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    if (llama_decode(ctx, batch)) {
        nothing("a decode failed");
    }
    llama_batch_free(batch);
}

static void print(llama_context * ctx, const char * way, int position, int row, int n_vocab) {
    const float * logits = llama_get_logits_ith(ctx, row);
    int           best   = 0;
    uint64_t      digest = 1469598103934665603ull;  // FNV-1a
    for (int i = 0; i < n_vocab; i++) {
        if (std::isnan(logits[i])) {
            nothing("a logit is not a number");
        }
        best = logits[i] > logits[best] ? i : best;
        uint32_t bits;
        memcpy(&bits, &logits[i], sizeof bits);
        digest = (digest ^ bits) * 1099511628211ull;
    }
    printf("%s\t%d\t%d\t%a\t%016llx\n", way, position, best, logits[best], (unsigned long long) digest);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: logits_of MODEL.gguf\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params params  = llama_model_default_params();
    ggml_backend_dev_t none[]  = { nullptr };
    params.devices      = none;  // no card
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        nothing("the model does not load");
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> tokens;
    for (int i = 0; i < TOKENS; i++) {
        tokens.push_back(1 + (i * 37) % (n_vocab - 1));
    }

    llama_context * ctx = context(model, 0);
    decode(ctx, tokens, 0);
    for (int i = 0; i < TOKENS; i++) {
        print(ctx, "plain", i, i, n_vocab);
    }
    llama_free(ctx);

    ctx = context(model, DRAFTS);
    decode(ctx, { tokens.begin(), tokens.begin() + TOKENS / 2 }, 0);
    for (int i = 0; i < TOKENS / 2; i++) {
        print(ctx, "drafts", i, i, n_vocab);
    }
    for (int i = TOKENS / 2; i < TOKENS; i++) {
        std::vector<llama_token> step = { tokens[i] };
        for (int k = 1; k <= i % (DRAFTS + 1); k++) {
            step.push_back((tokens[i] + k) % n_vocab);  // not the token that comes next
        }
        decode(ctx, step, i);
        for (size_t k = 0; k < step.size(); k++) {
            print(ctx, "drafts", i + (int) k, (int) k, n_vocab);
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, i + 1, -1)) {
            nothing("the drafts were not rejected");
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
