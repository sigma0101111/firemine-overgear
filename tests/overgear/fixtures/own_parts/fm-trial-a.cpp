#include "fm-composed.h"

struct llama_model_fm_trial_a : public llama_model_fm_composed {
    using llama_model_fm_composed::llama_model_fm_composed;

    std::set<std::string> own_blocks() const override { return { "residual" }; }

    void load_own_tensors() override {
        for (int il = 0; il < (int) hparams.n_layer(); ++il) {
            own_tensor("attn_mix", il, { hparams.n_embd });
            own_tensor("ffn_mix",  il, { hparams.n_embd });
        }
    }

    struct graph : public llama_model_fm_composed::graph {
        using llama_model_fm_composed::graph::graph;

        ggml_tensor * block_residual(ggml_tensor * stream, ggml_tensor * part, int il, bool ffn) override {
            ggml_tensor * w      = fmodel.own(ffn ? "ffn_mix" : "attn_mix", il);
            ggml_tensor * branch = ggml_sigmoid(ctx0, w);
            ggml_tensor * keep   = ggml_mul(ctx0,
                    ggml_sqrt(ctx0, ggml_scale_bias(ctx0, branch, 1.0f, 1.0f)),
                    ggml_exp (ctx0, ggml_scale(ctx0, ggml_softplus(ctx0, w), -0.5f)));
            return ggml_add(ctx0, ggml_mul(ctx0, part, branch), ggml_mul(ctx0, stream, keep));
        }
    };
    FM_GRAPH(graph)
};

FM_CREATE(llama_model_fm_trial_a)
