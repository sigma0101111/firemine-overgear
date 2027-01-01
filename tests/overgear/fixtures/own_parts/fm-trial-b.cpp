#include "fm-composed.h"

struct llama_model_fm_trial_b : public llama_model_fm_composed {
    using llama_model_fm_composed::llama_model_fm_composed;

    std::set<std::string> own_blocks() const override { return { "attention_gate" }; }

    void load_own_tensors() override {
        for (int il = 0; il < (int) hparams.n_layer(); ++il) {
            const int64_t heads = hparams.n_head(il);
            own_tensor("gate.weight", il, { hparams.n_embd, hparams.n_embd_head_k(il)*heads }, true);
            own_tensor("gate_bias",   il, { heads });
        }
    }

    struct graph : public llama_model_fm_composed::graph {
        using llama_model_fm_composed::graph::graph;

        ggml_tensor * block_attention_gate(ggml_tensor * out, ggml_tensor * cur, ggml_tensor * /*stream*/, int il) override {
            const int64_t head  = hparams.n_embd_head_k(il);
            const int64_t heads = hparams.n_head(il);

            ggml_tensor * gate = ggml_reshape_3d(ctx0, build_lora_mm(fmodel.own("gate.weight", il), cur), head, heads, n_tokens);
            gate = ggml_add(ctx0, gate, ggml_reshape_3d(ctx0, fmodel.own("gate_bias", il), 1, heads, 1));
            gate = ggml_reshape_2d(ctx0, ggml_sigmoid(ctx0, gate), head*heads, n_tokens);
            return ggml_mul(ctx0, out, gate);
        }
    };
    FM_GRAPH(graph)
};

FM_CREATE(llama_model_fm_trial_b)
