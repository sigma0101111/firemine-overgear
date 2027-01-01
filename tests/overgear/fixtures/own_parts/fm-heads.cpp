#include "fm-composed.h"

// a learned number for each head scales its query
struct llama_model_fm_heads : public llama_model_fm_composed {
    using llama_model_fm_composed::llama_model_fm_composed;

    std::set<std::string> own_blocks() const override { return { "query" }; }

    void load_own_tensors() override {
        for (int il = 0; il < (int) hparams.n_layer(); ++il) {
            own_tensor("head_scale", il, { hparams.n_head(il) });
        }
    }

    struct graph : public llama_model_fm_composed::graph {
        using llama_model_fm_composed::graph::graph;

        ggml_tensor * block_query(ggml_tensor * q, int il) override { // q: head size x heads x tokens
            q = ggml_mul(ctx0, q, ggml_reshape_3d(ctx0, fmodel.own("head_scale", il), 1, hparams.n_head(il), 1));
            cb(q, "Qcur_heads", il);
            return llama_model_fm_composed::graph::block_query(q, il); // and the scales that the keys ask for
        }
    };
    FM_GRAPH(graph)
};

FM_CREATE(llama_model_fm_heads)
