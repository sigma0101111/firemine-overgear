// conv_replay.cpp: the convolution of a gated delta net layer that keeps its last inputs, on a device and on the CPU.
//
//     bash overgear/native/llama_program.sh overgear/native/conv_replay.cpp TREE BIN OUT Vulkan0
//
// The graph is the one that llama.cpp builds for a layer of qwen4exp when the model drafts (build_conv_state_replay): the window of the history (GET_ROWS), CONCAT with the columns of the
// new tokens, which are a view of a wider projection, TRANSPOSE and CONT, SSM_CONV, SILU, and the copy of the last columns of the CONCAT into the history. Its two results are compared
// (NMSE, at most that of test-backend-ops for a convolution): what the convolution gives and the history that the next step reads. The graph goes through the scheduler, so that a backend
// orders its nodes as it orders a model's, and in both orders in which the store can be put into it: before the convolution and after it.
//
// Exit code: 0 both results of every graph as on the CPU, 1 not, 2 nothing was measured (no such device, a graph that did not compute).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int64_t CHANNELS = 1024, KEPT = 3;  // KEPT: the columns of the history behind the window
static const double  NMSE_MAX = 1e-7;

struct shape {
    int64_t tokens;
    int64_t taps;         // d_conv; 4 is the model's
    int64_t sequences;
    bool    store_first;  // the history is stored before the convolution's nodes and not after them
};

struct results {
    std::vector<float> convolved, history;
};

[[noreturn]] static void nothing(const char * why) {
    fprintf(stderr, "conv_replay: %s: nothing was measured\n", why);
    exit(2);
}

static std::vector<float> values_of(ggml_tensor * tensor) {
    std::vector<float> values(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
    return values;
}

// The graph of `s` on the backends (the device first, the CPU last), with values made from `seed`: another for every graph, so that nothing right is left in memory by the one before.
static results compute(std::vector<ggml_backend_t> backends, const shape & s, unsigned seed) {
    const int64_t window = s.taps - 1, columns = window + KEPT;
    ggml_init_params params = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * kept = ggml_init(params);  // the history that lives from one step to the next, in the device's memory
    ggml_context * ctx  = ggml_init(params);
    ggml_tensor * next = ggml_new_tensor_3d(kept, GGML_TYPE_F32, CHANNELS, columns, s.sequences);
    ggml_backend_buffer_t memory = ggml_backend_alloc_ctx_tensors(kept, backends[0]);
    if (!memory) {
        nothing("the history was not allocated");
    }
    ggml_backend_buffer_clear(memory, 0);

    ggml_tensor * history    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, CHANNELS, columns, s.sequences);
    ggml_tensor * which      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, window, s.sequences);
    ggml_tensor * projection = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*CHANNELS, s.tokens, s.sequences);
    ggml_tensor * kernel     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.taps, CHANNELS);
    for (ggml_tensor * input : { history, which, projection, kernel }) {
        ggml_set_input(input);
    }
    ggml_tensor * fresh     = ggml_view_3d(ctx, projection, CHANNELS, s.tokens, s.sequences, projection->nb[1], projection->nb[2], 0);
    ggml_tensor * joined    = ggml_concat(ctx, ggml_get_rows(ctx, history, which), fresh, 1);
    ggml_tensor * convolved = ggml_silu(ctx, ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, joined)), kernel));
    ggml_set_output(convolved);
    const int64_t last = s.tokens >= 2 && s.tokens <= KEPT ? window + s.tokens : window;  // a short step keeps its own columns behind the window
    ggml_tensor * store = ggml_cpy(ctx, ggml_view_3d(ctx, joined, CHANNELS, last, s.sequences, joined->nb[1], joined->nb[2], (window + s.tokens - last)*joined->nb[1]),
                                   ggml_view_3d(ctx, next, CHANNELS, last, s.sequences, next->nb[1], next->nb[2], 0));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, s.store_first ? store : convolved);
    ggml_build_forward_expand(graph, s.store_first ? convolved : store);

    ggml_backend_sched_t scheduler = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (!ggml_backend_sched_alloc_graph(scheduler, graph)) {
        nothing("the graph was not allocated");
    }
    if (ggml_backend_sched_get_tensor_backend(scheduler, convolved) != backends[0]) {
        nothing("the scheduler gave the convolution to another backend");
    }
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (ggml_tensor * input : { history, projection, kernel }) {
        std::vector<float> values(ggml_nelements(input));
        for (float & value : values) {
            value = uniform(random);
        }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    }
    std::vector<int32_t> rows;
    for (int64_t i = 0; i < window * s.sequences; i++) {
        rows.push_back((int32_t) (i % window + seed % (KEPT + 1)));  // the window after 0 to KEPT kept columns
    }
    ggml_backend_tensor_set(which, rows.data(), 0, ggml_nbytes(which));
    if (ggml_backend_sched_graph_compute(scheduler, graph) != GGML_STATUS_SUCCESS) {
        nothing("the graph did not compute");
    }
    results found = { values_of(convolved), values_of(next) };
    ggml_backend_sched_free(scheduler);
    ggml_backend_buffer_free(memory);
    ggml_free(ctx);
    ggml_free(kept);
    return found;
}

static double nmse(const std::vector<float> & found, const std::vector<float> & expected) {
    double error = 0.0, size = 0.0;
    for (size_t i = 0; i < expected.size(); i++) {
        error += std::pow((double) found[i] - expected[i], 2);
        size  += std::pow((double) expected[i], 2);
    }
    return error / size;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: conv_replay <device, as Vulkan0>\n");
        return 2;
    }
    ggml_backend_t device = ggml_backend_init_by_name(argv[1], nullptr);
    ggml_backend_t cpu    = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) {
        nothing("no such device");
    }
    unsigned graphs = 0, wrong = 0;
    for (int64_t taps : { 4, 3 }) {
        for (int64_t sequences : { 1, 2 }) {
            for (int64_t tokens : { 1, 2, 3, 5, 16, 17, 64 }) {
                for (bool store_first : { true, false }) {
                    const shape   s         = { tokens, taps, sequences, store_first };
                    const results found     = compute({ device, cpu }, s, graphs);
                    const results expected  = compute({ cpu }, s, graphs);
                    const double  convolved = nmse(found.convolved, expected.convolved), history = nmse(found.history, expected.history);
                    const bool    ok        = convolved <= NMSE_MAX && history <= NMSE_MAX;  // false for a NaN
                    graphs++;
                    wrong += !ok;
                    printf("taps=%d sequences=%d tokens=%d store %s: NMSE %.2e, of the history %.2e %s\n", (int) taps, (int) sequences, (int) tokens, store_first ? "first" : "last ",
                           convolved, history, ok ? "ok" : "WRONG");
                }
            }
        }
    }
    printf("%u of %u graphs as on the CPU\n", graphs - wrong, graphs);
    return wrong ? 1 : 0;
}
