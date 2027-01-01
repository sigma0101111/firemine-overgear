// batched_add.cpp: MUL_MAT and the ADD behind it for a batch of matrices, on a device and on the CPU.
//
//     bash overgear/native/llama_program.sh overgear/native/batched_add.cpp TREE BIN OUT Vulkan0
//
// The MUL_MAT_ADD cases of test-backend-ops multiply one matrix ([m, n]); here the second operand is a batch of them ([k, columns, batch]) and so are the product and what is added. The
// graph is computed whole on both, as a backend that joins the two operations computes it, and only the result of the ADD is compared (NMSE, at most that of test-backend-ops' cases).
//
// Exit code: 0 every graph as on the CPU, 1 not, 2 nothing was measured (no such device, a graph that did not compute).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int64_t K = 256, M = 320;
static const double  NMSE_MAX = 5e-4;

struct shape {
    int64_t columns;
    int64_t batch;
    int     adds;            // 1 or 2 ADDs behind the product
    bool    residual_first;  // add(residual, product), not add(product, residual)
};

[[noreturn]] static void nothing(const char * why) {
    fprintf(stderr, "batched_add: %s: nothing was measured\n", why);
    exit(2);
}

static void fill(ggml_tensor * tensor, std::mt19937 & random) {
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    std::vector<float> data(ggml_nelements(tensor));
    for (float & value : data) {
        value = values(random);
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static std::vector<float> compute(ggml_backend_t backend, const shape & s) {
    ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, s.columns, s.batch);
    std::vector<ggml_tensor *> inputs = { a, b };
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    for (int i = 0; i < s.adds; i++) {
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, M, s.columns, s.batch);
        inputs.push_back(residual);
        out = s.residual_first ? ggml_add(ctx, residual, out) : ggml_add(ctx, out, residual);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        nothing("the tensors were not allocated");
    }
    ggml_backend_buffer_clear(buffer, 0);  // a result that is never written is the same wrong one every time
    std::mt19937 random(1);                // the same values on both backends
    for (ggml_tensor * input : inputs) {
        fill(input, random);
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        nothing("the graph did not compute");
    }
    std::vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return values;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: batched_add <device, as Vulkan0>\n");
        return 2;
    }
    ggml_backend_t device = ggml_backend_init_by_name(argv[1], nullptr);
    ggml_backend_t cpu    = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) {
        nothing("no such device");
    }
    int graphs = 0, wrong = 0;
    for (int64_t columns : { 1, 2, 3, 4, 8 }) {
        for (int64_t batch : { 2, 3 }) {
            for (int adds : { 1, 2 }) {
                for (bool residual_first : { false, true }) {
                    const shape s = { columns, batch, adds, residual_first };
                    const std::vector<float> found = compute(device, s), expected = compute(cpu, s);
                    double error = 0.0, size = 0.0;
                    for (size_t i = 0; i < expected.size(); i++) {
                        error += std::pow((double) found[i] - expected[i], 2);
                        size  += std::pow((double) expected[i], 2);
                    }
                    const double nmse = error / size;
                    const bool   ok   = nmse <= NMSE_MAX;  // false for a NaN
                    graphs++;
                    wrong += !ok;
                    printf("columns=%d batch=%d adds=%d %s: NMSE %.2e %s\n", (int) columns, (int) batch, adds, residual_first ? "res+mm" : "mm+res", nmse, ok ? "ok" : "WRONG");
                }
            }
        }
    }
    printf("%d of %d graphs as on the CPU\n", graphs - wrong, graphs);
    return wrong ? 1 : 0;
}
