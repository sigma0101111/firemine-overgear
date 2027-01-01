// products.cpp: how far the matrix products of a build of the Vulkan backend are from the exact ones.
//
//     bash overgear/native/llama_program.sh overgear/native/products.cpp TREE BIN OUT q4_K:19968:6:6656 q6_K:256:6:6656 ...
//
// A shape is type:m:n:k: a matrix of m rows of k weights of that type, by n columns of activations. The backend has two families of kernels for a product of a few columns: one computes with
// floats, and its result is as near to the exact one as floats are (1e-7); the other rounds the activations to 8 bits first (1e-2), and is taken where that is faster. The CPU rounds them
// too, so test-backend-ops, which compares a device with the CPU, passes both and cannot say which one a build takes. This prints, for each shape, the error against the product of the same
// weights in double precision: the length of the difference over the length of the exact result.
//
// The matrix has its true number of rows, because the backend chooses the kernel by it, but only PERIOD different ones, repeated: the exact result is then that of PERIOD rows, and every row
// of the device's is compared with it. A few activations are 25 times larger than the others, as in the residual stream of a model.
//
// Exit code: 0 every product has its line, 2 nothing was measured (a type that the build does not know, a graph that did not compute).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <strings.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int64_t PERIOD = 61;  // a prime: no group of rows of a shader repeats with it

[[noreturn]] static void nothing(const char * shape, const char * why) {
    fprintf(stderr, "products: %s: %s: nothing was measured\n", shape, why);
    exit(2);
}

static ggml_type type_of(const char * shape, const char * name) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char * known = ggml_type_name((ggml_type) i);
        if (known && !strcasecmp(known, name) && ggml_blck_size((ggml_type) i) > 0) {
            return (ggml_type) i;
        }
    }
    nothing(shape, "no such type");
}

static double error_of(ggml_backend_t backend, const char * shape, ggml_type type, int64_t m, int64_t n, int64_t k) {
    std::mt19937 random(1);  // the same values for every build
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform;

    const int64_t different = std::min(m, PERIOD);
    const size_t row = ggml_row_size(type, k);
    std::vector<float> values(different*k), importance(k, 1.0f);
    for (float & value : values) {
        value = normal(random);
    }
    std::vector<uint8_t> weights(different*row);
    ggml_quantize_chunk(type, values.data(), weights.data(), 0, different, k, importance.data());
    ggml_get_type_traits(type)->to_float(weights.data(), values.data(), different*k);
    std::vector<float> activations(n*k);
    for (float & value : activations) {
        value = normal(random);
        if (uniform(random) < 0.002f) {
            value *= 25.0f;
        }
    }

    ggml_init_params params = { 4*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        nothing(shape, "the tensors were not allocated");
    }
    ggml_backend_buffer_clear(buffer, 0);  // a row that is never written is zero every time
    for (int64_t first = 0; first < m; first += different) {
        ggml_backend_tensor_set(a, weights.data(), first*row, std::min(different, m - first)*row);
    }
    ggml_backend_tensor_set(b, activations.data(), 0, ggml_nbytes(b));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        nothing(shape, "the graph did not compute");
    }
    std::vector<float> result(m*n);
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    double apart = 0, length = 0;
    for (int64_t column = 0; column < n; column++) {
        for (int64_t i = 0; i < different; i++) {
            double exact = 0;
            for (int64_t j = 0; j < k; j++) {
                exact += (double) values[i*k + j]*activations[column*k + j];
            }
            for (int64_t r = i; r < m; r += different) {
                const double difference = result[column*m + r] - exact;
                apart += difference*difference;
                length += exact*exact;
            }
        }
    }
    return std::sqrt(apart/length);
}

int main(int argc, char ** argv) {
    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) {
        nothing("Vulkan0", "no such device");
    }
    for (int i = 1; i < argc; i++) {
        char name[32];
        long long m, n, k;
        if (sscanf(argv[i], "%31[^:]:%lld:%lld:%lld", name, &m, &n, &k) != 4 || m < 1 || n < 1 || k < 1) {
            nothing(argv[i], "no shape (type:m:n:k)");
        }
        const ggml_type type = type_of(argv[i], name);
        if (k % ggml_blck_size(type)) {
            nothing(argv[i], "a row is no whole number of blocks");
        }
        printf("%s error %.6e\n", argv[i], error_of(backend, argv[i], type, m, n, k));
        fflush(stdout);
    }
    ggml_backend_free(backend);
    return 0;
}
