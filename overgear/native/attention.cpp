// attention.cpp: how long the attention of a decode step takes on a build of the Vulkan backend, and how far it is from the exact one.
//
//     bash overgear/native/llama_program.sh overgear/native/attention.cpp TREE BIN OUT q4_0:128:32:2:6:33792 ...
//
// A shape is type:head:heads:kv_heads:tokens:cells: `tokens` tokens of `heads` heads of `head` values, over a K/V cache of `cells` cells with `kv_heads` heads of that type. The graph logger of
// the backend times each node of a step, but only at the length of the text that the profile ran (a few hundred cells), and the attention is the one part of a step that grows with the
// text. test-backend-ops cannot time it either: its graph repeats one node on one K/V, which is then read from the card's cache.
//
// So the graph here is a chain of nodes with K/V of their own, enough of them that the card's cache does not hold them, and the time is that of the graph over the number of its nodes: the
// barrier between two nodes is in it, as in the engine. The mask is a chunk's at the end of a cache with some empty cells behind it. The error is the first node's, against the same attention over
// the same (already rounded) K/V in double precision: the length of the difference over the length of the exact result, of eight tokens at the most.
//
// Prints `<shape> us <median> error <error>` for each shape. Exit code: 0 every shape has its line, 2 nothing was measured.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <strings.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

static const int64_t CACHE_BYTES = 200 * 1000 * 1000;  // twice the cache of the RX 7900 XTX
static const int64_t MOST_NODES  = 96;
static const int64_t EMPTY       = 100;                 // cells behind the last token
static const double  SECONDS     = 0.25;
static const int     LEAST_RUNS  = 8;

[[noreturn]] static void nothing(const char * shape, const char * why) {
    fprintf(stderr, "attention: %s: %s: nothing was measured\n", shape, why);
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

struct Shape {
    ggml_type type;
    int64_t head, heads, kv_heads, tokens, cells;

    int64_t seen(int64_t token) const { return cells - EMPTY - tokens + 1 + token; }
};

// Rounds normal values to the type, and leaves in `values` what the type kept of them.
static std::vector<uint8_t> rounded(const Shape & s, std::vector<float> & values, std::mt19937 & random) {
    std::normal_distribution<float> normal;
    for (float & value : values) {
        value = normal(random);
    }
    std::vector<uint8_t> data(ggml_row_size(s.type, s.head)*s.kv_heads*s.cells);
    if (s.type == GGML_TYPE_F32) {
        std::copy_n((const uint8_t *) values.data(), data.size(), data.data());
        return data;
    }
    const std::vector<float> importance(s.head, 1.0f);
    ggml_quantize_chunk(s.type, values.data(), data.data(), 0, s.kv_heads*s.cells, s.head, importance.data());
    ggml_get_type_traits(s.type)->to_float(data.data(), values.data(), values.size());
    return data;
}

static double error_of(const Shape & s, const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v, const std::vector<float> & out) {
    const int64_t every = (s.tokens + 7)/8;
    const int workers = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<double> wrong(workers), whole(workers);
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; w++) {
        threads.emplace_back([&, w] {
            std::vector<double> score(s.cells), exact(s.head);
            for (int64_t row = w; row < s.heads*s.tokens; row += workers) {
                const int64_t h = row % s.heads, token = row/s.heads, kh = h/(s.heads/s.kv_heads);
                if (token % every != 0 && token != s.tokens - 1) {
                    continue;
                }
                double most = -1e300, sum = 0;
                for (int64_t cell = 0; cell < s.seen(token); cell++) {
                    double x = 0;
                    for (int64_t d = 0; d < s.head; d++) {
                        x += (double) q[(token*s.heads + h)*s.head + d] * k[(cell*s.kv_heads + kh)*s.head + d];
                    }
                    score[cell] = x/sqrt((double) s.head);
                    most = std::max(most, score[cell]);
                }
                std::fill(exact.begin(), exact.end(), 0.0);
                for (int64_t cell = 0; cell < s.seen(token); cell++) {
                    const double p = exp(score[cell] - most);
                    sum += p;
                    for (int64_t d = 0; d < s.head; d++) {
                        exact[d] += p*v[(cell*s.kv_heads + kh)*s.head + d];
                    }
                }
                for (int64_t d = 0; d < s.head; d++) {
                    const double y = exact[d]/sum, x = out[(token*s.heads + h)*s.head + d] - y;
                    wrong[w] += x*x;
                    whole[w] += y*y;
                }
            }
        });
    }
    double above = 0, below = 0;
    for (int w = 0; w < workers; w++) {
        threads[w].join();
        above += wrong[w];
        below += whole[w];
    }
    return sqrt(above/below);
}

static void measure(ggml_backend_t backend, const char * name, const Shape & s) {
    std::mt19937 random(7);  // the same values for every build
    std::normal_distribution<float> normal;
    std::vector<float> q(s.head*s.heads*s.tokens), k(s.head*s.kv_heads*s.cells), v(k.size());
    for (float & value : q) {
        value = normal(random);
    }
    const std::vector<uint8_t> k_data = rounded(s, k, random), v_data = rounded(s, v, random);
    const int64_t nodes = std::min(MOST_NODES, std::max<int64_t>(4, CACHE_BYTES/(int64_t) (2*k_data.size()) + 1));

    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*(16*nodes + 16) + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.head, s.heads, s.tokens);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.cells, s.tokens);
    std::vector<ggml_tensor *> caches;
    ggml_tensor * now = tq, * first = nullptr;
    for (int64_t node = 0; node < nodes; node++) {
        ggml_tensor * tk = ggml_new_tensor_3d(ctx, s.type, s.head, s.kv_heads, s.cells), * tv = ggml_new_tensor_3d(ctx, s.type, s.head, s.kv_heads, s.cells);
        caches.push_back(tk);
        caches.push_back(tv);
        now = ggml_flash_attn_ext(ctx, ggml_permute(ctx, now, 0, 2, 1, 3), ggml_permute(ctx, tk, 0, 2, 1, 3), ggml_permute(ctx, tv, 0, 2, 1, 3), mask, 1.0f/sqrtf(s.head), 0.0f, 0.0f);
        ggml_prec_set_acc(now, GGML_PREC_F32);
        first = first ? first : now;
    }
    if (!ggml_backend_supports_op(backend, first)) {
        nothing(name, "the backend does not run it");
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        nothing(name, "the card has no room for it");
    }
    for (size_t i = 0; i < caches.size(); i++) {
        const std::vector<uint8_t> & data = i % 2 ? v_data : k_data;
        ggml_backend_tensor_set(caches[i], data.data(), 0, data.size());
    }
    ggml_backend_tensor_set(tq, q.data(), 0, q.size()*sizeof(float));
    std::vector<ggml_fp16_t> sees(s.cells*s.tokens, ggml_fp32_to_fp16(0.0f));
    for (int64_t token = 0; token < s.tokens; token++) {
        std::fill(sees.begin() + token*s.cells + s.seen(token), sees.begin() + (token + 1)*s.cells, ggml_fp32_to_fp16(-INFINITY));
    }
    ggml_backend_tensor_set(mask, sees.data(), 0, sees.size()*sizeof(ggml_fp16_t));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, now);
    using clock = std::chrono::steady_clock;
    std::vector<double> us;
    const auto begin = clock::now();
    while ((int) us.size() < LEAST_RUNS || std::chrono::duration<double>(clock::now() - begin).count() < SECONDS) {
        const auto start = clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            nothing(name, "the graph did not compute");
        }
        us.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count()/nodes);
    }
    std::sort(us.begin(), us.end());
    std::vector<float> out(q.size());
    ggml_backend_tensor_get(first, out.data(), 0, out.size()*sizeof(float));
    printf("%s us %.2f error %.3e\n", name, us[us.size()/2], error_of(s, q, k, v, out));
    fflush(stdout);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        nothing("no shape", "usage: attention type:head:heads:kv_heads:tokens:cells ...");
    }
    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) {
        nothing(argv[1], "no Vulkan device");
    }
    for (int i = 1; i < argc; i++) {
        char type[32];
        long long head, heads, kv_heads, tokens, cells;
        if (sscanf(argv[i], "%31[^:]:%lld:%lld:%lld:%lld:%lld", type, &head, &heads, &kv_heads, &tokens, &cells) != 6 || head < 1 || kv_heads < 1 || heads < kv_heads || heads % kv_heads || tokens < 1 || cells <= EMPTY + tokens) {
            nothing(argv[i], "no shape (type:head:heads:kv_heads:tokens:cells)");
        }
        const Shape shape = {type_of(argv[i], type), head, heads, kv_heads, tokens, cells};
        if (head % ggml_blck_size(shape.type)) {
            nothing(argv[i], "a row is no whole number of blocks");
        }
        measure(backend, argv[i], shape);
    }
    ggml_backend_free(backend);
    return 0;
}
