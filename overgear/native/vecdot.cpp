// How fast the processor's kernels of a llama.cpp build read packed weights from the RAM: `ggml_vec_dot_<type>` over 1.5 GB of rows that the threads take in tiles from one counter, on huge pages, as
// `membw.cpp` reads them with nothing to compute. `vecdot THREADS TYPE:COLUMNS...` prints the plain read first and then one line for each type (ggml's name of it, in
// letters of either case) with rows of so many weights:
//   vecdot read threads 12: median 72.9 GB/s best 73.4
//   vecdot IQ2_S columns 4096 threads 12: median 51.3 GB/s best 51.9
//   vecdot IQ9 none (no type of this build has that name)
// The median and the best are of 7 passes. A type under the plain read is one whose kernel an expert in RAM waits for, and not only the RAM. The weights are random bytes: a kernel does the same work whatever
// they are. overgear/cpukernels.py builds this file with g++ against the headers and the libraries of the build that is measured.
#include <immintrin.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <functional>
#include <random>
#include <thread>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"

static const size_t BYTES = 1500000000, TILE = 65536;

static ggml_type type_named(const char* name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t)
        if (const char* own = ggml_type_name((ggml_type)t); own && !strcasecmp(own, name)) return (ggml_type)t;
    return GGML_TYPE_COUNT;
}

// The rates, in GB/s and sorted, of 7 passes in which `threads` threads call `work(offset, bytes)` for each tile of `tile` bytes of the first `bytes`. A pass before them, which is not counted, wakes the clock.
static std::vector<double> passes(int threads, size_t bytes, size_t tile, const std::function<float(size_t, size_t)>& work) {
    std::vector<double> rates;
    for (int pass = 0; pass < 8; ++pass) {
        std::atomic<size_t> next{0};
        std::atomic<int> sink{0};
        std::vector<std::thread> crew;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < threads; ++i) crew.emplace_back([&] {
            float sum = 0;
            for (size_t at; (at = next.fetch_add(tile)) < bytes;) sum += work(at, std::min(tile, bytes - at));
            sink += sum > 0;
        });
        for (auto& t : crew) t.join();
        if (pass) rates.push_back(bytes / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(rates.begin(), rates.end());
    return rates;
}

int main(int argc, char** argv) {
    const int threads = argc < 3 ? 0 : atoi(argv[1]);
    if (threads < 1) { fprintf(stderr, "usage: vecdot THREADS TYPE:COLUMNS...\n"); return 2; }
    char* p = (char*)mmap(nullptr, BYTES + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { printf("FAILED: mmap of %zu bytes\n", BYTES); return 1; }
    p = (char*)(((size_t)p + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1));
    madvise(p, BYTES, MADV_HUGEPAGE);
    std::vector<std::thread> crew;
    for (int i = 0; i < threads; ++i) crew.emplace_back([=] {
        std::mt19937_64 random(i + 1);
        for (size_t o = BYTES / threads * i / 8 * 8, end = i + 1 == threads ? BYTES : BYTES / threads * (i + 1); o + 8 <= end; o += 8) { const uint64_t v = random(); memcpy(p + o, &v, 8); }
    });
    for (auto& t : crew) t.join();
    ggml_cpu_init();
    const auto plain = passes(threads, BYTES, TILE, [&](size_t at, size_t bytes) {
        __m512i sum = _mm512_setzero_si512();
        for (size_t o = at; o + 64 <= at + bytes; o += 64) sum = _mm512_xor_si512(sum, _mm512_loadu_si512(p + o));
        return (float)(_mm512_reduce_add_epi64(sum) & 1);
    });
    printf("vecdot read threads %d: median %.1f GB/s best %.1f\n", threads, plain[3], plain[6]);
    for (int a = 2; a < argc; ++a) {
        char* colon = strchr(argv[a], ':');
        const int64_t columns = colon ? atoll(colon + 1) : 0;
        if (columns < 1) { fprintf(stderr, "%s is not TYPE:COLUMNS\n", argv[a]); return 2; }
        *colon = 0;
        const ggml_type type = type_named(argv[a]);
        if (type == GGML_TYPE_COUNT) { printf("vecdot %s none (no type of this build has that name)\n", argv[a]); continue; }
        const auto* kernel = ggml_get_type_traits_cpu(type);
        if (!kernel || !kernel->vec_dot) { printf("vecdot %s none (this build has no processor kernel for it)\n", argv[a]); continue; }
        const ggml_type with = kernel->vec_dot_type;
        const auto* other = ggml_get_type_traits_cpu(with);
        const int64_t block = std::max(ggml_blck_size(type), ggml_blck_size(with));
        if (columns % block) { printf("vecdot %s none (its rows are made of blocks of %lld)\n", argv[a], (long long)block); continue; }
        if (with != GGML_TYPE_F32 && !(other && other->from_float)) { printf("vecdot %s none (this build cannot pack the other side of its product)\n", argv[a]); continue; }
        std::mt19937_64 random(7);
        std::vector<float> activation(columns);
        for (auto& v : activation) v = (float)((double)(random() >> 11) / (1ull << 53) * 2 - 1);
        std::vector<uint64_t> room(ggml_row_size(with, columns) / 8 + 9);
        char* x = (char*)(((uintptr_t)room.data() + 63) & ~(uintptr_t)63);
        if (with == GGML_TYPE_F32) memcpy(x, activation.data(), columns * sizeof(float));
        else other->from_float(activation.data(), x, columns);
        const size_t row = ggml_row_size(type, columns), tile = std::max<size_t>(1, TILE / row) * row;
        const auto rates = passes(threads, BYTES / row * row, tile, [&](size_t at, size_t bytes) {
            float sum = 0;
            for (size_t o = at; o < at + bytes; o += row) { float s = 0; kernel->vec_dot((int)columns, &s, 0, p + o, 0, x, 0, 1); sum += s; }
            return sum;
        });
        printf("vecdot %s columns %lld threads %d: median %.1f GB/s best %.1f\n", argv[a], (long long)columns, threads, rates[3], rates[6]);
        fflush(stdout);
    }
    return 0;
}
