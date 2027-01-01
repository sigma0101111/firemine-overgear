// Read bandwidth of the RAM as the CPU experts of an engine use it: 900 blocks of 3.34 MB (3.0 GB, more than both L3 caches), read in tiles of 26,112 bytes that the
// threads take from one counter, on huge pages, with no software prefetch. `membw [THREADS...]` prints one line for each thread count (8 12 16 when none is given):
//   threads 12 tile thp prefetch    0: median 74.4 GB/s best 74.9
// The median and the best are of 7 passes. overgear/machine.py builds this file with g++ and reads those lines; it is run only inside the GPU hold, on a machine with at
// least 8 GB of RAM available, because it takes 3 GB and every core it is given.
#include <immintrin.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    std::vector<int> counts;
    for (int i = 1; i < argc; ++i) counts.push_back(atoi(argv[i]));
    if (counts.empty()) counts = {8, 12, 16};
    const size_t block = 3342336, blocks = 900, bytes = block * blocks, tile = 26112;
    char* p = (char*)mmap(nullptr, bytes + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { printf("FAILED: mmap of %zu bytes\n", bytes); return 1; }
    p = (char*)(((size_t)p + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1));
    madvise(p, bytes, MADV_HUGEPAGE);
    std::vector<std::thread> threads;
    for (int i = 0; i < 16; ++i) threads.emplace_back([=] { memset(p + bytes / 16 * i, i + 1, bytes / 16); });
    for (auto& t : threads) t.join();
    for (int count : counts) {
        std::vector<double> gbps;
        for (int pass = 0; pass < 7; ++pass) {
            std::atomic<size_t> next{0};
            std::atomic<long> sink{0};
            threads.clear();
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < count; ++i) threads.emplace_back([&] {
                __m512i sum = _mm512_setzero_si512();
                for (size_t at; (at = next.fetch_add(tile)) < bytes;)
                    for (size_t o = at, end = std::min(at + tile, bytes); o + 64 <= end; o += 64) sum = _mm512_xor_si512(sum, _mm512_loadu_si512(p + o));
                sink += _mm512_reduce_add_epi64(sum);
            });
            for (auto& t : threads) t.join();
            gbps.push_back(bytes / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(gbps.begin(), gbps.end());
        printf("threads %2d tile thp prefetch %4d: median %.1f GB/s best %.1f\n", count, 0, gbps[3], gbps[6]);
        fflush(stdout);
    }
    return 0;
}
