// What the card's memory and its PCIe link can move, as the engines meet them. `vram` prints two lines:
//   vram_read: median <GB/s> GB/s best <GB/s> (2048 MiB from hipMalloc, 16 bytes a read, 8 launches a pass)
//   pcie_h2d: median <GB/s> GB/s best <GB/s> (1024 MiB from pinned memory)
// The median and the best are of 7 passes. overgear/machine.py builds this file with hipcc when it is there and reads those lines; it is run only inside the GPU hold, on a card that holds no engine.
//
// Every floor of what the card reads is made from the first line, so it has to be the most that the card gives. A thread reads 16 bytes at a time, four times a step, and there are 32 blocks of 256 threads for each
// compute unit: of the shapes that were tried on the RX 7900 XTX on 2026-10-29 this one read the fastest, 916 GB/s. With 32-bit words, which this program read until 2026-12-30, the same card gave 760 to 811, and
// single products of the engines read at 860 to 900. A read that left bytes out would say too much instead: before anything is timed, the sum of what the kernel read is compared with the sum of what was written.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define OK(call) do { hipError_t e = (call); if (e != hipSuccess) { printf("FAILED %s: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The 32-bit word at `i` of the buffer that is read: numbers without a pattern, as weights are, so that no memory that packs what it holds reads fewer bytes than are asked for.
static __host__ __device__ unsigned word_at(unsigned i) {
    i *= 2654435761u;
    return i ^ (i >> 15);
}

__global__ void fill_kernel(uint4* p, size_t n) {
    for (size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const unsigned word = (unsigned)(4 * i);
        p[i] = make_uint4(word_at(word), word_at(word + 1), word_at(word + 2), word_at(word + 3));
    }
}

// Read the `n` words of 16 bytes at `p`, and with `keep` add up in `out` what was read. Without it nothing is written, and the test of the sum is there all the same: it makes every read one that is needed.
__global__ void read_kernel(const uint4* p, size_t n, unsigned* out, bool keep) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x;
    unsigned sum = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        sum += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
    }
    for (; i < n; i += stride) {
        const uint4 a = p[i];
        sum += a.x + a.y + a.z + a.w;
    }
    if (keep || sum == 0x9e3779b9u) atomicAdd(out, sum);
}

static void report(const char* name, std::vector<double>& gbps, const char* what) {
    std::sort(gbps.begin(), gbps.end());
    printf("%s: median %.1f GB/s best %.1f (%s)\n", name, gbps[gbps.size() / 2], gbps.back(), what);
    fflush(stdout);
}

int main() {
    const size_t read_bytes = 2048ull << 20, copy_bytes = 1024ull << 20, launches = 8, reads = read_bytes / sizeof(uint4), words = read_bytes / 4;
    uint4* plain = nullptr;
    unsigned *result = nullptr, read = 0, written = 0;
    int units = 0;
    OK(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, 0));
    const int blocks = 32 * units;
    OK(hipMalloc(&plain, read_bytes));
    OK(hipMalloc(&result, 64));
    OK(hipMemsetD32(result, 0, 1));
    fill_kernel<<<blocks, 256>>>(plain, reads);
    read_kernel<<<blocks, 256>>>(plain, reads, result, true);
    OK(hipMemcpy(&read, result, 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < words; ++i) written += word_at((unsigned)i);
    if (read != written) {
        printf("FAILED vram check: the words that were read add up to %u, and those that were written to %u\n", read, written);
        return 1;
    }
    for (int k = 0; k < 40; ++k) read_kernel<<<blocks, 256>>>(plain, reads, result, false);  // a tenth of a second: an idle card has its clocks down
    std::vector<double> gbps;
    for (int pass = 0; pass < 7; ++pass) {
        OK(hipDeviceSynchronize());
        double start = now_ms();
        for (size_t k = 0; k < launches; ++k) read_kernel<<<blocks, 256>>>(plain, reads, result, false);
        OK(hipDeviceSynchronize());
        gbps.push_back((double)launches * read_bytes / 1e6 / (now_ms() - start));
    }
    report("vram_read", gbps, "2048 MiB from hipMalloc, 16 bytes a read, 8 launches a pass");
    void* host = nullptr;
    OK(hipHostMalloc(&host, copy_bytes, hipHostMallocDefault));
    for (size_t i = 0; i < copy_bytes; i += 4096) ((char*)host)[i] = 1;
    gbps.clear();
    for (int pass = 0; pass < 7; ++pass) {
        OK(hipDeviceSynchronize());
        double start = now_ms();
        OK(hipMemcpy(plain, host, copy_bytes, hipMemcpyHostToDevice));
        OK(hipDeviceSynchronize());
        gbps.push_back((double)copy_bytes / 1e6 / (now_ms() - start));
    }
    report("pcie_h2d", gbps, "1024 MiB from pinned memory");
    OK(hipHostFree(host));
    OK(hipFree(plain));
    OK(hipFree(result));
    return 0;
}
