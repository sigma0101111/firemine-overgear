// What the card's matrix units do with bf16 products, as an engine's prompt products meet them. `matrix` prints the line
//   matrix_tflops: median 52.3 TFLOP/s best 53.0 (bf16 4096x4096x3072, 7 passes of 10 products)
// or, for a device that has no such instruction,
//   matrix_tflops: none (gfx1036 has no wmma_f32_16x16x16_bf16: a gfx11 card is needed)
// and, before it, `matrix_check: ...`, the largest difference of 256 outputs from a product in double precision. overgear/machine.py builds this file with hipcc for the gfx11 cards that the
// machine names and reads those lines; it is run only inside the GPU hold, on a card that holds no engine.
//
// What it measures: C (f32) = A (bf16) x B (bf16) through `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, the instruction that the engines' prompt kernels use (A is 4096 x 3072 with k
// running along a row, B is stored as 4096 rows of 3072: the shape of an engine's weights). A block makes 128 x 128 of C with 8 waves, each 64 x 32 (eight accumulators), and
// takes 32 values of k at a time through the shared memory; the next tile is read while the products of this one run. A and B are 25 MB each and are read again by every row and
// column of blocks, so they stay in the card's caches (the Infinity Cache is 96 MB on the RX 7900 XTX): the rate is of the arithmetic, with the operands as near as a chunk's products
// have them, and not of the card's memory.
// What it does not measure: the peak of the units on paper, the rate of a library's kernel (the trunk's products in the library's Tensile kernels were measured at 68 to 76 TFLOP/s on this card on 2026-12-19; this program may be under that, and nobody has run it yet), a product whose weights
// are read from the card's memory in packed form (the experts' kernels decode them first), or a product with a small number of rows.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define OK(call) do { hipError_t e = (call); if (e != hipSuccess) { printf("FAILED %s: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static const int M = 4096, N = 4096, K = 3072;
static const int BM = 128, BN = 128, BK = 32, LDS = BK + 8, THREADS = 256;  // 8 spare halves a row keep 16 rows out of the same banks
static const int CHECKED = 256, PASSES = 7, PER_PASS = 10;

#if defined(__GFX11__)
// The 16 values of k of one row of a tile as the operand of an instruction: every lane takes a row (lanes 16 to 31 the same rows as lanes 0 to 15).
__device__ __forceinline__ bf16x16 operand(const unsigned short* tile, int row, int k0) {
    const uint4* p = reinterpret_cast<const uint4*>(tile + row * LDS + k0);
    const uint4 low = p[0], high = p[1];
    return __builtin_bit_cast(bf16x16, u32x8{low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w});
}
#endif

__global__ void __launch_bounds__(THREADS) product(const unsigned short* __restrict__ a, const unsigned short* __restrict__ b, float* __restrict__ c, int m, int n, int k) {
#if defined(__GFX11__)
    __shared__ __attribute__((aligned(16))) unsigned short tile_a[BM * LDS];
    __shared__ __attribute__((aligned(16))) unsigned short tile_b[BN * LDS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave >> 2, wn = wave & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    f32x8 acc[4][2];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) acc[i][j] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int row_in_tile = tid >> 2, part = tid & 3;  // 256 threads read 64 rows of 4 parts of 8 values: two reads each for a tile of 128 rows
    const unsigned short* from_a = a + (size_t)(row0 + row_in_tile) * k + part * 8;
    const unsigned short* from_b = b + (size_t)(col0 + row_in_tile) * k + part * 8;
    unsigned short* to_a = tile_a + row_in_tile * LDS + part * 8;
    unsigned short* to_b = tile_b + row_in_tile * LDS + part * 8;
    uint4 next_a0, next_a1, next_b0, next_b1;
    next_a0 = *reinterpret_cast<const uint4*>(from_a);
    next_a1 = *reinterpret_cast<const uint4*>(from_a + (size_t)64 * k);
    next_b0 = *reinterpret_cast<const uint4*>(from_b);
    next_b1 = *reinterpret_cast<const uint4*>(from_b + (size_t)64 * k);
    *reinterpret_cast<uint4*>(to_a) = next_a0;
    *reinterpret_cast<uint4*>(to_a + 64 * LDS) = next_a1;
    *reinterpret_cast<uint4*>(to_b) = next_b0;
    *reinterpret_cast<uint4*>(to_b + 64 * LDS) = next_b1;
    __syncthreads();
    for (int k0 = 0; k0 < k; k0 += BK) {
        const bool more = k0 + BK < k;
        if (more) {
            next_a0 = *reinterpret_cast<const uint4*>(from_a + k0 + BK);
            next_a1 = *reinterpret_cast<const uint4*>(from_a + (size_t)64 * k + k0 + BK);
            next_b0 = *reinterpret_cast<const uint4*>(from_b + k0 + BK);
            next_b1 = *reinterpret_cast<const uint4*>(from_b + (size_t)64 * k + k0 + BK);
        }
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16 fa[4], fb[2];
            for (int i = 0; i < 4; ++i) fa[i] = operand(tile_a, wm * 64 + i * 16 + (lane & 15), kk);
            for (int j = 0; j < 2; ++j) fb[j] = operand(tile_b, wn * 32 + j * 16 + (lane & 15), kk);
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
        if (more) {
            *reinterpret_cast<uint4*>(to_a) = next_a0;
            *reinterpret_cast<uint4*>(to_a + 64 * LDS) = next_a1;
            *reinterpret_cast<uint4*>(to_b) = next_b0;
            *reinterpret_cast<uint4*>(to_b + 64 * LDS) = next_b1;
        }
        __syncthreads();
    }
    // Lane l holds column l % 16 of the 16 x 16 tile and, in element r, its row 2 r + l / 16.
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            for (int r = 0; r < 8; ++r) c[(size_t)(row0 + wm * 64 + i * 16 + 2 * r + (lane >> 4)) * n + col0 + wn * 32 + j * 16 + (lane & 15)] = acc[i][j][r];
#endif
}

static double bf16_value(unsigned short bits) {
    const unsigned word = (unsigned)bits << 16;
    float value;
    memcpy(&value, &word, 4);
    return value;
}

int main() {
    hipDeviceProp_t properties;
    OK(hipGetDeviceProperties(&properties, 0));
    const std::string arch = properties.gcnArchName;
    if (arch.compare(0, 5, "gfx11") != 0) {
        printf("matrix_tflops: none (%s has no wmma_f32_16x16x16_bf16: a gfx11 card is needed)\n", arch.substr(0, arch.find(':')).c_str());
        return 0;
    }
    std::vector<unsigned short> host_a((size_t)M * K), host_b((size_t)N * K);
    unsigned long long state = 88172645463325252ull;
    const auto next = [&]() {  // values of -1 to 1 in steps of 1/128: exact in bf16
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        const float value = (float)((int)(state >> 40 & 255) - 128) / 128.0f;
        unsigned word;
        memcpy(&word, &value, 4);
        return (unsigned short)(word >> 16);
    };
    for (auto& value : host_a) value = next();
    for (auto& value : host_b) value = next();
    unsigned short *a = nullptr, *b = nullptr;
    float* c = nullptr;
    OK(hipMalloc(&a, host_a.size() * 2));
    OK(hipMalloc(&b, host_b.size() * 2));
    OK(hipMalloc(&c, (size_t)M * N * 4));
    OK(hipMemcpy(a, host_a.data(), host_a.size() * 2, hipMemcpyHostToDevice));
    OK(hipMemcpy(b, host_b.data(), host_b.size() * 2, hipMemcpyHostToDevice));
    OK(hipMemset(c, 0, (size_t)M * N * 4));
    const dim3 grid(N / BN, M / BM);
    product<<<grid, THREADS>>>(a, b, c, M, N, K);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    // The check comes before the timing: a layout that is wrong would give a rate for a product that is not one. 256 outputs, one in each of 16 x 16 places of a tile, spread over the matrix.
    std::vector<float> result((size_t)M * N);
    OK(hipMemcpy(result.data(), c, result.size() * 4, hipMemcpyDeviceToHost));
    double worst = 0;
    for (int index = 0; index < CHECKED; ++index) {
        const unsigned long long spread = (unsigned long long)index * 2654435761ull;  // every pair of places in a 16 x 16 tile, in tiles over the whole matrix
        const int row = (int)(spread % (M / 16)) * 16 + index % 16, col = (int)((spread / 7 + 17) % (N / 16)) * 16 + index / 16;
        double sum = 0, magnitude = 0;
        for (int x = 0; x < K; ++x) {
            const double term = bf16_value(host_a[(size_t)row * K + x]) * bf16_value(host_b[(size_t)col * K + x]);
            sum += term;
            magnitude += std::fabs(term);
        }
        worst = std::max(worst, std::fabs(sum - result[(size_t)row * N + col]) / (magnitude + 1e-30));
    }
    printf("matrix_check: %d outputs, largest difference %.2e of the sum of the products' sizes\n", CHECKED, worst);
    fflush(stdout);
    if (!(worst < 1e-3)) {
        printf("FAILED matrix check: the product differs from the one in double precision by %.2e of its size: the layout of the instruction's operands is not this card's\n", worst);
        return 1;
    }
    hipEvent_t begin, end;
    OK(hipEventCreate(&begin));
    OK(hipEventCreate(&end));
    for (int warm = 0; warm < 2; ++warm) product<<<grid, THREADS>>>(a, b, c, M, N, K);
    OK(hipDeviceSynchronize());
    std::vector<double> rates;
    for (int pass = 0; pass < PASSES; ++pass) {
        OK(hipEventRecord(begin));
        for (int launch = 0; launch < PER_PASS; ++launch) product<<<grid, THREADS>>>(a, b, c, M, N, K);
        OK(hipEventRecord(end));
        OK(hipEventSynchronize(end));
        float ms = 0;
        OK(hipEventElapsedTime(&ms, begin, end));
        rates.push_back(2.0 * M * N * K * PER_PASS / (ms * 1e-3) / 1e12);
    }
    std::sort(rates.begin(), rates.end());
    printf("matrix_tflops: median %.1f TFLOP/s best %.1f (bf16 %dx%dx%d, %d passes of %d products)\n", rates[rates.size() / 2], rates.back(), M, N, K, PASSES, PER_PASS);
    fflush(stdout);
    OK(hipFree(a));
    OK(hipFree(b));
    OK(hipFree(c));
    return 0;
}
