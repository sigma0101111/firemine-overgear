// What a launch costs the card: the time from the end of one small kernel to the begin of the next that waits for it on the same queue. `gap` prints
//   launch_gap: median 2.4 us best 2.3 (2000 dependent kernels of one stream, 5 passes, the kernels' own clock)
// The median is of the passes' medians and the best is the smallest of them. overgear/machine.py builds this file with hipcc and reads that line; it is run only inside the GPU hold, on a
// card that holds no engine.
//
// What it measures: every kernel of a stream starts when the one before it has ended, and each of ours reads the card's constant clock (`wall_clock64`, 100 MHz on the RX 7900 XTX) when
// it begins and just before it ends and writes both down. The gap is a kernel's begin less the end of the one before it: what the queue's barrier, the flush at the end of a kernel and the
// start of the next wave cost, from the card's side. A spinning kernel holds the queue while the host fills it, so the card never waits for the host's launches (the figure would be the
// host's cost, 3 to 5 us a launch, if it did). What it does not measure: the host's cost of a launch, a graph's replay, a kernel with a large grid or many arguments (the gap of those is
// the same plus what their own start costs), and the time that the profiler's records show between kernels, which has its own start and end.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define OK(call) do { hipError_t e = (call); if (e != hipSuccess) { printf("FAILED %s: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

static const int KERNELS = 2000, PASSES = 5, WARM = 20;

// Holds the queue for `ticks` of the constant clock.
__global__ void hold(unsigned long long ticks) {
    const unsigned long long begin = wall_clock64();
    while (wall_clock64() - begin < ticks) {}
}

__global__ void tiny(unsigned long long* stamps, int index, const float* in, float* out, int n, float x) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned long long begin = wall_clock64();
        out[0] = in[0] + x + (float)n;
        const unsigned long long end = wall_clock64();
        stamps[2 * index] = begin;
        stamps[2 * index + 1] = end;
    }
}

int main() {
    int khz = 0;
    OK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    if (khz <= 0) {
        printf("FAILED hipDeviceAttributeWallClockRate: the device does not say the rate of its constant clock\n");
        return 1;
    }
    const double ns_a_tick = 1e6 / khz;
    unsigned long long* stamps = nullptr;
    float *in = nullptr, *out = nullptr;
    OK(hipMalloc(&stamps, (size_t)KERNELS * 16));
    OK(hipMalloc(&in, 4096));
    OK(hipMalloc(&out, 4096));
    OK(hipMemset(in, 0, 4096));
    std::vector<unsigned long long> host((size_t)KERNELS * 2);
    std::vector<double> medians;
    const unsigned long long holding = (unsigned long long)(0.05 * khz * 1e3);  // 50 ms: the host queues 2000 launches in a few
    for (int pass = 0; pass < PASSES + 1; ++pass) {
        hold<<<1, 1>>>(holding);
        for (int index = 0; index < KERNELS; ++index) tiny<<<1, 64>>>(stamps, index, in, out, index, 2.0f);
        OK(hipGetLastError());
        OK(hipDeviceSynchronize());
        OK(hipMemcpy(host.data(), stamps, host.size() * 8, hipMemcpyDeviceToHost));
        if (pass == 0) continue;  // the first pass builds the module and warms the caches
        std::vector<double> gaps;
        for (int index = WARM; index + 1 < KERNELS; ++index) gaps.push_back((double)(long long)(host[2 * (index + 1)] - host[2 * index + 1]) * ns_a_tick / 1000.0);
        std::sort(gaps.begin(), gaps.end());
        medians.push_back(gaps[gaps.size() / 2]);
    }
    std::sort(medians.begin(), medians.end());
    printf("launch_gap: median %.2f us best %.2f (%d dependent kernels of one stream, %d passes, the kernels' own clock)\n", medians[medians.size() / 2], medians.front(), KERNELS, PASSES);
    fflush(stdout);
    OK(hipFree(stamps));
    OK(hipFree(in));
    OK(hipFree(out));
    return 0;
}
