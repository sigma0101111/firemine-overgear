// The example of a kernel bench (overgear/native/kernbench.hpp): a matrix times the vectors of `tokens` tokens, y[t][r] = sum_k w[r][k] * x[t][k], the old kernel (one thread a row, every
// thread walking its own row of the matrix) against the new one (one wave a row, the lanes reading neighbouring floats, the partial sums joined with shuffles). It is small on purpose:
// copy it, replace the two kernels and the reference by the idea's, keep the shape of `main`.
//
//   scripts/overgear kernel <slug> overgear/native/kernbench-example.hip --shapes tokens=1,2,4,8
//
// The shape of the model's matrix is `--set rows=N --set k=N` of the program (the defaults are 4096 rows of 3072): a bench is timed at the shapes that the profile of the part names.
// To time an engine's own kernels as the old side, link its library and give the compiler its include paths and defines: `--link <build>/lib<engine>.a --cflag=-I<tree>/include ...`.
// The program prints one JSON line a shape on stdout and nothing else (overgear reads it); it never runs outside the GPU hold of `scripts/overgear kernel`.
#include "kernbench.hpp"

// OLD: thread r of the grid computes row r for token blockIdx.y.
__global__ void rows_old(const float* w, const float* x, float* y, int rows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (row >= rows) return;
    const float* wr = w + static_cast<size_t>(row) * k;
    const float* xt = x + static_cast<size_t>(token) * k;
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum += wr[i] * xt[i];
    y[static_cast<size_t>(token) * rows + row] = sum;
}

// NEW: a wave computes one row for token blockIdx.y; its lanes read k / warpSize neighbouring floats apiece and the partial sums are joined with shuffles.
__global__ void rows_new(const float* w, const float* x, float* y, int rows, int k) {
    const int lane = threadIdx.x % warpSize;
    const int wave = threadIdx.x / warpSize;
    const int row = blockIdx.x * (blockDim.x / warpSize) + wave;
    const int token = blockIdx.y;
    if (row >= rows) return;  // a whole wave leaves together: nothing below needs the block
    const float* wr = w + static_cast<size_t>(row) * k;
    const float* xt = x + static_cast<size_t>(token) * k;
    float sum = 0.f;
    for (int i = lane; i < k; i += warpSize) sum += wr[i] * xt[i];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset);
    if (lane == 0) y[static_cast<size_t>(token) * rows + row] = sum;
}

int main(int argc, char** argv) {
    kernbench::Bench bench(argc, argv, "tokens", {1, 2, 4, 8});
    const int rows = static_cast<int>(bench.get("rows", 4096)), k = static_cast<int>(bench.get("k", 3072));
    int wave = 0;  // 32 on gfx11, 64 on gfx9: the new kernel's blocks of 256 threads hold 256 / wave rows
    KERNBENCH_OK(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0));
    const int rows_a_block = 256 / wave;
    const std::vector<float> w_host = kernbench::normal_floats(static_cast<size_t>(rows) * k, bench.seed(), 0.05);
    kernbench::Buffer<float> w(w_host);
    return bench.run([&](kernbench::Bench& b, long tokens) {
        const int t = static_cast<int>(tokens);
        const std::vector<float> x_host = kernbench::normal_floats(static_cast<size_t>(t) * k, bench.seed() + 1);
        kernbench::Buffer<float> x(x_host), y_old(static_cast<size_t>(t) * rows), y_new(static_cast<size_t>(t) * rows);

        // The reference, in double precision, on the CPU.
        std::vector<double> reference(static_cast<size_t>(t) * rows);
        for (int token = 0; token < t; ++token)
            for (int row = 0; row < rows; ++row) {
                double sum = 0;
                for (int i = 0; i < k; ++i) sum += static_cast<double>(w_host[static_cast<size_t>(row) * k + i]) * x_host[static_cast<size_t>(token) * k + i];
                reference[static_cast<size_t>(token) * rows + row] = sum;
            }

        kernbench::Sides sides;
        sides.old_launch = [&] { rows_old<<<dim3((rows + 255) / 256, t), 256>>>(w.get(), x.get(), y_old.get(), rows, k); };
        sides.new_launch = [&] { rows_new<<<dim3((rows + rows_a_block - 1) / rows_a_block, t), 256>>>(w.get(), x.get(), y_new.get(), rows, k); };
        sides.old_output = [&] { return kernbench::to_double(y_old.download()); };
        sides.new_output = [&] { return kernbench::to_double(y_new.download()); };
        sides.reference = reference;
        sides.flops = 2.0 * t * rows * k;
        sides.bytes = 4.0 * (static_cast<double>(rows) * k + static_cast<double>(t) * k + static_cast<double>(t) * rows);
        b.row(sides);
    });
}
