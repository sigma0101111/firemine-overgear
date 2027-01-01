// kernbench.hpp: time and check one GPU kernel alone, the old one against the new one (overgear's `scripts/overgear kernel`, overgear/kernel.py).
//
// A program that includes this header is the bench of one idea for a kernel: it makes the buffers of the model's shapes from a seed, launches the old kernel and the new one,
// times both (warm-up, then samples with the queue drained and the old and the new alternating, so that a drifting clock falls on both), and compares both outputs with a
// reference in double precision that the program computes on the CPU. For each shape of a list (`--shapes tokens=1,2,4,8`) it prints ONE JSON line to stdout and nothing else:
//
//   {"shape":{"tokens":4},"old":{"median_us":..,"min_us":..,"max_us":..,"spread":..,"runs":15,"inner":8,"tflops":..,"gbps":..},"new":{...},
//    "old_error":{"max_abs":..,"max_rel":..},"new_error":{...},"between":{"max_abs":..,"max_rel":..,"identical":false},"ref_max":..,"tolerance":..}
//
// `median_us` is the time of ONE launch (a sample is `inner` launches back to back over `inner`); `spread` is (max - min) over the median of the samples. `*_error` is the
// largest absolute and relative distance of that side's output from the reference (`max_rel` is taken against the larger of |reference| and `rel_floor` times the largest
// |reference|, so that an element near zero is not a relative error of nothing); `null` stands for a figure that is not finite. `between` is old against new. What the words
// `same results` and `other results` mean is overgear/kernel.py's rule over these figures; this header only measures. Everything else (progress, errors) goes to stderr,
// and a failed call of the HIP runtime ends the program with code 2.
//
// Names: everything is in the namespace `kernbench` and the macro is `KERNBENCH_OK`, so that the header can be included beside an engine's own headers. It holds no device code and
// no `main`. The example, overgear/native/kernbench-example.hip, is the shape of a program; a program that links an engine's own kernels is built with `--link` and `--cflag`
// (`scripts/overgear kernel`).
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace kernbench {

// ------------------------------------------------------------------ errors

[[noreturn]] inline void fail(const std::string& what) {
    std::fprintf(stderr, "kernbench: %s\n", what.c_str());
    std::exit(2);
}

inline void check(hipError_t error, const char* what, const char* file, int line) {
    if (error != hipSuccess) fail(std::string(what) + " failed at " + file + ":" + std::to_string(line) + ": " + hipGetErrorString(error));
}

}  // namespace kernbench

#define KERNBENCH_OK(call) ::kernbench::check((call), #call, __FILE__, __LINE__)

namespace kernbench {

// ------------------------------------------------------------------ data from a seed

// splitmix64: the same numbers on every machine and every standard library (std::normal_distribution is not).
class Rng {
public:
    explicit Rng(uint64_t seed) : state_(seed) {}
    uint64_t next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // In [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    // Standard normal (Box-Muller).
    double normal() {
        const double u1 = 1.0 - uniform(), u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }

private:
    uint64_t state_;
};

inline std::vector<float> normal_floats(size_t count, uint64_t seed, double stddev = 1.0) {
    Rng rng(seed);
    std::vector<float> out(count);
    for (float& x : out) x = static_cast<float>(rng.normal() * stddev);
    return out;
}

inline std::vector<float> uniform_floats(size_t count, uint64_t seed, double low = 0.0, double high = 1.0) {
    Rng rng(seed);
    std::vector<float> out(count);
    for (float& x : out) x = static_cast<float>(low + (high - low) * rng.uniform());
    return out;
}

inline std::vector<uint8_t> random_bytes(size_t count, uint64_t seed) {
    Rng rng(seed);
    std::vector<uint8_t> out(count);
    for (uint8_t& b : out) b = static_cast<uint8_t>(rng.next());
    return out;
}

inline std::vector<double> to_double(const std::vector<float>& values) { return std::vector<double>(values.begin(), values.end()); }

// bfloat16 as it is stored (the high half of a float32), to double.
inline double bf16_to_double(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &word, 4);
    return value;
}

// A buffer on the card, zeroed, freed with it.
template <typename T>
class Buffer {
public:
    explicit Buffer(size_t count) : count_(count) {
        KERNBENCH_OK(hipMalloc(reinterpret_cast<void**>(&data_), std::max<size_t>(count, 1) * sizeof(T)));
        KERNBENCH_OK(hipMemset(data_, 0, std::max<size_t>(count, 1) * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) { upload(host); }
    ~Buffer() {
        if (data_ != nullptr) (void)hipFree(data_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* get() const { return data_; }
    size_t size() const { return count_; }
    void upload(const std::vector<T>& host) {
        if (host.size() != count_) fail("upload of " + std::to_string(host.size()) + " elements into a buffer of " + std::to_string(count_));
        KERNBENCH_OK(hipMemcpy(data_, host.data(), count_ * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(count_);
        KERNBENCH_OK(hipDeviceSynchronize());
        KERNBENCH_OK(hipMemcpy(host.data(), data_, count_ * sizeof(T), hipMemcpyDeviceToHost));
        return host;
    }
    void zero() { KERNBENCH_OK(hipMemset(data_, 0, std::max<size_t>(count_, 1) * sizeof(T))); }

private:
    T* data_ = nullptr;
    size_t count_;
};

// ------------------------------------------------------------------ the timing

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

struct Timing {
    double median_us = 0, min_us = 0, max_us = 0, spread = 0;
    int runs = 0, inner = 0;
};

// Samples of the old and the new launch, alternating (old first on the even samples, new first on the odd ones). A sample drains the queue, runs `reset` (not timed), then times `inner`
// launches back to back with events and divides by `inner`. The first `warmup` samples of each side are thrown away.
inline void time_pair(const std::function<void()>& old_launch, const std::function<void()>& new_launch, const std::function<void()>& reset, int warmup, int runs, int inner, Timing* out_old,
                      Timing* out_new) {
    hipEvent_t start, stop;
    KERNBENCH_OK(hipEventCreate(&start));
    KERNBENCH_OK(hipEventCreate(&stop));
    const std::function<void()>* sides[2] = {&old_launch, &new_launch};
    std::vector<double> samples[2];
    for (int sample = -warmup; sample < runs; ++sample) {
        for (int turn = 0; turn < 2; ++turn) {
            const int side = (sample & 1) ? 1 - turn : turn;
            if (reset) reset();
            KERNBENCH_OK(hipDeviceSynchronize());
            KERNBENCH_OK(hipEventRecord(start));
            for (int i = 0; i < inner; ++i) (*sides[side])();
            KERNBENCH_OK(hipEventRecord(stop));
            KERNBENCH_OK(hipEventSynchronize(stop));
            KERNBENCH_OK(hipGetLastError());
            float ms = 0;
            KERNBENCH_OK(hipEventElapsedTime(&ms, start, stop));
            if (sample >= 0) samples[side].push_back(1000.0 * ms / inner);
        }
    }
    KERNBENCH_OK(hipEventDestroy(start));
    KERNBENCH_OK(hipEventDestroy(stop));
    Timing* found[2] = {out_old, out_new};
    for (int side = 0; side < 2; ++side) {
        Timing& t = *found[side];
        t.median_us = median(samples[side]);
        t.min_us = *std::min_element(samples[side].begin(), samples[side].end());
        t.max_us = *std::max_element(samples[side].begin(), samples[side].end());
        t.spread = t.median_us > 0 ? (t.max_us - t.min_us) / t.median_us : 0;
        t.runs = runs;
        t.inner = inner;
    }
}

// ------------------------------------------------------------------ the comparison

struct Error {
    double max_abs = 0, max_rel = 0;
    bool finite = true;
};

inline double max_abs_of(const std::vector<double>& values) {
    double most = 0;
    for (double v : values)
        if (std::isfinite(v)) most = std::max(most, std::fabs(v));
    return most;
}

// The largest absolute and relative distance of `out` from `reference`. The relative one is against max(|reference|, rel_floor * `scale`), `scale` being the largest |reference|.
inline Error compare(const std::vector<double>& reference, const std::vector<double>& out, double scale, double rel_floor = 1e-3) {
    if (reference.size() != out.size()) fail("an output of " + std::to_string(out.size()) + " elements against a reference of " + std::to_string(reference.size()));
    Error error;
    const double floor = std::max(rel_floor * scale, 1e-300);
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            error.finite = false;
            continue;
        }
        const double distance = std::fabs(out[i] - reference[i]);
        error.max_abs = std::max(error.max_abs, distance);
        error.max_rel = std::max(error.max_rel, distance / std::max(std::fabs(reference[i]), floor));
    }
    return error;
}

// ------------------------------------------------------------------ the table

// What a shape gives the harness. `old_launch` and `new_launch` enqueue ONE launch of that side (the kernels of one layer, say) on the default stream and do not synchronize. `reset` is
// optional: it runs before each sample and before each result run (an accumulator to be zeroed). `old_output` and `new_output` return the output as doubles after one launch of that side.
// `reference` is the same output computed in double precision by the program itself. `flops` and `bytes` are the work and the traffic of one launch (0: not told, no rate is printed).
// `tolerance` is the relative distance, to the largest |reference|, that a result may be from it and still be said to be the same (kernel.py's rule): 1e-5 fits float32 sums made in another
// order; a bfloat16 output needs its own.
struct Sides {
    std::function<void()> old_launch, new_launch, reset;
    std::function<std::vector<double>()> old_output, new_output;
    std::vector<double> reference;
    double flops = 0, bytes = 0;
    double tolerance = 1e-5;
};

class Bench {
public:
    // `axis` is the name of what the shapes count (`tokens`), `defaults` the shapes of a run with no `--shapes`. Options: `--shapes <axis>=a,b,c`, `--runs N` (15), `--warmup N` (3),
    // `--inner N` (8), `--seed N` (1), `--set name=value` (values that the program reads with `get`: the model's own dimensions).
    Bench(int argc, char** argv, const std::string& axis, std::vector<long> defaults) : axis_(axis), values_(std::move(defaults)) {
        for (int i = 1; i < argc; ++i) {
            const std::string word = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) fail("the option " + word + " needs a value");
                return argv[++i];
            };
            if (word == "--shapes") {
                shapes(value());
            } else if (word == "--runs") {
                runs_ = whole(word, value(), 1);
            } else if (word == "--warmup") {
                warmup_ = whole(word, value(), 0);
            } else if (word == "--inner") {
                inner_ = whole(word, value(), 1);
            } else if (word == "--seed") {
                seed_ = static_cast<uint64_t>(whole(word, value(), 0));
            } else if (word == "--set") {
                const std::string text = value();
                const size_t equals = text.find('=');
                if (equals == std::string::npos || equals == 0) fail("--set wants name=value, not " + text);
                set_[text.substr(0, equals)] = whole("--set " + text.substr(0, equals), text.substr(equals + 1), 0);
            } else {
                fail("unknown option " + word + " (the options are --shapes " + axis_ + "=a,b,c --runs N --warmup N --inner N --seed N --set name=value)");
            }
        }
        if (values_.empty()) fail("no shapes to time");
    }

    // A value given with `--set`, else `fallback`.
    long get(const std::string& name, long fallback) const {
        const auto found = set_.find(name);
        return found == set_.end() ? fallback : found->second;
    }
    uint64_t seed() const { return seed_; }
    const std::string& axis() const { return axis_; }

    // The current shape is measured and printed: call it once from the body of `run`, while the buffers of the shape are alive.
    void row(const Sides& s) {
        if (!s.old_launch || !s.new_launch || !s.old_output || !s.new_output) fail("a shape needs old_launch, new_launch, old_output and new_output");
        if (s.reference.empty()) fail("a shape needs a reference in double precision: the results of the two kernels are compared with it");
        std::vector<double> old_out, new_out;
        if (s.reset) s.reset();
        s.old_launch();
        KERNBENCH_OK(hipDeviceSynchronize());
        KERNBENCH_OK(hipGetLastError());
        old_out = s.old_output();
        if (s.reset) s.reset();
        s.new_launch();
        KERNBENCH_OK(hipDeviceSynchronize());
        KERNBENCH_OK(hipGetLastError());
        new_out = s.new_output();
        const double scale = max_abs_of(s.reference);
        const Error old_error = compare(s.reference, old_out, scale), new_error = compare(s.reference, new_out, scale);
        const Error between = compare(old_out, new_out, max_abs_of(old_out));
        const bool identical = old_out == new_out;
        Timing old_time, new_time;
        time_pair(s.old_launch, s.new_launch, s.reset, warmup_, runs_, inner_, &old_time, &new_time);
        std::printf("{\"shape\":{\"%s\":%ld},\"old\":", axis_.c_str(), current_);
        print_timing(old_time, s);
        std::printf(",\"new\":");
        print_timing(new_time, s);
        std::printf(",\"old_error\":");
        print_error(old_error);
        std::printf(",\"new_error\":");
        print_error(new_error);
        std::printf(",\"between\":");
        print_error(between, &identical);
        std::printf(",\"ref_max\":");
        print_number(scale);
        std::printf(",\"tolerance\":");
        print_number(s.tolerance);
        std::printf("}\n");
        std::fflush(stdout);
        ++rows_;
    }

    // Calls `body(bench, value)` for each shape; the body makes the buffers of the shape and calls `row` once. The exit code of `main`.
    int run(const std::function<void(Bench&, long)>& body) {
        for (long value : values_) {
            current_ = value;
            const int before = rows_;
            std::fprintf(stderr, "kernbench: %s=%ld\n", axis_.c_str(), value);
            body(*this, value);
            if (rows_ != before + 1) fail("the body of a shape must call row() once, and it called it " + std::to_string(rows_ - before) + " times");
        }
        return 0;
    }

private:
    static long whole(const std::string& what, const std::string& text, long least) {
        char* end = nullptr;
        const long value = std::strtol(text.c_str(), &end, 10);
        if (text.empty() || *end != '\0' || value < least) fail(what + " wants a whole number of " + std::to_string(least) + " or more, not '" + text + "'");
        return value;
    }

    void shapes(const std::string& text) {
        const size_t equals = text.find('=');
        if (equals == std::string::npos || text.substr(0, equals) != axis_) fail("this program's shapes are counted in '" + axis_ + "': --shapes " + axis_ + "=1,2,4, not '" + text + "'");
        values_.clear();
        size_t at = equals + 1;
        while (at <= text.size()) {
            size_t comma = text.find(',', at);
            if (comma == std::string::npos) comma = text.size();
            values_.push_back(whole("--shapes", text.substr(at, comma - at), 1));
            at = comma + 1;
        }
    }

    static void print_number(double value) {
        if (std::isfinite(value)) {
            std::printf("%.9g", value);
        } else {
            std::printf("null");
        }
    }

    static void print_error(const Error& error, const bool* identical = nullptr) {
        std::printf("{\"max_abs\":");
        if (error.finite) {
            print_number(error.max_abs);
        } else {
            std::printf("null");
        }
        std::printf(",\"max_rel\":");
        if (error.finite) {
            print_number(error.max_rel);
        } else {
            std::printf("null");
        }
        if (identical != nullptr) std::printf(",\"identical\":%s", *identical ? "true" : "false");
        std::printf("}");
    }

    static void print_timing(const Timing& t, const Sides& s) {
        std::printf("{\"median_us\":%.6g,\"min_us\":%.6g,\"max_us\":%.6g,\"spread\":%.4g,\"runs\":%d,\"inner\":%d,\"tflops\":", t.median_us, t.min_us, t.max_us, t.spread, t.runs, t.inner);
        if (s.flops > 0 && t.median_us > 0) {
            print_number(s.flops / (t.median_us * 1e-6) / 1e12);
        } else {
            std::printf("null");
        }
        std::printf(",\"gbps\":");
        if (s.bytes > 0 && t.median_us > 0) {
            print_number(s.bytes / (t.median_us * 1e-6) / 1e9);
        } else {
            std::printf("null");
        }
        std::printf("}");
    }

    std::string axis_;
    std::vector<long> values_;
    int runs_ = 15, warmup_ = 3, inner_ = 8, rows_ = 0;
    uint64_t seed_ = 1;
    long current_ = 0;
    std::map<std::string, long> set_;
};

}  // namespace kernbench
