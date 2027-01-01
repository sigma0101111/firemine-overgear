// ktrace.cpp - LD_PRELOAD kernel timeline for a HIP program through roctracer (2026-11-25, strata-inkling decode study).
// Records every kernel dispatch (also those a hipGraph launches), and at exit prints, for the LAST `KTRACE_TOKENS` tokens' worth of kernels
// (a token = the span from one `k_embed_lookup` to the next), per kernel name: calls per token, mean/total microseconds per token, plus the
// per-token kernel-busy time, the wall span first-begin..last-end and so the idle gap between kernels.
//   LD_PRELOAD=./libktrace.so KTRACE_TOKENS=64 strata-inkling --bench ...      (stdout of the program is untouched, the table goes to stderr)
// Build (ROCm's hipcc finds roctracer's header and library by itself):
//   hipcc -O2 -std=c++17 -fPIC -shared -o libktrace.so ktrace.cpp -lroctracer64
// Environment: KTRACE_TOKENS (how many tokens to average, default 64), KTRACE_MARK (the kernel that starts a token, default
// k_embed_lookup), KTRACE_DUMP=1 (also print the kernels of the last token in order, "[ktrace-seq] index start_us dur_us idle_us name").
#include <roctracer/roctracer.h>
#include <roctracer/roctracer_hip.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct Rec { uint64_t b, e; std::string name; };
std::vector<Rec> g_recs;
std::mutex g_mu;

void on_buffer(const char* begin, const char* end, void*) {
    const roctracer_record_t* r = reinterpret_cast<const roctracer_record_t*>(begin);
    const roctracer_record_t* stop = reinterpret_cast<const roctracer_record_t*>(end);
    std::lock_guard<std::mutex> lk(g_mu);
    while (r < stop) {
        if (r->domain == ACTIVITY_DOMAIN_HIP_OPS && r->op == HIP_OP_ID_DISPATCH && r->kernel_name != nullptr) {
            g_recs.push_back({r->begin_ns, r->end_ns, r->kernel_name});
        }
        roctracer_next_record(r, &r);
    }
}

std::string short_name(const std::string& n) {
    // "void strata::...::k_name<A, B>(args)" -> "k_name<A, B>"  (template arguments hold spaces and "::", so scan at depth 0)
    int depth = 0;
    size_t par = std::string::npos;
    for (size_t i = 0; i < n.size(); ++i) {
        if (n[i] == '<') ++depth;
        else if (n[i] == '>') --depth;
        else if (n[i] == '(' && depth == 0) { par = i; break; }
    }
    std::string s = (par == std::string::npos) ? n : n.substr(0, par);
    depth = 0;
    size_t cut = 0;   // start of the name: after the last depth-0 space or "::"
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '<') ++depth;
        else if (s[i] == '>') --depth;
        else if (depth == 0 && s[i] == ' ') cut = i + 1;
        else if (depth == 0 && s[i] == ':' && i + 1 < s.size() && s[i + 1] == ':') cut = i + 2;
    }
    return s.substr(cut);
}

void report() {
    roctracer_flush_activity();
    std::lock_guard<std::mutex> lk(g_mu);
    std::sort(g_recs.begin(), g_recs.end(), [](const Rec& a, const Rec& b) { return a.b < b.b; });
    const char* marker_env = std::getenv("KTRACE_MARK");
    const std::string marker = marker_env ? marker_env : "k_embed_lookup";
    const int want = std::getenv("KTRACE_TOKENS") ? std::atoi(std::getenv("KTRACE_TOKENS")) : 64;
    std::vector<size_t> starts;
    for (size_t i = 0; i < g_recs.size(); ++i) if (short_name(g_recs[i].name).rfind(marker, 0) == 0) starts.push_back(i);
    if (starts.size() < 3) { std::fprintf(stderr, "[ktrace] %zu kernels, %zu token markers: not enough\n", g_recs.size(), starts.size()); return; }
    // tokens = spans between consecutive markers; use the last `want` complete ones
    const size_t n_tok = std::min<size_t>(want, starts.size() - 1);
    const size_t first = starts.size() - 1 - n_tok;
    struct Agg { double us = 0; size_t calls = 0; };
    std::map<std::string, Agg> agg;
    double busy = 0, span = 0;
    size_t kernels = 0;
    for (size_t t = first; t < first + n_tok; ++t) {
        const size_t a = starts[t], b = starts[t + 1];
        for (size_t i = a; i < b; ++i) {
            const double us = (g_recs[i].e - g_recs[i].b) / 1000.0;
            Agg& g = agg[short_name(g_recs[i].name)];
            g.us += us; ++g.calls; busy += us; ++kernels;
        }
        span += (g_recs[starts[t + 1]].b - g_recs[a].b) / 1000.0;   // marker to marker: the token period incl. host time between graph launches
    }
    if (std::getenv("KTRACE_DUMP")) {   // the kernels of the last complete token, in order: index, start offset (us), duration (us), idle before it (us), name
        const size_t a = starts[starts.size() - 2], b = starts[starts.size() - 1];
        for (size_t i = a; i < b; ++i) {
            const double gap = (i == a) ? 0.0 : (double(g_recs[i].b) - double(g_recs[i - 1].e)) / 1000.0;
            std::fprintf(stderr, "[ktrace-seq] %4zu %9.2f %8.2f %7.2f %s\n", i - a, (g_recs[i].b - g_recs[a].b) / 1000.0, (g_recs[i].e - g_recs[i].b) / 1000.0, gap, short_name(g_recs[i].name).c_str());
        }
    }
    std::vector<std::pair<std::string, Agg>> v(agg.begin(), agg.end());
    std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.second.us > y.second.us; });
    std::fprintf(stderr, "[ktrace] %zu tokens: %.1f kernels/token, kernel busy %.3f ms/token, token period %.3f ms (idle between kernels %.3f ms = %.1f us per kernel)\n",
                 n_tok, double(kernels) / n_tok, busy / n_tok / 1000.0, span / n_tok / 1000.0, (span - busy) / n_tok / 1000.0,
                 (span - busy) / double(kernels));
    std::fprintf(stderr, "[ktrace] %-58s %8s %10s %10s\n", "kernel", "calls/tok", "us/call", "ms/token");
    for (const auto& kv : v)
        std::fprintf(stderr, "[ktrace] %-58.58s %8.1f %10.2f %10.3f\n", kv.first.c_str(), double(kv.second.calls) / n_tok, kv.second.us / kv.second.calls, kv.second.us / n_tok / 1000.0);
}

struct Init {
    Init() {
        roctracer_properties_t p{};
        p.buffer_size = 1 << 22;
        p.buffer_callback_fun = on_buffer;
        if (roctracer_open_pool(&p) != ROCTRACER_STATUS_SUCCESS) { std::fprintf(stderr, "[ktrace] open_pool failed: %s\n", roctracer_error_string()); return; }
        if (roctracer_enable_op_activity(ACTIVITY_DOMAIN_HIP_OPS, HIP_OP_ID_DISPATCH) != ROCTRACER_STATUS_SUCCESS)
            std::fprintf(stderr, "[ktrace] enable failed: %s\n", roctracer_error_string());
    }
    ~Init() { report(); }
} g_init;

}  // namespace
