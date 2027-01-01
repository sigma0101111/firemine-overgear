// libkprof.so, loaded with LD_PRELOAD into a HIP program: writes every kernel the card ran, with its begin and end, through roctracer (ROCm's tracer; the machine has no rocprof).
// KPROF_OUT=FILE: binary records {u32 name, u32 queue, u64 begin_ns, u64 end_ns}; the names are lines of FILE.names. Copies are named by their operation.
// Without KPROF_OUT it does nothing. overgear builds it on demand (overgear/nemoprofile.py `kprof_library`: hipcc -O2 -shared -fPIC, linked with roctracer64) and the profile of
// strata-nemochonk loads it into the engine of its `kprof` companion; overgear/nemoprofile.py reads the file (`read_records`, `decode_window`, `kernel_profile`).
// roctracer's buffer is flushed every two seconds and when it fills: the last two seconds of a run that is killed are not in the file, and a flush shows as a stall in the engine's own timers.
#include <roctracer/roctracer.h>
#include <roctracer/roctracer_hip.h>
#include <roctracer/roctracer_ext.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <chrono>
#include <unordered_map>
namespace {
struct Rec { uint32_t name, queue; uint64_t begin, end; };
FILE *out = nullptr, *names = nullptr; std::mutex mu; std::unordered_map<std::string, uint32_t> ids;
void on_records(const char* begin, const char* end, void*) {
    std::lock_guard<std::mutex> lk(mu);
    const auto* r = reinterpret_cast<const roctracer_record_t*>(begin);
    const auto* e = reinterpret_cast<const roctracer_record_t*>(end);
    while (r < e) {
        const char* op = roctracer_op_string(r->domain, r->op, r->kind);
        const std::string n = (r->op == HIP_OP_ID_DISPATCH && r->kernel_name) ? r->kernel_name : std::string("[") + (op ? op : "?") + "]";
        auto it = ids.find(n);
        if (it == ids.end()) { it = ids.emplace(n, (uint32_t)ids.size()).first; fprintf(names, "%s\n", n.c_str()); fflush(names); }
        const Rec x{it->second, (uint32_t)r->queue_id, r->begin_ns, r->end_ns};
        fwrite(&x, sizeof x, 1, out);
        if (roctracer_next_record(r, &r) != ROCTRACER_STATUS_SUCCESS) break;
    }
    fflush(out);
}
struct Start {
    Start() {
        const char* p = getenv("KPROF_OUT");
        if (!p) return;
        out = fopen(p, "wb"); names = fopen((std::string(p) + ".names").c_str(), "w");
        if (!out || !names) return;
        roctracer_properties_t prop{}; prop.buffer_size = 1 << 20; prop.buffer_callback_fun = on_records;
        if (roctracer_open_pool(&prop) != ROCTRACER_STATUS_SUCCESS || roctracer_enable_domain_activity(ACTIVITY_DOMAIN_HIP_OPS) != ROCTRACER_STATUS_SUCCESS) { fprintf(stderr, "kprof: %s\n", roctracer_error_string()); return; }
        std::thread([] { for (;;) { std::this_thread::sleep_for(std::chrono::seconds(2)); roctracer_flush_activity(); } }).detach();
        fprintf(stderr, "kprof: writing %s\n", p);
    }
} start;
}
