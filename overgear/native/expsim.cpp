// The simulator of `overgear experts simulate` for long traces: the same rules as overgear/experts.py (`_python_counts`), which says what they are, and the same counts to the integer.
//
//   expsim TRACE SLOTS < RULES        SLOTS is the number of slots of each layer to simulate, 0 for the trace's own
//
// TRACE is a file of `--expert-trace` (overgear/experts.py describes the format), already checked by the Python reader: a torn last record is left out here as there. A rule is one line of the
// standard input, `kind promote half times more moves chunk_moves stamp` (kind 0 the engine's LRU, 1 heat, 2 never moves, 3 future: heat is the uses in the next `half` rows of the layer), and the answer is one line for each rule in the same order,
// `cold moves steps looks hits`: the integers that the rows of the table are made from. It started as the lab's sim3.cpp (2026-12-19), whose table on a real trace the C++ and the Python reproduce.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>

struct Call { int layer, T; size_t at; };
static std::vector<uint16_t> ids;
static std::vector<Call> calls;
static std::map<int, std::vector<int>> start;
static int K = 1, E = 1;
static const int DECODE_ROWS = 32;
static const int HALVING_ROWS = 128;
static const uint64_t STALE_USES = 40;

static bool load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    int32_t h[4];
    while (fread(h, 4, 4, f) == 4) {
        if (h[0] & (1 << 30)) {
            std::vector<uint16_t> v(h[1]);
            if (fread(v.data(), 2, v.size(), f) != v.size()) break;
            auto& s = start[h[0] & 0xffff];
            for (auto x : v) s.push_back(x == 65535 ? -1 : x);
            E = h[3];
            continue;
        }
        K = h[2];
        size_t n = (size_t)h[1] * K, at = ids.size();
        ids.resize(at + n);
        if (fread(&ids[at], 2, n, f) != n) { ids.resize(at); break; }
        calls.push_back({h[0], h[1], at});
    }
    fclose(f);
    return true;
}

struct Layer { std::vector<int> slot_of, in; std::vector<double> heat; std::vector<uint64_t> last; std::vector<uint32_t> hits; uint64_t clock = 0, rows = 0; };
struct Rule { int kind, promote; double half, times, more; int moves, chunk_moves, stamp; };
// the window of kind 3 over one layer: `order` are its calls in order, `lo` to `hi` (excluded) the calls after the current one, `rows` their rows
struct Ahead { std::vector<size_t> order; size_t now = 0, lo = 0, hi = 0; uint64_t rows = 0; };

static void run(const Rule& r, int slots_override) {
    std::map<int, Layer> L;
    uint64_t cold = 0, promo = 0, steps = 0, looks = 0, hit = 0;
    for (auto& [l, s] : start) {
        Layer& y = L[l];
        y.slot_of.assign(E, -1);
        y.in = s;
        if (slots_override > 0) y.in.resize(slots_override, -1);
        y.heat.assign(E, 0);
        y.last.assign(y.in.size(), 0);
        y.hits.assign(E, 0);
        for (size_t i = 0; i < y.in.size(); ++i) if (y.in[i] >= 0) y.slot_of[y.in[i]] = (int)i;
    }
    std::map<int, Ahead> A;
    if (r.kind == 3) for (size_t i = 0; i < calls.size(); ++i) A[calls[i].layer].order.push_back(i);
    auto uses = [&](Layer& y, const Call& q, double sign) {
        for (int i = 0; i < q.T * K; ++i) { int e = ids[q.at + i]; if (e < E) y.heat[e] += sign; }
    };
    std::vector<int> cnt(E), seen;
    for (auto& c : calls) {
        Layer& y = L[c.layer];
        const bool dec = c.T < DECODE_ROWS;
        seen.clear();
        for (int i = 0; i < c.T * K; ++i) {
            int e = ids[c.at + i];
            if (e >= E) continue;
            if (!cnt[e]++) seen.push_back(e);
        }
        if (dec && c.layer == 0) ++steps;
        const uint64_t before = y.clock;
        if (dec) {
            if ((y.rows / HALVING_ROWS) != ((y.rows + c.T) / HALVING_ROWS)) for (auto& h : y.hits) h >>= 1;
            y.rows += c.T;
        }
        for (int e : seen) {
            const bool in = y.slot_of[e] >= 0;
            if (dec) { looks += cnt[e]; if (in) hit += cnt[e]; else ++cold; }
            if (in) { y.clock += cnt[e]; y.last[y.slot_of[e]] = y.clock; } else y.hits[e] += cnt[e];
        }
        const int lim = dec ? r.moves : r.chunk_moves;
        if (r.kind == 0) {
            std::vector<std::pair<int, int>> hot;
            for (int e : seen) if (y.slot_of[e] < 0 && y.hits[e] >= (uint32_t)r.promote) hot.push_back({-(int)y.hits[e], e});
            std::sort(hot.begin(), hot.end());
            const uint64_t cap = dec ? std::min<uint64_t>(before, y.clock > STALE_USES ? y.clock - STALE_USES : 0) : before;
            for (int i = 0; i < (int)hot.size() && i < lim; ++i) {
                int v = -1;
                uint64_t best = ~0ull;
                for (size_t s = 0; s < y.in.size(); ++s) {
                    if (y.in[s] < 0) { v = s; break; }
                    if (y.last[s] <= cap && y.last[s] < best) { best = y.last[s]; v = s; }
                }
                if (v < 0) break;
                if (y.in[v] >= 0) y.slot_of[y.in[v]] = -1;
                y.in[v] = hot[i].second;
                y.slot_of[y.in[v]] = v;
                y.hits[y.in[v]] = 0;
                if (r.stamp) y.last[v] = ++y.clock;
                if (dec) ++promo;
            }
        } else if (r.kind == 1 || r.kind == 3) {
            if (r.kind == 1) {
                const double d = std::exp2(-(double)c.T / r.half);
                for (auto& h : y.heat) h *= d;
                for (int e : seen) y.heat[e] += cnt[e];
            } else {
                Ahead& a = A[c.layer];
                const size_t now = a.now++;
                if (a.hi <= now) { a.lo = a.hi = now + 1; a.rows = 0; }
                while (a.lo <= now) { const Call& q = calls[a.order[a.lo]]; uses(y, q, -1); a.rows -= q.T; ++a.lo; }
                while (a.hi < a.order.size() && (double)a.rows < r.half) { const Call& q = calls[a.order[a.hi]]; uses(y, q, 1); a.rows += q.T; ++a.hi; }
            }
            for (int i = 0; i < lim; ++i) {
                int best = -1;
                for (int e = 0; e < E; ++e) if (y.slot_of[e] < 0 && (best < 0 || y.heat[e] > y.heat[best])) best = e;
                int v = -1;
                for (size_t s = 0; s < y.in.size(); ++s) {
                    if (y.in[s] < 0) { v = s; break; }
                    if (v < 0 || y.heat[y.in[s]] < y.heat[y.in[v]]) v = s;
                }
                if (best < 0 || v < 0 || (y.in[v] >= 0 && y.heat[best] <= y.heat[y.in[v]] * r.times + r.more)) break;
                if (y.in[v] >= 0) y.slot_of[y.in[v]] = -1;
                y.in[v] = best;
                y.slot_of[best] = v;
                if (dec) ++promo;
            }
        }
        for (int e : seen) cnt[e] = 0;
    }
    printf("%llu %llu %llu %llu %llu\n", (unsigned long long)cold, (unsigned long long)promo, (unsigned long long)steps, (unsigned long long)looks, (unsigned long long)hit);
}

int main(int argc, char** argv) {
    if (argc < 3 || !load(argv[1])) { fprintf(stderr, "usage: expsim TRACE SLOTS < RULES (cannot read the trace)\n"); return 2; }
    const int slots = atoi(argv[2]);
    Rule r;
    while (scanf("%d %d %lf %lf %lf %d %d %d", &r.kind, &r.promote, &r.half, &r.times, &r.more, &r.moves, &r.chunk_moves, &r.stamp) == 8) run(r, slots);
    return 0;
}
