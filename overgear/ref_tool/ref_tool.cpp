// ref_tool.cpp: teacher-forced logprobs and greedy continuations of a GGUF on llama.cpp (CPU or GPU), token ids in, text lines out.
// Built by scripts/build-ref-tool.sh <llama|llama-next> <flavour> against the headers of ~/.cache/firemine/llama.cpp-upstream or llama.cpp-next and the libraries of build-llama/<flavour>/bin or build-llama-next/<flavour>/bin.
//
//   ref_tool --model M.gguf --dev cpu|gpu [--gpu-match 7900] [--cpu-moe K] [--moe-cache-mib N] [--moe-cache-cpu-share F] [--repack on|off] [--threads N] [--ctx N] [--ubatch N] [--ctk T] [--ctv T] [--fa on|off|auto] --mode gen|score|score1 [--window W] [--think OPEN,CLOSE --answer N [--thought T]] --in IN.tsv --out OUT [--topk 64]
//   --ctk, --ctv: the K and V cache type: f16 bf16 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1 (default: the library's, f16); --fa: flash attention (default auto)
//   --gpu-match: --dev gpu takes the first GPU device whose name and description contain it (Vulkan0, ROCm0, ...)
//   --moe-cache-mib, --moe-cache-cpu-share: llama-server's options of the same names (common/arg.cpp), the expert cache that moves the experts kept on the CPU (--cpu-moe) to the GPU:
//            the context's moe_cache_size (in MiB here) and moe_cache_cpu_share, which both llama.cpp pins have in llama_context_params (--dev gpu only)
//   --repack: let the CPU backend repack the weights it computes (llama-server's default; the library's use_extra_bufts) into a second copy in anonymous RAM; default off, as
//            llama-server's --no-repack, which keeps a model as large as the RAM in the page cache
//   IN.tsv lines: name \t n_gen \t prompt ids (comma) \t continuation ids (comma, may be empty) \t first_only(0|1)
//   gen    : greedy n_gen tokens after the prompt (prompt in one decode, then one token at a time), stopping before an end-of-generation token,
//            which is not written.  OUT lines: name \t ids (comma).  --think OPEN,CLOSE --answer N: for a model that thinks whatever the request says: a continuation that
//            starts with the token OPEN goes on until the token CLOSE and then N tokens more (at most n_gen in all); any other continuation is N tokens.  --thought T: a thought that
//            has T tokens, OPEN among them, and no CLOSE gets CLOSE as its next token, whatever the model would write (an end-of-generation token too): n_gen = T + 1 + N holds them all
//   score  : prompt+continuation in ONE decode call, logits at positions P-1 .. L-2 (P-1 only when first_only): OUT lines
//            name \t pos \t target \t lp_target \t argmax \t lp_argmax \t id:lp ... (top-K)
//   score1 : prompt in one decode, then the continuation token by token (the decode path); same OUT format. --window W (default 1) feeds the continuation W tokens at a time with the
//            logits of every row: the shape of the batch that verifies W - 1 drafts that are all accepted (llama-server's --spec-draft-n-max W - 1)
//   exit codes: 2 unknown option or value, 3 no matching GPU, 4 model load failed, 5 context failed, 6 decode failed
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> v; std::string cur;
    for (char c : s) { if (c == d) { v.push_back(cur); cur.clear(); } else cur += c; }
    v.push_back(cur); return v;
}
static std::vector<llama_token> ids_of(const std::string & s) {
    std::vector<llama_token> v;
    for (auto & x : split(s, ',')) if (!x.empty()) v.push_back((llama_token) std::atoi(x.c_str()));
    return v;
}

// the cache types --ctk and --ctv take
static bool kv_type_of(const std::string & name, ggml_type & t) {
    static const std::pair<const char *, ggml_type> table[] = {
        {"f16", GGML_TYPE_F16}, {"bf16", GGML_TYPE_BF16}, {"q8_0", GGML_TYPE_Q8_0}, {"q4_0", GGML_TYPE_Q4_0},
        {"q4_1", GGML_TYPE_Q4_1}, {"iq4_nl", GGML_TYPE_IQ4_NL}, {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1},
    };
    for (auto & e : table) if (name == e.first) { t = e.second; return true; }
    return false;
}

struct Row { double lse; std::vector<std::pair<int, double>> top; };

// logprob of every token = logit - lse (double), top-K by logit
static void row_of(const float * lg, int n_vocab, int K, Row & r, int target, double & lp_t, int & am, double & lp_am) {
    double mx = -1e300; am = 0;
    for (int v = 0; v < n_vocab; ++v) if (lg[v] > mx) { mx = lg[v]; am = v; }
    double s = 0; for (int v = 0; v < n_vocab; ++v) s += std::exp((double) lg[v] - mx);
    r.lse = mx + std::log(s);
    lp_t = target >= 0 ? (double) lg[target] - r.lse : NAN; lp_am = mx - r.lse;
    std::vector<int> order(n_vocab); for (int v = 0; v < n_vocab; ++v) order[v] = v;
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    r.top.clear(); for (int j = 0; j < K; ++j) r.top.push_back({order[j], (double) lg[order[j]] - r.lse});
}
static void emit(FILE * f, const std::string & name, int pos, int target, const Row & r, double lp_t, int am, double lp_am) {
    fprintf(f, "%s\t%d\t%d\t%.9f\t%d\t%.9f", name.c_str(), pos, target, lp_t, am, lp_am);
    for (auto & p : r.top) fprintf(f, "\t%d:%.6f", p.first, p.second);
    fprintf(f, "\n"); fflush(f);
}

int main(int argc, char ** argv) {
    std::string model, dev = "cpu", gpu_match = "7900", mode, in, out, ctk, ctv, fa = "auto", repack = "off", think, thought;
    int cpu_moe = 0, threads = 16, ctx = 4608, K = 64, ubatch = 512, window = 1, answer_n = 0, thought_n = 0, moe_cache_mib = 0; float moe_cache_cpu_share = 0.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model = nx(); else if (a == "--dev") dev = nx(); else if (a == "--gpu-match") gpu_match = nx();
        else if (a == "--cpu-moe") cpu_moe = std::atoi(nx().c_str()); else if (a == "--threads") threads = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str()); else if (a == "--mode") mode = nx(); else if (a == "--in") in = nx();
        else if (a == "--out") out = nx(); else if (a == "--topk") K = std::atoi(nx().c_str()); else if (a == "--ubatch") ubatch = std::atoi(nx().c_str());
        else if (a == "--ctk") ctk = nx(); else if (a == "--ctv") ctv = nx(); else if (a == "--fa") fa = nx();
        else if (a == "--window") window = std::atoi(nx().c_str()); else if (a == "--think") think = nx(); else if (a == "--answer") answer_n = std::atoi(nx().c_str());
        else if (a == "--moe-cache-mib") moe_cache_mib = std::atoi(nx().c_str()); else if (a == "--moe-cache-cpu-share") moe_cache_cpu_share = (float) std::atof(nx().c_str());
        else if (a == "--repack") repack = nx(); else if (a == "--thought") thought = nx();
        else { fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    ggml_type type_k = GGML_TYPE_F16, type_v = GGML_TYPE_F16;
    if (!ctk.empty() && !kv_type_of(ctk, type_k)) { fprintf(stderr, "unsupported cache type '%s' (f16 bf16 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1)\n", ctk.c_str()); return 2; }
    if (!ctv.empty() && !kv_type_of(ctv, type_v)) { fprintf(stderr, "unsupported cache type '%s' (f16 bf16 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1)\n", ctv.c_str()); return 2; }
    llama_flash_attn_type fa_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (fa == "on") fa_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; else if (fa == "off") fa_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else if (fa != "auto") { fprintf(stderr, "--fa takes on, off or auto\n"); return 2; }
    if (dev != "cpu" && dev != "gpu") { fprintf(stderr, "--dev takes cpu or gpu\n"); return 2; }
    if (mode != "gen" && mode != "score" && mode != "score1") { fprintf(stderr, "--mode takes gen, score or score1\n"); return 2; }
    if (window < 1) { fprintf(stderr, "--window takes a number of tokens, at least 1\n"); return 2; }
    if (window > 1 && mode != "score1") { fprintf(stderr, "--window is for --mode score1: the other modes decode in one batch or in one token\n"); return 2; }
    if (repack != "on" && repack != "off") { fprintf(stderr, "--repack takes on or off\n"); return 2; }
    if (moe_cache_mib < 0 || moe_cache_cpu_share < 0.0f || moe_cache_cpu_share > 1.0f) { fprintf(stderr, "--moe-cache-mib is at least 0 and --moe-cache-cpu-share from 0 to 1\n"); return 2; }
    if ((moe_cache_mib > 0 || moe_cache_cpu_share > 0.0f) && dev != "gpu") { fprintf(stderr, "the expert cache moves experts from the CPU to the GPU: --moe-cache-mib and --moe-cache-cpu-share need --dev gpu\n"); return 2; }
    int open_id = -1, close_id = -1;   // --think OPEN,CLOSE: the ids of the markers of the reasoning
    if (!think.empty()) {
        auto both = split(think, ',');
        if (both.size() != 2 || both[0].empty() || both[1].empty() || answer_n < 1 || mode != "gen") { fprintf(stderr, "--think OPEN,CLOSE needs --answer N (at least 1) and --mode gen\n"); return 2; }
        open_id = std::atoi(both[0].c_str()); close_id = std::atoi(both[1].c_str());
    } else if (answer_n != 0) { fprintf(stderr, "--answer goes with --think\n"); return 2; }
    if (!thought.empty()) {
        if (think.empty()) { fprintf(stderr, "--thought goes with --think\n"); return 2; }
        if ((thought_n = std::atoi(thought.c_str())) < 1) { fprintf(stderr, "--thought takes a number of tokens, at least 1\n"); return 2; }
    }
    llama_backend_init();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        fprintf(stderr, "device %zu: %s | %s | type %d\n", i, ggml_backend_dev_name(d), ggml_backend_dev_description(d), (int) ggml_backend_dev_type(d));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = {nullptr, nullptr};
    std::string pat; llama_model_tensor_buft_override ovr[2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    if (dev == "cpu") { mp.devices = devs; mp.n_gpu_layers = 0; }          // empty NULL-terminated list: no GPU at all
    else {
        int found = -1;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto d = ggml_backend_dev_get(i);
            std::string desc = std::string(ggml_backend_dev_name(d)) + " " + ggml_backend_dev_description(d);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && desc.find(gpu_match) != std::string::npos) { found = (int) i; break; }
        }
        if (found < 0) { fprintf(stderr, "no GPU device matching '%s'\n", gpu_match.c_str()); return 3; }
        devs[0] = ggml_backend_dev_get(found); mp.devices = devs; mp.n_gpu_layers = 999; mp.main_gpu = 0;
        fprintf(stderr, "using device %s\n", ggml_backend_dev_description(devs[0]));
        if (cpu_moe > 0) {
            pat = "blk\\.(?:";
            for (int l = 0; l < cpu_moe; ++l) { if (l) pat += "|"; pat += std::to_string(l); }
            pat += ")\\.ffn_(?:up|gate|down)_exps";
            ovr[0].pattern = pat.c_str(); ovr[0].buft = ggml_backend_cpu_buffer_type(); mp.tensor_buft_overrides = ovr;
        }
    }
    mp.use_extra_bufts = repack == "on";   // off unless asked: the repacking would copy the weights the CPU computes (the 37 GB of a model of that size) into anonymous RAM
    auto t0 = std::chrono::steady_clock::now();
    llama_model * model_p = llama_model_load_from_file(model.c_str(), mp);
    if (!model_p) { fprintf(stderr, "model load failed\n"); return 4; }
    fprintf(stderr, "model loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const llama_vocab * vocab = llama_model_get_vocab(model_p);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "n_vocab %d\n", n_vocab);

    std::ifstream fin(in); std::string line; FILE * fo = fopen(out.c_str(), "w");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx; cp.n_batch = ctx; cp.n_ubatch = ubatch; cp.n_threads = threads; cp.n_threads_batch = threads; cp.no_perf = false;
    cp.n_outputs_max = 0;
    cp.moe_cache_size = (size_t) moe_cache_mib * 1024 * 1024; cp.moe_cache_cpu_share = moe_cache_cpu_share;   // 0 and 0: no expert cache, the library's default
    if (!ctk.empty()) cp.type_k = type_k;
    if (!ctv.empty()) cp.type_v = type_v;
    cp.flash_attn_type = fa_type;
    llama_context * c = llama_init_from_model(model_p, cp);
    if (!c) { fprintf(stderr, "context failed\n"); return 5; }
    llama_batch b = llama_batch_init(ctx, 0, 1);
    auto decode = [&](const std::vector<llama_token> & toks, int pos0, const std::vector<char> & want) {
        b.n_tokens = (int) toks.size();
        for (int i = 0; i < b.n_tokens; ++i) { b.token[i] = toks[i]; b.pos[i] = pos0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = want[i]; }
        return llama_decode(c, b);
    };
    int item = 0;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        auto col = split(line, '\t'); const std::string name = col[0]; const int n_gen = std::atoi(col[1].c_str());
        auto prompt = ids_of(col[2]); auto cont = col.size() > 3 ? ids_of(col[3]) : std::vector<llama_token>();
        const bool first_only = col.size() > 4 && col[4] == "1"; const int P = (int) prompt.size();
        llama_memory_clear(llama_get_memory(c), true);
        auto t1 = std::chrono::steady_clock::now();
        if (mode == "gen") {
            std::vector<char> w(P, 0); w[P - 1] = 1;
            if (decode(prompt, 0, w)) { fprintf(stderr, "%s: decode failed\n", name.c_str()); return 6; }
            std::vector<llama_token> g; int pos = P;
            int stop_at = think.empty() ? n_gen : answer_n;   // with --think the answer is all there is until the first token says that the continuation is a thought
            for (int s = 0; s < n_gen; ++s) {
                const float * lg = llama_get_logits_ith(c, s == 0 ? P - 1 : 0);
                int am = 0; for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[am]) am = v;
                if (thought_n > 0 && (int) g.size() == thought_n && g[0] == open_id && std::find(g.begin(), g.end(), close_id) == g.end()) am = close_id;   // a thought at its limit is closed for the model
                if (llama_vocab_is_eog(vocab, am)) break;   // an end-of-generation token is neither kept nor decoded
                g.push_back(am);
                if (!think.empty() && g.size() == 1 && am == open_id) stop_at = n_gen;   // a thought: it goes on until its closing marker
                if (!think.empty() && g[0] == open_id && am == close_id) stop_at = std::min(n_gen, (int) g.size() + answer_n);   // and then the answer's tokens
                if ((int) g.size() >= stop_at) break;
                if (decode({am}, pos++, {1})) { fprintf(stderr, "%s: decode failed\n", name.c_str()); return 6; }
            }
            fprintf(fo, "%s\t", name.c_str()); for (size_t i = 0; i < g.size(); ++i) fprintf(fo, "%s%d", i ? "," : "", g[i]); fprintf(fo, "\n"); fflush(fo);
        } else if (mode == "score") {
            std::vector<llama_token> all = prompt; all.insert(all.end(), cont.begin(), cont.end());
            const int L = (int) all.size(); std::vector<char> w(L, 0);
            const int last = first_only ? P - 1 : L - 2;
            for (int j = P - 1; j <= last; ++j) w[j] = 1;
            if (decode(all, 0, w)) { fprintf(stderr, "%s: decode failed\n", name.c_str()); return 6; }
            for (int j = P - 1; j <= last; ++j) {
                Row r; double lpt, lpa; int am; const int tgt = all[j + 1];
                row_of(llama_get_logits_ith(c, j), n_vocab, K, r, tgt, lpt, am, lpa); emit(fo, name, j, tgt, r, lpt, am, lpa);
            }
        } else if (mode == "score1") {
            std::vector<char> w(P, 0); w[P - 1] = 1;
            if (decode(prompt, 0, w)) { fprintf(stderr, "%s: decode failed\n", name.c_str()); return 6; }
            if (!cont.empty()) { Row r; double lpt, lpa; int am; row_of(llama_get_logits_ith(c, P - 1), n_vocab, K, r, cont[0], lpt, am, lpa); emit(fo, name, P - 1, cont[0], r, lpt, am, lpa); }
            // the row of cont[at + i + 1] is the logits that the token cont[at + i] leaves: the window feeds `window` of them at once with logits on every row
            for (size_t at = 0; at + 1 < cont.size(); at += window) {
                const size_t n = std::min((size_t) window, cont.size() - 1 - at);
                std::vector<llama_token> win(cont.begin() + at, cont.begin() + at + n);
                if (decode(win, P + (int) at, std::vector<char>(n, 1))) { fprintf(stderr, "decode failed\n"); return 6; }
                for (size_t i = 0; i < n; ++i) {
                    Row r; double lpt, lpa; int am; const llama_token tgt = cont[at + i + 1];
                    row_of(llama_get_logits_ith(c, (int) i), n_vocab, K, r, tgt, lpt, am, lpa); emit(fo, name, P - 1 + (int) (at + i + 1), tgt, r, lpt, am, lpa);
                }
            }
        }
        fprintf(stderr, "[%d] %s P=%d done in %.1f s\n", ++item, name.c_str(), P, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
    }
    fclose(fo); llama_batch_free(b); llama_free(c); llama_model_free(model_p);
    return 0;
}
