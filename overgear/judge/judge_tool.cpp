// judge_tool.cpp: what a GGUF computes on the processors, tensor by tensor, for a fixed list of token ids.
//
//     g++ -O2 -std=c++17 -Wno-deprecated-declarations judge_tool.cpp -I<checkout>/include -I<checkout>/ggml/include -L<build>/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,<build>/bin -o judge_tool
//
//     judge_tool --model M.gguf --ids IDS.txt --out DIR [--embd ROWS.f32] [--threads N] [--kv f32|f16] [--fa on|off] [--n-ctx N] [--swa-full] [--override KEY=u32|f32|bool:VALUE ...] --pass NAME:UBATCH:FIRST:CHUNK:LEVEL [--pass ...]
//
// IDS.txt holds token ids (white space between them). --embd replaces the tokens with rows of n_embd floats (the hidden states that enter a slice of a model).
// --override changes a key of the header while the file is loaded (a deliberate mistake, without another file).
// A pass is one new context. It decodes FIRST tokens in one call (0: all of them), then the rest CHUNK tokens a call, with UBATCH as the physical batch. LEVEL says what is recorded:
//   none    only the logits
//   layers  the logits and the tensors named l_out-N, plus the embeddings and the last norm
//   full    the logits and every tensor that an operation of the graph computes, and the views that show a part of one (other views and reshapes show the same numbers again)
// The logits are asked for every token, so no layer drops rows. A last field ":back=D" after LEVEL feeds D wrong tokens after each chunk and takes them back (drafts that are rejected).
//
// DIR/NAME.bin: records, each a line of JSON and then the raw values as float32 (integers as float32 too): {"call":0,"seq":17,"name":"l_out-0","op":"ADD","ne":[64,20,1,1],"from":[12,"blk.0.x.weight"],"n":1280}.
//   "call" counts the graphs, one for each physical batch. "from" is what the operation read: the "seq" of a record of the same call, or the name of a weight, of an input or of a tensor that was not recorded. Views, reshapes and permutations are looked through.
// DIR/NAME.logits.f32: n_tokens x n_vocab float32, in the order of the tokens. DIR/meta.json: what was loaded.
// Exit code: 0, or 2 (usage), 4 (the model does not load), 5 (no context), 6 (a decode failed).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct Sink {
    FILE * file = nullptr;
    int    level = 0;   // 0 none, 1 layers, 2 full
    int    call = -1;   // the graph: one for each physical batch
    int    seq  = 0;
    std::string first;  // the tensor that every graph computes first
    bool   off  = false;
    std::vector<uint8_t> raw;
    std::vector<float>   out;
    std::map<const ggml_tensor *, int> known;   // the records of this call
};

// a view that shows only a part of a result (one of the two results that a fused operation returns in one tensor): new numbers to compare
static bool part(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW && t->src[0] && ggml_nelements(t) != ggml_nelements(t->src[0]) && t->src[0]->op != GGML_OP_NONE;
}

static bool computes(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_VIEW: return part(t);
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return false;
        default: return !ggml_is_quantized(t->type);
    }
}

static bool wanted(const Sink & s, const ggml_tensor * t) {
    if (s.off || s.level == 0 || !computes(t)) return false;
    if (s.level == 2) return true;
    return strncmp(t->name, "l_out-", 6) == 0 || strcmp(t->name, "result_norm") == 0 || strcmp(t->name, "inp_embd") == 0 || strcmp(t->name, "embd") == 0 || strcmp(t->name, "inp_scaled") == 0;
}

// the tensor that computed the numbers that t shows
static const ggml_tensor * origin(const ggml_tensor * t) {
    while ((t->op == GGML_OP_VIEW && !part(t)) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || (t->op == GGML_OP_NONE && t->view_src)) t = t->op == GGML_OP_NONE ? t->view_src : t->src[0];
    return t;
}

static std::string quoted(const char * text) {
    std::string r = "\"";
    for (const char * c = text; *c; ++c) { if (*c == '"' || *c == '\\') r += '\\'; r += *c; }
    return r + "\"";
}

static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    Sink & s = *(Sink *) user;
    if (ask) return wanted(s, t);
    if (!wanted(s, t)) return true;
    // the bytes from the first to the last element, then the elements in the order of the dimensions (a result can be written into a view of the cache, which has gaps)
    const size_t span = ggml_nbytes(t);
    s.raw.resize(span);
    ggml_backend_tensor_get(t, s.raw.data(), 0, span);
    const int64_t n = ggml_nelements(t);
    s.out.resize(n);
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const uint8_t * p = s.raw.data() + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
        float v = NAN;
        switch (t->type) {
            case GGML_TYPE_F32:  v = *(const float *) p; break;
            case GGML_TYPE_F16:  v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p); break;
            case GGML_TYPE_BF16: v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p); break;
            case GGML_TYPE_I32:  v = (float) *(const int32_t *) p; break;
            case GGML_TYPE_I64:  v = (float) *(const int64_t *) p; break;
            case GGML_TYPE_F64:  v = (float) *(const double *) p; break;
            default: break;
        }
        s.out[k++] = v;
    }
    const std::string key = std::string(t->name) + "/" + ggml_op_desc(t);
    if (s.first.empty()) s.first = key;
    if (s.first == key) { s.call++; s.known.clear(); }
    std::string from;
    for (int i = 0; i < GGML_MAX_SRC; ++i) if (t->src[i]) {
        const ggml_tensor * o = origin(t->src[i]);
        const auto it = s.known.find(o);
        from += (from.empty() ? "" : ",") + (it != s.known.end() ? std::to_string(it->second) : quoted(o->name));
    }
    s.known[t] = s.seq;
    fprintf(s.file, "{\"call\":%d,\"seq\":%d,\"name\":%s,\"op\":\"%s\",\"type\":\"%s\",\"ne\":[%lld,%lld,%lld,%lld],\"from\":[%s],\"n\":%lld}\n", s.call, s.seq++, quoted(t->name).c_str(), ggml_op_desc(t), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], from.c_str(), (long long) n);
    fwrite(s.out.data(), sizeof(float), n, s.file);
    return true;
}

struct Pass { std::string name; int ubatch = 512, first = 0, chunk = 1, level = 0, back = 0; };

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> v; std::string cur;
    for (char c : s) { if (c == d) { v.push_back(cur); cur.clear(); } else cur += c; }
    v.push_back(cur); return v;
}

int main(int argc, char ** argv) {
    std::string model_path, ids_path, embd_path, out = ".", kv = "f32", fa = "off";
    int threads = 4, n_ctx = 0; bool swa_full = false;
    std::vector<Pass> passes;
    std::vector<llama_model_kv_override> overrides;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--swa-full") { swa_full = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); return 2; }
        const std::string v = argv[++i];
        if (a == "--model") model_path = v; else if (a == "--ids") ids_path = v; else if (a == "--embd") embd_path = v; else if (a == "--out") out = v; else if (a == "--threads") threads = std::atoi(v.c_str());
        else if (a == "--kv") kv = v; else if (a == "--fa") fa = v; else if (a == "--n-ctx") n_ctx = std::atoi(v.c_str());
        else if (a == "--override") {
            const size_t eq = v.find('='), colon = v.find(':', eq);
            if (eq == std::string::npos || colon == std::string::npos || eq >= 128) { fprintf(stderr, "--override takes KEY=TYPE:VALUE\n"); return 2; }
            llama_model_kv_override o; memset(&o, 0, sizeof o);
            memcpy(o.key, v.data(), eq);
            const std::string type = v.substr(eq + 1, colon - eq - 1), value = v.substr(colon + 1);
            if (type == "u32") { o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; o.val_i64 = std::atoll(value.c_str()); }
            else if (type == "f32") { o.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT; o.val_f64 = std::atof(value.c_str()); }
            else if (type == "bool") { o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL; o.val_bool = value == "true"; }
            else { fprintf(stderr, "--override: u32, f32 or bool\n"); return 2; }
            overrides.push_back(o);
        }
        else if (a == "--pass") {
            const auto f = split(v, ':');
            if (f.size() < 5) { fprintf(stderr, "--pass takes NAME:UBATCH:FIRST:CHUNK:LEVEL\n"); return 2; }
            Pass p; p.name = f[0]; p.ubatch = std::atoi(f[1].c_str()); p.first = std::atoi(f[2].c_str()); p.chunk = std::max(1, std::atoi(f[3].c_str()));
            p.level = f[4] == "full" ? 2 : f[4] == "layers" ? 1 : 0;
            if (f.size() > 5 && f[5].rfind("back=", 0) == 0) p.back = std::atoi(f[5].c_str() + 5);
            passes.push_back(p);
        } else { fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    std::vector<llama_token> ids;
    { std::ifstream f(ids_path); int x; while (f >> x) ids.push_back(x); }
    if (model_path.empty() || ids.empty() || passes.empty()) { fprintf(stderr, "--model, --ids and --pass are needed\n"); return 2; }
    const int T = (int) ids.size();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t none[] = { nullptr };
    mp.devices = none; mp.n_gpu_layers = 0; mp.use_extra_bufts = false;   // the processors, the plain kernels: no card, no repacked weights
    if (!overrides.empty()) { llama_model_kv_override end; memset(&end, 0, sizeof end); overrides.push_back(end); mp.kv_overrides = overrides.data(); }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "judge_tool: the model does not load\n"); return 4; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), n_embd = llama_model_n_embd(model);
    std::vector<float> embd;
    if (!embd_path.empty()) {
        std::ifstream f(embd_path, std::ios::binary);
        embd.resize((size_t) T * n_embd);
        f.read((char *) embd.data(), embd.size() * sizeof(float));
        if ((size_t) f.gcount() != embd.size() * sizeof(float)) { fprintf(stderr, "judge_tool: --embd holds fewer than %d rows of %d\n", T, n_embd); return 2; }
    }
    {
        FILE * f = fopen((out + "/meta.json").c_str(), "w");
        char desc[256] = ""; llama_model_desc(model, desc, sizeof desc);
        fprintf(f, "{\"n_vocab\":%d,\"n_embd\":%d,\"n_layer\":%d,\"n_tokens\":%d,\"desc\":%s}\n", n_vocab, n_embd, llama_model_n_layer(model), T, quoted(desc).c_str());
        fclose(f);
    }
    for (const Pass & p : passes) {
        Sink sink; sink.level = p.level;
        if (p.level) sink.file = fopen((out + "/" + p.name + ".bin").c_str(), "wb");
        llama_context_params cp = llama_context_default_params();
        const int first = p.first > 0 ? std::min(p.first, T) : T;
        cp.n_ctx = n_ctx > 0 ? n_ctx : T + p.back + 8; cp.n_batch = std::max(first, p.chunk + p.back); cp.n_ubatch = std::min(p.ubatch, (int) cp.n_batch);
        cp.n_threads = threads; cp.n_threads_batch = threads; cp.n_seq_max = 1; cp.swa_full = swa_full; cp.n_rs_seq = p.back;
        cp.type_k = cp.type_v = kv == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
        cp.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (p.level) { cp.cb_eval = on_tensor; cp.cb_eval_user_data = &sink; }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "judge_tool: pass %s: no context\n", p.name.c_str()); return 5; }
        FILE * lf = fopen((out + "/" + p.name + ".logits.f32").c_str(), "wb");
        llama_batch b = embd.empty() ? llama_batch_init(cp.n_batch, 0, 1) : llama_batch_init(cp.n_batch, n_embd, 1);
        auto decode = [&](int at, int n, int wrong) {
            b.n_tokens = n + wrong;
            for (int i = 0; i < n + wrong; ++i) {
                if (embd.empty()) b.token[i] = i < n ? ids[at + i] : (ids[at + n - 1] + 1 + i) % n_vocab;
                else memcpy(b.embd + (size_t) i * n_embd, embd.data() + (size_t) std::min(at + i, T - 1) * n_embd, n_embd * sizeof(float));
                b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
            }
            const int r = llama_decode(ctx, b);
            if (r) { fprintf(stderr, "judge_tool: pass %s: the decode of %d tokens at %d failed (%d)\n", p.name.c_str(), n, at, r); return false; }
            for (int i = 0; i < n; ++i) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, lf);
            if (wrong && !llama_memory_seq_rm(llama_get_memory(ctx), 0, at + n, -1)) { fprintf(stderr, "judge_tool: pass %s: the rejected tokens at %d were not taken back\n", p.name.c_str(), at + n); return false; }
            return true;
        };
        if (!decode(0, first, 0)) return 6;
        for (int at = first; at < T; at += p.chunk) if (!decode(at, std::min(p.chunk, T - at), p.back)) return 6;
        llama_batch_free(b); fclose(lf); if (sink.file) fclose(sink.file);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
