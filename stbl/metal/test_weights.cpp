// The weights of a loaded model (docs/metal.md, section 7, "The weights"): what the kernels read is what the checkpoint's files hold, the
// trunk's matrices after the load, and every expert in the cache. NemoChonk's (metal/small_model.py) also after a decode that kept replacing
// them. Qwen4-35B-A3B's (metal/small_qwen.py) without one, and with the rows that it reads for each position: docs/qwen4-metal.md, step 2.
//   python3 stbl/metal/test_programs.py weights    builds this program, makes the checkpoints and runs it
#include "model.cu"  // the model's and the cache's structs are in its anonymous namespace

#include <set>

#include "metal/mem_runtime.h"
#include "metal/test_drive.h"

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    g_failed += !ok;
}

typedef std::vector<uint8_t> Bytes;
std::set<std::string> g_compared;  // the tensors that a test has read to compare the model with them

// `bytes` bytes of a tensor from byte `from` on, as a read of its shard gives them, behind what b has
void add(Bytes &b, const StDir &f, const std::string &name, size_t from, size_t bytes) {
    const StTensor &t = need(f, name);
    const size_t at = b.size();
    b.resize(at + bytes);
    const int fd = open(f.paths[t.shard].c_str(), O_RDONLY);
    const ssize_t got = pread(fd, b.data() + at, bytes, (off_t)(t.offset + from));
    close(fd);
    if (from + bytes > t.nbytes || got != (ssize_t)bytes) throw std::runtime_error(name + ": cannot be read");
    g_compared.insert(name);
}
// The tensors `names`, one after another
Bytes stored(const StDir &f, const std::vector<std::string> &names) {
    Bytes b;
    for (const std::string &n : names) add(b, f, n, 0, need(f, n).nbytes);
    return b;
}
// The bytes that a kernel finds at a device address
const uint8_t *on_gpu(const void *p) {
    const void *c = mtl_gpu_to_cpu((uint64_t)p);
    if (!c) throw std::runtime_error("not a device address");
    return (const uint8_t *)c;
}
std::vector<float> widened(const Bytes &b) {  // BF16 as fp32
    std::vector<float> v(b.size() / 2);
    for (size_t i = 0; i < v.size(); i++) {
        const uint32_t u = (uint32_t)(b[2 * i] | b[2 * i + 1] << 8) << 16;
        memcpy(&v[i], &u, 4);
    }
    return v;
}
float e4m3(uint8_t c) {
    const int e = c >> 3 & 15, f = c & 7;
    return (c & 128 ? -1.f : 1.f) * (e ? ldexpf((float)(8 + f), e - 10) : ldexpf((float)f, -9));
}
float to_e4m3(float x) {  // the nearest value of E4M3, the even one of two, at most 448
    int e;
    frexpf(x, &e);
    const float step = ldexpf(1.f, std::max(e - 4, -9));
    return std::max(-448.f, std::min(448.f, nearbyintf(x / step) * step));
}

struct Trunk {  // counts what was compared
    const StDir &f;
    size_t matrices = 0, bytes = 0, wrong = 0;
    std::string first;
    void note(const std::string &what, size_t n, bool same) {
        matrices++, bytes += n, wrong += !same;
        if (!same && first.empty()) first = what;
    }
    void as_stored(const void *p, const std::vector<std::string> &names) {
        const Bytes b = stored(f, names);
        note(names[0], b.size(), !memcmp(on_gpu(p), b.data(), b.size()));
    }
    void as_floats(const float *p, const std::vector<std::string> &names) {
        const std::vector<float> v = widened(stored(f, names));
        note(names[0], v.size() * 4, !memcmp(on_gpu(p), v.data(), v.size() * 4));
    }
    // MXFP8: each code times its block's power of two is the stored BF16 value rounded to E4M3 at the scale of the checkpoint
    void as_mxfp8(const void *codes, const uint8_t *exps, const std::string &at, const std::vector<std::string> &names) {
        std::vector<std::string> w, s;
        for (const std::string &n : names) w.push_back(at + n + ".weight"), s.push_back(at + n + ".qscale_weight");
        const std::vector<float> v = widened(stored(f, w)), q = widened(stored(f, s));
        size_t bad = exps ? 0 : v.size();
        const uint8_t *c = on_gpu(codes), *e = exps ? on_gpu(exps) : nullptr;
        for (size_t i = 0; e && i < v.size(); i++) bad += ldexpf(e4m3(c[i]), e[i / 32] - 127) != to_e4m3(v[i] / q[i / 32]) * q[i / 32];
        note(w[0], v.size() + q.size(), !bad);
    }
    void report() const {
        say("the trunk's weights on the GPU are those of the files, " + std::to_string(matrices) + " tensors or groups of them", !wrong,
            wrong ? std::to_string(wrong) + " differ, the first " + first : std::to_string(bytes >> 20) + " MiB");
    }
};

void test_trunk(const stbl_model *m) {
    Trunk t{m->f};
    t.as_stored(m->head, {"output.weight"});
    t.as_floats(m->out_norm, {"norm.weight"});
    for (const Ml5Block &B : ml5_of(m)->blk) {
        const std::string at = "layers." + std::to_string(B.s) + ".", a = at + "attention.", fs = "layers." + std::to_string(B.fs) + ".";
        t.as_floats(B.an, {at + "attention_norm.weight"});
        if (B.ffn != Ml5Ffn::kNone) t.as_floats(B.fn, {fs + "ffn_norm.weight"});
        if (B.attn) {
            t.as_mxfp8(B.qkv, B.qkv_e, a, {"wq", "wk", "wv"});
            t.as_mxfp8(B.awo, B.awo_e, a, {"wo"});
            t.as_mxfp8(B.iqb, B.iqb_e, a, {"indexer.wq_b"});
            t.as_stored(B.ikw, {a + "indexer.wk.weight", a + "indexer.weights_proj.weight"});
            t.as_floats(B.iqn_w, {a + "indexer.q_input_norm.weight"}), t.as_floats(B.iqn_b, {a + "indexer.q_input_norm.bias"});
            t.as_floats(B.ikn_w, {a + "indexer.k_norm.weight"}), t.as_floats(B.ikn_b, {a + "indexer.k_norm.bias"});
        } else {
            t.as_stored(B.gin, {a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "wo_gate.weight", a + "w_decay.weight", a + "w_beta.weight"});
            t.as_stored(B.gwo, {a + "wo.weight"});
            t.as_floats(B.cw, {a + "q_conv1d.weight", a + "k_conv1d.weight", a + "v_conv1d.weight"});
            t.as_floats(B.A_log, {a + "decay.A_log"}), t.as_floats(B.dt_bias, {a + "decay.dt_bias"});
            t.as_floats(B.onorm, {a + "o_norm.weight"});
        }
        const std::string ffn = B.ffn == Ml5Ffn::kDense ? fs + "ffn.ffn." : at + "shared_experts.";
        if (B.ffn != Ml5Ffn::kNone) t.as_mxfp8(B.f1, B.f1_e, ffn, {"w1"}), t.as_mxfp8(B.f2, B.f2_e, ffn, {"w2"});
        if (B.ffn != Ml5Ffn::kMoE) continue;
        t.as_floats(B.sn, {at + "shortcut_moe_pre_norm.weight"}), t.as_floats(B.rnorm, {at + "routed_expert_norm.weight"});
        t.as_stored(B.down, {at + "routed_expert_down_proj.weight"}), t.as_stored(B.up, {at + "routed_expert_up_proj.weight"});
        t.as_stored(m->L[B.core].gate16, {at + "gate.weight"}), t.as_floats(m->L[B.core].gate_b, {at + "router_biases"});
    }
    t.report();
}

// Every expert in the cache: w1's codes and scales, then w2's, each matrix at a multiple of 256 bytes
void test_experts(const stbl_model *m, const std::string &when, size_t want) {
    const Ml5State &s = *ml5_of(m);
    std::map<int, int> layers;
    size_t wrong = 0;
    std::string first;
    for (const auto &[key, at] : m->ec.where) {
        const int il = (int)(key >> 32), e = (int)(uint32_t)key;
        const std::string n = "layers." + std::to_string(s.blk[s.moe_blk[il]].s) + ".experts." + std::to_string(e) + ".";
        const Bytes w1 = stored(m->f, {n + "w1.weight", n + "w1.weight_scale"}), w2 = stored(m->f, {n + "w2.weight", n + "w2.weight_scale"});
        const uint8_t *slot = on_gpu(m->ec.mem + (uint64_t)at.first * m->ec.slot_bytes);
        if (memcmp(slot, w1.data(), w1.size()) || memcmp(slot + (w1.size() + 255) / 256 * 256, w2.data(), w2.size())) {
            if (!wrong++) first = n;
        }
        layers[il]++;
    }
    std::string of;
    for (auto &[il, n] : layers) of += (of.empty() ? "" : ", ") + std::to_string(n);
    say("the experts in the cache are those of the files " + when, !wrong && m->ec.where.size() >= want,
        wrong ? std::to_string(wrong) + " differ, one of them " + first : of + " of the layers");
}

stbl_model *load(const std::string &dir, int slots) {
    char err[4096] = "";
    setenv("STBL_CALIB", "0", 1);  // (else the load would write into the user's calib.json)
    stbl_model *m = stbl_open(dir.c_str(), 256, slots, err, sizeof err);
    if (!m) throw std::runtime_error(err);
    return m;
}

void test_model(const std::string &dir) {
    stbl_model *m = load(dir, 96);
    test_trunk(m);
    std::vector<uint64_t> keys;
    for (int il = 0; il < m->c.layers; il++)
        for (int e = 0; e < m->c.experts; e++) keys.push_back((uint64_t)il << 32 | (uint32_t)e);
    const int read = stbl_cache_warm(m, keys.data(), (int)keys.size());
    test_experts(m, "once all are read", keys.size());
    say("  (they are " + std::to_string(keys.size()) + ")", read == (int)keys.size());
    stbl_close(m);

    m = load(dir, 65);  // of 96 experts
    uint32_t t = 1;
    for (int i = 0; i < 200; i++) {
        if (stbl_step(m, (int)(t % m->c.vocab), nullptr) < 0) throw std::runtime_error(stbl_error(m));
        t = t * 1664525u + 1013904223u;
    }
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto reading = [&] {  // the prefetches that are still under way
        return std::any_of(m->pf_jobs.begin(), m->pf_jobs.end(), [](const auto &j) { return j.second->state.load() < 2; });
    };
    while (reading() && std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() < t0 + 10) usleep(1000);
    uint64_t hits = 0, misses = 0;
    stbl_stats(m, &hits, &misses);
    say("a decode with fewer slots than experts replaces them", !reading() && misses > 200, std::to_string(misses) + " misses in 200 tokens");
    test_experts(m, "after it", 40);
    stbl_close(m);
}

// Qwen4-35B-A3B: every tensor stays as it is stored, in BF16, and the experts and the n-gram rows of the FP8 release in FP8
const std::string kText = "model.language_model.", kEmbedding = kText + "embed_tokens.weight";
typedef std::vector<std::pair<const void *, const char *>> Held;  // what the model has, and the tensor's name

void qwen_held(Trunk &t, const std::string &at, const Held &held) {
    for (auto &[p, name] : held)
        if (p) t.as_stored(p, {at + name});  // (one that it does not have is a tensor that is left out: test_qwen)
}
void qwen_mix(Trunk &t, const std::string &at, const QwGr &r) {
    qwen_held(t, at, {{r.norm, "hc_norm.weight"}, {r.down.w, "input_mix_weight_down.weight"}, {r.up.w, "input_mix_weight_up.weight"},
                      {r.inject.w, "block_inject_weight.weight"}});
}
template <class L>
void qwen_sparse(Trunk &t, const std::string &at, const L &y) {
    qwen_held(t, at, {{y.q.w, "q_proj.weight"}, {y.k.w, "k_proj.weight"}, {y.v.w, "v_proj.weight"}, {y.o.w, "o_proj.weight"},
                      {y.q_norm, "q_norm.weight"}, {y.k_norm, "k_norm.weight"}, {y.idx_qk.w, "indexer.index_qk_proj.weight"},
                      {y.idx_qn, "indexer.q_layernorm.weight"}, {y.idx_kn, "indexer.k_layernorm.weight"}});
}
template <class L>
void qwen_rest(Trunk &t, const std::string &at, const L &y, const void *router) {  // what every layer has besides its attention
    qwen_mix(t, at + "attn_hyper_connection.", y.gr[0]), qwen_mix(t, at + "mlp_hyper_connection.", y.gr[1]);
    qwen_held(t, at + "mlp.", {{router, "gate.weight"}, {y.sh_gate.w, "shared_expert.gate_proj.weight"}, {y.sh_up.w, "shared_expert.up_proj.weight"},
                               {y.sh_down.w, "shared_expert.down_proj.weight"}, {y.sh_g.w, "shared_expert_gate.weight"}});
}

void qwen_trunk(const stbl_model *m) {
    const QwState &s = *qw_of(m);
    Trunk t{m->f};
    t.as_stored(m->head, {"lm_head.weight"});
    qwen_mix(t, kText + "hyper_connection_mixer.", s.mixer);
    for (int il = 0; il < m->c.layers; il++) {
        const QwLayer &y = s.layer[il];
        const std::string at = kText + "layers." + std::to_string(il) + ".", n = at + "ple.ple_embedding.";
        qwen_rest(t, at, y, m->L[il].gate16);
        if (y.qsa) qwen_sparse(t, at + "self_attn.", y);
        qwen_held(t, at + "linear_attn.", {{y.qkv.w, "in_proj_qkv.weight"}, {y.z.w, "in_proj_z.weight"}, {y.a.w, "in_proj_a.weight"},
                                           {y.b.w, "in_proj_b.weight"}, {y.out.w, "out_proj.weight"}, {y.conv_w, "conv1d.weight"},
                                           {y.A_log, "A_log"}, {y.dt_bias, "dt_bias"}, {y.gnorm, "norm.weight"}});
        if (!y.ple) continue;
        qwen_held(t, at + "ple.", {{y.key.w, "key_proj.weight"}, {y.value.w, "value_proj.weight"}, {y.norm_key, "norm_key.weight"},
                                   {y.norm_query, "norm_query.weight"}, {y.norm_conv, "norm_conv.weight"}, {y.ple_conv, "conv1d.weight"}});
        for (auto &[v, name] : {std::pair<const std::vector<int64_t> &, const char *>{y.ng_mult, "layer_multipliers"},
                                {y.ng_vsz, "ngram_heads_vocab_sizes"}, {y.ng_off, "ngram_heads_offsets"}}) {
            const Bytes b = stored(m->f, {n + name});
            t.note(n + name, b.size(), b.size() == v.size() * 8 && !memcmp(v.data(), b.data(), b.size()));
        }
        if (s.fp8) {
            const Bytes b = stored(m->f, {n + "ngram_embedding.weight_scale"});
            t.note(n + "ngram_embedding.weight_scale", b.size(), widened(b) == std::vector<float>{y.ng_scale2});
        }
    }
    const QwMtp &d = *static_cast<const QwMtp *>(m->drafter.get());
    qwen_held(t, "mtp.", {{d.n_emb, "pre_fc_norm_embedding.weight"}, {d.n_hid, "pre_fc_norm_hidden.weight"}, {d.fc_e.w, "fc_embedding.weight"},
                          {d.fc_h.w, "fc_hidden.weight"}});
    qwen_mix(t, "mtp.hyper_connection_mixer.", d.mixer);
    qwen_rest(t, "mtp.layers.0.", d, d.moe.gate16), qwen_sparse(t, "mtp.layers.0.self_attn.", d);
    t.report();
}

// The rows that a position needs, of the embedding and of the n-gram table: they stay on the drive
void qwen_rows(stbl_model *m) {
    QwState &s = *qw_of(m);
    const int n = 512, per = 16, D = m->c.dim;
    const size_t row = s.fp8 ? 128 : 256, block = 4096;
    std::mt19937 rng(2);
    std::vector<int64_t> tokens(n);
    for (int i = 0; i < n; i++) tokens[i] = i % 50 == 7 ? s.c.eos : (int64_t)(rng() % s.c.eos);  // (some end a text)

    Bytes want;
    bool right = m->emb.fd[0] >= 0;
    for (int i = 0; right && i < n; i += 8) {
        const std::vector<int> t(tokens.begin() + i, tokens.begin() + i + 8);
        want.clear();
        for (int x : t) add(want, m->f, kEmbedding, (size_t)x * 2 * D, 2 * D);
        embed_rows(m, t.data(), 8);
        CK(cudaStreamSynchronize(m->st));
        right = !memcmp(on_gpu(m->embed), want.data(), want.size());
    }
    say("the tokens' embeddings are the file's rows", right);

    const std::string table = kText + "layers." + std::to_string(s.c.ple_layers[0]) + ".ple.ple_embedding.ngram_embedding.shard_";
    const std::string &file = m->f.paths[need(m->f, table + "0.weight").shard];
    uint64_t blocks = 0;  // bytes in the blocks of 4 KiB around the rows
    want.clear();
    for (int i = 0; i < n; i++) {
        int64_t at[per];
        qw_ng_hash(s).rows(tokens.data(), i, at);
        for (int64_t r : at) {
            const std::string part = table + std::to_string(r / s.c.ngram_part_rows) + ".weight";
            const size_t from = (size_t)(r % s.c.ngram_part_rows) * row, a = need(m->f, part).offset + from;
            add(want, m->f, part, from, row);
            blocks += (a + row + block - 1) / block * block - a / block * block;
        }
    }
    auto forwards = [&](uint8_t *to) {  // of 1 to 8 positions, as qw_begin and the n-gram layer do it
        s.hist.clear();
        for (int i = 0, k = 1; i < n; i += k, k = std::min(k % 8 + 1, n - i)) {
            s.hist.insert(s.hist.end(), tokens.begin() + i, tokens.begin() + i + k);
            qw_ng_read(m, k), qw_ng_wait(m);
            memcpy(to + i * per * row, s.ng_stage, k * per * row);
        }
    };
    auto prefill = [&](uint8_t *to) {
        s.hist = tokens;
        qw_ng_pool(qw_ng_items(s, 0, n, to));
    };
    typedef std::function<void(uint8_t *)> Read;
    for (auto &[how, read] : {std::pair<const char *, Read>{"forwards of 1 to 8 positions", forwards}, {"a prefill", prefill}}) {
        Bytes got;
        size_t before = 0, after = 0;
        uint64_t drive = 0;
        int tries = 0;
        bool past = false;
        do {  // (other programs read the file, too: test_reader.cpp)
            if (tries) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            before = cached_pages(file, true);
            got.assign(want.size(), 0xa5);
            drive = drive_bytes();
            read(got.data());
            drive = drive_bytes() - drive;
            after = cached_pages(file, false);
            past = !before && after <= 2 && drive >= blocks && drive <= blocks + (1 << 20);
        } while (++tries < 5 && got == want && !past);
        say(std::string("the n-gram rows of ") + how + " are the file's, and come past the page cache", got == want && past,
            std::to_string(after) + " pages in it, " + std::to_string(drive >> 10) + " KiB from the drive for blocks of " +
                std::to_string(blocks >> 10) + " KiB, try " + std::to_string(tries) + (got == want ? "" : "; the bytes differ"));
    }
    s.hist.clear();
}

// Every expert of layer il, or of the draft head's (the group after the layers), once it is in the cache: gate_up, then down; in FP8 gate, up and
// down, each with its scales behind it
size_t qwen_experts(stbl_model *m, int il, std::set<uint64_t> &sums, std::string &wrong) {
    const std::string at = (il < m->c.layers ? kText + "layers." + std::to_string(il) : "mtp.layers.0") + ".mlp.experts.";
    const size_t up = 2 * (size_t)m->c.inter * m->c.dim * 2, down = up / 2;
    std::vector<uint64_t> keys(m->c.experts);
    for (int e = 0; e < m->c.experts; e++) keys[e] = (uint64_t)il << 32 | (uint32_t)e;
    if (stbl_cache_warm(m, keys.data(), (int)keys.size()) != (int)keys.size()) throw std::runtime_error(std::string("the cache: ") + stbl_error(m));
    for (int e = 0; e < m->c.experts; e++) {
        Bytes b;
        const uint8_t *slot = on_gpu(m->ec.mem + (uint64_t)m->ec.where.at(keys[e]).first * m->ec.slot_bytes);
        auto matrix = [&](const std::string &name, size_t from, size_t bytes) {
            sums.insert(qw_ng_piece_sum(slot + b.size(), bytes, 0));
            add(b, m->f, name, from, bytes);
        };
        if (qw_of(m)->fp8) {
            for (const char *name : {".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"}) {
                const std::string of = at + std::to_string(e) + name;
                matrix(of, 0, down / 2), add(b, m->f, of + "_scale_inv", 0, down / 2 / (128 * 128) * 4);
            }
        } else {
            matrix(at + "gate_up_proj", e * up, up), matrix(at + "down_proj", e * down, down);
        }
        if (memcmp(slot, b.data(), b.size()) && wrong.empty()) wrong = at + std::to_string(e);
    }
    return keys.size();
}

void test_qwen(const std::string &dir, size_t matrices) {  // of an expert
    std::set<uint64_t> sums;
    std::string wrong, left;
    size_t experts = 0;
    g_compared.clear();
    setenv("STBL_DSPARK", "1", 1);  // the draft head
    for (int il = 0, all = 1; il < all; il++) {  // (a model for each layer: its cache need not hold more)
        setenv("STBL_EMBED_RESIDENT", il == 1 ? "1" : "0", 1);  // (not set, it depends on the free memory)
        stbl_model *m = load(dir, 300);
        all = m->c.layers + 1;
        if (!il) {
            qwen_trunk(m), qwen_rows(m);
            const QwFitSum q = qw_fit_sum(m, *qw_of(m), QwXf::kBf16, "", 300);  // (by which the recipe chooses where the memory is short)
            double table = 0, whole = 0;
            for (auto &[name, t] : m->f.tensors) whole += t.nbytes, table += name.find(".shard_") == std::string::npos ? 0 : t.nbytes;
            say("the recipe counts the bytes of the experts, of the table and of the rest",
                q.experts == (double)all * m->c.experts * (matrices == 2 ? 6 << 20 : 3 * ((1 << 20) + 256)) && q.table == table &&
                    q.experts + q.table + q.rest == whole, std::to_string(q.experts) + " " + std::to_string(q.table) + " " + std::to_string(q.rest));
        }
        if (il == 1) {
            const Bytes b = stored(m->f, {kEmbedding});
            say("the embedding is the file's where the whole of it is loaded", m->emb.fd[0] < 0 && !memcmp(on_gpu(m->embed), b.data(), b.size()));
        }
        experts += qwen_experts(m, il, sums, wrong);
        if (il + 1 == all)
            for (auto &[name, t] : m->f.tensors)
                if (!g_compared.count(name)) left += name + " ";
        stbl_close(m);
    }
    unsetenv("STBL_DSPARK"), unsetenv("STBL_EMBED_RESIDENT");
    say("the experts in the cache are those of the files, " + std::to_string(experts) + " of them", wrong.empty(), wrong);
    say("  (no two have a matrix in common)", sums.size() == matrices * experts, std::to_string(sums.size()) + " matrices");
    say("no tensor of the files is left out", left.empty(), left);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return printf("usage: test_weights DIR\n"), 2;
    try {
        printf("NemoChonk\n");
        test_model(std::string(argv[1]) + "/nemochonk");
        printf("Qwen4-35B-A3B\n");
        test_qwen(std::string(argv[1]) + "/qwen", 2);
        printf("Qwen4-35B-A3B-FP8\n");
        test_qwen(std::string(argv[1]) + "/qwen-fp8", 3);
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_weights: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
