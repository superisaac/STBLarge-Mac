// The weights of a loaded model (docs/metal.md, section 7, "The weights"): what the kernels read is what the checkpoint's files hold, the
// trunk's matrices after the load, and every expert in the cache, also after a decode that kept replacing them. The checkpoint is that of
// metal/small_model.py, which has NemoChonk's layers.
//   python3 stbl/metal/test_programs.py weights    builds this program, makes the checkpoint and runs it
#include "model.cu"  // the model's and the cache's structs are in its anonymous namespace

#include "metal/mem_runtime.h"

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    g_failed += !ok;
}

typedef std::vector<uint8_t> Bytes;

// The tensors `names`, one after another, as a read of the shards gives them
Bytes stored(const StDir &f, const std::vector<std::string> &names) {
    Bytes b;
    for (const std::string &n : names) {
        const StTensor &t = need(f, n);
        const size_t at = b.size();
        b.resize(at + t.nbytes);
        const int fd = open(f.paths[t.shard].c_str(), O_RDONLY);
        const ssize_t got = pread(fd, b.data() + at, t.nbytes, (off_t)t.offset);
        close(fd);
        if (got != (ssize_t)t.nbytes) throw std::runtime_error(n + ": cannot be read");
    }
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
    say("the trunk's weights on the GPU are those of the files, " + std::to_string(t.matrices) + " tensors or groups of them", !t.wrong,
        t.wrong ? std::to_string(t.wrong) + " differ, the first " + t.first : std::to_string(t.bytes >> 20) + " MiB");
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

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return printf("usage: test_weights DIR\n"), 2;
    try {
        test_model(argv[1]);
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_weights: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
