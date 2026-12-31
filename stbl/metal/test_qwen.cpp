// The host side of Qwen4-35B-A3B on macOS (docs/qwen4-metal.md, step 1): the recipe takes the release's configuration and sets the switches that
// have another value on macOS, for its load alone; a form without a Metal version is off, and an error when it is asked for; the shared
// kernels ask whether a stream's router takes the softmax and whether a matrix is an output head with BF16 logits. Also that the recipe's own
// kernels refuse other sizes, and the forms of the 4-bit checkpoint (step 3).
//   python3 stbl/metal/test_programs.py qwen    builds this program and runs it
#include "model.cu"  // the recipe is in its anonymous namespace

#include "metal/mem_runtime.h"

extern char **environ;

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    fflush(stdout);
    g_failed += !ok;
}
template <class F>
std::string error(F f) {
    try {
        f();
    } catch (const std::exception &e) {
        return e.what();
    }
    return "";
}
bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

// What the load reads of the release's config.json
const char *const kConfig = R"({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": {
    "eos_token_id": 248044, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_size": 2048, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4, "layer_types": ["linear_attention",
    "linear_attention", "linear_attention", "full_attention", "linear_attention"], "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_value_head_dim": 128, "moe_intermediate_size": 512,
    "mtp": {"num_hidden_layers": 1, "rope_theta": 10000000}, "mtp_num_hidden_layers": 1, "ngram_size": 3, "num_attention_heads": 16,
    "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 5, "num_key_value_heads": 2, "output_gate_type": "sigmoid",
    "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}, "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128, "vocab_size": 248320}})";

// A model whose load has read its configuration, and nothing else
struct Config {
    std::unique_ptr<stbl_model> m = std::make_unique<stbl_model>();
    Config(const std::string &dir, const std::string &text = kConfig) {
        FILE *f = fopen((dir + "/config.json").c_str(), "w");
        if (!f || fputs(text.c_str(), f) < 0 || fclose(f)) throw std::runtime_error("cannot write " + dir + "/config.json");
        CkptMeta g;
        std::string e;
        m->recipe = make_recipe(dir);
        if (!g.open(dir, e)) throw std::runtime_error(e);
        m->recipe->meta(g, dir);
        m->recipe->load(m.get(), g, LoadStep::kConfig);
    }
};

std::string env(const char *k) {
    const char *v = getenv(k);
    return v ? v : "unset";
}

// (first, for the forms' switches are read once a process)
void test_forms(const std::string &dir) {
    for (const char *k : {"STBL_QW_QSA_PAR", "STBL_QW_PF_XBATCH", "STBL_QW_GATE1"}) {
        setenv(k, "1", 1);
        const std::string e = error([&] {
            Config c(dir);
            stbl_qw_gate1_on();  // (a forward asks for this one, not the load)
        });
        say(std::string(k) + "=1 is an error, for the form has no Metal version", has(e, k) && has(e, "no Metal version"), e);
        unsetenv(k);
    }
    say("the forms are off, and hold no memory", !stbl_qw_qsa_par_on() && !stbl_qw_pf_xbatch() && !stbl_qw_gate1_on() && !stbl_qw_qsa_par_forget() &&
                                                     !stbl_qw_xpipe_forget() && !stbl_qw_shpipe_forget());
}

void test_config(const std::string &dir) {
    const std::vector<std::pair<const char *, const char *>> on_a_mac = {
        {"STBL_QW_QSA_PAR", "0"}, {"STBL_QW_PF_XBATCH", "0"}, {"STBL_QW_ENGRAM_MEM", "0"}, {"STBL_QW_ROPE_HOST", "1"},
        {"STBL_F11", "0"},        {"STBL_F12", "0"},          {"STBL_F11_RES", "0"},       {"STBL_F12_RES", "0"},
    };
    {
        Config x(dir);
        const Cfg &c = x.m->c;
        QwState &s = *qw_of(x.m.get());
        say("config.json of the release gives the recipe and its sizes",
            !strcmp(x.m->recipe->name(), "qwen4_moe") && c.layers == 5 && c.dim == 2048 && c.experts == 256 && c.topk == 8 && c.hc == 4 &&
                s.kind == QwKind::kBf16 && s.round == &kQwRoundHf && s.c.lv_heads == 32 && s.c.heads == 16 && s.c.ngram_hd == 128 && !s.fp8 &&
                &x.m->recipe->expert_op(0) == &kQwXopBf16,
            x.m->recipe->name());
        say("a position's record has the 6208 values of 16 keys and 32 values, gates and factors", stbl_qw_gdn_rec_row(s.c.lv_heads) == 6208);
        std::string bad;
        for (auto &[k, v] : on_a_mac)
            if (env(k) != v) bad += std::string(k) + " " + env(k) + " ";
        say("the switches have their values for a Mac during the load", bad.empty(), bad);
        for (const char *k : {"STBL_DIRECT_SLOT", "STBL_PF_DEVTMP", "STBL_QW_GR_SEL", "STBL_QW_F11_MERGE", "STBL_QW_SHGU"})
            if (env(k) != "unset") bad += std::string(k) + " " + env(k) + " ";
        say("and what chooses among CUDA's kernels stays unset", bad.empty() && !s.gr_sel && !s.f11m && !s.shgu && !s.f11rd && s.gr_bf16, bad);
        say("no guess during a stall", !x.m->recipe->guesses());
        qw_env_restore(s);
        for (char **e = environ; *e; e++)
            if (!strncmp(*e, "STBL_", 5)) bad += std::string(*e) + " ";
        say("nothing of it stays in the environment", bad.empty(), bad);
    }
    {
        for (auto [k, v] : {std::pair<const char *, const char *>{"STBL_QW_ENGRAM_MEM", "1"}, {"STBL_QW_ROPE_HOST", "0"}, {"STBL_SPEC_PF", "2"}}) setenv(k, v, 1);
        Config x(dir);
        const std::string in = env("STBL_QW_ENGRAM_MEM") + env("STBL_QW_ROPE_HOST");
        qw_env_restore(*qw_of(x.m.get()));
        say("a switch that is set keeps its value", in == "10" && env("STBL_QW_ENGRAM_MEM") + env("STBL_QW_ROPE_HOST") == "10", in);
        say("STBL_SPEC_PF asks for the guess", x.m->recipe->guesses());
        for (const char *k : {"STBL_QW_ENGRAM_MEM", "STBL_QW_ROPE_HOST", "STBL_SPEC_PF"}) unsetenv(k);
    }
    {
        std::string t = kConfig;
        t.insert(t.rfind('}'), R"(, "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]})");
        Config x(dir, t);
        const QwState &s = *qw_of(x.m.get());
        say("config.json of the FP8 release gives the same with FP8 experts",
            s.fp8 && s.kind == QwKind::kBf16 && s.round == &kQwRoundHf && &x.m->recipe->expert_op(0) == &kQwXopFp8);
        qw_env_restore(*qw_of(x.m.get()));
    }
    // Qwen3.8-Flash-Next's sizes, one at a time (an n-gram's row is as wide as the hidden size)
    std::string taken;
    using Change = std::array<const char *, 3>;
    for (auto &one : {std::vector<Change>{{"\"hidden_size\": ", "2048", "2560"}, {"\"ple_embed_dim\": ", "2048", "2560"}},
                      {{"\"linear_num_value_heads\": ", "32", "48"}},
                      {{"\"num_attention_heads\": ", "16", "24"}}}) {
        std::string t = kConfig;
        for (auto [k, was, is] : one) {
            const std::string from = std::string(k) + was;
            t.replace(t.find(from), from.size(), std::string(k) + is);
        }
        const std::string e = error([&] { Config x(dir, t); });
        if (!has(e, "a configuration the kernels do not take")) taken += std::string(one[0][0]) + one[0][2] + " " + e + " ";
    }
    say("a model of other sizes is refused", taken.empty(), taken);
}

template <class T>
T *dev(const std::vector<T> &v) {
    T *p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> get(const T *p, size_t n, cudaStream_t st = nullptr) {
    std::vector<T> v(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// The recipe's kernels are for this model alone: an entry point takes what the recipe asks for (call 0), and with one argument of another model
// or of a form that Metal does not have (calls 1 to `wrong`) it is an error that says so.
void test_refused() {
    const float *in = dev(std::vector<float>(1 << 20));
    float *out = dev(std::vector<float>(1 << 20));
    const uint16_t *w = (const uint16_t *)in;
    const int *one = dev(std::vector<int>(KQ_SEL_CAP, 1));  // the sparse attention's keys, and how many
    struct Entry {
        const char *name;
        int wrong;
        std::function<void(int)> call;
    };
    std::string taken;
    for (const Entry &e : std::vector<Entry>{
             {"stbl_qw_hc_norm", 2, [&](int i) { stbl_qw_hc_norm(out, in, w, 1, i == 1 ? 2560 : 2048, i != 2, nullptr); }},
             {"stbl_qw_hc_lowrank_act", 1, [&](int i) { stbl_qw_hc_lowrank_act(out, in, 1, 256, i != 1, nullptr); }},
             {"stbl_qw_hc_mix", 2, [&](int i) { stbl_qw_hc_mix(out, nullptr, in, in, nullptr, 1, i == 1 ? 2560 : 2048, i != 2, nullptr); }},
             {"stbl_qw_hc_combine", 2, [&](int i) { stbl_qw_hc_combine(out, in, in, in, 1, i == 1 ? 2560 : 2048, i == 2 ? 1 : 2, nullptr); }},
             {"stbl_qw_hc_combine_norm", 2,
              [&](int i) { stbl_qw_hc_combine_norm(out, out + 8192, in, in, in, w, 1, i == 1 ? 2560 : 2048, i == 2 ? 0 : 2, 0, nullptr); }},
             {"stbl_qw_shared_act", 1, [&](int i) { stbl_qw_shared_act(out, in, in, 1, 512, i != 1, nullptr); }},
             {"stbl_qw_shared_gate", 2, [&](int i) { stbl_qw_shared_gate(out, in, in, 1, i == 1 ? 2560 : 2048, i != 2, nullptr); }},
             {"stbl_qw_gdn_rec_row", 1, [&](int i) { stbl_qw_gdn_rec_row(i == 1 ? 48 : 32); }},
             {"stbl_qw_gdn_conv", 2, [&](int i) { stbl_qw_gdn_conv(out, out + 8192, in, w, 1, 0, 11, 1, i == 1 ? 48 : 32, i != 2, nullptr); }},
             {"stbl_qw_gdn_prep", 2, [&](int i) { stbl_qw_gdn_prep(out, out + 8192, in, in, in, w, w, 1, i == 1 ? 48 : 32, i != 2, 0, nullptr); }},
             {"stbl_qw_gdn_rec", 3,
              [&](int i) {
                  stbl_qw_gdn_rec(out, in, 0, in, in, out + (1 << 19), 1, 0, 1, i == 1 ? 48 : 32, i == 2, nullptr, i == 3 ? 0 : -1, -1);
              }},
             {"stbl_qw_gdn_out", 2, [&](int i) { stbl_qw_gdn_out(out, in, in, w, 1, i == 1 ? 48 : 32, i != 2, nullptr); }},
             {"stbl_qw_qk_post", 3,
              [&](int i) {
                  stbl_qw_qk_post(out, out + 4096, out + 8192, in, in, w, w, in, 0, 1, i == 1 ? 24 : 16, i == 2 ? 0 : 2, nullptr, i == 3 ? 0 : -1, 0);
              }},
             {"stbl_qw_kv_write", 1, [&](int i) { stbl_qw_kv_write(out, out + 512, in, in, 0, 1, i == 1, i == 1, nullptr); }},
             {"stbl_qw_idx_post", 2, [&](int i) { stbl_qw_idx_post(out, out + 512, in, w, in, 0, 1, i == 1, nullptr, i == 2 ? 0 : -1, 0); }},
             {"stbl_qw_idx_pool", 1, [&](int i) { stbl_qw_idx_pool(out, in, w, in, 0, 1, i == 1, nullptr); }},
             {"stbl_qw_idx_select", 2,
              [&](int i) {
                  stbl_qw_idx_select((int *)out, (int *)out + KQ_SEL_CAP, nullptr, 0, in, in, 0, 1, KQ_SEL_CAP, i == 1, nullptr, i == 2 ? 0 : -1, 0);
              }},
             {"stbl_qw_qsa_attn", 5,
              [&](int i) {
                  stbl_qw_qsa_attn(out, in, in, in, in, one, one, 0, 1, i == 1 ? 24 : 16, i == 2, i == 3 ? 1 : 2, i == 4, 1, nullptr, nullptr,
                                   i == 5 ? 0 : -1, 0);
              }},
             {"stbl_qw_ple", 3,
              [&](int i) {
                  stbl_qw_ple(out, out + 8192, in, w, w, w, w, out + 16384, 17, 0, 1, 1, i == 1 ? 2560 : 2048, i != 2, nullptr, i == 3 ? 0 : -1, 0);
              }},
             {"stbl_qw_ngram_bf16", 1, [&](int i) { stbl_qw_ngram_bf16(out, w, 1, i == 1 ? 2560 : 2048, nullptr); }},
             {"stbl_qw_ngram_fp8", 1, [&](int i) { stbl_qw_ngram_fp8(out, (const uint8_t *)in, 1.f, 1, i == 1 ? 2560 : 2048, nullptr); }},
         }) {
        bool right = error([&] { e.call(0); }).empty();
        for (int i = 1; i <= e.wrong; i++) {
            const std::string why = error([&] { e.call(i); });
            right = right && has(why, e.name) && has(why, "BF16");
        }
        if (!right) taken += std::string(e.name) + " ";
    }
    CK(cudaDeviceSynchronize());
    say("the recipe's kernels refuse other sizes, and the forms that Metal does not have", taken.empty(), taken);
    auto products = [&](int rows, int k, int dot) {
        const void *matrix = in;
        const float *x[8] = {in};
        float *y[8] = {out};
        const int cols = 1;
        return stbl_gemv_fp8b_cols(&matrix, &cols, x, y, 1, rows, k, 1, dot, nullptr);
    };
    say("the FP8 products say which matrices they take", products(512, 2048, 0) == 1 && products(500, 2048, 0) == 0 && products(512, 2000, 0) == 0);
    std::string why;
    for (auto &[name, call] : std::vector<std::pair<const char *, std::function<void()>>>{
             {"Metal has no dot 1", [&] { products(512, 2048, 1); }},
             {"stbl_act_quant_b128", [&] { stbl_act_quant_b128(out, 512, in, 500, 500, 1, nullptr); }},
             {"stbl_glm_swiglu_q", [&] { stbl_glm_swiglu_q(out, in, in, 500, 1, 500, INFINITY, nullptr); }}})
        if (!has(error(call), name)) why += std::string(name) + " ";
    CK(cudaDeviceSynchronize());
    say("  and are an error in the form of CUDA's tensor cores, and with rows that have no whole blocks", why.empty(), why);
}

void test_softmax() {
    cudaStream_t a, b;
    for (cudaStream_t *st : {&a, &b}) CK(cudaStreamCreateWithFlags(st, cudaStreamNonBlocking));
    std::vector<float> in(512);
    for (int i = 0; i < 512; i++) in[i] = (float)(i - 256) / 32;
    float *s = dev(in), *h = dev(std::vector<float>(512));
    auto scores = [&](cudaStream_t st) {
        stbl_sigmoid_to(h, s, 512, st);
        return get(h, 512, st);
    };
    const std::vector<float> sigmoid = scores(a);
    stbl_router_softmax_set(a, 256, STBL_RS_TORCH);
    stbl_router_softmax_set(a, 256, STBL_RS_TORCH);  // (a prefill sets it again)
    const std::vector<float> softmax = scores(a);  // (the two rows differ by a constant, and so have the same scores)
    const float sum = std::accumulate(softmax.begin(), softmax.begin() + 256, 0.f);
    say("a router whose stream takes the softmax gets it", std::equal(softmax.begin(), softmax.begin() + 256, softmax.begin() + 256) && fabsf(sum - 1) < 1e-5f, std::to_string(sum));
    std::string bad = error([&] { stbl_sigmoid(s, 300, a); });
    say("for rows of 256", has(bad, "not rows of 256") && get(s, 512) == in, bad);
    say("the routers of another stream keep the sigmoid", scores(b) == sigmoid);
    stbl_router_softmax_set(a, 0, 0);
    say("and so does this one once the softmax is off", scores(a) == sigmoid);
    for (cudaStream_t st : {a, b}) stbl_router_softmax_set(st, 256, STBL_RS_TORCH);
    say("two models have it at once", scores(a) == softmax && scores(b) == softmax);
    stbl_router_softmax_set(a, 0, 0);
    say("and one turns off its own alone", scores(a) == sigmoid && scores(b) == softmax);
    stbl_router_softmax_set(b, 0, 0);
    bad = error([&] { stbl_router_softmax_set(a, 512, STBL_RS_TORCH); });
    say("other numbers of experts are refused", has(bad, "512 experts"), bad);
    bad = error([&] { stbl_router_softmax_set(a, 256, STBL_RS_VLLM_CUDA); });
    say("and so are the 4-bit checkpoint's variants", has(bad, "torch's softmax"), bad);
    char many[9];  // (the streams' names are all that counts)
    for (int i = 0; i < 8; i++) stbl_router_softmax_set((cudaStream_t)&many[i], 256, STBL_RS_TORCH);
    bad = error([&] { stbl_router_softmax_set((cudaStream_t)&many[8], 256, STBL_RS_TORCH); });
    for (int i = 0; i < 8; i++) stbl_router_softmax_set((cudaStream_t)&many[i], 0, 0);
    say("8 models can have it at once", has(bad, "more than 8") && scores(a) == sigmoid, bad);
    CK(cudaStreamDestroy(a));
    CK(cudaStreamDestroy(b));
}

void test_head() {
    const int rows = 512, k = 256, n = 3;
    std::mt19937 rng(1);
    std::normal_distribution<float> d;
    std::vector<uint16_t> bits(rows * k);
    for (uint16_t &w : bits) {
        const float f = d(rng);
        uint32_t u;
        memcpy(&u, &f, 4), w = (uint16_t)(u >> 16);
    }
    void *head, *other;
    CK(cudaMalloc(&head, bits.size() * 2));
    CK(cudaMalloc(&other, bits.size() * 2));
    for (void *p : {head, other}) CK(cudaMemcpy(p, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice));
    std::vector<float> in(n * k);
    for (float &x : in) x = d(rng);
    float *x = dev(in), *y = dev(std::vector<float>(n * rows));
    auto gemv = [&](const void *w, int round_out) {
        stbl_gemv_bf16_n(y, w, x, k, rows, k, round_out, 0, n, nullptr);
        return get(y, n * rows);
    };
    const std::vector<float> exact = gemv(head, 0), rounded = gemv(head, 1);
    say("a matrix that is no such head", exact != rounded && !stbl_hb_owns(head) && !stbl_hb_owns(nullptr));
    stbl_hb_open(head, rows, k);
    say("the output head's logits are BF16 values", gemv(head, 0) == rounded && gemv(head, 1) == rounded && stbl_hb_owns(head) && !stbl_hb_order(head));
    say("another matrix's products stay as they are", gemv(other, 0) == exact && !stbl_hb_owns(other));
    std::string e = error([&] { stbl_hb_open(head, rows, k); });
    say("a head is opened once", has(e, "open already"), e);
    e = error([&] { stbl_hb_open(nullptr, rows, k); });
    say("and there has to be one", has(e, "no head"), e);
    // the screen, with the exact logits for the scores of the head's copy
    float *z = dev(exact), *cb = dev(std::vector<float>(rows));
    int *out = dev(std::vector<int>(4 * n));
    char *scratch = dev(std::vector<char>(stbl_head_screen_scratch(n, 64)));
    auto screen = [&](const void *w, int rows) {
        stbl_head_screen(out, z, cb, w, x, rows, k, n, 64, scratch, nullptr);
        return get(out, 4 * n);
    };
    auto greatest = [&](const std::vector<float> &logits, const std::vector<int> &got) {
        bool right = true;
        for (int j = 0; j < n; j++) {
            const float *row = logits.data() + j * rows, *top = std::max_element(row, row + rows);
            right &= got[4 * j] == top - row && !memcmp(&got[4 * j + 2], top, 4);
        }
        return right;
    };
    say("its screen finds the greatest of them", greatest(rounded, screen(head, rows)));
    say("and another matrix's that of the exact ones", greatest(exact, screen(other, rows)));
    e = error([&] { screen(head, rows - 8); });
    say("the screen of a part of the head is refused", has(e, "another shape"), e);
    e = error([&] { gemv(head, 0), stbl_gemv_bf16_n(y, head, x, k, rows, k, 0, 0, 9, nullptr); });
    say("after a product that fails the next one is rounded, too", has(e, "9 columns") && gemv(head, 0) == rounded, e);
    stbl_hb_open(other, rows, k);
    stbl_hb_close(head);
    say("closing it leaves another model's open", gemv(head, 0) == exact && gemv(other, 0) == rounded);
    stbl_hb_close(other);
    stbl_hb_close(other);
    say("and closed it is a matrix again", gemv(other, 0) == exact && !stbl_hb_owns(other));
    char many[9];  // (the heads' addresses are all that counts)
    for (int i = 0; i < 8; i++) stbl_hb_open(&many[i], 1, 1);
    e = error([&] { stbl_hb_open(&many[8], 1, 1); });
    for (int i = 0; i < 8; i++) stbl_hb_close(&many[i]);
    say("8 models can have such a head at once", has(e, "more than 8") && !stbl_hb_owns(&many[0]) && gemv(head, 0) == exact, e);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return printf("usage: test_qwen DIR\n"), 2;
    std::vector<std::string> set;  // the tests' own values only
    for (char **e = environ; *e; e++)
        if (!strncmp(*e, "STBL_", 5)) set.push_back(std::string(*e).substr(0, strcspn(*e, "=")));
    for (const std::string &k : set) unsetenv(k.c_str());
    try {
        test_forms(argv[1]);
        test_config(argv[1]);
        test_refused();
        test_softmax();
        test_head();
    } catch (const std::exception &e) {
        say("no error", false, e.what());
    }
    printf("test_qwen: %d failed\n", g_failed);
    return g_failed ? 1 : 0;
}
