// The sampler of core/sample.cu where metal/test_ops.py does not reach it (docs/metal.md, step 4.1): its candidates after a screened forward,
// and its errors. A screen of the head (ops/head_screen.cu) gives scores within a bound of the logits, but where within it is not for a test
// to choose. So this program has a core/sample.cu of its own, stands in for the two functions of the screen that it calls, and makes the
// scores up, at the ends of their bounds too. The candidates must come out as from the logits themselves. (metal/test_model.py samples after
// the library's own screen.)
//   python3 stbl/metal/test_programs.py sample    builds this program and runs it
#include "core/sample.cu"

#include <stdio.h>

#include <algorithm>
#include <functional>
#include <random>
#include <vector>

#include "metal/mem_runtime.h"

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    fflush(stdout);
    g_failed += !ok;
}

template <class T>
T *cpu(T *gpu) {
    return (T *)mtl_gpu_to_cpu((uint64_t)gpu);
}
template <class T>
struct Shared {  // memory that the CPU and the GPU see
    T *gpu = nullptr, *cpu;
    explicit Shared(size_t n) {
        ck(cudaMalloc(&gpu, n * sizeof(T)), "memory");
        cpu = ::cpu(gpu);
    }
    ~Shared() { cudaFree(gpu); }
};

float bf16_round(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7fffu + (u >> 16 & 1)) & 0xffff0000u;
    memcpy(&v, &u, 4);
    return v;
}

constexpr int V = 40000, kDim = 64, kN = 8, kCap = 4096;
const float *g_y;  // the head's logits [kN][V], before a head that rounds has rounded them

}  // namespace

extern "C" {

void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st) {
    ck(cudaStreamSynchronize(st), "sync");
    for (int j = 0; j < n; j++) {
        double s = 0;
        for (int i = 0; i < k; i++) s += pow(cpu(x)[(size_t)j * k + i], 2);
        cpu(out)[j] = nextafterf((float)sqrt(s), INFINITY);
    }
}
void stbl_head_screen_fin(int *, float *val, const void *, const float *, int, const int *, const int *cand, const int *count, int n, int cap,
                          cudaStream_t st) {
    ck(cudaStreamSynchronize(st), "sync");
    for (int j = 0; j < n; j++)
        for (int i = 0; cpu(count)[j] <= cap && i < cpu(count)[j]; i++) cpu(val)[(size_t)j * cap + i] = g_y[(size_t)j * V + cpu(cand)[(size_t)j * cap + i]];
}

}  // extern "C"

namespace {

struct Candidate {
    int tok;
    float y;
    double u;
    bool operator==(const Candidate &o) const { return tok == o.tok && !memcmp(&y, &o.y, 4) && !memcmp(&u, &o.u, 8); }
};
using Rows = std::vector<std::vector<Candidate>>;  // each row's in the order of the tokens

Rows run(const StblSgpu &q, int *info) {
    std::vector<int> cnt(q.n), tok((size_t)q.n * q.cap);
    std::vector<float> y((size_t)q.n * q.cap);
    std::vector<double> u((size_t)q.n * q.cap);
    stbl_sgpu_run(&q, cnt.data(), tok.data(), y.data(), u.data(), info);
    Rows r(q.n);
    for (int j = 0; j < q.n; j++) {
        for (size_t i = (size_t)j * q.cap; i < (size_t)j * q.cap + cnt[j]; i++) r[j].push_back({tok[i], y[i], u[i]});
        std::sort(r[j].begin(), r[j].end(), [](const Candidate &a, const Candidate &b) { return a.tok < b.tok; });
    }
    return r;
}

// The tokens that top_k keeps
Rows keep(Rows r, int k) {
    for (auto &row : r) {
        std::vector<float> y;
        for (const Candidate &c : row) y.push_back(c.y);
        std::sort(y.begin(), y.end(), std::greater<float>());
        const float least = y[std::min<size_t>(k, y.size()) - 1];
        row.erase(std::remove_if(row.begin(), row.end(), [&](const Candidate &c) { return c.y < least; }), row.end());
    }
    return r;
}

void screened() {
    constexpr int kRounds = 12;
    std::mt19937_64 rng(5);
    const auto uniform = [&](double lo, double hi) { return (float)(lo + (hi - lo) * (double)(rng() >> 11) * 0x1p-53); };
    Shared<uint32_t> head(V * kDim / 2);
    Shared<float> x(kN * kDim), y(kN * V), cb(V), logits(kN * V);
    g_y = y.cpu;
    for (int i = 0; i < V * kDim / 2; i++) {  // the second half of the rows is the first one again: each logit is there twice
        const float w = bf16_round(uniform(-1, 1));
        memcpy((char *)head.cpu + 2 * i, (const char *)&w + 2, 2), memcpy((char *)head.cpu + 2 * i + V * kDim, (const char *)&w + 2, 2);
    }
    static const char model = 0;
    struct Way {
        double T;
        int k;
        const char *kind;
        int right, entries, rows;
    };
    std::vector<Way> ways;
    for (const char *const kind : {"", ", a head that rounds", ", bounds so wide that it takes the full head"})
        for (const auto &[T, k] : {std::pair{0.8, 0}, {2.5, 0}, {0.8, 1}, {1.0, 50}}) ways.push_back({T, k, kind, 0, 0, 0});
    for (int round = 0; round < kRounds; round++) {
        double norm[kN] = {};
        for (int i = 0; i < kN * kDim; i++) x.cpu[i] = uniform(-1, 1), norm[i / kDim] += pow(x.cpu[i], 2);
        for (double &v : norm) v = sqrt(v);
        stbl_gemv_bf16_n(y.gpu, head.gpu, x.gpu, kDim, V, kDim, 0, 0, kN, nullptr);
        ck(cudaStreamSynchronize(nullptr), "the logits");
        int64_t pos[kN];
        for (int64_t &t : pos) t = (int64_t)(rng() >> 30);
        for (Way &w : ways) {
            const bool hb = strstr(w.kind, "rounds"), wide = strstr(w.kind, "wide");
            for (int i = 0; i < V; i++) cb.cpu[i] = wide ? 3 : powf(10, uniform(-4, -1.5));
            StblSgpu q{&model, 0, logits.gpu, cb.gpu, head.gpu, x.gpu, pos, rng(), rng() % 4, w.T, V, kDim, kN, kN, kCap, w.k, 1, hb, nullptr};
            int full_info[4], info[4];
            for (int i = 0; i < kN * V; i++) logits.cpu[i] = hb ? bf16_round(y.cpu[i]) : y.cpu[i];
            const Rows full = run(q, full_info);
            for (int i = 0; i < kN * V; i++) {  // as far from the logits as the bounds allow
                const double far = cb.cpu[i % V] * norm[i / V];
                float z = (float)(y.cpu[i] + (rng() % 2 ? far : -far));
                while (fabs((double)z - y.cpu[i]) > far) z = nextafterf(z, y.cpu[i]);
                logits.cpu[i] = z;
            }
            q.full = 0;
            const Rows got = run(q, info);
            // (temperature alone: the same ones, for the last step takes only those that can win by their logits)
            w.right += (w.k ? keep(got, w.k) == keep(full, w.k) : got == full) && full_info[0] == 1 && info[0] == (wide ? 2 : 0);
            w.entries += info[1], w.rows += info[2];
        }
    }
    for (const Way &w : ways) {
        char what[200], found[80];
        snprintf(what, sizeof what, "the candidates from a screen's scores, T %g, top_k %d%s", w.T, w.k, w.kind);
        snprintf(found, sizeof found, "%d, after %d rows of the head", w.entries, w.rows);
        say(what, w.right == kRounds, w.right == kRounds ? found : std::to_string(kRounds - w.right) + " of " + std::to_string(kRounds) + " rounds are wrong");
    }
}

std::string error(const std::function<void()> &f) {
    try {
        f();
    } catch (const std::exception &e) {
        return e.what();
    }
    return "no error";
}

void errors() {
    Shared<float> logits(kN * V);
    std::vector<int64_t> pos(kN, 7);
    static const char model = 0;
    for (const int k : {0, 3}) {
        StblSgpu q{&model, 0, logits.gpu, nullptr, nullptr, nullptr, pos.data(), 1, 0, 1.0, V, kDim, kN, kN, kCap, k, 1, 0, nullptr};
        int info[4];
        for (int i = 0; i < kN * V; i++) logits.cpu[i] = (float)(i * 37 % V) / 100;
        const Rows r = run(q, info);
        say("logits without a NaN, top_k " + std::to_string(k), info[0] == 1);
        logits.cpu[5 * V + 34321] = NAN;
        const std::string nan = error([&] { run(q, info); });
        say("  one NaN is an error", nan == "sample: a NaN logit", nan);
        logits.cpu[5 * V + 34321] = 0;
        say("  and the next logits have their candidates", run(q, info).size() == r.size());
    }
    StblSgpu q{&model, 0, logits.gpu, nullptr, nullptr, nullptr, pos.data(), 1, 0, 1.0, V, kDim, kN, kN, kCap, 3, 1, 0, nullptr};
    int info[4];
    std::fill_n(logits.cpu + 2 * V, V, 1.f);
    const std::string many = error([&] { run(q, info); });
    say("40,000 equal logits with top_k are too many candidates", many == "sample: more candidates than cap from the full logits", many);
}

}  // namespace

int main() {
    try {
        screened();
        errors();
    } catch (const std::exception &e) {
        say("no exception", false, e.what());
    }
    printf("test_sample: %d failed\n", g_failed);
    return g_failed != 0;
}
