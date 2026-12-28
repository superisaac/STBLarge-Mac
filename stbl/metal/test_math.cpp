// The numbers of the Metal kernels (metal/ops/common.h, metal/ops/math.h; docs/metal.md, step 3.1a). Over all 2^32 floats: the
// conversions, square roots and divisions give the nearest value, and the library functions the bits that the same code gives on the
// CPU, within the errors that it states. The sums, products and quotients of two and three numbers are IEEE's too, the 64-bit integers
// become the nearest float, and a warp adds in CUDA's order.
//   python3 stbl/metal/test_programs.py math    builds this program and runs it
#pragma clang fp contract(off)
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <atomic>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "metal/launch.h"
#include "metal/mem_runtime.h"

// metal/ops/math.h on the CPU
namespace cpu {
using uint = unsigned;
template <class T, class F>
T as_type(F f) {
    T t;
    static_assert(sizeof t == sizeof f);
    memcpy(&t, &f, sizeof t);
    return t;
}
inline float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline float rint(float x) { return __builtin_rintf(x); }
inline float fabs(float x) { return __builtin_fabsf(x); }
inline float copysign(float x, float s) { return __builtin_copysignf(x, s); }
#include "metal/ops/math.h"
}  // namespace cpu

namespace {

int g_failed = 0;
void say(const std::string &name, bool ok, const std::string &detail = "") {
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    fflush(stdout);
    g_failed += !ok;
}
void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck(x, #x)

template <class T>
struct Shared {  // memory that the CPU and the GPU see
    T *gpu = nullptr, *cpu;
    explicit Shared(size_t n) {
        CK(cudaMalloc(&gpu, n * sizeof(T)));
        cpu = (T *)mtl_gpu_to_cpu((uint64_t)gpu);
    }
    ~Shared() { cudaFree(gpu); }
};

float number(uint32_t u) { return cpu::as_type<float>(u); }
uint32_t bits(float x) { return cpu::as_type<uint32_t>(x); }
std::string text(double x) {
    char s[64];
    snprintf(s, sizeof s, "%a", x);
    return s;
}

const unsigned kThreads = std::max(1u, std::thread::hardware_concurrency());
// f(thread, from, to) for the parts of 0 .. n - 1
template <class F>
void on_all_cores(uint32_t n, F f) {
    std::vector<std::thread> t;
    for (unsigned k = 0; k < kThreads; k++) t.emplace_back(f, k, (uint32_t)((uint64_t)n * k / kThreads), (uint32_t)((uint64_t)n * (k + 1) / kThreads));
    for (auto &x : t) x.join();
}

constexpr double kLeast = 0x1p-126;  // the smallest normal number: to the GPU's operations what is below is 0
constexpr uint32_t kPiece = 1u << 24;
constexpr MtlKernel k_math{"test_math"}, k_math3{"test_math3"}, k_integers{"test_integers"}, k_warp{"test_warp"}, k_matrix{"test_matrix"};

// The GPU computes f of every float. right(x, y, error) says whether the bits y are right for x, and may set how many units in the last
// place they are off; no more than `allowed` is.
template <class F>
void every_float(const std::string &name, int f, double allowed, F right) {
    Shared<uint32_t> y(kPiece);
    std::atomic<uint64_t> wrong{0};
    std::atomic<uint32_t> example{0};
    std::vector<double> worst(kThreads, 0);
    for (uint64_t first = 0; first < 1ull << 32; first += kPiece) {
        launch(k_math, kPiece / 256, 256, 0, nullptr, y.gpu, (uint32_t)first, f);
        CK(cudaStreamSynchronize(nullptr));
        on_all_cores(kPiece, [&](unsigned t, uint32_t from, uint32_t to) {
            uint64_t bad = 0;
            double most = 0;
            for (uint32_t i = from; i < to; i++) {
                const uint32_t u = (uint32_t)first + i;
                double error = 0;
                if (!right(number(u), y.cpu[i], error)) bad++, example = u;
                if (error > most) most = error;
            }
            wrong += bad, worst[t] = std::max(worst[t], most);
        });
    }
    double most = 0;
    for (double w : worst) most = std::max(most, w);
    char d[160];
    if (wrong) snprintf(d, sizeof d, "%llu of 2^32 floats, one is %a", (unsigned long long)wrong, number(example));
    else snprintf(d, sizeof d, allowed > 0 ? "off by at most %.4f units in the last place" : "all 2^32 floats", most);
    say(name, !wrong && most <= allowed, d);
}

// got has the bits of want; where the exact value is below the normal numbers, or want is NaN, 0 and any NaN do
bool same(uint32_t got, float want, double exact) {
    if (got == bits(want)) return true;
    return exact != exact ? isnan(number(got)) : fabs(exact) < kLeast && !(got & 0x7fffffffu);
}
bool same(uint32_t got, float want) { return same(got, want, want); }
// How many units in the last place y is off. For what is below the normal numbers it must be 0, and infinite for what is above them.
double units(float y, double exact) {
    if (exact != exact) return 0;
    if (fabs(exact) < kLeast) return y == 0 ? 0 : INFINITY;
    if (fabs(exact) >= 0x1p128) return y == copysign(INFINITY, exact) ? 0 : INFINITY;
    return fabs(y - exact) / scalbn(1.0, ilogb(exact) - 23);
}
double normal(float x) { return fabsf(x) < kLeast ? x * 0.0 : x; }  // x as the GPU's operations take it

// Whether y is the float nearest to 1 / sqrt(x), in integers: x = X 2^a, y = Y 2^b, and the middles between y and its neighbours
// are (4 Y + 2) 2^(b - 2) and (4 Y - 2) 2^(b - 2), or (4 Y - 1) 2^(b - 2) below a power of two
bool nearest_rsqrt(float x, float y) {
    int a, b;
    const auto X = (unsigned __int128)ldexp(frexp((double)x, &a), 24), Y = (unsigned __int128)ldexp(frexp((double)y, &b), 24);
    const unsigned __int128 up = 4 * Y + 2, down = 4 * Y - (Y == 1 << 23 ? 1 : 2), one = (unsigned __int128)1 << (24 - a + 2 * (26 - b));
    return down * down * X <= one && one <= up * up * X;
}

void one_argument() {
    every_float("bf16r gives the nearest BF16 value, ties to even", 0, 0, [](float x, uint32_t y, double &) {
        const uint32_t u = bits(x);
        return same(y, x != x ? x : number((u + 0x7fffu + (u >> 16 & 1)) & 0xffff0000u));
    });
    const auto e4m3 = [](float x, int &e) {  // |x| in units of its last place, 2^(e - 3), rounded
        const double a = fabs(fmin(fmax((double)x, -448.0), 448.0));
        e = a < 0x1p-6 ? -6 : ilogb(a);
        return nearbyint(ldexp(a, 3 - e));
    };
    every_float("e4m3_round the nearest E4M3 value, ties to even, within +-448", 1, 0, [&](float x, uint32_t y, double &) {
        int e;
        const double r = e4m3(x, e);
        return x != x || y == bits(copysignf((float)ldexp(r, e - 3), x));
    });
    every_float("e4m3_code its code", 2, 0, [&](float x, uint32_t y, double &) {
        int e;
        const double r = e4m3(x, e);
        return x != x || y == (uint32_t)((e + 6) * 8 + (int)r) + (signbit(x) ? 128u : 0u);
    });
    every_float("the square root is the nearest value", 3, 0, [](float x, uint32_t y, double &) { return same(y, (float)sqrt(normal(x)), sqrt(normal(x))); });
    every_float("so is 1 over the square root", 4, 0, [](float x, uint32_t y, double &) {
        if (!(x >= (float)kLeast && x < INFINITY)) return same(y, (float)(1 / sqrt(normal(x))));
        return nearest_rsqrt(x, number(y)) && y == bits((float)(1 / sqrt((double)x)));  // (and the harness's way to it is right)
    });
    every_float("and 1 / x", 5, 0, [](float x, uint32_t y, double &) { return same(y, (float)(1 / normal(x)), 1 / normal(x)); });
    every_float("and x / 448", 6, 0, [](float x, uint32_t y, double &) { return same(y, (float)(normal(x) / 448), normal(x) / 448); });
    every_float("expf has the CPU's bits", 7, 1, [](float x, uint32_t y, double &error) { return error = units(number(y), exp((double)x)), same(y, cpu::expf(x)); });
    every_float("tanhf", 8, 1.34, [](float x, uint32_t y, double &error) { return error = units(number(y), tanh((double)x)), same(y, cpu::tanhf(x)); });
    every_float("log1pf", 9, 1, [](float x, uint32_t y, double &error) {
        if (!(x > -1 && x < 0x1p126f)) return true;
        return error = units(number(y), log1p((double)x)), same(y, cpu::log1pf(x));
    });
    every_float("logf", 14, 1, [](float x, uint32_t y, double &error) {
        if (!(x >= (float)kLeast && x < INFINITY)) return true;
        return error = units(number(y), log((double)x)), same(y, cpu::logf(x));
    });
    every_float("exp2f, of one number and of four", 15, 1, [](float x, uint32_t y, double &error) { return error = units(number(y), exp2((double)x)), same(y, cpu::exp2f(x)); });
}

void codes() {
    Shared<uint32_t> y(1 << 18);
    const auto run = [&](int f, unsigned n = 65536) {
        launch(k_math, n / 256, 256, 0, nullptr, y.gpu, 0u, f);
        CK(cudaStreamSynchronize(nullptr));
    };
    run(10);
    std::string bad;
    for (int c = 0; c < 256; c++) {
        const int e = c >> 3 & 15, m = c & 7;
        const double v = e ? ldexp(8 + m, e - 10) : ldexp(m, -9);
        if (y.cpu[c] != bits((float)(c & 128 ? -v : v))) bad += " " + std::to_string(c);
    }
    say("e4m3_value of the 256 codes", bad.empty(), bad);
    std::vector<uint32_t> value(y.cpu, y.cpu + 256);
    run(13, 1 << 18);
    for (int i = 1 << 10; i < 247 << 10; i++) {
        const double v = ldexp((double)number(value[i % 256]), (i >> 10) - 127);
        if (!same(y.cpu[i], (float)v, v)) bad += " " + std::to_string(i);
    }
    say("mxfp8x4 of each code in each of its 4 places, times 2^-126 to 2^119", bad.empty(), bad.substr(0, 60));
    run(11);
    for (int c = 0; c < 256; c++)
        if (number(y.cpu[c]) != (float)(c ? ldexp(1.0, c - 127) : 0.0)) bad += " " + std::to_string(c);  // (255: infinity)
    say("e8m0 of the 256 codes", bad.empty(), bad);
    run(12);
    for (uint32_t c = 0; c < 65536; c++)
        if (!same(y.cpu[c], number(c << 16))) bad += " " + std::to_string(c);
    say("a BF16 value becomes the float it is, for all 65,536 codes", bad.empty(), bad.substr(0, 60));
}

void three_arguments() {
    constexpr uint32_t n = 1u << 22;
    Shared<float> a(n), b(n), c(n), y(5 * n);
    const char *const what[] = {"a + b", "a - b", "a b", "a / b", "fma(a, b, c)"};
    std::atomic<uint64_t> wrong[5] = {};
    const int rounds = 24;
    for (int round = 0; round < rounds; round++) {
        on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
            std::mt19937_64 rng((uint64_t)round << 32 | from);
            for (uint32_t i = from; i < to; i++) {
                const uint64_t r = rng(), q = rng();
                const auto any = [](uint32_t u, int spread) { return number((u & 0x807fffffu) | (127 - spread + (u >> 23 & 255) % (2 * spread)) << 23); };
                const float x = any((uint32_t)r, 30), v = any((uint32_t)(r >> 32), 30);
                float w = any((uint32_t)q, 60);
                const int kind = i % 4;
                if (kind == 1) w = -(x * v) * (1 + (float)((int)(q >> 60) - 8) * 0x1p-23f);     // the sum nearly cancels
                if (kind == 2) w = scalbnf(x * v, 24 + (int)(q >> 32 & 1));                     // the product is about half of the sum's last place
                a.cpu[i] = x, c.cpu[i] = w;
                b.cpu[i] = kind == 3 ? -x * (1 + (float)((int)(q >> 60) - 8) * 0x1p-23f) : v;  // a + b nearly cancels
            }
        });
        launch(k_math3, n / 256, 256, 0, nullptr, y.gpu, a.gpu, b.gpu, c.gpu, n);
        CK(cudaStreamSynchronize(nullptr));
        on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
            for (uint32_t i = from; i < to; i++) {
                const float x = a.cpu[i], v = b.cpu[i], w = c.cpu[i];
                const float want[5] = {x + v, x - v, x * v, x / v, __builtin_fmaf(x, v, w)};
                for (int k = 0; k < 5; k++)
                    if (!same(bits(y.cpu[(size_t)k * n + i]), want[k])) wrong[k]++;
            }
        });
    }
    for (int k = 0; k < 5; k++) say(std::string(what[k]) + " is the nearest value", !wrong[k], wrong[k] ? std::to_string(wrong[k]) + " wrong" : std::to_string(rounds * (uint64_t)n) + " numbers");
    // two numbers below the normal ones, and a product that is
    const float tiny[4][3] = {{0x1p-127f, 0x1p-130f, 0}, {0x1p-100f, 0x1p-27f, 0}, {0x1p-127f, 0x1p100f, 0x1p-30f}, {0x1p-126f, 1.f, 0}};
    for (int i = 0; i < 4; i++) a.cpu[i] = tiny[i][0], b.cpu[i] = tiny[i][1], c.cpu[i] = tiny[i][2];
    launch(k_math3, 1, 32, 0, nullptr, y.gpu, a.gpu, b.gpu, c.gpu, 4u);
    CK(cudaStreamSynchronize(nullptr));
    say("the operations take numbers below 2^-126 as 0, and give 0 for them",
        y.cpu[0] == 0 && y.cpu[2 * 4 + 1] == 0 && y.cpu[2 * 4 + 2] == 0 && y.cpu[4 * 4 + 2] == 0x1p-30f && y.cpu[2 * 4 + 3] == 0x1p-126f);
}

void integers() {
    constexpr uint32_t n = 1u << 22;
    Shared<uint64_t> a(n), b(n), hi(n);
    Shared<float> f(n);
    on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
        std::mt19937_64 rng(from + 1);
        for (uint32_t i = from; i < to; i++) {
            const uint64_t r = rng(), at = rng() % 40;
            a.cpu[i] = r >> rng() % 64, b.cpu[i] = rng() >> rng() % 64;
            // every other one is the middle of two floats, or the number above or below it
            if (i % 2) a.cpu[i] = ((r >> 40 | 1u << 23) << 1 | 1) << at, a.cpu[i] += at ? r % 3 - 1 : 0;
        }
    });
    a.cpu[0] = 0, a.cpu[2] = 1, a.cpu[4] = ~0ull, b.cpu[4] = ~0ull;
    launch(k_integers, n / 256, 256, 0, nullptr, f.gpu, hi.gpu, a.gpu, b.gpu, n);
    CK(cudaStreamSynchronize(nullptr));
    std::atomic<uint64_t> far{0}, wrong{0};
    on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
        for (uint32_t i = from; i < to; i++)
            far += bits(f.cpu[i]) != bits((float)a.cpu[i]), wrong += hi.cpu[i] != (uint64_t)((unsigned __int128)a.cpu[i] * b.cpu[i] >> 64);
    });
    say("a 64-bit integer becomes the nearest float, ties to even", !far, std::to_string(far ? (uint64_t)far : n) + (far ? " wrong" : " numbers"));
    say("mulhi of two is the upper half of their product", !wrong, std::to_string(wrong ? (uint64_t)wrong : n) + (wrong ? " wrong" : " products"));
}

// The sum of 32 values: those 16 apart first, then 8, 4, 2 and 1
float butterfly(const float *v) {
    float s[32];
    memcpy(s, v, sizeof s);
    for (int o = 16; o > 0; o >>= 1)
        for (int i = 0; i < o; i++) s[i] += s[i + o];
    return s[0];
}

void warps() {
    std::mt19937_64 rng(7);
    std::string bad;
    int warps = 0, other = 0;  // other: the sums that are not what a plain loop gives, so that the order shows
    for (const unsigned block : {32u, 64u, 256u, 1024u}) {
        const unsigned groups = 4096 / (block / 32), n = groups * block;
        Shared<float> v(n), warp(n), most(n), whole(n), whole_most(n);
        for (unsigned i = 0; i < n; i++) {
            const uint64_t r = rng();
            v.cpu[i] = number(((uint32_t)r & 0x807fffffu) | (127 - 12 + (uint32_t)(r >> 32) % 24) << 23);
        }
        launch(k_warp, groups, block, 0, nullptr, warp.gpu, most.gpu, whole.gpu, whole_most.gpu, v.gpu);
        CK(cudaStreamSynchronize(nullptr));
        for (unsigned g = 0; g < n; g += block) {
            float all = 0, all_most = -INFINITY, line = 0;
            for (unsigned w = g; w < g + block; w += 32, warps++) {
                const float s = butterfly(v.cpu + w);
                float m = -INFINITY;
                for (int i = 0; i < 32; i++) m = fmaxf(m, v.cpu[w + i]), line += v.cpu[w + i];
                for (int i = 0; i < 32; i++)
                    if (bits(warp.cpu[w + i]) != bits(s) || most.cpu[w + i] != m) bad = " a warp in a block of " + std::to_string(block);
                all += s, all_most = fmaxf(all_most, m);
            }
            for (unsigned i = 0; i < block; i++)
                if (bits(whole.cpu[g + i]) != bits(all) || whole_most.cpu[g + i] != all_most) bad += " a block of " + std::to_string(block);
            other += bits(all) != bits(line);
        }
    }
    if (other < 1000) bad += " the numbers do not show the order";
    say("the sums of a warp and of a block are added in CUDA's order, and every lane has them and the largest value", bad.empty(),
        bad.empty() ? std::to_string(warps) + " warps" : bad.substr(0, 100));
}

// The products of 8 x 8 matrices, in which the kernels of the vision tower add (models/mistral_large5/kernels_vision.metal). Metal does not
// say how these functions round. If this fails on a GPU, the kernels give other bits there, and metal/test_vision_kernels.py fails too.
void matrices() {
    constexpr uint32_t n = 1u << 16;
    Shared<float> a(n * 256), b(n * 256), c(n * 64);
    on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
        std::mt19937_64 rng(from + 2);
        for (uint32_t i = from; i < to; i++) {
            const int spread = 1 + i % 20;
            const auto any = [&] { return number(((uint32_t)rng() & 0x807fffffu) | (127 - spread + (uint32_t)(rng() % (2 * spread))) << 23); };
            float *x = a.cpu + (size_t)i * 256, *y = b.cpu + (size_t)i * 256;
            for (int k = 0; k < 256; k++) x[k] = any(), y[k] = any();
            // every other column of b takes back what its first half added: the roundings are left, which show the order
            for (int k = 0; k < 16; k++)
                for (int j = 0; j < 8; j++) {
                    x[j * 32 + k + 16] = x[j * 32 + k];
                    if (j % 2) y[(k + 16) * 8 + j] = -y[k * 8 + j];
                }
        }
    });
    launch(k_matrix, n / 4, 128, 0, nullptr, c.gpu, a.gpu, b.gpu);
    CK(cudaStreamSynchronize(nullptr));
    std::atomic<uint64_t> wrong{0}, other{0};  // other: the sums that are not what the additions give backwards
    on_all_cores(n, [&](unsigned, uint32_t from, uint32_t to) {
        for (uint32_t i = from; i < to; i++)
            for (int r = 0; r < 64; r++) {
                const float *x = a.cpu + (size_t)i * 256 + r / 8 * 32, *y = b.cpu + (size_t)i * 256 + r % 8;
                float s = 0, t = 0;
                for (int k = 0; k < 32; k++) s = __builtin_fmaf(x[k], y[k * 8], s), t = __builtin_fmaf(x[31 - k], y[(31 - k) * 8], t);
                wrong += !same(bits(c.cpu[(size_t)i * 64 + r]), s), other += bits(s) != bits(t);
            }
    });
    say("a product of matrices adds its terms with an fma each, in their order", !wrong && other > n * 16,
        wrong ? std::to_string(wrong) + " wrong" : std::to_string(n * 64) + " sums of 32");
}

}  // namespace

int main(int, char **argv) {
    try {
        std::string why;
        const std::string self = argv[0];
        if (!mtl_add_library((self.substr(0, self.rfind('/')) + "/test_kernels.metallib").c_str(), why)) throw std::runtime_error(why);
        codes();
        three_arguments();
        integers();
        warps();
        matrices();
        one_argument();
    } catch (const std::exception &e) {
        say("no exception", false, e.what());
    }
    printf("test_math: %d failed\n", g_failed);
    return g_failed != 0;
}
