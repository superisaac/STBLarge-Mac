// cv::resize with INTER_AREA on a float32 RGB image, with the bits of OpenCV's Linux build for aarch64, which gave the official
// pixels of NemoChonk-Nano-95B-A7B-Preview (models/mistral_large5/vision_pre.py calls this on macOS). OpenCV's macOS build has other
// low bits from the same source: GCC, which builds the Linux wheel, fuses a product into the addition that uses it wherever it can
// (-ffp-contract=fast is its default), Apple's clang only within one expression, so not across two NEON intrinsics. Here each
// operation is written as that wheel's machine code has it (opencv-python-headless 5.1.0.95, manylinux_2_28_aarch64):
//   a downscale (both factors at least 1)  the table of cells in plain doubles: its product is also rounded to an index, and GCC
//                                          then leaves it alone; the sums over a cell are chains of fused multiply-adds, the first
//                                          product of a column's chain rounded by itself
//   bilinear (a side scaled up)            a weight is one fused operation in double, rounded to float32; of the two products of
//                                          a sum the second is rounded by itself and the first is fused
// Two whole factors are left to OpenCV: it adds whole numbers, far below 2^24 here, and rounds once, the same on every machine.
// Rewritten after OpenCV 5.1.0, modules/imgproc/src/resize.cpp (computeResizeAreaTab, ResizeArea_Invoker, HResizeLinear,
// VResizeLinear, resize; Copyright (C) 2000-2008, 2017 Intel Corporation, 2009 Willow Garage Inc., 2014-2015 Itseez Inc.), Apache
// License 2.0 (text in models/mistral_large5/LICENSE-Apache-2.0.txt).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#pragma STDC FP_CONTRACT OFF  // fused operations only where they are written

namespace {

constexpr int CN = 3;

template <class F>
void split(int n, int threads, F f) {
    const int t = std::max(1, std::min(threads, n));
    std::vector<std::thread> th;
    for (int i = 1; i < t; i++) th.emplace_back(f, (int)((int64_t)n * i / t), (int)((int64_t)n * (i + 1) / t));
    f(0, n / t);
    for (auto &x : th) x.join();
}

struct Cells {                // of one axis: what the source indices give to each output
    struct Part { int s; float w; };
    std::vector<Part> part;
    std::vector<int> first;   // [out + 1]: output d has part[first[d]] .. part[first[d + 1] - 1]
};

Cells cells(int in, int out, double scale) {
    Cells c;
    for (int d = 0; d < out; d++) {
        c.first.push_back((int)c.part.size());
        const double from = d * scale, to = from + scale, size = std::min(scale, in - from);
        const int s2 = std::min((int)std::floor(to), in - 1), s1 = std::min((int)std::ceil(from), s2);
        if (s1 - from > 1e-3) c.part.push_back({s1 - 1, (float)((s1 - from) / size)});
        for (int s = s1; s < s2; s++) c.part.push_back({s, (float)(1.0 / size)});
        if (to - s2 > 1e-3) c.part.push_back({s2, (float)(std::min(std::min(to - s2, 1.0), size) / size)});
    }
    c.first.push_back((int)c.part.size());
    return c;
}

void downscale(const float *src, int sw, int sh, float *dst, int dw, int dh, double fx, double fy, int threads) {
    const Cells cx = cells(sw, dw, fx), cy = cells(sh, dh, fy);
    const int W = dw * CN;
    split(dh, threads, [&](int d0, int d1) {
        std::vector<float> row(W);
        int have = -1;  // the source row whose sums are in row: the last one of an output row is often the next one's first
        for (int d = d0; d < d1; d++) {
            float *D = dst + (size_t)d * W;
            for (int p = cy.first[d]; p < cy.first[d + 1]; p++) {
                if (cy.part[p].s != have) {
                    const float *S = src + (size_t)(have = cy.part[p].s) * sw * CN;
                    for (int x = 0; x < dw; x++) {
                        float a = 0, b = 0, c = 0;
                        for (int q = cx.first[x]; q < cx.first[x + 1]; q++) {
                            const float *s = S + (size_t)cx.part[q].s * CN, w = cx.part[q].w;
                            a = std::fmaf(s[0], w, a), b = std::fmaf(s[1], w, b), c = std::fmaf(s[2], w, c);
                        }
                        row[x * CN] = a, row[x * CN + 1] = b, row[x * CN + 2] = c;
                    }
                }
                const float w = cy.part[p].w, *r = row.data();
                if (p == cy.first[d]) for (int i = 0; i < W; i++) D[i] = r[i] * w;
                else for (int i = 0; i < W; i++) D[i] = std::fmaf(r[i], w, D[i]);
            }
        }
    });
}

// output d of an axis lies between s and s + 1, with the weight w for s + 1 (INTER_AREA's rule where OpenCV interpolates)
struct Between { int s; float w; };

Between between(int d, double scale, double inv) {
    const int s = (int)std::floor(d * scale);
    const float f = (float)std::fma(-(double)(s + 1), inv, (double)(d + 1));
    return {s, f <= 0 ? 0.f : f - (float)std::floor(f)};
}

void bilinear(const float *src, int sw, int sh, float *dst, int dw, int dh, double fx, double fy, double ix, double iy, int threads) {
    std::vector<Between> bx(dw);
    int inside = dw;  // outputs from here on are copies of the last column
    for (int d = 0; d < dw; d++) {
        bx[d] = between(d, fx, ix);
        if (bx[d].s + 1 >= sw) bx[d] = {sw - 1, 0.f}, inside = std::min(inside, d);
    }
    const int W = dw * CN;
    split(dh, threads, [&](int d0, int d1) {
        std::vector<float> rows[2] = {std::vector<float>(W), std::vector<float>(W)};
        int have[2] = {-1, -1};
        auto row = [&](int s, int keep) -> int {  // which of rows has source row s; the one with row keep stays
            s = std::min(s, sh - 1);
            for (int k : {0, 1}) if (have[k] == s) return k;
            const int k = have[0] == keep;
            const float *S = src + (size_t)s * sw * CN;
            float *R = rows[k].data();
            have[k] = s;
            for (int x = 0; x < inside; x++) {
                const float *a = S + (size_t)bx[x].s * CN, w1 = bx[x].w, w0 = 1.f - w1;
                for (int c = 0; c < CN; c++) {
                    const float second = a[c + CN] * w1;
                    R[x * CN + c] = std::fmaf(a[c], w0, second);
                }
            }
            for (int x = inside; x < dw; x++) memcpy(R + x * CN, S + (size_t)bx[x].s * CN, CN * sizeof(float));
            return k;
        };
        for (int d = d0; d < d1; d++) {
            const Between y = between(d, fy, iy);
            const int k0 = row(y.s, -1), k1 = row(y.s + 1, have[k0]);
            const float *a = rows[k0].data(), *b = rows[k1].data(), w1 = y.w, w0 = 1.f - w1;
            float *D = dst + (size_t)d * W;
            for (int i = 0; i < W; i++) {
                const float second = b[i] * w1;
                D[i] = std::fmaf(a[i], w0, second);
            }
        }
    });
}

}  // namespace

// src [sh][sw][3] to dst [dh][dw][3], both contiguous. 0; 1 when both factors are whole numbers (nothing written: OpenCV's own
// result is the one); -1 for a size that is not positive
extern "C" int stbl_img_area(const float *src, int sw, int sh, float *dst, int dw, int dh, int threads) {
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return -1;
    const double ix = (double)dw / sw, iy = (double)dh / sh, fx = 1. / ix, fy = 1. / iy;
    if (std::fabs(fx - std::rint(fx)) < DBL_EPSILON && std::fabs(fy - std::rint(fy)) < DBL_EPSILON && fx >= 1 && fy >= 1) return 1;
    if (fx >= 1 && fy >= 1) downscale(src, sw, sh, dst, dw, dh, fx, fy, threads);
    else bilinear(src, sw, sh, dst, dw, dh, fx, fy, ix, iy, threads);
    return 0;
}
