// Qwen4-35B-A3B's FP8 experts in the layer-wise prefill, on macOS (ExpertOp::batch, declared in experts_fp8.cu; here because core/prefill.h's PfState is
// complete only at STBL_PART_PREFILL). Each pair's column goes through the decode path's entries, so every output is the decode path's bit for bit.
// The pairs go in runs of p.pairs_cap / 4, as those of qw_bf16_batch: a run's gate, up and the activation are in p.g, p.u and p.mid, and then down's rows
// of `dim` values in p.u.

void qw_fp8_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const int D = m->c.dim, I = m->c.inter, run = std::max(1, p.pairs_cap / 4);
    for (int lo = 0; lo < b.q; lo += run) {
        const int hi = std::min(b.q, lo + run);
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        // matrix i of every expert with its pairs in [lo, hi), 8 at a time: pair q's input is at xof(q), its output at yof(q)
        auto cols = [&](int i, int rows, int k, auto xof, auto yof) {
            for (int g = 0; g < b.ne; g++)
                for (int q0 = std::max(lo, b.q0[g]), q1 = std::min(hi, b.q0[g] + b.cnt[g]); q0 < q1; q0 += 8) {
                    if (w.size() == kMxBatch) qw_fp8_gemv(m, w, nc.data(), x.data(), y.data(), kMxBatch, rows, k), w.clear(), nc.clear(), x.clear(), y.clear();
                    w.push_back(b.slot[g] + xs.mat_at[i]), nc.push_back(std::min(8, q1 - q0));
                    for (int c = 0; c < 8; c++) x.push_back(xof(std::min(q0 + c, q1 - 1))), y.push_back(yof(std::min(q0 + c, q1 - 1)));
                }
            if (!w.empty()) qw_fp8_gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        auto in = [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * D; };
        cols(0, I, D, in, [&](int q) { return p.g + (size_t)(q - lo) * I; });
        cols(1, I, D, in, [&](int q) { return p.u + (size_t)(q - lo) * I; });
        stbl_glm_swiglu_q(p.mid, p.g, p.u, I, hi - lo, I, limit, st);
        cols(2, D, I, [&](int q) { return (const float *)p.mid + (size_t)(q - lo) * I; }, [&](int q) { return p.u + (size_t)(q - lo) * D; });
        stbl_qw_nvfp4_scatter(p.eo, p.u, p.yi + lo, hi - lo, D, st);
    }
}
