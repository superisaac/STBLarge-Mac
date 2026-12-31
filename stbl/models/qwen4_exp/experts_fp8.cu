// Qwen4-35B-A3B's routed experts of the FP8 release, on macOS (docs/qwen4-metal.md, step 7): kQwXopFp8 (core/expert_store.h ExpertOp) and their segment
// table (qw_layout_fp8). gate, up and down are E4M3 codes with an fp32 scale for each block of 128 x 128.
// Reference: Transformers 5.27.1, integrations/finegrained_fp8.py, whose default path for experts ("grouped_mm") does this: the input of every product
// is quantized for each 128 values, its output is BF16, act_fn(gate) * up as in the BF16 release (experts_bf16.cu), and the routing weights are on the
// outputs, in the same sum (qw_bf16_sum). In which order a block's products are added is not documented; the kernels take the tree of
// ops/gemv_fp8_b128.cu (dot 0).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

constexpr int kQwFp8Dim = 2048, kQwFp8Inter = 512;  // (qw_layout_fp8 takes no others)

// The experts' input: each row of x as codes, and behind them a scale for each 128
void qw_fp8_in(float *dst, const float *x, int count, cudaStream_t st) {
    stbl_act_quant_b128(dst, kQwFp8Dim, x, kQwFp8Dim, kQwFp8Dim, count / kQwFp8Dim, st);
}

void qw_fp8_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k) {
    if (!stbl_gemv_fp8b_cols(w.data(), nc, x, y, n, rows, k, 1, 0, m->st))
        throw std::runtime_error("qwen4_moe: the FP8 expert kernels do not cover " + std::to_string(rows) + " x " + std::to_string(k));
}

// cnt pairs: the activation and the quantization of its rows for down, in one. (kOnOutput: no weights here. Nothing is left for mid_quant.)
void qw_fp8_act(float *mid, const float *g, const float *u, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_glm_swiglu_q(mid, g, u, inter, cnt, inter, limit, st);
}

// the layer-wise prefill's form: PfState is complete only at STBL_PART_PREFILL (experts_fp8_pf.cu)
void qw_fp8_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);

const ExpertOp kQwXopFp8 = {3,       WeightAt::kOnOutput, true,         false,          qw_fp8_in, qw_fp8_gemv, qw_fp8_act, qw_bf16_mid,
                            nullptr, qw_bf16_sum,         qw_fp8_batch, qw_bf16_pf_sum, SumOrder::kRecipe};

// The segment table: gate, up [512][2048] and down [2048][512] of an expert, each with its 64 scales behind it, at a multiple of 256 bytes. The scales are
// elsewhere in the file: they stay in memory for all the experts (xs.cs_host), and a segment's first piece takes them along. Returns the slot's bytes.
uint64_t qw_layout_fp8(stbl_model *m, const std::string &prefix, int experts, ExpertLayout &xs) {
    const StDir &f = m->f;
    if (m->c.dim != kQwFp8Dim || m->c.inter != kQwFp8Inter) throw std::runtime_error("qwen4_moe: the FP8 experts' kernels take Qwen4-35B-A3B's sizes only");
    const char *const name[3] = {"gate_proj", "up_proj", "down_proj"};
    const uint64_t rows[3] = {kQwFp8Inter, kQwFp8Inter, kQwFp8Dim}, codes = (uint64_t)kQwFp8Dim * kQwFp8Inter, scales = codes / (128 * 128) * 4;
    xs.nseg = xs.matrices = 3;
    for (int p = 0; p < 3; p++) {
        const uint64_t at = p * (codes + scales);
        xs.seg[p] = {at, codes, 0, 0, (int8_t)p, at + codes, (uint32_t)scales};
        xs.mat_at[p] = at;
        xs.src[p].resize(experts);
        uint8_t *table;
        CK(cudaMallocHost(&table, experts * scales));
        xs.cs_host[p] = table;
        for (int e = 0; e < experts; e++) {
            const std::string b = prefix + std::to_string(e) + "." + name[p];
            const StTensor &w = need(f, b + ".weight"), &s = need(f, b + ".weight_scale_inv");
            if (w.type != DT_F8_E4M3 || w.dims.size() != 2 || w.dims[1] != rows[p] || w.nbytes != codes || s.type != DT_F32 || s.dims.size() != 2 ||
                s.dims[1] != rows[p] / 128 || s.nbytes != scales)
                throw std::runtime_error("unexpected expert tensor " + b);
            xs.src[p][e] = {w.shard, w.offset, 0};
            memcpy(table + e * scales, f.data(s), scales);
        }
    }
    xs.slot = 3 * (codes + scales);
    xs.piece_read = kPiece;
    return xs.slot;
}
