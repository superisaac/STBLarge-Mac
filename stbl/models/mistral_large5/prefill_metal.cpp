// macOS stub for models/mistral_large5/prefill.cu (docs/metal.md, Phase 1 step 1.6).
// prefill.cu defines one __global__ kernel (k_ml5_xtc_cmp) used only when STBL_ML5_PF_XTC=2 to
// compare tensor-core and reference outputs. That path is never taken with the macOS default
// STBL_ML5_PF_XTC=0. This stub replaces the device code for the Darwin build.
//
// Phase 3 (3.1g) makes the prefill forms real and replaces this file.

static void ml5_expert_batch_tc(stbl_model *m, PfState &p, const ExpertLayout &xs,
                                 const ExpertBatch &b, cudaStream_t st, bool check) {
    (void)m; (void)p; (void)xs; (void)b; (void)st; (void)check;
    throw std::runtime_error("STBL_ML5_PF_XTC: tensor-core prefill not yet available on Metal (Phase 3)");
}
