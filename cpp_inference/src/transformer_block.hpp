#pragma once

#include "ggml.h"
#include "gguf_loader.hpp"

#include <cstdint>
#include <vector>

namespace ddz {

struct KvCacheState {
    ggml_context* ctx = nullptr;
    std::vector<ggml_tensor*> k_layers; /* [D_h, max_T, N_h, B] F32 */
    std::vector<ggml_tensor*> v_layers; /* [max_T, D_h, N_h, B] F32 */
    int32_t n_layers  = 0;
    int32_t n_heads   = 0;
    int32_t head_dim  = 0;
    int32_t max_len   = 0;
    int32_t batch     = 0;
    int32_t cur_pos   = 0;

    KvCacheState() = default;
    ~KvCacheState();
    KvCacheState(const KvCacheState&) = delete;
    KvCacheState& operator=(const KvCacheState&) = delete;

    void allocate(int32_t layers, int32_t heads, int32_t h_dim, int32_t max_t, int32_t b);
    void reset();
};

ggml_tensor* build_rmsnorm(
    ggml_context* ctx,
    ggml_tensor*  x,
    ggml_tensor*  weight,
    float         eps
);

ggml_tensor* build_swiglu_mlp(
    ggml_context* ctx,
    ggml_tensor*  x,
    ggml_tensor*  w_gate,
    ggml_tensor*  w_up,
    ggml_tensor*  w_down
);

ggml_tensor* build_res_gated_mlp(
    ggml_context*             ctx,
    ggml_tensor*              x,
    const ResGatedMlpWeights& mlp,
    float                     eps
);

ggml_tensor* build_transformer_decoder(
    ggml_context*                               ctx,
    ggml_cgraph*                                gf,
    ggml_tensor*                                x,          /* [H, T_q, B] */
    ggml_tensor*                                pos_i32,    /* [T_q] I32 */
    ggml_tensor*                                attn_mask,  /* [T_kv, T_q, 1, 1] F32 (or nullptr) */
    KvCacheState*                               kv_cache,   /* non-null to read/write KV-Cache */
    const std::vector<TransformerLayerWeights>& layers,
    ggml_tensor*                                final_norm,
    int32_t                                     n_heads,
    int32_t                                     head_dim,
    int32_t                                     n_past,
    float                                       rms_eps,
    float                                       rope_theta,
    bool                                        use_gated_attention
);

void fill_causal_window_mask(
    float*  dst,        /* [T_kv * T_q] row-major (q outer, k inner) */
    int32_t n_past,
    int32_t t_q,
    int32_t window      /* 0 = full causal */
);

} // namespace ddz
