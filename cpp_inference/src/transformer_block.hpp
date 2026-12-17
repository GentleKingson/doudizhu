#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf_loader.hpp"

#include <cstdint>
#include <vector>

struct ggml_threadpool;

namespace ddz {

/* Shared ggml backend + graph allocator (ggml_gallocr_t) runtime.
 * Eliminates manual scratch-size heuristics, automatically reuses intermediate
 * tensor memory across layers, and provides backend-agnostic execution.
 */
class GgmlBackendRuntime {
public:
    explicit GgmlBackendRuntime(int32_t n_threads = 1);
    ~GgmlBackendRuntime();

    GgmlBackendRuntime(const GgmlBackendRuntime&) = delete;
    GgmlBackendRuntime& operator=(const GgmlBackendRuntime&) = delete;

    int32_t n_threads() const { return n_threads_; }

    /* Open a metadata-only ggml_context (no_alloc = true) backed by a reusable header buffer. */
    ggml_context* begin_graph(size_t max_tensors = 4096);

    /* Allocate graph intermediate/input/output tensors via ggml_gallocr_t (with lifetime reuse). */
    void alloc_graph(ggml_cgraph* gf);

    /* Execute graph on ggml_backend_t (resumes/pauses persistent threadpool cleanly). */
    void compute(ggml_cgraph* gf);

private:
    int32_t                 n_threads_ = 1;
    ggml_backend_t          backend_   = nullptr;
    ggml_gallocr_t          galloc_    = nullptr;
    struct ggml_threadpool* threadpool_ = nullptr;
    std::vector<uint8_t>    meta_buf_;
};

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

    bool is_allocated() const { return ctx != nullptr; }
    void allocate(int32_t layers, int32_t heads, int32_t h_dim, int32_t max_t, int32_t b);
    void reset();

    /* Copy [0..seq_len) KV history from src[src_slot] into this[dst_slot]. */
    void copy_slot_from(const KvCacheState& src, int32_t src_slot, int32_t dst_slot, int32_t seq_len);
};

/* Shared helper: dst[0..H) = player_embed[player_id + 1] + sum_{k: tok!=pad} tok_embed[tok]. */
void embed_obs_token_row(
    float*         dst,
    const float*   tok_embed_w,
    const float*   player_embed_w,
    int32_t        H,
    int32_t        V,
    int32_t        pad_token_id,
    int32_t        player_id,
    const int32_t* toks,
    int32_t        obs_width
);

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
