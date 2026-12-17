#include "transformer_block.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ddz {

KvCacheState::~KvCacheState() {
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
}

void KvCacheState::allocate(int32_t layers, int32_t heads, int32_t h_dim, int32_t max_t, int32_t b) {
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    n_layers = layers;
    n_heads  = heads;
    head_dim = h_dim;
    max_len  = max_t;
    batch    = b;
    cur_pos  = 0;

    const size_t elems_per_tensor = static_cast<size_t>(h_dim) * max_t * heads * b;
    const size_t bytes_data       = static_cast<size_t>(layers) * 2 * elems_per_tensor * sizeof(float);
    const size_t bytes_meta       = static_cast<size_t>(layers) * 2 * ggml_tensor_overhead() + 4096;

    ggml_init_params p{};
    p.mem_size   = bytes_data + bytes_meta;
    p.mem_buffer = nullptr;
    p.no_alloc   = false;

    ctx = ggml_init(p);
    if (!ctx) {
        throw std::runtime_error("Failed to allocate ggml context for KV-Cache");
    }

    k_layers.resize(static_cast<size_t>(layers));
    v_layers.resize(static_cast<size_t>(layers));
    for (int i = 0; i < layers; ++i) {
        k_layers[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, h_dim, max_t, heads, b);
        v_layers[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, max_t, h_dim, heads, b);
        std::memset(k_layers[i]->data, 0, ggml_nbytes(k_layers[i]));
        std::memset(v_layers[i]->data, 0, ggml_nbytes(v_layers[i]));
    }
}

void KvCacheState::reset() {
    cur_pos = 0;
}

ggml_tensor* build_rmsnorm(
    ggml_context* ctx,
    ggml_tensor*  x,
    ggml_tensor*  weight,
    float         eps
) {
    ggml_tensor* normed = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, normed, weight);
}

ggml_tensor* build_swiglu_mlp(
    ggml_context* ctx,
    ggml_tensor*  x,
    ggml_tensor*  w_gate,
    ggml_tensor*  w_up,
    ggml_tensor*  w_down
) {
    ggml_tensor* gate = ggml_silu(ctx, ggml_mul_mat(ctx, w_gate, x));
    ggml_tensor* up   = ggml_mul_mat(ctx, w_up, x);
    return ggml_mul_mat(ctx, w_down, ggml_mul(ctx, gate, up));
}

ggml_tensor* build_res_gated_mlp(
    ggml_context*             ctx,
    ggml_tensor*              x,
    const ResGatedMlpWeights& mlp,
    float                     eps
) {
    ggml_tensor* h = x;
    for (const auto& layer : mlp.layers) {
        ggml_tensor* normed = build_rmsnorm(ctx, h, layer.norm, eps);
        ggml_tensor* out    = build_swiglu_mlp(ctx, normed, layer.gate, layer.up, layer.down);
        h = ggml_add(ctx, h, out);
    }
    return build_rmsnorm(ctx, h, mlp.output_norm, eps);
}

void fill_causal_window_mask(
    float*  dst,
    int32_t n_past,
    int32_t t_q,
    int32_t window
) {
    const int32_t t_kv = n_past + t_q;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int32_t q = 0; q < t_q; ++q) {
        const int32_t q_pos = n_past + q;
        float* row = dst + static_cast<size_t>(q) * t_kv;
        for (int32_t k = 0; k < t_kv; ++k) {
            const int32_t diff = q_pos - k;
            const bool allowed = (diff >= 0) && (window <= 0 || diff < window);
            row[k] = allowed ? 0.0f : neg_inf;
        }
    }
}

ggml_tensor* build_transformer_decoder(
    ggml_context*                               ctx,
    ggml_cgraph*                                gf,
    ggml_tensor*                                x,
    ggml_tensor*                                pos_i32,
    ggml_tensor*                                attn_mask,
    KvCacheState*                               kv_cache,
    const std::vector<TransformerLayerWeights>& layers,
    ggml_tensor*                                final_norm,
    int32_t                                     n_heads,
    int32_t                                     head_dim,
    int32_t                                     n_past,
    float                                       rms_eps,
    float                                       rope_theta,
    bool                                        use_gated_attention
) {
    const int64_t H   = x->ne[0];
    const int64_t T_q = x->ne[1];
    const int64_t B   = x->ne[2];
    const int64_t N   = T_q * B;
    const int64_t T_kv = static_cast<int64_t>(n_past) + T_q;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Flatten [H, T_q, B] -> [H, T_q * B] so all linear projections execute as a single
    // batched 2D GEMM (reading each weight matrix once instead of B separate GEMVs!).
    ggml_tensor* h = (B > 1) ? ggml_reshape_2d(ctx, x, H, N) : x;
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& lw = layers[l];

        // 1. Pre-Attention RMSNorm (2D [H, N])
        ggml_tensor* norm_x = build_rmsnorm(ctx, h, lw.input_layernorm, rms_eps);

        // 2. Q / K / V projections -> [D_h, N_h, T_q, B]
        ggml_tensor* q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.q_proj, norm_x), head_dim, n_heads, T_q, B);
        ggml_tensor* k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.k_proj, norm_x), head_dim, n_heads, T_q, B);
        ggml_tensor* v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.v_proj, norm_x), head_dim, n_heads, T_q, B);

        // 3. NeoX half-split RoPE (matches rotate_half in marvel/model/transformer.py)
        q = ggml_rope_ext(
            ctx, q, pos_i32, nullptr,
            head_dim, GGML_ROPE_TYPE_NEOX, 0,
            rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );
        k = ggml_rope_ext(
            ctx, k, pos_i32, nullptr,
            head_dim, GGML_ROPE_TYPE_NEOX, 0,
            rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );

        ggml_tensor* k_all = nullptr;
        ggml_tensor* v_all = nullptr;

        if (kv_cache != nullptr) {
            // Write current K [D_h, T_q, N_h, B] and V^T [T_q, D_h, N_h, B] into persistent cache
            ggml_tensor* k_cur_perm = ggml_permute(ctx, k, 0, 2, 1, 3);
            ggml_tensor* k_dst = ggml_view_4d(
                ctx, kv_cache->k_layers[l],
                head_dim, T_q, n_heads, B,
                kv_cache->k_layers[l]->nb[1],
                kv_cache->k_layers[l]->nb[2],
                kv_cache->k_layers[l]->nb[3],
                static_cast<size_t>(n_past) * kv_cache->k_layers[l]->nb[1]
            );
            ggml_build_forward_expand(gf, ggml_cpy(ctx, k_cur_perm, k_dst));

            ggml_tensor* v_cur_perm = ggml_permute(ctx, v, 1, 2, 0, 3);
            ggml_tensor* v_dst = ggml_view_4d(
                ctx, kv_cache->v_layers[l],
                T_q, head_dim, n_heads, B,
                kv_cache->v_layers[l]->nb[1],
                kv_cache->v_layers[l]->nb[2],
                kv_cache->v_layers[l]->nb[3],
                static_cast<size_t>(n_past) * kv_cache->v_layers[l]->nb[0]
            );
            ggml_build_forward_expand(gf, ggml_cpy(ctx, v_cur_perm, v_dst));

            // View [0..T_kv)
            k_all = ggml_view_4d(
                ctx, kv_cache->k_layers[l],
                head_dim, T_kv, n_heads, B,
                kv_cache->k_layers[l]->nb[1],
                kv_cache->k_layers[l]->nb[2],
                kv_cache->k_layers[l]->nb[3],
                0
            );
            v_all = ggml_view_4d(
                ctx, kv_cache->v_layers[l],
                T_kv, head_dim, n_heads, B,
                kv_cache->v_layers[l]->nb[1],
                kv_cache->v_layers[l]->nb[2],
                kv_cache->v_layers[l]->nb[3],
                0
            );
        } else {
            k_all = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v_all = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        }

        // 4. Scaled dot-product attention: scores [T_kv, T_q, N_h, B]
        ggml_tensor* q_perm = ggml_permute(ctx, q, 0, 2, 1, 3); /* [D_h, T_q, N_h, B] */
        if (T_q > 1) {
            q_perm = ggml_cont(ctx, q_perm); /* enables llamafile_sgemm on prefill attention */
        }
        ggml_tensor* scores = ggml_mul_mat(ctx, k_all, q_perm);
        ggml_tensor* probs  = ggml_soft_max_ext(ctx, scores, attn_mask, scale, 0.0f);
        ggml_tensor* attn   = ggml_mul_mat(ctx, v_all, probs);  /* [D_h, T_q, N_h, B] */

        // Back to 2D [H, N] (or [H, T_q, 1]) for batched GEMM
        attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
        attn = (B > 1) ? ggml_reshape_2d(ctx, attn, H, N) : ggml_reshape_3d(ctx, attn, H, T_q, B);

        // 5. Gated Attention (use_gated_attention=True in v1.3)
        if (use_gated_attention && lw.gate_proj_w != nullptr) {
            ggml_tensor* gate = ggml_mul_mat(ctx, lw.gate_proj_w, norm_x);
            if (lw.gate_proj_b != nullptr) {
                gate = ggml_add(ctx, gate, lw.gate_proj_b);
            }
            gate = ggml_sigmoid(ctx, gate);
            attn = ggml_mul(ctx, attn, gate);
        }

        // 6. Output projection + residual
        ggml_tensor* attn_out = ggml_mul_mat(ctx, lw.o_proj, attn);
        h = ggml_add(ctx, h, attn_out);

        // 7. Post-Attention RMSNorm + SwiGLU FFN + residual
        ggml_tensor* ffn_in  = build_rmsnorm(ctx, h, lw.post_attention_layernorm, rms_eps);
        ggml_tensor* ffn_out = build_swiglu_mlp(ctx, ffn_in, lw.mlp_gate, lw.mlp_up, lw.mlp_down);
        h = ggml_add(ctx, h, ffn_out);
    }

    ggml_tensor* out = build_rmsnorm(ctx, h, final_norm, rms_eps);
    return (B > 1) ? ggml_reshape_3d(ctx, out, H, T_q, B) : out;
}

} // namespace ddz
