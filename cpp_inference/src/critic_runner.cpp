#include "critic_runner.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ddz {

namespace {

void run_cgraph_cpu(
    ggml_cgraph* gf,
    int32_t n_threads,
    struct ggml_threadpool* threadpool,
    std::vector<uint8_t>& work_buf
) {
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, threadpool);
    if (plan.work_size > work_buf.size()) {
        work_buf.resize(plan.work_size);
    }
    plan.work_data = plan.work_size > 0 ? work_buf.data() : nullptr;
    if (threadpool != nullptr) ggml_threadpool_resume(threadpool);
    const ggml_status st = ggml_graph_compute(gf, &plan);
    if (threadpool != nullptr) ggml_threadpool_pause(threadpool);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Critic ggml_graph_compute failed with status " + std::to_string(static_cast<int>(st)));
    }
}

} // namespace

CriticRunner::CriticRunner(std::shared_ptr<CriticModel> model, int32_t n_threads)
    : model_(std::move(model)),
      n_threads_(std::max<int32_t>(1, n_threads)),
      graph_buf_(48 * 1024 * 1024) {
    if (n_threads_ > 1) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads_);
        tpp.paused = true;
        threadpool_ = ggml_threadpool_new(&tpp);
    }
}

CriticRunner::~CriticRunner() {
    if (threadpool_ != nullptr) {
        ggml_threadpool_free(threadpool_);
        threadpool_ = nullptr;
    }
}

std::vector<float> CriticRunner::run_state_mixer_and_score(
    int32_t        batch_size,
    int32_t        num_actions,
    const float*   decoded_last,
    const float*   last_obs_channels,
    const int32_t* last_avail_tokens,
    const float*   last_avail_weights
) {
    const int32_t H = model_->history_dim;
    const int32_t C = model_->num_channels;
    const int32_t D = model_->feature_dim;
    const int32_t P = model_->num_players;
    const int32_t B_flat = batch_size * P;

    const size_t mlp_bytes = static_cast<size_t>(B_flat) * (D * 128 + 3 * D * 64) + 16 * 1024 * 1024;
    if (graph_buf_.size() < mlp_bytes) graph_buf_.resize(mlp_bytes);

    ggml_init_params gp{graph_buf_.size(), graph_buf_.data(), false};
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) throw std::runtime_error("ggml_init failed in CriticRunner state_mlp+mixer");

    ggml_tensor* s_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H + C, B_flat);
    float* s_ptr = reinterpret_cast<float*>(s_in->data);
    for (int32_t b = 0; b < batch_size; ++b) {
        for (int32_t p = 0; p < P; ++p) {
            const size_t bp = static_cast<size_t>(b) * P + p;
            float* col = s_ptr + bp * (H + C);
            std::memcpy(col, decoded_last + bp * H, static_cast<size_t>(H) * sizeof(float));
            std::memcpy(col + H, last_obs_channels + bp * C, static_cast<size_t>(C) * sizeof(float));
        }
    }

    ggml_tensor* h_st = ggml_mul_mat(ctx, model_->state_mlp_in_w, s_in);
    if (model_->state_mlp_in_b != nullptr) {
        h_st = ggml_add(ctx, h_st, model_->state_mlp_in_b);
    }
    ggml_tensor* f_state = build_res_gated_mlp(ctx, h_st, model_->state_res_mlp, model_->rms_norm_eps);

    // Zero-copy flatten [D, 3 * B] -> [3 * D, B]
    ggml_tensor* flat_mixer_in = ggml_reshape_2d(ctx, f_state, P * D, batch_size);
    ggml_tensor* mixed = build_res_gated_mlp(ctx, flat_mixer_in, model_->critic_mixer, model_->rms_norm_eps);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, mixed);
    run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);

    std::vector<float> q_out(static_cast<size_t>(batch_size) * num_actions * P, 0.0f);
    const float* mixed_ptr = reinterpret_cast<const float*>(mixed->data);
    const float  bias      = model_->value_head_bias;
    const auto&  vocab     = model_->action_vocab;

    for (int32_t b = 0; b < batch_size; ++b) {
        const float* mp_b = mixed_ptr + static_cast<size_t>(b) * P * D;
        for (int32_t a = 0; a < num_actions; ++a) {
            const float w = last_avail_weights[static_cast<size_t>(b) * num_actions + a];
            if (w == 0.0f) continue;
            const int32_t* tok5 = last_avail_tokens + (static_cast<size_t>(b) * num_actions + a) * 5;
            const int32_t vid = vocab.lookup(tok5);
            if (vid < 0 || vid >= vocab.num_valid) {
                throw std::runtime_error("CriticRunner: action tuple not found in action vocabulary");
            }
            const float* vrow = vocab.scored + static_cast<size_t>(vid) * D;
            float* dst = q_out.data() + (static_cast<size_t>(b) * num_actions + a) * P;
            for (int32_t p = 0; p < P; ++p) {
                const float* mp_bp = mp_b + static_cast<size_t>(p) * D;
                float dot = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    dot += mp_bp[d] * vrow[d];
                }
                dst[p] = dot + bias;
            }
        }
    }

    ggml_free(ctx);
    return q_out;
}

std::vector<float> CriticRunner::eval_last_step_qvalues(
    int32_t        batch_size,
    int32_t        t_max,
    int32_t        obs_width,
    int32_t        num_actions,
    const int32_t* obs_tokens,
    const int32_t* num_steps,
    const float*   last_obs_channels,
    const int32_t* last_avail_tokens,
    const float*   last_avail_weights
) {
    if (batch_size <= 0 || t_max <= 0 || num_actions <= 0) {
        return {};
    }

    const int32_t H = model_->history_dim;
    const int32_t P = model_->num_players;
    const int32_t V = model_->num_tokens;

    // Small cache-friendly chunk size keeps scratch arena inside L2/L3 (avoids 1 GiB arena thrash)
    const int32_t max_chunk_b = 4;
    std::vector<float> decoded_last(static_cast<size_t>(batch_size) * P * H, 0.0f);

    const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
    const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);

    for (int32_t b0 = 0; b0 < batch_size; b0 += max_chunk_b) {
        const int32_t b1 = std::min(batch_size, b0 + max_chunk_b);
        const int32_t cb = b1 - b0;
        const int32_t cb_flat = cb * P;

        int32_t chunk_T = 1;
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t ns = std::clamp(num_steps[b], 1, t_max);
            if (ns > chunk_T) chunk_T = ns;
        }

        const size_t per_layer_attn = static_cast<size_t>(chunk_T) * chunk_T * model_->decoder_heads * cb_flat * 16;
        const size_t per_layer_act  = static_cast<size_t>(chunk_T) * H * cb_flat * 128;
        const size_t need_bytes = static_cast<size_t>(model_->decoder_layers) * (per_layer_attn + per_layer_act) + 16 * 1024 * 1024;
        if (graph_buf_.size() < need_bytes) {
            graph_buf_.resize(need_bytes);
        }

        ggml_init_params gp{need_bytes, graph_buf_.data(), false};
        ggml_context* ctx = ggml_init(gp);
        if (!ctx) throw std::runtime_error("ggml_init failed in CriticRunner decoder");

        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, chunk_T, cb_flat);
        float* x_ptr = reinterpret_cast<float*>(x->data);
        for (int32_t lb = 0; lb < cb; ++lb) {
            const int32_t b  = b0 + lb;
            const int32_t ns = std::clamp(num_steps[b], 1, t_max);
            for (int32_t p = 0; p < P; ++p) {
                const float* p_emb = ply_w + static_cast<size_t>(p + 1) * H;
                const size_t slice_base = (static_cast<size_t>(lb) * P + p) * chunk_T;
                for (int32_t t = 0; t < chunk_T; ++t) {
                    float* dst = x_ptr + (slice_base + t) * H;
                    if (t >= ns) {
                        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
                        continue;
                    }
                    std::memcpy(dst, p_emb, static_cast<size_t>(H) * sizeof(float));
                    const int32_t* toks = obs_tokens
                        + (((static_cast<size_t>(b) * t_max + t) * P + p) * obs_width);
                    for (int32_t k = 0; k < obs_width; ++k) {
                        const int32_t tid = toks[k];
                        if (tid == model_->pad_token_id || tid < 0 || tid >= V) continue;
                        const float* e = tok_w + static_cast<size_t>(tid) * H;
                        for (int32_t h = 0; h < H; ++h) dst[h] += e[h];
                    }
                }
            }
        }

        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, chunk_T);
        int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
        for (int32_t t = 0; t < chunk_T; ++t) pos_ptr[t] = t;

        ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, chunk_T, chunk_T, 1, 1);
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, chunk_T, 0);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* dec = build_transformer_decoder(
            ctx, gf, x, pos, mask, nullptr,
            model_->decoder, model_->decoder_norm,
            model_->decoder_heads, model_->head_dim,
            0, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_build_forward_expand(gf, dec);
        run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);

        const float* dec_ptr = reinterpret_cast<const float*>(dec->data);
        for (int32_t lb = 0; lb < cb; ++lb) {
            const int32_t b = b0 + lb;
            const int32_t last_t = std::clamp(num_steps[b], 1, t_max) - 1;
            for (int32_t p = 0; p < P; ++p) {
                const size_t src_off = ((static_cast<size_t>(lb) * P + p) * chunk_T + last_t) * H;
                const size_t dst_off = (static_cast<size_t>(b) * P + p) * H;
                std::memcpy(decoded_last.data() + dst_off, dec_ptr + src_off, static_cast<size_t>(H) * sizeof(float));
            }
        }
        ggml_free(ctx);
    }

    return run_state_mixer_and_score(
        batch_size, num_actions, decoded_last.data(),
        last_obs_channels, last_avail_tokens, last_avail_weights
    );
}

std::vector<float> CriticRunner::eval_children_from_parent_prefixes(
    int32_t        num_parents,
    int32_t        parent_len,
    int32_t        obs_width,
    int32_t        num_children,
    int32_t        num_actions,
    const int32_t* parent_obs_tokens,
    const int32_t* child_parent_idx,
    const int32_t* child_obs_step,
    const float*   child_obs_channels,
    const int32_t* child_avail_tokens,
    const float*   child_avail_weights
) {
    if (num_parents <= 0 || parent_len <= 0 || num_children <= 0 || num_actions <= 0) {
        return {};
    }
    const int32_t H = model_->history_dim;
    const int32_t P = model_->num_players;
    const int32_t V = model_->num_tokens;
    const int32_t Nh = model_->decoder_heads;
    const int32_t Dh = model_->head_dim;
    const int32_t L = model_->decoder_layers;

    const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
    const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);

    // Group children by parent_idx u in [0..num_parents-1]
    std::vector<std::vector<int32_t>> children_of(static_cast<size_t>(num_parents));
    int32_t max_k = 0;
    for (int32_t m = 0; m < num_children; ++m) {
        const int32_t u = child_parent_idx[m];
        if (u < 0 || u >= num_parents) {
            throw std::runtime_error("CriticRunner::eval_children_from_parent_prefixes: invalid parent idx");
        }
        children_of[static_cast<size_t>(u)].push_back(m);
        if (static_cast<int32_t>(children_of[static_cast<size_t>(u)].size()) > max_k) {
            max_k = static_cast<int32_t>(children_of[static_cast<size_t>(u)].size());
        }
    }

    // Ensure KV-Cache holds at least max(P, max_k * P) batch slots of length parent_len + 2
    const int32_t need_kv_batch = std::max<int32_t>(P, max_k * P);
    const int32_t max_t_kv = model_->max_game_horizon + 4;
    if (parent_kv_.ctx == nullptr || parent_kv_batch_ < need_kv_batch) {
        parent_kv_.allocate(L, Nh, Dh, max_t_kv, need_kv_batch);
        parent_kv_batch_ = need_kv_batch;
    }

    std::vector<float> decoded_last(static_cast<size_t>(num_children) * P * H, 0.0f);

    const size_t k_head_stride  = static_cast<size_t>(Dh) * max_t_kv;
    const size_t k_batch_stride = k_head_stride * Nh;
    const size_t k_copy_bytes   = static_cast<size_t>(Dh) * parent_len * sizeof(float);
    const size_t v_dh_rows      = static_cast<size_t>(Dh) * Nh;
    const size_t v_batch_stride = v_dh_rows * max_t_kv;
    const size_t v_copy_bytes   = static_cast<size_t>(parent_len) * sizeof(float);

    // Deduplicate identical per-player parent prefix sequences!
    // In DouDiZhu, the acting player (root_pid) has 100% identical obs_tokens across ALL U particles,
    // so we prefill root_pid ONCE (saving 33% of Critic prefill FLOPs with zero approximation!).
    KvCacheState root_cache_kv;
    int32_t shared_p = -1;
    for (int32_t p = 0; p < P; ++p) {
        bool all_same = (num_parents > 1);
        for (int32_t u = 1; u < num_parents && all_same; ++u) {
            for (int32_t t = 0; t < parent_len; ++t) {
                const int32_t* a = parent_obs_tokens + (((static_cast<size_t>(0) * parent_len + t) * P + p) * obs_width);
                const int32_t* b = parent_obs_tokens + (((static_cast<size_t>(u) * parent_len + t) * P + p) * obs_width);
                if (std::memcmp(a, b, static_cast<size_t>(obs_width) * sizeof(int32_t)) != 0) {
                    all_same = false;
                    break;
                }
            }
        }
        if (all_same) { shared_p = p; break; }
    }

    if (shared_p >= 0) {
        root_cache_kv.allocate(L, Nh, Dh, max_t_kv, 1);
        const size_t pb = static_cast<size_t>(L) * (
            static_cast<size_t>(parent_len) * parent_len * Nh * 16 + static_cast<size_t>(parent_len) * H * 128
        ) + 16 * 1024 * 1024;
        if (graph_buf_.size() < pb) graph_buf_.resize(pb);
        ggml_init_params gp{pb, graph_buf_.data(), false};
        ggml_context* ctx = ggml_init(gp);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, parent_len, 1);
        float* xp = reinterpret_cast<float*>(x->data);
        const float* p_emb = ply_w + static_cast<size_t>(shared_p + 1) * H;
        for (int32_t t = 0; t < parent_len; ++t) {
            float* dst = xp + static_cast<size_t>(t) * H;
            std::memcpy(dst, p_emb, static_cast<size_t>(H) * sizeof(float));
            const int32_t* toks = parent_obs_tokens + ((static_cast<size_t>(t) * P + shared_p) * obs_width);
            for (int32_t k = 0; k < obs_width; ++k) {
                const int32_t tid = toks[k];
                if (tid == model_->pad_token_id || tid < 0 || tid >= V) continue;
                const float* e = tok_w + static_cast<size_t>(tid) * H;
                for (int32_t h = 0; h < H; ++h) dst[h] += e[h];
            }
        }
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, parent_len);
        int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
        for (int32_t t = 0; t < parent_len; ++t) pp[t] = t;
        ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len, parent_len, 1, 1);
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, parent_len, 0);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* dec = build_transformer_decoder(
            ctx, gf, x, pos, mask, &root_cache_kv,
            model_->decoder, model_->decoder_norm,
            Nh, Dh, 0, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_build_forward_expand(gf, dec);
        run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);
        ggml_free(ctx);
    }

    // Process each unique parent u:
    //   1) Prefill ONLY the non-shared players (2 players instead of 3 when shared_p >= 0!)
    //   2) Assemble & replicate parent KV slots [0..2] -> K_u copies in slots [0 .. 3*K_u - 1]
    //   3) Run 1 batched T_q=1 decode for ALL K_u children of parent u!
    std::vector<int32_t> dyn_players;
    for (int32_t p = 0; p < P; ++p) {
        if (p != shared_p) dyn_players.push_back(p);
    }
    const int32_t n_dyn = static_cast<int32_t>(dyn_players.size());

    for (int32_t u = 0; u < num_parents; ++u) {
        const auto& kids = children_of[static_cast<size_t>(u)];
        if (kids.empty()) continue;
        const int32_t ku = static_cast<int32_t>(kids.size());

        // Step 1: Prefill n_dyn players into parent_kv_ slots [0 .. n_dyn - 1]
        const size_t pref_bytes = static_cast<size_t>(L) * (
            static_cast<size_t>(parent_len) * parent_len * Nh * n_dyn * 16
            + static_cast<size_t>(parent_len) * H * n_dyn * 128
        ) + 16 * 1024 * 1024;
        if (graph_buf_.size() < pref_bytes) graph_buf_.resize(pref_bytes);

        parent_kv_.reset();
        {
            ggml_init_params gp{pref_bytes, graph_buf_.data(), false};
            ggml_context* ctx = ggml_init(gp);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, parent_len, n_dyn);
            float* xp = reinterpret_cast<float*>(x->data);
            for (int32_t dp_i = 0; dp_i < n_dyn; ++dp_i) {
                const int32_t p = dyn_players[static_cast<size_t>(dp_i)];
                const float* p_emb = ply_w + static_cast<size_t>(p + 1) * H;
                for (int32_t t = 0; t < parent_len; ++t) {
                    float* dst = xp + (static_cast<size_t>(dp_i) * parent_len + t) * H;
                    std::memcpy(dst, p_emb, static_cast<size_t>(H) * sizeof(float));
                    const int32_t* toks = parent_obs_tokens
                        + (((static_cast<size_t>(u) * parent_len + t) * P + p) * obs_width);
                    for (int32_t k = 0; k < obs_width; ++k) {
                        const int32_t tid = toks[k];
                        if (tid == model_->pad_token_id || tid < 0 || tid >= V) continue;
                        const float* e = tok_w + static_cast<size_t>(tid) * H;
                        for (int32_t h = 0; h < H; ++h) dst[h] += e[h];
                    }
                }
            }
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, parent_len);
            int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
            for (int32_t t = 0; t < parent_len; ++t) pp[t] = t;

            ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len, parent_len, 1, 1);
            fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, parent_len, 0);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, mask, &parent_kv_,
                model_->decoder, model_->decoder_norm,
                Nh, Dh, 0, model_->rms_norm_eps, model_->rope_theta,
                model_->use_gated_attention
            );
            ggml_build_forward_expand(gf, dec);
            run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);
            ggml_free(ctx);
        }

        // Step 2: Reorder slots [0..n_dyn-1] + root_cache_kv -> [0..2], then replicate to [k*3..k*3+2]
        for (int32_t l = 0; l < L; ++l) {
            float* k_base = reinterpret_cast<float*>(parent_kv_.k_layers[l]->data);
            float* v_base = reinterpret_cast<float*>(parent_kv_.v_layers[l]->data);
            if (shared_p >= 0) {
                // Move dyn slots into their canonical p slots [0..2] (iterate backwards to avoid overwrite!)
                for (int32_t dp_i = n_dyn - 1; dp_i >= 0; --dp_i) {
                    const int32_t dst_p = dyn_players[static_cast<size_t>(dp_i)];
                    if (dst_p == dp_i) continue;
                    for (int32_t h = 0; h < Nh; ++h) {
                        std::memcpy(
                            k_base + static_cast<size_t>(dst_p) * k_batch_stride + static_cast<size_t>(h) * k_head_stride,
                            k_base + static_cast<size_t>(dp_i) * k_batch_stride + static_cast<size_t>(h) * k_head_stride,
                            k_copy_bytes
                        );
                    }
                    float* v_dst = v_base + static_cast<size_t>(dst_p) * v_batch_stride;
                    const float* v_src = v_base + static_cast<size_t>(dp_i) * v_batch_stride;
                    for (size_t row = 0; row < v_dh_rows; ++row) {
                        std::memcpy(v_dst + row * max_t_kv, v_src + row * max_t_kv, v_copy_bytes);
                    }
                }
                // Copy pre-computed shared_p slot from root_cache_kv into slot shared_p
                const float* rk_src = reinterpret_cast<const float*>(root_cache_kv.k_layers[l]->data);
                const float* rv_src = reinterpret_cast<const float*>(root_cache_kv.v_layers[l]->data);
                for (int32_t h = 0; h < Nh; ++h) {
                    std::memcpy(
                        k_base + static_cast<size_t>(shared_p) * k_batch_stride + static_cast<size_t>(h) * k_head_stride,
                        rk_src + static_cast<size_t>(h) * k_head_stride,
                        k_copy_bytes
                    );
                }
                float* v_dst = v_base + static_cast<size_t>(shared_p) * v_batch_stride;
                for (size_t row = 0; row < v_dh_rows; ++row) {
                    std::memcpy(v_dst + row * max_t_kv, rv_src + row * max_t_kv, v_copy_bytes);
                }
            }
            for (int32_t k = 1; k < ku; ++k) {
                for (int32_t p = 0; p < P; ++p) {
                    const size_t dst_slot = static_cast<size_t>(k) * P + p;
                    for (int32_t h = 0; h < Nh; ++h) {
                        std::memcpy(
                            k_base + dst_slot * k_batch_stride + static_cast<size_t>(h) * k_head_stride,
                            k_base + static_cast<size_t>(p) * k_batch_stride + static_cast<size_t>(h) * k_head_stride,
                            k_copy_bytes
                        );
                    }
                    float* v_dst = v_base + dst_slot * v_batch_stride;
                    const float* v_src = v_base + static_cast<size_t>(p) * v_batch_stride;
                    for (size_t row = 0; row < v_dh_rows; ++row) {
                        std::memcpy(v_dst + row * max_t_kv, v_src + row * max_t_kv, v_copy_bytes);
                    }
                }
            }
        }

        // Step 3: Single batched T_q=1 decode for ALL ku children [H, 1, ku * 3]
        const int32_t b_kids = ku * P;
        const size_t step_bytes = static_cast<size_t>(L) * (
            static_cast<size_t>(parent_len + 1) * Nh * b_kids * 16
            + static_cast<size_t>(b_kids) * H * 128
        ) + 16 * 1024 * 1024;
        if (graph_buf_.size() < step_bytes) graph_buf_.resize(step_bytes);

        {
            ggml_init_params gp{step_bytes, graph_buf_.data(), false};
            ggml_context* ctx = ggml_init(gp);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, b_kids);
            float* xp = reinterpret_cast<float*>(x->data);
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t m = kids[static_cast<size_t>(k)];
                for (int32_t p = 0; p < P; ++p) {
                    float* dst = xp + (static_cast<size_t>(k) * P + p) * H;
                    const float* p_emb = ply_w + static_cast<size_t>(p + 1) * H;
                    std::memcpy(dst, p_emb, static_cast<size_t>(H) * sizeof(float));
                    const int32_t* toks = child_obs_step + (static_cast<size_t>(m) * P + p) * obs_width;
                    for (int32_t j = 0; j < obs_width; ++j) {
                        const int32_t tid = toks[j];
                        if (tid == model_->pad_token_id || tid < 0 || tid >= V) continue;
                        const float* e = tok_w + static_cast<size_t>(tid) * H;
                        for (int32_t h = 0; h < H; ++h) dst[h] += e[h];
                    }
                }
            }
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            reinterpret_cast<int32_t*>(pos->data)[0] = parent_len;

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, nullptr, &parent_kv_,
                model_->decoder, model_->decoder_norm,
                Nh, Dh, parent_len, model_->rms_norm_eps, model_->rope_theta,
                model_->use_gated_attention
            );
            ggml_build_forward_expand(gf, dec);
            run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);

            const float* dp = reinterpret_cast<const float*>(dec->data);
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t m = kids[static_cast<size_t>(k)];
                std::memcpy(
                    decoded_last.data() + static_cast<size_t>(m) * P * H,
                    dp + static_cast<size_t>(k) * P * H,
                    static_cast<size_t>(P) * H * sizeof(float)
                );
            }
            ggml_free(ctx);
        }
    }

    return run_state_mixer_and_score(
        num_children, num_actions, decoded_last.data(),
        child_obs_channels, child_avail_tokens, child_avail_weights
    );
}

} // namespace ddz
