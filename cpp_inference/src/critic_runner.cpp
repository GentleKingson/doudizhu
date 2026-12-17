#include "critic_runner.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ddz {

CriticRunner::CriticRunner(std::shared_ptr<CriticModel> model, int32_t n_threads)
    : model_(std::move(model)),
      rt_(n_threads) {}

CriticRunner::~CriticRunner() = default;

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

    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* s_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H + C, B_flat);
    ggml_set_input(s_in);

    ggml_tensor* h_st = ggml_mul_mat(ctx, model_->state_mlp_in_w, s_in);
    if (model_->state_mlp_in_b != nullptr) {
        h_st = ggml_add(ctx, h_st, model_->state_mlp_in_b);
    }
    ggml_tensor* f_state = build_res_gated_mlp(ctx, h_st, model_->state_res_mlp, model_->rms_norm_eps);

    // Zero-copy flatten [D, 3 * B] -> [3 * D, B]
    ggml_tensor* flat_mixer_in = ggml_reshape_2d(ctx, f_state, P * D, batch_size);
    ggml_tensor* mixed = build_res_gated_mlp(ctx, flat_mixer_in, model_->critic_mixer, model_->rms_norm_eps);
    ggml_set_output(mixed);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, mixed);
    rt_.alloc_graph(gf);

    float* s_ptr = reinterpret_cast<float*>(s_in->data);
    for (int32_t b = 0; b < batch_size; ++b) {
        for (int32_t p = 0; p < P; ++p) {
            const size_t bp = static_cast<size_t>(b) * P + p;
            float* col = s_ptr + bp * (H + C);
            std::memcpy(col, decoded_last + bp * H, static_cast<size_t>(H) * sizeof(float));
            std::memcpy(col + H, last_obs_channels + bp * C, static_cast<size_t>(C) * sizeof(float));
        }
    }

    rt_.compute(gf);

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
                ggml_free(ctx);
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

    // Small cache-friendly chunk size keeps scratch arena inside L2/L3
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
            chunk_T = std::max(chunk_T, std::clamp(num_steps[b], 1, t_max));
        }

        ggml_context* ctx = rt_.begin_graph(2048);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, chunk_T, cb_flat);
        ggml_set_input(x);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, chunk_T);
        ggml_set_input(pos);
        ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, chunk_T, chunk_T, 1, 1);
        ggml_set_input(mask);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* dec = build_transformer_decoder(
            ctx, gf, x, pos, mask, nullptr,
            model_->decoder, model_->decoder_norm,
            model_->decoder_heads, model_->head_dim,
            0, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_set_output(dec);
        ggml_build_forward_expand(gf, dec);
        rt_.alloc_graph(gf);

        float* x_ptr = reinterpret_cast<float*>(x->data);
        for (int32_t lb = 0; lb < cb; ++lb) {
            const int32_t b  = b0 + lb;
            const int32_t ns = std::clamp(num_steps[b], 1, t_max);
            for (int32_t p = 0; p < P; ++p) {
                const size_t slice_base = (static_cast<size_t>(lb) * P + p) * chunk_T;
                for (int32_t t = 0; t < chunk_T; ++t) {
                    float* dst = x_ptr + (slice_base + t) * H;
                    if (t >= ns) {
                        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
                        continue;
                    }
                    embed_obs_token_row(
                        dst, tok_w, ply_w, H, V, model_->pad_token_id, p,
                        obs_tokens + (((static_cast<size_t>(b) * t_max + t) * P + p) * obs_width),
                        obs_width
                    );
                }
            }
        }
        int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
        for (int32_t t = 0; t < chunk_T; ++t) pos_ptr[t] = t;
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, chunk_T, 0);

        rt_.compute(gf);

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
    const int32_t H  = model_->history_dim;
    const int32_t P  = model_->num_players;
    const int32_t V  = model_->num_tokens;
    const int32_t Nh = model_->decoder_heads;
    const int32_t Dh = model_->head_dim;
    const int32_t L  = model_->decoder_layers;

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
        max_k = std::max<int32_t>(max_k, static_cast<int32_t>(children_of[static_cast<size_t>(u)].size()));
    }

    // Ensure KV-Cache holds at least max(P, max_k * P) batch slots of length parent_len + 2
    const int32_t need_kv_batch = std::max<int32_t>(P, max_k * P);
    const int32_t max_t_kv = model_->max_game_horizon + 4;
    if (!parent_kv_.is_allocated() || parent_kv_batch_ < need_kv_batch) {
        parent_kv_.allocate(L, Nh, Dh, max_t_kv, need_kv_batch);
        parent_kv_batch_ = need_kv_batch;
    }

    std::vector<float> decoded_last(static_cast<size_t>(num_children) * P * H, 0.0f);

    // Deduplicate identical per-player parent prefix sequences:
    // In DouDiZhu, the acting player (root_pid) has identical obs_tokens across all U particles,
    // so we prefill root_pid ONCE (saving 33% of Critic prefill FLOPs with zero approximation).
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
        if (!root_cache_kv_.is_allocated()) {
            root_cache_kv_.allocate(L, Nh, Dh, max_t_kv, 1);
        }
        root_cache_kv_.reset();

        ggml_context* ctx = rt_.begin_graph(2048);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, parent_len, 1);
        ggml_set_input(x);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, parent_len);
        ggml_set_input(pos);
        ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len, parent_len, 1, 1);
        ggml_set_input(mask);

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* dec = build_transformer_decoder(
            ctx, gf, x, pos, mask, &root_cache_kv_,
            model_->decoder, model_->decoder_norm,
            Nh, Dh, 0, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_set_output(dec);
        ggml_build_forward_expand(gf, dec);
        rt_.alloc_graph(gf);

        float* xp = reinterpret_cast<float*>(x->data);
        for (int32_t t = 0; t < parent_len; ++t) {
            embed_obs_token_row(
                xp + static_cast<size_t>(t) * H,
                tok_w, ply_w, H, V, model_->pad_token_id, shared_p,
                parent_obs_tokens + ((static_cast<size_t>(t) * P + shared_p) * obs_width),
                obs_width
            );
        }
        int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
        for (int32_t t = 0; t < parent_len; ++t) pp[t] = t;
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, parent_len, 0);

        rt_.compute(gf);
        ggml_free(ctx);
    }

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
        parent_kv_.reset();
        {
            ggml_context* ctx = rt_.begin_graph(2048);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, parent_len, n_dyn);
            ggml_set_input(x);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, parent_len);
            ggml_set_input(pos);
            ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len, parent_len, 1, 1);
            ggml_set_input(mask);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, mask, &parent_kv_,
                model_->decoder, model_->decoder_norm,
                Nh, Dh, 0, model_->rms_norm_eps, model_->rope_theta,
                model_->use_gated_attention
            );
            ggml_set_output(dec);
            ggml_build_forward_expand(gf, dec);
            rt_.alloc_graph(gf);

            float* xp = reinterpret_cast<float*>(x->data);
            for (int32_t dp_i = 0; dp_i < n_dyn; ++dp_i) {
                const int32_t p = dyn_players[static_cast<size_t>(dp_i)];
                for (int32_t t = 0; t < parent_len; ++t) {
                    embed_obs_token_row(
                        xp + (static_cast<size_t>(dp_i) * parent_len + t) * H,
                        tok_w, ply_w, H, V, model_->pad_token_id, p,
                        parent_obs_tokens + (((static_cast<size_t>(u) * parent_len + t) * P + p) * obs_width),
                        obs_width
                    );
                }
            }
            int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
            for (int32_t t = 0; t < parent_len; ++t) pp[t] = t;
            fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, parent_len, 0);

            rt_.compute(gf);
            ggml_free(ctx);
        }

        // Step 2: Reorder slots [0..n_dyn-1] + root_cache_kv_ -> [0..2], then replicate to [k*3..k*3+2]
        if (shared_p >= 0) {
            for (int32_t dp_i = n_dyn - 1; dp_i >= 0; --dp_i) {
                parent_kv_.copy_slot_from(parent_kv_, dp_i, dyn_players[static_cast<size_t>(dp_i)], parent_len);
            }
            parent_kv_.copy_slot_from(root_cache_kv_, 0, shared_p, parent_len);
        }
        for (int32_t k = 1; k < ku; ++k) {
            for (int32_t p = 0; p < P; ++p) {
                parent_kv_.copy_slot_from(parent_kv_, p, k * P + p, parent_len);
            }
        }

        // Step 3: Single batched T_q=1 decode for ALL ku children [H, 1, ku * 3]
        const int32_t b_kids = ku * P;
        {
            ggml_context* ctx = rt_.begin_graph(2048);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, b_kids);
            ggml_set_input(x);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_input(pos);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, nullptr, &parent_kv_,
                model_->decoder, model_->decoder_norm,
                Nh, Dh, parent_len, model_->rms_norm_eps, model_->rope_theta,
                model_->use_gated_attention
            );
            ggml_set_output(dec);
            ggml_build_forward_expand(gf, dec);
            rt_.alloc_graph(gf);

            float* xp = reinterpret_cast<float*>(x->data);
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t m = kids[static_cast<size_t>(k)];
                for (int32_t p = 0; p < P; ++p) {
                    embed_obs_token_row(
                        xp + (static_cast<size_t>(k) * P + p) * H,
                        tok_w, ply_w, H, V, model_->pad_token_id, p,
                        child_obs_step + (static_cast<size_t>(m) * P + p) * obs_width,
                        obs_width
                    );
                }
            }
            reinterpret_cast<int32_t*>(pos->data)[0] = parent_len;

            rt_.compute(gf);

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
