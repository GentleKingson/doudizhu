#include "marvel_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ddz {

MarvelRunner::MarvelRunner(std::shared_ptr<AgentModel> model, int32_t n_threads)
    : model_(std::move(model)),
      rt_(n_threads) {}

MarvelRunner::~MarvelRunner() = default;

void MarvelRunner::ensure_kv_cache() {
    if (!kv_cache_.is_allocated()) {
        kv_cache_.allocate(
            model_->decoder_layers,
            model_->decoder_heads,
            model_->head_dim,
            model_->max_game_horizon + 4,
            model_->num_players
        );
    }
}

void MarvelRunner::reset() {
    kv_cache_.reset();
}

void MarvelRunner::embed_obs_rows(
    float*         dst,
    const int32_t* obs_tokens,
    int32_t        seq_len,
    int32_t        obs_width
) const {
    const int32_t H = model_->history_dim;
    const int32_t P = model_->num_players;
    const int32_t V = model_->num_tokens;
    const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
    const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);

    for (int32_t p = 0; p < P; ++p) {
        for (int32_t t = 0; t < seq_len; ++t) {
            embed_obs_token_row(
                dst + (static_cast<size_t>(p) * seq_len + t) * H,
                tok_w, ply_w, H, V, model_->pad_token_id, p,
                obs_tokens + (static_cast<size_t>(t) * P + p) * obs_width,
                obs_width
            );
        }
    }
}

std::vector<float> MarvelRunner::run_state_batch_and_score(
    int32_t        batch_size,
    int32_t        num_actions,
    const float*   dec_last,
    const float*   acting_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights
) {
    const int32_t H = model_->history_dim;
    const int32_t C = model_->num_channels;
    const int32_t D = model_->feature_dim;

    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* s_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H + C, batch_size);
    ggml_set_input(s_in);

    ggml_tensor* h_st = ggml_mul_mat(ctx, model_->state_mlp_in_w, s_in);
    if (model_->state_mlp_in_b != nullptr) {
        h_st = ggml_add(ctx, h_st, model_->state_mlp_in_b);
    }
    ggml_tensor* sf_t = build_res_gated_mlp(ctx, h_st, model_->state_res_mlp, model_->rms_norm_eps);
    ggml_set_output(sf_t);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(gf, sf_t);
    rt_.alloc_graph(gf);

    float* s_ptr = reinterpret_cast<float*>(s_in->data);
    for (int32_t b = 0; b < batch_size; ++b) {
        float* col = s_ptr + static_cast<size_t>(b) * (H + C);
        std::memcpy(col, dec_last + static_cast<size_t>(b) * H, static_cast<size_t>(H) * sizeof(float));
        const float* ch = acting_channels + static_cast<size_t>(b) * C;
        if (model_->channel_keep_mask.empty()) {
            std::memcpy(col + H, ch, static_cast<size_t>(C) * sizeof(float));
        } else {
            for (int32_t i = 0; i < C; ++i) col[H + i] = ch[i] * model_->channel_keep_mask[i];
        }
    }

    rt_.compute(gf);

    const float* sf = reinterpret_cast<const float*>(sf_t->data);
    const float bias = model_->logit_head_bias;
    const auto& vocab = model_->action_vocab;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> logits(static_cast<size_t>(batch_size) * num_actions, neg_inf);

    for (int32_t b = 0; b < batch_size; ++b) {
        const float* sfb = sf + static_cast<size_t>(b) * D;
        for (int32_t a = 0; a < num_actions; ++a) {
            const float w = avail_weights[static_cast<size_t>(b) * num_actions + a];
            if (w <= 0.0f) continue;
            const int32_t* tok5 = avail_tokens + (static_cast<size_t>(b) * num_actions + a) * 5;
            const int32_t vid = vocab.lookup(tok5);
            if (vid < 0 || vid >= vocab.num_valid) {
                ggml_free(ctx);
                throw std::runtime_error("Action tuple not found in DouDiZhu action vocabulary");
            }
            const float* vrow = vocab.scored + static_cast<size_t>(vid) * D;
            float dot = 0.0f;
            for (int32_t d = 0; d < D; ++d) dot += sfb[d] * vrow[d];
            logits[static_cast<size_t>(b) * num_actions + a] = dot + bias + std::log(std::max(w, 1e-9f));
        }
    }
    ggml_free(ctx);
    return logits;
}

PolicyEvalOutput MarvelRunner::run_state_and_score(
    const float*   decoded_acting,
    const float*   acting_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights,
    int32_t        num_actions
) {
    PolicyEvalOutput out;
    out.logits = run_state_batch_and_score(
        1, num_actions, decoded_acting, acting_channels, avail_tokens, avail_weights
    );
    out.probs.assign(static_cast<size_t>(num_actions), 0.0f);

    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t a = 0; a < num_actions; ++a) {
        if (avail_weights[a] > 0.0f && out.logits[a] > max_logit) {
            max_logit = out.logits[a];
        }
    }
    if (std::isfinite(max_logit)) {
        double sum_exp = 0.0;
        for (int32_t a = 0; a < num_actions; ++a) {
            if (avail_weights[a] > 0.0f) {
                const float e = std::exp(out.logits[a] - max_logit);
                out.probs[a] = e;
                sum_exp += static_cast<double>(e);
            }
        }
        const float inv = static_cast<float>(1.0 / std::max(sum_exp, 1e-12));
        float top1 = 0.0f;
        for (int32_t a = 0; a < num_actions; ++a) {
            if (avail_weights[a] > 0.0f) {
                out.probs[a] *= inv;
                if (out.probs[a] > top1) top1 = out.probs[a];
            }
        }
        out.top1_prob = top1;
    }
    return out;
}

PolicyEvalOutput MarvelRunner::step_incremental(
    int32_t        player_id,
    const int32_t* obs_tokens,
    int32_t        obs_width,
    const float*   obs_channels,
    int32_t        num_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights,
    int32_t        num_actions,
    bool           acting_only_channels
) {
    ensure_kv_cache();
    const int32_t H      = model_->history_dim;
    const int32_t P      = model_->num_players;
    const int32_t n_past = kv_cache_.cur_pos;
    if (n_past >= kv_cache_.max_len) {
        throw std::runtime_error("KV-Cache overflow: n_past >= max_len");
    }

    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, P);
    ggml_set_input(x);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(pos);

    const int32_t t_kv = n_past + 1;
    ggml_tensor* mask = nullptr;
    if (model_->attention_window > 0 && t_kv > model_->attention_window) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_kv, 1, 1, 1);
        ggml_set_input(mask);
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* decoded = build_transformer_decoder(
        ctx, gf, x, pos, mask, &kv_cache_,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        n_past, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_set_output(decoded);
    ggml_build_forward_expand(gf, decoded);
    rt_.alloc_graph(gf);

    embed_obs_rows(reinterpret_cast<float*>(x->data), obs_tokens, 1, obs_width);
    reinterpret_cast<int32_t*>(pos->data)[0] = n_past;
    if (mask != nullptr) {
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), n_past, 1, model_->attention_window);
    }

    rt_.compute(gf);
    kv_cache_.cur_pos = n_past + 1;

    if (player_id < 0 || player_id >= P || num_actions <= 0 || !obs_channels || !avail_tokens || !avail_weights) {
        ggml_free(ctx);
        return PolicyEvalOutput{};
    }

    std::vector<float> acting_dec(static_cast<size_t>(H));
    const float* dec_ptr = reinterpret_cast<const float*>(decoded->data);
    std::memcpy(acting_dec.data(), dec_ptr + static_cast<size_t>(player_id) * H, static_cast<size_t>(H) * sizeof(float));
    ggml_free(ctx);

    const float* acting_ch = acting_only_channels
        ? obs_channels
        : (obs_channels + static_cast<size_t>(player_id) * num_channels);

    return run_state_and_score(acting_dec.data(), acting_ch, avail_tokens, avail_weights, num_actions);
}

PolicyEvalOutput MarvelRunner::eval_prefix(
    int32_t        seq_len,
    int32_t        acting_player_id,
    const int32_t* obs_tokens_seq,
    int32_t        obs_width,
    const float*   acting_channels,
    int32_t        num_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights,
    int32_t        num_actions,
    bool           populate_cache
) {
    if (seq_len <= 0) {
        throw std::runtime_error("eval_prefix requires seq_len > 0");
    }
    const int32_t H = model_->history_dim;
    const int32_t P = model_->num_players;

    if (populate_cache) {
        ensure_kv_cache();
        kv_cache_.reset();
    }

    // When stateless (!populate_cache) and acting_player_id is valid, decode ONLY the acting player (3x faster!)
    const bool single_player_only = (!populate_cache && acting_player_id >= 0 && acting_player_id < P);
    const int32_t B_dec = single_player_only ? 1 : P;

    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, seq_len, B_dec);
    ggml_set_input(x);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, seq_len, seq_len, 1, 1);
    ggml_set_input(mask);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* decoded = build_transformer_decoder(
        ctx, gf, x, pos, mask, populate_cache ? &kv_cache_ : nullptr,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        0, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_set_output(decoded);
    ggml_build_forward_expand(gf, decoded);
    rt_.alloc_graph(gf);

    if (single_player_only) {
        const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
        const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);
        float* xp = reinterpret_cast<float*>(x->data);
        for (int32_t t = 0; t < seq_len; ++t) {
            embed_obs_token_row(
                xp + static_cast<size_t>(t) * H,
                tok_w, ply_w, H, model_->num_tokens, model_->pad_token_id, acting_player_id,
                obs_tokens_seq + (static_cast<size_t>(t) * P + acting_player_id) * obs_width,
                obs_width
            );
        }
    } else {
        embed_obs_rows(reinterpret_cast<float*>(x->data), obs_tokens_seq, seq_len, obs_width);
    }

    int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
    for (int32_t t = 0; t < seq_len; ++t) pos_ptr[t] = t;
    fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, seq_len, model_->attention_window);

    rt_.compute(gf);
    if (populate_cache) {
        kv_cache_.cur_pos = seq_len;
    }

    if (acting_player_id < 0 || acting_player_id >= P || num_actions <= 0 || !acting_channels || !avail_tokens || !avail_weights) {
        ggml_free(ctx);
        return PolicyEvalOutput{};
    }

    std::vector<float> acting_dec(static_cast<size_t>(H));
    const float* dec_ptr = reinterpret_cast<const float*>(decoded->data);
    const size_t slice_idx = single_player_only ? 0 : static_cast<size_t>(acting_player_id);
    const size_t offset = (slice_idx * seq_len + (seq_len - 1)) * H;
    std::memcpy(acting_dec.data(), dec_ptr + offset, static_cast<size_t>(H) * sizeof(float));
    ggml_free(ctx);

    return run_state_and_score(acting_dec.data(), acting_channels, avail_tokens, avail_weights, num_actions);
}

std::vector<float> MarvelRunner::eval_prefix_batch_acting(
    int32_t        batch_size,
    int32_t        t_max,
    int32_t        obs_width,
    int32_t        num_actions,
    const int32_t* acting_player_ids,
    const int32_t* obs_tokens_acting,
    const int32_t* num_steps,
    const float*   acting_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights
) {
    if (batch_size <= 0 || t_max <= 0 || num_actions <= 0) {
        return {};
    }
    const int32_t H = model_->history_dim;
    const int32_t V = model_->num_tokens;
    const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
    const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);

    std::vector<float> dec_last(static_cast<size_t>(batch_size) * H, 0.0f);
    const int32_t max_chunk_b = 16;

    for (int32_t b0 = 0; b0 < batch_size; b0 += max_chunk_b) {
        const int32_t b1 = std::min(batch_size, b0 + max_chunk_b);
        const int32_t cb = b1 - b0;
        int32_t chunk_T = 1;
        for (int32_t b = b0; b < b1; ++b) {
            chunk_T = std::max(chunk_T, std::clamp(num_steps[b], 1, t_max));
        }

        ggml_context* ctx = rt_.begin_graph(2048);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, chunk_T, cb);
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
            const int32_t b   = b0 + lb;
            const int32_t ns  = std::clamp(num_steps[b], 1, t_max);
            const int32_t pid = std::clamp(acting_player_ids[b], 0, model_->num_players - 1);
            for (int32_t t = 0; t < chunk_T; ++t) {
                float* dst = x_ptr + (static_cast<size_t>(lb) * chunk_T + t) * H;
                if (t >= ns) {
                    std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
                    continue;
                }
                embed_obs_token_row(
                    dst, tok_w, ply_w, H, V, model_->pad_token_id, pid,
                    obs_tokens_acting + (static_cast<size_t>(b) * t_max + t) * obs_width,
                    obs_width
                );
            }
        }
        int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
        for (int32_t t = 0; t < chunk_T; ++t) pos_ptr[t] = t;
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, chunk_T, model_->attention_window);

        rt_.compute(gf);

        const float* dec_ptr = reinterpret_cast<const float*>(dec->data);
        for (int32_t lb = 0; lb < cb; ++lb) {
            const int32_t b = b0 + lb;
            const int32_t last_t = std::clamp(num_steps[b], 1, t_max) - 1;
            std::memcpy(
                dec_last.data() + static_cast<size_t>(b) * H,
                dec_ptr + (static_cast<size_t>(lb) * chunk_T + last_t) * H,
                static_cast<size_t>(H) * sizeof(float)
            );
        }
        ggml_free(ctx);
    }

    return run_state_batch_and_score(
        batch_size, num_actions, dec_last.data(),
        acting_channels, avail_tokens, avail_weights
    );
}

std::vector<float> MarvelRunner::eval_children_from_parent_prefixes(
    int32_t        num_parents,
    int32_t        parent_len,
    int32_t        obs_width,
    int32_t        num_children,
    int32_t        num_actions,
    const int32_t* parent_obs_tokens,
    const int32_t* child_parent_idx,
    const int32_t* child_acting_pid,
    const int32_t* child_obs_step_acting,
    const float*   child_acting_channels,
    const int32_t* child_avail_tokens,
    const float*   child_avail_weights
) {
    if (num_parents <= 0 || parent_len <= 0 || num_children <= 0 || num_actions <= 0) {
        return {};
    }
    const int32_t H  = model_->history_dim;
    const int32_t P  = model_->num_players;
    const int32_t V  = model_->num_tokens;
    const int32_t L  = model_->decoder_layers;
    const int32_t Nh = model_->decoder_heads;
    const int32_t Dh = model_->head_dim;

    const float* tok_w = reinterpret_cast<const float*>(model_->state_tokens_embed->data);
    const float* ply_w = reinterpret_cast<const float*>(model_->state_player_embed->data);

    struct Group {
        int32_t u = 0;
        int32_t pid = 0;
        std::vector<int32_t> kids;
    };
    std::vector<Group> groups;
    auto seq_equal = [&](int32_t u1, int32_t p1, int32_t u2, int32_t p2) -> bool {
        if (p1 != p2) return false;
        if (u1 == u2) return true;
        for (int32_t t = 0; t < parent_len; ++t) {
            const int32_t* a = parent_obs_tokens + (((static_cast<size_t>(u1) * parent_len + t) * P + p1) * obs_width);
            const int32_t* b = parent_obs_tokens + (((static_cast<size_t>(u2) * parent_len + t) * P + p2) * obs_width);
            if (std::memcmp(a, b, static_cast<size_t>(obs_width) * sizeof(int32_t)) != 0) return false;
        }
        return true;
    };

    int32_t max_k = 1;
    for (int32_t m = 0; m < num_children; ++m) {
        const int32_t u   = child_parent_idx[m];
        const int32_t pid = child_acting_pid[m];
        int32_t found = -1;
        for (size_t g = 0; g < groups.size(); ++g) {
            if (seq_equal(groups[g].u, groups[g].pid, u, pid)) {
                found = static_cast<int32_t>(g);
                break;
            }
        }
        if (found < 0) {
            Group gr{u, pid, {m}};
            groups.push_back(std::move(gr));
        } else {
            groups[static_cast<size_t>(found)].kids.push_back(m);
            max_k = std::max<int32_t>(max_k, static_cast<int32_t>(groups[static_cast<size_t>(found)].kids.size()));
        }
    }

    const int32_t max_t_kv = model_->max_game_horizon + 4;
    if (!child_kv_.is_allocated() || child_kv_batch_ < max_k) {
        child_kv_.allocate(L, Nh, Dh, max_t_kv, max_k);
        child_kv_batch_ = max_k;
    }

    std::vector<float> dec_last(static_cast<size_t>(num_children) * H, 0.0f);

    for (const auto& gr : groups) {
        const int32_t ku = static_cast<int32_t>(gr.kids.size());

        // 1. Prefill single sequence [H, parent_len, 1] into child_kv_ slot 0
        child_kv_.reset();
        {
            ggml_context* ctx = rt_.begin_graph(2048);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, parent_len, 1);
            ggml_set_input(x);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, parent_len);
            ggml_set_input(pos);
            ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len, parent_len, 1, 1);
            ggml_set_input(mask);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, mask, &child_kv_,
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
                    tok_w, ply_w, H, V, model_->pad_token_id, gr.pid,
                    parent_obs_tokens + (((static_cast<size_t>(gr.u) * parent_len + t) * P + gr.pid) * obs_width),
                    obs_width
                );
            }
            int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
            for (int32_t t = 0; t < parent_len; ++t) pp[t] = t;
            fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, parent_len, model_->attention_window);

            rt_.compute(gf);
            ggml_free(ctx);
        }

        // 2. Broadcast KV slot 0 -> slots 1 .. ku - 1
        for (int32_t k = 1; k < ku; ++k) {
            child_kv_.copy_slot_from(child_kv_, 0, k, parent_len);
        }

        // 3. Single batched T_q=1 step for all ku children
        {
            ggml_context* ctx = rt_.begin_graph(2048);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, ku);
            ggml_set_input(x);
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_input(pos);

            ggml_tensor* mask = nullptr;
            if (model_->attention_window > 0 && (parent_len + 1) > model_->attention_window) {
                mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, parent_len + 1, 1, 1, 1);
                ggml_set_input(mask);
            }

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_tensor* dec = build_transformer_decoder(
                ctx, gf, x, pos, mask, &child_kv_,
                model_->decoder, model_->decoder_norm,
                Nh, Dh, parent_len, model_->rms_norm_eps, model_->rope_theta,
                model_->use_gated_attention
            );
            ggml_set_output(dec);
            ggml_build_forward_expand(gf, dec);
            rt_.alloc_graph(gf);

            float* xp = reinterpret_cast<float*>(x->data);
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t m = gr.kids[static_cast<size_t>(k)];
                embed_obs_token_row(
                    xp + static_cast<size_t>(k) * H,
                    tok_w, ply_w, H, V, model_->pad_token_id, gr.pid,
                    child_obs_step_acting + static_cast<size_t>(m) * obs_width,
                    obs_width
                );
            }
            reinterpret_cast<int32_t*>(pos->data)[0] = parent_len;
            if (mask != nullptr) {
                fill_causal_window_mask(reinterpret_cast<float*>(mask->data), parent_len, 1, model_->attention_window);
            }

            rt_.compute(gf);

            const float* dp = reinterpret_cast<const float*>(dec->data);
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t m = gr.kids[static_cast<size_t>(k)];
                std::memcpy(dec_last.data() + static_cast<size_t>(m) * H, dp + static_cast<size_t>(k) * H, static_cast<size_t>(H) * sizeof(float));
            }
            ggml_free(ctx);
        }
    }

    return run_state_batch_and_score(
        num_children, num_actions, dec_last.data(),
        child_acting_channels, child_avail_tokens, child_avail_weights
    );
}

} // namespace ddz
