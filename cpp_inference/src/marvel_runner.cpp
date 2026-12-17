#include "marvel_runner.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ddz {

namespace {

constexpr size_t kGraphMemBytes = 32 * 1024 * 1024; /* 32 MiB static scratch arena */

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
    const ggml_status st = ggml_graph_compute(gf, &plan);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("ggml_graph_compute failed with status " + std::to_string(static_cast<int>(st)));
    }
}

} // namespace

MarvelRunner::MarvelRunner(std::shared_ptr<AgentModel> model, int32_t n_threads)
    : model_(std::move(model)),
      n_threads_(std::max<int32_t>(1, n_threads)),
      graph_buf_(kGraphMemBytes) {
    if (n_threads_ > 1) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads_);
        tpp.paused = false;
        threadpool_ = ggml_threadpool_new(&tpp);
    }
    kv_cache_.allocate(
        model_->decoder_layers,
        model_->decoder_heads,
        model_->head_dim,
        model_->max_game_horizon + 4,
        model_->num_players
    );
}

MarvelRunner::~MarvelRunner() {
    if (threadpool_ != nullptr) {
        ggml_threadpool_free(threadpool_);
        threadpool_ = nullptr;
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

    // ggml tensor x has shape [H, T, P]: element (h, t, p) is at ((p * T + t) * H + h).
    // Input obs_tokens is row-major [T, P, obs_width].
    for (int32_t p = 0; p < P; ++p) {
        const float* p_emb = ply_w + static_cast<size_t>(p + 1) * H;
        for (int32_t t = 0; t < seq_len; ++t) {
            float* out_row = dst + (static_cast<size_t>(p) * seq_len + t) * H;
            std::memcpy(out_row, p_emb, static_cast<size_t>(H) * sizeof(float));
            const int32_t* toks = obs_tokens + (static_cast<size_t>(t) * P + p) * obs_width;
            for (int32_t k = 0; k < obs_width; ++k) {
                const int32_t tid = toks[k];
                if (tid == model_->pad_token_id) continue; /* padding_idx row is all zeros */
                if (tid < 0 || tid >= V) continue;
                const float* e = tok_w + static_cast<size_t>(tid) * H;
                for (int32_t h = 0; h < H; ++h) {
                    out_row[h] += e[h];
                }
            }
        }
    }
}

PolicyEvalOutput MarvelRunner::run_state_and_score(
    const float*   decoded_acting,
    const float*   acting_channels,
    const int32_t* avail_tokens,
    const float*   avail_weights,
    int32_t        num_actions
) {
    const int32_t H = model_->history_dim;
    const int32_t C = model_->num_channels;
    const int32_t D = model_->feature_dim;

    ggml_init_params gp{};
    gp.mem_size   = graph_buf_.size();
    gp.mem_buffer = graph_buf_.data();
    gp.no_alloc   = false;
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) {
        throw std::runtime_error("ggml_init failed in run_state_and_score");
    }

    // Build [H + C, 1] state input vector
    ggml_tensor* s_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H + C, 1);
    float* s_ptr = reinterpret_cast<float*>(s_in->data);
    std::memcpy(s_ptr, decoded_acting, static_cast<size_t>(H) * sizeof(float));
    if (model_->channel_keep_mask.empty()) {
        std::memcpy(s_ptr + H, acting_channels, static_cast<size_t>(C) * sizeof(float));
    } else {
        for (int32_t i = 0; i < C; ++i) {
            s_ptr[H + i] = acting_channels[i] * model_->channel_keep_mask[i];
        }
    }

    // state_mlp: Linear(H+C -> D) + ResGatedMLP(D, state_layers)
    ggml_tensor* h_state = ggml_mul_mat(ctx, model_->state_mlp_in_w, s_in);
    if (model_->state_mlp_in_b != nullptr) {
        h_state = ggml_add(ctx, h_state, model_->state_mlp_in_b);
    }
    ggml_tensor* state_feat = build_res_gated_mlp(ctx, h_state, model_->state_res_mlp, model_->rms_norm_eps);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, state_feat);
    run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);

    const float* sf = reinterpret_cast<const float*>(state_feat->data);

    // Score only legal actions via precomputed action_vocab.scored [V, D] + logit_head_bias + log_prior
    PolicyEvalOutput out;
    out.logits.assign(static_cast<size_t>(num_actions), -std::numeric_limits<float>::infinity());
    out.probs.assign(static_cast<size_t>(num_actions), 0.0f);

    float max_logit = -std::numeric_limits<float>::infinity();
    const float bias = model_->logit_head_bias;
    const auto& vocab = model_->action_vocab;

    for (int32_t a = 0; a < num_actions; ++a) {
        const float w = avail_weights[a];
        if (w <= 0.0f) continue;
        const int32_t vid = vocab.lookup(avail_tokens + static_cast<size_t>(a) * 5);
        if (vid < 0 || vid >= vocab.num_valid) {
            throw std::runtime_error("Action tuple not found in DouDiZhu action vocabulary");
        }
        const float* vrow = vocab.scored + static_cast<size_t>(vid) * D;
        float dot = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            dot += sf[d] * vrow[d];
        }
        const float log_prior = std::log(std::max(w, 1e-9f));
        const float lg = dot + bias + log_prior;
        out.logits[a] = lg;
        if (lg > max_logit) max_logit = lg;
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

    ggml_free(ctx);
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
    const int32_t H      = model_->history_dim;
    const int32_t P      = model_->num_players;
    const int32_t n_past = kv_cache_.cur_pos;
    if (n_past >= kv_cache_.max_len) {
        throw std::runtime_error("KV-Cache overflow: n_past >= max_len");
    }

    ggml_init_params gp{};
    gp.mem_size   = graph_buf_.size();
    gp.mem_buffer = graph_buf_.data();
    gp.no_alloc   = false;
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) {
        throw std::runtime_error("ggml_init failed in step_incremental");
    }

    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, P);
    embed_obs_rows(reinterpret_cast<float*>(x->data), obs_tokens, 1, obs_width);

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    reinterpret_cast<int32_t*>(pos->data)[0] = n_past;

    const int32_t t_kv = n_past + 1;
    ggml_tensor* mask = nullptr;
    if (model_->attention_window > 0 && t_kv > model_->attention_window) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_kv, 1, 1, 1);
        fill_causal_window_mask(reinterpret_cast<float*>(mask->data), n_past, 1, model_->attention_window);
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* decoded = build_transformer_decoder(
        ctx, gf, x, pos, mask, &kv_cache_,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        n_past, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_build_forward_expand(gf, decoded);
    run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);
    kv_cache_.cur_pos = n_past + 1;

    if (player_id < 0 || player_id >= P || num_actions <= 0 || !obs_channels || !avail_tokens || !avail_weights) {
        ggml_free(ctx);
        return PolicyEvalOutput{};
    }

    // Copy acting player's [H] decoded vector before freeing decoder graph context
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

    // Ensure enough scratch memory for long prefix prefill across all decoder layers
    const size_t per_layer_attn = static_cast<size_t>(seq_len) * static_cast<size_t>(seq_len)
        * static_cast<size_t>(model_->decoder_heads) * static_cast<size_t>(P) * 16;
    const size_t per_layer_act = static_cast<size_t>(seq_len) * static_cast<size_t>(H)
        * static_cast<size_t>(P) * 128;
    const size_t need_bytes = std::max<size_t>(
        kGraphMemBytes,
        static_cast<size_t>(model_->decoder_layers) * (per_layer_attn + per_layer_act) + 16 * 1024 * 1024
    );
    if (graph_buf_.size() < need_bytes) {
        graph_buf_.resize(need_bytes);
    }

    ggml_init_params gp{};
    gp.mem_size   = graph_buf_.size();
    gp.mem_buffer = graph_buf_.data();
    gp.no_alloc   = false;
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) {
        throw std::runtime_error("ggml_init failed in eval_prefix");
    }

    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, seq_len, P);
    embed_obs_rows(reinterpret_cast<float*>(x->data), obs_tokens_seq, seq_len, obs_width);

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
    for (int32_t t = 0; t < seq_len; ++t) pos_ptr[t] = t;

    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, seq_len, seq_len, 1, 1);
    fill_causal_window_mask(reinterpret_cast<float*>(mask->data), 0, seq_len, model_->attention_window);

    if (populate_cache) {
        kv_cache_.reset();
    }

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* decoded = build_transformer_decoder(
        ctx, gf, x, pos, mask, populate_cache ? &kv_cache_ : nullptr,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        0, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_build_forward_expand(gf, decoded);
    run_cgraph_cpu(gf, n_threads_, threadpool_, work_buf_);
    if (populate_cache) {
        kv_cache_.cur_pos = seq_len;
    }

    if (acting_player_id < 0 || acting_player_id >= P || num_actions <= 0 || !acting_channels || !avail_tokens || !avail_weights) {
        ggml_free(ctx);
        return PolicyEvalOutput{};
    }

    // decoded has shape [H, seq_len, P]; take (h, seq_len - 1, acting_player_id)
    std::vector<float> acting_dec(static_cast<size_t>(H));
    const float* dec_ptr = reinterpret_cast<const float*>(decoded->data);
    const size_t offset = (static_cast<size_t>(acting_player_id) * seq_len + (seq_len - 1)) * H;
    std::memcpy(acting_dec.data(), dec_ptr + offset, static_cast<size_t>(H) * sizeof(float));
    ggml_free(ctx);

    return run_state_and_score(acting_dec.data(), acting_channels, avail_tokens, avail_weights, num_actions);
}

} // namespace ddz
