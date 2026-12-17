#include "yomi_runner.hpp"
#include "games/doudizhu/doudizhu_constants.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace ddz {

namespace {

constexpr char kRankChars[15] = {
    '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A', '2', 'B', 'R'
};

constexpr int32_t kFullDeck[15] = {
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1
};

inline void decode_54_channels_to_counts(const float* ch54, std::array<int32_t, 15>& out) {
    for (int r = 0; r < 13; ++r) {
        int c = 0;
        const int base = r * 4;
        for (int k = 0; k < 4; ++k) {
            if (ch54[base + k] > 0.5f) ++c;
        }
        out[r] = c;
    }
    out[13] = (ch54[52] > 0.5f) ? 1 : 0;
    out[14] = (ch54[53] > 0.5f) ? 1 : 0;
}

struct ParticleState {
    std::array<int32_t, 15> assigned_ranks{};
    std::array<int32_t, 15> assigned_landlord_ranks{};
    std::array<int32_t, 3>  assigned_by_owner{};
};

bool landlord_remaining_feasible_after(
    const BeliefConstraintCtx& ctx,
    const ParticleState&       st,
    int32_t                    extra_owner,
    int32_t                    extra_rank
) {
    if (ctx.view_player_id == 0) return true;
    const int32_t extra_ll = (extra_owner == 0) ? 1 : 0;
    const int32_t rem_ll_cap = ctx.expected_current_sizes[0] - (st.assigned_by_owner[0] + extra_ll);
    if (rem_ll_cap < 0) return false;

    int32_t min_ll_needed_total = 0;
    for (int r = 0; r < 15; ++r) {
        const int32_t assigned_r    = st.assigned_ranks[r] + ((r == extra_rank) ? 1 : 0);
        const int32_t assigned_ll_r = st.assigned_landlord_ranks[r] + ((r == extra_rank) ? extra_ll : 0);
        const int32_t rem_r         = ctx.unseen_counts[r] - assigned_r;
        if (rem_r < 0) return false;
        const int32_t min_ll = std::max<int32_t>(0, ctx.landlord_min_current[r] - assigned_ll_r);
        if (min_ll > rem_r) return false;
        min_ll_needed_total += min_ll;
    }
    return min_ll_needed_total <= rem_ll_cap;
}

int32_t enumerate_next_candidates(
    const BeliefConstraintCtx& ctx,
    const ParticleState&       st,
    int32_t                    step_idx,
    int32_t                    out_owners[2],
    int32_t                    out_tok_2x3[6],
    uint8_t                    out_valid[2]
) {
    out_valid[0] = 0;
    out_valid[1] = 0;
    std::memset(out_tok_2x3, 0, 6 * sizeof(int32_t));
    if (step_idx >= static_cast<int32_t>(ctx.canonical_rank_rows.size())) {
        return 0;
    }
    const int32_t next_rank = ctx.canonical_rank_rows[static_cast<size_t>(step_idx)];
    int32_t count = 0;
    for (int32_t owner = 0; owner < 3; ++owner) {
        if (owner == ctx.view_player_id) continue;
        const int32_t rem_cap = ctx.expected_current_sizes[owner] - st.assigned_by_owner[owner];
        if (rem_cap <= 0) continue;
        if (ctx.view_player_id != 0) {
            const int32_t assigned_next    = st.assigned_ranks[next_rank] + 1;
            const int32_t assigned_ll_next = st.assigned_landlord_ranks[next_rank] + (owner == 0 ? 1 : 0);
            const int32_t rem_next         = ctx.unseen_counts[next_rank] - assigned_next;
            if (assigned_ll_next + rem_next < ctx.landlord_min_current[next_rank]) continue;
            if (!landlord_remaining_feasible_after(ctx, st, owner, next_rank)) continue;
        }
        if (count >= 2) break;
        out_owners[count]          = owner;
        out_valid[count]           = 1;
        out_tok_2x3[count * 3 + 0] = nanopokerlib::doudizhu::DefaultDouDiZhuConstants::PLAYER_OFFSET + owner;
        out_tok_2x3[count * 3 + 1] = nanopokerlib::doudizhu::DefaultDouDiZhuConstants::RANK_OFFSET + next_rank;
        out_tok_2x3[count * 3 + 2] = nanopokerlib::doudizhu::DefaultDouDiZhuConstants::HOLD_TOKEN;
        ++count;
    }
    return count;
}

inline void apply_assignment(ParticleState& st, int32_t owner, int32_t rank) {
    st.assigned_by_owner[owner] += 1;
    st.assigned_ranks[rank]     += 1;
    if (owner == 0) {
        st.assigned_landlord_ranks[rank] += 1;
    }
}

inline bool is_remaining_fully_forced(const BeliefConstraintCtx& ctx, const ParticleState& st) {
    int active_opps = 0;
    for (int owner = 0; owner < 3; ++owner) {
        if (owner == ctx.view_player_id) continue;
        if (ctx.expected_current_sizes[owner] - st.assigned_by_owner[owner] > 0) {
            ++active_opps;
        }
    }
    return active_opps <= 1;
}

void pool_token_row(
    float*         dst,
    const float*   embed_w,
    int32_t        H,
    int32_t        V,
    int32_t        pad_id,
    const int32_t* toks,
    int32_t        width,
    const float*   seg_emb
) {
    std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
    int32_t non_pad = 0;
    for (int32_t k = 0; k < width; ++k) {
        const int32_t tid = toks[k];
        if (tid == pad_id) continue;
        if (tid < 0 || tid >= V) continue;
        const float* e = embed_w + static_cast<size_t>(tid) * H;
        for (int32_t h = 0; h < H; ++h) dst[h] += e[h];
        ++non_pad;
    }
    if (non_pad > 1) {
        const float inv = 1.0f / static_cast<float>(non_pad);
        for (int32_t h = 0; h < H; ++h) dst[h] *= inv;
    }
    if (seg_emb != nullptr) {
        for (int32_t h = 0; h < H; ++h) dst[h] += seg_emb[h];
    }
}

} // namespace

BeliefConstraintCtx BeliefConstraintCtx::from_channels(int32_t view_player_id, const float* state_channels) {
    BeliefConstraintCtx ctx;
    ctx.view_player_id = view_player_id;

    std::array<int32_t, 15> viewer_cur{};
    std::array<int32_t, 15> ll_pub{};
    std::array<std::array<int32_t, 15>, 3> played{};
    decode_54_channels_to_counts(state_channels + 0, viewer_cur);
    decode_54_channels_to_counts(state_channels + 54, ll_pub);
    for (int p = 0; p < 3; ++p) {
        decode_54_channels_to_counts(state_channels + 108 + p * 54, played[p]);
    }

    int32_t unseen_total = 0;
    for (int r = 0; r < 15; ++r) {
        const int32_t played_tot = played[0][r] + played[1][r] + played[2][r];
        ctx.unseen_counts[r] = kFullDeck[r] - viewer_cur[r] - played_tot;
        if (ctx.unseen_counts[r] < 0) {
            throw std::runtime_error("BeliefConstraintCtx::from_channels: negative unseen count");
        }
        unseen_total += ctx.unseen_counts[r];
    }

    ctx.canonical_rank_rows.reserve(static_cast<size_t>(unseen_total));
    for (int r = 14; r >= 0; --r) {
        for (int c = 0; c < ctx.unseen_counts[r]; ++c) {
            ctx.canonical_rank_rows.push_back(r);
        }
    }

    for (int p = 0; p < 3; ++p) {
        int32_t played_sum = 0;
        for (int r = 0; r < 15; ++r) played_sum += played[p][r];
        const int32_t init_cards = (p == 0) ? 20 : 17;
        ctx.expected_current_sizes[p] = init_cards - played_sum;
        if (ctx.expected_current_sizes[p] < 0) {
            throw std::runtime_error("BeliefConstraintCtx::from_channels: negative expected hand size");
        }
    }

    if (view_player_id != 0) {
        for (int r = 0; r < 15; ++r) {
            ctx.landlord_min_current[r] = std::max<int32_t>(0, ll_pub[r] - played[0][r]);
            if (ctx.landlord_min_current[r] > ctx.unseen_counts[r]) {
                throw std::runtime_error("BeliefConstraintCtx::from_channels: impossible landlord public card");
            }
        }
    }
    return ctx;
}

YomiRunner::YomiRunner(std::shared_ptr<YomiModel> model, int32_t n_threads)
    : model_(std::move(model)),
      rt_(n_threads) {
    const int32_t max_t = model_->max_game_horizon + 1 + model_->max_belief_rows + 8;
    prefix_kv_.allocate(model_->decoder_layers, model_->decoder_heads, model_->head_dim, max_t, 1);
}

YomiRunner::~YomiRunner() = default;

void YomiRunner::ensure_decode_kv(int32_t batch_size) {
    if (decode_kv_batch_ == batch_size && decode_kv_.is_allocated()) {
        return;
    }
    const int32_t max_t = model_->max_game_horizon + 1 + model_->max_belief_rows + 8;
    decode_kv_.allocate(model_->decoder_layers, model_->decoder_heads, model_->head_dim, max_t, batch_size);
    decode_kv_batch_ = batch_size;
}

void YomiRunner::broadcast_prefix_kv(int32_t prefix_len, int32_t num_samples) {
    for (int32_t b = 0; b < num_samples; ++b) {
        decode_kv_.copy_slot_from(prefix_kv_, 0, b, prefix_len);
    }
    decode_kv_.cur_pos = prefix_len;
}

void YomiRunner::prefill_prefix_kv(
    const int32_t* obs_prefix_tokens,
    int32_t        obs_len,
    int32_t        obs_width,
    const int32_t* obs_prefix_mask,
    const float*   state_channels
) {
    const int32_t H = model_->history_dim;
    const int32_t prefix_len = obs_len + 1;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::vector<float> pref_emb(static_cast<size_t>(prefix_len) * H);
    build_obs_state_embeddings(pref_emb.data(), obs_prefix_tokens, obs_len, obs_width, state_channels);

    prefix_kv_.reset();
    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, prefix_len, 1);
    ggml_set_input(x);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, prefix_len);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, prefix_len, prefix_len, 1, 1);
    ggml_set_input(mask);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* h = build_transformer_decoder(
        ctx, gf, x, pos, mask, &prefix_kv_,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        0, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);
    rt_.alloc_graph(gf);

    std::memcpy(x->data, pref_emb.data(), pref_emb.size() * sizeof(float));
    int32_t* pp = reinterpret_cast<int32_t*>(pos->data);
    for (int32_t t = 0; t < prefix_len; ++t) pp[t] = t;
    float* mp = reinterpret_cast<float*>(mask->data);
    for (int32_t q = 0; q < prefix_len; ++q) {
        for (int32_t k = 0; k < prefix_len; ++k) {
            bool ok = (k <= q);
            if (ok && obs_prefix_mask != nullptr && k < obs_len && obs_prefix_mask[k] == 0) ok = false;
            mp[static_cast<size_t>(q) * prefix_len + k] = ok ? 0.0f : neg_inf;
        }
    }

    rt_.compute(gf);
    prefix_kv_.cur_pos = prefix_len;
    ggml_free(ctx);
}

void YomiRunner::build_obs_state_embeddings(
    float*         dst,
    const int32_t* obs_prefix_tokens,
    int32_t        obs_len,
    int32_t        obs_width,
    const float*   state_channels
) {
    const int32_t H = model_->history_dim;
    const int32_t C = model_->num_channels;
    const int32_t V = model_->num_tokens;
    const float* obs_w = reinterpret_cast<const float*>(model_->obs_embed->data);
    const float* seg_w = reinterpret_cast<const float*>(model_->segment_embed->data);
    const float* seg0  = seg_w + 0 * H;
    const float* seg1  = seg_w + 1 * H;

    for (int32_t t = 0; t < obs_len; ++t) {
        pool_token_row(
            dst + static_cast<size_t>(t) * H,
            obs_w, H, V, model_->pad_token_id,
            obs_prefix_tokens + static_cast<size_t>(t) * obs_width,
            obs_width, seg0
        );
    }

    // Compute state_row = state_mlp(state_channels) + seg1 via ggml graph (handles Q8_0 or F32 cleanly)
    ggml_context* ctx = rt_.begin_graph(64);
    ggml_tensor* c_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 1);
    ggml_set_input(c_in);
    ggml_tensor* sr = ggml_mul_mat(ctx, model_->state_mlp_w, c_in);
    if (model_->state_mlp_b != nullptr) {
        sr = ggml_add(ctx, sr, model_->state_mlp_b);
    }
    ggml_set_output(sr);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sr);
    rt_.alloc_graph(gf);

    std::memcpy(c_in->data, state_channels, static_cast<size_t>(C) * sizeof(float));
    rt_.compute(gf);

    const float* sr_ptr = reinterpret_cast<const float*>(sr->data);
    float* state_dst    = dst + static_cast<size_t>(obs_len) * H;
    for (int32_t h = 0; h < H; ++h) {
        state_dst[h] = sr_ptr[h] + seg1[h];
    }
    ggml_free(ctx);
}

void YomiRunner::score_cand_pair(
    const float*   hidden_h,
    const int32_t* cand_tok_2x3,
    const uint8_t* cand_valid_2,
    float          out_logits[2]
) const {
    const int32_t H = model_->history_dim;
    const float*  proj = reinterpret_cast<const float*>(model_->cand_vocab_proj->data);
    const float   bias = model_->candidate_logit_bias;

    for (int c = 0; c < 2; ++c) {
        if (!cand_valid_2[c]) {
            out_logits[c] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const int32_t p_tok = cand_tok_2x3[c * 3 + 0];
        const int32_t r_tok = cand_tok_2x3[c * 3 + 1];
        const int32_t cid   = (p_tok - 2) * 15 + (r_tok - 13) + 1;
        if (cid < 1 || cid >= model_->cand_vocab_size) {
            out_logits[c] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const float* prow = proj + static_cast<size_t>(cid) * H;
        float dot = 0.0f;
        for (int32_t h = 0; h < H; ++h) {
            dot += hidden_h[h] * prow[h];
        }
        out_logits[c] = dot + bias;
    }
}

std::vector<float> YomiRunner::eval_teacher_forced(
    const int32_t* obs_prefix_tokens,
    int32_t        obs_len,
    int32_t        obs_width,
    const int32_t* obs_prefix_mask,
    const float*   state_channels,
    const int32_t* belief_in_tokens,
    int32_t        belief_rows,
    const int32_t* cand_tokens,
    const uint8_t* cand_valid
) {
    const int32_t H = model_->history_dim;
    const int32_t V = model_->num_tokens;
    const int32_t total_len = obs_len + 1 + belief_rows;

    // Precompute obs + state rows into temporary buffer before main graph uses graph_buf_
    std::vector<float> full_emb(static_cast<size_t>(total_len) * H);
    build_obs_state_embeddings(full_emb.data(), obs_prefix_tokens, obs_len, obs_width, state_channels);

    const float* bin_w = reinterpret_cast<const float*>(model_->belief_in_embed->data);
    const float* seg2  = reinterpret_cast<const float*>(model_->segment_embed->data) + 2 * H;
    for (int32_t s = 0; s < belief_rows; ++s) {
        pool_token_row(
            full_emb.data() + static_cast<size_t>(obs_len + 1 + s) * H,
            bin_w, H, V, model_->pad_token_id,
            belief_in_tokens + static_cast<size_t>(s) * 3,
            3, seg2
        );
    }

    ggml_context* ctx = rt_.begin_graph(2048);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, total_len, 1);
    ggml_set_input(x);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_len);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, total_len, total_len, 1, 1);
    ggml_set_input(mask);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor* hidden = build_transformer_decoder(
        ctx, gf, x, pos, mask, nullptr,
        model_->decoder, model_->decoder_norm,
        model_->decoder_heads, model_->head_dim,
        0, model_->rms_norm_eps, model_->rope_theta,
        model_->use_gated_attention
    );
    ggml_set_output(hidden);
    ggml_build_forward_expand(gf, hidden);
    rt_.alloc_graph(gf);

    std::memcpy(x->data, full_emb.data(), full_emb.size() * sizeof(float));
    int32_t* pos_ptr = reinterpret_cast<int32_t*>(pos->data);
    for (int32_t t = 0; t < total_len; ++t) pos_ptr[t] = t;

    float* mp = reinterpret_cast<float*>(mask->data);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int32_t q = 0; q < total_len; ++q) {
        for (int32_t k = 0; k < total_len; ++k) {
            bool ok = (k <= q);
            if (ok && obs_prefix_mask != nullptr && k < obs_len && obs_prefix_mask[k] == 0) {
                ok = false;
            }
            mp[static_cast<size_t>(q) * total_len + k] = ok ? 0.0f : neg_inf;
        }
    }

    rt_.compute(gf);

    std::vector<float> logits(static_cast<size_t>(belief_rows) * 2, neg_inf);
    const float* h_ptr = reinterpret_cast<const float*>(hidden->data);
    for (int32_t s = 0; s < belief_rows; ++s) {
        const float* hs = h_ptr + static_cast<size_t>(obs_len + 1 + s) * H;
        score_cand_pair(hs, cand_tokens + static_cast<size_t>(s) * 6, cand_valid + static_cast<size_t>(s) * 2,
                        logits.data() + static_cast<size_t>(s) * 2);
    }

    ggml_free(ctx);
    return logits;
}

std::vector<float> YomiRunner::eval_incremental_teacher_forced(
    const int32_t* obs_prefix_tokens,
    int32_t        obs_len,
    int32_t        obs_width,
    const int32_t* obs_prefix_mask,
    const float*   state_channels,
    const int32_t* belief_in_tokens,
    int32_t        belief_rows,
    const int32_t* cand_tokens,
    const uint8_t* cand_valid
) {
    const int32_t H = model_->history_dim;
    const int32_t V = model_->num_tokens;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // 1. Prefill [obs_len + 1, B=1] into prefix_kv_
    prefill_prefix_kv(obs_prefix_tokens, obs_len, obs_width, obs_prefix_mask, state_channels);

    // 2. Step-by-step decode with prefix_kv_
    const float* bin_w = reinterpret_cast<const float*>(model_->belief_in_embed->data);
    const float* seg2  = reinterpret_cast<const float*>(model_->segment_embed->data) + 2 * H;
    bool has_masked_obs = false;
    if (obs_prefix_mask != nullptr) {
        for (int32_t k = 0; k < obs_len; ++k) {
            if (obs_prefix_mask[k] == 0) { has_masked_obs = true; break; }
        }
    }

    std::vector<float> logits(static_cast<size_t>(belief_rows) * 2, neg_inf);
    for (int32_t s = 0; s < belief_rows; ++s) {
        const int32_t n_past = prefix_kv_.cur_pos;
        const int32_t t_kv   = n_past + 1;
        ggml_context* ctx = rt_.begin_graph(2048);

        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, 1);
        ggml_set_input(x);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(pos);

        ggml_tensor* mask = nullptr;
        if (has_masked_obs) {
            mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_kv, 1, 1, 1);
            ggml_set_input(mask);
        }
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* h = build_transformer_decoder(
            ctx, gf, x, pos, mask, &prefix_kv_,
            model_->decoder, model_->decoder_norm,
            model_->decoder_heads, model_->head_dim,
            n_past, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_set_output(h);
        ggml_build_forward_expand(gf, h);
        rt_.alloc_graph(gf);

        pool_token_row(
            reinterpret_cast<float*>(x->data), bin_w, H, V, model_->pad_token_id,
            belief_in_tokens + static_cast<size_t>(s) * 3, 3, seg2
        );
        reinterpret_cast<int32_t*>(pos->data)[0] = n_past;
        if (mask != nullptr) {
            float* mp = reinterpret_cast<float*>(mask->data);
            for (int32_t k = 0; k < t_kv; ++k) {
                mp[k] = (k < obs_len && obs_prefix_mask[k] == 0) ? neg_inf : 0.0f;
            }
        }

        rt_.compute(gf);
        prefix_kv_.cur_pos = n_past + 1;

        score_cand_pair(
            reinterpret_cast<const float*>(h->data),
            cand_tokens + static_cast<size_t>(s) * 6,
            cand_valid + static_cast<size_t>(s) * 2,
            logits.data() + static_cast<size_t>(s) * 2
        );
        ggml_free(ctx);
    }
    return logits;
}

YomiSampleResult YomiRunner::sample_beliefs(
    int32_t        view_player_id,
    const int32_t* obs_prefix_tokens,
    int32_t        obs_len,
    int32_t        obs_width,
    const int32_t* obs_prefix_mask,
    const float*   state_channels,
    int32_t        num_samples,
    float          temperature,
    uint64_t       seed,
    bool           short_circuit_forced,
    double         max_wall_ms
) {
    const auto t_start = std::chrono::steady_clock::now();
    const int32_t H = model_->history_dim;
    const int32_t V = model_->num_tokens;
    const int32_t K = std::max<int32_t>(1, num_samples);
    const int32_t prefix_len = obs_len + 1;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    BeliefConstraintCtx bctx = BeliefConstraintCtx::from_channels(view_player_id, state_channels);
    const int32_t N_unseen = static_cast<int32_t>(bctx.canonical_rank_rows.size());

    YomiSampleResult res;
    res.num_samples     = K;
    res.num_unseen      = N_unseen;
    res.canonical_ranks = bctx.canonical_rank_rows;
    res.owners.assign(static_cast<size_t>(K) * N_unseen, 0);
    res.logprobs.assign(static_cast<size_t>(K), 0.0f);
    res.belief_strs.resize(static_cast<size_t>(K));

    if (N_unseen == 0) {
        const auto t_end = std::chrono::steady_clock::now();
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return res;
    }

    // 1. Prefill [obs_len + 1, B=1]
    prefill_prefix_kv(obs_prefix_tokens, obs_len, obs_width, obs_prefix_mask, state_channels);

    ensure_decode_kv(K);
    const auto t_prefill = std::chrono::steady_clock::now();

    bool has_masked_obs = false;
    if (obs_prefix_mask != nullptr) {
        for (int32_t k = 0; k < obs_len; ++k) {
            if (obs_prefix_mask[k] == 0) { has_masked_obs = true; break; }
        }
    }

    const float* bin_w = reinterpret_cast<const float*>(model_->belief_in_embed->data);
    const float* seg2  = reinterpret_cast<const float*>(model_->segment_embed->data) + 2 * H;

    // Independent deterministic RNG per particle so tree-compaction vs dense B=K is bit-exact!
    std::vector<std::mt19937_64> rngs;
    rngs.reserve(static_cast<size_t>(K));
    for (int32_t b = 0; b < K; ++b) {
        rngs.emplace_back(seed + static_cast<uint64_t>(b) * 0x9E3779B97F4A7C15ULL);
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    struct ActiveNode {
        ParticleState           st;
        std::array<int32_t, 3>  prev_tok{0, 0, 0};
        std::vector<int32_t>    members;
        int32_t                 cand_owners[2]{0, 0};
        int32_t                 cand_toks[6]{0, 0, 0, 0, 0, 0};
        uint8_t                 cand_valid[2]{0, 0};
        int32_t                 cand_count = 0;
    };

    std::vector<ActiveNode> nodes;
    nodes.reserve(static_cast<size_t>(K));
    if (short_circuit_forced) {
        // Active-unique prefix tree compaction: start with U=1 node sharing prefix_kv_!
        decode_kv_.copy_slot_from(prefix_kv_, 0, 0, prefix_len);
        decode_kv_.cur_pos = prefix_len;
        ActiveNode root;
        root.prev_tok = {model_->pad_token_id, model_->pad_token_id, model_->pad_token_id};
        root.members.resize(static_cast<size_t>(K));
        for (int32_t b = 0; b < K; ++b) root.members[static_cast<size_t>(b)] = b;
        nodes.push_back(std::move(root));
    } else {
        // Dense reference path (B=K independent slots, no retirement)
        broadcast_prefix_kv(prefix_len, K);
        for (int32_t b = 0; b < K; ++b) {
            ActiveNode nd;
            nd.prev_tok = {model_->pad_token_id, model_->pad_token_id, model_->pad_token_id};
            nd.members.push_back(b);
            nodes.push_back(std::move(nd));
        }
    }

    for (int32_t step = 0; step < N_unseen; ++step) {
        if (max_wall_ms > 0.0) {
            const double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= max_wall_ms) {
                res.timed_out = true;
                res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                res.total_ms = el;
                res.decode_ms = res.total_ms - res.prefill_ms;
                res.belief_strs.clear();
                return res;
            }
        }
        // 1. Enumerate legal candidates & retire any node whose entire remaining suffix is forced
        if (short_circuit_forced) {
            size_t u = 0;
            while (u < nodes.size()) {
                if (is_remaining_fully_forced(bctx, nodes[u].st)) {
                    // Fill all remaining steps deterministically (prob = 1.0, logprob += 0.0)
                    ParticleState st_copy = nodes[u].st;
                    for (int32_t s = step; s < N_unseen; ++s) {
                        const int32_t rk = bctx.canonical_rank_rows[static_cast<size_t>(s)];
                        int32_t ow[2], tk[6];
                        uint8_t va[2];
                        const int32_t nc = enumerate_next_candidates(bctx, st_copy, s, ow, tk, va);
                        if (nc != 1) {
                            throw std::runtime_error("YomiRunner: short-circuit invariant violated");
                        }
                        apply_assignment(st_copy, ow[0], rk);
                        for (int32_t b : nodes[u].members) {
                            res.owners[static_cast<size_t>(b) * N_unseen + s] = ow[0];
                        }
                    }
                    // Swap-erase with last node (copying its KV slice into slot u)
                    const size_t last = nodes.size() - 1;
                    if (u != last) {
                        decode_kv_.copy_slot_from(decode_kv_, static_cast<int32_t>(last), static_cast<int32_t>(u), decode_kv_.cur_pos);
                        nodes[u] = std::move(nodes[last]);
                    }
                    nodes.pop_back();
                } else {
                    ++u;
                }
            }
            if (nodes.empty()) break;
        }

        const int32_t U = static_cast<int32_t>(nodes.size());
        for (int32_t u = 0; u < U; ++u) {
            nodes[u].cand_count = enumerate_next_candidates(
                bctx, nodes[u].st, step,
                nodes[u].cand_owners, nodes[u].cand_toks, nodes[u].cand_valid
            );
            if (nodes[u].cand_count == 0) {
                throw std::runtime_error("YomiRunner: zero valid belief candidates at step " + std::to_string(step));
            }
        }

        // 2. Run batched Transformer decode on ONLY U active unique slots [H, 1, U]
        const int32_t n_past = decode_kv_.cur_pos;
        const int32_t t_kv   = n_past + 1;

        ggml_context* ctx = rt_.begin_graph(2048);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, 1, U);
        ggml_set_input(x);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(pos);

        ggml_tensor* mask = nullptr;
        if (has_masked_obs) {
            mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t_kv, 1, 1, 1);
            ggml_set_input(mask);
        }

        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 2048, false);
        ggml_tensor* hidden = build_transformer_decoder(
            ctx, gf, x, pos, mask, &decode_kv_,
            model_->decoder, model_->decoder_norm,
            model_->decoder_heads, model_->head_dim,
            n_past, model_->rms_norm_eps, model_->rope_theta,
            model_->use_gated_attention
        );
        ggml_set_output(hidden);
        ggml_build_forward_expand(gf, hidden);
        rt_.alloc_graph(gf);

        float* x_ptr = reinterpret_cast<float*>(x->data);
        for (int32_t u = 0; u < U; ++u) {
            pool_token_row(
                x_ptr + static_cast<size_t>(u) * H,
                bin_w, H, V, model_->pad_token_id,
                nodes[u].prev_tok.data(), 3, seg2
            );
        }
        reinterpret_cast<int32_t*>(pos->data)[0] = n_past;
        if (mask != nullptr) {
            float* mp = reinterpret_cast<float*>(mask->data);
            for (int32_t k = 0; k < t_kv; ++k) {
                mp[k] = (k < obs_len && obs_prefix_mask[k] == 0) ? neg_inf : 0.0f;
            }
        }

        rt_.compute(gf);
        decode_kv_.cur_pos = n_past + 1;
        res.decode_steps_nn += U; /* total node-steps executed (<= K * N_unseen) */

        // 3. Score Y14 candidates once per unique node & sample/fork member particles
        const float* h_ptr = reinterpret_cast<const float*>(hidden->data);
        const int32_t rk   = bctx.canonical_rank_rows[static_cast<size_t>(step)];

        for (int32_t u = 0; u < U; ++u) {
            double p0_raw = 1.0, p1_raw = 0.0;
            double p0_samp = 1.0;
            int32_t greedy_pick = 0;
            if (nodes[u].cand_count == 2) {
                float lg[2];
                score_cand_pair(h_ptr + static_cast<size_t>(u) * H, nodes[u].cand_toks, nodes[u].cand_valid, lg);
                const double m0 = std::max(static_cast<double>(lg[0]), static_cast<double>(lg[1]));
                const double e0 = std::exp(static_cast<double>(lg[0]) - m0);
                const double e1 = std::exp(static_cast<double>(lg[1]) - m0);
                p0_raw = e0 / (e0 + e1);
                p1_raw = e1 / (e0 + e1);
                greedy_pick = (lg[1] > lg[0]) ? 1 : 0;
                if (temperature > 0.0f) {
                    const double inv_t = 1.0 / static_cast<double>(temperature);
                    const double s0 = static_cast<double>(lg[0]) * inv_t;
                    const double s1 = static_cast<double>(lg[1]) * inv_t;
                    const double ms = std::max(s0, s1);
                    const double w0 = std::exp(s0 - ms);
                    const double w1 = std::exp(s1 - ms);
                    p0_samp = w0 / (w0 + w1);
                }
            }

            std::vector<int32_t> m0_list;
            std::vector<int32_t> m1_list;
            for (int32_t b : nodes[u].members) {
                int32_t pick = 0;
                if (nodes[u].cand_count == 2) {
                    if (temperature <= 0.0f) {
                        pick = greedy_pick;
                    } else {
                        pick = (uni(rngs[static_cast<size_t>(b)]) < p0_samp) ? 0 : 1;
                    }
                    const double cp = (pick == 0) ? p0_raw : p1_raw;
                    res.logprobs[static_cast<size_t>(b)] += static_cast<float>(std::log(std::max(cp, 1e-12)));
                }
                const int32_t chosen_owner = nodes[u].cand_owners[pick];
                res.owners[static_cast<size_t>(b) * N_unseen + step] = chosen_owner;
                if (pick == 0) m0_list.push_back(b);
                else m1_list.push_back(b);
            }

            if (!m0_list.empty() && !m1_list.empty()) {
                // Fork: copy KV slot u -> new_slot for branch 1, update u in-place for branch 0
                const int32_t new_slot = static_cast<int32_t>(nodes.size());
                decode_kv_.copy_slot_from(decode_kv_, u, new_slot, decode_kv_.cur_pos);
                ActiveNode child;
                child.st = nodes[u].st;
                apply_assignment(child.st, nodes[u].cand_owners[1], rk);
                child.prev_tok = {nodes[u].cand_toks[3], nodes[u].cand_toks[4], nodes[u].cand_toks[5]};
                child.members = std::move(m1_list);
                nodes.push_back(std::move(child));

                apply_assignment(nodes[u].st, nodes[u].cand_owners[0], rk);
                nodes[u].prev_tok = {nodes[u].cand_toks[0], nodes[u].cand_toks[1], nodes[u].cand_toks[2]};
                nodes[u].members = std::move(m0_list);
            } else {
                // Single surviving branch: update in-place (zero KV copy!)
                const int32_t pick = !m0_list.empty() ? 0 : 1;
                apply_assignment(nodes[u].st, nodes[u].cand_owners[pick], rk);
                nodes[u].prev_tok = {
                    nodes[u].cand_toks[pick * 3 + 0],
                    nodes[u].cand_toks[pick * 3 + 1],
                    nodes[u].cand_toks[pick * 3 + 2]
                };
                nodes[u].members = (pick == 0) ? std::move(m0_list) : std::move(m1_list);
            }
        }

        ggml_free(ctx);
    }

    // 4. Format canonical belief_strs once at the very end ("L+R|P1+B|P2+2|...")
    for (int32_t b = 0; b < K; ++b) {
        std::string s;
        s.reserve(static_cast<size_t>(N_unseen) * 5);
        for (int32_t i = 0; i < N_unseen; ++i) {
            if (i > 0) s.push_back('|');
            const int32_t ow = res.owners[static_cast<size_t>(b) * N_unseen + i];
            const int32_t rk = bctx.canonical_rank_rows[static_cast<size_t>(i)];
            if (ow == 0) {
                s.push_back('L');
            } else {
                s.push_back('P');
                s.push_back(static_cast<char>('0' + ow));
            }
            s.push_back('+');
            s.push_back(kRankChars[rk]);
        }
        res.belief_strs[b] = std::move(s);
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    res.decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    res.total_ms   = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

} // namespace ddz
