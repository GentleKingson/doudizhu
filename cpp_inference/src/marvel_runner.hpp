#pragma once

#include "gguf_loader.hpp"
#include "transformer_block.hpp"

#include <cstdint>
#include <memory>
#include <vector>

struct ggml_threadpool;

namespace ddz {

struct PolicyEvalOutput {
    std::vector<float> logits; /* [num_actions] (unmasked legal + log_prior, -inf for illegal) */
    std::vector<float> probs;  /* [num_actions] softmax probs */
    float top1_prob = 0.0f;
};

/* Per-session/per-request Marvel Agent runner (holds KV-Cache & reusable scratch buffer). */
class MarvelRunner {
public:
    explicit MarvelRunner(std::shared_ptr<AgentModel> model, int32_t n_threads = 1);
    ~MarvelRunner();

    MarvelRunner(const MarvelRunner&) = delete;
    MarvelRunner& operator=(const MarvelRunner&) = delete;

    void reset();
    int32_t current_pos() const { return kv_cache_.cur_pos; }
    const AgentModel& model() const { return *model_; }

    /* Advance stateful KV-Cache by 1 step (T=1, all 3 players).
     * If player_id < 0 (chance node), updates KV-Cache only and returns empty output.
     */
    PolicyEvalOutput step_incremental(
        int32_t        player_id,
        const int32_t* obs_tokens,    /* [3 * obs_width] */
        int32_t        obs_width,
        const float*   obs_channels,  /* [3 * num_channels] or [num_channels] if acting_only_channels=true */
        int32_t        num_channels,
        const int32_t* avail_tokens,  /* [num_actions * 5] */
        const float*   avail_weights, /* [num_actions] */
        int32_t        num_actions,
        bool           acting_only_channels = false
    );

    /* Stateless full-prefix evaluation ([seq_len, 3, obs_width]), optionally populating kv_cache. */
    PolicyEvalOutput eval_prefix(
        int32_t        seq_len,
        int32_t        acting_player_id,
        const int32_t* obs_tokens_seq,  /* [seq_len * 3 * obs_width] */
        int32_t        obs_width,
        const float*   acting_channels, /* [num_channels] */
        int32_t        num_channels,
        const int32_t* avail_tokens,    /* [num_actions * 5] */
        const float*   avail_weights,   /* [num_actions] */
        int32_t        num_actions,
        bool           populate_cache = false
    );

    /* Fast batched stateless acting-player-only prefix evaluation (for L6 D=1 child policy).
     * acting_player_ids: [B]
     * obs_tokens_acting: [B, T_max, obs_width] (already sliced to acting player)
     * num_steps:         [B] (1 <= num_steps[b] <= T_max)
     * acting_channels:   [B, num_channels]
     * avail_tokens:      [B, num_actions, 5]
     * avail_weights:     [B, num_actions]
     * Returns flattened [B * num_actions] logits (-inf for illegal).
     */
    std::vector<float> eval_prefix_batch_acting(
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
    );

    /* Fast D=1 Lookahead child policy eval sharing parent-prefix KV-Cache (3-5x fewer FLOPs).
     * parent_obs_tokens:     [U, Tp, 3, obs_width]
     * child_parent_idx:      [M] in [0..U-1]
     * child_acting_pid:      [M] in [0..2]
     * child_obs_step_acting: [M, obs_width] (the 1 new step for child_acting_pid[m])
     * child_acting_channels: [M, 288]
     * child_avail_tokens:    [M, A, 5]
     * child_avail_weights:   [M, A]
     * Returns flattened [M * A] logits.
     */
    std::vector<float> eval_children_from_parent_prefixes(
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
    );

private:
    std::shared_ptr<AgentModel> model_;
    int32_t                     n_threads_ = 1;
    struct ggml_threadpool*     threadpool_ = nullptr;
    KvCacheState                kv_cache_;
    KvCacheState                child_kv_;
    int32_t                     child_kv_batch_ = 0;
    std::vector<uint8_t>        graph_buf_;
    std::vector<uint8_t>        work_buf_;

    void embed_obs_rows(
        float*         dst,           /* [H, T, 3] (col-major: b outer, t middle, h inner) */
        const int32_t* obs_tokens,    /* [T, 3, obs_width] row-major */
        int32_t        seq_len,
        int32_t        obs_width
    ) const;

    PolicyEvalOutput run_state_and_score(
        const float*   decoded_acting, /* [H] */
        const float*   acting_channels,/* [C] */
        const int32_t* avail_tokens,   /* [A * 5] */
        const float*   avail_weights,  /* [A] */
        int32_t        num_actions
    );
};

} // namespace ddz
