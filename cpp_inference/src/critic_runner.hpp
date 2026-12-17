#pragma once

#include "gguf_loader.hpp"
#include "transformer_block.hpp"

#include <cstdint>
#include <memory>
#include <vector>

struct ggml_threadpool;

namespace ddz {

/* Batched CentralCritic runner (ggml FP32 / Q8_0).
 * Runs the causal decoder over the batch of full histories, then runs state_mlp + critic_mixer
 * ONLY on the final timestep (num_steps[b] - 1) of each history (saving ~40x FLOPs vs full-T eval).
 */
class CriticRunner {
public:
    explicit CriticRunner(std::shared_ptr<CriticModel> model, int32_t n_threads = 4);
    ~CriticRunner();

    CriticRunner(const CriticRunner&) = delete;
    CriticRunner& operator=(const CriticRunner&) = delete;

    const CriticModel& model() const { return *model_; }

    /* Evaluate last-step Q(s, a, p) for a batch of B histories.
     * obs_tokens:         [B, T_max, 3, obs_width] int32 (row-major)
     * num_steps:          [B] int32 (1 <= num_steps[b] <= T_max)
     * last_obs_channels:  [B, 3, 288] float32 (channels at step num_steps[b] - 1)
     * last_avail_tokens:  [B, A, 5] int32
     * last_avail_weights: [B, A] float32
     * Returns flattened [B * A * 3] float32 Q-values (0.0 for illegal actions).
     */
    std::vector<float> eval_last_step_qvalues(
        int32_t        batch_size,
        int32_t        t_max,
        int32_t        obs_width,
        int32_t        num_actions,
        const int32_t* obs_tokens,
        const int32_t* num_steps,
        const float*   last_obs_channels,
        const int32_t* last_avail_tokens,
        const float*   last_avail_weights
    );

    /* Fast D=1 Lookahead batch evaluation with shared parent-prefix KV-Cache!
     * Prefills U unique parent histories ONCE (length T_p, all same length T_p),
     * then steps T_q=1 for each of M children using its parent's KV-Cache.
     * parent_obs_tokens:  [U, T_p, 3, obs_width] int32 (all U parents have length T_p)
     * child_parent_idx:   [M] int32 in [0..U-1]
     * child_obs_step:     [M, 3, obs_width] int32 (the 1 new step after root action)
     * child_obs_channels: [M, 3, 288] float32
     * child_avail_tokens: [M, A, 5] int32
     * child_avail_weights:[M, A] float32
     * Returns flattened [M * A * 3] float32 Q-values.
     */
    std::vector<float> eval_children_from_parent_prefixes(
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
    );

private:
    std::shared_ptr<CriticModel> model_;
    int32_t                      n_threads_ = 4;
    struct ggml_threadpool*      threadpool_ = nullptr;
    KvCacheState                 parent_kv_;
    int32_t                      parent_kv_batch_ = 0;
    std::vector<uint8_t>         graph_buf_;
    std::vector<uint8_t>         work_buf_;

    std::vector<float> run_state_mixer_and_score(
        int32_t        batch_size,
        int32_t        num_actions,
        const float*   decoded_last,       /* [batch_size * 3 * H] */
        const float*   last_obs_channels,  /* [batch_size * 3 * 288] */
        const int32_t* last_avail_tokens,  /* [batch_size * A * 5] */
        const float*   last_avail_weights  /* [batch_size * A] */
    );
};

} // namespace ddz
