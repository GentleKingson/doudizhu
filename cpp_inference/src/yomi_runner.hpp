#pragma once

#include "gguf_loader.hpp"
#include "transformer_block.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_threadpool;

namespace ddz {

/* Zero-string DouDiZhu belief legality context built directly from obs_channels[288]. */
struct BeliefConstraintCtx {
    int32_t view_player_id = 0;
    std::array<int32_t, 15> unseen_counts{};
    std::array<int32_t, 3>  expected_current_sizes{};
    std::array<int32_t, 15> landlord_min_current{};
    std::vector<int32_t>    canonical_rank_rows; /* descending rank order, len <= 37 */

    static BeliefConstraintCtx from_channels(int32_t view_player_id, const float* state_channels);
};

struct YomiSampleResult {
    int32_t num_samples    = 0;
    int32_t num_unseen     = 0;
    int32_t decode_steps_nn = 0; /* actual Transformer decode steps executed (<= num_unseen) */
    bool    timed_out      = false;
    double  prefill_ms     = 0.0;
    double  decode_ms      = 0.0;
    double  total_ms       = 0.0;
    /* Flattened [num_samples * num_unseen]: assigned owner (0..2) for canonical_rank_rows[r] */
    std::vector<int32_t>     owners;
    std::vector<int32_t>     canonical_ranks; /* [num_unseen] */
    std::vector<float>       logprobs;        /* [num_samples] */
    std::vector<std::string> belief_strs;     /* [num_samples] canonical "P0+R|P1+B|..." */
};

class YomiRunner {
public:
    explicit YomiRunner(std::shared_ptr<YomiModel> model, int32_t n_threads = 4);
    ~YomiRunner();

    YomiRunner(const YomiRunner&) = delete;
    YomiRunner& operator=(const YomiRunner&) = delete;

    const YomiModel& model() const { return *model_; }

    /* Teacher-forced full forward pass for exact FP32 parity & Q8_0 val_nll verification.
     * obs_prefix_tokens: [obs_len, obs_width]
     * obs_prefix_mask:   [obs_len] (0 or 1; nullptr means all 1s)
     * state_channels:    [288]
     * belief_in_tokens:  [belief_rows, 3]
     * cand_tokens:       [belief_rows, 2, 3]
     * cand_valid:        [belief_rows, 2]
     * Returns flattened [belief_rows * 2] logits (-inf for invalid).
     */
    std::vector<float> eval_teacher_forced(
        const int32_t* obs_prefix_tokens,
        int32_t        obs_len,
        int32_t        obs_width,
        const int32_t* obs_prefix_mask,
        const float*   state_channels,
        const int32_t* belief_in_tokens,
        int32_t        belief_rows,
        const int32_t* cand_tokens,
        const uint8_t* cand_valid
    );

    /* 1x Prefill (B=1) + Batched KV-Cache Decode (B=num_samples) with zero-string C++ belief rules.
     * obs_prefix_tokens: [obs_len, obs_width]
     * obs_prefix_mask:   [obs_len] (nullptr means all 1s)
     * state_channels:    [288]
     */
    YomiSampleResult sample_beliefs(
        int32_t        view_player_id,
        const int32_t* obs_prefix_tokens,
        int32_t        obs_len,
        int32_t        obs_width,
        const int32_t* obs_prefix_mask,
        const float*   state_channels,
        int32_t        num_samples,
        float          temperature,
        uint64_t       seed,
        bool           short_circuit_forced = true,
        double         max_wall_ms = 0.0
    );

    /* Incremental prefill + step-by-step teacher-forced decode (for exact KV-Cache parity testing). */
    std::vector<float> eval_incremental_teacher_forced(
        const int32_t* obs_prefix_tokens,
        int32_t        obs_len,
        int32_t        obs_width,
        const int32_t* obs_prefix_mask,
        const float*   state_channels,
        const int32_t* belief_in_tokens,
        int32_t        belief_rows,
        const int32_t* cand_tokens,
        const uint8_t* cand_valid
    );

private:
    std::shared_ptr<YomiModel> model_;
    int32_t                    n_threads_ = 4;
    struct ggml_threadpool*    threadpool_ = nullptr;
    KvCacheState               prefix_kv_;
    KvCacheState               decode_kv_;
    int32_t                    decode_kv_batch_ = 0;
    std::vector<uint8_t>       graph_buf_;
    std::vector<uint8_t>       work_buf_;

    void ensure_decode_kv(int32_t batch_size);
    void broadcast_prefix_kv(int32_t prefix_len, int32_t num_samples);
    void copy_kv_slot(
        KvCacheState& src_kv, int32_t src_slot,
        KvCacheState& dst_kv, int32_t dst_slot,
        int32_t seq_len
    );
    void build_obs_state_embeddings(
        float*         dst,             /* [H, obs_len + 1] col-major */
        const int32_t* obs_prefix_tokens,
        int32_t        obs_len,
        int32_t        obs_width,
        const float*   state_channels
    );
    void score_cand_pair(
        const float*   hidden_h,        /* [H] */
        const int32_t* cand_tok_2x3,    /* [2, 3] */
        const uint8_t* cand_valid_2,    /* [2] */
        float          out_logits[2]
    ) const;
};

} // namespace ddz
