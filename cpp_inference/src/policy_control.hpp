#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace ddz {

struct PolicySelectResult {
    int32_t chosen_idx     = 0;
    float   chosen_prob    = 0.0f;
    bool    used_omw_guard = false;
    std::vector<float> adjusted_probs;
};

/* Apply 1-ply OMW guard, safe persona bias, teammate pass bias, and role-asymmetric sampling.
 * avail_is_commit may be nullptr (in which case every legal action is treated as commit=1 except
 * multi-step kicker selection tokens where token[3] != NO_KICKER on trio/quad).
 */
PolicySelectResult select_controlled_action(
    const float*            raw_probs,
    const float*            avail_weights,
    const int32_t*          avail_tokens,    /* [num_actions * 5] */
    const uint8_t*          avail_is_commit, /* [num_actions] or nullptr */
    int32_t                 num_actions,
    const float*            acting_channels, /* [num_channels] (288) */
    int32_t                 num_channels,
    int32_t                 player_id,
    const PolicyControlCfg& cfg,
    std::mt19937_64&        rng
);

} // namespace ddz
