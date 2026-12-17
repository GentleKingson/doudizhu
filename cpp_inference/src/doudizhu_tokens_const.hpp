#pragma once

#include <cstdint>

namespace ddz::tok {

// Exact canonical DouDiZhu token constants (verified in tests against nanopokerlib.doudizhu.token)
static constexpr int NUM_PLAYERS           = 3;
static constexpr int NORMAL_RANKS          = 13;
static constexpr int NUM_JOKERS            = 2;
static constexpr int NUM_RANKS             = NORMAL_RANKS + NUM_JOKERS; // 15
static constexpr int MAX_SOLO_KICKERS      = 5;
static constexpr int MAX_PAIR_KICKERS      = 4;
static constexpr int SEQ_MAX_RANK          = NORMAL_RANKS - 2; // 11
static constexpr int NUM_SEQ_FROM          = SEQ_MAX_RANK;     // 11
static constexpr int NUM_SEQ_TO            = SEQ_MAX_RANK + 1; // 12
static constexpr int NUM_PAIR_KICKER_RANKS = NORMAL_RANKS;     // 13

static constexpr int PAD_TOKEN               = 0;
static constexpr int INIT_TOKEN              = 1;
static constexpr int PLAYER_OFFSET           = INIT_TOKEN + 1;                        // 2
static constexpr int ACTION_CLASS_OFFSET     = PLAYER_OFFSET + NUM_PLAYERS;           // 5
static constexpr int NUM_ACTION_CLASSES      = 8;
static constexpr int RANK_OFFSET             = ACTION_CLASS_OFFSET + NUM_ACTION_CLASSES; // 13
static constexpr int SEQ_FROM_OFFSET         = RANK_OFFSET + NUM_RANKS;               // 28
static constexpr int SEQ_TO_OFFSET           = SEQ_FROM_OFFSET + NUM_SEQ_FROM;        // 39
static constexpr int KICKER_TYPE_OFFSET      = SEQ_TO_OFFSET + NUM_SEQ_TO;            // 51
static constexpr int NUM_KICKER_TYPE_TOKENS  = 1 + MAX_SOLO_KICKERS + MAX_PAIR_KICKERS; // 10
static constexpr int SOLO_KICKER_OFFSET      = KICKER_TYPE_OFFSET + NUM_KICKER_TYPE_TOKENS; // 61
static constexpr int PAIR_KICKER_OFFSET      = SOLO_KICKER_OFFSET + NUM_RANKS;        // 76
static constexpr int PASS_TOKEN              = PAIR_KICKER_OFFSET + NUM_PAIR_KICKER_RANKS; // 89
static constexpr int HOLD_TOKEN              = PASS_TOKEN + 1;                        // 90
static constexpr int NUM_TOKENS              = HOLD_TOKEN + 1;                        // 91

enum class ActionClass : int {
    DISCARD_SOLO = 0,
    DISCARD_PAIR = 1,
    DISCARD_TRIO = 2,
    DISCARD_QUAD = 3,
    DISCARD_STRAIGHT = 4,
    DISCARD_PAIR_SISTERS = 5,
    DISCARD_TRIO_CHAIN = 6,
    DISCARD_ROCKET = 7,
};

constexpr int encode_action_class(ActionClass cls) {
    return ACTION_CLASS_OFFSET + static_cast<int>(cls);
}

constexpr int encode_no_kicker() {
    return KICKER_TYPE_OFFSET;
}

} // namespace ddz::tok
