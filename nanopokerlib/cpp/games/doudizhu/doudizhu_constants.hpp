#pragma once

#include <string>
#include <string_view>

#include "core/types/constants.hpp"

namespace nanopokerlib::doudizhu {

struct DouDiZhuConfig {
    inline static const std::string GAME_IDENTIFIER = "DouDiZhu";
    static constexpr int NUM_PLAYERS = 3;
    static constexpr int NORMAL_RANKS = 13;
    static constexpr std::string_view RANKS = "3456789TJQKA2BR";
};

struct DouDiZhuSmallConfig {
    inline static const std::string GAME_IDENTIFIER = "DouDiZhuSmall";
    static constexpr int NUM_PLAYERS = 3;
    static constexpr int NORMAL_RANKS = 7; // 9, T, J, Q, K, A, 2
    static constexpr std::string_view RANKS = "9TJQKA2BR";
};

struct DouDiZhuTinyConfig {
    inline static const std::string GAME_IDENTIFIER = "DouDiZhuTiny";
    static constexpr int NUM_PLAYERS = 3;
    static constexpr int NORMAL_RANKS = 4; // Q, K, A, 2
    static constexpr std::string_view RANKS = "QKA2BR";
};

/* Pure C++ header-only single source of truth for DouDiZhu game & token constants. */
template<typename Config = DouDiZhuConfig>
struct DouDiZhuConstants {
    static constexpr int NUM_PLAYERS = Config::NUM_PLAYERS;
    static constexpr int NORMAL_RANKS = Config::NORMAL_RANKS;
    static constexpr std::string_view RANKS = Config::RANKS;
    static constexpr int NUM_JOKERS = 2;
    static constexpr int NUM_RANKS = static_cast<int>(RANKS.size());
    static_assert(NUM_RANKS == NORMAL_RANKS + NUM_JOKERS, "Config ranks must include two jokers");
    static_assert(NORMAL_RANKS > 0, "Config must include at least one normal rank");

    static constexpr int BLACK_JOKER_RANK = NORMAL_RANKS;
    static constexpr int RED_JOKER_RANK = NORMAL_RANKS + 1;
    static constexpr int NUM_CARDS = NORMAL_RANKS * 4 + NUM_JOKERS;
    static constexpr int NUM_PUBLIC_LANDLORD_CARDS = 3;
    static_assert((NUM_CARDS - NUM_PUBLIC_LANDLORD_CARDS) % NUM_PLAYERS == 0, "Deck must split evenly after landlord bonus");
    static constexpr int BASE_HAND_CARDS = (NUM_CARDS - NUM_PUBLIC_LANDLORD_CARDS) / NUM_PLAYERS;
    static constexpr int LANDLORD_HAND_CARDS = BASE_HAND_CARDS + NUM_PUBLIC_LANDLORD_CARDS;
    static constexpr int MAX_SOLO_KICKERS = 5;
    static constexpr int MAX_PAIR_KICKERS = 4;
    static constexpr int SEQ_MAX_RANK = NORMAL_RANKS - 2;
    static_assert(SEQ_MAX_RANK >= 0, "Config must allow at least one rank in straights");
    static constexpr int NUM_SEQ_FROM = SEQ_MAX_RANK;
    static constexpr int NUM_SEQ_TO = SEQ_MAX_RANK + 1;
    static constexpr int NUM_PAIR_KICKER_RANKS = NORMAL_RANKS;
    static constexpr int MAX_ACTION_TOKENS = 5;
    static constexpr int MAX_OBSERVATION_TOKENS = MAX_ACTION_TOKENS + 1;
    static constexpr int MAX_AVAILABLE_ACTIONS = 35;
    static constexpr int MAX_BELIEF_CANDIDATES = NUM_PLAYERS - 1;
    static constexpr int MAX_BELIEF_TOKENS = 3;
    static constexpr int MAX_BELIEF_ROWS = 2 * BASE_HAND_CARDS + NUM_PUBLIC_LANDLORD_CARDS;
    static constexpr int NUM_CARD_CHANNELS = 54;
    static constexpr int NUM_BOMB_COUNT_CHANNELS = 15;
    static constexpr int NUM_CHANNELS = 5 * NUM_CARD_CHANNELS + NUM_BOMB_COUNT_CHANNELS + NUM_PLAYERS;
    static constexpr int MAX_GAME_HORIZON = NUM_CARDS * NUM_PLAYERS + NUM_RANKS;

    // Canonical token layout
    static constexpr int PAD_TOKEN = nanopokerlib::PAD_TOKEN;
    static constexpr int INIT_TOKEN = nanopokerlib::INIT_TOKEN;
    static constexpr int PLAYER_OFFSET = INIT_TOKEN + 1;
    static constexpr int ACTION_CLASS_OFFSET = PLAYER_OFFSET + NUM_PLAYERS;
    static constexpr int NUM_ACTION_CLASSES = 8;
    static constexpr int RANK_OFFSET = ACTION_CLASS_OFFSET + NUM_ACTION_CLASSES;
    static constexpr int SEQ_FROM_OFFSET = RANK_OFFSET + NUM_RANKS;
    static constexpr int SEQ_TO_OFFSET = SEQ_FROM_OFFSET + NUM_SEQ_FROM;
    static constexpr int DEPRECATED_SEQ_TO_TOKEN = SEQ_TO_OFFSET;
    static constexpr int KICKER_TYPE_OFFSET = SEQ_TO_OFFSET + NUM_SEQ_TO;
    static constexpr int NUM_KICKER_TYPE_TOKENS = 1 + MAX_SOLO_KICKERS + MAX_PAIR_KICKERS;
    static constexpr int SOLO_KICKER_OFFSET = KICKER_TYPE_OFFSET + NUM_KICKER_TYPE_TOKENS;
    static constexpr int PAIR_KICKER_OFFSET = SOLO_KICKER_OFFSET + NUM_RANKS;
    static constexpr int PASS_TOKEN = PAIR_KICKER_OFFSET + NUM_PAIR_KICKER_RANKS;
    static constexpr int HOLD_TOKEN = PASS_TOKEN + 1;
    static constexpr int NUM_TOKENS = HOLD_TOKEN + 1;

    enum class ActionClass {
        DISCARD_SOLO = 0,
        DISCARD_PAIR,
        DISCARD_TRIO,
        DISCARD_QUAD,
        DISCARD_STRAIGHT,
        DISCARD_PAIR_SISTERS,
        DISCARD_TRIO_CHAIN,
        DISCARD_ROCKET,
    };

    static constexpr int encode_action_class(ActionClass cls) {
        return ACTION_CLASS_OFFSET + static_cast<int>(cls);
    }

    static constexpr int encode_no_kicker() {
        return KICKER_TYPE_OFFSET;
    }
};

using DefaultDouDiZhuConstants = DouDiZhuConstants<DouDiZhuConfig>;

} // namespace nanopokerlib::doudizhu
