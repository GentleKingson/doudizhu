#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#include "games/doudizhu/doudizhu_endpoint.hpp"

#ifdef NANOPOKERLIB_IMPLEMENTATION
namespace nanopokerlib::doudizhu {

namespace endgame_detail {

inline std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

template<typename Game>
struct ZobristTable {
    std::array<std::array<std::array<std::uint64_t, 5>, Game::NUM_RANKS>, 3> hand{};
    std::array<std::uint64_t, 3> player{};
    std::array<std::uint64_t, 3> leader{};
    std::array<std::uint64_t, 16> active_type{};
    std::array<std::uint64_t, Game::NUM_RANKS + 2> active_rank{};
    std::array<std::uint64_t, 16> active_len{};
    std::array<std::uint64_t, 4> passes{};
    std::array<std::uint64_t, 16> bombs{};

    ZobristTable() {
        std::uint64_t seed = 0x20261204CAFEBABEULL;
        for (int p = 0; p < 3; ++p) {
            player[static_cast<size_t>(p)] = splitmix64(seed);
            leader[static_cast<size_t>(p)] = splitmix64(seed);
            for (int r = 0; r < Game::NUM_RANKS; ++r) {
                for (int c = 0; c < 5; ++c) {
                    hand[static_cast<size_t>(p)][static_cast<size_t>(r)][static_cast<size_t>(c)] = splitmix64(seed);
                }
            }
        }
        for (auto& v : active_type) v = splitmix64(seed);
        for (auto& v : active_rank) v = splitmix64(seed);
        for (auto& v : active_len) v = splitmix64(seed);
        for (auto& v : passes) v = splitmix64(seed);
        for (auto& v : bombs) v = splitmix64(seed);
    }

    static const ZobristTable& instance() {
        static const ZobristTable table;
        return table;
    }
};

template<typename Game>
struct FastState {
    std::array<std::array<std::uint8_t, Game::NUM_RANKS>, 3> hand{};
    std::array<std::uint8_t, 3> rem{};
    std::uint8_t player{0};
    std::uint8_t leader{0};
    std::uint8_t active_type{0}; // Combo::Type cast to uint8_t (0 == PASS / free lead)
    std::int8_t active_rank{-1};
    std::uint8_t active_len{0};
    std::uint8_t passes{0};
    std::uint8_t bombs{0};
};

template<typename Game>
struct FastMove {
    std::uint8_t type{0};
    std::int8_t main_rank{-1};
    std::uint8_t length{0};
    std::uint8_t num_cards{0};
    std::uint8_t num_groups{0};
    std::int16_t order_score{0};
    std::array<std::uint8_t, Game::NUM_RANKS> rank{};
    std::array<std::uint8_t, Game::NUM_RANKS> qty{};

    inline void add_group(int r, int q) {
        rank[static_cast<size_t>(num_groups)] = static_cast<std::uint8_t>(r);
        qty[static_cast<size_t>(num_groups)] = static_cast<std::uint8_t>(q);
        num_groups += 1;
        num_cards = static_cast<std::uint8_t>(num_cards + q);
    }
    inline std::uint32_t signature() const {
        return (static_cast<std::uint32_t>(type) + 1U)
            | (static_cast<std::uint32_t>(static_cast<int>(main_rank) + 1) << 8)
            | (static_cast<std::uint32_t>(length) << 16)
            | (static_cast<std::uint32_t>(num_cards) << 24);
    }
};

struct TTEntry {
    std::uint64_t key{0};
    float value{0.f};
    std::uint32_t best_sig{0};
    std::uint8_t flag{0}; // 0=empty, 1=EXACT, 2=LOWER, 3=UPPER
};

template<typename Game>
inline double landlord_terminal_utility(int winner_player, int bombs, double w) {
    const double mult = std::ldexp(1.0, std::min(bombs, 14));
    const double mag = 2.0 * ((1.0 - w) * mult + w);
    return (winner_player == 0) ? mag : -mag;
}

template<typename Game>
inline int count_remaining_possible_bombs(const FastState<Game>& st) {
    int cnt = 0;
    for (int p = 0; p < 3; ++p) {
        if (st.rem[static_cast<size_t>(p)] < 2) continue;
        const auto& h = st.hand[static_cast<size_t>(p)];
        if (h[static_cast<size_t>(Game::BLACK_JOKER_RANK)] > 0 && h[static_cast<size_t>(Game::RED_JOKER_RANK)] > 0) {
            cnt += 1;
        }
        if (st.rem[static_cast<size_t>(p)] < 4) continue;
        for (int r = 0; r < Game::NORMAL_RANKS; ++r) {
            if (h[static_cast<size_t>(r)] >= 4) cnt += 1;
        }
    }
    return cnt;
}

template<typename Game>
inline std::uint64_t hash_state(const FastState<Game>& st, bool include_bombs) {
    const auto& z = ZobristTable<Game>::instance();
    std::uint64_t h = z.player[st.player] ^ z.leader[st.leader] ^ z.passes[st.passes & 3U];
    h ^= z.active_type[st.active_type & 15U];
    h ^= z.active_rank[static_cast<size_t>(st.active_rank + 1)];
    h ^= z.active_len[st.active_len & 15U];
    if (include_bombs) {
        h ^= z.bombs[std::min<int>(st.bombs, 15)];
    }
    for (int p = 0; p < 3; ++p) {
        for (int r = 0; r < Game::NUM_RANKS; ++r) {
            const std::uint8_t c = st.hand[static_cast<size_t>(p)][static_cast<size_t>(r)];
            if (c > 0) {
                h ^= z.hand[static_cast<size_t>(p)][static_cast<size_t>(r)][c];
            }
        }
    }
    return h ? h : 1ULL;
}

template<typename Game>
void gen_single_kickers(
    const std::array<std::uint8_t, Game::NUM_RANKS>& avail,
    int need,
    int start_rank,
    FastMove<Game>& base,
    std::vector<FastMove<Game>>& out
) {
    if (need == 0) {
        out.push_back(base);
        return;
    }
    for (int r = start_rank; r < Game::NUM_RANKS; ++r) {
        const int c = avail[static_cast<size_t>(r)];
        if (c <= 0) continue;
        const int max_take = std::min(c, need);
        for (int take = 1; take <= max_take; ++take) {
            const std::uint8_t prev_groups = base.num_groups;
            const std::uint8_t prev_cards = base.num_cards;
            base.add_group(r, take);
            gen_single_kickers<Game>(avail, need - take, r + 1, base, out);
            base.num_groups = prev_groups;
            base.num_cards = prev_cards;
        }
    }
}

template<typename Game>
void gen_distinct_pair_kickers(
    const std::array<std::uint8_t, Game::NUM_RANKS>& avail,
    int need,
    int start_rank,
    FastMove<Game>& base,
    std::vector<FastMove<Game>>& out
) {
    if (need == 0) {
        out.push_back(base);
        return;
    }
    for (int r = start_rank; r < Game::NUM_RANKS; ++r) {
        if (avail[static_cast<size_t>(r)] < 2) continue;
        const std::uint8_t prev_groups = base.num_groups;
        const std::uint8_t prev_cards = base.num_cards;
        base.add_group(r, 2);
        gen_distinct_pair_kickers<Game>(avail, need - 1, r + 1, base, out);
        base.num_groups = prev_groups;
        base.num_cards = prev_cards;
    }
}

template<typename Game>
void generate_legal_moves(const FastState<Game>& st, std::vector<FastMove<Game>>& moves) {
    using CT = typename Game::Combo::Type;
    moves.clear();
    const auto& h = st.hand[st.player];
    const int rem = static_cast<int>(st.rem[st.player]);
    const bool must_beat = (st.active_type != static_cast<std::uint8_t>(CT::PASS));
    const CT atype = static_cast<CT>(st.active_type);
    const int arank = static_cast<int>(st.active_rank);
    const int alen = static_cast<int>(st.active_len);

    if (must_beat) {
        FastMove<Game> pass;
        pass.type = static_cast<std::uint8_t>(CT::PASS);
        pass.main_rank = -1;
        pass.length = 0;
        moves.push_back(pass);
    }

    auto want_type = [&](CT t) -> bool {
        if (!must_beat) return true;
        return atype == t;
    };

    // Rocket beats anything (cannot beat another rocket)
    if ((!must_beat || atype != CT::ROCKET) &&
        h[static_cast<size_t>(Game::BLACK_JOKER_RANK)] > 0 &&
        h[static_cast<size_t>(Game::RED_JOKER_RANK)] > 0) {
        FastMove<Game> m;
        m.type = static_cast<std::uint8_t>(CT::ROCKET);
        m.main_rank = static_cast<std::int8_t>(Game::RED_JOKER_RANK);
        m.length = 1;
        m.add_group(Game::BLACK_JOKER_RANK, 1);
        m.add_group(Game::RED_JOKER_RANK, 1);
        moves.push_back(m);
    }

    // Bombs beat non-bomb/non-rocket or lower bomb
    if (!must_beat || atype != CT::ROCKET) {
        const int min_bomb_r = (must_beat && atype == CT::BOMB) ? (arank + 1) : 0;
        for (int r = min_bomb_r; r < Game::NORMAL_RANKS; ++r) {
            if (h[static_cast<size_t>(r)] >= 4) {
                FastMove<Game> m;
                m.type = static_cast<std::uint8_t>(CT::BOMB);
                m.main_rank = static_cast<std::int8_t>(r);
                m.length = 1;
                m.add_group(r, 4);
                moves.push_back(m);
            }
        }
    }

    if (must_beat && (atype == CT::ROCKET || atype == CT::BOMB)) {
        // Only rocket/higher bomb/pass can beat bomb/rocket; already generated.
    } else {
        // Singles
        if (want_type(CT::SINGLE)) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int r = r0; r < Game::NUM_RANKS; ++r) {
                if (h[static_cast<size_t>(r)] >= 1) {
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::SINGLE);
                    m.main_rank = static_cast<std::int8_t>(r);
                    m.length = 1;
                    m.add_group(r, 1);
                    moves.push_back(m);
                }
            }
        }

        // Pairs
        if (want_type(CT::PAIR) && rem >= 2) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int r = r0; r < Game::NORMAL_RANKS; ++r) {
                if (h[static_cast<size_t>(r)] >= 2) {
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::PAIR);
                    m.main_rank = static_cast<std::int8_t>(r);
                    m.length = 1;
                    m.add_group(r, 2);
                    moves.push_back(m);
                }
            }
        }

        // Triples
        if (want_type(CT::TRIPLE) && rem >= 3) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int r = r0; r < Game::NORMAL_RANKS; ++r) {
                if (h[static_cast<size_t>(r)] >= 3) {
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::TRIPLE);
                    m.main_rank = static_cast<std::int8_t>(r);
                    m.length = 1;
                    m.add_group(r, 3);
                    moves.push_back(m);
                }
            }
        }

        // Triple + Single
        if (want_type(CT::TRIPLE_SINGLE) && rem >= 4) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int tr = r0; tr < Game::NORMAL_RANKS; ++tr) {
                if (h[static_cast<size_t>(tr)] < 3) continue;
                for (int s = 0; s < Game::NUM_RANKS; ++s) {
                    if (s == tr || h[static_cast<size_t>(s)] < 1) continue;
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::TRIPLE_SINGLE);
                    m.main_rank = static_cast<std::int8_t>(tr);
                    m.length = 1;
                    m.add_group(tr, 3);
                    m.add_group(s, 1);
                    moves.push_back(m);
                }
            }
        }

        // Triple + Pair
        if (want_type(CT::TRIPLE_PAIR) && rem >= 5) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int tr = r0; tr < Game::NORMAL_RANKS; ++tr) {
                if (h[static_cast<size_t>(tr)] < 3) continue;
                for (int s = 0; s < Game::NORMAL_RANKS; ++s) {
                    if (s == tr || h[static_cast<size_t>(s)] < 2) continue;
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::TRIPLE_PAIR);
                    m.main_rank = static_cast<std::int8_t>(tr);
                    m.length = 1;
                    m.add_group(tr, 3);
                    m.add_group(s, 2);
                    moves.push_back(m);
                }
            }
        }

        // Straight (singles run >= 5)
        if (want_type(CT::STRAIGHT) && rem >= 5) {
            const int min_l = must_beat ? alen : 5;
            const int max_l = must_beat ? alen : std::min(rem, Game::SEQ_MAX_RANK + 1);
            for (int len = min_l; len <= max_l; ++len) {
                int s0 = must_beat ? std::max(0, arank - len + 2) : 0;
                for (int s = s0; s + len - 1 <= Game::SEQ_MAX_RANK; ++s) {
                    bool ok = true;
                    for (int r = s; r < s + len; ++r) {
                        if (h[static_cast<size_t>(r)] < 1) { ok = false; break; }
                    }
                    if (!ok) continue;
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::STRAIGHT);
                    m.main_rank = static_cast<std::int8_t>(s + len - 1);
                    m.length = static_cast<std::uint8_t>(len);
                    for (int r = s; r < s + len; ++r) m.add_group(r, 1);
                    moves.push_back(m);
                }
            }
        }

        // Straight Pair (pairs run >= 3)
        if (want_type(CT::STRAIGHT_PAIR) && rem >= 6) {
            const int min_l = must_beat ? alen : 3;
            const int max_l = must_beat ? alen : std::min(rem / 2, Game::SEQ_MAX_RANK + 1);
            for (int len = min_l; len <= max_l; ++len) {
                int s0 = must_beat ? std::max(0, arank - len + 2) : 0;
                for (int s = s0; s + len - 1 <= Game::SEQ_MAX_RANK; ++s) {
                    bool ok = true;
                    for (int r = s; r < s + len; ++r) {
                        if (h[static_cast<size_t>(r)] < 2) { ok = false; break; }
                    }
                    if (!ok) continue;
                    FastMove<Game> m;
                    m.type = static_cast<std::uint8_t>(CT::STRAIGHT_PAIR);
                    m.main_rank = static_cast<std::int8_t>(s + len - 1);
                    m.length = static_cast<std::uint8_t>(len);
                    for (int r = s; r < s + len; ++r) m.add_group(r, 2);
                    moves.push_back(m);
                }
            }
        }

        // Straight Triple / Plane Single / Plane Pair
        const bool want_st = want_type(CT::STRAIGHT_TRIPLE) && rem >= 6;
        const bool want_ps = want_type(CT::PLANE_SINGLE) && rem >= 8;
        const bool want_pp = want_type(CT::PLANE_PAIR) && rem >= 10;
        if (want_st || want_ps || want_pp) {
            const int min_l = must_beat ? alen : 2;
            const int max_l = must_beat ? alen : std::min<int>(Game::MAX_SOLO_KICKERS, rem / 3);
            for (int len = min_l; len <= max_l; ++len) {
                int s0 = must_beat ? std::max(0, arank - len + 2) : 0;
                for (int s = s0; s + len - 1 <= Game::SEQ_MAX_RANK; ++s) {
                    bool ok = true;
                    for (int r = s; r < s + len; ++r) {
                        if (h[static_cast<size_t>(r)] < 3) { ok = false; break; }
                    }
                    if (!ok) continue;
                    if (want_st) {
                        FastMove<Game> m;
                        m.type = static_cast<std::uint8_t>(CT::STRAIGHT_TRIPLE);
                        m.main_rank = static_cast<std::int8_t>(s + len - 1);
                        m.length = static_cast<std::uint8_t>(len);
                        for (int r = s; r < s + len; ++r) m.add_group(r, 3);
                        moves.push_back(m);
                    }
                    if (want_ps && rem >= 4 * len) {
                        auto avail = h;
                        for (int r = s; r < s + len; ++r) avail[static_cast<size_t>(r)] = 0;
                        FastMove<Game> base;
                        base.type = static_cast<std::uint8_t>(CT::PLANE_SINGLE);
                        base.main_rank = static_cast<std::int8_t>(s + len - 1);
                        base.length = static_cast<std::uint8_t>(len);
                        for (int r = s; r < s + len; ++r) base.add_group(r, 3);
                        gen_single_kickers<Game>(avail, len, 0, base, moves);
                    }
                    if (want_pp && rem >= 5 * len) {
                        auto avail = h;
                        for (int r = s; r < s + len; ++r) avail[static_cast<size_t>(r)] = 0;
                        FastMove<Game> base;
                        base.type = static_cast<std::uint8_t>(CT::PLANE_PAIR);
                        base.main_rank = static_cast<std::int8_t>(s + len - 1);
                        base.length = static_cast<std::uint8_t>(len);
                        for (int r = s; r < s + len; ++r) base.add_group(r, 3);
                        gen_distinct_pair_kickers<Game>(avail, len, 0, base, moves);
                    }
                }
            }
        }

        // Four + Two Singles
        if (want_type(CT::FOUR_TWO_SINGLE) && rem >= 6) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int r = r0; r < Game::NORMAL_RANKS; ++r) {
                if (h[static_cast<size_t>(r)] < 4) continue;
                auto avail = h;
                avail[static_cast<size_t>(r)] = 0;
                FastMove<Game> base;
                base.type = static_cast<std::uint8_t>(CT::FOUR_TWO_SINGLE);
                base.main_rank = static_cast<std::int8_t>(r);
                base.length = 1;
                base.add_group(r, 4);
                gen_single_kickers<Game>(avail, 2, 0, base, moves);
            }
        }

        // Four + Two Pairs
        if (want_type(CT::FOUR_TWO_PAIR) && rem >= 8) {
            const int r0 = must_beat ? (arank + 1) : 0;
            for (int r = r0; r < Game::NORMAL_RANKS; ++r) {
                if (h[static_cast<size_t>(r)] < 4) continue;
                auto avail = h;
                avail[static_cast<size_t>(r)] = 0;
                FastMove<Game> base;
                base.type = static_cast<std::uint8_t>(CT::FOUR_TWO_PAIR);
                base.main_rank = static_cast<std::int8_t>(r);
                base.length = 1;
                base.add_group(r, 4);
                gen_distinct_pair_kickers<Game>(avail, 2, 0, base, moves);
            }
        }
    }

    // Score moves for alpha-beta ordering
    const bool teammate_leading = must_beat && (st.player > 0) && (st.leader > 0);
    const int opp_min_rem = (st.player == 0)
        ? static_cast<int>(std::min(st.rem[1], st.rem[2]))
        : static_cast<int>(st.rem[0]);
    const bool opp_danger = (opp_min_rem <= 2);

    for (auto& m : moves) {
        const CT mt = static_cast<CT>(m.type);
        const bool is_bomb = (mt == CT::BOMB || mt == CT::ROCKET);
        if (m.num_cards == rem && rem > 0) {
            m.order_score = is_bomb ? 20000 : 15000;
        } else if (mt == CT::PASS) {
            m.order_score = teammate_leading ? 500 : 15;
        } else if (is_bomb) {
            m.order_score = opp_danger ? static_cast<std::int16_t>(300 - m.main_rank)
                                       : static_cast<std::int16_t>(-100 - m.main_rank);
        } else if (!must_beat) {
            if (opp_min_rem == 1 && mt == CT::SINGLE) {
                m.order_score = static_cast<std::int16_t>(-200 + 12 * m.main_rank);
            } else {
                const int high_pen = (mt == CT::SINGLE && m.main_rank >= Game::NORMAL_RANKS - 1) ? 80 : 0;
                m.order_score = static_cast<std::int16_t>(120 * m.num_cards - 3 * m.main_rank - high_pen);
            }
        } else if (opp_danger && !teammate_leading) {
            m.order_score = static_cast<std::int16_t>(350 + 4 * m.main_rank);
        } else {
            m.order_score = static_cast<std::int16_t>(200 - 4 * m.main_rank);
        }
    }
    std::sort(moves.begin(), moves.end(), [](const FastMove<Game>& a, const FastMove<Game>& b) {
        return a.order_score > b.order_score;
    });
}

template<typename Game>
inline FastState<Game> apply_fast_move(const FastState<Game>& st, const FastMove<Game>& m) {
    using CT = typename Game::Combo::Type;
    FastState<Game> nxt = st;
    const CT mt = static_cast<CT>(m.type);
    if (mt == CT::PASS) {
        nxt.passes = static_cast<std::uint8_t>(st.passes + 1);
        if (nxt.passes >= 2) {
            nxt.active_type = static_cast<std::uint8_t>(CT::PASS);
            nxt.active_rank = -1;
            nxt.active_len = 0;
            nxt.passes = 0;
            nxt.player = nxt.leader;
        } else {
            nxt.player = static_cast<std::uint8_t>((st.player + 1) % 3);
        }
        return nxt;
    }

    for (std::uint8_t i = 0; i < m.num_groups; ++i) {
        nxt.hand[st.player][m.rank[i]] = static_cast<std::uint8_t>(nxt.hand[st.player][m.rank[i]] - m.qty[i]);
    }
    nxt.rem[st.player] = static_cast<std::uint8_t>(st.rem[st.player] - m.num_cards);
    nxt.active_type = m.type;
    nxt.active_rank = m.main_rank;
    nxt.active_len = m.length;
    nxt.leader = st.player;
    nxt.passes = 0;
    if (mt == CT::BOMB || mt == CT::ROCKET) {
        nxt.bombs = static_cast<std::uint8_t>(st.bombs + 1);
    }
    nxt.player = static_cast<std::uint8_t>((st.player + 1) % 3);
    return nxt;
}

template<typename Game>
class EndgameAlphaBeta {
public:
    static constexpr size_t TT_SIZE = 1U << 19; // 524,288 entries (~8 MB)
    static constexpr size_t TT_MASK = TT_SIZE - 1U;

    explicit EndgameAlphaBeta(double win_reward_weight, std::int64_t max_nodes, int max_depth)
        : w_(win_reward_weight),
          include_bombs_in_hash_(win_reward_weight < 1.0 - 1e-9),
          max_nodes_(max_nodes),
          max_depth_(max_depth),
          tt_(TT_SIZE),
          move_bufs_(static_cast<size_t>(std::max(max_depth + 4, 8))),
          killers_(static_cast<size_t>(std::max(max_depth + 4, 8)), {0U, 0U}) {}

    void reset_budget() {
        nodes_ = 0;
        aborted_ = false;
        for (auto& kp : killers_) {
            kp[0] = 0U;
            kp[1] = 0U;
        }
    }

    double search_from(const FastState<Game>& st, double alpha, double beta, int depth) {
        if (aborted_) return 0.0;
        nodes_ += 1;
        if (nodes_ > max_nodes_) {
            aborted_ = true;
            return 0.0;
        }
        if (st.rem[0] == 0) return landlord_terminal_utility<Game>(0, st.bombs, w_);
        if (st.rem[1] == 0) return landlord_terminal_utility<Game>(1, st.bombs, w_);
        if (st.rem[2] == 0) return landlord_terminal_utility<Game>(2, st.bombs, w_);
        if (depth >= max_depth_) {
            aborted_ = true;
            return 0.0;
        }

        const std::uint64_t key = hash_state<Game>(st, include_bombs_in_hash_);
        const TTEntry& entry = tt_[key & TT_MASK];
        const double orig_alpha = alpha;
        const double orig_beta = beta;
        std::uint32_t tt_best_sig = 0U;
        if (entry.key == key && entry.flag != 0) {
            tt_best_sig = entry.best_sig;
            const double tv = static_cast<double>(entry.value);
            if (entry.flag == 1) return tv;
            if (entry.flag == 2) {
                if (tv >= beta) return tv;
                alpha = std::max(alpha, tv);
            } else if (entry.flag == 3) {
                if (tv <= alpha) return tv;
                beta = std::min(beta, tv);
            }
            if (alpha >= beta) return tv;
        }

        const int rem_bombs = include_bombs_in_hash_ ? count_remaining_possible_bombs<Game>(st) : count_remaining_possible_bombs<Game>(st);
        const double v_max = landlord_terminal_utility<Game>(0, static_cast<int>(st.bombs) + (include_bombs_in_hash_ ? rem_bombs : 0), w_);

        // Exact zero-bomb 2-move lead dominance short-circuit:
        // When no bombs/rockets exist anywhere and acting player has free lead, if they hold an unbeatable
        // rank group (> all opponent cards) and their remaining cards are a single rank group (1/2/3 of a kind),
        // neither opponent can ever overtake the first move and they empty their hand on the next turn.
        if (rem_bombs == 0 && st.active_type == 0 && st.rem[st.player] >= 2) {
            const int me = static_cast<int>(st.player);
            int max_opp_rank = -1;
            for (int p = 0; p < 3; ++p) {
                if (p == me) continue;
                const auto& oh = st.hand[static_cast<size_t>(p)];
                for (int r = Game::NUM_RANKS - 1; r >= 0; --r) {
                    if (oh[static_cast<size_t>(r)] > 0) {
                        if (r > max_opp_rank) max_opp_rank = r;
                        break;
                    }
                }
            }
            const auto& mh = st.hand[static_cast<size_t>(me)];
            int distinct_ranks = 0;
            bool has_unbeatable_group = false;
            for (int r = 0; r < Game::NUM_RANKS; ++r) {
                const int c = static_cast<int>(mh[static_cast<size_t>(r)]);
                if (c > 0) {
                    distinct_ranks += 1;
                    if (r > max_opp_rank) {
                        has_unbeatable_group = true;
                    }
                }
            }
            if (distinct_ranks <= 2 && has_unbeatable_group) {
                const double win_val = landlord_terminal_utility<Game>(me, static_cast<int>(st.bombs), w_);
                TTEntry& slot = tt_[key & TT_MASK];
                slot.key = key;
                slot.value = static_cast<float>(win_val);
                slot.best_sig = 0U;
                slot.flag = 1;
                return win_val;
            }
        }

        auto& moves = move_bufs_[static_cast<size_t>(depth)];
        generate_legal_moves<Game>(st, moves);
        const auto& kpair = killers_[static_cast<size_t>(depth)];
        const std::uint32_t k0 = kpair[0];
        const std::uint32_t k1 = kpair[1];
        if (tt_best_sig != 0U || k0 != 0U || k1 != 0U) {
            bool reordered = false;
            for (auto& m : moves) {
                if (m.order_score >= 15000) continue; // Keep 1-ply winning moves first.
                const std::uint32_t sig = m.signature();
                if (tt_best_sig != 0U && sig == tt_best_sig) {
                    m.order_score = 12000;
                    reordered = true;
                } else if (k0 != 0U && sig == k0) {
                    m.order_score = 5000;
                    reordered = true;
                } else if (k1 != 0U && sig == k1) {
                    m.order_score = 4500;
                    reordered = true;
                }
            }
            if (reordered) {
                std::sort(moves.begin(), moves.end(), [](const FastMove<Game>& a, const FastMove<Game>& b) {
                    return a.order_score > b.order_score;
                });
            }
        }

        const bool is_max = (st.player == 0);
        double best = is_max ? -1e18 : 1e18;
        std::uint32_t best_move_sig = moves.empty() ? 0U : moves[0].signature();
        bool exact_saturation = false;
        constexpr double PVS_EPS = 1e-6;

        for (size_t idx = 0; idx < moves.size(); ++idx) {
            const auto& m = moves[idx];
            double val = 0.0;
            if (m.num_cards == st.rem[st.player] && m.num_cards > 0) {
                using CT = typename Game::Combo::Type;
                const bool is_b = (static_cast<CT>(m.type) == CT::BOMB || static_cast<CT>(m.type) == CT::ROCKET);
                val = landlord_terminal_utility<Game>(st.player, static_cast<int>(st.bombs) + (is_b ? 1 : 0), w_);
            } else {
                const FastState<Game> child = apply_fast_move<Game>(st, m);
                if (idx == 0 || (beta - alpha) <= 2.0 * PVS_EPS) {
                    val = search_from(child, alpha, beta, depth + 1);
                } else if (is_max) {
                    val = search_from(child, alpha, alpha + PVS_EPS, depth + 1);
                    if (!aborted_ && val > alpha && val < beta) {
                        val = search_from(child, alpha, beta, depth + 1);
                    }
                } else {
                    val = search_from(child, beta - PVS_EPS, beta, depth + 1);
                    if (!aborted_ && val < beta && val > alpha) {
                        val = search_from(child, alpha, beta, depth + 1);
                    }
                }
                if (aborted_) return 0.0;
            }

            if (is_max) {
                if (val > best) {
                    best = val;
                    best_move_sig = m.signature();
                }
                if (best >= v_max - 1e-9) {
                    exact_saturation = true;
                    break;
                }
                if (best > alpha) alpha = best;
                if (alpha >= beta) {
                    if (m.num_cards != st.rem[st.player]) {
                        const std::uint32_t sig = m.signature();
                        if (killers_[static_cast<size_t>(depth)][0] != sig) {
                            killers_[static_cast<size_t>(depth)][1] = killers_[static_cast<size_t>(depth)][0];
                            killers_[static_cast<size_t>(depth)][0] = sig;
                        }
                    }
                    break;
                }
            } else {
                if (val < best) {
                    best = val;
                    best_move_sig = m.signature();
                }
                if (best <= -v_max + 1e-9) {
                    exact_saturation = true;
                    break;
                }
                if (best < beta) beta = best;
                if (alpha >= beta) {
                    if (m.num_cards != st.rem[st.player]) {
                        const std::uint32_t sig = m.signature();
                        if (killers_[static_cast<size_t>(depth)][0] != sig) {
                            killers_[static_cast<size_t>(depth)][1] = killers_[static_cast<size_t>(depth)][0];
                            killers_[static_cast<size_t>(depth)][0] = sig;
                        }
                    }
                    break;
                }
            }
        }

        if (!aborted_) {
            TTEntry& slot = tt_[key & TT_MASK];
            slot.key = key;
            slot.value = static_cast<float>(best);
            slot.best_sig = best_move_sig;
            if (exact_saturation) {
                slot.flag = 1;
            } else if (best <= orig_alpha) {
                slot.flag = 3; // UPPER
            } else if (best >= orig_beta) {
                slot.flag = 2; // LOWER
            } else {
                slot.flag = 1; // EXACT
            }
        }
        return best;
    }

    std::int64_t nodes() const { return nodes_; }
    bool aborted() const { return aborted_; }

private:
    double w_;
    bool include_bombs_in_hash_;
    std::int64_t max_nodes_;
    int max_depth_;
    std::int64_t nodes_{0};
    bool aborted_{false};
    std::vector<TTEntry> tt_;
    std::vector<std::vector<FastMove<Game>>> move_bufs_;
    std::vector<std::array<std::uint32_t, 2>> killers_;
};

} // namespace endgame_detail

template<typename Config>
typename DouDiZhuGame<Config>::Endpoint::EndgameSolveItem
DouDiZhuGame<Config>::Endpoint::solve_endgame_history(
    const std::string& history_str,
    const std::string& pending_action,
    double win_reward_weight,
    std::int64_t max_nodes,
    int max_depth
) {
    using Game = DouDiZhuGame<Config>;
    using CT = typename Game::Combo::Type;
    using namespace endgame_detail;

    auto [game_obj, _step] = reconstruct_env(history_str, pending_action, 0);
    // Access protected members via Endpoint subclass cast (same layout, Endpoint adds no data members).
    const Endpoint& state = static_cast<const Endpoint&>(game_obj);

    EndgameSolveItem result;
    result.root_player = state.player_;
    if (state.phase_ != Game::Phase::PLAYING || state.player_ < 0 || state.player_ >= Game::NUM_PLAYERS) {
        return result;
    }

    const auto root_actions = state.available_actions();
    result.action_strs = state.get_available_action_strs();
    result.action_values.assign(root_actions.size(), 0.0);

    FastState<Game> base_fast{};
    for (int p = 0; p < 3; ++p) {
        base_fast.rem[static_cast<size_t>(p)] = static_cast<std::uint8_t>(state.cards_remaining_[static_cast<size_t>(p)]);
        for (int r = 0; r < Game::NUM_RANKS; ++r) {
            base_fast.hand[static_cast<size_t>(p)][static_cast<size_t>(r)] =
                static_cast<std::uint8_t>(state.hand_counts_[static_cast<size_t>(p)][static_cast<size_t>(r)]);
        }
    }
    base_fast.player = static_cast<std::uint8_t>(state.player_);
    base_fast.leader = static_cast<std::uint8_t>(state.current_leader_);
    if (state.active_combo_.has_value()) {
        base_fast.active_type = static_cast<std::uint8_t>(state.active_combo_->type);
        base_fast.active_rank = static_cast<std::int8_t>(state.active_combo_->main_rank);
        base_fast.active_len = static_cast<std::uint8_t>(state.active_combo_->length);
    } else {
        base_fast.active_type = static_cast<std::uint8_t>(CT::PASS);
        base_fast.active_rank = -1;
        base_fast.active_len = 0;
    }
    base_fast.passes = static_cast<std::uint8_t>(state.consecutive_passes_);
    base_fast.bombs = static_cast<std::uint8_t>(state.bomb_count_);

    EndgameAlphaBeta<Game> solver(win_reward_weight, max_nodes, max_depth);
    const bool root_is_ll = (state.player_ == 0);
    const int rem_bombs_root = count_remaining_possible_bombs<Game>(base_fast);
    const double root_v_max = landlord_terminal_utility<Game>(0, static_cast<int>(base_fast.bombs) + rem_bombs_root, win_reward_weight);

    bool all_ok = true;
    for (size_t a_idx = 0; a_idx < root_actions.size(); ++a_idx) {
        const auto& target_toks = root_actions[a_idx].tokens;
        double best_ll_val = root_is_ll ? -1e18 : 1e18;
        bool found_seq = false;

        for (const auto& seq : state.current_sequences_) {
            if (state.stage_index_ >= static_cast<int>(seq.steps.size())) continue;
            if (seq.steps[static_cast<size_t>(state.stage_index_)].tokens != target_toks) continue;
            found_seq = true;

            // Apply remaining steps of this complete Sequence onto base_fast
            FastState<Game> child = base_fast;
            for (int k = state.stage_index_; k < static_cast<int>(seq.steps.size()); ++k) {
                for (const auto& [qty, rank] : seq.steps[static_cast<size_t>(k)].apply) {
                    child.hand[state.player_][static_cast<size_t>(rank)] =
                        static_cast<std::uint8_t>(child.hand[state.player_][static_cast<size_t>(rank)] - qty);
                    child.rem[state.player_] = static_cast<std::uint8_t>(child.rem[state.player_] - qty);
                }
            }
            const CT ctype = seq.combo.type;
            if (ctype == CT::PASS) {
                child.passes = static_cast<std::uint8_t>(child.passes + 1);
                if (child.passes >= 2) {
                    child.active_type = static_cast<std::uint8_t>(CT::PASS);
                    child.active_rank = -1;
                    child.active_len = 0;
                    child.passes = 0;
                    child.player = child.leader;
                } else {
                    child.player = static_cast<std::uint8_t>((state.player_ + 1) % 3);
                }
            } else {
                child.active_type = static_cast<std::uint8_t>(ctype);
                child.active_rank = static_cast<std::int8_t>(seq.combo.main_rank);
                child.active_len = static_cast<std::uint8_t>(seq.combo.length);
                child.leader = static_cast<std::uint8_t>(state.player_);
                child.passes = 0;
                if (ctype == CT::BOMB || ctype == CT::ROCKET) {
                    child.bombs = static_cast<std::uint8_t>(child.bombs + 1);
                }
                child.player = static_cast<std::uint8_t>((state.player_ + 1) % 3);
            }

            double ll_val = 0.0;
            if (child.rem[state.player_] == 0) {
                ll_val = landlord_terminal_utility<Game>(state.player_, child.bombs, win_reward_weight);
            } else {
                // Tighten alpha/beta across kicker completions of the SAME root action (100% exact!)
                const double win_alpha = root_is_ll ? std::max(-root_v_max - 1.0, best_ll_val) : (-root_v_max - 1.0);
                const double win_beta = root_is_ll ? (root_v_max + 1.0) : std::min(root_v_max + 1.0, best_ll_val);
                ll_val = solver.search_from(child, win_alpha, win_beta, 0);
                if (solver.aborted()) {
                    all_ok = false;
                    break;
                }
            }

            if (root_is_ll) {
                if (ll_val > best_ll_val) best_ll_val = ll_val;
                if (best_ll_val >= root_v_max - 1e-9) break;
            } else {
                if (ll_val < best_ll_val) best_ll_val = ll_val;
                if (best_ll_val <= -root_v_max + 1e-9) break;
            }
        }
        if (!all_ok) break;
        if (!found_seq) {
            all_ok = false;
            break;
        }
        // Convert Landlord utility to root player's utility: +ll for Landlord, -0.5*ll for Peasant
        result.action_values[a_idx] = root_is_ll ? best_ll_val : (-0.5 * best_ll_val);
    }

    result.solved = all_ok;
    result.nodes = solver.nodes();
    return result;
}

template<typename Config>
std::vector<typename DouDiZhuGame<Config>::Endpoint::EndgameSolveItem>
DouDiZhuGame<Config>::Endpoint::solve_endgame_histories(
    const std::vector<std::string>& history_strs,
    const std::string& pending_action,
    double win_reward_weight,
    std::int64_t max_nodes,
    int max_depth,
    int num_threads
) {
    const size_t n = history_strs.size();
    std::vector<EndgameSolveItem> out(n);
    if (n == 0) return out;

    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n)));
    if (threads == 1) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = solve_endgame_history(history_strs[i], pending_action, win_reward_weight, max_nodes, max_depth);
        }
        return out;
    }

    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                out[i] = solve_endgame_history(history_strs[i], pending_action, win_reward_weight, max_nodes, max_depth);
            }
        });
    }
    for (auto& w : workers) w.join();
    return out;
}

} // namespace nanopokerlib::doudizhu
#endif
