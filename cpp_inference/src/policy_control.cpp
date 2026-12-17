#include "policy_control.hpp"
#include "doudizhu_tokens_const.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ddz {

namespace {

using AC = ddz::tok::ActionClass;

constexpr int kCSolo      = ddz::tok::encode_action_class(AC::DISCARD_SOLO);
constexpr int kCPair      = ddz::tok::encode_action_class(AC::DISCARD_PAIR);
constexpr int kCTrio      = ddz::tok::encode_action_class(AC::DISCARD_TRIO);
constexpr int kCQuad      = ddz::tok::encode_action_class(AC::DISCARD_QUAD);
constexpr int kCStraight  = ddz::tok::encode_action_class(AC::DISCARD_STRAIGHT);
constexpr int kCSisters   = ddz::tok::encode_action_class(AC::DISCARD_PAIR_SISTERS);
constexpr int kCTrioChain = ddz::tok::encode_action_class(AC::DISCARD_TRIO_CHAIN);
constexpr int kCRocket    = ddz::tok::encode_action_class(AC::DISCARD_ROCKET);
constexpr int kTPass      = ddz::tok::PASS_TOKEN;
constexpr int kTNoKicker  = ddz::tok::encode_no_kicker();

int32_t decode_seq_from_safe(int32_t tid) {
    if (tid >= ddz::tok::SEQ_FROM_OFFSET && tid < ddz::tok::SEQ_FROM_OFFSET + ddz::tok::NUM_SEQ_FROM) {
        return tid - ddz::tok::SEQ_FROM_OFFSET;
    }
    return 0;
}

int32_t decode_seq_to_safe(int32_t tid) {
    if (tid >= ddz::tok::SEQ_TO_OFFSET && tid < ddz::tok::SEQ_TO_OFFSET + ddz::tok::NUM_SEQ_TO) {
        return tid - ddz::tok::SEQ_TO_OFFSET;
    }
    return 0;
}

bool infer_is_commit(const int32_t tok5[5], const uint8_t* is_commit_arr, int32_t idx) {
    if (is_commit_arr != nullptr) {
        return is_commit_arr[idx] != 0;
    }
    const int c = tok5[1];
    if (c == kTPass || c == kCSolo || c == kCPair || c == kCRocket || c == kCStraight || c == kCSisters) {
        return true;
    }
    if (c == kCTrio || c == kCQuad) {
        return tok5[3] == kTNoKicker;
    }
    if (c == kCTrioChain) {
        return tok5[4] == kTNoKicker;
    }
    return false;
}

int32_t commit_cards_played(const int32_t tok5[5], bool is_commit) {
    if (!is_commit) return 0;
    const int c = tok5[1];
    if (c == kCSolo) return 1;
    if (c == kCPair || c == kCRocket) return 2;
    if (c == kCTrio && tok5[3] == kTNoKicker) return 3;
    if (c == kCQuad && tok5[3] == kTNoKicker) return 4;
    const int run_len = std::max(decode_seq_to_safe(tok5[3]) - decode_seq_from_safe(tok5[2]) + 1, 0);
    if (c == kCStraight) return run_len;
    if (c == kCSisters) return 2 * run_len;
    if (c == kCTrioChain) return 3 * run_len;
    return 0;
}

bool is_bomb_action(const int32_t tok5[5], bool is_commit) {
    if (!is_commit) return false;
    return (tok5[1] == kCRocket) || (tok5[1] == kCQuad && tok5[3] == kTNoKicker);
}

bool is_pass_action(const int32_t tok5[5]) {
    return tok5[1] == kTPass;
}

float persona_bomb_delta(int persona) {
    if (persona == 1) return 0.35f;  /* aggressive */
    if (persona == 2) return -0.35f; /* conservative */
    return 0.0f;
}

float persona_pass_delta(int persona) {
    if (persona == 1) return -0.20f; /* aggressive */
    if (persona == 2) return 0.20f;  /* conservative */
    return 0.0f;
}

} // namespace

PolicySelectResult select_controlled_action(
    const float*            raw_probs,
    const float*            avail_weights,
    const int32_t*          avail_tokens,
    const uint8_t*          avail_is_commit,
    int32_t                 num_actions,
    const float*            acting_channels,
    int32_t                 num_channels,
    int32_t                 player_id,
    const PolicyControlCfg& cfg,
    std::mt19937_64&        rng
) {
    PolicySelectResult res;
    res.adjusted_probs.assign(static_cast<size_t>(num_actions), 0.0f);
    if (num_actions <= 0) return res;

    // 1. Normalize over legal actions
    std::vector<double> p(static_cast<size_t>(num_actions), 0.0);
    std::vector<uint8_t> legal(static_cast<size_t>(num_actions), 0);
    double sum_p = 0.0;
    int32_t n_legal = 0;
    for (int32_t a = 0; a < num_actions; ++a) {
        if (avail_weights[a] > 0.0f) {
            legal[a] = 1;
            ++n_legal;
            const double v = std::max(0.0, static_cast<double>(raw_probs[a]));
            p[a] = v;
            sum_p += v;
        }
    }
    if (n_legal == 0) return res;
    if (sum_p > 1e-12) {
        for (int32_t a = 0; a < num_actions; ++a) p[a] /= sum_p;
    } else {
        for (int32_t a = 0; a < num_actions; ++a) {
            if (legal[a]) p[a] = 1.0 / static_cast<double>(n_legal);
        }
    }

    // Count self remaining hand cards from channels [0..53]
    int32_t self_cards = 0;
    if (acting_channels != nullptr && num_channels >= 54) {
        for (int i = 0; i < 54; ++i) {
            if (acting_channels[i] > 0.5f) ++self_cards;
        }
    }

    // 2. Step 1: 1-ply One-Move-Win hard guard
    bool has_win = false;
    if (cfg.force_one_move_win && self_cards > 0) {
        std::vector<uint8_t> win_mask(static_cast<size_t>(num_actions), 0);
        int32_t n_win = 0;
        double sum_win = 0.0;
        for (int32_t a = 0; a < num_actions; ++a) {
            if (!legal[a]) continue;
            const int32_t* t5 = avail_tokens + static_cast<size_t>(a) * 5;
            const bool comm = infer_is_commit(t5, avail_is_commit, a);
            const int32_t played = commit_cards_played(t5, comm);
            if (played > 0 && played == self_cards) {
                win_mask[a] = 1;
                ++n_win;
                sum_win += p[a];
            }
        }
        if (n_win > 0) {
            has_win = true;
            res.used_omw_guard = true;
            for (int32_t a = 0; a < num_actions; ++a) {
                if (win_mask[a]) {
                    p[a] = (sum_win > 1e-12) ? (p[a] / sum_win) : (1.0 / static_cast<double>(n_win));
                } else {
                    p[a] = 0.0;
                }
            }
        }
    }

    // 3. Step 2: Safe persona bias + teammate-finish PASS bias on non-winning rows
    const float bomb_delta = persona_bomb_delta(cfg.persona);
    const float pass_delta = persona_pass_delta(cfg.persona);
    const float tm_bias    = cfg.teammate_finish_pass_bias;
    if (!has_win && player_id >= 0 && (bomb_delta != 0.0f || pass_delta != 0.0f || tm_bias > 0.0f)) {
        double p_max = 0.0;
        for (int32_t a = 0; a < num_actions; ++a) {
            if (legal[a] && p[a] > p_max) p_max = p[a];
        }
        const double safe_thresh = static_cast<double>(cfg.persona_max_prob_drop_ratio) * p_max;

        bool tm_near_win = false;
        if (tm_bias > 0.0f && player_id > 0 && acting_channels != nullptr && num_channels >= 270) {
            const int tm_pid = (player_id == 1) ? 2 : 1;
            int32_t disc = 0;
            const int base = 108 + tm_pid * 54;
            for (int i = 0; i < 54; ++i) {
                if (acting_channels[base + i] > 0.5f) ++disc;
            }
            const int32_t tm_rem = std::max<int32_t>(17 - disc, 0);
            tm_near_win = (tm_rem > 0 && tm_rem <= 2);
        }

        std::vector<double> delta(static_cast<size_t>(num_actions), 0.0);
        bool any_delta = false;
        for (int32_t a = 0; a < num_actions; ++a) {
            if (!legal[a] || p[a] < safe_thresh) continue;
            const int32_t* t5 = avail_tokens + static_cast<size_t>(a) * 5;
            const bool comm = infer_is_commit(t5, avail_is_commit, a);
            if (bomb_delta != 0.0f && is_bomb_action(t5, comm)) {
                delta[a] += static_cast<double>(bomb_delta);
                any_delta = true;
            }
            if (pass_delta != 0.0f && is_pass_action(t5)) {
                delta[a] += static_cast<double>(pass_delta);
                any_delta = true;
            }
            if (tm_near_win && is_pass_action(t5)) {
                delta[a] += static_cast<double>(tm_bias);
                any_delta = true;
            }
        }
        if (any_delta) {
            double max_lp = -1e30;
            std::vector<double> lp(static_cast<size_t>(num_actions), -1e30);
            for (int32_t a = 0; a < num_actions; ++a) {
                if (!legal[a]) continue;
                lp[a] = std::log(std::max(p[a], 1e-12)) + delta[a];
                if (lp[a] > max_lp) max_lp = lp[a];
            }
            double s = 0.0;
            for (int32_t a = 0; a < num_actions; ++a) {
                if (legal[a]) {
                    p[a] = std::exp(lp[a] - max_lp);
                    s += p[a];
                }
            }
            if (s > 1e-12) {
                for (int32_t a = 0; a < num_actions; ++a) p[a] /= s;
            }
        }
    }

    for (int32_t a = 0; a < num_actions; ++a) {
        res.adjusted_probs[a] = static_cast<float>(p[a]);
    }

    // Argmax helper
    int32_t argmax_idx = 0;
    double argmax_p = -1.0;
    for (int32_t a = 0; a < num_actions; ++a) {
        if (legal[a] && p[a] > argmax_p) {
            argmax_p = p[a];
            argmax_idx = a;
        }
    }

    // 4. Selection (greedy / endgame_greedy / bounded_regret / softmax)
    const bool force_greedy =
        has_win
        || cfg.sampling_mode == "greedy"
        || (cfg.endgame_greedy_self_cards > 0 && self_cards > 0 && self_cards <= cfg.endgame_greedy_self_cards);

    if (force_greedy) {
        res.chosen_idx  = argmax_idx;
        res.chosen_prob = static_cast<float>(p[argmax_idx]);
        return res;
    }

    float eff_ratio = cfg.min_prob_ratio;
    float eff_temp  = cfg.action_temp;
    if (player_id == 0) {
        if (cfg.has_ll_min_prob_ratio) eff_ratio = cfg.ll_min_prob_ratio;
        if (cfg.has_ll_action_temp)    eff_temp  = cfg.ll_action_temp;
    } else if (player_id > 0) {
        if (cfg.has_pe_min_prob_ratio) eff_ratio = cfg.pe_min_prob_ratio;
        if (cfg.has_pe_action_temp)    eff_temp  = cfg.pe_action_temp;
    }

    std::vector<int32_t> cands;
    cands.reserve(static_cast<size_t>(n_legal));
    for (int32_t a = 0; a < num_actions; ++a) {
        if (!legal[a]) continue;
        if (cfg.no_random_bomb_in_sampling && a != argmax_idx) {
            const int32_t* t5 = avail_tokens + static_cast<size_t>(a) * 5;
            if (is_bomb_action(t5, infer_is_commit(t5, avail_is_commit, a))) continue;
        }
        if (cfg.sampling_mode == "bounded_regret") {
            if (p[a] < static_cast<double>(eff_ratio) * argmax_p) continue;
        }
        cands.push_back(a);
    }

    if (cands.empty()) {
        res.chosen_idx  = argmax_idx;
        res.chosen_prob = static_cast<float>(p[argmax_idx]);
        return res;
    }

    if (cfg.sampling_mode == "bounded_regret" && static_cast<int>(cands.size()) > cfg.top_k) {
        std::sort(cands.begin(), cands.end(), [&](int32_t i, int32_t j) { return p[i] > p[j]; });
        cands.resize(static_cast<size_t>(cfg.top_k));
    }

    const double inv_t = 1.0 / std::max(static_cast<double>(eff_temp), 1e-6);
    std::vector<double> w(cands.size(), 0.0);
    double max_s = -1e30;
    for (size_t i = 0; i < cands.size(); ++i) {
        w[i] = std::log(std::max(p[cands[i]], 1e-12)) * inv_t;
        if (w[i] > max_s) max_s = w[i];
    }
    double sum_w = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        w[i] = std::exp(w[i] - max_s);
        sum_w += w[i];
    }
    std::uniform_real_distribution<double> uni(0.0, sum_w);
    double r = uni(rng);
    int32_t picked = cands.back();
    for (size_t i = 0; i < cands.size(); ++i) {
        r -= w[i];
        if (r <= 0.0) {
            picked = cands[i];
            break;
        }
    }

    res.chosen_idx  = picked;
    res.chosen_prob = static_cast<float>(p[picked]);
    return res;
}

} // namespace ddz
