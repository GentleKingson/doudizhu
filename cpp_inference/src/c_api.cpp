#include "ddz_engine.h"

#include "gguf_loader.hpp"
#include "marvel_runner.hpp"
#include "policy_control.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct ddz_engine {
    std::string gguf_dir;
    int32_t default_n_threads = 1;
    int32_t l6_n_threads      = 4;
    // Shared immutable model weights (index 0..4 = L0..L4, 5 = L5 landlord, 6 = L5 peasant)
    std::array<std::shared_ptr<ddz::AgentModel>, 7> agents;

    // Reusable stateless runner pool keyed by (agent_slot, n_threads).
    // Runners calling eval_prefix(populate_cache=false) allocate zero KV-Cache.
    std::mutex stateless_pool_mu;
    std::map<std::pair<int32_t, int32_t>, std::vector<std::unique_ptr<ddz::MarvelRunner>>> stateless_pool;

    std::unique_ptr<ddz::MarvelRunner> acquire_stateless_runner(int32_t agent_slot, int32_t n_threads) {
        const auto key = std::make_pair(agent_slot, n_threads);
        {
            std::lock_guard<std::mutex> lock(stateless_pool_mu);
            auto it = stateless_pool.find(key);
            if (it != stateless_pool.end() && !it->second.empty()) {
                auto r = std::move(it->second.back());
                it->second.pop_back();
                return r;
            }
        }
        return std::make_unique<ddz::MarvelRunner>(agents[static_cast<size_t>(agent_slot)], n_threads);
    }

    void release_stateless_runner(int32_t agent_slot, int32_t n_threads, std::unique_ptr<ddz::MarvelRunner> r) {
        if (!r) return;
        std::lock_guard<std::mutex> lock(stateless_pool_mu);
        stateless_pool[std::make_pair(agent_slot, n_threads)].push_back(std::move(r));
    }
};

struct ddz_session {
    ddz_engine* eng     = nullptr;
    int32_t     tier_id = 0;
    int32_t     n_threads = 1;
    ddz::PolicyControlCfg controls;
    std::mt19937_64 rng{20261217ULL};
    std::unique_ptr<ddz::MarvelRunner> primary;
    std::unique_ptr<ddz::MarvelRunner> peasant; /* non-null for dual-role L5/L6 */
};

namespace {

std::shared_ptr<ddz::AgentModel> load_if_exists(const std::filesystem::path& p) {
    if (!std::filesystem::exists(p)) return nullptr;
    return ddz::AgentModel::load(p.string());
}

} // namespace

extern "C" {

ddz_engine_t* ddz_engine_create_from_dir(const char* gguf_dir, const ddz_engine_opts_t* opts) {
    if (!gguf_dir) return nullptr;
    try {
        auto* eng = new ddz_engine();
        eng->gguf_dir = gguf_dir;
        if (opts) {
            if (opts->default_n_threads > 0) eng->default_n_threads = opts->default_n_threads;
            if (opts->l6_n_threads > 0)      eng->l6_n_threads      = opts->l6_n_threads;
        }
        const std::filesystem::path dir(gguf_dir);
        eng->agents[0] = load_if_exists(dir / "novice.gguf");
        eng->agents[1] = load_if_exists(dir / "beginner.gguf");
        eng->agents[2] = load_if_exists(dir / "casual.gguf");
        eng->agents[3] = load_if_exists(dir / "intermediate.gguf");
        eng->agents[4] = load_if_exists(dir / "expert.gguf");
        eng->agents[5] = load_if_exists(dir / "policy_landlord.gguf");
        eng->agents[6] = load_if_exists(dir / "policy_peasant.gguf");
        return eng;
    } catch (...) {
        return nullptr;
    }
}

void ddz_engine_destroy(ddz_engine_t* eng) {
    delete eng;
}

ddz_session_t* ddz_session_create(ddz_engine_t* eng, int32_t tier_id, const ddz_session_opts_t* opts) {
    if (!eng || tier_id < 0 || tier_id > 6) return nullptr;
    try {
        auto* s = new ddz_session();
        s->eng     = eng;
        s->tier_id = tier_id;
        s->n_threads = (opts && opts->n_threads > 0) ? opts->n_threads : eng->default_n_threads;
        if (opts && opts->rng_seed != 0) s->rng.seed(opts->rng_seed);

        if (tier_id <= 4) {
            auto m = eng->agents[static_cast<size_t>(tier_id)];
            if (!m) { delete s; return nullptr; }
            s->controls = m->default_controls;
            s->primary  = std::make_unique<ddz::MarvelRunner>(m, s->n_threads);
        } else {
            auto m_ll = eng->agents[5];
            auto m_pe = eng->agents[6];
            if (!m_ll) { delete s; return nullptr; }
            s->controls = m_ll->default_controls;
            s->primary  = std::make_unique<ddz::MarvelRunner>(m_ll, s->n_threads);
            if (m_pe) {
                s->peasant = std::make_unique<ddz::MarvelRunner>(m_pe, s->n_threads);
            }
        }
        if (opts) {
            s->controls.persona = opts->persona;
        }
        return s;
    } catch (...) {
        return nullptr;
    }
}

void ddz_session_destroy(ddz_session_t* sess) {
    delete sess;
}

void ddz_session_reset(ddz_session_t* sess) {
    if (!sess) return;
    if (sess->primary) sess->primary->reset();
    if (sess->peasant) sess->peasant->reset();
}

int32_t ddz_session_step_raw(
    ddz_session_t*     sess,
    int32_t            player_id,
    const int32_t*     obs_tokens,
    int32_t            obs_width,
    const float*       obs_channels,
    int32_t            num_channels,
    const int32_t*     avail_tokens,
    const float*       avail_weights,
    int32_t            num_actions,
    float*             out_logits,
    float*             out_probs,
    ddz_move_result_t* out_result
) {
    if (!sess || !obs_tokens) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        ddz::PolicyEvalOutput eval;

        if (sess->peasant) {
            // Dual-role L5/L6: always advance both KV-Caches; only run state_mlp on the active role's runner.
            const int32_t ll_pid = (player_id == 0) ? 0 : -1;
            const int32_t pe_pid = (player_id > 0)  ? player_id : -1;
            auto ev_ll = sess->primary->step_incremental(
                ll_pid, obs_tokens, obs_width, obs_channels, num_channels,
                avail_tokens, avail_weights, num_actions, false
            );
            auto ev_pe = sess->peasant->step_incremental(
                pe_pid, obs_tokens, obs_width, obs_channels, num_channels,
                avail_tokens, avail_weights, num_actions, false
            );
            eval = (player_id == 0) ? std::move(ev_ll) : std::move(ev_pe);
        } else {
            eval = sess->primary->step_incremental(
                player_id, obs_tokens, obs_width, obs_channels, num_channels,
                avail_tokens, avail_weights, num_actions, false
            );
        }

        if (out_logits && !eval.logits.empty()) {
            std::memcpy(out_logits, eval.logits.data(), eval.logits.size() * sizeof(float));
        }

        if (player_id >= 0 && !eval.probs.empty()) {
            const float* act_ch = obs_channels ? (obs_channels + static_cast<size_t>(player_id) * num_channels) : nullptr;
            auto sel = ddz::select_controlled_action(
                eval.probs.data(), avail_weights, avail_tokens, nullptr,
                num_actions, act_ch, num_channels, player_id, sess->controls, sess->rng
            );
            if (out_probs) {
                std::memcpy(out_probs, sel.adjusted_probs.data(), sel.adjusted_probs.size() * sizeof(float));
            }
            if (out_result) {
                const auto t1 = std::chrono::steady_clock::now();
                std::memset(out_result, 0, sizeof(*out_result));
                out_result->chosen_action_idx = sel.chosen_idx;
                out_result->chosen_prob       = sel.chosen_prob;
                out_result->top1_prob         = eval.top1_prob;
                out_result->elapsed_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
                out_result->used_omw_guard    = sel.used_omw_guard ? 1 : 0;
                out_result->used_search       = 0;
            }
        } else if (out_result) {
            const auto t1 = std::chrono::steady_clock::now();
            std::memset(out_result, 0, sizeof(*out_result));
            out_result->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t ddz_engine_eval_prefix_raw(
    ddz_engine_t*      eng,
    int32_t            tier_id,
    int32_t            seq_len,
    int32_t            acting_player_id,
    const int32_t*     obs_tokens_seq,
    int32_t            obs_width,
    const float*       acting_channels,
    int32_t            num_channels,
    const int32_t*     avail_tokens,
    const float*       avail_weights,
    int32_t            num_actions,
    const ddz_session_opts_t* opts,
    float*             out_logits,
    float*             out_probs,
    ddz_move_result_t* out_result
) {
    if (!eng || tier_id < 0 || tier_id > 6 || !obs_tokens_seq) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        int32_t agent_slot = -1;
        if (tier_id <= 4) {
            agent_slot = tier_id;
        } else {
            agent_slot = (acting_player_id == 0 || !eng->agents[6]) ? 5 : 6;
        }
        std::shared_ptr<ddz::AgentModel> m = eng->agents[static_cast<size_t>(agent_slot)];
        if (!m) return -3;

        const int32_t n_threads = (opts && opts->n_threads > 0) ? opts->n_threads : eng->default_n_threads;
        struct ScopedStatelessRunner {
            ddz_engine* eng;
            int32_t     slot;
            int32_t     threads;
            std::unique_ptr<ddz::MarvelRunner> ptr;
            ~ScopedStatelessRunner() { eng->release_stateless_runner(slot, threads, std::move(ptr)); }
        };
        ScopedStatelessRunner runner{eng, agent_slot, n_threads, eng->acquire_stateless_runner(agent_slot, n_threads)};
        auto eval = runner.ptr->eval_prefix(
            seq_len, acting_player_id, obs_tokens_seq, obs_width,
            acting_channels, num_channels, avail_tokens, avail_weights, num_actions, false
        );

        if (out_logits && !eval.logits.empty()) {
            std::memcpy(out_logits, eval.logits.data(), eval.logits.size() * sizeof(float));
        }
        if (acting_player_id >= 0 && !eval.probs.empty()) {
            ddz::PolicyControlCfg ctrl = m->default_controls;
            std::mt19937_64 rng((opts && opts->rng_seed != 0) ? opts->rng_seed : 20261217ULL);
            if (opts) ctrl.persona = opts->persona;
            auto sel = ddz::select_controlled_action(
                eval.probs.data(), avail_weights, avail_tokens, nullptr,
                num_actions, acting_channels, num_channels, acting_player_id, ctrl, rng
            );
            if (out_probs) {
                std::memcpy(out_probs, sel.adjusted_probs.data(), sel.adjusted_probs.size() * sizeof(float));
            }
            if (out_result) {
                const auto t1 = std::chrono::steady_clock::now();
                std::memset(out_result, 0, sizeof(*out_result));
                out_result->chosen_action_idx = sel.chosen_idx;
                out_result->chosen_prob       = sel.chosen_prob;
                out_result->top1_prob         = eval.top1_prob;
                out_result->elapsed_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
                out_result->used_omw_guard    = sel.used_omw_guard ? 1 : 0;
            }
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
