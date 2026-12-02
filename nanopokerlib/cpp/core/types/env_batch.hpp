#pragma once

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <pybind11/numpy.h>

#include "action.hpp"
#include "available_actions_batch.hpp"
#include "constants.hpp"
#include "observation_batch.hpp"
#include "step_result.hpp"

namespace py = pybind11;

namespace nanopokerlib {
template<typename Game>
class StepBatch {
private:
    int n;
    std::vector<StepResult<Game>> env_step_batch;

public:
    explicit StepBatch(std::vector<StepResult<Game>> env_step_batch);

    [[nodiscard]] py::array_t<float> get_rewards() const;
    [[nodiscard]] py::array_t<int> get_is_terminal() const;
    [[nodiscard]] py::array_t<int> get_player_ids() const;
    [[nodiscard]] ObservationBatch get_observations() const;
    [[nodiscard]] AvailableActionsBatch get_available_actions() const;

    StepResult<Game> operator[](int index) const {
        if (index < 0 || index >= env_step_batch.size()) {
            throw std::out_of_range("StepBatch index out of range: " + std::to_string(index) + " (Size: " + std::to_string(n) + ")");
        }
        return env_step_batch[index];
    }

    [[nodiscard]] inline int size() const { return n; }
};

template<typename Game>
class EnvBatch {
private:
    int n;
    std::vector<Game> states;
    std::vector<StepResult<Game>> last_steps;
    bool has_vocab_lut = false;
    std::vector<std::vector<int32_t>> vocab_slot_luts;
    std::vector<int32_t> vocab_strides;
    std::vector<int16_t> vocab_flat_table;
    int vocab_num_tokens = 0;

    py::dict pack_last_steps(
        bool pack_channels_bits,
        bool obs_tokens_u8,
        bool include_avail_tokens,
        bool build_tpu_packet
    ) const;

public:
    explicit EnvBatch(int n);
    ~EnvBatch() = default;
    StepBatch<Game> reset(int seed);
    StepBatch<Game> reset_to_states(std::vector<Game> new_states, std::vector<StepResult<Game>> current_steps);
    StepBatch<Game> step(const std::vector<Action<Game>>& action_batch);

    void set_action_vocab_lut(
        std::vector<std::vector<int32_t>> slot_luts,
        std::vector<int32_t> strides,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> flat_table,
        int num_tokens
    );
    py::dict reset_packed(
        int seed,
        bool pack_channels_bits = false,
        bool obs_tokens_u8 = true,
        bool include_avail_tokens = false,
        bool build_tpu_packet = false
    );
    py::dict step_packed(
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> action_indices,
        bool pack_channels_bits = false,
        bool obs_tokens_u8 = true,
        bool include_avail_tokens = false,
        bool build_tpu_packet = false
    );

    inline Game& operator[](int index) {
        if (index < 0 || index >= n) {
            throw std::out_of_range("EnvBatch index out of range: " + std::to_string(index) + " (Size: " + std::to_string(n) + ")");
        }
        return states[index];
    }

    inline const Game& operator[](int index) const {
        if (index < 0 || index >= n) {
            throw std::out_of_range("EnvBatch index out of range: " + std::to_string(index) + " (Size: " + std::to_string(n) + ")");
        }
        return states[index];
    }

    [[nodiscard]] inline int size() const { return n; }
};

template<typename Game>
StepBatch<Game>::StepBatch(std::vector<StepResult<Game>> env_step_batch) {
    n = static_cast<int>(env_step_batch.size());
    this->env_step_batch = env_step_batch;
}

template<typename Game>
py::array_t<float> StepBatch<Game>::get_rewards() const {
    auto rewards = py::array_t<float>(std::vector<py::ssize_t>{n, Game::NUM_PLAYERS});
    {
        float* ptr = static_cast<float*>(rewards.request().ptr);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < Game::NUM_PLAYERS; ++j)
                ptr[i * Game::NUM_PLAYERS + j] = env_step_batch[i].rewards[j];
    }
    return rewards;
}

template<typename Game>
py::array_t<int> StepBatch<Game>::get_is_terminal() const {
    auto is_terminal = py::array_t<int>(std::vector<py::ssize_t>{n});
    {
        int* ptr = static_cast<int*>(is_terminal.request().ptr);
        for (int i = 0; i < n; ++i)
            ptr[i] = env_step_batch[i].is_terminal;
    }
    return is_terminal;
}

template<typename Game>
py::array_t<int> StepBatch<Game>::get_player_ids() const {
    auto player = py::array_t<int>(std::vector<py::ssize_t>{n});
    {
        int* ptr = static_cast<int*>(player.request().ptr);
        for (int i = 0; i < n; ++i)
            ptr[i] = env_step_batch[i].player_id;
    }
    return player;
}

template<typename Game>
ObservationBatch StepBatch<Game>::get_observations() const {
    py::array_t<int> obs_tokens(std::vector<py::ssize_t>{n, Game::NUM_PLAYERS, Game::MAX_OBSERVATION_TOKENS});
    py::array_t<ChannelValue> obs_channels(std::vector<py::ssize_t>{n, Game::NUM_PLAYERS, Game::NUM_CHANNELS});
    auto* tok_ptr = static_cast<int*>(obs_tokens.request().ptr);
    auto* ch_ptr = static_cast<ChannelValue*>(obs_channels.request().ptr);
    bool tok_err = false;
    bool ch_err = false;
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < Game::NUM_PLAYERS; ++j) {
                const auto& toks = env_step_batch[i].observations.tokens[j];
                if (static_cast<int>(toks.size()) > Game::MAX_OBSERVATION_TOKENS) {
                    tok_err = true;
                } else {
                    int* dst = tok_ptr + (i * Game::NUM_PLAYERS + j) * Game::MAX_OBSERVATION_TOKENS;
                    const int lim = static_cast<int>(toks.size());
                    for (int k = 0; k < lim; ++k) dst[k] = toks[k];
                    for (int k = lim; k < Game::MAX_OBSERVATION_TOKENS; ++k) dst[k] = PAD_TOKEN;
                }
                const auto& channels = env_step_batch[i].observations.channels[j];
                if (static_cast<int>(channels.size()) > Game::NUM_CHANNELS) {
                    ch_err = true;
                } else {
                    ChannelValue* dst = ch_ptr + (i * Game::NUM_PLAYERS + j) * Game::NUM_CHANNELS;
                    const int lim = static_cast<int>(channels.size());
                    for (int k = 0; k < lim; ++k) dst[k] = channels[k];
                    for (int k = lim; k < Game::NUM_CHANNELS; ++k) dst[k] = ChannelValue{0};
                }
            }
        }
    }
    if (tok_err) {
        throw std::runtime_error("Observation tokens size exceeded Game::MAX_OBSERVATION_TOKENS");
    }
    if (ch_err) {
        throw std::runtime_error("Observation channels size exceeded Game::NUM_CHANNELS");
    }
    return {obs_tokens, obs_channels};
}

template<typename Game>
AvailableActionsBatch StepBatch<Game>::get_available_actions() const {
    py::array_t<int> avail_tokens(std::vector<py::ssize_t>{n, Game::MAX_AVAILABLE_ACTIONS, Game::MAX_ACTION_TOKENS});
    py::array_t<float> avail_weights(std::vector<py::ssize_t>{n, Game::MAX_AVAILABLE_ACTIONS});
    py::array_t<std::uint8_t> avail_is_commit(std::vector<py::ssize_t>{n, Game::MAX_AVAILABLE_ACTIONS});
    py::array_t<int> player_ids(std::vector<py::ssize_t>{n});
    auto* tok_ptr = static_cast<int*>(avail_tokens.request().ptr);
    auto* w_ptr = static_cast<float*>(avail_weights.request().ptr);
    auto* c_ptr = static_cast<std::uint8_t*>(avail_is_commit.request().ptr);
    auto* p_ptr = static_cast<int*>(player_ids.request().ptr);
    bool tok_err = false;
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
        for (int i = 0; i < n; ++i) {
            const auto& step = env_step_batch[i];
            const auto& actions = step.available_actions;
            const int num_actions = static_cast<int>(actions.size());
            p_ptr[i] = step.player_id;
            for (int j = 0; j < Game::MAX_AVAILABLE_ACTIONS; ++j) {
                int* t_dst = tok_ptr + (i * Game::MAX_AVAILABLE_ACTIONS + j) * Game::MAX_ACTION_TOKENS;
                if (j < num_actions) {
                    const auto& atoks = actions[j].tokens;
                    if (static_cast<int>(atoks.size()) > Game::MAX_ACTION_TOKENS) {
                        tok_err = true;
                    } else {
                        const int lim = static_cast<int>(atoks.size());
                        for (int k = 0; k < lim; ++k) t_dst[k] = atoks[k];
                        for (int k = lim; k < Game::MAX_ACTION_TOKENS; ++k) t_dst[k] = PAD_TOKEN;
                    }
                    w_ptr[i * Game::MAX_AVAILABLE_ACTIONS + j] = actions[j].weight;
                    c_ptr[i * Game::MAX_AVAILABLE_ACTIONS + j] =
                        (step.player_id >= 0) ? static_cast<std::uint8_t>(actions[j].is_commit) : static_cast<std::uint8_t>(0);
                } else {
                    for (int k = 0; k < Game::MAX_ACTION_TOKENS; ++k) t_dst[k] = PAD_TOKEN;
                    w_ptr[i * Game::MAX_AVAILABLE_ACTIONS + j] = 0.f;
                    c_ptr[i * Game::MAX_AVAILABLE_ACTIONS + j] = static_cast<std::uint8_t>(0);
                }
            }
        }
    }
    if (tok_err) {
        throw std::runtime_error("Available action tokens size exceeded Game::MAX_ACTION_TOKENS");
    }
    return {avail_tokens, avail_weights, avail_is_commit, player_ids};
}

template<typename Game>
EnvBatch<Game>::EnvBatch(int n) : states(n), n(n) {
    for (int i = 0; i < n; ++i) {
        states[i] = Game();
    }
}

template<typename Game>
StepBatch<Game> EnvBatch<Game>::reset(int seed) {
    std::vector<StepResult<Game>> batch;
    batch.resize(n);

    // Use a deterministic RNG seeded with the provided seed to
    // generate unique seeds for each environment instance.
    std::vector<int> env_seeds(n);
    std::mt19937 seeder(static_cast<std::mt19937::result_type>(seed));
    for (int i = 0; i < n; ++i) {
        env_seeds[i] = static_cast<int>(seeder());
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 128)
#endif
    for (int i = 0; i < n; ++i) {
        batch[i] = states[i].reset(env_seeds[i]);
    }
    return StepBatch<Game>(std::move(batch));
}

template<typename Game>
StepBatch<Game> EnvBatch<Game>::step(const std::vector<Action<Game>>& action_batch) {
    if (static_cast<int>(action_batch.size()) != n) {
        throw std::runtime_error(
            "EnvBatch::step action_batch size mismatch: " + std::to_string(action_batch.size()) + " != " + std::to_string(n)
        );
    }
    std::vector<StepResult<Game>> batch;
    batch.resize(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) if (n >= 128)
#endif
    for (int i = 0; i < n; ++i) {
        batch[i] = states[i].step(action_batch[i]);
    }
    return StepBatch<Game>(std::move(batch));
}

template<typename Game>
StepBatch<Game> EnvBatch<Game>::reset_to_states(std::vector<Game> new_states, std::vector<StepResult<Game>> current_steps) {
    if (static_cast<int>(new_states.size()) != n) {
        throw std::runtime_error(
            "reset_to_states: new_states size mismatch: " + std::to_string(new_states.size()) + " != " + std::to_string(n)
        );
    }
    if (static_cast<int>(current_steps.size()) != n) {
        throw std::runtime_error(
            "reset_to_states: current_steps size mismatch: " + std::to_string(current_steps.size()) + " != " + std::to_string(n)
        );
    }
    states = std::move(new_states);
    return StepBatch<Game>(std::move(current_steps));
}

template<typename Game>
void EnvBatch<Game>::set_action_vocab_lut(
    std::vector<std::vector<int32_t>> slot_luts,
    std::vector<int32_t> strides,
    py::array_t<int16_t, py::array::c_style | py::array::forcecast> flat_table,
    int num_tokens
) {
    if (static_cast<int>(slot_luts.size()) != Game::MAX_ACTION_TOKENS ||
        static_cast<int>(strides.size()) != Game::MAX_ACTION_TOKENS) {
        throw std::invalid_argument("Action vocab LUT slot count must equal Game::MAX_ACTION_TOKENS.");
    }
    if (num_tokens <= 0) {
        throw std::invalid_argument("Action vocab num_tokens must be positive.");
    }
    for (const auto& lut : slot_luts) {
        if (static_cast<int>(lut.size()) < num_tokens) {
            throw std::invalid_argument("Each action vocab slot LUT must have length >= num_tokens.");
        }
    }
    auto buf = flat_table.request();
    const auto* ptr = static_cast<const int16_t*>(buf.ptr);
    vocab_slot_luts = std::move(slot_luts);
    vocab_strides = std::move(strides);
    vocab_flat_table.assign(ptr, ptr + buf.size);
    vocab_num_tokens = num_tokens;
    has_vocab_lut = true;
}

template<typename Game>
py::dict EnvBatch<Game>::pack_last_steps(
    bool pack_channels_bits,
    bool obs_tokens_u8,
    bool include_avail_tokens,
    bool build_tpu_packet
) const {
    constexpr int P = Game::NUM_PLAYERS;
    constexpr int L_obs = Game::MAX_OBSERVATION_TOKENS;
    constexpr int L_act = Game::MAX_ACTION_TOKENS;
    constexpr int A = Game::MAX_AVAILABLE_ACTIONS;
    constexpr int C = Game::NUM_CHANNELS;

    const bool do_bitpack = pack_channels_bits && (C > 0) && ((C % 8) == 0);
    const int ch_dim = do_bitpack ? (C / 8) : C;
    const bool do_vocab = has_vocab_lut;
    const bool do_pkt = build_tpu_packet && do_vocab && obs_tokens_u8;

    const int off_weights = 0;
    const int off_aids = A * 4;
    const int off_pid = off_aids + A * 2;
    const int off_reset = off_pid + 1;
    const int off_otok = off_reset + 1;
    const int off_och = off_otok + P * L_obs;
    const int pkt_bytes = ((off_och + P * ch_dim + 3) / 4) * 4;

    py::array_t<float> rewards(std::vector<py::ssize_t>{n, P});
    py::array_t<bool> is_terminal(std::vector<py::ssize_t>{n});
    py::array_t<int16_t> player_ids(std::vector<py::ssize_t>{n});
    py::array_t<uint8_t> obs_tokens_8;
    py::array_t<int32_t> obs_tokens_32;
    if (obs_tokens_u8) {
        obs_tokens_8 = py::array_t<uint8_t>(std::vector<py::ssize_t>{n, P, L_obs});
    } else {
        obs_tokens_32 = py::array_t<int32_t>(std::vector<py::ssize_t>{n, P, L_obs});
    }
    py::array_t<uint8_t> obs_channels(std::vector<py::ssize_t>{n, P, ch_dim});
    py::array_t<float> avail_weights(std::vector<py::ssize_t>{n, A});
    py::array_t<bool> avail_is_commit(std::vector<py::ssize_t>{n, A});
    py::array_t<int16_t> avail_action_ids;
    if (do_vocab) {
        avail_action_ids = py::array_t<int16_t>(std::vector<py::ssize_t>{n, A});
    }
    py::array_t<uint8_t> avail_tokens_8;
    py::array_t<int32_t> avail_tokens_32;
    if (include_avail_tokens) {
        if (obs_tokens_u8) {
            avail_tokens_8 = py::array_t<uint8_t>(std::vector<py::ssize_t>{n, A, L_act});
        } else {
            avail_tokens_32 = py::array_t<int32_t>(std::vector<py::ssize_t>{n, A, L_act});
        }
    }
    py::array_t<uint8_t> tpu_packet;
    if (do_pkt) {
        tpu_packet = py::array_t<uint8_t>(std::vector<py::ssize_t>{n, pkt_bytes});
    }

    auto* rew_ptr = static_cast<float*>(rewards.request().ptr);
    auto* term_ptr = static_cast<bool*>(is_terminal.request().ptr);
    auto* pid_ptr = static_cast<int16_t*>(player_ids.request().ptr);
    auto* otok8_ptr = obs_tokens_u8 ? static_cast<uint8_t*>(obs_tokens_8.request().ptr) : nullptr;
    auto* otok32_ptr = obs_tokens_u8 ? nullptr : static_cast<int32_t*>(obs_tokens_32.request().ptr);
    auto* ch_ptr = static_cast<uint8_t*>(obs_channels.request().ptr);
    auto* w_ptr = static_cast<float*>(avail_weights.request().ptr);
    auto* commit_ptr = static_cast<bool*>(avail_is_commit.request().ptr);
    auto* aid_ptr = do_vocab ? static_cast<int16_t*>(avail_action_ids.request().ptr) : nullptr;
    auto* atok8_ptr = (include_avail_tokens && obs_tokens_u8) ? static_cast<uint8_t*>(avail_tokens_8.request().ptr) : nullptr;
    auto* atok32_ptr = (include_avail_tokens && !obs_tokens_u8) ? static_cast<int32_t*>(avail_tokens_32.request().ptr) : nullptr;
    auto* pkt_ptr = do_pkt ? static_cast<uint8_t*>(tpu_packet.request().ptr) : nullptr;

    const int flat_table_size = static_cast<int>(vocab_flat_table.size());
    bool size_err = false;
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 64)
#endif
        for (int i = 0; i < n; ++i) {
            const auto& step = last_steps[i];
            for (int p = 0; p < P; ++p) {
                rew_ptr[i * P + p] = step.rewards[p];
            }
            term_ptr[i] = static_cast<bool>(step.is_terminal);
            pid_ptr[i] = static_cast<int16_t>(step.player_id);

            for (int p = 0; p < P; ++p) {
                const auto& toks = step.observations.tokens[p];
                const int lim = static_cast<int>(toks.size());
                if (lim > L_obs) {
                    size_err = true;
                } else if (obs_tokens_u8) {
                    uint8_t* dst = otok8_ptr + (i * P + p) * L_obs;
                    for (int k = 0; k < lim; ++k) dst[k] = static_cast<uint8_t>(toks[k]);
                    for (int k = lim; k < L_obs; ++k) dst[k] = static_cast<uint8_t>(PAD_TOKEN);
                } else {
                    int32_t* dst = otok32_ptr + (i * P + p) * L_obs;
                    for (int k = 0; k < lim; ++k) dst[k] = toks[k];
                    for (int k = lim; k < L_obs; ++k) dst[k] = PAD_TOKEN;
                }

                if constexpr (C > 0) {
                    const auto& channels = step.observations.channels[p];
                    const int clim = static_cast<int>(channels.size());
                    if (clim > C) {
                        size_err = true;
                    } else if (do_bitpack) {
                        uint8_t* dst = ch_ptr + (i * P + p) * ch_dim;
                        for (int b = 0; b < ch_dim; ++b) {
                            uint8_t byte_val = 0;
                            const int base = b * 8;
                            for (int bit = 0; bit < 8; ++bit) {
                                const int idx_c = base + bit;
                                if (idx_c < clim && channels[idx_c] != 0) {
                                    byte_val |= static_cast<uint8_t>(1u << bit);
                                }
                            }
                            dst[b] = byte_val;
                        }
                    } else {
                        uint8_t* dst = ch_ptr + (i * P + p) * C;
                        for (int k = 0; k < clim; ++k) dst[k] = static_cast<uint8_t>(channels[k]);
                        for (int k = clim; k < C; ++k) dst[k] = 0;
                    }
                }
            }

            const auto& actions = step.available_actions;
            const int num_actions = static_cast<int>(actions.size());
            for (int j = 0; j < A; ++j) {
                const int slot = i * A + j;
                if (j < num_actions) {
                    const auto& atoks = actions[j].tokens;
                    const int alim = static_cast<int>(atoks.size());
                    if (alim > L_act) {
                        size_err = true;
                    }
                    w_ptr[slot] = actions[j].weight;
                    commit_ptr[slot] = (step.player_id >= 0) ? static_cast<bool>(actions[j].is_commit) : false;

                    if (do_vocab) {
                        int key = 0;
                        for (int s = 0; s < L_act; ++s) {
                            int tok = (s < alim) ? atoks[s] : PAD_TOKEN;
                            if (tok < 0) tok = 0;
                            else if (tok >= vocab_num_tokens) tok = vocab_num_tokens - 1;
                            key += vocab_slot_luts[s][tok] * vocab_strides[s];
                        }
                        int16_t vid = (key >= 0 && key < flat_table_size) ? vocab_flat_table[key] : int16_t{0};
                        aid_ptr[slot] = (vid > 0) ? vid : int16_t{0};
                    }
                    if (include_avail_tokens) {
                        if (obs_tokens_u8) {
                            uint8_t* t_dst = atok8_ptr + slot * L_act;
                            const int copy_lim = (alim < L_act) ? alim : L_act;
                            for (int k = 0; k < copy_lim; ++k) t_dst[k] = static_cast<uint8_t>(atoks[k]);
                            for (int k = copy_lim; k < L_act; ++k) t_dst[k] = static_cast<uint8_t>(PAD_TOKEN);
                        } else {
                            int32_t* t_dst = atok32_ptr + slot * L_act;
                            const int copy_lim = (alim < L_act) ? alim : L_act;
                            for (int k = 0; k < copy_lim; ++k) t_dst[k] = atoks[k];
                            for (int k = copy_lim; k < L_act; ++k) t_dst[k] = PAD_TOKEN;
                        }
                    }
                } else {
                    w_ptr[slot] = 0.f;
                    commit_ptr[slot] = false;
                    if (do_vocab) aid_ptr[slot] = 0;
                    if (include_avail_tokens) {
                        if (obs_tokens_u8) {
                            uint8_t* t_dst = atok8_ptr + slot * L_act;
                            for (int k = 0; k < L_act; ++k) t_dst[k] = static_cast<uint8_t>(PAD_TOKEN);
                        } else {
                            int32_t* t_dst = atok32_ptr + slot * L_act;
                            for (int k = 0; k < L_act; ++k) t_dst[k] = PAD_TOKEN;
                        }
                    }
                }
            }

            if (do_pkt) {
                uint8_t* row = pkt_ptr + i * pkt_bytes;
                std::memcpy(row + off_weights, w_ptr + i * A, static_cast<size_t>(A) * sizeof(float));
                for (int j = 0; j < A; ++j) {
                    const uint16_t v = static_cast<uint16_t>(aid_ptr[i * A + j]);
                    row[off_aids + 2 * j] = static_cast<uint8_t>(v & 0xFFu);
                    row[off_aids + 2 * j + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                }
                row[off_pid] = static_cast<uint8_t>(step.player_id + 128);
                row[off_reset] = 0;
                std::memcpy(row + off_otok, otok8_ptr + i * P * L_obs, static_cast<size_t>(P * L_obs));
                if constexpr (C > 0) {
                    std::memcpy(row + off_och, ch_ptr + i * P * ch_dim, static_cast<size_t>(P * ch_dim));
                }
                for (int b = off_och + P * ch_dim; b < pkt_bytes; ++b) row[b] = 0;
            }
        }
    }
    if (size_err) {
        throw std::runtime_error("StepResult tokens/channels size exceeded game limits during pack_last_steps.");
    }

    py::dict out;
    out["rewards"] = std::move(rewards);
    out["is_terminal"] = std::move(is_terminal);
    out["player_ids"] = std::move(player_ids);
    if (obs_tokens_u8) {
        out["obs_tokens"] = std::move(obs_tokens_8);
    } else {
        out["obs_tokens"] = std::move(obs_tokens_32);
    }
    out["obs_channels"] = std::move(obs_channels);
    out["avail_weights"] = std::move(avail_weights);
    out["avail_is_commit"] = std::move(avail_is_commit);
    if (do_vocab) {
        out["avail_action_ids"] = std::move(avail_action_ids);
    }
    if (include_avail_tokens) {
        if (obs_tokens_u8) {
            out["avail_tokens"] = std::move(avail_tokens_8);
        } else {
            out["avail_tokens"] = std::move(avail_tokens_32);
        }
    }
    if (do_pkt) {
        out["tpu_packet"] = std::move(tpu_packet);
    }
    return out;
}

template<typename Game>
py::dict EnvBatch<Game>::reset_packed(
    int seed,
    bool pack_channels_bits,
    bool obs_tokens_u8,
    bool include_avail_tokens,
    bool build_tpu_packet
) {
    last_steps.resize(n);
    std::vector<int> env_seeds(n);
    std::mt19937 seeder(static_cast<std::mt19937::result_type>(seed));
    for (int i = 0; i < n; ++i) {
        env_seeds[i] = static_cast<int>(seeder());
    }
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 64)
#endif
        for (int i = 0; i < n; ++i) {
            last_steps[i] = states[i].reset(env_seeds[i]);
        }
    }
    return pack_last_steps(pack_channels_bits, obs_tokens_u8, include_avail_tokens, build_tpu_packet);
}

template<typename Game>
py::dict EnvBatch<Game>::step_packed(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> action_indices,
    bool pack_channels_bits,
    bool obs_tokens_u8,
    bool include_avail_tokens,
    bool build_tpu_packet
) {
    if (static_cast<int>(last_steps.size()) != n) {
        throw std::runtime_error("EnvBatch::step_packed requires reset_packed() to have been called first.");
    }
    auto idx_buf = action_indices.request();
    if (idx_buf.ndim != 1 || idx_buf.shape[0] != n) {
        throw std::invalid_argument("action_indices must be a 1D array of length num_envs.");
    }
    const auto* idx_ptr = static_cast<const int32_t*>(idx_buf.ptr);
    bool idx_err = false;
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) if (n >= 64)
#endif
        for (int i = 0; i < n; ++i) {
            const int idx = idx_ptr[i];
            const auto& avail = last_steps[i].available_actions;
            if (idx < 0 || idx >= static_cast<int>(avail.size())) {
                idx_err = true;
            } else {
                Action<Game> act;
                act.tokens = avail[idx].tokens;
                last_steps[i] = states[i].step(act);
            }
        }
    }
    if (idx_err) {
        throw std::out_of_range("EnvBatch::step_packed received an action index out of available_actions bounds.");
    }
    return pack_last_steps(pack_channels_bits, obs_tokens_u8, include_avail_tokens, build_tpu_packet);
}

} // namespace nanopokerlib
