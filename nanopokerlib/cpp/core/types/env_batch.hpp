#pragma once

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

public:
    explicit EnvBatch(int n);
    ~EnvBatch() = default;
    StepBatch<Game> reset(int seed);
    StepBatch<Game> reset_to_states(std::vector<Game> new_states, std::vector<StepResult<Game>> current_steps);
    StepBatch<Game> step(const std::vector<Action<Game>>& action_batch);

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

} // namespace nanopokerlib
