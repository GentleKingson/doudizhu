#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gguf_loader.hpp"
#include "marvel_runner.hpp"
#include "policy_control.hpp"
#include "yomi_runner.hpp"

#include <chrono>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

class PyAgentSession {
public:
    PyAgentSession(
        const std::string& gguf_path,
        const std::string& peasant_gguf_path,
        int32_t            n_threads,
        uint64_t           rng_seed,
        const std::string& controls_json_override
    ) : rng_(rng_seed) {
        auto m = ddz::AgentModel::load(gguf_path);
        controls_ = controls_json_override.empty()
            ? m->default_controls
            : ddz::parse_policy_controls_json(controls_json_override);
        primary_ = std::make_unique<ddz::MarvelRunner>(m, n_threads);
        if (!peasant_gguf_path.empty()) {
            auto mp = ddz::AgentModel::load(peasant_gguf_path);
            peasant_ = std::make_unique<ddz::MarvelRunner>(mp, n_threads);
        }
    }

    void reset() {
        primary_->reset();
        if (peasant_) peasant_->reset();
    }

    int32_t current_pos() const { return primary_->current_pos(); }
    int32_t history_dim() const { return primary_->model().history_dim; }
    int32_t feature_dim() const { return primary_->model().feature_dim; }
    int32_t attention_window() const { return primary_->model().attention_window; }
    std::string quant_mode() const { return primary_->model().quant_mode; }

    py::dict step(
        int32_t player_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> obs_tokens,   /* [3, L] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> obs_channels, /* [3, C] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> avail_tokens, /* [A, 5] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> avail_weights,/* [A] */
        py::object avail_is_commit_obj,
        bool apply_controls
    ) {
        if (obs_tokens.ndim() != 2 || obs_tokens.shape(0) != 3) {
            throw std::invalid_argument("obs_tokens must have shape [3, obs_width]");
        }
        const int32_t obs_w = static_cast<int32_t>(obs_tokens.shape(1));
        const int32_t num_c = (obs_channels.ndim() == 2) ? static_cast<int32_t>(obs_channels.shape(1)) : 0;
        const int32_t num_a = (avail_tokens.ndim() == 2) ? static_cast<int32_t>(avail_tokens.shape(0)) : 0;

        const auto t0 = std::chrono::steady_clock::now();
        ddz::PolicyEvalOutput ev;
        if (peasant_) {
            const int32_t ll_pid = (player_id == 0) ? 0 : -1;
            const int32_t pe_pid = (player_id > 0)  ? player_id : -1;
            auto ev_ll = primary_->step_incremental(
                ll_pid, obs_tokens.data(), obs_w, obs_channels.data(), num_c,
                avail_tokens.data(), avail_weights.data(), num_a, false
            );
            auto ev_pe = peasant_->step_incremental(
                pe_pid, obs_tokens.data(), obs_w, obs_channels.data(), num_c,
                avail_tokens.data(), avail_weights.data(), num_a, false
            );
            ev = (player_id == 0) ? std::move(ev_ll) : std::move(ev_pe);
        } else {
            ev = primary_->step_incremental(
                player_id, obs_tokens.data(), obs_w, obs_channels.data(), num_c,
                avail_tokens.data(), avail_weights.data(), num_a, false
            );
        }

        int32_t chosen_idx = 0;
        bool used_omw = false;
        py::array_t<float> logits_arr(ev.logits.size());
        py::array_t<float> probs_arr(ev.probs.size());
        if (!ev.logits.empty()) {
            std::memcpy(logits_arr.mutable_data(), ev.logits.data(), ev.logits.size() * sizeof(float));
        }

        if (player_id >= 0 && !ev.probs.empty()) {
            if (apply_controls) {
                const uint8_t* comm_ptr = nullptr;
                py::array_t<uint8_t, py::array::c_style | py::array::forcecast> comm_arr;
                if (!avail_is_commit_obj.is_none()) {
                    comm_arr = avail_is_commit_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
                    comm_ptr = comm_arr.data();
                }
                const float* act_ch = obs_channels.data() + static_cast<size_t>(player_id) * num_c;
                auto sel = ddz::select_controlled_action(
                    ev.probs.data(), avail_weights.data(), avail_tokens.data(), comm_ptr,
                    num_a, act_ch, num_c, player_id, controls_, rng_
                );
                chosen_idx = sel.chosen_idx;
                used_omw   = sel.used_omw_guard;
                std::memcpy(probs_arr.mutable_data(), sel.adjusted_probs.data(), sel.adjusted_probs.size() * sizeof(float));
            } else {
                std::memcpy(probs_arr.mutable_data(), ev.probs.data(), ev.probs.size() * sizeof(float));
                float best_p = -1.0f;
                for (int32_t a = 0; a < num_a; ++a) {
                    if (avail_weights.data()[a] > 0.0f && ev.probs[a] > best_p) {
                        best_p = ev.probs[a];
                        chosen_idx = a;
                    }
                }
            }
        }
        const auto t1 = std::chrono::steady_clock::now();

        py::dict out;
        out["chosen_idx"]  = chosen_idx;
        out["used_omw"]    = used_omw;
        out["top1_prob"]   = ev.top1_prob;
        out["elapsed_ms"]  = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out["logits"]      = logits_arr;
        out["probs"]       = probs_arr;
        return out;
    }

    py::dict eval_prefix(
        int32_t acting_player_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> obs_tokens_seq,  /* [T, 3, L] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> acting_channels, /* [C] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> avail_tokens,    /* [A, 5] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> avail_weights,   /* [A] */
        bool populate_cache
    ) {
        if (obs_tokens_seq.ndim() != 3 || obs_tokens_seq.shape(1) != 3) {
            throw std::invalid_argument("obs_tokens_seq must have shape [T, 3, obs_width]");
        }
        const int32_t seq_len = static_cast<int32_t>(obs_tokens_seq.shape(0));
        const int32_t obs_w   = static_cast<int32_t>(obs_tokens_seq.shape(2));
        const int32_t num_c   = static_cast<int32_t>(acting_channels.shape(0));
        const int32_t num_a   = static_cast<int32_t>(avail_tokens.shape(0));

        auto& runner = (peasant_ && acting_player_id > 0) ? *peasant_ : *primary_;
        const auto t0 = std::chrono::steady_clock::now();
        auto ev = runner.eval_prefix(
            seq_len, acting_player_id, obs_tokens_seq.data(), obs_w,
            acting_channels.data(), num_c, avail_tokens.data(), avail_weights.data(),
            num_a, populate_cache
        );
        const auto t1 = std::chrono::steady_clock::now();

        py::array_t<float> logits_arr(ev.logits.size());
        py::array_t<float> probs_arr(ev.probs.size());
        if (!ev.logits.empty()) {
            std::memcpy(logits_arr.mutable_data(), ev.logits.data(), ev.logits.size() * sizeof(float));
            std::memcpy(probs_arr.mutable_data(), ev.probs.data(), ev.probs.size() * sizeof(float));
        }

        py::dict out;
        out["top1_prob"]  = ev.top1_prob;
        out["elapsed_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out["logits"]     = logits_arr;
        out["probs"]      = probs_arr;
        return out;
    }

private:
    ddz::PolicyControlCfg controls_;
    std::mt19937_64 rng_;
    std::unique_ptr<ddz::MarvelRunner> primary_;
    std::unique_ptr<ddz::MarvelRunner> peasant_;
};

/* Multi-table concurrent pool sharing read-only model weights across B tables. */
class PyBatchAgentPool {
public:
    PyBatchAgentPool(
        const std::string& gguf_path,
        const std::string& peasant_gguf_path,
        int32_t            batch_size,
        int32_t            num_workers,
        uint64_t           rng_seed,
        const std::string& controls_json_override
    ) : batch_size_(std::max<int32_t>(1, batch_size)),
        num_workers_(std::max<int32_t>(1, num_workers)) {
        primary_model_ = ddz::AgentModel::load(gguf_path);
        controls_ = controls_json_override.empty()
            ? primary_model_->default_controls
            : ddz::parse_policy_controls_json(controls_json_override);
        if (!peasant_gguf_path.empty()) {
            peasant_model_ = ddz::AgentModel::load(peasant_gguf_path);
        }
        primary_runners_.reserve(static_cast<size_t>(batch_size_));
        rngs_.reserve(static_cast<size_t>(batch_size_));
        if (peasant_model_) {
            peasant_runners_.reserve(static_cast<size_t>(batch_size_));
        }
        for (int32_t i = 0; i < batch_size_; ++i) {
            primary_runners_.push_back(std::make_unique<ddz::MarvelRunner>(primary_model_, 1));
            if (peasant_model_) {
                peasant_runners_.push_back(std::make_unique<ddz::MarvelRunner>(peasant_model_, 1));
            }
            rngs_.emplace_back(rng_seed + static_cast<uint64_t>(i) * 1000003ULL);
        }
    }

    void reset_envs(py::array_t<bool, py::array::c_style | py::array::forcecast> done_mask) {
        const bool* mask = done_mask.data();
        const int32_t n = std::min<int32_t>(batch_size_, static_cast<int32_t>(done_mask.size()));
        for (int32_t i = 0; i < n; ++i) {
            if (mask[i]) {
                primary_runners_[i]->reset();
                if (!peasant_runners_.empty()) peasant_runners_[i]->reset();
            }
        }
    }

    py::array_t<int64_t> step_batch(
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> player_ids,    /* [B] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> obs_tokens,    /* [B, 3, L] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> obs_channels,  /* [B, 3, C] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> avail_tokens,  /* [B, A, 5] */
        py::array_t<float,   py::array::c_style | py::array::forcecast> avail_weights, /* [B, A] */
        bool apply_controls
    ) {
        const int32_t B     = static_cast<int32_t>(player_ids.shape(0));
        const int32_t obs_w = static_cast<int32_t>(obs_tokens.shape(2));
        const int32_t num_c = static_cast<int32_t>(obs_channels.shape(2));
        const int32_t num_a = static_cast<int32_t>(avail_tokens.shape(1));
        if (B > batch_size_) {
            throw std::invalid_argument("step_batch B exceeds pool batch_size");
        }

        const int32_t* pids   = player_ids.data();
        const int32_t* otoks  = obs_tokens.data();
        const float*   ochs   = obs_channels.data();
        const int32_t* atoks  = avail_tokens.data();
        const float*   awts   = avail_weights.data();

        py::array_t<int64_t> out(B);
        int64_t* out_ptr = out.mutable_data();

        {
            py::gil_scoped_release release;
            auto worker_fn = [&](int32_t start, int32_t end) {
                for (int32_t b = start; b < end; ++b) {
                    const int32_t pid = pids[b];
                    const int32_t* ot = otoks + static_cast<size_t>(b) * 3 * obs_w;
                    const float*   oc = ochs  + static_cast<size_t>(b) * 3 * num_c;
                    const int32_t* at = atoks + static_cast<size_t>(b) * num_a * 5;
                    const float*   aw = awts  + static_cast<size_t>(b) * num_a;

                    ddz::PolicyEvalOutput ev;
                    if (!peasant_runners_.empty()) {
                        const int32_t ll_pid = (pid == 0) ? 0 : -1;
                        const int32_t pe_pid = (pid > 0)  ? pid : -1;
                        auto ev_ll = primary_runners_[b]->step_incremental(
                            ll_pid, ot, obs_w, oc, num_c, at, aw, num_a, false
                        );
                        auto ev_pe = peasant_runners_[b]->step_incremental(
                            pe_pid, ot, obs_w, oc, num_c, at, aw, num_a, false
                        );
                        ev = (pid == 0) ? std::move(ev_ll) : std::move(ev_pe);
                    } else {
                        ev = primary_runners_[b]->step_incremental(
                            pid, ot, obs_w, oc, num_c, at, aw, num_a, false
                        );
                    }

                    int32_t chosen = 0;
                    if (pid >= 0 && !ev.probs.empty()) {
                        if (apply_controls) {
                            const float* act_ch = oc + static_cast<size_t>(pid) * num_c;
                            auto sel = ddz::select_controlled_action(
                                ev.probs.data(), aw, at, nullptr,
                                num_a, act_ch, num_c, pid, controls_, rngs_[b]
                            );
                            chosen = sel.chosen_idx;
                        } else {
                            float best_p = -1.0f;
                            for (int32_t a = 0; a < num_a; ++a) {
                                if (aw[a] > 0.0f && ev.probs[a] > best_p) {
                                    best_p = ev.probs[a];
                                    chosen = a;
                                }
                            }
                        }
                    }
                    out_ptr[b] = static_cast<int64_t>(chosen);
                }
            };

            const int32_t W = std::min<int32_t>(num_workers_, B);
            if (W <= 1) {
                worker_fn(0, B);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(static_cast<size_t>(W));
                const int32_t chunk = (B + W - 1) / W;
                for (int32_t w = 0; w < W; ++w) {
                    const int32_t s = w * chunk;
                    const int32_t e = std::min<int32_t>(B, s + chunk);
                    if (s < e) threads.emplace_back(worker_fn, s, e);
                }
                for (auto& th : threads) th.join();
            }
        }
        return out;
    }

private:
    int32_t batch_size_ = 1;
    int32_t num_workers_ = 1;
    ddz::PolicyControlCfg controls_;
    std::shared_ptr<ddz::AgentModel> primary_model_;
    std::shared_ptr<ddz::AgentModel> peasant_model_;
    std::vector<std::unique_ptr<ddz::MarvelRunner>> primary_runners_;
    std::vector<std::unique_ptr<ddz::MarvelRunner>> peasant_runners_;
    std::vector<std::mt19937_64> rngs_;
};

class PyYomiSession {
public:
    PyYomiSession(const std::string& gguf_path, int32_t n_threads) {
        auto m = ddz::YomiModel::load(gguf_path);
        runner_ = std::make_unique<ddz::YomiRunner>(std::move(m), n_threads);
    }

    int32_t history_dim() const { return runner_->model().history_dim; }
    std::string quant_mode() const { return runner_->model().quant_mode; }

    py::array_t<float> eval_teacher_forced(
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> obs_prefix_tokens, /* [T, L] */
        py::object obs_prefix_mask_obj,                                                    /* [T] or None */
        py::array_t<float,   py::array::c_style | py::array::forcecast> state_channels,    /* [288] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> belief_in_tokens,  /* [S, 3] */
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> cand_tokens,       /* [S, 2, 3] */
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> cand_valid,        /* [S, 2] */
        bool incremental
    ) {
        const int32_t obs_len   = static_cast<int32_t>(obs_prefix_tokens.shape(0));
        const int32_t obs_width = static_cast<int32_t>(obs_prefix_tokens.shape(1));
        const int32_t s_rows    = static_cast<int32_t>(belief_in_tokens.shape(0));
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> mask_arr;
        const int32_t* mask_ptr = nullptr;
        if (!obs_prefix_mask_obj.is_none()) {
            mask_arr = obs_prefix_mask_obj.cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
            mask_ptr = mask_arr.data();
        }
        std::vector<float> logits;
        {
            py::gil_scoped_release rel;
            if (incremental) {
                logits = runner_->eval_incremental_teacher_forced(
                    obs_prefix_tokens.data(), obs_len, obs_width, mask_ptr,
                    state_channels.data(), belief_in_tokens.data(), s_rows,
                    cand_tokens.data(), cand_valid.data()
                );
            } else {
                logits = runner_->eval_teacher_forced(
                    obs_prefix_tokens.data(), obs_len, obs_width, mask_ptr,
                    state_channels.data(), belief_in_tokens.data(), s_rows,
                    cand_tokens.data(), cand_valid.data()
                );
            }
        }
        py::array_t<float> out({s_rows, 2});
        std::memcpy(out.mutable_data(), logits.data(), logits.size() * sizeof(float));
        return out;
    }

    py::dict sample_beliefs(
        int32_t view_player_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> obs_prefix_tokens, /* [T, L] */
        py::object obs_prefix_mask_obj,
        py::array_t<float,   py::array::c_style | py::array::forcecast> state_channels,    /* [288] */
        int32_t num_samples,
        float   temperature,
        uint64_t seed,
        bool    short_circuit_forced
    ) {
        const int32_t obs_len   = static_cast<int32_t>(obs_prefix_tokens.shape(0));
        const int32_t obs_width = static_cast<int32_t>(obs_prefix_tokens.shape(1));
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> mask_arr;
        const int32_t* mask_ptr = nullptr;
        if (!obs_prefix_mask_obj.is_none()) {
            mask_arr = obs_prefix_mask_obj.cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
            mask_ptr = mask_arr.data();
        }
        ddz::YomiSampleResult res;
        {
            py::gil_scoped_release rel;
            res = runner_->sample_beliefs(
                view_player_id, obs_prefix_tokens.data(), obs_len, obs_width, mask_ptr,
                state_channels.data(), num_samples, temperature, seed, short_circuit_forced
            );
        }
        py::array_t<int32_t> owners_arr({res.num_samples, res.num_unseen});
        if (!res.owners.empty()) {
            std::memcpy(owners_arr.mutable_data(), res.owners.data(), res.owners.size() * sizeof(int32_t));
        }
        py::array_t<float> lp_arr(res.logprobs.size());
        if (!res.logprobs.empty()) {
            std::memcpy(lp_arr.mutable_data(), res.logprobs.data(), res.logprobs.size() * sizeof(float));
        }
        py::dict out;
        out["belief_strs"]     = res.belief_strs;
        out["owners"]          = owners_arr;
        out["canonical_ranks"] = res.canonical_ranks;
        out["logprobs"]        = lp_arr;
        out["num_unseen"]      = res.num_unseen;
        out["decode_steps_nn"] = res.decode_steps_nn;
        out["prefill_ms"]      = res.prefill_ms;
        out["decode_ms"]       = res.decode_ms;
        out["total_ms"]        = res.total_ms;
        return out;
    }

private:
    std::unique_ptr<ddz::YomiRunner> runner_;
};

} // namespace

PYBIND11_MODULE(ddz_ggml, m) {
    m.doc() = "DouDiZhu C++ / ggml CPU inference engine (thin pybind11 wrapper)";

    py::class_<PyAgentSession>(m, "AgentSession")
        .def(
            py::init<const std::string&, const std::string&, int32_t, uint64_t, const std::string&>(),
            py::arg("gguf_path"),
            py::arg("peasant_gguf_path") = "",
            py::arg("n_threads") = 1,
            py::arg("rng_seed") = 20261217ULL,
            py::arg("controls_json") = ""
        )
        .def("reset", &PyAgentSession::reset)
        .def_property_readonly("current_pos", &PyAgentSession::current_pos)
        .def_property_readonly("history_dim", &PyAgentSession::history_dim)
        .def_property_readonly("feature_dim", &PyAgentSession::feature_dim)
        .def_property_readonly("attention_window", &PyAgentSession::attention_window)
        .def_property_readonly("quant_mode", &PyAgentSession::quant_mode)
        .def(
            "step",
            &PyAgentSession::step,
            py::arg("player_id"),
            py::arg("obs_tokens"),
            py::arg("obs_channels"),
            py::arg("avail_tokens"),
            py::arg("avail_weights"),
            py::arg("avail_is_commit") = py::none(),
            py::arg("apply_controls") = true
        )
        .def(
            "eval_prefix",
            &PyAgentSession::eval_prefix,
            py::arg("acting_player_id"),
            py::arg("obs_tokens_seq"),
            py::arg("acting_channels"),
            py::arg("avail_tokens"),
            py::arg("avail_weights"),
            py::arg("populate_cache") = false
        );

    py::class_<PyBatchAgentPool>(m, "BatchAgentPool")
        .def(
            py::init<const std::string&, const std::string&, int32_t, int32_t, uint64_t, const std::string&>(),
            py::arg("gguf_path"),
            py::arg("peasant_gguf_path") = "",
            py::arg("batch_size") = 32,
            py::arg("num_workers") = 4,
            py::arg("rng_seed") = 20261217ULL,
            py::arg("controls_json") = ""
        )
        .def("reset_envs", &PyBatchAgentPool::reset_envs, py::arg("done_mask"))
        .def(
            "step_batch",
            &PyBatchAgentPool::step_batch,
            py::arg("player_ids"),
            py::arg("obs_tokens"),
            py::arg("obs_channels"),
            py::arg("avail_tokens"),
            py::arg("avail_weights"),
            py::arg("apply_controls") = true
        );

    py::class_<PyYomiSession>(m, "YomiSession")
        .def(py::init<const std::string&, int32_t>(), py::arg("gguf_path"), py::arg("n_threads") = 4)
        .def_property_readonly("history_dim", &PyYomiSession::history_dim)
        .def_property_readonly("quant_mode", &PyYomiSession::quant_mode)
        .def(
            "eval_teacher_forced",
            &PyYomiSession::eval_teacher_forced,
            py::arg("obs_prefix_tokens"),
            py::arg("obs_prefix_mask") = py::none(),
            py::arg("state_channels"),
            py::arg("belief_in_tokens"),
            py::arg("cand_tokens"),
            py::arg("cand_valid"),
            py::arg("incremental") = false
        )
        .def(
            "sample_beliefs",
            &PyYomiSession::sample_beliefs,
            py::arg("view_player_id"),
            py::arg("obs_prefix_tokens"),
            py::arg("obs_prefix_mask") = py::none(),
            py::arg("state_channels"),
            py::arg("num_samples") = 16,
            py::arg("temperature") = 1.0f,
            py::arg("seed") = 20261217ULL,
            py::arg("short_circuit_forced") = true
        );
}
