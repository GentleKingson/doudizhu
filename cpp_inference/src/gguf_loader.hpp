#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ddz {

struct PolicyControlCfg {
    bool  force_one_move_win          = true;
    std::string sampling_mode         = "greedy"; /* "greedy" | "bounded_regret" | "softmax" */
    float min_prob_ratio              = 0.75f;
    int   top_k                       = 3;
    float action_temp                 = 1.0f;
    int   endgame_greedy_self_cards   = 0;
    bool  no_random_bomb_in_sampling  = false;
    float teammate_finish_pass_bias   = 0.0f;
    bool  has_ll_min_prob_ratio       = false;
    float ll_min_prob_ratio           = 0.75f;
    bool  has_pe_min_prob_ratio       = false;
    float pe_min_prob_ratio           = 0.75f;
    bool  has_ll_action_temp          = false;
    float ll_action_temp              = 1.0f;
    bool  has_pe_action_temp          = false;
    float pe_action_temp              = 1.0f;
    int   persona                     = 0; /* 0=balanced, 1=aggressive, 2=conservative */
    float persona_max_prob_drop_ratio = 0.5f;
};

struct TransformerLayerWeights {
    ggml_tensor* input_layernorm          = nullptr;
    ggml_tensor* q_proj                   = nullptr;
    ggml_tensor* k_proj                   = nullptr;
    ggml_tensor* v_proj                   = nullptr;
    ggml_tensor* o_proj                   = nullptr;
    ggml_tensor* gate_proj_w              = nullptr; /* Gated attention */
    ggml_tensor* gate_proj_b              = nullptr;
    ggml_tensor* post_attention_layernorm = nullptr;
    ggml_tensor* mlp_gate                 = nullptr;
    ggml_tensor* mlp_up                   = nullptr;
    ggml_tensor* mlp_down                 = nullptr;
};

struct ResGatedMlpLayerWeights {
    ggml_tensor* norm = nullptr;
    ggml_tensor* gate = nullptr;
    ggml_tensor* up   = nullptr;
    ggml_tensor* down = nullptr;
};

struct ResGatedMlpWeights {
    std::vector<ResGatedMlpLayerWeights> layers;
    ggml_tensor* output_norm = nullptr;
};

struct ActionVocabTable {
    int32_t num_valid  = 0;
    int32_t num_tokens = 91;
    int32_t feature_dim = 0;
    int32_t strides[5] = {0, 0, 0, 0, 0};
    const int32_t* slot_luts  = nullptr; /* [5 * num_tokens] */
    const int32_t* flat_table = nullptr; /* [flat_table_len] */
    int32_t flat_table_len    = 0;
    const float*   scored     = nullptr; /* [num_valid * feature_dim], row-major F32 */

    int32_t lookup(const int32_t tok5[5]) const;
};

struct AgentModel {
    // Hyperparameters
    std::string tier_id;
    std::string quant_mode;
    int32_t num_players        = 3;
    int32_t num_tokens         = 91;
    int32_t pad_token_id       = 0;
    int32_t num_channels       = 288;
    int32_t max_game_horizon   = 177;
    int32_t max_obs_tokens     = 20;
    int32_t history_dim        = 256;
    int32_t feature_dim        = 384;
    int32_t decoder_layers     = 6;
    int32_t decoder_heads      = 8;
    int32_t head_dim           = 32;
    int32_t state_layers       = 4;
    int32_t attention_window   = 0;
    std::string discard_mask_mode = "none";
    float rms_norm_eps         = 1e-6f;
    float rope_theta           = 10000.0f;
    bool  use_gated_attention  = true;

    PolicyControlCfg default_controls;
    std::vector<float> channel_keep_mask; /* empty if mode=="none", else [288] */

    // Tensors (owned by data_ctx)
    ggml_tensor* state_tokens_embed = nullptr; /* [H, 91] */
    ggml_tensor* state_player_embed = nullptr; /* [H, 4] */
    std::vector<TransformerLayerWeights> decoder;
    ggml_tensor* decoder_norm       = nullptr;
    ggml_tensor* state_mlp_in_w     = nullptr; /* [H+C, D] */
    ggml_tensor* state_mlp_in_b     = nullptr; /* [D] */
    ResGatedMlpWeights state_res_mlp;
    float logit_head_bias           = 0.0f;
    ActionVocabTable action_vocab;

    // Backing storage
    gguf_context* gguf_ctx = nullptr;
    ggml_context* data_ctx = nullptr;

    ~AgentModel();
    AgentModel() = default;
    AgentModel(const AgentModel&) = delete;
    AgentModel& operator=(const AgentModel&) = delete;

    static std::shared_ptr<AgentModel> load(const std::string& gguf_path);
};

struct YomiModel {
    std::string quant_mode;
    std::string architecture;
    int32_t num_tokens            = 91;
    int32_t pad_token_id          = 0;
    int32_t num_channels          = 288;
    int32_t max_obs_tokens        = 6;
    int32_t max_belief_rows       = 37;
    int32_t max_belief_tokens     = 3;
    int32_t max_belief_candidates = 2;
    int32_t history_dim           = 512;
    int32_t decoder_layers        = 6;
    int32_t decoder_heads         = 8;
    int32_t head_dim              = 64;
    int32_t max_game_horizon      = 177;
    int32_t cand_vocab_size       = 46;
    float   rms_norm_eps          = 1e-6f;
    float   rope_theta            = 10000.0f;
    bool    use_gated_attention   = true;

    ggml_tensor* obs_embed        = nullptr; /* [H, 91] F32 */
    ggml_tensor* belief_in_embed  = nullptr; /* [H, 91] F32 */
    ggml_tensor* segment_embed    = nullptr; /* [H, 3] F32 */
    ggml_tensor* state_mlp_w      = nullptr; /* [C, H] */
    ggml_tensor* state_mlp_b      = nullptr; /* [H] */
    std::vector<TransformerLayerWeights> decoder;
    ggml_tensor* decoder_norm     = nullptr;
    ggml_tensor* cand_vocab_proj  = nullptr; /* [H, 46] F32 */
    float candidate_logit_bias    = 0.0f;

    gguf_context* gguf_ctx = nullptr;
    ggml_context* data_ctx = nullptr;

    ~YomiModel();
    YomiModel() = default;
    YomiModel(const YomiModel&) = delete;
    YomiModel& operator=(const YomiModel&) = delete;

    static std::shared_ptr<YomiModel> load(const std::string& gguf_path);
};

struct CriticModel {
    std::string quant_mode;
    int32_t num_players      = 3;
    int32_t num_tokens       = 91;
    int32_t pad_token_id     = 0;
    int32_t num_channels     = 288;
    int32_t max_game_horizon = 177;
    int32_t history_dim      = 256;
    int32_t feature_dim      = 384;
    int32_t decoder_layers   = 6;
    int32_t decoder_heads    = 8;
    int32_t head_dim         = 32;
    int32_t state_layers     = 4;
    int32_t fuse_layers      = 2;
    float   rms_norm_eps     = 1e-6f;
    float   rope_theta       = 10000.0f;
    bool    use_gated_attention = true;

    ggml_tensor* state_tokens_embed = nullptr; /* [H, 91] */
    ggml_tensor* state_player_embed = nullptr; /* [H, 4] */
    std::vector<TransformerLayerWeights> decoder;
    ggml_tensor* decoder_norm       = nullptr;
    ggml_tensor* state_mlp_in_w     = nullptr; /* [H+C, D] */
    ggml_tensor* state_mlp_in_b     = nullptr; /* [D] */
    ResGatedMlpWeights state_res_mlp;
    ResGatedMlpWeights critic_mixer;           /* [3*D -> 3*D] */
    float value_head_bias           = 0.0f;
    ActionVocabTable action_vocab;

    gguf_context* gguf_ctx = nullptr;
    ggml_context* data_ctx = nullptr;

    ~CriticModel();
    CriticModel() = default;
    CriticModel(const CriticModel&) = delete;
    CriticModel& operator=(const CriticModel&) = delete;

    static std::shared_ptr<CriticModel> load(const std::string& gguf_path);
};

PolicyControlCfg parse_policy_controls_json(const std::string& json_str);

} // namespace ddz
