#include "gguf_loader.hpp"

#include <cstring>
#include <stdexcept>

namespace ddz {

namespace {

uint32_t get_u32(const gguf_context* ctx, const char* key, uint32_t fallback = 0) {
    const int64_t idx = gguf_find_key(ctx, key);
    return (idx >= 0) ? gguf_get_val_u32(ctx, idx) : fallback;
}

float get_f32(const gguf_context* ctx, const char* key, float fallback = 0.0f) {
    const int64_t idx = gguf_find_key(ctx, key);
    return (idx >= 0) ? gguf_get_val_f32(ctx, idx) : fallback;
}

bool get_opt_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    out = gguf_get_val_f32(ctx, idx);
    return true;
}

bool get_bool(const gguf_context* ctx, const char* key, bool fallback = false) {
    const int64_t idx = gguf_find_key(ctx, key);
    return (idx >= 0) ? gguf_get_val_bool(ctx, idx) : fallback;
}

std::string get_str(const gguf_context* ctx, const char* key, const std::string& fallback = "") {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return fallback;
    const char* s = gguf_get_val_str(ctx, idx);
    return s ? std::string(s) : fallback;
}

ggml_tensor* req_tensor(ggml_context* ctx, const std::string& name) {
    ggml_tensor* t = ggml_get_tensor(ctx, name.c_str());
    if (!t) {
        throw std::runtime_error("Missing required tensor in GGUF: " + name);
    }
    return t;
}

ggml_tensor* opt_tensor(ggml_context* ctx, const std::string& name) {
    return ggml_get_tensor(ctx, name.c_str());
}

void load_decoder_layers(
    ggml_context*                         data_ctx,
    int32_t                               num_layers,
    std::vector<TransformerLayerWeights>& out
) {
    out.resize(static_cast<size_t>(num_layers));
    for (int32_t i = 0; i < num_layers; ++i) {
        const std::string p = "decoder.layers." + std::to_string(i) + ".";
        auto& lw = out[static_cast<size_t>(i)];
        lw.input_layernorm          = req_tensor(data_ctx, p + "input_layernorm.weight");
        lw.q_proj                   = req_tensor(data_ctx, p + "self_attn.q_proj.weight");
        lw.k_proj                   = req_tensor(data_ctx, p + "self_attn.k_proj.weight");
        lw.v_proj                   = req_tensor(data_ctx, p + "self_attn.v_proj.weight");
        lw.o_proj                   = req_tensor(data_ctx, p + "self_attn.o_proj.weight");
        lw.gate_proj_w              = opt_tensor(data_ctx, p + "self_attn.gate_proj.weight");
        lw.gate_proj_b              = opt_tensor(data_ctx, p + "self_attn.gate_proj.bias");
        lw.post_attention_layernorm = req_tensor(data_ctx, p + "post_attention_layernorm.weight");
        lw.mlp_gate                 = req_tensor(data_ctx, p + "mlp.gate_proj.weight");
        lw.mlp_up                   = req_tensor(data_ctx, p + "mlp.up_proj.weight");
        lw.mlp_down                 = req_tensor(data_ctx, p + "mlp.down_proj.weight");
    }
}

void load_res_gated_mlp(
    ggml_context*       data_ctx,
    const std::string&  prefix,
    int32_t             num_layers,
    ResGatedMlpWeights& out
) {
    out.layers.resize(static_cast<size_t>(num_layers));
    for (int32_t i = 0; i < num_layers; ++i) {
        const std::string p = prefix + ".layers." + std::to_string(i) + ".";
        auto& rl = out.layers[static_cast<size_t>(i)];
        rl.norm = req_tensor(data_ctx, p + "norm.weight");
        rl.gate = req_tensor(data_ctx, p + "mlp.gate_proj.weight");
        rl.up   = req_tensor(data_ctx, p + "mlp.up_proj.weight");
        rl.down = req_tensor(data_ctx, p + "mlp.down_proj.weight");
    }
    out.output_norm = req_tensor(data_ctx, prefix + ".output_norm.weight");
}

void load_action_vocab_table(
    const gguf_context* gguf_ctx,
    ggml_context*       data_ctx,
    int32_t             feature_dim,
    const std::string&  gguf_path,
    ActionVocabTable&   out
) {
    out.num_valid      = static_cast<int32_t>(get_u32(gguf_ctx, "ddz.action_vocab.num_valid", 0));
    out.num_tokens     = static_cast<int32_t>(get_u32(gguf_ctx, "ddz.action_vocab.num_tokens", 91));
    out.feature_dim    = feature_dim;
    out.flat_table_len = static_cast<int32_t>(get_u32(gguf_ctx, "ddz.action_vocab.flat_table_len", 0));

    const int64_t strides_key = gguf_find_key(gguf_ctx, "ddz.action_vocab.strides");
    if (strides_key < 0 || gguf_get_arr_n(gguf_ctx, strides_key) != 5) {
        throw std::runtime_error("Missing or invalid ddz.action_vocab.strides in " + gguf_path);
    }
    const auto arr_type = gguf_get_arr_type(gguf_ctx, strides_key);
    const void* arr_ptr = gguf_get_arr_data(gguf_ctx, strides_key);
    for (int s = 0; s < 5; ++s) {
        if (arr_type == GGUF_TYPE_INT64) {
            out.strides[s] = static_cast<int32_t>(reinterpret_cast<const int64_t*>(arr_ptr)[s]);
        } else if (arr_type == GGUF_TYPE_INT32) {
            out.strides[s] = reinterpret_cast<const int32_t*>(arr_ptr)[s];
        } else if (arr_type == GGUF_TYPE_UINT32) {
            out.strides[s] = static_cast<int32_t>(reinterpret_cast<const uint32_t*>(arr_ptr)[s]);
        } else if (arr_type == GGUF_TYPE_UINT64) {
            out.strides[s] = static_cast<int32_t>(reinterpret_cast<const uint64_t*>(arr_ptr)[s]);
        } else {
            throw std::runtime_error("Unsupported strides array type in " + gguf_path);
        }
    }

    out.slot_luts  = reinterpret_cast<const int32_t*>(req_tensor(data_ctx, "action_vocab.slot_luts")->data);
    out.flat_table = reinterpret_cast<const int32_t*>(req_tensor(data_ctx, "action_vocab.flat_table")->data);
    out.scored     = reinterpret_cast<const float*>(req_tensor(data_ctx, "action_vocab.scored")->data);
}

PolicyControlCfg load_policy_controls_kv(const gguf_context* ctx) {
    PolicyControlCfg c;
    c.force_one_move_win          = get_bool(ctx, "ddz.ctrl.force_one_move_win", c.force_one_move_win);
    c.sampling_mode               = get_str(ctx, "ddz.ctrl.sampling_mode", c.sampling_mode);
    c.min_prob_ratio              = get_f32(ctx, "ddz.ctrl.min_prob_ratio", c.min_prob_ratio);
    c.top_k                       = static_cast<int>(get_u32(ctx, "ddz.ctrl.top_k", static_cast<uint32_t>(c.top_k)));
    c.action_temp                 = get_f32(ctx, "ddz.ctrl.action_temp", c.action_temp);
    c.endgame_greedy_self_cards   = static_cast<int>(get_u32(ctx, "ddz.ctrl.endgame_greedy_self_cards", 0));
    c.no_random_bomb_in_sampling  = get_bool(ctx, "ddz.ctrl.no_random_bomb_in_sampling", false);
    c.teammate_finish_pass_bias   = get_f32(ctx, "ddz.ctrl.teammate_finish_pass_bias", 0.0f);
    c.persona_max_prob_drop_ratio = get_f32(ctx, "ddz.ctrl.persona_max_prob_drop_ratio", c.persona_max_prob_drop_ratio);
    c.has_ll_min_prob_ratio       = get_opt_f32(ctx, "ddz.ctrl.landlord_min_prob_ratio", c.ll_min_prob_ratio);
    c.has_pe_min_prob_ratio       = get_opt_f32(ctx, "ddz.ctrl.peasant_min_prob_ratio", c.pe_min_prob_ratio);
    c.has_ll_action_temp          = get_opt_f32(ctx, "ddz.ctrl.landlord_action_temp", c.ll_action_temp);
    c.has_pe_action_temp          = get_opt_f32(ctx, "ddz.ctrl.peasant_action_temp", c.pe_action_temp);
    const std::string p_str       = get_str(ctx, "ddz.ctrl.persona", "balanced");
    if (p_str == "aggressive") c.persona = 1;
    else if (p_str == "conservative") c.persona = 2;
    else c.persona = 0;
    return c;
}

} // namespace

int32_t ActionVocabTable::lookup(const int32_t tok5[5]) const {
    int64_t flat_key = 0;
    for (int s = 0; s < 5; ++s) {
        const int32_t t = tok5[s];
        if (t < 0 || t >= num_tokens) return -1;
        const int32_t idx = slot_luts[s * num_tokens + t];
        if (idx < 0) return -1;
        flat_key += static_cast<int64_t>(idx) * static_cast<int64_t>(strides[s]);
    }
    if (flat_key < 0 || flat_key >= flat_table_len) return -1;
    return flat_table[flat_key];
}

AgentModel::~AgentModel() {
    if (data_ctx) ggml_free(data_ctx);
    if (gguf_ctx) gguf_free(gguf_ctx);
}

std::shared_ptr<AgentModel> AgentModel::load(const std::string& gguf_path) {
    auto m = std::make_shared<AgentModel>();
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx      = &m->data_ctx;

    m->gguf_ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!m->gguf_ctx || !m->data_ctx) {
        throw std::runtime_error("Failed to load GGUF file: " + gguf_path);
    }

    const std::string kind = get_str(m->gguf_ctx, "ddz.model_kind");
    if (kind != "agent") {
        throw std::runtime_error("Expected ddz.model_kind='agent', got '" + kind + "' in " + gguf_path);
    }

    m->tier_id             = get_str(m->gguf_ctx, "ddz.tier_id");
    m->quant_mode          = get_str(m->gguf_ctx, "ddz.quant_mode", "fp32");
    m->num_players         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_players", 3));
    m->num_tokens          = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_tokens", 91));
    m->pad_token_id        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.pad_token_id", 0));
    m->num_channels        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_channels", 288));
    m->max_game_horizon    = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_game_horizon", 177));
    m->max_obs_tokens      = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_obs_tokens", 20));
    m->history_dim         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.history_dim", 256));
    m->feature_dim         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.feature_dim", 384));
    m->decoder_layers      = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_layers", 6));
    m->decoder_heads       = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_heads", 8));
    m->head_dim            = m->history_dim / m->decoder_heads;
    m->state_layers        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.state_layers", 4));
    m->attention_window    = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.attention_window", 0));
    m->discard_mask_mode   = get_str(m->gguf_ctx, "ddz.discard_channel_mask_mode", "none");
    m->rms_norm_eps        = get_f32(m->gguf_ctx, "ddz.rms_norm_eps", 1e-6f);
    m->rope_theta          = get_f32(m->gguf_ctx, "ddz.rope_theta", 10000.0f);
    m->use_gated_attention = get_bool(m->gguf_ctx, "ddz.use_gated_attention", true);
    m->default_controls    = load_policy_controls_kv(m->gguf_ctx);

    if (m->discard_mask_mode != "none") {
        m->channel_keep_mask.assign(static_cast<size_t>(m->num_channels), 1.0f);
        if (m->discard_mask_mode == "all") {
            for (int i = 108; i < 270; ++i) m->channel_keep_mask[i] = 0.0f;
        } else if (m->discard_mask_mode == "below_2") {
            for (int p = 0; p < 3; ++p) {
                for (int k = 0; k < 48; ++k) m->channel_keep_mask[108 + p * 54 + k] = 0.0f;
            }
        } else if (m->discard_mask_mode == "below_j") {
            for (int p = 0; p < 3; ++p) {
                for (int k = 0; k < 32; ++k) m->channel_keep_mask[108 + p * 54 + k] = 0.0f;
            }
        }
    }

    m->state_tokens_embed = req_tensor(m->data_ctx, "state_tokens_embed.weight");
    m->state_player_embed = req_tensor(m->data_ctx, "state_player_embed.weight");
    load_decoder_layers(m->data_ctx, m->decoder_layers, m->decoder);
    m->decoder_norm   = req_tensor(m->data_ctx, "decoder.norm.weight");
    m->state_mlp_in_w = req_tensor(m->data_ctx, "state_mlp.0.weight");
    m->state_mlp_in_b = opt_tensor(m->data_ctx, "state_mlp.0.bias");
    load_res_gated_mlp(m->data_ctx, "state_mlp.1", m->state_layers, m->state_res_mlp);

    if (ggml_tensor* lb = opt_tensor(m->data_ctx, "logit_head.bias")) {
        m->logit_head_bias = *reinterpret_cast<const float*>(lb->data);
    }
    load_action_vocab_table(m->gguf_ctx, m->data_ctx, m->feature_dim, gguf_path, m->action_vocab);
    return m;
}

YomiModel::~YomiModel() {
    if (data_ctx) ggml_free(data_ctx);
    if (gguf_ctx) gguf_free(gguf_ctx);
}

std::shared_ptr<YomiModel> YomiModel::load(const std::string& gguf_path) {
    auto m = std::make_shared<YomiModel>();
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx      = &m->data_ctx;

    m->gguf_ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!m->gguf_ctx || !m->data_ctx) {
        throw std::runtime_error("Failed to load Yomi GGUF file: " + gguf_path);
    }

    const std::string kind = get_str(m->gguf_ctx, "ddz.model_kind");
    if (kind != "yomi") {
        throw std::runtime_error("Expected ddz.model_kind='yomi', got '" + kind + "' in " + gguf_path);
    }

    m->quant_mode            = get_str(m->gguf_ctx, "ddz.quant_mode", "fp32");
    m->architecture          = get_str(m->gguf_ctx, "ddz.architecture", "v1.3");
    m->num_tokens            = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_tokens", 91));
    m->pad_token_id          = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.pad_token_id", 0));
    m->num_channels          = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_channels", 288));
    m->max_obs_tokens        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_obs_tokens", 6));
    m->max_belief_rows       = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_belief_rows", 37));
    m->max_belief_tokens     = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_belief_tokens", 3));
    m->max_belief_candidates = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_belief_candidates", 2));
    m->history_dim           = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.history_dim", 512));
    m->decoder_layers        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_layers", 6));
    m->decoder_heads         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_heads", 8));
    m->head_dim              = m->history_dim / m->decoder_heads;
    m->max_game_horizon      = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_game_horizon", 177));
    m->cand_vocab_size       = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.yomi.cand_vocab_size", 46));
    m->rms_norm_eps          = get_f32(m->gguf_ctx, "ddz.rms_norm_eps", 1e-6f);
    m->rope_theta            = get_f32(m->gguf_ctx, "ddz.rope_theta", 10000.0f);
    m->use_gated_attention   = get_bool(m->gguf_ctx, "ddz.use_gated_attention", true);

    m->obs_embed       = req_tensor(m->data_ctx, "obs_embed.weight");
    m->belief_in_embed = req_tensor(m->data_ctx, "belief_in_embed.weight");
    m->segment_embed   = req_tensor(m->data_ctx, "segment_embed.weight");
    m->state_mlp_w     = req_tensor(m->data_ctx, "state_mlp.weight");
    m->state_mlp_b     = opt_tensor(m->data_ctx, "state_mlp.bias");
    load_decoder_layers(m->data_ctx, m->decoder_layers, m->decoder);
    m->decoder_norm    = req_tensor(m->data_ctx, "decoder.norm.weight");
    m->cand_vocab_proj = req_tensor(m->data_ctx, "yomi.cand_vocab_proj");
    if (ggml_tensor* cb = opt_tensor(m->data_ctx, "candidate_logit_head.bias")) {
        m->candidate_logit_bias = *reinterpret_cast<const float*>(cb->data);
    }
    return m;
}

CriticModel::~CriticModel() {
    if (data_ctx) ggml_free(data_ctx);
    if (gguf_ctx) gguf_free(gguf_ctx);
}

std::shared_ptr<CriticModel> CriticModel::load(const std::string& gguf_path) {
    auto m = std::make_shared<CriticModel>();
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx      = &m->data_ctx;

    m->gguf_ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!m->gguf_ctx || !m->data_ctx) {
        throw std::runtime_error("Failed to load Critic GGUF file: " + gguf_path);
    }

    const std::string kind = get_str(m->gguf_ctx, "ddz.model_kind");
    if (kind != "critic") {
        throw std::runtime_error("Expected ddz.model_kind='critic', got '" + kind + "' in " + gguf_path);
    }

    m->quant_mode          = get_str(m->gguf_ctx, "ddz.quant_mode", "fp32");
    m->num_players         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_players", 3));
    m->num_tokens          = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_tokens", 91));
    m->pad_token_id        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.pad_token_id", 0));
    m->num_channels        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.num_channels", 288));
    m->max_game_horizon    = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.max_game_horizon", 177));
    m->history_dim         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.history_dim", 256));
    m->feature_dim         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.feature_dim", 384));
    m->decoder_layers      = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_layers", 6));
    m->decoder_heads       = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.decoder_heads", 8));
    m->head_dim            = m->history_dim / m->decoder_heads;
    m->state_layers        = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.state_layers", 4));
    m->fuse_layers         = static_cast<int32_t>(get_u32(m->gguf_ctx, "ddz.fuse_layers", 2));
    m->rms_norm_eps        = get_f32(m->gguf_ctx, "ddz.rms_norm_eps", 1e-6f);
    m->rope_theta          = get_f32(m->gguf_ctx, "ddz.rope_theta", 10000.0f);
    m->use_gated_attention = get_bool(m->gguf_ctx, "ddz.use_gated_attention", true);

    m->state_tokens_embed = req_tensor(m->data_ctx, "state_tokens_embed.weight");
    m->state_player_embed = req_tensor(m->data_ctx, "state_player_embed.weight");
    load_decoder_layers(m->data_ctx, m->decoder_layers, m->decoder);
    m->decoder_norm   = req_tensor(m->data_ctx, "decoder.norm.weight");
    m->state_mlp_in_w = req_tensor(m->data_ctx, "state_mlp.0.weight");
    m->state_mlp_in_b = opt_tensor(m->data_ctx, "state_mlp.0.bias");
    load_res_gated_mlp(m->data_ctx, "state_mlp.1", m->state_layers, m->state_res_mlp);
    load_res_gated_mlp(m->data_ctx, "critic_mixer", m->fuse_layers, m->critic_mixer);

    if (ggml_tensor* vb = opt_tensor(m->data_ctx, "value_head.bias")) {
        m->value_head_bias = *reinterpret_cast<const float*>(vb->data);
    }
    load_action_vocab_table(m->gguf_ctx, m->data_ctx, m->feature_dim, gguf_path, m->action_vocab);
    return m;
}

} // namespace ddz
